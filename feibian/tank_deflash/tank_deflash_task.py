# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""MuJoCo task environment for deformable blow-molded SX12 fuel tank deflashing.

Upgraded to match real production-line physics (``工人撕飞边1.mp4`` & ``2.mp4``):
  1. True 2D Kirchhoff-Love deformable HDPE flash shells (``<flexcomp type="mesh" dim="2">``
     with ``integrator="discrete"`` and ``elastic2d="both"``) on BOTH ``-Y`` (long) and
     ``+Y`` (short) ends of the SX12 fuel tank, attached along the CAD parting seam via
     breakable ``<connect>`` constraints.
  2. Coupled thermal physics (aligned to Kautex G426 factory spec: 6.2 kg net + 2.9 kg flash
     = 9.1 kg gross, 120 C hot blow-molded HDPE, 50-100 N peel evaluation, <= 170 kPa brace):
       - ``warm`` (120 C fresh out of blow mold): supple bending (``young ~ 3.0 MPa``),
         cohesive-zone fracture tuned to ~50-85 N wrist peeling force.
       - ``cooled`` (100 N worst-case evaluation): stiffer bending (``young ~ 13.5 MPa``),
         cohesive-zone fracture tuned to ~95-130 N wrist peeling force.
  3. Unobstructed 95 cm brushed 304 stainless steel workbench (sliding friction ``mu=0.30``
     with DR range ``0.22-0.42``, zero fixture stops) with vertical sidewall bracing
     (<= 170 kPa / ~30-50 N, strictly avoiding the soft 120 C top surface) and sidewall
     180-degree rotation within the 65 s factory takt time.
  4. Strictly pure-friction contact grasping (``attachment_active == False`` everywhere),
     compatible with BOTH ``examples/embodiment/usb_rlt/`` stacks (``stage1/2`` + ``wide``)
     and BOTH Classic OpenGL & MuJoCo 4.1 Filament PBR renderers.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree

try:
    from feibian.tank_deflash.tank_spawn import (
        SpawnedTankPose,
        TankSpawnMode,
        TankSpawnSpec,
        WorkbenchSpawnGeometry,
        sample_tank_pose,
    )
except ImportError:
    from tank_spawn import (
        SpawnedTankPose,
        TankSpawnMode,
        TankSpawnSpec,
        WorkbenchSpawnGeometry,
        sample_tank_pose,
    )

ARM_JOINTS = [
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_roll_joint",
    "elbow_yaw_joint",
    "wrist_pitch_joint",
    "wrist_roll_joint",
]
LIFTER_JOINTS = ["lifter_pitch_1_joint", "lifter_pitch_2_joint", "lifter_pitch_3_joint"]
FINGER_JOINTS = ["finger1_joint", "finger2_joint"]
FINGER_OPEN = -0.014  # m, serrated CNC aluminum jaws opened wide (60.5 mm tip gap)
FINGER_CLOSED = 0.016  # m, zero-interpenetration closed jaws (0.5 mm tip clearance, up to 140 N/jaw)


def tool_rot(z_axis, y_axis) -> np.ndarray:
    """Right-handed rotation whose tool +z and +y axes align with given directions."""
    z = np.asarray(z_axis, dtype=np.float64)
    z /= np.linalg.norm(z)
    y = np.asarray(y_axis, dtype=np.float64)
    y = y - z * np.dot(y, z)
    y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    ang = float(np.arccos(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)))
    if ang < 1e-8:
        return np.zeros(3, dtype=np.float64)
    axis = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64
    )
    denom = 2.0 * np.sin(ang)
    if abs(denom) < 1e-8:
        return np.zeros(3, dtype=np.float64)
    return (axis / denom) * ang


@dataclass
class TaskConfig:
    gripper_mode: str = "pgc"  # "pgc", "flexspin_pgi140", "flexspin_250", "lpg300_flexspin", or "lpg300_latest"
    scene_xml: str = "feibian/tank_deflash/assets/scene/tank_deflash.xml"
    layout_json: str = "feibian/tank_deflash/assets/scene/scene_layout.json"
    primary_side: str = "both"  # "neg_y", "pos_y", or "both" (full 2-side rotate cycle)
    thermal_state: str = (
        "warm"  # "warm" (20-35 N peel), "cooled" (100-135 N peel), or "random"
    )
    control_decim: int = 25  # 50 Hz control at 2 ms physics step
    # Cohesive-zone fracture-energy zipper parameters (calibrated for 75 N single-arm Cruzr S2 & G426 50-100 N spec)
    warm_node_break_range: tuple[float, float] = (
        16.0,
        18.5,
    )  # N/node crack-tip -> ~50-70 N wrist peel (120 C warm)
    cooled_node_break_range: tuple[float, float] = (
        23.0,
        27.0,
    )  # N/node crack-tip -> ~90-110 N worst-case evaluation
    node_break_override_n: float | None = (
        None  # optional exact override for 50-100 N force-feasibility sweeps
    )
    warm_fracture_impulse_ns: float = 0.45  # N*s sustained excess tension (0 breaks on 56-deg chute & 180-deg rotation!)
    cooled_fracture_impulse_ns: float = (
        0.26  # N*s sustained excess tension per cooled crack-tip node
    )
    interior_strength_mult: float = 2.5  # interior seam nodes are 2.5x stronger than active crack tips (zipper peel!)
    damage_heal_rate_n: float = 8.0  # viscoelastic recovery below threshold (bumps never accumulate into failure)
    warm_seam_stretch: float = 0.14  # m emergency rubbery elongation rupture only
    cooled_seam_stretch: float = 0.15  # m emergency elongation rupture only
    # Side-specific seam scaling (+Y short flash has no clips per 油箱细节2.mp4 0:31-0:39;
    # lpg300_latest calibrates realistic corner peel-angle stiffening & mid-sheet tear detection).
    pos_y_seam_scale: float = 0.58
    pos_y_seam_scale_latest: float = 0.62
    pos_y_relief_weak_mult: float = 0.82
    pos_y_corner_inplane_lock_mult: float = 1.65
    pos_y_corner_peel_angle_ref_deg: float = 25.0
    pos_y_sheet_tear_span_m: float = 0.34
    pos_y_sheet_tear_force_warm_n: float = 24.0
    pos_y_sheet_tear_force_cooled_n: float = 34.0
    pos_y_sheet_tear_impulse_ns: float = 0.35
    require_pos_y_no_sheet_tear: bool = False
    # Spatially-zoned semi-rigid blow-molded shell (inner 2 mm hinge 1x vs outer 18-28 mm corrugated tray 4.2x, damped)
    outer_shell_bending_mult: float = 4.2
    outer_shell_stiffness_mult: float = 2.0
    parison_tail_bending_mult: float = 2.2
    parison_tail_stiffness_mult: float = 1.25
    # 3 CAD Omega-keyhole snap-fit clips (卡扣) directional & sequential fracture mechanics
    clip_break_force_warm_n: float = 38.0  # N per clip in peel direction (120 C warm)
    clip_break_force_cooled_n: float = (
        58.0  # N per clip in peel direction (cooled worst-case)
    )
    clip_fracture_impulse_ns: float = (
        0.55  # N*s sustained excess overload to pop a snap clip
    )
    clip_inplane_lock_mult: float = (
        2.0  # Pure in-plane outward shear lock multiplier (油箱细节2.mp4)
    )
    clip_wrong_side_lock_mult: float = 3.6  # Pulling -X arm before front apron peels locks clips >135 N (vid2 0:04-0:13)
    clip_peel_angle_ref_deg: float = (
        32.0  # Out-of-plane peel angle (deg) that unlocks Omega-slot shoulder
    )
    clip_neighbor_shield_mult: float = (
        1.35  # Paired -X double-clip synergy when neighbor clip is locked
    )
    clip_interior_shield_mult: float = (
        1.35  # Interior shielding before an adjacent seam crack tip reaches clip
    )
    clip_break_stretch_m: float = 0.045  # m mechanical pull-out limit under high load
    # +X pre-notched fragile ear viscoelastic pull-speed fracture (models 油箱细节1.mp4 "除非我非常快")
    ear_neck_break_force_warm_n: float = (
        44.0  # N/node across solid-HDPE neck bridge (warm 120 C)
    )
    ear_neck_break_force_cooled_n: float = (
        60.0  # N/node across solid-HDPE neck bridge (cooled)
    )
    ear_neck_fracture_impulse_ns: float = (
        0.50  # N*s fracture toughness across solid-HDPE neck bridge
    )
    ear_neck_break_stretch_m: float = 0.020  # m brittle neck rupture displacement
    ear_slow_speed_mps: float = (
        0.14  # m/s slow isolated pull -> ductile necking & premature snap
    )
    ear_fast_speed_mps: float = 0.34  # m/s brisk continuous flip -> viscoelastic stiffening carries load into seam
    ear_slow_neck_mult: float = (
        0.85  # slow-pull softening factor on solid-HDPE neck bridge
    )
    ear_fast_neck_mult: float = 3.00  # rate-hardening factor at fast continuous peel
    # Hot blow-molded HDPE flash adhesion modeling ("off" | "nominal" | "heavy")
    adhesion_level: str = "nominal"
    # None resolves to True on 95cm/77cm front stations (and all non-legacy scenes) for smooth 500 Hz
    # momentum-conserving tack + reaction torque, and False on legacy lpg300_latest unless opted in.
    adhesion_momentum_conserving: bool | None = None
    seam_sticky_count_neg_y: int = 2
    seam_sticky_count_pos_y: int = 1
    seam_sticky_force_mult_warm: float = (
        1.55  # local incomplete pinch-off weld spot (warm)
    )
    seam_sticky_force_mult_cooled: float = 1.35  # local thick weld spot (cooled)
    seam_sticky_impulse_mult: float = 1.80  # sustained ductile peel energy before snap
    seam_sticky_stretch_mult: float = 1.45  # hot-HDPE stringing elongation
    tank_tack_dist_attach_m: float = 0.010  # m surface distance that engages wall tack
    tank_tack_dist_break_m: float = (
        0.022  # m peel separation that breaks wall tack cleanly
    )
    tank_tack_force_per_vert_warm_n: float = (
        0.95  # N/vertex peak tack at 120 C warm (outer skirt rows >= 3)
    )
    tank_tack_force_per_vert_cooled_n: float = (
        0.25  # N/vertex mild residual tack when cooled
    )
    pad_tack_engage_fn_n: float = (
        120.0  # N clamp load required to engage pad release tack
    )
    pad_tack_dist_break_m: float = 0.024  # m peel/lateral separation to break pad tack
    pad_tack_force_warm_n: float = 5.5  # N total tacky sticking load on warm release
    pad_tack_force_cooled_n: float = 1.5  # N mild sticking load on cooled release
    cooled_stiffness_scale: float = 1.40  # warm -> cooled solidified HDPE (layered on top of zoned corrugated shell)
    cooled_bending_scale: float = 1.20  # cooled flexural stiffening (4.2x * 1.20 = 5.04x, strictly below corner resonance)
    render_width: int = 640
    render_height: int = 480
    tank_xy_jitter: tuple[float, float] = (0.02, 0.04)
    tank_yaw_jitter: float = np.deg2rad(5.0)
    table_friction_range: tuple[float, float] | None = None
    controller_mode: str = "xml_default"
    use_vel_ff: bool = False
    calibration_path: str | None = None
    brightness_range: tuple[float, float] = (0.92, 1.08)
    # G426 factory spec: max non-denting contact pressure <= 170 kPa (30 N ~ 50 N on ~3 cm^2 pad)
    brace_pad_area_m2: float = 3.0e-4
    max_tank_pressure_kpa: float = 170.0
    max_press_force_limit_n: float = (
        50.0  # Hard 50 N ceiling on front-edge press-hold (<= 167 kPa < 170 kPa!)
    )
    whole_body_peak_force_limit_n: float = (
        60.0  # Hard whole-body peak tank contact force ceiling across ALL links
    )
    soft_top_z_local_m: float = 0.23  # Top surface above 0.23 m allowed ONLY in active front-edge press zone <= 50 N
    max_tank_tilt_limit_deg: float = (
        3.0  # Tank must remain flat on 95 cm stainless table (zero tipping/lifting)
    )
    min_clamped_break_ratio: float = 0.85  # >=85% seam nodes must break under verified dual-jaw clamping (no whacking!)
    min_conveyor_travel_y_m: float = 0.20  # Detached flash must visibly ride >=20 cm along +Y on silver slat conveyor
    takt_time_limit_s: float = 65.0
    single_arm_load_limit_n: float = 75.0  # Cruzr S2 true hardware single-arm max payload (official URDF 80/80/45/45/20/20/20 Nm)
    safety_force_limit_n: float = (
        75.0  # Hard 50 Hz filtered wrist force safety ceiling matching 75 N arm spec
    )
    # Real-factory cell modes (chute slide-down & left-side scrap conveyor belt transport)
    from_chute: bool = False
    enable_conveyor: bool = True
    conveyor_speed_mps: float = 0.38
    tank_spawn: TankSpawnSpec | None = None
    initial_base_se2: tuple[float, float, float] | None = None
    default_table_friction: float | None = None
    torso_work_q: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        default_xml = "feibian/tank_deflash/assets/scene/tank_deflash.xml"
        default_lay = "feibian/tank_deflash/assets/scene/scene_layout.json"
        if self.controller_mode not in ("mit_phase4", "xml_default"):
            raise ValueError(f"Unknown controller mode {self.controller_mode!r}")
        if self.controller_mode == "xml_default" and self.table_friction_range is None:
            self.table_friction_range = (0.22, 0.42)
        if self.gripper_mode == "flexspin_pgi140":
            if self.scene_xml == default_xml:
                self.scene_xml = (
                    "feibian/tank_deflash/assets/scene/tank_deflash_flexspin.xml"
                )
            if self.layout_json == default_lay:
                self.layout_json = (
                    "feibian/tank_deflash/assets/scene/scene_layout_flexspin.json"
                )
        elif self.gripper_mode == "flexspin_250":
            if self.scene_xml == default_xml:
                self.scene_xml = (
                    "feibian/tank_deflash/assets/scene/tank_deflash_flexspin250.xml"
                )
            if self.layout_json == default_lay:
                self.layout_json = (
                    "feibian/tank_deflash/assets/scene/scene_layout_flexspin250.json"
                )
        elif self.gripper_mode == "lpg300_flexspin":
            if self.scene_xml == default_xml:
                self.scene_xml = (
                    "feibian/tank_deflash/assets/scene/tank_deflash_lpg300.xml"
                )
            if self.layout_json == default_lay:
                self.layout_json = (
                    "feibian/tank_deflash/assets/scene/scene_layout_lpg300.json"
                )
        elif self.gripper_mode == "lpg300_latest":
            if self.scene_xml == default_xml:
                self.scene_xml = "feibian/tank_deflash/assets/latest_gripper_scene/tank_deflash_latest_gripper.xml"
            if self.layout_json == default_lay:
                self.layout_json = "feibian/tank_deflash/assets/latest_gripper_scene/scene_layout_latest_gripper.json"
        elif self.gripper_mode == "lpg300_95cm_front":
            if self.scene_xml == default_xml:
                self.scene_xml = "feibian/tank_deflash/assets/scene_95cm_front/tank_deflash_95cm_front.xml"
            if self.layout_json == default_lay:
                self.layout_json = "feibian/tank_deflash/assets/scene_95cm_front/scene_layout_95cm_front.json"
            if self.table_friction_range == (0.22, 0.42):
                self.table_friction_range = (0.11, 0.18)
        elif self.gripper_mode == "lpg300_77cm_front":
            if self.scene_xml == default_xml:
                self.scene_xml = "feibian/tank_deflash/assets/scene_77cm_front/tank_deflash_77cm_front.xml"
            if self.layout_json == default_lay:
                self.layout_json = "feibian/tank_deflash/assets/scene_77cm_front/scene_layout_77cm_front.json"
            if self.table_friction_range == (0.22, 0.42):
                self.table_friction_range = (0.11, 0.18)
        if self.adhesion_momentum_conserving is None:
            self.adhesion_momentum_conserving = self.gripper_mode != "lpg300_latest"


@dataclass
class EpisodeMetrics:
    first_failures_s: dict[str, float] = field(default_factory=dict)
    camera_flash_peak_n: dict[str, float] = field(default_factory=dict)
    gripper_mode: str = "pgc"
    spawn_mode: str = "fixed"
    initial_tank_xy: list[float] = field(default_factory=lambda: [0.0, 0.0])
    initial_tank_yaw_deg: float = 0.0
    effective_pad_area_cm2: float = 3.0
    broken: int = 0
    total: int = 0
    broken_neg_y: int = 0
    total_neg_y: int = 0
    broken_pos_y: int = 0
    total_pos_y: int = 0
    clips_broken: int = 0
    clips_total: int = 0
    clip_zones_broken: int = 0
    clip_zones_total: int = 0
    clip_peak_forces_n: dict = field(default_factory=dict)
    clip_break_times_s: dict = field(default_factory=dict)
    adhesion_level: str = "nominal"
    sticky_seam_spots: int = 0
    sticky_seam_broken: int = 0
    tank_tack_peak_force_n: float = 0.0
    tank_tack_detach_events: int = 0
    pad_tack_peak_force_n: float = 0.0
    pad_release_clean_neg_y: bool = True
    pad_release_clean_pos_y: bool = True
    negx_slit_peak_force_n: float = 0.0
    ear_broken_seam: int = 0
    ear_total_seam: int = 0
    ear_neck_broken: int = 0
    ear_neck_total: int = 0
    ear_premature_break: bool = False
    ear_peak_pull_speed_mps: float = 0.0
    pos_y_max_clamp_span_m: float = 0.0
    pos_y_min_corner_peel_deg: float = 90.0
    pos_y_sheet_tear_impulse_ns: float = 0.0
    pos_y_sheet_torn: bool = False
    thermal_state: str = "warm"
    target_node_break_n: float = 18.0
    peak_seam_node_force: float = 0.0
    peak_peel_wrist_force: float = 0.0
    peak_single_arm_force_n: float = (
        0.0  # Max 50 Hz filtered wrist load across L & R (must stay <= 75 N!)
    )
    peak_arm_torque_util_pct: float = (
        0.0  # Max % of official URDF [80,80,45,45,20,20,20] Nm joint limits
    )
    peak_press_hold_force: float = 0.0
    whole_body_peak_tank_force_n: float = 0.0
    non_hand_tank_contacts: int = 0
    non_hand_peak_force_n: float = 0.0
    non_pad_metal_tank_contacts: int = 0  # Bare metal gripper links contacting 120 C tank (> 3 N -> marring/scratch risk)
    non_pad_metal_peak_force_n: float = 0.0
    robot_conveyor_contacts: int = 0
    robot_conveyor_peak_force_n: float = 0.0
    robot_table_contacts: int = 0
    robot_table_peak_force_n: float = 0.0
    soft_top_hits: int = 0
    detached_flash_tank_contacts: int = (
        0  # Post-peel hot flash contacting tank body -> scrap part (PPT item e!)
    )
    front_edge_pressed_neg_y: bool = (
        False  # Verified front-edge press-hold (<= 50 N / 170 kPa) on neg_y
    )
    front_edge_pressed_pos_y: bool = (
        False  # Verified front-edge press-hold (<= 50 N / 170 kPa) on pos_y
    )
    max_tank_tilt_deg: float = 0.0
    mean_tank_brace_force: float = 0.0
    peak_tank_pressure_kpa: float = 0.0
    mean_tank_pressure_kpa: float = 0.0
    tank_dent_safe: bool = True  # Steady-state sidewall brace/push pressure <= 170 kPa (~30-50 N on 3 cm^2 pad)
    peak_clamp_force: float = 0.0
    peak_rail_pitch_moment_nm: float = (
        0.0  # Live HIWIN MGN9C tandem pitch moment Mp (<= 17.6 N*m, fs>=3x)
    )
    peak_rail_roll_moment_nm: float = (
        0.0  # Live HIWIN MGN9C tandem roll moment Mr (<= 11.8 N*m, fs>=2x)
    )
    rail_moment_safe: bool = True
    dual_jaw_clamped: bool = False
    clamped_break_ratio_neg_y: float = 0.0
    clamped_break_ratio_pos_y: float = 0.0
    unclamped_whack_breaks: int = 0
    conveyor_deposited_neg_y: bool = False
    conveyor_deposited_pos_y: bool = False
    carry_clamped_neg_y: bool = False
    carry_clamped_pos_y: bool = False
    conveyor_travel_neg_y_m: float = 0.0
    conveyor_travel_pos_y_m: float = 0.0
    press_on_thick_zone: bool = False
    side_brace_stabilized: bool = (
        False  # Strictly braced on tank SIDEWALL (never pressing soft top!)
    )
    rotate_on_thick_zone: bool = False
    attachment_active: bool = False  # Strictly False (pure friction only)
    max_flex_bend_m: float = (
        0.0  # Non-rigid out-of-plane deformation proving soft-sheet physics
    )
    tear_duration_neg_y_s: float = (
        0.0  # Progressive zipper peel duration (s) on -Y long skirt
    )
    tear_duration_pos_y_s: float = (
        0.0  # Progressive zipper peel duration (s) on +Y short skirt
    )
    zipper_crack_tip_ratio: float = (
        0.0  # Fraction of seam breaks occurring at an active crack tip
    )
    tank_yaw_delta_deg: float = 0.0
    tank_shift_m: float = 0.0
    cycle_time_s: float = 0.0  # Total elapsed sim time (s) vs 65 s G426 takt time
    takt_time_ok: bool = False
    safety_stop: bool = False
    success: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def progress(self) -> float:
        return 0.0 if self.total == 0 else self.broken / self.total


class _FilamentBackend:
    """Reusable MuJoCo 4.1 Filament PBR offscreen renderer with hidden collision/site groups."""

    def __init__(self, model: mujoco.MjModel, height: int, width: int):
        from mujoco import mjrf
        from mujoco.rendering.filament import model_scene
        from mujoco.rendering.filament import renderer as fl_renderer

        self._mjrf = mjrf
        self._fl_renderer = fl_renderer
        self.model = model
        self.height = height
        self.width = width
        self.ctx = mjrf.Context(mjrf.ContextConfig())
        self.renderer = fl_renderer.Renderer(self.ctx)
        self.ms = model_scene.ModelScene(self.ctx, model, self.renderer.scene("main"))

        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.opt.sitegroup[:] = [0, 0, 0, 0, 0, 0]
        self.ms._renderables.set_options(self.opt)

        self.buf = np.zeros((height, width, 3), dtype=np.uint8)
        self.renderer.target("rgb", self.buf, mjrf.PixelFormat.PIXEL_FORMAT_RGB8)
        self._scn = mujoco.MjvScene(model, maxgeom=1024)
        self._pert = mujoco.MjvPerturb()

    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        self.ms.update(data)
        vcam = mujoco.MjvCamera()
        vcam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cam_id < 0:
            raise ValueError(f"Unknown camera '{camera}'")
        vcam.fixedcamid = cam_id
        mujoco.mjv_updateScene(
            self.model,
            data,
            self.opt,
            self._pert,
            vcam,
            mujoco.mjtCatBit.mjCAT_ALL,
            self._scn,
        )
        glcam = mujoco.mjv_averageCamera(self._scn.camera[0], self._scn.camera[1])
        self.renderer.render(
            [
                self._fl_renderer.View(
                    scene="main",
                    target="rgb",
                    camera=glcam,
                    shadows=True,
                    reflections=True,
                    skybox=True,
                    haze=False,
                    headlight=False,
                    post_processing=True,
                )
            ]
        )
        return self.buf.copy()

    def close(self) -> None:
        self.renderer = None
        self.ms = None
        self.ctx = None


class TankDeflashTask:
    """Stateful MuJoCo environment for deformable SX12 fuel tank deflashing & 180-deg rotation."""

    def __init__(self, cfg: TaskConfig | None = None):
        self.cfg = cfg or TaskConfig()
        repo = Path(__file__).resolve().parents[2]
        self.scene_path = (repo / self.cfg.scene_xml).resolve()
        self.layout_path = (repo / self.cfg.layout_json).resolve()
        self.mit = None
        if self.cfg.controller_mode == "mit_phase4":
            from feibian.tank_deflash.real2sim.mit_controller import StationMIT

            self.mit = StationMIT(self.scene_path, self.cfg.calibration_path)
            self.model, self.data = self.mit.b.model, self.mit.b.data
        else:
            self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
            self.data = mujoco.MjData(self.model)
        self.q_target = np.zeros(14)
        self.dq_target = np.zeros(14)
        self.grip_target = np.ones(2)
        self.locked_base = None
        self.substep_observer = None
        self.action_tick: int | None = None
        self.held_action: np.ndarray | None = None
        self._held_dq_ff: np.ndarray | None = None
        self._vel_ff_prev_q_cmd: np.ndarray | None = None
        self.post_step_observer = None
        self.ft_tare = np.zeros((2, 6))
        self.skill_phase = None
        self.stage_events = []
        self.layout = json.loads(self.layout_path.read_text(encoding="utf-8"))
        self.rng = np.random.default_rng(0)
        self.brightness = 1.0

        self._classic_renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._filament_renderers: dict[tuple[int, int], _FilamentBackend] = {}

        self.tank_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tank")
        self.tank_qadr = int(
            self.model.jnt_qposadr[self.model.body_jntadr[self.tank_body]]
        )
        self.tank_dofadr = int(
            self.model.jnt_dofadr[self.model.body_jntadr[self.tank_body]]
        )

        # Save baseline warm flex elasticity arrays for runtime warm <-> cooled switching
        self._base_flex_stiffness = self.model.flex_stiffness.copy()
        self._base_flex_bending = self.model.flex_bending.copy()

        # Torso articulated joints & actuators
        self.lifter_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in LIFTER_JOINTS
        ]
        self.lifter_qadr = np.array(
            [self.model.jnt_qposadr[j] for j in self.lifter_jids], dtype=int
        )
        self.lifter_dofadr = np.array(
            [self.model.jnt_dofadr[j] for j in self.lifter_jids], dtype=int
        )
        self.lifter_act = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_act")
                for n in LIFTER_JOINTS
            ],
            dtype=int,
        )
        self._lifter_kp = np.maximum(
            self.model.actuator_gainprm[self.lifter_act, 0].copy(), 1.0
        )
        lifter_jnt_rng = self.model.jnt_range[self.lifter_jids].copy()
        self._lifter_ctrl_lo = np.where(
            self.model.actuator_ctrllimited[self.lifter_act],
            self.model.actuator_ctrlrange[self.lifter_act, 0],
            lifter_jnt_rng[:, 0] - 0.10,
        )
        self._lifter_ctrl_hi = np.where(
            self.model.actuator_ctrllimited[self.lifter_act],
            self.model.actuator_ctrlrange[self.lifter_act, 1],
            lifter_jnt_rng[:, 1] + 0.10,
        )
        self._torso_target_q: tuple[np.ndarray, float] | None = None
        self.waist_jid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "waist_yaw_joint"
        )
        self.waist_qadr = int(self.model.jnt_qposadr[self.waist_jid])
        self.waist_act = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "waist_yaw_act")
        )

        # Wheeled mobile base planar joints & actuators
        self.base_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "base_x_joint"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "base_y_joint"),
        ]
        self.base_qadr = np.array(
            [self.model.jnt_qposadr[j] for j in self.base_jids], dtype=int
        )
        self.base_act = np.array(
            [
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "base_x_act"
                ),
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "base_y_act"
                ),
            ],
            dtype=int,
        )
        self.base_yaw_jid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "base_yaw_joint"
        )
        self.has_base_yaw = self.base_yaw_jid >= 0
        self.base_yaw_qadr = (
            int(self.model.jnt_qposadr[self.base_yaw_jid]) if self.has_base_yaw else -1
        )
        self.base_yaw_act = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "base_yaw_act")
            if self.has_base_yaw
            else -1
        )

        self.arm_jids: dict[str, list[int]] = {}
        self.arm_qadr: dict[str, np.ndarray] = {}
        self.arm_dofadr: dict[str, np.ndarray] = {}
        self.arm_act: dict[str, np.ndarray] = {}
        self.arm_limits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.tcp_site: dict[str, int] = {}
        self.palm_site: dict[str, int] = {}
        self.finger_act: dict[str, np.ndarray] = {}
        self.finger_qadr: dict[str, np.ndarray] = {}
        self.finger_dofadr: dict[str, np.ndarray] = {}
        self.ft_force_adr: dict[str, int] = {}
        self.ft_torque_adr: dict[str, int] = {}
        self.ft_site: dict[str, int] = {}

        for side in ("L", "R"):
            jids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{n}")
                for n in ARM_JOINTS
            ]
            self.arm_jids[side] = jids
            self.arm_qadr[side] = np.array(
                [self.model.jnt_qposadr[j] for j in jids], dtype=int
            )
            self.arm_dofadr[side] = np.array(
                [self.model.jnt_dofadr[j] for j in jids], dtype=int
            )
            self.arm_act[side] = np.array(
                [
                    mujoco.mj_name2id(
                        self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{side}_{n}_act"
                    )
                    for n in ARM_JOINTS
                ],
                dtype=int,
            )
            self.arm_limits[side] = (
                np.array([self.model.jnt_range[j][0] for j in jids], dtype=np.float64),
                np.array([self.model.jnt_range[j][1] for j in jids], dtype=np.float64),
            )
            self.tcp_site[side] = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tcp"
            )
            self.palm_site[side] = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_palm_site"
            )
            self.ft_site[side] = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_ft_site"
            )
            f_acts = [
                mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_ACTUATOR,
                    f"{side}_{n.split('_')[0]}_act",
                )
                for n in FINGER_JOINTS
            ]
            f_jids = [int(self.model.actuator_trnid[a][0]) for a in f_acts]
            self.finger_act[side] = np.array(f_acts, dtype=int)
            self.finger_qadr[side] = np.array(
                [self.model.jnt_qposadr[j] for j in f_jids], dtype=int
            )
            self.finger_dofadr[side] = np.array(
                [self.model.jnt_dofadr[j] for j in f_jids], dtype=int
            )

            fsid = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SENSOR, f"{side}_wrist_force"
            )
            tsid = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_SENSOR, f"{side}_wrist_torque"
            )
            self.ft_force_adr[side] = (
                int(self.model.sensor_adr[fsid]) if fsid >= 0 else -1
            )
            self.ft_torque_adr[side] = (
                int(self.model.sensor_adr[tsid]) if tsid >= 0 else -1
            )

        self._ft_subtree_geoms: dict[str, set[int]] = {}
        for side in ("L", "R"):
            sid = self.ft_site[side]
            if sid >= 0:
                root_b = int(self.model.site_bodyid[sid])
                sub_bodies: set[int] = set()
                for b in range(self.model.nbody):
                    cur = b
                    while cur > 0:
                        if cur == root_b:
                            sub_bodies.add(b)
                            break
                        cur = int(self.model.body_parentid[cur])
                self._ft_subtree_geoms[side] = {
                    gi
                    for gi in range(self.model.ngeom)
                    if int(self.model.geom_bodyid[gi]) in sub_bodies
                }
            else:
                self._ft_subtree_geoms[side] = set()
        self._ft_cforce_buf = np.zeros(6, dtype=np.float64)

        self._arm_kp: dict[str, np.ndarray] = {}
        self._arm_kd: dict[str, np.ndarray] = {}
        self._arm_ctrl_lo: dict[str, np.ndarray] = {}
        self._arm_ctrl_hi: dict[str, np.ndarray] = {}
        self._prev_qdes_ff: dict[str, np.ndarray | None] = {"L": None, "R": None}
        self._ff_scratch = mujoco.MjData(self.model)
        self._ff_tau_buf = np.zeros(self.model.nv, dtype=np.float64)
        for side in ("L", "R"):
            acts_s = self.arm_act[side]
            if self.mit is not None:
                sl = slice(0, 7) if side == "L" else slice(7, 14)
                if not np.array_equal(acts_s, self.mit.b.arm_act_id[sl]):
                    raise ValueError(f"Unexpected {side} MIT actuator order {acts_s}")
                self._arm_kp[side] = self.mit.kp[sl]
                self._arm_kd[side] = self.mit.kd[sl]
                self._arm_ctrl_lo[side], self._arm_ctrl_hi[side] = self.arm_limits[side]
                continue
            self._arm_kp[side] = np.maximum(
                self.model.actuator_gainprm[acts_s, 0].copy(), 1.0
            )
            self._arm_kd[side] = np.maximum(
                -self.model.actuator_biasprm[acts_s, 2].copy(), 0.0
            )
            self._arm_ctrl_lo[side] = self.model.actuator_ctrlrange[acts_s, 0].copy()
            self._arm_ctrl_hi[side] = self.model.actuator_ctrlrange[acts_s, 1].copy()

        # Dynamically read jaw stroke limits and gripper profile from compiled MJCF & scene layout
        l_f1_jid = int(self.model.actuator_trnid[self.finger_act["L"][0]][0])
        self.finger_open = float(self.model.jnt_range[l_f1_jid][0])
        self.finger_closed = float(self.model.jnt_range[l_f1_jid][1])
        self.has_flexspin = bool(self.palm_site["L"] >= 0 and self.palm_site["R"] >= 0)
        self.gripper_mode = str(self.layout.get("gripper_mode", self.cfg.gripper_mode))
        self.is_lpg300 = self.gripper_mode in ("lpg300_flexspin", "lpg300_latest")
        self.is_lpg300_latest = self.gripper_mode == "lpg300_latest"
        g_spec = self.layout.get("gripper_meta", {}).get("spec", {})
        g_jaw = self.layout.get("gripper_meta", {}).get("jaw", {})
        self.idle_spin_opening = 0.0 if self.has_flexspin else self.finger_closed
        self.rail_lever_arm_m = max(
            0.03,
            float(g_jaw.get("tcp_z", 0.165))
            - float(g_spec.get("z_rail_center", 0.1045)),
        )
        self.rail_mp_allow_nm = float(g_spec.get("rail_mp_allow_nm", 17.6))
        self.rail_mr_allow_nm = float(g_spec.get("rail_mr_allow_nm", 11.8))
        self.effective_pad_area_m2 = float(
            self.layout.get("gripper_meta", {}).get(
                "palm_area_effective_m2", self.cfg.brace_pad_area_m2
            )
        )

        # Flex flash indexing & breakable seam <connect> equalities for both sides
        self.flex_sides: dict[str, dict] = self.layout["flex_sides"]
        self.thick_zones: dict[str, dict] = self.layout["thick_zones"]
        self.front_edge_press_zones: dict[str, dict] = self.layout.get(
            "front_edge_press_zones", {}
        )
        # Tank surface KD-tree in tank-local frame for fast post-peel detached-flash scrap contact auditing (PPT item e)
        tank_vis_path = self.scene_path.parent.parent / "tank" / "tank_body.obj"
        if tank_vis_path.exists():
            _tm = trimesh.load(str(tank_vis_path), force="mesh")
            _pts, _ = trimesh.sample.sample_surface(_tm, 24_000, seed=7)
            self._tank_surface_tree: cKDTree | None = cKDTree(_pts)
        else:
            self._tank_surface_tree = None
        self.flex_id: dict[str, int] = {}
        self.flex_vert_offset: dict[str, int] = {}
        self.flex_vert_count: dict[str, int] = {}
        self.flex_body_ids: dict[str, list[int]] = {}
        self.flex_qadrs: dict[str, list[int]] = {}
        self.flex_dofadrs: dict[str, list[int]] = {}
        self.seam_eqs: dict[str, list[int]] = {}
        self.seam_col_indices: dict[str, list[int]] = {}
        self.seam_zones: dict[str, list[str]] = {}
        self.clip_eq_meta: dict[int, dict] = {}
        self.clip_eq_ids: list[int] = []
        self.clip_boss_infos: list[dict] = []
        self.bolster_infos: list[dict] = []
        self._rear_conv_geom = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "rear_conveyor_belt"
        )

        # Optional +X pre-notched fragile ear sub-flex on -Y side
        self.has_neg_y_ear: bool = False
        self.ear_meta: dict | None = None
        self.ear_flex_id: int = -1
        self.ear_vert_offset: int = 0
        self.ear_vert_count: int = 0
        self.ear_body_ids: list[int] = []
        self.ear_qadrs: list[int] = []
        self.ear_dofadrs: list[int] = []
        self.ear_seam_eqs: list[int] = []
        self.ear_neck_eqs: list[int] = []

        clip_name_to_eq: dict[str, int] = {}
        for side_name, fmeta in self.flex_sides.items():
            fname = fmeta["name"]
            fid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_FLEX, fname)
            if fid < 0:
                raise RuntimeError(f"Flex '{fname}' missing from compiled MJCF")
            self.flex_id[side_name] = fid
            self.flex_vert_offset[side_name] = int(self.model.flex_vertadr[fid])
            self.flex_vert_count[side_name] = int(self.model.flex_vertnum[fid])
            bids = [
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, f"{fname}_{vid}"
                )
                for vid in range(self.flex_vert_count[side_name])
            ]
            self.flex_body_ids[side_name] = bids
            self.flex_qadrs[side_name] = [
                int(self.model.jnt_qposadr[self.model.body_jntadr[b]]) for b in bids
            ]
            self.flex_dofadrs[side_name] = [
                int(self.model.jnt_dofadr[self.model.body_jntadr[b]]) for b in bids
            ]
            self.seam_eqs[side_name] = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, ename)
                for ename in fmeta["seam_eq_names"]
            ]
            self.seam_col_indices[side_name] = [
                int(c)
                for c in fmeta.get(
                    "seam_col_indices", list(range(len(self.seam_eqs[side_name])))
                )
            ]
            self.seam_zones[side_name] = list(
                fmeta.get("seam_zones", [""] * len(self.seam_eqs[side_name]))
            )

            for bol in fmeta.get("bolsters", []):
                bol_bid = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, str(bol["body_name"])
                )
                if bol_bid >= 0:
                    self.bolster_infos.append(
                        {
                            "name": str(bol["name"]),
                            "body_id": bol_bid,
                            "qadr": int(
                                self.model.jnt_qposadr[self.model.body_jntadr[bol_bid]]
                            ),
                            "pos_in_tank": np.asarray(
                                bol["pos_in_tank"], dtype=np.float64
                            ),
                        }
                    )

            for c in fmeta.get("clips", []):
                eq_id = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_EQUALITY, str(c["eq_name"])
                )
                if eq_id < 0:
                    continue
                boss_bid = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, str(c["boss_body_name"])
                )
                boss_qadr = (
                    int(self.model.jnt_qposadr[self.model.body_jntadr[boss_bid]])
                    if boss_bid >= 0
                    else -1
                )
                boss_dofadr = (
                    int(self.model.jnt_dofadr[self.model.body_jntadr[boss_bid]])
                    if boss_bid >= 0
                    else -1
                )
                cname = str(c["name"])
                clip_name_to_eq[cname] = eq_id
                f_nrm = np.asarray(
                    c.get("flange_normal_in_tank", [0.0, 0.0, 1.0]), dtype=np.float64
                )
                f_nrm /= max(float(np.linalg.norm(f_nrm)), 1e-9)
                out_d = np.asarray(
                    c.get("outward_dir_in_tank", [0.0, -1.0, 0.0]), dtype=np.float64
                )
                out_d /= max(float(np.linalg.norm(out_d)), 1e-9)
                cinfo = {
                    "name": cname,
                    "side": side_name,
                    "zone": str(c.get("zone", "")),
                    "eq_id": eq_id,
                    "pos_in_tank": np.asarray(c["pos_in_tank"], dtype=np.float64),
                    "boss_pos_in_tank": np.asarray(
                        c["boss_pos_in_tank"], dtype=np.float64
                    ),
                    "flange_normal_local": f_nrm,
                    "outward_dir_local": out_d,
                    "paired_clip_name": c.get("paired_clip_name"),
                    "paired_clip_eq_id": None,
                    "boss_body_id": boss_bid,
                    "boss_qadr": boss_qadr,
                    "boss_dofadr": boss_dofadr,
                }
                self.clip_eq_meta[eq_id] = cinfo
                self.clip_eq_ids.append(eq_id)
                if boss_bid >= 0:
                    self.clip_boss_infos.append(cinfo)

            if side_name == "neg_y" and fmeta.get("sub_flex_ear"):
                em = fmeta["sub_flex_ear"]
                efid = mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_FLEX, str(em["name"])
                )
                if efid >= 0:
                    self.has_neg_y_ear = True
                    self.ear_meta = em
                    self.ear_flex_id = efid
                    self.ear_vert_offset = int(self.model.flex_vertadr[efid])
                    self.ear_vert_count = int(self.model.flex_vertnum[efid])
                    ebids = [
                        mujoco.mj_name2id(
                            self.model,
                            mujoco.mjtObj.mjOBJ_BODY,
                            f"{em['name']}_{vid}",
                        )
                        for vid in range(self.ear_vert_count)
                    ]
                    self.ear_body_ids = ebids
                    self.ear_qadrs = [
                        int(self.model.jnt_qposadr[self.model.body_jntadr[b]])
                        for b in ebids
                    ]
                    self.ear_dofadrs = [
                        int(self.model.jnt_dofadr[self.model.body_jntadr[b]])
                        for b in ebids
                    ]
                    self.ear_seam_eqs = [
                        mujoco.mj_name2id(
                            self.model, mujoco.mjtObj.mjOBJ_EQUALITY, ename
                        )
                        for ename in em["seam_eq_names"]
                    ]
                    self.ear_neck_eqs = [
                        mujoco.mj_name2id(
                            self.model, mujoco.mjtObj.mjOBJ_EQUALITY, nname
                        )
                        for nname in em["neck_eq_names"]
                    ]

        for cinfo in self.clip_eq_meta.values():
            pname = cinfo.get("paired_clip_name")
            if pname and pname in clip_name_to_eq:
                cinfo["paired_clip_eq_id"] = clip_name_to_eq[pname]

        # Group clips into physical zones (front_apron: 1 stud; neg_x_clip_arm: twin 2-stud pair -> 2 zones, 3 studs)
        self._clip_zone_eqs: dict[str, list[int]] = {}
        for eq_id, cinfo in self.clip_eq_meta.items():
            zname = str(cinfo.get("zone") or cinfo["name"])
            self._clip_zone_eqs.setdefault(zname, []).append(eq_id)

        # -X pre-slit bridge vertex pairs across col 9 <-> col 10 (rows 1..4) for tension auditing
        self._negx_slit_pairs: list[tuple[int, int, float]] = []
        if "neg_y" in self.flex_sides:
            f_ny = self.flex_sides["neg_y"]
            nu_ny, nv_ny = int(f_ny["nu"]), int(f_ny["nv"])
            v_ny = np.asarray(f_ny["vertices_in_tank"], dtype=np.float64).reshape(
                nv_ny, nu_ny, 3
            )
            bids_ny = self.flex_body_ids["neg_y"]
            if nu_ny > 10 and nv_ny >= 5:
                for r_i in range(1, min(5, nv_ny)):
                    b0 = bids_ny[r_i * nu_ny + 9]
                    b1 = bids_ny[r_i * nu_ny + 10]
                    d0 = float(np.linalg.norm(v_ny[r_i, 10] - v_ny[r_i, 9]))
                    self._negx_slit_pairs.append((b0, b1, d0))

        # Adhesion runtime state (tank-wall tack & gripper-pad release tack via momentum-conserving xfrc_applied)
        self._tcp_body_id: dict[str, int] = {
            side: int(self.model.site_bodyid[self.tcp_site[side]])
            for side in ("L", "R")
        }
        self._adhesion_xfrc_bodies: list[int] = []
        self._adhesion_active: bool = False
        self._adhesion_substep: int = 0
        self._episode_randomize: bool = False
        self._sticky_seam_eqs: set[int] = set()
        self._tank_tack_active: dict[str, np.ndarray] = {
            s: np.zeros(self.flex_vert_count[s], dtype=bool) for s in self.flex_sides
        }
        self._tank_tack_peak_force_n: float = 0.0
        self._tank_tack_detach_events: int = 0
        self._pad_tack_peak_force_n: float = 0.0
        self._pad_release_clean: dict[str, bool] = {"neg_y": True, "pos_y": True}
        self._negx_slit_peak_force_n: float = 0.0
        self._pad_tack_state: dict[tuple[str, str], dict] = {}
        self._init_pad_tack_state()
        self._last_clamp_map: dict[tuple[str, str], tuple[bool, float]] | None = None

        self.seam_eqs_all = (
            self.seam_eqs["neg_y"] + self.ear_seam_eqs + self.seam_eqs["pos_y"]
        )
        if self.cfg.primary_side == "both":
            self.primary_eqs = list(self.seam_eqs_all)
        elif self.cfg.primary_side == "neg_y":
            self.primary_eqs = list(self.seam_eqs["neg_y"] + self.ear_seam_eqs)
        else:
            self.primary_eqs = list(self.seam_eqs[self.cfg.primary_side])

        self.eq_break_force = np.full(self.model.neq, np.inf, dtype=np.float64)
        self.eq_break_stretch = np.full(self.model.neq, np.inf, dtype=np.float64)
        self.eq_fracture_impulse = np.full(self.model.neq, np.inf, dtype=np.float64)
        self.seam_damage = np.zeros(self.model.neq, dtype=np.float64)
        self._seam_break_times: dict[str, list[float]] = {"neg_y": [], "pos_y": []}
        self._clip_peak_forces: dict[str, float] = {
            c["name"]: 0.0 for c in self.clip_eq_meta.values()
        }
        self._clip_break_times: dict[str, float] = {}
        self._ear_premature_break: bool = False
        self._ear_pull_speed_mps: float = 0.0
        self._ear_peak_pull_speed_mps: float = 0.0
        self._zipper_tip_breaks: int = 0

        # Build spatially-zoned semi-rigid base elasticity arrays (thin 2 mm inner hinge vs 18-28 mm outer tray!)
        self._init_zoned_flex_elasticity()
        self._zipper_total_breaks: int = 0

        # Precompute contact geom sets for pure-friction clamp, hand brace, and WHOLE-BODY tank safety auditing
        self.finger_geom_ids: dict[str, tuple[set[int], set[int]]] = {}
        self.hand_geom_ids: dict[str, set[int]] = {}
        all_hand_geoms: set[int] = set()
        for side in ("L", "R"):
            b1 = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_finger1_link"
            )
            b2 = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_finger2_link"
            )
            bp = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_pgc_base_link"
            )
            g1 = {
                gi
                for gi in range(self.model.ngeom)
                if self.model.geom_bodyid[gi] == b1 and self.model.geom_contype[gi] > 0
            }
            g2 = {
                gi
                for gi in range(self.model.ngeom)
                if self.model.geom_bodyid[gi] == b2 and self.model.geom_contype[gi] > 0
            }
            gp = {
                gi
                for gi in range(self.model.ngeom)
                if self.model.geom_bodyid[gi] == bp and self.model.geom_contype[gi] > 0
            }
            self.finger_geom_ids[side] = (g1, g2)
            self.hand_geom_ids[side] = g1 | g2 | gp
            all_hand_geoms |= self.hand_geom_ids[side]

        # Classify non-marring compliant polymer/elastomer hand pads vs bare exposed metal links
        self.soft_pad_geom_ids: set[int] = set()
        for gi in all_hand_geoms:
            gn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
            if any(
                k in gn
                for k in (
                    "palm_pad",
                    "nose_bumper",
                    "dorsal_bumper",
                    "side_bumper",
                    "cheek_",
                    "spatula",
                    "wave_rib",
                    "fkm_liner",
                    "_silicone_",
                )
            ):
                self.soft_pad_geom_ids.add(gi)
        self.metal_hand_geom_ids: set[int] = all_hand_geoms - self.soft_pad_geom_ids

        self._camera_geoms = {
            gi: self.model.geom(gi).name
            for gi in all_hand_geoms
            if "_cam_" in self.model.geom(gi).name
        }
        self.robot_all_geom_ids: dict[int, str] = {}
        self.robot_non_hand_geom_ids: dict[int, str] = {}
        self.arm_all_geom_ids: dict[str, list[int]] = {"L": [], "R": []}
        self.body_non_arm_geom_ids: list[int] = []
        for gi in range(self.model.ngeom):
            if self.model.geom_contype[gi] <= 0:
                continue
            bn = (
                mujoco.mj_id2name(
                    self.model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    int(self.model.geom_bodyid[gi]),
                )
                or ""
            )
            if any(
                bn.startswith(p)
                for p in ("L_", "R_", "torso", "base", "lifter", "waist", "head")
            ):
                self.robot_all_geom_ids[gi] = bn
                if gi not in all_hand_geoms:
                    self.robot_non_hand_geom_ids[gi] = bn
                if bn.startswith("L_"):
                    self.arm_all_geom_ids["L"].append(gi)
                elif bn.startswith("R_"):
                    self.arm_all_geom_ids["R"].append(gi)
                else:
                    self.body_non_arm_geom_ids.append(gi)

        self._fid_to_side: dict[int, str] = {
            fid: sname for sname, fid in self.flex_id.items()
        }
        if self.has_neg_y_ear and self.ear_flex_id >= 0:
            self._fid_to_side[self.ear_flex_id] = "neg_y"
        self._base_flex_conaffinity = self.model.flex_conaffinity.copy()
        self._flex_tank_col_enabled: dict[str, bool] = {"neg_y": False, "pos_y": False}
        self._cforce_buf = np.zeros(6, dtype=np.float64)
        self._arm_force_lim = {
            side: np.maximum(
                np.abs(self.model.actuator_forcerange[self.arm_act[side], 1]), 1e-6
            )
            for side in ("L", "R")
        }

        self.tank_geom_ids = {
            gi
            for gi in range(self.model.ngeom)
            if self.model.geom_bodyid[gi] == self.tank_body
            and self.model.geom_contype[gi] > 0
        }
        self.conveyor_geom_ids: dict[int, str] = {}
        self.table_geom_ids: dict[int, str] = {}
        for gi in range(self.model.ngeom):
            if self.model.geom_contype[gi] <= 0:
                continue
            gn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
            if gn == "rear_conveyor_belt" or gn.startswith("left_conv_"):
                self.conveyor_geom_ids[gi] = gn
            elif gn.startswith("table_"):
                self.table_geom_ids[gi] = gn

        # Precomputed NumPy lookup tables for 500 Hz substep hooks
        self._seam_eq_arr: dict[str, np.ndarray] = {
            s: np.asarray(eqs, dtype=np.int32) for s, eqs in self.seam_eqs.items()
        }
        self._ear_seam_eq_arr: np.ndarray = np.asarray(
            self.ear_seam_eqs, dtype=np.int32
        )
        self._front_apron_idxs: dict[str, list[int]] = {
            s: [
                i
                for i, z in enumerate(self.seam_zones.get(s, []))
                if z == "front_apron"
            ]
            for s in self.seam_eqs
        }
        self._flex_body_arr: dict[str, np.ndarray] = {
            s: np.asarray(bids, dtype=np.int32)
            for s, bids in self.flex_body_ids.items()
        }
        self._flex_dof_idx: dict[str, np.ndarray] = {
            s: np.asarray(dofs, dtype=np.int32)[:, None]
            + np.arange(3, dtype=np.int32)[None, :]
            for s, dofs in self.flex_dofadrs.items()
        }
        if self.has_neg_y_ear and self.ear_dofadrs:
            self._ear_dof_idx: np.ndarray = (
                np.asarray(self.ear_dofadrs, dtype=np.int32)[:, None]
                + np.arange(3, dtype=np.int32)[None, :]
            )
            lip_vids = self.ear_meta["lip_vertex_indices"] if self.ear_meta else []
            self._ear_lip_body_arr: np.ndarray = np.asarray(
                [self.ear_body_ids[v] for v in lip_vids], dtype=np.int32
            )
            self._ear_lip_dof_idx: np.ndarray = (
                np.asarray([self.ear_dofadrs[v] for v in lip_vids], dtype=np.int32)[
                    :, None
                ]
                + np.arange(3, dtype=np.int32)[None, :]
            )
        else:
            self._ear_dof_idx = np.empty((0, 3), dtype=np.int32)
            self._ear_lip_body_arr = np.empty((0,), dtype=np.int32)
            self._ear_lip_dof_idx = np.empty((0, 3), dtype=np.int32)

        _conv_raw = self.layout.get("left_conveyor") or self.layout.get("rear_conveyor")
        if _conv_raw:
            _cx0, _cx1 = float(_conv_raw["x_range"][0]), float(_conv_raw["x_range"][1])
            _cy0, _cy1 = float(_conv_raw["y_range"][0]), float(_conv_raw["y_range"][1])
            self._conv_cfg_cached: (
                tuple[float, float, float, float, float, float, float, np.ndarray]
                | None
            ) = (
                _cx0,
                _cx1,
                _cy0,
                _cy1,
                0.5 * (_cy0 + _cy1),
                float(_conv_raw["z_mid"]),
                float(np.tan(np.deg2rad(_conv_raw["slope_deg"]))),
                np.asarray(_conv_raw["belt_dir"], dtype=np.float64)
                * float(self.cfg.conveyor_speed_mps),
            )
        else:
            self._conv_cfg_cached = None

        _ng_pad = int(self.model.ngeom) + 1
        self._gmask_robot_all = np.zeros(_ng_pad, dtype=bool)
        for _gi in self.robot_all_geom_ids:
            self._gmask_robot_all[_gi] = True

        # Forensic clamped-break, clamped-carry, front-edge press & detached-scrap state
        self._last_clamped_time: dict[str, float] = {"neg_y": -1e9, "pos_y": -1e9}
        self._pos_y_max_clamp_span_m: float = 0.0
        self._pos_y_min_corner_peel_deg: float = 90.0
        self._pos_y_sheet_tear_damage: float = 0.0
        self._pos_y_sheet_tear_peak_ns: float = 0.0
        self._pos_y_sheet_torn: bool = False
        self._clamped_breaks: dict[str, int] = {"neg_y": 0, "pos_y": 0}
        self._unclamped_breaks: dict[str, int] = {"neg_y": 0, "pos_y": 0}
        self._conv_y_start: dict[str, float | None] = {"neg_y": None, "pos_y": None}
        self._conv_y_max: dict[str, float | None] = {"neg_y": None, "pos_y": None}
        self._carry_clamped_release: dict[str, bool] = {"neg_y": False, "pos_y": False}
        self._detach_time: dict[str, float | None] = {"neg_y": None, "pos_y": None}
        self._active_front_press: tuple[str, str] | None = (
            None  # (press_arm, flash_side) when front-edge press is active
        )
        self._front_edge_pressed: dict[str, bool] = {"neg_y": False, "pos_y": False}
        self._wb_peak_fn_step: float = 0.0
        self._wb_non_hand_fn_step: float = 0.0
        self._wb_metal_hand_fn_step: float = 0.0
        self._wb_conv_fn_step: float = 0.0
        self._wb_table_fn_step: float = 0.0
        self._wb_soft_top_step: bool = False
        self._wb_tilt_deg_step: float = 0.0
        self._arm_torque_util_step: float = 0.0
        self._base_yaw_min: float = 0.0
        self._base_yaw_max: float = 0.0

        # Nominal poses
        mujoco.mj_forward(self.model, self.data)
        self.tank_pose0 = self.data.xpos[self.tank_body].copy()
        self.tank_quat0 = self.data.xquat[self.tank_body].copy()
        self.seam_ref_in_tank = [
            self._seam_offset_in_tank(eq) for eq in range(self.model.neq)
        ]

        # Balanced forward torso stance (or layout-calibrated crouched stance for lower workbenches).
        raw_torso_q = (
            self.cfg.torso_work_q
            if self.cfg.torso_work_q is not None
            else self.layout.get("torso_work_q", (-0.42, 0.38, 0.04))
        )
        self.torso_work_q = np.array(raw_torso_q, dtype=np.float64)
        self.table_z = float(self.layout["table_height"])
        self.dz_table = float(self.table_z - 0.817)
        sh_bid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "L_shoulder_pitch_link"
        )
        if sh_bid >= 0:
            self._ff_scratch.qpos[:] = 0.0
            self._ff_scratch.qpos[self.lifter_qadr] = (-0.42, 0.38, 0.04)
            mujoco.mj_kinematics(self.model, self._ff_scratch)
            sh_ref = self._ff_scratch.xpos[sh_bid].copy()
            self._ff_scratch.qpos[:] = 0.0
            self._ff_scratch.qpos[self.lifter_qadr] = self.torso_work_q
            mujoco.mj_kinematics(self.model, self._ff_scratch)
            sh_cur = self._ff_scratch.xpos[sh_bid].copy()
            self.torso_sh_x_offset = float(sh_cur[0] - sh_ref[0])
            self.torso_sh_z = float(sh_cur[2])
        else:
            self.torso_sh_x_offset = 0.0
            self.torso_sh_z = 1.24645
        raw_base = (
            self.cfg.initial_base_se2
            if self.cfg.initial_base_se2 is not None
            else self.layout.get("initial_base_se2", (0.0, 0.0, 0.0))
        )
        self.initial_base_se2 = (
            float(raw_base[0]),
            float(raw_base[1]),
            float(raw_base[2]),
        )
        self.default_table_friction = float(
            self.cfg.default_table_friction
            if self.cfg.default_table_friction is not None
            else self.mit.params.table_friction[0]
            if self.mit is not None and self.mit.params.table_friction
            else self.layout.get("default_table_friction", 0.30)
        )
        self.ergo_seed = {
            "L": np.array(
                [0.520, -0.902, 0.502, -1.236, -2.592, -1.393, 0.324], dtype=np.float64
            ),
            "R": np.array(
                [-0.368, -0.963, -0.251, -1.255, -0.478, -1.318, -0.105],
                dtype=np.float64,
            ),
        }
        self.home_q = self._solve_home()
        d_home = mujoco.MjData(self.model)
        d_home.qpos[self.base_qadr] = self.initial_base_se2[:2]
        if self.has_base_yaw:
            d_home.qpos[self.base_yaw_qadr] = self.initial_base_se2[2]
        d_home.qpos[self.lifter_qadr] = self.torso_work_q
        d_home.qpos[self.waist_qadr] = 0.0
        for side in ("L", "R"):
            d_home.qpos[self.arm_qadr[side]] = self.home_q[side]
            d_home.qpos[self.finger_qadr[side]] = self.finger_open
        mujoco.mj_forward(self.model, d_home)
        self.spawn_geometry = WorkbenchSpawnGeometry.from_model_and_layout(
            self.model,
            self.layout,
            self.tank_pose0,
            self.tank_quat0,
            robot_data=d_home,
        )
        self.last_spawn_pose: SpawnedTankPose | None = None
        self.episode_tank_xy = self.tank_pose0[:2].copy()
        self.episode_yaw0 = self.tank_yaw()
        self._last_yaw = self.episode_yaw0
        self._unwrapped_yaw_delta = 0.0
        byaw0 = self.base_yaw()
        self._base_yaw_min = byaw0
        self._base_yaw_max = byaw0
        self.episode_node_break = float(np.mean(self.cfg.warm_node_break_range))
        self.episode_thermal_state = self.cfg.thermal_state
        self._filtered_wrench = {
            "L": np.zeros(6, dtype=np.float64),
            "R": np.zeros(6, dtype=np.float64),
        }
        self._filtered_tank_fn = {"L": 0.0, "R": 0.0}
        self._tank_contact_fn_sum = 0.0
        self._tank_contact_steps = 0
        self._prev_qdes_ff = {"L": None, "R": None}
        self.metrics = self._make_empty_metrics()

    def _make_empty_metrics(self) -> EpisodeMetrics:
        sp = self.last_spawn_pose
        if sp is not None:
            spawn_mode = sp.mode.value
            init_xy = [round(float(sp.pos[0]), 4), round(float(sp.pos[1]), 4)]
            init_yaw_deg = round(float(np.rad2deg(sp.yaw_rad)), 2)
        else:
            spawn_mode = TankSpawnMode.FIXED.value
            init_xy = [
                round(float(self.episode_tank_xy[0]), 4),
                round(float(self.episode_tank_xy[1]), 4),
            ]
            init_yaw_deg = round(float(np.rad2deg(self.episode_yaw0)), 2)
        return EpisodeMetrics(
            gripper_mode=self.gripper_mode,
            spawn_mode=spawn_mode,
            initial_tank_xy=init_xy,
            initial_tank_yaw_deg=init_yaw_deg,
            effective_pad_area_cm2=round(self.effective_pad_area_m2 * 1.0e4, 1),
            total=len(self.primary_eqs),
            total_neg_y=len(self.seam_eqs["neg_y"]) + len(self.ear_seam_eqs),
            total_pos_y=len(self.seam_eqs["pos_y"]),
            clips_total=len(self.clip_eq_ids),
            clip_zones_total=len(self._clip_zone_eqs),
            clip_peak_forces_n={c["name"]: 0.0 for c in self.clip_eq_meta.values()},
            clip_break_times_s={},
            adhesion_level=str(self.cfg.adhesion_level),
            sticky_seam_spots=len(self._sticky_seam_eqs),
            pad_release_clean_neg_y=True,
            pad_release_clean_pos_y=True,
            ear_total_seam=len(self.ear_seam_eqs),
            ear_neck_total=len(self.ear_neck_eqs),
            ear_premature_break=False,
            thermal_state=self.episode_thermal_state,
            target_node_break_n=round(self.episode_node_break, 2),
        )

    def __enter__(self) -> TankDeflashTask:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        for r in self._classic_renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._classic_renderers.clear()
        for r in self._filament_renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._filament_renderers.clear()

    # ------------------------------------------------------------------ maths
    @staticmethod
    def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(
            out, np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        )
        return out

    @staticmethod
    def _pos_in_frame(p_frame, q_frame, p) -> np.ndarray:
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, np.asarray(q_frame, dtype=np.float64))
        return rot.reshape(3, 3).T @ (np.asarray(p) - np.asarray(p_frame))

    def _seam_offset_in_tank(self, eq_id: int) -> np.ndarray:
        b1 = int(self.model.eq_obj1id[eq_id])
        b2 = int(self.model.eq_obj2id[eq_id])
        return self.data.xmat[b2].reshape(3, 3).T @ (
            self.data.xpos[b1] - self.data.xpos[b2]
        )

    def tank_rotmat(self) -> np.ndarray:
        return self.data.xmat[self.tank_body].reshape(3, 3).copy()

    def tank_yaw(self) -> float:
        R = self.tank_rotmat()
        return float(np.arctan2(R[1, 0], R[0, 0]))

    # ------------------------------------ thick-zone & live flexible geometry helpers
    def thick_zone_world(
        self, zone_name: str
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Current world ``(top_center, upward_normal, thickness_m, safe_radius_m)`` of a thick zone."""
        z = self.thick_zones[zone_name]
        R = self.tank_rotmat()
        p_world = self.data.xpos[self.tank_body] + R @ np.asarray(
            z["pos_in_tank"], dtype=np.float64
        )
        n_world = R @ np.asarray(z["normal_in_tank"], dtype=np.float64)
        n_world /= max(np.linalg.norm(n_world), 1e-9)
        return p_world, n_world, float(z["thickness_m"]), float(z["safe_radius_m"])

    def front_edge_press_world(
        self, flash_side: str
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        """Current world ``(press_point, upward_normal, zone_meta)`` for the verified front-edge press zone."""
        zkey = f"{flash_side}_front_edge"
        z = self.front_edge_press_zones[zkey]
        R = self.tank_rotmat()
        p_world = self.data.xpos[self.tank_body] + R @ np.asarray(
            z["pos_in_tank"], dtype=np.float64
        )
        n_world = R @ np.asarray(z["normal_in_tank"], dtype=np.float64)
        n_world /= max(np.linalg.norm(n_world), 1e-9)
        return p_world, n_world, z

    def set_active_front_press(
        self, press_arm: str | None, flash_side: str | None
    ) -> None:
        """Enable/disable zone-aware front-edge pressing (still strictly capped at <= 50 N / 170 kPa!)."""
        if press_arm is None or flash_side is None:
            self._active_front_press = None
        else:
            self._active_front_press = (press_arm, flash_side)

    def flex_vertices_world(self, side_name: str) -> np.ndarray:
        """Current ``(N, 3)`` world coordinates of all vertices on ``side_name`` flexible flash."""
        adr = self.flex_vert_offset[side_name]
        cnt = self.flex_vert_count[side_name]
        return self.data.flexvert_xpos[adr : adr + cnt].copy()

    def ear_vertices_world(self) -> np.ndarray:
        """Current ``(N, 3)`` world coordinates of the ``+X`` fragile ear sub-flex on ``neg_y``."""
        if not self.has_neg_y_ear:
            return np.zeros((0, 3), dtype=np.float64)
        adr = self.ear_vert_offset
        cnt = self.ear_vert_count
        return self.data.flexvert_xpos[adr : adr + cnt].copy()

    def flex_lip_world(
        self, side_name: str, col_idx: int = -1
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Live world ``(lip_pos, outward_world, peel_tangent)`` for an outer-lip flex vertex."""
        fmeta = self.flex_sides[side_name]
        lip_ids = fmeta["lip_vertex_indices"]
        verts = self.flex_vertices_world(side_name)
        lip_pos = verts[lip_ids[col_idx]].copy()

        R = self.tank_rotmat()
        out_local = np.asarray(fmeta["outward_dir_in_tank"], dtype=np.float64)
        out_world = R @ out_local
        out_world[2] = 0.0
        out_world /= max(np.linalg.norm(out_world), 1e-9)

        # Tangent runs from lip[col_idx] toward the opposite corner along the apron width
        p_first = verts[lip_ids[0]]
        p_last = verts[lip_ids[-1]]
        tan = (
            (p_first - p_last)
            if col_idx < 0 or col_idx >= len(lip_ids) // 2
            else (p_last - p_first)
        )
        tan[2] = 0.0
        tan /= max(np.linalg.norm(tan), 1e-9)
        return lip_pos, out_world, tan

    def flex_bend_deviation(self, side_name: str) -> float:
        """Max non-rigid out-of-plane bending/curling deviation (m) of the flexible flash sheet."""
        pts = self.flex_vertices_world(side_name)
        centered = pts - pts.mean(axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        normal = vh[-1]
        return float(np.max(np.abs(centered @ normal)))

    def _solve_home(self) -> dict[str, np.ndarray]:
        """Natural elbow-down ready posture with slight forward torso lean over the stainless table."""
        self.data.qpos[self.lifter_qadr] = self.torso_work_q
        self.data.qpos[self.waist_qadr] = 0.0
        self.data.qpos[self.arm_qadr["L"]] = np.clip(
            self.ergo_seed["L"], *self.arm_limits["L"]
        )
        self.data.qpos[self.arm_qadr["R"]] = np.clip(
            self.ergo_seed["R"], *self.arm_limits["R"]
        )
        mujoco.mj_forward(self.model, self.data)

        rot_l = tool_rot((0.85, -0.45, -0.12), (0.0, 0.0, 1.0))
        # On lpg300_latest, R mirrors L (pad on +Y_pgc), so +Y_pgc = -Z_w puts R's red pad down, camera outward, hooks inward.
        rot_r = tool_rot(
            (0.85, 0.45, -0.12), (0.0, 0.0, -1.0 if self.is_lpg300_latest else 1.0)
        )
        hz = self.z_above_table(0.28)
        hx = 0.36 + self.torso_sh_x_offset
        home_l = self.ik(
            "L",
            np.array([hx, 0.36, hz]),
            rot_l,
            iters=220,
            rot_weight=0.70,
            null_weight=0.06,
            q_ref=self.ergo_seed["L"],
        )
        home_r = self.ik(
            "R",
            np.array([hx, -0.36, hz]),
            rot_r,
            iters=220,
            rot_weight=0.70,
            null_weight=0.06,
            q_ref=self.ergo_seed["R"],
        )
        return {"L": home_l, "R": home_r}

    def _init_zoned_flex_elasticity(self) -> None:
        """Apply spatially-zoned flexural/membrane multipliers (supple inner hinge vs semi-rigid outer shell)."""
        stiff = self._base_flex_stiffness.copy()
        bend = self._base_flex_bending.copy()

        specs: list[tuple[int, int, int, list[str]]] = []
        for side_name, fmeta in self.flex_sides.items():
            specs.append(
                (
                    self.flex_id[side_name],
                    int(fmeta["nu"]),
                    int(fmeta["nv"]),
                    list(fmeta.get("row_zones", [])),
                )
            )
        if self.has_neg_y_ear and self.ear_meta is not None:
            specs.append(
                (
                    self.ear_flex_id,
                    int(self.ear_meta["nu"]),
                    int(self.ear_meta["nv"]),
                    list(self.ear_meta.get("row_zones", [])),
                )
            )

        s_outer = float(self.cfg.outer_shell_stiffness_mult)
        b_outer = float(self.cfg.outer_shell_bending_mult)
        s_tail = float(self.cfg.parison_tail_stiffness_mult)
        b_tail = float(self.cfg.parison_tail_bending_mult)

        def _row_mult(row: int, nv: int, rzones: list[str]) -> tuple[float, float]:
            rz = rzones[row] if row < len(rzones) else ""
            if rz in ("seam", "hinge") or row <= 1:
                return 1.0, 1.0
            if rz == "parison_tail" or (nv >= 7 and row == nv - 1):
                return s_tail, b_tail
            return s_outer, b_outer

        for fid, nu, nv, rzones in specs:
            eadr = int(self.model.flex_elemadr[fid])
            enum = int(self.model.flex_elemnum[fid])
            for loc_e in range(enum):
                e = eadr + loc_e
                v_ids = self.model.flex_elem[3 * e : 3 * e + 3]
                rows = [int(v) // nu for v in v_ids]
                if min(rows) == 0:
                    sm = 1.0
                else:
                    sm = float(np.mean([_row_mult(r, nv, rzones)[0] for r in rows]))
                stiff[21 * e : 21 * (e + 1)] *= sm

            dadr = int(self.model.flex_edgeadr[fid])
            dnum = int(self.model.flex_edgenum[fid])
            for loc_d in range(dnum):
                ed = dadr + loc_d
                v0, v1 = (
                    int(self.model.flex_edge[ed, 0]),
                    int(self.model.flex_edge[ed, 1]),
                )
                r0, r1 = v0 // nu, v1 // nu
                if min(r0, r1) == 0 or max(r0, r1) <= 1:
                    bm = 1.0
                elif min(r0, r1) == 1 and max(r0, r1) >= 2:
                    bm = 2.5
                else:
                    bm = 0.5 * (
                        _row_mult(r0, nv, rzones)[1] + _row_mult(r1, nv, rzones)[1]
                    )
                bend[17 * ed : 17 * (ed + 1)] *= bm

        self._base_flex_stiffness = stiff
        self._base_flex_bending = bend
        self.model.flex_stiffness[:] = stiff
        self.model.flex_bending[:] = bend

    def _apply_thermal_fracture_params(
        self,
        thermal_mode: str,
        node_break_n: float,
        stretch_thr: float,
        imp_thr: float,
    ) -> None:
        """Assign per-constraint fracture thresholds for regular seams, CAD snap clips, and +X ear neck."""
        is_cooled = thermal_mode == "cooled"
        if is_cooled:
            self.model.flex_stiffness[:] = (
                self._base_flex_stiffness * self.cfg.cooled_stiffness_scale
            )
            self.model.flex_bending[:] = (
                self._base_flex_bending * self.cfg.cooled_bending_scale
            )
            clip_f = float(self.cfg.clip_break_force_cooled_n)
            ear_neck_f = float(self.cfg.ear_neck_break_force_cooled_n)
        else:
            self.model.flex_stiffness[:] = self._base_flex_stiffness
            self.model.flex_bending[:] = self._base_flex_bending
            clip_f = float(self.cfg.clip_break_force_warm_n)
            ear_neck_f = float(self.cfg.ear_neck_break_force_warm_n)

        pos_y_scale = (
            float(self.cfg.pos_y_seam_scale_latest)
            if self.is_lpg300_latest
            else float(self.cfg.pos_y_seam_scale)
        )
        pos_y_weak = float(self.cfg.pos_y_relief_weak_mult)
        for eq in self.seam_eqs["neg_y"]:
            if eq in self.clip_eq_meta:
                self.eq_break_force[eq] = clip_f
                self.eq_break_stretch[eq] = float(self.cfg.clip_break_stretch_m)
                self.eq_fracture_impulse[eq] = float(self.cfg.clip_fracture_impulse_ns)
            else:
                self.eq_break_force[eq] = node_break_n
                self.eq_break_stretch[eq] = stretch_thr
                self.eq_fracture_impulse[eq] = imp_thr

        pos_zones = self.seam_zones.get("pos_y", [])
        for idx, eq in enumerate(self.seam_eqs["pos_y"]):
            z_mult = (
                pos_y_weak
                if (idx < len(pos_zones) and pos_zones[idx] == "pos_y_relief_weak")
                else 1.0
            )
            self.eq_break_force[eq] = node_break_n * pos_y_scale * z_mult
            self.eq_break_stretch[eq] = stretch_thr
            self.eq_fracture_impulse[eq] = imp_thr * pos_y_scale * z_mult

        for eq in self.ear_seam_eqs:
            self.eq_break_force[eq] = node_break_n
            self.eq_break_stretch[eq] = stretch_thr
            self.eq_fracture_impulse[eq] = imp_thr

        for eq in self.ear_neck_eqs:
            self.eq_break_force[eq] = ear_neck_f
            self.eq_break_stretch[eq] = float(self.cfg.ear_neck_break_stretch_m)
            self.eq_fracture_impulse[eq] = float(self.cfg.ear_neck_fracture_impulse_ns)

        # Inject local incomplete pinch-off sticky seam spots when flash adhesion is enabled
        self._sticky_seam_eqs = set()
        adh_lvl = str(self.cfg.adhesion_level).lower()
        if adh_lvl != "off":
            lvl_mult = 1.20 if adh_lvl == "heavy" else 1.0
            f_sticky_mult = (
                float(self.cfg.seam_sticky_force_mult_cooled)
                if is_cooled
                else float(self.cfg.seam_sticky_force_mult_warm)
            ) * lvl_mult
            imp_sticky_mult = float(self.cfg.seam_sticky_impulse_mult) * lvl_mult
            str_sticky_mult = float(self.cfg.seam_sticky_stretch_mult)

            # -Y long flash sticky spots (strictly non-clip seam nodes)
            neg_eqs = self.seam_eqs.get("neg_y", [])
            neg_cols = self.seam_col_indices.get("neg_y", list(range(len(neg_eqs))))
            cand_neg = [
                (idx, eq)
                for idx, eq in enumerate(neg_eqs)
                if eq not in self.clip_eq_meta and 3 <= neg_cols[idx] <= 21
            ]
            n_neg = min(int(self.cfg.seam_sticky_count_neg_y), len(cand_neg))
            if n_neg > 0:
                if self._episode_randomize:
                    picks = self.rng.choice(len(cand_neg), size=n_neg, replace=False)
                    chosen_neg = [cand_neg[int(i)][1] for i in picks]
                else:
                    # Deterministic representative sticky spots: front apron mid (col 14) & -X corner (col 10)
                    pref_cols = [14, 10, 19, 5]
                    col_to_eq = {neg_cols[idx]: eq for idx, eq in cand_neg}
                    chosen_neg = [col_to_eq[c] for c in pref_cols if c in col_to_eq][
                        :n_neg
                    ]
                for eq in chosen_neg:
                    self.eq_break_force[eq] *= f_sticky_mult
                    self.eq_fracture_impulse[eq] *= imp_sticky_mult
                    self.eq_break_stretch[eq] *= str_sticky_mult
                    self._sticky_seam_eqs.add(eq)

            # +Y short flash sticky spots
            pos_eqs = self.seam_eqs.get("pos_y", [])
            pos_cols = self.seam_col_indices.get("pos_y", list(range(len(pos_eqs))))
            cand_pos = [
                (idx, eq) for idx, eq in enumerate(pos_eqs) if 4 <= pos_cols[idx] <= 16
            ]
            n_pos = min(int(self.cfg.seam_sticky_count_pos_y), len(cand_pos))
            if n_pos > 0:
                if self._episode_randomize:
                    picks = self.rng.choice(len(cand_pos), size=n_pos, replace=False)
                    chosen_pos = [cand_pos[int(i)][1] for i in picks]
                else:
                    col_to_eq = {pos_cols[idx]: eq for idx, eq in cand_pos}
                    chosen_pos = [col_to_eq[c] for c in (10, 14, 6) if c in col_to_eq][
                        :n_pos
                    ]
                for eq in chosen_pos:
                    self.eq_break_force[eq] *= f_sticky_mult
                    self.eq_fracture_impulse[eq] *= imp_sticky_mult
                    self.eq_break_stretch[eq] *= str_sticky_mult
                    self._sticky_seam_eqs.add(eq)

    def _init_pad_tack_state(self) -> None:
        self._pad_tack_state = {
            (arm, side): {
                "hold_s": 0.0,
                "verts": [],
                "local_anchors": [],
                "release_active": False,
                "release_open_z": 0.0,
                "prev_tcp": None,
                "shake_disp": 0.0,
                "impulse": 0.0,
            }
            for arm in ("L", "R")
            for side in ("neg_y", "pos_y")
        }

    def _clear_adhesion_xfrc(self) -> None:
        if self._adhesion_xfrc_bodies:
            self.data.xfrc_applied[self._adhesion_xfrc_bodies, :] = 0.0
            self._adhesion_xfrc_bodies.clear()

    def _apply_flash_adhesion_forces(
        self, clamp_map: dict[tuple[str, str], tuple[bool, float]] | None
    ) -> None:
        """Apply momentum-conserving hot-HDPE wall tack and gripper-pad release tack forces."""
        self._clear_adhesion_xfrc()
        adh_lvl = str(self.cfg.adhesion_level).lower()
        if adh_lvl == "off" or not self._adhesion_active:
            return

        dt = float(self.model.opt.timestep)
        lvl_mult = 1.35 if adh_lvl == "heavy" else 1.0
        is_cooled = self.episode_thermal_state == "cooled"
        conserve_momentum = bool(self.cfg.adhesion_momentum_conserving)
        touched: set[int] = set()
        self._adhesion_substep += 1

        # 1) Hot flash-to-tank surface tack (outer skirt rows >= 3).
        # Momentum-conserving mode runs smoothly every 500 Hz substep at 0.5x amplitude (matching
        # time-averaged calibrated adhesion without 250 Hz square-wave hammering) and applies exact
        # equal-and-opposite reaction torque to tank_body. Legacy lpg300_latest compat mode preserves
        # even-substep cadence and zero reaction torque for frozen scripted regression baselines.
        run_tank_tack = self._tank_surface_tree is not None and (
            conserve_momentum or (self._adhesion_substep % 2 == 0)
        )
        if run_tank_tack:
            R_tank = self.data.xmat[self.tank_body].reshape(3, 3)
            p_tank = self.data.xpos[self.tank_body]
            p_tank_com = self.data.xipos[self.tank_body]
            v_tank = self.data.qvel[self.tank_dofadr : self.tank_dofadr + 3]
            duty_scale = 0.5 if conserve_momentum else 1.0
            f_vert_cap = (
                duty_scale
                * (
                    float(self.cfg.tank_tack_force_per_vert_cooled_n)
                    if is_cooled
                    else float(self.cfg.tank_tack_force_per_vert_warm_n)
                )
                * lvl_mult
            )
            d_att = float(self.cfg.tank_tack_dist_attach_m)
            d_brk = float(self.cfg.tank_tack_dist_break_m)
            k_tack = (60.0 if conserve_momentum else 120.0) * lvl_mult
            c_tack = 0.9 if conserve_momentum else 1.8

            for side_name, fmeta in self.flex_sides.items():
                if (
                    self._detach_time[side_name] is not None
                    and (float(self.data.time) - self._detach_time[side_name]) > 0.50
                ):
                    self._tank_tack_active[side_name][:] = False
                    continue
                nu_s = int(fmeta["nu"])
                start_vid = (
                    3 * nu_s
                )  # flexible outer skirt rows >= 3 (keep rigid mold hinge free of artificial wall clamp)
                n_v = self.flex_vert_count[side_name]
                if start_vid >= n_v:
                    continue
                adr_s = self.flex_vert_offset[side_name]
                verts_w = self.data.flexvert_xpos[adr_s + start_vid : adr_s + n_v]
                verts_loc = (verts_w - p_tank[None, :]) @ R_tank
                in_box = (
                    (verts_loc[:, 0] >= -0.34)
                    & (verts_loc[:, 0] <= 0.34)
                    & (verts_loc[:, 1] >= -0.60)
                    & (verts_loc[:, 1] <= 0.60)
                    & (verts_loc[:, 2] >= -0.02)
                    & (verts_loc[:, 2] <= 0.35)
                )
                active_arr = self._tank_tack_active[side_name]
                if not np.any(in_box):
                    if np.any(active_arr[start_vid:]):
                        self._tank_tack_detach_events += int(
                            np.count_nonzero(active_arr[start_vid:])
                        )
                        active_arr[start_vid:] = False
                    continue
                cand_rel = np.flatnonzero(in_box)
                dists, nn_idx = self._tank_surface_tree.query(verts_loc[cand_rel])
                vids = start_vid + cand_rel
                was_act = active_arr[vids]
                newly_att = (~was_act) & (dists < d_att)
                newly_brk = was_act & (dists >= d_brk)
                if np.any(newly_att):
                    active_arr[vids[newly_att]] = True
                if np.any(newly_brk):
                    active_arr[vids[newly_brk]] = False
                    self._tank_tack_detach_events += int(np.count_nonzero(newly_brk))
                still_act = (was_act & (~newly_brk)) | newly_att
                if not np.any(still_act):
                    continue
                act_k = np.flatnonzero(still_act)
                act_vids = vids[act_k]
                act_rel = cand_rel[act_k]
                act_dists = dists[act_k]
                diff_loc = (
                    self._tank_surface_tree.data[nn_idx[act_k]] - verts_loc[act_rel]
                )
                d_norm = np.maximum(
                    np.linalg.norm(diff_loc, axis=1, keepdims=True), 1e-6
                )
                n_w = (diff_loc / d_norm) @ R_tank.T
                v_v = self.data.qvel[self._flex_dof_idx[side_name][act_vids]]
                v_sep = np.einsum("ij,ij->i", v_v - v_tank[None, :], -n_w)
                f_mag = np.minimum(
                    f_vert_cap,
                    k_tack * np.maximum(0.0, act_dists - 0.003)
                    + c_tack * np.maximum(0.0, v_sep),
                )
                nz = f_mag > 1e-3
                if np.any(nz):
                    f_vecs = f_mag[nz, None] * n_w[nz]
                    act_bids = self._flex_body_arr[side_name][act_vids[nz]]
                    self.data.xfrc_applied[act_bids, :3] += f_vecs
                    side_force_sum = f_vecs.sum(axis=0)
                    self.data.xfrc_applied[self.tank_body, :3] -= side_force_sum
                    if conserve_momentum:
                        p_verts_com = self.data.xipos[act_bids]
                        side_torque_react = np.cross(
                            p_verts_com - p_tank_com[None, :], -f_vecs
                        ).sum(axis=0)
                        self.data.xfrc_applied[self.tank_body, 3:6] += side_torque_react
                    touched.update(act_bids.tolist())
                    touched.add(self.tank_body)
                    f_tot_side = math.sqrt(
                        float(
                            side_force_sum[0] * side_force_sum[0]
                            + side_force_sum[1] * side_force_sum[1]
                            + side_force_sum[2] * side_force_sum[2]
                        )
                    )
                    if f_tot_side > self._tank_tack_peak_force_n:
                        self._tank_tack_peak_force_n = f_tot_side

        # 2) Hot flash-to-gripper-pad release tack (engages after sustained high clamp, breaks via shear/shake)
        if clamp_map is not None:
            f_pad_cap = (
                float(self.cfg.pad_tack_force_cooled_n)
                if is_cooled
                else float(self.cfg.pad_tack_force_warm_n)
            ) * lvl_mult
            d_pad_brk = float(self.cfg.pad_tack_dist_break_m)
            imp_pad_brk = (0.28 if is_cooled else 0.72) * lvl_mult
            open_thr = self.finger_open + 0.40 * (self.finger_closed - self.finger_open)
            for arm in ("L", "R"):
                p_tcp = self.data.site_xpos[self.tcp_site[arm]]
                R_tcp = self.data.site_xmat[self.tcp_site[arm]].reshape(3, 3)
                q_g = float(np.mean(self.data.qpos[self.finger_qadr[arm]]))
                is_open = q_g <= open_thr
                b_tcp = self._tcp_body_id[arm]
                for side_name in ("neg_y", "pos_y"):
                    st = self._pad_tack_state[(arm, side_name)]
                    cl, cfn = clamp_map[(arm, side_name)]
                    if (
                        (not is_open)
                        and cl
                        and cfn >= float(self.cfg.pad_tack_engage_fn_n)
                    ):
                        st["hold_s"] += dt
                        st["release_active"] = False
                        st["shake_disp"] = 0.0
                        st["impulse"] = 0.0
                        st["prev_tcp"] = p_tcp.copy()
                        if st["hold_s"] >= 0.20 and (
                            self._adhesion_substep % 5 == 0 or not st["verts"]
                        ):
                            vw = self.flex_vertices_world(side_name)
                            dists_t = np.linalg.norm(vw - p_tcp[None, :], axis=1)
                            near = np.flatnonzero(dists_t < 0.045)
                            if len(near) > 0:
                                order = near[np.argsort(dists_t[near])[:6]]
                                st["verts"] = [int(i) for i in order]
                                st["local_anchors"] = [
                                    (R_tcp.T @ (vw[int(i)] - p_tcp)).copy()
                                    for i in order
                                ]
                    elif is_open and st["hold_s"] >= 0.20 and st["verts"]:
                        if not st["release_active"]:
                            st["release_active"] = True
                            st["release_open_z"] = float(p_tcp[2])
                            st["prev_tcp"] = p_tcp.copy()
                            st["shake_disp"] = 0.0
                            st["impulse"] = 0.0
                        if st["prev_tcp"] is not None:
                            dp = p_tcp - st["prev_tcp"]
                            st["shake_disp"] += float(np.linalg.norm(dp[:2]))
                            st["prev_tcp"] = p_tcp.copy()
                        vw = self.flex_vertices_world(side_name)
                        bids = self.flex_body_ids[side_name]
                        dofadrs = self.flex_dofadrs[side_name]
                        f_list = []
                        dists_a = []
                        for vid, p_loc in zip(st["verts"], st["local_anchors"]):
                            p_anc = p_tcp + R_tcp @ p_loc
                            delta = p_anc - vw[vid]
                            d_a = float(np.linalg.norm(delta))
                            dists_a.append(d_a)
                            v_v = self.data.qvel[dofadrs[vid] : dofadrs[vid] + 3]
                            f_v = 110.0 * delta - 1.5 * v_v
                            f_list.append((bids[vid], f_v))
                        mean_d = float(np.mean(dists_a)) if dists_a else 1.0
                        f_sum = sum(
                            (fv for _, fv in f_list), np.zeros(3, dtype=np.float64)
                        )
                        f_norm = float(np.linalg.norm(f_sum))
                        scale = min(1.0, f_pad_cap / max(f_norm, 1e-6))
                        f_eff_norm = f_norm * scale
                        st["impulse"] += f_eff_norm * dt
                        if f_eff_norm > self._pad_tack_peak_force_n:
                            self._pad_tack_peak_force_n = f_eff_norm
                        # Clean break via separation, deliberate lateral shake, or sustained peel impulse
                        if (
                            mean_d >= d_pad_brk
                            or st["shake_disp"] >= 0.042
                            or st["impulse"] >= imp_pad_brk
                        ):
                            st["hold_s"] = 0.0
                            st["verts"] = []
                            st["local_anchors"] = []
                            st["release_active"] = False
                        else:
                            # If gripper lifts >= 10 cm before breaking pad tack, audit as unclean drag release
                            if float(p_tcp[2]) - float(st["release_open_z"]) >= 0.10:
                                self._pad_release_clean[side_name] = False
                            p_tcp_com = self.data.xipos[b_tcp]
                            for b_v, fv in f_list:
                                f_app = fv * scale
                                f_react = -f_app
                                self.data.xfrc_applied[b_v, :3] += f_app
                                self.data.xfrc_applied[b_tcp, :3] += f_react
                                if conserve_momentum:
                                    self.data.xfrc_applied[b_tcp, 3:6] += np.cross(
                                        self.data.xipos[b_v] - p_tcp_com, f_react
                                    )
                                touched.add(b_v)
                                touched.add(b_tcp)
                    elif not is_open and not cl:
                        st["hold_s"] = max(0.0, st["hold_s"] - 2.0 * dt)

        if touched:
            self._adhesion_xfrc_bodies = list(touched)

    # ------------------------------------------------------------------ reset
    def reset(
        self,
        seed: int | None = None,
        randomize: bool = True,
        thermal_state: str | None = None,
        from_chute: bool | None = None,
        tank_spawn: TankSpawnSpec | None = None,
        tank_pose: Any | None = None,
    ) -> EpisodeMetrics:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._episode_randomize = bool(randomize)
        self.action_tick = None
        self.held_action = None
        self._held_dq_ff = None
        self._vel_ff_prev_q_cmd = None
        self._clear_adhesion_xfrc()
        self.locked_base = None
        self.ft_tare.fill(0)
        self.skill_phase = None
        self.stage_events = []
        mujoco.mj_resetData(self.model, self.data)
        eff_spawn = tank_spawn if tank_spawn is not None else self.cfg.tank_spawn
        if tank_pose is not None:
            use_chute = False
        elif eff_spawn is not None:
            if eff_spawn.mode in (
                TankSpawnMode.TABLE_RANDOM,
                TankSpawnMode.TABLE_JITTER,
            ):
                use_chute = False
            elif eff_spawn.mode == TankSpawnMode.CHUTE_RANDOM:
                use_chute = True
            else:
                use_chute = (
                    self.cfg.from_chute if from_chute is None else bool(from_chute)
                )
        else:
            use_chute = self.cfg.from_chute if from_chute is None else bool(from_chute)

        if tank_pose is not None:
            spawned = sample_tank_pose(
                self.spawn_geometry,
                TankSpawnSpec(mode=TankSpawnMode.FIXED),
                self.rng,
                explicit_pose=tank_pose,
            )
        elif eff_spawn is not None:
            spawned = sample_tank_pose(
                self.spawn_geometry,
                eff_spawn,
                self.rng,
                legacy_xy_jitter=self.cfg.tank_xy_jitter,
                legacy_yaw_jitter=self.cfg.tank_yaw_jitter,
                use_chute=use_chute,
            )
        elif not randomize:
            spawned = sample_tank_pose(
                self.spawn_geometry,
                TankSpawnSpec(mode=TankSpawnMode.FIXED),
                self.rng,
                use_chute=use_chute,
            )
        elif not use_chute:
            spawned = sample_tank_pose(
                self.spawn_geometry,
                TankSpawnSpec(mode=TankSpawnMode.TABLE_JITTER),
                self.rng,
                legacy_xy_jitter=self.cfg.tank_xy_jitter,
                legacy_yaw_jitter=self.cfg.tank_yaw_jitter,
            )
        elif (
            self.spawn_geometry.chute_pos is not None
            and self.spawn_geometry.chute_quat is not None
        ):
            jx = abs(float(self.cfg.tank_xy_jitter[0]))
            spawned = sample_tank_pose(
                self.spawn_geometry,
                TankSpawnSpec(
                    mode=TankSpawnMode.CHUTE_RANDOM,
                    chute_dx_range_m=(-jx, jx),
                    chute_ds_range_m=(0.0, 0.0),
                    chute_dyaw_range_deg=(0.0, 0.0),
                ),
                self.rng,
            )
        else:
            spawned = sample_tank_pose(
                self.spawn_geometry,
                TankSpawnSpec(mode=TankSpawnMode.FIXED),
                self.rng,
            )
        self.brightness = (
            float(self.rng.uniform(*self.cfg.brightness_range)) if randomize else 1.0
        )
        table_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        if table_gid >= 0:
            self.model.geom_friction[table_gid, 0] = (
                float(self.rng.uniform(*self.cfg.table_friction_range))
                if randomize and self.cfg.table_friction_range is not None
                else self.default_table_friction
            )

        # Coupled thermal physics: stiffness + bending rigidity + seam & clip fracture thresholds.
        # On a real blow-molding line (from_chute=True), every tank exits the mold hot (120 C, warm)
        # down the 56-deg chute and cools on the workbench before robot handling begins.
        mode = thermal_state or self.cfg.thermal_state
        if mode == "random":
            mode = "warm" if float(self.rng.random()) < 0.5 else "cooled"
        self.episode_thermal_state = mode
        self._deferred_cooled_after_chute = bool(use_chute and mode == "cooled")
        if mode == "cooled":
            lo_f, hi_f = self.cfg.cooled_node_break_range
            stretch_thr = self.cfg.cooled_seam_stretch
            imp_thr = self.cfg.cooled_fracture_impulse_ns
        else:
            lo_f, hi_f = self.cfg.warm_node_break_range
            stretch_thr = self.cfg.warm_seam_stretch
            imp_thr = self.cfg.warm_fracture_impulse_ns

        if self.cfg.node_break_override_n is not None:
            self.episode_node_break = float(self.cfg.node_break_override_n)
        else:
            self.episode_node_break = float(
                self.rng.uniform(lo_f, hi_f) if randomize else 0.5 * (lo_f + hi_f)
            )
        active_mode = "warm" if self._deferred_cooled_after_chute else mode
        slide_break_f = (
            0.5 * sum(self.cfg.warm_node_break_range)
            if self._deferred_cooled_after_chute
            else self.episode_node_break
        )
        slide_stretch = (
            self.cfg.warm_seam_stretch
            if self._deferred_cooled_after_chute
            else stretch_thr
        )
        slide_imp = (
            self.cfg.warm_fracture_impulse_ns
            if self._deferred_cooled_after_chute
            else imp_thr
        )
        self._target_cooled_params = (self.episode_node_break, stretch_thr, imp_thr)
        self._apply_thermal_fracture_params(
            active_mode, slide_break_f, slide_stretch, slide_imp
        )

        self.seam_damage[:] = 0.0
        self._seam_break_times = {"neg_y": [], "pos_y": []}
        self._clip_peak_forces = {c["name"]: 0.0 for c in self.clip_eq_meta.values()}
        self._clip_break_times = {}
        self._ear_premature_break = False
        self._ear_pull_speed_mps = 0.0
        self._ear_peak_pull_speed_mps = 0.0
        self._zipper_tip_breaks = 0
        self._zipper_total_breaks = 0
        self._last_clamped_time = {"neg_y": -1e9, "pos_y": -1e9}
        self._clamped_breaks = {"neg_y": 0, "pos_y": 0}
        self._unclamped_breaks = {"neg_y": 0, "pos_y": 0}
        self._conv_y_start = {"neg_y": None, "pos_y": None}
        self._conv_y_max = {"neg_y": None, "pos_y": None}
        self._carry_clamped_release = {"neg_y": False, "pos_y": False}
        self._detach_time = {"neg_y": None, "pos_y": None}
        self._flex_tank_col_enabled = {"neg_y": False, "pos_y": False}
        self.model.flex_conaffinity[:] = self._base_flex_conaffinity
        self._active_front_press = None
        self._front_edge_pressed = {"neg_y": False, "pos_y": False}
        self._wb_peak_fn_step = 0.0
        self._wb_non_hand_fn_step = 0.0
        self._wb_metal_hand_fn_step = 0.0
        self._wb_conv_fn_step = 0.0
        self._wb_table_fn_step = 0.0
        self._wb_soft_top_step = False
        self._wb_tilt_deg_step = 0.0
        self._arm_torque_util_step = 0.0
        self.arrival = (
            {"table_start_s": None, "chute_peak_tilt_deg": 0.0, "accepted": False}
            if use_chute
            else None
        )
        self._adhesion_active = not use_chute
        self._adhesion_substep = 0
        for s_k in self._tank_tack_active:
            self._tank_tack_active[s_k][:] = False
        self._tank_tack_peak_force_n = 0.0
        self._tank_tack_detach_events = 0
        self._pad_tack_peak_force_n = 0.0
        self._pad_release_clean = {"neg_y": True, "pos_y": True}
        self._negx_slit_peak_force_n = 0.0
        self._pos_y_max_clamp_span_m = 0.0
        self._pos_y_min_corner_peel_deg = 90.0
        self._pos_y_sheet_tear_damage = 0.0
        self._pos_y_sheet_tear_peak_ns = 0.0
        self._pos_y_sheet_torn = False
        self._init_pad_tack_state()
        self._last_clamp_map: dict[tuple[str, str], tuple[bool, float]] | None = None
        for eq in self.seam_eqs_all + self.ear_neck_eqs:
            self.data.eq_active[eq] = 1

        self.last_spawn_pose = spawned
        if (
            (not self.is_lpg300_latest)
            and (not randomize)
            and use_chute
            and tank_pose is None
            and eff_spawn is None
            and "tank_pose_chute_top" in self.layout
        ):
            # Preserve exact legacy unnormalized chute quaternion so rigid chute-slide trajectories stay bit-identical.
            ch_leg = self.layout["tank_pose_chute_top"]
            self.set_tank_and_flex_pose(
                np.asarray(ch_leg["pos"], dtype=np.float64),
                np.asarray(ch_leg["quat"], dtype=np.float64),
            )
            self.episode_tank_xy = np.asarray(ch_leg["pos"], dtype=np.float64)[
                :2
            ].copy()
        else:
            self.set_tank_and_flex_pose(spawned.pos, spawned.quat)
            self.episode_tank_xy = spawned.pos[:2].copy()

        # Settle mobile base, torso & arms into ergonomic working stance
        bx0, by0, bw0 = self.initial_base_se2
        self.data.qpos[self.base_qadr] = [bx0, by0]
        if self.has_base_yaw:
            self.data.qpos[self.base_yaw_qadr] = bw0
            self.set_base_se2(bx0, by0, bw0)
        else:
            self.set_base(bx0, by0)
        self.data.qpos[self.lifter_qadr] = self.torso_work_q
        self.data.qpos[self.waist_qadr] = 0.0
        self.set_torso(self.torso_work_q, 0.0)
        for side in ("L", "R"):
            self.data.qpos[self.arm_qadr[side]] = self.home_q[side]
            self.set_arm(side, self.home_q[side])
            self.data.qpos[self.finger_qadr[side]] = self.finger_open
            self.set_gripper(side, self.finger_open, slam_guard=False)
        self.data.qvel[:] = 0.0

        mujoco.mj_forward(self.model, self.data)
        if self.mit is not None:
            self.mit.reset()
        self.seam_ref_in_tank = [
            self._seam_offset_in_tank(eq) for eq in range(self.model.neq)
        ]
        self.episode_yaw0 = self.tank_yaw()
        self._last_yaw = self.episode_yaw0
        self._unwrapped_yaw_delta = 0.0
        byaw0 = self.base_yaw()
        self._base_yaw_min = byaw0
        self._base_yaw_max = byaw0

        # Let flexible HDPE flash aprons naturally settle/drape for 0.25 s when starting flat on table
        if not use_chute:
            for _ in range(125):
                self._physics_step()
        self._filtered_wrench = {
            "L": np.zeros(6, dtype=np.float64),
            "R": np.zeros(6, dtype=np.float64),
        }
        self._filtered_tank_fn = {"L": 0.0, "R": 0.0}
        self._tank_contact_fn_sum = 0.0
        self._tank_contact_steps = 0
        self._prev_qdes_ff = {"L": None, "R": None}
        self.metrics = self._make_empty_metrics()
        self._update_metrics()
        return self.metrics

    def save_state(self) -> dict[str, Any]:
        """Snapshot full MuJoCo physics and task episode state for bit-exact stage resume."""
        d = self.data
        m = self.model
        return {
            "version": 1,
            "gripper_mode": self.gripper_mode,
            "controller_mode": self.cfg.controller_mode,
            "mit": self.mit.save() if self.mit else None,
            "arrival": copy.deepcopy(self.arrival),
            "action_tick": self.action_tick,
            "held_action": None
            if self.held_action is None
            else self.held_action.copy(),
            "held_dq_ff": None if self._held_dq_ff is None else self._held_dq_ff.copy(),
            "vel_ff_prev_q_cmd": (
                None
                if self._vel_ff_prev_q_cmd is None
                else self._vel_ff_prev_q_cmd.copy()
            ),
            "locked_base": self.locked_base,
            "initial_base_se2": self.initial_base_se2,
            "home_q": {arm: q.copy() for arm, q in self.home_q.items()},
            "ft_tare": self.ft_tare.copy(),
            "stage_events": copy.deepcopy(self.stage_events),
            "skill_phase": self.skill_phase,
            "prev_qdes_ff": copy.deepcopy(self._prev_qdes_ff),
            "targets": (
                self.q_target.copy(),
                self.dq_target.copy(),
                self.grip_target.copy(),
            ),
            "mj_data": {
                "time": float(d.time),
                "qpos": d.qpos.copy(),
                "qvel": d.qvel.copy(),
                "act": d.act.copy(),
                "ctrl": d.ctrl.copy(),
                "qfrc_applied": d.qfrc_applied.copy(),
                "xfrc_applied": d.xfrc_applied.copy(),
                "eq_active": d.eq_active.copy(),
                "mocap_pos": d.mocap_pos.copy(),
                "mocap_quat": d.mocap_quat.copy(),
                "qacc_warmstart": d.qacc_warmstart.copy(),
                "qacc": d.qacc.copy(),
                "qfrc_bias": d.qfrc_bias.copy(),
                "sensordata": d.sensordata.copy(),
                "actuator_force": d.actuator_force.copy(),
                "xpos": d.xpos.copy(),
                "xmat": d.xmat.copy(),
                "xquat": d.xquat.copy(),
                "site_xpos": d.site_xpos.copy(),
                "site_xmat": d.site_xmat.copy(),
                "geom_xpos": d.geom_xpos.copy(),
                "geom_xmat": d.geom_xmat.copy(),
                "flexvert_xpos": d.flexvert_xpos.copy(),
            },
            "mj_model": {
                "geom_friction": m.geom_friction.copy(),
                "flex_conaffinity": m.flex_conaffinity.copy(),
                "flex_stiffness": m.flex_stiffness.copy(),
                "flex_bending": m.flex_bending.copy(),
            },
            "task": {
                "rng_state": copy.deepcopy(self.rng.bit_generator.state),
                "episode_thermal_state": self.episode_thermal_state,
                "episode_node_break": float(self.episode_node_break),
                "episode_tank_xy": self.episode_tank_xy.copy(),
                "episode_yaw0": float(self.episode_yaw0),
                "last_spawn_pose": (
                    None
                    if self.last_spawn_pose is None
                    else {
                        "pos": self.last_spawn_pose.pos.copy(),
                        "quat": self.last_spawn_pose.quat.copy(),
                        "yaw_rad": float(self.last_spawn_pose.yaw_rad),
                        "mode": self.last_spawn_pose.mode.value,
                        "attempts": int(self.last_spawn_pose.attempts),
                    }
                ),
                "_episode_randomize": bool(self._episode_randomize),
                "brightness": float(self.brightness),
                "_deferred_cooled_after_chute": bool(
                    getattr(self, "_deferred_cooled_after_chute", False)
                ),
                "_target_cooled_params": copy.deepcopy(
                    getattr(self, "_target_cooled_params", None)
                ),
                "eq_break_force": self.eq_break_force.copy(),
                "eq_break_stretch": self.eq_break_stretch.copy(),
                "eq_fracture_impulse": self.eq_fracture_impulse.copy(),
                "seam_damage": self.seam_damage.copy(),
                "seam_ref_in_tank": [v.copy() for v in self.seam_ref_in_tank],
                "_sticky_seam_eqs": set(self._sticky_seam_eqs),
                "_seam_break_times": copy.deepcopy(self._seam_break_times),
                "_clip_peak_forces": dict(self._clip_peak_forces),
                "_clip_break_times": dict(self._clip_break_times),
                "_ear_premature_break": bool(self._ear_premature_break),
                "_ear_pull_speed_mps": float(self._ear_pull_speed_mps),
                "_ear_peak_pull_speed_mps": float(self._ear_peak_pull_speed_mps),
                "_zipper_tip_breaks": int(self._zipper_tip_breaks),
                "_zipper_total_breaks": int(self._zipper_total_breaks),
                "_last_clamped_time": dict(self._last_clamped_time),
                "_pos_y_max_clamp_span_m": float(self._pos_y_max_clamp_span_m),
                "_pos_y_min_corner_peel_deg": float(self._pos_y_min_corner_peel_deg),
                "_pos_y_sheet_tear_damage": float(self._pos_y_sheet_tear_damage),
                "_pos_y_sheet_tear_peak_ns": float(self._pos_y_sheet_tear_peak_ns),
                "_pos_y_sheet_torn": bool(self._pos_y_sheet_torn),
                "_clamped_breaks": dict(self._clamped_breaks),
                "_unclamped_breaks": dict(self._unclamped_breaks),
                "_conv_y_start": dict(self._conv_y_start),
                "_conv_y_max": dict(self._conv_y_max),
                "_carry_clamped_release": dict(self._carry_clamped_release),
                "_detach_time": dict(self._detach_time),
                "_flex_tank_col_enabled": dict(self._flex_tank_col_enabled),
                "_active_front_press": self._active_front_press,
                "_front_edge_pressed": dict(self._front_edge_pressed),
                "_wb_peak_fn_step": float(self._wb_peak_fn_step),
                "_wb_non_hand_fn_step": float(self._wb_non_hand_fn_step),
                "_wb_metal_hand_fn_step": float(self._wb_metal_hand_fn_step),
                "_wb_conv_fn_step": float(self._wb_conv_fn_step),
                "_wb_table_fn_step": float(self._wb_table_fn_step),
                "_wb_soft_top_step": bool(self._wb_soft_top_step),
                "_wb_tilt_deg_step": float(self._wb_tilt_deg_step),
                "_arm_torque_util_step": float(self._arm_torque_util_step),
                "_adhesion_xfrc_bodies": list(self._adhesion_xfrc_bodies),
                "_adhesion_active": bool(self._adhesion_active),
                "_adhesion_substep": int(self._adhesion_substep),
                "_tank_tack_active": {
                    k: v.copy() for k, v in self._tank_tack_active.items()
                },
                "_tank_tack_peak_force_n": float(self._tank_tack_peak_force_n),
                "_tank_tack_detach_events": int(self._tank_tack_detach_events),
                "_pad_tack_peak_force_n": float(self._pad_tack_peak_force_n),
                "_pad_release_clean": dict(self._pad_release_clean),
                "_negx_slit_peak_force_n": float(self._negx_slit_peak_force_n),
                "_pad_tack_state": copy.deepcopy(self._pad_tack_state),
                "_last_clamp_map": copy.deepcopy(self._last_clamp_map),
                "_filtered_wrench": {
                    k: v.copy() for k, v in self._filtered_wrench.items()
                },
                "_filtered_tank_fn": dict(self._filtered_tank_fn),
                "_tank_contact_fn_sum": float(self._tank_contact_fn_sum),
                "_tank_contact_steps": int(self._tank_contact_steps),
                "_last_yaw": float(self._last_yaw),
                "_unwrapped_yaw_delta": float(self._unwrapped_yaw_delta),
                "_base_yaw_min": float(self._base_yaw_min),
                "_base_yaw_max": float(self._base_yaw_max),
                "_last_press_top_fn": float(getattr(self, "_last_press_top_fn", 0.0)),
                "metrics": copy.deepcopy(self.metrics),
            },
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore a snapshot created by ``save_state()``."""
        if state.get("controller_mode", "xml_default") != self.cfg.controller_mode:
            raise ValueError("Checkpoint requires a different arm controller")
        if self.mit:
            self.mit.load(state["mit"])
        self.arrival = copy.deepcopy(state.get("arrival"))
        self.action_tick = state.get("action_tick")
        self.held_action = copy.deepcopy(state.get("held_action"))
        self._held_dq_ff = copy.deepcopy(state.get("held_dq_ff"))
        self._vel_ff_prev_q_cmd = copy.deepcopy(state.get("vel_ff_prev_q_cmd"))
        self.locked_base = state.get("locked_base")
        self.initial_base_se2 = state.get("initial_base_se2", self.initial_base_se2)
        self.home_q = {
            arm: q.copy() for arm, q in state.get("home_q", self.home_q).items()
        }
        self.ft_tare[:] = state.get("ft_tare", 0)
        self.stage_events = copy.deepcopy(state.get("stage_events", []))
        self.skill_phase = state.get("skill_phase")
        if "targets" in state:
            self.q_target[:], self.dq_target[:], self.grip_target[:] = state["targets"]
        if state.get("gripper_mode") != self.gripper_mode:
            raise ValueError(
                f"Checkpoint gripper_mode '{state.get('gripper_mode')}' does not match "
                f"active task gripper_mode '{self.gripper_mode}'"
            )
        m = self.model
        d = self.data
        m_st = state["mj_model"]
        m.geom_friction[:] = m_st["geom_friction"]
        m.flex_conaffinity[:] = m_st["flex_conaffinity"]
        m.flex_stiffness[:] = m_st["flex_stiffness"]
        m.flex_bending[:] = m_st["flex_bending"]

        d_st = state["mj_data"]
        d.time = float(d_st["time"])
        d.qpos[:] = d_st["qpos"]
        d.qvel[:] = d_st["qvel"]
        d.act[:] = d_st["act"]
        d.ctrl[:] = d_st["ctrl"]
        d.qfrc_applied[:] = d_st["qfrc_applied"]
        d.xfrc_applied[:] = d_st["xfrc_applied"]
        d.eq_active[:] = d_st["eq_active"]
        d.mocap_pos[:] = d_st["mocap_pos"]
        d.mocap_quat[:] = d_st["mocap_quat"]
        mujoco.mj_forward(m, d)
        d.qacc_warmstart[:] = d_st["qacc_warmstart"]
        d.qacc[:] = d_st["qacc"]
        # Restore exact pre-step kinematic caches so callers reading site/flex positions immediately after
        # load_state() observe bit-identical geometry without 1-substep mj_forward() drift.
        for kin_key in (
            "qfrc_bias",
            "sensordata",
            "actuator_force",
            "xpos",
            "xmat",
            "xquat",
            "site_xpos",
            "site_xmat",
            "geom_xpos",
            "geom_xmat",
            "flexvert_xpos",
        ):
            if kin_key in d_st:
                getattr(d, kin_key)[:] = d_st[kin_key]
        self._prev_qdes_ff = copy.deepcopy(
            state.get("prev_qdes_ff", {"L": None, "R": None})
        )

        t_st = state["task"]
        self.rng.bit_generator.state = copy.deepcopy(t_st["rng_state"])
        self.episode_thermal_state = str(t_st["episode_thermal_state"])
        self.episode_node_break = float(t_st["episode_node_break"])
        self.episode_tank_xy = t_st["episode_tank_xy"].copy()
        self.episode_yaw0 = float(t_st["episode_yaw0"])
        sp_st = t_st.get("last_spawn_pose")
        self.last_spawn_pose = (
            None
            if sp_st is None
            else SpawnedTankPose(
                pos=np.asarray(sp_st["pos"], dtype=np.float64).copy(),
                quat=np.asarray(sp_st["quat"], dtype=np.float64).copy(),
                yaw_rad=float(sp_st["yaw_rad"]),
                mode=TankSpawnMode(sp_st["mode"]),
                attempts=int(sp_st["attempts"]),
            )
        )
        self._episode_randomize = bool(t_st["_episode_randomize"])
        self.brightness = float(t_st["brightness"])
        self._deferred_cooled_after_chute = bool(t_st["_deferred_cooled_after_chute"])
        self._target_cooled_params = copy.deepcopy(t_st["_target_cooled_params"])
        self.eq_break_force[:] = t_st["eq_break_force"]
        self.eq_break_stretch[:] = t_st["eq_break_stretch"]
        self.eq_fracture_impulse[:] = t_st["eq_fracture_impulse"]
        self.seam_damage[:] = t_st["seam_damage"]
        self.seam_ref_in_tank = [v.copy() for v in t_st["seam_ref_in_tank"]]
        self._sticky_seam_eqs = set(t_st["_sticky_seam_eqs"])
        self._seam_break_times = copy.deepcopy(t_st["_seam_break_times"])
        self._clip_peak_forces = dict(t_st["_clip_peak_forces"])
        self._clip_break_times = dict(t_st["_clip_break_times"])
        self._ear_premature_break = bool(t_st["_ear_premature_break"])
        self._ear_pull_speed_mps = float(t_st["_ear_pull_speed_mps"])
        self._ear_peak_pull_speed_mps = float(t_st["_ear_peak_pull_speed_mps"])
        self._zipper_tip_breaks = int(t_st["_zipper_tip_breaks"])
        self._zipper_total_breaks = int(t_st["_zipper_total_breaks"])
        self._last_clamped_time = dict(t_st["_last_clamped_time"])
        self._pos_y_max_clamp_span_m = float(t_st.get("_pos_y_max_clamp_span_m", 0.0))
        self._pos_y_min_corner_peel_deg = float(
            t_st.get("_pos_y_min_corner_peel_deg", 90.0)
        )
        self._pos_y_sheet_tear_damage = float(t_st.get("_pos_y_sheet_tear_damage", 0.0))
        self._pos_y_sheet_tear_peak_ns = float(
            t_st.get("_pos_y_sheet_tear_peak_ns", 0.0)
        )
        self._pos_y_sheet_torn = bool(t_st.get("_pos_y_sheet_torn", False))
        self._clamped_breaks = dict(t_st["_clamped_breaks"])
        self._unclamped_breaks = dict(t_st["_unclamped_breaks"])
        self._conv_y_start = dict(t_st["_conv_y_start"])
        self._conv_y_max = dict(t_st["_conv_y_max"])
        self._carry_clamped_release = dict(t_st["_carry_clamped_release"])
        self._detach_time = dict(t_st["_detach_time"])
        self._flex_tank_col_enabled = dict(t_st["_flex_tank_col_enabled"])
        self._active_front_press = t_st["_active_front_press"]
        self._front_edge_pressed = dict(t_st["_front_edge_pressed"])
        self._wb_peak_fn_step = float(t_st["_wb_peak_fn_step"])
        self._wb_non_hand_fn_step = float(t_st["_wb_non_hand_fn_step"])
        self._wb_metal_hand_fn_step = float(t_st["_wb_metal_hand_fn_step"])
        self._wb_conv_fn_step = float(t_st["_wb_conv_fn_step"])
        self._wb_table_fn_step = float(t_st["_wb_table_fn_step"])
        self._wb_soft_top_step = bool(t_st["_wb_soft_top_step"])
        self._wb_tilt_deg_step = float(t_st["_wb_tilt_deg_step"])
        self._arm_torque_util_step = float(t_st["_arm_torque_util_step"])
        self._adhesion_xfrc_bodies = list(t_st["_adhesion_xfrc_bodies"])
        self._adhesion_active = bool(t_st["_adhesion_active"])
        self._adhesion_substep = int(t_st["_adhesion_substep"])
        self._tank_tack_active = {
            k: v.copy() for k, v in t_st["_tank_tack_active"].items()
        }
        self._tank_tack_peak_force_n = float(t_st["_tank_tack_peak_force_n"])
        self._tank_tack_detach_events = int(t_st["_tank_tack_detach_events"])
        self._pad_tack_peak_force_n = float(t_st["_pad_tack_peak_force_n"])
        self._pad_release_clean = dict(t_st["_pad_release_clean"])
        self._negx_slit_peak_force_n = float(t_st["_negx_slit_peak_force_n"])
        self._pad_tack_state = copy.deepcopy(t_st["_pad_tack_state"])
        self._last_clamp_map = copy.deepcopy(t_st["_last_clamp_map"])
        self._filtered_wrench = {
            k: v.copy() for k, v in t_st["_filtered_wrench"].items()
        }
        self._filtered_tank_fn = dict(t_st["_filtered_tank_fn"])
        self._tank_contact_fn_sum = float(t_st["_tank_contact_fn_sum"])
        self._tank_contact_steps = int(t_st["_tank_contact_steps"])
        self._last_yaw = float(t_st["_last_yaw"])
        self._unwrapped_yaw_delta = float(t_st["_unwrapped_yaw_delta"])
        self._base_yaw_min = float(t_st["_base_yaw_min"])
        self._base_yaw_max = float(t_st["_base_yaw_max"])
        self._last_press_top_fn = float(t_st["_last_press_top_fn"])
        self.metrics = copy.deepcopy(t_st["metrics"])
        if not hasattr(self.metrics, "camera_flash_peak_n"):
            self.metrics.camera_flash_peak_n = {}

    def tank_supported_on_table(self) -> bool:
        """Require an actual load-bearing tank contact with the work surface."""
        table = self.model.geom("table_top").id
        contacts = self.data.contact
        force = np.zeros(6)
        for i in np.flatnonzero((contacts.geom1 == table) | (contacts.geom2 == table)):
            a, b = contacts.geom[i]
            if (b if a == table else a) in self.tank_geom_ids:
                mujoco.mj_contactForce(self.model, self.data, int(i), force)
                if force[0] > 0:
                    return True
        return False

    def wait_for_tank_slide_down(
        self,
        max_time_s: float = 4.5,
        settle_speed: float = 0.035,
        settle_hold_steps: int = 8,
        on_step=None,
    ) -> dict:
        """Let the tank & attached deformable flash skirts glide down the curved chute onto the 95 cm table."""
        t0 = float(self.data.time)
        table_z = float(self.layout["table_height"])
        chute_join_y = float(self.layout.get("chute", {}).get("join_y", 0.78))
        n_steps = max(
            1,
            int(round(max_time_s / (self.cfg.control_decim * self.model.opt.timestep))),
        )
        quiet = 0
        for step_idx in range(n_steps):
            self.step()
            if on_step is not None:
                on_step(step_idx)
            pos = self.data.xpos[self.tank_body]
            lin_vel = self.data.qvel[self.tank_dofadr : self.tank_dofadr + 3]
            spd = float(np.linalg.norm(lin_vel))
            on_table = (
                pos[1] < chute_join_y - 0.05
                and abs(pos[2] - table_z) < 0.06
                and self.tank_supported_on_table()
            )
            if on_table and spd < settle_speed:
                quiet += 1
                if quiet >= settle_hold_steps:
                    break
            else:
                quiet = 0
        self.episode_tank_xy = self.data.xpos[self.tank_body][:2].copy()
        self.episode_yaw0 = self.tank_yaw()
        self._last_yaw = self.episode_yaw0
        self._unwrapped_yaw_delta = 0.0
        byaw0 = self.base_yaw()
        self._base_yaw_min = byaw0
        self._base_yaw_max = byaw0
        if self.arrival is not None:
            now = float(self.data.time)
            if quiet < settle_hold_steps or self.arrival["table_start_s"] is None:
                self.metrics.first_failures_s.setdefault("unsettled_arrival", now)
            self.arrival.update(
                table_peak_tilt_deg=self.metrics.max_tank_tilt_deg,
                settled_steps=quiet,
                broken=int(self.metrics.broken),
                accepted=not self.metrics.broken
                and not self.metrics.first_failures_s
                and not self.safety_failures(),
            )
            # Handling has its own peak. The arrival peak and all failure
            # timestamps remain part of the episode safety gate.
            self.metrics.max_tank_tilt_deg = 0.0
        self._adhesion_active = True
        # If this episode tests cooled-on-workbench handling, solidify the tank on table arrival
        # (matches real factory: tank exits blow-molder hot down the chute, then cools while queued).
        if getattr(self, "_deferred_cooled_after_chute", False):
            self._deferred_cooled_after_chute = False
            cf_f, cf_str, cf_imp = self._target_cooled_params
            self._apply_thermal_fracture_params("cooled", cf_f, cf_str, cf_imp)
            self.seam_damage[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
            self.seam_ref_in_tank = [
                self._seam_offset_in_tank(eq) for eq in range(self.model.neq)
            ]
        return {
            "slide_duration_s": round(float(self.data.time) - t0, 3),
            "final_tank_xyz": [
                round(float(v), 4) for v in self.data.xpos[self.tank_body]
            ],
            "final_yaw_deg": round(float(np.rad2deg(self.tank_yaw())), 2),
            "final_speed_mps": round(
                float(
                    np.linalg.norm(
                        self.data.qvel[self.tank_dofadr : self.tank_dofadr + 3]
                    )
                ),
                4,
            ),
            "broken_during_slide": int(self.metrics.broken),
        }

    def set_tank_and_flex_pose(self, pos: np.ndarray, quat: np.ndarray) -> None:
        """Place tank, all attached 2D deformable flex meshes, and molded clip studs consistently."""
        pos = np.asarray(pos, dtype=np.float64)
        quat = np.asarray(quat, dtype=np.float64)
        self.data.qpos[self.tank_qadr : self.tank_qadr + 3] = pos
        self.data.qpos[self.tank_qadr + 3 : self.tank_qadr + 7] = quat

        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)
        R = rot.reshape(3, 3)

        # Each flex vertex body has 3 slide joints (relative to its initial XML position)
        rot0 = np.zeros(9)
        mujoco.mju_quat2Mat(rot0, self.tank_quat0)
        R0 = rot0.reshape(3, 3)
        for side_name, fmeta in self.flex_sides.items():
            v_local = np.asarray(fmeta["vertices_in_tank"], dtype=np.float64)
            qadrs = self.flex_qadrs[side_name]
            for vid, qadr in enumerate(qadrs):
                p0_w = self.tank_pose0 + R0 @ v_local[vid]
                p_w = pos + R @ v_local[vid]
                self.data.qpos[qadr : qadr + 3] = p_w - p0_w
        if self.has_neg_y_ear and self.ear_meta is not None:
            ev_local = np.asarray(self.ear_meta["vertices_in_tank"], dtype=np.float64)
            for vid, qadr in enumerate(self.ear_qadrs):
                p0_w = self.tank_pose0 + R0 @ ev_local[vid]
                p_w = pos + R @ ev_local[vid]
                self.data.qpos[qadr : qadr + 3] = p_w - p0_w
        for cinfo in self.clip_boss_infos:
            qadr = cinfo["boss_qadr"]
            if qadr >= 0:
                p_boss_w = pos + R @ cinfo["boss_pos_in_tank"]
                self.data.qpos[qadr : qadr + 3] = p_boss_w
                self.data.qpos[qadr + 3 : qadr + 7] = quat
        for binfo in self.bolster_infos:
            qadr = binfo["qadr"]
            if qadr >= 0:
                p_bol_w = pos + R @ binfo["pos_in_tank"]
                self.data.qpos[qadr : qadr + 3] = p_bol_w
                self.data.qpos[qadr + 3 : qadr + 7] = quat
        self.data.qvel[:] = 0.0

    # ------------------------------------------------------------- actuation
    def base_xy(self) -> np.ndarray:
        return self.data.qpos[self.base_qadr].copy()

    def base_yaw(self) -> float:
        return float(self.data.qpos[self.base_yaw_qadr]) if self.has_base_yaw else 0.0

    def z_above_table(self, offset_m: float) -> float:
        """Convert a table-relative height offset ``offset_m`` into world Z."""
        return float(self.layout["table_height"]) + float(offset_m)

    def base_for_torso(
        self, bx: float, by: float, yaw: float
    ) -> tuple[float, float, float]:
        """Shift a nominal 95 cm base stance along ``-heading`` to preserve world shoulder XY under crouch."""
        d_sh = float(self.torso_sh_x_offset)
        if abs(d_sh) <= 1e-5:
            return float(bx), float(by), float(yaw)
        x_lo, x_hi = self.model.jnt_range[self.base_jids[0]]
        y_lo, y_hi = self.model.jnt_range[self.base_jids[1]]
        c_y, s_y = float(np.cos(yaw)), float(np.sin(yaw))
        return (
            float(np.clip(float(bx) - d_sh * c_y, float(x_lo), float(x_hi))),
            float(np.clip(float(by) - d_sh * s_y, float(y_lo), float(y_hi))),
            float(yaw),
        )

    def set_base_se2(self, x: float, y: float, yaw: float) -> None:
        """Command full SE(2) planar mobile-base target when ``base_yaw_joint`` is present."""
        if self.locked_base is not None:
            x, y, yaw = self.locked_base
        if not self.has_base_yaw:
            self.set_base(x, y)
            return
        x_lo, x_hi = self.model.jnt_range[self.base_jids[0]]
        y_lo, y_hi = self.model.jnt_range[self.base_jids[1]]
        self.data.ctrl[self.base_act[0]] = float(
            np.clip(x, float(x_lo), min(float(x_hi), 1.55))
        )
        self.data.ctrl[self.base_act[1]] = float(
            np.clip(y, max(float(y_lo), -1.80), float(y_hi))
        )
        self.data.ctrl[self.base_yaw_act] = float(np.clip(yaw, -np.pi, np.pi))

    def set_base(self, x: float, y: float) -> None:
        if self.locked_base is not None:
            x, y, _ = self.locked_base
        x_lo, x_hi = self.model.jnt_range[self.base_jids[0]]
        y_lo, y_hi = self.model.jnt_range[self.base_jids[1]]
        if self.has_base_yaw and (abs(self.base_yaw()) >= 0.25 or y <= -0.60):
            self.data.ctrl[self.base_act[0]] = float(
                np.clip(x, float(x_lo), min(float(x_hi), 1.55))
            )
            self.data.ctrl[self.base_act[1]] = float(
                np.clip(y, max(float(y_lo), -1.80), float(y_hi))
            )
            return
        x_west_min = max(float(x_lo), -0.22 - max(0.0, float(self.torso_sh_x_offset)))
        self.data.ctrl[self.base_act[0]] = float(np.clip(x, x_west_min, 0.08))
        y_max = (
            float(self.layout.get("left_conveyor", {}).get("safe_base_y_max", 0.16))
            if "left_conveyor" in self.layout
            else 0.36
        )
        self.data.ctrl[self.base_act[1]] = float(np.clip(y, -0.38, y_max))

    def lifter_static_gravity_torque(self, lifter_q3: np.ndarray) -> np.ndarray:
        """Evaluate exact static gravity torque g(q_lifter) on torso pitch joints without mutating ``self.data``."""
        self._ff_scratch.qpos[:] = self.data.qpos
        self._ff_scratch.qpos[self.lifter_qadr] = lifter_q3
        self._ff_scratch.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, self._ff_scratch)
        mujoco.mj_comPos(self.model, self._ff_scratch)
        mujoco.mj_rne(self.model, self._ff_scratch, 0, self._ff_tau_buf)
        return self._ff_tau_buf[self.lifter_dofadr].copy()

    def set_torso(
        self,
        lifter_q3: np.ndarray,
        waist_yaw: float = 0.0,
        *,
        gravity_ff: bool | None = None,
    ) -> None:
        """Command torso pitch and waist targets, applying static gravity FF for crouched stances."""
        q3 = np.asarray(lifter_q3, dtype=np.float64).copy()
        is_front_r2s = "front" in str(self.cfg.gripper_mode)
        use_ff = (
            (abs(float(q3[0])) > 0.65 or is_front_r2s)
            if gravity_ff is None
            else bool(gravity_ff)
        )
        self._torso_target_q = (q3.copy(), float(waist_yaw)) if use_ff else None
        if use_ff:
            tau_g = self.lifter_static_gravity_torque(q3)
            q_cmd = np.clip(
                q3 + np.clip(tau_g / self._lifter_kp, -0.08, 0.08),
                self._lifter_ctrl_lo,
                self._lifter_ctrl_hi,
            )
        else:
            q_cmd = q3
        for k, act in enumerate(self.lifter_act):
            self.data.ctrl[act] = float(q_cmd[k])
        self.data.ctrl[self.waist_act] = float(waist_yaw)

    _VEL_FF_QD_LIMIT_14 = np.array(
        [2.5, 2.5, 2.5, 2.5, 3.5, 3.5, 3.5] * 2, dtype=np.float64
    )
    _VEL_FF_CONTACT_FORCE_THRESHOLD_N = 4.0
    _VEL_FF_MAX_STEP_RAD = 0.35

    def _external_contact_force_norm(self, side: str) -> float:
        """Sum external contact force magnitude on the gripper subtree (inertial-spike free)."""
        sub_geoms = self._ft_subtree_geoms.get(side)
        m, d = self.model, self.data
        if not sub_geoms or int(d.ncon) == 0:
            return 0.0
        f_w = np.zeros(3, dtype=np.float64)
        cf = self._ft_cforce_buf
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            in1 = g1 in sub_geoms
            in2 = g2 in sub_geoms
            if in1 == in2:
                continue
            mujoco.mj_contactForce(m, d, ci, cf)
            frame = con.frame.reshape(3, 3)
            f_1on2_w = frame.T @ cf[:3]
            f_w += f_1on2_w if in2 else -f_1on2_w
        return float(np.linalg.norm(f_w))

    def _compute_smooth_vel_ff(
        self,
        q_cmd_14: np.ndarray,
        prev_q_cmd_14: np.ndarray,
        dt_s: float,
    ) -> np.ndarray:
        """Compute clamped finite-difference velocity FF ``dq``, zeroed per arm on >=4 N contact."""
        dq_out = np.zeros(14, dtype=np.float64)
        if float(dt_s) <= 1e-6:
            return dq_out
        q_cmd = np.asarray(q_cmd_14, dtype=np.float64).reshape(14)
        q_prev = np.asarray(prev_q_cmd_14, dtype=np.float64).reshape(14)
        for i, side in enumerate("LR"):
            sl = slice(7 * i, 7 * i + 7)
            f_ext = max(
                self._external_contact_force_norm(side),
                float(self._filtered_tank_fn.get(side, 0.0)),
            )
            if f_ext >= self._VEL_FF_CONTACT_FORCE_THRESHOLD_N:
                continue
            step = q_cmd[sl] - q_prev[sl]
            if float(np.max(np.abs(step))) > self._VEL_FF_MAX_STEP_RAD:
                continue
            dq_out[sl] = np.clip(
                step / float(dt_s),
                -self._VEL_FF_QD_LIMIT_14[sl],
                self._VEL_FF_QD_LIMIT_14[sl],
            )
        return dq_out

    def _physics_step(self) -> None:
        if self.mit is not None:
            if self.action_tick is None:
                self.mit.command(self.q_target, self.dq_target, self.grip_target)
            else:
                # Latch the expert's causal command at the policy rate. Gravity
                # compensation and both transport delays still run on the MIT clock.
                if self.action_tick % 20 == 0:
                    from feibian.tank_deflash.real2sim.vla_contract import (
                        sanitize_and_clip_action,
                    )

                    previous = (
                        self.data.qpos[self.mit.b.arm_qadr]
                        if self.held_action is None
                        else self.held_action[:14]
                    )
                    cmd = self.q_target + (
                        self.mit.kd
                        * self.mit.params.vel_ff_scale
                        * self.dq_target
                        / self.mit.kp
                    )
                    self.held_action = sanitize_and_clip_action(
                        np.r_[cmd, self.grip_target], previous
                    ).astype(float)
                    if self.cfg.use_vel_ff:
                        self._held_dq_ff = self._compute_smooth_vel_ff(
                            self.held_action[:14],
                            previous,
                            dt_s=20.0 * float(self.model.opt.timestep),
                        )
                    else:
                        self._held_dq_ff = None
                dq_cmd = (
                    self._held_dq_ff
                    if self.cfg.use_vel_ff and self._held_dq_ff is not None
                    else np.zeros(14)
                )
                self.mit.command(self.held_action[:14], dq_cmd, self.held_action[14:])
                self.action_tick += 1
        if self.substep_observer is not None:
            self.substep_observer(self)
        mujoco.mj_step(self.model, self.data)

    def _flex_contact_wrench_in_ft_site(
        self, side: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sum deformable ``<flexcomp>`` contact wrench (``F_env_on_tool``) in ``ft_site`` frame.

        MuJoCo ``cfrc_int`` force/torque sensors include rigid contacts and ``xfrc_applied``
        but exclude ``<flexcomp>`` contacts; only contacts with a flex side are summed here.
        """
        f_site = np.zeros(3, dtype=np.float64)
        t_site = np.zeros(3, dtype=np.float64)
        sid = self.ft_site[side]
        sub_geoms = self._ft_subtree_geoms.get(side)
        m, d = self.model, self.data
        if sid < 0 or not sub_geoms or int(d.ncon) == 0:
            return f_site, t_site

        p_ft = d.site_xpos[sid]
        rotation = d.site_xmat[sid].reshape(3, 3)
        f_w = np.zeros(3, dtype=np.float64)
        t_w = np.zeros(3, dtype=np.float64)
        cf = self._ft_cforce_buf
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            if con.flex[0] < 0 and con.flex[1] < 0:
                continue
            g1, g2 = int(con.geom1), int(con.geom2)
            in1 = g1 in sub_geoms
            in2 = g2 in sub_geoms
            if in1 == in2:
                continue
            mujoco.mj_contactForce(m, d, ci, cf)
            frame = con.frame.reshape(3, 3)
            f_1on2_w = frame.T @ cf[:3]
            t_1on2_w = frame.T @ cf[3:6]
            if in2:
                f_on_tool = f_1on2_w
                t_on_tool = t_1on2_w
            else:
                f_on_tool = -f_1on2_w
                t_on_tool = -t_1on2_w
            f_w += f_on_tool
            t_w += t_on_tool + np.cross(con.pos - p_ft, f_on_tool)
        return rotation.T @ f_w, rotation.T @ t_w

    def wrist_sensors(self) -> np.ndarray:
        """Return load on each wrist in its mounted sensor frame, gravity removed."""
        m, d = self.model, self.data
        out = np.zeros((2, 6))
        for i, side in enumerate("LR"):
            fa, ta = self.ft_force_adr[side], self.ft_torque_adr[side]
            if min(fa, ta) < 0:
                if self.mit:
                    raise ValueError(f"Missing wrist force/torque sensors for {side}")
                continue
            f_flex_site, t_flex_site = self._flex_contact_wrench_in_ft_site(side)
            # MuJoCo sensordata reports parent-on-tool reaction (= support - F_env_on_tool_rigid).
            # Subtracting F_env_on_tool_flex restores the complete reaction wrench before mapping.
            out[i, :3] = d.sensordata[fa : fa + 3] - f_flex_site
            out[i, 3:] = d.sensordata[ta : ta + 3] - t_flex_site
            if self.mit:
                sid = self.ft_site[side]
                body = m.site_bodyid[sid]
                rotation = d.site_xmat[sid].reshape(3, 3)
                # MuJoCo reports parent-on-tool reaction. The hardware reports
                # tool-on-sensor load. Only the robot's own distal links enter the tare.
                support = -m.body_subtreemass[body] * m.opt.gravity
                moment = np.cross(d.subtree_com[body] - d.site_xpos[sid], support)
                mount = self.mit.sensor_rotation[i]
                out[i, :3] = mount @ (rotation.T @ support - out[i, :3])
                out[i, 3:] = mount @ (rotation.T @ moment - out[i, 3:])
        return out - self.ft_tare

    def tare_wrists(self, duration_s: float = 0.5) -> None:
        """Collect unloaded samples before the first action of a stationary skill."""
        self.ft_tare.fill(0)
        samples = []
        for _ in range(max(1, round(duration_s / (10 * self.model.opt.timestep)))):
            self.step(10)
            samples.append(self.wrist_sensors())
        self.ft_tare[:] = np.mean(samples, axis=0)

    def mark_stage(self, name: str, phase: int, **fields: Any) -> None:
        """Timestamp a skill transition without exposing it in policy observations."""
        self.skill_phase = int(phase)
        self.stage_events.append(
            dict(time_s=float(self.data.time), stage=name, **fields)
        )

    def apply_policy_action(
        self, action: np.ndarray, substeps: int = 20
    ) -> EpisodeMetrics:
        """Hold a sanitized 16D target for one interval under the station controller."""
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (16,) or not np.isfinite(action).all() or substeps < 1:
            raise ValueError(
                f"Expected a finite 16D action and positive duration, got {action}, {substeps}"
            )
        for i, arm in enumerate("LR"):
            self.set_arm(arm, action[7 * i : 7 * i + 7])
            self.set_gripper(
                arm,
                self.finger_closed
                + action[14 + i] * (self.finger_open - self.finger_closed),
                slam_guard=False,
            )
        if self.mit:
            # Keep the normalized float32 command identical through a round trip.
            self.grip_target[:] = np.clip(action[14:], 0, 1)
            if self.cfg.use_vel_ff:
                prev_q = (
                    self.data.qpos[self.mit.b.arm_qadr]
                    if self._vel_ff_prev_q_cmd is None
                    else self._vel_ff_prev_q_cmd
                )
                self.dq_target[:] = self._compute_smooth_vel_ff(
                    action[:14],
                    prev_q,
                    dt_s=float(substeps) * float(self.model.opt.timestep),
                )
                self._vel_ff_prev_q_cmd = action[:14].copy()
        for offset in range(0, substeps, 10):
            self.step(min(10, substeps - offset))
        return self.metrics

    def arm_target(self, side: str) -> np.ndarray:
        """Return requested angles, independent of actuator units."""
        return self.q_target.reshape(2, 7)["LR".index(side)].copy()

    def set_arm(self, side: str, q: np.ndarray) -> None:
        """Command joint targets with standard robot gravity feedforward (still strictly capped by URDF torque limits)."""
        i = "LR".index(side)
        self.q_target.reshape(2, 7)[i] = q
        self.dq_target.reshape(2, 7)[i] = 0
        if self.mit:
            return
        acts = self.arm_act[side]
        kp = np.maximum(self.model.actuator_gainprm[acts, 0], 1.0)
        # Feedforward gravity compensation eliminates ~3 cm static sag without inflating torque limits
        tau_g = self.data.qfrc_bias[self.arm_dofadr[side]]
        q_ff = np.asarray(q, dtype=np.float64) + np.clip(tau_g / kp, -0.18, 0.18)
        for k, act in enumerate(acts):
            lo, hi = self.model.actuator_ctrlrange[act]
            self.data.ctrl[act] = float(np.clip(q_ff[k], lo, hi))

    def reset_arm_ff_history(self, side: str | None = None) -> None:
        """Clear velocity-feedforward reference history after discrete mode switches or grasp handoffs."""
        if side is None:
            self._prev_qdes_ff = {"L": None, "R": None}
        else:
            self._prev_qdes_ff[side] = None

    def arm_static_gravity_torque(self, side: str, q_des: np.ndarray) -> np.ndarray:
        """Evaluate exact static gravity torque g(q_des) for ``side`` without mutating ``self.data``."""
        self._ff_scratch.qpos[:] = self.data.qpos
        self._ff_scratch.qpos[self.arm_qadr[side]] = q_des
        self._ff_scratch.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, self._ff_scratch)
        mujoco.mj_comPos(self.model, self._ff_scratch)
        mujoco.mj_rne(self.model, self._ff_scratch, 0, self._ff_tau_buf)
        return self._ff_tau_buf[self.arm_dofadr[side]].copy()

    def command_arm_ff(
        self,
        side: str,
        q_des: np.ndarray,
        *,
        dt_s: float = 0.020,
        qdot_des: np.ndarray | None = None,
        vel_gain: float = 0.85,
        use_exact_gravity: bool = True,
    ) -> np.ndarray:
        """Command joint targets with exact static gravity + velocity-damping feedforward.

        Inverts MuJoCo ``<position kp dampratio>`` braking ``tau = kp*(ctrl-q) - kd*qdot`` via
        ``ctrl = q_des + (g(q_des) + vel_gain * kd * qdot_des) / kp``. Callers must invoke
        ``reset_arm_ff_history(side)`` after any discontinuous jump in ``q_des``.
        """
        q_d = np.asarray(q_des, dtype=np.float64).copy()
        tau_g = (
            self.arm_static_gravity_torque(side, q_d)
            if use_exact_gravity
            else self.data.qfrc_bias[self.arm_dofadr[side]]
        )
        if qdot_des is None:
            prev = self._prev_qdes_ff[side]
            qdot = (
                np.zeros(7, dtype=np.float64)
                if prev is None
                else np.clip((q_d - prev) / max(dt_s, 1e-3), -2.5, 2.5)
            )
        else:
            qdot = np.clip(np.asarray(qdot_des, dtype=np.float64), -2.5, 2.5)
        i = "LR".index(side)
        self.q_target.reshape(2, 7)[i] = q_d
        self.dq_target.reshape(2, 7)[i] = float(vel_gain) * qdot
        if self.mit:
            self._prev_qdes_ff[side] = q_d
            return q_d
        dq_ff = (tau_g + float(vel_gain) * self._arm_kd[side] * qdot) / self._arm_kp[
            side
        ]
        q_cmd = np.clip(
            q_d + np.clip(dq_ff, -0.35, 0.35),
            self._arm_ctrl_lo[side],
            self._arm_ctrl_hi[side],
        )
        self.data.ctrl[self.arm_act[side]] = q_cmd
        self._prev_qdes_ff[side] = q_d
        return q_cmd

    def set_gripper(
        self, side: str, opening: float, *, slam_guard: bool = True
    ) -> None:
        """Set jaw closure (``self.finger_open`` to ``self.finger_closed``) with slam guard."""
        cmd = float(np.clip(opening, self.finger_open, self.finger_closed))
        if slam_guard:
            fq = self.data.qpos[self.finger_qadr[side]]
            fdq = self.data.qvel[self.finger_dofadr[side]]
            margin = self.finger_closed - fq
            if float(np.min(margin - fdq * 0.02)) < 0.0005 and cmd > float(np.max(fq)):
                cmd = min(cmd, self.finger_closed - 0.001)
        self.grip_target["LR".index(side)] = (self.finger_closed - cmd) / (
            self.finger_closed - self.finger_open
        )
        if not self.mit:
            for act in self.finger_act[side]:
                self.data.ctrl[act] = cmd

    def gripper_qpos(self, side: str) -> np.ndarray:
        return self.data.qpos[self.finger_qadr[side]].copy()

    def _apply_rear_conveyor_transport(self) -> None:
        """Convey any detached flash skirt resting on the left-side silver slat scrap conveyor along +Y."""
        if (
            not self.cfg.enable_conveyor
            or self._rear_conv_geom < 0
            or self._conv_cfg_cached is None
        ):
            return
        x0, x1, y0, y1, ym, z_mid, slope_tan, belt_v = self._conv_cfg_cached
        d = self.data
        eq_act = d.eq_active
        qvel = d.qvel
        for side_name, eq_arr in self._seam_eq_arr.items():
            # Only convey fully detached flash skirts (never tug an attached skirt)
            if np.any(eq_act[eq_arr] > 0.5):
                continue
            adr = self.flex_vert_offset[side_name]
            cnt = self.flex_vert_count[side_name]
            verts = d.flexvert_xpos[adr : adr + cnt]
            in_xy = (
                (verts[:, 0] >= x0)
                & (verts[:, 0] <= x1)
                & (verts[:, 1] >= y0)
                & (verts[:, 1] <= y1)
            )
            if not np.any(in_xy):
                continue
            z_belt = z_mid + (verts[:, 1] - ym) * slope_tan
            dz = verts[:, 2] - z_belt
            on_belt = in_xy & (dz >= -0.025) & (dz <= 0.055)
            on_belt_count = int(np.count_nonzero(on_belt))
            if on_belt_count > 0:
                idx = self._flex_dof_idx[side_name][on_belt]
                qvel[idx] = 0.85 * qvel[idx] + 0.15 * belt_v
            # Track continuous conveyor travel once >=25% of detached skirt vertices rest on the moving slats
            if on_belt_count >= max(4, cnt // 4):
                cy = float(verts[:, 1].mean())
                if self._conv_y_start[side_name] is None:
                    self._conv_y_start[side_name] = cy
                self._conv_y_max[side_name] = (
                    cy
                    if self._conv_y_max[side_name] is None
                    else max(self._conv_y_max[side_name], cy)
                )
        if self.has_neg_y_ear and not np.any(eq_act[self._ear_seam_eq_arr] > 0.5):
            everts = d.flexvert_xpos[
                self.ear_vert_offset : self.ear_vert_offset + self.ear_vert_count
            ]
            in_xy = (
                (everts[:, 0] >= x0)
                & (everts[:, 0] <= x1)
                & (everts[:, 1] >= y0)
                & (everts[:, 1] <= y1)
            )
            if np.any(in_xy):
                z_belt = z_mid + (everts[:, 1] - ym) * slope_tan
                dz = everts[:, 2] - z_belt
                on_belt = in_xy & (dz >= -0.025) & (dz <= 0.055)
                if np.any(on_belt):
                    idx = self._ear_dof_idx[on_belt]
                    qvel[idx] = 0.85 * qvel[idx] + 0.15 * belt_v

    def whole_body_tank_contacts(
        self,
    ) -> tuple[float, float, bool, float, dict[str, float]]:
        """Audit ALL robot links contacting the tank at the current substep.

        Returns ``(total_robot_fn, non_hand_fn, soft_top_hit, tank_tilt_deg, link_forces)``.
        """
        cforce = np.zeros(6, dtype=np.float64)
        R_tank = self.tank_rotmat()
        p_tank = self.data.xpos[self.tank_body]
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(R_tank[2, 2], -1.0, 1.0))))
        total_fn = 0.0
        non_hand_fn = 0.0
        soft_top_hit = False
        link_forces: dict[str, float] = {}
        z_top_lim = float(self.cfg.soft_top_z_local_m)
        press_arm_active = (
            self._active_front_press[0]
            if self._active_front_press is not None
            else None
        )
        press_side_active = (
            self._active_front_press[1]
            if self._active_front_press is not None
            else None
        )
        press_hand_geoms = (
            self.hand_geom_ids[press_arm_active]
            if press_arm_active is not None
            else set()
        )
        z_zone = (
            self.front_edge_press_zones.get(f"{press_side_active}_front_edge")
            if press_side_active is not None
            else None
        )
        press_hand_top_fn = 0.0
        top_contacts_to_check: list[tuple[int, np.ndarray, float]] = []

        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            a, b = int(con.geom1), int(con.geom2)
            if a in self.tank_geom_ids and b in self.robot_all_geom_ids:
                rg = b
            elif b in self.tank_geom_ids and a in self.robot_all_geom_ids:
                rg = a
            else:
                continue
            mujoco.mj_contactForce(self.model, self.data, ci, cforce)
            fn = float(abs(cforce[0]))
            total_fn += fn
            bn = self.robot_all_geom_ids[rg]
            link_forces[bn] = link_forces.get(bn, 0.0) + fn
            if rg in self.robot_non_hand_geom_ids:
                non_hand_fn += fn
            if fn > 3.0:
                p_loc = R_tank.T @ (con.pos - p_tank)
                if float(p_loc[2]) > z_top_lim:
                    top_contacts_to_check.append((rg, p_loc, fn))
                    if rg in press_hand_geoms:
                        press_hand_top_fn += fn

        self._last_press_top_fn = press_hand_top_fn
        for rg, p_loc, fn in top_contacts_to_check:
            in_front_press = False
            if z_zone is not None and (rg in press_hand_geoms):
                ylo, yhi = z_zone["allowed_y_band_in_tank"]
                if (ylo <= float(p_loc[1]) <= yhi) and (
                    -0.21 <= float(p_loc[0]) <= 0.19
                ):
                    in_front_press = True
            if not in_front_press:
                soft_top_hit = True
        return total_fn, non_hand_fn, soft_top_hit, tilt_deg, link_forces

    def whole_body_conveyor_contacts(self) -> tuple[float, dict[str, float]]:
        """Audit ALL robot links (base, torso, arms, hands) contacting any left-conveyor geom."""
        if not self.conveyor_geom_ids:
            return 0.0, {}
        cforce = np.zeros(6, dtype=np.float64)
        total_fn = 0.0
        pair_forces: dict[str, float] = {}
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            a, b = int(con.geom1), int(con.geom2)
            if a in self.conveyor_geom_ids and b in self.robot_all_geom_ids:
                cg, rg = a, b
            elif b in self.conveyor_geom_ids and a in self.robot_all_geom_ids:
                cg, rg = b, a
            else:
                continue
            mujoco.mj_contactForce(self.model, self.data, ci, cforce)
            fn = float(abs(cforce[0]))
            total_fn += fn
            key = f"{self.robot_all_geom_ids[rg]}->{self.conveyor_geom_ids[cg]}"
            pair_forces[key] = pair_forces.get(key, 0.0) + fn
        return total_fn, pair_forces

    def whole_body_table_contacts(self) -> tuple[float, dict[str, float]]:
        """Audit ALL robot links (base, lifter, torso, arms, hands) contacting any workbench table geom."""
        if not self.table_geom_ids:
            return 0.0, {}
        cforce = np.zeros(6, dtype=np.float64)
        total_fn = 0.0
        pair_forces: dict[str, float] = {}
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            a, b = int(con.geom1), int(con.geom2)
            if a in self.table_geom_ids and b in self.robot_all_geom_ids:
                tg, rg = a, b
            elif b in self.table_geom_ids and a in self.robot_all_geom_ids:
                tg, rg = b, a
            else:
                continue
            mujoco.mj_contactForce(self.model, self.data, ci, cforce)
            fn = float(abs(cforce[0]))
            total_fn += fn
            key = f"{self.robot_all_geom_ids[rg]}->{self.table_geom_ids[tg]}"
            pair_forces[key] = pair_forces.get(key, 0.0) + fn
        return total_fn, pair_forces

    def mark_conveyor_release_clamp(self, arm: str, flash_side: str) -> bool:
        """Verify genuine dual-jaw clamping (>= 15 N) directly over the left conveyor slats right before opening jaws."""
        conv = self.layout.get("left_conveyor") or self.layout.get("rear_conveyor")
        if not conv:
            return False
        tcp = self.data.site_xpos[self.tcp_site[arm]]
        x0, x1 = conv["x_range"]
        y0, _ = conv["y_range"]
        over_belt = (x0 - 0.08 <= float(tcp[0]) <= x1 + 0.08) and (
            float(tcp[1]) >= y0 - 0.02
        )
        dual_ok, cfn, _, _ = self.flash_clamp_detail(arm, flash_side)
        ok = bool(over_belt and dual_ok and cfn >= 15.0)
        if ok:
            self._carry_clamped_release[flash_side] = True
            self.metrics.carry_clamped_neg_y = bool(
                self._carry_clamped_release["neg_y"]
            )
            self.metrics.carry_clamped_pos_y = bool(
                self._carry_clamped_release["pos_y"]
            )
        return ok

    def _scan_substep_contacts(
        self,
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        float,
        float,
        float,
        float,
        float,
        bool,
        float,
        dict[tuple[str, str], tuple[bool, float]],
    ]:
        """Single-pass substep audit over ``data.ncon`` replacing 11 redundant scans.

        Returns ``(wrenches_lr, hand_tank_fn_lr, wb_tank_fn, press_top_fn, non_hand_fn,
        conv_fn, table_fn, soft_top_hit, tilt_deg, clamp_map)``.
        """
        m = self.model
        d = self.data
        cforce = self._cforce_buf

        # Base 6-axis F/T sensor wrenches in world frame (distal flex contacts added below)
        f_w = {}
        t_w = {}
        p_ft = {}
        R_tcp = {}
        for side in ("L", "R"):
            f_adr = self.ft_force_adr[side]
            t_adr = self.ft_torque_adr[side]
            R_tcp[side] = d.site_xmat[self.tcp_site[side]].reshape(3, 3)
            if f_adr >= 0 and t_adr >= 0:
                R_ft = d.site_xmat[self.ft_site[side]].reshape(3, 3)
                p_ft[side] = d.site_xpos[self.ft_site[side]]
                f_w[side] = R_ft @ d.sensordata[f_adr : f_adr + 3]
                t_w[side] = R_ft @ d.sensordata[t_adr : t_adr + 3]
            else:
                p_ft[side] = np.zeros(3, dtype=np.float64)
                f_w[side] = np.zeros(3, dtype=np.float64)
                t_w[side] = np.zeros(3, dtype=np.float64)

        hand_L = self.hand_geom_ids["L"]
        hand_R = self.hand_geom_ids["R"]
        f1_L, f2_L = self.finger_geom_ids["L"]
        f1_R, f2_R = self.finger_geom_ids["R"]
        tank_g = self.tank_geom_ids
        robot_all = self.robot_all_geom_ids
        robot_nh = self.robot_non_hand_geom_ids
        conv_g = self.conveyor_geom_ids
        table_g = self.table_geom_ids
        fid_to_side = self._fid_to_side

        R_tank = d.xmat[self.tank_body].reshape(3, 3)
        p_tank = d.xpos[self.tank_body]
        r22 = float(R_tank[2, 2])
        tilt_deg = math.degrees(
            math.acos(-1.0 if r22 < -1.0 else (1.0 if r22 > 1.0 else r22))
        )
        z_top_lim = float(self.cfg.soft_top_z_local_m)
        press_arm_active = (
            self._active_front_press[0]
            if self._active_front_press is not None
            else None
        )
        press_side_active = (
            self._active_front_press[1]
            if self._active_front_press is not None
            else None
        )
        press_hand_geoms = (
            self.hand_geom_ids[press_arm_active] if press_arm_active is not None else ()
        )
        z_zone = (
            self.front_edge_press_zones.get(f"{press_side_active}_front_edge")
            if press_side_active is not None
            else None
        )

        tfn_L = 0.0
        tfn_R = 0.0
        wb_tank_fn = 0.0
        non_hand_fn = 0.0
        metal_hand_fn = 0.0
        press_top_fn = 0.0
        conv_fn = 0.0
        table_fn = 0.0
        soft_top_hit = False
        metal_hand_g = self.metal_hand_geom_ids
        # Clamp accumulators: (arm, flash_side) -> [n1, n2, fn_sum]
        cl_n1 = {
            ("L", "neg_y"): 0,
            ("L", "pos_y"): 0,
            ("R", "neg_y"): 0,
            ("R", "pos_y"): 0,
        }
        cl_n2 = {
            ("L", "neg_y"): 0,
            ("L", "pos_y"): 0,
            ("R", "neg_y"): 0,
            ("R", "pos_y"): 0,
        }
        cl_fn = {
            ("L", "neg_y"): 0.0,
            ("L", "pos_y"): 0.0,
            ("R", "neg_y"): 0.0,
            ("R", "pos_y"): 0.0,
        }

        ncon = int(d.ncon)
        if ncon > 0:
            con_arr = d.contact
            g1_arr = con_arr.geom1
            g2_arr = con_arr.geom2
            fl_arr = con_arr.flex
            gmask_rob = self._gmask_robot_all
            relevant = gmask_rob[g1_arr] | gmask_rob[g2_arr]
            rel_idxs = np.flatnonzero(relevant)
            if rel_idxs.size > 0:
                pos_arr = con_arr.pos
                frame_arr = con_arr.frame
                for ci_np in rel_idxs:
                    ci = int(ci_np)
                    f0 = int(fl_arr[ci, 0])
                    f1 = int(fl_arr[ci, 1])
                    a = int(g1_arr[ci])
                    b = int(g2_arr[ci])

                    if f0 >= 0 or f1 >= 0:
                        if a in hand_L or b in hand_L:
                            side_hit = "L"
                            hg = hand_L
                        elif a in hand_R or b in hand_R:
                            side_hit = "R"
                            hg = hand_R
                        else:
                            # A skirt striking the lifter is a non-hand collision.
                            mujoco.mj_contactForce(m, d, ci, cforce)
                            fn = abs(float(cforce[0]))
                            non_hand_fn += fn
                            wb_tank_fn += fn
                            if fn > 3.0:
                                self.metrics.first_failures_s.setdefault(
                                    "non_hand", float(d.time)
                                )
                            continue
                        mujoco.mj_contactForce(m, d, ci, cforce)
                        c0 = float(cforce[0])
                        c1 = float(cforce[1])
                        c2 = float(cforce[2])
                        fn_abs = -c0 if c0 < 0.0 else c0
                        camera = self._camera_geoms.get(max(a, b))
                        if camera and fn_abs > 0:
                            peaks = self.metrics.camera_flash_peak_n
                            peaks[camera] = max(peaks.get(camera, 0.0), fn_abs)
                        fr = frame_arr[ci]
                        fx = float(fr[0]) * c0 + float(fr[3]) * c1 + float(fr[6]) * c2
                        fy = float(fr[1]) * c0 + float(fr[4]) * c1 + float(fr[7]) * c2
                        fz = float(fr[2]) * c0 + float(fr[5]) * c1 + float(fr[8]) * c2
                        if b in hg:
                            fx, fy, fz = -fx, -fy, -fz
                        fw_s = f_w[side_hit]
                        fw_s[0] += fx
                        fw_s[1] += fy
                        fw_s[2] += fz
                        cp = pos_arr[ci]
                        pf = p_ft[side_hit]
                        rx = float(cp[0]) - float(pf[0])
                        ry = float(cp[1]) - float(pf[1])
                        rz = float(cp[2]) - float(pf[2])
                        tw_s = t_w[side_hit]
                        tw_s[0] += ry * fz - rz * fy
                        tw_s[1] += rz * fx - rx * fz
                        tw_s[2] += rx * fy - ry * fx

                        sname = fid_to_side.get(f0) if f0 >= 0 else fid_to_side.get(f1)
                        if sname is not None:
                            g1, g2 = (f1_L, f2_L) if side_hit == "L" else (f1_R, f2_R)
                            on1 = (a in g1) or (b in g1)
                            on2 = (a in g2) or (b in g2)
                            if on1 or on2:
                                key = (side_hit, sname)
                                cl_fn[key] += fn_abs
                                if on1:
                                    cl_n1[key] += 1
                                if on2:
                                    cl_n2[key] += 1
                        continue

                    if a in robot_all:
                        rg, og = a, b
                    elif b in robot_all:
                        rg, og = b, a
                    else:
                        continue

                    if og in robot_all and self.mit:
                        mujoco.mj_contactForce(m, d, ci, cforce)
                        if abs(cforce[0]) > 3:
                            if "self_contact" not in self.metrics.first_failures_s:
                                self.stage_events.append(
                                    {
                                        "time_s": float(d.time),
                                        "stage": "self_contact",
                                        "geoms": [
                                            m.geom(g).name or robot_all[g]
                                            for g in (a, b)
                                        ],
                                        "normal_n": float(abs(cforce[0])),
                                    }
                                )
                            self.metrics.first_failures_s.setdefault(
                                "self_contact", float(d.time)
                            )
                    if og in tank_g:
                        mujoco.mj_contactForce(m, d, ci, cforce)
                        fn = abs(float(cforce[0]))
                        wb_tank_fn += fn
                        if rg in hand_L:
                            tfn_L += fn
                        elif rg in hand_R:
                            tfn_R += fn
                        if rg in robot_nh:
                            non_hand_fn += fn
                        if rg in metal_hand_g:
                            metal_hand_fn += fn
                        if fn > 3.0:
                            p_loc = R_tank.T @ (pos_arr[ci] - p_tank)
                            if float(p_loc[2]) > z_top_lim:
                                if rg in press_hand_geoms:
                                    press_top_fn += fn
                                in_front = False
                                if z_zone is not None and (rg in press_hand_geoms):
                                    ylo, yhi = z_zone["allowed_y_band_in_tank"]
                                    if (ylo <= float(p_loc[1]) <= yhi) and (
                                        -0.21 <= float(p_loc[0]) <= 0.19
                                    ):
                                        in_front = True
                                if not in_front:
                                    soft_top_hit = True
                    elif og in conv_g:
                        mujoco.mj_contactForce(m, d, ci, cforce)
                        conv_fn += abs(float(cforce[0]))
                    elif og in table_g:
                        mujoco.mj_contactForce(m, d, ci, cforce)
                        table_fn += abs(float(cforce[0]))

        self._last_press_top_fn = press_top_fn
        wrenches = {
            side: np.concatenate([R_tcp[side].T @ f_w[side], R_tcp[side].T @ t_w[side]])
            for side in ("L", "R")
        }
        clamp_map = {k: (cl_n1[k] > 0 and cl_n2[k] > 0, cl_fn[k]) for k in cl_n1}
        return (
            wrenches,
            {"L": tfn_L, "R": tfn_R},
            wb_tank_fn,
            press_top_fn,
            non_hand_fn,
            metal_hand_fn,
            conv_fn,
            table_fn,
            soft_top_hit,
            tilt_deg,
            clamp_map,
        )

    def step(self, n_substeps: int | None = None) -> EpisodeMetrics:
        n = n_substeps or self.cfg.control_decim
        acc_L = np.zeros(6, dtype=np.float64)
        acc_R = np.zeros(6, dtype=np.float64)
        tfn_L = 0.0
        tfn_R = 0.0
        wb_total_sum = 0.0
        wb_press_top_sum = 0.0
        wb_non_hand_max = 0.0
        wb_metal_hand_max = 0.0
        wb_conv_max = 0.0
        wb_table_max = 0.0
        wb_soft_top = False
        wb_tilt_max = 0.0
        tau_util_max = 0.0
        acts_L = self.arm_act["L"]
        acts_R = self.arm_act["R"]
        lim_L = self._arm_force_lim["L"]
        lim_R = self._arm_force_lim["R"]

        if self._torso_target_q is not None:
            q3_tgt, _ = self._torso_target_q
            tau_g_l = self.data.qfrc_bias[self.lifter_dofadr]
            q_l_ff = np.clip(
                q3_tgt + np.clip(tau_g_l / self._lifter_kp, -0.08, 0.08),
                self._lifter_ctrl_lo,
                self._lifter_ctrl_hi,
            )
            self.data.ctrl[self.lifter_act] = q_l_ff

        for _ in range(n):
            self._apply_flash_adhesion_forces(self._last_clamp_map)
            self._physics_step()
            (
                wrenches,
                hand_tfn,
                tot_fn,
                press_top_fn,
                nh_fn,
                mh_fn,
                conv_fn,
                table_fn,
                top_hit,
                tilt_deg,
                clamp_map,
            ) = self._scan_substep_contacts()
            if self.mit:
                for key, value in (
                    ("table", table_fn),
                    ("metal", mh_fn),
                    ("non_hand", nh_fn),
                    ("conveyor", conv_fn),
                ):
                    if value > 3:
                        self.metrics.first_failures_s.setdefault(
                            key, float(self.data.time)
                        )
                if top_hit:
                    self.metrics.first_failures_s.setdefault(
                        "soft_top", float(self.data.time)
                    )
            self._last_clamp_map = clamp_map
            self._update_seam_fracture(clamp_map=clamp_map)
            if self.post_step_observer is not None:
                self.post_step_observer(self, hand_tfn)
            self._apply_rear_conveyor_transport()
            acc_L += wrenches["L"]
            acc_R += wrenches["R"]
            tfn_L += hand_tfn["L"]
            tfn_R += hand_tfn["R"]
            wb_total_sum += tot_fn
            wb_press_top_sum += press_top_fn
            if nh_fn > wb_non_hand_max:
                wb_non_hand_max = nh_fn
            if mh_fn > wb_metal_hand_max:
                wb_metal_hand_max = mh_fn
            if conv_fn > wb_conv_max:
                wb_conv_max = conv_fn
            if table_fn > wb_table_max:
                wb_table_max = table_fn
            if top_hit:
                wb_soft_top = True
            # Descent follows the inclined chute. Latch the tabletop audit at
            # the join or first robot contact, even if the tank later rebounds.
            if self.arrival is not None and self.arrival["table_start_s"] is None:
                join = self.layout.get("chute", {}).get("join_y", 0.78)
                if (
                    self.data.xpos[self.tank_body, 1] <= join
                    or tot_fn > 0
                    or any(load > 0 for _, load in clamp_map.values())
                ):
                    self.arrival["table_start_s"] = float(self.data.time)
                else:
                    self.arrival["chute_peak_tilt_deg"] = max(
                        self.arrival["chute_peak_tilt_deg"], tilt_deg
                    )
            if self.arrival is None or self.arrival["table_start_s"] is not None:
                wb_tilt_max = max(wb_tilt_max, tilt_deg)
                if tilt_deg > self.cfg.max_tank_tilt_limit_deg:
                    self.metrics.first_failures_s.setdefault(
                        "tilt", float(self.data.time)
                    )
            u_l = (
                float(np.max(np.abs(self.data.actuator_force[acts_L]) / lim_L)) * 100.0
            )
            u_r = (
                float(np.max(np.abs(self.data.actuator_force[acts_R]) / lim_R)) * 100.0
            )
            if u_l > tau_util_max:
                tau_util_max = u_l
            if u_r > tau_util_max:
                tau_util_max = u_r
        # 50 Hz anti-aliased wrist F/T & tank contact force window (matches real industrial F/T filtering)
        wb_press_top_avg = wb_press_top_sum / float(n)
        if self._active_front_press is not None:
            press_side_active = self._active_front_press[1]
            if wb_press_top_avg > self.cfg.max_press_force_limit_n:
                wb_soft_top = True
            elif wb_press_top_avg >= 12.0:
                self._front_edge_pressed[press_side_active] = True
        self._filtered_wrench["L"] = acc_L / float(n)
        self._filtered_wrench["R"] = acc_R / float(n)
        self._filtered_tank_fn["L"] = tfn_L / float(n)
        self._filtered_tank_fn["R"] = tfn_R / float(n)
        self._wb_peak_fn_step = wb_total_sum / float(n)
        self._wb_non_hand_fn_step = wb_non_hand_max
        self._wb_metal_hand_fn_step = wb_metal_hand_max
        self._wb_conv_fn_step = wb_conv_max
        self._wb_table_fn_step = wb_table_max
        self._wb_soft_top_step = wb_soft_top
        self._wb_tilt_deg_step = wb_tilt_max
        self._arm_torque_util_step = tau_util_max
        self._update_metrics()
        return self.metrics

    # ----------------------------------------------------- seam fracture & contacts
    def seam_force_vectors(self) -> np.ndarray:
        """World-frame 3D force vector (N) carried by each ``<connect>`` equality constraint."""
        fvecs = np.zeros((self.model.neq, 3), dtype=np.float64)
        nefc = int(self.data.nefc)
        if nefc == 0:
            return fvecs
        eq_type = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        etypes = self.data.efc_type[:nefc]
        mask = etypes == eq_type
        if not np.any(mask):
            return fvecs
        eids = self.data.efc_id[:nefc][mask]
        eforce = self.data.efc_force[:nefc][mask]
        n_rows = int(eids.shape[0])
        if n_rows % 3 == 0:
            e0 = eids[0::3]
            if np.array_equal(e0, eids[1::3]) and np.array_equal(e0, eids[2::3]):
                fvecs[e0] = eforce.reshape(-1, 3)
                return fvecs
        counts = np.zeros(self.model.neq, dtype=np.int32)
        for ci in range(n_rows):
            eid = int(eids[ci])
            axis = int(counts[eid])
            if axis < 3:
                fvecs[eid, axis] = float(eforce[ci])
            counts[eid] = axis + 1
        return fvecs

    def seam_forces(self) -> np.ndarray:
        """Translational fracture force magnitude (N) carried by each ``<connect>`` constraint."""
        return np.linalg.norm(self.seam_force_vectors(), axis=1)

    def _update_seam_fracture(
        self, clamp_map: dict[tuple[str, str], tuple[bool, float]] | None = None
    ) -> None:
        """Cohesive-zone fracture with CAD Omega-keyhole directional snap-clip locking and +X fragile ear."""
        f_vecs = self.seam_force_vectors()
        forces = np.sqrt(np.einsum("ij,ij->i", f_vecs, f_vecs))
        R_tank = self.data.xmat[self.tank_body].reshape(3, 3)
        dt = float(self.model.opt.timestep)
        t_now = float(self.data.time)
        heal = float(self.cfg.damage_heal_rate_n)
        interior_mult = float(self.cfg.interior_strength_mult)
        peel_ref_deg = max(float(self.cfg.clip_peel_angle_ref_deg), 1.0)
        lock_mult = float(self.cfg.clip_inplane_lock_mult)
        pair_shield = float(self.cfg.clip_neighbor_shield_mult)
        clip_int_mult = float(self.cfg.clip_interior_shield_mult)

        # Refresh verified dual-jaw clamping timestamps per flash side BEFORE checking fractures
        pos_y_clamp_arms = []
        if clamp_map is not None:
            for side_name in ("neg_y", "pos_y"):
                for arm in ("L", "R"):
                    cl, cfn = clamp_map[(arm, side_name)]
                    if cl and cfn >= 25.0:
                        self._last_clamped_time[side_name] = t_now
                        if side_name == "pos_y":
                            pos_y_clamp_arms.append(arm)
        else:
            for side_name in ("neg_y", "pos_y"):
                for arm in ("L", "R"):
                    cl, cfn, _, _ = self.flash_clamp_detail(arm, side_name)
                    if cl and cfn >= 25.0:
                        self._last_clamped_time[side_name] = t_now
                        if side_name == "pos_y":
                            pos_y_clamp_arms.append(arm)

        # +Y short-flash mid-sheet tear physics: long unsupported span (>0.34 m) under sustained pull tears thin relief neck
        pos_y_eqs = self.seam_eqs.get("pos_y", [])
        if pos_y_eqs and pos_y_clamp_arms:
            pos_y_act = [
                i for i, eq in enumerate(pos_y_eqs) if self.data.eq_active[eq] > 0.5
            ]
            if pos_y_act and len(pos_y_act) < len(pos_y_eqs):
                adr_py = self.flex_vert_offset["pos_y"]
                act_pts_py = self.data.flexvert_xpos[
                    adr_py + np.asarray(pos_y_act, dtype=np.int32)
                ]
                f_tear_thr = (
                    float(self.cfg.pos_y_sheet_tear_force_cooled_n)
                    if self.episode_thermal_state == "cooled"
                    else float(self.cfg.pos_y_sheet_tear_force_warm_n)
                )
                span_ref = max(float(self.cfg.pos_y_sheet_tear_span_m), 0.05)
                rate = 0.0
                for arm in pos_y_clamp_arms:
                    tcp = self.data.site_xpos[self.tcp_site[arm]]
                    span = float(np.min(np.linalg.norm(act_pts_py - tcp, axis=1)))
                    self._pos_y_max_clamp_span_m = max(
                        self._pos_y_max_clamp_span_m, span
                    )
                    load = float(np.linalg.norm(self._filtered_wrench[arm][:3]))
                    if span > span_ref:
                        rate = max(rate, (load - f_tear_thr) * span / span_ref)
                if rate > 0:
                    self._pos_y_sheet_tear_damage += rate * dt
                    if self._pos_y_sheet_tear_damage > self._pos_y_sheet_tear_peak_ns:
                        self._pos_y_sheet_tear_peak_ns = self._pos_y_sheet_tear_damage
                    if self._pos_y_sheet_tear_damage >= float(
                        self.cfg.pos_y_sheet_tear_impulse_ns
                    ):
                        self._pos_y_sheet_torn = True
                else:
                    self._pos_y_sheet_tear_damage = max(
                        0.0, self._pos_y_sheet_tear_damage - heal * dt
                    )

        # 1. Main parting seams (-Y with 3 CAD Omega-keyhole clips; +Y with bridged relief band)
        eq_act_arr = self.data.eq_active
        for side_name, eq_list in self.seam_eqs.items():
            n_eq = len(eq_list)
            cols = self.seam_col_indices.get(side_name, list(range(n_eq)))
            active_snap = [bool(eq_act_arr[eq]) for eq in eq_list]
            if not any(active_snap):
                continue
            front_idxs = self._front_apron_idxs[side_name]
            front_apron_peeled = (
                sum(1 for i in front_idxs if not active_snap[i])
                >= max(1, len(front_idxs) // 2)
                if front_idxs
                else True
            )
            for idx, eq in enumerate(eq_list):
                if not active_snap[idx]:
                    continue
                left_torn = (idx == 0) or (not active_snap[idx - 1])
                right_torn = (idx == n_eq - 1) or (not active_snap[idx + 1])
                near_window = (idx > 0 and abs(cols[idx] - cols[idx - 1]) > 1) or (
                    idx + 1 < n_eq and abs(cols[idx + 1] - cols[idx]) > 1
                )
                is_crack_tip = left_torn or right_torn
                f = float(forces[eq])
                self.metrics.peak_seam_node_force = max(
                    self.metrics.peak_seam_node_force, f
                )

                if eq in self.clip_eq_meta:
                    cinfo = self.clip_eq_meta[eq]
                    cname = cinfo["name"]
                    self._clip_peak_forces[cname] = max(
                        self._clip_peak_forces.get(cname, 0.0), f
                    )
                    # Decompose 3D clip force into out-of-plane peel (±Z) vs in-plane shear/pull
                    n_peel = R_tank @ cinfo["flange_normal_local"]
                    f_peel = abs(float(np.dot(f_vecs[eq], n_peel)))
                    f_plane = float(
                        np.linalg.norm(
                            f_vecs[eq] - float(np.dot(f_vecs[eq], n_peel)) * n_peel
                        )
                    )
                    peel_deg = float(np.rad2deg(np.arctan2(f_peel, max(f_plane, 1e-6))))
                    alpha_peel = float(np.clip(peel_deg / peel_ref_deg, 0.0, 1.0))
                    dir_mult = 1.0 + (1.0 - alpha_peel) * (lock_mult - 1.0)

                    # -X double-clip arm requires sequential peel arriving from an already-peeled
                    # front apron (right_torn AND >=50% front_apron torn); direct -X pull locks >135 N (vid2 0:04-0:13)!
                    if cinfo.get("zone") == "neg_x_clip_arm" and not (
                        right_torn and front_apron_peeled
                    ):
                        wrong_side_mult = float(self.cfg.clip_wrong_side_lock_mult)
                    else:
                        wrong_side_mult = 1.0

                    paired_eq = cinfo.get("paired_clip_eq_id")
                    paired_locked = (
                        paired_eq is not None
                        and self.data.eq_active[paired_eq] > 0.5
                        and ((not is_crack_tip) or alpha_peel < 0.5)
                    )
                    p_mult = pair_shield if paired_locked else 1.0
                    c_mult = 1.0 if is_crack_tip else clip_int_mult
                    f_eff = (
                        self.eq_break_force[eq]
                        * dir_mult
                        * wrong_side_mult
                        * p_mult
                        * c_mult
                    )
                else:
                    z_side = self.seam_zones.get(side_name, [])
                    zone_i = z_side[idx] if idx < len(z_side) else ""
                    seam_mult = (
                        1.0
                        if is_crack_tip
                        else (
                            1.45
                            if (
                                near_window
                                or (
                                    self.is_lpg300_latest
                                    and bool(pos_y_clamp_arms)
                                    and zone_i == "pos_y_relief_weak"
                                )
                            )
                            else interior_mult
                        )
                    )
                    dir_mult_py = 1.0
                    if side_name == "pos_y":
                        if zone_i in ("pos_y_diag", "pos_y_nx_hook") and f > 8.0:
                            n_peel_py = R_tank[:, 2]
                            fv_py = f_vecs[eq]
                            fp_py = abs(float(np.dot(fv_py, n_peel_py)))
                            fpl_py = float(
                                np.linalg.norm(
                                    fv_py - float(np.dot(fv_py, n_peel_py)) * n_peel_py
                                )
                            )
                            peel_deg_py = float(
                                np.rad2deg(np.arctan2(fp_py, max(fpl_py, 1e-6)))
                            )
                            if (
                                idx >= 12
                                and peel_deg_py < self._pos_y_min_corner_peel_deg
                            ):
                                self._pos_y_min_corner_peel_deg = peel_deg_py
                            if self.is_lpg300_latest and idx >= 12:
                                ref_py = max(
                                    float(self.cfg.pos_y_corner_peel_angle_ref_deg), 1.0
                                )
                                a_py = float(np.clip(peel_deg_py / ref_py, 0.0, 1.0))
                                dir_mult_py = 1.0 + (1.0 - a_py) * (
                                    float(self.cfg.pos_y_corner_inplane_lock_mult) - 1.0
                                )
                    f_eff = self.eq_break_force[eq] * seam_mult * dir_mult_py

                if f > f_eff:
                    self.seam_damage[eq] += (f - f_eff) * dt
                else:
                    self.seam_damage[eq] = max(0.0, self.seam_damage[eq] - heal * dt)

                broken = self.seam_damage[eq] >= self.eq_fracture_impulse[eq]
                if not broken and is_crack_tip:
                    cur_off = self._seam_offset_in_tank(eq)
                    stretch = float(np.linalg.norm(cur_off - self.seam_ref_in_tank[eq]))
                    if eq in self.clip_eq_meta:
                        broken = (stretch > self.eq_break_stretch[eq]) and (
                            f >= 0.85 * f_eff
                        )
                    else:
                        broken = stretch > self.eq_break_stretch[eq]
                if broken:
                    self.data.eq_active[eq] = 0
                    self._seam_break_times[side_name].append(t_now)
                    if eq in self.clip_eq_meta:
                        self._clip_break_times[self.clip_eq_meta[eq]["name"]] = round(
                            t_now, 3
                        )
                    self._zipper_total_breaks += 1
                    if is_crack_tip:
                        self._zipper_tip_breaks += 1
                    if (t_now - self._last_clamped_time[side_name]) <= 0.12:
                        self._clamped_breaks[side_name] += 1
                    else:
                        self._unclamped_breaks[side_name] += 1

        # 2. Optional +X pre-notched fragile ear seam & breakable neck bridge (油箱细节1.mp4)
        if self.has_neg_y_ear:
            ear_active = [bool(self.data.eq_active[eq]) for eq in self.ear_seam_eqs]
            n_ear = len(self.ear_seam_eqs)
            for idx, eq in enumerate(self.ear_seam_eqs):
                if not ear_active[idx]:
                    continue
                is_tip = (
                    idx == 0
                    or idx == n_ear - 1
                    or (not ear_active[idx - 1])
                    or (not ear_active[idx + 1])
                )
                f = float(forces[eq])
                f_eff = self.eq_break_force[eq] * (1.0 if is_tip else interior_mult)
                if f > f_eff:
                    self.seam_damage[eq] += (f - f_eff) * dt
                else:
                    self.seam_damage[eq] = max(0.0, self.seam_damage[eq] - heal * dt)
                broken = self.seam_damage[eq] >= self.eq_fracture_impulse[eq]
                if not broken and is_tip:
                    cur_off = self._seam_offset_in_tank(eq)
                    stretch = float(np.linalg.norm(cur_off - self.seam_ref_in_tank[eq]))
                    broken = stretch > self.eq_break_stretch[eq]
                if broken:
                    self.data.eq_active[eq] = 0
                    self._seam_break_times["neg_y"].append(t_now)
                    self._zipper_total_breaks += 1
                    if is_tip:
                        self._zipper_tip_breaks += 1
                    if (t_now - self._last_clamped_time["neg_y"]) <= 0.12:
                        self._clamped_breaks["neg_y"] += 1
                    else:
                        self._unclamped_breaks["neg_y"] += 1

            # Breakable narrow neck bridge across CAD slit y = -0.383 m with viscoelastic pull-speed coupling
            # (models 油箱细节1.mp4 "这边就是很容易断的，除非我非常快": slow pull -> ductile necking snap;
            # brisk continuous flip >= 0.38 m/s -> rate-hardening transfers load into main seam!)
            v_tank = self.data.qvel[self.tank_dofadr : self.tank_dofadr + 3]
            w_tank = self.data.qvel[self.tank_dofadr + 3 : self.tank_dofadr + 6]
            p_tank = self.data.xpos[self.tank_body]
            if self._ear_lip_body_arr.size > 0:
                r_v = self.data.xpos[self._ear_lip_body_arr] - p_tank
                v_v = self.data.qvel[self._ear_lip_dof_idx]
                wx, wy, wz = float(w_tank[0]), float(w_tank[1]), float(w_tank[2])
                dvx = v_v[:, 0] - (float(v_tank[0]) + wy * r_v[:, 2] - wz * r_v[:, 1])
                dvy = v_v[:, 1] - (float(v_tank[1]) + wz * r_v[:, 0] - wx * r_v[:, 2])
                dvz = v_v[:, 2] - (float(v_tank[2]) + wx * r_v[:, 1] - wy * r_v[:, 0])
                inst_spd = float(np.mean(np.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)))
            else:
                inst_spd = 0.0
            # Asymmetric viscoelastic relaxation: fast strain-rate rise (15 ms), 280 ms memory through taut crack initiation
            tau = 0.015 if inst_spd >= self._ear_pull_speed_mps else 0.280
            ema_a = min(1.0, dt / tau)
            self._ear_pull_speed_mps = (
                1.0 - ema_a
            ) * self._ear_pull_speed_mps + ema_a * inst_spd
            self._ear_peak_pull_speed_mps = max(
                self._ear_peak_pull_speed_mps, self._ear_pull_speed_mps
            )
            v_lo = float(self.cfg.ear_slow_speed_mps)
            v_hi = max(v_lo + 1e-3, float(self.cfg.ear_fast_speed_mps))
            spd_frac = float(
                np.clip((self._ear_pull_speed_mps - v_lo) / (v_hi - v_lo), 0.0, 1.0)
            )
            rate_mult = float(self.cfg.ear_slow_neck_mult) + spd_frac * (
                float(self.cfg.ear_fast_neck_mult) - float(self.cfg.ear_slow_neck_mult)
            )
            imp_rate_mult = 1.0 + 1.5 * spd_frac

            neck_active = [bool(self.data.eq_active[eq]) for eq in self.ear_neck_eqs]
            n_neck = len(self.ear_neck_eqs)
            for idx, eq in enumerate(self.ear_neck_eqs):
                if not neck_active[idx]:
                    continue
                is_slit_tip = (
                    (idx == n_neck - 1)
                    or (idx + 1 < n_neck and not neck_active[idx + 1])
                    or (idx > 0 and not neck_active[idx - 1])
                )
                f = float(forces[eq])
                f_eff = (
                    self.eq_break_force[eq] * rate_mult * (1.0 if is_slit_tip else 1.45)
                )
                if f > f_eff:
                    self.seam_damage[eq] += (f - f_eff) * dt
                else:
                    self.seam_damage[eq] = max(0.0, self.seam_damage[eq] - heal * dt)
                broken = self.seam_damage[eq] >= (
                    self.eq_fracture_impulse[eq] * imp_rate_mult
                )
                if not broken and is_slit_tip:
                    b1 = int(self.model.eq_obj1id[eq])
                    b2 = int(self.model.eq_obj2id[eq])
                    dist = float(
                        np.linalg.norm(self.data.xpos[b1] - self.data.xpos[b2])
                    )
                    broken = dist > (self.eq_break_stretch[eq] * (1.0 + 0.6 * spd_frac))
                if broken:
                    self.data.eq_active[eq] = 0

            # Flag premature ear snap-off if all neck links broke while main -Y flash is still mostly attached!
            if self.ear_neck_eqs and all(
                not self.data.eq_active[eq] for eq in self.ear_neck_eqs
            ):
                main_broken = sum(
                    1 for eq in self.seam_eqs["neg_y"] if not self.data.eq_active[eq]
                )
                if main_broken < max(1, len(self.seam_eqs["neg_y"]) // 2):
                    self._ear_premature_break = True

        # 3. Record full-side detachment timestamps
        for side_name, eq_list in self.seam_eqs.items():
            check_eqs = (
                (eq_list + self.ear_seam_eqs) if side_name == "neg_y" else eq_list
            )
            if self._detach_time[side_name] is None and all(
                not self.data.eq_active[eq] for eq in check_eqs
            ):
                self._detach_time[side_name] = t_now

    def flash_clamp_detail(
        self, side: str, flash_side: str | None = None
    ) -> tuple[bool, float, int, int]:
        """Return ``(both_jaws_touching_flash, total_normal_clamp_force_N, n_contacts_jaw1, n_contacts_jaw2)``."""
        g1, g2 = self.finger_geom_ids[side]
        if flash_side is not None:
            target_fids = {self.flex_id[flash_side]}
            if flash_side == "neg_y" and self.has_neg_y_ear:
                target_fids.add(self.ear_flex_id)
        else:
            target_fids = None
        n1 = 0
        n2 = 0
        fn_sum = 0.0
        cforce = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            f0, f1 = int(con.flex[0]), int(con.flex[1])
            if target_fids is not None:
                if f0 not in target_fids and f1 not in target_fids:
                    continue
            elif f0 < 0 and f1 < 0:
                continue
            a, b = int(con.geom1), int(con.geom2)
            on1 = (a in g1) or (b in g1)
            on2 = (a in g2) or (b in g2)
            if on1 or on2:
                mujoco.mj_contactForce(self.model, self.data, ci, cforce)
                fn_sum += float(abs(cforce[0]))
                if on1:
                    n1 += 1
                if on2:
                    n2 += 1
        return (n1 > 0 and n2 > 0), fn_sum, n1, n2

    def flash_clamp_contacts(self, side: str) -> tuple[bool, float]:
        """Return ``(both_jaws_touching_flex_flash, total_normal_clamp_force_N)``."""
        clamped, fn_sum, _, _ = self.flash_clamp_detail(side, None)
        return clamped, fn_sum

    def tank_press_contact(self, side: str) -> tuple[bool, float, str | None]:
        """Return ``(touching_tank, normal_force_N, matched_thick_zone_or_None)``."""
        hg = self.hand_geom_ids[side]
        fn_sum = 0.0
        hit_pts: list[np.ndarray] = []
        cforce = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            a, b = int(con.geom1), int(con.geom2)
            if (a in hg and b in self.tank_geom_ids) or (
                b in hg and a in self.tank_geom_ids
            ):
                mujoco.mj_contactForce(self.model, self.data, ci, cforce)
                fn_sum += float(abs(cforce[0]))
                hit_pts.append(con.pos.copy())
        if not hit_pts:
            return False, 0.0, None
        mean_pt = np.mean(hit_pts, axis=0)
        best_zone = None
        best_dist = np.inf
        for zname in self.thick_zones:
            zp, _, _, rad = (
                self.thick_zones_world_cache(zname)
                if hasattr(self, "thick_zones_world_cache")
                else self.thick_zone_world(zname)
            )
            dist = float(np.linalg.norm(mean_pt[:2] - zp[:2]))
            if dist <= rad + 0.145 and dist < best_dist:
                best_dist = dist
                best_zone = zname
        return True, fn_sum, best_zone

    def safety_failures(self) -> tuple[str, ...]:
        """Return every breached physical constraint, independent of skill completion."""
        m, c = self.metrics, self.cfg
        checks = {
            "wrist": m.peak_single_arm_force_n > c.single_arm_load_limit_n,
            "press": m.peak_press_hold_force > c.max_press_force_limit_n,
            "whole_body": m.whole_body_peak_tank_force_n
            > c.whole_body_peak_force_limit_n,
            "rail": self.is_lpg300 and not m.rail_moment_safe,
            "pressure": not m.tank_dent_safe
            or m.peak_tank_pressure_kpa > c.max_tank_pressure_kpa,
            "tilt": max(
                m.max_tank_tilt_deg,
                (self.arrival or {}).get("table_peak_tilt_deg", 0.0),
            )
            > c.max_tank_tilt_limit_deg,
            "metal": m.non_pad_metal_tank_contacts,
            "non_hand": m.non_hand_tank_contacts,
            "table": m.robot_table_contacts,
            "conveyor": m.robot_conveyor_contacts,
            "soft_top": m.soft_top_hits,
            "detached_contact": m.detached_flash_tank_contacts,
            "stop": m.safety_stop,
            "attachment": m.attachment_active,
            "ear_neck": m.ear_neck_broken,
            "premature_ear": m.ear_premature_break,
            "sheet_torn": m.pos_y_sheet_torn,
        }
        if self.locked_base is not None:
            x, y, yaw = self.locked_base
            error = self.base_yaw() - yaw
            checks["base_drift"] = np.linalg.norm(
                self.data.qpos[self.base_qadr] - [x, y]
            ) > 0.005 or abs(np.arctan2(np.sin(error), np.cos(error))) > np.deg2rad(1)
        return tuple(reason for reason, failed in checks.items() if failed)

    def _update_metrics(self) -> None:
        self.metrics.broken_neg_y = int(
            sum(
                1
                for i in (self.seam_eqs["neg_y"] + self.ear_seam_eqs)
                if not self.data.eq_active[i]
            )
        )
        self.metrics.broken_pos_y = int(
            sum(1 for i in self.seam_eqs["pos_y"] if not self.data.eq_active[i])
        )
        self.metrics.broken = int(
            sum(1 for i in self.primary_eqs if not self.data.eq_active[i])
        )
        self.metrics.clips_broken = int(
            sum(1 for i in self.clip_eq_ids if not self.data.eq_active[i])
        )
        self.metrics.clips_total = len(self.clip_eq_ids)
        self.metrics.clip_zones_total = len(self._clip_zone_eqs)
        self.metrics.clip_zones_broken = int(
            sum(
                1
                for eqs in self._clip_zone_eqs.values()
                if all(not self.data.eq_active[eq] for eq in eqs)
            )
        )
        self.metrics.adhesion_level = str(self.cfg.adhesion_level)
        self.metrics.sticky_seam_spots = len(self._sticky_seam_eqs)
        self.metrics.sticky_seam_broken = int(
            sum(1 for eq in self._sticky_seam_eqs if not self.data.eq_active[eq])
        )
        self.metrics.tank_tack_peak_force_n = round(
            float(self._tank_tack_peak_force_n), 2
        )
        self.metrics.tank_tack_detach_events = int(self._tank_tack_detach_events)
        self.metrics.pad_tack_peak_force_n = round(
            float(self._pad_tack_peak_force_n), 2
        )
        self.metrics.pad_release_clean_neg_y = bool(self._pad_release_clean["neg_y"])
        self.metrics.pad_release_clean_pos_y = bool(self._pad_release_clean["pos_y"])
        if self._negx_slit_pairs:
            # Estimate peak tensile load across the col 9 <-> col 10 -X pre-slit bridge (k_eff ~ 900 N/m/row)
            slit_f = 0.0
            for b0, b1, d0 in self._negx_slit_pairs:
                d_now = float(np.linalg.norm(self.data.xpos[b1] - self.data.xpos[b0]))
                slit_f += 900.0 * max(0.0, d_now - d0)
            if slit_f > self._negx_slit_peak_force_n:
                self._negx_slit_peak_force_n = slit_f
        self.metrics.negx_slit_peak_force_n = round(
            float(self._negx_slit_peak_force_n), 2
        )
        self.metrics.clip_peak_forces_n = {
            k: round(float(v), 2) for k, v in self._clip_peak_forces.items()
        }
        self.metrics.clip_break_times_s = dict(self._clip_break_times)
        self.metrics.ear_broken_seam = int(
            sum(1 for i in self.ear_seam_eqs if not self.data.eq_active[i])
        )
        self.metrics.ear_total_seam = len(self.ear_seam_eqs)
        self.metrics.ear_neck_broken = int(
            sum(1 for i in self.ear_neck_eqs if not self.data.eq_active[i])
        )
        self.metrics.ear_neck_total = len(self.ear_neck_eqs)
        self.metrics.ear_premature_break = bool(self._ear_premature_break)
        self.metrics.ear_peak_pull_speed_mps = round(
            float(self._ear_peak_pull_speed_mps), 3
        )
        self.metrics.attachment_active = False

        # Whole-body safety invariants (ALL robot links + front-edge/soft-top + tank tilt + 75 N arm load!)
        self.metrics.whole_body_peak_tank_force_n = round(
            max(self.metrics.whole_body_peak_tank_force_n, self._wb_peak_fn_step), 2
        )
        self.metrics.peak_arm_torque_util_pct = round(
            max(self.metrics.peak_arm_torque_util_pct, self._arm_torque_util_step), 1
        )
        self.metrics.front_edge_pressed_neg_y = bool(self._front_edge_pressed["neg_y"])
        self.metrics.front_edge_pressed_pos_y = bool(self._front_edge_pressed["pos_y"])
        if self._wb_non_hand_fn_step > 3.0:
            self.metrics.non_hand_tank_contacts += 1
            self.metrics.non_hand_peak_force_n = round(
                max(self.metrics.non_hand_peak_force_n, self._wb_non_hand_fn_step), 2
            )
        if self._wb_metal_hand_fn_step > 3.0:
            self.metrics.non_pad_metal_tank_contacts += 1
            self.metrics.non_pad_metal_peak_force_n = round(
                max(
                    self.metrics.non_pad_metal_peak_force_n,
                    self._wb_metal_hand_fn_step,
                ),
                2,
            )
        if self._wb_conv_fn_step > 1.0:
            self.metrics.robot_conveyor_contacts += 1
            self.metrics.robot_conveyor_peak_force_n = round(
                max(self.metrics.robot_conveyor_peak_force_n, self._wb_conv_fn_step), 2
            )
        if self._wb_table_fn_step > 1.0:
            self.metrics.robot_table_contacts += 1
            self.metrics.robot_table_peak_force_n = round(
                max(self.metrics.robot_table_peak_force_n, self._wb_table_fn_step), 2
            )
        if self._wb_soft_top_step:
            self.metrics.soft_top_hits += 1
        self.metrics.max_tank_tilt_deg = round(
            max(self.metrics.max_tank_tilt_deg, self._wb_tilt_deg_step), 2
        )
        self.metrics.carry_clamped_neg_y = bool(self._carry_clamped_release["neg_y"])
        self.metrics.carry_clamped_pos_y = bool(self._carry_clamped_release["pos_y"])

        # Post-peel hot-flash-to-tank scrap contact audit (PPT item e) + dynamic tank-vs-flex physical collision
        if self._tank_surface_tree is not None:
            t_now = float(self.data.time)
            R_tank = self.tank_rotmat()
            p_tank = self.data.xpos[self.tank_body]
            for side_name in ("neg_y", "pos_y"):
                dt_det = self._detach_time[side_name]
                if dt_det is None:
                    continue
                verts_w = self.flex_vertices_world(side_name)
                verts_loc = (verts_w - p_tank[None, :]) @ R_tank
                # Enable real MuJoCo tank-vs-flex physical collision once detached skirt clears the parting seam
                if (not self._flex_tank_col_enabled[side_name]) and (
                    t_now - dt_det
                ) >= 0.20:
                    d_all, _ = self._tank_surface_tree.query(verts_loc)
                    if float(d_all.min()) >= 0.008:
                        self.model.flex_conaffinity[self.flex_id[side_name]] = 7
                        self._flex_tank_col_enabled[side_name] = True
                if (t_now - dt_det) >= 0.45:
                    # Fast AABB pre-filter before KD-tree surface distance query
                    in_box = (
                        (verts_loc[:, 0] >= -0.25)
                        & (verts_loc[:, 0] <= 0.25)
                        & (verts_loc[:, 1] >= -0.50)
                        & (verts_loc[:, 1] <= 0.50)
                        & (verts_loc[:, 2] >= -0.02)
                        & (verts_loc[:, 2] <= 0.34)
                    )
                    if np.any(in_box):
                        d_surf, _ = self._tank_surface_tree.query(verts_loc[in_box])
                        if int(np.sum(d_surf < 0.008)) >= 3:
                            self.metrics.detached_flash_tank_contacts += 1

        # Clamped-peel vs whack-off ratios
        self.metrics.clamped_break_ratio_neg_y = (
            round(self._clamped_breaks["neg_y"] / max(1, self.metrics.broken_neg_y), 4)
            if self.metrics.broken_neg_y > 0
            else 0.0
        )
        self.metrics.clamped_break_ratio_pos_y = (
            round(self._clamped_breaks["pos_y"] / max(1, self.metrics.broken_pos_y), 4)
            if self.metrics.broken_pos_y > 0
            else 0.0
        )
        self.metrics.unclamped_whack_breaks = int(
            self._unclamped_breaks["neg_y"] + self._unclamped_breaks["pos_y"]
        )
        self.metrics.pos_y_max_clamp_span_m = round(
            float(getattr(self, "_pos_y_max_clamp_span_m", 0.0)), 3
        )
        self.metrics.pos_y_min_corner_peel_deg = round(
            float(getattr(self, "_pos_y_min_corner_peel_deg", 90.0)), 1
        )
        self.metrics.pos_y_sheet_tear_impulse_ns = round(
            float(getattr(self, "_pos_y_sheet_tear_peak_ns", 0.0)), 3
        )
        self.metrics.pos_y_sheet_torn = bool(getattr(self, "_pos_y_sheet_torn", False))

        # Dual-flash left-conveyor delivery & uphill transport verification
        for side_name in ("neg_y", "pos_y"):
            y0_c = self._conv_y_start[side_name]
            ym_c = self._conv_y_max[side_name]
            travel = (
                round(max(0.0, float(ym_c - y0_c)), 3)
                if (y0_c is not None and ym_c is not None)
                else 0.0
            )
            deposited = (y0_c is not None) and (
                travel >= self.cfg.min_conveyor_travel_y_m
            )
            if side_name == "neg_y":
                self.metrics.conveyor_travel_neg_y_m = travel
                self.metrics.conveyor_deposited_neg_y = deposited
            else:
                self.metrics.conveyor_travel_pos_y_m = travel
                self.metrics.conveyor_deposited_pos_y = deposited

        # Unwrap cumulative tank rotation yaw (deg)
        cur_yaw = self.tank_yaw()
        dyaw = float(
            np.arctan2(
                np.sin(cur_yaw - self._last_yaw), np.cos(cur_yaw - self._last_yaw)
            )
        )
        self._unwrapped_yaw_delta += dyaw
        self._last_yaw = cur_yaw
        self.metrics.tank_yaw_delta_deg = float(np.rad2deg(self._unwrapped_yaw_delta))
        if self.has_base_yaw:
            byaw = self.base_yaw()
            if byaw < self._base_yaw_min:
                self._base_yaw_min = byaw
            if byaw > self._base_yaw_max:
                self._base_yaw_max = byaw

        cur = self.data.xpos[self.tank_body]
        self.metrics.tank_shift_m = float(
            np.linalg.norm(cur[:2] - self.episode_tank_xy)
        )

        for side_name in ("neg_y", "pos_y"):
            self.metrics.max_flex_bend_m = max(
                self.metrics.max_flex_bend_m, self.flex_bend_deviation(side_name)
            )
            bt = self._seam_break_times[side_name]
            dur = (bt[-1] - bt[0]) if len(bt) >= 2 else 0.0
            if side_name == "neg_y":
                self.metrics.tear_duration_neg_y_s = round(dur, 3)
            else:
                self.metrics.tear_duration_pos_y_s = round(dur, 3)
        if self._zipper_total_breaks > 0:
            self.metrics.zipper_crack_tip_ratio = round(
                self._zipper_tip_breaks / self._zipper_total_breaks, 4
            )

        for side in ("L", "R"):
            fnorm = float(np.linalg.norm(self._filtered_wrench[side][:3]))
            self.metrics.peak_single_arm_force_n = round(
                max(self.metrics.peak_single_arm_force_n, fnorm), 2
            )
            if fnorm > self.cfg.safety_force_limit_n:
                self.metrics.safety_stop = True
            clamped, cfn = self.flash_clamp_contacts(side)
            if clamped:
                self.metrics.dual_jaw_clamped = True
                self.metrics.peak_peel_wrist_force = max(
                    self.metrics.peak_peel_wrist_force, fnorm
                )
            self.metrics.peak_clamp_force = max(self.metrics.peak_clamp_force, cfn)

            # Live HIWIN MGN9C tandem rail pitch & roll moment audit (first-principles Newton-Euler at rail center)
            fx_l, fy_l, fz_l = (
                float(self._filtered_wrench[side][0]),
                float(self._filtered_wrench[side][1]),
                float(self._filtered_wrench[side][2]),
            )
            f_clamp_cap = float(
                self.layout.get("gripper_meta", {})
                .get("spec", {})
                .get("max_force_n", 240.0)
            )
            f_clamp_jaw = min(0.5 * cfn, f_clamp_cap) if clamped else 0.0
            mp_nm = (f_clamp_jaw + abs(fy_l)) * self.rail_lever_arm_m + abs(
                fz_l
            ) * 0.025
            mr_nm = abs(fx_l) * self.rail_lever_arm_m
            self.metrics.peak_rail_pitch_moment_nm = round(
                max(self.metrics.peak_rail_pitch_moment_nm, mp_nm), 2
            )
            self.metrics.peak_rail_roll_moment_nm = round(
                max(self.metrics.peak_rail_roll_moment_nm, mr_nm), 2
            )
            self.metrics.rail_moment_safe = (
                self.metrics.peak_rail_pitch_moment_nm <= self.rail_mp_allow_nm
                and self.metrics.peak_rail_roll_moment_nm <= self.rail_mr_allow_nm
            )

            touch_tank, _, zname = self.tank_press_contact(side)
            pfn = float(self._filtered_tank_fn.get(side, 0.0))
            if touch_tank or pfn >= 1.0:
                self.metrics.peak_press_hold_force = max(
                    self.metrics.peak_press_hold_force, pfn
                )
                if pfn >= 5.0:
                    self._tank_contact_fn_sum += pfn
                    self._tank_contact_steps += 1
                    mean_f = self._tank_contact_fn_sum / float(self._tank_contact_steps)
                    self.metrics.mean_tank_brace_force = round(mean_f, 2)
                    self.metrics.mean_tank_pressure_kpa = round(
                        (mean_f / max(self.effective_pad_area_m2, 1e-6)) / 1000.0, 1
                    )
                pkpa = (pfn / max(self.effective_pad_area_m2, 1e-6)) / 1000.0
                self.metrics.peak_tank_pressure_kpa = round(
                    max(self.metrics.peak_tank_pressure_kpa, pkpa), 1
                )
                self.metrics.tank_dent_safe = (
                    self.metrics.mean_tank_pressure_kpa
                    <= self.cfg.max_tank_pressure_kpa
                )
                if (
                    zname in ("center_crown", "pos_y_shoulder", "neg_y_shoulder")
                    and pfn >= 12.0
                ):
                    self.metrics.press_on_thick_zone = True
                    # Sidewall bracing sits below tank top (table_height + 0.24 m), avoiding the soft 120C top surface
                    tcp_z = float(self.data.site_xpos[self.tcp_site[side]][2])
                    if tcp_z < float(self.layout["table_height"]) + 0.24:
                        self.metrics.side_brace_stabilized = True
                if (
                    zname in ("neg_y_shoulder", "pos_y_shoulder", "center_crown")
                    and abs(self.metrics.tank_yaw_delta_deg) > 20.0
                ):
                    self.metrics.rotate_on_thick_zone = True

        self.metrics.cycle_time_s = round(float(self.data.time), 2)
        self.metrics.takt_time_ok = (
            self.metrics.cycle_time_s <= self.cfg.takt_time_limit_s
        )

        for reason in self.safety_failures():
            self.metrics.first_failures_s.setdefault(reason, float(self.data.time))
        safety_ok = not self.metrics.first_failures_s
        need_conv = self.cfg.enable_conveyor and ("left_conveyor" in self.layout)
        if self.cfg.primary_side == "both":
            yaw_to_flipped = abs(
                float(
                    np.rad2deg(
                        np.arctan2(
                            np.sin(cur_yaw - (self.episode_yaw0 + np.pi)),
                            np.cos(cur_yaw - (self.episode_yaw0 + np.pi)),
                        )
                    )
                )
            )
            rel_yaw_delta_deg = abs(self.metrics.tank_yaw_delta_deg)
            if self.has_base_yaw and self.layout.get("south_nav_enabled", False):
                rel_yaw_delta_deg += float(
                    np.rad2deg(self._base_yaw_max - self._base_yaw_min)
                )
            peel_ok = (
                self.metrics.broken == len(self.primary_eqs)
                and self.metrics.clamped_break_ratio_neg_y
                >= self.cfg.min_clamped_break_ratio
                and self.metrics.clamped_break_ratio_pos_y
                >= self.cfg.min_clamped_break_ratio
                and (
                    (not self.cfg.require_pos_y_no_sheet_tear)
                    or (not self.metrics.pos_y_sheet_torn)
                )
                and (rel_yaw_delta_deg >= 150.0 or yaw_to_flipped <= 30.0)
            )
            conv_ok = (not need_conv) or (
                self.metrics.conveyor_deposited_neg_y
                and self.metrics.conveyor_deposited_pos_y
                and self.metrics.carry_clamped_neg_y
                and self.metrics.carry_clamped_pos_y
                and self.metrics.pad_release_clean_neg_y
                and self.metrics.pad_release_clean_pos_y
            )
            self.metrics.success = bool(peel_ok and safety_ok and conv_ok)
        else:
            side_ratio = (
                self.metrics.clamped_break_ratio_neg_y
                if self.cfg.primary_side == "neg_y"
                else self.metrics.clamped_break_ratio_pos_y
            )
            side_conv = (
                (
                    self.metrics.conveyor_deposited_neg_y
                    and self.metrics.carry_clamped_neg_y
                )
                if self.cfg.primary_side == "neg_y"
                else (
                    self.metrics.conveyor_deposited_pos_y
                    and self.metrics.carry_clamped_pos_y
                )
            )
            self.metrics.success = bool(
                self.metrics.broken == len(self.primary_eqs)
                and side_ratio >= self.cfg.min_clamped_break_ratio
                and safety_ok
                and ((not need_conv) or side_conv)
            )

    # ----------------------------------------- zero-privileged perception & USB interfaces
    def tool_wrench(self, side: str) -> np.ndarray:
        """True 6D wrench [fx, fy, fz, tx, ty, tz] carried by the 6-axis wrist sensor, in TCP frame.

        MuJoCo's ``cfrc_int`` (which backs ``<force>``/``<torque>`` sensors) omits ``<flexcomp>``
        contacts where ``geom == -1``; we add those distal flex-to-hand contact wrenches explicitly
        so both rigid pressing and deformable flash peeling reflect the exact Newton-Euler wrist load.
        """
        f_adr = self.ft_force_adr[side]
        t_adr = self.ft_torque_adr[side]
        if f_adr < 0 or t_adr < 0:
            return np.zeros(6, dtype=np.float64)
        f_ft = self.data.sensordata[f_adr : f_adr + 3].copy()
        t_ft = self.data.sensordata[t_adr : t_adr + 3].copy()
        R_ft = self.data.site_xmat[self.ft_site[side]].reshape(3, 3)
        p_ft = self.data.site_xpos[self.ft_site[side]]
        R_tcp = self.data.site_xmat[self.tcp_site[side]].reshape(3, 3)
        f_world = R_ft @ f_ft
        t_world = R_ft @ t_ft

        hand_g = self.hand_geom_ids[side]
        cforce = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            if con.flex[0] < 0 and con.flex[1] < 0:
                continue
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 not in hand_g and g2 not in hand_g:
                continue
            mujoco.mj_contactForce(self.model, self.data, ci, cforce)
            # Contact force exerted BY the hand ON the flex (matches parent-on-child sensor sign)
            f_1on2 = con.frame.reshape(3, 3).T @ cforce[:3]
            f_hand_on_flex = (-f_1on2) if (g2 in hand_g) else f_1on2
            f_world += f_hand_on_flex
            t_world += np.cross(con.pos - p_ft, f_hand_on_flex)
        return np.concatenate([R_tcp.T @ f_world, R_tcp.T @ t_world])

    def estimate_tool_wrench_damped(
        self,
        side: str,
        tau_entry: np.ndarray,
        tau_g_entry: np.ndarray,
        damping: float = 0.04,
    ) -> tuple[np.ndarray, float]:
        """Gravity-compensated damped Jacobian tool wrench matching ``usb_rlt/wide/``."""
        dofadr = self.arm_dofadr[side]
        tau_cur = self.data.actuator_force[self.arm_act[side]].copy()
        tau_g_cur = self.data.qfrc_bias[dofadr].copy()
        dtau = (tau_cur - tau_g_cur) - (tau_entry - tau_g_entry)

        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jp, jr, self.tcp_site[side])
        J = np.vstack([jp[:, dofadr], jr[:, dofadr]])
        jjt = J @ J.T + (damping**2) * np.eye(6, dtype=np.float64)
        wrench_w = np.linalg.solve(jjt, J @ (-dtau))
        R_tcp = self.data.site_xmat[self.tcp_site[side]].reshape(3, 3)
        wrench_tool = np.concatenate([R_tcp.T @ wrench_w[:3], R_tcp.T @ wrench_w[3:]])
        return wrench_tool, float(np.linalg.norm(wrench_tool[:3]))

    def extract_se2_tool_proprio(
        self,
        side: str,
        last_cmd_q7: np.ndarray,
        dq_recent: np.ndarray,
        tcp_entry: np.ndarray,
        R_entry: np.ndarray,
        stall_steps: int,
        prev_act6_tool: np.ndarray,
        z_table_ref: float | None = None,
    ) -> np.ndarray:
        """37D strictly SE(2)-invariant tool-frame proprioception matching ``usb_rlt/wide/``."""
        site = self.tcp_site[side]
        dofadr = self.arm_dofadr[side]
        p_tool = self.data.site_xpos[site]
        R_tool = self.data.site_xmat[site].reshape(3, 3)
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jp, jr, site)
        J = np.vstack([jp[:, dofadr], jr[:, dofadr]])

        dp_rel = R_entry.T @ (p_tool - tcp_entry) * 100.0
        dr_rel = _rotmat_to_rotvec(R_entry.T @ R_tool) * 10.0
        z_ref = (
            float(self.layout["table_height"])
            if z_table_ref is None
            else float(z_table_ref)
        )
        dz_table = np.array([(p_tool[2] - z_ref) * 20.0], dtype=np.float64)
        g_tool = R_tool.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        fq_margin = (
            self.finger_closed - self.data.qpos[self.finger_qadr[side]]
        ) * 500.0
        wrench = self.tool_wrench(side)
        wrench_scaled = np.concatenate([wrench[:3] / 5.0, wrench[3:] / 0.5])

        v_w = J @ np.asarray(dq_recent, dtype=np.float64)
        v_tool = np.concatenate([R_tool.T @ v_w[:3], R_tool.T @ v_w[3:]])
        q_err = (
            np.asarray(last_cmd_q7, dtype=np.float64)
            - self.data.qpos[self.arm_qadr[side]]
        )
        lag_w = J @ q_err
        lag_tool = np.concatenate([R_tool.T @ lag_w[:3], R_tool.T @ lag_w[3:]])
        stall = np.array([min(float(stall_steps) / 30.0, 2.0)], dtype=np.float64)
        prev_a = np.asarray(prev_act6_tool, dtype=np.float64).reshape(6)

        return np.concatenate(
            [
                dp_rel,
                dr_rel,
                dz_table,
                g_tool,
                fq_margin,
                wrench_scaled,
                v_tool,
                lag_tool,
                stall,
                prev_a,
            ]
        ).astype(np.float32)

    def get_observation(
        self,
        cameras: tuple[str, ...] = ("head_cam", "front", "L_wrist_cam", "R_wrist_cam"),
        width: int | None = None,
        height: int | None = None,
        backend: str = "classic",
    ) -> dict:
        """Zero-privileged observation dictionary compatible with both USB policy stacks."""
        images = {
            c: self.render(c, width=width, height=height, backend=backend)
            for c in cameras
        }
        obs = {"images": images}
        for side in ("L", "R"):
            obs[f"q_{side}"] = self.data.qpos[self.arm_qadr[side]].copy()
            obs[f"dq_{side}"] = self.data.qvel[self.arm_dofadr[side]].copy()
            obs[f"tau_{side}"] = self.data.actuator_force[self.arm_act[side]].copy()
            obs[f"fq_{side}"] = self.data.qpos[self.finger_qadr[side]].copy()
            obs[f"fq_margin_{side}"] = self.finger_closed - obs[f"fq_{side}"]
            obs[f"wrench_{side}"] = self.tool_wrench(side)
            obs[f"tcp_pos_{side}"] = self.data.site_xpos[self.tcp_site[side]].copy()
            obs[f"tcp_rot_{side}"] = (
                self.data.site_xmat[self.tcp_site[side]].reshape(3, 3).copy()
            )
        return obs

    def render(
        self,
        camera: str = "front",
        width: int | None = None,
        height: int | None = None,
        backend: str = "classic",
    ) -> np.ndarray:
        """Render an RGB uint8 frame using either ``classic`` OpenGL or ``filament`` PBR."""
        w = int(width or self.cfg.render_width)
        h = int(height or self.cfg.render_height)
        key = (h, w)
        if backend == "filament":
            fb = self._filament_renderers.get(key)
            if fb is None:
                fb = _FilamentBackend(self.model, h, w)
                self._filament_renderers[key] = fb
            img = fb.render(self.data, camera)
        elif backend == "classic":
            rend = self._classic_renderers.get(key)
            if rend is None:
                rend = mujoco.Renderer(self.model, h, w)
                self._classic_renderers[key] = rend
            opt = mujoco.MjvOption()
            opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
            opt.sitegroup[:] = [0, 0, 0, 0, 0, 0]
            rend.update_scene(self.data, camera=camera, scene_option=opt)
            img = rend.render().copy()
        else:
            raise ValueError(
                f"Unsupported render backend '{backend}' (expected 'classic' or 'filament')"
            )

        if self.brightness != 1.0:
            img = np.clip(img.astype(np.float32) * self.brightness, 0.0, 255.0).astype(
                np.uint8
            )
        return img

    # ----------------------------------------------------- IK & compliant control
    def ik(
        self,
        side: str,
        target_pos,
        target_rot=None,
        iters: int = 80,
        damping: float = 1.5e-2,
        rot_weight: float = 0.5,
        step_limit: float = 0.10,
        null_weight: float = 0.08,
        q_ref: np.ndarray | None = None,
        allow_seed_reset: bool = True,
    ) -> np.ndarray:
        """Damped-least-squares IK with ergonomic nullspace regularization (scratch kinematics, zero contact side effects)."""
        if not hasattr(self, "_ik_data"):
            self._ik_data = mujoco.MjData(self.model)
        d_ik = self._ik_data
        d_ik.qpos[:] = self.data.qpos
        site = self.tcp_site[side]
        qadr = self.arm_qadr[side]
        dofadr = self.arm_dofadr[side]
        lo, hi = self.arm_limits[side]
        q = self.data.qpos[qadr].copy()
        q_bias = (
            self.ergo_seed[side]
            if q_ref is None
            else np.asarray(q_ref, dtype=np.float64)
        )

        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        target_pos = np.asarray(target_pos, dtype=np.float64)
        target_rot = (
            None if target_rot is None else np.asarray(target_rot, dtype=np.float64)
        )

        def _solve_from(
            q_init: np.ndarray, q_b: np.ndarray
        ) -> tuple[np.ndarray, float]:
            q_loc = q_init.copy()
            for _ in range(iters):
                d_ik.qpos[qadr] = q_loc
                mujoco.mj_kinematics(self.model, d_ik)
                mujoco.mj_comPos(self.model, d_ik)
                err_p = target_pos - d_ik.site_xpos[site]
                mujoco.mj_jacSite(self.model, d_ik, jp, jr, site)
                J_list = [jp[:, dofadr]]
                e_list = [err_p]
                if target_rot is not None:
                    cur = d_ik.site_xmat[site].reshape(3, 3)
                    rv = _rotmat_to_rotvec(target_rot @ cur.T)
                    J_list.append(jr[:, dofadr] * rot_weight)
                    e_list.append(rv * rot_weight)
                Jm = np.vstack(J_list)
                em = np.concatenate(e_list)
                if np.linalg.norm(em) < 5e-4:
                    break
                jjt = Jm @ Jm.T + (damping**2) * np.eye(Jm.shape[0])
                J_pinv = Jm.T @ np.linalg.inv(jjt)
                dq = J_pinv @ em
                if null_weight > 0.0:
                    N = np.eye(7) - J_pinv @ Jm
                    dq = dq + N @ (null_weight * (q_b - q_loc))
                q_loc = np.clip(q_loc + np.clip(dq, -step_limit, step_limit), lo, hi)
            d_ik.qpos[qadr] = q_loc
            mujoco.mj_kinematics(self.model, d_ik)
            return q_loc, float(np.linalg.norm(target_pos - d_ik.site_xpos[site]))

        q, pos_err = _solve_from(q, q_bias)
        # Escape local-minimum / flipped-elbow branches automatically via ergonomic seed fallback
        if allow_seed_reset and pos_err > 0.015:
            q_seed = np.clip(self.ergo_seed[side], lo, hi)
            q_alt, err_alt = _solve_from(q_seed, q_seed)
            if err_alt + 0.005 < pos_err:
                q = q_alt
        return q

    def step_cartesian_admittance(
        self,
        side: str,
        dpos_tool: np.ndarray,
        drot_tool: np.ndarray,
        gripper_cmd: float | None = None,
        admittance_limit_n: float = 20.0,
        admittance_gain: float = 0.0004,
        q_step_limit: float = 0.035,
    ) -> EpisodeMetrics:
        """Tool-frame SE(2)-invariant Cartesian step with force admittance & finger slam guard."""
        site = self.tcp_site[side]
        R_tool = self.data.site_xmat[site].reshape(3, 3)
        wrench = self.tool_wrench(side)
        f_tool = wrench[:3]
        f_norm = float(np.linalg.norm(f_tool))

        dp = np.asarray(dpos_tool, dtype=np.float64).copy()
        if f_norm > admittance_limit_n:
            excess = (f_norm - admittance_limit_n) / max(f_norm, 1e-6)
            dp -= admittance_gain * excess * f_tool

        twist_w = np.concatenate(
            [R_tool @ dp, R_tool @ np.asarray(drot_tool, dtype=np.float64)]
        )
        dofadr = self.arm_dofadr[side]
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jp, jr, site)
        J = np.vstack([jp[:, dofadr], jr[:, dofadr]])
        dq = J.T @ np.linalg.solve(J @ J.T + 0.025**2 * np.eye(6), twist_w)
        q_cur = self.data.qpos[self.arm_qadr[side]]
        q_tgt = np.clip(
            q_cur + np.clip(dq, -q_step_limit, q_step_limit), *self.arm_limits[side]
        )
        self.set_arm(side, q_tgt)
        if gripper_cmd is not None:
            self.set_gripper(side, gripper_cmd, slam_guard=True)
        return self.step()
