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

import json
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree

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
    cooled_stiffness_scale: float = (
        4.5  # warm 3 MPa soft rubbery -> cooled ~13.5 MPa firm solidified HDPE
    )
    cooled_bending_scale: float = (
        6.5  # cooled flexural stiffening while staying tearable without shoving tank
    )
    render_width: int = 640
    render_height: int = 480
    tank_xy_jitter: tuple[float, float] = (0.02, 0.04)
    tank_yaw_jitter: float = np.deg2rad(5.0)
    table_friction_range: tuple[float, float] = (
        0.22,
        0.42,
    )  # HDPE-on-steel friction unknown -> DR ready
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


@dataclass
class EpisodeMetrics:
    broken: int = 0
    total: int = 0
    broken_neg_y: int = 0
    total_neg_y: int = 0
    broken_pos_y: int = 0
    total_pos_y: int = 0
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
        glcam = self._scn.camera[0]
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
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)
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
        self.lifter_act = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_act")
                for n in LIFTER_JOINTS
            ],
            dtype=int,
        )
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

        self.arm_jids: dict[str, list[int]] = {}
        self.arm_qadr: dict[str, np.ndarray] = {}
        self.arm_dofadr: dict[str, np.ndarray] = {}
        self.arm_act: dict[str, np.ndarray] = {}
        self.arm_limits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.tcp_site: dict[str, int] = {}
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
        self._rear_conv_geom = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "rear_conveyor_belt"
        )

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

        self.seam_eqs_all = self.seam_eqs["neg_y"] + self.seam_eqs["pos_y"]
        if self.cfg.primary_side == "both":
            self.primary_eqs = list(self.seam_eqs_all)
        else:
            self.primary_eqs = list(self.seam_eqs[self.cfg.primary_side])

        self.eq_break_force = np.full(self.model.neq, np.inf, dtype=np.float64)
        self.eq_break_stretch = np.full(self.model.neq, np.inf, dtype=np.float64)
        self.eq_fracture_impulse = np.full(self.model.neq, np.inf, dtype=np.float64)
        self.seam_damage = np.zeros(self.model.neq, dtype=np.float64)
        self._seam_break_times: dict[str, list[float]] = {"neg_y": [], "pos_y": []}
        self._zipper_tip_breaks: int = 0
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

        # Forensic clamped-break, clamped-carry, front-edge press & detached-scrap state
        self._last_clamped_time: dict[str, float] = {"neg_y": -1e9, "pos_y": -1e9}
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
        self._wb_conv_fn_step: float = 0.0
        self._wb_table_fn_step: float = 0.0
        self._wb_soft_top_step: bool = False
        self._wb_tilt_deg_step: float = 0.0
        self._arm_torque_util_step: float = 0.0

        # Nominal poses
        mujoco.mj_forward(self.model, self.data)
        self.tank_pose0 = self.data.xpos[self.tank_body].copy()
        self.tank_quat0 = self.data.xquat[self.tank_body].copy()
        self.seam_ref_in_tank = [
            self._seam_offset_in_tank(eq) for eq in range(self.model.neq)
        ]

        # Balanced forward torso stance (~+0.12 m X reach, shoulders z=1.24 m: both near lip & crown in sweet spot!)
        self.torso_work_q = np.array([-0.42, 0.38, 0.04], dtype=np.float64)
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
        self.episode_tank_xy = self.tank_pose0[:2].copy()
        self.episode_yaw0 = self.tank_yaw()
        self._last_yaw = self.episode_yaw0
        self._unwrapped_yaw_delta = 0.0
        self.episode_node_break = float(np.mean(self.cfg.warm_node_break_range))
        self.episode_thermal_state = self.cfg.thermal_state
        self._filtered_wrench = {
            "L": np.zeros(6, dtype=np.float64),
            "R": np.zeros(6, dtype=np.float64),
        }
        self._filtered_tank_fn = {"L": 0.0, "R": 0.0}
        self._tank_contact_fn_sum = 0.0
        self._tank_contact_steps = 0
        self.metrics = self._make_empty_metrics()

    def _make_empty_metrics(self) -> EpisodeMetrics:
        return EpisodeMetrics(
            total=len(self.primary_eqs),
            total_neg_y=len(self.seam_eqs["neg_y"]),
            total_pos_y=len(self.seam_eqs["pos_y"]),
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
        return self._pos_in_frame(
            self.data.xpos[b2], self.data.xquat[b2], self.data.xpos[b1]
        )

    def tank_rotmat(self) -> np.ndarray:
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, self.data.xquat[self.tank_body])
        return rot.reshape(3, 3)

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
        rot_r = tool_rot((0.85, 0.45, -0.12), (0.0, 0.0, 1.0))
        hz = float(self.layout["table_height"]) + 0.28
        home_l = self.ik(
            "L",
            np.array([0.36, 0.36, hz]),
            rot_l,
            iters=220,
            rot_weight=0.70,
            null_weight=0.06,
            q_ref=self.ergo_seed["L"],
        )
        home_r = self.ik(
            "R",
            np.array([0.36, -0.36, hz]),
            rot_r,
            iters=220,
            rot_weight=0.70,
            null_weight=0.06,
            q_ref=self.ergo_seed["R"],
        )
        return {"L": home_l, "R": home_r}

    # ------------------------------------------------------------------ reset
    def reset(
        self,
        seed: int | None = None,
        randomize: bool = True,
        thermal_state: str | None = None,
        from_chute: bool | None = None,
    ) -> EpisodeMetrics:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        use_chute = self.cfg.from_chute if from_chute is None else bool(from_chute)

        dx = (
            float(self.rng.uniform(-1, 1) * self.cfg.tank_xy_jitter[0])
            if randomize
            else 0.0
        )
        dy = (
            float(self.rng.uniform(-1, 1) * self.cfg.tank_xy_jitter[1])
            if randomize
            else 0.0
        )
        dyaw = (
            float(self.rng.uniform(-1, 1) * self.cfg.tank_yaw_jitter)
            if randomize
            else 0.0
        )
        self.brightness = (
            float(self.rng.uniform(*self.cfg.brightness_range)) if randomize else 1.0
        )
        table_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        if table_gid >= 0:
            self.model.geom_friction[table_gid, 0] = (
                float(self.rng.uniform(*self.cfg.table_friction_range))
                if randomize
                else 0.30
            )

        # Coupled thermal physics: stiffness + bending rigidity + seam fracture threshold
        mode = thermal_state or self.cfg.thermal_state
        if mode == "random":
            mode = "warm" if float(self.rng.random()) < 0.5 else "cooled"
        self.episode_thermal_state = mode
        if mode == "cooled":
            lo_f, hi_f = self.cfg.cooled_node_break_range
            stretch_thr = self.cfg.cooled_seam_stretch
            imp_thr = self.cfg.cooled_fracture_impulse_ns
            self.model.flex_stiffness[:] = (
                self._base_flex_stiffness * self.cfg.cooled_stiffness_scale
            )
            self.model.flex_bending[:] = (
                self._base_flex_bending * self.cfg.cooled_bending_scale
            )
        else:
            lo_f, hi_f = self.cfg.warm_node_break_range
            stretch_thr = self.cfg.warm_seam_stretch
            imp_thr = self.cfg.warm_fracture_impulse_ns
            self.model.flex_stiffness[:] = self._base_flex_stiffness
            self.model.flex_bending[:] = self._base_flex_bending

        if self.cfg.node_break_override_n is not None:
            self.episode_node_break = float(self.cfg.node_break_override_n)
        else:
            self.episode_node_break = float(
                self.rng.uniform(lo_f, hi_f) if randomize else 0.5 * (lo_f + hi_f)
            )
        self.seam_damage[:] = 0.0
        self._seam_break_times = {"neg_y": [], "pos_y": []}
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
        self._wb_conv_fn_step = 0.0
        self._wb_table_fn_step = 0.0
        self._wb_soft_top_step = False
        self._wb_tilt_deg_step = 0.0
        self._arm_torque_util_step = 0.0
        for eq in self.seam_eqs_all:
            self.eq_break_force[eq] = self.episode_node_break
            self.eq_break_stretch[eq] = stretch_thr
            self.eq_fracture_impulse[eq] = imp_thr
            self.data.eq_active[eq] = 1

        if use_chute and "tank_pose_chute_top" in self.layout:
            ch = self.layout["tank_pose_chute_top"]
            base_p = np.asarray(ch["pos"], dtype=np.float64) + np.array([dx, 0.0, 0.0])
            base_q = np.asarray(ch["quat"], dtype=np.float64)
        else:
            base_p = self.tank_pose0 + np.array([dx, dy, 0.0])
            base_q = self._quat_mul(
                np.array([np.cos(dyaw / 2.0), 0.0, 0.0, np.sin(dyaw / 2.0)]),
                self.tank_quat0,
            )
        self.set_tank_and_flex_pose(base_p, base_q)
        self.episode_tank_xy = base_p[:2].copy()

        # Settle mobile base, torso & arms into ergonomic working stance
        self.data.qpos[self.base_qadr] = 0.0
        self.set_base(0.0, 0.0)
        self.data.qpos[self.lifter_qadr] = self.torso_work_q
        self.data.qpos[self.waist_qadr] = 0.0
        self.set_torso(self.torso_work_q, 0.0)
        for side in ("L", "R"):
            self.data.qpos[self.arm_qadr[side]] = self.home_q[side]
            self.set_arm(side, self.home_q[side])
            self.set_gripper(side, FINGER_OPEN, slam_guard=False)
        self.data.qvel[:] = 0.0

        mujoco.mj_forward(self.model, self.data)
        self.seam_ref_in_tank = [
            self._seam_offset_in_tank(eq) for eq in range(self.model.neq)
        ]
        self.episode_yaw0 = self.tank_yaw()
        self._last_yaw = self.episode_yaw0
        self._unwrapped_yaw_delta = 0.0

        # Let flexible HDPE flash aprons naturally settle/drape for 0.25 s when starting flat on table
        if not use_chute:
            for _ in range(125):
                mujoco.mj_step(self.model, self.data)
        self._filtered_wrench = {
            "L": np.zeros(6, dtype=np.float64),
            "R": np.zeros(6, dtype=np.float64),
        }
        self._filtered_tank_fn = {"L": 0.0, "R": 0.0}
        self._tank_contact_fn_sum = 0.0
        self._tank_contact_steps = 0
        self.metrics = self._make_empty_metrics()
        self._update_metrics()
        return self.metrics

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
            on_table = pos[1] < chute_join_y - 0.05 and pos[2] < table_z + 0.06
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
        # Reset tabletop tilt tracker after the 56-deg chute descent so max_tank_tilt_deg audits only tabletop handling!
        self.metrics.max_tank_tilt_deg = 0.0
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
        """Place tank and both attached 2D deformable flex meshes consistently in world frame."""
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
        self.data.qvel[:] = 0.0

    # ------------------------------------------------------------- actuation
    def base_xy(self) -> np.ndarray:
        return self.data.qpos[self.base_qadr].copy()

    def set_base(self, x: float, y: float) -> None:
        self.data.ctrl[self.base_act[0]] = float(np.clip(x, -0.22, 0.08))
        y_max = (
            float(self.layout.get("left_conveyor", {}).get("safe_base_y_max", 0.16))
            if "left_conveyor" in self.layout
            else 0.36
        )
        self.data.ctrl[self.base_act[1]] = float(np.clip(y, -0.38, y_max))

    def set_torso(self, lifter_q3: np.ndarray, waist_yaw: float = 0.0) -> None:
        q3 = np.asarray(lifter_q3, dtype=np.float64)
        for k, act in enumerate(self.lifter_act):
            self.data.ctrl[act] = float(q3[k])
        self.data.ctrl[self.waist_act] = float(waist_yaw)

    def set_arm(self, side: str, q: np.ndarray) -> None:
        """Command joint targets with standard robot gravity feedforward (still strictly capped by URDF torque limits)."""
        acts = self.arm_act[side]
        kp = np.maximum(self.model.actuator_gainprm[acts, 0], 1.0)
        # Feedforward gravity compensation eliminates ~3 cm static sag without inflating torque limits
        tau_g = self.data.qfrc_bias[self.arm_dofadr[side]]
        q_ff = np.asarray(q, dtype=np.float64) + np.clip(tau_g / kp, -0.18, 0.18)
        for k, act in enumerate(acts):
            lo, hi = self.model.actuator_ctrlrange[act]
            self.data.ctrl[act] = float(np.clip(q_ff[k], lo, hi))

    def set_gripper(
        self, side: str, opening: float, *, slam_guard: bool = True
    ) -> None:
        """Set jaw closure (-0.014=open, +0.021=closed) with velocity-lookahead slam guard."""
        cmd = float(np.clip(opening, FINGER_OPEN, FINGER_CLOSED))
        if slam_guard:
            fq = self.data.qpos[self.finger_qadr[side]]
            fdq = self.data.qvel[self.finger_dofadr[side]]
            margin = FINGER_CLOSED - fq
            if float(np.min(margin - fdq * 0.02)) < 0.0005 and cmd > float(np.max(fq)):
                cmd = min(cmd, FINGER_CLOSED - 0.001)
        for act in self.finger_act[side]:
            self.data.ctrl[act] = cmd

    def gripper_qpos(self, side: str) -> np.ndarray:
        return self.data.qpos[self.finger_qadr[side]].copy()

    def _apply_rear_conveyor_transport(self) -> None:
        """Convey any detached flash skirt resting on the left-side silver slat scrap conveyor along +Y."""
        if not self.cfg.enable_conveyor or self._rear_conv_geom < 0:
            return
        conv = self.layout.get("left_conveyor") or self.layout.get("rear_conveyor")
        if not conv:
            return
        x0, x1 = conv["x_range"]
        y0, y1 = conv["y_range"]
        ym = 0.5 * (y0 + y1)
        z_mid = float(conv["z_mid"])
        slope_tan = float(np.tan(np.deg2rad(conv["slope_deg"])))
        belt_v = np.asarray(conv["belt_dir"], dtype=np.float64) * float(
            self.cfg.conveyor_speed_mps
        )
        for side_name, eqs in self.seam_eqs.items():
            # Only convey fully detached flash skirts (never tug an attached skirt)
            if any(self.data.eq_active[eq] > 0.5 for eq in eqs):
                continue
            verts = self.flex_vertices_world(side_name)
            dofadrs = self.flex_dofadrs[side_name]
            on_belt_count = 0
            for vid, p in enumerate(verts):
                if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                    z_belt = z_mid + (p[1] - ym) * slope_tan
                    if -0.025 <= (p[2] - z_belt) <= 0.055:
                        on_belt_count += 1
                        d = dofadrs[vid]
                        self.data.qvel[d : d + 3] = (
                            0.85 * self.data.qvel[d : d + 3] + 0.15 * belt_v
                        )
            # Track continuous conveyor travel once >=25% of detached skirt vertices rest on the moving slats
            if on_belt_count >= max(4, len(verts) // 4):
                cy = float(verts[:, 1].mean())
                if self._conv_y_start[side_name] is None:
                    self._conv_y_start[side_name] = cy
                self._conv_y_max[side_name] = (
                    cy
                    if self._conv_y_max[side_name] is None
                    else max(self._conv_y_max[side_name], cy)
                )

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
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(R_tank[2, 2], -1.0, 1.0))))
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
        press_top_fn = 0.0
        conv_fn = 0.0
        table_fn = 0.0
        soft_top_hit = False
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

        for ci in range(d.ncon):
            con = d.contact[ci]
            f0, f1 = int(con.flex[0]), int(con.flex[1])
            a, b = int(con.geom1), int(con.geom2)

            if f0 >= 0 or f1 >= 0:
                # Flex contact: check L/R hand wrench + dual-jaw clamp
                side_hit = None
                if a in hand_L or b in hand_L:
                    side_hit = "L"
                elif a in hand_R or b in hand_R:
                    side_hit = "R"
                if side_hit is None:
                    continue
                mujoco.mj_contactForce(m, d, ci, cforce)
                fn_abs = float(abs(cforce[0]))
                hg = hand_L if side_hit == "L" else hand_R
                f_1on2 = con.frame.reshape(3, 3).T @ cforce[:3]
                f_hand_on_flex = (-f_1on2) if (b in hg) else f_1on2
                f_w[side_hit] = f_w[side_hit] + f_hand_on_flex
                t_w[side_hit] = t_w[side_hit] + np.cross(
                    con.pos - p_ft[side_hit], f_hand_on_flex
                )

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

            # Rigid-rigid contact: only compute mj_contactForce if a robot geom is involved
            if a in robot_all:
                rg, og = a, b
            elif b in robot_all:
                rg, og = b, a
            else:
                continue

            if og in tank_g:
                mujoco.mj_contactForce(m, d, ci, cforce)
                fn = float(abs(cforce[0]))
                wb_tank_fn += fn
                if rg in hand_L:
                    tfn_L += fn
                elif rg in hand_R:
                    tfn_R += fn
                if rg in robot_nh:
                    non_hand_fn += fn
                if fn > 3.0:
                    p_loc = R_tank.T @ (con.pos - p_tank)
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
                conv_fn += float(abs(cforce[0]))
            elif og in table_g:
                mujoco.mj_contactForce(m, d, ci, cforce)
                table_fn += float(abs(cforce[0]))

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
        wb_conv_max = 0.0
        wb_table_max = 0.0
        wb_soft_top = False
        wb_tilt_max = 0.0
        tau_util_max = 0.0
        acts_L = self.arm_act["L"]
        acts_R = self.arm_act["R"]
        lim_L = self._arm_force_lim["L"]
        lim_R = self._arm_force_lim["R"]

        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            (
                wrenches,
                hand_tfn,
                tot_fn,
                press_top_fn,
                nh_fn,
                conv_fn,
                table_fn,
                top_hit,
                tilt_deg,
                clamp_map,
            ) = self._scan_substep_contacts()
            self._update_seam_fracture(clamp_map=clamp_map)
            self._apply_rear_conveyor_transport()
            acc_L += wrenches["L"]
            acc_R += wrenches["R"]
            tfn_L += hand_tfn["L"]
            tfn_R += hand_tfn["R"]
            wb_total_sum += tot_fn
            wb_press_top_sum += press_top_fn
            if nh_fn > wb_non_hand_max:
                wb_non_hand_max = nh_fn
            if conv_fn > wb_conv_max:
                wb_conv_max = conv_fn
            if table_fn > wb_table_max:
                wb_table_max = table_fn
            if top_hit:
                wb_soft_top = True
            if tilt_deg > wb_tilt_max:
                wb_tilt_max = tilt_deg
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
        self._wb_conv_fn_step = wb_conv_max
        self._wb_table_fn_step = wb_table_max
        self._wb_soft_top_step = wb_soft_top
        self._wb_tilt_deg_step = wb_tilt_max
        self._arm_torque_util_step = tau_util_max
        self._update_metrics()
        return self.metrics

    # ----------------------------------------------------- seam fracture & contacts
    def seam_forces(self) -> np.ndarray:
        """Translational fracture force (N) carried by each seam ``<connect>`` constraint."""
        forces = np.zeros(self.model.neq, dtype=np.float64)
        nefc = int(self.data.nefc)
        if nefc == 0:
            return forces
        eq_mask = self.data.efc_type[:nefc] == int(
            mujoco.mjtConstraint.mjCNSTR_EQUALITY
        )
        if not np.any(eq_mask):
            return forces
        eq_ids = self.data.efc_id[:nefc][eq_mask]
        eq_f = self.data.efc_force[:nefc][eq_mask]
        np.add.at(forces, eq_ids, eq_f * eq_f)
        return np.sqrt(forces)

    def _update_seam_fracture(
        self, clamp_map: dict[tuple[str, str], tuple[bool, float]] | None = None
    ) -> None:
        """Cohesive-zone fracture-energy zipper tearing: resists bumps, peels progressively from crack tips."""
        forces = self.seam_forces()
        dt = float(self.model.opt.timestep)
        t_now = float(self.data.time)
        heal = float(self.cfg.damage_heal_rate_n)
        interior_mult = float(self.cfg.interior_strength_mult)

        # Refresh verified dual-jaw clamping timestamps per flash side BEFORE checking fractures
        if clamp_map is not None:
            for side_name in ("neg_y", "pos_y"):
                for arm in ("L", "R"):
                    cl, cfn = clamp_map[(arm, side_name)]
                    if cl and cfn >= 25.0:
                        self._last_clamped_time[side_name] = t_now
        else:
            for side_name in ("neg_y", "pos_y"):
                for arm in ("L", "R"):
                    cl, cfn, _, _ = self.flash_clamp_detail(arm, side_name)
                    if cl and cfn >= 25.0:
                        self._last_clamped_time[side_name] = t_now

        for side_name, eq_list in self.seam_eqs.items():
            n_eq = len(eq_list)
            # Snapshot active mask so at most crack-tip nodes advance cleanly per substep
            active_snap = [bool(self.data.eq_active[eq]) for eq in eq_list]
            for idx, eq in enumerate(eq_list):
                if not active_snap[idx]:
                    continue
                is_crack_tip = (
                    idx == 0
                    or idx == n_eq - 1
                    or (not active_snap[idx - 1])
                    or (not active_snap[idx + 1])
                )
                f = float(forces[eq])
                self.metrics.peak_seam_node_force = max(
                    self.metrics.peak_seam_node_force, f
                )
                f_eff = self.eq_break_force[eq] * (
                    1.0 if is_crack_tip else interior_mult
                )
                if f > f_eff:
                    self.seam_damage[eq] += (f - f_eff) * dt
                else:
                    self.seam_damage[eq] = max(0.0, self.seam_damage[eq] - heal * dt)

                broken = self.seam_damage[eq] >= self.eq_fracture_impulse[eq]
                if not broken and is_crack_tip:
                    cur_off = self._seam_offset_in_tank(eq)
                    stretch = float(np.linalg.norm(cur_off - self.seam_ref_in_tank[eq]))
                    broken = stretch > self.eq_break_stretch[eq]
                if broken:
                    self.data.eq_active[eq] = 0
                    self._seam_break_times[side_name].append(t_now)
                    self._zipper_total_breaks += 1
                    if is_crack_tip:
                        self._zipper_tip_breaks += 1
                    if (t_now - self._last_clamped_time[side_name]) <= 0.12:
                        self._clamped_breaks[side_name] += 1
                    else:
                        self._unclamped_breaks[side_name] += 1
            if self._detach_time[side_name] is None and all(
                not self.data.eq_active[eq] for eq in eq_list
            ):
                self._detach_time[side_name] = t_now

    def flash_clamp_detail(
        self, side: str, flash_side: str | None = None
    ) -> tuple[bool, float, int, int]:
        """Return ``(both_jaws_touching_flash, total_normal_clamp_force_N, n_contacts_jaw1, n_contacts_jaw2)``."""
        g1, g2 = self.finger_geom_ids[side]
        target_fid = self.flex_id[flash_side] if flash_side is not None else None
        n1 = 0
        n2 = 0
        fn_sum = 0.0
        cforce = np.zeros(6, dtype=np.float64)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            f0, f1 = int(con.flex[0]), int(con.flex[1])
            if target_fid is not None:
                if f0 != target_fid and f1 != target_fid:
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

    def _update_metrics(self) -> None:
        self.metrics.broken_neg_y = int(
            sum(1 for i in self.seam_eqs["neg_y"] if not self.data.eq_active[i])
        )
        self.metrics.broken_pos_y = int(
            sum(1 for i in self.seam_eqs["pos_y"] if not self.data.eq_active[i])
        )
        self.metrics.broken = int(
            sum(1 for i in self.primary_eqs if not self.data.eq_active[i])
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
                        (mean_f / max(self.cfg.brace_pad_area_m2, 1e-6)) / 1000.0, 1
                    )
                pkpa = (pfn / max(self.cfg.brace_pad_area_m2, 1e-6)) / 1000.0
                self.metrics.peak_tank_pressure_kpa = max(
                    self.metrics.peak_tank_pressure_kpa, pkpa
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

        # Strict first-principles hard gates: 75 N single-arm load, <= 50 N / 170 kPa front-edge press, zero scrap/clipping!
        safety_ok = (
            self.metrics.non_hand_tank_contacts == 0
            and self.metrics.robot_conveyor_contacts == 0
            and self.metrics.robot_table_contacts == 0
            and self.metrics.soft_top_hits == 0
            and self.metrics.detached_flash_tank_contacts == 0
            and self.metrics.max_tank_tilt_deg <= self.cfg.max_tank_tilt_limit_deg
            and self.metrics.whole_body_peak_tank_force_n
            <= self.cfg.whole_body_peak_force_limit_n
            and self.metrics.peak_press_hold_force <= self.cfg.max_press_force_limit_n
            and self.metrics.peak_single_arm_force_n <= self.cfg.single_arm_load_limit_n
            and (not self.metrics.safety_stop)
            and self.metrics.tank_dent_safe
            and (not self.metrics.attachment_active)
        )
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
            peel_ok = (
                self.metrics.broken == len(self.primary_eqs)
                and self.metrics.clamped_break_ratio_neg_y
                >= self.cfg.min_clamped_break_ratio
                and self.metrics.clamped_break_ratio_pos_y
                >= self.cfg.min_clamped_break_ratio
                and (
                    abs(self.metrics.tank_yaw_delta_deg) >= 150.0
                    or yaw_to_flipped <= 30.0
                )
            )
            conv_ok = (not need_conv) or (
                self.metrics.conveyor_deposited_neg_y
                and self.metrics.conveyor_deposited_pos_y
                and self.metrics.carry_clamped_neg_y
                and self.metrics.carry_clamped_pos_y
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

        fq_margin = (FINGER_CLOSED - self.data.qpos[self.finger_qadr[side]]) * 500.0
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
            obs[f"fq_margin_{side}"] = FINGER_CLOSED - obs[f"fq_{side}"]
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
