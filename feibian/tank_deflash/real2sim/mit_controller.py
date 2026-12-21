# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""MuJoCo model builder and exact 6214 Phase-4 MIT impedance controller for Real2Sim."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from feibian.tank_deflash.real2sim.mcap_loader import (
    ARM_IDS,
    REAL_JOINT_NAMES,
)

DEFAULT_SCENE_XML = (
    Path(__file__).resolve().parents[1]
    / "assets"
    / "latest_gripper_scene"
    / "tank_deflash_latest_gripper.xml"
)
DEFAULT_ROBOT_XML = (
    Path(__file__).resolve().parents[1]
    / "assets"
    / "latest_gripper_scene"
    / "cruzr_s2_latest_gripper.xml"
)

# Real 6214 Phase-4 MIT gains (b061e8d) for arm joints 4..17 (L then R)
PHASE4_ARM_KP = np.array(
    [150.0, 150.0, 130.0, 150.0, 95.0, 130.0, 95.0] * 2, dtype=np.float64
)
PHASE4_ARM_KD = np.array(
    [24.0, 24.0, 18.0, 22.0, 14.0, 18.0, 14.0] * 2, dtype=np.float64
)
# Per-joint motor torque limit intersected with uqi_middleware_motion cmd_effort_limit=50 Nm
PHASE4_ARM_TORQUE_LIMIT = np.array(
    [50.0, 50.0, 45.0, 45.0, 20.0, 20.0, 20.0] * 2, dtype=np.float64
)
# Hardware URDF motor torque ceilings (used when replaying legacy Line-2 kp=180/150/100 logs)
URDF_ARM_TORQUE_LIMIT = np.array(
    [80.0, 80.0, 45.0, 45.0, 20.0, 20.0, 20.0] * 2, dtype=np.float64
)


@dataclass(frozen=True)
class GripperDynamicsSpec:
    """Calibrated parallel gripper response from latest Line-1 6214 measurements (N=23 steps)."""

    deadtime_s: float = 0.093  # measured latest Line-1 6214 median: 93.1 ms
    max_speed_mps: float = 0.162  # measured latest Line-1 6214 median: 162.3 mm/s
    stroke_m: float = 0.050  # Line-1 cruzr gripper full opening
    deadtime_dr_s: tuple[float, float] = (
        0.075,
        0.130,
    )  # Line-1 6214 p10..p90 (76.1..126.3 ms)
    speed_dr_mps: tuple[float, float] = (
        0.145,
        0.185,
    )  # Line-1 6214 p10..p90 (148.5..183.9 mm/s)

    def to_dict(self) -> dict[str, Any]:
        return {
            "deadtime_s": self.deadtime_s,
            "max_speed_mps": self.max_speed_mps,
            "stroke_m": self.stroke_m,
            "deadtime_dr_s": list(self.deadtime_dr_s),
            "speed_dr_mps": list(self.speed_dr_mps),
        }


class GripperDelayFilter:
    """FIFO deadtime plus velocity-limited ramp matching real EtherCAT parallel gripper response."""

    def __init__(self, spec: GripperDynamicsSpec, dt_s: float = 0.002) -> None:
        self.spec = spec
        self.dt_s = float(dt_s)
        self._delay_steps = max(0, int(round(spec.deadtime_s / self.dt_s)))
        self._queue: deque[float] = deque()
        self._pos_m: float = spec.stroke_m

    def reset(self, init_pos_m: float) -> None:
        p = float(np.clip(init_pos_m, 0.0, self.spec.stroke_m))
        self._pos_m = p
        self._queue.clear()
        for _ in range(self._delay_steps):
            self._queue.append(p)

    def step(self, cmd_pos_m: float, dt_s: float | None = None) -> float:
        dt = self.dt_s if dt_s is None else float(dt_s)
        c = float(np.clip(cmd_pos_m, 0.0, self.spec.stroke_m))
        if self._delay_steps > 0:
            self._queue.append(c)
            delayed_target = self._queue.popleft()
        else:
            delayed_target = c
        max_delta = self.spec.max_speed_mps * dt
        delta = np.clip(delayed_target - self._pos_m, -max_delta, max_delta)
        self._pos_m = float(np.clip(self._pos_m + delta, 0.0, self.spec.stroke_m))
        return self._pos_m


@dataclass
class SysIdParams:
    """Calibrated Real2Sim physics & camera parameters for Cruzr S2 #6214."""

    # Control mode: "xml_default", "mit_phase4", or "mit_from_mcap"
    controller_mode: str = "mit_phase4"
    # Per-7-DOF symmetric joint dynamics (applied to both L and R arms)
    # [sh_pit, sh_rol, sh_yaw, elb_rol, elb_yaw, wr_pit, wr_rol]
    armature_7: tuple[float, ...] = (0.12, 0.12, 0.08, 0.10, 0.04, 0.04, 0.03)
    damping_7: tuple[float, ...] = (1.5, 1.5, 1.0, 1.2, 0.8, 0.8, 0.6)
    frictionloss_7: tuple[float, ...] = (4.5, 3.5, 2.5, 4.0, 1.8, 2.0, 1.2)
    # Scale applied to MuJoCo's own gravity torque when replacing cmd_tau with sim-consistent FF:
    # tau_ff_applied = gravity_ff_blend * qfrc_bias_arm + (1 - gravity_ff_blend) * cmd_tau_real
    # Plus residual gravity mismatch scale: real arm mass vs MJCF arm mass
    arm_mass_scale: float = 1.0
    scale_distal_gripper_mass: bool = False  # opt-in for unbaked XMLs; baked 77cm/95cm XMLs already include distal scaling
    extra_gripper_mass_kg: float = 0.0  # signed delta added to L/R_pgc_base_link mass
    arm_transport_delay_s: float = 0.006  # measured 500 Hz cmd->state lag: 6.0 ms
    gripper_dynamics: GripperDynamicsSpec = field(default_factory=GripperDynamicsSpec)
    gravity_ff_scale_7: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    vel_ff_scale: float = (
        1.0  # cmd_dq in MCAP already includes 0.85 vel_ff; 1.0 uses it as-is
    )
    use_mcap_tau_ff: bool = (
        False  # False -> use gravity_ff_scale * qfrc_bias; True -> use raw cmd_tau
    )
    # Robot base standing offset relative to MuJoCo world (XML default table top is at z=0.817)
    base_xy_yaw: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Table surface height override in base_link frame (6214 Probe 4 measured 0.6365 m; None -> keep XML 0.817)
    table_z_m: float | None = None
    # Table sliding friction override (6214 Probe 2 dry 304 steel: (0.14, 0.008, 0.001))
    table_friction: tuple[float, float, float] | None = None
    # Tank placement override in MuJoCo world (None -> keep XML default pos=(0.94, 0, table_z))
    tank_xy_yaw: tuple[float, float, float] | None = None
    # Contact compliance & friction override for silicone pad / jaw geoms
    pad_solref: tuple[float, float] | None = None
    pad_friction: tuple[float, float, float] | None = None
    # Absolute calibrated camera extrinsics/FOV overrides: {cam_name: {"pos": [3], "xyaxes": [6], "fovy": float}}
    camera_extrinsics: dict[str, dict[str, Any]] | None = None
    # Camera overrides (legacy relative deltas when camera_extrinsics is None)
    head_cam_fovy: float | None = None
    head_cam_pos_delta: tuple[float, float, float] = (0.0, 0.0, 0.0)
    head_cam_rpy_delta_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wrist_cam_fovy: float | None = None
    # Whether to disable tank collision / use robot-only XML (100x faster for free-space actuator SysID)
    disable_tank_collision: bool = False
    robot_only: bool = False
    # Source station tag for calibration overrides (e.g. "6214") so 6214 Probe 4 never overwrites 95cm/0980 scenes.
    calib_station: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "controller_mode": self.controller_mode,
            "armature_7": list(self.armature_7),
            "damping_7": list(self.damping_7),
            "frictionloss_7": list(self.frictionloss_7),
            "arm_mass_scale": self.arm_mass_scale,
            "scale_distal_gripper_mass": self.scale_distal_gripper_mass,
            "extra_gripper_mass_kg": self.extra_gripper_mass_kg,
            "arm_transport_delay_s": self.arm_transport_delay_s,
            "gripper_dynamics": self.gripper_dynamics.to_dict(),
            "gravity_ff_scale_7": list(self.gravity_ff_scale_7),
            "vel_ff_scale": self.vel_ff_scale,
            "use_mcap_tau_ff": self.use_mcap_tau_ff,
            "base_xy_yaw": list(self.base_xy_yaw),
            "table_z_m": self.table_z_m,
            "table_friction": list(self.table_friction)
            if self.table_friction is not None
            else None,
            "tank_xy_yaw": list(self.tank_xy_yaw)
            if self.tank_xy_yaw is not None
            else None,
            "pad_solref": list(self.pad_solref)
            if self.pad_solref is not None
            else None,
            "pad_friction": list(self.pad_friction)
            if self.pad_friction is not None
            else None,
            "camera_extrinsics": self.camera_extrinsics,
            "head_cam_fovy": self.head_cam_fovy,
            "head_cam_pos_delta": list(self.head_cam_pos_delta),
            "head_cam_rpy_delta_deg": list(self.head_cam_rpy_delta_deg),
            "wrist_cam_fovy": self.wrist_cam_fovy,
            "disable_tank_collision": self.disable_tank_collision,
            "calib_station": self.calib_station,
        }


@dataclass
class SimBindings:
    """Resolved joint/dof/actuator/sensor indices for fast 500 Hz Real2Sim stepping."""

    model: mujoco.MjModel
    data: mujoco.MjData
    joint_qadr: np.ndarray  # (20,) qpos addresses for REAL_JOINT_NAMES
    joint_vadr: np.ndarray  # (20,) dof/qvel addresses for REAL_JOINT_NAMES
    arm_qadr: np.ndarray  # (14,)
    arm_vadr: np.ndarray  # (14,)
    arm_act_id: np.ndarray  # (14,)
    non_arm_act_id: dict[int, int]  # real jid -> actuator id (lifter, waist, head)
    finger_act: dict[str, tuple[int, int]]  # "L"/"R" -> (act1, act2)
    finger_qadr: dict[str, tuple[int, int]]
    finger_open: float
    finger_closed: float
    base_qadr: tuple[int, int, int]
    base_act: tuple[int, int, int]
    ft_force_adr: dict[str, int]  # "L"/"R" -> sensordata start index (3 floats)
    ft_torque_adr: dict[str, int]  # "L"/"R" -> sensordata start index (3 floats)
    ft_site_id: dict[str, int]
    tcp_site_id: dict[str, int]
    baked_arm_mass_scale: float = 1.0
    applied_arm_mass_scale: float = 1.0
    arm_mass_scaled: bool = False
    ft_subtree_geoms: dict[str, set[int]] = field(default_factory=dict)


def xyaxes_to_quat(xyaxes: list[float] | np.ndarray) -> np.ndarray:
    """Convert MuJoCo 6-element camera xyaxes [x0,x1,x2,y0,y1,y2] into unit quaternion [w,x,y,z]."""
    arr = np.asarray(xyaxes, dtype=np.float64).reshape(6)
    x = arr[:3]
    x = x / np.linalg.norm(x)
    y = arr[3:] - np.dot(arr[3:], x) * x
    y = y / np.linalg.norm(y)
    z = np.cross(x, y)
    mat = np.column_stack([x, y, z]).reshape(9)
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, mat)
    return quat


DEFAULT_CALIBRATION = Path(__file__).parent / "calib" / "real2sim_6214_calibrated.json"
FT_CALIBRATION = DEFAULT_CALIBRATION.with_name("ft_gravity_6214.json")


def _is_non_6214_station(
    scene_xml: Path | str | None = None,
    station_kind: str | None = None,
) -> bool:
    """Return True for 95 cm / 0980 scenes that must not be overwritten by 6214 Probe 4 calib."""
    tokens = ("95cm", "0980")
    if station_kind and any(tok in str(station_kind).lower() for tok in tokens):
        return True
    if scene_xml is not None and any(tok in str(scene_xml).lower() for tok in tokens):
        return True
    return False


def _detect_baked_arm_mass_scale(xml_path: Path) -> float:
    """Read already-baked ``arm_mass_scale`` from sibling ``scene_layout*.json`` if present."""
    for layout_path in sorted(xml_path.parent.glob("scene_layout*.json")):
        try:
            layout = json.loads(layout_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        r2s = layout.get("real2sim_physics")
        if isinstance(r2s, dict) and r2s.get("arm_mass_scale") is not None:
            return float(r2s["arm_mass_scale"])
    return 1.0


def load_calibrated_sysid_params(
    calib_path: Path | None = None,
    *,
    robot_only: bool = False,
    controller_mode: str = "mit_phase4",
    scene_xml: Path | str | None = None,
    station_kind: str | None = None,
) -> SysIdParams:
    """Build SysIdParams populated with 6214 field probes + Phase-4 MIT SysID.

    When ``scene_xml`` or ``station_kind`` targets a 95 cm / 0980 scene, 6214 Probe 4
    camera extrinsics and 77 cm table height overrides are skipped to preserve the
    station's own geometry and camera calibration.
    """
    cpath = calib_path or DEFAULT_CALIBRATION
    calib = json.loads(Path(cpath).read_text(encoding="utf-8"))
    s3 = calib.get("s3_params", {})
    fp = calib.get("field_probes_6214", {})
    skip_6214_station_overrides = _is_non_6214_station(scene_xml, station_kind)

    table_z = (
        None
        if skip_6214_station_overrides
        else fp.get("probe4_handeye_and_table", {}).get("table_z_base_link_m")
    )
    p2 = fp.get("probe2_table_friction", {})
    table_fric = (float(p2["mu_kinetic"]), 0.008, 0.001) if "mu_kinetic" in p2 else None
    p3 = fp.get("probe3_silicone_pad", {})
    pad_sr = (
        (
            float(p3["recommended_solref_timeconst"]),
            float(p3.get("recommended_solref_dampratio", 1.0)),
        )
        if "recommended_solref_timeconst" in p3
        else (tuple(s3["pad_solref"]) if s3.get("pad_solref") else None)
    )
    pad_fric = (float(p3["mu_pad_tank"]), 0.015, 0.002) if "mu_pad_tank" in p3 else None

    cam_ext: dict[str, dict[str, Any]] = {}
    if not skip_6214_station_overrides:
        p4h = fp.get("probe4_head_stereo", {}).get("head_left", {})
        if "pos_m" in p4h and "mj_xyaxes" in p4h:
            cam_ext["head_cam"] = {
                "pos": list(p4h["pos_m"]),
                "xyaxes": list(p4h["mj_xyaxes"]),
                "fovy": 80.08,  # exact isotropic camL full 1280x720 fovy (fy=428.45, 0% black border)
            }
        w_cams = fp.get("probe4_handeye_and_table", {}).get("wrist_cameras", {})
        for wname in ("L_wrist_cam", "R_wrist_cam"):
            wc = w_cams.get(wname, {})
            if "pos_in_pgc_base_m" in wc and "mj_xyaxes" in wc:
                cam_ext[wname] = {
                    "pos": list(wc["pos_in_pgc_base_m"]),
                    "xyaxes": list(wc["mj_xyaxes"]),
                    "fovy": 62.82,  # exact D405 live CameraInfo fy=392.95 at 640x480
                }

    grip = calib.get("gripper_dynamics", {}).get("nominal_line1_6214", {})
    return SysIdParams(
        arm_transport_delay_s=float(calib.get("arm_transport_delay_s", 0.006)),
        gravity_ff_scale_7=tuple(s3.get("gravity_ff_scale_7", (1.0,) * 7)),
        vel_ff_scale=float(s3.get("vel_ff_scale", 1.0)),
        controller_mode=controller_mode,
        armature_7=tuple(s3.get("armature_7", SysIdParams.armature_7)),
        damping_7=tuple(s3.get("damping_7", SysIdParams.damping_7)),
        frictionloss_7=tuple(s3.get("frictionloss_7", SysIdParams.frictionloss_7)),
        arm_mass_scale=float(calib.get("arm_mass_scale", 1.0)),
        use_mcap_tau_ff=bool(s3.get("use_mcap_tau_ff", True)),
        gripper_dynamics=GripperDynamicsSpec(**grip),
        table_z_m=float(table_z) if table_z is not None else None,
        table_friction=table_fric,
        tank_xy_yaw=tuple(s3["tank_xy_yaw"]) if s3.get("tank_xy_yaw") else None,
        pad_solref=pad_sr,
        pad_friction=pad_fric,
        camera_extrinsics=cam_ext or None,
        robot_only=robot_only,
        calib_station=None if skip_6214_station_overrides else "6214",
    )


def _euler_xyz_to_quat(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = np.cos(rx * 0.5), np.sin(rx * 0.5)
    cy, sy = np.cos(ry * 0.5), np.sin(ry * 0.5)
    cz, sz = np.cos(rz * 0.5), np.sin(rz * 0.5)
    return np.array(
        [
            cx * cy * cz - sx * sy * sz,
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
        ],
        dtype=np.float64,
    )


def build_real2sim_model(
    params: SysIdParams,
    scene_xml: Path | None = None,
    *,
    station_kind: str | None = None,
) -> SimBindings:
    """Compile MuJoCo scene with optional MIT torque actuators, SysID dynamics, and camera overrides."""
    xml_path = Path(
        scene_xml
        if scene_xml is not None
        else (DEFAULT_ROBOT_XML if params.robot_only else DEFAULT_SCENE_XML)
    )
    spec = mujoco.MjSpec.from_file(str(xml_path))
    arm_names = {REAL_JOINT_NAMES[i] for i in ARM_IDS}
    arm_name_to_idx7 = {REAL_JOINT_NAMES[i]: (i - 4) % 7 for i in ARM_IDS}
    baked_mass_scale = _detect_baked_arm_mass_scale(xml_path)
    applied_mass_scale = baked_mass_scale
    arm_mass_scaled = abs(baked_mass_scale - 1.0) > 1e-6
    skip_6214_overrides = params.calib_station == "6214" and _is_non_6214_station(
        xml_path, station_kind
    )

    # 1. Convert the 14 arm <position> actuators into direct torque <motor> actuators when in MIT mode
    is_mit = params.controller_mode in ("mit_phase4", "mit_from_mcap")
    torque_lim_vec = (
        URDF_ARM_TORQUE_LIMIT
        if params.controller_mode == "mit_from_mcap"
        else PHASE4_ARM_TORQUE_LIMIT
    )
    if is_mit:
        for a in spec.actuators:
            if a.target in arm_names:
                k = arm_name_to_idx7[a.target]
                lim = float(torque_lim_vec[k])
                a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
                a.biastype = mujoco.mjtBias.mjBIAS_NONE
                a.dyntype = mujoco.mjtDyn.mjDYN_NONE
                a.gainprm[0] = 1.0
                a.biasprm[:] = 0.0
                a.ctrlrange = [-lim, lim]
                a.forcerange = [-lim, lim]

        # Idempotent arm link (and optional distal gripper) mass scaling relative to XML baked scale.
        rel_mass_scale = float(params.arm_mass_scale) / max(baked_mass_scale, 1e-6)
        if abs(rel_mass_scale - 1.0) > 1e-6:
            for b in spec.bodies:
                if not b.name.startswith(("L_", "R_")):
                    continue
                if b.mass > 0:
                    b.mass *= rel_mass_scale
                    b.inertia = [float(x * rel_mass_scale) for x in b.inertia]
                elif params.scale_distal_gripper_mass:
                    # Distal gripper bodies derive mass/inertia from collision geoms.
                    for g in b.geoms:
                        if np.isfinite(g.mass) and g.mass > 0:
                            g.mass = float(g.mass) * rel_mass_scale
                        elif (
                            np.isnan(g.mass)
                            and np.isfinite(g.density)
                            and g.density > 0
                        ):
                            g.density = float(g.density) * rel_mass_scale
            applied_mass_scale = float(params.arm_mass_scale)
            arm_mass_scaled = True

        # Optional signed gripper housing mass delta (e.g. Line-2 without silicone pad vs 6214)
        if abs(params.extra_gripper_mass_kg) > 1e-6:
            for g in spec.geoms:
                if g.name in ("L_base_housing_col", "R_base_housing_col"):
                    g.mass = max(
                        0.05, float(g.mass) + float(params.extra_gripper_mass_kg)
                    )

    # 2. Optional silicone pad contact compliance & friction overrides (keep inner metal jaw teeth crisp at 0.008)
    _silicone_solref_tokens = (
        "silicone",
        "side_palm_pad",
        "palm_pad",
        "sponge",
        "nose_bumper",
        "dorsal_bumper",
        "side_bumper",
    )
    _metal_jaw_tokens = ("serrated", "hook_tip", "_root_col", "_shank_col")
    if params.pad_solref is not None:
        for g in spec.geoms:
            if g.contype == 0:
                continue
            low = g.name.lower()
            if any(tok in low for tok in _silicone_solref_tokens):
                g.solref = [float(params.pad_solref[0]), float(params.pad_solref[1])]
            elif any(tok in low for tok in _metal_jaw_tokens):
                g.solref = [0.008, 1.0]
    if params.pad_friction is not None:
        for g in spec.geoms:
            low = g.name.lower()
            if "side_palm_pad" in low or "silicone" in low:
                g.friction = [float(v) for v in params.pad_friction]

    # 2b. Optional real 6214 table height & dry stainless steel friction overrides
    if params.table_friction is not None:
        for g in spec.geoms:
            if g.name == "table_top":
                g.friction = [float(v) for v in params.table_friction]
    if (
        params.table_z_m is not None
        and not params.robot_only
        and not skip_6214_overrides
    ):
        dz_tbl = float(params.table_z_m) - 0.817
        if abs(dz_tbl) > 1e-6:
            table_shift_geoms = (
                "table_top",
                "table_apron",
                "table_front_rail",
                "table_south_stop_l",
                "table_south_stop_r",
                "estop_box_body",
                "estop_yellow_plate",
                "estop_red_btn",
                "cycle_green_btn",
                "cycle_orange_btn",
            )
            floor_z = -0.133
            for g in spec.geoms:
                if g.name in table_shift_geoms:
                    g.pos = [float(g.pos[0]), float(g.pos[1]), float(g.pos[2] + dz_tbl)]
                elif g.name.startswith("table_leg_"):
                    new_top = float(g.pos[2] + g.size[2] + dz_tbl)
                    half_h = max(0.05, 0.5 * (new_top - floor_z))
                    g.pos = [float(g.pos[0]), float(g.pos[1]), float(floor_z + half_h)]
                    g.size = [float(g.size[0]), float(g.size[1]), float(half_h)]
            for b in spec.bodies:
                if b.name == "tank" or b.name.startswith(
                    ("clip_boss", "negx_bolster", "flash_")
                ):
                    b.pos = [float(b.pos[0]), float(b.pos[1]), float(b.pos[2] + dz_tbl)]

    # 3. Optional tank pose override or collision disable
    if params.disable_tank_collision:
        for b in spec.bodies:
            if b.name == "tank" or b.name.startswith(
                ("clip_boss", "negx_bolster", "flash_")
            ):
                for g in b.geoms:
                    g.contype = 0
                    g.conaffinity = 0
        for g in spec.geoms:
            if g.name == "table_top":
                g.contype = 0
                g.conaffinity = 0

    # 4. Camera FOV / extrinsics overrides (absolute calibrated extrinsics take precedence)
    for c in spec.cameras:
        if (
            not skip_6214_overrides
            and params.camera_extrinsics
            and c.name in params.camera_extrinsics
        ):
            ce = params.camera_extrinsics[c.name]
            if "pos" in ce:
                c.pos = [float(v) for v in ce["pos"]]
            if "xyaxes" in ce:
                c.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
                c.quat = xyaxes_to_quat(ce["xyaxes"]).tolist()
            elif "quat" in ce:
                c.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
                c.quat = [float(v) for v in ce["quat"]]
            if "fovy" in ce:
                c.fovy = float(ce["fovy"])
        elif c.name == "head_cam":
            if params.head_cam_fovy is not None:
                c.fovy = float(params.head_cam_fovy)
            if any(abs(v) > 1e-9 for v in params.head_cam_pos_delta):
                c.pos = [
                    float(c.pos[i] + params.head_cam_pos_delta[i]) for i in range(3)
                ]
            if any(abs(v) > 1e-9 for v in params.head_cam_rpy_delta_deg):
                rx, ry, rz = [np.deg2rad(v) for v in params.head_cam_rpy_delta_deg]
                dq = _euler_xyz_to_quat(rx, ry, rz)
                q_cur = np.asarray(c.quat, dtype=np.float64)
                q_out = np.zeros(4, dtype=np.float64)
                mujoco.mju_mulQuat(q_out, q_cur, dq)
                c.quat = q_out.tolist()
        elif (
            c.name in ("L_wrist_cam", "R_wrist_cam")
            and params.wrist_cam_fovy is not None
        ):
            c.fovy = float(params.wrist_cam_fovy)

    model = spec.compile()
    data = mujoco.MjData(model)

    # Resolve joint / actuator / sensor IDs
    joint_qadr = np.zeros(20, dtype=np.int32)
    joint_vadr = np.zeros(20, dtype=np.int32)
    for i, jname in enumerate(REAL_JOINT_NAMES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            raise ValueError(f"Joint '{jname}' not found in MjModel")
        joint_qadr[i] = int(model.jnt_qposadr[jid])
        joint_vadr[i] = int(model.jnt_dofadr[jid])

    arm_qadr = joint_qadr[list(ARM_IDS)]
    arm_vadr = joint_vadr[list(ARM_IDS)]

    # Map joint -> actuator
    jname_to_act: dict[str, int] = {}
    for aid in range(model.nu):
        jid = int(model.actuator_trnid[aid, 0])
        if jid >= 0:
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if jname:
                jname_to_act[jname] = aid

    arm_act_id = np.array(
        [jname_to_act[REAL_JOINT_NAMES[i]] for i in ARM_IDS], dtype=np.int32
    )
    non_arm_act_id = {
        i: jname_to_act[REAL_JOINT_NAMES[i]]
        for i in range(20)
        if i not in ARM_IDS and REAL_JOINT_NAMES[i] in jname_to_act
    }

    finger_act = {
        "L": (jname_to_act["L_finger1_joint"], jname_to_act["L_finger2_joint"]),
        "R": (jname_to_act["R_finger1_joint"], jname_to_act["R_finger2_joint"]),
    }
    finger_qadr = {
        s: (
            int(
                model.jnt_qposadr[
                    mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_finger1_joint"
                    )
                ]
            ),
            int(
                model.jnt_qposadr[
                    mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_finger2_joint"
                    )
                ]
            ),
        )
        for s in ("L", "R")
    }
    f1_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "L_finger1_joint")
    finger_open = float(model.jnt_range[f1_jid, 0])
    finger_closed = float(model.jnt_range[f1_jid, 1])

    base_names = ("base_x_joint", "base_y_joint", "base_yaw_joint")
    base_qadr = tuple(
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
        for n in base_names
    )
    base_act = tuple(jname_to_act[n] for n in base_names)

    def _sadr(sname: str) -> int:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sname)
        if sid < 0:
            raise ValueError(f"Sensor '{sname}' not found")
        return int(model.sensor_adr[sid])

    ft_force_adr = {"L": _sadr("L_wrist_force"), "R": _sadr("R_wrist_force")}
    ft_torque_adr = {"L": _sadr("L_wrist_torque"), "R": _sadr("R_wrist_torque")}
    ft_site_id = {
        s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{s}_ft_site")
        for s in ("L", "R")
    }
    tcp_site_id = {
        s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{s}_tcp")
        for s in ("L", "R")
    }

    ft_subtree_geoms: dict[str, set[int]] = {}
    for side in ("L", "R"):
        sid = ft_site_id[side]
        if sid >= 0:
            root_b = int(model.site_bodyid[sid])
            sub_bodies: set[int] = set()
            for bid in range(model.nbody):
                cur = bid
                while cur > 0:
                    if cur == root_b:
                        sub_bodies.add(bid)
                        break
                    cur = int(model.body_parentid[cur])
            ft_subtree_geoms[side] = {
                gi
                for gi in range(model.ngeom)
                if int(model.geom_bodyid[gi]) in sub_bodies
            }
        else:
            ft_subtree_geoms[side] = set()

    bindings = SimBindings(
        model=model,
        data=data,
        joint_qadr=joint_qadr,
        joint_vadr=joint_vadr,
        arm_qadr=arm_qadr,
        arm_vadr=arm_vadr,
        arm_act_id=arm_act_id,
        non_arm_act_id=non_arm_act_id,
        finger_act=finger_act,
        finger_qadr=finger_qadr,
        finger_open=finger_open,
        finger_closed=finger_closed,
        base_qadr=base_qadr,
        base_act=base_act,
        ft_force_adr=ft_force_adr,
        ft_torque_adr=ft_torque_adr,
        ft_site_id=ft_site_id,
        tcp_site_id=tcp_site_id,
        baked_arm_mass_scale=baked_mass_scale,
        applied_arm_mass_scale=applied_mass_scale,
        arm_mass_scaled=arm_mass_scaled,
        ft_subtree_geoms=ft_subtree_geoms,
    )
    if is_mit:
        apply_dynamics_in_place(bindings, params)
    return bindings


def apply_arm_mass_scale_in_place(b: SimBindings, target_scale: float) -> float:
    """Idempotently scale all ``L_*`` / ``R_*`` arm and gripper body masses to ``target_scale``."""
    target = float(target_scale)
    rel = target / max(b.applied_arm_mass_scale, 1e-6)
    if abs(rel - 1.0) <= 1e-6:
        return b.applied_arm_mass_scale
    for bid in range(b.model.nbody):
        bname = mujoco.mj_id2name(b.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname.startswith(("L_", "R_")) and b.model.body_mass[bid] > 0.0:
            b.model.body_mass[bid] *= rel
            b.model.body_inertia[bid] *= rel
    mujoco.mj_setConst(b.model, b.data)
    b.applied_arm_mass_scale = target
    b.arm_mass_scaled = abs(target - 1.0) > 1e-6
    return b.applied_arm_mass_scale


def read_sim_ft_wrench_gravity_free(
    b: SimBindings,
    side: str,
    *,
    sensor_rotation: np.ndarray | None = None,
) -> np.ndarray:
    """Return dynamic gravity-removed 6-axis external wrench (``F_env_on_tool``) including ``<flexcomp>`` contacts."""
    m, d = b.model, b.data
    sid = b.ft_site_id[side]
    body = int(m.site_bodyid[sid])
    rotation = d.site_xmat[sid].reshape(3, 3)
    p_ft = d.site_xpos[sid]

    f_raw = d.sensordata[b.ft_force_adr[side] : b.ft_force_adr[side] + 3]
    t_raw = d.sensordata[b.ft_torque_adr[side] : b.ft_torque_adr[side] + 3]
    support = -m.body_subtreemass[body] * m.opt.gravity
    moment = np.cross(d.subtree_com[body] - p_ft, support)

    f_flex_w = np.zeros(3, dtype=np.float64)
    t_flex_w = np.zeros(3, dtype=np.float64)
    sub_geoms = b.ft_subtree_geoms.get(side)
    if sub_geoms and int(d.ncon) > 0:
        cf = np.zeros(6, dtype=np.float64)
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
            f_on_tool = f_1on2_w if in2 else -f_1on2_w
            t_on_tool = t_1on2_w if in2 else -t_1on2_w
            f_flex_w += f_on_tool
            t_flex_w += t_on_tool + np.cross(con.pos - p_ft, f_on_tool)

    f_ext_site = rotation.T @ (support + f_flex_w) - f_raw
    t_ext_site = rotation.T @ (moment + t_flex_w) - t_raw
    if sensor_rotation is not None:
        mount = np.asarray(sensor_rotation, dtype=np.float64).reshape(3, 3)
        f_ext_site = mount @ f_ext_site
        t_ext_site = mount @ t_ext_site
    return np.concatenate([f_ext_site, t_ext_site])


def apply_dynamics_in_place(b: SimBindings, params: SysIdParams) -> None:
    """Update arm dof armature/damping/frictionloss in-place without recompiling MjModel."""
    for idx14 in range(14):
        k = idx14 % 7
        vadr = int(b.arm_vadr[idx14])
        b.model.dof_armature[vadr] = float(params.armature_7[k])
        b.model.dof_damping[vadr] = float(params.damping_7[k])
        b.model.dof_frictionloss[vadr] = float(params.frictionloss_7[k])


def map_real_grip_to_finger_q(
    pos_m: float, finger_open: float, finger_closed: float
) -> float:
    """Map real /ecat/*_grip pos [0.000 closed .. 0.050 open] m to MuJoCo slide joint target."""
    frac = float(np.clip(pos_m / 0.050, 0.0, 1.0))
    return finger_closed + frac * (finger_open - finger_closed)


def compute_mit_torque(
    b: SimBindings,
    params: SysIdParams,
    q_cmd_14: np.ndarray,
    dq_cmd_14: np.ndarray,
    tau_cmd_14: np.ndarray,
    kp_14: np.ndarray,
    kd_14: np.ndarray,
    torque_limit_14: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact MIT torque at 500 Hz inside MuJoCo."""
    q = b.data.qpos[b.arm_qadr]
    dq = b.data.qvel[b.arm_vadr]
    if params.use_mcap_tau_ff:
        tau_ff = tau_cmd_14
    else:
        g_scale = np.array(list(params.gravity_ff_scale_7) * 2, dtype=np.float64)
        tau_ff = g_scale * b.data.qfrc_bias[b.arm_vadr]
    tau = (
        kp_14 * (q_cmd_14 - q) + kd_14 * (params.vel_ff_scale * dq_cmd_14 - dq) + tau_ff
    )
    lim = (
        torque_limit_14
        if torque_limit_14 is not None
        else (
            URDF_ARM_TORQUE_LIMIT
            if params.controller_mode == "mit_from_mcap"
            else PHASE4_ARM_TORQUE_LIMIT
        )
    )
    return np.clip(tau, -lim, lim)


class StationMIT:
    """Run the 250 Hz command latch and transport delay on the 500 Hz physics clock."""

    def __init__(
        self,
        scene: Path,
        calibration: Path | None = None,
        *,
        station_kind: str | None = None,
    ) -> None:
        self.path = Path(calibration or DEFAULT_CALIBRATION)
        ft = json.loads(FT_CALIBRATION.read_text())
        self.sensor_rotation = np.array(
            [ft[side]["R_sensor_from_mjsite"] for side in "LR"]
        )
        contract = json.loads(self.path.read_text())["vla_contract"]
        self.kp = np.asarray(contract["mit_kp_14"], dtype=float)
        self.kd = np.asarray(contract["mit_kd_14"], dtype=float)
        for gains in (self.kp, self.kd):
            if gains.shape != (14,) or not np.all(np.isfinite(gains) & (gains > 0)):
                raise ValueError(f"Expected 14 positive finite MIT gains, got {gains}")
        # The station XML owns table height and the spawn sampler owns the tank pose.
        self.params = replace(
            load_calibrated_sysid_params(
                self.path, scene_xml=scene, station_kind=station_kind
            ),
            table_z_m=None,
            tank_xy_yaw=None,
            use_mcap_tau_ff=True,
        )
        self.b = build_real2sim_model(self.params, scene, station_kind=station_kind)
        self.dt = self.b.model.opt.timestep
        if not np.isclose(self.dt, 0.002):
            raise ValueError(f"Expected 500 Hz physics, got dt={self.dt}")
        self.delay = round(self.params.arm_transport_delay_s / self.dt)
        if self.delay < 0:
            raise ValueError(f"Expected nonnegative arm delay, got {self.delay} ticks")
        self.gravity_scale = np.tile(self.params.gravity_ff_scale_7, 2)
        self.filters = [
            GripperDelayFilter(self.params.gripper_dynamics, self.dt) for _ in range(2)
        ]
        self.reset()

    def reset(self) -> None:
        """Flush transport queues at the initialized pose, including gripper dead time."""
        self.tick = 0
        d = self.b.data
        self.latched = np.stack(
            [
                d.qpos[self.b.arm_qadr],
                np.zeros(14),
                self.gravity_scale * d.qfrc_bias[self.b.arm_vadr],
            ]
        )
        self.pending = deque([self.latched] * self.delay)
        self.applied = self.latched
        for grip in self.filters:
            grip.reset(grip.spec.stroke_m)

    def save(self) -> dict[str, Any]:
        """Snapshot only dynamic inputs, excluding model and simulation data."""
        import copy

        return copy.deepcopy(
            {
                key: getattr(self, key)
                for key in ("tick", "latched", "pending", "applied", "filters")
            }
        )

    def load(self, state: dict[str, Any]) -> None:
        """Restore the command clock without advancing physics."""
        import copy

        for key in ("tick", "latched", "pending", "applied", "filters"):
            setattr(self, key, copy.deepcopy(state[key]))

    def command(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        grip: np.ndarray,
        tau: np.ndarray | None = None,
    ) -> None:
        """Apply MIT before one physics tick. Logged torque replaces model bias."""
        b = self.b
        if self.tick % 2 == 0:
            ff = (
                self.gravity_scale * b.data.qfrc_bias[b.arm_vadr]
                if tau is None
                else tau
            )
            self.latched = np.stack([q, dq, ff])
        self.pending.append(self.latched)
        self.applied = self.pending.popleft()
        b.data.ctrl[b.arm_act_id] = compute_mit_torque(
            b, self.params, *self.applied, self.kp, self.kd
        )
        for i, filt in enumerate(self.filters):
            pos = filt.step(grip[i] * filt.spec.stroke_m)
            b.data.ctrl[list(b.finger_act["LR"[i]])] = b.finger_closed + (
                b.finger_open - b.finger_closed
            ) * (pos / filt.spec.stroke_m)
        self.tick += 1
