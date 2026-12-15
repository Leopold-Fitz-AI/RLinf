# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""MuJoCo model builder and exact 6214 Phase-4 MIT impedance controller for Real2Sim."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from feibian.tank_deflash.real2sim.mcap_loader import (
    ARM_IDS,
    LEFT_ARM_IDS,
    REAL_JOINT_NAMES,
    RIGHT_ARM_IDS,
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
    deadtime_dr_s: tuple[float, float] = (0.075, 0.130)  # Line-1 6214 p10..p90 (76.1..126.3 ms)
    speed_dr_mps: tuple[float, float] = (0.145, 0.185)  # Line-1 6214 p10..p90 (148.5..183.9 mm/s)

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
    extra_gripper_mass_kg: float = 0.0  # signed delta added to L/R_pgc_base_link mass
    arm_transport_delay_s: float = 0.006  # measured 500 Hz cmd->state lag: 6.0 ms
    gripper_dynamics: GripperDynamicsSpec = field(default_factory=GripperDynamicsSpec)
    gravity_ff_scale_7: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    vel_ff_scale: float = 1.0  # cmd_dq in MCAP already includes 0.85 vel_ff; 1.0 uses it as-is
    use_mcap_tau_ff: bool = False  # False -> use gravity_ff_scale * qfrc_bias; True -> use raw cmd_tau
    # Robot base standing offset relative to MuJoCo world (table top is at x=0.97, z=0.817)
    base_xy_yaw: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Tank placement override in MuJoCo world (None -> keep XML default pos=(0.94, 0, 0.817))
    tank_xy_yaw: tuple[float, float, float] | None = None
    # Contact compliance override for gripper silicone pad/jaw geoms (solref=[timeconst, dampratio])
    pad_solref: tuple[float, float] | None = None
    # Camera overrides (head_cam fovy matched to real stereo_params.json)
    head_cam_fovy: float | None = None
    head_cam_pos_delta: tuple[float, float, float] = (0.0, 0.0, 0.0)
    head_cam_rpy_delta_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wrist_cam_fovy: float | None = None
    # Whether to disable tank collision / use robot-only XML (100x faster for free-space actuator SysID)
    disable_tank_collision: bool = False
    robot_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "controller_mode": self.controller_mode,
            "armature_7": list(self.armature_7),
            "damping_7": list(self.damping_7),
            "frictionloss_7": list(self.frictionloss_7),
            "arm_mass_scale": self.arm_mass_scale,
            "extra_gripper_mass_kg": self.extra_gripper_mass_kg,
            "arm_transport_delay_s": self.arm_transport_delay_s,
            "gripper_dynamics": self.gripper_dynamics.to_dict(),
            "gravity_ff_scale_7": list(self.gravity_ff_scale_7),
            "vel_ff_scale": self.vel_ff_scale,
            "use_mcap_tau_ff": self.use_mcap_tau_ff,
            "base_xy_yaw": list(self.base_xy_yaw),
            "tank_xy_yaw": list(self.tank_xy_yaw) if self.tank_xy_yaw is not None else None,
            "pad_solref": list(self.pad_solref) if self.pad_solref is not None else None,
            "head_cam_fovy": self.head_cam_fovy,
            "head_cam_pos_delta": list(self.head_cam_pos_delta),
            "head_cam_rpy_delta_deg": list(self.head_cam_rpy_delta_deg),
            "wrist_cam_fovy": self.wrist_cam_fovy,
            "disable_tank_collision": self.disable_tank_collision,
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
) -> SimBindings:
    """Compile MuJoCo scene with optional MIT torque actuators, SysID dynamics, and camera overrides."""
    xml_path = scene_xml if scene_xml is not None else (DEFAULT_ROBOT_XML if params.robot_only else DEFAULT_SCENE_XML)
    spec = mujoco.MjSpec.from_file(str(xml_path))
    arm_names = {REAL_JOINT_NAMES[i] for i in ARM_IDS}
    arm_name_to_idx7 = {REAL_JOINT_NAMES[i]: (i - 4) % 7 for i in ARM_IDS}

    # 1. Convert the 14 arm <position> actuators into direct torque <motor> actuators when in MIT mode
    is_mit = params.controller_mode in ("mit_phase4", "mit_from_mcap")
    torque_lim_vec = (
        URDF_ARM_TORQUE_LIMIT if params.controller_mode == "mit_from_mcap" else PHASE4_ARM_TORQUE_LIMIT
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

        # Optional uniform arm link mass scaling (to match real heavier arm+harness+gripper)
        if abs(params.arm_mass_scale - 1.0) > 1e-6:
            for b in spec.bodies:
                if b.name.startswith(("L_", "R_")) and b.mass > 0:
                    b.mass *= float(params.arm_mass_scale)
                    b.inertia = [float(x * params.arm_mass_scale) for x in b.inertia]

        # Optional signed gripper housing mass delta (e.g. Line-2 without silicone pad vs 6214)
        if abs(params.extra_gripper_mass_kg) > 1e-6:
            for g in spec.geoms:
                if g.name in ("L_base_housing_col", "R_base_housing_col"):
                    g.mass = max(0.05, float(g.mass) + float(params.extra_gripper_mass_kg))

    # 2. Optional pad contact compliance override
    if params.pad_solref is not None:
        for g in spec.geoms:
            if any(tok in g.name.lower() for tok in ("sponge", "pad", "finger", "jaw")):
                g.solref = [float(params.pad_solref[0]), float(params.pad_solref[1])]

    # 3. Optional tank pose override or collision disable
    if params.disable_tank_collision:
        for b in spec.bodies:
            if b.name == "tank" or b.name.startswith(("clip_boss", "negx_bolster", "flash_")):
                for g in b.geoms:
                    g.contype = 0
                    g.conaffinity = 0
        for g in spec.geoms:
            if g.name == "table_top":
                g.contype = 0
                g.conaffinity = 0

    # 4. Camera FOV / extrinsics overrides
    for c in spec.cameras:
        if c.name == "head_cam":
            if params.head_cam_fovy is not None:
                c.fovy = float(params.head_cam_fovy)
            if any(abs(v) > 1e-9 for v in params.head_cam_pos_delta):
                c.pos = [float(c.pos[i] + params.head_cam_pos_delta[i]) for i in range(3)]
            if any(abs(v) > 1e-9 for v in params.head_cam_rpy_delta_deg):
                rx, ry, rz = [np.deg2rad(v) for v in params.head_cam_rpy_delta_deg]
                dq = _euler_xyz_to_quat(rx, ry, rz)
                q_cur = np.asarray(c.quat, dtype=np.float64)
                q_out = np.zeros(4, dtype=np.float64)
                mujoco.mju_mulQuat(q_out, q_cur, dq)
                c.quat = q_out.tolist()
        elif c.name in ("L_wrist_cam", "R_wrist_cam") and params.wrist_cam_fovy is not None:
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

    arm_act_id = np.array([jname_to_act[REAL_JOINT_NAMES[i]] for i in ARM_IDS], dtype=np.int32)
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
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_finger1_joint")]),
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{s}_finger2_joint")]),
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
    )
    if is_mit:
        apply_dynamics_in_place(bindings, params)
    return bindings


def apply_dynamics_in_place(b: SimBindings, params: SysIdParams) -> None:
    """Update arm dof armature/damping/frictionloss in-place without recompiling MjModel."""
    for idx14 in range(14):
        k = idx14 % 7
        vadr = int(b.arm_vadr[idx14])
        b.model.dof_armature[vadr] = float(params.armature_7[k])
        b.model.dof_damping[vadr] = float(params.damping_7[k])
        b.model.dof_frictionloss[vadr] = float(params.frictionloss_7[k])


def map_real_grip_to_finger_q(pos_m: float, finger_open: float, finger_closed: float) -> float:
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
    tau = kp_14 * (q_cmd_14 - q) + kd_14 * (params.vel_ff_scale * dq_cmd_14 - dq) + tau_ff
    lim = (
        torque_limit_14
        if torque_limit_14 is not None
        else (URDF_ARM_TORQUE_LIMIT if params.controller_mode == "mit_from_mcap" else PHASE4_ARM_TORQUE_LIMIT)
    )
    return np.clip(tau, -lim, lim)
