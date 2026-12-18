# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Domain schema, atomic HDF5 I/O, action derivation, and replay audit for tank deflashing."""

from __future__ import annotations

import json
import math
import os
import pickle
import sys
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Callable

import h5py
import mujoco
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from feibian.tank_deflash.tank_spawn import TankSpawnMode, wrap_angle_rad

SCHEMA_VERSION = "2.0"
TAPE_HZ = 50
SUBSTEPS_PER_TAPE_STEP = 10
ALLOWED_CONTROL_HZ = (50, 25, 10, 5)
VALID_THERMAL_MODES = ("warm", "cooled")
VALID_ADHESION_LEVELS = ("off", "nominal", "heavy")
VALID_RENDER_BACKENDS = ("filament", "classic")

TAPE_REQUIRED_GROUPS = ("state", "cmd", "init")
EPISODE_REQUIRED_GROUPS = ("obs", "action", "meta", "privileged")
PRIVILEGED_OBS_FORBIDDEN_SUBSTRINGS = (
    "tank_pose",
    "tank_xy",
    "tank_yaw",
    "privileged",
    "seam_",
    "clip_",
    "flex_vert",
)

_ARM_JOINT_SUFFIXES = (
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_roll_joint",
    "elbow_yaw_joint",
    "wrist_pitch_joint",
    "wrist_roll_joint",
)


class SkillId(str, Enum):
    """Supported SE(2) tank-deflashing data-collection skills."""

    CLAMP_PEEL = "clamp_peel"
    FUNNEL_ALIGN = "funnel_align"
    FULL_SE2_DEFLASH = "full_se2_deflash"
    ALIGN_SOUTH_FIXED = "align_south_fixed"
    PEEL_LONG_FIXED = "peel_long_fixed"
    PEEL_SHORT_FIXED = "peel_short_fixed"
    STATION_CYCLE_V2 = "station_cycle_v2"


STATION_SKILLS = frozenset(
    (
        SkillId.ALIGN_SOUTH_FIXED,
        SkillId.PEEL_LONG_FIXED,
        SkillId.PEEL_SHORT_FIXED,
        SkillId.STATION_CYCLE_V2,
    )
)


class SkillPhase(IntEnum):
    """Discrete per-step phase label recorded at 50 Hz."""

    APPROACH = 0
    CLAMP = 1
    PEEL = 2
    FUNNEL = 3
    RETREAT = 4


@dataclass(frozen=True)
class CollectionConfig:
    """Validated specification for Pass-1 physics rollout and Pass-2 rendering."""

    gripper_mode: str = "lpg300_latest"
    skill: SkillId = SkillId.CLAMP_PEEL
    spawn_mode: TankSpawnMode = TankSpawnMode.TABLE_RANDOM
    thermal_modes: tuple[str, ...] = ("warm", "cooled")
    adhesion_levels: tuple[str, ...] = ("nominal",)
    control_hz: int = 25
    cameras: tuple[str, ...] = ("head_cam", "L_wrist_cam", "R_wrist_cam")
    image_size: tuple[int, int] = (224, 224)
    render_backend: str = "filament"
    visual_dr_copies: int = 1
    perturb_recovery_prob: float = 0.0
    max_single_arm_force_n: float = 75.0
    max_tank_tilt_deg: float = 3.0
    require_zero_collisions: bool = True
    randomize_physics: bool = True
    chute_dx_range_m: tuple[float, float] | None = None
    chute_ds_range_m: tuple[float, float] | None = None
    chute_dyaw_range_deg: tuple[float, float] | None = None
    tank_x_range_m: tuple[float, float] | None = None
    tank_y_range_m: tuple[float, float] | None = None
    tank_yaw_range_deg: tuple[float, float] | None = None
    table_friction_range: tuple[float, float] | None = None
    south_base_se2: tuple[float, float, float] | None = None
    west_base_se2: tuple[float, float, float] | None = None
    timed_peel: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.gripper_mode, str) or not self.gripper_mode.strip():
            raise ValueError(f"gripper_mode must be a non-empty string, got {self.gripper_mode!r}")

        if not isinstance(self.skill, SkillId):
            object.__setattr__(self, "skill", SkillId(self.skill))
        if not isinstance(self.spawn_mode, TankSpawnMode):
            object.__setattr__(self, "spawn_mode", TankSpawnMode(self.spawn_mode))

        for name in ("south_base_se2", "west_base_se2"):
            base = getattr(self, name)
            if base is not None:
                if len(base) != 3 or not all(math.isfinite(float(v)) for v in base):
                    raise ValueError(
                        f"Expected finite x, y, yaw in radians for {name}, got {base}"
                    )
                object.__setattr__(self, name, tuple(map(float, base)))
        if self.timed_peel and (
            self.skill not in (SkillId.PEEL_LONG_FIXED, SkillId.PEEL_SHORT_FIXED)
            or self.control_hz != 25
        ):
            raise ValueError("Timed peeling requires a fixed peel skill at 25 Hz")
        if self.skill in STATION_SKILLS and self.gripper_mode != "lpg300_latest":
            raise ValueError(
                f"Station skills require lpg300_latest, got {self.gripper_mode}"
            )
        thermals = tuple(str(m) for m in self.thermal_modes)
        if not thermals or any(m not in VALID_THERMAL_MODES for m in thermals):
            raise ValueError(
                f"thermal_modes must be non-empty subset of {VALID_THERMAL_MODES}, got {thermals!r}"
            )
        object.__setattr__(self, "thermal_modes", thermals)

        adhesions = tuple(str(a) for a in self.adhesion_levels)
        if not adhesions or any(a not in VALID_ADHESION_LEVELS for a in adhesions):
            raise ValueError(
                f"adhesion_levels must be non-empty subset of {VALID_ADHESION_LEVELS}, got {adhesions!r}"
            )
        object.__setattr__(self, "adhesion_levels", adhesions)

        if isinstance(self.control_hz, bool) or not isinstance(self.control_hz, int):
            raise ValueError(f"control_hz must be an integer, got {self.control_hz!r}")
        if self.control_hz not in ALLOWED_CONTROL_HZ:
            raise ValueError(
                f"control_hz must be one of {ALLOWED_CONTROL_HZ} (dividing 50 Hz evenly), "
                f"got {self.control_hz}"
            )

        cams = tuple(str(c).strip() for c in self.cameras)
        if not cams or any(not c for c in cams) or len(set(cams)) != len(cams):
            raise ValueError(f"cameras must be non-empty unique names, got {self.cameras!r}")
        object.__setattr__(self, "cameras", cams)

        if len(self.image_size) != 2:
            raise ValueError(f"image_size must be (width, height), got {self.image_size!r}")
        w, h = self.image_size
        if (
            isinstance(w, bool)
            or isinstance(h, bool)
            or not isinstance(w, int)
            or not isinstance(h, int)
            or w < 32
            or h < 32
        ):
            raise ValueError(f"image_size dimensions must be ints >= 32, got {self.image_size!r}")
        object.__setattr__(self, "image_size", (w, h))

        if self.render_backend not in VALID_RENDER_BACKENDS:
            raise ValueError(
                f"render_backend must be one of {VALID_RENDER_BACKENDS}, got {self.render_backend!r}"
            )

        if (
            isinstance(self.visual_dr_copies, bool)
            or not isinstance(self.visual_dr_copies, int)
            or self.visual_dr_copies < 1
        ):
            raise ValueError(
                f"visual_dr_copies must be an int >= 1, got {self.visual_dr_copies!r}"
            )

        p_rec = float(self.perturb_recovery_prob)
        if not math.isfinite(p_rec) or p_rec < 0.0 or p_rec > 1.0:
            raise ValueError(
                f"perturb_recovery_prob must be in [0.0, 1.0], got {self.perturb_recovery_prob!r}"
            )
        object.__setattr__(self, "perturb_recovery_prob", p_rec)

        f_max = float(self.max_single_arm_force_n)
        if not math.isfinite(f_max) or f_max <= 0.0:
            raise ValueError(
                f"max_single_arm_force_n must be > 0, got {self.max_single_arm_force_n!r}"
            )
        object.__setattr__(self, "max_single_arm_force_n", f_max)

        tilt_max = float(self.max_tank_tilt_deg)
        if not math.isfinite(tilt_max) or tilt_max <= 0.0:
            raise ValueError(f"max_tank_tilt_deg must be > 0, got {self.max_tank_tilt_deg!r}")
        object.__setattr__(self, "max_tank_tilt_deg", tilt_max)

        object.__setattr__(self, "require_zero_collisions", bool(self.require_zero_collisions))
        object.__setattr__(self, "randomize_physics", bool(self.randomize_physics))

        for fname, positive_only in (
            ("chute_dx_range_m", False),
            ("chute_ds_range_m", False),
            ("chute_dyaw_range_deg", False),
            ("tank_x_range_m", False),
            ("tank_y_range_m", False),
            ("tank_yaw_range_deg", False),
            ("table_friction_range", True),
        ):
            val = getattr(self, fname)
            if val is None:
                continue
            if len(val) != 2:
                raise ValueError(f"{fname} must be a (lo, hi) pair, got {val!r}")
            lo, hi = float(val[0]), float(val[1])
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                raise ValueError(f"{fname} must be finite with lo <= hi, got {val!r}")
            if positive_only and lo <= 0.0:
                raise ValueError(f"{fname} bounds must be > 0, got {val!r}")
            object.__setattr__(self, fname, (lo, hi))


@dataclass(frozen=True)
class TapeMetadata:
    """Episode-level metadata attached to both Pass-1 tapes and Pass-2 datasets."""

    schema_version: str
    seed: int
    gripper_mode: str
    skill: str
    spawn_mode: str
    thermal_state: str
    adhesion_level: str
    active_arm: str
    active_side: str
    corridor: str
    initial_tank_xy: tuple[float, float]
    initial_tank_yaw_deg: float
    accepted: bool
    reject_reason: str
    perturbed_recovery: bool
    metrics: dict[str, Any]


@dataclass(frozen=True)
class PhysicsTape:
    """Lossless 50 Hz Pass-1 physics recording for offline rendering and replay."""

    meta: TapeMetadata
    sim_time: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    eq_active: np.ndarray
    q_cmd_L: np.ndarray
    q_cmd_R: np.ndarray
    grip_cmd: np.ndarray
    base_cmd_se2: np.ndarray
    tcp_pos_L: np.ndarray
    tcp_rot_L: np.ndarray
    tcp_pos_R: np.ndarray
    tcp_rot_R: np.ndarray
    wrench_L: np.ndarray
    wrench_R: np.ndarray
    proprio_se2_L: np.ndarray
    proprio_se2_R: np.ndarray
    tank_pose_se2: np.ndarray
    phase_id: np.ndarray
    init_state_bytes: bytes
    substeps: np.ndarray | None = None
    raw: dict[str, np.ndarray] | None = None


@dataclass(frozen=True)
class DerivedActions:
    """Policy-rate actions derived from a 50 Hz PhysicsTape with PD preload intact."""

    control_hz: int
    step_indices: np.ndarray
    action_tool_cmd_6d_L: np.ndarray
    action_tool_cmd_6d_R: np.ndarray
    action_joint_target_L: np.ndarray
    action_joint_target_R: np.ndarray
    action_gripper: np.ndarray
    action_base_se2_delta: np.ndarray
    obs_q_L: np.ndarray
    obs_q_R: np.ndarray
    obs_grip: np.ndarray
    obs_base_se2: np.ndarray
    normalized_grip: np.ndarray | None = None


@dataclass(frozen=True)
class ReplayAuditReport:
    """Result of booting a fresh task from disk and replaying derived actions."""

    tape_path: str
    seed: int
    skill: str
    control_hz: int
    num_steps: int
    joint_tcp_rmse_mm: float
    joint_peak_force_err_n: float
    tool_tcp_rmse_mm: float
    tool_peak_force_err_n: float
    broken_recorded: int
    broken_replayed: int
    broken_match: bool
    safety_ok: bool
    passed: bool
    details: dict[str, Any]


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).ravel())
    if q[0] < 0.0:
        q = -q
    sin_h = float(np.linalg.norm(q[1:]))
    if sin_h < 1e-10:
        return np.zeros(3, dtype=np.float64)
    ang = 2.0 * float(np.arctan2(sin_h, float(q[0])))
    return (ang / sin_h) * q[1:]


def _rotvec_to_rotmat(rv: np.ndarray) -> np.ndarray:
    v = np.asarray(rv, dtype=np.float64).reshape(3)
    ang = float(np.linalg.norm(v))
    if ang < 1e-10:
        return np.eye(3, dtype=np.float64)
    axis = v / ang
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_axisAngle2Quat(q, axis, ang)
    R = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def _atomic_h5_write(path: Path, writer_fn: Callable[[h5py.File], None]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        with h5py.File(tmp_path, "w") as h5f:
            writer_fn(h5f)
            h5f.flush()
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _write_metadata_attrs(attrs: h5py.AttributeManager, meta: TapeMetadata) -> None:
    attrs["schema_version"] = str(meta.schema_version)
    attrs["seed"] = int(meta.seed)
    attrs["gripper_mode"] = str(meta.gripper_mode)
    attrs["skill"] = str(meta.skill)
    attrs["spawn_mode"] = str(meta.spawn_mode)
    attrs["thermal_state"] = str(meta.thermal_state)
    attrs["adhesion_level"] = str(meta.adhesion_level)
    attrs["active_arm"] = str(meta.active_arm)
    attrs["active_side"] = str(meta.active_side)
    attrs["corridor"] = str(meta.corridor)
    attrs["initial_tank_xy"] = np.asarray(meta.initial_tank_xy, dtype=np.float64)
    attrs["initial_tank_yaw_deg"] = float(meta.initial_tank_yaw_deg)
    attrs["accepted"] = bool(meta.accepted)
    attrs["reject_reason"] = str(meta.reject_reason)
    attrs["perturbed_recovery"] = bool(meta.perturbed_recovery)
    attrs["metrics_json"] = json.dumps(meta.metrics, sort_keys=True)


def _read_metadata_attrs(attrs: h5py.AttributeManager) -> TapeMetadata:
    xy = np.asarray(attrs["initial_tank_xy"], dtype=np.float64).reshape(2)
    return TapeMetadata(
        schema_version=str(attrs["schema_version"]),
        seed=int(attrs["seed"]),
        gripper_mode=str(attrs["gripper_mode"]),
        skill=str(attrs["skill"]),
        spawn_mode=str(attrs["spawn_mode"]),
        thermal_state=str(attrs["thermal_state"]),
        adhesion_level=str(attrs["adhesion_level"]),
        active_arm=str(attrs["active_arm"]),
        active_side=str(attrs["active_side"]),
        corridor=str(attrs["corridor"]),
        initial_tank_xy=(float(xy[0]), float(xy[1])),
        initial_tank_yaw_deg=float(attrs["initial_tank_yaw_deg"]),
        accepted=bool(attrs["accepted"]),
        reject_reason=str(attrs["reject_reason"]),
        perturbed_recovery=bool(attrs["perturbed_recovery"]),
        metrics=json.loads(str(attrs.get("metrics_json", "{}"))),
    )


def _resolve_model_indices(task_or_model: Any) -> dict[str, Any]:
    if hasattr(task_or_model, "model") and hasattr(task_or_model, "arm_qadr"):
        task = task_or_model
        return {
            "model": task.model,
            "arm_qadr": {s: np.asarray(task.arm_qadr[s], dtype=np.int32) for s in ("L", "R")},
            "finger_qadr": {s: np.asarray(task.finger_qadr[s], dtype=np.int32) for s in ("L", "R")},
            "base_qadr": np.asarray(task.base_qadr, dtype=np.int32),
            "base_yaw_qadr": int(task.base_yaw_qadr) if task.has_base_yaw else -1,
            "tcp_site": {s: int(task.tcp_site[s]) for s in ("L", "R")},
        }
    if not isinstance(task_or_model, mujoco.MjModel):
        raise TypeError(
            f"Expected TankDeflashTask or mujoco.MjModel, got {type(task_or_model).__name__}"
        )
    model = task_or_model
    arm_qadr: dict[str, np.ndarray] = {}
    finger_qadr: dict[str, np.ndarray] = {}
    tcp_site: dict[str, int] = {}
    for side in ("L", "R"):
        q_arm = []
        for suffix in _ARM_JOINT_SUFFIXES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{suffix}")
            if jid < 0:
                raise ValueError(f"Missing arm joint '{side}_{suffix}' in MjModel")
            q_arm.append(int(model.jnt_qposadr[jid]))
        arm_qadr[side] = np.asarray(q_arm, dtype=np.int32)

        q_fin = []
        for idx in (1, 2):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_finger{idx}_joint")
            if jid >= 0:
                q_fin.append(int(model.jnt_qposadr[jid]))
        if not q_fin:
            raise ValueError(f"Missing finger joints for arm '{side}' in MjModel")
        finger_qadr[side] = np.asarray(q_fin, dtype=np.int32)

        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tcp")
        if sid < 0:
            raise ValueError(f"Missing TCP site '{side}_tcp' in MjModel")
        tcp_site[side] = int(sid)

    bx_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_x_joint")
    by_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_y_joint")
    bw_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_yaw_joint")
    if bx_jid < 0 or by_jid < 0:
        raise ValueError("Missing base_x_joint / base_y_joint in MjModel")
    return {
        "model": model,
        "arm_qadr": arm_qadr,
        "finger_qadr": finger_qadr,
        "base_qadr": np.asarray([int(model.jnt_qposadr[bx_jid]), int(model.jnt_qposadr[by_jid])], dtype=np.int32),
        "base_yaw_qadr": int(model.jnt_qposadr[bw_jid]) if bw_jid >= 0 else -1,
        "tcp_site": tcp_site,
    }


def is_valid_h5_episode(path: Path, required_groups: tuple[str, ...]) -> bool:
    """Return True only if ``path`` opens cleanly, is marked complete, and has all required groups."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False
    try:
        with h5py.File(p, "r") as h5f:
            if not bool(h5f.attrs.get("complete", False)):
                return False
            for grp in required_groups:
                if grp not in h5f:
                    return False
        return True
    except (OSError, KeyError, ValueError):
        return False


def write_physics_tape_h5(path: Path, tape: PhysicsTape) -> None:
    """Atomically write a lossless 50 Hz Pass-1 ``PhysicsTape`` to HDF5."""
    t_len = int(len(tape.sim_time))

    def _writer(h5f: h5py.File) -> None:
        g_st = h5f.create_group("state")
        g_st.create_dataset("sim_time", data=np.asarray(tape.sim_time, dtype=np.float64))
        g_st.create_dataset("qpos", data=np.asarray(tape.qpos, dtype=np.float64), compression="lzf")
        g_st.create_dataset("qvel", data=np.asarray(tape.qvel, dtype=np.float64), compression="lzf")
        g_st.create_dataset("ctrl", data=np.asarray(tape.ctrl, dtype=np.float64), compression="lzf")
        g_st.create_dataset("eq_active", data=np.asarray(tape.eq_active, dtype=np.uint8))
        g_st.create_dataset("tcp_pos_L", data=np.asarray(tape.tcp_pos_L, dtype=np.float64))
        g_st.create_dataset("tcp_rot_L", data=np.asarray(tape.tcp_rot_L, dtype=np.float64))
        g_st.create_dataset("tcp_pos_R", data=np.asarray(tape.tcp_pos_R, dtype=np.float64))
        g_st.create_dataset("tcp_rot_R", data=np.asarray(tape.tcp_rot_R, dtype=np.float64))
        g_st.create_dataset("wrench_L", data=np.asarray(tape.wrench_L, dtype=np.float64))
        g_st.create_dataset("wrench_R", data=np.asarray(tape.wrench_R, dtype=np.float64))
        g_st.create_dataset("proprio_se2_L", data=np.asarray(tape.proprio_se2_L, dtype=np.float32))
        g_st.create_dataset("proprio_se2_R", data=np.asarray(tape.proprio_se2_R, dtype=np.float32))
        g_st.create_dataset("tank_pose_se2", data=np.asarray(tape.tank_pose_se2, dtype=np.float64))
        g_st.create_dataset("phase_id", data=np.asarray(tape.phase_id, dtype=np.int8))

        g_cmd = h5f.create_group("cmd")
        g_cmd.create_dataset("q_cmd_L", data=np.asarray(tape.q_cmd_L, dtype=np.float64))
        g_cmd.create_dataset("q_cmd_R", data=np.asarray(tape.q_cmd_R, dtype=np.float64))
        g_cmd.create_dataset("grip_cmd", data=np.asarray(tape.grip_cmd, dtype=np.float64))
        g_cmd.create_dataset("base_cmd_se2", data=np.asarray(tape.base_cmd_se2, dtype=np.float64))

        if tape.substeps is not None:
            g_st.create_dataset("substeps", data=tape.substeps)
        if tape.raw:
            g_raw = h5f.create_group("physics")
            for key, values in tape.raw.items():
                g_raw.create_dataset(key, data=values, compression="lzf")
            g_raw.attrs["hz"] = 500
        g_init = h5f.create_group("init")
        raw_bytes = np.frombuffer(tape.init_state_bytes, dtype=np.uint8)
        g_init.create_dataset("state_pickle", data=raw_bytes, compression="lzf")

        _write_metadata_attrs(h5f.attrs, tape.meta)
        h5f.attrs["tape_hz"] = (
            TAPE_HZ if tape.substeps is None or np.all(tape.substeps[:-1] == 10) else 0
        )
        h5f.attrs["num_steps"] = t_len
        h5f.attrs["complete"] = True

    _atomic_h5_write(path, _writer)


def read_physics_tape_h5(path: Path) -> PhysicsTape:
    """Read a Pass-1 ``PhysicsTape`` HDF5 file."""
    p = Path(path)
    with h5py.File(p, "r") as h5f:
        if not bool(h5f.attrs.get("complete", False)):
            raise ValueError(f"Physics tape '{p}' is incomplete (missing complete=True)")
        meta = _read_metadata_attrs(h5f.attrs)
        g_st = h5f["state"]
        g_cmd = h5f["cmd"]
        init_bytes = bytes(np.asarray(h5f["init/state_pickle"][:], dtype=np.uint8).tobytes())
        return PhysicsTape(
            meta=meta,
            sim_time=np.asarray(g_st["sim_time"][:], dtype=np.float64),
            qpos=np.asarray(g_st["qpos"][:], dtype=np.float64),
            qvel=np.asarray(g_st["qvel"][:], dtype=np.float64),
            ctrl=np.asarray(g_st["ctrl"][:], dtype=np.float64),
            eq_active=np.asarray(g_st["eq_active"][:], dtype=np.uint8),
            q_cmd_L=np.asarray(g_cmd["q_cmd_L"][:], dtype=np.float64),
            q_cmd_R=np.asarray(g_cmd["q_cmd_R"][:], dtype=np.float64),
            grip_cmd=np.asarray(g_cmd["grip_cmd"][:], dtype=np.float64),
            base_cmd_se2=np.asarray(g_cmd["base_cmd_se2"][:], dtype=np.float64),
            tcp_pos_L=np.asarray(g_st["tcp_pos_L"][:], dtype=np.float64),
            tcp_rot_L=np.asarray(g_st["tcp_rot_L"][:], dtype=np.float64),
            tcp_pos_R=np.asarray(g_st["tcp_pos_R"][:], dtype=np.float64),
            tcp_rot_R=np.asarray(g_st["tcp_rot_R"][:], dtype=np.float64),
            wrench_L=np.asarray(g_st["wrench_L"][:], dtype=np.float64),
            wrench_R=np.asarray(g_st["wrench_R"][:], dtype=np.float64),
            proprio_se2_L=np.asarray(g_st["proprio_se2_L"][:], dtype=np.float32),
            proprio_se2_R=np.asarray(g_st["proprio_se2_R"][:], dtype=np.float32),
            tank_pose_se2=np.asarray(g_st["tank_pose_se2"][:], dtype=np.float64),
            phase_id=np.asarray(g_st["phase_id"][:], dtype=np.int8),
            init_state_bytes=init_bytes,
            substeps=g_st["substeps"][:] if "substeps" in g_st else None,
            raw={key: ds[:] for key, ds in h5f["physics"].items()}
            if "physics" in h5f
            else None,
        )


def derive_actions_from_tape(
    tape: PhysicsTape,
    task_or_model: Any,
    *,
    control_hz: int = 25,
) -> DerivedActions:
    """Subsample a 50 Hz tape to ``control_hz`` and derive preload-preserving 6D tool targets."""
    if isinstance(control_hz, bool) or control_hz not in ALLOWED_CONTROL_HZ:
        raise ValueError(f"control_hz must be one of {ALLOWED_CONTROL_HZ}, got {control_hz!r}")
    t_len = int(len(tape.sim_time))
    if t_len == 0:
        raise ValueError("Cannot derive actions from an empty PhysicsTape")

    idx_info = _resolve_model_indices(task_or_model)
    model: mujoco.MjModel = idx_info["model"]
    arm_qadr: dict[str, np.ndarray] = idx_info["arm_qadr"]
    finger_qadr: dict[str, np.ndarray] = idx_info["finger_qadr"]
    base_qadr: np.ndarray = idx_info["base_qadr"]
    base_yaw_qadr: int = idx_info["base_yaw_qadr"]
    tcp_site: dict[str, int] = idx_info["tcp_site"]

    is_uniform_50hz = t_len < 2 or bool(
        np.allclose(np.diff(tape.sim_time), 1.0 / TAPE_HZ, atol=1e-4)
    )
    if is_uniform_50hz:
        stride = TAPE_HZ // control_hz
        step_indices = np.arange(0, t_len, stride, dtype=np.int32)
    else:
        dt_ctrl = 1.0 / float(control_hz)
        t0 = float(tape.sim_time[0])
        t_end = float(tape.sim_time[-1])
        n_grid = max(1, int(math.floor((t_end - t0) / dt_ctrl + 1e-9)) + 1)
        t_grid = t0 + np.arange(n_grid, dtype=np.float64) * dt_ctrl
        raw_idx = np.clip(
            np.searchsorted(tape.sim_time, t_grid - 1e-9, side="left"), 0, t_len - 1
        )
        step_indices = np.unique(raw_idx.astype(np.int32))
    k_len = int(len(step_indices))

    act_tool_L = np.zeros((k_len, 6), dtype=np.float32)
    act_tool_R = np.zeros((k_len, 6), dtype=np.float32)
    act_joint_L = np.zeros((k_len, 7), dtype=np.float32)
    act_joint_R = np.zeros((k_len, 7), dtype=np.float32)
    act_grip = np.zeros((k_len, 2), dtype=np.float32)
    act_base_delta = np.zeros((k_len, 3), dtype=np.float32)

    obs_q_L = np.zeros((k_len, 7), dtype=np.float32)
    obs_q_R = np.zeros((k_len, 7), dtype=np.float32)
    obs_grip = np.zeros((k_len, 2), dtype=np.float32)
    obs_base_se2 = np.zeros((k_len, 3), dtype=np.float32)

    elapsed = np.r_[0, np.cumsum(tape.substeps)] if tape.substeps is not None else None
    previous = tape.qpos[0, np.r_[arm_qadr["L"], arm_qadr["R"]]]
    for_mit = tape.meta.metrics.get("controller_mode") == "mit_phase4"
    native = (tape.raw or {}).get("policy_action")
    if native is not None:
        if not for_mit or control_hz != 25 or elapsed is None:
            raise ValueError(
                "Native station actions require MIT at 25 Hz with raw substeps"
            )
        if native.shape != (elapsed[-1], 16) or not np.isfinite(native).all():
            raise ValueError(
                f"Expected a finite command per substep, found {native.shape}"
            )
        if not np.array_equal(elapsed[step_indices], np.arange(0, len(native), 20)):
            raise ValueError("Action boundaries must follow the 500 Hz physics clock")
        if not np.array_equal(native, native[::20].repeat(20, axis=0)[: len(native)]):
            raise ValueError("Station command changed within a 25 Hz interval")
    scratch = mujoco.MjData(model)
    for k, i in enumerate(step_indices):
        i_int = int(i)
        i_next = int(step_indices[k + 1]) if (k + 1) < k_len else t_len

        qpos_i = tape.qpos[i_int]
        obs_q_L[k] = qpos_i[arm_qadr["L"]].astype(np.float32)
        obs_q_R[k] = qpos_i[arm_qadr["R"]].astype(np.float32)
        obs_grip[k, 0] = float(np.mean(qpos_i[finger_qadr["L"]]))
        obs_grip[k, 1] = float(np.mean(qpos_i[finger_qadr["R"]]))

        bx_i = float(qpos_i[base_qadr[0]])
        by_i = float(qpos_i[base_qadr[1]])
        bw_i = float(qpos_i[base_yaw_qadr]) if base_yaw_qadr >= 0 else 0.0
        obs_base_se2[k] = np.array([bx_i, by_i, bw_i], dtype=np.float32)

        if elapsed is not None and tape.raw:
            raw = slice(elapsed[i_int], elapsed[i_next])
            command = (
                native[raw.start].copy()
                if native is not None
                else np.mean(tape.raw["target"][raw], axis=0)
            )
            q_cmd_l, q_cmd_r, grip = command[:7], command[7:14], command[14:]
            if for_mit:
                from feibian.tank_deflash.real2sim.vla_contract import (
                    sanitize_and_clip_action,
                )

                mit = getattr(task_or_model, "mit", None)
                if mit is None:
                    raise ValueError(
                        "MIT action conversion requires the calibrated station controller"
                    )
                # The deployed 16D command has zero desired velocity. Preserve the
                # PD preload before applying the same position and slew limits.
                if native is None:
                    velocity = np.mean(tape.raw["dq_target"][raw], axis=0)
                    command[:14] += mit.kd * mit.params.vel_ff_scale * velocity / mit.kp
                command = sanitize_and_clip_action(command, previous)
                if native is not None and not np.array_equal(
                    command, native[raw.start]
                ):
                    raise ValueError(f"Invalid native MIT command at policy step {k}")
                previous = command[:14].astype(float)
                q_cmd_l, q_cmd_r, grip = command[:7], command[7:14], command[14:]
            slide = model.joint("L_finger1_joint").range
            act_grip[k] = slide[1] + grip * (slide[0] - slide[1])
        else:
            q_cmd_l = np.mean(tape.q_cmd_L[i_int:i_next], axis=0)
            q_cmd_r = np.mean(tape.q_cmd_R[i_int:i_next], axis=0)
            act_grip[k] = np.mean(tape.grip_cmd[i_int:i_next], axis=0)
        act_joint_L[k] = q_cmd_l
        act_joint_R[k] = q_cmd_r
        b_tgt = np.average(
            tape.base_cmd_se2[i_int:i_next],
            axis=0,
            weights=tape.substeps[i_int:i_next] if elapsed is not None else None,
        )
        act_base_delta[k, 0] = float(b_tgt[0] - bx_i)
        act_base_delta[k, 1] = float(b_tgt[1] - by_i)
        act_base_delta[k, 2] = wrap_angle_rad(float(b_tgt[2] - bw_i))

        scratch.qpos[:] = qpos_i
        scratch.qpos[arm_qadr["L"]] = q_cmd_l
        scratch.qpos[arm_qadr["R"]] = q_cmd_r
        mujoco.mj_kinematics(model, scratch)

        p_cmd_l = scratch.site_xpos[tcp_site["L"]]
        R_cmd_l = scratch.site_xmat[tcp_site["L"]].reshape(3, 3)
        p_t_l = tape.tcp_pos_L[i_int]
        R_t_l = tape.tcp_rot_L[i_int]
        act_tool_L[k, :3] = (R_t_l.T @ (p_cmd_l - p_t_l)).astype(np.float32)
        act_tool_L[k, 3:] = _rotmat_to_rotvec(R_t_l.T @ R_cmd_l).astype(np.float32)

        p_cmd_r = scratch.site_xpos[tcp_site["R"]]
        R_cmd_r = scratch.site_xmat[tcp_site["R"]].reshape(3, 3)
        p_t_r = tape.tcp_pos_R[i_int]
        R_t_r = tape.tcp_rot_R[i_int]
        act_tool_R[k, :3] = (R_t_r.T @ (p_cmd_r - p_t_r)).astype(np.float32)
        act_tool_R[k, 3:] = _rotmat_to_rotvec(R_t_r.T @ R_cmd_r).astype(np.float32)

    return DerivedActions(
        control_hz=int(control_hz),
        step_indices=step_indices,
        action_tool_cmd_6d_L=act_tool_L,
        action_tool_cmd_6d_R=act_tool_R,
        action_joint_target_L=act_joint_L,
        action_joint_target_R=act_joint_R,
        action_gripper=act_grip,
        action_base_se2_delta=act_base_delta,
        obs_q_L=obs_q_L,
        obs_q_R=obs_q_R,
        obs_grip=obs_grip,
        obs_base_se2=obs_base_se2,
        normalized_grip=None if native is None else native[::20,14:].astype(np.float32),
    )


def write_rendered_episode_h5(
    path: Path,
    tape: PhysicsTape,
    actions: DerivedActions,
    rgb_by_cam: dict[str, np.ndarray],
    *,
    dr_index: int,
    visual_dr_meta: dict[str, Any],
) -> None:
    """Atomically write a Pass-2 policy-ready episode HDF5 with strict obs/privileged separation."""
    idx = actions.step_indices
    k_len = int(len(idx))
    if not rgb_by_cam:
        raise ValueError("rgb_by_cam must contain at least one camera")
    for cam_name, frames in rgb_by_cam.items():
        if frames.ndim != 4 or frames.shape[0] != k_len or frames.shape[3] != 3:
            raise ValueError(
                f"Camera '{cam_name}' frames must have shape ({k_len}, H, W, 3), got {frames.shape}"
            )
        if frames.dtype != np.uint8:
            raise ValueError(f"Camera '{cam_name}' frames must be uint8, got {frames.dtype}")

    def _writer(h5f: h5py.File) -> None:
        g_obs = h5f.create_group("obs")
        g_rgb = g_obs.create_group("rgb")
        for cam_name, frames in rgb_by_cam.items():
            h_px, w_px = int(frames.shape[1]), int(frames.shape[2])
            g_rgb.create_dataset(
                cam_name,
                data=frames,
                dtype=np.uint8,
                chunks=(1, h_px, w_px, 3),
                compression="lzf",
            )
        g_obs.create_dataset("proprio_se2_L", data=tape.proprio_se2_L[idx].astype(np.float32))
        g_obs.create_dataset("proprio_se2_R", data=tape.proprio_se2_R[idx].astype(np.float32))
        g_obs.create_dataset("q_L", data=actions.obs_q_L.astype(np.float32))
        g_obs.create_dataset("q_R", data=actions.obs_q_R.astype(np.float32))
        g_obs.create_dataset("grip", data=actions.obs_grip.astype(np.float32))
        g_obs.create_dataset("wrench_L", data=tape.wrench_L[idx].astype(np.float32))
        g_obs.create_dataset("wrench_R", data=tape.wrench_R[idx].astype(np.float32))
        g_obs.create_dataset("base_se2", data=actions.obs_base_se2.astype(np.float32))

        g_act = h5f.create_group("action")
        g_act.create_dataset("tool_cmd_6d_L", data=actions.action_tool_cmd_6d_L.astype(np.float32))
        g_act.create_dataset("tool_cmd_6d_R", data=actions.action_tool_cmd_6d_R.astype(np.float32))
        g_act.create_dataset("joint_target_L", data=actions.action_joint_target_L.astype(np.float32))
        g_act.create_dataset("joint_target_R", data=actions.action_joint_target_R.astype(np.float32))
        g_act.create_dataset("gripper", data=actions.action_gripper.astype(np.float32))
        g_act.create_dataset("base_se2_delta", data=actions.action_base_se2_delta.astype(np.float32))

        g_meta = h5f.create_group("meta")
        g_meta.create_dataset("phase_id", data=tape.phase_id[idx].astype(np.int8))
        g_meta.create_dataset("sim_time", data=tape.sim_time[idx].astype(np.float64))

        g_priv = h5f.create_group("privileged")
        g_priv.create_dataset("tank_pose_se2", data=tape.tank_pose_se2[idx].astype(np.float64))

        _write_metadata_attrs(h5f.attrs, tape.meta)
        h5f.attrs["control_hz"] = int(actions.control_hz)
        h5f.attrs["dr_index"] = int(dr_index)
        h5f.attrs["visual_dr_json"] = json.dumps(visual_dr_meta, sort_keys=True)
        h5f.attrs["cameras_json"] = json.dumps(sorted(rgb_by_cam.keys()))
        h5f.attrs["num_steps"] = k_len
        h5f.attrs["complete"] = True

    _atomic_h5_write(path, _writer)


def merge_episodes_to_dataset_h5(episode_paths: list[Path], out_path: Path) -> dict[str, Any]:
    """Atomically consolidate rendered per-episode HDF5 files into ``data/demo_0..N-1``."""
    paths = [Path(p) for p in episode_paths]
    if not paths:
        raise ValueError("episode_paths must be non-empty")
    for p in paths:
        if not is_valid_h5_episode(p, EPISODE_REQUIRED_GROUPS):
            raise ValueError(f"Invalid or incomplete rendered episode HDF5: '{p}'")

    summary: dict[str, Any] = {}

    def _writer(dst: h5py.File) -> None:
        g_data = dst.create_group("data")
        total_frames = 0
        control_hz: int | None = None
        cameras: list[str] | None = None
        gripper_mode: str | None = None

        for idx, ep_path in enumerate(paths):
            with h5py.File(ep_path, "r") as src:
                ep_hz = int(src.attrs["control_hz"])
                ep_cams = sorted(src["obs/rgb"].keys())
                ep_gm = str(src.attrs["gripper_mode"])
                if control_hz is None:
                    control_hz = ep_hz
                    cameras = ep_cams
                    gripper_mode = ep_gm
                else:
                    if ep_hz != control_hz:
                        raise ValueError(
                            f"Mismatched control_hz in '{ep_path}': {ep_hz} != {control_hz}"
                        )
                    if ep_cams != cameras:
                        raise ValueError(
                            f"Mismatched cameras in '{ep_path}': {ep_cams} != {cameras}"
                        )
                    if ep_gm != gripper_mode:
                        raise ValueError(
                            f"Mismatched gripper_mode in '{ep_path}': {ep_gm} != {gripper_mode}"
                        )

                demo_grp = g_data.create_group(f"demo_{idx}")
                for grp_name in EPISODE_REQUIRED_GROUPS:
                    src.copy(grp_name, demo_grp)
                for k, v in src.attrs.items():
                    demo_grp.attrs[k] = v
                demo_grp.attrs["source_file"] = ep_path.name
                total_frames += int(src["meta/sim_time"].shape[0])

        dst.attrs["schema_version"] = SCHEMA_VERSION
        dst.attrs["num_demos"] = len(paths)
        dst.attrs["total_frames"] = int(total_frames)
        dst.attrs["control_hz"] = int(control_hz or 0)
        dst.attrs["cameras"] = json.dumps(cameras or [])
        dst.attrs["gripper_mode"] = str(gripper_mode or "")
        dst.attrs["complete"] = True

        summary.update(
            {
                "out_path": str(out_path),
                "num_demos": len(paths),
                "total_frames": int(total_frames),
                "control_hz": int(control_hz or 0),
                "cameras": cameras or [],
                "gripper_mode": str(gripper_mode or ""),
            }
        )

    _atomic_h5_write(out_path, _writer)
    return summary


def verify_tape_replay(
    tape_path: Path,
    *,
    control_hz: int = 25,
    check_tool_cmd: bool = True,
    real2sim_calib: Path | None = None,
) -> ReplayAuditReport:
    """Boot a fresh task, restore ``init_state_bytes``, replay derived actions, and audit accuracy."""
    from feibian.tank_deflash.safe_motion import SafeMotionController
    from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, TaskConfig

    tape = read_physics_tape_h5(tape_path)
    t_len = int(len(tape.sim_time))
    if t_len == 0:
        raise ValueError(f"Tape '{tape_path}' has zero recorded steps")
    init_state = pickle.loads(tape.init_state_bytes)
    dual = tape.meta.skill in {
        skill.value for skill in STATION_SKILLS
    } or tape.meta.active_arm not in ("L", "R")
    checked_arms = "LR" if dual else tape.meta.active_arm
    recorded_peak_force = float(
        max(
            float(np.max(np.linalg.norm(tape.wrench_L[:, :3], axis=1))),
            float(np.max(np.linalg.norm(tape.wrench_R[:, :3], axis=1))),
        )
    )
    recorded_broken = int(tape.meta.metrics.get("broken", 0))

    cfg_task = TaskConfig(
        gripper_mode=tape.meta.gripper_mode,
        controller_mode=tape.meta.metrics.get("controller_mode", "xml_default"),
        calibration_path=str(real2sim_calib) if real2sim_calib else None,
        adhesion_level=tape.meta.adhesion_level,
        thermal_state=tape.meta.thermal_state,
    )
    with TankDeflashTask(cfg_task) as task:
        if real2sim_calib is not None and not task.mit:
            from feibian.tank_deflash.real2sim.sim_collector_bridge import (
                apply_calibrated_physics_to_model,
                load_real2sim_profile,
            )

            apply_calibrated_physics_to_model(
                task.model, load_real2sim_profile(Path(real2sim_calib))["calib"]
            )
        actions = derive_actions_from_tape(tape, task, control_hz=control_hz)
        step_idx = actions.step_indices
        k_len = int(len(step_idx))
        is_uniform_50hz = t_len < 2 or bool(
            np.allclose(np.diff(tape.sim_time), 1.0 / TAPE_HZ, atol=1e-4)
        )
        opt_dt = float(task.model.opt.timestep)
        has_torso_ctrl = (
            tape.ctrl.ndim == 2
            and tape.ctrl.shape[0] == t_len
            and hasattr(task, "lifter_act")
            and hasattr(task, "waist_act")
            and int(np.min(task.lifter_act)) >= 0
            and int(np.max(task.lifter_act)) < tape.ctrl.shape[1]
            and 0 <= int(task.waist_act) < tape.ctrl.shape[1]
        )

        def _step_substeps(i_cur: int, i_next: int) -> int:
            if tape.substeps is not None:
                return int(np.sum(tape.substeps[i_cur:i_next]))
            if (not is_uniform_50hz) and i_next < t_len:
                return max(
                    1,
                    int(
                        round(
                            float(tape.sim_time[i_next] - tape.sim_time[i_cur]) / opt_dt
                        )
                    ),
                )
            return max(1, i_next - i_cur) * SUBSTEPS_PER_TAPE_STEP

        task.load_state(init_state)
        joint_tcp_errs = {arm: [] for arm in checked_arms}
        if task.mit:
            from feibian.tank_deflash.real2sim.vla_contract import SafetyEnvelope

            limits = SafetyEnvelope()
            check_tool_cmd = False
            recorded_peak_force = float(
                tape.meta.metrics.get("peak_single_arm_force_n", recorded_peak_force)
            )
        events = [
            e
            for e in tape.meta.metrics.get("events", [])
            if e["stage"] in ("press", "release_press")
        ]
        event_idx = 0
        peel_audit = None
        correction = None
        alignment_report = None
        response_errors = {}
        paired = tape.meta.spawn_mode == "correction"
        replay_start = float(task.data.time)
        transport = None
        if task.mit and tape.meta.skill in (
            SkillId.PEEL_LONG_FIXED.value,
            SkillId.PEEL_SHORT_FIXED.value,
        ):
            from feibian.tank_deflash.fixed_base_deflash_controller import (
                CorrectionAudit,
                PeelSubstepAudit,
            )

            peel_audit = PeelSubstepAudit(
                tape.meta.active_side,
                tape.meta.metrics.get("events", []),
                timed=bool(tape.meta.metrics.get("timed_peel")),
            )
            task.post_step_observer = peel_audit.observe
        if paired:
            if (
                not peel_audit
                or not peel_audit.timed
                or "policy_action" not in (tape.raw or {})
            ):
                raise ValueError(
                    "Correction replay requires native 25 Hz timed MIT actions"
                )
            markers = [
                e
                for e in tape.meta.metrics["events"]
                if e["stage"] == "alignment_complete"
            ]
            if len(markers) != 1:
                raise ValueError("Expected one correction-to-peel transition")
            split = (markers[0]["time_s"] - replay_start) * control_hz
            if not (0 < round(split) < k_len and abs(split - round(split)) < 1e-6):
                raise ValueError(
                    f"Expected a transition at a policy tick, found {split}"
                )
            recorded_peak_force = max(
                float(np.max(np.linalg.norm(wrench[:, :3], axis=1)))
                for wrench in (tape.wrench_L, tape.wrench_R)
            )
            if tuple(tape.meta.metrics["base"]) != task.locked_base:
                raise ValueError("Paired replay must retain the recorded base lock")
            peel_audit.timed = False
            correction = CorrectionAudit(task, peel_audit)
            responses = {}
            for key in ("q", "dq", "tau", "ft"):
                measured = tape.raw["response_" + key]
                shape = (
                    (len(tape.raw["policy_action"]), 2, 6)
                    if key == "ft"
                    else (len(tape.raw["policy_action"]), 14)
                )
                if measured.shape != shape or not np.isfinite(measured).all():
                    raise ValueError(
                        f"Invalid station response {key}, expected {shape}"
                    )
                responses[key] = np.empty_like(measured)
            sample = 0

            def observe_pair(t, loads):
                nonlocal sample
                if peel_audit.timed:
                    peel_audit.observe(t, loads)
                else:
                    correction.observe(t, loads)
                responses["q"][sample] = t.data.qpos[t.mit.b.arm_qadr]
                responses["dq"][sample] = t.data.qvel[t.mit.b.arm_vadr]
                responses["tau"][sample] = t.data.actuator_force[t.mit.b.arm_act_id]
                responses["ft"][sample] = t.wrist_sensors()
                sample += 1

            task.post_step_observer = observe_pair
        west_audit = None
        if tape.meta.skill == SkillId.PEEL_SHORT_FIXED.value:
            from feibian.tank_deflash.fixed_base_deflash_controller import (
                ShortPeelAudit,
            )

            west_audit = ShortPeelAudit()
        violation = None
        joint_peak_f = 0.0
        # A 25 Hz hold may contain several distinct wrist averaging windows.
        # Merging two 5-substep pulls changes the measured peak at identical q.
        windows = None
        if "policy_action" in (tape.raw or {}) and "step_lengths" in tape.raw:
            lengths = tape.raw["step_lengths"]
            if (
                lengths.ndim != 1
                or not np.issubdtype(lengths.dtype, np.integer)
                or np.any(lengths <= 0)
                or lengths.sum() != len(tape.raw["policy_action"])
            ):
                raise ValueError(
                    "Expected native step lengths covering all station actions"
                )
            windows = iter(lengths)
        remaining_window = 0
        for k in range(k_len):
            if paired and k == round(split):
                from feibian.tank_deflash.stage_bench import UnsafeStage

                try:
                    alignment_report = correction.finish(task)
                except UnsafeStage as exc:
                    violation = violation or str(exc)
                peel_audit.timed = True
                replay_start = float(task.data.time)
            if task.mit:
                if (
                    np.max(
                        np.abs(
                            task.data.actuator_force[task.mit.b.arm_act_id].reshape(
                                2, 7
                            )[:, 4:]
                        )
                    )
                    > limits.max_wrist_torque_nm
                ):
                    violation = violation or "wrist_torque"
                if (
                    np.max(np.linalg.norm(task.wrist_sensors()[:, :3], axis=1))
                    > limits.max_contact_force_n
                ):
                    violation = violation or "wrist_force"
            i_cur = int(step_idx[k])
            i_next = int(step_idx[k + 1]) if (k + 1) < k_len else t_len

            bx_c, by_c = float(task.base_xy()[0]), float(task.base_xy()[1])
            bw_c = float(task.base_yaw())
            db = actions.action_base_se2_delta[k]
            task.set_base_se2(
                *(
                    task.locked_base
                    or (bx_c + float(db[0]), by_c + float(db[1]), bw_c + float(db[2]))
                )
            )
            if has_torso_ctrl and not task.locked_base:
                task.set_torso(
                    tape.ctrl[i_cur, task.lifter_act], float(tape.ctrl[i_cur, task.waist_act])
                )

            q_l = actions.action_joint_target_L[k].astype(np.float64)
            q_r = actions.action_joint_target_R[k].astype(np.float64)
            g_l = float(actions.action_gripper[k, 0])
            g_r = float(actions.action_gripper[k, 1])
            rem = _step_substeps(i_cur, i_next)
            while rem > 0:
                chunk = min(SUBSTEPS_PER_TAPE_STEP, rem)
                if windows is not None:
                    if remaining_window == 0:
                        remaining_window = int(next(windows))
                    chunk = min(chunk, remaining_window)
                while event_idx < len(events):
                    event = events[event_idx]
                    until = round((event["time_s"] - task.data.time) / opt_dt)
                    if until > 0:
                        chunk = min(chunk, until)
                        break
                    if event["stage"] == "press":
                        task.set_active_front_press(event["arm"], event["side"])
                    else:
                        task.set_active_front_press(None, None)
                    event_idx += 1
                grip = (np.asarray([g_l, g_r]) - task.finger_closed) / (
                    task.finger_open - task.finger_closed
                )
                if actions.normalized_grip is not None:
                    grip = actions.normalized_grip[k]
                task.apply_policy_action(np.r_[q_l, q_r, grip], chunk)
                if windows is not None:
                    remaining_window -= chunk
                if west_audit:
                    west_audit.observe(task)
                    violation = violation or west_audit.failure or None
                rem -= chunk
                f_step = max(
                    float(np.linalg.norm(task._filtered_wrench["L"][:3])),
                    float(np.linalg.norm(task._filtered_wrench["R"][:3])),
                )
                # Paired references are sampled before each 50 Hz tape frame.
                if f_step > joint_peak_f and (
                    not paired
                    or (
                        sample % SUBSTEPS_PER_TAPE_STEP == 0
                        and sample < len(tape.raw["policy_action"])
                    )
                ):
                    joint_peak_f = f_step

            if i_next < t_len:
                for arm in checked_arms:
                    ref_tcp = getattr(tape, "tcp_pos_" + arm)[i_next]
                    cur_tcp = task.data.site_xpos[task.tcp_site[arm]]
                    joint_tcp_errs[arm].append(
                        float(np.linalg.norm(cur_tcp - ref_tcp)) * 1000.0
                    )

        per_arm_rmse = {
            arm: float(np.sqrt(np.mean(np.square(values)))) if values else 0.0
            for arm, values in joint_tcp_errs.items()
        }
        joint_tcp_rmse_mm = max(per_arm_rmse.values())
        if task.mit and not paired:
            joint_peak_f = float(task.metrics.peak_single_arm_force_n)
        if paired:
            if sample != len(tape.raw["policy_action"]):
                raise ValueError(f"Partial station replay after {sample} substeps")
            response_errors = {
                key: float(np.max(np.abs(values - tape.raw["response_" + key])))
                for key, values in responses.items()
            }
            if not all(value <= 1e-8 for value in response_errors.values()):
                violation = violation or "station_response_mismatch"
        joint_peak_force_err_n = abs(joint_peak_f - recorded_peak_force)
        broken_replayed = int(task.metrics.broken)
        broken_match = bool(broken_replayed == recorded_broken)
        joint_safety_ok = (
            not violation
            and (not paired or alignment_report is not None)
            and not task.metrics.first_failures_s
            and not task.safety_failures()
        )
        if tape.meta.skill in (
            SkillId.PEEL_LONG_FIXED.value,
            SkillId.PEEL_SHORT_FIXED.value,
        ):
            from feibian.tank_deflash.fixed_base_deflash_controller import (
                held_arm,
                peel_complete,
            )

            side = tape.meta.active_side
            if tape.meta.metrics.get("timed_peel"):
                from feibian.tank_deflash.timed_peel import terminal_check

                transport = terminal_check(task, side, task.data.time - replay_start)
                broken_match &= not transport["failures"]
            broken_match &= (
                peel_complete(task, side)
                and getattr(task.metrics, "clamped_break_ratio_" + side)
                >= task.cfg.min_clamped_break_ratio
                and held_arm(task, side) == tape.meta.active_arm
            )
        elif tape.meta.skill == SkillId.ALIGN_SOUTH_FIXED.value:
            from feibian.tank_deflash.fixed_base_deflash_controller import (
                south_alignment_box,
            )
            from feibian.tank_deflash.pose_solver import TankPoseSE2

            broken_match &= not broken_replayed and south_alignment_box().contains(
                TankPoseSE2.from_task(task)
            )
        if west_audit:
            broken_match &= west_audit.finished_left and tape.meta.active_arm == "L"
        joint_metrics = task.metrics
        tool_tcp_rmse_mm = 0.0
        tool_peak_force_err_n = 0.0
        tool_peak_f = 0.0
        if check_tool_cmd:
            task.load_state(init_state)
            safe = SafeMotionController(task)
            tool_tcp_errs: list[float] = []
            for k in range(k_len):
                i_cur = int(step_idx[k])
                i_next = int(step_idx[k + 1]) if (k + 1) < k_len else t_len

                bx_c, by_c = float(task.base_xy()[0]), float(task.base_xy()[1])
                bw_c = float(task.base_yaw())
                db = actions.action_base_se2_delta[k]
                task.set_base_se2(
                    *(
                        task.locked_base
                        or (
                            bx_c + float(db[0]),
                            by_c + float(db[1]),
                            bw_c + float(db[2]),
                        )
                    )
                )
                if has_torso_ctrl and not task.locked_base:
                    task.set_torso(
                        tape.ctrl[i_cur, task.lifter_act], float(tape.ctrl[i_cur, task.waist_act])
                    )

                q_cmds: dict[str, np.ndarray] = {}
                for side, act6 in (
                    ("L", actions.action_tool_cmd_6d_L[k]),
                    ("R", actions.action_tool_cmd_6d_R[k]),
                ):
                    q_cur = task.data.qpos[task.arm_qadr[side]].copy()
                    if float(np.linalg.norm(act6)) < 1e-5:
                        q_cmds[side] = q_cur
                        continue
                    p_live = task.data.site_xpos[task.tcp_site[side]].copy()
                    R_live = task.data.site_xmat[task.tcp_site[side]].reshape(3, 3).copy()
                    p_tgt = p_live + R_live @ act6[:3].astype(np.float64)
                    R_tgt = R_live @ _rotvec_to_rotmat(act6[3:].astype(np.float64))
                    q_sol, _ = safe.solve_ik_current_se2(
                        side, p_tgt, R_tgt, q_cur, iters=65, rot_weight=0.80, damping=0.015
                    )
                    q_cmds[side] = q_sol

                g_l = float(actions.action_gripper[k, 0])
                g_r = float(actions.action_gripper[k, 1])
                rem = _step_substeps(i_cur, i_next)
                while rem > 0:
                    chunk = min(SUBSTEPS_PER_TAPE_STEP, rem)
                    task.set_arm("L", q_cmds["L"])
                    task.set_arm("R", q_cmds["R"])
                    task.set_gripper("L", g_l, slam_guard=False)
                    task.set_gripper("R", g_r, slam_guard=False)
                    task.step(chunk)
                    rem -= chunk
                    f_step = max(
                        float(np.linalg.norm(task._filtered_wrench["L"][:3])),
                        float(np.linalg.norm(task._filtered_wrench["R"][:3])),
                    )
                    if f_step > tool_peak_f:
                        tool_peak_f = f_step

                if i_next < t_len:
                    for arm in checked_arms:
                        ref_tcp = getattr(tape, "tcp_pos_" + arm)[i_next]
                        cur_tcp = task.data.site_xpos[task.tcp_site[arm]]
                        tool_tcp_errs.append(
                            float(np.linalg.norm(cur_tcp - ref_tcp)) * 1000.0
                        )

            tool_tcp_rmse_mm = float(np.sqrt(np.mean(np.square(tool_tcp_errs)))) if tool_tcp_errs else 0.0
            tool_peak_force_err_n = abs(tool_peak_f - recorded_peak_force)

        passed = bool(
            joint_tcp_rmse_mm < 2.0
            and joint_peak_force_err_n < 1.5
            and ((not check_tool_cmd) or tool_peak_force_err_n < 5.0)
            and broken_match
            and joint_safety_ok
        )
        return ReplayAuditReport(
            tape_path=str(tape_path),
            seed=int(tape.meta.seed),
            skill=str(tape.meta.skill),
            control_hz=int(control_hz),
            num_steps=k_len,
            joint_tcp_rmse_mm=round(joint_tcp_rmse_mm, 4),
            joint_peak_force_err_n=round(joint_peak_force_err_n, 4),
            tool_tcp_rmse_mm=round(tool_tcp_rmse_mm, 4),
            tool_peak_force_err_n=round(tool_peak_force_err_n, 4),
            broken_recorded=recorded_broken,
            broken_replayed=broken_replayed,
            broken_match=broken_match,
            safety_ok=joint_safety_ok,
            passed=passed,
            details={
                "alignment": alignment_report,
                "max_response_error": response_errors,
                "camera_flash_peak_n": dict(joint_metrics.camera_flash_peak_n),
                "transport": transport,
                "substep_audit": peel_audit.summary() if peel_audit else None,
                "per_arm_tcp_rmse_mm": per_arm_rmse,
                "policy_violation": violation,
                "safety_failures_s": dict(joint_metrics.first_failures_s),
                "recorded_peak_force_n": round(recorded_peak_force, 3),
                "joint_replay_peak_force_n": round(joint_peak_f, 3),
                "tool_replay_peak_force_n": round(tool_peak_f, 3),
                "replay_max_tank_tilt_deg": round(
                    float(joint_metrics.max_tank_tilt_deg), 3
                ),
                "replay_non_hand_contacts": int(joint_metrics.non_hand_tank_contacts),
                "replay_metal_contacts": int(joint_metrics.non_pad_metal_tank_contacts),
                "replay_table_contacts": int(joint_metrics.robot_table_contacts),
            },
        )
