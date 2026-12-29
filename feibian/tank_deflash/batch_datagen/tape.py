# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compact Pass-1 physics tape I/O, policy-step derivation, quality gate, and replay verifier."""

from __future__ import annotations

import json
import logging
import math
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import mujoco
import numpy as np

from .config import (
    CAM_FLASH_EXEMPT_SKILLS,
    CHAINED_FLASH_PULL_SKILLS,
    FLASH_PULL_ALIGN_SKILLS,
    FLASH_PULL_SKILLS,
    HARD_ZONE_BRACE_EXEMPT_SKILLS,
    EpisodeSpec,
    QualityGateSpec,
    SkillKind,
    SkillPhase,
)

logger = logging.getLogger(__name__)

TAPE_SCHEMA_VERSION = "2.1-compact-tape"
DEFAULT_TAPE_HZ = 50.0
_WRIST_J4_J6_INDICES: tuple[int, ...] = (4, 5, 6, 11, 12, 13)


@dataclass
class CompactPhysicsTape:
    """Lossless, pickle-free 50 Hz Pass-1 physics tape for offline rendering and replay."""

    sim_time: np.ndarray  # [N] float64
    qpos: np.ndarray  # [N, nq] float32
    qvel: np.ndarray  # [N, nv] float32
    q_arm: np.ndarray  # [N, 14] float32
    qd_arm: np.ndarray  # [N, 14] float32
    tau_arm: np.ndarray  # [N, 14] float32
    q_cmd: np.ndarray  # [N, 14] float32
    grip_state: np.ndarray  # [N, 2] float32
    grip_cmd: np.ndarray  # [N, 2] float32
    ft_ext_L: np.ndarray  # [N, 6] float32
    ft_ext_R: np.ndarray  # [N, 6] float32
    eq_active: np.ndarray  # [N, neq] uint8
    phase_id: np.ndarray  # [N] uint8
    init_qpos: np.ndarray  # [nq] float64
    init_qvel: np.ndarray  # [nv] float64
    init_eq_active: np.ndarray  # [neq] uint8
    spec_json: str
    metrics_json: str
    vel_ff_hold_mask: np.ndarray | None = (
        None  # [N] uint8 (bit0=L, bit1=R, bit2=align_phase_active)
    )

    @property
    def num_steps(self) -> int:
        return int(len(self.sim_time))

    @property
    def spec(self) -> EpisodeSpec:
        return EpisodeSpec.from_dict(json.loads(self.spec_json))

    @property
    def metrics(self) -> dict[str, Any]:
        return json.loads(self.metrics_json)


def _extract_attr_or_key(obj: Any, names: tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val
    return default


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def build_tape_from_rollout(result: Any, env: Any | None = None) -> CompactPhysicsTape:
    """Build a ``CompactPhysicsTape`` from a ``SkillExecutor`` rollout result and environment."""
    spec = _extract_attr_or_key(result, ("spec", "episode_spec"))
    if spec is None:
        raise ValueError("Rollout result is missing required 'spec' (EpisodeSpec)")
    if isinstance(spec, dict):
        spec_dict = dict(spec)
    else:
        spec_dict = spec.to_dict()

    steps = _extract_attr_or_key(
        result, ("steps", "telemetry", "step_records", "records")
    )
    if steps is None or len(steps) == 0:
        raise ValueError("Rollout result contains zero recorded steps")

    def _stack(
        key_candidates: tuple[str, ...],
        dtype: Any,
        expected_last_dim: int | None = None,
    ) -> np.ndarray:
        first_key = None
        for k in key_candidates:
            if k in steps[0]:
                first_key = k
                break
        if first_key is None:
            raise KeyError(
                f"Rollout step dict missing expected keys {key_candidates}; found {sorted(steps[0].keys())}"
            )
        arr = np.asarray([s[first_key] for s in steps], dtype=dtype)
        if expected_last_dim is not None and (
            arr.ndim != 2 or arr.shape[1] != expected_last_dim
        ):
            raise ValueError(
                f"Step field '{first_key}' expected shape (N, {expected_last_dim}), got {arr.shape}"
            )
        return arr

    sim_time = _stack(("sim_time", "t"), np.float64).reshape(-1)
    qpos_f64 = _stack(("qpos",), np.float64)
    qvel_f64 = _stack(("qvel",), np.float64)
    q_arm = _stack(("q_arm_14", "q_arm"), np.float32, 14)
    qd_arm = _stack(("qd_arm_14", "qd_arm"), np.float32, 14)
    tau_arm = _stack(("tau_arm_14", "tau_arm"), np.float32, 14)
    q_cmd = _stack(("q_cmd_14", "q_cmd"), np.float32, 14)
    grip_state = _stack(("grip_state_2", "grip_state"), np.float32, 2)
    grip_cmd = _stack(("grip_cmd_2", "grip_cmd"), np.float32, 2)
    has_sensor_ft = ("ft_sensor_L_6" in steps[0] or "ft_real_L_6" in steps[0]) and (
        "ft_sensor_R_6" in steps[0] or "ft_real_R_6" in steps[0]
    )
    ft_ext_L = _stack(
        ("ft_sensor_L_6", "ft_real_L_6", "ft_ext_L_6", "ft_ext_L"), np.float32, 6
    )
    ft_ext_R = _stack(
        ("ft_sensor_R_6", "ft_real_R_6", "ft_ext_R_6", "ft_ext_R"), np.float32, 6
    )
    eq_active = _stack(("eq_active",), np.uint8)
    phase_id = _stack(("phase_id",), np.uint8).reshape(-1)
    vel_ff_hold_mask: np.ndarray | None = None
    if any("vel_ff_hold_mask" in s for s in steps):
        vel_ff_hold_mask = np.asarray(
            [int(s.get("vel_ff_hold_mask", 0)) for s in steps], dtype=np.uint8
        ).reshape(-1)

    init_snap = _extract_attr_or_key(result, ("init_snapshot", "init_state"))
    if isinstance(init_snap, dict) and "qpos" in init_snap and "qvel" in init_snap:
        init_qpos = np.asarray(init_snap["qpos"], dtype=np.float64).copy()
        init_qvel = np.asarray(init_snap["qvel"], dtype=np.float64).copy()
        init_eq_active = np.asarray(
            init_snap.get("eq_active", eq_active[0]), dtype=np.uint8
        ).copy()
    else:
        init_qpos = np.asarray(
            _extract_attr_or_key(result, ("init_qpos",), qpos_f64[0]), dtype=np.float64
        ).copy()
        init_qvel = np.asarray(
            _extract_attr_or_key(result, ("init_qvel",), qvel_f64[0]), dtype=np.float64
        ).copy()
        init_eq_active = np.asarray(
            _extract_attr_or_key(result, ("init_eq_active",), eq_active[0]),
            dtype=np.uint8,
        ).copy()

    metrics: dict[str, Any] = {}
    if env is not None and hasattr(env, "get_safety_metrics"):
        metrics.update(dict(env.get_safety_metrics()))
    res_metrics = _extract_attr_or_key(result, ("metrics",), {})
    if isinstance(res_metrics, dict):
        metrics.update(res_metrics)
    if env is not None and hasattr(env, "use_vel_ff"):
        metrics.setdefault("use_vel_ff", bool(env.use_vel_ff))
    if has_sensor_ft:
        metrics["ft_tape_frame"] = "real_sensor_env_on_tool"

    # Record exact pre-action state at t_0 (before q_cmd[0] executes) so derive_policy_steps()
    # has zero backward causal leak even after HDF5 round-trip without a live env instance.
    if (
        env is not None
        and "init_state_pre0" not in metrics
        and hasattr(env, "arm_qpos_idx")
    ):
        arm_q_idx = np.concatenate([env.arm_qpos_idx["L"], env.arm_qpos_idx["R"]])
        arm_d_idx = np.concatenate([env.arm_dof_idx["L"], env.arm_dof_idx["R"]])
        if len(init_qpos) > int(np.max(arm_q_idx)) and len(init_qvel) > int(
            np.max(arm_d_idx)
        ):
            init_q_arm = init_qpos[arm_q_idx].astype(np.float32)
            init_qd_arm = init_qvel[arm_d_idx].astype(np.float32)
            if hasattr(env, "_compute_static_gravity_torques"):
                init_tau_arm = env._compute_static_gravity_torques(init_qpos)[
                    arm_d_idx
                ].astype(np.float32)
            else:
                init_tau_arm = tau_arm[0].astype(np.float32)
            init_grip = grip_state[0].astype(np.float32).copy()
            task = getattr(env, "task", None)
            if task is not None and hasattr(task, "finger_qadr"):
                f_open = float(task.finger_open)
                f_closed = float(task.finger_closed)
                span = f_open - f_closed
                if abs(span) > 1e-9:
                    for idx_s, side in enumerate(("L", "R")):
                        q_m = float(np.mean(init_qpos[task.finger_qadr[side]]))
                        init_grip[idx_s] = float(
                            np.clip((q_m - f_closed) / span, 0.0, 1.0)
                        )
            init_ft_l = np.zeros(6, dtype=np.float32)
            init_ft_r = np.zeros(6, dtype=np.float32)
            if isinstance(init_snap, dict) and "last_ft_ext" in init_snap:
                last_ft = init_snap["last_ft_ext"]
                if isinstance(last_ft, dict) and "L" in last_ft and "R" in last_ft:
                    if has_sensor_ft and hasattr(env, "canonical_to_real_sensor_ft"):
                        init_ft_l = env.canonical_to_real_sensor_ft(
                            "L", last_ft["L"]
                        ).astype(np.float32)
                        init_ft_r = env.canonical_to_real_sensor_ft(
                            "R", last_ft["R"]
                        ).astype(np.float32)
                    else:
                        init_ft_l = np.asarray(last_ft["L"], dtype=np.float32).reshape(
                            6
                        )
                        init_ft_r = np.asarray(last_ft["R"], dtype=np.float32).reshape(
                            6
                        )
            metrics["init_state_pre0"] = {
                "q_arm": init_q_arm.tolist(),
                "qd_arm": init_qd_arm.tolist(),
                "tau_arm": init_tau_arm.tolist(),
                "grip_state": init_grip.tolist(),
                "ft_ext_L": init_ft_l.tolist(),
                "ft_ext_R": init_ft_r.tolist(),
            }

    # Populate tape-derived summary values cleanly separating actuator j4..j6 torque
    # from external F/T sensor moment.
    ft_l_norm = np.linalg.norm(ft_ext_L[:, :3], axis=1)
    ft_r_norm = np.linalg.norm(ft_ext_R[:, :3], axis=1)
    ext_mom_l_norm = np.linalg.norm(ft_ext_L[:, 3:], axis=1)
    ext_mom_r_norm = np.linalg.norm(ft_ext_R[:, 3:], axis=1)
    tape_j4_j6_tau = float(np.max(np.abs(tau_arm[:, _WRIST_J4_J6_INDICES])))
    tape_ext_moment = float(max(np.max(ext_mom_l_norm), np.max(ext_mom_r_norm)))
    metrics.setdefault("peak_ext_force_L", float(np.max(ft_l_norm)))
    metrics.setdefault("peak_ext_force_R", float(np.max(ft_r_norm)))
    metrics.setdefault(
        "peak_ext_force_max", float(max(np.max(ft_l_norm), np.max(ft_r_norm)))
    )
    metrics["peak_wrist_j4_j6_torque_nm"] = max(
        float(metrics.get("peak_wrist_j4_j6_torque_nm", 0.0)), tape_j4_j6_tau
    )
    metrics.setdefault("peak_wrist_torque_nm", metrics["peak_wrist_j4_j6_torque_nm"])
    metrics["peak_wrist_ext_moment_nm"] = max(
        float(metrics.get("peak_wrist_ext_moment_nm", 0.0)), tape_ext_moment
    )
    metrics.setdefault("num_steps_50hz", int(len(sim_time)))
    metrics.setdefault(
        "duration_s",
        float(sim_time[-1] - sim_time[0]) if len(sim_time) > 1 else 0.0,
    )

    return CompactPhysicsTape(
        sim_time=sim_time,
        qpos=qpos_f64.astype(np.float32),
        qvel=qvel_f64.astype(np.float32),
        q_arm=q_arm,
        qd_arm=qd_arm,
        tau_arm=tau_arm,
        q_cmd=q_cmd,
        grip_state=grip_state,
        grip_cmd=grip_cmd,
        ft_ext_L=ft_ext_L,
        ft_ext_R=ft_ext_R,
        eq_active=eq_active,
        phase_id=phase_id,
        init_qpos=init_qpos,
        init_qvel=init_qvel,
        init_eq_active=init_eq_active,
        spec_json=json.dumps(_json_safe(spec_dict), sort_keys=True),
        metrics_json=json.dumps(_json_safe(metrics), sort_keys=True),
        vel_ff_hold_mask=vel_ff_hold_mask,
    )


def write_tape_h5(
    tape: CompactPhysicsTape,
    path: Path,
    *,
    compression: str = "lzf",
) -> Path:
    """Atomically write a ``CompactPhysicsTape`` to HDF5 with compression and ZERO pickle."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(
        f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    )

    spec = tape.spec
    metrics = tape.metrics
    dt_arr = np.diff(tape.sim_time)
    tape_hz = (
        float(round(1.0 / float(np.median(dt_arr)), 3))
        if len(dt_arr) > 0 and np.median(dt_arr) > 0
        else DEFAULT_TAPE_HZ
    )

    try:
        with h5py.File(tmp_path, "w") as h5f:
            g_st = h5f.create_group("state")
            g_st.create_dataset(
                "sim_time", data=np.asarray(tape.sim_time, dtype=np.float64)
            )
            g_st.create_dataset(
                "qpos",
                data=np.asarray(tape.qpos, dtype=np.float32),
                compression=compression,
            )
            g_st.create_dataset(
                "qvel",
                data=np.asarray(tape.qvel, dtype=np.float32),
                compression=compression,
            )
            g_st.create_dataset(
                "q_arm",
                data=np.asarray(tape.q_arm, dtype=np.float32),
                compression=compression,
            )
            g_st.create_dataset(
                "qd_arm",
                data=np.asarray(tape.qd_arm, dtype=np.float32),
                compression=compression,
            )
            g_st.create_dataset(
                "tau_arm",
                data=np.asarray(tape.tau_arm, dtype=np.float32),
                compression=compression,
            )
            g_st.create_dataset(
                "grip_state", data=np.asarray(tape.grip_state, dtype=np.float32)
            )
            g_st.create_dataset(
                "ft_ext_L",
                data=np.asarray(tape.ft_ext_L, dtype=np.float32),
                compression=compression,
            )
            g_st.create_dataset(
                "ft_ext_R",
                data=np.asarray(tape.ft_ext_R, dtype=np.float32),
                compression=compression,
            )
            g_st.create_dataset(
                "eq_active",
                data=np.asarray(tape.eq_active, dtype=np.uint8),
                compression=compression,
            )
            g_st.create_dataset(
                "phase_id", data=np.asarray(tape.phase_id, dtype=np.uint8)
            )

            g_cmd = h5f.create_group("cmd")
            g_cmd.create_dataset(
                "q_cmd",
                data=np.asarray(tape.q_cmd, dtype=np.float32),
                compression=compression,
            )
            g_cmd.create_dataset(
                "grip_cmd", data=np.asarray(tape.grip_cmd, dtype=np.float32)
            )
            if tape.vel_ff_hold_mask is not None:
                g_cmd.create_dataset(
                    "vel_ff_hold_mask",
                    data=np.asarray(tape.vel_ff_hold_mask, dtype=np.uint8).reshape(-1),
                )

            g_init = h5f.create_group("init")
            g_init.create_dataset(
                "qpos", data=np.asarray(tape.init_qpos, dtype=np.float64)
            )
            g_init.create_dataset(
                "qvel", data=np.asarray(tape.init_qvel, dtype=np.float64)
            )
            g_init.create_dataset(
                "eq_active", data=np.asarray(tape.init_eq_active, dtype=np.uint8)
            )

            h5f.attrs["schema_version"] = TAPE_SCHEMA_VERSION
            h5f.attrs["tape_hz"] = tape_hz
            h5f.attrs["num_steps"] = int(len(tape.sim_time))
            h5f.attrs["episode_id"] = int(spec.episode_id)
            h5f.attrs["parent_episode_id"] = int(spec.parent_episode_id)
            h5f.attrs["skill"] = str(spec.skill.value)
            h5f.attrs["station"] = str(spec.station.value)
            h5f.attrs["control_mode"] = str(spec.control_mode.value)
            h5f.attrs["safety_envelope_ok"] = bool(
                metrics.get("safety_envelope_ok", False)
            )
            h5f.attrs["spec_json"] = str(tape.spec_json)
            h5f.attrs["metrics_json"] = str(tape.metrics_json)
            h5f.attrs["complete"] = True
            h5f.flush()
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def read_tape_h5(path: Path) -> CompactPhysicsTape:
    """Read a ``CompactPhysicsTape`` from an HDF5 file."""
    p = Path(path)
    with h5py.File(p, "r") as h5f:
        if not bool(h5f.attrs.get("complete", False)):
            raise ValueError(
                f"CompactPhysicsTape '{p}' is incomplete (missing complete=True)"
            )
        g_st = h5f["state"]
        g_cmd = h5f["cmd"]
        g_init = h5f["init"]
        spec_json = h5f.attrs["spec_json"]
        metrics_json = h5f.attrs["metrics_json"]
        if isinstance(spec_json, bytes):
            spec_json = spec_json.decode("utf-8")
        if isinstance(metrics_json, bytes):
            metrics_json = metrics_json.decode("utf-8")

        vel_ff_hold_mask = (
            np.asarray(g_cmd["vel_ff_hold_mask"][:], dtype=np.uint8).reshape(-1)
            if "vel_ff_hold_mask" in g_cmd
            else None
        )

        return CompactPhysicsTape(
            sim_time=np.asarray(g_st["sim_time"][:], dtype=np.float64),
            qpos=np.asarray(g_st["qpos"][:], dtype=np.float32),
            qvel=np.asarray(g_st["qvel"][:], dtype=np.float32),
            q_arm=np.asarray(g_st["q_arm"][:], dtype=np.float32),
            qd_arm=np.asarray(g_st["qd_arm"][:], dtype=np.float32),
            tau_arm=np.asarray(g_st["tau_arm"][:], dtype=np.float32),
            q_cmd=np.asarray(g_cmd["q_cmd"][:], dtype=np.float32),
            grip_state=np.asarray(g_st["grip_state"][:], dtype=np.float32),
            grip_cmd=np.asarray(g_cmd["grip_cmd"][:], dtype=np.float32),
            ft_ext_L=np.asarray(g_st["ft_ext_L"][:], dtype=np.float32),
            ft_ext_R=np.asarray(g_st["ft_ext_R"][:], dtype=np.float32),
            eq_active=np.asarray(g_st["eq_active"][:], dtype=np.uint8),
            phase_id=np.asarray(g_st["phase_id"][:], dtype=np.uint8),
            init_qpos=np.asarray(g_init["qpos"][:], dtype=np.float64),
            init_qvel=np.asarray(g_init["qvel"][:], dtype=np.float64),
            init_eq_active=np.asarray(g_init["eq_active"][:], dtype=np.uint8),
            spec_json=str(spec_json),
            metrics_json=str(metrics_json),
            vel_ff_hold_mask=vel_ff_hold_mask,
        )


def is_valid_tape_h5(path: Path) -> bool:
    """Return True only if ``path`` is a complete, readable ``CompactPhysicsTape`` HDF5."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False
    try:
        with h5py.File(p, "r") as h5f:
            if not bool(h5f.attrs.get("complete", False)):
                return False
            for grp in ("state", "cmd", "init"):
                if grp not in h5f:
                    return False
            if "spec_json" not in h5f.attrs or "metrics_json" not in h5f.attrs:
                return False
        return True
    except (OSError, KeyError, ValueError):
        return False


def derive_policy_steps(
    tape: CompactPhysicsTape,
    policy_hz: float = 25.0,
) -> dict[str, np.ndarray]:
    """Subsample a 50 Hz physics tape to ``policy_hz`` with strict causal ``(obs, action)`` alignment.

    Each recorded tape index ``i`` stores post-step state ``state(t_{i+1})`` and command
    ``(q_cmd[i], grip_cmd[i])`` that drove ``t_i -> t_{i+1}``. Therefore policy step ``k``
    spanning tape interval ``[i, i_next)`` pairs the exact pre-action state at ``t_i``
    (``init_*`` for ``i == 0``, ``tape[i - 1]`` for ``i > 0``) with the future end-of-interval
    target command ``[q_cmd[i_next - 1], grip_cmd[i_next - 1]]`` — eliminating both the 20 ms
    backward causal leak and binary gripper ``0.5`` averaging artifacts.
    """
    if not math.isfinite(policy_hz) or policy_hz <= 0.0:
        raise ValueError(
            f"policy_hz must be a positive finite float, got {policy_hz!r}"
        )

    n_steps = int(len(tape.sim_time))
    if n_steps == 0:
        raise ValueError("Cannot derive policy steps from an empty CompactPhysicsTape")

    dt_policy = 1.0 / float(policy_hz)
    diffs = np.diff(tape.sim_time)
    med_dt = float(np.median(diffs)) if n_steps >= 2 else (1.0 / DEFAULT_TAPE_HZ)
    if n_steps < 2:
        step_indices = np.array([0], dtype=np.int32)
    else:
        is_uniform = med_dt > 0.0 and bool(np.allclose(diffs, med_dt, atol=2e-4))
        ratio = dt_policy / med_dt if med_dt > 0.0 else 0.0
        nearest_stride = int(round(ratio))
        if is_uniform and nearest_stride >= 1 and abs(ratio - nearest_stride) < 1e-3:
            step_indices = np.arange(0, n_steps, nearest_stride, dtype=np.int32)
        else:
            t0 = float(tape.sim_time[0])
            t_end = float(tape.sim_time[-1])
            n_grid = max(1, int(math.floor((t_end - t0) / dt_policy + 1e-9)) + 1)
            t_grid = t0 + np.arange(n_grid, dtype=np.float64) * dt_policy
            raw_idx = np.clip(
                np.searchsorted(tape.sim_time, t_grid, side="left"), 0, n_steps - 1
            )
            step_indices = np.unique(raw_idx.astype(np.int32))

    t_len = int(len(step_indices))
    state_56 = np.zeros((t_len, 56), dtype=np.float32)
    state_28 = np.zeros((t_len, 28), dtype=np.float32)
    action_16 = np.zeros((t_len, 16), dtype=np.float32)
    qpos_out = np.zeros((t_len, tape.qpos.shape[1]), dtype=np.float32)
    eq_active_out = np.zeros((t_len, tape.eq_active.shape[1]), dtype=np.uint8)
    sim_time_out = np.zeros((t_len,), dtype=np.float64)

    metrics = tape.metrics if tape.metrics_json else {}
    pre0 = metrics.get("init_state_pre0") if isinstance(metrics, dict) else None
    dt_step = med_dt if med_dt > 0.0 else (1.0 / DEFAULT_TAPE_HZ)

    for k in range(t_len):
        i = int(step_indices[k])
        i_next = int(step_indices[k + 1]) if (k + 1) < t_len else n_steps
        if i_next <= i:
            i_next = min(i + 1, n_steps)

        if i == 0:
            qpos_out[k] = np.asarray(tape.init_qpos, dtype=np.float32)
            eq_active_out[k] = np.asarray(tape.init_eq_active, dtype=np.uint8)
            t0_pre = float(tape.sim_time[0]) - dt_step
            sim_time_out[k] = 0.0 if abs(t0_pre) < 1e-12 else t0_pre
            if isinstance(pre0, dict) and "q_arm" in pre0:
                q_arm_i = np.asarray(pre0["q_arm"], dtype=np.float32).reshape(14)
                qd_arm_i = np.asarray(pre0["qd_arm"], dtype=np.float32).reshape(14)
                tau_arm_i = np.asarray(pre0["tau_arm"], dtype=np.float32).reshape(14)
                grip_i = np.asarray(pre0["grip_state"], dtype=np.float32).reshape(2)
                ft_l_i = np.asarray(pre0["ft_ext_L"], dtype=np.float32).reshape(6)
                ft_r_i = np.asarray(pre0["ft_ext_R"], dtype=np.float32).reshape(6)
            elif len(tape.init_qpos) == 14 and len(tape.init_qvel) == 14:
                q_arm_i = np.asarray(tape.init_qpos, dtype=np.float32).reshape(14)
                qd_arm_i = np.asarray(tape.init_qvel, dtype=np.float32).reshape(14)
                tau_arm_i = tape.tau_arm[0]
                grip_i = tape.grip_state[0]
                ft_l_i = np.zeros(6, dtype=np.float32)
                ft_r_i = np.zeros(6, dtype=np.float32)
            else:
                q_arm_i = tape.q_arm[0]
                qd_arm_i = tape.qd_arm[0]
                tau_arm_i = tape.tau_arm[0]
                grip_i = tape.grip_state[0]
                ft_l_i = tape.ft_ext_L[0]
                ft_r_i = tape.ft_ext_R[0]
        else:
            obs_idx = i - 1
            qpos_out[k] = tape.qpos[obs_idx].astype(np.float32)
            eq_active_out[k] = tape.eq_active[obs_idx].astype(np.uint8)
            sim_time_out[k] = float(tape.sim_time[obs_idx])
            q_arm_i = tape.q_arm[obs_idx]
            qd_arm_i = tape.qd_arm[obs_idx]
            tau_arm_i = tape.tau_arm[obs_idx]
            grip_i = tape.grip_state[obs_idx]
            ft_l_i = tape.ft_ext_L[obs_idx]
            ft_r_i = tape.ft_ext_R[obs_idx]

        # state_56: [q_arm(14), qd_arm(14), tau_arm(14), grip_state(2), ft_ext_L(6), ft_ext_R(6)]
        state_56[k, 0:14] = q_arm_i
        state_56[k, 14:28] = qd_arm_i
        state_56[k, 28:42] = tau_arm_i
        state_56[k, 42:44] = grip_i
        state_56[k, 44:50] = ft_l_i
        state_56[k, 50:56] = ft_r_i

        # state_28: [q_arm(14), grip_state(2), ft_ext_L(6), ft_ext_R(6)]
        state_28[k, 0:14] = q_arm_i
        state_28[k, 14:16] = grip_i
        state_28[k, 16:22] = ft_l_i
        state_28[k, 22:28] = ft_r_i

        # action_16: exact future end-of-interval target [q_cmd(14), grip_cmd(2)] at i_next - 1
        cmd_idx = i_next - 1
        action_16[k, 0:14] = tape.q_cmd[cmd_idx].astype(np.float32)
        action_16[k, 14:16] = tape.grip_cmd[cmd_idx].astype(np.float32)

    return {
        "state_56": state_56,
        "state_28": state_28,
        "action_16": action_16,
        "qpos": qpos_out,
        "eq_active": eq_active_out,
        "sim_time": sim_time_out,
        "phase_id": tape.phase_id[step_indices].astype(np.uint8),
        "tape_indices": step_indices,
    }


def _check_finite_array(name: str, arr: np.ndarray, reasons: list[str]) -> None:
    if not np.all(np.isfinite(arr)):
        reasons.append(f"non_finite_{name}")


def evaluate_quality_gate(
    tape: CompactPhysicsTape,
    gate: QualityGateSpec,
) -> tuple[bool, list[str]]:
    """Evaluate strict physical, safety, and skill-progress acceptance criteria on a tape."""
    reasons: list[str] = []
    n_steps = int(len(tape.sim_time))

    if n_steps < gate.min_episode_steps_50hz:
        reasons.append(f"too_few_steps:{n_steps}<{gate.min_episode_steps_50hz}")

    # Finite & numerical integrity checks across every recorded signal.
    for field_name, arr in (
        ("sim_time", tape.sim_time),
        ("qpos", tape.qpos),
        ("qvel", tape.qvel),
        ("q_arm", tape.q_arm),
        ("qd_arm", tape.qd_arm),
        ("tau_arm", tape.tau_arm),
        ("q_cmd", tape.q_cmd),
        ("grip_state", tape.grip_state),
        ("grip_cmd", tape.grip_cmd),
        ("ft_ext_L", tape.ft_ext_L),
        ("ft_ext_R", tape.ft_ext_R),
        ("init_qpos", tape.init_qpos),
        ("init_qvel", tape.init_qvel),
    ):
        _check_finite_array(field_name, arr, reasons)

    spec = tape.spec
    if n_steps >= 2 and np.all(np.isfinite(tape.sim_time)):
        dt = np.diff(tape.sim_time)
        if np.any(dt <= 0.0):
            reasons.append("non_monotonic_sim_time")
        duration_s = float(tape.sim_time[-1] - tape.sim_time[0])
        is_chained = spec.skill in (
            SkillKind.CHAINED_SOUTH_CYCLE,
            SkillKind.CHAINED_WEST_CYCLE,
            SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE,
            SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE,
            SkillKind.FULL_STATION_CYCLE,
        )
        if spec.skill == SkillKind.FLASH_PULL_WEST_ALIGN:
            max_dur_s = gate.max_flash_pull_duration_s
        elif spec.skill == SkillKind.FLASH_PULL_SOUTH_ALIGN:
            max_dur_s = gate.max_south_flash_pull_duration_s
        elif is_chained:
            max_dur_s = gate.max_episode_duration_chained_s
        else:
            max_dur_s = gate.max_episode_duration_s
        if duration_s > max_dur_s:
            reasons.append(f"duration_exceeded:{duration_s:.2f}s>{max_dur_s:.2f}s")

    # Verify real arm torques were recorded (never placeholder zeros).
    if n_steps > 0 and np.all(np.isfinite(tape.tau_arm)):
        tau_var = float(np.var(tape.tau_arm))
        tau_max = float(np.max(np.abs(tape.tau_arm)))
        if tau_var <= 1e-8 or tau_max <= 1e-4:
            reasons.append(
                f"zero_or_constant_tau_arm:var={tau_var:.3e},max={tau_max:.3e}"
            )

    metrics = tape.metrics

    # Cross-check external force, actuator j4..j6 wrist torque, and external F/T moment separately.
    tape_peak_f = 0.0
    tape_peak_ext_moment = 0.0
    tape_peak_j4_j6_tau = 0.0
    if (
        n_steps > 0
        and np.all(np.isfinite(tape.ft_ext_L))
        and np.all(np.isfinite(tape.ft_ext_R))
    ):
        tape_peak_f = float(
            max(
                np.max(np.linalg.norm(tape.ft_ext_L[:, :3], axis=1)),
                np.max(np.linalg.norm(tape.ft_ext_R[:, :3], axis=1)),
            )
        )
        tape_peak_ext_moment = float(
            max(
                np.max(np.linalg.norm(tape.ft_ext_L[:, 3:], axis=1)),
                np.max(np.linalg.norm(tape.ft_ext_R[:, 3:], axis=1)),
            )
        )
    if n_steps > 0 and np.all(np.isfinite(tape.tau_arm)):
        tape_peak_j4_j6_tau = float(
            np.max(np.abs(tape.tau_arm[:, _WRIST_J4_J6_INDICES]))
        )

    peak_ext_force = max(float(metrics.get("peak_ext_force_max", 0.0)), tape_peak_f)
    if peak_ext_force > gate.max_single_arm_ext_force_n:
        reasons.append(
            f"peak_ext_force_exceeded:{peak_ext_force:.2f}N>{gate.max_single_arm_ext_force_n:.2f}N"
        )

    peak_brace_force = float(metrics.get("peak_brace_force", 0.0))
    if peak_brace_force > gate.max_brace_force_n:
        reasons.append(
            f"peak_brace_force_exceeded:{peak_brace_force:.2f}N>{gate.max_brace_force_n:.2f}N"
        )

    peak_wrist_torque = max(
        float(metrics.get("peak_wrist_j4_j6_torque_nm", 0.0)),
        float(metrics.get("peak_wrist_torque_nm", 0.0)),
        tape_peak_j4_j6_tau,
    )
    wrist_cap_nm = (
        gate.max_flash_pull_wrist_torque_nm
        if spec.skill in FLASH_PULL_ALIGN_SKILLS
        else gate.max_wrist_torque_nm
    )
    if peak_wrist_torque > wrist_cap_nm:
        reasons.append(
            f"peak_wrist_torque_exceeded:{peak_wrist_torque:.2f}Nm>{wrist_cap_nm:.2f}Nm"
        )

    peak_wrist_ext_moment = max(
        float(metrics.get("peak_wrist_ext_moment_nm", 0.0)),
        tape_peak_ext_moment,
    )
    if peak_wrist_ext_moment > gate.max_wrist_ext_moment_nm:
        reasons.append(
            f"peak_wrist_ext_moment_exceeded:{peak_wrist_ext_moment:.2f}Nm>{gate.max_wrist_ext_moment_nm:.2f}Nm"
        )

    max_tilt = float(metrics.get("max_tank_tilt_deg", 0.0))
    if max_tilt > gate.max_tank_tilt_deg:
        reasons.append(
            f"tank_tilt_exceeded:{max_tilt:.2f}deg>{gate.max_tank_tilt_deg:.2f}deg"
        )

    robot_table_contacts = int(metrics.get("robot_table_contacts", 0))
    if robot_table_contacts > gate.max_robot_table_contacts:
        reasons.append(
            f"robot_table_contacts:{robot_table_contacts}>{gate.max_robot_table_contacts}"
        )

    robot_conveyor_contacts = int(metrics.get("robot_conveyor_contacts", 0))
    if robot_conveyor_contacts > gate.max_robot_conveyor_contacts:
        reasons.append(
            f"robot_conveyor_contacts:{robot_conveyor_contacts}>{gate.max_robot_conveyor_contacts}"
        )

    robot_plc_contacts = int(metrics.get("robot_plc_contacts", 0))
    if robot_plc_contacts > gate.max_robot_plc_contacts:
        reasons.append(
            f"robot_plc_contacts:{robot_plc_contacts}>{gate.max_robot_plc_contacts}"
        )

    robot_self_contacts = int(metrics.get("robot_self_contacts", 0))
    if robot_self_contacts > gate.max_robot_self_contacts:
        reasons.append(
            f"robot_self_contacts:{robot_self_contacts}>{gate.max_robot_self_contacts}"
        )

    metal_tank_contacts = int(metrics.get("metal_tank_contacts", 0))
    if metal_tank_contacts > gate.max_metal_tank_contacts:
        reasons.append(
            f"metal_tank_contacts:{metal_tank_contacts}>{gate.max_metal_tank_contacts}"
        )

    non_hand_tank_contacts = int(metrics.get("non_hand_tank_contacts", 0))
    if non_hand_tank_contacts > gate.max_non_hand_tank_contacts:
        reasons.append(
            f"non_hand_tank_contacts:{non_hand_tank_contacts}>{gate.max_non_hand_tank_contacts}"
        )

    raw_cam_flash = metrics.get("camera_flash_peak_n", 0.0)
    if isinstance(raw_cam_flash, dict):
        camera_flash_peak_n = max(
            (float(v) for v in raw_cam_flash.values()), default=0.0
        )
    else:
        camera_flash_peak_n = float(raw_cam_flash)
    if (
        spec.skill not in CAM_FLASH_EXEMPT_SKILLS
        and camera_flash_peak_n > gate.max_camera_flash_peak_n
    ):
        reasons.append(
            f"camera_flash_peak_exceeded:{camera_flash_peak_n:.2f}N>{gate.max_camera_flash_peak_n:.2f}N"
        )

    if spec.skill in FLASH_PULL_ALIGN_SKILLS:
        robot_tank_contacts = int(metrics.get("robot_tank_contacts", 0))
        if robot_tank_contacts > gate.max_flash_pull_robot_tank_contacts:
            reasons.append(
                f"robot_tank_contacts:{robot_tank_contacts}>{gate.max_flash_pull_robot_tank_contacts}"
            )
        cam_all_peak = float(metrics.get("camera_all_peak_max_n", camera_flash_peak_n))
        if cam_all_peak > gate.max_flash_pull_camera_peak_n:
            reasons.append(
                f"camera_all_contact_exceeded:{cam_all_peak:.3f}N>{gate.max_flash_pull_camera_peak_n:.3f}N"
            )
        dmg_key = (
            "max_norm_seam_damage_neg_y"
            if spec.skill == SkillKind.FLASH_PULL_SOUTH_ALIGN
            else "max_norm_seam_damage_pos_y"
        )
        norm_dmg = float(metrics.get(dmg_key, 0.0))
        if norm_dmg >= gate.max_flash_pull_norm_seam_damage:
            reasons.append(
                f"seam_damage_exceeded:{norm_dmg:.3f}>={gate.max_flash_pull_norm_seam_damage:.3f}"
            )
    elif spec.skill in CHAINED_FLASH_PULL_SKILLS:
        align_rt = int(metrics.get("align_phase_robot_tank_contacts", 0))
        if align_rt > gate.max_flash_pull_robot_tank_contacts:
            reasons.append(
                f"align_phase_robot_tank_contacts:{align_rt}>{gate.max_flash_pull_robot_tank_contacts}"
            )
        align_cam = float(metrics.get("align_phase_camera_all_peak_max_n", 0.0))
        if align_cam > gate.max_flash_pull_camera_peak_n:
            reasons.append(
                f"align_phase_camera_contact_exceeded:{align_cam:.3f}N>{gate.max_flash_pull_camera_peak_n:.3f}N"
            )

    if gate.require_tank_supported_on_table and spec.skill in FLASH_PULL_SKILLS:
        if not bool(metrics.get("tank_supported_on_table", True)):
            reasons.append("tank_not_supported_on_table")
        unsupp = int(metrics.get("tank_unsupported_steps", 0))
        if unsupp > 0:
            reasons.append(f"tank_unsupported_steps:{unsupp}>0")

    if gate.require_hard_zone_brace and spec.skill not in HARD_ZONE_BRACE_EXEMPT_SKILLS:
        hz_tot = float(metrics.get("hard_zone_brace_total_fn_n", 0.0) or 0.0)
        hz_ratio = float(metrics.get("hard_zone_brace_fn_ratio", 1.0))
        if hz_tot > 0.0 and hz_ratio < gate.min_hard_zone_brace_fn_ratio:
            reasons.append(
                f"soft_zone_brace_violation:hz_ratio={hz_ratio:.3f}<{gate.min_hard_zone_brace_fn_ratio:.2f}"
            )

    if gate.require_no_ear_premature_break and bool(
        metrics.get("ear_premature_break", False)
    ):
        reasons.append("ear_premature_break")

    if gate.require_no_pos_y_sheet_tear and bool(
        metrics.get("pos_y_sheet_tear", False)
    ):
        reasons.append("pos_y_sheet_tear")

    # Strict skill-specific non-zero progress checks (zero silent passes).
    broken_long = int(metrics.get("broken_neg_y", 0))
    total_long = int(metrics.get("total_neg_y", 33))
    ratio_long = float(broken_long) / float(max(total_long, 1))

    broken_short = int(metrics.get("broken_pos_y", 0))
    total_short = int(metrics.get("total_pos_y", 21))
    ratio_short = float(broken_short) / float(max(total_short, 1))

    clamped_ratio = metrics.get("clamped_break_ratio")

    def _check_long() -> None:
        if broken_long < gate.min_broken_seams_long:
            reasons.append(
                f"insufficient_long_seams:{broken_long}<{gate.min_broken_seams_long}"
            )
        if ratio_long < gate.min_broken_ratio_long:
            reasons.append(
                f"insufficient_long_ratio:{ratio_long:.3f}<{gate.min_broken_ratio_long:.3f}"
            )

    def _check_short() -> None:
        if broken_short < gate.min_broken_seams_short:
            reasons.append(
                f"insufficient_short_seams:{broken_short}<{gate.min_broken_seams_short}"
            )
        if ratio_short < gate.min_broken_ratio_short:
            reasons.append(
                f"insufficient_short_ratio:{ratio_short:.3f}<{gate.min_broken_ratio_short:.3f}"
            )

    def _check_clamped_ratio() -> None:
        if (
            clamped_ratio is not None
            and float(clamped_ratio) < gate.min_clamped_break_ratio
        ):
            reasons.append(
                f"low_clamped_break_ratio:{float(clamped_ratio):.3f}<{gate.min_clamped_break_ratio:.3f}"
            )

    def _check_funnel_in_basin() -> None:
        if gate.require_funnel_in_basin and not bool(
            metrics.get("funnel_in_basin", False)
        ):
            reasons.append("funnel_not_in_basin")

    if spec.skill == SkillKind.PEEL_LONG_FIXED:
        _check_long()
        _check_clamped_ratio()
    elif spec.skill in (SkillKind.PEEL_SHORT_FIXED, SkillKind.PEEL_SHORT_WEST):
        _check_short()
        _check_clamped_ratio()
    elif spec.skill in (
        SkillKind.FUNNEL_SOUTH_DROP,
        SkillKind.FUNNEL_WEST_ALIGN,
        SkillKind.FLASH_PULL_WEST_ALIGN,
        SkillKind.FLASH_PULL_SOUTH_ALIGN,
    ):
        _check_funnel_in_basin()
        if broken_long > gate.min_funnel_broken_seams_max:
            reasons.append(
                f"funnel_tore_long_flash:{broken_long}>{gate.min_funnel_broken_seams_max}"
            )
        if broken_short > gate.min_funnel_broken_seams_max:
            reasons.append(
                f"funnel_tore_short_flash:{broken_short}>{gate.min_funnel_broken_seams_max}"
            )
    elif spec.skill in (
        SkillKind.CHAINED_SOUTH_CYCLE,
        SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE,
    ):
        _check_funnel_in_basin()
        _check_long()
        _check_clamped_ratio()
    elif spec.skill in (
        SkillKind.CHAINED_WEST_CYCLE,
        SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE,
    ):
        _check_funnel_in_basin()
        _check_short()
        _check_clamped_ratio()
    elif spec.skill == SkillKind.ALIGN_SOUTH_FIXED:
        align_imp = float(metrics.get("align_improvement_m", 0.0))
        if align_imp < gate.min_align_improvement_m:
            reasons.append(
                f"insufficient_align_improvement:{align_imp:.4f}m<{gate.min_align_improvement_m:.4f}m"
            )
    elif spec.skill == SkillKind.RECOVERY_PEEL:
        long_ok = (
            broken_long >= gate.min_broken_seams_long
            and ratio_long >= gate.min_broken_ratio_long
        )
        short_ok = (
            broken_short >= gate.min_broken_seams_short
            and ratio_short >= gate.min_broken_ratio_short
        )
        if not (long_ok or short_ok):
            reasons.append(
                f"insufficient_recovery_peel:long={broken_long}/{total_long},short={broken_short}/{total_short}"
            )
        _check_clamped_ratio()
    elif spec.skill == SkillKind.FULL_STATION_CYCLE:
        _check_long()
        _check_short()
        _check_clamped_ratio()
    else:
        reasons.append(f"unknown_skill:{spec.skill}")

    return len(reasons) == 0, reasons


class QualityGate:
    """Stateful wrapper around ``evaluate_quality_gate`` for worker reuse."""

    def __init__(self, spec: QualityGateSpec | None = None) -> None:
        self.spec = spec if spec is not None else QualityGateSpec()

    def evaluate(self, tape: CompactPhysicsTape) -> tuple[bool, list[str]]:
        return evaluate_quality_gate(tape, self.spec)


def verify_tape_replay(
    tape: CompactPhysicsTape,
    env: Any,
    max_rmse_mm: float = 5.0,
) -> dict[str, Any]:
    """Replay recorded ``q_cmd``/``grip_cmd`` open-loop from ``init_qpos`` and audit dual-arm TCP RMSE."""
    n_steps = int(len(tape.sim_time))
    if n_steps == 0:
        raise ValueError("Cannot replay an empty CompactPhysicsTape")

    spec = tape.spec
    rec_metrics = tape.metrics

    # 1. Reset env with the exact EpisodeSpec so physics DR, friction, adhesion, and mode match.
    prev_vel_ff = bool(getattr(env, "use_vel_ff", False))
    rec_vel_ff = rec_metrics.get("use_vel_ff", None)
    if rec_vel_ff is not None and hasattr(env, "set_use_vel_ff"):
        env.set_use_vel_ff(bool(rec_vel_ff))
    try:
        return _run_verify_tape_replay_body(
            tape, env, spec, rec_metrics, n_steps, max_rmse_mm
        )
    finally:
        if rec_vel_ff is not None and hasattr(env, "set_use_vel_ff"):
            env.set_use_vel_ff(prev_vel_ff)


def _run_verify_tape_replay_body(
    tape: CompactPhysicsTape,
    env: Any,
    spec: EpisodeSpec,
    rec_metrics: dict[str, Any],
    n_steps: int,
    max_rmse_mm: float,
) -> dict[str, Any]:
    env.reset_episode(spec)

    # 2. Restore recorded initial physics state ONLY when it differs from fresh reset_episode()
    # (e.g., mid-episode snapshot branches); skipping redundant sync_controllers_to_current_state()
    # on full episodes preserves bit-exact post-settle MIT lag buffers and gripper filter state.
    init_qpos_arr = np.asarray(tape.init_qpos, dtype=np.float64)
    init_qvel_arr = np.asarray(tape.init_qvel, dtype=np.float64)
    init_eq_arr = np.asarray(tape.init_eq_active, dtype=np.uint8)
    state_matches_reset = (
        init_qpos_arr.shape == env.data.qpos.shape
        and init_qvel_arr.shape == env.data.qvel.shape
        and init_eq_arr.shape == env.data.eq_active.shape
        and float(np.max(np.abs(env.data.qpos - init_qpos_arr))) <= 1e-12
        and float(np.max(np.abs(env.data.qvel - init_qvel_arr))) <= 1e-12
        and bool(np.array_equal(env.data.eq_active.astype(np.uint8), init_eq_arr))
    )
    if not state_matches_reset:
        env.data.qpos[:] = init_qpos_arr
        env.data.qvel[:] = init_qvel_arr
        env.data.eq_active[:] = init_eq_arr
        mujoco.mj_forward(env.model, env.data)
        if hasattr(env, "sync_controllers_to_current_state"):
            env.sync_controllers_to_current_state()

    # 3. Precompute recorded L/R TCP trajectories via scratch MjData FK (no live state mutation).
    scratch = mujoco.MjData(env.model)
    tcp_l_id = int(env.tcp_site_id["L"])
    tcp_r_id = int(env.tcp_site_id["R"])

    rec_tcp_l = np.zeros((n_steps, 3), dtype=np.float64)
    rec_tcp_r = np.zeros((n_steps, 3), dtype=np.float64)
    for i in range(n_steps):
        scratch.qpos[:] = tape.qpos[i].astype(np.float64)
        mujoco.mj_kinematics(env.model, scratch)
        rec_tcp_l[i] = scratch.site_xpos[tcp_l_id]
        rec_tcp_r[i] = scratch.site_xpos[tcp_r_id]

    dt_sim = float(env.model.opt.timestep)
    diffs = np.diff(tape.sim_time)
    dt_tape = (
        float(np.median(diffs))
        if len(diffs) > 0 and np.median(diffs) > 0
        else (1.0 / DEFAULT_TAPE_HZ)
    )
    n_substeps = max(1, int(round(dt_tape / dt_sim)))

    # 4. Open-loop replay stepping q_cmd and grip_cmd (matches post-step step_control recording).
    rep_tcp_l = np.zeros((n_steps, 3), dtype=np.float64)
    rep_tcp_r = np.zeros((n_steps, 3), dtype=np.float64)

    hold_mask_arr = (
        np.asarray(tape.vel_ff_hold_mask, dtype=np.uint8).reshape(-1)
        if tape.vel_ff_hold_mask is not None
        else None
    )

    for i in range(n_steps):
        q_cmd_l = tape.q_cmd[i, 0:7].astype(np.float64)
        q_cmd_r = tape.q_cmd[i, 7:14].astype(np.float64)
        if hold_mask_arr is not None and i < len(hold_mask_arr):
            mask_i = int(hold_mask_arr[i])
            if hasattr(env, "set_align_phase_active"):
                env.set_align_phase_active(bool(mask_i & 0x04))
            env.command_arm("L", q_cmd_l, hold_contact=bool(mask_i & 1))
            env.command_arm("R", q_cmd_r, hold_contact=bool(mask_i & 2))
        else:
            env.command_arm("L", q_cmd_l)
            env.command_arm("R", q_cmd_r)
        env.command_gripper("L", float(tape.grip_cmd[i, 0]))
        env.command_gripper("R", float(tape.grip_cmd[i, 1]))

        phase_val = int(tape.phase_id[i])
        try:
            phase = SkillPhase(phase_val)
        except ValueError:
            phase = SkillPhase.IDLE
        env.step_control(n_substeps=n_substeps, phase=phase)

        scratch.qpos[:] = env.data.qpos
        mujoco.mj_kinematics(env.model, scratch)
        rep_tcp_l[i] = scratch.site_xpos[tcp_l_id]
        rep_tcp_r[i] = scratch.site_xpos[tcp_r_id]

    err_l_mm = np.linalg.norm(rep_tcp_l - rec_tcp_l, axis=1) * 1000.0
    err_r_mm = np.linalg.norm(rep_tcp_r - rec_tcp_r, axis=1) * 1000.0
    tcp_rmse_l_mm = float(np.sqrt(np.mean(err_l_mm**2)))
    tcp_rmse_r_mm = float(np.sqrt(np.mean(err_r_mm**2)))
    max_tcp_rmse_mm = max(tcp_rmse_l_mm, tcp_rmse_r_mm)

    rep_metrics = env.get_safety_metrics() if hasattr(env, "get_safety_metrics") else {}
    broken_long_rec = int(rec_metrics.get("broken_neg_y", 0))
    broken_short_rec = int(rec_metrics.get("broken_pos_y", 0))
    broken_long_rep = int(rep_metrics.get("broken_neg_y", broken_long_rec))
    broken_short_rep = int(rep_metrics.get("broken_pos_y", broken_short_rec))

    # Also compare raw final eq_active deactivated count for model-agnostic consistency.
    eq_broken_rec = int(
        np.sum(
            tape.init_eq_active.astype(np.int32) - tape.eq_active[-1].astype(np.int32)
        )
    )
    eq_broken_rep = int(
        np.sum(
            tape.init_eq_active.astype(np.int32) - env.data.eq_active.astype(np.int32)
        )
    )

    broken_match = (
        broken_long_rep == broken_long_rec
        and broken_short_rep == broken_short_rec
        and eq_broken_rep == eq_broken_rec
    )
    passed = bool(max_tcp_rmse_mm <= float(max_rmse_mm) and broken_match)

    return {
        "episode_id": int(spec.episode_id),
        "skill": spec.skill.value,
        "num_steps": n_steps,
        "max_rmse_threshold_mm": float(max_rmse_mm),
        "tcp_rmse_L_mm": round(tcp_rmse_l_mm, 4),
        "tcp_rmse_R_mm": round(tcp_rmse_r_mm, 4),
        "max_tcp_rmse_mm": round(max_tcp_rmse_mm, 4),
        "tcp_max_err_L_mm": round(float(np.max(err_l_mm)), 4),
        "tcp_max_err_R_mm": round(float(np.max(err_r_mm)), 4),
        "broken_neg_y_recorded": broken_long_rec,
        "broken_neg_y_replayed": broken_long_rep,
        "broken_pos_y_recorded": broken_short_rec,
        "broken_pos_y_replayed": broken_short_rep,
        "eq_broken_recorded": eq_broken_rec,
        "eq_broken_replayed": eq_broken_rep,
        "broken_match": broken_match,
        "tank_supported_on_table": bool(
            rep_metrics.get("tank_supported_on_table", True)
        ),
        "passed": passed,
    }


class TapeReplayVerifier:
    """Reusable open-loop replay verifier bound to a calibrated environment instance."""

    def __init__(self, env: Any, max_rmse_mm: float = 5.0) -> None:
        self.env = env
        self.max_rmse_mm = float(max_rmse_mm)

    def verify(
        self, tape: CompactPhysicsTape, *, max_rmse_mm: float | None = None
    ) -> dict[str, Any]:
        threshold = self.max_rmse_mm if max_rmse_mm is None else float(max_rmse_mm)
        return verify_tape_replay(tape, self.env, max_rmse_mm=threshold)

    def verify_file(
        self, tape_path: Path, *, max_rmse_mm: float | None = None
    ) -> dict[str, Any]:
        tape = read_tape_h5(tape_path)
        report = self.verify(tape, max_rmse_mm=max_rmse_mm)
        report["tape_path"] = str(tape_path)
        return report
