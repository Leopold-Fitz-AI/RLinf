# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Two-pass SE(2) trajectory collection pipeline for fuel-tank deflashing.

Pass 1 runs headless parallel MuJoCo physics rollouts and writes lossless 50 Hz
HDF5 tapes atomically. Pass 2 replays ``qpos`` via ``mj_forward`` (zero
``mj_step``) to render multi-camera RGB frames with deterministic visual domain
randomization and exports policy-ready HDF5 datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import h5py
import mujoco
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from feibian.tank_deflash import peel_primitives as pp
from feibian.tank_deflash.pose_solver import (
    NOMINAL_PHASE1_POSE,
    NOMINAL_PHASE3_POSE,
    PHASE1_PREIMAGE,
    PHASE3_PREIMAGE,
    TankPoseSE2,
    WorkspaceBounds,
    plan_funnel_stroke,
    transform_nominal_base_se2,
    wrap_angle_deg,
)
from feibian.tank_deflash.safe_motion import SafeMotionController
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, TaskConfig, tool_rot
from feibian.tank_deflash.tank_spawn import TankSpawnMode, TankSpawnSpec
from feibian.tank_deflash.traj_schema import (
    EPISODE_REQUIRED_GROUPS,
    PRIVILEGED_OBS_FORBIDDEN_SUBSTRINGS,
    SCHEMA_VERSION,
    STATION_SKILLS,
    SUBSTEPS_PER_TAPE_STEP,
    TAPE_REQUIRED_GROUPS,
    CollectionConfig,
    PhysicsTape,
    SkillId,
    SkillPhase,
    TapeMetadata,
    _rotmat_to_rotvec,
    derive_actions_from_tape,
    is_valid_h5_episode,
    merge_episodes_to_dataset_h5,
    read_physics_tape_h5,
    verify_tape_replay,
    write_physics_tape_h5,
    write_rendered_episode_h5,
)

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]


def _q5(s: float) -> float:
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def _default_workers() -> int:
    cpus = os.cpu_count() or 2
    if sys.platform == "darwin":
        return max(1, min(6, cpus))
    return max(1, cpus - 2)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


class StepTapeRecorder:
    """Scoped per-instance recorder capturing exact 50 Hz state, commands, and proprioception."""

    def __init__(
        self,
        task: TankDeflashTask,
        *,
        initial_phase: SkillPhase = SkillPhase.APPROACH,
        auto_clamp_arm: str | None = None,
        preserve_step_substeps: bool = False,
    ) -> None:
        self.task = task
        self.phase: SkillPhase = initial_phase
        self._auto_clamp_arm = auto_clamp_arm
        self._preserve_step_substeps = bool(preserve_step_substeps)
        self._raw = {
            k: []
            for k in (
                "time",
                "target",
                "dq_target",
                "applied",
                "ctrl",
                "tau",
                "q",
                "dq",
                "ft",
            )
        }
        self._steps = []
        self._arm_acts = np.r_[task.arm_act["L"], task.arm_act["R"]]
        self._arm_q = np.r_[task.arm_qadr["L"], task.arm_qadr["R"]]
        self._arm_v = np.r_[task.arm_dofadr["L"], task.arm_dofadr["R"]]
        self._active = False
        self._orig_methods: dict[str, Any] = {}
        self._last_50hz_wrench = {
            "L": np.zeros(6, dtype=np.float64),
            "R": np.zeros(6, dtype=np.float64),
        }

        self._q_cmd: dict[str, np.ndarray] = {}
        self._grip_cmd = np.zeros(2, dtype=np.float64)
        self._base_cmd = np.zeros(3, dtype=np.float64)

        self._tcp_entry: dict[str, np.ndarray] = {}
        self._R_entry: dict[str, np.ndarray] = {}
        self._prev_q: dict[str, np.ndarray] = {}
        self._prev_tcp_pos: dict[str, np.ndarray] = {}
        self._prev_tcp_rot: dict[str, np.ndarray] = {}
        self._prev_act6: dict[str, np.ndarray] = {}
        self._stall_steps: dict[str, int] = {"L": 0, "R": 0}

        self.sim_time: list[float] = []
        self.qpos: list[np.ndarray] = []
        self.qvel: list[np.ndarray] = []
        self.ctrl: list[np.ndarray] = []
        self.eq_active: list[np.ndarray] = []
        self.q_cmd_L: list[np.ndarray] = []
        self.q_cmd_R: list[np.ndarray] = []
        self.grip_cmd: list[np.ndarray] = []
        self.base_cmd_se2: list[np.ndarray] = []
        self.tcp_pos_L: list[np.ndarray] = []
        self.tcp_rot_L: list[np.ndarray] = []
        self.tcp_pos_R: list[np.ndarray] = []
        self.tcp_rot_R: list[np.ndarray] = []
        self.wrench_L: list[np.ndarray] = []
        self.wrench_R: list[np.ndarray] = []
        self.proprio_se2_L: list[np.ndarray] = []
        self.proprio_se2_R: list[np.ndarray] = []
        self.tank_pose_se2: list[np.ndarray] = []
        self.phase_id: list[int] = []

    def __enter__(self) -> StepTapeRecorder:
        t = self.task
        self._q_cmd = {s: t.data.qpos[t.arm_qadr[s]].copy() for s in ("L", "R")}
        self._grip_cmd = np.array(
            [
                float(t.data.ctrl[t.finger_act["L"][0]]),
                float(t.data.ctrl[t.finger_act["R"][0]]),
            ],
            dtype=np.float64,
        )
        self._base_cmd = np.array(
            [
                float(t.data.ctrl[t.base_act[0]]),
                float(t.data.ctrl[t.base_act[1]]),
                float(t.data.ctrl[t.base_yaw_act]) if t.has_base_yaw else 0.0,
            ],
            dtype=np.float64,
        )
        self._last_50hz_wrench = {
            "L": t._filtered_wrench["L"].copy(),
            "R": t._filtered_wrench["R"].copy(),
        }
        for s in ("L", "R"):
            self._tcp_entry[s] = t.data.site_xpos[t.tcp_site[s]].copy()
            self._R_entry[s] = t.data.site_xmat[t.tcp_site[s]].reshape(3, 3).copy()
            self._prev_q[s] = t.data.qpos[t.arm_qadr[s]].copy()
            self._prev_tcp_pos[s] = self._tcp_entry[s].copy()
            self._prev_tcp_rot[s] = self._R_entry[s].copy()
            self._prev_act6[s] = np.zeros(6, dtype=np.float64)
            self._stall_steps[s] = 0

        self._saved_observer = t.substep_observer
        self._orig_methods = {
            "step": t.step,
            "set_arm": t.set_arm,
            "set_gripper": t.set_gripper,
            "set_base_se2": t.set_base_se2,
            "set_base": t.set_base,
        }
        self._overrides = {
            name: t.__dict__[name] for name in self._orig_methods if name in t.__dict__
        }
        orig_step = self._orig_methods["step"]
        orig_set_arm = self._orig_methods["set_arm"]
        orig_set_gripper = self._orig_methods["set_gripper"]
        orig_set_base_se2 = self._orig_methods["set_base_se2"]
        orig_set_base = self._orig_methods["set_base"]

        def _wrapped_set_arm(side: str, q: np.ndarray) -> None:
            self._q_cmd[side] = np.asarray(q, dtype=np.float64).copy()
            orig_set_arm(side, q)

        def _wrapped_set_gripper(side: str, opening: float, *, slam_guard: bool = True) -> None:
            orig_set_gripper(side, opening, slam_guard=slam_guard)
            cmd_val = float(t.data.ctrl[t.finger_act[side][0]])
            self._grip_cmd[0 if side == "L" else 1] = cmd_val
            if (
                self._auto_clamp_arm == side
                and self.phase == SkillPhase.APPROACH
                and cmd_val > float(t.finger_open) + 0.001
            ):
                self.phase = SkillPhase.CLAMP

        def _wrapped_set_base_se2(x: float, y: float, yaw: float) -> None:
            orig_set_base_se2(x, y, yaw)
            self._base_cmd[0] = float(t.data.ctrl[t.base_act[0]])
            self._base_cmd[1] = float(t.data.ctrl[t.base_act[1]])
            self._base_cmd[2] = float(t.data.ctrl[t.base_yaw_act]) if t.has_base_yaw else 0.0

        def _wrapped_set_base(x: float, y: float) -> None:
            orig_set_base(x, y)
            self._base_cmd[0] = float(t.data.ctrl[t.base_act[0]])
            self._base_cmd[1] = float(t.data.ctrl[t.base_act[1]])
            self._base_cmd[2] = float(t.data.ctrl[t.base_yaw_act]) if t.has_base_yaw else 0.0

        def _observe(task: TankDeflashTask) -> None:
            if self._saved_observer is not None:
                self._saved_observer(task)
            d = task.data
            if len(self._raw["time"]) % SUBSTEPS_PER_TAPE_STEP == 0:
                self._record_pre_frame()
                self._advance_proprio_history()
            self._raw["time"].append(float(d.time))
            self._raw["target"].append(
                np.concatenate((task.q_target, task.grip_target))
            )
            self._raw["dq_target"].append(task.dq_target.copy())
            if task.held_action is not None:
                self._raw.setdefault("policy_action", []).append(task.held_action.copy())
            if task.mit:
                self._raw["applied"].append(task.mit.applied.copy())
            self._raw["ctrl"].append(d.ctrl.copy())
            self._raw["tau"].append(d.actuator_force[self._arm_acts])
            self._raw["q"].append(d.qpos[self._arm_q])
            self._raw["dq"].append(d.qvel[self._arm_v])
            self._raw["ft"].append(task.wrist_sensors())

        def _wrapped_step(n_substeps: int | None = None):
            self._steps.append(int(n_substeps or t.cfg.control_decim))
            out = orig_step(n_substeps)
            self._last_50hz_wrench = {s: t._filtered_wrench[s].copy() for s in "LR"}
            return out

        t.substep_observer = _observe
        t.set_arm = _wrapped_set_arm
        t.set_gripper = _wrapped_set_gripper
        t.set_base_se2 = _wrapped_set_base_se2
        t.set_base = _wrapped_set_base
        t.step = _wrapped_step
        self._active = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._active:
            if self._raw["time"]:
                data = self.task.data
                for key, last in (
                    ("tau", data.actuator_force[self._arm_acts]),
                    ("q", data.qpos[self._arm_q]),
                    ("dq", data.qvel[self._arm_v]),
                    ("ft", self.task.wrist_sensors()),
                ):
                    self._raw["response_" + key] = [*self._raw[key][1:], last.copy()]
            for name in self._orig_methods:
                if name in self.task.__dict__:
                    del self.task.__dict__[name]
            self.task.__dict__.update(self._overrides)
            self.task.substep_observer = self._saved_observer
            self._active = False

    def _record_pre_frame(self) -> None:
        t = self.task
        self.sim_time.append(float(t.data.time))
        self.qpos.append(t.data.qpos.copy())
        self.qvel.append(t.data.qvel.copy())
        self.ctrl.append(t.data.ctrl.copy())
        self.eq_active.append(t.data.eq_active.astype(np.uint8).copy())
        self._q_cmd = {s: t.arm_target(s) for s in "LR"}
        self._grip_cmd = t.finger_closed + t.grip_target * (
            t.finger_open - t.finger_closed
        )
        self.q_cmd_L.append(self._q_cmd["L"].copy())
        self.q_cmd_R.append(self._q_cmd["R"].copy())
        self.grip_cmd.append(self._grip_cmd.copy())
        self.base_cmd_se2.append(self._base_cmd.copy())

        p_l = t.data.site_xpos[t.tcp_site["L"]].copy()
        R_l = t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3).copy()
        p_r = t.data.site_xpos[t.tcp_site["R"]].copy()
        R_r = t.data.site_xmat[t.tcp_site["R"]].reshape(3, 3).copy()
        self.tcp_pos_L.append(p_l)
        self.tcp_rot_L.append(R_l)
        self.tcp_pos_R.append(p_r)
        self.tcp_rot_R.append(R_r)

        self.wrench_L.append(self._last_50hz_wrench["L"].copy())
        self.wrench_R.append(self._last_50hz_wrench["R"].copy())

        for side, dest in (("L", self.proprio_se2_L), ("R", self.proprio_se2_R)):
            dq_rec = t.data.qpos[t.arm_qadr[side]] - self._prev_q[side]
            prop = t.extract_se2_tool_proprio(
                side=side,
                last_cmd_q7=self._q_cmd[side],
                dq_recent=dq_rec,
                tcp_entry=self._tcp_entry[side],
                R_entry=self._R_entry[side],
                stall_steps=self._stall_steps[side],
                prev_act6_tool=self._prev_act6[side],
            )
            dest.append(prop)

        tk_pos = t.data.xpos[t.tank_body]
        self.tank_pose_se2.append(
            np.array(
                [float(tk_pos[0]), float(tk_pos[1]), float(t.tank_yaw())],
                dtype=np.float64,
            )
        )
        self.phase_id.append(
            int(self.phase if t.skill_phase is None else t.skill_phase)
        )

    def _advance_proprio_history(self) -> None:
        t = self.task
        for side in ("L", "R"):
            p_cur = t.data.site_xpos[t.tcp_site[side]].copy()
            R_cur = t.data.site_xmat[t.tcp_site[side]].reshape(3, 3).copy()
            R_prev = self._prev_tcp_rot[side]
            dp = R_prev.T @ (p_cur - self._prev_tcp_pos[side])
            dr = _rotmat_to_rotvec(R_prev.T @ R_cur)
            self._prev_act6[side] = np.concatenate([dp, dr])
            f_mag = float(np.linalg.norm(t._filtered_wrench[side][:3]))
            if float(np.linalg.norm(dp)) < 1e-3 and f_mag > 5.0:
                self._stall_steps[side] += 1
            else:
                self._stall_steps[side] = 0
            self._prev_q[side] = t.data.qpos[t.arm_qadr[side]].copy()
            self._prev_tcp_pos[side] = p_cur
            self._prev_tcp_rot[side] = R_cur

    def to_tape(self, meta: TapeMetadata, init_state_bytes: bytes) -> PhysicsTape:
        t = self.task
        n = len(self.sim_time)
        if n == 0:
            return _make_empty_tape(t, meta, init_state_bytes)
        return PhysicsTape(
            meta=meta,
            substeps=np.minimum(10, len(self._raw["time"]) - np.arange(n) * 10),
            raw={
                **{
                    k: np.asarray(v)
                    for k, v in self._raw.items()
                    if v and (k != "policy_action" or len(v) == len(self._raw["time"]))
                },
                "step_lengths": np.asarray(self._steps),
            },
            sim_time=np.asarray(self.sim_time, dtype=np.float64),
            qpos=np.asarray(self.qpos, dtype=np.float64),
            qvel=np.asarray(self.qvel, dtype=np.float64),
            ctrl=np.asarray(self.ctrl, dtype=np.float64),
            eq_active=np.asarray(self.eq_active, dtype=np.uint8),
            q_cmd_L=np.asarray(self.q_cmd_L, dtype=np.float64),
            q_cmd_R=np.asarray(self.q_cmd_R, dtype=np.float64),
            grip_cmd=np.asarray(self.grip_cmd, dtype=np.float64),
            base_cmd_se2=np.asarray(self.base_cmd_se2, dtype=np.float64),
            tcp_pos_L=np.asarray(self.tcp_pos_L, dtype=np.float64),
            tcp_rot_L=np.asarray(self.tcp_rot_L, dtype=np.float64),
            tcp_pos_R=np.asarray(self.tcp_pos_R, dtype=np.float64),
            tcp_rot_R=np.asarray(self.tcp_rot_R, dtype=np.float64),
            wrench_L=np.asarray(self.wrench_L, dtype=np.float64),
            wrench_R=np.asarray(self.wrench_R, dtype=np.float64),
            proprio_se2_L=np.asarray(self.proprio_se2_L, dtype=np.float32),
            proprio_se2_R=np.asarray(self.proprio_se2_R, dtype=np.float32),
            tank_pose_se2=np.asarray(self.tank_pose_se2, dtype=np.float64),
            phase_id=np.asarray(self.phase_id, dtype=np.int8),
            init_state_bytes=init_state_bytes,
        )


def _make_empty_tape(
    task: TankDeflashTask, meta: TapeMetadata, init_state_bytes: bytes = b""
) -> PhysicsTape:
    m = task.model
    return PhysicsTape(
        meta=meta,
        sim_time=np.zeros((0,), dtype=np.float64),
        qpos=np.zeros((0, m.nq), dtype=np.float64),
        qvel=np.zeros((0, m.nv), dtype=np.float64),
        ctrl=np.zeros((0, m.nu), dtype=np.float64),
        eq_active=np.zeros((0, m.neq), dtype=np.uint8),
        q_cmd_L=np.zeros((0, 7), dtype=np.float64),
        q_cmd_R=np.zeros((0, 7), dtype=np.float64),
        grip_cmd=np.zeros((0, 2), dtype=np.float64),
        base_cmd_se2=np.zeros((0, 3), dtype=np.float64),
        tcp_pos_L=np.zeros((0, 3), dtype=np.float64),
        tcp_rot_L=np.zeros((0, 3, 3), dtype=np.float64),
        tcp_pos_R=np.zeros((0, 3), dtype=np.float64),
        tcp_rot_R=np.zeros((0, 3, 3), dtype=np.float64),
        wrench_L=np.zeros((0, 6), dtype=np.float64),
        wrench_R=np.zeros((0, 6), dtype=np.float64),
        proprio_se2_L=np.zeros((0, 37), dtype=np.float32),
        proprio_se2_R=np.zeros((0, 37), dtype=np.float32),
        tank_pose_se2=np.zeros((0, 3), dtype=np.float64),
        phase_id=np.zeros((0,), dtype=np.int8),
        init_state_bytes=init_state_bytes,
    )


def _min_geom_distance_scratch(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geoms_a: list[int],
    geoms_b: list[int],
    distmax: float = 0.25,
) -> float:
    best = float(distmax)
    fromto = np.zeros(6, dtype=np.float64)
    for ga in geoms_a:
        for gb in geoms_b:
            if ga == gb:
                continue
            d = float(mujoco.mj_geomDistance(model, data, ga, gb, best, fromto))
            if d < best:
                best = d
                if best < -0.005:
                    return best
    return best


def _solve_ik_scratch_se2(
    task: TankDeflashTask,
    safe: SafeMotionController,
    arm: str,
    bx: float,
    by: float,
    bw: float,
    pos_w: np.ndarray,
    rot_w: np.ndarray | None,
    q_init: np.ndarray,
    *,
    q_other: np.ndarray | None = None,
    iters: int = 80,
    rot_weight: float = 0.35,
    damping: float = 0.022,
    site_id: int | None = None,
) -> tuple[np.ndarray, float]:
    m = task.model
    d = safe._scratch
    d.qpos[:] = task.data.qpos
    d.qvel[:] = 0.0
    d.qpos[task.base_qadr[0]] = float(bx)
    d.qpos[task.base_qadr[1]] = float(by)
    if task.has_base_yaw:
        d.qpos[task.base_yaw_qadr] = float(bw)
    d.qpos[task.lifter_qadr] = task.torso_work_q
    d.qpos[task.waist_qadr] = 0.0
    other = "R" if arm == "L" else "L"
    if q_other is not None:
        d.qpos[task.arm_qadr[other]] = q_other
    for s in ("L", "R"):
        d.qpos[task.finger_qadr[s]] = float(task.finger_open)

    qadr = task.arm_qadr[arm]
    dadr = task.arm_dofadr[arm]
    lo, hi = task.arm_limits[arm]
    sid = task.tcp_site[arm] if site_id is None else int(site_id)
    q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), lo, hi)
    q_bias = q.copy()
    jp = safe._jp_buf
    jr = safe._jr_buf
    tgt_p = np.asarray(pos_w, dtype=np.float64)

    for _ in range(iters):
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        ep = tgt_p - d.site_xpos[sid]
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        Jp = jp[:, dadr]
        if rot_w is not None:
            R_cur = d.site_xmat[sid].reshape(3, 3)
            er = _rotmat_to_rotvec(rot_w @ R_cur.T)
            J = np.vstack([Jp, rot_weight * jr[:, dadr]])
            e = np.concatenate([ep, rot_weight * er])
        else:
            er = np.zeros(3, dtype=np.float64)
            J = Jp
            e = ep
        if float(np.linalg.norm(ep)) < 0.0012 and (
            rot_w is None or float(np.linalg.norm(er)) < 0.018
        ):
            break
        A = J.T @ J + (damping * damping) * np.eye(7)
        J_pinv = np.linalg.solve(A, J.T)
        dq = J_pinv @ e + 0.04 * (np.eye(7) - J_pinv @ J) @ (q_bias - q)
        q = np.clip(q + np.clip(dq, -0.25, 0.25), lo, hi)

    d.qpos[qadr] = q
    mujoco.mj_kinematics(m, d)
    return q, float(np.linalg.norm(tgt_p - d.site_xpos[sid]))


def _build_obstacle_geoms(task: TankDeflashTask) -> dict[str, Any]:
    m = task.model
    tank_g = sorted(int(g) for g in task.tank_geom_ids if m.geom_contype[g] != 0)
    env_g = sorted(
        int(g)
        for g in (set(task.table_geom_ids) | set(task.conveyor_geom_ids))
        if m.geom_contype[g] != 0
    )
    body_g = sorted(int(g) for g in task.body_non_arm_geom_ids if m.geom_contype[g] != 0)
    arm_g = {
        s: sorted(int(g) for g in task.arm_all_geom_ids[s] if m.geom_contype[g] != 0)
        for s in ("L", "R")
    }
    hand_g = {
        s: sorted(int(g) for g in task.hand_geom_ids[s] if m.geom_contype[g] != 0)
        for s in ("L", "R")
    }
    robot_g = set(body_g) | set(arm_g["L"]) | set(arm_g["R"])
    return {
        "tank": tank_g,
        "env": env_g,
        "body": body_g,
        "arm": arm_g,
        "hand": hand_g,
        "robot": robot_g,
    }


def _has_robot_self_contact(model: mujoco.MjModel, data: mujoco.MjData, robot_geoms: set[int]) -> bool:
    mujoco.mj_collision(model, data)
    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        if float(c.dist) > 0.005:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 >= 0 and g2 >= 0 and g1 in robot_geoms and g2 in robot_geoms:
            return True
    return False


def _compute_high_park_q(
    task: TankDeflashTask,
    safe: SafeMotionController,
    side: str,
    bx: float,
    by: float,
    bw: float,
) -> np.ndarray:
    c, s = math.cos(bw), math.sin(bw)
    lat = 0.40 if side == "L" else -0.40
    p_hi = np.array(
        [bx + c * 0.34 - s * lat, by + s * 0.34 + c * lat, float(task.layout["table_height"]) + 0.44],
        dtype=np.float64,
    )
    q_hi, err = _solve_ik_scratch_se2(
        task, safe, side, bx, by, bw, p_hi, None, task.home_q[side], iters=55, rot_weight=0.0
    )
    if err > 0.08:
        return task.home_q[side].copy()
    return q_hi


def find_se2_grasp_station(
    task: TankDeflashTask,
    safe: SafeMotionController,
    bounds: WorkspaceBounds,
    candidate_sides: tuple[str, ...] = ("neg_y", "pos_y"),
) -> dict[str, Any] | None:
    """Search South and West corridors across both flash sides and arms for a collision-free grasp."""
    tk_pose = TankPoseSE2.from_task(task)
    obs = _build_obstacle_geoms(task)
    tz = float(task.layout["table_height"])
    d = safe._scratch
    m = task.model

    best: dict[str, Any] | None = None
    best_score = -1e9

    for side in candidate_sides:
        if side not in task.flex_sides:
            continue
        loc_out = (0.0, -1.0) if side == "neg_y" else (0.0, 1.0)
        out_w = tk_pose.to_world_dir(loc_out)
        corridors: list[str] = []
        if float(out_w[1]) < -0.25:
            corridors.append("south")
        if float(out_w[0]) < -0.25:
            corridors.append("west")
        if not corridors:
            continue

        fmeta = task.flex_sides[side]
        nu, nv = int(fmeta["nu"]), int(fmeta["nv"])
        vn = task.flex_vertices_world(side).reshape(nv, nu, 3)
        cand_cols = (15, 13, 17, 19, 11) if side == "neg_y" else (10, 8, 12, 6, 14)
        cand_cols = tuple(c for c in cand_cols if 1 <= c <= nu - 2)

        for corridor in corridors:
            xb = bounds.south_base_x if corridor == "south" else bounds.west_base_x
            yb = bounds.south_base_y if corridor == "south" else bounds.west_base_y
            yaw_lim = (50.0, 135.0) if corridor == "south" else (-40.0, 45.0)

            for col in cand_cols:
                p5 = vn[5, col].copy()
                p6 = vn[6, col].copy()
                if float(p6[2]) < tz + 0.04:
                    continue
                cx = float(np.clip(float(p6[0]), xb[0], xb[1]))
                cy = float(np.clip(float(p6[1]), yb[0], yb[1]))
                if float(math.hypot(float(p6[0]) - cx, float(p6[1]) - cy)) > 0.90:
                    continue

                z_in = p5 - p6
                z_norm = float(np.linalg.norm(z_in))
                if z_norm < 1e-5:
                    continue
                z_in /= z_norm
                du = vn[5, col + 1] - vn[5, col - 1]
                n_sheet = np.cross(du, z_in)
                if float(n_sheet[2]) < 0.0:
                    n_sheet = -n_sheet
                n_norm = float(np.linalg.norm(n_sheet))
                if n_norm < 1e-5:
                    n_sheet = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                else:
                    n_sheet /= n_norm
                rot_tgt = tool_rot(z_in, n_sheet)

                p_lb = p6 + z_in * 0.030
                p_lp = p6 - z_in * 0.085
                p_lh = p_lp - z_in * 0.04 + np.array([0.0, 0.0, 0.11], dtype=np.float64)
                p_lh[2] = max(float(p_lh[2]), tz + 0.28)
                if float(p_lb[2]) < tz + 0.04 or float(p_lp[2]) < tz + 0.04:
                    continue

                raw_bases: list[tuple[float, float, float]] = []
                if corridor == "south" and side == "neg_y":
                    raw_bases.append(
                        transform_nominal_base_se2(
                            tk_pose, NOMINAL_PHASE1_POSE, (0.94, -1.36, 108.0), bounds, "south",
                            yaw_bounds_deg=yaw_lim,
                        )
                    )
                elif corridor == "west" and side == "pos_y":
                    raw_bases.append(
                        transform_nominal_base_se2(
                            tk_pose, NOMINAL_PHASE3_POSE, (-0.10, -0.10, 16.0), bounds, "west",
                            yaw_bounds_deg=yaw_lim,
                        )
                    )

                out_ang = math.atan2(float(out_w[1]), float(out_w[0]))
                for r_dist in (0.56, 0.66, 0.76, 0.84):
                    for d_ang_deg in (0.0, -18.0, 18.0):
                        ang = out_ang + math.radians(d_ang_deg)
                        bx_c = float(np.clip(float(p6[0]) + r_dist * math.cos(ang), xb[0], xb[1]))
                        by_c = float(np.clip(float(p6[1]) + r_dist * math.sin(ang), yb[0], yb[1]))
                        face_deg = wrap_angle_deg(math.degrees(math.atan2(float(p6[1]) - by_c, float(p6[0]) - bx_c)))
                        for yaw_off in (-10.0, 10.0):
                            bw_deg = float(np.clip(face_deg + yaw_off, yaw_lim[0], yaw_lim[1]))
                            raw_bases.append((bx_c, by_c, math.radians(bw_deg)))

                seen_keys: set[tuple[int, int, int]] = set()
                bases: list[tuple[float, float, float]] = []
                for bx_c, by_c, bw_c in raw_bases:
                    key = (int(round(bx_c * 20.0)), int(round(by_c * 20.0)), int(round(math.degrees(bw_c) / 10.0)))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        bases.append((bx_c, by_c, bw_c))

                for bx_c, by_c, bw_c in bases:
                    dist_base = math.hypot(float(p6[0]) - bx_c, float(p6[1]) - by_c)
                    if dist_base < 0.42 or dist_base > 0.92:
                        continue

                    d.qpos[:] = task.data.qpos
                    d.qpos[task.base_qadr[0]] = bx_c
                    d.qpos[task.base_qadr[1]] = by_c
                    if task.has_base_yaw:
                        d.qpos[task.base_yaw_qadr] = bw_c
                    d.qpos[task.lifter_qadr] = task.torso_work_q
                    d.qpos[task.waist_qadr] = 0.0
                    mujoco.mj_kinematics(m, d)
                    body_clr = _min_geom_distance_scratch(
                        m, d, obs["body"], obs["env"] + obs["tank"], distmax=0.15
                    )
                    if body_clr < 0.022:
                        continue

                    q_parks = {
                        s: _compute_high_park_q(task, safe, s, bx_c, by_c, bw_c)
                        for s in ("L", "R")
                    }

                    for arm in ("L", "R"):
                        other = "R" if arm == "L" else "L"
                        q_park_o = q_parks[other]

                        q_lb, err_lb = _solve_ik_scratch_se2(
                            task, safe, arm, bx_c, by_c, bw_c, p_lb, rot_tgt,
                            task.ergo_seed[arm], q_other=q_park_o, iters=95, rot_weight=0.35,
                        )
                        if err_lb > 0.010:
                            continue
                        q_lp, err_lp = _solve_ik_scratch_se2(
                            task, safe, arm, bx_c, by_c, bw_c, p_lp, rot_tgt,
                            q_lb, q_other=q_park_o, iters=75, rot_weight=0.30,
                        )
                        if err_lp > 0.015:
                            continue
                        q_lh, err_lh = _solve_ik_scratch_se2(
                            task, safe, arm, bx_c, by_c, bw_c, p_lh, rot_tgt,
                            q_lp, q_other=q_park_o, iters=70, rot_weight=0.15,
                        )
                        if err_lh > 0.025:
                            continue

                        min_clr = body_clr
                        clear_ok = True
                        check_qs = (
                            (q_lh, 0.022, 0.018, float(task.finger_open)),
                            (0.5 * (q_lh + q_lp), 0.020, 0.016, float(task.finger_open)),
                            (q_lp, 0.022, 0.015, float(task.finger_open)),
                            (0.5 * (q_lp + q_lb), 0.024, 0.012, float(task.finger_open)),
                            (q_lb, 0.028, 0.010, float(task.finger_open)),
                            (q_lb, 0.026, 0.010, 0.0),
                        )
                        for q_chk, req_env, req_tk, g_val in check_qs:
                            d.qpos[:] = task.data.qpos
                            d.qpos[task.base_qadr[0]] = bx_c
                            d.qpos[task.base_qadr[1]] = by_c
                            if task.has_base_yaw:
                                d.qpos[task.base_yaw_qadr] = bw_c
                            d.qpos[task.lifter_qadr] = task.torso_work_q
                            d.qpos[task.waist_qadr] = 0.0
                            d.qpos[task.arm_qadr[arm]] = q_chk
                            d.qpos[task.arm_qadr[other]] = q_park_o
                            d.qpos[task.finger_qadr[arm]] = g_val
                            d.qpos[task.finger_qadr[other]] = float(task.finger_open)
                            mujoco.mj_kinematics(m, d)

                            if _has_robot_self_contact(m, d, obs["robot"]):
                                clear_ok = False
                                break
                            d_body = _min_geom_distance_scratch(
                                m, d, obs["hand"][arm], obs["body"], distmax=0.15
                            )
                            if d_body < 0.020:
                                clear_ok = False
                                break
                            d_env = _min_geom_distance_scratch(
                                m, d, obs["arm"][arm] + obs["arm"][other], obs["env"], distmax=0.15
                            )
                            if d_env < req_env:
                                clear_ok = False
                                break
                            d_tk = _min_geom_distance_scratch(
                                m, d, obs["arm"][arm] + obs["arm"][other], obs["tank"], distmax=0.15
                            )
                            if d_tk < req_tk:
                                clear_ok = False
                                break
                            d_self = _min_geom_distance_scratch(
                                m, d, obs["arm"][arm], obs["arm"][other], distmax=0.15
                            )
                            if d_self < 0.025:
                                clear_ok = False
                                break
                            min_clr = min(min_clr, d_body, d_env, d_tk, d_self)

                        if not clear_ok:
                            continue

                        lo_a, hi_a = task.arm_limits[arm]
                        margin_lim = float(np.min(np.minimum(q_lb - lo_a, hi_a - q_lb)))
                        score = (
                            10.0 * min(min_clr, 0.06)
                            - 30.0 * (err_lb + err_lp)
                            + 0.3 * min(margin_lim, 0.4)
                            + (0.04 if corridor == "south" else 0.0)
                        )
                        if score > best_score:
                            best_score = score
                            best = {
                                "side": side,
                                "col": int(col),
                                "arm": arm,
                                "other_arm": other,
                                "corridor": corridor,
                                "bx": float(bx_c),
                                "by": float(by_c),
                                "bw": float(bw_c),
                                "rot_target": rot_tgt.copy(),
                                "p_lb": p_lb.copy(),
                                "p_lp": p_lp.copy(),
                                "p_lh": p_lh.copy(),
                                "q_lb": q_lb.copy(),
                                "q_lp": q_lp.copy(),
                                "q_lh": q_lh.copy(),
                                "q_park_L": q_parks["L"].copy(),
                                "q_park_R": q_parks["R"].copy(),
                                "out_dir": np.array([float(out_w[0]), float(out_w[1])], dtype=np.float64),
                                "min_clearance": float(min_clr),
                                "ik_err_lb": float(err_lb),
                                "score": float(score),
                            }
                if best is not None and best["min_clearance"] >= 0.028 and best["ik_err_lb"] <= 0.004:
                    return best

    return best


def _place_robot_at_station(
    task: TankDeflashTask,
    bx: float,
    by: float,
    bw: float,
    q_l: np.ndarray,
    q_r: np.ndarray,
    *,
    reset_metrics: bool = True,
) -> None:
    task.data.qpos[task.base_qadr[0]] = float(bx)
    task.data.qpos[task.base_qadr[1]] = float(by)
    if task.has_base_yaw:
        task.data.qpos[task.base_yaw_qadr] = float(bw)
    task.data.qpos[task.lifter_qadr] = task.torso_work_q
    task.data.qpos[task.waist_qadr] = 0.0
    task.data.qpos[task.arm_qadr["L"]] = q_l
    task.data.qpos[task.arm_qadr["R"]] = q_r
    task.data.qpos[task.finger_qadr["L"]] = float(task.finger_open)
    task.data.qpos[task.finger_qadr["R"]] = float(task.finger_open)
    task.data.qvel[: task.model.nv] = 0.0
    mujoco.mj_forward(task.model, task.data)

    task.set_base_se2(bx, by, bw)
    task.set_torso(task.torso_work_q, 0.0)
    task.set_arm("L", q_l)
    task.set_arm("R", q_r)
    task.set_gripper("L", float(task.finger_open), slam_guard=False)
    task.set_gripper("R", float(task.finger_open), slam_guard=False)
    if task.mit:
        task.mit.reset()
    for _ in range(3):
        task.set_arm("L", q_l)
        task.set_arm("R", q_r)
        task.step(SUBSTEPS_PER_TAPE_STEP)

    if reset_metrics:
        task._filtered_wrench = {
            "L": np.zeros(6, dtype=np.float64),
            "R": np.zeros(6, dtype=np.float64),
        }
        task._filtered_tank_fn = {"L": 0.0, "R": 0.0}
        task._wb_peak_fn_step = 0.0
        task._wb_non_hand_fn_step = 0.0
        task._wb_metal_hand_fn_step = 0.0
        task._wb_conv_fn_step = 0.0
        task._wb_table_fn_step = 0.0
        task._wb_soft_top_step = False
        task._wb_tilt_deg_step = 0.0
        task._arm_torque_util_step = 0.0
        task.metrics = task._make_empty_metrics()
        task._update_metrics()


def _run_clamp_peel_sequence(
    task: TankDeflashTask,
    safe: SafeMotionController,
    rec: StepTapeRecorder,
    station: dict[str, Any],
    *,
    rng: np.random.Generator,
    perturbed: bool,
) -> dict[str, Any]:
    arm: str = station["arm"]
    other: str = station["other_arm"]
    side: str = station["side"]
    col: int = int(station["col"])
    fmeta = task.flex_sides[side]
    nu, nv = int(fmeta["nu"]), int(fmeta["nv"])
    rot_tgt: np.ndarray = station["rot_target"]
    q_other = task.data.qpos[task.arm_qadr[other]].copy()

    dx_bias = 0.0
    dy_bias = 0.0
    dz_bias = 0.0
    if perturbed:
        signs = rng.choice([-1.0, 1.0], size=3)
        dx_bias = float(signs[0] * rng.uniform(0.006, 0.010))
        dy_bias = float(signs[1] * rng.uniform(0.006, 0.010))
        dz_bias = float(signs[2] * rng.uniform(0.004, 0.008))

    rec.phase = SkillPhase.APPROACH
    q_arm, qg, clamped, clamp_fn, n1, n2 = pp.straddle_clamp_flash(
        task,
        safe,
        arm,
        side,
        col,
        nu,
        nv,
        rot_tgt,
        q_init=station["q_lb"],
        dx_bias=dx_bias,
        dy_bias=dy_bias,
        dz_bias=dz_bias,
        axial_bite_depth=0.030,
        p_hover=station["p_lh"],
        target_fn=165.0,
        max_fn=190.0,
        min_verts_per_jaw=2,
        policy_decimation=20,
        max_retries=1,
        press_cb=lambda: task.set_arm(other, q_other),
    )

    broken_before = int(task.metrics.broken)
    bend_before = float(task.flex_bend_deviation(side))
    peak_peel_f = 0.0
    peel_disp_m = 0.0

    if len(rec.sim_time) % 2 == 1:
        task.set_arm(arm, q_arm)
        task.set_arm(other, q_other)
        task.set_gripper(arm, qg, slam_guard=False)
        task.step(SUBSTEPS_PER_TAPE_STEP)

    if clamped and clamp_fn >= 60.0:
        rec.phase = SkillPhase.PEEL
        p_start = task.data.site_xpos[task.tcp_site[arm]].copy()
        out_xy = station["out_dir"]
        dir_peel = np.array([0.55 * float(out_xy[0]), 0.55 * float(out_xy[1]), 0.835], dtype=np.float64)
        dir_peel /= max(float(np.linalg.norm(dir_peel)), 1e-6)
        u = 0.0
        vs_prev = 0.0
        n_nom = 16.0
        peel_dist = 0.22
        f_cap = 50.0 if task.episode_thermal_state == "warm" else 54.0

        for _ in range(18):
            f_m = float(np.linalg.norm(task._filtered_wrench[arm][:3]))
            if f_m > peak_peel_f:
                peak_peel_f = f_m
            vs_raw, dm_lim = pp.smooth_admittance_step(
                f_m=f_m,
                f_soft=28.0,
                f_cap=f_cap,
                v_hi=0.55,
                dm_fast=0.020,
                dm_min=0.005,
                dm_retreat_max=0.012,
            )
            if float(task._wb_tilt_deg_step) > 1.7:
                vs_raw = min(vs_raw, -0.15)
                dm_lim = min(dm_lim, 0.0065)
            if f_m > 60.0:
                vs_raw = min(vs_raw, -0.22)
                dm_lim = min(dm_lim, 0.0075)
            vs = min(vs_raw, vs_prev + 0.12)
            vs_prev = vs
            u = float(np.clip(u + vs / n_nom, 0.0, 1.0))

            p_cmd = p_start + dir_peel * (peel_dist * u)
            q_sol, _ = safe.solve_ik_current_se2(arm, p_cmd, None, q_arm, iters=30, rot_weight=0.0)
            q_arm = q_arm + np.clip(q_sol - q_arm, -dm_lim, dm_lim)
            qg = safe.reg_gripper_force_v2(arm, side, qg, peel_cap=True)
            for _ in range(2):
                task.set_arm(arm, q_arm)
                task.set_arm(other, q_other)
                task.set_gripper(arm, qg, slam_guard=False)
                task.step(SUBSTEPS_PER_TAPE_STEP)
                f_now = float(np.linalg.norm(task._filtered_wrench[arm][:3]))
                if f_now > peak_peel_f:
                    peak_peel_f = f_now

            cur_disp = float(np.linalg.norm(task.data.site_xpos[task.tcp_site[arm]] - p_start))
            if cur_disp > peel_disp_m:
                peel_disp_m = cur_disp
            if task.flash_clamp_detail(arm, side)[1] < 10.0:
                break

    rec.phase = SkillPhase.RETREAT
    g_cur = float(np.mean(task.gripper_qpos(arm)))
    g_open = float(task.finger_open)
    for k_rel in range(1, 4):
        g_cmd = g_cur + (g_open - g_cur) * (k_rel / 3.0)
        for _ in range(2):
            task.set_arm(arm, q_arm)
            task.set_arm(other, q_other)
            task.set_gripper(arm, g_cmd, slam_guard=False)
            task.step(SUBSTEPS_PER_TAPE_STEP)

    p_now = task.data.site_xpos[task.tcp_site[arm]].copy()
    p_up = p_now + np.array([0.0, 0.0, 0.08], dtype=np.float64)
    q_up, _ = safe.solve_ik_current_se2(arm, p_up, None, q_arm, iters=45, rot_weight=0.0)
    q0 = q_arm.copy()
    for k_up in range(1, 5):
        q_arm = q0 + (q_up - q0) * _q5(k_up / 4.0)
        for _ in range(2):
            task.set_arm(arm, q_arm)
            task.set_arm(other, q_other)
            task.set_gripper(arm, g_open, slam_guard=False)
            task.step(SUBSTEPS_PER_TAPE_STEP)

    broken_delta = int(task.metrics.broken) - broken_before
    bend_delta = float(task.flex_bend_deviation(side)) - bend_before
    return {
        "clamped": bool(clamped),
        "clamp_fn": round(float(clamp_fn), 2),
        "clamp_n1": int(n1),
        "clamp_n2": int(n2),
        "peak_peel_force_n": round(float(peak_peel_f), 2),
        "peel_disp_m": round(float(peel_disp_m), 4),
        "broken_delta": int(broken_delta),
        "bend_delta_m": round(float(bend_delta), 4),
    }


def _plan_safe_funnel_stroke(
    task: TankDeflashTask,
    safe: SafeMotionController,
    bounds: WorkspaceBounds,
    stroke_index: int = 0,
) -> dict[str, Any] | None:
    tk_pose = TankPoseSE2.from_task(task)
    target_box = PHASE3_PREIMAGE if PHASE1_PREIMAGE.contains(tk_pose) else PHASE1_PREIMAGE
    plan = plan_funnel_stroke(
        tk_pose,
        target_box,
        bounds,
        thermal_state=task.episode_thermal_state,
        adhesion_level=str(task.cfg.adhesion_level),
        stroke_index=stroke_index,
    )
    if plan is None:
        return None

    p_hit = np.asarray(plan.p_hit_xy, dtype=np.float64)
    d_push = np.asarray(plan.push_or_drag_dir_xy, dtype=np.float64)
    n_in = np.asarray(plan.normal_dir_xy, dtype=np.float64)
    bx, by, bw = float(plan.bx), float(plan.by), float(plan.bw)
    arm = str(plan.arm)
    bx_bnds = plan.base_x_bounds
    by_bnds = plan.base_y_bounds

    if float(n_in[0]) < 0.30:
        pts_w, norms_w = safe.env.contour_with_inward_normals_world()
        tgt_xy = np.array([target_box.x_target, target_box.y_target], dtype=np.float64)
        vec_tgt = tgt_xy - tk_pose.xy
        v_norm = float(np.linalg.norm(vec_tgt))
        des_dir = vec_tgt / v_norm if v_norm > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)

        best_i = -1
        best_sc = -1e9
        for i in range(len(pts_w)):
            if float(norms_w[i, 0]) < 0.40:
                continue
            sc = float(np.dot(norms_w[i], des_dir)) - 0.5 * float(pts_w[i, 0])
            if sc > best_sc:
                best_sc = sc
                best_i = i
        if best_i < 0:
            return None
        p_hit = pts_w[best_i].copy()
        n_in = norms_w[best_i].copy()
        d_push = n_in.copy()
        bx = float(np.clip(float(p_hit[0]) - 0.62, bounds.west_base_x[0], bounds.west_base_x[1]))
        by = float(np.clip(float(p_hit[1]) + 0.16, bounds.west_base_y[0], bounds.west_base_y[1]))
        bw = float(np.deg2rad(14.0))
        arm = "R"
        bx_bnds = bounds.west_base_x
        by_bnds = bounds.west_base_y

    if math.hypot(float(p_hit[0]) - bx, float(p_hit[1]) - by) > 0.92:
        return None

    return {
        "arm": arm,
        "bx": bx,
        "by": by,
        "bw": bw,
        "p_hit": p_hit,
        "d_push": d_push,
        "z_world": float(plan.z_world),
        "max_steps": min(int(plan.max_steps), 95),
        "base_x_bounds": bx_bnds,
        "base_y_bounds": by_bnds,
        "stop_axis": plan.stop_axis,
        "stop_value": float(plan.stop_value),
        "target_box": target_box,
        "reason": plan.reason,
    }


def evaluate_episode_gate(
    task: TankDeflashTask,
    cfg: CollectionConfig,
    skill_info: dict[str, Any],
) -> tuple[bool, str]:
    """Strict safety and skill-specific acceptance gate."""
    m = task.metrics
    failures = dict.fromkeys((*m.first_failures_s, *task.safety_failures()))
    if m.peak_single_arm_force_n > cfg.max_single_arm_force_n:
        failures["wrist"] = None
    if m.max_tank_tilt_deg > cfg.max_tank_tilt_deg:
        failures["tilt"] = None
    if cfg.skill in STATION_SKILLS:
        if not skill_info.get("success"):
            failures.update(
                dict.fromkeys(skill_info.get("failures_s") or ["missing_outcome"])
            )
        return not failures, ",".join(failures)
    if failures:
        return False, ",".join(failures)
    if cfg.skill == SkillId.CLAMP_PEEL:
        if not bool(skill_info.get("clamped", False)):
            return False, "clamp_failed"
        if float(skill_info.get("clamp_fn", 0.0)) < 60.0:
            return False, f"low_clamp_force({skill_info.get('clamp_fn', 0.0):.1f}N)"
        peel_ok = (
            int(skill_info.get("broken_delta", 0)) > 0
            or float(skill_info.get("peak_peel_force_n", 0.0)) >= 12.0
            or float(skill_info.get("peel_disp_m", 0.0)) >= 0.05
        )
        if not peel_ok:
            return False, "no_peel_progress"
        return True, ""

    if cfg.skill == SkillId.FUNNEL_ALIGN:
        shift_m = float(skill_info.get("tank_shift_m", 0.0))
        yaw_d = abs(float(skill_info.get("tank_yaw_delta_deg", 0.0)))
        if bool(skill_info.get("aborted", False)):
            return False, "funnel_aborted"
        if shift_m < 0.015 and yaw_d < 3.0 and not bool(skill_info.get("exposed_after", False)):
            return False, "no_funnel_progress"
        return True, ""

    if int(m.total) <= 0 or int(m.broken) != int(m.total):
        return False, f"incomplete_peel({int(m.broken)}/{int(m.total)})"
    if int(m.broken_neg_y) != int(m.total_neg_y):
        return False, f"incomplete_neg_y({int(m.broken_neg_y)}/{int(m.total_neg_y)})"
    if int(m.broken_pos_y) != int(m.total_pos_y):
        return False, f"incomplete_pos_y({int(m.broken_pos_y)}/{int(m.total_pos_y)})"
    if int(m.clips_broken) < 3:
        return False, f"incomplete_clips({int(m.clips_broken)}/3)"
    if int(m.ear_neck_broken) != 0:
        return False, f"ear_neck_broken({int(m.ear_neck_broken)})"
    if not (bool(m.conveyor_deposited_neg_y) and bool(m.conveyor_deposited_pos_y)):
        return (
            False,
            "conveyor_drop_missing("
            f"neg={int(bool(m.conveyor_deposited_neg_y))},"
            f"pos={int(bool(m.conveyor_deposited_pos_y))})",
        )
    if int(m.soft_top_hits) > 0:
        return False, f"soft_top_hits({int(m.soft_top_hits)})"
    if int(m.robot_conveyor_contacts) > 0:
        return False, f"robot_conveyor_contacts({int(m.robot_conveyor_contacts)})"
    if int(m.detached_flash_tank_contacts) > 0:
        return False, f"detached_flash_tank_contacts({int(m.detached_flash_tank_contacts)})"
    if not bool(m.rail_moment_safe):
        return False, f"rail_moment_unsafe({float(m.peak_rail_pitch_moment_nm):.2f}Nm)"
    if not bool(m.tank_dent_safe):
        return False, f"tank_dent_unsafe({float(m.peak_tank_pressure_kpa):.1f}kPa)"
    if bool(m.attachment_active):
        return False, "attachment_active"
    if bool(getattr(m, "pos_y_sheet_torn", False)):
        return False, "pos_y_sheet_torn"
    if not bool(m.success):
        return False, "task_metrics_success_false"
    return True, ""


def _snapshot_metrics_dict(task: TankDeflashTask, extra: dict[str, Any]) -> dict[str, Any]:
    m = task.metrics
    out: dict[str, Any] = {
        "first_failures_s": dict(m.first_failures_s),
        "events": list(task.stage_events),
        "controller_mode": task.cfg.controller_mode,
        "arrival": task.arrival,
        "camera_flash_peak_n": dict(m.camera_flash_peak_n),
        "table_friction": float(task.model.geom("table_top").friction[0]),
        "node_break_n": float(task.episode_node_break),
        "whole_body_peak_tank_force_n": float(m.whole_body_peak_tank_force_n),
        "peak_rail_roll_moment_nm": float(m.peak_rail_roll_moment_nm),
        "peak_tank_pressure_kpa": float(m.peak_tank_pressure_kpa),
        "clamped_break_ratio_neg_y": float(m.clamped_break_ratio_neg_y),
        "clamped_break_ratio_pos_y": float(m.clamped_break_ratio_pos_y),
        "pos_y_sheet_tear_impulse_ns": float(m.pos_y_sheet_tear_impulse_ns),
        "pos_y_max_clamp_span_m": float(m.pos_y_max_clamp_span_m),
        "mit": None
        if not task.mit
        else {
            "kp": task.mit.kp.tolist(),
            "kd": task.mit.kd.tolist(),
            "feedforward": "scaled_model_bias",
            "params": asdict(task.mit.params),
            "limits": task.model.actuator_ctrlrange[task.mit.b.arm_act_id].tolist(),
            "tare": task.ft_tare.tolist(),
        },
        "broken": int(m.broken),
        "total": int(m.total),
        "broken_neg_y": int(m.broken_neg_y),
        "broken_pos_y": int(m.broken_pos_y),
        "clips_broken": int(m.clips_broken),
        "peak_single_arm_force_n": round(float(m.peak_single_arm_force_n), 3),
        "max_tank_tilt_deg": round(float(m.max_tank_tilt_deg), 3),
        "non_hand_tank_contacts": int(m.non_hand_tank_contacts),
        "non_pad_metal_tank_contacts": int(m.non_pad_metal_tank_contacts),
        "robot_table_contacts": int(m.robot_table_contacts),
        "robot_conveyor_contacts": int(m.robot_conveyor_contacts),
        "ear_premature_break": bool(m.ear_premature_break),
        "ear_broken_seam": int(m.ear_broken_seam),
        "ear_neck_broken": int(m.ear_neck_broken),
        "conveyor_deposited_neg_y": bool(m.conveyor_deposited_neg_y),
        "conveyor_deposited_pos_y": bool(m.conveyor_deposited_pos_y),
        "soft_top_hits": int(m.soft_top_hits),
        "detached_flash_tank_contacts": int(m.detached_flash_tank_contacts),
        "peak_press_hold_force": round(float(m.peak_press_hold_force), 3),
        "rail_moment_safe": bool(m.rail_moment_safe),
        "tank_dent_safe": bool(m.tank_dent_safe),
        "pos_y_sheet_torn": bool(getattr(m, "pos_y_sheet_torn", False)),
        "task_success": bool(m.success),
        "peak_clamp_force": round(float(m.peak_clamp_force), 2),
        "peak_rail_pitch_moment_nm": round(float(m.peak_rail_pitch_moment_nm), 3),
        "cycle_time_s": round(float(m.cycle_time_s), 3),
    }
    out.update(extra)
    return out


def _build_spawn_spec(cfg: CollectionConfig) -> TankSpawnSpec:
    kwargs: dict[str, Any] = {"mode": cfg.spawn_mode}
    if cfg.chute_dx_range_m is not None:
        kwargs["chute_dx_range_m"] = cfg.chute_dx_range_m
    if cfg.chute_ds_range_m is not None:
        kwargs["chute_ds_range_m"] = cfg.chute_ds_range_m
    if cfg.chute_dyaw_range_deg is not None:
        kwargs["chute_dyaw_range_deg"] = cfg.chute_dyaw_range_deg
    if cfg.tank_x_range_m is not None:
        kwargs["x_range"] = cfg.tank_x_range_m
    if cfg.tank_y_range_m is not None:
        kwargs["y_range"] = cfg.tank_y_range_m
    if cfg.tank_yaw_range_deg is not None:
        kwargs["yaw_range_deg"] = cfg.tank_yaw_range_deg
    return TankSpawnSpec(**kwargs)


def _run_demo_phase2_rotate(demo: Any, thermal_state: str) -> dict[str, Any]:
    """Run the closed-loop PHASE3_PREIMAGE CCW rotation, R high-tuck, and SW corridor transit."""
    task = demo.task
    strokes_p2 = 0
    for k_p2 in range(3):
        p_cur_tk = TankPoseSE2.from_task(task)
        plan_p2 = plan_funnel_stroke(
            p_cur_tk,
            PHASE3_PREIMAGE,
            demo.bounds,
            thermal_state=thermal_state,
            adhesion_level=str(task.cfg.adhesion_level),
            stroke_index=k_p2,
        )
        if plan_p2 is None or plan_p2.mode != "normal_push":
            break
        if task.is_lpg300_latest and k_p2 >= 1 and float(np.rad2deg(task.tank_yaw())) >= 52.5:
            break
        strokes_p2 += 1
        R_tk_p2 = task.tank_rotmat()
        low_yaw_p2 = bool(task.is_lpg300_latest and p_cur_tk.yaw_deg < 5.0)
        if (
            plan_p2.stop_axis == "yaw_ccw"
            and task.is_lpg300_latest
            and (thermal_state == "cooled" or low_yaw_p2)
        ):
            y_loc_p2c = -0.32 if low_yaw_p2 else -0.25
            p_hit_3d = (
                task.data.xpos[task.tank_body] + R_tk_p2 @ np.array([-0.235, y_loc_p2c, 0.144])
            )[:2]
        else:
            p_hit_3d = (
                task.data.xpos[task.tank_body] + R_tk_p2 @ np.array([-0.235, plan_p2.y_loc, 0.144])
            )[:2]
            if (
                plan_p2.stop_axis == "yaw_ccw"
                and task.is_lpg300_latest
                and float(p_hit_3d[1]) < -0.62
            ):
                y_loc_safe = max(float(plan_p2.y_loc), -0.15)
                p_hit_3d = (
                    task.data.xpos[task.tank_body] + R_tk_p2 @ np.array([-0.235, y_loc_safe, 0.144])
                )[:2]
        is_adh_p2 = str(task.cfg.adhesion_level).lower() != "off"
        push_dir_p2 = plan_p2.push_or_drag_dir_xy
        if plan_p2.stop_axis == "yaw_ccw" and task.is_lpg300_latest:
            if float(task.base_xy()[1]) > -0.95:
                demo.safe.nav_se2_segment(
                    -0.22,
                    -1.16,
                    0.0,
                    speed_mps=1.70,
                    yaw_rps=2.30,
                    max_acc_mps2=3.6,
                    record_every=3,
                )
            bx_p2 = float(
                np.clip(
                    float(p_hit_3d[0])
                    - (0.39 if low_yaw_p2 else (0.34 if thermal_state == "cooled" else 0.28)),
                    0.06 if (thermal_state == "cooled" or low_yaw_p2) else 0.10,
                    1.15,
                )
            )
            by_p2 = -1.24 if low_yaw_p2 else -1.18
            bw_p2 = float(
                np.deg2rad(
                    92.0
                    if (low_yaw_p2 and thermal_state == "warm")
                    else (75.0 if (thermal_state == "cooled" or low_yaw_p2) else 80.0)
                )
            )
            bx_bnds = (0.05, 1.30)
            by_bnds = (
                (-1.34, -1.08) if (thermal_state == "cooled" or low_yaw_p2) else (-1.28, -1.08)
            )
            bf_p2 = (1.0, 0.0)
            stop_target_p2 = plan_p2.stop_value - (
                4.60
                if (low_yaw_p2 and thermal_state == "warm")
                else (3.60 if thermal_state == "cooled" else 3.55)
            )

            def sfn_p2(sv=stop_target_p2):
                return float(np.rad2deg(task.tank_yaw())) >= sv
        elif plan_p2.stop_axis == "yaw_ccw":
            bx_p2 = float(np.clip(float(p_hit_3d[0]) - (0.68 if is_adh_p2 else 0.62), -0.26, -0.02))
            by_p2 = float(np.clip(float(p_hit_3d[1]) + 0.18, -0.70, 0.12))
            bw_p2 = plan_p2.bw
            bx_bnds = (-0.26, -0.02)
            by_bnds = (-0.50, 0.14) if p_cur_tk.y > -0.36 else (-0.72, 0.14)
            bf_p2 = (0.65, 0.70)

            def sfn_p2(sv=plan_p2.stop_value):
                return float(np.rad2deg(task.tank_yaw())) >= sv
        elif plan_p2.stop_axis == "yaw_cw":
            bx_p2, by_p2, bw_p2 = plan_p2.bx, plan_p2.by, plan_p2.bw
            bx_bnds, by_bnds = plan_p2.base_x_bounds, plan_p2.base_y_bounds
            bf_p2 = (0.65, 0.70)

            def sfn_p2(sv=plan_p2.stop_value):
                return float(np.rad2deg(task.tank_yaw())) <= sv
        else:
            bx_p2 = float(np.clip(float(p_hit_3d[0]) - 0.64, -0.28, -0.02))
            by_p2 = float(np.clip(float(p_hit_3d[1]) + 0.16, -0.60, 0.12))
            bw_p2 = plan_p2.bw
            bx_bnds, by_bnds = plan_p2.base_x_bounds, plan_p2.base_y_bounds
            bf_p2 = (0.65, 0.70)

            def sfn_p2(sv=plan_p2.stop_value):
                return float(task.data.xpos[task.tank_body][0]) >= sv

        demo.safe._lpg300_sidewall_stroke(
            plan_p2.arm,
            bx_p2,
            by_p2,
            bw_p2,
            p_hit_3d,
            push_dir_p2,
            z_world=plan_p2.z_world
            + (0.006 if (task.is_lpg300_latest and (thermal_state == "cooled" or low_yaw_p2)) else 0.0),
            max_steps=plan_p2.max_steps
            + (
                (45 if low_yaw_p2 else (14 if thermal_state == "cooled" else 8))
                if (task.is_lpg300_latest and k_p2 == 0)
                else 0
            ),
            step_m_fast=0.0068 if task.is_lpg300_latest else 0.0065,
            step_m_med=0.0060 if task.is_lpg300_latest else 0.0058,
            wb_hi=28.0 if task.is_lpg300_latest else 31.5,
            wb_lo=23.0,
            base_follow_xy=bf_p2,
            base_x_bounds=bx_bnds,
            base_y_bounds=by_bnds,
            stop_fn=sfn_p2,
            record_every=3,
        )
    if task.is_lpg300_latest and float(task.base_xy()[1]) < -0.85:
        bx_r2, by_r2 = task.base_xy()
        bw_r2 = float(task.base_yaw())
        c_r2, s_r2 = float(np.cos(bw_r2)), float(np.sin(bw_r2))
        qr_cur2 = task.data.qpos[task.arm_qadr["R"]].copy()
        p_r2_cur = task.data.site_xpos[task.palm_site["R"]].copy()
        rot_r2_cur = task.data.site_xmat[task.palm_site["R"]].reshape(3, 3).copy()
        qr_up2, _ = demo.safe.solve_ik_current_se2(
            "R",
            p_r2_cur + np.array([0.0, 0.0, 0.26], dtype=np.float64),
            rot_r2_cur,
            qr_cur2,
            iters=60,
            rot_weight=0.35,
            site_id=task.palm_site["R"],
        )
        r2_fwd = 0.24
        r2_lat = 0.42
        qr_hi2, _ = demo.safe.solve_ik_current_se2(
            "R",
            np.array(
                [bx_r2 + c_r2 * r2_fwd + s_r2 * r2_lat, by_r2 + s_r2 * r2_fwd - c_r2 * r2_lat, 1.54]
            ),
            None,
            qr_up2,
            iters=60,
            rot_weight=0.0,
        )
        for qr_tgt2, dm_r2t in ((qr_up2, 0.038), (qr_hi2, 0.036)):
            qr_s2 = task.data.qpos[task.arm_qadr["R"]].copy()
            n_r2 = max(8, int(np.ceil(float(np.max(np.abs(qr_tgt2 - qr_s2))) / dm_r2t)))
            for k_r2t in range(1, n_r2 + 1):
                w_r2t = _q5(k_r2t / float(n_r2))
                task.set_arm("R", qr_s2 + (qr_tgt2 - qr_s2) * w_r2t)
                task.step(10)
        demo.safe.nav_se2_segment(
            -0.22,
            -1.16,
            0.0,
            speed_mps=4.00 if thermal_state == "cooled" else 3.20,
            yaw_rps=3.10 if thermal_state == "cooled" else 2.80,
            max_acc_mps2=7.2 if thermal_state == "cooled" else 6.5,
            record_every=3,
        )
    cur_d = float(np.rad2deg(task.tank_yaw()))
    return {
        "strokes": int(strokes_p2),
        "final_yaw_deg": round(cur_d, 2),
        "yaw_err_deg": round(
            float(((PHASE3_PREIMAGE.yaw_target_deg - cur_d + 180.0) % 360.0) - 180.0), 2
        ),
        "final_tank_xy": [round(float(v), 3) for v in task.data.xpos[task.tank_body][:2]],
        "broken_after": int(task.metrics.broken_neg_y + task.metrics.broken_pos_y),
    }


def _execute_full_se2_deflash_episode(
    task: TankDeflashTask,
    cfg: CollectionConfig,
    seed: int,
    thermal_state: str,
    adhesion_level: str,
) -> PhysicsTape:
    """Execute the full 2-side 54/54 deformable deflashing + dual conveyor drop cycle."""
    from feibian.tank_deflash.demo_scripted import BimanualDeformableDeflashDemo

    demo = BimanualDeformableDeflashDemo(task, record=False)
    from_chute = cfg.spawn_mode in (TankSpawnMode.CHUTE_RANDOM, TankSpawnMode.FIXED)
    zero_chute_dr = (
        cfg.spawn_mode == TankSpawnMode.CHUTE_RANDOM
        and cfg.chute_dx_range_m == (0.0, 0.0)
        and cfg.chute_ds_range_m == (0.0, 0.0)
        and cfg.chute_dyaw_range_deg == (0.0, 0.0)
    )
    spawn_spec = (
        TankSpawnSpec(mode=TankSpawnMode.FIXED) if zero_chute_dr else _build_spawn_spec(cfg)
    )
    task.reset(
        seed=int(seed),
        randomize=cfg.randomize_physics,
        thermal_state=thermal_state,
        from_chute=from_chute,
        tank_spawn=spawn_spec,
    )
    _qr_ready_s0 = np.array(
        [-0.628, -1.872, -0.829, -1.827, -1.091, -1.658, -0.363], dtype=np.float64
    )
    tz = float(task.layout["table_height"])

    if from_chute:
        task.data.qpos[task.base_qadr[0]] = -0.16
        task.data.qpos[task.base_qadr[1]] = -0.14
        task.set_base_se2(-0.16, -0.14, 0.0)
        mujoco.mj_forward(task.model, task.data)

        if task.is_lpg300 and task.has_neg_y_ear:
            nav_path = (
                (0.0, -0.16, -0.14, 0.0),
                (1.0, -0.22, -1.30, float(np.pi / 4.0)),
                (2.05, 1.08, -1.22, float(np.deg2rad(104.0))),
            )
        else:
            nav_path = (
                (0.0, -0.16, -0.14, 0.0),
                (1.1, -0.22, -1.30, float(np.pi / 4.0)),
                (2.2, 1.12, -1.20, float(np.deg2rad(108.0))),
            )

        def _interp_nav(ts: float) -> tuple[float, float, float]:
            if ts <= nav_path[0][0]:
                return nav_path[0][1:]
            for i in range(len(nav_path) - 1):
                t0, x0, y0, w0 = nav_path[i]
                t1, x1, y1, w1 = nav_path[i + 1]
                if ts <= t1:
                    a = (ts - t0) / max(t1 - t0, 1e-6)
                    s = a * a * (3.0 - 2.0 * a)
                    return x0 + (x1 - x0) * s, y0 + (y1 - y0) * s, w0 + (w1 - w0) * s
            return nav_path[-1][1:]

        _qr_home_s0 = task.home_q["R"].copy()

        def _rec_slide_nav(_idx: int) -> None:
            ts_now = float(task.data.time)
            nx, ny, nw = _interp_nav(ts_now)
            if task.is_lpg300 and task.has_neg_y_ear and nx > 0.25:
                y_fl_live = float(np.min(task.flex_vertices_world("neg_y")[:, 1]))
                if y_fl_live < -0.99:
                    ny = float(np.clip(min(ny, y_fl_live - 0.28), -1.65, ny))
            if task.is_lpg300_latest and ts_now >= 0.25:
                ar = float(np.clip((ts_now - 0.25) / 1.10, 0.0, 1.0))
                sr = ar * ar * (3.0 - 2.0 * ar)
                task.set_arm("R", _qr_home_s0 + (_qr_ready_s0 - _qr_home_s0) * sr)
            task.set_base_se2(nx, ny, nw)

        task.wait_for_tank_slide_down(max_time_s=4.5, on_step=_rec_slide_nav)
        tk0 = TankPoseSE2.from_task(task)
        tk_z = float(task.data.xpos[task.tank_body][2])
        if tk_z < tz - 0.10 or int(task.metrics.broken) > 5:
            meta_bad = TapeMetadata(
                schema_version=SCHEMA_VERSION,
                seed=int(seed),
                gripper_mode=cfg.gripper_mode,
                skill=cfg.skill.value,
                spawn_mode=cfg.spawn_mode.value,
                thermal_state=thermal_state,
                adhesion_level=adhesion_level,
                active_arm="both",
                active_side="both",
                corridor="south_west",
                initial_tank_xy=(float(tk0.x), float(tk0.y)),
                initial_tank_yaw_deg=float(tk0.yaw_deg),
                accepted=False,
                reject_reason=f"chute_slide_invalid(z={tk_z:.3f},brk={int(task.metrics.broken)})",
                perturbed_recovery=False,
                metrics=_snapshot_metrics_dict(task, {}),
            )
            return _make_empty_tape(task, meta_bad)

        if task.is_lpg300 and task.has_neg_y_ear:
            vn_s0 = task.flex_vertices_world("neg_y")
            y_flash_min = float(np.min(vn_s0[:, 1]))
            if abs(tk0.y - NOMINAL_PHASE1_POSE.y) < 0.04 and y_flash_min >= -0.995:
                demo.safe.nav_se2_segment(
                    1.08,
                    -1.22,
                    float(np.deg2rad(104.0)),
                    speed_mps=1.4,
                    yaw_rps=2.0,
                    max_acc_mps2=4.5,
                    record_every=3,
                )
            else:
                by_safe = float(np.clip(min(-1.22, y_flash_min - 0.26), -1.65, -1.22))
                bx_app = float(np.clip(1.08 + (tk0.x - NOMINAL_PHASE1_POSE.x), 0.55, 1.26))
                bw_app = float(
                    np.deg2rad(
                        np.clip(
                            104.0 + 0.4 * (tk0.yaw_deg - NOMINAL_PHASE1_POSE.yaw_deg),
                            92.0,
                            118.0,
                        )
                    )
                )
                demo.safe.nav_se2_segment(
                    bx_app,
                    by_safe,
                    bw_app,
                    speed_mps=1.50,
                    yaw_rps=2.1,
                    max_acc_mps2=4.5,
                    record_every=3,
                )
        else:
            demo.safe.nav_se2_segment(
                1.12,
                -1.20,
                float(np.deg2rad(108.0)),
                speed_mps=1.1,
                max_acc_mps2=4.0,
                record_every=3,
            )
        task.episode_yaw0 = task.tank_yaw()
        task._last_yaw = task.episode_yaw0
        task._unwrapped_yaw_delta = 0.0
        tk0 = TankPoseSE2.from_task(task)
    else:
        tk0 = TankPoseSE2.from_task(task)
        _place_robot_at_station(
            task,
            1.08,
            -1.22,
            float(np.deg2rad(104.0)),
            task.home_q["L"].copy(),
            _qr_ready_s0,
            reset_metrics=True,
        )

    init_xy = (float(tk0.x), float(tk0.y))
    init_yaw_deg = float(tk0.yaw_deg)
    init_state_bytes = pickle.dumps(task.save_state())

    with StepTapeRecorder(
        task, initial_phase=SkillPhase.PEEL, preserve_step_substeps=True
    ) as rec:
        rec.phase = SkillPhase.PEEL
        demo._peel_neg_y_v2_lpg300("south_nav", thermal_state=thermal_state)
        rec.phase = SkillPhase.FUNNEL
        p2 = _run_demo_phase2_rotate(demo, thermal_state)
        rec.phase = SkillPhase.PEEL
        demo._peel_pos_y_lpg300(thermal_state=thermal_state)
        rec.phase = SkillPhase.RETREAT
        demo._slide_clean_tank_to_exit()

    skill_info = {
        "phase2_strokes": int(p2["strokes"]),
        "phase2_final_yaw_deg": float(p2["final_yaw_deg"]),
    }
    accepted, reject_reason = evaluate_episode_gate(task, cfg, skill_info)
    meta = TapeMetadata(
        schema_version=SCHEMA_VERSION,
        seed=int(seed),
        gripper_mode=cfg.gripper_mode,
        skill=cfg.skill.value,
        spawn_mode=cfg.spawn_mode.value,
        thermal_state=thermal_state,
        adhesion_level=adhesion_level,
        active_arm="both",
        active_side="both",
        corridor="south_west",
        initial_tank_xy=init_xy,
        initial_tank_yaw_deg=init_yaw_deg,
        accepted=accepted,
        reject_reason=reject_reason,
        perturbed_recovery=False,
        metrics=_snapshot_metrics_dict(task, skill_info),
    )
    return rec.to_tape(meta, init_state_bytes)


def _collection_task_config(
    cfg: CollectionConfig, calibration: str | None
) -> TaskConfig:
    return TaskConfig(
        gripper_mode=cfg.gripper_mode,
        controller_mode="mit_phase4"
        if cfg.skill in STATION_SKILLS or calibration
        else "xml_default",
        calibration_path=calibration,
        table_friction_range=cfg.table_friction_range,
    )


def prepare_station_episode(
    task: TankDeflashTask,
    safe: SafeMotionController,
    cfg: CollectionConfig,
    seed: int,
    thermal: str,
    rng: np.random.Generator,
) -> tuple:
    """Reset the same fixed station and incoming pose for expert and policy."""
    from feibian.tank_deflash import fixed_base_deflash_controller as fixed

    if not task.mit:
        raise ValueError(
            "Station skills require TaskConfig(controller_mode='mit_phase4')"
        )
    station = fixed.FixedBaseDeflashConfig(
        thermal_state=thermal,
        south_base_se2=cfg.south_base_se2
        or fixed.FixedBaseDeflashConfig.south_base_se2,
        west_base_se2=cfg.west_base_se2 or fixed.FixedBaseDeflashConfig.west_base_se2,
    )
    west = cfg.skill == SkillId.PEEL_SHORT_FIXED
    peel = west or cfg.skill == SkillId.PEEL_LONG_FIXED
    side = ("pos_y" if west else "neg_y") if peel else ""
    base = station.west_base_se2 if west else station.south_base_se2
    task.initial_base_se2 = base
    task.home_q = {
        arm: fixed.compact_ready_arm_q(task, safe, arm, base) for arm in "LR"
    }
    if not peel:
        from feibian.tank_deflash.front_pull_controller import FrontPullController

        task.home_q = FrontPullController(task)._high_ready_q(base)
    pose = None
    if peel:
        box = fixed.WEST_BOX
        bounds = (
            ((box.x_min, box.x_max), (box.y_min, box.y_max), (87.0, 93.0))
            if west
            else ((0.838, 0.862), (-0.55, -0.51), (13.8, 15.2))
        )
        ranges = (cfg.tank_x_range_m, cfg.tank_y_range_m, cfg.tank_yaw_range_deg)
        x, y, yaw = [
            rng.uniform(*(custom or pair))
            if cfg.spawn_mode != TankSpawnMode.FIXED
            else np.mean(custom or pair)
            for pair, custom in zip(bounds, ranges)
        ]
        pose = (float(x), float(y), math.radians(yaw))
    task.reset(
        seed=seed,
        randomize=cfg.randomize_physics,
        thermal_state=thermal,
        tank_pose=pose,
        tank_spawn=None if peel else _build_spawn_spec(cfg),
    )
    if not peel and cfg.spawn_mode == TankSpawnMode.CHUTE_RANDOM:
        task.wait_for_tank_slide_down()
    task.locked_base = base
    return station, base, side


def _execute_station_episode(
    task: TankDeflashTask,
    safe: SafeMotionController,
    cfg: CollectionConfig,
    seed: int,
    thermal: str,
    rng: np.random.Generator,
) -> PhysicsTape:
    prepared = prepare_station_episode(task, safe, cfg, seed, thermal, rng)
    task.tare_wrists()
    state = pickle.dumps(task.save_state())
    if not cfg.timed_peel:
        return _record_station_attempt(task, safe, cfg, seed, thermal, prepared, state)

    from feibian.tank_deflash.timed_peel import (
        candidate_trials,
        shared_failure_profiles,
    )

    # Offline search only. Each candidate has its own full clock, recorder and audit.
    wall = time.perf_counter()
    attempts = []
    best = None
    best_rank = (-1, -1)
    skipped: set[str] = set()
    for variant in candidate_trials(prepared[2], thermal, skipped):
        if attempts:
            task.load_state(pickle.loads(state))
        tape = _record_station_attempt(
            task, safe, cfg, seed, thermal, prepared, state, variant
        )
        meta = tape.meta
        outcome = meta.metrics["outcome"]
        progress = outcome["broken_" + prepared[2]]
        attempts.append(
            {
                "profile": variant,
                "broken": progress,
                "sim_duration_s": outcome["sim_duration_s"],
                "failures_s": outcome["failures_s"],
                "accepted": meta.accepted,
                "recovery": meta.perturbed_recovery,
                "reason": meta.reject_reason,
            }
        )
        if meta.accepted and not meta.perturbed_recovery:
            break
        skipped.update(
            shared_failure_profiles(prepared[2], variant, progress, meta.metrics["events"])
        )
        rank = (int(meta.accepted), progress)
        if rank > best_rank:
            best_rank = rank
            best = (
                tape,
                task.save_state(),
                task.diagnostic_checkpoint,
                task.diagnostic_onset,
            )
    else:
        tape, final, task.diagnostic_checkpoint, task.diagnostic_onset = best
        task.load_state(final)
    tape.meta.metrics["planning_attempts"] = attempts
    tape.meta.metrics["planning_wall_s"] = time.perf_counter() - wall
    return tape


def record_correction_and_peel(
    task: TankDeflashTask,
    safe: SafeMotionController,
    cfg: CollectionConfig,
    seed: int,
    thermal: str,
    *,
    variant: str | None = None,
) -> PhysicsTape:
    """Record the live, off-window tank from the first corrective command to carry-out."""
    from feibian.tank_deflash import fixed_base_deflash_controller as fixed
    from feibian.tank_deflash.timed_peel import candidate_trials

    if (
        not cfg.timed_peel
        or safe.task is not task
        or task.episode_thermal_state != thermal
    ):
        raise ValueError(
            "Expected a timed 25 Hz peel with matching simulator and material"
        )
    station = fixed.FixedBaseDeflashConfig(thermal_state=thermal)
    west = cfg.skill == SkillId.PEEL_SHORT_FIXED
    base = (
        (cfg.west_base_se2 or station.west_base_se2)
        if west
        else (cfg.south_base_se2 or station.south_base_se2)
    )
    if base != task.locked_base:
        raise ValueError(f"Expected locked station {base}, found {task.locked_base}")
    side = "pos_y" if west else "neg_y"
    profile = variant or next(candidate_trials(side, thermal, set()))
    return _record_station_attempt(
        task,
        safe,
        cfg,
        seed,
        thermal,
        (station, base, side),
        pickle.dumps(task.save_state()),
        profile,
        correct=True,
    )


def _save_motion(
    path: Path, recorder: StepTapeRecorder, events: list[dict[str, Any]]
) -> None:
    """Persist variable integration intervals and events alongside the native commands."""
    np.savez_compressed(
        path,
        **recorder._raw,
        step_lengths=np.asarray(recorder._steps, dtype=np.int32),
        events=json.dumps(events),
    )


@dataclass(frozen=True)
class TablePoseRanges:
    """Uniform tank placement intervals before the two-arm south correction."""

    x_m: tuple[float, float] = (0.895, 0.905)
    y_m: tuple[float, float] = (-0.500, -0.490)
    yaw_deg: tuple[float, float] = (13.5, 14.5)

    def south_config(self, thermal: str) -> CollectionConfig:
        """Restrict every sampled pose to the two-arm controller's workspace."""
        from feibian.tank_deflash import fixed_base_deflash_controller as fixed
        from feibian.tank_deflash.station_benchmark import config

        cfg = replace(
            config("south", thermal),
            tank_x_range_m=self.x_m,
            tank_y_range_m=self.y_m,
            tank_yaw_range_deg=self.yaw_deg,
        )
        bounds = (cfg.tank_x_range_m, cfg.tank_y_range_m, cfg.tank_yaw_range_deg)
        if all(lo == hi for lo, hi in bounds):
            raise ValueError(
                "Expected a nonzero sampling range, use --south-pose for a fixed pose"
            )
        for x, y, yaw in zip(*bounds):
            if not fixed.in_south_draw_window(TankPoseSE2(x, y, math.radians(yaw))):
                raise ValueError(
                    f"Expected bounds inside the two-arm draw window, got {bounds}"
                )
        return cfg


def prepare_random_table_pair(
    task: TankDeflashTask,
    safe: SafeMotionController,
    cfg: CollectionConfig,
    seed: int,
    thermal: str,
) -> tuple:
    """Reset with a separate pose RNG and return the station and reproducible initial state."""
    # Reset uses seed for friction and fracture. Reusing that sequence for
    # placement would tie the incoming y and yaw to those physical parameters.
    station, base, _ = prepare_station_episode(
        task, safe, cfg, seed, thermal, np.random.default_rng([seed, 1])
    )
    pose = task.last_spawn_pose
    if task.arrival is not None or pose is None:
        raise ValueError("Expected a direct placement on the table")
    return station, {
        "seed": seed,
        "thermal": thermal,
        "bounds": {
            "x_m": list(cfg.tank_x_range_m),
            "y_m": list(cfg.tank_y_range_m),
            "yaw_deg": list(cfg.tank_yaw_range_deg),
        },
        "pose": [*pose.pos[:2], math.degrees(pose.yaw_rad)],
        "reset_duration_s": float(task.data.time),
        "south_base_se2": list(base),
        "home_q": {arm: task.home_q[arm].tolist() for arm in "LR"},
    }


def run_paired_station(
    out_dir: Path,
    seed: int,
    south_pose: TablePoseRanges | tuple[float, float, float] | None = TablePoseRanges(),
    thermal: str = "warm",
) -> dict[str, Any]:
    """Run both stations on one tank. Chute episodes include delivery and return.

    Args:
        out_dir: New directory for this physical trajectory.
        seed: Incoming material and table randomization seed.
        south_pose: Random tabletop bounds, an explicit pose in metres and degrees,
            or None for a chute release.
        thermal: Material state on the table.

    Returns:
        Station and transport outcomes. Only completed independent replays pass.
    """
    from feibian.tank_deflash import fixed_base_deflash_controller as fixed
    from feibian.tank_deflash.stage_bench import UnsafeStage
    from feibian.tank_deflash.station_benchmark import config

    random_table = isinstance(south_pose, TablePoseRanges)
    if random_table:
        south = south_pose.south_config(thermal)
        source = "table_random"
    elif south_pose is None:
        south = replace(config("south", thermal), spawn_mode=TankSpawnMode.CHUTE_RANDOM)
        source = "chute"
    else:
        source = "table_offset"
        x, y, yaw = south_pose
        south = replace(
            config("south", thermal),
            tank_x_range_m=(x, x),
            tank_y_range_m=(y, y),
            tank_yaw_range_deg=(yaw, yaw),
        )
    west = config("west", thermal)
    versions = {
        name: collection_versions(c) for name, c in (("south", south), ("west", west))
    }
    out_dir.mkdir(exist_ok=False, parents=True)
    result: dict[str, Any] = {
        "seed": seed,
        "source": source,
        "thermal": thermal,
        "passed": False,
    }
    with TankDeflashTask(_collection_task_config(south, None)) as task:
        safe = SafeMotionController(task)
        if south_pose is None:
            from feibian.tank_deflash.chute_reception import (
                brake_home,
                receive_at_south,
            )

            station = fixed.FixedBaseDeflashConfig(thermal_state=thermal)
            task.initial_base_se2 = station.south_base_se2
            task.home_q = brake_home(task, station.south_base_se2)
            task.reset(
                seed=seed,
                randomize=south.randomize_physics,
                thermal_state=thermal,
                tank_spawn=_build_spawn_spec(south),
            )
            task.locked_base = station.south_base_se2
            with StepTapeRecorder(task) as recorder:
                reception = receive_at_south(task, safe)
            result["arrival"] = reception
            result["versions"] = versions["south"]
            _save_motion(out_dir / "arrival.npz", recorder, task.stage_events)
            if not reception["accepted"]:
                result["failures_s"] = dict(task.metrics.first_failures_s)
                result["failure"] = "failed_arrival"
                _atomic_write_json(out_dir / "result.json", result)
                return result
        elif random_table:
            station, spawn = prepare_random_table_pair(task, safe, south, seed, thermal)
            result["table_spawn"] = spawn
            result["versions"] = versions["south"]
            _atomic_write_json(out_dir / "table_spawn.json", spawn)
        else:
            station, _, _ = prepare_station_episode(
                task, safe, south, seed, thermal, np.random.default_rng(seed)
            )
        with StepTapeRecorder(task) as zero:
            task.tare_wrists()
        if source != "table_offset":
            _save_motion(out_dir / "tare.npz", zero, [])
        root = hashlib.sha256(pickle.dumps(task.save_state())).hexdigest()
        started = float(task.data.time)
        result["root_episode_id"] = root
        try:
            if random_table and not fixed.in_south_draw_window(
                TankPoseSE2.from_task(task)
            ):
                raise UnsafeStage("outside_two_arm_window")
            for name, cfg in (("south", south), ("west", west)):
                directory = out_dir / name
                directory.mkdir()
                if random_table and name == "west":
                    result["west_entry"] = {
                        "base_se2": [*task.base_xy(), task.base_yaw()],
                        "arm_q": {
                            a: task.data.qpos[task.arm_qadr[a]].tolist() for a in "LR"
                        },
                    }
                tape = record_correction_and_peel(task, safe, cfg, seed, thermal)
                meta = tape.meta
                metrics = meta.metrics
                if metrics["versions"] != versions[name]:
                    raise ValueError(
                        f"Controller or calibration changed while recording {name}"
                    )
                metrics["root_episode_id"] = root
                metrics["entry_sha256"] = hashlib.sha256(
                    tape.init_state_bytes
                ).hexdigest()
                _atomic_write_json(directory / "meta.json", asdict(meta))
                result[name] = {
                    "alignment": metrics["alignment"],
                    "outcome": metrics["outcome"],
                    "recovery": meta.perturbed_recovery,
                }
                if not meta.accepted or meta.perturbed_recovery:
                    if len(tape.sim_time):
                        write_physics_tape_h5(directory / "diagnostic.h5", tape)
                    raise UnsafeStage(meta.reject_reason or "recovery")
                path = directory / "pair.h5"
                write_physics_tape_h5(path, tape)
                report = verify_tape_replay(path, control_hz=25)
                _atomic_write_json(directory / "replay.json", asdict(report))
                result[name]["replay"] = report.passed
                if not report.passed:
                    raise UnsafeStage(f"{name}_replay")
                if name == "south":
                    start = float(task.data.time)
                    offset = len(task.stage_events)
                    with StepTapeRecorder(task) as transfer:
                        fixed.deliver_long_and_lock_west(
                            task, safe, metrics["transport_grip_command"], station
                        )
                    _save_motion(
                        out_dir / "transfer.npz", transfer, task.stage_events[offset:]
                    )
                    result["transfer"] = {
                        "duration_s": float(task.data.time - start),
                        "deposited": task.metrics.conveyor_deposited_neg_y,
                        "clean": task.metrics.pad_release_clean_neg_y,
                        "travel_m": task.metrics.conveyor_travel_neg_y_m,
                        "short_breaks": task.metrics.broken_pos_y,
                    }
                elif south_pose is None:
                    start = float(task.data.time)
                    offset = len(task.stage_events)
                    with StepTapeRecorder(task) as delivery:
                        fixed.deliver_short_and_return(
                            task, safe, metrics["transport_grip_command"], station
                        )
                    _save_motion(
                        out_dir / "return.npz", delivery, task.stage_events[offset:]
                    )
                    result["return"] = {
                        "duration_s": float(task.data.time - start),
                        "deposited": task.metrics.conveyor_deposited_pos_y,
                        "clean": task.metrics.pad_release_clean_pos_y,
                        "travel_m": task.metrics.conveyor_travel_pos_y_m,
                        "base": [*task.base_xy(), task.base_yaw()],
                    }
            if source != "table_offset":
                from feibian.tank_deflash.station_replay import verify_station_cycle

                result["cycle_time_s"] = float(task.data.time)
                if south_pose is None:
                    result["takt_time_ok"] = task.metrics.takt_time_ok
                    result["task_success"] = task.metrics.success
                result["cycle_replay"] = verify_station_cycle(out_dir, seed, thermal)
                _atomic_write_json(
                    out_dir / "cycle_replay.json", result["cycle_replay"]
                )
                if not result["cycle_replay"]["passed"]:
                    raise UnsafeStage("cycle_replay_failed")
            result["passed"] = True
        except UnsafeStage as exc:
            result["failure"] = str(exc)
        result["failures_s"] = dict(task.metrics.first_failures_s)
        result["duration_s"] = float(
            task.data.time - (started if source == "table_offset" else 0.0)
        )
        _atomic_write_json(out_dir / "result.json", result)
    return result


def _record_station_attempt(
    task: TankDeflashTask,
    safe: SafeMotionController,
    cfg: CollectionConfig,
    seed: int,
    thermal: str,
    prepared: tuple,
    state: bytes,
    variant: str = "nominal",
    *,
    correct: bool = False,
) -> PhysicsTape:
    from feibian.tank_deflash import fixed_base_deflash_controller as fixed
    from feibian.tank_deflash.stage_bench import StageProbe, UnsafeStage

    station, base, side = prepared
    peel = bool(side)
    west = side == "pos_y"
    initial = TankPoseSE2.from_task(task)
    start, wall = task.data.time, time.perf_counter()
    previous_observer = task.post_step_observer
    event_start = len(task.stage_events)
    alignment = None
    audit = (
        fixed.PeelSubstepAudit(
            side,
            task.stage_events,
            timed=cfg.timed_peel and not correct,
            event_start=event_start,
        )
        if peel
        else None
    )
    with (
        StepTapeRecorder(task) as recorder,
        StageProbe(task, stop_on_failure=True) as probe,
    ):
        try:
            if task.metrics.first_failures_s:
                raise UnsafeStage("invalid_start")
            if correct:
                alignment = fixed.CorrectionAudit(task, audit)
                outcome, grip = fixed.correct_and_peel_fixed(
                    task, safe, alignment, variant
                )
            elif peel:
                task.post_step_observer = audit.observe
                if cfg.timed_peel:
                    from feibian.tank_deflash.timed_peel import solve_timed_peel

                    outcome, _ = solve_timed_peel(task, safe, side, variant=variant)
                else:
                    controller = (
                        fixed.peel_short_side_fixed
                        if west
                        else fixed.peel_long_side_fixed
                    )
                    outcome, _ = controller(task, safe, station)
            elif cfg.skill == SkillId.ALIGN_SOUTH_FIXED:
                outcome = fixed.align_south_fixed(task, station)
            else:
                outcome = fixed.run_full_station_cycle(task, safe, station)
        except UnsafeStage as exc:
            outcome = fixed._build_outcome(
                cfg.skill.value, task, start, wall, base, False, str(exc), []
            )
        finally:
            task.post_step_observer = previous_observer
    task.diagnostic_checkpoint = probe.checkpoint
    task.diagnostic_onset = probe.onset
    accepted, reason = evaluate_episode_gate(task, cfg, outcome.to_dict())
    if not recorder.sim_time:
        accepted, reason = False, reason or "empty_skill"
    from feibian.tank_deflash.timed_peel import is_recovery

    events = task.stage_events[event_start:]
    recovered = accepted and is_recovery(events)
    metrics = _snapshot_metrics_dict(
        task, {"outcome": outcome.to_dict(), "base": base, "probe": probe.events[-25:]}
    )
    metrics["events"] = events
    if correct:
        metrics["alignment"] = alignment.report if alignment else {}
        if accepted:
            metrics["transport_grip_command"] = float(grip)
        metrics["total_duration_s"] = float(task.data.time - start)
        metrics["versions"] = collection_versions(cfg, task.cfg.calibration_path)
    if cfg.timed_peel:
        metrics["timed_peel"] = True
        metrics["peel_profile"] = variant
    if audit is not None:
        metrics["substep_audit"] = audit.summary()
    meta = TapeMetadata(
        SCHEMA_VERSION,
        seed,
        cfg.gripper_mode,
        cfg.skill.value,
        "correction" if correct else "aligned" if peel else cfg.spawn_mode.value,
        thermal,
        task.cfg.adhesion_level,
        outcome.held_arm or "both",
        side,
        "west" if west else "south",
        (initial.x, initial.y),
        initial.yaw_deg,
        accepted,
        reason,
        recovered,
        metrics,
    )
    return recorder.to_tape(meta, state)


def execute_se2_skill_episode(
    task: TankDeflashTask,
    safe: SafeMotionController,
    bounds: WorkspaceBounds,
    cfg: CollectionConfig,
    seed: int,
) -> PhysicsTape:
    """Run one deterministic SE(2) episode for ``seed`` and return a ``PhysicsTape``."""
    rng = np.random.default_rng(int(seed))
    thermal_state = str(cfg.thermal_modes[int(rng.integers(0, len(cfg.thermal_modes)))])
    adhesion_level = str(cfg.adhesion_levels[int(rng.integers(0, len(cfg.adhesion_levels)))])
    task.cfg.adhesion_level = adhesion_level

    orig_fric = task.cfg.table_friction_range
    if cfg.table_friction_range is not None:
        task.cfg.table_friction_range = cfg.table_friction_range
    try:
        if cfg.skill in STATION_SKILLS:
            return _execute_station_episode(task, safe, cfg, seed, thermal_state, rng)
        if cfg.skill == SkillId.FULL_SE2_DEFLASH:
            return _execute_full_se2_deflash_episode(task, cfg, seed, thermal_state, adhesion_level)

        spawn_spec = _build_spawn_spec(cfg)
        task.reset(
            seed=int(seed),
            randomize=cfg.randomize_physics,
            thermal_state=thermal_state,
            tank_spawn=spawn_spec,
        )
        if cfg.spawn_mode == TankSpawnMode.CHUTE_RANDOM:
            task.wait_for_tank_slide_down()

        tk0 = TankPoseSE2.from_task(task)
        init_xy = (float(tk0.x), float(tk0.y))
        init_yaw_deg = float(tk0.yaw_deg)

        def _reject(
            reason: str, active_arm: str = "", active_side: str = "", corridor: str = ""
        ) -> PhysicsTape:
            meta = TapeMetadata(
                schema_version=SCHEMA_VERSION,
                seed=int(seed),
                gripper_mode=cfg.gripper_mode,
                skill=cfg.skill.value,
                spawn_mode=cfg.spawn_mode.value,
                thermal_state=thermal_state,
                adhesion_level=adhesion_level,
                active_arm=active_arm,
                active_side=active_side,
                corridor=corridor,
                initial_tank_xy=init_xy,
                initial_tank_yaw_deg=init_yaw_deg,
                accepted=False,
                reject_reason=reason,
                perturbed_recovery=False,
                metrics=_snapshot_metrics_dict(task, {}),
            )
            return _make_empty_tape(task, meta)

        if cfg.skill == SkillId.CLAMP_PEEL:
            station = find_se2_grasp_station(task, safe, bounds)
            if station is None:
                return _reject("blocked_needs_funnel")

            q_start_l = station["q_lh"] if station["arm"] == "L" else station["q_park_L"]
            q_start_r = station["q_lh"] if station["arm"] == "R" else station["q_park_R"]
            _place_robot_at_station(
                task,
                station["bx"],
                station["by"],
                station["bw"],
                q_start_l,
                q_start_r,
            )
            if task.mit:
                task.tare_wrists()
            init_state_bytes = pickle.dumps(task.save_state())
            perturbed = bool(
                cfg.perturb_recovery_prob > 0.0 and float(rng.random()) < cfg.perturb_recovery_prob
            )
            with StepTapeRecorder(
                task, initial_phase=SkillPhase.APPROACH, auto_clamp_arm=station["arm"]
            ) as rec:
                skill_info = _run_clamp_peel_sequence(
                    task, safe, rec, station, rng=rng, perturbed=perturbed
                )

            accepted, reject_reason = evaluate_episode_gate(task, cfg, skill_info)
            meta = TapeMetadata(
                schema_version=SCHEMA_VERSION,
                seed=int(seed),
                gripper_mode=cfg.gripper_mode,
                skill=cfg.skill.value,
                spawn_mode=cfg.spawn_mode.value,
                thermal_state=thermal_state,
                adhesion_level=adhesion_level,
                active_arm=station["arm"],
                active_side=station["side"],
                corridor=station["corridor"],
                initial_tank_xy=init_xy,
                initial_tank_yaw_deg=init_yaw_deg,
                accepted=accepted,
                reject_reason=reject_reason,
                perturbed_recovery=perturbed,
                metrics=_snapshot_metrics_dict(task, skill_info),
            )
            return rec.to_tape(meta, init_state_bytes)

        if cfg.skill == SkillId.FUNNEL_ALIGN:
            stroke = _plan_safe_funnel_stroke(task, safe, bounds, stroke_index=0)
            if stroke is None:
                return _reject("no_funnel_stroke_needed_or_reachable")

            q_parks = {
                s: _compute_high_park_q(task, safe, s, stroke["bx"], stroke["by"], stroke["bw"])
                for s in ("L", "R")
            }
            _place_robot_at_station(
                task, stroke["bx"], stroke["by"], stroke["bw"], q_parks["L"], q_parks["R"]
            )
            init_state_bytes = pickle.dumps(task.save_state())

            aborted = False
            with StepTapeRecorder(task, initial_phase=SkillPhase.FUNNEL) as rec:
                for k_s in range(2):
                    st = (
                        stroke
                        if k_s == 0
                        else _plan_safe_funnel_stroke(task, safe, bounds, stroke_index=k_s)
                    )
                    if st is None:
                        break
                    res = safe._lpg300_sidewall_stroke(
                        st["arm"],
                        st["bx"],
                        st["by"],
                        st["bw"],
                        st["p_hit"],
                        st["d_push"],
                        z_world=st["z_world"],
                        max_steps=st["max_steps"],
                        wb_hi=26.0,
                        wb_lo=20.0,
                        f_arm_cap=44.0,
                        base_x_bounds=st["base_x_bounds"],
                        base_y_bounds=st["base_y_bounds"],
                        record_every=999,
                    )
                    if res.get("aborted", False):
                        aborted = True
                        break

            tk1 = TankPoseSE2.from_task(task)
            shift_m = float(np.linalg.norm(tk1.xy - tk0.xy))
            yaw_delta = wrap_angle_deg(tk1.yaw_deg - tk0.yaw_deg)
            exposed_after = find_se2_grasp_station(task, safe, bounds) is not None
            skill_info = {
                "aborted": aborted,
                "tank_shift_m": round(shift_m, 4),
                "tank_yaw_delta_deg": round(yaw_delta, 2),
                "exposed_after": exposed_after,
            }
            accepted, reject_reason = evaluate_episode_gate(task, cfg, skill_info)
            meta = TapeMetadata(
                schema_version=SCHEMA_VERSION,
                seed=int(seed),
                gripper_mode=cfg.gripper_mode,
                skill=cfg.skill.value,
                spawn_mode=cfg.spawn_mode.value,
                thermal_state=thermal_state,
                adhesion_level=adhesion_level,
                active_arm=stroke["arm"],
                active_side="funnel",
                corridor="west",
                initial_tank_xy=init_xy,
                initial_tank_yaw_deg=init_yaw_deg,
                accepted=accepted,
                reject_reason=reject_reason,
                perturbed_recovery=False,
                metrics=_snapshot_metrics_dict(task, skill_info),
            )
            return rec.to_tape(meta, init_state_bytes)

        raise ValueError(f"Unsupported skill: {cfg.skill}")
    finally:
        task.cfg.table_friction_range = orig_fric


def collection_versions(
    cfg: CollectionConfig, calibration: str | None = None
) -> dict[str, str]:
    """Identify the physical scene, control code and resolved rollout settings."""
    from feibian.tank_deflash.real2sim.mit_controller import (
        DEFAULT_CALIBRATION,
        FT_CALIBRATION,
    )

    task_cfg = _collection_task_config(cfg, calibration)
    scene = _REPO_ROOT / task_cfg.scene_xml
    files = [scene, _REPO_ROOT / task_cfg.layout_json]
    files.extend(sorted(scene.parent.glob("cruzr*.xml")))
    modules = [
        "tank_deflash_task",
        "tank_spawn",
        "chute_reception",
        "pose_solver",
        "safe_motion",
        "peel_primitives",
        "fixed_base_deflash_controller",
        "timed_peel",
        "front_pull_controller",
        "se2_skill_collector",
        "traj_schema",
        "real2sim/mit_controller",
        "real2sim/vla_contract",
        "real2sim/sim_collector_bridge",
    ]
    config = asdict(cfg)
    for key in (
        "control_hz",
        "cameras",
        "image_size",
        "render_backend",
        "visual_dr_copies",
    ):
        config.pop(key)
    return {
        "schema": SCHEMA_VERSION,
        "mujoco": mujoco.__version__,
        "scene": hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest(),
        "wrist_calibration": hashlib.sha256(FT_CALIBRATION.read_bytes()).hexdigest()
        if task_cfg.controller_mode == "mit_phase4"
        else "xml_default",
        "calibration": hashlib.sha256(
            Path(calibration or DEFAULT_CALIBRATION).read_bytes()
        ).hexdigest()
        if task_cfg.controller_mode == "mit_phase4"
        else "xml_default",
        "controller": hashlib.sha256(
            b"".join((_THIS_DIR / (m + ".py")).read_bytes() for m in modules)
        ).hexdigest(),
        "config": hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()
        ).hexdigest(),
    }


def _validate_versions(h5f: h5py.File, expected: dict[str, str]) -> None:
    metrics = json.loads(h5f.attrs.get("metrics_json", "{}"))
    if (
        metrics.get("versions") != expected
        or h5f.attrs.get("schema_version") != SCHEMA_VERSION
    ):
        raise ValueError(
            f"Stale or incompatible episode {h5f.filename}, use a new collection directory"
        )


def _pass1_worker_chunk(
    args: tuple[CollectionConfig, list[int], str, bool, bool, str | None],
) -> list[dict[str, Any]]:
    cfg, seeds, tapes_dir_str, overwrite, save_rejected, real2sim_calib_str = args
    tapes_dir = Path(tapes_dir_str)
    versions = collection_versions(cfg, real2sim_calib_str)
    results: list[dict[str, Any]] = []

    pending_seeds: list[int] = []
    for seed in seeds:
        name = f"ep_{seed:06d}.h5"
        candidates = [
            tapes_dir / name,
            tapes_dir.parent / "recovery" / name,
            tapes_dir.parent / "validation" / name,
        ]
        if save_rejected or cfg.skill in STATION_SKILLS:
            candidates.append(tapes_dir.parent / "diagnostics" / name)
        ep_path = next((p for p in candidates if p.is_file()), candidates[0])
        if (not overwrite) and is_valid_h5_episode(ep_path, TAPE_REQUIRED_GROUPS):
            with h5py.File(ep_path, "r") as h5f:
                _validate_versions(h5f, versions)
                xy = np.asarray(h5f.attrs["initial_tank_xy"], dtype=np.float64)
                metrics = json.loads(h5f.attrs["metrics_json"])
                results.append(
                    {
                        "seed": int(seed),
                        "accepted": bool(h5f.attrs["accepted"]),
                        "reject_reason": str(h5f.attrs["reject_reason"]),
                        "skipped": True,
                        "adhesion": str(h5f.attrs["adhesion_level"]),
                        "table_friction": metrics.get("table_friction"),
                        "num_steps": int(h5f.attrs.get("num_steps", 0)),
                        "initial_tank_xy": [float(xy[0]), float(xy[1])],
                        "initial_tank_yaw_deg": float(
                            h5f.attrs["initial_tank_yaw_deg"]
                        ),
                        "thermal_state": str(h5f.attrs["thermal_state"]),
                        "active_side": str(h5f.attrs["active_side"]),
                        "active_arm": str(h5f.attrs["active_arm"]),
                        "corridor": str(h5f.attrs["corridor"]),
                    }
                )
        else:
            pending_seeds.append(seed)

    if not pending_seeds:
        return results

    with TankDeflashTask(_collection_task_config(cfg, real2sim_calib_str)) as task:
        safe = SafeMotionController(task)
        bounds = WorkspaceBounds.from_layout(task.layout)
        for seed in pending_seeds:
            tape = execute_se2_skill_episode(task, safe, bounds, cfg, seed)
            tape.meta.metrics["versions"] = versions
            category = (
                "diagnostics"
                if not tape.meta.accepted
                else "validation"
                if cfg.skill == SkillId.STATION_CYCLE_V2
                else "recovery"
                if tape.meta.perturbed_recovery
                else "tapes"
            )
            ep_path = tapes_dir.parent / category / f"ep_{seed:06d}.h5"
            if tape.meta.accepted or save_rejected or cfg.skill in STATION_SKILLS:
                write_physics_tape_h5(ep_path, tape)
            if category == "diagnostics" and cfg.skill in STATION_SKILLS:
                from feibian.tank_deflash.stage_bench import save_failure_diagnostics

                save_failure_diagnostics(
                    task, tape, ep_path.with_suffix(""), task.diagnostic_checkpoint
                )
            results.append(
                {
                    "seed": int(seed),
                    "accepted": bool(tape.meta.accepted),
                    "reject_reason": str(tape.meta.reject_reason),
                    "skipped": False,
                    "adhesion": tape.meta.adhesion_level,
                    "table_friction": tape.meta.metrics.get("table_friction"),
                    "num_steps": int(len(tape.sim_time)),
                    "initial_tank_xy": list(tape.meta.initial_tank_xy),
                    "initial_tank_yaw_deg": float(tape.meta.initial_tank_yaw_deg),
                    "thermal_state": str(tape.meta.thermal_state),
                    "active_side": str(tape.meta.active_side),
                    "active_arm": str(tape.meta.active_arm),
                    "corridor": str(tape.meta.corridor),
                }
            )
    return results


def _success_by_condition(records: list[dict[str, Any]]) -> dict:
    groups = {}
    for row in records:
        x, y = row["initial_tank_xy"]
        friction = row["table_friction"]
        for key, value in (
            ("thermal", row["thermal_state"]),
            ("adhesion", row["adhesion"]),
            (
                "table_friction",
                f"{friction:.2f}" if friction is not None else "unknown",
            ),
            ("x_m", f"{x:.2f}"),
            ("y_m", f"{y:.2f}"),
            ("yaw_deg", f"{row['initial_tank_yaw_deg']:.0f}"),
        ):
            bucket = groups.setdefault(key, {}).setdefault(
                value, {"attempts": 0, "successes": 0}
            )
            bucket["attempts"] += 1
            bucket["successes"] += int(row["accepted"])
    return groups


def _compute_spatial_coverage(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"count": 0, "x_range": [], "y_range": [], "yaw_deg_range": [], "yaw_bins_8": [0] * 8}
    xs = [float(r["initial_tank_xy"][0]) for r in records]
    ys = [float(r["initial_tank_xy"][1]) for r in records]
    yaws = [float(r["initial_tank_yaw_deg"]) for r in records]
    hist, _ = np.histogram(yaws, bins=8, range=(-180.0, 180.0))
    return {
        "count": len(records),
        "x_range": [round(min(xs), 4), round(max(xs), 4)],
        "y_range": [round(min(ys), 4), round(max(ys), 4)],
        "yaw_deg_range": [round(min(yaws), 2), round(max(yaws), 2)],
        "yaw_bins_8": [int(v) for v in hist.tolist()],
    }


def run_pass1_physics(
    cfg: CollectionConfig,
    seeds: list[int],
    out_dir: Path,
    *,
    workers: int | None = None,
    overwrite: bool = False,
    save_rejected: bool = False,
    real2sim_calib_path: Path | None = None,
) -> dict[str, Any]:
    """Run headless parallel Pass-1 physics rollouts and write ``manifest_pass1.json``."""
    out_path = Path(out_dir)
    tapes_dir = out_path / "tapes"
    tapes_dir.mkdir(parents=True, exist_ok=True)
    seed_list = [int(s) for s in seeds]
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("Each episode seed must be unique in a pass")
    n_workers = max(1, int(workers) if workers is not None else _default_workers())
    n_workers = min(n_workers, max(1, len(seed_list)))
    calib_str = str(real2sim_calib_path) if real2sim_calib_path is not None else None

    versions = collection_versions(cfg, calib_str)
    version_file = out_path / "physics_version.json"
    if version_file.exists():
        if json.loads(version_file.read_text())["versions"] != versions:
            raise ValueError(
                f"Incompatible physics or controller version in {out_path}, use a new directory"
            )
    elif any(out_path.glob("*/ep_*.h5")):
        raise ValueError(
            f"Unversioned physics tapes in {out_path}, use a new directory"
        )
    else:
        _atomic_write_json(version_file, {"versions": versions, "config": asdict(cfg)})
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("Expected distinct rollout seeds")
    t0 = time.perf_counter()
    all_results: list[dict[str, Any]] = []
    if n_workers == 1 or len(seed_list) <= 1:
        all_results = _pass1_worker_chunk((cfg, seed_list, str(tapes_dir), overwrite, save_rejected, calib_str))
    else:
        chunks = [seed_list[i::n_workers] for i in range(n_workers) if seed_list[i::n_workers]]
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            futs = [
                pool.submit(_pass1_worker_chunk, (cfg, ch, str(tapes_dir), overwrite, save_rejected, calib_str))
                for ch in chunks
            ]
            for fut in as_completed(futs):
                all_results.extend(fut.result())

    all_results.sort(key=lambda r: int(r["seed"]))
    wall_s = max(time.perf_counter() - t0, 1e-6)
    accepted_recs = [r for r in all_results if r["accepted"]]
    skipped_cnt = sum(1 for r in all_results if r["skipped"])
    reject_hist: dict[str, int] = {}
    for r in all_results:
        if not r["accepted"]:
            key = r["reject_reason"] or "unknown"
            reject_hist[key] = reject_hist.get(key, 0) + 1

    manifest = {
        "versions": versions,
        "bytes_on_disk": sum(
            p.stat().st_size
            for category in ("tapes", "recovery", "diagnostics", "validation")
            for p in (out_path / category).rglob("*")
            if p.is_file()
        ),
        "simulated_per_min": round(60 * (len(seed_list) - skipped_cnt) / wall_s, 2),
        "schema_version": SCHEMA_VERSION,
        "config": {
            **asdict(cfg),
            "skill": cfg.skill.value,
            "spawn_mode": cfg.spawn_mode.value,
        },
        "total_seeds": len(seed_list),
        "accepted_count": len(accepted_recs),
        "skipped_existing_count": skipped_cnt,
        "yield_pct": round(100.0 * len(accepted_recs) / max(len(seed_list), 1), 2),
        "reject_reason_histogram": reject_hist,
        "success_by_condition": _success_by_condition(all_results),
        "coverage_all": _compute_spatial_coverage(all_results),
        "coverage_accepted": _compute_spatial_coverage(accepted_recs),
        "wall_s": round(wall_s, 3),
        "accepted_per_min": round(
            60.0 * sum(not r["skipped"] for r in accepted_recs) / wall_s, 2
        ),
        "workers": n_workers,
    }
    _atomic_write_json(out_path / "manifest_pass1.json", manifest)
    return manifest


def _sample_visual_dr_params(seed: int, dr_index: int) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed) * 1009 + int(dr_index) * 97 + 17)
    if dr_index == 0:
        brightness = 1.0
        rgb_gain = [1.0, 1.0, 1.0]
        light_scale = 1.0
        light_pos_jitter = [0.0, 0.0, 0.0]
    else:
        if dr_index % 2 == 1:
            brightness = float(rng.uniform(0.76, 0.88))
        else:
            brightness = float(rng.uniform(1.12, 1.24))
        rgb_gain = [float(v) for v in rng.uniform(0.94, 1.06, size=3)]
        light_scale = float(rng.uniform(0.85, 1.15))
        light_pos_jitter = [float(v) for v in rng.uniform(-0.18, 0.18, size=3)]
    return {
        "dr_index": int(dr_index),
        "brightness": round(brightness, 4),
        "rgb_gain": [round(v, 4) for v in rgb_gain],
        "light_scale": round(light_scale, 4),
        "light_pos_jitter": [round(v, 4) for v in light_pos_jitter],
    }


def run_pass2_render(
    cfg: CollectionConfig,
    out_dir: Path,
    *,
    overwrite: bool = False,
    max_episodes: int | None = None,
    shard_id: int = 0,
    num_shards: int = 1,
    real2sim_calib_path: Path | None = None,
    export_vla_contract: bool = False,
    rich_dr_ratio: float = 0.70,
    recovery: bool = False,
) -> dict[str, Any]:
    """Replay Pass-1 ``qpos`` via ``mj_forward`` (zero ``mj_step``) and render multi-camera RGB."""
    if num_shards < 1 or shard_id < 0 or shard_id >= num_shards:
        raise ValueError(f"Invalid shard ({shard_id}/{num_shards})")
    out_path = Path(out_dir)
    tapes_dir = out_path / ("recovery" if recovery else "tapes")
    output = out_path / "recovery" if recovery else out_path
    physics = json.loads((out_path / "physics_version.json").read_text())
    source = CollectionConfig(**physics["config"])
    calibration = str(real2sim_calib_path) if real2sim_calib_path else None
    versions = collection_versions(source, calibration)
    if versions != physics["versions"] or source.gripper_mode != cfg.gripper_mode:
        raise ValueError("Pass-2 configuration does not match recorded physics")
    if source.skill == SkillId.STATION_CYCLE_V2:
        raise ValueError("Full station runs are validation only")
    if source.skill in STATION_SKILLS and cfg.control_hz != 25:
        raise ValueError("Station demonstrations require 25 Hz replay")
    if export_vla_contract:
        from feibian.tank_deflash.real2sim.vla_contract import VlaContractSpec

        spec = VlaContractSpec()
        if cfg.image_size != spec.image_size or cfg.cameras != spec.cameras:
            raise ValueError(
                f"Expected the station camera set {spec.cameras} at {spec.image_size}"
            )
    if export_vla_contract and (
        cfg.control_hz != 25 or versions["calibration"] == "xml_default"
    ):
        raise ValueError("VLA export requires 25 Hz and MIT-calibrated physics")
    render_version = {
        "physics": versions,
        "visual_dr_copies": cfg.visual_dr_copies,
        "control_hz": cfg.control_hz,
        "image_size": list(cfg.image_size),
        "backend": cfg.render_backend,
        "cameras": list(cfg.cameras),
        "rich_dr_ratio": rich_dr_ratio,
    }
    render_path = out_path / "render_version.json"
    if render_path.exists() and json.loads(render_path.read_text()) != render_version:
        raise ValueError(f"Incompatible render settings in {out_path}")
    _atomic_write_json(render_path, render_version)
    dataset_dir = output / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    vla_dir = output / "vla_contract_25hz"
    if export_vla_contract:
        vla_dir.mkdir(parents=True, exist_ok=True)

    r2s_profile: dict[str, Any] | None = None
    if (
        real2sim_calib_path is not None
        or export_vla_contract
        or source.skill in STATION_SKILLS
    ):
        from feibian.tank_deflash.real2sim.sim_collector_bridge import (
            DEFAULT_CALIB_JSON,
            apply_calibrated_cameras_to_model,
            apply_imaging_dr,
            apply_rich_visual_dr_to_model,
            export_pass1_tape_to_vla_contract_h5,
            load_real2sim_profile,
            render_calibrated_camera,
            restore_cameras_on_model,
            restore_rich_visual_dr_on_model,
        )

        r2s_profile = load_real2sim_profile(
            calib_path=real2sim_calib_path or DEFAULT_CALIB_JSON
        )

    tape_files = sorted(tapes_dir.glob("ep_*.h5"))
    accepted_tapes: list[Path] = []
    for tf in tape_files:
        if not is_valid_h5_episode(tf, TAPE_REQUIRED_GROUPS):
            continue
        with h5py.File(tf, "r") as h5f:
            _validate_versions(h5f, versions)
            if bool(h5f.attrs.get("accepted", False)) and int(h5f.attrs.get("num_steps", 0)) > 0:
                accepted_tapes.append(tf)

    if num_shards > 1:
        accepted_tapes = [p for i, p in enumerate(accepted_tapes) if (i % num_shards) == shard_id]
    if max_episodes is not None:
        accepted_tapes = accepted_tapes[: int(max_episodes)]

    t0 = time.perf_counter()
    width, height = cfg.image_size
    replay_failed = []
    rendered_count = 0
    rendered_frames = 0
    skipped_count = 0
    total_frames = 0

    if accepted_tapes:
        with TankDeflashTask(_collection_task_config(source, calibration)) as task:
            cam_backup = (
                apply_calibrated_cameras_to_model(task.model, r2s_profile["calib"])
                if r2s_profile is not None
                else None
            )
            base_light_diffuse = task.model.light_diffuse.copy()
            base_light_pos = task.model.light_pos.copy()
            base_brightness = float(task.brightness)

            try:
                for tape_path in accepted_tapes:
                    tape = read_physics_tape_h5(tape_path)
                    if task.mit:
                        report = verify_tape_replay(
                            tape_path,
                            control_hz=cfg.control_hz,
                            check_tool_cmd=False,
                            real2sim_calib=real2sim_calib_path,
                        )
                        _atomic_write_json(
                            out_path / "replay" / (tape_path.stem + ".json"),
                            asdict(report),
                        )
                        if not report.passed:
                            replay_failed.append(tape.meta.seed)
                            continue
                        tape.meta.metrics["replay_passed"] = True
                    actions = derive_actions_from_tape(tape, task, control_hz=cfg.control_hz)
                    idx = actions.step_indices
                    k_len = int(len(idx))

                    for dr_idx in range(cfg.visual_dr_copies):
                        ep_out = dataset_dir / f"ep_{tape.meta.seed:06d}_dr{dr_idx}.h5"
                        vla_out = (
                            vla_dir / f"ep_{tape.meta.seed:06d}_dr{dr_idx}_vla25hz.h5"
                        )
                        vla_done = not export_vla_contract or is_valid_h5_episode(
                            vla_out, ("obs/state", "action/mit_cmd")
                        )
                        if export_vla_contract and vla_done and not overwrite:
                            with h5py.File(vla_out, "r") as existing:
                                vla_done = json.loads(
                                    existing.attrs.get("versions", "{}")
                                ) == versions and bool(
                                    existing.attrs.get("replay_passed", False)
                                )
                        if (
                            not overwrite
                            and vla_done
                            and is_valid_h5_episode(ep_out, EPISODE_REQUIRED_GROUPS)
                        ):
                            with h5py.File(ep_out, "r") as h5f:
                                _validate_versions(h5f, versions)
                            skipped_count += 1
                            total_frames += k_len
                            continue

                        dr_meta = _sample_visual_dr_params(tape.meta.seed, dr_idx)
                        rich_backup: dict[str, Any] | None = None
                        img_rng = np.random.default_rng(int(tape.meta.seed) * 2027 + int(dr_idx) * 131 + 7)
                        if r2s_profile is not None:
                            f_dr, rich_backup = apply_rich_visual_dr_to_model(
                                task.model,
                                seed=int(tape.meta.seed),
                                dr_idx=int(dr_idx),
                                priors=r2s_profile["priors"],
                                rich_dr_ratio=float(rich_dr_ratio),
                            )
                            dr_meta["visual_mode"] = f_dr["visual_mode"]
                            dr_meta["factory_photometric_dr"] = f_dr
                            rgb_gain = np.asarray(f_dr["rgb_gain"], dtype=np.float32).reshape(1, 1, 3)
                        else:
                            dr_meta["visual_mode"] = "clean" if dr_idx == 0 else "legacy_dr"
                            rgb_gain = np.asarray(dr_meta["rgb_gain"], dtype=np.float32).reshape(1, 1, 3)
                        rgb_by_cam = {
                            cam: np.empty((k_len, height, width, 3), dtype=np.uint8)
                            for cam in cfg.cameras
                        }

                        try:
                            if rich_backup is None:
                                task.brightness = float(dr_meta["brightness"])
                                task.model.light_diffuse[:] = base_light_diffuse * float(dr_meta["light_scale"])
                                task.model.light_pos[:] = base_light_pos + np.asarray(
                                    dr_meta["light_pos_jitter"], dtype=np.float64
                                )
                            for k, step_i in enumerate(idx):
                                task.data.qpos[:] = tape.qpos[int(step_i)]
                                task.data.qvel[:] = 0.0
                                task.data.eq_active[:] = tape.eq_active[int(step_i)]
                                mujoco.mj_forward(task.model, task.data)
                                for cam in cfg.cameras:
                                    if r2s_profile is not None:
                                        img = render_calibrated_camera(
                                            task,
                                            cam,
                                            out_size=(width, height),
                                            backend=cfg.render_backend,
                                            calib=r2s_profile["calib"],
                                        )
                                        img = apply_imaging_dr(
                                            img,
                                            dr_meta["factory_photometric_dr"],
                                            cam_name=cam,
                                            rng=img_rng,
                                        )
                                    else:
                                        img = task.render(
                                            cam, width=width, height=height, backend=cfg.render_backend
                                        )
                                        if dr_idx > 0:
                                            img = np.clip(img.astype(np.float32) * rgb_gain, 0.0, 255.0).astype(
                                                np.uint8
                                            )
                                    rgb_by_cam[cam][k] = img
                        finally:
                            if rich_backup is not None:
                                restore_rich_visual_dr_on_model(task.model, rich_backup)
                            else:
                                task.brightness = base_brightness
                                task.model.light_diffuse[:] = base_light_diffuse
                                task.model.light_pos[:] = base_light_pos

                        write_rendered_episode_h5(
                            ep_out,
                            tape,
                            actions,
                            rgb_by_cam,
                            dr_index=dr_idx,
                            visual_dr_meta=dr_meta,
                        )
                        if export_vla_contract and r2s_profile is not None:
                            export_pass1_tape_to_vla_contract_h5(
                                tape=tape,
                                actions=actions,
                                task=task,
                                rgb_by_cam=rgb_by_cam,
                                out_h5_path=vla_out,
                                delay_seed=int(tape.meta.seed) * 31 + dr_idx,
                                dr_index=dr_idx,
                                visual_dr_meta=dr_meta,
                            )
                        rendered_count += 1
                        rendered_frames += k_len
                        total_frames += k_len
            finally:
                if cam_backup is not None:
                    restore_cameras_on_model(task.model, cam_backup)

    wall_s = max(time.perf_counter() - t0, 1e-6)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "accepted_tapes_found": len(accepted_tapes),
        "rendered_episodes": rendered_count,
        "skipped_existing": skipped_count,
        "total_episodes": rendered_count + skipped_count,
        "total_frames": total_frames,
        "control_hz": cfg.control_hz,
        "cameras": list(cfg.cameras),
        "image_size": list(cfg.image_size),
        "render_backend": cfg.render_backend,
        "visual_dr_copies": cfg.visual_dr_copies,
        "wall_s": round(wall_s, 3),
        "frames_per_sec": round(rendered_frames / wall_s, 2),
        "replay_failed_seeds": replay_failed,
        "bytes_on_disk": sum(p.stat().st_size for p in dataset_dir.glob("*.h5"))
        + sum(p.stat().st_size for p in vla_dir.glob("*.h5")),
    }
    _atomic_write_json(output / "manifest_pass2.json", manifest)
    return manifest


def _audit_rendered_episode(ep_path: Path) -> dict[str, Any]:
    issues: list[str] = []
    if not is_valid_h5_episode(ep_path, EPISODE_REQUIRED_GROUPS):
        return {"path": str(ep_path), "ok": False, "issues": ["invalid_or_incomplete_h5"]}
    with h5py.File(ep_path, "r") as h5f:
        obs_grp = h5f["obs"]
        for key in obs_grp.keys():
            low = key.lower()
            if any(sub in low for sub in PRIVILEGED_OBS_FORBIDDEN_SUBSTRINGS):
                issues.append(f"privileged_key_in_obs:{key}")
        for grp_name in ("obs", "action", "meta", "privileged"):
            grp = h5f[grp_name]
            for name, item in grp.items():
                if isinstance(item, h5py.Dataset):
                    arr = item[:]
                    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                        issues.append(f"non_finite:{grp_name}/{name}")
        rgb_grp = obs_grp.get("rgb")
        if rgb_grp is None or len(rgb_grp.keys()) == 0:
            issues.append("missing_obs_rgb")
        else:
            for cam, ds in rgb_grp.items():
                arr = ds[:]
                if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[-1] != 3:
                    issues.append(f"bad_rgb_shape_or_dtype:{cam}")
                elif float(arr.mean()) < 1.0 or int(arr.max()) == 0:
                    issues.append(f"blank_rgb:{cam}")
        xy = np.asarray(h5f.attrs["initial_tank_xy"], dtype=np.float64)
        yaw = float(h5f.attrs["initial_tank_yaw_deg"])
        n_steps = int(h5f["meta/sim_time"].shape[0])
    return {
        "path": str(ep_path),
        "ok": len(issues) == 0,
        "issues": issues,
        "num_steps": n_steps,
        "initial_tank_xy": [float(xy[0]), float(xy[1])],
        "initial_tank_yaw_deg": yaw,
    }


def run_audit(
    out_dir: Path,
    *,
    control_hz: int = 25,
    replay_sample_n: int = 3,
    check_tool_cmd: bool = True,
    real2sim_calib: Path | None = None,
    recovery: bool = False,
) -> dict[str, Any]:
    """Audit Pass-1 tapes, Pass-2 rendered episodes, spatial coverage, and replay fidelity."""
    out_path = Path(out_dir)
    tapes_dir = out_path / ("recovery" if recovery else "tapes")
    output = tapes_dir if recovery else out_path
    dataset_dir = output / "dataset"
    physics = json.loads((out_path / "physics_version.json").read_text())
    versions = collection_versions(
        CollectionConfig(**physics["config"]),
        str(real2sim_calib) if real2sim_calib else None,
    )
    if versions != physics["versions"]:
        raise ValueError(
            "Audit requires matching controller, physics and calibration versions"
        )
    if versions["calibration"] != "xml_default":
        check_tool_cmd = False

    accepted_tape_paths: list[Path] = []
    tape_records: list[dict[str, Any]] = []
    for tf in sorted(tapes_dir.glob("ep_*.h5")):
        if not is_valid_h5_episode(tf, TAPE_REQUIRED_GROUPS):
            continue
        with h5py.File(tf, "r") as h5f:
            _validate_versions(h5f, versions)
            if bool(h5f.attrs.get("accepted", False)) and int(h5f.attrs.get("num_steps", 0)) > 0:
                accepted_tape_paths.append(tf)
                xy = np.asarray(h5f.attrs["initial_tank_xy"], dtype=np.float64)
                tape_records.append(
                    {
                        "seed": int(h5f.attrs["seed"]),
                        "initial_tank_xy": [float(xy[0]), float(xy[1])],
                        "initial_tank_yaw_deg": float(h5f.attrs["initial_tank_yaw_deg"]),
                    }
                )

    ep_paths = sorted(dataset_dir.glob("ep_*.h5"))
    for path in ep_paths:
        with h5py.File(path, "r") as h5f:
            _validate_versions(h5f, versions)
    ep_audits = [_audit_rendered_episode(p) for p in ep_paths]
    episodes_ok = len(ep_audits) > 0 and all(a["ok"] for a in ep_audits)

    sample_n = min(int(replay_sample_n), len(accepted_tape_paths))
    replay_reports: list[dict[str, Any]] = []
    if sample_n > 0:
        idxs = np.linspace(0, len(accepted_tape_paths) - 1, sample_n, dtype=int)
        seen_idx: set[int] = set()
        for i in idxs:
            ii = int(i)
            if ii in seen_idx:
                continue
            seen_idx.add(ii)
            rep = verify_tape_replay(
                accepted_tape_paths[ii],
                control_hz=control_hz,
                check_tool_cmd=check_tool_cmd,
                real2sim_calib=real2sim_calib,
            )
            replay_reports.append(asdict(rep))

    replay_ok = len(replay_reports) > 0 and all(bool(r["passed"]) for r in replay_reports)
    all_passed = bool(episodes_ok and replay_ok)

    report = {
        "schema_version": SCHEMA_VERSION,
        "all_passed": all_passed,
        "accepted_tapes": len(accepted_tape_paths),
        "rendered_episodes": len(ep_audits),
        "episodes_ok": episodes_ok,
        "episode_issues": [a for a in ep_audits if not a["ok"]],
        "spatial_coverage": _compute_spatial_coverage(tape_records),
        "replay_ok": replay_ok,
        "replay_reports": replay_reports,
    }
    _atomic_write_json(output / "audit_report.json", report)
    return report


def _sharded_seeds(seed_start: int, num_episodes: int, shard_id: int, num_shards: int) -> list[int]:
    if num_shards < 1 or shard_id < 0 or shard_id >= num_shards:
        raise ValueError(f"Invalid shard ({shard_id}/{num_shards})")
    all_seeds = list(range(int(seed_start), int(seed_start) + int(num_episodes)))
    return [s for i, s in enumerate(all_seeds) if (i % num_shards) == shard_id]


def _parse_csv(val: str) -> tuple[str, ...]:
    return tuple(s.strip() for s in val.split(",") if s.strip())


def _parse_image_size(val: str) -> tuple[int, int]:
    parts = val.lower().replace("x", ",").split(",")
    if len(parts) != 2:
        raise ValueError(f"Expected WxH or W,H for --image-size, got {val!r}")
    return (int(parts[0].strip()), int(parts[1].strip()))


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Two-pass SE(2) trajectory collection pipeline for fuel-tank deflashing."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_pass1_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--gripper-mode", type=str, default="lpg300_latest")
        p.add_argument(
            "--skill",
            type=str,
            choices=[s.value for s in SkillId],
            default=SkillId.CLAMP_PEEL.value,
        )
        for option in ("--south-base-se2", "--west-base-se2"):
            p.add_argument(option, nargs=3, type=float, metavar=("X", "Y", "YAW_RAD"))
        p.add_argument("--table-friction-range", type=float, nargs=2)
        p.add_argument("--spawn-mode", type=str, default=TankSpawnMode.TABLE_RANDOM.value)
        p.add_argument("--seed-start", type=int, default=0)
        p.add_argument("--num-episodes", type=int, default=12)
        p.add_argument("--shard-id", type=int, default=0)
        p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--workers", type=int, default=None)
        p.add_argument("--thermal-modes", type=str, default="warm,cooled")
        p.add_argument("--adhesion-levels", type=str, default="nominal")
        p.add_argument("--perturb-recovery-prob", type=float, default=0.0)
        p.add_argument("--overwrite", action="store_true")
        p.add_argument("--save-rejected", action="store_true")
        p.add_argument("--real2sim-calib", type=Path, default=None)

    def _add_pass2_args(p: argparse.ArgumentParser, include_calib: bool = True) -> None:
        p.add_argument("--control-hz", type=int, default=25)
        p.add_argument("--cameras", type=str, default="head_cam,L_wrist_cam,R_wrist_cam")
        p.add_argument("--image-size", type=str, default="224x224")
        p.add_argument("--render-backend", type=str, default="filament")
        p.add_argument("--visual-dr-copies", type=int, default=1)
        p.add_argument("--max-episodes", type=int, default=None)
        if include_calib:
            p.add_argument("--real2sim-calib", type=Path, default=None)
        p.add_argument("--export-vla-contract", action="store_true")
        p.add_argument("--rich-dr-ratio", type=float, default=0.70)

    paired = sub.add_parser(
        "paired",
        help="Verify both fixed stations from a tabletop offset or a chute release.",
    )
    paired.add_argument("--out-dir", type=Path, required=True)
    paired.add_argument("--seed", type=int, required=True)
    paired.add_argument("--thermal", choices=("warm", "cooled"), default="warm")
    origin = paired.add_mutually_exclusive_group()
    origin.add_argument(
        "--table-bounds",
        nargs=6,
        type=float,
        metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX", "YAW_MIN", "YAW_MAX"),
        help="Sample a tabletop tank in metres and degrees (default %(default)s).",
        default=TablePoseRanges(),
    )
    origin.add_argument("--chute", action="store_true")
    origin.add_argument(
        "--south-pose", nargs=3, type=float, metavar=("X_M", "Y_M", "YAW_DEG")
    )

    p1 = sub.add_parser("pass1", help="Run parallel Pass-1 physics rollouts.")
    _add_pass1_args(p1)

    p2 = sub.add_parser(
        "pass2", help="Render Pass-2 multi-camera HDF5 episodes from tapes."
    )
    p2.add_argument(
        "--recovery",
        action="store_true",
        help="Render accepted recoveries into the separate recovery dataset.",
    )
    p2.add_argument("--out-dir", type=Path, required=True)
    p2.add_argument("--gripper-mode", type=str, default="lpg300_latest")
    p2.add_argument("--shard-id", type=int, default=0)
    p2.add_argument("--num-shards", type=int, default=1)
    _add_pass2_args(p2)
    p2.add_argument("--overwrite", action="store_true")

    pm = sub.add_parser("merge", help="Consolidate rendered episodes into one dataset HDF5.")
    pm.add_argument("--out-dir", type=Path, required=True)
    pm.add_argument("--merged-out", type=Path, default=None)

    pa = sub.add_parser("audit", help="Audit schema, coverage, and independent replay fidelity.")
    pa.add_argument("--out-dir", type=Path, required=True)
    pa.add_argument("--control-hz", type=int, default=25)
    pa.add_argument("--recovery", action="store_true")
    pa.add_argument("--real2sim-calib", type=Path, default=None)
    pa.add_argument("--replay-samples", type=int, default=3)
    pa.add_argument("--skip-tool-cmd", action="store_true")

    pc = sub.add_parser("collect", help="Run pass1 -> pass2 -> (optional merge) -> audit.")
    _add_pass1_args(pc)
    _add_pass2_args(pc, include_calib=False)
    pc.add_argument("--merge", action="store_true")
    pc.add_argument("--merged-out", type=Path, default=None)
    pc.add_argument("--replay-samples", type=int, default=3)
    pc.add_argument("--skip-tool-cmd", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_cli_parser().parse_args(argv)

    if args.command == "paired":
        pose = args.table_bounds
        if args.chute:
            pose = None
        elif args.south_pose is not None:
            pose = tuple(args.south_pose)
        elif not isinstance(pose, TablePoseRanges):
            pose = TablePoseRanges(tuple(pose[:2]), tuple(pose[2:4]), tuple(pose[4:]))
        result = run_paired_station(
            args.out_dir,
            args.seed,
            pose,
            args.thermal,
        )
        return 0 if result["passed"] else 1

    if args.command == "pass1":
        cfg = CollectionConfig(
            gripper_mode=args.gripper_mode,
            skill=SkillId(args.skill),
            south_base_se2=args.south_base_se2,
            west_base_se2=args.west_base_se2,
            table_friction_range=args.table_friction_range,
            spawn_mode=TankSpawnMode(args.spawn_mode),
            thermal_modes=_parse_csv(args.thermal_modes),
            adhesion_levels=_parse_csv(args.adhesion_levels),
            perturb_recovery_prob=args.perturb_recovery_prob,
        )
        seeds = _sharded_seeds(args.seed_start, args.num_episodes, args.shard_id, args.num_shards)
        res = run_pass1_physics(
            cfg, seeds, args.out_dir, workers=args.workers,
            overwrite=args.overwrite, save_rejected=args.save_rejected,
            real2sim_calib_path=args.real2sim_calib,
        )
        print(json.dumps(res, indent=2), flush=True)
        return 0

    if args.command == "pass2":
        cfg = CollectionConfig(
            gripper_mode=args.gripper_mode,
            control_hz=args.control_hz,
            cameras=_parse_csv(args.cameras),
            image_size=_parse_image_size(args.image_size),
            render_backend=args.render_backend,
            visual_dr_copies=args.visual_dr_copies,
        )
        res = run_pass2_render(
            cfg,
            args.out_dir,
            overwrite=args.overwrite,
            max_episodes=args.max_episodes,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
            real2sim_calib_path=args.real2sim_calib,
            export_vla_contract=args.export_vla_contract,
            rich_dr_ratio=args.rich_dr_ratio,
            recovery=args.recovery,
        )
        print(json.dumps(res, indent=2), flush=True)
        return 0

    if args.command == "merge":
        ep_paths = sorted((args.out_dir / "dataset").glob("ep_*.h5"))
        merged_out = args.merged_out or (args.out_dir / "dataset_merged.h5")
        res = merge_episodes_to_dataset_h5(ep_paths, merged_out)
        print(json.dumps(res, indent=2), flush=True)
        return 0

    if args.command == "audit":
        res = run_audit(
            args.out_dir,
            control_hz=args.control_hz,
            replay_sample_n=args.replay_samples,
            check_tool_cmd=not args.skip_tool_cmd,
            real2sim_calib=args.real2sim_calib,
            recovery=args.recovery,
        )
        print(json.dumps(res, indent=2), flush=True)
        return 0 if res["all_passed"] else 1

    if args.command == "collect":
        cfg = CollectionConfig(
            gripper_mode=args.gripper_mode,
            skill=SkillId(args.skill),
            south_base_se2=args.south_base_se2,
            west_base_se2=args.west_base_se2,
            table_friction_range=args.table_friction_range,
            spawn_mode=TankSpawnMode(args.spawn_mode),
            thermal_modes=_parse_csv(args.thermal_modes),
            adhesion_levels=_parse_csv(args.adhesion_levels),
            control_hz=args.control_hz,
            cameras=_parse_csv(args.cameras),
            image_size=_parse_image_size(args.image_size),
            render_backend=args.render_backend,
            visual_dr_copies=args.visual_dr_copies,
            perturb_recovery_prob=args.perturb_recovery_prob,
        )
        seeds = _sharded_seeds(args.seed_start, args.num_episodes, args.shard_id, args.num_shards)
        m1 = run_pass1_physics(
            cfg,
            seeds,
            args.out_dir,
            workers=args.workers,
            overwrite=args.overwrite,
            save_rejected=args.save_rejected,
            real2sim_calib_path=args.real2sim_calib,
        )
        if cfg.skill == SkillId.STATION_CYCLE_V2:
            sys.stdout.write(json.dumps(m1, indent=2) + "\n")
            return 0
        m2 = run_pass2_render(
            cfg,
            args.out_dir,
            overwrite=args.overwrite,
            max_episodes=args.max_episodes,
            shard_id=args.shard_id,
            num_shards=args.num_shards,
            real2sim_calib_path=args.real2sim_calib,
            export_vla_contract=args.export_vla_contract,
            rich_dr_ratio=args.rich_dr_ratio,
        )
        merged: dict[str, Any] | None = None
        if args.merge:
            ep_paths = sorted((args.out_dir / "dataset").glob("ep_*.h5"))
            if ep_paths:
                merged_out = args.merged_out or (args.out_dir / "dataset_merged.h5")
                merged = merge_episodes_to_dataset_h5(ep_paths, merged_out)
        audit = run_audit(
            args.out_dir,
            control_hz=args.control_hz,
            replay_sample_n=args.replay_samples,
            check_tool_cmd=not args.skip_tool_cmd,
            real2sim_calib=args.real2sim_calib,
        )
        summary = {"pass1": m1, "pass2": m2, "merge": merged, "audit": audit}
        print(json.dumps(summary, indent=2), flush=True)
        return 0 if audit["all_passed"] else 1

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
