# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-base bimanual segmented deflashing controller and 8-step station cycle.

Implements the Route-1 modular workflow on the 95 cm baffle-free Real2Sim2Real
workstation (``lpg300_latest`` with 5 mm silicone wrap and Probe-2/3 calibrated
friction/compliance):

  1. Fixed-base South alignment (reuses ``FrontPullController``).
  2. Fixed-base Long-Flash (``neg_y``, 33 seams + 3 clips) segmented bimanual peel:
     - Stage A: L silicone pad coupled push-brace + R peels +X ear, wing, right apron,
       and pops the middle clip (``clip_neg_y_front``) with >= 38 deg out-of-plane angle.
     - Stage B: R silicone pad coupled push-brace + L peels front-left, -X double clips,
       and -X spear (33/33, detached strip retained in L gripper).
  3. Deterministic SE(2) navigation to West scrap conveyor, drop, and reposition to West.
  4. West-corridor CCW silicone rotation into the short-flash feasible box.
  5. Fixed-base Short-Flash (``pos_y``, 21 seams, 0 clips) segmented bimanual peel:
     - Stage A: L coupled push-brace + R peels ``nx_hook + nose`` (span < 25 cm).
     - Stage B: R coupled push-brace + L peels ``relief + diag`` (21/21, retained in L).
  6. Deterministic conveyor drop and navigation back to the South init stance.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from functools import wraps
from typing import Any, Callable

import mujoco
import numpy as np

from feibian.tank_deflash import peel_primitives as pp
from feibian.tank_deflash.pose_solver import (
    CanonicalBox,
    TankPoseSE2,
    WorkspaceBounds,
    plan_funnel_stroke,
)
from feibian.tank_deflash.safe_motion import SafeMotionController
from feibian.tank_deflash.se2_skill_collector import (
    _build_obstacle_geoms,
    _has_robot_self_contact,
    _min_geom_distance_scratch,
)
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, tool_rot

PRESS_OFFSETS = {"neg_y": (0.08, -0.02), "pos_y": (0.06, 0.05)}


def south_alignment_box():
    """Return the terminal window shared by the expert, replay, and policy."""
    from feibian.tank_deflash.front_pull_controller import FrontTargetBox

    return FrontTargetBox(0.85, 0.012, -0.55, -0.51, -0.53, 14.5, 0.7)


WEST_BOX = CanonicalBox(
    "phase3_pos_y", 0.87, 0.91, -0.18, -0.12, 87, 93, 0.89, -0.15, 90
)


def _q5(s: float) -> float:
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


@dataclass(frozen=True)
class FixedBaseDeflashConfig:
    """Configuration for fixed-base segmented bimanual deflashing."""

    thermal_state: str = "warm"
    mid_clip_pop_mode: str = "coupled_push_peel"  # "coupled_push_peel" | "push_pop"
    south_base_se2: tuple[float, float, float] = (1.18, -1.42, math.radians(122.0))
    west_base_se2: tuple[float, float, float] = (-0.18, -0.14, 0.0)
    press_force_lo_n: float = 24.0
    press_force_hi_n: float = 33.0
    press_oppose_shift_m: float = 0.004
    max_single_arm_force_n: float = 75.0
    max_tank_tilt_deg: float = 3.0
    record_every: int = 3
    substeps_per_tick: int = 10


@dataclass
class SkillOutcome:
    """Structured telemetry for one fixed-base skill or full-cycle run."""

    skill: str
    success: bool
    reason: str
    sim_duration_s: float
    wall_duration_s: float
    broken_neg_y: int
    total_neg_y: int
    broken_pos_y: int
    total_pos_y: int
    clips_broken: int
    ear_neck_broken: int
    pos_y_sheet_torn: bool
    peak_single_arm_force_n: float
    max_tank_tilt_deg: float
    non_hand_tank_contacts: int
    non_pad_metal_tank_contacts: int
    robot_table_contacts: int
    base_drift_m: float
    stages: list[dict[str, Any]] = field(default_factory=list)

    completed: bool = False
    safe: bool = False
    held_arm: str = ""
    deposited: bool = False
    failures_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rot_press_pad(arm: str, base_yaw: float, flash_side: str = "neg_y") -> np.ndarray:
    """World rotation orienting the 5 mm silicone side pad flat down onto the tank."""
    c, s = float(np.cos(base_yaw)), float(np.sin(base_yaw))
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    if flash_side == "pos_y":
        # Pitched -28 deg forward-downward so elbow_roll_link stays high (>1.35 m) over narrow pos_y tank
        if arm == "L":
            base_rot = tool_rot((0.883, -0.06, -0.469), (0.0, 0.0, +1.0))
        else:
            base_rot = tool_rot((0.883, +0.06, -0.469), (0.0, 0.0, -1.0))
    else:
        if arm == "L":
            base_rot = tool_rot((0.98, -0.17, +0.10), (0.0, 0.0, +1.0))
        else:
            base_rot = tool_rot((0.98, +0.17, +0.10), (0.0, 0.0, -1.0))
    return Rz @ base_rot


def _rot_with_local_roll(R0: np.ndarray, roll_deg: float) -> np.ndarray:
    if abs(roll_deg) < 1e-6:
        return R0.copy()
    ang = float(np.deg2rad(roll_deg))
    c, s = float(np.cos(ang)), float(np.sin(ang))
    Rz_loc = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return R0 @ Rz_loc


def _rot_jaw_straddle(
    bite_dir_w: np.ndarray,
    *,
    roll_deg: float = 0.0,
    up_sign: float = -1.0,
) -> np.ndarray:
    """Orient jaw opening vertically around the flash sheet with optional wrist roll."""
    z_ax = np.asarray(bite_dir_w, dtype=np.float64)
    z_ax /= max(float(np.linalg.norm(z_ax)), 1e-9)
    return _rot_with_local_roll(tool_rot(z_ax, (0.0, 0.0, float(up_sign))), roll_deg)


def _lock_base_cmd(task: TankDeflashTask, base_se2: tuple[float, float, float]) -> None:
    task.set_base_se2(float(base_se2[0]), float(base_se2[1]), float(base_se2[2]))


def _set_arm_gcomp(task: TankDeflashTask, arm: str, q: np.ndarray) -> None:
    """Command ``arm`` position target cleanly (exact Cartesian trim is handled closed-loop)."""
    task.set_arm(arm, np.asarray(q, dtype=np.float64))


def _move_arm_smooth(
    task: TankDeflashTask,
    arm: str,
    q_target: np.ndarray,
    *,
    other_arm: str,
    q_other: np.ndarray,
    base_se2: tuple[float, float, float],
    dm: float = 0.042,
    min_steps: int = 8,
    grip_cmd: float | None = None,
    press_cb: Callable[[], None] | None = None,
    snap_cb: Callable[[], None] | None = None,
    record_every: int = 3,
    stop_on_press_touch: bool = False,
    stop_on_hand_tank_dist: float | None = None,
    safe: SafeMotionController | None = None,
) -> np.ndarray:
    q0 = task.data.qpos[task.arm_qadr[arm]].copy()
    qt = np.asarray(q_target, dtype=np.float64)
    ns = max(min_steps, int(np.ceil(float(np.max(np.abs(qt - q0))) / max(dm, 1e-4))))
    q_cur = q0.copy()
    for k in range(1, ns + 1):
        q_cur = q0 + (qt - q0) * _q5(k / float(ns))
        _lock_base_cmd(task, base_se2)
        if press_cb is not None:
            press_cb()
        else:
            _set_arm_gcomp(task, other_arm, q_other)
        if task.mit:
            task.command_arm_ff(
                arm,
                q_cur,
                qdot_des=(qt - q0)
                * (30 * (k / ns) ** 2 * (1 - k / ns) ** 2)
                / (ns * 0.02),
            )
        else:
            _set_arm_gcomp(task, arm, q_cur)
        if grip_cmd is not None:
            task.set_gripper(arm, float(grip_cmd), slam_guard=False)
        task.step(10)
        if snap_cb is not None and record_every > 0 and k % record_every == 0:
            snap_cb()
        if stop_on_hand_tank_dist is not None and safe is not None:
            if safe.min_hand_tank_distance(arm) < float(stop_on_hand_tank_dist):
                break
        if stop_on_press_touch:
            _, fn_c, _ = task.tank_press_contact(arm)
            if fn_c > 0.5:
                break
    if task.mit:
        task.set_arm(arm, q_cur)
    return task.data.qpos[task.arm_qadr[arm]].copy()


def _all_env_geoms(task: TankDeflashTask, obs: dict[str, Any]) -> list[int]:
    """Return obstacle env geoms including PLC cabinet and trim panels."""
    env_gids = list(obs["env"])
    m = task.model
    for gi in range(m.ngeom):
        gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
        if (
            m.geom_contype[gi] > 0
            and ("plc" in gn.lower() or "cabinet" in gn.lower())
            and gi not in env_gids
        ):
            env_gids.append(gi)
    return env_gids


_READY_Q_L = np.array([+0.55, -0.10, -1.55, -2.15, 0.0, 0.0, 0.0], dtype=np.float64)
_READY_Q_R = np.array([-0.55, -0.10, +1.55, -2.15, 0.0, 0.0, 0.0], dtype=np.float64)


def compact_ready_arm_q(
    task: TankDeflashTask,
    safe: SafeMotionController,
    arm: str,
    base_se2: tuple[float, float, float],
) -> np.ndarray:
    """Return tucked elbow-down high-ready pose (~160-200 mm clear of table, PLC, scale, tank)."""
    _ = (task, safe, base_se2)
    return _READY_Q_L.copy() if arm == "L" else _READY_Q_R.copy()


def _park_arm_high(
    task: TankDeflashTask,
    safe: SafeMotionController,
    arm: str,
    base_se2: tuple[float, float, float],
    *,
    open_gripper: bool = False,
    press_cb: Callable[[], None] | None = None,
    snap_cb: Callable[[], None] | None = None,
) -> np.ndarray:
    """Retract ``arm`` cleanly upward then back to the tucked elbow-down high-ready pose."""
    other = "R" if arm == "L" else "L"
    q_other = task.data.qpos[task.arm_qadr[other]].copy()
    p_cur = task.data.site_xpos[task.tcp_site[arm]].copy()
    g_cmd = float(task.finger_open) if open_gripper else None
    if open_gripper:
        safe.ramp_gripper(arm, float(task.finger_open), steps=3, substeps=6)
    if float(p_cur[2]) < float(task.z_above_table(0.42)):
        p_up = np.array(
            [
                min(float(p_cur[0]), 1.36),
                float(p_cur[1]),
                float(task.z_above_table(0.48)),
            ],
            dtype=np.float64,
        )
        _move_arm_cartesian_safe(
            task,
            safe,
            arm,
            p_up,
            None,
            other_arm=other,
            q_other=q_other,
            base_se2=base_se2,
            grip_cmd=g_cmd,
            press_cb=press_cb,
            snap_cb=snap_cb,
            min_transit_z_above_table=0.46,
            max_world_x=1.36,
        )
    q_rdy = _READY_Q_L.copy() if arm == "L" else _READY_Q_R.copy()
    return _move_arm_smooth(
        task,
        arm,
        q_rdy,
        other_arm=other,
        q_other=q_other,
        base_se2=base_se2,
        dm=0.020,
        min_steps=12,
        grip_cmd=g_cmd,
        press_cb=press_cb,
        snap_cb=snap_cb,
    )


def _active_seam_indices(task: TankDeflashTask, side: str) -> list[int]:
    return [
        i for i, eq in enumerate(task.seam_eqs[side]) if task.data.eq_active[eq] > 0.5
    ]


def _ear_active_count(task: TankDeflashTask) -> int:
    return sum(1 for eq in task.ear_seam_eqs if task.data.eq_active[eq] > 0.5)


class BimanualCoupledPress:
    """Closed-loop silicone-pad press-hold with opposing push-brace against peel tension."""

    def __init__(
        self,
        task: TankDeflashTask,
        safe: SafeMotionController,
        arm: str,
        flash_side: str,
        base_se2: tuple[float, float, float],
        *,
        loc_off: tuple[float, float] = (0.0, 0.0),
        f_lo: float = 28.0,
        f_hi: float = 38.0,
        oppose_shift_m: float = 0.018,
    ) -> None:
        self.task = task
        self.safe = safe
        self.arm = arm
        self.other = "R" if arm == "L" else "L"
        self.flash_side = flash_side
        self.base_se2 = base_se2
        self.loc_off = loc_off
        self.f_lo = float(f_lo)
        self.f_hi = float(f_hi)
        self.oppose_shift_m = float(oppose_shift_m)
        self.sid = task.palm_site[arm]
        self.rot_p = _rot_press_pad(arm, base_se2[2], flash_side=flash_side)
        self.rw = 0.42 if flash_side == "pos_y" else 0.34
        self.q_arm = task.data.qpos[task.arm_qadr[arm]].copy()
        self.p_tgt = np.zeros(3, dtype=np.float64)
        self.p_h = np.zeros(3, dtype=np.float64)
        self.p_anchor_xy = np.zeros(2, dtype=np.float64)
        self.engaged = False
        self.pauses = 0
        self.follow_tail = False
        self.joint_preload = False
        self.edge_push_start_s: float | None = None

    def engage(self, *, snap_cb: Callable[[], None] | None = None) -> bool:
        """Approach from overhead and establish load on the silicone pad."""
        t = self.task
        safe = self.safe
        q_other = t.data.qpos[t.arm_qadr[self.other]].copy()
        t.mark_stage("press", 0, arm=self.arm, side=self.flash_side)
        safe.ramp_gripper(self.arm, 0.0, steps=2, substeps=5)
        t.set_active_front_press(self.arm, self.flash_side)

        pf, _, _ = t.front_edge_press_world(self.flash_side)
        p_tgt = pf + t.tank_rotmat() @ np.array(
            [float(self.loc_off[0]), float(self.loc_off[1]), 0.0], dtype=np.float64
        )
        self.p_tgt = p_tgt.copy()

        p_hi = p_tgt + np.array([0.0, 0.0, 0.28], dtype=np.float64)
        p_pre = p_tgt + np.array([0.0, 0.0, 0.115], dtype=np.float64)

        bx, by, bw = self.base_se2
        c, s = float(np.cos(bw)), float(np.sin(bw))
        side_y = +0.24 if self.arm == "L" else -0.24
        p_mid = np.array(
            [
                min(bx + c * 0.30 - s * side_y, 1.32),
                by + s * 0.30 + c * side_y,
                float(t.z_above_table(0.48)),
            ],
            dtype=np.float64,
        )

        q_cur = t.data.qpos[t.arm_qadr[self.arm]].copy()
        q_rdy = _READY_Q_L.copy() if self.arm == "L" else _READY_Q_R.copy()
        seeds = [q_cur, q_rdy]
        if self.arm == "L":
            seeds.append(
                np.array(
                    [0.76, -0.03, -0.56, -2.16, -2.42, 0.57, 1.39], dtype=np.float64
                )
            )
            seeds.append(
                np.array(
                    [+0.40, +0.10, -1.25, -2.15, -2.55, +0.40, -0.60], dtype=np.float64
                )
            )
        else:
            seeds.append(
                np.array(
                    [-0.40, -0.10, +1.25, -2.15, +2.55, -0.40, +0.60], dtype=np.float64
                )
            )
            seeds.append(
                np.array(
                    [-0.40, -0.70, +1.25, -2.15, +2.55, -0.40, +0.60], dtype=np.float64
                )
            )

        obs = _build_obstacle_geoms(t)
        env_gids = _all_env_geoms(t, obs)
        m = t.model
        d_chk = mujoco.MjData(m)
        non_hand_arm = [
            g for g in obs["arm"][self.arm] if g not in obs["hand"][self.arm]
        ]
        best_tuple: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        best_score = -1e9
        for sd in seeds:
            q_surf, _ = safe.solve_ik_current_se2(
                self.arm,
                p_tgt + np.array([0.0, 0.0, 0.048]),
                self.rot_p,
                sd,
                iters=110,
                rot_weight=self.rw,
                site_id=self.sid,
            )
            q_pre, err_pre = safe.solve_ik_current_se2(
                self.arm,
                p_pre,
                self.rot_p,
                q_surf,
                iters=100,
                rot_weight=self.rw,
                site_id=self.sid,
            )
            q_hi, err_hi = safe.solve_ik_current_se2(
                self.arm,
                p_hi,
                self.rot_p,
                q_pre,
                iters=95,
                rot_weight=0.28,
                site_id=self.sid,
            )
            q_mid, _ = safe.solve_ik_current_se2(
                self.arm,
                p_mid,
                self.rot_p,
                q_hi,
                iters=80,
                rot_weight=0.14,
                site_id=self.sid,
            )
            min_tk = 1.0
            min_env = 1.0
            self_hit = False
            for qa, qb in ((q_cur, q_hi), (q_hi, q_pre)):
                for alpha in (0.25, 0.50, 0.75, 1.0):
                    d_chk.qpos[:] = t.data.qpos
                    d_chk.qpos[t.base_qadr[0]] = bx
                    d_chk.qpos[t.base_qadr[1]] = by
                    if t.has_base_yaw:
                        d_chk.qpos[t.base_yaw_qadr] = bw
                    d_chk.qpos[t.arm_qadr[self.arm]] = qa + alpha * (qb - qa)
                    d_chk.qpos[t.arm_qadr[self.other]] = q_other
                    d_chk.qpos[t.finger_qadr[self.arm]] = 0.0
                    mujoco.mj_fwdPosition(m, d_chk)
                    dtk = _min_geom_distance_scratch(
                        m, d_chk, obs["arm"][self.arm], obs["tank"], distmax=0.25
                    )
                    denv = _min_geom_distance_scratch(
                        m, d_chk, obs["arm"][self.arm], env_gids, distmax=0.25
                    )
                    d_self = _min_geom_distance_scratch(
                        m, d_chk, obs["hand"][self.arm], obs["body"], distmax=0.15
                    )
                    d_own = (
                        _min_geom_distance_scratch(
                            m,
                            d_chk,
                            obs["hand"][self.arm],
                            non_hand_arm[:4],
                            distmax=0.15,
                        )
                        if non_hand_arm
                        else 0.1
                    )
                    min_tk = min(min_tk, dtk)
                    min_env = min(min_env, denv)
                    if (
                        d_self < 0.010
                        or d_own < 0.010
                        or _has_robot_self_contact(m, d_chk, obs["robot"])
                    ):
                        self_hit = True
            # Also verify non-hand arm links stay clear of tank at q_surf
            d_chk.qpos[:] = t.data.qpos
            d_chk.qpos[t.base_qadr[0]] = bx
            d_chk.qpos[t.base_qadr[1]] = by
            if t.has_base_yaw:
                d_chk.qpos[t.base_yaw_qadr] = bw
            d_chk.qpos[t.arm_qadr[self.arm]] = q_surf
            d_chk.qpos[t.arm_qadr[self.other]] = q_other
            d_chk.qpos[t.finger_qadr[self.arm]] = 0.0
            mujoco.mj_fwdPosition(m, d_chk)
            d_nh_surf = (
                _min_geom_distance_scratch(
                    m, d_chk, non_hand_arm, obs["tank"], distmax=0.25
                )
                if non_hand_arm
                else 0.1
            )
            min_clr = min(min_tk, min_env, d_nh_surf)
            score = 10.0 * min(min_clr, 0.08) - 20.0 * (err_pre + 0.5 * err_hi)
            if min_tk < 0.008:
                score -= 60.0
            if min_env < 0.015:
                score -= 60.0
            if d_nh_surf < 0.020:
                score -= 80.0
            if self_hit:
                score -= 120.0
            if self_hit or min_env < 0.015 or min_tk < 0.008 or d_nh_surf < 0.020:
                continue
            if score > best_score:
                best_score = score
                best_tuple = (q_mid, q_hi, q_pre)

        if best_tuple is None:
            t.set_active_front_press(None, None)
            return False
        q_mid_b, q_hi_b, best_q_pre = best_tuple
        for qt_s, dm_s, mn_s, stop_d in (
            (q_hi_b, 0.028, 12, None),
            (best_q_pre, 0.020, 12, 0.036),
        ):
            self.q_arm = _move_arm_smooth(
                t,
                self.arm,
                qt_s,
                other_arm=self.other,
                q_other=q_other,
                base_se2=self.base_se2,
                dm=dm_s,
                min_steps=mn_s,
                grip_cmd=0.0,
                snap_cb=snap_cb,
                stop_on_press_touch=(stop_d is not None),
                stop_on_hand_tank_dist=stop_d,
                safe=safe,
            )

        if t.mit:
            t.set_arm(self.arm, self.q_arm)
            for _ in range(12):
                t.step(10)
        self.p_h = t.data.site_xpos[self.sid].copy()
        tk_xy0 = t.data.xpos[t.tank_body][:2].copy()
        self.tk_xy0 = tk_xy0.copy()
        for k in range(280):
            _, fn, _ = t.tank_press_contact(self.arm)
            wb, *_ = t.whole_body_tank_contacts()
            if fn > 2.0 or wb >= self.f_hi:
                break
            dh = safe.min_hand_tank_distance(self.arm)
            dz = 0.0018 if dh > 0.04 else (0.0008 if dh > 0.016 else 0.00024)
            self.p_h[2] = max(float(self.p_h[2]) - dz, float(p_tgt[2]) - 0.11)
            if t.mit and self.flash_side == "pos_y":
                # Approach speed must be limited by the measured gap. The
                # commanded pose can lead the compliant wrist by several cm.
                measured = t.data.site_xpos[self.sid]
                lead = float(np.clip((dh - 0.008) * 0.25, 0.002, 0.018))
                self.p_h[2] = max(self.p_h[2], measured[2] - lead)
                self.p_h[:2] = measured[:2] + np.clip(
                    p_tgt[:2] - measured[:2], -0.004, 0.004
                )
            # Anti-slip XY feedback during soft touchdown so tilted pad never shoves slippery tank
            if fn > 0.5:
                drift = t.data.xpos[t.tank_body][:2] - tk_xy0
                self.p_h[:2] = self.p_h[:2] - np.clip(0.25 * drift, -0.0015, 0.0015)
            q_s, _ = safe.solve_ik_current_se2(
                self.arm,
                self.p_h,
                self.rot_p,
                self.q_arm,
                iters=28,
                rot_weight=self.rw,
                site_id=self.sid,
            )
            self.q_arm = self.q_arm + np.clip(q_s - self.q_arm, -0.005, 0.005)
            actual = t.data.qpos[t.arm_qadr[self.arm]]
            self.q_arm = actual + np.clip(self.q_arm - actual, -0.045, 0.045)
            _lock_base_cmd(t, self.base_se2)
            t.set_arm(self.arm, self.q_arm)
            t.set_arm(self.other, q_other)
            t.set_gripper(self.arm, 0.0, slam_guard=False)
            t.step(4 if (dh < 0.028 or fn > 0.5) else 8)
            if snap_cb is not None and k % 6 == 0:
                snap_cb()

        self.p_anchor_xy = self.p_h[:2].copy()
        self.brace_n = 0.0
        self.contact_q = t.data.qpos[t.arm_qadr[self.arm]].copy()
        self.anchor_local = t.tank_rotmat().T @ (self.p_h - t.data.xpos[t.tank_body])
        self.engaged = True
        for _ in range(160):
            self.hold_step()
            t.step(10)
            load = t._filtered_tank_fn[self.arm]
            if (
                0.85 * self.f_lo if self.flash_side == "pos_y" else 12.0
            ) <= load <= self.f_hi and not t.metrics.first_failures_s:
                return True
            if t.metrics.first_failures_s:
                break
        self.engaged = False
        return False

    def supported(self) -> bool:
        """Require actual contact on the commanded brace throughout a pull."""
        t = self.task
        if not self.engaged or t._active_front_press != (self.arm, self.flash_side):
            return False
        contact, load, _ = t.tank_press_contact(self.arm)
        return bool(
            contact
            and load > 0
            and 12 <= t._filtered_tank_fn[self.arm] <= t.cfg.max_press_force_limit_n
        )

    def restore_support(self, arm: str) -> bool:
        """Unload the peeling hand immediately and require stable support to resume."""
        t = self.task
        t.set_arm(arm, t.data.qpos[t.arm_qadr[arm]])
        self.pauses += 1
        t.mark_stage("lost_press", 4, arm=arm, brace=self.arm, attempt=self.pauses)
        if self.pauses > 2:
            return False
        broken = getattr(t.metrics, "broken_" + self.flash_side)
        stable = 0
        for _ in range(50):
            self.hold_step()
            t.step(5)
            both, load, *_ = t.flash_clamp_detail(arm, self.flash_side)
            if (
                t.metrics.first_failures_s
                or not both
                or load < 25
                or getattr(t.metrics, "broken_" + self.flash_side) != broken
            ):
                return False
            stable = (
                stable + 1
                if self.supported() and t._filtered_tank_fn[self.arm] >= 0.8 * self.f_lo
                else 0
            )
            if stable >= 5 and measure_bite(t, arm, self.flash_side)[1] >= 0.004:
                t.mark_stage(
                    "resume",
                    2,
                    arm=arm,
                    brace=self.arm,
                    press_n=float(t._filtered_tank_fn[self.arm]),
                )
                return True
        return False

    def hold_step(
        self, oppose_dir_xy: np.ndarray | None = None, peel_force_n: float = 0.0
    ) -> None:
        """One closed-loop press-hold + anti-slip servo update."""
        t = self.task
        if not self.engaged:
            return
        # Zero-drift anti-slip feedback: counter actual tank slip instead of pushing blindly
        drift_xy = t.data.xpos[t.tank_body][:2] - self.tk_xy0
        corr_xy = -np.clip(0.70 * drift_xy, -0.025, 0.025)
        shift_xy = corr_xy
        if oppose_dir_xy is not None and peel_force_n > 14.0:
            od = np.asarray(oppose_dir_xy[:2], dtype=np.float64)
            n = float(np.linalg.norm(od))
            if n > 1e-6:
                alpha = float(np.clip((peel_force_n - 14.0) / 36.0, 0.0, 1.0))
                shift_xy = corr_xy + (od / n) * (self.oppose_shift_m * alpha)

        live = t.data.xpos[t.tank_body] + t.tank_rotmat() @ self.anchor_local
        self.p_h[:2] = live[:2] + np.clip(
            self.p_anchor_xy + shift_xy - live[:2], -0.012, 0.012
        )
        ptop = float(t._last_press_top_fn)
        fn = float(t._filtered_tank_fn[self.arm])
        wb = float(t._wb_peak_fn_step)
        f_hi = self.f_hi
        if (
            (self.flash_side == "pos_y" or self.follow_tail or self.joint_preload)
            and t.mit
            and (fn > 1 or self.brace_n > 0)
        ):
            # Map the pad load to a joint preload using the calibrated MIT stiffness.
            target = min(26.0, self.f_hi) if self.follow_tail else self.f_hi - 2.0
            if fn > f_hi or wb > f_hi + 4:
                target = self.f_lo * 0.6
            self.brace_n += float(np.clip(target - self.brace_n, -3.0, 1.0))
            jac = np.zeros((3, t.model.nv))
            mujoco.mj_jacSite(t.model, t.data, jac, None, self.sid)
            err = self.p_h[:2] - t.data.site_xpos[self.sid, :2]
            force = np.r_[np.clip(800 * err, -6.0, 6.0), -self.brace_n]
            if self.edge_push_start_s is not None and t.metrics.broken_neg_y == 15:
                r = t.tank_rotmat()
                pad = (t.data.site_xpos[self.sid] - t.data.xpos[t.tank_body]) @ r
                ramp = min(1.0, (t.data.time - self.edge_push_start_s) / 0.20)
                turn = np.clip((-pad[1] - 0.42) * 50, 0.0, 1.0)
                push = np.array([0.0, -17.0, -3.0]) + turn * np.array([0.0, 33.0, -1.0])
                force = force + r @ (ramp * push)
            elif (
                self.edge_push_start_s is not None and 16 <= t.metrics.broken_neg_y < 19
            ):
                force = force + t.tank_rotmat() @ np.array([0.0, 20.0, -10.0])
            kp = t.mit.kp.reshape(2, 7)["LR".index(self.arm)]
            delta = jac[:, t.arm_dofadr[self.arm]].T @ force / kp
            actual = t.data.qpos[t.arm_qadr[self.arm]]
            rate = 0.003 if self.follow_tail else 0.0008
            self.contact_q += np.clip(actual - self.contact_q, -rate, rate)
            desired = self.contact_q + delta
            self.q_arm += np.clip(desired - self.q_arm, -0.006, 0.006)
            t.set_arm(self.arm, self.q_arm)
            t.set_gripper(self.arm, 0.0, slam_guard=False)
            return
        if fn > f_hi + 2.0 or wb > f_hi + 4.0 or ptop > f_hi + 2.0:
            self.p_h[2] += 0.0012
        elif fn > f_hi - 1.5 or ptop > f_hi - 1.5:
            self.p_h[2] += 0.0006
        elif fn < self.f_lo and wb < self.f_lo + 4.0 and ptop < self.f_lo + 2.0:
            self.p_h[2] = max(
                float(self.p_h[2]) - (0.0008 if fn < 10 else 0.00045),
                float(self.p_tgt[2]) - 0.12,
            )

        q_s, _ = self.safe.solve_ik_current_se2(
            self.arm,
            self.p_h,
            self.rot_p,
            self.q_arm,
            iters=24,
            rot_weight=self.rw,
            site_id=self.sid,
        )
        self.q_arm = self.q_arm + np.clip(q_s - self.q_arm, -0.006, 0.006)
        actual = t.data.qpos[t.arm_qadr[self.arm]]
        self.q_arm = actual + np.clip(self.q_arm - actual, -0.065, 0.065)
        _lock_base_cmd(t, self.base_se2)
        t.set_arm(self.arm, self.q_arm)
        t.set_gripper(self.arm, 0.0, slam_guard=False)

    def release_high(self, *, snap_cb: Callable[[], None] | None = None) -> np.ndarray:
        """Lift silicone pad straight up off the tank before retracting."""
        self.engaged = False
        # Only lift straight up gently off the tank without dragging across the other arm
        p_now = self.task.data.site_xpos[self.sid].copy()
        p_up = p_now + np.array([0.0, 0.0, 0.22], dtype=np.float64)
        q_now = self.task.data.qpos[self.task.arm_qadr[self.arm]].copy()
        q_up, _ = self.safe.solve_ik_current_se2(
            self.arm,
            p_up,
            self.rot_p,
            q_now,
            iters=60,
            rot_weight=0.15,
            site_id=self.sid,
        )
        result = _move_arm_smooth(
            self.task,
            self.arm,
            q_up,
            other_arm=self.other,
            q_other=self.task.data.qpos[self.task.arm_qadr[self.other]].copy(),
            base_se2=self.base_se2,
            dm=0.009 if self.flash_side == "neg_y" else 0.012,
            min_steps=10,
            snap_cb=snap_cb,
        )
        self.task.set_active_front_press(None, None)
        self.task.mark_stage("release_press", 0, arm=self.arm)
        return result


def _clear_transit(
    task: TankDeflashTask,
    arm: str,
    start: np.ndarray,
    goal: np.ndarray,
    other_q: np.ndarray,
    obs: dict,
    env: list[int],
) -> list[np.ndarray] | None:
    """Search short approach paths with the camera bracket and the parked hand included."""
    m, d = task.model, mujoco.MjData(task.model)
    other = "R" if arm == "L" else "L"
    d.qpos[:] = task.data.qpos
    d.qpos[task.arm_qadr[other]] = other_q
    d.qpos[task.finger_qadr[arm]] = task.finger_open

    def clear(a: np.ndarray, b: np.ndarray) -> bool:
        n = max(4, int(np.ceil(np.max(np.abs(b - a)) / 0.10)))
        for q in np.linspace(a, b, n + 1):
            d.qpos[task.arm_qadr[arm]] = q
            mujoco.mj_fwdPosition(m, d)
            if (
                _min_geom_distance_scratch(
                    m, d, obs["hand"][arm], obs["body"], distmax=0.03
                )
                < 0.025
            ):
                return False
            if _has_robot_self_contact(m, d, obs["robot"]):
                return False
            for obstacles, margin in (
                (env, 0.016),
                (obs["tank"], 0.022),
                (obs["arm"][other], 0.035),
            ):
                if (
                    _min_geom_distance_scratch(
                        m, d, obs["arm"][arm], obstacles, distmax=0.05
                    )
                    < margin
                ):
                    return False
        return True

    if clear(start, goal):
        return [goal]
    mid = 0.5 * (start + goal)
    for shoulder in (-0.95, -1.35, -0.55):
        for elbow in (-2.35, -1.75):
            waypoint = mid.copy()
            waypoint[1], waypoint[3] = shoulder, elbow
            if clear(start, waypoint) and clear(waypoint, goal):
                return [waypoint, goal]
    return None


def _approach_points(
    task: TankDeflashTask,
    side: str,
    edge: np.ndarray,
    axis: np.ndarray,
    bite: np.ndarray,
    handoff: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the open lower jaw outside the loose edge throughout descent."""
    table = task.layout["table_height"]
    if handoff:
        west = side == "pos_y"
        pre = bite - axis * (0.095 if west else 0.096)
        pre[2] = max(pre[2], table + (0.069 if west else 0.078))
        hover = pre.copy()
        hover[2] = max(bite[2] + 0.16, table + 0.30)
        return pre, hover
    pre = edge - axis * 0.030
    pre[2] = max(pre[2] + 0.012, table + 0.068)
    if side == "pos_y":
        outward = task.tank_rotmat()[:, 1]
        pre += outward * max(0.0, 0.091 - np.dot(pre - edge, outward))
        hover = pre.copy()
    else:
        hover = bite.copy()
    hover[2] = max(bite[2] + 0.16, table + 0.30)
    return pre, hover


def plan_fixed_base_grasp(
    task: TankDeflashTask,
    safe: SafeMotionController,
    arm: str,
    side: str,
    cand_cols: tuple[int, ...],
    base_se2: tuple[float, float, float],
    q_other: np.ndarray,
    *,
    bite_depth: float = 0.030,
    start_q: np.ndarray | None = None,
    handoff: bool = False,
) -> dict[str, Any] | None:
    """Select the highest-clearance surface-normal grasp on live deformed flash geometry."""
    fmeta = task.flex_sides[side]
    nu, nv = int(fmeta["nu"]), int(fmeta["nv"])
    vn = task.flex_vertices_world(side).reshape(nv, nu, 3)
    tz = float(task.layout["table_height"])
    other = "R" if arm == "L" else "L"
    obs = _build_obstacle_geoms(task)
    m = task.model
    d = mujoco.MjData(m)
    env_gids = _all_env_geoms(task, obs)
    bx, by, bw = base_se2

    q_cur_arm = (
        task.data.qpos[task.arm_qadr[arm]].copy() if start_q is None else start_q
    )
    if arm == "R":
        ik_seeds = (
            task.ergo_seed[arm],
            q_cur_arm,
            _READY_Q_R,
            np.array([-0.32, -0.14, 1.42, -1.68, 1.57, 0.0, 0.0], dtype=np.float64),
            np.array([-0.10, -0.25, 0.90, -1.60, 0.80, 0.0, 0.0], dtype=np.float64),
        )
    else:
        ik_seeds = (
            task.ergo_seed[arm],
            q_cur_arm,
            _READY_Q_L,
            np.array([0.32, -0.14, -1.42, -1.68, -1.57, 0.0, 0.0], dtype=np.float64),
            np.array([0.10, -0.25, -0.90, -1.60, -0.80, 0.0, 0.0], dtype=np.float64),
        )

    best: dict[str, Any] | None = None
    best_score = -1e9
    valid_cols = [c for c in cand_cols if 1 <= c <= nu - 2]

    for col in valid_cols:
        p5 = vn[nv - 2, col].copy()
        p6 = vn[nv - 1, col].copy()
        if float(p6[2]) < tz + 0.04:
            continue
        z_in = p5 - p6
        z_norm = float(np.linalg.norm(z_in))
        if z_norm < 1e-5:
            continue
        z_in /= z_norm
        du = vn[nv - 2, col + 1] - vn[nv - 2, col - 1]
        n_sheet = np.cross(du, z_in)
        if float(n_sheet[2]) < 0.0:
            n_sheet = -n_sheet
        n_norm = float(np.linalg.norm(n_sheet))
        if n_norm < 1e-5:
            n_sheet = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            n_sheet /= n_norm
        # Project neighboring edge samples into the jaw frame to estimate shared coverage.
        variants = []
        for depth in (bite_depth, bite_depth + 0.008):
            for pitch in (0, -10, 10, -25):
                for roll in (0, -8, 8):
                    theta = math.radians(pitch)
                    axis = z_in * math.cos(theta) + n_sheet * math.sin(theta)
                    rot = _rot_with_local_roll(tool_rot(axis, n_sheet), roll)
                    patch = vn[-2:, col - 1 : col + 2].reshape(-1, 3)
                    local = (patch - p6) @ rot
                    coverage = float(
                        np.mean(
                            (np.abs(local[:, 1]) < 0.012)
                            & (np.abs(local[:, 0]) < 0.032)
                        )
                    )
                    projected = float(depth * np.dot(z_in, axis))
                    variants.append(
                        (
                            coverage + 5 * projected - 0.003 * abs(roll),
                            depth,
                            axis,
                            rot[:, 1],
                            pitch,
                            roll,
                        )
                    )
        ranked = sorted(variants, key=lambda v: -v[0])
        choices = [
            ranked[0],
            next(v for v in ranked if v[1] != ranked[0][1]),
            next(v for v in ranked if v[4] != ranked[0][4]),
        ]
        if not handoff and arm == "L" and side == "pos_y" and z_in[2] > 0.35:
            # A drooping edge can point up into an unreachable wrist orientation.
            # Approach across the slope while retaining the measured sheet normal.
            for pitch in (-12, -24):
                for angle in (-30, 0, 30):
                    tilt = np.deg2rad(pitch)
                    axis = task.tank_rotmat() @ [
                        np.sin(np.deg2rad(angle)),
                        -np.cos(np.deg2rad(angle)),
                        0,
                    ]
                    axis = axis * np.cos(tilt) + np.array([0, 0, np.sin(tilt)])
                    quality = float(
                        0.6
                        + 0.3 * np.dot(axis, z_in)
                        - 0.5 * abs(np.dot(axis, n_sheet))
                    )
                    choices.append((quality, bite_depth, axis, n_sheet, pitch, 0))
        if handoff:
            # Approach the hanging end across the slope, from the free side.
            west = side == "pos_y"
            final_clip = not west and col == 12
            if west:
                azimuth, pitch = 60.0, -6.0
            elif col == 14:
                azimuth, pitch = 0.0, -10.0
            else:
                azimuth, pitch = 25.0, -10.0 if final_clip else 0.0
            yaw, elev = np.deg2rad([azimuth, pitch])
            direction = -1.0 if west else 1.0
            rotation = task.tank_rotmat()
            axis = rotation @ np.array(
                [
                    direction * np.sin(yaw) * np.cos(elev),
                    direction * np.cos(yaw) * np.cos(elev),
                    np.sin(elev),
                ]
            )
            normal = n_sheet
            if west:
                normal = rotation @ [-np.cos(yaw) * 0.55, np.sin(yaw) * 0.55, 1.0]
            elif final_clip:
                normal = rotation @ [0, 0, 1]
            choices = [(1.0, bite_depth, axis, normal, pitch, 0)]
        for quality, depth, axis, normal, pitch, roll in choices:
            p_lb = p6 + z_in * depth
            p_lb[2] = max(p_lb[2], tz + 0.058)
            p_lp, p_lh = _approach_points(task, side, p6, axis, p_lb, handoff)
            if float(p_lb[2]) < tz + 0.04 or float(p_lp[2]) < tz + 0.04:
                continue

            for y_sign in (+1.0, -1.0):
                rot_tgt = tool_rot(axis, y_sign * normal)
                for sd in ik_seeds:
                    q_lb, err_lb = safe.solve_ik_current_se2(
                        arm, p_lb, rot_tgt, sd, iters=110, rot_weight=0.35
                    )
                    if err_lb > 0.020:
                        continue
                    q_lp, err_lp = safe.solve_ik_current_se2(
                        arm, p_lp, rot_tgt, q_lb, iters=90, rot_weight=0.30
                    )
                    if err_lp > 0.032 or float(np.max(np.abs(q_lp - q_lb))) > 1.45:
                        continue
                    q_lh, err_lh = safe.solve_ik_current_se2(
                        arm, p_lh, rot_tgt, q_lp, iters=90, rot_weight=0.15
                    )
                    if err_lh > 0.036 or float(np.max(np.abs(q_lh - q_lp))) > 1.80:
                        continue

                    min_clr = 1.0
                    clear_ok = True
                    for q_chk, req_env, req_tk, g_val in (
                        (q_lh, 0.010, 0.008, float(task.finger_open)),
                        (0.5 * (q_lh + q_lp), 0.008, 0.006, float(task.finger_open)),
                        (q_lp, 0.006, 0.005, float(task.finger_open)),
                        (0.5 * (q_lp + q_lb), 0.005, 0.003, float(task.finger_open)),
                        (q_lb, 0.004, 0.002, float(task.finger_open)),
                        (q_lb, 0.004, 0.002, float(task.finger_closed)),
                    ):
                        d.qpos[:] = task.data.qpos
                        d.qpos[task.base_qadr[0]] = bx
                        d.qpos[task.base_qadr[1]] = by
                        if task.has_base_yaw:
                            d.qpos[task.base_yaw_qadr] = bw
                        d.qpos[task.arm_qadr[arm]] = q_chk
                        d.qpos[task.arm_qadr[other]] = q_other
                        d.qpos[task.finger_qadr[arm]] = g_val
                        mujoco.mj_fwdPosition(m, d)
                        d_body = _min_geom_distance_scratch(
                            m, d, obs["hand"][arm], obs["body"], distmax=0.15
                        )
                        if d_body < 0.003 or _has_robot_self_contact(
                            m, d, obs["robot"]
                        ):
                            clear_ok = False
                            break
                        d_env = _min_geom_distance_scratch(
                            m, d, obs["arm"][arm], env_gids, distmax=0.15
                        )
                        if d_env < req_env:
                            clear_ok = False
                            break
                        d_tk = _min_geom_distance_scratch(
                            m, d, obs["arm"][arm], obs["tank"], distmax=0.15
                        )
                        if d_tk < req_tk:
                            clear_ok = False
                            break
                        d_arms = _min_geom_distance_scratch(
                            m, d, obs["arm"][arm], obs["arm"][other], distmax=0.15
                        )
                        if d_arms < 0.014:
                            clear_ok = False
                            break
                        min_clr = min(min_clr, d_body, d_env, d_tk, d_arms)

                    if not clear_ok:
                        continue
                    lo, hi = task.arm_limits[arm]
                    path = np.stack([q_lh, q_lp, q_lb])
                    margin = float(np.min(np.minimum(path - lo, hi - path)))
                    if margin < 0:
                        continue
                    score = (
                        quality
                        + 0.4 * min(margin, 0.2)
                        - 8 * err_lh
                        - 0.025 * valid_cols.index(col)
                        + 14.0 * min(min_clr, 0.06)
                        - 25.0 * (err_lb + err_lp)
                        + (0.04 if y_sign > 0 else 0.0)
                    )
                    if score > best_score:
                        if (side == "pos_y" or handoff) and _clear_transit(
                            task, arm, q_cur_arm, q_lh, q_other, obs, env_gids
                        ) is None:
                            continue
                        best_score = score
                        best = {
                            "col": int(col),
                            "rot_target": rot_tgt,
                            "handoff": handoff,
                            "z_in": z_in,
                            "n_sheet": n_sheet,
                            "y_sign": float(y_sign),
                            "p_lb": p_lb,
                            "p_lp": p_lp,
                            "p_lh": p_lh,
                            "q_lb": q_lb,
                            "q_lp": q_lp,
                            "q_lh": q_lh,
                            "min_clearance": float(min_clr),
                            "bite_depth": depth,
                            "pitch_deg": pitch,
                            "roll_deg": roll,
                            "joint_margin": margin,
                        }
                    break
        if (
            best is not None
            and valid_cols.index(col) >= 2
            and best["min_clearance"] >= 0.025
        ):
            break
    return best


def _move_arm_cartesian_safe(
    task: TankDeflashTask,
    safe: SafeMotionController,
    arm: str,
    p_target: np.ndarray,
    rot_target: np.ndarray | None,
    *,
    other_arm: str,
    q_other: np.ndarray,
    base_se2: tuple[float, float, float],
    grip_cmd: float | None = None,
    press_cb: Callable[[], None] | None = None,
    snap_cb: Callable[[], None] | None = None,
    min_transit_z_above_table: float = 0.44,
    max_world_x: float = 1.42,
) -> np.ndarray:
    """Move ``arm`` to ``(p_target, rot_target)`` along a high Cartesian arc without branch-flip arcs."""
    p0 = task.data.site_xpos[task.tcp_site[arm]].copy()
    pt = np.asarray(p_target, dtype=np.float64).copy()
    tz = float(task.layout["table_height"])
    z_hi = max(float(p0[2]), float(pt[2]), tz + float(min_transit_z_above_table))
    p_mid = np.array(
        [
            min(0.5 * (float(p0[0]) + float(pt[0])), float(max_world_x)),
            0.5 * (float(p0[1]) + float(pt[1])),
            z_hi,
        ],
        dtype=np.float64,
    )
    q_cur = task.data.qpos[task.arm_qadr[arm]].copy()
    waypoints: list[tuple[np.ndarray, np.ndarray | None, float]] = []
    if float(np.linalg.norm(p0 - pt)) > 0.10:
        waypoints.append((p_mid, None, 0.0))
    waypoints.append((pt, rot_target, 0.14 if rot_target is not None else 0.0))

    for wp, wr, rw in waypoints:
        p_start = task.data.site_xpos[task.tcp_site[arm]].copy()
        dist = float(np.linalg.norm(wp - p_start))
        n_steps = max(10, int(np.ceil(dist / 0.024)))
        for k in range(1, n_steps + 1):
            u = _q5(k / float(n_steps))
            p_cmd = p_start + (wp - p_start) * u
            p_cmd[0] = min(float(p_cmd[0]), float(max_world_x))
            p_cmd[2] = max(float(p_cmd[2]), tz + 0.18)
            q_sol, _ = safe.solve_ik_current_se2(
                arm,
                p_cmd,
                wr,
                q_cur,
                iters=32,
                rot_weight=rw * u if wr is not None else 0.0,
            )
            q_cur = q_cur + np.clip(q_sol - q_cur, -0.042, 0.042)
            _lock_base_cmd(task, base_se2)
            if press_cb is not None:
                press_cb()
            else:
                _set_arm_gcomp(task, other_arm, q_other)
            _set_arm_gcomp(task, arm, q_cur)
            if grip_cmd is not None:
                task.set_gripper(arm, float(grip_cmd), slam_guard=False)
            task.step(10)
            if snap_cb is not None and k % 3 == 0:
                snap_cb()
    return task.data.qpos[task.arm_qadr[arm]].copy()


def measure_bite(task: TankDeflashTask, arm: str, side: str) -> tuple[float, float]:
    """Estimate material column and minimum jaw bite from loaded flex contacts."""
    nu = int(task.flex_sides[side]["nu"])
    verts = task.flex_vertices_world(side).reshape(-1, nu, 3)
    ear = (
        task.ear_vertices_world().reshape(-1, int(task.ear_meta["nu"]), 3)
        if side == "neg_y" and task.has_neg_y_ear
        else None
    )
    jaws = task.finger_geom_ids[arm]
    hits = [[], []]
    force = np.zeros(6)
    for ci, contact in enumerate(task.data.contact):
        on_ear = ear is not None and task.ear_flex_id in contact.flex
        mesh = ear if on_ear else verts
        if not on_ear and task.flex_id[side] not in contact.flex:
            continue
        for j, ids in enumerate(jaws):
            if contact.geom1 not in ids and contact.geom2 not in ids:
                continue
            mujoco.mj_contactForce(task.model, task.data, ci, force)
            if abs(force[0]) < 0.1:
                continue
            col = int(
                np.argmin(np.linalg.norm(mesh - contact.pos, axis=2)) % mesh.shape[1]
            )
            axis = mesh[-2, col] - mesh[-1, col]
            depth = np.dot(contact.pos - mesh[-1, col], axis) / max(
                np.linalg.norm(axis), 1e-8
            )
            hits[j].append((col if not on_ear else nu - 2, depth))
    if not all(hits):
        return -1.0, 0.0
    return float(np.median([c for jaw in hits for c, _ in jaw])), min(
        max(d for _, d in jaw) for jaw in hits
    )


def _ear_pose(task: TankDeflashTask) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ear = task.ear_vertices_world().reshape(-1, int(task.ear_meta["nu"]), 3)
    tank = task.tank_rotmat()
    bite = (ear[-3, -2] + ear[-2, -1]) * 0.5 + tank @ [0.009, 0, 0.004]
    pre = bite + tank @ [0.07, 0, 0.024]
    pre[2] = max(pre[2], task.z_above_table(0.078))
    rot = tool_rot(tank @ [-0.92, 0.35, -0.20], (0, 0, -1))
    return bite, pre, rot


def _ear_plan(
    task: TankDeflashTask, safe: SafeMotionController
) -> dict[str, Any] | None:
    bite, pre, rot = _ear_pose(task)
    seed = np.array([-0.32, -0.14, 1.42, -1.68, 1.57, 0, 0])
    qb, error = safe.solve_ik_current_se2(
        "R", bite, rot, seed, iters=120, rot_weight=0.22
    )
    qm, _ = safe.solve_ik_current_se2("R", pre, rot, qb, iters=100, rot_weight=0.22)
    qp, _ = safe.solve_ik_current_se2(
        "R", pre + [0, 0, 0.16], rot, qm, iters=80, rot_weight=0.14
    )
    qh, _ = safe.solve_ik_current_se2(
        "R", pre + [0, 0, 0.32], None, qp, iters=80, rot_weight=0
    )
    if error > 0.02:
        return None
    return {
        "ear": True,
        "col": int(task.flex_sides["neg_y"]["nu"]) - 2,
        "rot_target": rot,
        "q_lb": qb,
        "q_lp": qm,
        "q_lh": qh,
        "q_pre": qp,
        "y_sign": -1.0,
    }


def _support_edge(
    task: TankDeflashTask, safe: SafeMotionController, col: int, q_arm: np.ndarray
) -> np.ndarray:
    """Enter below the settled edge with open jaws and lift only into the gap."""
    sid = task.tcp_site["L"]
    origin = task.data.site_xpos[sid].copy()
    rot = task.data.site_xmat[sid].reshape(3, 3).copy()
    nu = int(task.flex_sides["pos_y"]["nu"])
    edge = task.flex_vertices_world("pos_y").reshape(-1, nu, 3)[-1, col].copy()
    pos = edge + task.tank_rotmat() @ [-0.04, -0.006, -0.008]
    pos[2] = max(pos[2], task.z_above_table(0.069))
    lower = 1 if rot[2, 1] > 0 else 2
    task.mark_stage("support_edge", 0, arm="L", col=col, lower_jaw=lower)
    broken = task.metrics.broken_pos_y
    for k in range(100):
        point = origin + (pos - origin) * np.clip(
            [(k - 24) / 40, (k - 24) / 40, (k + 1) / 16], 0, 1
        )
        if k >= 77:
            point[2] += np.clip((k - 77) / 12, 0, 1) * 0.009
        qs, _ = safe.solve_ik_current_se2(
            "L", point, rot, q_arm, iters=35, rot_weight=0.35
        )
        q_arm += np.clip(qs - q_arm, -0.006, 0.006)
        task.set_arm("L", q_arm)
        task.step(10)
        if task.metrics.broken_pos_y != broken or task.metrics.first_failures_s:
            task.metrics.first_failures_s.setdefault(
                "unsafe_handoff", float(task.data.time)
            )
            break
    return q_arm


def _execute_planned_clamp(
    task: TankDeflashTask,
    safe: SafeMotionController,
    arm: str,
    side: str,
    plan: dict[str, Any],
    *,
    base_se2: tuple[float, float, float],
    press: BimanualCoupledPress,
    target_fn: float = 195.0,
    snap_cb: Callable[[], None] | None = None,
) -> tuple[np.ndarray, float, bool]:
    """Execute the clearance-verified surface-normal straddle clamp with y_sign-aware retry."""
    other = "R" if arm == "L" else "L"
    tz = float(task.layout["table_height"])
    fmeta = task.flex_sides[side]
    nu_f, nv_f = int(fmeta["nu"]), int(fmeta["nv"])
    col = int(plan["col"])
    rot_tgt = np.asarray(plan["rot_target"], dtype=np.float64)
    z_ax = rot_tgt[:, 2]
    y_sign = float(plan.get("y_sign", 1.0))
    bite_depth = float(plan.get("bite_depth", 0.030))
    g1_id = mujoco.mj_name2id(
        task.model, mujoco.mjtObj.mjOBJ_GEOM, f"{arm}_jaw1_serrated_pad_col"
    )
    g2_id = mujoco.mj_name2id(
        task.model, mujoco.mjtObj.mjOBJ_GEOM, f"{arm}_jaw2_serrated_pad_col"
    )

    def _pcb() -> None:
        press.hold_step(oppose_dir_xy=None, peel_force_n=0.0)

    safe.ramp_gripper(arm, float(task.finger_open), steps=2, substeps=5)
    obs = _build_obstacle_geoms(task)
    route = _clear_transit(
        task,
        arm,
        task.data.qpos[task.arm_qadr[arm]],
        plan["q_lh"],
        task.data.qpos[task.arm_qadr[other]],
        obs,
        _all_env_geoms(task, obs),
    )
    if route is None:
        task.mark_stage("transit_blocked", 0, arm=arm, col=col)
        return task.arm_target(arm), float(task.finger_open), False
    for waypoint in route:
        _move_arm_smooth(
            task,
            arm,
            waypoint,
            other_arm=other,
            q_other=press.q_arm,
            base_se2=base_se2,
            dm=0.022,
            min_steps=14,
            grip_cmd=float(task.finger_open),
            press_cb=_pcb,
            snap_cb=snap_cb,
        )

    if plan.get("ear"):
        approach = _clear_transit(
            task,
            arm,
            task.data.qpos[task.arm_qadr[arm]],
            plan["q_pre"],
            task.data.qpos[task.arm_qadr[other]],
            obs,
            _all_env_geoms(task, obs),
        )
        if approach is None:
            task.mark_stage("transit_blocked", 0, arm=arm, col=col)
            return task.arm_target(arm), float(task.finger_open), False
        for waypoint in approach:
            _move_arm_smooth(
                task,
                arm,
                waypoint,
                other_arm=other,
                q_other=press.q_arm,
                base_se2=base_se2,
                dm=0.020,
                min_steps=14,
                grip_cmd=float(task.finger_open),
                press_cb=_pcb,
                snap_cb=snap_cb,
            )
    dz_cur = 0.0
    q_arm = task.data.qpos[task.arm_qadr[arm]].copy()
    qg = float(task.finger_open)
    clamped, fn, n1, n2 = False, 0.0, 0, 0

    scoop = side == "pos_y" and plan.get("handoff", False)
    for attempt in range(1 if scoop else 2):
        vn = task.flex_vertices_world(side).reshape(nv_f, nu_f, 3)
        p6 = vn[nv_f - 1, col].copy()
        p_lb = (
            p6
            + plan.get("z_in", z_ax) * bite_depth
            + np.array([0.0, 0.0, dz_cur], dtype=np.float64)
        )
        p_lb[2] = max(p_lb[2], tz + 0.058)
        p_lp, p_lh = _approach_points(
            task, side, p6, z_ax, p_lb, plan.get("handoff", False)
        )
        p_lp[2] = max(p_lp[2] + dz_cur, tz + 0.068)

        q_lb, _ = safe.solve_ik_current_se2(
            arm, p_lb, rot_tgt, plan["q_lb"], iters=100, rot_weight=0.35
        )
        q_lp, _ = safe.solve_ik_current_se2(
            arm, p_lp, rot_tgt, q_lb, iters=85, rot_weight=0.30
        )
        q_lh, _ = safe.solve_ik_current_se2(
            arm, p_lh, rot_tgt, q_lp, iters=80, rot_weight=0.15
        )
        seq = (
            ((q_lh, 0.016, 8), (q_lp, 0.018, 14), (q_lb, 0.012, 14))
            if attempt == 0
            else ((q_lp, 0.016, 10), (q_lb, 0.012, 14))
        )
        if plan.get("ear"):
            p_lb, p_lp, rot_tgt = _ear_pose(task)
            p_lb[2] += dz_cur
            q_lb, _ = safe.solve_ik_current_se2(
                arm, p_lb, rot_tgt, plan["q_lb"], iters=110, rot_weight=0.22
            )
            q_lp, _ = safe.solve_ik_current_se2(
                arm, p_lp, rot_tgt, q_lb, iters=90, rot_weight=0.22
            )
            seq = ((q_lp, 0.018, 14), (q_lb, 0.012, 20))
        if scoop:
            seq = seq[:-1]
        for qt, dm, mn in seq:
            q_arm = _move_arm_smooth(
                task,
                arm,
                qt,
                other_arm=other,
                q_other=press.q_arm,
                base_se2=base_se2,
                dm=dm,
                min_steps=mn,
                grip_cmd=float(task.finger_open),
                press_cb=_pcb,
                snap_cb=snap_cb,
            )

        for _ in range(12):
            _pcb()
            task.step(10)
        if not plan.get("ear"):
            if scoop:
                q_arm = _support_edge(task, safe, col, q_arm)
                if task.metrics.first_failures_s:
                    return q_arm, qg, False
            live = task.flex_vertices_world(side).reshape(nv_f, nu_f, 3)
            tid = task.tcp_site[arm]
            projected = (
                live[-2:, col] - task.data.site_xpos[tid]
            ) @ task.data.site_xmat[tid].reshape(3, 3)
            miss = float(np.mean(projected[:, 1]))
            gap = -float(np.mean(task.gripper_qpos(arm)))
            if abs(miss) > max(0.007, gap):
                task.mark_stage(
                    "outside_jaws", 1, arm=arm, col=col, offset_m=miss, attempt=attempt
                )
                if attempt == 0:
                    dz_cur = float(np.clip(miss * rot_tgt[2, 1], -0.014, 0.014))
                    continue
                return task.arm_target(arm), float(task.finger_open), False
        task.mark_stage("close", 1, arm=arm, side=side, col=col, attempt=attempt)
        q_arm_ctrl = task.arm_target(arm)
        qg, *_ = safe.close_gripper_force_capped(
            arm,
            side,
            target_fn=target_fn,
            max_fn=target_fn + 25.0,
            q_arm=q_arm_ctrl,
            press_cb=_pcb,
            record_every=3,
        )
        q_arm = task.data.qpos[task.arm_qadr[arm]].copy()
        clamped, fn, n1, n2 = task.flash_clamp_detail(arm, side)
        actual, depth = measure_bite(task, arm, side)
        task.mark_stage(
            "bite",
            1,
            arm=arm,
            col=actual,
            depth_m=float(depth),
            jaws=[n1, n2],
            force_n=float(fn),
        )
        plan.update(actual_col=actual, actual_depth=float(depth), attempt=attempt)
        if (
            clamped
            and fn >= max(25, 0.65 * target_fn)
            and abs(actual - col) <= 2
            and depth >= 0.004
        ):
            if side == "pos_y":
                # Wait for the other hand to settle before applying even the test load.
                return q_arm, qg, True
            p = task.data.site_xpos[task.tcp_site[arm]].copy()
            p[2] += 0.004
            trial, _ = safe.solve_ik_current_se2(
                arm, p, rot_tgt, q_arm, iters=30, rot_weight=0.3
            )
            for _ in range(8):
                _pcb()
                task.set_arm(arm, trial)
                task.step(10)
                both, load, *_ = task.flash_clamp_detail(arm, side)
                if not both or load < 25:
                    break
            else:
                after, remaining = measure_bite(task, arm, side)
                if remaining >= 0.004 and abs(after - actual) <= 1.5:
                    return trial, qg, True
        if attempt == 0:
            if side == "pos_y" and clamped and depth < 0.004:
                bite_depth += min(0.009, 0.006 - depth)
            safe.ramp_gripper(arm, float(task.finger_open), steps=3, substeps=5)
            # jaw1 (-Y_pgc) is lower when y_sign > 0 and upper when y_sign < 0
            if n1 > n2:
                dz_cur -= 0.014 * y_sign
            elif n2 > n1:
                dz_cur += 0.014 * y_sign
            else:
                vn_now = task.flex_vertices_world(side).reshape(nv_f, nu_f, 3)
                j_mid_z = (
                    0.5
                    * (
                        float(task.data.geom_xpos[g1_id, 2])
                        + float(task.data.geom_xpos[g2_id, 2])
                    )
                    if (g1_id >= 0 and g2_id >= 0)
                    else float(task.data.site_xpos[task.tcp_site[arm], 2])
                )
                dz_cur += float(
                    np.clip(float(vn_now[nv_f - 1, col, 2]) - j_mid_z, -0.025, 0.025)
                )

    _lock_base_cmd(task, base_se2)
    return q_arm, float(qg), False


def _release_sheet(
    task: TankDeflashTask,
    safe: SafeMotionController,
    arm: str,
    side: str,
    press: BimanualCoupledPress,
    *,
    tangent_exit: bool = False,
) -> bool:
    """Clear the jaw tips before raising the wrist, including the gripper dead time."""
    task.mark_stage("release_sheet", 4, arm=arm, side=side)
    broken = task.metrics.broken_pos_y
    sid = task.tcp_site[arm]
    q = task.data.qpos[task.arm_qadr[arm]].copy()
    task.set_arm(arm, q)
    task.set_gripper(arm, task.finger_open, slam_guard=False)
    for _ in range(30):
        press.hold_step()
        task.step(10)
        if task.metrics.first_failures_s or (
            side == "pos_y" and task.metrics.broken_pos_y != broken
        ):
            return False
        if np.max(task.gripper_qpos(arm)) < task.finger_open + 0.002:
            break
    else:
        return False
    origin = task.data.site_xpos[sid].copy()
    axis = task.data.site_xmat[sid].reshape(3, 3)[:, 2].copy()
    retract = -axis
    if tangent_exit:
        direction = np.array([-0.8, 1.0, -0.7])
        retract = task.tank_rotmat() @ direction / np.linalg.norm(direction)
    # An open jaw can still carry the sheet on the wrist camera bracket.
    arm_geoms = set(task.arm_all_geom_ids[arm])
    clear_ticks = 0
    distance = 0.18 if side == "pos_y" else 0.21
    for k in range(85 if side == "pos_y" else 95):
        p = origin + retract * min(distance, (k + 1) * 0.0035)
        p[2] = max(p[2], task.z_above_table(0.066))
        goal, _ = safe.solve_ik_current_se2(arm, p, None, q, iters=25, rot_weight=0)
        q += np.clip(goal - q, -0.013, 0.013)
        press.hold_step()
        task.set_arm(arm, q)
        task.step(10)
        _, load, *_ = task.flash_clamp_detail(arm, side)
        if task.metrics.first_failures_s or (
            side == "pos_y" and task.metrics.broken_pos_y != broken
        ):
            return False
        snagged = any(
            (c.geom1 in arm_geoms or c.geom2 in arm_geoms) and max(c.flex) >= 0
            for c in task.data.contact
        )
        clear_ticks = clear_ticks + 1 if not snagged and load <= 2 else 0
        if clear_ticks >= 5 and np.dot(origin - task.data.site_xpos[sid], axis) > 0.060:
            return True
    task.mark_stage("snag", 4, arm=arm, side=side, load_n=float(load))
    return False


def _reg_gripper_peel(
    task: TankDeflashTask,
    arm: str,
    side: str,
    qg: float,
    *,
    qa_cap: float | None = None,
    lo_fn: float = 175.0,
    hi_fn: float = 225.0,
) -> float:
    qa = float(np.mean(task.gripper_qpos(arm)))
    _, fn_c, _, _ = task.flash_clamp_detail(arm, side)
    if task.mit:
        stiffness = float(task.model.actuator_gainprm[task.finger_act[arm][0], 0])
        target = 0.5 * (lo_fn + hi_fn) / (2 * stiffness)
        nxt = min(qa + target, qg + 0.00025)
        if fn_c > hi_fn:
            nxt = min(nxt, qa + target * 0.8)
    elif fn_c > hi_fn + 30.0:
        nxt = max(float(task.finger_open), qa - 0.0008, qg - 0.0032)
    elif fn_c > hi_fn:
        nxt = max(float(task.finger_open), qa + 0.0004, qg - 0.0014)
    elif fn_c < lo_fn:
        nxt = min(float(task.finger_closed), max(qa + 0.0020, qg + 0.0012))
    else:
        nxt = float(np.clip(qa + 0.0014, task.finger_open, task.finger_closed))
    if qa_cap is not None:
        nxt = min(nxt, float(qa_cap))
    return float(np.clip(nxt, task.finger_open, task.finger_closed))


def _peel_preload(
    side: str, arm: str, initial_front: tuple[int, ...], broken: int
) -> tuple[float, float, float] | None:
    """Request a tank-frame load in newtons when the sheet is under tension."""
    if side == "pos_y":
        if arm == "R":
            return (5.0, 15.0, 36.0) if broken >= 7 else None
        return (10.0, 0.0, 40.0) if broken < 15 else (-15.0, 10.0, 33.0)
    if arm != "L" or broken < 23:
        return None
    if initial_front and initial_front[-1] <= 7:
        return (-20.0, 0.0, 47.0) if broken < 30 else (-25.0, 3.0, 41.0)
    return (15.0, -10.0, 40.0) if initial_front[-2:] == (7, 14) else (0.0, 0.0, 50.0)


def _force_target(
    task: TankDeflashTask,
    arm: str,
    force: tuple[float, float, float],
    wrist_cap: float | None = None,
) -> np.ndarray:
    """Convert a tank-frame pull into a bounded joint preload at calibrated stiffness."""
    j = np.zeros((3, task.model.nv))
    mujoco.mj_jacSite(task.model, task.data, j, None, task.tcp_site[arm])
    actual = task.data.qpos[task.arm_qadr[arm]]
    torque = j[:, task.arm_dofadr[arm]].T @ (task.tank_rotmat() @ force)
    if wrist_cap is not None:
        torque[4:] = np.clip(torque[4:], -wrist_cap, wrist_cap)
    delta = torque / task.mit.kp.reshape(2, 7)["LR".index(arm)]
    lo, hi = task.arm_limits[arm]
    return np.clip(actual + delta, lo, hi)


WristTrajectory = Callable[
    [int, np.ndarray, np.ndarray, float], tuple[np.ndarray, float, np.ndarray | None]
]


def _admittance_pull_waypoints(
    task: TankDeflashTask,
    safe: SafeMotionController,
    arm: str,
    side: str,
    waypoints: list[tuple[np.ndarray, np.ndarray | None, int, float, int]],
    q_arm: np.ndarray,
    qg: float,
    *,
    base_se2: tuple[float, float, float],
    press: BimanualCoupledPress,
    oppose_dir_xy: np.ndarray,
    stop_fn: Callable[[], bool] | None = None,
    qa_cap: float | None = None,
    f_soft: float = 30.0,
    f_cap: float = 48.0,
    v_hi: float = 0.22,
    tilt_guard_deg: float = 2.2,
    preload: Callable[[int], tuple[float, float, float] | None] | None = None,
    wrist_cap: float | None = None,
    wrist_trajectory: WristTrajectory | None = None,
    snap_cb: Callable[[], None] | None = None,
) -> tuple[np.ndarray, float]:
    """Fixed-base smooth admittance peel along Cartesian waypoints with coupled push-brace."""

    def support_lost() -> bool:
        if side == "pos_y":
            return not press.supported()
        if preload is None:
            return False
        # Long-side support is measured over the preceding 10 ms servo interval.
        # The substep audit separately requires actual pad load at every break.
        return (
            not press.engaged
            or task._active_front_press != (press.arm, side)
            or not 12
            <= task._filtered_tank_fn[press.arm]
            <= task.cfg.max_press_force_limit_n
        )

    q_cur = q_arm.copy()
    tz = float(task.layout["table_height"])
    task.mark_stage(
        "peel",
        2,
        arm=arm,
        side=side,
        brace=press.arm,
        press_n=float(task._filtered_tank_fn[press.arm]),
    )
    start_col, start_depth = measure_bite(task, arm, side)
    progress = getattr(task.metrics, "broken_" + side)
    last_progress = float(task.data.time)
    initial_front = tuple(_active_seam_indices(task, side))
    peak_load = 0.0
    anchor_load = 0.0
    if (
        task.mit
        and side == "neg_y"
        and arm == "L"
        and initial_front
        and initial_front[-1] <= 7
    ):
        # At the rear clip the load shifts across the pad as the long strip unwinds.
        press.follow_tail = True
        press.brace_n = 15.0
        press.contact_q = task.data.qpos[task.arm_qadr[press.arm]].copy()
    ear_pull = side == "neg_y" and arm == "R" and _ear_active_count(task) > 0
    lead = 0.05
    previous_cmd = task.data.site_xpos[task.tcp_site[arm]].copy()
    for p_tgt, rot_tgt, n_nom, dm_fast, max_steps in waypoints:
        if stop_fn is not None and stop_fn():
            break
        if task.flash_clamp_detail(arm, side)[1] < 10.0:
            break
        p0 = task.data.site_xpos[task.tcp_site[arm]].copy()
        wpos = np.asarray(p_tgt, dtype=np.float64).copy()
        u = 0.0
        vs_prev = 0.0
        for step_i in range(max_steps):
            if stop_fn is not None and stop_fn():
                break
            active = _active_seam_indices(task, side)
            if support_lost():
                restored = press.restore_support(arm)
                q_cur = task.arm_target(arm)
                if not restored:
                    return q_cur, qg
                previous_cmd = task.data.site_xpos[task.tcp_site[arm]].copy()
                continue
            if not active or task.metrics.first_failures_s:
                return q_cur, qg
            broken = getattr(task.metrics, "broken_" + side)
            if broken > progress:
                last_progress, progress = float(task.data.time), broken
                if ear_pull and not _ear_active_count(task):
                    ear_pull = False
                    v_hi = 0.35
                    break
            both, load, *_ = task.flash_clamp_detail(arm, side)
            col, depth = measure_bite(task, arm, side)
            tip = task.data.site_xpos[task.tcp_site[arm]]
            pts = task.data.flexvert_xpos[
                task.flex_vert_offset[side] + np.asarray(active)
            ]
            front = pts[np.argmin(np.linalg.norm(pts - tip, axis=1))]
            span = float(np.linalg.norm(front - tip))
            slipping = abs(col - start_col) > 2 or depth < min(0.004, 0.5 * start_depth)
            damage = (
                task._pos_y_sheet_tear_damage / task.cfg.pos_y_sheet_tear_impulse_ns
            )
            rail = task.metrics.peak_rail_pitch_moment_nm / task.rail_mp_allow_nm
            f_m = float(np.linalg.norm(task._filtered_wrench[arm][:3]))
            if press.follow_tail and len(active) <= 2:
                # The wrist also carries the loose strip. Track rising tension at
                # the final anchors with the same 2 N progress and stall criteria.
                forces = task.seam_forces()
                load_front = max(forces[task.seam_eqs[side][c]] for c in active)
                if load_front > anchor_load + 2.0:
                    anchor_load, last_progress = load_front, float(task.data.time)
            if f_m > peak_load + 2.0 and f_m < f_cap:
                peak_load, last_progress = f_m, float(task.data.time)
            if (
                not both
                or load < 25
                or slipping
                or task.data.time - last_progress > 1.6
                or (
                    side == "pos_y"
                    and (
                        damage > 0.35
                        or span >= task.cfg.pos_y_sheet_tear_span_m - 0.012
                    )
                )
            ):
                task.mark_stage(
                    "unload",
                    4,
                    arm=arm,
                    col=col,
                    depth_m=depth,
                    slip=bool(slipping),
                    span_m=span,
                    damage=float(damage),
                    load_n=float(load),
                    stall_s=float(task.data.time - last_progress),
                )
                q_cur = task.data.qpos[task.arm_qadr[arm]].copy()
                task.set_arm(arm, q_cur)
                return q_cur, qg
            f_other = float(np.linalg.norm(task._filtered_wrench[press.arm][:3]))
            f_eff = max(f_m, f_other * 0.90)
            vs_raw, dm_lim = pp.smooth_admittance_step(
                f_m=f_eff,
                f_soft=f_soft,
                f_cap=f_cap,
                v_hi=v_hi,
                dm_fast=dm_fast,
                dm_min=0.0038,
                dm_retreat_max=0.011,
            )
            tlt_now = float(task._wb_tilt_deg_step)
            if tlt_now > tilt_guard_deg:
                vs_raw = min(vs_raw, -0.18)
                dm_lim = min(dm_lim, 0.006)
            elif tlt_now > tilt_guard_deg - 0.5:
                vs_raw = min(vs_raw, 0.0)
                dm_lim = min(dm_lim, 0.008)
            if rail > 0.88 or (side == "pos_y" and span > 0.29):
                vs_raw = min(vs_raw, 0.3)
            vs = min(vs_raw, vs_prev + 0.09)
            vs_prev = vs
            u = float(np.clip(u + vs / float(max(n_nom, 1)), 0.0, 1.0))

            p_cmd = p0 + (wpos - p0) * u
            if ear_pull and _ear_active_count(task):
                clearance = mujoco.mj_geomDistance(
                    task.model,
                    task.data,
                    task.model.geom("table_top").id,
                    task.model.geom("R_side_palm_pad_col").id,
                    0.06,
                    None,
                )
                if clearance < 0.015:
                    task.mark_stage("unload", 4, arm=arm, clearance_m=float(clearance))
                    task.set_arm(arm, task.data.qpos[task.arm_qadr[arm]])
                    return task.arm_target(arm), qg
                # Pull along the ear while keeping the tool on the outside of the shoulder.
                lead = float(
                    np.clip(lead + (0.012 if f_m < f_cap - 6 else -0.018), 0.012, 0.18)
                )
                rot = task.tank_rotmat()
                center = task.data.xpos[task.tank_body]
                local = rot.T @ (tip - center) + lead * np.array([0.0, 0.32, 0.947])
                local[0] = max(local[0], 0.245)
                p_cmd = center + rot @ local
            if side == "pos_y":
                # A lone anchor can disappear in a single physics tick. Anticipate
                # two more breaks at each disconnected crack front.
                limit = task.cfg.pos_y_sheet_tear_span_m - 0.025
                groups = np.split(pts, np.flatnonzero(np.diff(active) > 1) + 1)
                if len(active) <= 7:
                    # Sweep toward the far portion of the seam while the last
                    # isolated anchor still carries some tension.
                    rot = task.tank_rotmat()
                    center = task.data.xpos[task.tank_body]
                    guide = rot.T @ (pts[-1] - center)
                    guide[0] -= 0.09 if len(groups) > 1 else 0.025
                    guide[1] += 0.15
                    guide[2] += 0.27
                    p_cmd = center + rot @ guide
                for group in groups:
                    order = np.argsort(np.linalg.norm(group - tip, axis=1))
                    future = group[order[min(2, len(group) - 1)]]
                    offset = p_cmd - future
                    p_cmd = future + offset * min(
                        1.0, limit / max(np.linalg.norm(offset), 1e-8)
                    )
                if len(active) <= 7 and f_m < f_cap - 5 and span < limit - 0.02:
                    # Compensate elastic lag without moving the nominal front target.
                    p_cmd += np.clip(p_cmd - tip, -0.02, 0.02)
                advance = p_cmd - previous_cmd
                speed_step = 0.004 if f_m > f_soft else 0.007
                p_cmd = previous_cmd + advance * min(
                    1.0, speed_step / max(np.linalg.norm(advance), 1e-8)
                )
                previous_cmd = p_cmd.copy()
            if tlt_now > tilt_guard_deg - 0.5:
                p_cmd = tip.copy()
                p_cmd[2] = max(min(tip[2], tz + 0.085), tip[2] - 0.006)
            rw = 0.18 if rot_tgt is not None else 0.0
            q_sol, _ = safe.solve_ik_current_se2(
                arm, p_cmd, rot_tgt, q_cur, iters=30, rot_weight=rw
            )
            if task.mit:
                force = (
                    preload(broken)
                    if preload
                    else _peel_preload(side, arm, initial_front, broken)
                )
                if force is not None:
                    q_sol = _force_target(task, arm, force, wrist_cap)
                    dm_lim = 0.005 if side == "pos_y" else 0.009
            if wrist_trajectory is not None:
                q_sol, dm_lim, opposition = wrist_trajectory(
                    broken, q_cur, q_sol, dm_lim
                )
                if opposition is not None:
                    oppose_dir_xy = opposition
            q_cur = q_cur + np.clip(q_sol - q_cur, -dm_lim, dm_lim)
            if f_m > f_cap + 2.0 or tlt_now > tilt_guard_deg - 0.5:
                q_act = task.data.qpos[task.arm_qadr[arm]].copy()
                q_cur = 0.72 * q_cur + 0.28 * q_act

            press.hold_step(oppose_dir_xy=oppose_dir_xy, peel_force_n=f_m)
            qg = _reg_gripper_peel(task, arm, side, qg, qa_cap=qa_cap)
            _lock_base_cmd(task, base_se2)
            task.set_arm(arm, q_cur)
            task.set_gripper(arm, qg, slam_guard=False)
            task.step(5)
            if support_lost():
                restored = press.restore_support(arm)
                q_cur = task.arm_target(arm)
                if not restored:
                    return q_cur, qg
                previous_cmd = task.data.site_xpos[task.tcp_site[arm]].copy()
                continue
            if not task.flash_clamp_detail(arm, side)[0]:
                task.set_arm(arm, task.data.qpos[task.arm_qadr[arm]])
                return task.arm_target(arm), qg
            qg = _reg_gripper_peel(task, arm, side, qg, qa_cap=qa_cap)
            task.set_gripper(arm, qg, slam_guard=False)
            task.step(5)
            if snap_cb is not None and step_i % 3 == 0:
                snap_cb()
            if support_lost():
                restored = press.restore_support(arm)
                q_cur = task.arm_target(arm)
                if not restored:
                    return q_cur, qg
                previous_cmd = task.data.site_xpos[task.tcp_site[arm]].copy()
                continue
            if not task.flash_clamp_detail(arm, side)[0]:
                task.set_arm(arm, task.data.qpos[task.arm_qadr[arm]])
                return task.arm_target(arm), qg
            if (
                u >= 0.999
                and float(
                    np.linalg.norm(task.data.site_xpos[task.tcp_site[arm]] - wpos)
                )
                < 0.028
            ):
                break
    return q_cur, float(qg)


def peel_complete(task: TankDeflashTask, side: str) -> bool:
    """Check every anchor, including the long side's clips and ear."""
    m = task.metrics
    done = getattr(m, "broken_" + side) == getattr(m, "total_" + side)
    if side == "neg_y":
        done &= (
            m.clips_broken == m.clips_total and m.ear_broken_seam == m.ear_total_seam
        )
    return bool(done)


def held_arm(task: TankDeflashTask, side: str) -> str:
    """Return a hand with confirmed load on both jaws."""
    for arm in ("L", "R"):
        dual, load, *_ = task.flash_clamp_detail(arm, side)
        if dual and load >= 25 and measure_bite(task, arm, side)[1] > 0:
            return arm
    return ""


def _build_outcome(
    skill: str,
    task: TankDeflashTask,
    t0_sim: float,
    t0_wall: float,
    base0: tuple[float, float, float],
    success: bool,
    reason: str,
    stages: list[dict[str, Any]],
) -> SkillOutcome:
    m = task.metrics
    bx, by = task.base_xy()
    drift = math.hypot(float(bx) - float(base0[0]), float(by) - float(base0[1]))
    side = {"peel_long_fixed": "neg_y", "peel_short_fixed": "pos_y"}.get(skill)
    failures = dict(m.first_failures_s)
    now = float(task.data.time)
    for violation in task.safety_failures():
        failures.setdefault(violation, now)
    physical_safe = not failures
    holder = held_arm(task, side) if side else ""
    completed = bool(success)
    if side:
        completed = peel_complete(task, side)
        if (
            getattr(m, "broken_" + side)
            and getattr(m, "clamped_break_ratio_" + side)
            < task.cfg.min_clamped_break_ratio
        ):
            failures["unclamped_breaks"] = now
        if not holder:
            failures["lost_material"] = now
        if not completed:
            failures["incomplete_" + side] = now
    if not success:
        for cause in (reason or "stage_failed").split(","):
            failures.setdefault(cause, now)
    return SkillOutcome(
        skill=skill,
        completed=bool(completed),
        safe=physical_safe,
        held_arm=holder,
        deposited=bool(m.conveyor_deposited_neg_y and m.conveyor_deposited_pos_y),
        failures_s=failures,
        success=bool(completed and not failures),
        reason=",".join(failures),
        sim_duration_s=round(float(task.data.time) - t0_sim, 3),
        wall_duration_s=round(time.perf_counter() - t0_wall, 3),
        broken_neg_y=int(m.broken_neg_y),
        total_neg_y=int(m.total_neg_y),
        broken_pos_y=int(m.broken_pos_y),
        total_pos_y=int(m.total_pos_y),
        clips_broken=int(m.clips_broken),
        ear_neck_broken=int(m.ear_neck_broken),
        pos_y_sheet_torn=bool(getattr(m, "pos_y_sheet_torn", False)),
        peak_single_arm_force_n=round(float(m.peak_single_arm_force_n), 2),
        max_tank_tilt_deg=round(float(m.max_tank_tilt_deg), 2),
        non_hand_tank_contacts=int(m.non_hand_tank_contacts),
        non_pad_metal_tank_contacts=int(m.non_pad_metal_tank_contacts),
        robot_table_contacts=int(m.robot_table_contacts),
        base_drift_m=round(drift, 4),
        stages=stages,
    )


class PeelSubstepAudit:
    """Check actuator loads and both hands at the physical instant of each break."""

    def __init__(
        self, side: str, events: list[dict[str, Any]], *, timed: bool = False, event_start: int = 0
    ) -> None:
        from feibian.tank_deflash.real2sim.vla_contract import SafetyEnvelope

        self.timed = timed
        self._event_start = event_start
        self._cursor = event_start
        self._hold_left = False
        self._check_forehand = False
        self.min_pad_down: float | None = None
        self.min_camera_out: float | None = None
        self._released_col: int | None = None
        self.min_lip_gap_m: float | None = None
        self.clear_since_s: float | None = None
        self.min_detached_gap_m: float | None = None
        self.min_exit_gap_m: float | None = None
        self._initial_xy: np.ndarray | None = None
        self._initial_yaw = 0.0
        self.max_drift_m = 0.0
        self.max_yaw_deg = 0.0
        self._brace = ""
        self._press_samples = []
        self._gap = 0
        self.max_gap_s = 0.0
        self.min_support_n = None
        self.side = side
        self.events = events
        self.limits = SafetyEnvelope()
        self.peak_torque = 0.0
        self.peak_force = 0.0
        self.broken = 0
        self.breaks: list[dict[str, Any]] = []

    def _monitor(
        self, task: TankDeflashTask, loads: dict[str, float], now: float
    ) -> None:
        from feibian.tank_deflash.timed_peel import (
            footprint,
            projected_clearance,
            released_lip_gap,
        )

        xy = task.data.xpos[task.tank_body, :2]
        if self._initial_xy is None:
            self._initial_xy = xy.copy()
            self._initial_yaw = task.tank_yaw()
        self.max_drift_m = max(
            self.max_drift_m, float(np.linalg.norm(xy - self._initial_xy))
        )
        yaw = math.remainder(task.tank_yaw() - self._initial_yaw, 2 * math.pi)
        self.max_yaw_deg = max(self.max_yaw_deg, abs(math.degrees(yaw)))
        while self._cursor < len(self.events):
            event = self.events[self._cursor]
            if event["time_s"] >= now - 1e-7:
                break
            self._cursor += 1
            if event["stage"] == "handoff":
                self._released_col = event["col"]
            if event["stage"] == "trial_pull" and event["arm"] == "L":
                self._released_col = None
            if (
                self.side == "pos_y"
                and event["stage"] == "close"
                and event["arm"] == "L"
            ):
                self._check_forehand = True
            if event["stage"] == "bite" and event["arm"] == "L":
                self._hold_left = True
            if event["stage"] in ("trial_pull", "peel", "fold", "resume"):
                self._brace = "L" if event["arm"] == "R" else "R"
            else:
                self._brace = ""
                self._press_samples.clear()
                self._gap = 0
        failures = task.metrics.first_failures_s
        if self._released_col is not None:
            gap = released_lip_gap(task, self.side, self._released_col)
            if self.min_lip_gap_m is None or gap < self.min_lip_gap_m:
                self.min_lip_gap_m = gap
            if not gap > 0:
                failures.setdefault("released_lip_overlap", now)
        if self._check_forehand:
            # The left pad faces -Y in the gripper frame and its camera sits on +X.
            rot = task.data.site_xmat[task.tcp_site["L"]].reshape(3, 3)
            yaw = task.base_yaw()
            down = float(rot[2, 1])
            out = float(math.cos(yaw) * rot[1, 0] - math.sin(yaw) * rot[0, 0])
            if self.min_pad_down is None or down < self.min_pad_down:
                self.min_pad_down = down
            if self.min_camera_out is None or out < self.min_camera_out:
                self.min_camera_out = out
            if not (down > 0 and out > 0):
                failures.setdefault("left_backhand", now)
        if self._hold_left:
            both, grip, *_ = task.flash_clamp_detail("L", self.side)
            if not both:
                failures.setdefault("left_grip_interrupted", now)
            total = len(task.seam_eqs[self.side])
            if self.side == "neg_y":
                total += len(task.ear_seam_eqs)
            if self.broken == total:
                gap = projected_clearance(*footprint(task, self.side, refresh=False))
                if self.min_detached_gap_m is None or gap < self.min_detached_gap_m:
                    self.min_detached_gap_m = gap
                if gap > 0 and self.clear_since_s is None:
                    self.clear_since_s = now - task.model.opt.timestep
                if self.clear_since_s is not None:
                    if self.min_exit_gap_m is None or gap < self.min_exit_gap_m:
                        self.min_exit_gap_m = gap
                    if not gap > 0:
                        failures.setdefault("tail_returned", now)
                    if not grip >= 25:
                        failures.setdefault("transport_grip", now)
        if not self._brace:
            return
        load = loads[self._brace]
        self._gap = 0 if load > 0 else self._gap + 1
        self.max_gap_s = max(self.max_gap_s, self._gap * task.model.opt.timestep)
        self._press_samples.append(load)
        if len(self._press_samples) == 5:
            mean = sum(self._press_samples) / 5
            self._press_samples.clear()
            self.min_support_n = (
                mean if self.min_support_n is None else min(mean, self.min_support_n)
            )
            if not mean >= 12 or task._active_front_press != (self._brace, self.side):
                failures.setdefault("press_interrupted", now)

    def observe(self, task: TankDeflashTask, loads: dict[str, float]) -> None:
        """Read post-step sensors without modifying commands or contact dynamics."""
        now = float(task.data.time)
        failures = task.metrics.first_failures_s
        tau = np.abs(task.data.actuator_force[task.mit.b.arm_act_id]).reshape(2, 7)
        wrist = float(tau[:, 4:].max())
        force = float(np.linalg.norm(task.wrist_sensors()[:, :3], axis=1).max())
        self.peak_torque = max(self.peak_torque, wrist)
        self.peak_force = max(self.peak_force, force)
        if not wrist <= self.limits.max_wrist_torque_nm:
            failures.setdefault("wrist_torque", now)
        if not tau.max() <= self.limits.max_arm_torque_nm:
            failures.setdefault("arm_torque", now)
        if not force <= self.limits.max_contact_force_n:
            failures.setdefault("wrist_force", now)
        side = self.side
        west = side == "pos_y"
        if not west and any(not task.data.eq_active[i] for i in task.seam_eqs["pos_y"]):
            failures.setdefault("short_prebreak", now)
        count = sum(not task.data.eq_active[i] for i in task.seam_eqs[side])
        if not west:
            count += sum(not task.data.eq_active[i] for i in task.ear_seam_eqs)
        changed = count != self.broken
        self.broken = count
        if self.timed:
            self._monitor(task, loads, now)
        if not changed:
            return
        # A stage stamped at the end of this tick takes effect on the next tick.
        event = next((e for e in reversed(self.events[self._event_start :]) if e["time_s"] < now - 1e-7), {})
        arm = event.get("arm")
        if arm not in ("L", "R") or event.get("stage") not in (
            "trial_pull",
            "peel",
            "resume",
        ):
            failures.setdefault("unexpected_break", now)
            return
        brace = "L" if arm == "R" else "R"
        both, load, *_ = task.flash_clamp_detail(arm, side)
        col, depth = measure_bite(task, arm, side)
        support = float(task._filtered_tank_fn[brace])
        self.breaks.append(
            {
                "time_s": now,
                "count": count,
                "arm": arm,
                "col": col,
                "depth_m": float(depth),
                "grip_n": float(load),
                "press_n": float(loads[brace]),
                "filtered_press_n": support,
            }
        )
        if not both or load < 25 or depth < 0.004:
            failures.setdefault("lost_bite", now)
        if west and (col >= 8 if arm == "R" else col <= 12):
            failures.setdefault("wrong_end", now)
        if (
            task._active_front_press != (brace, side)
            or loads[brace] <= 0
            or support < 12
        ):
            failures.setdefault("unsupported_peel", now)

    def summary(self) -> dict[str, Any]:
        """Return sensor peaks and contact evidence, separate from policy observations."""
        return {
            "peak_wrist_torque_nm": self.peak_torque,
            "peak_sensor_force_n": self.peak_force,
            "breaks": self.breaks,
            "min_support_10ms_n": self.min_support_n,
            "min_left_pad_down_cos": self.min_pad_down,
            "min_left_camera_out_cos": self.min_camera_out,
            "max_zero_contact_s": self.max_gap_s,
            "released_lip_min_gap_m": self.min_lip_gap_m,
            "first_clear_time_s": self.clear_since_s,
            "min_detached_gap_m": self.min_detached_gap_m,
            "min_exit_gap_m": self.min_exit_gap_m,
            "max_tank_displacement_m": self.max_drift_m,
            "max_tank_yaw_change_deg": self.max_yaw_deg,
        }


def _at_policy_rate(side: str, *, timed: bool = False) -> Callable:
    """Share the MIT action clock and audit across standalone and full-station peels."""

    def wrap(controller: Callable) -> Callable:
        @wraps(controller)
        def run(
            task: TankDeflashTask, *args: Any, **kwargs: Any
        ) -> tuple[SkillOutcome, float]:
            if not task.mit or task.action_tick is not None:
                return controller(task, *args, **kwargs)
            previous = task.post_step_observer
            if previous is None:
                task.post_step_observer = PeelSubstepAudit(
                    side, task.stage_events, timed=timed, event_start=len(task.stage_events)
                ).observe
            task.action_tick = 0
            try:
                return controller(task, *args, **kwargs)
            finally:
                task.post_step_observer = previous
                task.action_tick = None
                task.held_action = None

        return run

    return wrap


@_at_policy_rate("neg_y")
def peel_long_side_fixed(
    task: TankDeflashTask,
    safe: SafeMotionController,
    cfg: FixedBaseDeflashConfig = FixedBaseDeflashConfig(),
    *,
    snap_cb: Callable[[], None] | None = None,
) -> tuple[SkillOutcome, float]:
    """Fixed-base bimanual full peel of ``neg_y`` (33/33 seams + 3/3 clips).

    Stage A: L silicone pad coupled push-brace + R peels +X ear, right wing, front apron right,
             and pops the middle clip (``clip_neg_y_front``) at >= 38 deg out-of-plane angle.
    Stage B: R silicone pad coupled push-brace + L peels front-left, -X double clips,
             and -X spear cleanly while retaining the detached flash in L gripper.
    """
    t0_sim = float(task.data.time)
    t0_wall = time.perf_counter()
    base_se2 = cfg.south_base_se2
    task.locked_base = base_se2
    stages: list[dict[str, Any]] = []

    def abort(reason: str) -> tuple[SkillOutcome, float]:
        return _build_outcome(
            "peel_long_fixed", task, t0_sim, t0_wall, base_se2, False, reason, stages
        ), float(task.finger_open)

    if task.safety_failures() or task.metrics.first_failures_s:
        return abort("invalid_start")
    is_cool = task.episode_thermal_state == "cooled"
    f_cap = 64.0 if is_cool else 60.0

    # --- Stage A: L press-hold (center-right shoulder) + R peels +X ear, right half & middle clip ---
    press_l = BimanualCoupledPress(
        task,
        safe,
        "L",
        "neg_y",
        base_se2,
        loc_off=PRESS_OFFSETS["neg_y"],
        f_lo=cfg.press_force_lo_n,
        f_hi=cfg.press_force_hi_n,
        oppose_shift_m=cfg.press_oppose_shift_m,
    )
    if not press_l.engage(snap_cb=snap_cb):
        return abort("press_l_failed")

    def _front_clip_active() -> bool:
        for eq_id, meta in getattr(task, "clip_eq_meta", {}).items():
            nm = str(meta.get("name", ""))
            if "front" in nm and "negx" not in nm and task.data.eq_active[eq_id] > 0.5:
                return True
        return False

    for seg_r in range(3):
        rem_right = [i for i in _active_seam_indices(task, "neg_y") if i >= 15]
        if not rem_right and _ear_active_count(task) == 0 and not _front_clip_active():
            break
        R_tk = task.tank_rotmat().copy()
        p_tk = task.data.xpos[task.tank_body].copy()
        if _ear_active_count(task) > 0:
            cand_r = (23, 22, 21, 19, 17, 16)
        else:
            cand_r = (16, 17, 15, 14, 18, 19, 21, 22, 23)
        plan_r = _ear_plan(task, safe) if _ear_active_count(task) else None
        if plan_r is None:
            plan_r = plan_fixed_base_grasp(
                task, safe, "R", "neg_y", cand_r, base_se2, press_l.q_arm
            )
        if plan_r is None or task.metrics.first_failures_s:
            return abort("no_right_grasp")
        q_r, qg_r, ok_r = _execute_planned_clamp(
            task,
            safe,
            "R",
            "neg_y",
            plan_r,
            base_se2=base_se2,
            press=press_l,
            target_fn=215.0 if is_cool else 195.0,
            snap_cb=snap_cb,
        )
        if not ok_r:
            return abort("right_bite_unconfirmed")
        rot_r = _rot_with_local_roll(plan_r["rot_target"], +18.0)
        if plan_r.get("ear") and _ear_active_count(task):
            start = task.data.site_xpos[task.tcp_site["R"]].copy()
            wp_r = [
                (start + R_tk @ np.array([0.02, 0.05, 0.17]), None, 16, 0.014, 100),
                (
                    task.data.xpos[task.tank_body].copy()
                    + task.tank_rotmat() @ [0.04, -0.47, 0.60],
                    None,
                    50,
                    0.013,
                    240,
                ),
            ]
        elif _ear_active_count(task) > 0 and not rem_right:
            # Right apron is already detached: lift the hanging +X ear ribbon straight +Z/+Y to unzip ear[2..7] = 8/8
            wp_r = [
                (p_tk + R_tk @ np.array([0.28, -0.34, 0.34]), rot_r, 24, 0.011, 130),
                (p_tk + R_tk @ np.array([0.28, -0.22, 0.46]), None, 22, 0.012, 130),
                (p_tk + R_tk @ np.array([0.24, -0.14, 0.56]), None, 20, 0.013, 120),
            ]
        elif _ear_active_count(task) > 0 and plan_r["col"] >= 20:
            # Outward-upward peel to strip right wing + apron and pop middle clip cleanly
            wp_r = [
                (p_tk + R_tk @ np.array([0.28, -0.50, 0.30]), rot_r, 24, 0.011, 130),
                (p_tk + R_tk @ np.array([0.18, -0.58, 0.44]), rot_r, 22, 0.013, 130),
                (p_tk + R_tk @ np.array([0.02, -0.60, 0.54]), None, 20, 0.014, 130),
            ]
        else:
            # Steep out-of-plane upward peel (>= 45 deg) to unlock & pop middle clip with low horizontal drag
            wp_r = [
                (p_tk + R_tk @ np.array([0.12, -0.52, 0.34]), rot_r, 18, 0.013, 110),
                (p_tk + R_tk @ np.array([0.02, -0.54, 0.48]), rot_r, 18, 0.014, 115),
                (p_tk + R_tk @ np.array([-0.04, -0.50, 0.56]), None, 18, 0.015, 115),
            ]
        if cfg.mid_clip_pop_mode == "push_pop" and seg_r == 0:
            wp_r.insert(
                1, (p_tk + R_tk @ np.array([0.20, -0.46, 0.22]), rot_r, 10, 0.012, 45)
            )
        oppose_r = (task.tank_rotmat() @ np.array([-0.30, +0.95, 0.0]))[:2]
        q_r, qg_r = _admittance_pull_waypoints(
            task,
            safe,
            "R",
            "neg_y",
            wp_r,
            q_r,
            qg_r,
            base_se2=base_se2,
            press=press_l,
            oppose_dir_xy=oppose_r,
            stop_fn=lambda: (
                all(i < 15 for i in _active_seam_indices(task, "neg_y"))
                and _ear_active_count(task) == 0
                and not _front_clip_active()
            ),
            qa_cap=None,
            f_cap=f_cap,
            v_hi=0.14 if _ear_active_count(task) > 0 else 0.22,
            snap_cb=snap_cb,
        )
        if task.metrics.first_failures_s:
            return abort("unsafe_long_right")
        if not _release_sheet(task, safe, "R", "neg_y", press_l):
            return abort("snag_on_release")

    stages.append(
        {
            "stage": "long_right_half_R",
            "broken_neg_y": int(task.metrics.broken_neg_y),
            "clips_broken": int(task.metrics.clips_broken),
            "ear_broken": int(task.metrics.ear_broken_seam),
            "peak_f": round(float(task.metrics.peak_single_arm_force_n), 1),
        }
    )

    if (
        _ear_active_count(task)
        or _front_clip_active()
        or any(i >= 15 for i in _active_seam_indices(task, "neg_y"))
    ):
        return abort("long_right_incomplete")
    press_l.release_high(snap_cb=snap_cb)
    obs = _build_obstacle_geoms(task)
    other_q = task.data.qpos[task.arm_qadr["R"]].copy()
    route = _clear_transit(
        task,
        "L",
        task.data.qpos[task.arm_qadr["L"]],
        _READY_Q_L,
        other_q,
        obs,
        _all_env_geoms(task, obs),
    )
    if route is None:
        return abort("unsafe_transit")
    for waypoint in route:
        _move_arm_smooth(
            task,
            "L",
            waypoint,
            other_arm="R",
            q_other=other_q,
            base_se2=base_se2,
            dm=0.015,
        )

    # --- Stage B: R press-hold (center shoulder) + L peels front-left, -X clips & spear ---
    press_r = BimanualCoupledPress(
        task,
        safe,
        "R",
        "neg_y",
        base_se2,
        loc_off=(-0.09, -0.02),
        f_lo=cfg.press_force_lo_n,
        f_hi=cfg.press_force_hi_n,
        oppose_shift_m=cfg.press_oppose_shift_m,
    )
    if not press_r.engage(snap_cb=snap_cb):
        return abort("press_r_failed")

    qg_l = float(task.finger_open)
    for seg_l in range(4):
        rem_left = _active_seam_indices(task, "neg_y")
        if not rem_left and int(task.metrics.clips_broken) >= 3:
            break
        top_rem = max(rem_left, default=-1)
        isolated = rem_left[-2:] == [7, 14]
        last_clip = top_rem <= 7
        # Pull the free flap adjacent to the clip, not the rigid anchor itself.
        col = 14 if isolated else (12 if last_clip else 11)
        plan_l = plan_fixed_base_grasp(
            task,
            safe,
            "L",
            "neg_y",
            (col,),
            base_se2,
            press_r.q_arm,
            handoff=True,
            bite_depth=0.050 if last_clip else 0.043,
        )
        if plan_l is None:
            candidates = tuple(
                sorted(
                    set(rem_left) | {11, 10, 12, 9}, key=lambda c: (abs(c - top_rem), c)
                )
            )
            plan_l = plan_fixed_base_grasp(
                task, safe, "L", "neg_y", candidates, base_se2, press_r.q_arm
            )
        if plan_l is None or task.metrics.first_failures_s:
            return abort("no_left_grasp")
        q_l, qg_l, ok_l = _execute_planned_clamp(
            task,
            safe,
            "L",
            "neg_y",
            plan_l,
            base_se2=base_se2,
            press=press_r,
            target_fn=215.0 if is_cool else 195.0,
            snap_cb=snap_cb,
        )
        if not ok_l:
            return abort("left_bite_unconfirmed")
        R_tk = task.tank_rotmat().copy()
        p_tk = task.data.xpos[task.tank_body].copy()
        rot_l = _rot_with_local_roll(plan_l["rot_target"], +16.0)
        if top_rem >= 10:
            wp_l = [
                (p_tk + R_tk @ np.array([-0.20, -0.44, 0.36]), rot_l, 18, 0.014, 115),
                (p_tk + R_tk @ np.array([-0.30, -0.34, 0.48]), rot_l, 18, 0.015, 125),
                (p_tk + R_tk @ np.array([-0.30, -0.20, 0.56]), None, 18, 0.015, 125),
            ]
        else:
            wp_l = [
                (p_tk + R_tk @ np.array([-0.26, -0.36, 0.42]), rot_l, 16, 0.014, 120),
                (p_tk + R_tk @ np.array([-0.28, -0.20, 0.54]), None, 18, 0.015, 130),
                (p_tk + R_tk @ np.array([-0.24, -0.06, 0.60]), None, 18, 0.015, 130),
            ]
        oppose_l = (R_tk @ np.array([+0.55, +0.83, 0.0]))[:2]
        q_l, qg_l = _admittance_pull_waypoints(
            task,
            safe,
            "L",
            "neg_y",
            wp_l,
            q_l,
            qg_l,
            base_se2=base_se2,
            press=press_r,
            oppose_dir_xy=oppose_l,
            stop_fn=lambda: (
                (isolated and 14 not in _active_seam_indices(task, "neg_y"))
                or peel_complete(task, "neg_y")
            ),
            qa_cap=None,
            f_cap=f_cap,
            snap_cb=snap_cb,
        )
        if (
            _active_seam_indices(task, "neg_y") or int(task.metrics.clips_broken) < 3
        ) and seg_l < 3:
            if not _release_sheet(task, safe, "L", "neg_y", press_r):
                return abort("snag_on_release")
            for _ in range(100):
                press_r.hold_step()
                task.step(10)
                if task.metrics.first_failures_s:
                    return abort("unsafe_settle")

    stages.append(
        {
            "stage": "long_left_half_L",
            "broken_neg_y": int(task.metrics.broken_neg_y),
            "clips_broken": int(task.metrics.clips_broken),
            "peak_f": round(float(task.metrics.peak_single_arm_force_n), 1),
        }
    )

    press_r.release_high(snap_cb=snap_cb)
    if held_arm(task, "neg_y") == "L" and peel_complete(task, "neg_y"):
        task.mark_stage("carry_ready", 3, arm="L", side="neg_y")

    m = task.metrics
    reason = ""
    if int(m.broken_neg_y) < int(m.total_neg_y):
        reason = f"incomplete_neg_y({m.broken_neg_y}/{m.total_neg_y})"
    elif int(m.clips_broken) < 3:
        reason = f"incomplete_clips({m.clips_broken}/3)"
    elif int(m.ear_neck_broken) > 0:
        reason = f"ear_neck_broken({m.ear_neck_broken})"
    elif float(m.peak_single_arm_force_n) > cfg.max_single_arm_force_n:
        reason = f"force_exceeded({m.peak_single_arm_force_n:.1f}N)"
    elif float(m.max_tank_tilt_deg) > cfg.max_tank_tilt_deg:
        reason = f"tilt_exceeded({m.max_tank_tilt_deg:.2f}deg)"
    elif int(m.non_hand_tank_contacts) > 0:
        reason = f"non_hand_tank_contact({m.non_hand_tank_contacts})"
    elif int(m.robot_table_contacts) > 0:
        reason = f"robot_table_contact({m.robot_table_contacts})"
    return _build_outcome(
        "peel_long_fixed", task, t0_sim, t0_wall, base_se2, reason == "", reason, stages
    ), qg_l


@dataclass
class ShortPeelAudit:
    """Audit the two supported pulls in replay and policy evaluation."""

    broken: int = 0
    released: bool = False
    finished_left: bool = False
    failure: str = ""

    def observe(self, task: TankDeflashTask) -> None:
        """Require an intervening release and opposite support on each advance."""
        side = "pos_y"
        count = task.metrics.broken_pos_y
        if self.failure:
            return
        if (
            self.broken
            and not self.released
            and not task.flash_clamp_detail("R", side)[0]
            and task._filtered_tank_fn["L"] < 2
        ):
            self.released = True
        if count == self.broken:
            return
        arm, brace = ("L", "R") if self.released else ("R", "L")
        dual, force, *_ = task.flash_clamp_detail(arm, side)
        col, depth = measure_bite(task, arm, side)
        if (
            not dual
            or force < 25
            or depth < 0.004
            or (col >= 8 if arm == "R" else col <= 12)
        ):
            self.failure = "wrong_end_or_lost_bite"
        elif (
            task._active_front_press != (brace, side)
            or task._filtered_tank_fn[brace] < 12
        ):
            self.failure = "unsupported_peel"
        elif count == task.metrics.total_pos_y:
            self.finished_left = arm == "L"
            if not self.finished_left:
                self.failure = "missed_handoff"
        self.broken = count


def short_end_columns(arm: str, remaining: list[int]) -> tuple[int, ...]:
    """Select the near end for the right hand and the far end for the left."""
    if arm not in ("R", "L"):
        raise ValueError(f"Expected L or R, got {arm!r}")
    edge = (6, 7) if arm == "R" else (16, 15, 17, 14, 18, 19)
    return tuple(c for c in edge if c in remaining)


def _short_pull_ready(
    task: TankDeflashTask, press: BimanualCoupledPress, arm: str, plan: dict[str, Any]
) -> bool:
    both, force, *_ = task.flash_clamp_detail(arm, "pos_y")
    col, depth = measure_bite(task, arm, "pos_y")
    return bool(
        not task.metrics.first_failures_s
        and press.supported()
        and both
        and force >= 25
        and depth >= 0.004
        and abs(col - plan["actual_col"]) <= 1.5
        and (col < 8 if arm == "R" else col > 12)
    )


@_at_policy_rate("pos_y")
def peel_short_side_fixed(
    task: TankDeflashTask,
    safe: SafeMotionController,
    cfg: FixedBaseDeflashConfig = FixedBaseDeflashConfig(),
    *,
    snap_cb: Callable[[], None] | None = None,
) -> tuple[SkillOutcome, float]:
    """Peel at the right end, release under support, then lift the left end.

    Each pull requires an established brace and a verified two-finger bite.
    The caller owns navigation and delivery once the left hand retains the sheet.
    """
    t0_sim = float(task.data.time)
    t0_wall = time.perf_counter()
    base_se2 = cfg.west_base_se2
    task.locked_base = base_se2
    stages: list[dict[str, Any]] = []

    def abort(reason: str) -> tuple[SkillOutcome, float]:
        return _build_outcome(
            "peel_short_fixed", task, t0_sim, t0_wall, base_se2, False, reason, stages
        ), float(task.finger_open)

    if task.safety_failures() or task.metrics.first_failures_s:
        return abort("invalid_start")
    is_cool = task.episode_thermal_state == "cooled"
    side = "pos_y"
    total = len(task.seam_eqs[side])
    if len(_active_seam_indices(task, side)) != total:
        return abort("short_not_intact")
    qg = float(task.finger_open)
    for arm, brace, offset in (
        ("R", "L", PRESS_OFFSETS[side]),
        ("L", "R", (-0.08, 0.08)),
    ):
        # Each grip is acquired at rest. The opposite arm only then descends.
        press = BimanualCoupledPress(
            task,
            safe,
            brace,
            side,
            base_se2,
            loc_off=offset,
            f_lo=cfg.press_force_lo_n,
            f_hi=cfg.press_force_hi_n,
            oppose_shift_m=cfg.press_oppose_shift_m,
        )
        task.mark_stage("approach_end", 0, arm=arm, side=side)
        remaining = _active_seam_indices(task, side)
        plan = plan_fixed_base_grasp(
            task,
            safe,
            arm,
            side,
            (19,) if arm == "L" else short_end_columns(arm, remaining),
            base_se2,
            press.q_arm,
            bite_depth=0.038 if arm == "L" else 0.039,
            handoff=arm == "L",
        )
        if plan is None:
            return abort("no_end_grasp_" + arm)
        _, qg, confirmed = _execute_planned_clamp(
            task,
            safe,
            arm,
            side,
            plan,
            base_se2=base_se2,
            press=press,
            target_fn=200.0 if is_cool else 185.0,
            snap_cb=snap_cb,
        )
        if not confirmed:
            return abort("bite_unconfirmed_" + arm)
        if (
            task.metrics.first_failures_s
            or _active_seam_indices(task, side) != remaining
        ):
            return abort("unbraced_break")
        if not press.engage(snap_cb=snap_cb):
            return abort("press_failed_" + brace)
        if _active_seam_indices(task, side) != remaining:
            return abort("unbraced_break")
        if not _short_pull_ready(task, press, arm, plan):
            return abort("unconfirmed_support_or_bite_" + arm)
        # Start a small test lift only with both fingers and the other pad loaded.
        task.mark_stage(
            "trial_pull",
            1,
            arm=arm,
            brace=brace,
            side=side,
            press_n=float(task._filtered_tank_fn[brace]),
        )
        tcp = task.tcp_site[arm]
        target = task.data.site_xpos[tcp].copy()
        target[2] += 0.004
        q, _ = safe.solve_ik_current_se2(
            arm,
            target,
            plan["rot_target"],
            task.data.qpos[task.arm_qadr[arm]].copy(),
            iters=30,
            rot_weight=0.3,
        )
        for _ in range(8):
            press.hold_step()
            task.set_arm(arm, q)
            task.step(5)
            if not _short_pull_ready(task, press, arm, plan):
                task.set_arm(arm, task.data.qpos[task.arm_qadr[arm]])
                return abort("trial_failed_" + arm)
        start = task.data.site_xpos[tcp].copy()
        rotation = task.tank_rotmat().copy()
        sign = 1 if arm == "R" else -1
        # Roll the end up, then draw toward the remaining seam while lifting.
        path = [
            (start + rotation @ [sign * 0.04, 0.006, 0.130], None, 16, 0.012, 100),
            (start + rotation @ [sign * 0.10, -0.040, 0.255], None, 18, 0.014, 115),
            (start + rotation @ [sign * 0.15, 0.015, 0.365], None, 18, 0.014, 120),
        ]

        def segment_done(arm: str = arm, tcp: int = tcp) -> bool:
            active = _active_seam_indices(task, side)
            if not active:
                return True
            if arm == "L":
                return False
            front = task.data.flexvert_xpos[
                task.flex_vert_offset[side] + np.asarray(active)
            ]
            span = np.linalg.norm(front - task.data.site_xpos[tcp], axis=1).min()
            return min(active) >= 8 or len(active) < 8 or span >= 0.285

        q, qg = _admittance_pull_waypoints(
            task,
            safe,
            arm,
            side,
            path,
            q,
            qg,
            base_se2=base_se2,
            press=press,
            oppose_dir_xy=(rotation @ [0.0, -1.0, 0.0])[:2],
            stop_fn=segment_done,
            f_cap=60.0 if is_cool else 54.0,
            v_hi=0.20,
            snap_cb=snap_cb,
        )
        active = _active_seam_indices(task, side)
        stages.append(
            {
                "stage": "short_peel_" + arm,
                "brace": brace,
                "broken_pos_y": total - len(active),
                "col": plan["actual_col"],
            }
        )
        if task.metrics.first_failures_s:
            return abort("unsafe_short_" + arm)
        if not press.supported() or task.stage_events[-1]["stage"] == "lost_press":
            return abort("lost_press_" + brace)
        if not task.flash_clamp_detail(arm, side)[0]:
            return abort("lost_bite_" + arm)
        if arm == "L":
            if active:
                return abort("short_left_incomplete")
            task.mark_stage("clear_sheet", 3, arm=arm, side=side)
            goal, _ = safe.solve_ik_current_se2(
                arm,
                task.data.site_xpos[tcp] + task.tank_rotmat() @ [0, 0.24, 0],
                None,
                task.data.qpos[task.arm_qadr[arm]].copy(),
                iters=110,
                rot_weight=0,
            )
            carry = task.data.qpos[task.arm_qadr[arm]].copy()
            for _ in range(50):
                press.hold_step()
                carry += np.clip(goal - carry, -0.03, 0.03)
                task.set_arm(arm, carry)
                task.step(10)
                if (
                    task.metrics.first_failures_s
                    or not task.flash_clamp_detail(arm, side)[0]
                ):
                    return abort("failed_clearance")
            press.release_high(snap_cb=snap_cb)
            if held_arm(task, side) != "L":
                return abort("left_retention")
            task.mark_stage("carry_ready", 3, arm=arm, side=side)
            break
        if 19 not in active or len(active) == total:
            return abort("missed_handoff" if not active else "short_right_stalled")
        task.set_arm(arm, task.data.qpos[task.arm_qadr[arm]])
        # Check the opposite end before releasing. Replan on the settled mesh.
        handoff = plan_fixed_base_grasp(
            task,
            safe,
            "L",
            side,
            (19,),
            base_se2,
            compact_ready_arm_q(task, safe, "R", base_se2),
            start_q=compact_ready_arm_q(task, safe, "L", base_se2),
            bite_depth=0.038,
            handoff=True,
        )
        if handoff is None:
            return abort("handoff_unreachable")
        task.mark_stage("handoff", 4, arm=arm, side=side, next_col=int(handoff["col"]))
        if not _release_sheet(task, safe, arm, side, press):
            return abort(
                "unsafe_handoff"
                if _active_seam_indices(task, side) != active
                else "snag_on_release"
            )
        _park_arm_high(
            task,
            safe,
            arm,
            base_se2,
            open_gripper=True,
            press_cb=press.hold_step,
            snap_cb=snap_cb,
        )
        press.release_high(snap_cb=snap_cb)
        _park_arm_high(task, safe, brace, base_se2, open_gripper=True, snap_cb=snap_cb)
        if task.metrics.first_failures_s or _active_seam_indices(task, side) != active:
            return abort("unsafe_handoff")
    return _build_outcome(
        "peel_short_fixed", task, t0_sim, t0_wall, base_se2, True, "", stages
    ), qg


def align_west_for_short_flash(
    task: TankDeflashTask,
    safe: SafeMotionController,
    cfg: FixedBaseDeflashConfig = FixedBaseDeflashConfig(),
    *,
    snap_cb: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Rotate tank CCW from the West corridor so ``pos_y`` faces ``-X`` cleanly."""
    task.mark_stage("align_west", 3)
    bounds = WorkspaceBounds.from_layout(task.layout)
    strokes = 0
    for k in range(3):
        p_cur = TankPoseSE2.from_task(task)
        if WEST_BOX.contains(p_cur) or task.metrics.first_failures_s:
            break
        plan = plan_funnel_stroke(
            p_cur,
            WEST_BOX,
            bounds,
            thermal_state=cfg.thermal_state,
            adhesion_level=str(task.cfg.adhesion_level),
            stroke_index=k,
        )
        if plan is None or plan.mode != "normal_push":
            break
        strokes += 1
        R_tk = task.tank_rotmat()
        p_hit_3d = (
            task.data.xpos[task.tank_body]
            + R_tk @ np.array([-0.235, float(plan.y_loc), 0.144], dtype=np.float64)
        )[:2]
        push_dir = np.asarray(plan.push_or_drag_dir_xy, dtype=np.float64)
        if plan.stop_axis == "yaw_ccw":
            bx_p = float(np.clip(float(p_hit_3d[0]) - 0.62, -0.32, -0.02))
            by_p = float(np.clip(float(p_hit_3d[1]) + 0.14, -0.68, 0.14))

            def stop_fn(sv=plan.stop_value):
                return float(np.rad2deg(task.tank_yaw())) >= sv
        else:
            bx_p = float(np.clip(float(p_hit_3d[0]) - 0.64, -0.28, -0.02))
            by_p = float(np.clip(float(p_hit_3d[1]) + 0.16, -0.60, 0.12))

            def stop_fn(sv=plan.stop_value):
                return float(task.data.xpos[task.tank_body][0]) >= sv

        safe._lpg300_sidewall_stroke(
            plan.arm,
            bx_p,
            by_p,
            plan.bw,
            p_hit_3d,
            push_dir,
            z_world=plan.z_world,
            max_steps=min(int(plan.max_steps) + 15, 130),
            step_m_fast=0.0068,
            step_m_med=0.0060,
            wb_hi=28.0,
            wb_lo=22.0,
            base_follow_xy=(0.65, 0.70),
            base_x_bounds=plan.base_x_bounds,
            base_y_bounds=plan.base_y_bounds,
            stop_fn=stop_fn,
            record_every=cfg.record_every,
        )
    p_end = TankPoseSE2.from_task(task)
    return {
        "success": WEST_BOX.contains(p_end) and not task.metrics.first_failures_s,
        "strokes": strokes,
        "final_pose": [round(p_end.x, 3), round(p_end.y, 3), round(p_end.yaw_deg, 1)],
    }


def _drop_flash_on_conveyor(
    task: TankDeflashTask,
    safe: SafeMotionController,
    side: str,
    qg_l: float,
    *,
    arm: str,
    pre_nav_x: float | None,
    snap_cb: Callable[[], None] | None = None,
) -> tuple[bool, float]:
    other = "R" if arm == "L" else "L"
    q_l = task.data.qpos[task.arm_qadr[arm]].copy()
    q_r = task.data.qpos[task.arm_qadr[other]].copy()

    def _reg_carry(qg: float) -> float:
        return _reg_gripper_peel(task, arm, side, qg, lo_fn=190.0, hi_fn=250.0)

    _, carry_ok, fn_d = pp.conveyor_center_drop(
        task,
        safe,
        arm,
        other,
        side,
        q_l,
        q_r,
        qg_l,
        reg_carry_cb=_reg_carry,
        pre_nav_x=pre_nav_x,
        base_drop_x=0.14,
        base_drop_yaw_deg=90.0,
        snap_cb=snap_cb,
    )
    return bool(carry_ok), float(fn_d)


class CorrectionAudit:
    """Verify a fixed-base correction before enabling the timed peel audit."""

    def __init__(self, task: TankDeflashTask, peel: PeelSubstepAudit) -> None:
        from feibian.tank_deflash.stage_bench import UnsafeStage

        self.peel = peel
        self.box = WEST_BOX if peel.side == "pos_y" else south_alignment_box()
        self.start = float(task.data.time)
        self.initial = TankPoseSE2.from_task(task)
        self.lock = task.locked_base
        self.anchors = task.data.eq_active.copy()
        self.damage = task.seam_damage.copy()
        self.peak_delta = 0.0
        self.stable_steps = 0
        self.report: dict[str, Any] = {}
        if not task.mit or self.lock is None or task.action_tick is not None:
            raise UnsafeStage("expected_locked_mit_entry")
        if self.box.contains(self.initial):
            raise UnsafeStage("already_aligned")
        if task.arrival is not None and not task.arrival["accepted"]:
            raise UnsafeStage("failed_arrival")
        if task.metrics.first_failures_s or task.safety_failures():
            raise UnsafeStage("unsafe_entry")
        if task.metrics.broken_pos_y or task.metrics.ear_neck_broken:
            raise UnsafeStage("prebroken")
        if peel.side == "pos_y":
            if not (
                peel_complete(task, "neg_y")
                and task.metrics.conveyor_deposited_neg_y
                and task.metrics.pad_release_clean_neg_y
            ):
                raise UnsafeStage("missing_south_delivery")
        elif task.metrics.broken:
            raise UnsafeStage("prebroken")
        if not task.tank_supported_on_table():
            raise UnsafeStage("unsupported_tank")

    def observe(self, task: TankDeflashTask, loads: dict[str, float]) -> None:
        """Require intact anchors and unloaded, settled tank before handoff."""
        self.peel.observe(task, loads)
        now = float(task.data.time)
        if task.locked_base != self.lock:
            task.metrics.first_failures_s.setdefault("station_changed", now)
        self.peak_delta = max(
            self.peak_delta, float(np.max(task.seam_damage - self.damage))
        )
        if not np.array_equal(task.data.eq_active, self.anchors):
            task.metrics.first_failures_s.setdefault("alignment_break", now)
        v = task.data.qvel[task.tank_dofadr : task.tank_dofadr + 6]
        stable = (
            np.linalg.norm(v[:3]) <= 0.005
            and np.linalg.norm(v[3:]) <= math.radians(0.5)
            and task._active_front_press is None
            and not any(loads.values())
            and not any(n > 0 for _, n in task._last_clamp_map.values())
            and self.box.contains(TankPoseSE2.from_task(task))
        )
        self.stable_steps = self.stable_steps + 1 if stable else 0

    def finish(self, task: TankDeflashTask) -> dict[str, Any]:
        """Check the handoff on the live state using the same gate in replay."""
        from feibian.tank_deflash.stage_bench import UnsafeStage

        duration = float(task.data.time) - self.start
        dt = float(task.model.opt.timestep)
        settled = self.stable_steps * dt
        pose = TankPoseSE2.from_task(task)
        if not self.box.contains(pose) or not task.tank_supported_on_table():
            raise UnsafeStage("outside_alignment_window")
        if settled < 0.4 or abs(duration * 25 - round(duration * 25)) > 1e-6:
            raise UnsafeStage("unsettled_or_off_clock")
        if task.metrics.first_failures_s or task.safety_failures():
            raise UnsafeStage("unsafe_alignment")
        self.report = {
            "duration_s": round(duration, 6),
            "stable_s": round(settled, 6),
            "peak_damage_increase": self.peak_delta,
            "entry": [self.initial.x, self.initial.y, self.initial.yaw_deg],
            "exit": [pose.x, pose.y, pose.yaw_deg],
            "peak_wrist_torque_nm": self.peel.peak_torque,
            "peak_sensor_force_n": self.peel.peak_force,
        }
        return self.report


def in_south_draw_window(pose: TankPoseSE2) -> bool:
    """Return whether both palms can approach the sidewalls from the fixed stand."""
    return (
        0.89 <= pose.x <= 0.91
        and -0.505 <= pose.y <= -0.475
        and 13 <= pose.yaw_deg <= 15
    )


def used_wall_draw(task: TankDeflashTask) -> bool:
    """The two-arm draw leaves a different sheet shape from the single-wall push."""
    return any(event["stage"] == "wall_draw" for event in task.stage_events)


def align_west_corridor(task: TankDeflashTask, safe: SafeMotionController) -> None:
    """Execute a locked-base transfer. The caller owns 25 Hz latching and audit."""
    if task.action_tick is None or task.action_tick % 20 or not task.locked_base:
        raise ValueError("Expected a locked base and an MIT action boundary")
    if task.metrics.broken_pos_y or task.metrics.first_failures_s:
        raise ValueError("Expected intact short sheet and clean arrival")
    task.mark_stage("align_west", 3)
    drawn = used_wall_draw(task)
    seed_left = np.array([0.76, -0.03, -0.56, -2.16, -2.42, 0.57, 1.39])

    def tank_point(x: float, y: float, z: float) -> np.ndarray:
        return task.data.xpos[task.tank_body] + task.tank_rotmat() @ [x, y, z]

    def tcp(arm: str) -> np.ndarray:
        return task.data.site_xpos[task.tcp_site[arm]].copy()

    def solve(arm, goal, iterations, rotation=None, weight=0.0, seed=None):
        q, _ = safe.solve_ik_current_se2(
            arm,
            goal,
            rotation,
            task.arm_target(arm) if seed is None else seed,
            iters=iterations,
            rot_weight=weight,
        )
        return q

    def tick(commands):
        for arm, q in commands.items():
            task.set_arm(arm, q)
        task.step(10)
        task.step(10)

    def joints(commands, frames, hold=0):
        start = {arm: task.arm_target(arm).copy() for arm in commands}
        for i in range(1, frames + 1):
            u = i / frames
            blend = u * u * (3.0 - 2.0 * u)
            tick(
                {
                    arm: start[arm] + blend * (q - start[arm])
                    for arm, q in commands.items()
                }
            )
        for _ in range(hold):
            tick({})

    def line(goals, frames, hold, start=None):
        if start is None:
            start = {arm: tcp(arm) for arm in goals}
        for i in range(1, frames + 1):
            tick(
                {
                    arm: solve(
                        arm,
                        start[arm] + (np.asarray(goal) - start[arm]) * i / frames,
                        5,
                    )
                    for arm, goal in goals.items()
                }
            )
        for _ in range(hold):
            tick({})

    def turn(local, approach, height, down, drag_xy, loaded_z, length, brace=None):
        task.set_gripper("L", 0.0)
        q = solve(
            "L",
            tank_point(*local),
            100,
            tool_rot([0.7, 0, -1], [0, -1, 0]),
            0.04,
            seed_left,
        )
        joints({"L": q}, approach, 7)
        task.mark_stage("press", 3, arm="L", side="pos_y")
        task.set_active_front_press("L", "pos_y")
        line({"L": [*tcp("L")[:2], height]}, down, 5)
        goals = {"L": [*(tcp("L")[:2] + drag_xy), loaded_z]}
        if brace is not None and drawn:
            # A straight TCP retreat swings the R pitch link across the crown.
            q0 = task.arm_target("R").copy()
            clear = np.array([-1.60, -0.12, 1.48, 0.035, 2.2, -0.745, 0.558])
            start = tcp("L")
            delta = np.asarray(goals["L"]) - start
            for i in range(1, length + 1):
                u = i / length
                tick(
                    {"L": solve("L", start + delta * u, 5), "R": q0 + (clear - q0) * u}
                )
            for _ in range(4):
                tick({})
        else:
            if brace is not None:
                goals["R"] = brace
            line(goals, length, 4)
        line({"L": [*tcp("L")[:2], 1.27]}, 19, 4)
        task.set_active_front_press(None, None)
        task.mark_stage("release_press", 3, arm="L", side="pos_y")

    # Clear the top before descending to right-hand sidewall contact.
    joints({"R": solve("R", [0.31, -0.46, 1.26], 80)}, 22)
    entry = tank_point(-0.34, -0.13, 0.16)
    joints({"R": solve("R", entry, 80)}, 36)
    line({"R": entry + [0.17, -0.02, 0]}, 27, 7, {"R": entry})
    line({"R": [0.785, -0.60, 0.97]}, 23, 6)
    line({"R": [0.82, -0.54, 0.995]}, 18, 8)
    line({"R": [0.84, -0.45, 1.025]}, 24, 12)

    # The second stroke shifts the bracing hand back to keep its wrist clear.
    turn((-0.1, 0.305, 0.4), 45 if drawn else 59, 1.085, 27, [-0.12, -0.20], 1.077, 32)
    turn(
        (0.04, 0.21, 0.39),
        24 if drawn else 30,
        1.055,
        28,
        [-0.23, -0.065],
        1.022,
        30,
        [0.74, -0.47, 0.97],
    )

    # Approach opposite vertical walls with silicone toward the tank.
    task.mark_stage("sidewall_transfer", 3)
    left = solve(
        "L",
        [0.665, 0.18, 0.998],
        80,
        tool_rot([1, -0.4, -0.35], [0, -1, 0]),
        0.045,
        seed_left,
    )
    if drawn:
        joints({"L": left, "R": solve("R", [0.62, -0.578, 0.985], 40)}, 25, 4)
    else:
        joints({"L": left}, 31, 7)
        joints({"R": solve("R", [0.62, -0.578, 0.985], 40)}, 16)
    right = solve(
        "R", [0.67, -0.575, 0.987], 90, tool_rot([1, 0.62, -0.40], [0, 0, -1]), 0.055
    )
    joints({"R": right}, 22 if drawn else 29, 5 if drawn else 6)
    line({"L": [0.78, 0.03, 0.975], "R": [0.78, -0.39, 0.975]}, 33, 10)
    line({"L": [0.58, -0.03, 0.97], "R": [0.635, -0.286, 0.97]}, 23, 0)
    task.mark_stage("retract_west", 4)
    line({"L": [0.63, 0.203, 1.01], "R": [0.63, -0.589, 0.996]}, 21, 9)
    line({"L": [0.59, 0.23, 1.29], "R": [0.58, -0.605, 1.29]}, 23, 4)
    joints(
        {arm: compact_ready_arm_q(task, safe, arm, task.locked_base) for arm in "LR"},
        38 if drawn else 45,
        10 if drawn else 12,
    )


def _push_south_wall(task: TankDeflashTask, safe: SafeMotionController) -> None:
    """Push the rigid wall with the left palm below the skirt, then fully retract."""
    from feibian.tank_deflash.stage_bench import UnsafeStage

    pose = TankPoseSE2.from_task(task)
    arm = "L"
    if not (
        0.838 <= pose.x <= 0.862
        and -0.575 <= pose.y < -0.55
        and 13.8 <= pose.yaw_deg <= 15.2
    ):
        raise UnsafeStage("south_coarse_alignment_required")
    rot = tool_rot([1.0, 0.08, -0.10], [0.0, -1.0, 0.0])
    approach = np.array([0.817, -1.109, 1.006])
    side = "neg_y"
    steps = 80

    def ik(point: np.ndarray, seed: np.ndarray) -> np.ndarray:
        q, error = safe.solve_ik_current_se2(
            arm,
            point,
            rot,
            seed,
            iters=90,
            rot_weight=0.19,
            site_id=task.palm_site[arm],
        )
        if not np.isfinite(q).all() or error > 0.006:
            raise UnsafeStage("alignment_ik")
        return q

    def tick(q: np.ndarray) -> None:
        task.set_arm(arm, q)
        task.step(10)
        task.step(10)

    def transit(q: np.ndarray, ticks: int) -> None:
        q0 = task.arm_target(arm)
        for k in range(1, ticks + 1):
            tick(q0 + (q - q0) * _q5(k / ticks))

    task.mark_stage("align_approach", 3, arm=arm, side=side)
    home = task.arm_target(arm)
    task.set_gripper(arm, 0.0, slam_guard=False)
    contact = ik(approach, home)
    pre = ik(approach + [0, 0, 0.10], contact)
    transit(pre, 58)
    transit(contact, 18)
    task.mark_stage("wall_push", 3, arm=arm, side=side)
    q = contact
    for k in range(1, steps + 1):
        u = k / steps
        p = approach.copy()
        p[1] += 0.135 * (0.7 * u + 0.3 * _q5(u))
        q = ik(p, q)
        tick(q)
        if task.data.xpos[task.tank_body, 1] > -0.535:
            break
    task.mark_stage("unload_wall", 4, arm=arm, side=side)
    transit(contact, max(24, int(k * 0.65)))
    transit(pre, 18)
    transit(home, 55)
    task.set_gripper(arm, task.finger_open, slam_guard=False)
    for _ in range(16):
        tick(home)


def correct_and_peel_fixed(
    task: TankDeflashTask,
    safe: SafeMotionController,
    audit: CorrectionAudit,
    variant: str,
) -> tuple[SkillOutcome, float]:
    """Execute both skills with one action clock, controller state and contact history."""
    from feibian.tank_deflash.timed_peel import solve_timed_peel

    side = audit.peel.side
    previous = task.post_step_observer
    task.post_step_observer = audit.observe
    task.action_tick = 0
    try:
        if side == "pos_y":
            align_west_corridor(task, safe)
        elif in_south_draw_window(audit.initial):
            from feibian.tank_deflash.chute_reception import correct_south_offset

            correct_south_offset(task, safe)
        else:
            _push_south_wall(task, safe)
        report = audit.finish(task)
        task.mark_stage("alignment_complete", 3, side=side, **report)
        task.post_step_observer = audit.peel.observe
        audit.peel.timed = True
        return solve_timed_peel(
            task, safe, side, variant=variant, after_correction=True
        )
    finally:
        task.action_tick = None
        task.held_action = None
        task.post_step_observer = previous


def deliver_long_and_lock_west(
    task: TankDeflashTask,
    safe: SafeMotionController,
    grip: float,
    cfg: FixedBaseDeflashConfig,
) -> None:
    """Carry the detached long skirt to the belt and arrive at the west fixture."""
    from feibian.tank_deflash.stage_bench import StageProbe, UnsafeStage

    if (
        task.locked_base != cfg.south_base_se2
        or not task.mit
        or not peel_complete(task, "neg_y")
        or held_arm(task, "neg_y") != "L"
        or task.metrics.broken_pos_y
        or task.metrics.first_failures_s
        or task.safety_failures()
    ):
        raise UnsafeStage("invalid_transfer_entry")
    audit = PeelSubstepAudit(
        "pos_y", task.stage_events, event_start=len(task.stage_events)
    )
    previous = task.post_step_observer
    carrying = True
    table_draw = task.arrival is None and (
        used_wall_draw(task) or any(e["stage"] == "draw" for e in task.stage_events)
    )

    def monitor(t: TankDeflashTask, loads: dict[str, float]) -> None:
        audit.observe(t, loads)
        if carrying and not t.flash_clamp_detail("L", "neg_y")[0]:
            t.metrics.first_failures_s.setdefault("early_release", float(t.data.time))

    def regulate() -> None:
        nonlocal grip
        # Leave rail moment for the hanging skirt as the arm lifts and turns.
        lo, hi = (154, 186) if table_draw else (190, 250)
        grip = _reg_gripper_peel(task, "L", "neg_y", grip, lo_fn=lo, hi_fn=hi)
        task.set_gripper("L", grip, slam_guard=False)

    def carry_step() -> None:
        regulate()
        if task.flash_clamp_detail("L", "neg_y")[1] >= 15:
            task.mark_conveyor_release_clamp("L", "neg_y")

    task.post_step_observer = monitor
    try:
        with StageProbe(task, stop_on_failure=True):
            task.locked_base = None
            task.mark_stage("drop", 4, arm="L", side="neg_y")
            safe.nav_se2_segment(
                float(task.base_xy()[0]),
                -1.60,
                task.base_yaw(),
                hold_arm_q={a: task.arm_target(a) for a in "LR"},
            )
            d = task.data
            q0 = d.qpos[task.arm_qadr["L"]].copy()
            right = d.qpos[task.arm_qadr["R"]].copy()
            sid = task.tcp_site["L"]
            axis = d.site_xmat[sid].reshape(3, 3).copy()
            yaw = task.base_yaw()
            rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            point = np.r_[task.base_xy() + rot @ [0.76, 0.14], 1.56]
            goal, _ = safe.solve_ik_current_se2(
                "L", point, axis, q0, iters=170, rot_weight=0.09
            )
            for k in range(105):
                task.set_arm("L", q0 + (goal - q0) * _q5(min(1.0, (k + 1) / 90)))
                task.set_arm("R", right)
                regulate()
                task.step(10)
            hold = {a: d.qpos[task.arm_qadr[a]].copy() for a in "LR"}
            for waypoint in [
                (
                    -0.22 - max(0.0, float(task.torso_sh_x_offset)),
                    float(task.base_xy()[1]),
                    task.base_yaw(),
                ),
                task.base_for_torso(0.14, 0.16, np.pi / 2),
            ]:
                safe.nav_se2_segment(
                    *waypoint,
                    speed_mps=2.8,
                    yaw_rps=2.5,
                    max_acc_mps2=2.0,
                    hold_arm_q=hold,
                    on_step_fn=carry_step,
                    record_every=3,
                )
            if not task.mark_conveyor_release_clamp("L", "neg_y"):
                raise UnsafeStage("no_terminal_grip")
            task.mark_stage("belt_release", 4, arm="L", side="neg_y")
            carrying = False
            safe.ramp_gripper("L", float(task.finger_open), steps=4, substeps=6)
            # Lift clear of the lip before retracting the wrist over the belt.
            if table_draw:
                retreat, steps = [0, -0.095, 0.045], 90
            elif task.arrival:
                retreat, steps = [0, -0.13, 0.075], 80
            else:
                retreat, steps = [0, -0.28, 0.035], 100
            goal, _ = safe.solve_ik_current_se2(
                "L",
                d.site_xpos[sid] + retreat,
                d.site_xmat[sid].reshape(3, 3).copy(),
                hold["L"],
                iters=140,
                rot_weight=0.22,
            )
            for k in range(steps):
                task.set_arm("L", hold["L"] + (goal - hold["L"]) * _q5((k + 1) / steps))
                task.set_gripper("L", float(task.finger_open), slam_guard=False)
                task.step(10)
            for _ in range(100):
                if task.metrics.conveyor_deposited_neg_y:
                    break
                task.step(10)
            if not (
                task.metrics.pad_release_clean_neg_y
                and task.metrics.conveyor_deposited_neg_y
            ):
                raise UnsafeStage("long_delivery_failed")
            task.mark_stage("nav_west", 4)
            hold = {a: task.arm_target(a) for a in "LR"}
            safe.nav_se2_segment(-0.18, 0.16, task.base_yaw(), hold_arm_q=hold)
            safe.nav_se2_segment(*cfg.west_base_se2, hold_arm_q=hold)
            for _ in range(25):
                task.set_base_se2(*cfg.west_base_se2)
                task.step(10)
            task.locked_base = cfg.west_base_se2
            if task.safety_failures() or task.metrics.broken_pos_y:
                raise UnsafeStage("invalid_west_arrival")
    finally:
        task.post_step_observer = previous


def deliver_short_and_return(
    task: TankDeflashTask,
    safe: SafeMotionController,
    grip: float,
    cfg: FixedBaseDeflashConfig,
    *,
    direct: bool = False,
) -> None:
    """Lift the short skirt over the belt, release, park both arms and return south."""
    from feibian.tank_deflash.stage_bench import StageProbe, UnsafeStage

    if (
        task.locked_base != cfg.west_base_se2
        or not task.mit
        or not peel_complete(task, "pos_y")
        or held_arm(task, "pos_y") != "L"
        or task.metrics.first_failures_s
        or task.safety_failures()
    ):
        raise UnsafeStage("invalid_short_delivery")
    previous = task.post_step_observer
    audit = PeelSubstepAudit(
        "pos_y", task.stage_events, event_start=len(task.stage_events)
    )
    audit.broken = len(task.seam_eqs["pos_y"])
    carrying = True
    sid = task.tcp_site["L"]
    data = task.data

    def monitor(t: TankDeflashTask, loads: dict[str, float]) -> None:
        audit.observe(t, loads)
        if carrying and not t.flash_clamp_detail("L", "pos_y")[0]:
            t.metrics.first_failures_s.setdefault("early_release", float(t.data.time))

    def regulate() -> None:
        nonlocal grip
        grip = _reg_gripper_peel(task, "L", "pos_y", grip, lo_fn=175, hi_fn=220)
        task.set_gripper("L", grip, slam_guard=False)

    def navigate(goal: tuple[float, float, float]) -> None:
        safe.nav_se2_segment(
            *goal,
            hold_arm_q={a: task.arm_target(a) for a in "LR"},
            speed_mps=1.6,
            max_acc_mps2=1.6,
            yaw_rps=1.7,
        )

    task.post_step_observer = monitor
    try:
        with StageProbe(task, stop_on_failure=True):
            task.mark_stage("drop", 4, arm="L", side="pos_y")
            task.locked_base = None
            start = task.arm_target("L")
            if direct:
                # Lift above the table before turning the base toward the conveyor.
                offset = np.array([0, 0, -0.32, 0.06, 0, -0.35, 0.10])
                goal = np.clip(start + offset, *task.arm_limits["L"])
            else:
                goal, _ = safe.solve_ik_current_se2(
                    "L",
                    np.array([0.12, 0.55, 1.28]),
                    data.site_xmat[sid].reshape(3, 3).copy(),
                    start,
                    iters=150,
                    rot_weight=0.12,
                )
            steps = 55 if direct else 70
            for i in range(steps):
                task.set_arm("L", start + (goal - start) * _q5((i + 1) / steps))
                regulate()
                task.step(10)
            safe.nav_se2_segment(
                -0.18,
                0.16,
                0.79 if direct else 0.0,
                hold_arm_q={a: task.arm_target(a) for a in "LR"},
                on_step_fn=regulate,
            )
            if not task.mark_conveyor_release_clamp("L", "pos_y"):
                raise UnsafeStage("short_release_off_belt")
            task.mark_stage("belt_release", 4, arm="L", side="pos_y")
            carrying = False
            safe.ramp_gripper("L", float(task.finger_open), steps=4, substeps=6)
            start = task.arm_target("L")
            goal, _ = safe.solve_ik_current_se2(
                "L",
                data.site_xpos[sid] + [-0.11, 0.03, 0.10],
                data.site_xmat[sid].reshape(3, 3).copy(),
                start,
                iters=90,
                rot_weight=0.19,
            )
            for i in range(60):
                task.set_arm("L", start + (goal - start) * _q5((i + 1) / 60))
                task.step(10)
            for _ in range(180):
                if task.metrics.conveyor_deposited_pos_y:
                    break
                task.step(10)
            if not (
                task.metrics.conveyor_deposited_pos_y
                and task.metrics.pad_release_clean_pos_y
            ):
                raise UnsafeStage("short_delivery_failed")
            task.mark_stage("nav_home", 4)
            q0 = {a: task.arm_target(a) for a in "LR"}
            q1 = {
                a: compact_ready_arm_q(task, safe, a, cfg.south_base_se2) for a in "LR"
            }
            for i in range(115):
                for arm in "LR":
                    task.set_arm(
                        arm, q0[arm] + (q1[arm] - q0[arm]) * _q5((i + 1) / 115)
                    )
                task.step(10)
            if direct:
                # Travel facing down the west aisle and turn east at the south corner.
                navigate((-0.23, 0.0, -np.pi / 2))
                navigate((-0.23, -1.55, -np.pi / 2))
                navigate((-0.23, -1.55, 0.0))
            else:
                navigate((-0.18, -1.48, 0.0))
            navigate(cfg.south_base_se2)
            for _ in range(25):
                task.set_base_se2(*cfg.south_base_se2)
                task.step(10)
            task.locked_base = cfg.south_base_se2
            task.mark_stage("home_lock", 4)
            for _ in range(30):
                task.step(10)
            if not task.metrics.success or task.safety_failures():
                raise UnsafeStage("station_incomplete")
    finally:
        task.post_step_observer = previous


def align_south_fixed(
    task: TankDeflashTask,
    cfg: FixedBaseDeflashConfig,
    snap_cb: Callable[[], None] | None = None,
) -> SkillOutcome:
    """Align to the same pose window used for isolated long-side collection."""
    from feibian.tank_deflash.front_pull_controller import (
        FrontPullConfig,
        FrontPullController,
    )

    start, wall = task.data.time, time.perf_counter()
    task.locked_base = cfg.south_base_se2
    task.mark_stage("align_south", 3)
    box = south_alignment_box()
    stages = []
    if not box.contains(TankPoseSE2.from_task(task)) and not task.safety_failures():
        result = FrontPullController(
            task, cfg=FrontPullConfig(record_every=cfg.record_every), on_frame=snap_cb
        ).run(target_box=box)
        stages.append(
            {
                "stage": "align_south",
                "success": result.success,
                "pose": result.final_pose,
            }
        )
    ok = (
        box.contains(TankPoseSE2.from_task(task))
        and not task.metrics.broken
        and all(s["success"] for s in stages)
    )
    return _build_outcome(
        "align_south_fixed",
        task,
        start,
        wall,
        cfg.south_base_se2,
        ok,
        "" if ok else "south_alignment",
        stages,
    )


def run_full_station_cycle(
    task: TankDeflashTask,
    safe: SafeMotionController,
    cfg: FixedBaseDeflashConfig = FixedBaseDeflashConfig(),
    *,
    run_south_align: bool = True,
    snap_cb: Callable[[], None] | None = None,
) -> SkillOutcome:
    """Validate both peels and belt deliveries continuously from one reset."""
    start, wall = task.data.time, time.perf_counter()
    stages = []

    def finish(reason: str) -> SkillOutcome:
        return _build_outcome(
            "station_cycle_v2",
            task,
            start,
            wall,
            cfg.south_base_se2,
            not reason,
            reason,
            stages,
        )

    if run_south_align:
        align = align_south_fixed(task, cfg, snap_cb)
        stages.append(align.to_dict())
        if not align.success:
            return finish("south_alignment")
    for side, peel in (
        ("neg_y", peel_long_side_fixed),
        ("pos_y", peel_short_side_fixed),
    ):
        if side == "pos_y":
            alignment = align_west_for_short_flash(task, safe, cfg, snap_cb=snap_cb)
            stages.append({"stage": "align_west", **alignment})
            if not alignment["success"]:
                return finish("west_alignment")
            safe.nav_se2_segment(*cfg.west_base_se2)
            stages.append({"stage": "nav_west", "time_s": task.data.time})
        result, grip = peel(task, safe, cfg, snap_cb=snap_cb)
        stages.append(result.to_dict())
        if not result.success:
            return finish(result.reason)
        task.locked_base = None
        task.mark_stage("drop", 4, arm=result.held_arm, side=side)
        carry, _ = _drop_flash_on_conveyor(
            task,
            safe,
            side,
            grip,
            arm=result.held_arm,
            pre_nav_x=-0.22 if side == "neg_y" else None,
            snap_cb=snap_cb,
        )
        for _ in range(100):
            if (
                not carry
                or task.metrics.first_failures_s
                or getattr(task.metrics, "conveyor_deposited_" + side)
            ):
                break
            task.step(10)
        deposited = getattr(task.metrics, "conveyor_deposited_" + side)
        clean = getattr(task.metrics, "pad_release_clean_" + side)
        stages.append(
            {
                "stage": "drop_" + side,
                "carry": carry,
                "deposited": deposited,
                "clean": clean,
                "time_s": task.data.time,
            }
        )
        if not (carry and clean and deposited) or task.metrics.first_failures_s:
            return finish("drop_" + side)
    safe.nav_se2_segment(-0.22, -1.24, math.radians(45))
    if task.metrics.first_failures_s:
        return finish("return_transit")
    safe.nav_se2_segment(*cfg.south_base_se2)
    task.locked_base = cfg.south_base_se2
    stages.append({"stage": "nav_home", "time_s": task.data.time})
    return finish("return_home" if task.safety_failures() else "")
