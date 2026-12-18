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
"""Closed-loop deflashing primitives for the lpg300_latest gripper.

Provides three composable, smooth control primitives used by lpg300_latest:
1. ``straddle_clamp_flash``: geometry-checked dual-jaw straddle approach & clamp.
2. ``crack_tip_admittance_peel``: 3-state (CLIP_PEEL -> SEAM_ZIP -> DETACH_DONE)
   peel controller with C0-continuous force admittance and press-arm reach guard.
3. ``conveyor_center_drop``: belt-centered release with vertical peel-off lift
   (no large unidirectional wrist fling off the belt).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

import mujoco
import numpy as np


def _q5(s: float) -> float:
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


class PeelPhase(str, Enum):
    """Explicit peel state machine replacing scattered waypoint conditionals."""

    CLIP_PEEL = "clip_peel"
    SEAM_ZIP = "seam_zip"
    DETACH_DONE = "detach_done"


@dataclass(frozen=True)
class PeelWaypoint:
    """One nominal peel segment target in world/base SE(2) coordinates."""

    tcp_pos: tuple[float, float, float]
    base_x: float
    base_y: float
    base_yaw_deg: float
    n_nom: int = 18
    dm_fast: float = 0.016
    max_steps: int = 160
    phase: PeelPhase = PeelPhase.CLIP_PEEL


def smooth_admittance_step(
    f_m: float,
    f_soft: float,
    f_cap: float,
    v_hi: float,
    dm_fast: float,
    dm_min: float = 0.004,
    dm_retreat_max: float = 0.012,
    v_retreat_max: float = 0.28,
) -> tuple[float, float]:
    """Compute C0-continuous path velocity and joint step limit vs wrist force.

    Eliminates the 8x discontinuous jump in joint step size when force crosses
    f_cap, preventing recoil spikes in the narrow 58-75 N cooled peel window.
    """
    span = max(f_cap - f_soft, 1.0)
    if f_m <= f_soft:
        return float(v_hi), float(dm_fast)
    if f_m <= f_cap:
        alpha = (f_m - f_soft) / span
        vs = v_hi * (1.0 - alpha)
        dm = dm_fast + (dm_min - dm_fast) * alpha
        return float(vs), float(dm)
    over = f_m - f_cap
    vs = -min(v_retreat_max, 0.09 * over)
    # Ramp retreat joint limit continuously from dm_min up to dm_retreat_max.
    beta = min(1.0, over / 6.0)
    dm = dm_min + (dm_retreat_max - dm_min) * beta
    return float(vs), float(dm)


def straddle_clamp_flash(
    task: Any,
    safe: Any,
    arm: str,
    side: str,
    col: int,
    nu: int,
    nv: int,
    rot_target: np.ndarray,
    *,
    q_init: np.ndarray | None = None,
    dx_bias: float = 0.004,
    dy_bias: float = 0.006,
    dz_bias: float = -0.015,
    approach_vec: np.ndarray | None = None,
    axial_bite_depth: float | None = None,
    p_hover: np.ndarray | None = None,
    target_fn: float = 195.0,
    max_fn: float = 215.0,
    min_verts_per_jaw: int = 4,
    policy_decimation: int | None = None,
    max_retries: int = 1,
    press_cb: Callable[[], None] | None = None,
    snap_cb: Callable[[], None] | None = None,
) -> tuple[np.ndarray, float, bool, float, int, int]:
    """Approach and dual-jaw clamp a flash column using live vertex geometry.

    If the first close yields a one-sided contact (bottom jaw pushing the sheet
    down or top jaw snagging beneath), backs out to p_lp, shifts dz in the
    corrective direction, and retries once.
    """
    q_arm = task.data.qpos[task.arm_qadr[arm]].copy()
    seed = task.ergo_seed[arm] if q_init is None else np.asarray(q_init, dtype=np.float64)
    dz_cur = float(dz_bias)
    g1_id = mujoco.mj_name2id(task.model, mujoco.mjtObj.mjOBJ_GEOM, f"{arm}_jaw1_serrated_pad_col")
    g2_id = mujoco.mj_name2id(task.model, mujoco.mjtObj.mjOBJ_GEOM, f"{arm}_jaw2_serrated_pad_col")

    clamped, fn, n1, n2 = False, 0.0, 0, 0
    qg = float(task.finger_open)

    for attempt in range(max_retries + 1):
        vn = task.flex_vertices_world(side).reshape(nv, nu, 3)
        p5, p6 = vn[5, col].copy(), vn[6, col].copy()
        if axial_bite_depth is not None:
            z_ax = np.asarray(rot_target, dtype=np.float64)[:, 2]
            p_lb = p6 + z_ax * float(axial_bite_depth) + np.array([dx_bias, dy_bias, dz_cur], dtype=np.float64)
            p_lp = p6 - z_ax * 0.085 + np.array([dx_bias, dy_bias, dz_cur], dtype=np.float64)
        else:
            p_lb = 0.5 * (p5 + p6) + np.array([dx_bias, dy_bias, dz_cur], dtype=np.float64)
            if approach_vec is None:
                p_lp = p6 + np.array([dx_bias, -0.090, dz_cur], dtype=np.float64)
            else:
                p_lp = p_lb - np.asarray(approach_vec, dtype=np.float64)
        if p_hover is None:
            tz_p = float(task.layout["table_height"])
            p_lh = np.array(
                [float(p_lp[0]) - 0.16, min(float(p_lp[1]) - 0.14, -1.08), tz_p + 0.303],
                dtype=np.float64,
            )
        else:
            p_lh = np.asarray(p_hover, dtype=np.float64).copy()

        q_lb, _ = safe.solve_ik_current_se2(arm, p_lb, rot_target, seed, iters=110, rot_weight=0.35)
        q_lp, _ = safe.solve_ik_current_se2(arm, p_lp, rot_target, q_lb, iters=90, rot_weight=0.30)
        q_lh, _ = safe.solve_ik_current_se2(arm, p_lh, rot_target, q_lp, iters=90, rot_weight=0.15)

        seq = ((q_lh, 0.048, 10), (q_lp, 0.040, 10), (q_lb, 0.026, 14)) if attempt == 0 else ((q_lp, 0.036, 10), (q_lb, 0.024, 14))
        for qt, dm, min_n in seq:
            qs = q_arm.copy()
            ns = max(min_n, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
            if policy_decimation:
                ns = int(np.ceil(ns * 10 / policy_decimation))
            for k in range(1, ns + 1):
                q_arm = qs + (qt - qs) * _q5(k / float(ns))
                if press_cb is not None:
                    press_cb()
                task.set_arm(arm, q_arm)
                task.set_gripper(arm, float(task.finger_open), slam_guard=False)
                for _ in range((policy_decimation or 10) // 10):
                    task.set_arm(arm, q_arm)
                    task.step(10)
                if snap_cb is not None and k % 3 == 0:
                    snap_cb()

        qg, *_ = safe.close_gripper_force_capped(
            arm,
            side,
            target_fn=target_fn,
            max_fn=max_fn,
            q_arm=q_arm,
            press_cb=press_cb,
            record_every=3,
            policy_decimation=policy_decimation,
        )
        q_arm = task.data.qpos[task.arm_qadr[arm]].copy()
        clamped, fn, n1, n2 = task.flash_clamp_detail(arm, side)
        if clamped and n1 >= min_verts_per_jaw and n2 >= min_verts_per_jaw:
            break
        if attempt < max_retries:
            # Open jaws and adjust Z according to which jaw contacted the sheet.
            safe.ramp_gripper(arm, float(task.finger_open), steps=3, substeps=6)
            if n1 > n2:
                # Bottom jaw (-Y_pgc) sat on top of sheet -> lower bite height.
                dz_cur -= 0.014
            elif n2 > n1:
                # Top jaw (+Y_pgc) caught under sheet -> raise bite height.
                dz_cur += 0.014
            else:
                # Missed in air: pull slightly toward live p6 height.
                vn_now = task.flex_vertices_world(side).reshape(nv, nu, 3)
                j_mid_z = 0.5 * (float(task.data.geom_xpos[g1_id, 2]) + float(task.data.geom_xpos[g2_id, 2])) if (g1_id >= 0 and g2_id >= 0) else float(task.data.site_xpos[task.tcp_site[arm], 2])
                dz_cur += float(np.clip(float(vn_now[6, col, 2]) - j_mid_z, -0.025, 0.025))

    return q_arm, float(qg), bool(clamped), float(fn), int(n1), int(n2)


def crack_tip_admittance_peel(
    task: Any,
    safe: Any,
    arm: str,
    side: str,
    waypoints: tuple[PeelWaypoint, ...],
    q_arm: np.ndarray,
    qg: float,
    *,
    ext_force_cb: Callable[[str], tuple[float, float, float, float]],
    press_cb: Callable[[], None] | None,
    reg_grip_cb: Callable[[float], float],
    snap_cb: Callable[[], None] | None = None,
    clip_target_count: int = 3,
    f_soft: float = 44.0,
    f_cap_clip_early: float = 64.5,
    f_cap_clip_late: float = 61.5,
    f_cap_zip: float = 70.5,
    f_cap_final2: float = 72.2,
    v_hi_clip_early: float = 0.36,
    v_hi_clip_late: float = 0.32,
    v_hi_zip: float = 0.32,
    v_hi_final2: float = 0.25,
    press_anchor_xy: np.ndarray | None = None,
    max_press_reach_m: float = 0.88,
    min_peel_z_zip: float | None = None,
    tilt_guard_deg: float = 4.0,
    tilt_soft_deg: float | None = None,
    press_guard_n: float = 999.0,
    skip_clip_after_wp: int = 2,
) -> tuple[np.ndarray, float, list[int], list[dict[str, Any]]]:
    """Execute explicit 3-state peel (CLIP_PEEL -> SEAM_ZIP -> DETACH_DONE).

    Transitions out of low-Z clip waypoints as soon as clips reach
    clip_target_count, raises Z to preserve peel angle >= 65 deg, clamps base
    translation inside press_anchor_xy reach, and applies C0-continuous
    admittance with smooth Z-relief tilt guarding so force stays below 75 N.
    """
    q_arm = q_arm.copy()
    tz_peel = float(task.layout["table_height"])
    eff_min_peel_z = (tz_peel + 0.723) if min_peel_z_zip is None else float(min_peel_z_zip)
    eff_tilt_soft = float(tilt_guard_deg) - 0.6 if tilt_soft_deg is None else float(tilt_soft_deg)
    state_log: list[dict[str, Any]] = []

    for wi, wp in enumerate(waypoints):
        rem_a = [i for i, eq in enumerate(task.seam_eqs[side]) if task.data.eq_active[eq]]
        if not rem_a or task.flash_clamp_detail(arm, side)[1] < 10.0:
            break
        # Skip trailing CLIP_PEEL waypoints once clips are broken and the lift-arc waypoints have finished.
        if wi >= skip_clip_after_wp and wp.phase == PeelPhase.CLIP_PEEL and int(task.metrics.clips_broken) >= clip_target_count:
            continue

        p0 = task.data.site_xpos[task.tcp_site[arm]].copy()
        wpos_a = np.asarray(wp.tcp_pos, dtype=np.float64).copy()
        if wp.phase == PeelPhase.SEAM_ZIP:
            wpos_a[2] = max(float(wpos_a[2]), eff_min_peel_z)

        bxs, bys, bws = float(task.base_xy()[0]), float(task.base_xy()[1]), float(task.base_yaw())
        bxt, byt = float(wp.base_x), float(wp.base_y)
        if press_anchor_xy is not None:
            vec = np.array([bxt - float(press_anchor_xy[0]), byt - float(press_anchor_xy[1])], dtype=np.float64)
            dist = float(np.linalg.norm(vec))
            if dist > max_press_reach_m:
                vec *= max_press_reach_m / dist
                bxt = float(press_anchor_xy[0]) + float(vec[0])
                byt = float(press_anchor_xy[1]) + float(vec[1])
        bwt = float(np.deg2rad(wp.base_yaw_deg))

        u = 0.0
        vs_prev = 0.0
        step_i = 0
        for step_i in range(wp.max_steps):
            rem_a = [i for i, eq in enumerate(task.seam_eqs[side]) if task.data.eq_active[eq]]
            if not rem_a:
                break
            if wi >= skip_clip_after_wp and wp.phase == PeelPhase.CLIP_PEEL and int(task.metrics.clips_broken) >= clip_target_count:
                break

            _, _, f_rf, f_ri = ext_force_cb(arm)
            f_m = max(f_rf, f_ri, float(np.linalg.norm(task._filtered_wrench[arm][:3])))

            clips_done = int(task.metrics.clips_broken) >= clip_target_count
            if not clips_done:
                f_cap = f_cap_clip_early if wi <= 1 else f_cap_clip_late
                v_hi = v_hi_clip_early if wi <= 1 else v_hi_clip_late
                dm_min = 0.0035
                dm_ret = 0.011
            elif len(rem_a) > 2:
                f_cap = f_cap_zip
                v_hi = v_hi_zip
                dm_min = 0.0055
                dm_ret = 0.011
            else:
                f_cap = f_cap_final2
                v_hi = v_hi_final2
                dm_min = 0.0055
                dm_ret = 0.010

            vs_raw, dm_lim = smooth_admittance_step(
                f_m=f_m,
                f_soft=f_soft,
                f_cap=f_cap,
                v_hi=v_hi,
                dm_fast=wp.dm_fast,
                dm_min=dm_min,
                dm_retreat_max=dm_ret,
            )
            tlt_now = float(task._wb_tilt_deg_step)
            if tlt_now > tilt_guard_deg or float(task._last_press_top_fn) > press_guard_n:
                vs_raw = min(vs_raw, -0.18)
                dm_lim = min(dm_lim, 0.0065)
            elif tlt_now > eff_tilt_soft:
                vs_raw = min(vs_raw, 0.0)
                dm_lim = min(dm_lim, 0.008)
            # Rate-limit forward acceleration so slack->taut transitions never spike.
            if vs_raw > vs_prev + 0.09:
                vs = vs_prev + 0.09
            else:
                vs = vs_raw
            vs_prev = vs

            u = float(np.clip(u + vs / float(wp.n_nom), 0.0, 1.0))
            task.set_base_se2(
                bxs + (bxt - bxs) * u,
                bys + (byt - bys) * u,
                bws + (bwt - bws) * u,
            )
            p_cmd = p0 + (wpos_a - p0) * u
            if tlt_now > eff_tilt_soft:
                z_rel_drop = min(0.030, 0.015 * (tlt_now - eff_tilt_soft))
                p_cmd[2] = max(tz_peel + 0.14, float(p_cmd[2]) - z_rel_drop)
            q_sol, _ = safe.solve_ik_current_se2(arm, p_cmd, None, q_arm, iters=30, rot_weight=0.0)
            q_arm = q_arm + np.clip(q_sol - q_arm, -dm_lim, dm_lim)
            if f_m > f_cap + 1.5:
                q_act = task.data.qpos[task.arm_qadr[arm]].copy()
                q_arm = 0.70 * q_arm + 0.30 * q_act
            if press_cb is not None:
                press_cb()
            qg = reg_grip_cb(qg)
            task.set_arm(arm, q_arm)
            task.set_gripper(arm, qg, slam_guard=False)
            task.step(5)
            qg = reg_grip_cb(qg)
            task.set_gripper(arm, qg, slam_guard=False)
            task.step(5)
            if snap_cb is not None and step_i % 3 == 0:
                snap_cb()
            if task.flash_clamp_detail(arm, side)[1] < 10.0:
                break
            if u >= 0.999 and float(np.linalg.norm(task.data.site_xpos[task.tcp_site[arm]] - wpos_a)) < 0.030:
                break

        rem_end = [i for i, eq in enumerate(task.seam_eqs[side]) if task.data.eq_active[eq]]
        state_log.append(
            {
                "wp": wi,
                "phase": wp.phase.value,
                "t": round(float(task.data.time), 2),
                "steps": step_i + 1,
                "u": round(u, 2),
                "rem": len(rem_end),
                "clips": int(task.metrics.clips_broken),
                "fn": round(float(task.flash_clamp_detail(arm, side)[1]), 1),
                "arm": round(float(task.metrics.peak_single_arm_force_n), 1),
                "pp": round(float(task.metrics.peak_press_hold_force), 1),
                "Mp": round(float(task.metrics.peak_rail_pitch_moment_nm), 2),
            }
        )

    rem_final = [i for i, eq in enumerate(task.seam_eqs[side]) if task.data.eq_active[eq]]
    return q_arm, float(qg), rem_final, state_log


def _tool_rot(z_dir: tuple[float, float, float], up_hint: tuple[float, float, float]) -> np.ndarray:
    z = np.asarray(z_dir, dtype=np.float64)
    z /= max(float(np.linalg.norm(z)), 1e-9)
    up = np.asarray(up_hint, dtype=np.float64)
    y = up - float(np.dot(up, z)) * z
    y /= max(float(np.linalg.norm(y)), 1e-9)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def conveyor_center_drop(
    task: Any,
    safe: Any,
    arm: str,
    other_arm: str,
    side: str,
    q_arm: np.ndarray,
    q_other: np.ndarray,
    qg: float,
    *,
    reg_carry_cb: Callable[[float], float],
    drop_xyz: tuple[float, float, float] | None = None,
    base_drop_x: float = 0.14,
    base_drop_yaw_deg: float = 90.0,
    pre_nav_x: float | None = -0.22,
    nav_speed: float = 2.80,
    nav_acc: float = 2.00,
    dm_drop: float = 0.018,
    release_at_arrival: bool = False,
    snap_cb: Callable[[], None] | None = None,
) -> tuple[np.ndarray, bool, float]:
    """Carry flash to left conveyor center and release via downward jaw-mouth dump.

    Pitches the jaw mouth downward (z_tcp ~ [0, 0.35, -0.94]) over belt center so
    gravity clears the curved jaw hooks cleanly onto the slats with zero wrist
    force spike, then lifts vertically (+Z).
    """
    q_arm = q_arm.copy()
    q_other = q_other.copy()
    hold_q = {arm: q_arm.copy(), other_arm: q_other.copy()}

    def _nav_cb() -> None:
        nonlocal qg
        qg = reg_carry_cb(qg)
        task.set_gripper(arm, qg, slam_guard=False)
        if task.flash_clamp_detail(arm, side)[1] >= 15.0:
            task.mark_conveyor_release_clamp(arm, side)

    y_drop = float(task.layout.get("left_conveyor", {}).get("safe_base_y_max", 0.16))
    bx_d, by_d, bw_d = task.base_for_torso(
        float(base_drop_x), y_drop, float(np.deg2rad(base_drop_yaw_deg))
    )
    if pre_nav_x is not None:
        px_pre = float(pre_nav_x) - max(0.0, float(task.torso_sh_x_offset))
        safe.nav_se2_segment(
            px_pre,
            float(task.base_xy()[1]),
            float(task.base_yaw()),
            speed_mps=float(nav_speed),
            yaw_rps=2.50,
            max_acc_mps2=float(nav_acc),
            hold_arm_q=hold_q,
            on_step_fn=_nav_cb,
            record_every=3,
        )
    safe.nav_se2_segment(
        bx_d,
        by_d,
        bw_d,
        speed_mps=float(nav_speed),
        yaw_rps=2.50,
        max_acc_mps2=float(nav_acc),
        hold_arm_q=hold_q,
        on_step_fn=_nav_cb,
        record_every=3,
    )

    if release_at_arrival:
        _, fn_d, _, _ = task.flash_clamp_detail(arm, side)
        carry_ok = bool(task.mark_conveyor_release_clamp(arm, side))
        safe.ramp_gripper(arm, float(task.finger_open), steps=4, substeps=6)
        p_now = task.data.site_xpos[task.tcp_site[arm]].copy()
        rot_now = task.data.site_xmat[task.tcp_site[arm]].reshape(3, 3).copy()
        p_up = p_now + np.array([0.0, 0.0, 0.16], dtype=np.float64)
        q_up, _ = safe.solve_ik_current_se2(arm, p_up, rot_now, q_arm, iters=55, rot_weight=0.12)
        if task.is_lpg300_latest:
            # Pronate forearm while lifting so open curved jaw hooks dump flash onto belt slats.
            q_up = q_up.copy()
            q_up[4] = float(np.clip(q_up[4] + (0.95 if arm == "L" else -0.95), -2.85, 2.85))
            q_up[5] = float(np.clip(q_up[5] - 0.35, -1.75, 1.75))
        q0u = q_arm.copy()
        for k_u in range(1, 11):
            q_arm = q0u + (q_up - q0u) * _q5(k_u / 10.0)
            task.set_arm(arm, q_arm)
            task.set_arm(other_arm, q_other)
            task.set_gripper(arm, float(task.finger_open), slam_guard=False)
            task.step(8)
            if snap_cb is not None and k_u % 3 == 0:
                snap_cb()
        return q_arm, carry_ok, float(fn_d)

    tz_drop = float(task.layout["table_height"])
    p_drop = (
        np.array([-0.02, 0.98, tz_drop + 0.263], dtype=np.float64)
        if drop_xyz is None
        else np.asarray(drop_xyz, dtype=np.float64)
    )
    rot_dn = _tool_rot((0.0, 0.35, -0.94), (1.0, 0.0, 0.0))
    q_st, err_st = safe.solve_ik_current_se2(arm, p_drop, rot_dn, q_arm, iters=110, rot_weight=0.22)
    if err_st > 0.020:
        q_alt, err_alt = safe.solve_ik_current_se2(arm, p_drop, rot_dn, task.ergo_seed[arm], iters=110, rot_weight=0.22)
        if err_alt < err_st:
            q_st = q_alt
    qd0 = q_arm.copy()
    n_dr = max(10 if dm_drop > 0.025 else 16, int(np.ceil(float(np.max(np.abs(q_st - qd0))) / float(dm_drop))))
    for k in range(1, n_dr + 1):
        q_arm = qd0 + (q_st - qd0) * _q5(k / float(n_dr))
        qg = reg_carry_cb(qg)
        task.set_arm(arm, q_arm)
        task.set_arm(other_arm, q_other)
        task.set_gripper(arm, qg, slam_guard=False)
        task.step(5)
        qg = reg_carry_cb(qg)
        task.set_gripper(arm, qg, slam_guard=False)
        task.step(5)
        if snap_cb is not None and k % 3 == 0:
            snap_cb()

    _, fn_d, _, _ = task.flash_clamp_detail(arm, side)
    carry_ok = bool(task.mark_conveyor_release_clamp(arm, side))
    safe.ramp_gripper(arm, float(task.finger_open), steps=4, substeps=6)

    p_now = task.data.site_xpos[task.tcp_site[arm]].copy()
    p_up = p_now + np.array([0.0, 0.0, 0.16 if task.is_lpg300_latest else 0.24], dtype=np.float64)
    q_up, _ = safe.solve_ik_current_se2(arm, p_up, rot_dn, q_arm, iters=65, rot_weight=0.15)
    q0u = q_arm.copy()
    n_up_post = 9 if task.is_lpg300_latest else 14
    for k_u in range(1, n_up_post + 1):
        q_arm = q0u + (q_up - q0u) * _q5(k_u / float(n_up_post))
        task.set_arm(arm, q_arm)
        task.set_arm(other_arm, q_other)
        task.set_gripper(arm, float(task.finger_open), slam_guard=False)
        task.step(8)
        if snap_cb is not None and k_u % 3 == 0:
            snap_cb()

    return q_arm, carry_ok, float(fn_d)
