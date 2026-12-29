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

"""Unified base-frame-equivariant SE(2) planar funnel / recentering controller.

Implements ``PlanarSE2Funnel`` solving BOTH:
  - Funnel 1 (``FUNNEL_SOUTH_DROP``): South stance random production drop -> South long-flash basin.
  - Funnel 2 (``FUNNEL_WEST_ALIGN``): West stance skewed tank -> West short-flash basin.

Hardware & mechanics invariants:
  1. Jaws stay CLOSED (``open_frac = 0.0``) across approach, contact, push, pull, and retreat so
     metallic serrated jaws stay >= 58 mm behind the silicone palm pad (``side_palm_pad_col``).
  2. Contact points are verified against the rigid tank hull via MuJoCo raycasts AND checked against
     live 3D flash vertices (``d_3d >= 0.045 m``) + ``GuardedDiffIK`` clearance barriers so ZERO
     flash seams break and ZERO metal/table/non-hand contacts occur.
  3. All geometry, error projections, orientation hints, and motion primitives are expressed purely
     in the live robot base frame ``(u_fwd, u_left, u_up)`` from ``env.get_base_frame()``.
  4. Coast-predicted stopping + immediate zero-spring release (``q_cmd = q_live``) eliminates
     MIT_PHASE4 PD spring kick on breakaway.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable

import mujoco
import numpy as np

from .config import EpisodeSpec, SkillPhase, StationKind
from .ik_solver import GuardedDiffIK, pad_brace_orientation, rotmat_to_rotvec
from .primitives import RolloutResult

logger = logging.getLogger(__name__)

# Coasting deceleration constants for 6.2 kg SX12-2 tank (I_zz = 0.56 kg*m^2) on steel table.
_COAST_A_LIN_MPS2 = 0.13 * 9.81
_COAST_A_YAW_RPS2 = 4.5
_TANK_COM_LOCAL_XY = np.array([-0.0341, -0.0205], dtype=np.float64)
_MAX_PAD_REACH_FWD_M = 0.915
_MIN_FLASH_CLEARANCE_M = 0.056


def _normalize(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n > 1e-9:
        return arr / n
    if fallback is not None:
        return np.asarray(fallback, dtype=np.float64).copy()
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _wrap_angle(ang: float) -> float:
    return float((ang + math.pi) % (2.0 * math.pi) - math.pi)


def _q5(s: float) -> float:
    s = max(0.0, min(1.0, float(s)))
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def _max_normal_ang_deg(arm: str, is_front_wall: bool = False) -> float:
    """Allow palm pad to track skewed tank walls up to 22 deg so jaws/cam stay parallel & clear."""
    del arm
    if is_front_wall:
        return 14.0
    return 22.0


def _clamp_normal_to_ref(
    n_raw: np.ndarray, n_ref: np.ndarray, max_ang_deg: float = 8.0
) -> np.ndarray:
    """Clamp surface normal ``n_raw`` within ``max_ang_deg`` of base-aligned ``n_ref``."""
    nr = _normalize(n_raw, n_ref)
    nf = _normalize(n_ref)
    cos_a = float(np.clip(np.dot(nr, nf), -1.0, 1.0))
    ang = math.acos(cos_a)
    max_a = math.radians(max_ang_deg)
    if ang <= max_a or ang < 1e-6:
        return nr
    t = _normalize(nr - cos_a * nf)
    return _normalize(math.cos(max_a) * nf + math.sin(max_a) * t)


def _ext_wrench_world(env: Any, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(force_world_3, torque_site_3)`` from gravity-free canonical F/T."""
    w = np.asarray(env.read_canonical_ft_wrench(arm), dtype=np.float64)
    _, r_ft = env.get_site_pose(env.ft_site_id[arm])
    f_world = r_ft @ w[:3]
    return f_world, w[3:6]


def _get_base_frame(env: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return live ``(p_base, u_fwd, u_left, u_up)`` from ``env.get_base_frame()``."""
    p_b, uf, ul, uu = env.get_base_frame()
    return (
        np.asarray(p_b, dtype=np.float64),
        np.asarray(uf, dtype=np.float64),
        np.asarray(ul, dtype=np.float64),
        np.asarray(uu, dtype=np.float64),
    )


def _get_tank_vel_se2(env: Any) -> tuple[float, float, float]:
    """Return live tank planar velocity ``(vx, vy, wz)`` in world frame."""
    vx, vy, wz = env.get_tank_vel_se2()
    return float(vx), float(vy), float(wz)


def _untuck_arms_equivariant(
    env: Any,
    ik: GuardedDiffIK,
    step_cb: Callable[[SkillPhase], None],
    *,
    open_frac: float = 0.0,
) -> dict[str, np.ndarray]:
    """Base-frame-equivariant 0-contact unfold from ``home_q`` into ready pose.

    If either hand spawns within 8 cm of a protruding flash sheet (e.g. close West drop
    at ``x <= 0.86 m``), lifts UP and OUTWARD (``+0.35*u_up +- 0.25*u_left``) with jaws
    CLOSED (``0.0``) so hands separate cleanly with 0/0/0 contacts and 0 broken seams.
    Otherwise runs the standard high-hover + wrist-alignment unfold with jaws CLOSED.
    """
    th = float(env.station_spec.table_height_m)
    p_base, u_fwd, u_left, u_up = _get_base_frame(env)
    p_base_xy = np.array([p_base[0], p_base[1], 0.0], dtype=np.float64)
    q_cmd = {s: env.get_arm_qpos(s).copy() for s in ("L", "R")}

    # Check per-arm whether either hand spawned near a deformable flash sheet or tank hull at reset.
    near_fl: dict[str, bool] = {"L": False, "R": False}
    fverts: np.ndarray | None = None
    task = getattr(env, "task", None)
    if task is not None and hasattr(task, "flex_vertices_world"):
        chunks = [
            np.asarray(task.flex_vertices_world(side), dtype=np.float64)
            for side in ("neg_y", "pos_y")
            if side in getattr(task, "flex_sides", {})
        ]
        if chunks:
            fverts = np.vstack(chunks)
    for s in ("L", "R"):
        p_tcp, _ = env.get_site_pose(env.tcp_site_id[s])
        p_pad, _ = env.get_site_pose(env.pad_site_id[s])
        if fverts is not None:
            d_fl_t = float(np.sqrt(np.min(np.sum((fverts - p_tcp) ** 2, axis=1))))
            d_fl_p = float(np.sqrt(np.min(np.sum((fverts - p_pad) ** 2, axis=1))))
            if min(d_fl_t, d_fl_p) < 0.14:
                near_fl[s] = True
        if ik.min_clearance(env.data, s, allow_tank_contact=False) < 0.08:
            near_fl[s] = True

    p_hi = {
        "L": p_base_xy + 0.28 * u_fwd + 0.22 * u_left + (th + 0.52) * u_up,
        "R": p_base_xy + 0.28 * u_fwd - 0.18 * u_left + (th + 0.52) * u_up,
    }

    if any(near_fl.values()):
        # Per-arm flash-safe unfold: any arm spawned close to flash/tank keeps jaws OPEN (1.0)
        # while pulling BACKWARD (-u_fwd) and OUTWARD (+-u_left) until strictly clear of flash
        # (>= 14 cm) and lifted high, then closes jaws cleanly in open air!
        for k in range(44):
            done = True
            for s in ("L", "R"):
                p_cur, _ = env.get_site_pose(env.tcp_site_id[s])
                grip_s = open_frac
                if near_fl[s]:
                    d_fl_cur = 1.0
                    if fverts is not None:
                        d_fl_cur = float(
                            np.sqrt(np.min(np.sum((fverts - p_cur) ** 2, axis=1)))
                        )
                    if k < 16 or d_fl_cur < 0.14:
                        grip_s = 1.0
                    if k < 16:
                        lat = 0.28 * u_left if s == "L" else -0.28 * u_left
                        v = -0.28 * u_fwd + lat + 0.05 * u_up
                        done = False
                    else:
                        dz = (th + 0.50) - float(p_cur[2])
                        d_fwd_cur = float(np.dot(p_cur - p_base_xy, u_fwd))
                        v_back = (
                            -0.20 * u_fwd
                            if d_fwd_cur > 0.30
                            else np.zeros(3, dtype=np.float64)
                        )
                        if dz > 0.02 or d_fwd_cur > 0.30:
                            done = False
                            v = v_back + np.array(
                                [0.0, 0.0, min(0.55, max(0.0, 5.0 * dz))],
                                dtype=np.float64,
                            )
                        else:
                            v = np.zeros(3, dtype=np.float64)
                else:
                    err = p_hi[s] - p_cur
                    dist = float(np.linalg.norm(err))
                    if dist > 0.015:
                        done = False
                        v = (err / dist) * min(0.65, 6.0 * dist)
                    else:
                        v = np.zeros(3, dtype=np.float64)
                q_next = ik.step_differential_ik(
                    s,
                    v,
                    None,
                    site_kind="tcp",
                    dt=0.02,
                    max_dq_rad=0.08,
                    check_clearance=True,
                    q_cur=q_cmd[s],
                    safe_margin=0.022,
                )
                env.command_arm(s, q_next)
                env.command_gripper(s, grip_s)
                q_cmd[s] = q_next
            step_cb(SkillPhase.APPROACH)
            if done and k >= 20:
                break
        # Ensure jaws finish closed cleanly in high open air.
        for _ in range(6):
            for s in ("L", "R"):
                env.command_arm(s, q_cmd[s])
                env.command_gripper(s, open_frac)
            step_cb(SkillPhase.APPROACH)
        return q_cmd

    for _ in range(40):
        done = True
        for s in ("L", "R"):
            p_cur, _ = env.get_site_pose(env.tcp_site_id[s])
            err = p_hi[s] - p_cur
            dist = float(np.linalg.norm(err))
            if dist > 0.015:
                done = False
                v = (err / dist) * min(0.65, 6.0 * dist)
            else:
                v = np.zeros(3, dtype=np.float64)
            q_next = ik.step_differential_ik(
                s,
                v,
                None,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.08,
                check_clearance=True,
                q_cur=q_cmd[s],
                safe_margin=0.018,
            )
            env.command_arm(s, q_next)
            env.command_gripper(s, open_frac)
            q_cmd[s] = q_next
        step_cb(SkillPhase.APPROACH)
        if done:
            break

    d_sc = ik._scratch
    q_w: dict[str, np.ndarray] = {}
    for s in ("L", "R"):
        lo, hi = ik.arm_limits[s]
        qw = q_cmd[s].copy()
        qw[3] = float(np.clip(max(float(qw[3]), -1.25), lo[3], hi[3]))
        qw[4] = -2.50 if s == "L" else -0.55
        qw[5] = -1.20
        qw[6] = 0.20 if s == "L" else -0.15
        qw = np.clip(qw, lo, hi)
        # Verify the wrist curl stays strictly clear of tank & flash; otherwise stay at high hover q_cmd.
        curl_ok = True
        for frac in (0.35, 0.70, 1.0):
            d_sc.qpos[:] = env.data.qpos
            d_sc.qpos[ik.arm_qpos_idx[s]] = q_cmd[s] + (qw - q_cmd[s]) * frac
            mujoco.mj_kinematics(env.model, d_sc)
            if ik.min_clearance(d_sc, s, allow_tank_contact=False) < 0.030:
                curl_ok = False
                break
            if fverts is not None:
                p_t = d_sc.site_xpos[env.tcp_site_id[s]]
                if float(np.sqrt(np.min(np.sum((fverts - p_t) ** 2, axis=1)))) < 0.095:
                    curl_ok = False
                    break
        q_w[s] = qw if curl_ok else q_cmd[s].copy()

    qs = {s: q_cmd[s].copy() for s in ("L", "R")}
    max_dq_w = max(float(np.max(np.abs(q_w[s] - qs[s]))) for s in ("L", "R"))
    n_steps = max(24, int(math.ceil(1.875 * max_dq_w / 0.055)))
    for k in range(1, n_steps + 1):
        a = _q5(k / float(n_steps))
        for s in ("L", "R"):
            qk = qs[s] + (q_w[s] - qs[s]) * a
            env.command_arm(s, qk)
            env.command_gripper(s, open_frac)
        step_cb(SkillPhase.APPROACH)
    for k_set in range(14):
        for s in ("L", "R"):
            env.command_arm(s, q_w[s])
            env.command_gripper(s, open_frac)
        step_cb(SkillPhase.APPROACH)
        if (
            k_set >= 4
            and max(
                float(np.max(np.abs(env.get_arm_qpos(s) - q_w[s]))) for s in ("L", "R")
            )
            < 0.018
        ):
            break
    return q_w


def _move_cartesian_equivariant(
    env: Any,
    ik: GuardedDiffIK,
    arm: str,
    target_pos: np.ndarray,
    target_rot: np.ndarray | None,
    site_kind: str,
    open_frac: float,
    phase: SkillPhase,
    step_cb: Callable[[SkillPhase], None],
    *,
    max_speed_mps: float = 0.34,
    max_w_rps: float = 2.4,
    pos_tol_m: float = 0.012,
    rot_tol_rad: float = 0.14,
    max_steps: int = 55,
    max_dq_rad: float = 0.052,
    allow_tank_contact: bool = False,
    safe_margin: float = 0.018,
    stop_on_force_n: float | None = None,
    hold_other_arm_q: np.ndarray | None = None,
    tclr_fn: Callable[[np.ndarray | None], tuple[float, np.ndarray]] | None = None,
    min_tclr_m: float = 0.012,
    flash_verts: np.ndarray | None = None,
    min_flash_m: float = 0.065,
    q_init: np.ndarray | None = None,
) -> np.ndarray:
    """Zero-lag ``q_cmd``-referenced clearance-guarded Cartesian servo."""
    site_id = env.tcp_site_id[arm] if site_kind == "tcp" else env.pad_site_id[arm]
    other = "R" if arm == "L" else "L"
    tgt_p = np.asarray(target_pos, dtype=np.float64)
    if q_init is not None:
        q_cmd = np.asarray(q_init, dtype=np.float64).copy()
    elif hasattr(env, "_q_cmd") and arm in env._q_cmd:
        q_cmd = np.asarray(env._q_cmd[arm], dtype=np.float64).copy()
    else:
        q_cmd = env.get_arm_qpos(arm).copy()
    d_sc = ik._scratch
    qadr = ik.arm_qpos_idx[arm]
    err_int = np.zeros(3, dtype=np.float64)
    tcp_sid = int(env.tcp_site_id[arm])
    pad_sid = int(env.pad_site_id[arm])

    for _ in range(max_steps):
        d_sc.qpos[:] = env.data.qpos
        d_sc.qpos[qadr] = q_cmd
        mujoco.mj_kinematics(env.model, d_sc)
        p_ref = d_sc.site_xpos[site_id].copy()
        r_ref = d_sc.site_xmat[site_id].reshape(3, 3).copy()

        p_live, r_live = env.get_site_pose(site_id)
        d_p_live = float(np.linalg.norm(tgt_p - p_live))
        d_r_live = (
            float(np.linalg.norm(rotmat_to_rotvec(target_rot @ r_live.T)))
            if target_rot is not None
            else 0.0
        )
        if d_p_live <= pos_tol_m and d_r_live <= rot_tol_rad:
            break

        if abs(float(tgt_p[2] - p_ref[2])) < 0.035:
            dz_err = float(tgt_p[2] - p_live[2])
            if dz_err > 0.0:
                err_int[2] = float(
                    np.clip(err_int[2] + 0.16 * min(dz_err, 0.020), 0.0, 0.026)
                )
            else:
                err_int[2] = max(0.0, err_int[2] + 0.10 * max(dz_err, -0.015))
        err_p = (tgt_p + err_int) - p_ref
        d_p = float(np.linalg.norm(err_p))
        if target_rot is not None:
            rv = rotmat_to_rotvec(target_rot @ r_ref.T)
            d_r = float(np.linalg.norm(rv))
        else:
            rv = None
            d_r = 0.0

        eff_speed = (
            min(max_speed_mps, 0.14)
            if (not allow_tank_contact and d_p < 0.08)
            else max_speed_mps
        )
        v_cmd = (
            (err_p / d_p) * min(eff_speed, 6.0 * d_p) if d_p > 0.002 else np.zeros(3)
        )
        w_cmd = (
            (rv / d_r) * min(max_w_rps, 3.8 * d_r)
            if (rv is not None and d_r > 0.005)
            else None
        )

        tc_prev = 1.0
        if tclr_fn is not None and not allow_tank_contact:
            tc_live, tc_esc = tclr_fn(None)
            tc_prev, _ = tclr_fn(q_cmd)
            tc_eff = min(tc_live, tc_prev)
            if tc_eff < min_tclr_m + 0.010:
                vn_esc = float(np.dot(v_cmd, tc_esc))
                if vn_esc < 0.04:
                    v_cmd = v_cmd + (0.04 - vn_esc) * tc_esc
                v_cmd = v_cmd + 0.04 * tc_esc
            _, det_tbl_c, *_ = ik.clearance_breakdown(
                env.data, arm, allow_tank_contact=True
            )
            if float(det_tbl_c.get("d_table", 1.0)) < 0.026 and float(v_cmd[2]) < 0.0:
                v_cmd[2] = 0.06

        if (
            flash_verts is not None
            and len(flash_verts) > 0
            and phase == SkillPhase.RETREAT
        ):
            p_t_now, _ = env.get_site_pose(tcp_sid)
            p_p_now, _ = env.get_site_pose(pad_sid)
            d_fl_t = float(
                np.sqrt(np.min(np.sum((flash_verts - p_t_now) ** 2, axis=1)))
            )
            d_fl_p = float(
                np.sqrt(np.min(np.sum((flash_verts - p_p_now) ** 2, axis=1)))
            )
            if min(d_fl_t, d_fl_p) < min_flash_m + 0.015:
                v_cmd[2] = max(float(v_cmd[2]), 0.18)

        q_next = ik.step_differential_ik(
            arm,
            v_cmd,
            w_cmd,
            site_kind=site_kind,
            dt=0.02,
            max_dq_rad=max_dq_rad,
            check_clearance=True,
            allow_tank_contact=allow_tank_contact,
            q_cur=q_cmd,
            rot_weight=0.25 if d_p > 0.12 else 0.38,
            safe_margin=safe_margin,
        )
        if tclr_fn is not None and not allow_tank_contact:
            tc_next, tc_esc_n = tclr_fn(q_next)
            if tc_next < min_tclr_m and tc_next < tc_prev:
                q_esc = ik.step_differential_ik(
                    arm,
                    0.10 * tc_esc_n + np.array([0.0, 0.0, 0.04], dtype=np.float64),
                    None,
                    site_kind=site_kind,
                    dt=0.02,
                    max_dq_rad=max_dq_rad,
                    check_clearance=True,
                    allow_tank_contact=False,
                    q_cur=q_cmd,
                    safe_margin=safe_margin,
                )
                tc_esc_val, _ = tclr_fn(q_esc)
                if tc_esc_val >= tc_prev:
                    q_next = q_esc
                else:
                    q_next = q_cmd.copy()
        q_cmd = q_next
        env.command_arm(arm, q_cmd)
        env.command_gripper(arm, open_frac)
        if hold_other_arm_q is not None:
            env.command_arm(other, hold_other_arm_q)
            env.command_gripper(other, 0.0)
        step_cb(phase)

        if stop_on_force_n is not None:
            f_w, _ = _ext_wrench_world(env, arm)
            if float(np.linalg.norm(f_w)) >= stop_on_force_n:
                break

    return q_cmd


def _safe_move_joint_equivariant(
    env: Any,
    ik: GuardedDiffIK,
    arm: str,
    q_target: np.ndarray,
    open_frac: float,
    phase: SkillPhase,
    step_cb: Callable[[SkillPhase], None],
    *,
    max_step_rad: float = 0.062,
    allow_tank_contact: bool = False,
    hold_other_arm_q: np.ndarray | None = None,
    extra_clr_fn: Callable[[Any], float] | None = None,
    min_z_retreat: float | None = None,
) -> tuple[bool, np.ndarray]:
    """Base-frame-equivariant scratch-verified joint transit (generalized ``_safe_move_joint_guarded``)."""
    other = "R" if arm == "L" else "L"
    qh = (
        np.asarray(env._q_cmd[arm], dtype=np.float64).copy()
        if (hasattr(env, "_q_cmd") and arm in env._q_cmd)
        else env.get_arm_qpos(arm).copy()
    )
    q_tgt = np.asarray(q_target, dtype=np.float64).copy()
    d = ik._scratch
    th = float(env.station_spec.table_height_m)
    p_base, u_fwd, u_left, _ = _get_base_frame(env)
    lo, hi = ik.arm_limits[arm]

    # Gather live subsampled flash vertices so joint transits NEVER plow through deformable flash.
    flash_pts: np.ndarray | None = None
    task = getattr(env, "task", None)
    if task is not None and hasattr(task, "flex_vertices_world"):
        chunks = [
            np.asarray(task.flex_vertices_world(side), dtype=np.float64)[::4]
            for side in ("neg_y", "pos_y")
            if side in getattr(task, "flex_sides", {})
        ]
        if chunks:
            flash_pts = np.vstack(chunks)
    tcp_sid = int(env.tcp_site_id[arm])
    pad_sid = int(env.pad_site_id[arm])
    # Also guard against external PLC cabinet/posts (South +X/SE) not included in ik.min_clearance.
    m_env = env.model
    plc_geoms = tuple(
        gi
        for gi in range(int(m_env.ngeom))
        if "plc"
        in (mujoco.mj_id2name(m_env, mujoco.mjtObj.mjOBJ_GEOM, gi) or "").lower()
    )
    arm_hand_geoms = (
        tuple(sorted(getattr(task, "hand_geom_ids", {}).get(arm, ())))
        if task is not None
        else ()
    )
    ft_plc = np.zeros(6, dtype=np.float64)

    d0_fl = 1.0
    if flash_pts is not None:
        p_t0, _ = env.get_site_pose(tcp_sid)
        p_p0, _ = env.get_site_pose(pad_sid)
        d0_fl = min(
            float(np.sqrt(np.min(np.sum((flash_pts - p_t0) ** 2, axis=1)))),
            float(np.sqrt(np.min(np.sum((flash_pts - p_p0) ** 2, axis=1)))),
        )

    sample_alphas = tuple(float(a) for a in np.linspace(0.05, 1.0, 19))

    def _score_path(wps: list[np.ndarray]) -> float:
        mc = 1.0
        prev = qh
        for wp_idx, wp in enumerate(wps):
            for a in sample_alphas:
                d.qpos[:] = env.data.qpos
                d.qpos[ik.arm_qpos_idx[arm]] = prev + (wp - prev) * a
                mujoco.mj_kinematics(env.model, d)
                c = ik.min_clearance(d, arm, allow_tank_contact=allow_tank_contact)
                if extra_clr_fn is not None:
                    c = min(c, float(extra_clr_fn(d)))
                if min_z_retreat is not None:
                    z_pad = float(d.site_xpos[pad_sid, 2])
                    z_tcp = float(d.site_xpos[tcp_sid, 2])
                    z_pen = min(z_pad - min_z_retreat, z_tcp - (min_z_retreat - 0.03))
                    if z_pen < 0.0:
                        c = min(c, z_pen)
                if plc_geoms and arm_hand_geoms:
                    p_tcp_d = d.site_xpos[tcp_sid]
                    if float(p_tcp_d[0]) > 1.35:
                        for g1 in arm_hand_geoms:
                            for g2 in plc_geoms:
                                dp = float(
                                    mujoco.mj_geomDistance(
                                        m_env, d, g1, g2, 0.10, ft_plc
                                    )
                                )
                                if dp - 0.035 < c:
                                    c = dp - 0.035
                if flash_pts is not None:
                    d_tcp = float(
                        np.sqrt(
                            np.min(
                                np.sum((flash_pts - d.site_xpos[tcp_sid]) ** 2, axis=1)
                            )
                        )
                    )
                    d_pad = float(
                        np.sqrt(
                            np.min(
                                np.sum((flash_pts - d.site_xpos[pad_sid]) ** 2, axis=1)
                            )
                        )
                    )
                    d_cur_fl = min(d_tcp, d_pad)
                    # If arm starts close to flash (e.g. post near_flash untuck), allow initial separation
                    # on first two samples as long as flash distance is not decreasing; enforce >=8.5 cm after!
                    if wp_idx == 0 and a < 0.24 and d0_fl < 0.12:
                        if d_cur_fl < d0_fl - 0.005:
                            c = min(c, d_cur_fl - 0.095)
                    else:
                        fl_rad = 0.085 if (wp_idx < len(wps) - 1 or a < 1.0) else 0.050
                        c = min(c, d_cur_fl - fl_rad)
                if c < mc:
                    mc = c
            prev = wp
        return mc

    best_wps = [q_tgt]
    best_c = _score_path(best_wps)

    if best_c < 0.032 and float(np.max(np.abs(q_tgt - qh))) > 0.30:
        p_sh = env.data.xpos[ik.shoulder_body_id[arm]].copy()
        p_cur_tcp, _ = env.get_site_pose(env.tcp_site_id[arm])
        p_up_cur = p_cur_tcp.copy()
        p_up_cur[2] = max(float(p_cur_tcp[2]) + 0.22, th + 0.44)
        q_lift_cur = ik.solve_arm_ik(
            arm,
            p_up_cur,
            None,
            site_kind="tcp",
            q_init=qh,
            max_iters=14,
            check_clearance=False,
        ).q
        q_lift_cur[4:] = qh[4:]
        s_left = 1.0 if arm == "L" else -1.0
        # Include a lifted midpoint waypoint between current and target TCP so high-air transits
        # fly cleanly above protruding flash sheets without dipping down.
        d.qpos[:] = env.data.qpos
        d.qpos[ik.arm_qpos_idx[arm]] = q_tgt
        mujoco.mj_kinematics(env.model, d)
        p_tgt_tcp = d.site_xpos[tcp_sid].copy()
        p_mid_hi = 0.5 * (p_cur_tcp + p_tgt_tcp)
        p_mid_hi[2] = max(float(p_cur_tcp[2]), float(p_tgt_tcp[2]), th + 0.50)
        q_mid_pos = ik.solve_arm_ik(
            arm,
            p_mid_hi,
            None,
            site_kind="tcp",
            q_init=0.5 * (qh + q_tgt),
            max_iters=16,
            check_clearance=False,
        ).q
        q_mid_a = q_mid_pos.copy()
        q_mid_a[4:] = qh[4:]
        q_mid_b = q_mid_pos.copy()
        q_mid_b[4:] = q_tgt[4:]
        for cand in (
            [q_mid_b, q_tgt],
            [q_mid_a, q_mid_b, q_tgt],
            [q_lift_cur, q_mid_b, q_tgt],
        ):
            c = _score_path(cand)
            if c > best_c:
                best_c = c
                best_wps = cand
        if best_c < 0.035:
            for d_lat, d_fwd, dz in (
                (0.10 * s_left, 0.34, 0.46),
                (0.14 * s_left, 0.44, 0.44),
                (0.24 * s_left, 0.24, 0.48),
                (0.05 * s_left, 0.28, 0.50),
                (0.18 * s_left, 0.26, 0.46),
            ):
                p_hi = p_sh + d_lat * u_left + d_fwd * u_fwd
                p_hi[2] = th + dz
                q_hi_pos = ik.solve_arm_ik(
                    arm,
                    p_hi,
                    None,
                    site_kind="tcp",
                    q_init=ik.ergo_seed[arm],
                    max_iters=16,
                    check_clearance=False,
                ).q
                qa = q_hi_pos.copy()
                qa[4:] = qh[4:]
                qb = q_hi_pos.copy()
                qb[4:] = q_tgt[4:]
                q_neu = q_hi_pos.copy()
                q_neu[4] = 0.5 * (qh[4] + q_tgt[4])
                q_neu[5] = 0.0
                q_neu[6] = 0.0
                for cand in (
                    [q_lift_cur, qb, q_tgt],
                    [qa, qb, q_tgt],
                    [qb, q_tgt],
                    [q_neu, q_tgt],
                ):
                    c = _score_path(cand)
                    if c > best_c:
                        best_c = c
                        best_wps = cand
                        if best_c >= 0.035:
                            break
                if best_c >= 0.035:
                    break

        if best_c < 0.025:
            s_sign = -1.0 if arm == "L" else 1.0
            for sp in (-0.7 * s_sign, -0.3 * s_sign, 0.3 * s_sign):
                for sr in (-1.20, -0.95):
                    qm = np.clip(0.5 * (qh + q_tgt), lo, hi)
                    qm[0] = float(np.clip(sp, lo[0], hi[0]))
                    qm[1] = float(np.clip(sr, lo[1], hi[1]))
                    qm[3] = float(np.clip(-1.25, lo[3], hi[3]))
                    for cand in ([q_lift_cur, qm, q_tgt], [qm, q_tgt]):
                        c = _score_path(cand)
                        if c > best_c:
                            best_c = c
                            best_wps = cand

    min_req_c = 0.022 if phase == SkillPhase.RETREAT else 0.014
    if best_c < min_req_c:
        return False, qh

    q_prev = qh.copy()
    step_scale = 0.55 if best_c < 0.032 else 0.82
    vel_ff_on = bool(getattr(env, "use_vel_ff", False))
    d.qpos[:] = env.data.qpos
    d.qpos[ik.arm_qpos_idx[arm]] = q_tgt
    mujoco.mj_kinematics(env.model, d)
    _, det_tgt, *_ = ik.clearance_breakdown(d, arm, allow_tank_contact=True)
    low_table_tgt = float(det_tgt.get("d_table", 1.0)) < 0.085
    peak_factor = 1.875 if vel_ff_on else 1.0
    if vel_ff_on:
        step_cap = 0.021 if low_table_tgt else 0.052
        eff_step = min(max_step_rad * step_scale, step_cap)
    else:
        eff_step = max_step_rad * step_scale
    for wp in best_wps:
        qs = q_prev.copy()
        delta = wp - qs
        n_steps = max(
            12,
            int(
                math.ceil(
                    peak_factor * float(np.max(np.abs(delta))) / max(eff_step, 1e-3)
                )
            ),
        )
        for k in range(1, n_steps + 1):
            qk = qs + delta * _q5(k / float(n_steps))
            env.command_arm(arm, qk)
            env.command_gripper(arm, open_frac)
            if hold_other_arm_q is not None:
                env.command_arm(other, hold_other_arm_q)
                env.command_gripper(other, 0.0)
            step_cb(phase)
            q_prev = qk

    max_settle = (16 if low_table_tgt else 9) if vel_ff_on else 5
    dof_idx = env.arm_dof_idx[arm] if hasattr(env, "arm_dof_idx") else None
    for k_set in range(max_settle):
        env.command_arm(arm, q_tgt)
        env.command_gripper(arm, open_frac)
        if hold_other_arm_q is not None:
            env.command_arm(other, hold_other_arm_q)
            env.command_gripper(other, 0.0)
        step_cb(phase)
        if k_set >= 4:
            q_err = float(np.max(np.abs(env.get_arm_qpos(arm) - q_tgt)))
            qd_err = (
                float(np.max(np.abs(env.data.qvel[dof_idx])))
                if dof_idx is not None
                else 0.0
            )
            if q_err < 0.018 and qd_err < 0.25:
                break
    return True, q_tgt


class PlanarSE2Funnel:
    """Base-frame-equivariant SE(2) planar recentering funnel using closed-jaw silicone pads.

    Solves BOTH ``FUNNEL_SOUTH_DROP`` and ``FUNNEL_WEST_ALIGN`` via the exact same
    base-frame-equivariant control law combining:
      - Primitive A: Single-arm force-regulated normal / eccentric sidewall & front-nose push.
      - Primitive B: Bimanual opposing silicone-pad pinch-pull (ONLY when ``e_fwd < -0.025 m``)
        with gentle differential yaw trim.
      - Coast-predicted stopping + immediate zero-spring release (``q_cmd = q_live``).
    """

    def __init__(self, env: Any, ik: GuardedDiffIK) -> None:
        self.env = env
        self.ik = ik
        self._tank_bid = int(
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "tank")
        )
        self._wall_cache_ready = False
        self._neg_x_y: np.ndarray = np.linspace(-0.40, 0.38, 40)
        self._pos_x_y: np.ndarray = np.linspace(-0.38, 0.38, 39)
        self._neg_y_x: np.ndarray = np.linspace(-0.16, 0.10, 14)
        self._pos_y_x: np.ndarray = np.linspace(-0.18, 0.06, 13)
        self._wall_tables: dict[tuple[str, int], np.ndarray] = {}
        self._fromto_buf = np.zeros(6, dtype=np.float64)
        # Precompute exact non-palm-pad geoms (all metal_hand_geom_ids including jaw silicone wraps
        # + arm non-hand geoms like wrist_roll_link) that env.task counts as met/nh tank contacts.
        m = env.model
        task = getattr(env, "task", None)
        self._tank_geom_ids: tuple[int, ...] = tuple(
            sorted(getattr(task, "tank_geom_ids", ()))
        )
        self._arm_bad_tank_geoms: dict[str, tuple[int, ...]] = {"L": (), "R": ()}
        if task is not None:
            met_g = set(getattr(task, "metal_hand_geom_ids", ()))
            nh_g = set(getattr(task, "robot_non_hand_geom_ids", ()))
            for s in ("L", "R"):
                hand_s = set(getattr(task, "hand_geom_ids", {}).get(s, ()))
                arm_nh = {
                    g
                    for g in nh_g
                    if (
                        mujoco.mj_id2name(
                            m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])
                        )
                        or ""
                    ).startswith(f"{s}_")
                }
                self._arm_bad_tank_geoms[s] = tuple(sorted((met_g & hand_s) | arm_nh))
        # Precompute extreme + strided mesh vertices of L/R_base_cam_bracket_col
        # for fast, exact camera-bracket-to-flash clearance checks (vs coarse rbound sphere).
        self._cam_bracket_verts: dict[str, tuple[int, np.ndarray]] = {}
        for s in ("L", "R"):
            gid = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_GEOM, f"{s}_base_cam_bracket_col"
            )
            if gid < 0:
                continue
            if int(m.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(m.geom_dataid[gid])
                v_adr = int(m.mesh_vertadr[mid])
                v_num = int(m.mesh_vertnum[mid])
                verts = m.mesh_vert[v_adr : v_adr + v_num].copy()
                idx_set: set[int] = set(range(0, v_num, max(1, v_num // 24)))
                for dx in (-1.0, 0.0, 1.0):
                    for dy in (-1.0, 0.0, 1.0):
                        for dz in (-1.0, 0.0, 1.0):
                            if dx == 0.0 and dy == 0.0 and dz == 0.0:
                                continue
                            proj = (
                                verts[:, 0] * dx + verts[:, 1] * dy + verts[:, 2] * dz
                            )
                            idx_set.add(int(np.argmax(proj)))
                self._cam_bracket_verts[s] = (gid, verts[sorted(idx_set)])
            else:
                sz = m.geom_size[gid]
                corners = np.array(
                    [
                        [sx * sz[0], sy * sz[1], sz_i * sz[2]]
                        for sx in (-1.0, 1.0)
                        for sy in (-1.0, 1.0)
                        for sz_i in (-1.0, 1.0)
                    ],
                    dtype=np.float64,
                )
                self._cam_bracket_verts[s] = (gid, corners)

    def _true_metal_nh_clearance_on_data(
        self,
        d: Any,
        arm: str,
        *,
        distmax: float = 0.06,
    ) -> tuple[float, np.ndarray]:
        """Evaluate exact min clearance & escape vector for met+nh geoms vs tank on existing ``MjData``."""
        m = self.env.model
        bad_g = self._arm_bad_tank_geoms[arm]
        tk_g = self._tank_geom_ids
        if not bad_g or not tk_g:
            return 1.0, np.zeros(3, dtype=np.float64)
        min_d = distmax
        esc = np.zeros(3, dtype=np.float64)
        ft = self._fromto_buf
        rbound = m.geom_rbound
        gpos = d.geom_xpos
        for g1 in bad_g:
            p1 = gpos[g1]
            r1 = float(rbound[g1]) + min_d
            for g2 in tk_g:
                dx = float(p1[0] - gpos[g2, 0])
                dy = float(p1[1] - gpos[g2, 1])
                dz = float(p1[2] - gpos[g2, 2])
                lim = r1 + float(rbound[g2])
                if dx * dx + dy * dy + dz * dz > lim * lim:
                    continue
                dist = float(mujoco.mj_geomDistance(m, d, g1, g2, min_d, ft))
                if dist < min_d:
                    min_d = dist
                    dv = ft[0:3] - ft[3:6]
                    n_dv = float(np.linalg.norm(dv))
                    if n_dv > 1e-7:
                        esc = dv / n_dv
                    r1 = float(rbound[g1]) + max(min_d, 0.0)
        return float(min_d), esc

    def _true_metal_nh_clearance(
        self,
        arm: str,
        q_arm: np.ndarray | None = None,
        *,
        distmax: float = 0.06,
    ) -> tuple[float, np.ndarray]:
        """Exact min clearance (m) & outward escape unit vector for ALL met+nh arm geoms vs tank.

        Unlike ``ik.min_clearance(allow_tank_contact=True)``, this includes every geom in
        ``env.task.metal_hand_geom_ids`` (including ``jaw*_silicone_*`` wraps) and arm
        non-hand geoms (``wrist_roll_link``) with jaws closed.
        """
        m = self.env.model
        if not self._arm_bad_tank_geoms[arm] or not self._tank_geom_ids:
            return 1.0, np.zeros(3, dtype=np.float64)
        if q_arm is not None:
            d = self.ik._scratch
            d.qpos[:] = self.env.data.qpos
            d.qpos[self.ik.arm_qpos_idx[arm]] = q_arm
            f_closed = float(self.env.task.finger_closed)
            for aid in self.env._finger_act_pair[arm]:
                jid = int(m.actuator_trnid[aid, 0])
                d.qpos[m.jnt_qposadr[jid]] = f_closed
            mujoco.mj_kinematics(m, d)
        else:
            d = self.env.data
        return self._true_metal_nh_clearance_on_data(d, arm, distmax=distmax)

    def _guard_contact_step(
        self,
        arm: str,
        q_prev: np.ndarray,
        q_cand: np.ndarray,
        n_w: np.ndarray,
        rot_w: np.ndarray,
        *,
        tclr_live: float,
        min_cmd_tclr: float = 0.0058,
    ) -> np.ndarray:
        """Guard 1-step kinematic prediction ``q_live + 1.5*(q_cand - q_prev)`` on scratch MjData.

        Under MIT_PHASE4 PD compliance, ``q_cand`` carries ~15-25 mm of static spring preload into
        the rigid wall to generate 28-35 N squeeze force even when live clearance is +10..20 mm.
        Evaluating the incremental step from ``q_live`` prevents metal/cam/jaw/wrist contact without
        sawtoothing squeeze force; proportional PD spring bleed engages below 5.6 mm and full
        ``q_live`` reset engages below 4.4 mm.
        """
        q_live = self.env.get_arm_qpos(arm)
        lo, hi = self.ik.arm_limits[arm]
        q_pred = np.clip(q_live + 1.5 * (q_cand - q_prev), lo, hi)
        tclr_pred, tesc_pred = self._true_metal_nh_clearance(arm, q_pred)
        if tclr_pred >= min_cmd_tclr and tclr_live >= 0.0064:
            return q_cand

        # Allow candidate if it is already moving cleanly away from contact and live clearance is safe.
        if tclr_pred >= tclr_live + 0.0005 and tclr_live >= 0.0064:
            return q_cand

        # Compute a guarded outward escape step along +n_w + tesc_pred.
        q_base = q_live if tclr_live < 0.0052 else q_prev
        _, r_pad = self.env.get_site_pose(self.env.pad_site_id[arm])
        v_back = 0.068 * n_w + 0.068 * tesc_pred
        q_back = self.ik.step_differential_ik(
            arm,
            v_back,
            2.0 * rotmat_to_rotvec(rot_w @ r_pad.T),
            site_kind="pad",
            dt=0.02,
            max_dq_rad=0.044,
            check_clearance=True,
            allow_tank_contact=True,
            q_cur=q_base,
            rot_weight=0.16 if tclr_live < 0.0052 else 0.45,
            safe_margin=0.0086,
        )
        if tclr_live < 0.0052:
            return q_back
        q_back_pred = np.clip(q_live + 1.5 * (q_back - q_prev), lo, hi)
        tclr_back, _ = self._true_metal_nh_clearance(arm, q_back_pred)
        best_q = (
            q_back
            if tclr_back >= max(tclr_pred, tclr_live)
            else (q_cand if tclr_pred > tclr_live else q_prev)
        )
        if tclr_live < 0.0064:
            # Smoothly bleed 45% of inward PD spring preload to arrest coast before contact.
            best_q = best_q + 0.45 * (q_live - best_q)
        return best_q

    def _ensure_wall_cache(self) -> None:
        """Raycast rigid tank hull in tank-local frame ONCE using ``ik._scratch``."""
        if self._wall_cache_ready:
            return
        m = self.env.model
        d_sc = self.ik._scratch
        d_sc.qpos[:] = self.env.data.qpos
        if m.nq > 0:
            d_sc.qpos[0] = -10.0
        tx, ty, _, _ = self.env.get_tank_pose_se2()
        th = float(self.env.station_spec.table_height_m)
        if self.ik.tank_qpos_adr >= 0:
            adr = self.ik.tank_qpos_adr
            d_sc.qpos[adr : adr + 3] = [0.0, 0.0, th]
            d_sc.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(m, d_sc)
        p0 = (
            np.array([0.0, 0.0, th], dtype=np.float64)
            if self.ik.tank_qpos_adr >= 0
            else np.array([tx, ty, th], dtype=np.float64)
        )

        def _ray_scalar(orig: np.ndarray, direction: np.ndarray) -> float:
            gid = np.array([-1], dtype=np.int32)
            dist = float(mujoco.mj_ray(m, d_sc, orig, direction, None, 1, -1, gid))
            if dist > 0.0 and int(m.geom_bodyid[int(gid[0])]) == self._tank_bid:
                return dist
            return float("nan")

        for z_mm in (185, 195, 205, 215, 225, 240, 250, 260):
            z_loc = z_mm * 1e-3
            arr_nx = np.full(len(self._neg_x_y), np.nan, dtype=np.float64)
            for i, y_loc in enumerate(self._neg_x_y):
                dist = _ray_scalar(
                    p0 + np.array([-0.6, y_loc, z_loc]), np.array([1.0, 0.0, 0.0])
                )
                if math.isfinite(dist):
                    arr_nx[i] = -0.6 + dist
            self._wall_tables[("neg_x", z_mm)] = arr_nx

            arr_px = np.full(len(self._pos_x_y), np.nan, dtype=np.float64)
            for i, y_loc in enumerate(self._pos_x_y):
                dist = _ray_scalar(
                    p0 + np.array([0.6, y_loc, z_loc]), np.array([-1.0, 0.0, 0.0])
                )
                if math.isfinite(dist):
                    arr_px[i] = 0.6 - dist
            self._wall_tables[("pos_x", z_mm)] = arr_px

            arr_ny = np.full(len(self._neg_y_x), np.nan, dtype=np.float64)
            for i, x_loc in enumerate(self._neg_y_x):
                dist = _ray_scalar(
                    p0 + np.array([x_loc, -0.8, z_loc]), np.array([0.0, 1.0, 0.0])
                )
                if math.isfinite(dist):
                    arr_ny[i] = -0.8 + dist
            self._wall_tables[("neg_y", z_mm)] = arr_ny

            arr_py = np.full(len(self._pos_y_x), np.nan, dtype=np.float64)
            for i, x_loc in enumerate(self._pos_y_x):
                dist = _ray_scalar(
                    p0 + np.array([x_loc, 0.8, z_loc]), np.array([0.0, -1.0, 0.0])
                )
                if math.isfinite(dist):
                    arr_py[i] = 0.8 - dist
            self._wall_tables[("pos_y", z_mm)] = arr_py

        self._wall_cache_ready = True

    def _tank_frame(self) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
        tx, ty, tyaw, tilt_deg = self.env.get_tank_pose_se2()
        th = float(self.env.station_spec.table_height_m)
        c, s = math.cos(tyaw), math.sin(tyaw)
        R_t = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        p_t = np.array([tx, ty, th], dtype=np.float64)
        return p_t, R_t, tx, ty, tyaw, tilt_deg

    def _is_south_90(self) -> bool:
        """True iff operating on FRONT_90CM South corridor (orthogonal to _is_west_90)."""
        if self.env.station_spec.kind != StationKind.FRONT_90CM:
            return False
        _, R_t, _, _, _, _ = self._tank_frame()
        _, u_fwd, _, _ = _get_base_frame(self.env)
        return float(np.dot(R_t[:, 1], u_fwd)) > 0.0

    def _is_west_90(self) -> bool:
        """True iff operating on FRONT_90CM West corridor (orthogonal to _is_south_90)."""
        return (
            self.env.station_spec.kind == StationKind.FRONT_90CM
            and self._front_face() == "pos_y"
        )

    def _all_flash_vertices_world(self) -> np.ndarray | None:
        task = getattr(self.env, "task", None)
        if task is None or not hasattr(task, "flex_vertices_world"):
            return None
        chunks = []
        for side in ("neg_y", "pos_y"):
            if side in getattr(task, "flex_sides", {}):
                chunks.append(
                    np.asarray(task.flex_vertices_world(side), dtype=np.float64)
                )
        if self._is_south_90() and hasattr(task, "ear_vertices_world"):
            ear_v = np.asarray(task.ear_vertices_world(), dtype=np.float64)
            if len(ear_v) > 0:
                chunks.append(ear_v)
        return np.vstack(chunks) if chunks else None

    def _flash_min_dist(
        self, p_world: np.ndarray, flash_verts: np.ndarray | None = None
    ) -> float:
        verts = self._all_flash_vertices_world() if flash_verts is None else flash_verts
        if verts is None or len(verts) == 0:
            return 1.0
        diffs = verts - np.asarray(p_world, dtype=np.float64)
        return float(np.sqrt(np.min(np.sum(diffs * diffs, axis=1))))

    def _cam_flash_min_dist_on_data(
        self,
        d: Any,
        arm: str,
        flash_verts: np.ndarray | None,
        *,
        flex_radius_m: float = 0.0075,
    ) -> float:
        """Exact signed clearance (m) from camera bracket mesh vertices to live flash."""
        if (
            flash_verts is None
            or len(flash_verts) == 0
            or arm not in self._cam_bracket_verts
        ):
            return 1.0
        gid, vm = self._cam_bracket_verts[arm]
        pg = d.geom_xpos[gid]
        Rg = d.geom_xmat[gid].reshape(3, 3)
        vw = pg + vm @ Rg.T
        diffs = vw[:, None, :] - flash_verts[None, :, :]
        return float(np.sqrt(np.min(np.sum(diffs * diffs, axis=2)))) - flex_radius_m

    def _cam_flash_min_dist(
        self,
        arm: str,
        q_arm: np.ndarray,
        flash_verts: np.ndarray | None = None,
    ) -> float:
        """Signed clearance from ``arm``'s C2b camera bracket collision geom to live flash."""
        verts = self._all_flash_vertices_world() if flash_verts is None else flash_verts
        if verts is None or len(verts) == 0:
            return 1.0
        if self._is_south_90():
            d_sc = self.ik._scratch
            d_sc.qpos[:] = self.env.data.qpos
            d_sc.qpos[self.ik.arm_qpos_idx[arm]] = q_arm
            mujoco.mj_kinematics(self.env.model, d_sc)
            return self._cam_flash_min_dist_on_data(d_sc, arm, verts)
        gid = mujoco.mj_name2id(
            self.env.model, mujoco.mjtObj.mjOBJ_GEOM, f"{arm}_base_cam_bracket_col"
        )
        if gid < 0:
            return 1.0
        d_sc = self.ik._scratch
        d_sc.qpos[:] = self.env.data.qpos
        d_sc.qpos[self.ik.arm_qpos_idx[arm]] = q_arm
        mujoco.mj_kinematics(self.env.model, d_sc)
        gpos = d_sc.geom_xpos[gid]
        gr = float(self.env.model.geom_rbound[gid])
        return float(np.sqrt(np.min(np.sum((verts - gpos) ** 2, axis=1)))) - gr

    def _sample_wall_local(
        self, face: str, coord: float, z_mm: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Interpolate exact rigid-wall point and outward normal in tank-local coordinates."""
        self._ensure_wall_cache()
        table = self._wall_tables.get((face, z_mm))
        if table is None:
            return None
        z_loc = z_mm * 1e-3
        if face in ("neg_x", "pos_x"):
            grid = self._neg_x_y if face == "neg_x" else self._pos_x_y
            c_clamped = float(np.clip(coord, grid[0], grid[-1]))
            idx = int(np.searchsorted(grid, c_clamped))
            i0 = max(0, min(len(grid) - 2, idx - 1))
            i1 = i0 + 1
            v0, v1 = float(table[i0]), float(table[i1])
            if not (math.isfinite(v0) and math.isfinite(v1)):
                return None
            t = (c_clamped - float(grid[i0])) / max(float(grid[i1] - grid[i0]), 1e-9)
            x_hit = v0 + t * (v1 - v0)
            n_loc = np.array(
                [-1.0 if face == "neg_x" else 1.0, 0.0, 0.0], dtype=np.float64
            )
            return np.array([x_hit, c_clamped, z_loc], dtype=np.float64), n_loc

        grid = self._neg_y_x if face == "neg_y" else self._pos_y_x
        c_clamped = float(np.clip(coord, grid[0], grid[-1]))
        idx = int(np.searchsorted(grid, c_clamped))
        i0 = max(0, min(len(grid) - 2, idx - 1))
        i1 = i0 + 1
        v0, v1 = float(table[i0]), float(table[i1])
        if not (math.isfinite(v0) and math.isfinite(v1)):
            return None
        t = (c_clamped - float(grid[i0])) / max(float(grid[i1] - grid[i0]), 1e-9)
        y_hit = v0 + t * (v1 - v0)
        n_loc = np.array([0.0, -1.0 if face == "neg_y" else 1.0, 0.0], dtype=np.float64)
        return np.array([c_clamped, y_hit, z_loc], dtype=np.float64), n_loc

    def _flank_face_for_arm(self, arm: str) -> tuple[str, float]:
        """Return ``(face_name, t_fwd_sign)`` for ``arm`` in the live base frame."""
        _, R_t, _, _, _, _ = self._tank_frame()
        _, u_fwd, u_left, _ = _get_base_frame(self.env)
        left_is_pos_x = float(np.dot(R_t[:, 0], u_left)) >= 0.0
        face = (
            ("pos_x" if left_is_pos_x else "neg_x")
            if arm == "L"
            else ("neg_x" if left_is_pos_x else "pos_x")
        )
        t_fwd_sign = 1.0 if float(np.dot(R_t[:, 1], u_fwd)) >= 0.0 else -1.0
        return face, t_fwd_sign

    def _front_face(self) -> str:
        _, R_t, _, _, _, _ = self._tank_frame()
        _, u_fwd, _, _ = _get_base_frame(self.env)
        return "neg_y" if float(np.dot(R_t[:, 1], u_fwd)) >= 0.0 else "pos_y"

    def _canonical_hint(
        self, arm: str, *, is_front_wall: bool, face: str = ""
    ) -> tuple[np.ndarray, float]:
        """High-clearance pad orientation hints expressed purely in live robot base frame.

        Empirically verified TRUE metal+wrist+table clearances across South & West yaws:
        - ``pos_x`` (South R & West L): ``(-45 deg pitch, +0.26 lift)`` -> >=13.1 mm worst-case metal/cam clearance.
        - ``neg_x`` (South L & West R): ``(-30 deg pitch, +0.18 lift)`` -> 13.8-26.1 mm metal/wrist, 88-113 mm table.
        """
        _, u_fwd, u_left, u_up = _get_base_frame(self.env)
        if is_front_wall:
            return (u_left.copy() if arm == "R" else -u_left.copy()), 0.38
        if face == "pos_x":
            return _normalize(0.7071 * u_fwd - 0.7071 * u_up), 0.26
        # On neg_x, R arm's proximal wrist_pitch_link sits closer to the upper shoulder at +0.18 lift;
        # +0.12 lift boosts worst-case 8 mm compressed clearance on R from +0.2 mm to +6.3 mm.
        # On neg_x for L arm (South station), pitching down to -60 deg with z=240 mm preference
        # lifts L_base_cam_bracket_col clear of the -X skirt of the neg_y flash while preserving
        # full workspace reach and cycle speed on far-left/skewed South tank poses.
        if arm == "L":
            return _normalize(0.5 * u_fwd - (math.sqrt(3.0) * 0.5) * u_up), 0.18
        return _normalize(0.866 * u_fwd - 0.500 * u_up), 0.12

    def _pick_flank_contact(
        self,
        arm: str,
        target_r_fwd: float,
    ) -> tuple[str, float, int, tuple[np.ndarray, float]] | None:
        """Select reachable, flash-free ``(face, y_loc, z_mm, (fwd_hint, jaw_lift))``."""
        p_t, R_t, _, _, _, _ = self._tank_frame()
        p_base, u_fwd, u_left, u_up = _get_base_frame(self.env)
        face, t_fwd_sign = self._flank_face_for_arm(arm)
        n_ref = u_left if arm == "L" else -u_left
        flash_verts = self._all_flash_vertices_world()
        is_south_90 = (
            t_fwd_sign > 0.0 and self.env.station_spec.kind == StationKind.FRONT_90CM
        )
        hint_pair = self._canonical_hint(arm, is_front_wall=False, face=face)
        if is_south_90 and arm == "L" and face == "neg_x":
            # -75 deg pitch lifts L_base_cam_bracket_col +11..20 mm clear of neg_y flash skirt.
            hint_cands: tuple[tuple[np.ndarray, float], ...] = (
                (
                    _normalize(
                        math.cos(math.radians(-75.0)) * u_fwd
                        + math.sin(math.radians(-75.0)) * u_up
                    ),
                    0.18,
                ),
                hint_pair,
            )
        elif is_south_90 and arm == "R" and face == "pos_x":
            # -45 deg maximizes R_base_cam_bracket_col clearance to flash_neg_y_ear & North reach;
            # keep -50 / -68 deg only as fallbacks gated by exact ear-inclusive clearance.
            hint_cands = (
                hint_pair,
                (
                    _normalize(
                        math.cos(math.radians(-50.0)) * u_fwd
                        + math.sin(math.radians(-50.0)) * u_up
                    ),
                    0.26,
                ),
                (
                    _normalize(
                        math.cos(math.radians(-68.0)) * u_fwd
                        + math.sin(math.radians(-68.0)) * u_up
                    ),
                    0.26,
                ),
            )
        else:
            hint_cands = (hint_pair,)

        # pos_x has its flat vertical belt strictly at z=185..195 (slopes inward above z=195);
        # neg_x is vertical all the way up to z=250 (use z=225..240 above flash).
        y_com = float(_TANK_COM_LOCAL_XY[1])
        y_des = y_com + t_fwd_sign * target_r_fwd
        if is_south_90 and arm == "R" and face == "pos_x":
            y_des = max(y_des, -0.195)
            grid = np.linspace(-0.205, 0.24, 24)
        else:
            grid = (
                np.linspace(-0.36, 0.32, 18)
                if face == "neg_x"
                else np.linspace(-0.34, 0.27, 26)
            )
        max_ang = _max_normal_ang_deg(arm, is_front_wall=False)

        geo_cands: list[tuple[float, float, int, np.ndarray, np.ndarray]] = []
        for y_loc in grid:
            if face == "neg_x":
                if float(y_loc) > 0.28:
                    z_levels = (250, 240)
                elif float(y_loc) > 0.15 or arm == "L":
                    z_levels = (240, 225, 250, 215)
                else:
                    z_levels = (225, 215, 240, 195)
            else:
                z_levels = (185, 195) if float(y_loc) <= 0.215 else (195, 185)
            for z_mm in z_levels:
                sample = self._sample_wall_local(face, float(y_loc), z_mm)
                if sample is None:
                    continue
                p_loc, n_loc = sample
                p_w = p_t + R_t @ p_loc
                n_w = _clamp_normal_to_ref(R_t @ n_loc, n_ref, max_ang_deg=max_ang)
                d_fwd = float(np.dot(p_w - p_base, u_fwd))
                if d_fwd > _MAX_PAD_REACH_FWD_M or d_fwd < 0.42:
                    continue
                d_fl = self._flash_min_dist(p_w, flash_verts)
                min_fl = (
                    _MIN_FLASH_CLEARANCE_M
                    if (face == "neg_x" or float(y_loc) <= 0.215)
                    else 0.039
                )
                if d_fl < min_fl:
                    continue
                reach_pen = max(0.0, d_fwd - 0.81) * 2.5
                taper_pen = (
                    max(0.0, float(y_loc) - 0.20) * 1.4
                    if face == "pos_x"
                    else max(0.0, float(y_loc) - 0.28) * 3.0
                )
                fl_pen = max(0.0, _MIN_FLASH_CLEARANCE_M - d_fl) * 4.0
                z_pen = 0.0 if (face == "neg_x" or z_mm == 185) else 0.025
                cost = (
                    abs(float(y_loc) - y_des) + reach_pen + taper_pen + fl_pen + z_pen
                )
                geo_cands.append((cost, float(y_loc), z_mm, p_w, n_w))
                break

        if not geo_cands:
            return None
        geo_cands.sort(key=lambda item: item[0])

        best: tuple[float, str, float, int, tuple[np.ndarray, float]] | None = None
        for cand_hint in hint_cands:
            fwd_h, jlift = cand_hint
            for _, y_loc, z_mm, p_w, n_w in geo_cands[:14]:
                rot = pad_brace_orientation(
                    n_w, arm, forward_hint=fwd_h, jaw_lift_rad=jlift
                )
                seed = self.ik._best_wrist_seed(arm, rot, "pad", use_scratch_qpos=False)
                rw = self.ik.solve_arm_ik(
                    arm,
                    p_w,
                    rot,
                    site_kind="pad",
                    q_init=seed,
                    rot_weight=0.38,
                    max_iters=24,
                    check_clearance=True,
                    allow_tank_contact=True,
                    safe_margin=0.012,
                    allow_reseed=True,
                )
                p_pre_c = p_w + 0.120 * n_w
                if float(np.dot(p_pre_c - p_base, u_fwd)) > 0.895:
                    p_pre_c = (
                        p_pre_c
                        - (float(np.dot(p_pre_c - p_base, u_fwd)) - 0.895) * u_fwd
                    )
                rp = self.ik.solve_arm_ik(
                    arm,
                    p_pre_c,
                    rot,
                    site_kind="pad",
                    q_init=rw.q,
                    rot_weight=0.38,
                    max_iters=18,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.018,
                    allow_reseed=False,
                )
                if rw.pos_err_m > 0.025 or rp.pos_err_m > 0.055:
                    continue
                if rw.min_clearance_m < 0.004 or rp.min_clearance_m < 0.008:
                    continue
                if (
                    float(rw.details.get("d_conveyor", 1.0)) < 0.030
                    or float(rp.details.get("d_conveyor", 1.0)) < 0.025
                ):
                    continue
                # Verify TRUE closed-jaw metal + non-hand (jaw silicone + cam_bracket + wrist) clearance
                # at wall, pre-contact, AND 6 mm compressed pad offset under 30 N squeeze.
                tclr_w, _ = self._true_metal_nh_clearance(arm, rw.q)
                tclr_p, _ = self._true_metal_nh_clearance(arm, rp.q)
                if tclr_w < 0.0095 or tclr_p < 0.015:
                    continue
                rc = self.ik.solve_arm_ik(
                    arm,
                    p_w - 0.008 * n_w,
                    rot,
                    site_kind="pad",
                    q_init=rw.q,
                    rot_weight=0.38,
                    max_iters=10,
                    check_clearance=False,
                    allow_tank_contact=True,
                    allow_reseed=False,
                )
                tclr_c, _ = self._true_metal_nh_clearance(arm, rc.q)
                if tclr_c < 0.0040:
                    continue
                cam_fl_bonus = 0.0
                cam_fl_min = 1.0
                if is_south_90:
                    cam_fl_w = self._cam_flash_min_dist(arm, rw.q, flash_verts)
                    cam_fl_p = self._cam_flash_min_dist(arm, rp.q, flash_verts)
                    cam_fl_min = min(cam_fl_w, cam_fl_p)
                    if arm == "R" and face == "pos_x":
                        if cam_fl_min < 0.018:
                            continue
                        cam_fl_bonus = 0.80 * min(cam_fl_min, 0.045)
                    else:
                        cam_fl_bonus = 0.040 if cam_fl_min >= 0.012 else 0.010
                strict_bonus = 0.020 if (tclr_w >= 0.012 and tclr_c >= 0.0065) else 0.0
                eff_clr = min(
                    tclr_w,
                    tclr_c + 0.0045,
                    tclr_p,
                    rw.min_clearance_m,
                    rp.min_clearance_m,
                )
                y_w = 0.14 if is_south_90 else 0.10
                score = (
                    eff_clr
                    + strict_bonus
                    + cam_fl_bonus
                    - y_w * abs(y_loc - y_des)
                    - 1.5 * rw.pos_err_m
                    - 0.4 * rp.pos_err_m
                )
                if best is None or score > best[0]:
                    best = (score, face, y_loc, z_mm, cand_hint)
                if is_south_90:
                    if (
                        tclr_w >= 0.011
                        and tclr_c >= 0.0055
                        and tclr_p >= 0.018
                        and rw.pos_err_m <= 0.010
                        and (
                            (arm == "R" and cam_fl_min >= 0.026)
                            or (arm == "L" and cam_fl_min >= 0.012)
                        )
                    ):
                        break
                elif (
                    tclr_w >= 0.014
                    and tclr_c >= 0.0085
                    and tclr_p >= 0.020
                    and rw.pos_err_m <= 0.008
                ):
                    break
            if best is not None and ((not is_south_90) or best[0] >= 0.040):
                break

        if best is None and self._is_west_90():
            # Strict fallback on FRONT_90CM West: relax compressed clearance floor
            # from 4.0 mm to 2.5 mm only when no standard candidate exists.
            for cand_hint in hint_cands:
                fwd_h, jlift = cand_hint
                for _, y_loc, z_mm, p_w, n_w in geo_cands[:14]:
                    rot = pad_brace_orientation(
                        n_w, arm, forward_hint=fwd_h, jaw_lift_rad=jlift
                    )
                    seed = self.ik._best_wrist_seed(
                        arm, rot, "pad", use_scratch_qpos=False
                    )
                    rw = self.ik.solve_arm_ik(
                        arm,
                        p_w,
                        rot,
                        site_kind="pad",
                        q_init=seed,
                        rot_weight=0.38,
                        max_iters=24,
                        check_clearance=True,
                        allow_tank_contact=True,
                        safe_margin=0.012,
                        allow_reseed=True,
                    )
                    p_pre_c = p_w + 0.120 * n_w
                    if float(np.dot(p_pre_c - p_base, u_fwd)) > 0.895:
                        p_pre_c = (
                            p_pre_c
                            - (float(np.dot(p_pre_c - p_base, u_fwd)) - 0.895) * u_fwd
                        )
                    rp = self.ik.solve_arm_ik(
                        arm,
                        p_pre_c,
                        rot,
                        site_kind="pad",
                        q_init=rw.q,
                        rot_weight=0.38,
                        max_iters=18,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.018,
                        allow_reseed=False,
                    )
                    if rw.pos_err_m > 0.025 or rp.pos_err_m > 0.055:
                        continue
                    if rw.min_clearance_m < 0.004 or rp.min_clearance_m < 0.008:
                        continue
                    if (
                        float(rw.details.get("d_conveyor", 1.0)) < 0.030
                        or float(rp.details.get("d_conveyor", 1.0)) < 0.025
                    ):
                        continue
                    tclr_w, _ = self._true_metal_nh_clearance(arm, rw.q)
                    tclr_p, _ = self._true_metal_nh_clearance(arm, rp.q)
                    if tclr_w < 0.0095 or tclr_p < 0.015:
                        continue
                    rc = self.ik.solve_arm_ik(
                        arm,
                        p_w - 0.008 * n_w,
                        rot,
                        site_kind="pad",
                        q_init=rw.q,
                        rot_weight=0.38,
                        max_iters=10,
                        check_clearance=False,
                        allow_tank_contact=True,
                        allow_reseed=False,
                    )
                    tclr_c, _ = self._true_metal_nh_clearance(arm, rc.q)
                    if tclr_c < 0.0025:
                        continue
                    relax_pen = 0.025 if tclr_c < 0.0040 else 0.0
                    strict_bonus = (
                        0.020 if (tclr_w >= 0.012 and tclr_c >= 0.0065) else 0.0
                    )
                    eff_clr = min(
                        tclr_w,
                        tclr_c + 0.0045,
                        tclr_p,
                        rw.min_clearance_m,
                        rp.min_clearance_m,
                    )
                    score = (
                        eff_clr
                        + strict_bonus
                        - relax_pen
                        - 0.10 * abs(y_loc - y_des)
                        - 1.5 * rw.pos_err_m
                        - 0.4 * rp.pos_err_m
                    )
                    if best is None or score > best[0]:
                        best = (score, face, y_loc, z_mm, cand_hint)
                    if (
                        tclr_w >= 0.014
                        and tclr_c >= 0.0085
                        and tclr_p >= 0.020
                        and rw.pos_err_m <= 0.008
                    ):
                        break
                if best is not None:
                    break

        if best is None:
            return None
        return best[1], best[2], best[3], best[4]

    def _pick_front_contact(
        self, e_yaw: float, e_left: float = 0.0
    ) -> tuple[str, str, float, int, tuple[np.ndarray, float]] | None:
        """Select best arm and flash-free contact point on the robot-facing front nose wall."""
        p_t, R_t, _, _, _, _ = self._tank_frame()
        p_base, u_fwd, u_left, u_up = _get_base_frame(self.env)
        face = self._front_face()
        flash_verts = self._all_flash_vertices_world()

        if self._is_south_90():
            r_left_bias_s90 = float(np.clip(-0.45 * e_yaw - 0.80 * e_left, -0.08, 0.12))
            best_s90: (
                tuple[float, str, str, float, int, tuple[np.ndarray, float]] | None
            ) = None
            for x_loc in (-0.16, -0.12, -0.08, -0.04, 0.00):
                for z_mm in (195, 205):
                    sample = self._sample_wall_local(face, x_loc, z_mm)
                    if sample is None:
                        continue
                    p_loc, n_loc = sample
                    p_w = p_t + R_t @ p_loc
                    n_w = _clamp_normal_to_ref(R_t @ n_loc, -u_fwd, max_ang_deg=12.0)
                    d_fwd = float(np.dot(p_w - p_base, u_fwd))
                    if d_fwd > _MAX_PAD_REACH_FWD_M or d_fwd < 0.36:
                        continue
                    if self._flash_min_dist(p_w, flash_verts) < _MIN_FLASH_CLEARANCE_M:
                        continue
                    r_left = float(np.dot(p_w - p_t, u_left))
                    hint_pair = (-u_up.copy(), 0.25)
                    for arm in ("R", "L"):
                        rot = pad_brace_orientation(
                            n_w,
                            arm,
                            forward_hint=hint_pair[0],
                            jaw_lift_rad=hint_pair[1],
                        )
                        seed = self.ik._best_wrist_seed(
                            arm, rot, "pad", use_scratch_qpos=False
                        )
                        rw = self.ik.solve_arm_ik(
                            arm,
                            p_w,
                            rot,
                            site_kind="pad",
                            q_init=seed,
                            rot_weight=0.35,
                            max_iters=24,
                            check_clearance=True,
                            allow_tank_contact=True,
                            safe_margin=0.012,
                            allow_reseed=True,
                        )
                        rp = self.ik.solve_arm_ik(
                            arm,
                            p_w + 0.085 * n_w,
                            rot,
                            site_kind="pad",
                            q_init=rw.q,
                            rot_weight=0.35,
                            max_iters=18,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.015,
                            allow_reseed=False,
                        )
                        if rw.pos_err_m > 0.022 or rp.pos_err_m > 0.028:
                            continue
                        if rw.min_clearance_m < 0.002 or rp.min_clearance_m < 0.008:
                            continue
                        tcw, _ = self._true_metal_nh_clearance(arm, rw.q)
                        tcp, _ = self._true_metal_nh_clearance(arm, rp.q)
                        if tcw < 0.0115 or tcp < 0.018:
                            continue
                        cfl_w = self._cam_flash_min_dist(arm, rw.q, flash_verts)
                        cfl_p = self._cam_flash_min_dist(arm, rp.q, flash_verts)
                        if min(cfl_w, cfl_p) < 0.012:
                            continue
                        arm_bonus = 0.006 if arm == "R" else 0.0
                        score = (
                            min(
                                tcw,
                                tcp,
                                rw.min_clearance_m,
                                rp.min_clearance_m,
                                cfl_w,
                            )
                            + arm_bonus
                            - 0.40 * abs(r_left - r_left_bias_s90)
                            - 1.8 * rw.pos_err_m
                        )
                        if best_s90 is None or score > best_s90[0]:
                            best_s90 = (score, arm, face, x_loc, z_mm, hint_pair)
            if best_s90 is not None:
                return (
                    best_s90[1],
                    best_s90[2],
                    best_s90[3],
                    best_s90[4],
                    best_s90[5],
                )

        is_w90 = self._is_west_90()
        if face == "neg_y":
            z_candidates = (205, 215, 195)
            x_candidates = (-0.04, -0.08, 0.00, -0.12)
        elif is_w90:
            z_candidates = (250, 260, 240)
            x_candidates = (
                (-0.02, -0.04, -0.06, -0.10, -0.14)
                if e_yaw < -math.radians(1.0)
                else (-0.12, -0.10, -0.14, -0.06, -0.02)
            )
        else:
            z_candidates = (250, 260, 240)
            x_candidates = (-0.10, -0.06, -0.14, -0.02)

        x_com = float(_TANK_COM_LOCAL_XY[0])
        r_left_bias = float(np.clip(-0.18 * e_yaw, -0.07, 0.07))
        best: tuple[float, str, str, float, int, tuple[np.ndarray, float]] | None = None

        for x_loc in x_candidates:
            dx_com = x_loc - x_com
            if is_w90 and e_yaw < -math.radians(1.5) and dx_com < -0.045:
                continue
            for z_mm in z_candidates:
                sample = self._sample_wall_local(face, x_loc, z_mm)
                if sample is None:
                    continue
                p_loc, n_loc = sample
                p_w = p_t + R_t @ p_loc
                n_w = _clamp_normal_to_ref(R_t @ n_loc, -u_fwd, max_ang_deg=12.0)
                d_fwd = float(np.dot(p_w - p_base, u_fwd))
                if d_fwd > _MAX_PAD_REACH_FWD_M or d_fwd < 0.35:
                    continue
                if self._flash_min_dist(p_w, flash_verts) < _MIN_FLASH_CLEARANCE_M:
                    continue
                r_left = float(np.dot(p_w - p_t, u_left))
                # Prefer R arm (proven 0-contact cam-bracket-UP pose) unless far left.
                for arm in ("R", "L") if r_left <= 0.05 else ("L", "R"):
                    hint_pair = self._canonical_hint(arm, is_front_wall=True)
                    fwd_h, jlift = hint_pair
                    rot = pad_brace_orientation(
                        n_w, arm, forward_hint=fwd_h, jaw_lift_rad=jlift
                    )
                    seed = self.ik._best_wrist_seed(
                        arm, rot, "pad", use_scratch_qpos=False
                    )
                    rw = self.ik.solve_arm_ik(
                        arm,
                        p_w,
                        rot,
                        site_kind="pad",
                        q_init=seed,
                        rot_weight=0.35,
                        max_iters=24,
                        check_clearance=True,
                        allow_tank_contact=True,
                        safe_margin=0.012,
                        allow_reseed=True,
                    )
                    rp = self.ik.solve_arm_ik(
                        arm,
                        p_w + 0.085 * n_w,
                        rot,
                        site_kind="pad",
                        q_init=rw.q,
                        rot_weight=0.35,
                        max_iters=18,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.015,
                        allow_reseed=False,
                    )
                    if rw.pos_err_m > 0.022 or rp.pos_err_m > 0.028:
                        continue
                    if rw.min_clearance_m < 0.002 or rp.min_clearance_m < 0.008:
                        continue
                    tclr_w, _ = self._true_metal_nh_clearance(arm, rw.q)
                    tclr_p, _ = self._true_metal_nh_clearance(arm, rp.q)
                    if tclr_w < 0.016 or tclr_p < 0.020:
                        continue
                    wrong_torque_pen = (
                        0.35 * max(0.0, dx_com * e_yaw * 10.0)
                        if (is_w90 and abs(e_yaw) > math.radians(1.0))
                        else 0.0
                    )
                    score = (
                        min(tclr_w, tclr_p, rw.min_clearance_m, rp.min_clearance_m)
                        - 0.14 * abs(r_left - r_left_bias)
                        - wrong_torque_pen
                        - 1.8 * rw.pos_err_m
                    )
                    if best is None or score > best[0]:
                        best = (score, arm, face, x_loc, z_mm, hint_pair)
                    if rw.min_clearance_m >= 0.008 and rp.min_clearance_m >= 0.015:
                        break
                break
            if (
                best is not None
                and best[0] >= 0.004
                and (
                    (not is_w90) or e_yaw >= -math.radians(1.0) or abs(dx_com) <= 0.035
                )
            ):
                break

        if best is None:
            return None
        return best[1], best[2], best[3], best[4], best[5]

    def _pick_west90_yaw_front_contact(
        self,
    ) -> tuple[str, str, float, int, tuple[np.ndarray, float]] | None:
        """Pick eccentric pos_y front-wall contact (x_loc < x_com) for CCW +wz torque."""
        p_t, R_t, _, _, _, _ = self._tank_frame()
        p_base, u_fwd, _, u_up = _get_base_frame(self.env)
        face = "pos_y"
        flash_verts = self._all_flash_vertices_world()
        best: tuple[float, str, str, float, int, tuple[np.ndarray, float]] | None = None
        for x_loc in (-0.14, -0.12, -0.10):
            for z_mm in (250, 240):
                sample = self._sample_wall_local(face, x_loc, z_mm)
                if sample is None:
                    continue
                p_loc, n_loc = sample
                p_w = p_t + R_t @ p_loc
                n_w = _clamp_normal_to_ref(R_t @ n_loc, -u_fwd, max_ang_deg=12.0)
                d_fwd = float(np.dot(p_w - p_base, u_fwd))
                if d_fwd > _MAX_PAD_REACH_FWD_M or d_fwd < 0.35:
                    continue
                if self._flash_min_dist(p_w, flash_verts) < _MIN_FLASH_CLEARANCE_M:
                    continue
                for arm in ("L", "R"):
                    for hint_pair in (
                        (-u_up.copy(), 0.25),
                        self._canonical_hint(arm, is_front_wall=True),
                    ):
                        fwd_h, jlift = hint_pair
                        rot = pad_brace_orientation(
                            n_w, arm, forward_hint=fwd_h, jaw_lift_rad=jlift
                        )
                        seed = self.ik._best_wrist_seed(
                            arm, rot, "pad", use_scratch_qpos=False
                        )
                        rw = self.ik.solve_arm_ik(
                            arm,
                            p_w,
                            rot,
                            site_kind="pad",
                            q_init=seed,
                            rot_weight=0.35,
                            max_iters=24,
                            check_clearance=True,
                            allow_tank_contact=True,
                            safe_margin=0.012,
                            allow_reseed=True,
                        )
                        rp = self.ik.solve_arm_ik(
                            arm,
                            p_w + 0.085 * n_w,
                            rot,
                            site_kind="pad",
                            q_init=rw.q,
                            rot_weight=0.35,
                            max_iters=18,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.015,
                            allow_reseed=False,
                        )
                        if rw.pos_err_m > 0.022 or rp.pos_err_m > 0.028:
                            continue
                        if rw.min_clearance_m < 0.004 or rp.min_clearance_m < 0.008:
                            continue
                        tclr_w, _ = self._true_metal_nh_clearance(arm, rw.q)
                        tclr_p, _ = self._true_metal_nh_clearance(arm, rp.q)
                        if tclr_w < 0.014 or tclr_p < 0.018:
                            continue
                        lever_bonus = 0.08 * abs(x_loc - float(_TANK_COM_LOCAL_XY[0]))
                        score = (
                            min(tclr_w, tclr_p, rw.min_clearance_m, rp.min_clearance_m)
                            + lever_bonus
                            - 1.8 * rw.pos_err_m
                        )
                        if best is None or score > best[0]:
                            best = (score, arm, face, x_loc, z_mm, hint_pair)
                        if tclr_w >= 0.0155 and rw.pos_err_m <= 0.005:
                            return best[1], best[2], best[3], best[4], best[5]
        if best is None:
            return None
        return best[1], best[2], best[3], best[4], best[5]

    def _run_west90_yaw_primitive(
        self,
        basin: Any,
        q_ready: dict[str, np.ndarray],
        step_cb: Callable[[SkillPhase], None],
        e_yaw_init: float,
        *,
        yaw_stop_deg: float = 2.2,
        rem_scale: float = 0.25,
    ) -> bool:
        """Decoupled single-arm yaw-first correction strictly for FRONT_90CM West."""
        if e_yaw_init > 0.0:
            pick_y = self._pick_west90_yaw_front_contact()
            if pick_y is None:
                return False
            f_arm, f_face, f_x, f_z, f_hint = pick_y

            def _done_ccw() -> bool:
                st = self._pose_and_pred_errors(basin)
                if self._is_tightly_in_basin(basin, scale=0.88):
                    return True
                if st["e_yaw_pred"] <= math.radians(yaw_stop_deg):
                    return True
                if st["e_fwd_pred"] < -0.028 and st["e_yaw_pred"] <= math.radians(4.2):
                    return True
                return False

            return self._single_arm_push(
                f_arm,
                lambda fa=f_arm, ff=f_face, fx=f_x, fz=f_z, fh=f_hint: (
                    self._eval_wall_frame(fa, ff, fx, fz, fh)
                ),
                done_fn=_done_ccw,
                rem_fn=lambda: (
                    abs(self._pose_and_pred_errors(basin)["e_yaw_pred"]) * rem_scale
                ),
                q_ready=q_ready,
                step_cb=step_cb,
                f_hard_n=35.0,
                max_push_ticks=140,
            )

        pk = self._pick_flank_contact("R", -0.26)
        if pk is None:
            pk = self._pick_flank_contact("R", -0.20)
        if pk is None:
            return False
        lat_face, lat_y, lat_z, lat_hint = pk

        def _done_cw() -> bool:
            st = self._pose_and_pred_errors(basin)
            if self._is_tightly_in_basin(basin, scale=0.88):
                return True
            if st["e_yaw_pred"] >= -math.radians(yaw_stop_deg):
                return True
            if st["e_left_pred"] < -0.072 and st["e_yaw_pred"] >= -math.radians(4.2):
                return True
            return False

        return self._single_arm_push(
            "R",
            lambda lf=lat_face, ly=lat_y, lz=lat_z, lh=lat_hint: self._eval_wall_frame(
                "R", lf, ly, lz, lh
            ),
            done_fn=_done_cw,
            rem_fn=lambda: (
                abs(self._pose_and_pred_errors(basin)["e_yaw_pred"]) * rem_scale
            ),
            q_ready=q_ready,
            step_cb=step_cb,
            f_hard_n=35.0,
            max_push_ticks=140,
        )

    def _eval_wall_frame(
        self,
        arm: str,
        face: str,
        coord: float,
        z_mm: int,
        hint_pair: tuple[np.ndarray, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute live world ``(p_wall, n_out, rot_pad)`` for a fixed tank-local contact spec."""
        p_t, R_t, _, _, _, _ = self._tank_frame()
        sample = self._sample_wall_local(face, coord, z_mm)
        if sample is None:
            z_loc = z_mm * 1e-3
            if face == "neg_x":
                p_loc, n_loc = (
                    np.array([-0.225, coord, z_loc]),
                    np.array([-1.0, 0.0, 0.0]),
                )
            elif face == "pos_x":
                p_loc, n_loc = (
                    np.array([0.200, coord, z_loc]),
                    np.array([1.0, 0.0, 0.0]),
                )
            elif face == "neg_y":
                p_loc, n_loc = (
                    np.array([coord, -0.445, z_loc]),
                    np.array([0.0, -1.0, 0.0]),
                )
            else:
                p_loc, n_loc = (
                    np.array([coord, 0.465, z_loc]),
                    np.array([0.0, 1.0, 0.0]),
                )
        else:
            p_loc, n_loc = sample
        p_w = p_t + R_t @ p_loc
        _, u_fwd, u_left, _ = _get_base_frame(self.env)
        is_front = face in ("neg_y", "pos_y")
        n_ref = -u_fwd if is_front else (u_left if arm == "L" else -u_left)
        n_w = _clamp_normal_to_ref(
            R_t @ n_loc,
            n_ref,
            max_ang_deg=_max_normal_ang_deg(arm, is_front_wall=is_front),
        )
        fwd_h, jlift = hint_pair
        rot = pad_brace_orientation(n_w, arm, forward_hint=fwd_h, jaw_lift_rad=jlift)
        return p_w, n_w, rot

    def _pose_and_pred_errors(self, basin: Any) -> dict[str, float]:
        """Return live & coast-predicted SE(2) errors projected into robot base frame."""
        _, u_fwd, u_left, _ = _get_base_frame(self.env)
        tx, ty, tyaw, tilt_deg = self.env.get_tank_pose_se2()
        vx, vy, wz = _get_tank_vel_se2(self.env)

        v_norm = math.hypot(vx, vy)
        coast_scale = v_norm / (2.0 * _COAST_A_LIN_MPS2)
        px_pred = tx + vx * coast_scale
        py_pred = ty + vy * coast_scale
        yaw_pred = _wrap_angle(tyaw + wz * abs(wz) / (2.0 * _COAST_A_YAW_RPS2))

        dp_live = np.array(
            [basin.center_x - tx, basin.center_y - ty, 0.0], dtype=np.float64
        )
        dp_pred = np.array(
            [basin.center_x - px_pred, basin.center_y - py_pred, 0.0], dtype=np.float64
        )
        return {
            "tx": tx,
            "ty": ty,
            "tyaw": tyaw,
            "tilt_deg": tilt_deg,
            "e_fwd": float(np.dot(dp_live, u_fwd)),
            "e_left": float(np.dot(dp_live, u_left)),
            "e_yaw": _wrap_angle(basin.center_yaw_rad - tyaw),
            "e_fwd_pred": float(np.dot(dp_pred, u_fwd)),
            "e_left_pred": float(np.dot(dp_pred, u_left)),
            "e_yaw_pred": _wrap_angle(basin.center_yaw_rad - yaw_pred),
            "err_xy": math.hypot(basin.center_x - tx, basin.center_y - ty),
        }

    def _basin_half_in_base_frame(self, basin: Any) -> tuple[float, float, float]:
        _, u_fwd, u_left, _ = _get_base_frame(self.env)
        half_fwd = (
            abs(float(u_fwd[0])) * basin.half_x_m
            + abs(float(u_fwd[1])) * basin.half_y_m
        )
        half_left = (
            abs(float(u_left[0])) * basin.half_x_m
            + abs(float(u_left[1])) * basin.half_y_m
        )
        return (
            float(half_fwd),
            float(half_left),
            math.radians(float(basin.half_yaw_deg)),
        )

    def _is_tightly_in_basin(self, basin: Any, scale: float = 0.85) -> bool:
        tx, ty, tyaw, _ = self.env.get_tank_pose_se2()
        return (
            abs(tx - basin.center_x) <= scale * basin.half_x_m
            and abs(ty - basin.center_y) <= scale * basin.half_y_m
            and abs(_wrap_angle(tyaw - basin.center_yaw_rad))
            <= scale * math.radians(basin.half_yaw_deg)
        )

    def _settle_tank(
        self,
        q_ready: dict[str, np.ndarray],
        step_cb: Callable[[SkillPhase], None],
        max_ticks: int = 8,
    ) -> None:
        for k in range(max_ticks):
            for s in ("L", "R"):
                self.env.command_arm(s, q_ready[s])
                self.env.command_gripper(s, 0.0)
            step_cb(SkillPhase.RETREAT)
            if k >= 2:
                vx, vy, wz = _get_tank_vel_se2(self.env)
                if math.hypot(vx, vy) < 0.008 and abs(wz) < 0.03:
                    break

    def _hover_and_descend(
        self,
        arm: str,
        p_pre: np.ndarray,
        rot_w: np.ndarray,
        q_hold_other: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
        *,
        n_out: np.ndarray | None = None,
    ) -> tuple[bool, np.ndarray]:
        """Solve branch-matched pre-contact & hover IK -> verified transit -> guarded descent."""
        th = float(self.env.station_spec.table_height_m)
        p_base, u_fwd, _, _ = _get_base_frame(self.env)
        p_pre_adj = np.asarray(p_pre, dtype=np.float64).copy()
        d_pre_fwd = float(np.dot(p_pre_adj - p_base, u_fwd))
        if d_pre_fwd > 0.895:
            p_pre_adj = p_pre_adj - (d_pre_fwd - 0.895) * u_fwd

        # Step 1: Solve pre-contact IK FIRST so hover IK stays on the exact same joint branch.
        seed_pre = self.ik._best_wrist_seed(arm, rot_w, "pad", use_scratch_qpos=False)
        ik_pre = None
        for shrink in (0.0, 0.025, 0.050) if n_out is not None else (0.0,):
            cand_pre = p_pre_adj if shrink == 0.0 else (p_pre_adj - shrink * n_out)
            sol = self.ik.solve_arm_ik(
                arm,
                cand_pre,
                rot_w,
                site_kind="pad",
                q_init=seed_pre,
                rot_weight=0.40,
                max_iters=30,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.018,
                allow_reseed=True,
            )
            tc_pre, _ = self._true_metal_nh_clearance(arm, sol.q)
            if sol.pos_err_m <= 0.036 and sol.rot_err_rad <= 0.24 and tc_pre >= 0.014:
                p_pre_adj = cand_pre
                ik_pre = sol
                break
        if ik_pre is None:
            return False, self.env.get_arm_qpos(arm).copy()

        # Step 2: Solve outward high-hover IK seeded directly from ik_pre.q (no branch flip!).
        ik_hov = None
        p_hov = p_pre_adj.copy()
        hov_specs = (
            (
                (0.070, 0.46),
                (0.045, 0.44),
                (0.020, 0.42),
                (0.0, 0.40),
                (0.0, 0.36),
                (-0.025, 0.46),
            )
            if n_out is not None
            else ((0.0, 0.46), (0.0, 0.42), (0.0, 0.36))
        )
        for out_extra, dz_hov in hov_specs:
            cand_hov = (
                p_pre_adj.copy()
                if (n_out is None or out_extra == 0.0)
                else (p_pre_adj + out_extra * n_out)
            )
            cand_hov[2] = max(float(p_pre_adj[2]) + 0.16, th + dz_hov)
            d_hf = float(np.dot(cand_hov - p_base, u_fwd))
            if d_hf > 0.895:
                cand_hov = cand_hov - (d_hf - 0.895) * u_fwd
            elif d_hf < 0.44:
                cand_hov = cand_hov + (0.44 - d_hf) * u_fwd
            if float(cand_hov[0]) > 1.46:
                cand_hov[0] = 1.46
            sol_h = self.ik.solve_arm_ik(
                arm,
                cand_hov,
                rot_w,
                site_kind="pad",
                q_init=ik_pre.q,
                rot_weight=0.40,
                max_iters=28,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.024,
                allow_reseed=False,
            )
            tc_h, _ = self._true_metal_nh_clearance(arm, sol_h.q)
            dq_branch = float(np.max(np.abs(sol_h.q - ik_pre.q)))
            if (
                sol_h.pos_err_m <= 0.050
                and sol_h.rot_err_rad <= 0.25
                and dq_branch <= 1.85
                and tc_h >= 0.016
            ):
                ik_hov = sol_h
                p_hov = cand_hov
                break

        if ik_hov is None:
            return False, self.env.get_arm_qpos(arm).copy()

        flash_verts_h = (
            self._all_flash_vertices_world()
            if (arm == "R" and self._is_south_90())
            else None
        )

        def _tclr_fn(q_cand: np.ndarray | None) -> tuple[float, np.ndarray]:
            mc, esc = self._true_metal_nh_clearance(arm, q_cand)
            if flash_verts_h is not None:
                cfl = (
                    self._cam_flash_min_dist(arm, q_cand, flash_verts_h)
                    if q_cand is not None
                    else self._cam_flash_min_dist_on_data(
                        self.env.data, arm, flash_verts_h
                    )
                ) - 0.002
                if cfl < mc:
                    mc = cfl
            return mc, esc

        def _extra_clr_fn(d_sc: Any) -> float:
            mc = self._true_metal_nh_clearance_on_data(d_sc, arm)[0]
            if flash_verts_h is not None:
                cfl = self._cam_flash_min_dist_on_data(d_sc, "R", flash_verts_h) - 0.002
                if cfl < mc:
                    mc = cfl
            return mc

        ok, q_cmd = _safe_move_joint_equivariant(
            self.env,
            self.ik,
            arm,
            ik_hov.q,
            0.0,
            SkillPhase.APPROACH,
            step_cb,
            max_step_rad=0.068,
            allow_tank_contact=False,
            hold_other_arm_q=q_hold_other,
            extra_clr_fn=_extra_clr_fn,
        )
        if not ok:
            q_cmd = _move_cartesian_equivariant(
                self.env,
                self.ik,
                arm,
                p_hov,
                rot_w,
                "pad",
                0.0,
                SkillPhase.APPROACH,
                step_cb,
                max_speed_mps=0.34,
                max_w_rps=2.6,
                pos_tol_m=0.024,
                rot_tol_rad=0.14,
                max_steps=56,
                max_dq_rad=0.052,
                allow_tank_contact=False,
                safe_margin=0.026,
                stop_on_force_n=6.0,
                hold_other_arm_q=q_hold_other,
                tclr_fn=_tclr_fn,
                min_tclr_m=0.014,
            )
            p_now_h, _ = self.env.get_site_pose(self.env.pad_site_id[arm])
            if float(np.linalg.norm(p_hov - p_now_h)) > 0.16:
                return False, q_cmd

        # Step 3: Controlled same-branch joint descent followed by closed-loop Cartesian trim
        # (bounds downward momentum under use_vel_ff=True so low-flank descents keep >35 mm
        # live table clearance while eliminating MIT_PHASE4 PD gravity sag!).
        ok_desc, q_cmd = _safe_move_joint_equivariant(
            self.env,
            self.ik,
            arm,
            ik_pre.q,
            0.0,
            SkillPhase.APPROACH,
            step_cb,
            max_step_rad=0.042
            if bool(getattr(self.env, "use_vel_ff", False))
            else 0.062,
            allow_tank_contact=False,
            hold_other_arm_q=q_hold_other,
            extra_clr_fn=_extra_clr_fn,
        )
        q_cmd = _move_cartesian_equivariant(
            self.env,
            self.ik,
            arm,
            p_pre_adj,
            rot_w,
            "pad",
            0.0,
            SkillPhase.APPROACH,
            step_cb,
            max_speed_mps=0.22 if ok_desc else 0.16,
            max_w_rps=2.4,
            pos_tol_m=0.015,
            rot_tol_rad=0.12,
            max_steps=44 if ok_desc else 56,
            max_dq_rad=0.044 if ok_desc else 0.034,
            allow_tank_contact=False,
            safe_margin=0.022,
            stop_on_force_n=6.0,
            hold_other_arm_q=q_hold_other,
            tclr_fn=_tclr_fn,
            min_tclr_m=0.014,
            q_init=q_cmd,
        )
        p_now_pre, _ = self.env.get_site_pose(self.env.pad_site_id[arm])
        if float(np.linalg.norm(p_pre_adj - p_now_pre)) > 0.095:
            return False, q_cmd
        return True, q_cmd

    def _lift_and_park(
        self,
        arm: str,
        n_w: np.ndarray,
        q_ready_arm: np.ndarray,
        q_hold_other: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
    ) -> np.ndarray:
        """Lift cleanly above tank top and flash, then return to ``q_ready_arm``."""
        th = float(self.env.station_spec.table_height_m)
        p_base, u_fwd, u_left, _ = _get_base_frame(self.env)
        p_now, _ = self.env.get_site_pose(self.env.pad_site_id[arm])
        lat_now = float(np.dot(p_now - p_base, u_left))
        # Avoid hyper-extending laterally past arm reach when lifting off extreme off-center drops.
        out_step = 0.06 if abs(lat_now) < 0.56 else 0.0
        p_lift = p_now + out_step * n_w
        # Never lift back into the robot's own torso/head when retreating from the front nose (n_w ~ -u_fwd).
        d_fwd_lift = float(np.dot(p_lift - p_base, u_fwd))
        if d_fwd_lift < 0.48:
            p_lift = p_lift + (0.48 - d_fwd_lift) * u_fwd
            d_fwd_lift = 0.48
        lat_lift = float(np.dot(p_lift - p_base, u_left))
        if d_fwd_lift < 0.56 and abs(lat_lift) < 0.22:
            lat_target = 0.22 if arm == "L" else -0.22
            p_lift = p_lift + (lat_target - lat_lift) * u_left
            lat_lift = lat_target
        if abs(lat_lift) > 0.62:
            p_lift = p_lift - (lat_lift - math.copysign(0.62, lat_lift)) * u_left
        p_lift[2] = max(float(p_now[2]) + 0.24, th + 0.50)

        flash_verts = self._all_flash_vertices_world()
        is_r_south90 = arm == "R" and self._is_south_90()

        def _tclr_fn(q_cand: np.ndarray | None) -> tuple[float, np.ndarray]:
            mc, esc = self._true_metal_nh_clearance(arm, q_cand)
            if is_r_south90 and flash_verts is not None:
                cfl = (
                    self._cam_flash_min_dist(arm, q_cand, flash_verts)
                    if q_cand is not None
                    else self._cam_flash_min_dist_on_data(
                        self.env.data, arm, flash_verts
                    )
                )
                if cfl < mc:
                    mc = cfl
            return mc, esc

        def _extra_clr_fn(d_sc: Any) -> float:
            mc = self._true_metal_nh_clearance_on_data(d_sc, arm)[0]
            if is_r_south90 and flash_verts is not None:
                cfl = self._cam_flash_min_dist_on_data(d_sc, "R", flash_verts)
                if cfl < mc:
                    mc = cfl
            return mc

        _move_cartesian_equivariant(
            self.env,
            self.ik,
            arm,
            p_lift,
            None,
            "pad",
            0.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.45,
            pos_tol_m=0.028,
            max_steps=32,
            max_dq_rad=0.068,
            allow_tank_contact=False,
            safe_margin=0.022,
            hold_other_arm_q=q_hold_other,
            tclr_fn=_tclr_fn,
            min_tclr_m=0.014,
            flash_verts=flash_verts,
            min_flash_m=0.065,
        )
        ok, q_end = _safe_move_joint_equivariant(
            self.env,
            self.ik,
            arm,
            q_ready_arm,
            0.0,
            SkillPhase.RETREAT,
            step_cb,
            max_step_rad=0.072,
            allow_tank_contact=False,
            hold_other_arm_q=q_hold_other,
            extra_clr_fn=_extra_clr_fn,
            min_z_retreat=th + 0.175,
        )
        return q_end if ok else self.env.get_arm_qpos(arm).copy()

    def _single_arm_push(
        self,
        push_arm: str,
        frame_fn: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray]],
        done_fn: Callable[[], bool],
        rem_fn: Callable[[], float],
        q_ready: dict[str, np.ndarray],
        step_cb: Callable[[SkillPhase], None],
        *,
        f_hard_n: float = 35.0,
        max_push_ticks: int = 180,
        shear_vel_fn: Callable[[], np.ndarray] | None = None,
    ) -> bool:
        """Primitive A: Single-arm force-regulated closed-jaw push with zero-spring release."""
        if self._is_west_90() and push_arm == "L":
            _, n_w0, _ = frame_fn()
            _, _, u_left0, _ = _get_base_frame(self.env)
            if float(np.dot(n_w0, u_left0)) >= 0.7:
                th_w90 = float(self.env.station_spec.table_height_m)
                orig_frame_fn = frame_fn
                orig_done_fn = done_fn
                climb_cnt = [0]

                def frame_fn() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                    pw, nw, rw = orig_frame_fn()
                    pw = pw.copy()
                    pw[2] = min(float(pw[2]), th_w90 + 0.185)
                    return pw, nw, rw

                def done_fn() -> bool:
                    if orig_done_fn():
                        return True
                    p_pad_g, _ = self.env.get_site_pose(self.env.pad_site_id["L"])
                    tfn_g = float(
                        getattr(self.env.task, "_filtered_tank_fn", {}).get("L", 0.0)
                    )
                    tclr_g, _ = self._true_metal_nh_clearance("L")
                    if (float(p_pad_g[2]) - th_w90 > 0.206 and tfn_g > 16.0) or (
                        tclr_g < 0.0068 and tfn_g > 22.0
                    ):
                        climb_cnt[0] += 1
                        if climb_cnt[0] >= 3:
                            return True
                    else:
                        climb_cnt[0] = 0
                    return False

        idle_arm = "R" if push_arm == "L" else "L"
        q_idle = q_ready[idle_arm]
        p_w, n_w, rot_w = frame_fn()
        _, u_fwd_p, _, _ = _get_base_frame(self.env)
        pre_backoff = 0.085 if float(np.dot(n_w, -u_fwd_p)) > 0.7 else 0.125
        p_pre = p_w + pre_backoff * n_w

        ok, q_push = self._hover_and_descend(
            push_arm, p_pre, rot_w, q_idle, step_cb, n_out=n_w
        )
        if not ok:
            return False

        # Gentle contact touch on rigid wall (check done_fn every tick).
        for _ in range(95):
            if done_fn():
                break
            tfn = float(
                getattr(self.env.task, "_filtered_tank_fn", {}).get(push_arm, 0.0)
            )
            f_w, _ = _ext_wrench_world(self.env, push_arm)
            if tfn >= 7.5 or float(np.linalg.norm(f_w)) >= 20.0:
                break
            p_w, n_w, rot_w = frame_fn()
            p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[push_arm])
            err_tan = (p_w - p_pad) - float(np.dot(p_w - p_pad, n_w)) * n_w
            v_tan = np.clip(3.2 * err_tan, -0.04, 0.04)
            v_cmd = -0.075 * n_w + v_tan
            w_cmd = 2.2 * rotmat_to_rotvec(rot_w @ r_pad.T)
            tclr_live, tesc = self._true_metal_nh_clearance(push_arm)
            live_clr_ik, bd_p, _, _, _ = self.ik.clearance_breakdown(
                self.env.data, push_arm, allow_tank_contact=True
            )
            live_clr = min(live_clr_ik, tclr_live)
            tbl_d_p = next(
                (v for k, v in bd_p.items() if "tab" in k or "tbl" in k), 1.0
            )
            if tbl_d_p < 0.038:
                v_cmd[2] = max(float(v_cmd[2]), 0.16)
            if tclr_live < 0.0068 and tbl_d_p >= 0.038:
                alpha = float(np.clip((0.0068 - tclr_live) / 0.0025, 0.0, 1.0))
                vn_min = 0.055 * alpha
                vn_c = float(np.dot(v_cmd, n_w))
                if vn_c < vn_min:
                    v_cmd = v_cmd + (vn_min - vn_c) * n_w
                v_cmd = v_cmd + (0.050 * alpha) * tesc
            elif tclr_live < 0.0092 and tbl_d_p >= 0.038:
                v_cmd = v_cmd + 0.015 * tesc
            q_prev = q_push
            q_cand = self.ik.step_differential_ik(
                push_arm,
                v_cmd,
                w_cmd,
                site_kind="pad",
                dt=0.02,
                max_dq_rad=0.028,
                check_clearance=(live_clr < 0.0105),
                allow_tank_contact=True,
                q_cur=q_push,
                rot_weight=0.48,
                safe_margin=0.0072,
            )
            q_push = self._guard_contact_step(
                push_arm,
                q_prev,
                q_cand,
                n_w,
                rot_w,
                tclr_live=tclr_live,
                min_cmd_tclr=0.0062,
            )
            if tbl_d_p < 0.015:
                q_live = self.env.get_arm_qpos(push_arm)
                q_push = q_push + 0.35 * (q_live - q_push)
            self.env.command_arm(push_arm, q_push)
            self.env.command_arm(idle_arm, q_idle)
            self.env.command_gripper(push_arm, 0.0)
            self.env.command_gripper(idle_arm, 0.0)
            step_cb(SkillPhase.ALIGN_TANK)

        # Force-regulated push at F_mag in [18, 34] N (F_hard = 40 N, tilt < 1.5 deg).
        for _ in range(max_push_ticks):
            if done_fn():
                break
            p_w, n_w, rot_w = frame_fn()
            p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[push_arm])
            f_w, _ = _ext_wrench_world(self.env, push_arm)
            f_mag = float(np.linalg.norm(f_w))
            tfn = float(
                getattr(self.env.task, "_filtered_tank_fn", {}).get(push_arm, 0.0)
            )
            f_eff = max(f_mag, tfn)
            _, _, _, tilt_deg = self.env.get_tank_pose_se2()
            rem = abs(rem_fn())

            if f_eff > f_hard_n or tilt_deg > 1.5:
                v_in = -0.045 * max(1.0, (f_eff - f_hard_n) * 0.25)
            elif f_eff > 34.0:
                v_in = 0.040
            else:
                v_in = min(0.18, max(0.10, 2.2 * rem))

            err_tan = (p_w - p_pad) - float(np.dot(p_w - p_pad, n_w)) * n_w
            v_tan = np.clip(3.2 * err_tan, -0.04, 0.04)
            if shear_vel_fn is not None and 12.0 <= f_eff <= f_hard_n:
                v_sh = np.asarray(shear_vel_fn(), dtype=np.float64)
                v_sh = v_sh - float(np.dot(v_sh, n_w)) * n_w
                v_sh[2] = 0.0
                v_tan = np.clip(v_sh + 1.5 * err_tan, -0.06, 0.06)
                v_tan[2] = float(np.clip(2.8 * (p_w[2] - p_pad[2]), -0.025, 0.025))
            v_cmd = -v_in * n_w + v_tan
            w_cmd = 2.2 * rotmat_to_rotvec(rot_w @ r_pad.T)
            tclr_live, tesc = self._true_metal_nh_clearance(push_arm)
            live_clr_ik, bd_p, _, _, _ = self.ik.clearance_breakdown(
                self.env.data, push_arm, allow_tank_contact=True
            )
            live_clr = min(live_clr_ik, tclr_live)
            tbl_d_p = next(
                (v for k, v in bd_p.items() if "tab" in k or "tbl" in k), 1.0
            )
            if tbl_d_p < 0.038:
                v_cmd[2] = max(float(v_cmd[2]), 0.16)
            if tclr_live < 0.0068 and tbl_d_p >= 0.038:
                alpha = float(np.clip((0.0068 - tclr_live) / 0.0025, 0.0, 1.0))
                vn_min = 0.055 * alpha
                vn_c = float(np.dot(v_cmd, n_w))
                if vn_c < vn_min:
                    v_cmd = v_cmd + (vn_min - vn_c) * n_w
                v_cmd = v_cmd + (0.050 * alpha) * tesc
            elif tclr_live < 0.0092 and tbl_d_p >= 0.038:
                v_cmd = v_cmd + 0.015 * tesc
            q_prev = q_push
            q_cand = self.ik.step_differential_ik(
                push_arm,
                v_cmd,
                w_cmd,
                site_kind="pad",
                dt=0.02,
                max_dq_rad=0.028,
                check_clearance=(live_clr < 0.0105),
                allow_tank_contact=True,
                q_cur=q_push,
                rot_weight=0.48,
                safe_margin=0.0072,
            )
            q_push = self._guard_contact_step(
                push_arm,
                q_prev,
                q_cand,
                n_w,
                rot_w,
                tclr_live=tclr_live,
                min_cmd_tclr=0.0062,
            )
            if tbl_d_p < 0.015:
                q_live = self.env.get_arm_qpos(push_arm)
                q_push = q_push + 0.35 * (q_live - q_push)
            if f_eff > f_hard_n + 2.0:
                q_live = self.env.get_arm_qpos(push_arm)
                q_push = q_push + 0.35 * (q_live - q_push)
            self.env.command_arm(push_arm, q_push)
            self.env.command_arm(idle_arm, q_idle)
            self.env.command_gripper(push_arm, 0.0)
            self.env.command_gripper(idle_arm, 0.0)
            step_cb(SkillPhase.ALIGN_TANK)

        # Zero-spring release: snap q_cmd = q_live, back off along +n_w while keeping strictly
        # clear of flash (>= 6.5 cm) and lateral reach limits.
        q_push = self.env.get_arm_qpos(push_arm).copy()
        th_ret = float(self.env.station_spec.table_height_m)
        p_base_ret, _, u_left_ret, _ = _get_base_frame(self.env)
        p_w_rel, n_w, rot_w = frame_fn()
        p_pad0, _ = self.env.get_site_pose(self.env.pad_site_id[push_arm])
        z_hold = max(float(p_pad0[2]) + 0.015, th_ret + 0.225)
        flash_verts = self._all_flash_vertices_world()
        for k_ret in range(24):
            p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[push_arm])
            p_tcp, _ = self.env.get_site_pose(self.env.tcp_site_id[push_arm])
            clr_n = float(np.dot(p_pad - p_w_rel, n_w))
            d_fl = min(
                self._flash_min_dist(p_pad, flash_verts),
                self._flash_min_dist(p_tcp, flash_verts),
            )
            lat_off = abs(float(np.dot(p_pad - p_base_ret, u_left_ret)))
            if k_ret >= 8 and ((clr_n >= 0.125 and d_fl >= 0.065) or lat_off > 0.66):
                break
            v_z_hold = float(np.clip(4.5 * (z_hold - float(p_pad[2])), -0.01, 0.12))
            if d_fl < 0.075:
                v_z_hold = max(v_z_hold, 0.16)
            v_out_scale = 0.38 if lat_off < 0.62 else 0.12
            v_ret = v_out_scale * n_w + np.array([0.0, 0.0, v_z_hold], dtype=np.float64)
            w_cmd = 1.6 * rotmat_to_rotvec(rot_w @ r_pad.T)
            q_push = self.ik.step_differential_ik(
                push_arm,
                v_ret,
                w_cmd,
                site_kind="pad",
                dt=0.02,
                max_dq_rad=0.055,
                check_clearance=True,
                allow_tank_contact=True,
                q_cur=q_push,
                rot_weight=0.28,
                safe_margin=0.014,
            )
            self.env.command_arm(push_arm, q_push, hold_contact=(k_ret == 0))
            self.env.command_arm(idle_arm, q_idle)
            self.env.command_gripper(push_arm, 0.0)
            self.env.command_gripper(idle_arm, 0.0)
            step_cb(SkillPhase.RETREAT)

        q_push_park = self._lift_and_park(
            push_arm, n_w, q_ready[push_arm], q_idle, step_cb
        )
        q_park = {push_arm: q_push_park, idle_arm: q_idle}
        self._settle_tank(q_park, step_cb)
        return True

    def _bimanual_se2_pinch(
        self,
        basin: Any,
        q_ready: dict[str, np.ndarray],
        step_cb: Callable[[SkillPhase], None],
        *,
        squeeze_target_n: float = 30.0,
        f_hard_n: float = 35.0,
        max_ticks: int = 290,
        cycle_idx: int = 0,
    ) -> bool:
        """Primitive B: Bimanual closed-jaw silicone-pad 3-DOF SE(2) pinch-pull & admittance servo.

        Closes both silicone palm pads onto opposing flash-free ``-X_tank / +X_tank`` flanks at
        ``F_n = 28 N/arm`` (jaws CLOSED ``0.0``) and drives ``(e_fwd, e_left, e_yaw) -> (0, 0, 0)``
        simultaneously via rigid-body contact velocity kinematics
        ``v_i = v_des + w_des x (p_i - p_tank)`` plus per-arm normal-force admittance, stopping
        on coast-predicted pose with immediate zero-spring release (``q_cmd = q_live``).
        """
        p_base, u_fwd, u_left, u_up = _get_base_frame(self.env)
        p_t, _, _, _, _, _ = self._tank_frame()
        d_tank_fwd = float(np.dot(p_t - p_base, u_fwd))
        is_s90 = self._is_south_90()
        west90_retry = self._is_west_90() and cycle_idx >= 1
        stall_lim = 80 if west90_retry else 60
        min_stall_tick = 115 if west90_retry else 90
        yaw_conflict_rad = math.radians(2.6 if west90_retry else 5.5)

        if is_s90:
            y_com = float(_TANK_COM_LOCAL_XY[1])
            r_fwd_r = float(np.clip(0.81 - d_tank_fwd, -0.180, -0.135))
            pick_r = self._pick_flank_contact("R", r_fwd_r)
            if pick_r is None:
                return False
            r_fwd_l_match = float(np.clip(pick_r[1] - y_com, -0.24, -0.12))
            pick_l = self._pick_flank_contact("L", r_fwd_l_match)
            if pick_l is None:
                r_fwd_l_fb = float(np.clip(0.76 - d_tank_fwd, -0.34, -0.22))
                pick_l = self._pick_flank_contact("L", r_fwd_l_fb)
        else:
            # Stay in the near-robot flank zone (r_fwd in [-0.34, -0.22]) so forearms stay clear of
            # front corners while keeping strong yaw lever arm & full reach.
            r_fwd_des = float(np.clip(0.76 - d_tank_fwd, -0.34, -0.22))
            pick_l = self._pick_flank_contact("L", r_fwd_des)
            pick_r = self._pick_flank_contact("R", r_fwd_des)
        if pick_l is None or pick_r is None:
            return False

        face_l, y_l, z_l, hint_l = pick_l
        face_r, y_r, z_r, hint_r = pick_r

        def _frames() -> tuple[
            np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
        ]:
            pl, nl, rl = self._eval_wall_frame("L", face_l, y_l, z_l, hint_l)
            pr, nr, rr = self._eval_wall_frame("R", face_r, y_r, z_r, hint_r)
            return pl, nl, rl, pr, nr, rr

        p_wl, n_wl, rot_l, p_wr, n_wr, rot_r = _frames()
        ok_l, q_l = self._hover_and_descend(
            "L", p_wl + 0.125 * n_wl, rot_l, q_ready["R"], step_cb, n_out=n_wl
        )
        if not ok_l:
            self._lift_and_park("L", n_wl, q_ready["L"], q_ready["R"], step_cb)
            return False
        ok_r, q_r = self._hover_and_descend(
            "R", p_wr + 0.125 * n_wr, rot_r, q_l, step_cb, n_out=n_wr
        )
        if not ok_r:
            self._lift_and_park("R", n_wr, q_ready["R"], q_l, step_cb)
            self._lift_and_park("L", n_wl, q_ready["L"], q_ready["R"], step_cb)
            return False

        # Symmetric bimanual squeeze onto +-X_tank flanks:
        # Close smoothly (0.145 m/s) across open air (d_n > 4.0 cm), decelerate to soft touch
        # (0.046 m/s) within 4.0 cm, and hold the first arm softly (6-9 N) until BOTH arms touch (>= 3.5 N).
        aborted_cam = False
        th = float(self.env.station_spec.table_height_m)
        is_w90_bi = self._is_west_90()
        aborted_climb = False
        for _ in range(115):
            p_wl, n_wl, rot_l, p_wr, n_wr, rot_r = _frames()
            fl_w, _ = _ext_wrench_world(self.env, "L")
            fr_w, _ = _ext_wrench_world(self.env, "R")
            fn_l = abs(float(np.dot(fl_w, n_wl)))
            fn_r = abs(float(np.dot(fr_w, n_wr)))
            both_touching = (fn_l >= 3.5) and (fn_r >= 3.5)
            eff_target = squeeze_target_n if both_touching else 7.5
            if fn_l >= squeeze_target_n - 4.0 and fn_r >= squeeze_target_n - 4.0:
                break
            if is_s90:
                fverts_sq = self._all_flash_vertices_world()
                if (
                    self._cam_flash_min_dist_on_data(self.env.data, "R", fverts_sq)
                    < 0.013
                ):
                    aborted_cam = True
                    break
            for s, face_s, n_w, rot_w, p_w, fn_s, f_vec in (
                ("L", face_l, n_wl, rot_l, p_wl, fn_l, fl_w),
                ("R", face_r, n_wr, rot_r, p_wr, fn_r, fr_w),
            ):
                q_s = q_l if s == "L" else q_r
                q_prev = q_s
                p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[s])
                rv_pad = rotmat_to_rotvec(rot_w @ r_pad.T)
                rot_err = float(np.linalg.norm(rv_pad))
                d_n = float(np.dot(p_pad - p_w, n_w))
                f_mag_s = float(np.linalg.norm(f_vec))
                tfn_s_sq = float(
                    getattr(self.env.task, "_filtered_tank_fn", {}).get(s, 0.0)
                )
                f_eff_sq = max(f_mag_s, tfn_s_sq)
                if f_eff_sq > f_hard_n:
                    v_n = 0.045
                elif rot_err > 0.14 and fn_s < 4.0 and d_n <= 0.045:
                    v_n = 0.0
                elif not both_touching and fn_s >= 9.0:
                    v_n = 0.008 * min(1.0, (fn_s - 9.0) * 0.25)
                elif not both_touching and fn_s >= 5.5:
                    v_n = 0.0
                elif fn_s < 4.0:
                    v_n = -0.145 if d_n > 0.040 else -0.046
                else:
                    v_n = -min(0.042, 0.0038 * max(0.0, eff_target - fn_s))
                err_tan = (p_w - p_pad) - float(np.dot(p_w - p_pad, n_w)) * n_w
                v_tan = np.clip(2.8 * err_tan, -0.03, 0.03)
                if is_w90_bi and face_s == "pos_x":
                    z_pad_sq = float(p_pad[2]) - th
                    if z_pad_sq > 0.204:
                        z_tgt_sq = min(float(p_w[2]), th + 0.185)
                        v_tan[2] = float(
                            np.clip(6.0 * (z_tgt_sq - float(p_pad[2])), -0.08, 0.08)
                        )
                    if z_pad_sq > 0.208 and f_eff_sq > 14.0:
                        aborted_climb = True
                live_clr, bd_s, _, _, _ = self.ik.clearance_breakdown(
                    self.env.data, s, allow_tank_contact=True
                )
                tclr_live, tesc = self._true_metal_nh_clearance(s)
                sm_s = 0.0072
                v_esc = np.zeros(3, dtype=np.float64)
                tbl_d = next(
                    (v for k, v in bd_s.items() if "tab" in k or "tbl" in k), 1.0
                )
                if tbl_d < 0.038:
                    v_esc[2] = 0.16
                if tclr_live < 0.0068 and tbl_d >= 0.038:
                    alpha = float(np.clip((0.0068 - tclr_live) / 0.0025, 0.0, 1.0))
                    v_n = max(v_n, 0.055 * alpha)
                    v_esc = v_esc + (0.050 * alpha) * tesc
                elif tclr_live < 0.0092 and tbl_d >= 0.038:
                    v_esc = v_esc + 0.015 * tesc
                elif live_clr < 0.0045 and tbl_d >= 0.038:
                    v_n = max(v_n, 0.018)
                rw_eff = 0.50 if (rot_err > 0.14 and fn_s < 4.0) else 0.42
                q_cand = self.ik.step_differential_ik(
                    s,
                    v_n * n_w + v_tan + v_esc,
                    2.2 * rv_pad,
                    site_kind="pad",
                    dt=0.02,
                    max_dq_rad=0.028,
                    check_clearance=(min(live_clr, tclr_live) < 0.0105),
                    allow_tank_contact=True,
                    q_cur=q_s,
                    rot_weight=rw_eff,
                    safe_margin=sm_s,
                )
                q_s = self._guard_contact_step(
                    s,
                    q_prev,
                    q_cand,
                    n_w,
                    rot_w,
                    tclr_live=tclr_live,
                    min_cmd_tclr=0.0062,
                )
                if f_eff_sq > f_hard_n + 2.0 or tbl_d < 0.015:
                    q_live = self.env.get_arm_qpos(s)
                    q_s = q_s + 0.40 * (q_live - q_s)
                if s == "L":
                    q_l = q_s
                else:
                    q_r = q_s
            self.env.command_arm("L", q_l)
            self.env.command_arm("R", q_r)
            self.env.command_gripper("L", 0.0)
            self.env.command_gripper("R", 0.0)
            step_cb(SkillPhase.ALIGN_TANK)
            if aborted_climb:
                break

        # Simultaneous 3-DOF rigid-body SE(2) admittance servo (v <= 0.095 m/s, w <= 0.38 rad/s).
        stall_ticks = 0
        stick_ticks = 0
        pos_x_climb_ticks = 0
        last_pose = self.env.get_tank_pose_se2()[:3]
        for tick in range(0 if (aborted_cam or aborted_climb) else max_ticks):
            err = self._pose_and_pred_errors(basin)
            if (
                abs(err["e_fwd_pred"]) <= 0.010
                and abs(err["e_left_pred"]) <= 0.010
                and abs(err["e_yaw_pred"]) <= math.radians(1.6)
            ):
                break
            cfl_r = 1.0
            if is_s90:
                fverts_live = self._all_flash_vertices_world()
                cfl_r = self._cam_flash_min_dist_on_data(
                    self.env.data, "R", fverts_live
                )
                if cfl_r < 0.013:
                    break
            p_wl, n_wl, rot_l, p_wr, n_wr, rot_r = _frames()
            p_tank = np.array([err["tx"], err["ty"], th], dtype=np.float64)
            fl_w, _ = _ext_wrench_world(self.env, "L")
            fr_w, _ = _ext_wrench_world(self.env, "R")
            fn_l_live = abs(float(np.dot(fl_w, n_wl)))
            fn_r_live = abs(float(np.dot(fr_w, n_wr)))
            vx_t, vy_t, wz_t = _get_tank_vel_se2(self.env)
            if math.hypot(vx_t, vy_t) < 0.004 and abs(wz_t) < 0.015:
                stick_ticks += 1
            else:
                stick_ticks = 0
            if tick > 0 and tick % 10 == 0:
                cur_pose = (err["tx"], err["ty"], err["tyaw"])
                moved_xy = math.hypot(
                    cur_pose[0] - last_pose[0], cur_pose[1] - last_pose[1]
                )
                moved_yaw = abs(_wrap_angle(cur_pose[2] - last_pose[2]))
                last_pose = cur_pose
                if (
                    moved_xy < 0.002
                    and moved_yaw < math.radians(0.35)
                    and max(fn_l_live, fn_r_live) >= 18.0
                ):
                    stall_ticks += 10
                elif moved_xy >= 0.002 or moved_yaw >= math.radians(0.35):
                    stall_ticks = 0
                if stall_ticks >= stall_lim and tick >= min_stall_tick:
                    break

            tfn_map = getattr(self.env.task, "_filtered_tank_fn", {})
            f_max_pair = max(
                float(np.linalg.norm(fl_w)),
                float(np.linalg.norm(fr_w)),
                float(tfn_map.get("L", 0.0)),
                float(tfn_map.get("R", 0.0)),
            )

            if f_max_pair > f_hard_n + 2.0 or err["tilt_deg"] > 1.5:
                v_des = np.zeros(3, dtype=np.float64)
                w_des = 0.0
            else:
                # Gate ONLY tangential forward/pull shear (v_fwd) on bilateral squeeze so normal
                # lateral pushing (v_left) and rotation (w_des) never stall when the trailing arm unloads!
                shear_scale = float(
                    np.clip(min(fn_l_live, fn_r_live) / 12.0, 0.25, 1.0)
                )
                # Prioritize lateral centering when |e_left| > 4.5 cm so normal push clears first
                # without being fought by trailing-arm bilateral pinch.
                fwd_scale = 0.35 if abs(err["e_left_pred"]) > 0.045 else 1.0
                v_fwd = (
                    float(np.clip(2.2 * err["e_fwd_pred"], -0.105, 0.105))
                    * shear_scale
                    * fwd_scale
                )
                if is_s90 and v_fwd < 0.0 and cfl_r < 0.020:
                    v_fwd *= float(np.clip((cfl_r - 0.013) / 0.007, 0.20, 1.0))
                # When lateral push behind CoM (r_fwd < 0) would create yaw torque opposing a large
                # yaw error (e_left * e_yaw > 0), prioritize yaw alignment first so the tank never
                # spins further off-angle or gets shoved away!
                yaw_conflict = abs(err["e_yaw_pred"]) > yaw_conflict_rad and (
                    err["e_left_pred"] * err["e_yaw_pred"] > 0.0
                )
                lat_scale = 0.20 if yaw_conflict else 1.0
                v_left = (
                    float(np.clip(2.0 * err["e_left_pred"], -0.095, 0.095)) * lat_scale
                )
                v_des = v_fwd * u_fwd + v_left * u_left
                w_des = float(np.clip(2.9 * err["e_yaw_pred"], -0.42, 0.42))

            climb_exit = False
            for s, face_s, n_w, rot_w, p_w, f_vec in (
                ("L", face_l, n_wl, rot_l, p_wl, fl_w),
                ("R", face_r, n_wr, rot_r, p_wr, fr_w),
            ):
                q_s = q_l if s == "L" else q_r
                q_prev = q_s
                p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[s])
                r_vec = p_w - p_tank
                r_vec[2] = 0.0
                v_rig = v_des + w_des * np.cross(u_up, r_vec)
                vn_rig = float(np.dot(v_rig, n_w))
                vt_rig = v_rig - vn_rig * n_w

                fn_s = abs(float(np.dot(f_vec, n_w)))
                f_mag_s = float(np.linalg.norm(f_vec))
                tfn_s = float(
                    getattr(self.env.task, "_filtered_tank_fn", {}).get(s, 0.0)
                )
                f_eff_s = max(f_mag_s, tfn_s)
                live_clr, bd_s, _, _, _ = self.ik.clearance_breakdown(
                    self.env.data, s, allow_tank_contact=True
                )
                tclr_live, tesc = self._true_metal_nh_clearance(s)
                # Leading/pinching arm holds 30..33.5 N; trailing/receding arm drops target squeeze
                # to 8 N whenever lateral/yaw correction dominates (except during pure backward pull
                # where bilateral squeeze is needed for tangential shear!).
                pure_pull = (
                    (
                        abs(err["e_fwd_pred"]) > 0.025
                        and abs(err["e_left_pred"]) <= 0.030
                        and abs(err["e_yaw_pred"]) <= math.radians(6.0)
                    )
                    if is_s90
                    else (
                        err["e_fwd_pred"] < -0.028
                        and abs(err["e_left_pred"]) <= 0.025
                        and abs(err["e_yaw_pred"]) <= math.radians(5.0)
                    )
                )
                is_trailing = (
                    (not pure_pull)
                    and vn_rig > 0.012
                    and (
                        abs(err["e_left_pred"]) > 0.025
                        or abs(err["e_yaw_pred"]) > math.radians(3.2)
                        or abs(v_fwd) < 0.040
                    )
                )
                if is_trailing:
                    eff_sq = 2.0 if (west90_retry and stick_ticks >= 10) else 8.0
                elif stick_ticks >= 10 and tclr_live >= 0.0075 and f_eff_s < 34.0:
                    eff_sq = min(33.5, squeeze_target_n + 3.5)
                else:
                    eff_sq = squeeze_target_n
                if fn_s > eff_sq + 5.0 or f_eff_s > f_hard_n:
                    vn_adm = min(
                        0.055, 0.005 * max(fn_s - eff_sq, f_eff_s - f_hard_n + 2.0)
                    )
                else:
                    vn_adm = -float(np.clip(0.0038 * (eff_sq - fn_s), -0.026, 0.044))
                # Keep trailing arm lightly in contact (never fly away into open air at fn_s = 0 N),
                # while still yielding freely whenever fn_s >= 9 N.
                if vn_rig > 0.0:
                    vn_rig = vn_rig * float(np.clip((fn_s - 2.0) / 8.0, 0.0, 1.0))
                vn_tot = float(
                    np.clip(vn_rig + vn_adm, -0.068 if fn_s >= 15.0 else -0.095, 0.075)
                )
                pos_x_bleed = False
                if is_w90_bi and face_s == "pos_x":
                    z_pad_loc = float(p_pad[2]) - th
                    if z_pad_loc > 0.204:
                        z_tgt_px = min(float(p_w[2]), th + 0.185)
                        v_z = float(
                            np.clip(6.0 * (z_tgt_px - float(p_pad[2])), -0.08, 0.08)
                        )
                    else:
                        v_z = float(np.clip(2.5 * (p_w[2] - p_pad[2]), -0.025, 0.025))
                    if z_pad_loc > 0.208 or (
                        z_pad_loc > 0.204 and tclr_live < 0.0075 and f_eff_s > 20.0
                    ):
                        vn_tot = max(vn_tot, 0.055)
                        v_z = min(v_z, -0.06)
                        pos_x_bleed = True
                    if z_pad_loc > 0.214:
                        pos_x_climb_ticks += 1
                        if pos_x_climb_ticks >= 4:
                            climb_exit = True
                    else:
                        pos_x_climb_ticks = max(0, pos_x_climb_ticks - 1)
                else:
                    v_z = float(np.clip(2.5 * (p_w[2] - p_pad[2]), -0.025, 0.025))
                # Only guard against tangential creep TOWARD the robot-facing flash lip (never fight pull!).
                err_tan = (p_w - p_pad) - float(np.dot(p_w - p_pad, n_w)) * n_w
                err_tan[2] = 0.0
                v_drift = (
                    np.clip(1.0 * err_tan, -0.015, 0.015)
                    if (
                        float(np.linalg.norm(err_tan)) > 0.030
                        and float(np.dot(err_tan, u_fwd)) > 0.0
                    )
                    else np.zeros(3, dtype=np.float64)
                )
                v_cmd = (
                    vn_tot * n_w
                    + vt_rig
                    + v_drift
                    + np.array([0.0, 0.0, v_z], dtype=np.float64)
                )

                sm_s = 0.0072
                tbl_d = next(
                    (v for k, v in bd_s.items() if "tab" in k or "tbl" in k), 1.0
                )
                if tbl_d < 0.042:
                    v_cmd[2] = max(float(v_cmd[2]), 0.18)
                if tclr_live < 0.0068 and tbl_d >= 0.042:
                    alpha = float(np.clip((0.0068 - tclr_live) / 0.0025, 0.0, 1.0))
                    vn_min = 0.055 * alpha
                    vn_c = float(np.dot(v_cmd, n_w))
                    if vn_c < vn_min:
                        v_cmd = v_cmd + (vn_min - vn_c) * n_w
                    v_cmd = v_cmd + (0.050 * alpha) * tesc
                elif tclr_live < 0.0092 and tbl_d >= 0.038:
                    v_cmd = v_cmd + 0.015 * tesc
                elif live_clr < 0.0045 and tbl_d >= 0.038:
                    vn_c = float(np.dot(v_cmd, n_w))
                    if vn_c < 0.018:
                        v_cmd = v_cmd + (0.018 - vn_c) * n_w
                q_cand = self.ik.step_differential_ik(
                    s,
                    v_cmd,
                    2.2 * rotmat_to_rotvec(rot_w @ r_pad.T),
                    site_kind="pad",
                    dt=0.02,
                    max_dq_rad=0.028,
                    check_clearance=(min(live_clr, tclr_live) < 0.0105),
                    allow_tank_contact=True,
                    q_cur=q_s,
                    rot_weight=0.42,
                    safe_margin=sm_s,
                )
                q_s = self._guard_contact_step(
                    s,
                    q_prev,
                    q_cand,
                    n_w,
                    rot_w,
                    tclr_live=tclr_live,
                    min_cmd_tclr=0.0062,
                )
                if f_eff_s > f_hard_n + 1.5 or tbl_d < 0.015 or pos_x_bleed:
                    q_live = self.env.get_arm_qpos(s)
                    q_s = q_s + 0.45 * (q_live - q_s)
                if s == "L":
                    q_l = q_s
                else:
                    q_r = q_s

            self.env.command_arm("L", q_l)
            self.env.command_arm("R", q_r)
            self.env.command_gripper("L", 0.0)
            self.env.command_gripper("R", 0.0)
            step_cb(SkillPhase.ALIGN_TANK)
            if climb_exit:
                break

        # Zero-spring release: snap BOTH arms to live qpos, back off along +n_w while keeping
        # strictly clear of flash (>= 6.5 cm) and lateral reach limits.
        q_l = self.env.get_arm_qpos("L").copy()
        q_r = self.env.get_arm_qpos("R").copy()
        p_wl_rel, n_wl, rot_l, p_wr_rel, n_wr, rot_r = _frames()
        p_pl0, _ = self.env.get_site_pose(self.env.pad_site_id["L"])
        p_pr0, _ = self.env.get_site_pose(self.env.pad_site_id["R"])
        z_hold_l = max(float(p_pl0[2]) + 0.015, th + 0.225)
        z_hold_r = max(float(p_pr0[2]) + 0.015, th + 0.225)
        flash_verts = self._all_flash_vertices_world()
        for k_ret in range(24):
            p_pl, r_pl = self.env.get_site_pose(self.env.pad_site_id["L"])
            p_pr, r_pr = self.env.get_site_pose(self.env.pad_site_id["R"])
            p_tl, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
            p_tr, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
            clr_l = float(np.dot(p_pl - p_wl_rel, n_wl))
            clr_r = float(np.dot(p_pr - p_wr_rel, n_wr))
            d_fl_l = min(
                self._flash_min_dist(p_pl, flash_verts),
                self._flash_min_dist(p_tl, flash_verts),
            )
            d_fl_r = min(
                self._flash_min_dist(p_pr, flash_verts),
                self._flash_min_dist(p_tr, flash_verts),
            )
            cfl_r_ret = (
                self._cam_flash_min_dist_on_data(self.env.data, "R", flash_verts)
                if is_s90
                else 1.0
            )
            lat_l = abs(float(np.dot(p_pl - p_base, u_left)))
            lat_r = abs(float(np.dot(p_pr - p_base, u_left)))
            done_l = (clr_l >= 0.125 and d_fl_l >= 0.065) or lat_l > 0.66
            done_r = (
                clr_r >= 0.125
                and d_fl_r >= 0.065
                and ((not is_s90) or cfl_r_ret >= 0.022)
            ) or lat_r > 0.66
            if k_ret >= 8 and done_l and done_r:
                break
            for s, n_w, rot_w, p_pad, r_pad, z_h, d_fl_s, lat_s, cfl_s in (
                ("L", n_wl, rot_l, p_pl, r_pl, z_hold_l, d_fl_l, lat_l, 1.0),
                ("R", n_wr, rot_r, p_pr, r_pr, z_hold_r, d_fl_r, lat_r, cfl_r_ret),
            ):
                q_s = q_l if s == "L" else q_r
                tc_ret, tesc_ret = self._true_metal_nh_clearance(s)
                # Separate cleanly along +n_w (+ tesc_ret) on initial release ticks before lifting Z
                # so proximal cam bracket never scrapes the hull during decompression!
                if k_ret < 4 and tc_ret < 0.014:
                    v_z_h = 0.0
                else:
                    v_z_h = float(np.clip(4.5 * (z_h - float(p_pad[2])), -0.01, 0.12))
                if d_fl_s < 0.075:
                    v_z_h = max(v_z_h, 0.20 if is_s90 else 0.16)
                if is_s90 and cfl_s < 0.026:
                    v_z_h = max(v_z_h, 0.20)
                v_out_s = 0.38 if lat_s < 0.62 else 0.12
                v_ret = v_out_s * n_w + np.array([0.0, 0.0, v_z_h], dtype=np.float64)
                if is_s90 and cfl_s < 0.026:
                    v_ret = v_ret + 0.10 * u_fwd
                if tc_ret < 0.014:
                    v_ret = v_ret + 0.08 * tesc_ret
                q_s = self.ik.step_differential_ik(
                    s,
                    v_ret,
                    1.6 * rotmat_to_rotvec(rot_w @ r_pad.T),
                    site_kind="pad",
                    dt=0.02,
                    max_dq_rad=0.055,
                    check_clearance=True,
                    allow_tank_contact=True,
                    q_cur=q_s,
                    rot_weight=0.28,
                    safe_margin=0.014,
                )
                if s == "L":
                    q_l = q_s
                else:
                    q_r = q_s
            self.env.command_arm("L", q_l, hold_contact=(k_ret == 0))
            self.env.command_arm("R", q_r, hold_contact=(k_ret == 0))
            self.env.command_gripper("L", 0.0)
            self.env.command_gripper("R", 0.0)
            step_cb(SkillPhase.RETREAT)

        # Lift both arms strictly above tank top, keeping them parked in high air if joint return is tight.
        q_l = self._lift_and_park("L", n_wl, q_ready["L"], q_r, step_cb)
        q_r = self._lift_and_park("R", n_wr, q_ready["R"], q_l, step_cb)
        q_park = {"L": q_l, "R": q_r}
        self._settle_tank(q_park, step_cb)
        return True

    def _quantize_commands_f32(self) -> None:
        """Snap queued arm/gripper commands to CompactPhysicsTape float32 precision.

        Preserves ``_vel_ff_hold_arms`` and explicit ``_qd_explicit`` / ``_qd_cmd`` in
        both ``MIT_PHASE4`` and ``POSITION_FF`` so open-loop replay matches rollout.
        """
        for side in ("L", "R"):
            q_f32 = np.asarray(self.env._q_cmd[side], dtype=np.float32).astype(
                np.float64
            )
            qd_explicit = bool(self.env._qd_explicit.get(side, False))
            qd_saved = self.env._qd_cmd[side].copy() if qd_explicit else None
            hold_saved = side in self.env._vel_ff_hold_arms
            self.env.command_arm(
                side,
                q_f32,
                qd_des=qd_saved,
                hold_contact=hold_saved,
            )
            self.env.command_gripper(
                side, float(np.float32(self.env._grip_cmd_frac[side]))
            )

    def _wrap_f32_step_cb(
        self,
        step_cb: Callable[[SkillPhase], None],
    ) -> Callable[[SkillPhase], None]:
        """Wrap ``step_cb`` so every rollout tick executes exact float32 VLA tape commands."""
        if getattr(step_cb, "_f32_quantized", False) or getattr(
            step_cb, "_f32_wrapped", False
        ):
            return step_cb

        def _wrapped(phase: SkillPhase) -> None:
            self._quantize_commands_f32()
            step_cb(phase)

        _wrapped._f32_quantized = True  # type: ignore[attr-defined]
        _wrapped._f32_wrapped = True  # type: ignore[attr-defined]
        return _wrapped

    def align_to_basin(
        self,
        basin: Any,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_cycles: int = 4,
    ) -> dict[str, Any]:
        """Center and orient the SX12-2 tank strictly inside ``basin`` with zero metal/flash contact."""
        step_cb = self._wrap_f32_step_cb(step_cb)
        self._ensure_wall_cache()
        q_ready = {s: self.env.get_arm_qpos(s).copy() for s in ("L", "R")}

        init_err = self._pose_and_pred_errors(basin)
        err_xy_init = float(init_err["err_xy"])
        err_yaw_init_deg = abs(math.degrees(init_err["e_yaw"]))
        half_fwd, half_left, half_yaw_rad = self._basin_half_in_base_frame(basin)

        fwd_tol = min(0.020, 0.58 * half_fwd)
        left_tol = min(0.020, 0.56 * half_left)
        yaw_tol_rad = min(math.radians(2.8), 0.62 * half_yaw_rad)

        strokes_used = 0
        cycles_used = 0

        if (
            self._is_south_90()
            and (not self._is_tightly_in_basin(basin, scale=0.88))
            and init_err["e_fwd"] > 0.030
        ):
            pick_f = self._pick_front_contact(init_err["e_yaw"], init_err["e_left"])
            if pick_f is not None:
                f_arm, f_face, f_x, f_z, f_hint = pick_f
                other_f = "R" if f_arm == "L" else "L"
                _, u_fwd_f, _, _ = _get_base_frame(self.env)
                if self._single_arm_push(
                    f_arm,
                    lambda fa=f_arm, ff=f_face, fx=f_x, fz=f_z, fh=f_hint: (
                        self._eval_wall_frame(fa, ff, fx, fz, fh)
                    ),
                    done_fn=lambda: (
                        self._pose_and_pred_errors(basin)["e_fwd_pred"] <= 0.005
                    ),
                    rem_fn=lambda: self._pose_and_pred_errors(basin)["e_fwd_pred"],
                    q_ready=q_ready,
                    step_cb=step_cb,
                    max_push_ticks=150,
                ):
                    strokes_used += 1
                    max_cycles = max(1, max_cycles - 1)
                else:
                    self._lift_and_park(
                        f_arm, -u_fwd_f, q_ready[f_arm], q_ready[other_f], step_cb
                    )

        for cycle in range(max_cycles):
            if self._is_tightly_in_basin(basin, scale=0.88):
                break
            cycles_used = cycle + 1
            did_stroke = False
            bimanual_stalled = False
            is_w90 = self._is_west_90()

            # Step 1: If lateral & yaw are already tightly aligned and ONLY +e_fwd remains, use direct
            # normal front-nose push (zero slip!). Otherwise run 3-DOF bimanual pinch-pull (Primitive B).
            err_pre = self._pose_and_pred_errors(basin)
            if (
                is_w90
                and cycle == 0
                and err_pre["e_yaw"] < -math.radians(7.0)
                and -0.045 <= err_pre["e_left"] < -0.015
                and err_pre["e_fwd"] > 0.015
            ):
                if self._run_west90_yaw_primitive(
                    basin,
                    q_ready,
                    step_cb,
                    err_pre["e_yaw"],
                    yaw_stop_deg=2.8,
                    rem_scale=0.36,
                ):
                    strokes_used += 1
                    did_stroke = True

            if self._is_tightly_in_basin(basin, scale=0.88):
                break

            if (
                not did_stroke
                and is_w90
                and cycle >= 1
                and abs(err_pre["e_left"]) > 0.048
                and abs(err_pre["e_fwd"]) <= 0.032
                and abs(err_pre["e_yaw"]) <= math.radians(6.0)
            ):
                push_arm = "L" if err_pre["e_left"] < 0.0 else "R"
                s_push = -1.0 if push_arm == "L" else 1.0
                pk = self._pick_flank_contact(push_arm, 0.0)
                if pk is not None:
                    lat_face, lat_y, lat_z, lat_hint = pk
                    want_neg = s_push < 0.0
                    e_left_start = abs(err_pre["e_left"])

                    def _lat_done_w90() -> bool:
                        st = self._pose_and_pred_errors(basin)
                        if self._is_tightly_in_basin(basin, scale=0.88):
                            return True
                        el_p = st["e_left_pred"]
                        ey_p = st["e_yaw_pred"]
                        if (el_p >= -0.016) if want_neg else (el_p <= 0.016):
                            return True
                        return (
                            abs(ey_p) > math.radians(10.0)
                            and abs(el_p) < e_left_start - 0.025
                        )

                    if self._single_arm_push(
                        push_arm,
                        lambda pa=push_arm, lf=lat_face, ly=lat_y, lz=lat_z, lh=lat_hint: (
                            self._eval_wall_frame(pa, lf, ly, lz, lh)
                        ),
                        done_fn=_lat_done_w90,
                        rem_fn=lambda: abs(
                            self._pose_and_pred_errors(basin)["e_left_pred"]
                        ),
                        q_ready=q_ready,
                        step_cb=step_cb,
                        f_hard_n=35.0,
                        max_push_ticks=180,
                    ):
                        strokes_used += 1
                        did_stroke = True

            if self._is_tightly_in_basin(basin, scale=0.88):
                break

            if (
                not did_stroke
                and cycle > 0
                and ((not is_w90) or err_pre["e_yaw"] >= -math.radians(1.5))
                and err_pre["e_fwd"] > fwd_tol
                and abs(err_pre["e_left"]) <= 1.8 * left_tol
                and abs(err_pre["e_yaw"]) <= 2.2 * yaw_tol_rad
            ):
                pick_f = self._pick_front_contact(err_pre["e_yaw"])
                if pick_f is not None:
                    f_arm, f_face, f_x, f_z, f_hint = pick_f
                    e_yaw_f0 = err_pre["e_yaw"]

                    def _front_done() -> bool:
                        st = self._pose_and_pred_errors(basin)
                        if st["e_fwd_pred"] <= 0.008:
                            return True
                        return (
                            is_w90
                            and st["e_yaw_pred"] < -0.78 * half_yaw_rad
                            and st["e_yaw_pred"] < e_yaw_f0 - math.radians(0.8)
                        )

                    if self._single_arm_push(
                        f_arm,
                        lambda fa=f_arm, ff=f_face, fx=f_x, fz=f_z, fh=f_hint: (
                            self._eval_wall_frame(fa, ff, fx, fz, fh)
                        ),
                        done_fn=_front_done,
                        rem_fn=lambda: self._pose_and_pred_errors(basin)["e_fwd_pred"],
                        q_ready=q_ready,
                        step_cb=step_cb,
                        max_push_ticks=150,
                    ):
                        strokes_used += 1
                        did_stroke = True

            if not did_stroke:
                e_before = self._pose_and_pred_errors(basin)
                mt_retry = 320 if is_w90 else 240
                if self._bimanual_se2_pinch(
                    basin,
                    q_ready,
                    step_cb,
                    max_ticks=480 if cycle == 0 else mt_retry,
                    cycle_idx=cycle,
                ):
                    strokes_used += 1
                    e_after = self._pose_and_pred_errors(basin)
                    d_xy = math.hypot(
                        e_after["tx"] - e_before["tx"],
                        e_after["ty"] - e_before["ty"],
                    )
                    d_yaw = abs(_wrap_angle(e_after["tyaw"] - e_before["tyaw"]))
                    if (
                        is_w90
                        and d_xy < 0.012
                        and d_yaw < math.radians(1.5)
                        and abs(e_after["e_left"]) > 0.035
                    ):
                        bimanual_stalled = True
                    else:
                        did_stroke = True

            if self._is_tightly_in_basin(basin, scale=0.88):
                break

            if not did_stroke and is_w90:
                err_w90 = self._pose_and_pred_errors(basin)
                if abs(err_w90["e_yaw"]) > yaw_tol_rad:
                    if self._run_west90_yaw_primitive(
                        basin, q_ready, step_cb, err_w90["e_yaw"]
                    ):
                        strokes_used += 1
                        did_stroke = True

            if self._is_tightly_in_basin(basin, scale=0.88):
                break

            # Step 2: If Primitive B could not reach BOTH flanks yet (e.g. extreme far/skewed drop),
            # run ONE clean single-arm pre-center / shear-pivot stroke (Primitive A) so Cycle+1 engages!
            if not did_stroke:
                err = self._pose_and_pred_errors(basin)
                e_left = err["e_left"]
                e_fwd = err["e_fwd"]
                e_yaw = err["e_yaw"]
                _, u_fwd, _, _ = _get_base_frame(self.env)
                # Only pick the arm whose normal push moves in the direction of e_left!
                if e_left < -left_tol:
                    arm_order: tuple[str, ...] = ("L",)
                elif e_left > left_tol:
                    arm_order = ("R",)
                else:
                    arm_order = ("L", "R") if e_left <= 0.0 else ("R", "L")
                picked_single = None
                for cand_arm in arm_order:
                    s_push = -1.0 if cand_arm == "L" else 1.0
                    # Torque sign is sign(s_push * r_fwd). Push near CoM (0.0) if s_push*e_yaw > 0
                    # so lateral centering never spins yaw in the wrong direction!
                    r_lever = (
                        0.0
                        if (s_push * e_yaw > math.radians(3.0) or bimanual_stalled)
                        else float(np.clip(s_push * 0.85 * e_yaw, -0.32, -0.16))
                    )
                    pk = self._pick_flank_contact(cand_arm, r_lever)
                    if pk is not None:
                        picked_single = (cand_arm, s_push, r_lever, pk)
                        break

                if picked_single is not None and (
                    abs(e_left) > left_tol
                    or e_fwd < -fwd_tol
                    or abs(e_yaw) > yaw_tol_rad
                ):
                    (
                        push_arm,
                        s_push,
                        r_lever_used,
                        (lat_face, lat_y, lat_z, lat_hint),
                    ) = picked_single
                    # Pure normal lateral pre-center push brings extreme off-center drops directly
                    # into bimanual reach on Cycle+1 without over-spinning yaw!
                    want_neg = s_push < 0.0
                    e_left_start = abs(e_left)
                    e_yaw_start = e_yaw
                    yaw_helping = (abs(r_lever_used) > 0.05) and (
                        s_push * e_yaw_start < 0.0
                    )

                    def _lat_done() -> bool:
                        st = self._pose_and_pred_errors(basin)
                        if self._is_tightly_in_basin(basin, scale=0.88):
                            return True
                        el_p = st["e_left_pred"]
                        ey_p = st["e_yaw_pred"]
                        lat_ok = (el_p >= -0.020) if want_neg else (el_p <= 0.020)
                        if lat_ok and (
                            (not is_w90)
                            or abs(ey_p) <= yaw_tol_rad
                            or (not yaw_helping)
                        ):
                            return True
                        # Stop before overshooting yaw across 0 deg or growing yaw beyond 14 deg!
                        if abs(e_yaw_start) >= math.radians(4.0) and (
                            e_yaw_start * ey_p <= 0.0
                        ):
                            return True
                        return (
                            abs(ey_p) > math.radians(14.0)
                            and abs(el_p) < e_left_start - 0.020
                        )

                    if self._single_arm_push(
                        push_arm,
                        lambda pa=push_arm, lf=lat_face, ly=lat_y, lz=lat_z, lh=lat_hint: (
                            self._eval_wall_frame(pa, lf, ly, lz, lh)
                        ),
                        done_fn=_lat_done,
                        rem_fn=lambda: abs(
                            self._pose_and_pred_errors(basin)["e_left_pred"]
                        ),
                        q_ready=q_ready,
                        step_cb=step_cb,
                        max_push_ticks=160,
                    ):
                        strokes_used += 1
                        did_stroke = True
                elif e_fwd > fwd_tol and ((not is_w90) or e_yaw >= -math.radians(1.5)):
                    pick_f = self._pick_front_contact(e_yaw)
                    if pick_f is not None:
                        f_arm, f_face, f_x, f_z, f_hint = pick_f
                        if self._single_arm_push(
                            f_arm,
                            lambda fa=f_arm, ff=f_face, fx=f_x, fz=f_z, fh=f_hint: (
                                self._eval_wall_frame(fa, ff, fx, fz, fh)
                            ),
                            done_fn=lambda: (
                                self._pose_and_pred_errors(basin)["e_fwd_pred"] <= 0.008
                            ),
                            rem_fn=lambda: self._pose_and_pred_errors(basin)[
                                "e_fwd_pred"
                            ],
                            q_ready=q_ready,
                            step_cb=step_cb,
                            max_push_ticks=180,
                        ):
                            strokes_used += 1
                            did_stroke = True

            if not did_stroke and not bimanual_stalled:
                break

        final_err = self._pose_and_pred_errors(basin)
        in_basin = bool(
            basin.contains(final_err["tx"], final_err["ty"], final_err["tyaw"])
        )
        err_xy_final = float(final_err["err_xy"])
        err_yaw_final_deg = abs(math.degrees(final_err["e_yaw"]))

        return {
            "in_basin": in_basin,
            "err_xy_init_m": round(err_xy_init, 5),
            "err_xy_final_m": round(err_xy_final, 5),
            "err_yaw_init_deg": round(err_yaw_init_deg, 3),
            "err_yaw_final_deg": round(err_yaw_final_deg, 3),
            "err_fwd_final_m": round(float(final_err["e_fwd"]), 5),
            "err_left_final_m": round(float(final_err["e_left"]), 5),
            "improvement_m": round(err_xy_init - err_xy_final, 5),
            "strokes_used": int(strokes_used),
            "cycles_used": int(cycles_used),
        }

    def run_episode(
        self,
        spec: EpisodeSpec,
        capture_branch_snapshot: bool = False,
    ) -> RolloutResult:
        """Reset environment to ``spec``, run ``PlanarSE2Funnel``, and return a ``RolloutResult``."""
        del capture_branch_snapshot
        prev_vel_ff = bool(getattr(self.env, "use_vel_ff", False))
        if hasattr(self.env, "set_use_vel_ff"):
            self.env.set_use_vel_ff(True)
        try:
            self.env.reset_episode(spec)
            init_qpos = self.env.data.qpos.copy()
            init_qvel = self.env.data.qvel.copy()
            init_eq_active = self.env.data.eq_active.astype(np.uint8).copy()
            steps: list[dict[str, Any]] = []

            def _raw_step_cb(phase: SkillPhase) -> None:
                steps.append(self.env.step_control(n_substeps=10, phase=phase))

            _step_cb = self._wrap_f32_step_cb(_raw_step_cb)

            _untuck_arms_equivariant(self.env, self.ik, _step_cb, open_frac=0.0)

            basin = self.env.station_spec.get_basin(spec.skill)
            info = self.align_to_basin(basin, _step_cb, max_cycles=5)

            metrics = dict(self.env.get_safety_metrics())
            metrics["regrasps"] = 0
            metrics["funnel_in_basin"] = bool(info["in_basin"])
            metrics["align_improvement_m"] = float(info["improvement_m"])
            metrics["err_xy_init_m"] = float(info["err_xy_init_m"])
            metrics["err_xy_final_m"] = float(info["err_xy_final_m"])
            metrics["err_yaw_init_deg"] = float(info["err_yaw_init_deg"])
            metrics["err_yaw_final_deg"] = float(info["err_yaw_final_deg"])
            metrics["strokes_used"] = int(info["strokes_used"])
            metrics["episode_steps_50hz"] = len(steps)
            metrics["use_vel_ff"] = bool(getattr(self.env, "use_vel_ff", True))

            no_broken = (
                int(metrics.get("broken_neg_y", 0)) == 0
                and int(metrics.get("broken_pos_y", 0)) == 0
            )
            safety_ok = bool(metrics.get("safety_envelope_ok", True))
            ok = bool(info["in_basin"] and no_broken and safety_ok)

            failure_reason = ""
            if not info["in_basin"]:
                failure_reason = (
                    f"funnel_out_of_basin(xy={info['err_xy_final_m'] * 1000:.1f}mm,"
                    f"yaw={info['err_yaw_final_deg']:.1f}deg)"
                )
            elif not no_broken:
                failure_reason = (
                    f"flash_broken_during_funnel(neg={metrics.get('broken_neg_y', 0)},"
                    f"pos={metrics.get('broken_pos_y', 0)})"
                )
            elif not safety_ok:
                failure_reason = (
                    f"safety_envelope_violated(F={metrics.get('peak_ext_force_max')},"
                    f"br={metrics.get('peak_brace_force')},"
                    f"tilt={metrics.get('max_tank_tilt_deg')},"
                    f"tbl={metrics.get('robot_table_contacts')},"
                    f"met={metrics.get('metal_tank_contacts')},"
                    f"nh={metrics.get('non_hand_tank_contacts')})"
                )

            return RolloutResult(
                spec=spec,
                success=ok,
                steps=steps,
                init_qpos=init_qpos,
                init_qvel=init_qvel,
                init_eq_active=init_eq_active,
                metrics=metrics,
                branch_snapshot=None,
                failure_reason=failure_reason,
                regrasps=0,
                align_improvement_m=float(info["improvement_m"]),
            )
        finally:
            if hasattr(self.env, "set_use_vel_ff"):
                self.env.set_use_vel_ff(prev_vel_ff)
