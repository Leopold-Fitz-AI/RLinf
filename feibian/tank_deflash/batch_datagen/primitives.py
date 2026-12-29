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

"""First-principles closed-loop bimanual deflashing primitives and skill executor.

Implements:
  - ``BimanualBrace``: pose-adaptive silicone-pad normal-force & shear-damping brace.
  - ``CrackTipPeel``: live Frenet-frame dual-jaw straddle clamp, smooth C0-continuous
    force-capped velocity-admittance peel, automatic re-grasp, and recovery handling.
  - ``TankSlideAlign``: closed-loop silicone-pad sidewall push/pull alignment.
  - ``SkillExecutor``: unified runner for all 5 ``SkillKind``s with snapshot branching.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import mujoco
import numpy as np

from .config import (
    CHAINED_FLASH_PULL_SKILLS,
    FLASH_PULL_ALIGN_SKILLS,
    TANK_HARD_ZONES,
    EpisodeSpec,
    QualityGateSpec,
    RecoveryKind,
    SkillKind,
    SkillPhase,
    StationKind,
)
from .ik_solver import (
    BEVEL_BRACE_PITCH_RAD,
    SILICONE_BEVEL_OFFSET_IN_TCP,
    UPRIGHT_ERGO_SEED,
    GuardedDiffIK,
    human_forehand_clamp_orientation,
    pad_brace_orientation,
    rotmat_to_rotvec,
    tool_rot,
)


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


def _ext_wrench_world(env: Any, arm: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(force_world_3, torque_site_3)`` from gravity-free canonical F/T."""
    w = np.asarray(env.read_canonical_ft_wrench(arm), dtype=np.float64)
    _, r_ft = env.get_site_pose(env.ft_site_id[arm])
    f_world = r_ft @ w[:3]
    return f_world, w[3:6]


def _format_safety_envelope_failure(
    metrics: dict[str, Any],
    skill: SkillKind | None = None,
) -> str:
    """Summarize which safety metrics exceeded limits when ``safety_envelope_ok`` is False."""
    gate = QualityGateSpec()
    violations: list[str] = []
    peak_ext = float(metrics.get("peak_ext_force_max", 0.0) or 0.0)
    if peak_ext > gate.max_single_arm_ext_force_n:
        violations.append(f"peak_ext={peak_ext:.1f}N")
    peak_brace = float(metrics.get("peak_brace_force", 0.0) or 0.0)
    if peak_brace > gate.max_brace_force_n:
        violations.append(f"peak_brace={peak_brace:.1f}N")
    wrist_tau = max(
        float(metrics.get("peak_wrist_j4_j6_torque_nm", 0.0) or 0.0),
        float(metrics.get("peak_wrist_torque_nm", 0.0) or 0.0),
    )
    wrist_cap = (
        gate.max_flash_pull_wrist_torque_nm
        if skill in FLASH_PULL_ALIGN_SKILLS
        else gate.max_wrist_torque_nm
    )
    if wrist_tau > wrist_cap:
        violations.append(f"wrist_j4_j6={wrist_tau:.1f}Nm")
    tilt_deg = float(metrics.get("max_tank_tilt_deg", 0.0) or 0.0)
    if tilt_deg > gate.max_tank_tilt_deg:
        violations.append(f"tilt={tilt_deg:.2f}deg")
    raw_cam = metrics.get("camera_flash_peak_n", 0.0)
    if isinstance(raw_cam, dict):
        cam_flash = max((float(v) for v in raw_cam.values()), default=0.0)
    else:
        cam_flash = float(raw_cam or 0.0)
    if cam_flash > gate.max_camera_flash_peak_n:
        violations.append(f"cam_flash={cam_flash:.1f}N")
    if skill in FLASH_PULL_ALIGN_SKILLS:
        rt_cnt = int(metrics.get("robot_tank_contacts", 0) or 0)
        if rt_cnt > gate.max_flash_pull_robot_tank_contacts:
            violations.append(f"robot_tank={rt_cnt}")
        cam_all = float(metrics.get("camera_all_peak_max_n", 0.0) or 0.0)
        if cam_all > gate.max_flash_pull_camera_peak_n:
            violations.append(f"cam_all={cam_all:.2f}N")
        dmg_key = (
            "max_norm_seam_damage_neg_y"
            if skill == SkillKind.FLASH_PULL_SOUTH_ALIGN
            else "max_norm_seam_damage_pos_y"
        )
        seam_dmg = float(metrics.get(dmg_key, 0.0) or 0.0)
        if seam_dmg >= gate.max_flash_pull_norm_seam_damage:
            violations.append(f"seam_dmg={seam_dmg:.3f}")
        if (
            not bool(metrics.get("tank_supported_on_table", True))
            or int(metrics.get("tank_unsupported_steps", 0) or 0) > 0
        ):
            violations.append("tank_unsupp")
    elif skill in CHAINED_FLASH_PULL_SKILLS:
        align_rt = int(metrics.get("align_phase_robot_tank_contacts", 0) or 0)
        if align_rt > gate.max_flash_pull_robot_tank_contacts:
            violations.append(f"align_robot_tank={align_rt}")
        align_cam = float(metrics.get("align_phase_camera_all_peak_max_n", 0.0) or 0.0)
        if align_cam > gate.max_flash_pull_camera_peak_n:
            violations.append(f"align_cam_all={align_cam:.2f}N")
    for key, label, limit in (
        ("robot_table_contacts", "tbl", gate.max_robot_table_contacts),
        ("robot_conveyor_contacts", "conv", gate.max_robot_conveyor_contacts),
        ("robot_plc_contacts", "plc", gate.max_robot_plc_contacts),
        ("robot_self_contacts", "self", gate.max_robot_self_contacts),
        ("metal_tank_contacts", "met", gate.max_metal_tank_contacts),
        ("non_hand_tank_contacts", "nh", gate.max_non_hand_tank_contacts),
    ):
        cnt = int(metrics.get(key, 0) or 0)
        if cnt > limit:
            violations.append(f"{label}={cnt}")
    hz_tot = float(metrics.get("hard_zone_brace_total_fn_n", 0.0) or 0.0)
    hz_ratio = float(metrics.get("hard_zone_brace_fn_ratio", 1.0))
    if (
        gate.require_hard_zone_brace
        and hz_tot > 0.0
        and hz_ratio < gate.min_hard_zone_brace_fn_ratio
    ):
        violations.append(f"hard_zone_fn={hz_ratio:.3f}")
    if not violations:
        violations.append("unknown")
    return f"safety_envelope_violated({','.join(violations)})"


def _move_cartesian_guarded(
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
    max_speed_mps: float = 0.45,
    max_w_rps: float = 2.6,
    pos_tol_m: float = 0.012,
    rot_tol_rad: float = 0.14,
    max_steps: int = 75,
    max_dq_rad: float = 0.065,
    allow_tank_contact: bool = False,
    safe_margin: float = 0.016,
    stop_on_force_n: float | None = None,
    brace_hold_cb: Callable[[], Any] | None = None,
    hold_other_arm_q: np.ndarray | None = None,
) -> np.ndarray:
    """Closed-loop clearance-guarded Cartesian servo (never swings blindly in joint space).

    Computes position/orientation error against the FK pose of ``q_cmd`` (zero-lag
    reference) rather than lagged live ``qpos`` so MIT_PHASE4 impedance tracking
    converges monotonically with zero integrator-windup overshoot.
    """
    import mujoco

    site_id = env.tcp_site_id[arm] if site_kind == "tcp" else env.pad_site_id[arm]
    other = "R" if arm == "L" else "L"
    tgt_p = np.asarray(target_pos, dtype=np.float64)
    q_cmd = env.get_arm_qpos(arm).copy()
    d_sc = ik._scratch
    qadr = ik.arm_qpos_idx[arm]
    err_int = np.zeros(3, dtype=np.float64)

    for _ in range(max_steps):
        # Evaluate reference pose at q_cmd (zero-lag) and live pose for convergence check.
        d_sc.qpos[:] = env.data.qpos
        d_sc.qpos[qadr] = q_cmd
        mujoco.mj_kinematics(env.model, d_sc)
        p_ref = d_sc.site_xpos[site_id].copy()
        r_ref = d_sc.site_xmat[site_id].reshape(3, 3).copy()

        p_live, r_live = env.get_site_pose(site_id)
        d_p_live = float(np.linalg.norm(tgt_p - p_live))
        if target_rot is not None:
            d_r_live = float(np.linalg.norm(rotmat_to_rotvec(target_rot @ r_live.T)))
        else:
            d_r_live = 0.0

        if d_p_live <= pos_tol_m and d_r_live <= rot_tol_rad:
            break

        # Pure upward (+Z) integral trim cancels MIT_PHASE4 static gravity droop
        # without ever driving horizontal (X/Y) push into the tank or downward (-Z)
        # overshoot into table_top during vertical descents.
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

        # Smooth proportional Cartesian velocity capped at max_speed_mps (no windup).
        if d_p > 0.002:
            v_mag = min(max_speed_mps, 6.0 * d_p)
            v_cmd = (err_p / d_p) * v_mag
        else:
            v_cmd = np.zeros(3, dtype=np.float64)
        if rv is not None and d_r > 0.005:
            w_mag = min(max_w_rps, 3.8 * d_r)
            w_cmd = (rv / d_r) * w_mag
        else:
            w_cmd = None

        q_cmd = ik.step_differential_ik(
            arm,
            v_cmd,
            w_cmd,
            site_kind=site_kind,
            dt=0.02,
            max_dq_rad=max_dq_rad,
            check_clearance=True,
            allow_tank_contact=allow_tank_contact,
            q_cur=q_cmd,
            rot_weight=0.25 if d_p > 0.12 else 0.35,
            safe_margin=safe_margin,
        )
        env.command_arm(arm, q_cmd)
        env.command_gripper(arm, open_frac)
        if brace_hold_cb is not None:
            brace_hold_cb()
        elif hold_other_arm_q is not None:
            env.command_arm(other, hold_other_arm_q)
        step_cb(phase)

        if stop_on_force_n is not None:
            f_w, _ = _ext_wrench_world(env, arm)
            if float(np.linalg.norm(f_w)) >= stop_on_force_n:
                break

    return q_cmd


def _untuck_arms_to_ready(
    env: Any,
    ik: GuardedDiffIK,
    step_cb: Callable[[SkillPhase], None],
) -> None:
    """Guaranteed 0-contact unfold from ``DATA_COLLECT_POSE_LEFT`` into upright ergonomic ready pose.

    Targets ``UPRIGHT_ERGO_SEED`` directly when the straight-line path from the current
    posture is strictly collision-free (>= 45 mm clearance and same wrist branch, giving
    < 1 mm IK error and < 5 deg wrist motion from ``DATA_COLLECT_POSE_LEFT``). Otherwise
    solves full 6-DOF clearance-guarded IK without overwriting solved wrist joints.
    """
    th = float(env.station_spec.table_height_m)
    base_pos, u_fwd, u_left, u_up = env.get_base_frame()
    q_start = {s: env.get_arm_qpos(s).copy() for s in ("L", "R")}
    p_hi = {
        "L": base_pos + 0.34 * u_fwd + 0.24 * u_left,
        "R": base_pos + 0.34 * u_fwd - 0.24 * u_left,
    }
    p_hi["L"][2] = th + 0.44
    p_hi["R"][2] = th + 0.44

    d_sc = ik._scratch
    wps_arm: dict[str, list[np.ndarray]] = {}
    for s in ("L", "R"):
        lo, hi = ik.arm_limits[s]
        qh = q_start[s]
        q_upright = np.clip(UPRIGHT_ERGO_SEED[s], lo, hi).copy()

        def _score_seg(seg_wps: list[np.ndarray]) -> float:
            mc = 1.0
            prev = qh
            for wp in seg_wps:
                for a in (0.2, 0.4, 0.6, 0.8, 1.0):
                    d_sc.qpos[:] = env.data.qpos
                    d_sc.qpos[ik.arm_qpos_idx[s]] = prev + (wp - prev) * a
                    mujoco.mj_kinematics(env.model, d_sc)
                    c = ik.min_clearance(d_sc, s, allow_tank_contact=False)
                    if c < mc:
                        mc = c
                prev = wp
            return mc

        # Fast-path: when already in DATA_COLLECT_POSE_LEFT wrist branch with >= 45 mm
        # direct clearance, unfold smoothly to UPRIGHT_ERGO_SEED with zero branch jump!
        direct_upright_c = _score_seg([q_upright])
        if abs(float(qh[4] - q_upright[4])) < 1.2 and direct_upright_c >= 0.045:
            wps_arm[s] = [q_upright]
            continue

        # General fallback (e.g. crouched 77 cm station): solve full 6-DOF IK to high ready
        # pose with outward C2b orientation; NEVER overwrite wrist joints post-IK.
        rot_ready = human_forehand_clamp_orientation(
            s,
            u_fwd - 0.15 * u_up,
            u_up,
            pitch_into_sheet_rad=0.0,
            robot_fwd=u_fwd,
            robot_left=u_left,
        )
        res = ik.solve_arm_ik(
            s,
            p_hi[s],
            rot_ready,
            site_kind="tcp",
            q_init=qh,
            q_ref_bias=q_upright,
            rot_weight=0.30,
            max_iters=40,
            pos_tol_m=0.002,
            check_clearance=True,
            safe_margin=0.025,
            allow_reseed=True,
        )
        q_tgt = res.q.copy() if res.pos_err_m <= 0.015 else q_upright

        best_wps = [q_tgt]
        best_c = _score_seg(best_wps)
        if best_c < 0.045:
            sgn = 1.0 if s == "L" else -1.0
            for q0 in (1.7 * sgn, 1.3 * sgn, 0.9 * sgn):
                for q1 in (-1.35, -1.10, -1.50):
                    for q2 in (0.4 * sgn, 0.0):
                        for q3 in (-1.40, -1.15):
                            qm = np.clip(
                                np.array(
                                    [
                                        q0,
                                        q1,
                                        q2,
                                        q3,
                                        0.5 * (qh[4] + q_tgt[4]),
                                        0.5 * (qh[5] + q_tgt[5]),
                                        0.5 * (qh[6] + q_tgt[6]),
                                    ],
                                    dtype=np.float64,
                                ),
                                lo,
                                hi,
                            )
                            c = _score_seg([qm, q_tgt])
                            if c > best_c:
                                best_c = c
                                best_wps = [qm, q_tgt]
                                if best_c >= 0.080:
                                    break
                        if best_c >= 0.080:
                            break
                    if best_c >= 0.080:
                        break
                if best_c >= 0.080:
                    break
        wps_arm[s] = best_wps

    # Synchronize both arms across 1 or 2 waypoint stages so L and R unfold smoothly together.
    n_stages = max(len(wps_arm["L"]), len(wps_arm["R"]))
    for s in ("L", "R"):
        if len(wps_arm[s]) < n_stages:
            wps_arm[s] = [0.5 * (q_start[s] + wps_arm[s][0]), wps_arm[s][0]]

    q_prev = {s: q_start[s].copy() for s in ("L", "R")}
    for st_idx in range(n_stages):
        q_next_wp = {s: wps_arm[s][st_idx] for s in ("L", "R")}
        max_dq = max(
            float(np.max(np.abs(q_next_wp[s] - q_prev[s]))) for s in ("L", "R")
        )
        n_steps = max(24, int(math.ceil(max_dq / 0.032)))
        for k in range(1, n_steps + 1):
            a = _q5(k / float(n_steps))
            for s in ("L", "R"):
                qk = q_prev[s] + (q_next_wp[s] - q_prev[s]) * a
                env.command_arm(s, qk)
                env.command_gripper(s, 1.0)
            step_cb(SkillPhase.APPROACH)
        q_prev = {s: q_next_wp[s].copy() for s in ("L", "R")}
    for k_set in range(45):
        for s in ("L", "R"):
            env.command_arm(s, q_prev[s])
            env.command_gripper(s, 1.0)
        step_cb(SkillPhase.APPROACH)
        if (
            k_set >= 4
            and max(
                float(np.max(np.abs(env.get_arm_qpos(s) - q_prev[s])))
                for s in ("L", "R")
            )
            < 0.0012
        ):
            break


def _safe_move_joint_guarded(
    env: Any,
    ik: GuardedDiffIK,
    arm: str,
    q_target: np.ndarray,
    open_frac: float,
    phase: SkillPhase,
    step_cb: Callable[[SkillPhase], None],
    *,
    max_step_rad: float = 0.055,
    allow_tank_contact: bool = False,
    avoid_flash_zone: bool = True,
    brace_hold_cb: Callable[[], Any] | None = None,
    hold_other_arm_q: np.ndarray | None = None,
) -> np.ndarray:
    """Move ``arm`` to ``q_target`` along the highest-clearance scratch-verified joint path.

    Evaluates direct, 1-midpoint, and 2-stage (arm-lift -> wrist-flip -> target)
    trajectories on ``ik._scratch`` (<2 ms) and tracks purely via ``q_cmd`` so
    open-loop VLA tape replay is bit-exact (<1 mm RMSE) and external contacts stay 0 N.
    """
    import mujoco

    other = "R" if arm == "L" else "L"
    qh = env.get_arm_qpos(arm).copy()
    q_tgt = np.asarray(q_target, dtype=np.float64).copy()
    d = ik._scratch
    th = float(env.station_spec.table_height_m)
    base_pos, u_fwd, u_left, _ = env.get_base_frame()
    u_right = -u_left
    lo, hi = ik.arm_limits[arm]

    def _score_path(wps: list[np.ndarray]) -> float:
        mc = 1.0
        prev = qh
        for wp in wps:
            for a in (0.10, 0.22, 0.35, 0.48, 0.60, 0.72, 0.84, 0.94, 1.0):
                d.qpos[:] = env.data.qpos
                d.qpos[ik.arm_qpos_idx[arm]] = prev + (wp - prev) * a
                mujoco.mj_kinematics(env.model, d)
                c = ik.min_clearance(d, arm, allow_tank_contact=allow_tank_contact)
                if avoid_flash_zone:
                    tp = d.site_xpos[env.tcp_site_id[arm]]
                    if float(np.dot(tp - base_pos, u_fwd)) > 0.28 and tp[2] < th + 0.24:
                        c = min(c, float(tp[2]) - (th + 0.24))
                if c < mc:
                    mc = c
            prev = wp
        return mc

    best_wps = [q_tgt]
    best_c = _score_path(best_wps)

    if best_c < 0.025:
        p_sh = env.data.xpos[ik.shoulder_body_id[arm]].copy()
        s_sign = -1.0 if arm == "L" else 1.0
        # 2-stage lift-arm -> flip-wrist -> target candidates (forward-low to stay below head_pitch_link
        # plus high-open-air fallbacks).
        for d_right, d_fwd, dz in (
            (0.14 * s_sign, 0.50, 0.34),
            (0.20 * s_sign, 0.46, 0.36),
            (0.08 * s_sign, 0.52, 0.38),
            (0.10 * s_sign, 0.34, 0.46),
            (0.14 * s_sign, 0.44, 0.44),
            (0.05 * s_sign, 0.28, 0.50),
            (0.16 * s_sign, 0.30, 0.40),
        ):
            p_hi = p_sh + d_right * u_right + d_fwd * u_fwd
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
            for cand in ([qa, qb, q_tgt], [qb, q_tgt], [q_neu, q_tgt]):
                c = _score_path(cand)
                if c > best_c:
                    best_c = c
                    best_wps = cand
                    if best_c >= 0.035:
                        break
            if best_c >= 0.035:
                break

        # Also check 1-midpoint ergonomic unfolded candidates if still tight.
        if best_c < 0.025:
            for sp in (-0.7 * s_sign, -0.3 * s_sign, 0.3 * s_sign):
                for sr in (-1.35, -1.00):
                    qm = np.clip(0.5 * (qh + q_tgt), lo, hi)
                    qm[0] = float(np.clip(sp, lo[0], hi[0]))
                    qm[1] = float(np.clip(sr, lo[1], hi[1]))
                    qm[3] = float(np.clip(-1.25, lo[3], hi[3]))
                    c = _score_path([qm, q_tgt])
                    if c > best_c:
                        best_c = c
                        best_wps = [qm, q_tgt]

    q_prev = qh.copy()
    for wp in best_wps:
        qs = q_prev.copy()
        delta = wp - qs
        n_steps = max(
            12,
            int(
                math.ceil(float(np.max(np.abs(delta))) / max(max_step_rad * 0.85, 1e-3))
            ),
        )
        for k in range(1, n_steps + 1):
            qk = qs + delta * _q5(k / float(n_steps))
            env.command_arm(arm, qk)
            env.command_gripper(arm, open_frac)
            if brace_hold_cb is not None:
                brace_hold_cb()
            elif hold_other_arm_q is not None:
                env.command_arm(other, hold_other_arm_q)
            step_cb(phase)
            q_prev = qk
    # Settle up to 16 ticks (early exit once within 0.020 rad) so MIT_PHASE4 PD tracking
    # converges cleanly after large branch/shoulder moves without momentum overshoot.
    for k_set in range(16):
        env.command_arm(arm, q_tgt)
        env.command_gripper(arm, open_frac)
        if brace_hold_cb is not None:
            brace_hold_cb()
        elif hold_other_arm_q is not None:
            env.command_arm(other, hold_other_arm_q)
        step_cb(phase)
        if k_set >= 4 and float(np.max(np.abs(env.get_arm_qpos(arm) - q_tgt))) < 0.020:
            break
    return q_tgt


def _choose_exposed_lip_frenet(
    env: Any,
    flash_side: str,
    from_end: str,
    col_offset: int = 0,
) -> dict[str, Any]:
    """Return crack-tip Frenet frame with outer-lip grasp point shifted to the most exposed corner.

    At peel initiation on both ``neg_y`` (col 24) and ``pos_y`` (col 20), the terminal
    side-wing column sits 20-30 cm behind the protruding front apron corner. Searching
    up to 4 columns inward from the crack tip (keeping clamp-to-tip span <= 0.25 m)
    picks the front-most exposed lip facing the robot so the open jaws never collide
    with protruding apron rows on approach.
    """
    base = env.get_crack_tip_frenet(
        flash_side, from_end=from_end, col_offset=col_offset
    )
    task = getattr(env, "task", None)
    if task is None or flash_side not in getattr(task, "flex_sides", {}):
        return base

    fmeta = task.flex_sides[flash_side]
    nu, nv = int(fmeta["nu"]), int(fmeta["nv"])
    verts = task.flex_vertices_world(flash_side).reshape(nv, nu, 3)
    tip_col = int(base["col"])
    p_tip = np.asarray(base["pos_3"], dtype=np.float64)

    # Live robot base forward direction in world frame (equivariant across South & West).
    base_pos, robot_fwd, _, _ = env.get_base_frame()
    p_base = np.array(
        [float(base_pos[0]), float(base_pos[1]), env.station_spec.table_height_m],
        dtype=np.float64,
    )

    # Search nearby columns toward the remaining seam (staying close to the active crack tip).
    # For neg_y, interior nodes carry 2.5x shielding so staying within delta <= 1 of tip_col
    # concentrates load directly on the crack tip; pos_y relief band tolerates delta <= 6.
    step_in = -1 if from_end == "pos_x" else 1
    best_col = int(base.get("grasp_col", tip_col))
    best_score = -1e9
    max_delta = 7 if flash_side == "pos_y" else 2
    for delta in range(0, max_delta):
        c = int(np.clip(tip_col + step_in * delta + int(col_offset), 0, nu - 1))
        p_l = verts[nv - 1, c]
        p_s = verts[0, c]
        out_vec = p_l - p_s
        out_len = float(np.linalg.norm(out_vec))
        span = float(np.linalg.norm(p_l - p_tip))
        if out_len < 0.09 or span > 0.25:
            continue
        # Score: favor lips close to robot front, facing robot, with wide graspable margin.
        out_dir = out_vec / max(out_len, 1e-9)
        frontness = -float(np.dot(p_l - p_base, robot_fwd))
        facing = -float(np.dot(out_dir, robot_fwd))
        score = frontness + 0.22 * facing + 0.15 * min(out_len, 0.22)
        if score > best_score:
            best_score = score
            best_col = c

    p_lip = verts[nv - 1, best_col].copy()
    p_seam_c = verts[0, best_col].copy()
    n_out = _normalize(p_lip - p_seam_c, np.asarray(base["n_out"], dtype=np.float64))
    c_lo = max(0, best_col - 1)
    c_hi = min(nu - 1, best_col + 1)
    lip_tan = verts[nv - 1, c_hi] - verts[nv - 1, c_lo]
    n_sheet = _normalize(
        np.cross(lip_tan, n_out), np.asarray(base["n_sheet"], dtype=np.float64)
    )
    if n_sheet[2] < 0.0:
        n_sheet = -n_sheet

    out = dict(base)
    out["grasp_col"] = best_col
    out["lip_pos_3"] = p_lip
    out["n_out"] = n_out
    out["n_sheet"] = n_sheet
    return out


@dataclass
class RolloutResult:
    """Complete Pass-1 rollout telemetry, metrics, and optional branch snapshot."""

    spec: EpisodeSpec
    success: bool
    steps: list[dict[str, Any]]
    init_qpos: np.ndarray
    init_qvel: np.ndarray
    init_eq_active: np.ndarray
    metrics: dict[str, Any]
    branch_snapshot: dict[str, Any] | None = None
    failure_reason: str = ""
    regrasps: int = 0
    align_improvement_m: float = 0.0


_SILICONE_BACK_OFFSET_IN_TCP = np.array([-0.0433, 0.0, -0.0353], dtype=np.float64)


class BimanualBrace:
    """Unified dual-arm coupled Jacobian-transpose impedance brace for L and R arms.

    Works identically on both ``L`` and ``R`` arms and in both ``MIT_PHASE4`` and
    ``POSITION_FF`` control modes:
      1. Uses live MuJoCo collision-hull raycasts (``env.raycast_tank_surface``) for
         exact surface Z and outward normal (never visual meshes).
      2. Supports both human open-jaw silicone-back press (``press_mode="silicone_back"``,
         ``open_frac=1.0``, C2b camera UP) and closed-jaw flat-pad press
         (``press_mode="flat_pad"``, ``jaw_lift_rad in [0.00, 0.06]``).
      3. Uses Jacobian-transpose normal + tangential anti-slip preload
         (``q_cmd = q_contact + Kp^-1 J^T F_des``) with live tank-frame tracking, up to
         15 N tangential shear counter, and strict ``j4/j5/j6 <= 16 Nm`` wrist clamping.
      4. Implements peel-to-brace snap-unload feedforward: immediately sheds 12 N of
         normal preload for 4-6 ticks (~0.10 s) whenever ``active_welds`` drops or
         ``dF_peel/dt < -200 N/s`` so rebound peaks stay ``<= 45 N`` and tilt ``<= 2.0 deg``.
    """

    def __init__(self, env: Any, ik: GuardedDiffIK) -> None:
        self.env = env
        self.ik = ik
        self.active: bool = False
        self.arm: str = "L"
        self.flash_side: str = "neg_y"
        self.press_mode: str = "flat_pad"
        self.site_kind: str = "pad"
        self.jaw_lift_rad: float = 0.02
        self.bevel_pitch_rad: float = BEVEL_BRACE_PITCH_RAD
        self.anchor_pos: np.ndarray = np.zeros(3, dtype=np.float64)
        self.normal: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.rot_target: np.ndarray = np.eye(3, dtype=np.float64)
        self.target_force_n: float = 34.0
        self.max_force_n: float = 42.0
        self.max_shear_n: float = 15.0
        self.max_wrist_torque_nm: float = 16.0
        self.snap_shed_n: float = 12.0
        self.snap_shed_ticks: int = 5
        self.q_cmd: np.ndarray = np.zeros(7, dtype=np.float64)
        self.grip_open_frac: float = 0.0
        self._last_reposition_time: float = -1e9
        # Coupled impedance & snap-unload runtime state
        self._contact_q: np.ndarray | None = None
        self._wrist_lock_q: np.ndarray | None = None
        self._anchor_local_3: np.ndarray | None = None
        self._normal_local_3: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._tank_xy0: np.ndarray | None = None
        self._force_cmd_n: float = 0.0
        self._prev_active_welds: int | None = None
        self._prev_caller_welds: int | None = None
        self._prev_peel_force_n: float | None = None
        self._snap_shed_rem: int = 0
        self._snap_shed_cur_n: float = 0.0
        self._pre_cross_q: np.ndarray | None = None
        nv = int(env.model.nv)
        self._jacp_buf = np.zeros((3, nv), dtype=np.float64)
        self._jacr_buf = np.zeros((3, nv), dtype=np.float64)

    def _active_site_id(self, arm: str | None = None) -> int:
        side = self.arm if arm is None else arm
        return int(
            self.env.tcp_site_id[side]
            if self.site_kind == "tcp"
            else self.env.pad_site_id[side]
        )

    def _move_arm_smooth(
        self,
        q_target: np.ndarray,
        phase: SkillPhase,
        step_cb: Callable[[SkillPhase], None],
        max_step_rad: float = 0.045,
        min_steps: int = 8,
        stop_on_force_n: float | None = None,
    ) -> bool:
        """Quintic-interpolated arm joint trajectory with optional force-contact stop."""
        q_start = self.env.get_arm_qpos(self.arm).copy()
        delta = np.asarray(q_target, dtype=np.float64) - q_start
        n_steps = max(
            int(min_steps),
            int(math.ceil(float(np.max(np.abs(delta))) / max(max_step_rad, 1e-3))),
        )
        for k in range(1, n_steps + 1):
            q_k = q_start + delta * _q5(k / float(n_steps))
            self.q_cmd = q_k
            self.env.command_arm(self.arm, q_k)
            self.env.command_gripper(self.arm, self.grip_open_frac)
            step_cb(phase)
            if stop_on_force_n is not None:
                f_w, _ = _ext_wrench_world(self.env, self.arm)
                if float(np.linalg.norm(f_w)) >= stop_on_force_n:
                    return True
        return False

    def _select_brace_target(
        self,
        arm: str,
        flash_side: str,
        crack_pos: np.ndarray,
        peel_lip_pos: np.ndarray | None = None,
        target_local_xy: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Select a raycasted collision-hull brace point well separated from the peel arm."""
        if target_local_xy is not None and hasattr(
            self.env, "raycast_tank_surface_local"
        ):
            hit = self.env.raycast_tank_surface_local(
                float(target_local_xy[0]), float(target_local_xy[1]), normal_out=True
            )
            if hit is not None:
                return hit[0], hit[1], True

        # CAD-registered same-side hard boss zones per (flash_side, arm).
        if flash_side == "neg_y":
            cands = (
                (TANK_HARD_ZONES["long_X_B"].safe_center_xy, (0.102, -0.368))
                if arm == "L"
                else (TANK_HARD_ZONES["long_X_A"].safe_center_xy, (-0.140, -0.266))
            )
        else:
            cands = (
                ((-0.168, 0.406), TANK_HARD_ZONES["short_X_B"].safe_center_xy)
                if arm == "L"
                else (TANK_HARD_ZONES["short_X_A"].safe_center_xy, (0.090, 0.258))
            )

        if hasattr(self.env, "raycast_tank_surface_local"):
            p_sh = self.env.data.xpos[self.ik.shoulder_body_id[arm]]
            for lx, ly in cands:
                hit = self.env.raycast_tank_surface_local(lx, ly, normal_out=True)
                if hit is None:
                    continue
                p_w, n_w = hit
                if float(np.linalg.norm(p_w - p_sh)) > 0.82:
                    continue
                if (
                    peel_lip_pos is not None
                    and float(np.linalg.norm(p_w[:2] - peel_lip_pos[:2])) < 0.18
                ):
                    continue
                return p_w, n_w, True

        bt = self.env.get_brace_target(
            flash_side, np.asarray(crack_pos, dtype=np.float64)
        )
        if not bt.get("valid", False):
            return np.zeros(3), np.array([0.0, 0.0, 1.0]), False
        p_tgt = np.asarray(bt["pos_3"], dtype=np.float64)
        n_surf = _normalize(bt["normal_3"], np.array([0.0, 0.0, 1.0]))
        if hasattr(self.env, "raycast_tank_surface"):
            hit = self.env.raycast_tank_surface(
                (float(p_tgt[0]), float(p_tgt[1])), normal_out=True
            )
            if hit is not None:
                p_tgt, n_surf = hit
        return p_tgt, n_surf, True

    def _solve_nearest_j4_brace_ik(
        self,
        arm: str,
        p_target: np.ndarray,
        rot_tgt: np.ndarray,
        site_kind: str,
    ) -> Any:
        """Solve collision-free brace hover IK preferring the smallest ``|j4 - q_cur[4]|`` branch."""
        q_cur = self.env.get_arm_qpos(arm).copy()
        lo, hi = self.ik.arm_limits[arm]
        cands: list[np.ndarray] = [q_cur]
        for dj4 in (0.4, -0.4, 0.9, -0.9, 1.5, -1.5):
            qc = q_cur.copy()
            qc[4] = float(np.clip(q_cur[4] + dj4, lo[4], hi[4]))
            cands.append(qc)
        q_hum = q_cur.copy()
        q_hum[4] = float(np.clip(-1.63 if arm == "L" else 1.57, lo[4], hi[4]))
        cands.append(q_hum)
        for ws in self.ik._alt_wrist_seeds[arm]:
            cands.append(ws.copy())

        best_path_ok = None
        best_path_ok_key = (1e9, 1e9)
        best_feasible = None
        best_feasible_key = (1e9, 1e9)
        best_any = None
        best_any_key = (1e9, 1e9)
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx[arm]
        for seed in cands:
            res = self.ik.solve_arm_ik(
                arm,
                p_target,
                rot_tgt,
                site_kind=site_kind,
                q_init=seed,
                q_ref_bias=seed,
                rot_weight=0.40,
                max_iters=32,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.018,
                allow_reseed=False,
            )
            dj4_abs = abs(float(res.q[4] - q_cur[4]))
            err_score = float(res.pos_err_m) + 0.08 * float(res.rot_err_rad)
            # Check endpoint torso/head clearance AND direct transit clearance from q_cur.
            d_sc.qpos[:] = self.env.data.qpos
            d_sc.qpos[qadr] = res.q
            mujoco.mj_kinematics(self.env.model, d_sc)
            _, det_end, *_ = self.ik.clearance_breakdown(
                d_sc, arm, allow_tank_contact=False
            )
            d_torso_end = float(det_end["d_torso"])
            path_clr = float(res.min_clearance_m)
            for a in (0.20, 0.40, 0.60, 0.80):
                d_sc.qpos[:] = self.env.data.qpos
                d_sc.qpos[qadr] = q_cur + (res.q - q_cur) * a
                mujoco.mj_kinematics(self.env.model, d_sc)
                c_a = float(self.ik.min_clearance(d_sc, arm, allow_tank_contact=False))
                if c_a < path_clr:
                    path_clr = c_a
            is_ok = (
                res.pos_err_m <= 0.015
                and res.rot_err_rad <= 0.22
                and res.min_clearance_m >= 0.014
                and d_torso_end >= 0.022
            )
            if is_ok and path_clr >= 0.014:
                key = (dj4_abs, err_score)
                if key < best_path_ok_key:
                    best_path_ok_key = key
                    best_path_ok = res
            elif is_ok:
                key = (dj4_abs, err_score)
                if key < best_feasible_key:
                    best_feasible_key = key
                    best_feasible = res
            else:
                key_any = (
                    err_score
                    + (0.05 if res.min_clearance_m < 0.008 else 0.0)
                    + (0.08 if d_torso_end < 0.015 else 0.0),
                    dj4_abs,
                )
                if key_any < best_any_key:
                    best_any_key = key_any
                    best_any = res
        if best_path_ok is not None:
            return best_path_ok
        return best_feasible if best_feasible is not None else best_any

    def engage(
        self,
        arm: str,
        flash_side: str,
        crack_pos: np.ndarray,
        target_force_n: float,
        step_cb: Callable[[SkillPhase], None],
        hold_other_arm_q: np.ndarray | None = None,
        peel_lip_pos: np.ndarray | None = None,
        *,
        target_local_xy: tuple[float, float] | None = None,
        press_mode: str = "flat_pad",
        jaw_lift_rad: float = 0.02,
        bevel_pitch_rad: float = BEVEL_BRACE_PITCH_RAD,
        forward_hint: np.ndarray | None = None,
    ) -> bool:
        """Approach raycasted tank brace zone via high-air transit and ramp impedance preload."""
        if press_mode not in (
            "flat_pad",
            "silicone_back",
            "bevel_closed",
            "bevel_open",
        ):
            raise ValueError(
                "Expected press_mode in ('flat_pad', 'silicone_back', 'bevel_closed', 'bevel_open'), "
                f"got {press_mode!r}"
            )
        self.arm = arm
        self.flash_side = flash_side
        self.press_mode = press_mode
        self.target_force_n = float(np.clip(target_force_n, 18.0, 40.0))
        self.jaw_lift_rad = float(np.clip(jaw_lift_rad, 0.00, 0.06))
        self.bevel_pitch_rad = float(bevel_pitch_rad)
        other = "R" if arm == "L" else "L"

        p_surf, n_surf, valid = self._select_brace_target(
            arm,
            flash_side,
            crack_pos,
            peel_lip_pos=peel_lip_pos,
            target_local_xy=target_local_xy,
        )
        if not valid:
            self.active = False
            return False

        if press_mode in ("bevel_closed", "bevel_open"):
            self.site_kind = "tcp"
            self.grip_open_frac = 0.0 if press_mode == "bevel_closed" else 1.0
            rot_tgt = self.ik.bevel_brace_orientation(
                n_surf,
                arm,
                forward_hint=forward_hint,
                pitch_rad=self.bevel_pitch_rad,
            )
            p_site_tgt = p_surf - rot_tgt @ SILICONE_BEVEL_OFFSET_IN_TCP
        elif press_mode == "silicone_back":
            self.site_kind = "tcp"
            self.grip_open_frac = 1.0
            rot_tgt = self.ik.silicone_back_brace_orientation(
                n_surf, arm, forward_hint=forward_hint, pitch_rad=-0.10
            )
            p_site_tgt = p_surf - rot_tgt @ _SILICONE_BACK_OFFSET_IN_TCP
        else:
            self.site_kind = "pad"
            self.grip_open_frac = 0.0
            rot_tgt = self.ik.pad_brace_orientation(
                n_surf, arm, forward_hint=forward_hint, jaw_lift_rad=self.jaw_lift_rad
            )
            p_site_tgt = p_surf.copy()

        # Pre-position gripper to required state before transiting over the tank so jaws never swing near the hull.
        arm_idx = 0 if arm == "L" else 1
        q_pre_grip = self.env.get_arm_qpos(arm).copy()
        for _ in range(14):
            g_now = float(self.env.read_gripper_open_frac()[arm_idx])
            if abs(g_now - self.grip_open_frac) < 0.08:
                break
            self.env.command_arm(arm, q_pre_grip)
            self.env.command_gripper(arm, self.grip_open_frac)
            if hold_other_arm_q is not None:
                self.env.command_arm(other, hold_other_arm_q)
            step_cb(SkillPhase.APPROACH)

        th = float(self.env.station_spec.table_height_m)
        if press_mode in ("bevel_closed", "bevel_open"):
            # Stay >=6.5 cm above target hard boss and in [th+0.39, th+0.425] m for L
            # (clears tank domes while keeping L_elbow_yaw_link below head_pitch_link).
            # Stage-2 R on neg_y (long_X_A) stays well forward of head_pitch_link and
            # needs th+0.46 m to clear the 0.29 m central tank dome during cross-tank transit.
            if arm == "R" and flash_side == "neg_y":
                z_hov = max(float(p_site_tgt[2]) + 0.12, th + 0.46)
            elif arm == "L" and flash_side == "pos_y":
                z_hov = min(max(float(p_site_tgt[2]) + 0.065, th + 0.385), th + 0.400)
            else:
                z_hov = min(max(float(p_site_tgt[2]) + 0.065, th + 0.39), th + 0.425)
        else:
            z_hov = max(float(p_site_tgt[2]) + 0.15, th + 0.44)
        p_hover = p_site_tgt.copy()
        p_hover[2] = z_hov
        p_pre = p_site_tgt + 0.032 * n_surf
        self._pre_cross_q = None

        if press_mode in ("bevel_closed", "bevel_open"):
            # Enter the elbow-down cross-body branch (j2*side_sgn < 0 -> d_torso >= +21..+44 mm)
            # on the arm's home side and traverse directly to elbow-down ik_hov so local
            # differential IK never drags j2 back up into head_pitch_link.
            p_now_s, _ = self.env.get_site_pose(self._active_site_id(arm))
            used_elbow_down_joint = False
            if float(np.linalg.norm(p_hover - p_now_s)) > 0.18:
                base_pos, u_fwd, u_left, _ = self.env.get_base_frame()
                side_sgn = 1.0 if arm == "L" else -1.0
                left_now = float(np.dot(p_now_s - base_pos, u_left))
                left_hov = float(np.dot(p_hover - base_pos, u_left))
                crosses_midline = (
                    (arm == "L")
                    and (side_sgn * left_now > 0.15)
                    and (side_sgn * left_hov < 0.05)
                )
                if crosses_midline:
                    fwd_pre = 0.66 if flash_side == "pos_y" else 0.62
                    p_pre_cross = (
                        base_pos + fwd_pre * u_fwd + (0.28 * side_sgn) * u_left
                    )
                    p_pre_cross[2] = th + 0.35
                    q_elb_dn = np.array(
                        [
                            1.18 * side_sgn,
                            -0.42,
                            -0.92 * side_sgn,
                            -1.65,
                            -0.90 * side_sgn,
                            1.25 * side_sgn,
                            -1.55,
                        ],
                        dtype=np.float64,
                    )
                    ik_pre_x = self.ik.solve_arm_ik(
                        arm,
                        p_pre_cross,
                        rot_tgt,
                        site_kind=self.site_kind,
                        q_init=q_elb_dn,
                        q_ref_bias=q_elb_dn,
                        rot_weight=0.28,
                        max_iters=45,
                        pos_tol_m=0.018,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.040,
                        allow_reseed=False,
                    )
                    hov_margin = 0.038 if flash_side == "pos_y" else 0.032
                    ik_hov_x = (
                        self.ik.solve_arm_ik(
                            arm,
                            p_hover,
                            rot_tgt,
                            site_kind=self.site_kind,
                            q_init=ik_pre_x.q,
                            q_ref_bias=q_elb_dn,
                            rot_weight=0.35,
                            max_iters=45,
                            pos_tol_m=0.016,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=hov_margin,
                            allow_reseed=False,
                        )
                        if ik_pre_x.success
                        else None
                    )
                    if (
                        flash_side == "pos_y"
                        and ik_pre_x.success
                        and ik_hov_x is not None
                        and (not ik_hov_x.success or ik_hov_x.min_clearance_m < 0.014)
                    ):
                        p_hov_low = p_hover.copy()
                        p_hov_low[2] = min(float(p_hover[2]), th + 0.39)
                        ik_hov_low = self.ik.solve_arm_ik(
                            arm,
                            p_hov_low,
                            rot_tgt,
                            site_kind=self.site_kind,
                            q_init=ik_pre_x.q,
                            q_ref_bias=q_elb_dn,
                            rot_weight=0.35,
                            max_iters=45,
                            pos_tol_m=0.016,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=hov_margin,
                            allow_reseed=False,
                        )
                        if (
                            ik_hov_low.success
                            and ik_hov_low.min_clearance_m > ik_hov_x.min_clearance_m
                        ):
                            ik_hov_x = ik_hov_low
                    if (
                        ik_pre_x.success
                        and ik_pre_x.min_clearance_m >= 0.014
                        and ik_hov_x is not None
                        and ik_hov_x.success
                        and ik_hov_x.min_clearance_m >= 0.008
                    ):
                        self._pre_cross_q = ik_pre_x.q.copy()
                        _safe_move_joint_guarded(
                            self.env,
                            self.ik,
                            arm,
                            ik_pre_x.q,
                            self.grip_open_frac,
                            SkillPhase.APPROACH,
                            step_cb,
                            max_step_rad=0.055,
                            allow_tank_contact=False,
                            avoid_flash_zone=True,
                            hold_other_arm_q=hold_other_arm_q,
                        )
                        _safe_move_joint_guarded(
                            self.env,
                            self.ik,
                            arm,
                            ik_hov_x.q,
                            self.grip_open_frac,
                            SkillPhase.APPROACH,
                            step_cb,
                            max_step_rad=0.036,
                            allow_tank_contact=False,
                            avoid_flash_zone=True,
                            hold_other_arm_q=hold_other_arm_q,
                        )
                        used_elbow_down_joint = True
                    elif ik_pre_x.success and ik_pre_x.min_clearance_m >= 0.015:
                        self._pre_cross_q = ik_pre_x.q.copy()
                        _safe_move_joint_guarded(
                            self.env,
                            self.ik,
                            arm,
                            ik_pre_x.q,
                            self.grip_open_frac,
                            SkillPhase.APPROACH,
                            step_cb,
                            max_step_rad=0.055,
                            allow_tank_contact=False,
                            avoid_flash_zone=True,
                            hold_other_arm_q=hold_other_arm_q,
                        )
                    else:
                        _move_cartesian_guarded(
                            self.env,
                            self.ik,
                            arm,
                            p_pre_cross,
                            None,
                            self.site_kind,
                            self.grip_open_frac,
                            SkillPhase.APPROACH,
                            step_cb,
                            max_speed_mps=0.38,
                            pos_tol_m=0.035,
                            max_steps=38,
                            max_dq_rad=0.055,
                            allow_tank_contact=False,
                            safe_margin=0.034,
                            hold_other_arm_q=hold_other_arm_q,
                        )
                if not used_elbow_down_joint:
                    p_cur_s, _ = self.env.get_site_pose(self._active_site_id(arm))
                    if float(p_cur_s[2]) < th + 0.34:
                        p_lift = p_cur_s.copy()
                        p_lift[2] = th + 0.40
                        _move_cartesian_guarded(
                            self.env,
                            self.ik,
                            arm,
                            p_lift,
                            None,
                            self.site_kind,
                            self.grip_open_frac,
                            SkillPhase.APPROACH,
                            step_cb,
                            max_speed_mps=0.38,
                            pos_tol_m=0.025,
                            max_steps=35,
                            max_dq_rad=0.055,
                            allow_tank_contact=False,
                            safe_margin=0.020,
                            hold_other_arm_q=hold_other_arm_q,
                        )
                        p_cur_s, _ = self.env.get_site_pose(self._active_site_id(arm))
                    p_mid = 0.5 * (p_cur_s + p_hover)
                    fwd_m = float(np.dot(p_mid - base_pos, u_fwd))
                    if fwd_m < 0.60:
                        p_mid = p_mid + (0.60 - fwd_m) * u_fwd
                    p_mid[2] = (
                        max(float(p_mid[2]), th + 0.46)
                        if (arm == "R" and flash_side == "neg_y")
                        else min(max(float(p_mid[2]), th + 0.39), th + 0.425)
                    )
                    _move_cartesian_guarded(
                        self.env,
                        self.ik,
                        arm,
                        p_mid,
                        rot_tgt,
                        self.site_kind,
                        self.grip_open_frac,
                        SkillPhase.APPROACH,
                        step_cb,
                        max_speed_mps=0.34,
                        max_w_rps=2.2,
                        pos_tol_m=0.025,
                        rot_tol_rad=0.25,
                        max_steps=60,
                        max_dq_rad=0.050,
                        allow_tank_contact=False,
                        safe_margin=0.034,
                        stop_on_force_n=12.0 if flash_side == "neg_y" else None,
                        hold_other_arm_q=hold_other_arm_q,
                    )
            if not used_elbow_down_joint:
                _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_hover,
                    rot_tgt,
                    self.site_kind,
                    self.grip_open_frac,
                    SkillPhase.APPROACH,
                    step_cb,
                    max_speed_mps=0.34,
                    max_w_rps=2.4,
                    pos_tol_m=0.010,
                    rot_tol_rad=0.12,
                    max_steps=90,
                    max_dq_rad=0.055,
                    allow_tank_contact=False,
                    safe_margin=0.030,
                    stop_on_force_n=12.0 if flash_side == "neg_y" else None,
                    hold_other_arm_q=hold_other_arm_q,
                )
                p_after_hov, _ = self.env.get_site_pose(self._active_site_id(arm))
                if float(np.linalg.norm(p_after_hov - p_hover)) > 0.08:
                    q_seed_fb = self.ik._best_wrist_seed(
                        arm, rot_tgt, self.site_kind, use_scratch_qpos=False
                    )
                    ik_hov_fb = self.ik.solve_arm_ik(
                        arm,
                        p_hover,
                        rot_tgt,
                        site_kind=self.site_kind,
                        q_init=q_seed_fb,
                        rot_weight=0.35,
                        max_iters=36,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.016,
                        allow_reseed=True,
                    )
                    _safe_move_joint_guarded(
                        self.env,
                        self.ik,
                        arm,
                        ik_hov_fb.q,
                        self.grip_open_frac,
                        SkillPhase.APPROACH,
                        step_cb,
                        max_step_rad=0.055,
                        allow_tank_contact=False,
                        avoid_flash_zone=True,
                        hold_other_arm_q=hold_other_arm_q,
                    )
        else:
            if press_mode == "silicone_back":
                ik_hover = self._solve_nearest_j4_brace_ik(
                    arm, p_hover, rot_tgt, self.site_kind
                )
            else:
                q_seed = self.ik._best_wrist_seed(
                    arm, rot_tgt, self.site_kind, use_scratch_qpos=False
                )
                ik_hover = self.ik.solve_arm_ik(
                    arm,
                    p_hover,
                    rot_tgt,
                    site_kind=self.site_kind,
                    q_init=q_seed,
                    rot_weight=0.38,
                    max_iters=32,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.016,
                    allow_reseed=True,
                )
            _safe_move_joint_guarded(
                self.env,
                self.ik,
                arm,
                ik_hover.q,
                self.grip_open_frac,
                SkillPhase.APPROACH,
                step_cb,
                max_step_rad=0.055,
                allow_tank_contact=False,
                avoid_flash_zone=True,
                hold_other_arm_q=hold_other_arm_q,
            )

        if hasattr(self.env, "set_active_front_press"):
            self.env.set_active_front_press(arm, flash_side)

        self.q_cmd = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_pre,
            rot_tgt,
            self.site_kind,
            self.grip_open_frac,
            SkillPhase.BRACE_PRESS,
            step_cb,
            max_speed_mps=0.16,
            pos_tol_m=0.010,
            rot_tol_rad=0.14,
            max_steps=50,
            allow_tank_contact=True,
            safe_margin=0.008,
            stop_on_force_n=3.5,
            hold_other_arm_q=hold_other_arm_q,
        )

        def _cb(ph: SkillPhase) -> None:
            if hold_other_arm_q is not None:
                self.env.command_arm(other, hold_other_arm_q)
            step_cb(ph)

        # Gentle closed-loop touchdown until light contact (6 N) — zero touchdown slam!
        site_id = self._active_site_id(arm)
        touched = False
        for _ in range(95):
            p_site, r_site = self.env.get_site_pose(site_id)
            f_w, _ = _ext_wrench_world(self.env, arm)
            f_n = abs(float(np.dot(f_w, n_surf)))
            f_mag = float(np.linalg.norm(f_w))
            tfn = float(getattr(self.env.task, "_filtered_tank_fn", {}).get(arm, 0.0))
            err_tan = (p_site_tgt - p_site) - float(
                np.dot(p_site_tgt - p_site, n_surf)
            ) * n_surf
            lat_err = float(np.linalg.norm(err_tan))
            if max(f_n, f_mag, tfn) >= 6.0 and (
                (press_mode not in ("bevel_closed", "bevel_open")) or lat_err <= 0.032
            ):
                touched = True
                break
            v_tan = np.clip(2.4 * err_tan, -0.045, 0.045)
            # If a bevel grazed an adjacent higher ridge while >32 mm off target, lift
            # gently along +n_surf while sliding laterally over the target hard boss!
            if (
                press_mode in ("bevel_closed", "bevel_open")
                and lat_err > 0.032
                and max(f_n, f_mag) >= 4.0
            ):
                v_desc = +0.035
            else:
                v_desc = -0.042 if max(f_n, f_mag) < 2.0 else -0.020
            v_cmd = v_tan + v_desc * n_surf
            w_cmd = 2.2 * rotmat_to_rotvec(rot_tgt @ r_site.T)
            _, det_td, *_ = self.ik.clearance_breakdown(
                self.env.data, arm, allow_tank_contact=True
            )
            clr_hard = min(
                float(det_td["d_tank_metal"]), float(det_td["d_tank_non_hand"])
            )
            q_next = self.ik.step_differential_ik(
                arm,
                v_cmd,
                w_cmd,
                site_kind=self.site_kind,
                dt=0.02,
                max_dq_rad=0.022,
                check_clearance=(clr_hard < 0.004),
                allow_tank_contact=True,
                q_cur=self.q_cmd,
                rot_weight=0.35,
                safe_margin=0.004,
            )
            self.q_cmd = q_next
            self.env.command_arm(arm, q_next)
            self.env.command_gripper(arm, self.grip_open_frac)
            _cb(SkillPhase.BRACE_PRESS)

        # Anchor coupled impedance state directly in the live tank frame.
        p_site_td, _ = self.env.get_site_pose(site_id)
        p_tk = self.env.data.xpos[self.env.task.tank_body].copy()
        R_tk = self.env.task.tank_rotmat().copy()
        q_td = self.env.get_arm_qpos(arm).copy()

        self.anchor_pos = p_site_td.copy()
        self.normal = n_surf.copy()
        self.rot_target = rot_tgt.copy()
        self._contact_q = q_td.copy()
        self._wrist_lock_q = q_td[4:7].copy()
        self._anchor_local_3 = R_tk.T @ (p_site_td - p_tk)
        self._normal_local_3 = _normalize(
            R_tk.T @ n_surf, np.array([0.0, 0.0, 1.0], dtype=np.float64)
        )
        self._tank_xy0 = p_tk[:2].copy()
        self._force_cmd_n = 10.0
        self._prev_active_welds = int(np.sum(self.env.data.eq_active > 0.5))
        self._prev_caller_welds = None
        self._prev_peel_force_n = None
        self._snap_shed_rem = 0
        self._snap_shed_cur_n = 0.0
        self.q_cmd = q_td.copy()
        self.active = True
        self._last_reposition_time = float(self.env.data.time)

        # Smoothly ramp Jacobian-transpose normal preload to target_force_n over 14 ticks.
        engaged = False
        for _ in range(14):
            fn_live = self.hold_step()
            _cb(SkillPhase.BRACE_PRESS)
            if fn_live >= 0.72 * self.target_force_n:
                engaged = True
        return bool(engaged or touched)

    def hold_step(
        self,
        target_force_n: float | None = None,
        *,
        active_welds: int | None = None,
        peel_force_n: float | None = None,
        oppose_dir_xy: np.ndarray | None = None,
        peel_force_vec_world: np.ndarray | None = None,
    ) -> float:
        """One 50 Hz Jacobian-transpose coupled impedance step with anti-slip shear & snap-unload FF.

        Works identically for L and R arms in both ``MIT_PHASE4`` and ``POSITION_FF``.
        Returns live normal contact force magnitude (N).
        """
        if not self.active:
            return 0.0

        arm = self.arm
        m = self.env.model
        d = self.env.data
        site_id = self._active_site_id(arm)
        q_live = self.env.get_arm_qpos(arm)
        p_site, r_site = self.env.get_site_pose(site_id)
        f_w, _ = _ext_wrench_world(self.env, arm)

        p_tk = d.xpos[self.env.task.tank_body]
        R_tk = self.env.task.tank_rotmat()
        if (
            self._contact_q is None
            or self._anchor_local_3 is None
            or self._tank_xy0 is None
        ):
            # Lazily initialize impedance anchor if a caller mutated active=True directly.
            self._contact_q = q_live.copy()
            self._wrist_lock_q = q_live[4:7].copy()
            self._anchor_local_3 = R_tk.T @ (p_site - p_tk)
            self._normal_local_3 = _normalize(
                R_tk.T @ self.normal, np.array([0.0, 0.0, 1.0])
            )
            self._tank_xy0 = p_tk[:2].copy()
            self._force_cmd_n = float(self.target_force_n)
            self._prev_active_welds = int(np.sum(d.eq_active > 0.5))

        n_live = _normalize(R_tk @ self._normal_local_3, self.normal)
        self.normal = n_live
        f_n = abs(float(np.dot(f_w, n_live)))
        f_mag = float(np.linalg.norm(f_w))
        tfn = float(getattr(self.env.task, "_filtered_tank_fn", {}).get(arm, 0.0))
        f_eff = max(f_n, tfn)
        _, _, _, tilt_deg = self.env.get_tank_pose_se2()

        # 1. Peel-to-brace snap-unload feedforward: detect weld break or sharp tension drop
        # (dF_peel/dt < -200 N/s) and immediately shed 12 N normal preload for 4-6 ticks (~0.10 s).
        eq_welds = int(np.sum(d.eq_active > 0.5))
        eq_dropped = (
            self._prev_active_welds is not None and eq_welds < self._prev_active_welds
        )
        self._prev_active_welds = eq_welds
        caller_dropped = False
        if active_welds is not None:
            cw = int(active_welds)
            if self._prev_caller_welds is not None and cw < self._prev_caller_welds:
                caller_dropped = True
            self._prev_caller_welds = cw
        weld_dropped = eq_dropped or caller_dropped

        peel_snapped = False
        if peel_force_n is not None:
            pf_cur = float(peel_force_n)
            if (
                self._prev_peel_force_n is not None
                and (pf_cur - self._prev_peel_force_n) / 0.02 < -200.0
            ):
                peel_snapped = True
            self._prev_peel_force_n = pf_cur

        if weld_dropped or peel_snapped:
            self._snap_shed_rem = self.snap_shed_ticks
            self._snap_shed_cur_n = self.snap_shed_n
            # Immediately release stored downward spring deflection so tank settling never rebounds!
            self._contact_q = q_live.copy()
            self._force_cmd_n = max(12.0, self._force_cmd_n - self.snap_shed_n)
        elif self._snap_shed_rem > 0:
            self._snap_shed_rem -= 1
            self._snap_shed_cur_n = self.snap_shed_n * (
                float(self._snap_shed_rem) / float(max(self.snap_shed_ticks, 1))
            )
        else:
            self._snap_shed_cur_n = 0.0

        # 2. Normal force regulation + free-air soft-recontact guard + reactive force ceiling.
        # Use instantaneous F/T force (not EMA-filtered tfn) so air gaps during snap-unload
        # drops are detected immediately before the arm can accelerate into a recontact slam.
        in_air_gap = max(f_n, f_mag) < 3.5
        f_base = (
            self.target_force_n
            if target_force_n is None
            else float(np.clip(target_force_n, 14.0, 42.0))
        )
        if in_air_gap:
            # Never drive full downward force across an air gap; feather-touch gently until
            # contact resumes so recontact impact stays well below 45 N.
            self._contact_q = q_live.copy()
            f_tgt = 5.0
            self._force_cmd_n = min(self._force_cmd_n, 5.0)
        else:
            if tilt_deg > 0.8 and self._snap_shed_rem == 0:
                f_base = min(40.0, f_base + 4.5 * min(1.0, tilt_deg - 0.8))
            f_tgt = max(12.0, f_base - self._snap_shed_cur_n)
            if f_eff > 37.5 or f_mag > 40.5:
                over = max(f_eff - 37.5, f_mag - 40.5, 0.0)
                f_tgt = max(10.0, f_tgt - 1.8 * over)
                self._contact_q = self._contact_q + 0.65 * (q_live - self._contact_q)
            elif f_n < 0.70 * f_tgt and self._snap_shed_rem == 0:
                # Closed-loop gentle normal boost when compliant tank/pad settles.
                f_tgt = min(40.0, f_tgt + min(4.0, 0.35 * (f_tgt - f_n)))

            self._force_cmd_n = float(
                np.clip(
                    self._force_cmd_n + np.clip(f_tgt - self._force_cmd_n, -14.0, 2.2),
                    10.0,
                    40.5,
                )
            )

        # 3. Tangential anti-slip shear counter + air-gap hard-zone re-centering.
        is_bevel_mode = self.press_mode in ("bevel_closed", "bevel_open")
        p_anchor_live = p_tk + R_tk @ self._anchor_local_3
        self.anchor_pos = p_anchor_live.copy()
        err_pad = p_anchor_live - p_site
        err_pad_tan = err_pad - float(np.dot(err_pad, n_live)) * n_live
        err_pad_tan_norm = float(np.linalg.norm(err_pad_tan))
        self._last_err_pad_tan_norm = err_pad_tan_norm
        if in_air_gap:
            f_tan = np.zeros(3, dtype=np.float64)
        else:
            drift_3 = np.array(
                [
                    float(p_tk[0] - self._tank_xy0[0]),
                    float(p_tk[1] - self._tank_xy0[1]),
                    0.0,
                ],
                dtype=np.float64,
            )
            drift_tan = drift_3 - float(np.dot(drift_3, n_live)) * n_live
            if is_bevel_mode and self.flash_side == "neg_y":
                # On high-load long flash (neg_y), relax _tank_xy0 once slip exceeds 6 mm so
                # -drift_tan never drags L/R off long_X_B/long_X_A, while keeping -0.85*fp_tan
                # at full strength for cooled anti-slip stability.
                if err_pad_tan_norm > 0.006:
                    self._tank_xy0 = self._tank_xy0 + 0.25 * (p_tk[:2] - self._tank_xy0)
                    drift_3 = np.array(
                        [
                            float(p_tk[0] - self._tank_xy0[0]),
                            float(p_tk[1] - self._tank_xy0[1]),
                            0.0,
                        ],
                        dtype=np.float64,
                    )
                    drift_tan = drift_3 - float(np.dot(drift_3, n_live)) * n_live
                slip_gate = float(
                    np.clip(1.0 - (err_pad_tan_norm - 0.004) / 0.006, 0.0, 1.0)
                )
                f_tan = (-900.0 * slip_gate) * drift_tan + 1150.0 * err_pad_tan
            elif is_bevel_mode and err_pad_tan_norm > 0.012:
                # Bound world-frame drift_tan once slip exceeds 12 mm so +err_pad_tan dominates
                # without disturbing normal static-friction holds (<=12 mm).
                dt_n = float(np.linalg.norm(drift_tan))
                drift_cap = drift_tan * (0.012 / dt_n) if dt_n > 0.012 else drift_tan
                f_tan = -650.0 * drift_cap + 1300.0 * err_pad_tan
            else:
                f_tan = -900.0 * drift_tan + 650.0 * err_pad_tan

            if peel_force_vec_world is not None:
                fp_w = np.asarray(peel_force_vec_world, dtype=np.float64).reshape(3)
                fp_tan = fp_w - float(np.dot(fp_w, n_live)) * n_live
                oppose_tan = -0.85 * fp_tan
                # On FRONT_90CM Stage-1 post-ear peel, suppress the destabilizing
                # component of -0.85*fp_tan pushing L off long_X_B once slip > 8 mm.
                if (
                    self.env.station_spec.kind == StationKind.FRONT_90CM
                    and is_bevel_mode
                    and self.flash_side == "neg_y"
                    and arm == "L"
                    and active_welds is not None
                    and int(active_welds) <= 25
                    and err_pad_tan_norm > 0.008
                ):
                    dot_op = float(np.dot(err_pad_tan, oppose_tan))
                    if dot_op < 0.0:
                        u_err = err_pad_tan / err_pad_tan_norm
                        sup_alpha = float(
                            np.clip((err_pad_tan_norm - 0.008) / 0.006, 0.0, 1.0)
                        )
                        oppose_tan = oppose_tan - sup_alpha * (
                            float(np.dot(oppose_tan, u_err)) * u_err
                        )
                f_tan = f_tan + oppose_tan
            elif oppose_dir_xy is not None and (
                peel_force_n is not None and float(peel_force_n) > 6.0
            ):
                od = np.array(
                    [float(oppose_dir_xy[0]), float(oppose_dir_xy[1]), 0.0],
                    dtype=np.float64,
                )
                od_tan = od - float(np.dot(od, n_live)) * n_live
                od_n = float(np.linalg.norm(od_tan))
                if od_n > 1e-6:
                    alpha = float(np.clip((float(peel_force_n) - 6.0) / 30.0, 0.0, 1.0))
                    f_tan = f_tan + (od_tan / od_n) * (self.max_shear_n * alpha)

            if (
                self.env.station_spec.kind == StationKind.FRONT_90CM
                and is_bevel_mode
                and self.flash_side == "neg_y"
                and err_pad_tan_norm > 0.008
                and float(np.dot(f_tan, err_pad_tan)) > 0.0
            ):
                f_tan_max_mag = math.sqrt(
                    max(0.0, 38.0 * 38.0 - self._force_cmd_n * self._force_cmd_n)
                )
                shear_cap = min(
                    max(self.max_shear_n, 22.0),
                    0.45 * self._force_cmd_n,
                    max(12.0, f_tan_max_mag),
                )
            else:
                shear_cap = min(self.max_shear_n, 0.45 * self._force_cmd_n)
            f_tan_norm = float(np.linalg.norm(f_tan))
            if f_tan_norm > shear_cap and f_tan_norm > 1e-9:
                f_tan = f_tan * (shear_cap / f_tan_norm)

        # Force exerted BY gripper ON tank: normal push (-n_live) + tangential shear counter.
        f_des_on_tank = -self._force_cmd_n * n_live + f_tan

        # 4. Jacobian-transpose preload: q_cmd = q_contact + Kp^-1 J^T F_des
        # Works identically in MIT_PHASE4 and POSITION_FF via get_arm_effective_kp().
        dof = self.env.arm_dof_idx[arm]
        kp = (
            self.env.get_arm_effective_kp(arm)
            if hasattr(self.env, "get_arm_effective_kp")
            else self.env.get_arm_mit_kp(arm)
        )
        mujoco.mj_jacSite(m, d, self._jacp_buf, self._jacr_buf, site_id)
        Jp = self._jacp_buf[:, dof]
        Jr = self._jacr_buf[:, dof]
        dq_f = (Jp.T @ f_des_on_tank) / kp

        # Gentle orientation stabilization keeps silicone pad / jaw-backs flat on hull.
        rot_err = rotmat_to_rotvec(self.rot_target @ r_site.T)
        dq_rot = (Jr.T @ (10.0 * rot_err)) / kp

        # Smoothly track q_contact to live physical contact posture (prevents windup on settle,
        # while retaining short-term physical stiffness against sudden tilt lift).
        if in_air_gap or self._snap_shed_rem > 0:
            self._contact_q = q_live.copy()
        else:
            track_alpha = 0.12 if tilt_deg > 0.5 else 0.25
            self._contact_q = self._contact_q + track_alpha * (q_live - self._contact_q)

        # During air-gap bounce (zero contact friction/chatter), smoothly follow p_anchor_live
        # tangentially so the bevel lands back inside its registered hard boss instead of soft interior.
        dq_air_recenter = np.zeros(7, dtype=np.float64)
        if is_bevel_mode and in_air_gap and err_pad_tan_norm > 0.005:
            step_air = min(0.009, 0.70 * err_pad_tan_norm)
            dp_air = (err_pad_tan / err_pad_tan_norm) * step_air
            jjt = Jp @ Jp.T + (0.045 * 0.045) * np.eye(3)
            dq_air_recenter = np.clip(
                Jp.T @ np.linalg.solve(jjt, dp_air), -0.025, 0.025
            )

        lo, hi = self.ik.arm_limits[arm]
        q_desired = np.clip(
            self._contact_q + dq_f + 0.35 * dq_rot + dq_air_recenter, lo, hi
        )
        if self._wrist_lock_q is not None:
            # Blend wrist joints gently toward initial contact orientation before torque clamp.
            q_desired[4:7] = 0.65 * q_desired[4:7] + 0.35 * self._wrist_lock_q

        # Strict j4/j5/j6 wrist torque clamp (<= 16 Nm total including gravity bias).
        tau_g_w = d.qfrc_bias[dof][4:7]
        w_lim = float(self.max_wrist_torque_nm)
        lo_dq_w = (-w_lim - tau_g_w) / kp[4:7]
        hi_dq_w = (w_lim - tau_g_w) / kp[4:7]
        q_desired[4:7] = q_live[4:7] + np.clip(
            q_desired[4:7] - q_live[4:7], lo_dq_w, hi_dq_w
        )

        max_step = (
            0.012
            if in_air_gap
            else (0.045 if (self._snap_shed_rem > 0 or f_eff > 37.5) else 0.018)
        )
        q_next = np.clip(
            self.q_cmd + np.clip(q_desired - self.q_cmd, -max_step, max_step), lo, hi
        )

        # Final reactive bleed if contact force approaches hard ceiling.
        if f_eff > 40.5 or f_mag > 43.0:
            bleed = float(
                np.clip(0.45 + 0.08 * max(f_eff - 40.5, f_mag - 43.0), 0.45, 0.85)
            )
            q_next = q_next + bleed * (q_live - q_next)

        self.q_cmd = q_next
        self.env.command_arm(arm, q_next)
        self.env.command_gripper(arm, self.grip_open_frac)
        return f_n

    def maybe_reposition(
        self,
        crack_pos: np.ndarray,
        flash_side: str,
        step_cb: Callable[[SkillPhase], None],
        hold_other_arm_q: np.ndarray | None = None,
        min_shift_m: float = 0.22,
    ) -> bool:
        """Reposition brace pad smoothly if the active crack tip has moved far away."""
        if not self.active:
            return False
        if float(self.env.data.time) - self._last_reposition_time < 3.0:
            return False
        bt = self.env.get_brace_target(
            flash_side, np.asarray(crack_pos, dtype=np.float64)
        )
        if not bt.get("valid", False):
            return False
        p_new = np.asarray(bt["pos_3"], dtype=np.float64)
        if float(np.linalg.norm(p_new - self.anchor_pos)) < min_shift_m:
            return False

        n_new = _normalize(bt["normal_3"], np.array([0.0, 0.0, 1.0]))
        if self.press_mode in ("bevel_closed", "bevel_open"):
            rot_new = self.ik.bevel_brace_orientation(
                n_new, self.arm, pitch_rad=self.bevel_pitch_rad
            )
            p_chk = p_new - rot_new @ SILICONE_BEVEL_OFFSET_IN_TCP + 0.02 * n_new
        elif self.press_mode == "silicone_back":
            rot_new = self.ik.silicone_back_brace_orientation(n_new, self.arm)
            p_chk = p_new - rot_new @ _SILICONE_BACK_OFFSET_IN_TCP + 0.02 * n_new
        else:
            rot_new = self.ik.pad_brace_orientation(
                n_new, self.arm, jaw_lift_rad=self.jaw_lift_rad
            )
            p_chk = p_new + 0.02 * n_new
        ik_chk = self.ik.solve_arm_ik(
            self.arm,
            p_chk,
            rot_new,
            site_kind=self.site_kind,
            q_init=self.q_cmd,
            max_iters=20,
            check_clearance=True,
            allow_tank_contact=True,
        )
        if not ik_chk.success:
            return False

        other = "R" if self.arm == "L" else "L"

        def _cb(ph: SkillPhase) -> None:
            if hold_other_arm_q is not None:
                self.env.command_arm(other, hold_other_arm_q)
            step_cb(ph)

        p_site, _ = self.env.get_site_pose(self._active_site_id())
        ik_up = self.ik.solve_arm_ik(
            self.arm,
            p_site + 0.045 * self.normal,
            self.rot_target,
            site_kind=self.site_kind,
            q_init=self.q_cmd,
            max_iters=18,
            check_clearance=True,
            allow_tank_contact=True,
        )
        self._move_arm_smooth(
            ik_up.q, SkillPhase.BRACE_PRESS, _cb, max_step_rad=0.045, min_steps=6
        )
        return self.engage(
            self.arm,
            flash_side,
            crack_pos,
            self.target_force_n,
            step_cb,
            hold_other_arm_q=hold_other_arm_q,
            press_mode=self.press_mode,
            jaw_lift_rad=self.jaw_lift_rad,
            bevel_pitch_rad=self.bevel_pitch_rad,
        )

    def release(
        self,
        step_cb: Callable[[SkillPhase], None],
        hold_other_arm_q: np.ndarray | None = None,
    ) -> None:
        """Zero preload, lift brace cleanly off the tank, and clear active front-press state."""
        if not self.active:
            return
        other = "R" if self.arm == "L" else "L"

        def _cb(ph: SkillPhase) -> None:
            if hold_other_arm_q is not None:
                self.env.command_arm(other, hold_other_arm_q)
            step_cb(ph)

        # Bleed preload immediately to live posture before lifting straight up.
        self.q_cmd = self.env.get_arm_qpos(self.arm).copy()
        p_site, _ = self.env.get_site_pose(self._active_site_id())
        lift_m = 0.065 if self.press_mode in ("bevel_closed", "bevel_open") else 0.12
        ik_up = self.ik.solve_arm_ik(
            self.arm,
            p_site + lift_m * self.normal,
            self.rot_target,
            site_kind=self.site_kind,
            q_init=self.q_cmd,
            max_iters=20,
            check_clearance=True,
            allow_tank_contact=True,
            safe_margin=0.024,
        )
        self._move_arm_smooth(
            ik_up.q, SkillPhase.RETREAT, _cb, max_step_rad=0.055, min_steps=8
        )
        self.active = False
        self._contact_q = None
        self._wrist_lock_q = None
        self._anchor_local_3 = None
        self._tank_xy0 = None
        self._snap_shed_rem = 0
        self._snap_shed_cur_n = 0.0
        if hasattr(self.env, "set_active_front_press"):
            self.env.set_active_front_press(None)

    def snapshot_controller_state(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "arm": self.arm,
            "flash_side": self.flash_side,
            "press_mode": self.press_mode,
            "site_kind": self.site_kind,
            "jaw_lift_rad": self.jaw_lift_rad,
            "bevel_pitch_rad": self.bevel_pitch_rad,
            "anchor_pos": self.anchor_pos.copy(),
            "normal": self.normal.copy(),
            "rot_target": self.rot_target.copy(),
            "target_force_n": self.target_force_n,
            "q_cmd": self.q_cmd.copy(),
            "grip_open_frac": self.grip_open_frac,
            "contact_q": None if self._contact_q is None else self._contact_q.copy(),
            "wrist_lock_q": None
            if self._wrist_lock_q is None
            else self._wrist_lock_q.copy(),
            "anchor_local_3": None
            if self._anchor_local_3 is None
            else self._anchor_local_3.copy(),
            "normal_local_3": self._normal_local_3.copy(),
            "tank_xy0": None if self._tank_xy0 is None else self._tank_xy0.copy(),
            "force_cmd_n": float(self._force_cmd_n),
            "prev_active_welds": self._prev_active_welds,
            "prev_caller_welds": self._prev_caller_welds,
            "prev_peel_force_n": self._prev_peel_force_n,
            "snap_shed_rem": int(self._snap_shed_rem),
            "snap_shed_cur_n": float(self._snap_shed_cur_n),
        }

    def restore_controller_state(self, state: dict[str, Any]) -> None:
        self.active = bool(state["active"])
        self.arm = str(state["arm"])
        self.flash_side = str(state["flash_side"])
        self.press_mode = str(state.get("press_mode", "flat_pad"))
        self.site_kind = str(state.get("site_kind", "pad"))
        self.jaw_lift_rad = float(state.get("jaw_lift_rad", 0.02))
        self.bevel_pitch_rad = float(
            state.get("bevel_pitch_rad", BEVEL_BRACE_PITCH_RAD)
        )
        self.anchor_pos = np.asarray(state["anchor_pos"], dtype=np.float64).copy()
        self.normal = np.asarray(state["normal"], dtype=np.float64).copy()
        self.rot_target = np.asarray(state["rot_target"], dtype=np.float64).copy()
        self.target_force_n = float(state["target_force_n"])
        self.q_cmd = np.asarray(state["q_cmd"], dtype=np.float64).copy()
        self.grip_open_frac = float(state["grip_open_frac"])
        self._contact_q = (
            None
            if state.get("contact_q") is None
            else np.asarray(state["contact_q"], dtype=np.float64).copy()
        )
        self._wrist_lock_q = (
            None
            if state.get("wrist_lock_q") is None
            else np.asarray(state["wrist_lock_q"], dtype=np.float64).copy()
        )
        self._anchor_local_3 = (
            None
            if state.get("anchor_local_3") is None
            else np.asarray(state["anchor_local_3"], dtype=np.float64).copy()
        )
        self._normal_local_3 = np.asarray(
            state.get("normal_local_3", [0.0, 0.0, 1.0]), dtype=np.float64
        ).copy()
        self._tank_xy0 = (
            None
            if state.get("tank_xy0") is None
            else np.asarray(state["tank_xy0"], dtype=np.float64).copy()
        )
        self._force_cmd_n = float(state.get("force_cmd_n", self.target_force_n))
        self._prev_active_welds = state.get("prev_active_welds")
        self._prev_caller_welds = state.get("prev_caller_welds")
        self._prev_peel_force_n = state.get("prev_peel_force_n")
        self._snap_shed_rem = int(state.get("snap_shed_rem", 0))
        self._snap_shed_cur_n = float(state.get("snap_shed_cur_n", 0.0))


CoupledImpedanceBrace = BimanualBrace


class CrackTipPeel:
    """Live Frenet-frame dual-jaw straddle clamp & force-capped admittance peel."""

    def __init__(self, env: Any, ik: GuardedDiffIK, brace: BimanualBrace) -> None:
        self.env = env
        self.ik = ik
        self.brace = brace

    def _move_peel_arm_smooth(
        self,
        arm: str,
        q_target: np.ndarray,
        open_frac: float,
        phase: SkillPhase,
        step_cb: Callable[[SkillPhase], None],
        max_step_rad: float = 0.048,
        min_steps: int = 8,
    ) -> np.ndarray:
        q_start = self.env.get_arm_qpos(arm).copy()
        delta = np.asarray(q_target, dtype=np.float64) - q_start
        n_steps = max(
            int(min_steps),
            int(math.ceil(float(np.max(np.abs(delta))) / max(max_step_rad, 1e-3))),
        )
        q_k = q_start
        for k in range(1, n_steps + 1):
            q_k = q_start + delta * _q5(k / float(n_steps))
            self.env.command_arm(arm, q_k)
            self.env.command_gripper(arm, open_frac)
            self.brace.hold_step()
            step_cb(phase)
        return q_k

    def peel_neg_y_ear(
        self,
        arm: str,
        spec: EpisodeSpec,
        step_cb: Callable[[SkillPhase], None],
    ) -> bool:
        """Peel the +X pre-notched fragile ear on neg_y with a brisk upward flip.

        The +X ear anchors ``col 24`` of the main ``neg_y`` seam via 8 ear seam links
        and 3 viscoelastic neck links. Peeling it first at brisk speed (>= 0.38 m/s)
        rate-hardens the neck (preventing premature ear snap-off), breaks all 8 ear
        seams cleanly while dual-jaw clamped, and exposes ``col 24`` as an unshielded
        crack tip for the main seam zipper.
        """
        task = getattr(self.env, "task", None)
        if task is None or not getattr(task, "has_neg_y_ear", False):
            return False
        ear_eqs = getattr(task, "ear_seam_eqs", [])
        if not ear_eqs:
            return False
        if sum(1 for eq in ear_eqs if not self.env.data.eq_active[eq]) >= len(ear_eqs):
            return True

        nv_e = int(task.ear_meta["nv"])
        nu_e = int(task.ear_meta["nu"])
        ve = task.ear_vertices_world().reshape(nv_e, nu_e, 3)

        p0e = 0.5 * (ve[0, 1] + ve[0, 2])
        p6e = 0.5 * (ve[nv_e - 1, 1] + ve[nv_e - 1, 2])
        lip_e = p6e - p0e
        lip_e[2] = 0.0
        lip_e = _normalize(lip_e, np.array([1.0, 0.0, 0.0]))

        dir_e = ve[0, nu_e - 1] - ve[0, 0]
        dir_e[2] = 0.0
        dir_e = _normalize(dir_e, np.array([0.0, 1.0, 0.0]))

        # Pose-adaptive downward-angled entry keeps lower jaw and rear wrist well above tabletop.
        z_ent = _normalize(-0.68 * lip_e + 0.52 * dir_e + np.array([0.0, 0.0, -0.45]))
        rot_e = tool_rot(z_ent, np.array([0.0, 0.0, 1.0]))

        p_eb = (
            0.30 * ve[3, 1]
            + 0.70 * ve[min(5, nv_e - 1), 1]
            + np.array([0.0, 0.0, 0.008])
        )
        p_eb[2] = max(float(p_eb[2]), self.env.station_spec.table_height_m + 0.075)
        p_ep = p_eb - 0.085 * z_ent + np.array([0.0, 0.0, 0.015])
        p_sh_arm = self.env.data.xpos[self.ik.shoulder_body_id[arm]]
        p_eh = p_ep + np.array([0.0, 0.0, 0.14])
        p_eh[1] = max(float(p_eh[1]), float(p_sh_arm[1]) + 0.28)

        ik_eb = self.ik.solve_arm_ik(
            arm,
            p_eb,
            rot_e,
            site_kind="tcp",
            q_init=self.ik.ergo_seed[arm],
            rot_weight=0.35,
            max_iters=32,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.008,
            allow_reseed=False,
        )
        if not ik_eb.success:
            return False
        ik_ep = self.ik.solve_arm_ik(
            arm,
            p_ep,
            rot_e,
            site_kind="tcp",
            q_init=ik_eb.q,
            rot_weight=0.32,
            max_iters=24,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.012,
            allow_reseed=False,
        )
        ik_eh = self.ik.solve_arm_ik(
            arm,
            p_eh,
            rot_e,
            site_kind="tcp",
            q_init=ik_ep.q,
            rot_weight=0.25,
            max_iters=24,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.014,
            allow_reseed=False,
        )
        if (
            ik_ep.pos_err_m > 0.035
            or ik_eh.pos_err_m > 0.08
            or ik_ep.min_clearance_m < 0.004
        ):
            return False

        # 1. Transit cleanly to hover -> pre-bite -> ear bite.
        q_arm = _safe_move_joint_guarded(
            self.env,
            self.ik,
            arm,
            ik_eh.q,
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            max_step_rad=0.055,
            allow_tank_contact=False,
            avoid_flash_zone=True,
            brace_hold_cb=self.brace.hold_step,
        )
        q_arm = _safe_move_joint_guarded(
            self.env,
            self.ik,
            arm,
            ik_ep.q,
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            max_step_rad=0.048,
            allow_tank_contact=False,
            avoid_flash_zone=False,
            brace_hold_cb=self.brace.hold_step,
        )
        q_arm = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_eb,
            rot_e,
            "tcp",
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            max_speed_mps=0.16,
            pos_tol_m=0.008,
            rot_tol_rad=0.14,
            max_steps=45,
            max_dq_rad=0.035,
            allow_tank_contact=False,
            safe_margin=0.010,
            stop_on_force_n=36.0,
            brace_hold_cb=self.brace.hold_step,
        )

        # 2. Close jaws to firm dual-sided straddle on ear (wait until actually closed!).
        open_frac = 1.0
        for _ in range(60):
            jaw = self.env.get_jaw_straddle(arm, "neg_y")
            straddled = bool(jaw["straddled"])
            fn = float(jaw["total_force_n"])
            n1 = int(jaw["jaw1_contacts"])
            n2 = int(jaw["jaw2_contacts"])
            g_meas = float(self.env.read_gripper_open_frac()[0 if arm == "L" else 1])
            if straddled and fn >= 210.0 and open_frac <= 0.20 and g_meas <= 0.35:
                break
            if n1 == 0 and n2 == 0:
                d_open = 0.085
            elif not straddled:
                d_open = 0.045
            elif fn < 140.0 or open_frac > 0.20:
                d_open = 0.032
            else:
                d_open = 0.018
            open_frac = max(0.0, open_frac - d_open)
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            self.brace.hold_step()
            step_cb(SkillPhase.CLAMP)
            if open_frac <= 1e-4 and straddled and fn >= 110.0 and g_meas <= 0.25:
                break

        # 4 settle ticks so GripperDelayFilter finishes closing fully onto the ear.
        for _ in range(4):
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            self.brace.hold_step()
            step_cb(SkillPhase.CLAMP)

        jaw = self.env.get_jaw_straddle(arm, "neg_y")
        if not (bool(jaw["straddled"]) and float(jaw["total_force_n"]) >= 60.0):
            for _ in range(12):
                open_frac = min(1.0, open_frac + 0.20)
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self.brace.hold_step()
                step_cb(SkillPhase.RECOVERY)
            return False

        # 3. Brisk upward + along-ear flip while L brace firmly pins the tank crown.
        is_cooled = spec.thermal_state == "cooled"
        f_soft = 46.0 if is_cooled else 42.0
        f_cap = 62.0 if is_cooled else 58.0
        speed_scale = float(np.clip(spec.peel_speed_scale, 0.85, 1.25))
        dir_flip = _normalize(0.08 * lip_e + 0.48 * dir_e + np.array([0.0, 0.0, 0.87]))
        v_scale_prev = 0.0
        low_jaw_ticks = 0

        for _ in range(130):
            ear_brk = sum(1 for eq in ear_eqs if not self.env.data.eq_active[eq])
            if ear_brk >= len(ear_eqs):
                break
            jaw = self.env.get_jaw_straddle(arm, "neg_y")
            fn_jaw = float(jaw["total_force_n"])
            if not bool(jaw["straddled"]) or fn_jaw < 15.0:
                low_jaw_ticks += 1
                if low_jaw_ticks >= 4:
                    break
            else:
                low_jaw_ticks = 0

            f_w, t_site = _ext_wrench_world(self.env, arm)
            f_mag = float(np.linalg.norm(f_w))
            t_mag = float(np.linalg.norm(t_site))
            _, _, _, tilt_deg = self.env.get_tank_pose_se2()

            if f_mag <= f_soft:
                v_scale_raw = 1.0
            elif f_mag <= f_cap:
                v_scale_raw = 1.0 - (f_mag - f_soft) / max(f_cap - f_soft, 1.0)
            else:
                v_scale_raw = -min(0.45, 0.07 * (f_mag - f_cap))
            if t_mag > 17.5:
                v_scale_raw = min(v_scale_raw, 0.15)
            if tilt_deg > 2.15:
                tilt_a = min(1.0, (tilt_deg - 2.15) / 0.55)
                v_scale_raw = min(v_scale_raw, 1.0 - 1.2 * tilt_a)

            v_scale = min(v_scale_raw, v_scale_prev + 0.25)
            v_scale_prev = v_scale
            v_cmd = (0.50 * speed_scale * v_scale) * dir_flip

            _, r_tcp = self.env.get_site_pose(self.env.tcp_site_id[arm])
            w_cmd = 0.8 * rotmat_to_rotvec(rot_e @ r_tcp.T)
            q_arm = self.ik.step_differential_ik(
                arm,
                v_cmd,
                w_cmd,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.075 if v_scale >= 0.0 else 0.032,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_arm,
                rot_weight=0.12,
                safe_margin=0.014,
            )
            if f_mag > f_cap + 2.0 or tilt_deg > 2.50:
                q_live_e = self.env.get_arm_qpos(arm)
                q_arm = q_arm + 0.45 * (q_live_e - q_arm)
            # Keep jaws locked firmly closed throughout ear peel (never release under load!).
            open_frac = max(0.0, open_frac - 0.04)

            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            self.brace.hold_step()
            step_cb(SkillPhase.EAR_PEEL)

        # 4. Open jaws FIRST (14 ticks clearing delay) then lift slightly clear while keeping L brace!
        for _ in range(14):
            open_frac = min(1.0, open_frac + 0.20)
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            self.brace.hold_step()
            step_cb(SkillPhase.REGRASP)

        p_now, r_now = self.env.get_site_pose(self.env.tcp_site_id[arm])
        p_clr = p_now - 0.08 * z_ent + np.array([0.0, 0.0, 0.06])
        _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_clr,
            r_now,
            "tcp",
            1.0,
            SkillPhase.REGRASP,
            step_cb,
            max_speed_mps=0.30,
            pos_tol_m=0.018,
            rot_tol_rad=0.25,
            max_steps=24,
            allow_tank_contact=False,
            safe_margin=0.014,
            brace_hold_cb=self.brace.hold_step,
        )
        return sum(1 for eq in ear_eqs if not self.env.data.eq_active[eq]) > 0

    def acquire_straddle_clamp(
        self,
        arm: str,
        flash_side: str,
        from_end: str,
        spec: EpisodeSpec,
        step_cb: Callable[[SkillPhase], None],
        *,
        col_offset: int = 0,
        inject_approach_offset: bool = False,
        phase_approach: SkillPhase = SkillPhase.APPROACH,
        max_retries: int = 2,
    ) -> tuple[bool, np.ndarray, float, dict[str, Any]]:
        """Approach live crack-tip lip, close jaws to verified dual-sided straddle.

        If ``inject_approach_offset`` is True (``RecoveryKind.APPROACH_OFFSET``),
        applies ``spec.approach_offset_xyz_m`` on attempt 0 so the controller detects
        the resulting miss/one-sided touch and executes closed-loop recovery.
        """
        q_arm = self.env.get_arm_qpos(arm).copy()
        open_frac = 1.0
        dz_corr = 0.0
        bite_depth = 0.056 if flash_side == "neg_y" else 0.048
        min_tcp_z = self.env.station_spec.table_height_m + (
            0.084 if flash_side == "neg_y" else 0.0685
        )

        frenet = _choose_exposed_lip_frenet(
            self.env, flash_side, from_end=from_end, col_offset=col_offset
        )
        for attempt in range(max_retries + 1):
            frenet = _choose_exposed_lip_frenet(
                self.env, flash_side, from_end=from_end, col_offset=col_offset
            )
            p_lip = np.asarray(frenet["lip_pos_3"], dtype=np.float64)
            n_out = _normalize(frenet["n_out"], np.array([0.0, -1.0, 0.0]))
            n_sheet = _normalize(frenet["n_sheet"], np.array([0.0, 0.0, 1.0]))
            if n_sheet[2] < 0.0:
                n_sheet = -n_sheet

            # Gentle horizontal entry (4.5 deg on neg_y, 3 deg on pos_y) so jaw1 (lower)
            # cleanly slides UNDER the flash lip and jaw2 (upper) cleanly slides OVER it.
            pitch_rad = 0.08 if flash_side == "neg_y" else 0.05
            rot_clamp = self.ik.clamp_orientation(
                n_out, n_sheet, arm, pitch_into_sheet_rad=pitch_rad
            )
            z_ax = rot_clamp[:, 2]

            offset = np.zeros(3, dtype=np.float64)
            if attempt == 0 and inject_approach_offset:
                offset = np.asarray(spec.approach_offset_xyz_m, dtype=np.float64)

            p_bite = p_lip + bite_depth * z_ax + offset + np.array([0.0, 0.0, dz_corr])
            p_bite[2] = max(float(p_bite[2]), min_tcp_z)
            # Pre-bite sits straight back along -z_ax at lip height (+4 mm) so horizontal
            # slide-in straddles the lip cleanly without the lower jaw landing on top of the sheet.
            pre_backoff = 0.105 if flash_side == "pos_y" else 0.095
            p_pre = (
                p_lip
                - pre_backoff * z_ax
                + offset
                + np.array([0.0, 0.0, dz_corr + 0.004])
            )
            p_pre[2] = max(float(p_pre[2]), min_tcp_z + 0.006)
            # Hover straight above p_pre (never pulling backward into shoulder_roll_link!).
            _, u_fwd, _, _ = self.env.get_base_frame()
            p_sh_arm = self.env.data.xpos[self.ik.shoulder_body_id[arm]]
            p_hover = p_pre + np.array([0.0, 0.0, 0.13])
            fwd_off = float(np.dot(p_hover - p_sh_arm, u_fwd))
            if fwd_off < 0.28:
                p_hover = p_hover + (0.28 - fwd_off) * u_fwd

            cur_phase = phase_approach if attempt == 0 else SkillPhase.RECOVERY
            q_seed = self.ik.ergo_seed[arm] if attempt == 0 else q_arm
            ik_bite = self.ik.solve_arm_ik(
                arm,
                p_bite,
                rot_clamp,
                site_kind="tcp",
                q_init=q_seed,
                rot_weight=0.35,
                max_iters=32,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.014,
                allow_reseed=False,
            )
            ik_pre = self.ik.solve_arm_ik(
                arm,
                p_pre,
                rot_clamp,
                site_kind="tcp",
                q_init=ik_bite.q,
                rot_weight=0.32,
                max_iters=24,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.016,
            )
            ik_hover = self.ik.solve_arm_ik(
                arm,
                p_hover,
                rot_clamp,
                site_kind="tcp",
                q_init=ik_pre.q,
                rot_weight=0.25,
                max_iters=24,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.018,
            )

            if attempt == 0:
                q_arm = _safe_move_joint_guarded(
                    self.env,
                    self.ik,
                    arm,
                    ik_hover.q,
                    1.0,
                    cur_phase,
                    step_cb,
                    max_step_rad=0.055,
                    allow_tank_contact=False,
                    avoid_flash_zone=True,
                    brace_hold_cb=self.brace.hold_step,
                )

            q_arm = _safe_move_joint_guarded(
                self.env,
                self.ik,
                arm,
                ik_pre.q,
                1.0,
                cur_phase,
                step_cb,
                max_step_rad=0.045,
                allow_tank_contact=False,
                avoid_flash_zone=False,
                brace_hold_cb=self.brace.hold_step,
            )
            # Gentle force-guarded Cartesian slide into lip (stops if >34 N so open jaws
            # clear stiff cooled lips without snagging or tearing seams unclamped).
            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_bite,
                rot_clamp,
                "tcp",
                1.0,
                cur_phase,
                step_cb,
                max_speed_mps=0.16,
                pos_tol_m=0.008,
                rot_tol_rad=0.12,
                max_steps=50,
                max_dq_rad=0.035,
                allow_tank_contact=False,
                safe_margin=0.014,
                stop_on_force_n=34.0,
                brace_hold_cb=self.brace.hold_step,
            )

            # Contact-aware firm jaw closure accounting for ~93 ms GripperDelayFilter deadtime.
            # Never exit while gripper is still half-open (> 0.25) so sheet never slips on peel,
            # and abort early if one-sided jaw contact builds force (>= 10 N) so we re-center Z
            # before tearing unclamped seams.
            open_frac = 1.0
            target_fn = 175.0
            max_fn = 240.0
            arm_idx = 0 if arm == "L" else 1
            one_sided_ticks = 0
            for _ in range(65):
                jaw = self.env.get_jaw_straddle(arm, flash_side)
                straddled = bool(jaw["straddled"])
                n1 = int(jaw["jaw1_contacts"])
                n2 = int(jaw["jaw2_contacts"])
                fn = float(jaw["total_force_n"])
                g_meas = float(self.env.read_gripper_open_frac()[arm_idx])

                if (
                    straddled
                    and fn >= target_fn
                    and open_frac <= 0.25
                    and g_meas <= 0.38
                ):
                    if fn > max_fn:
                        open_frac = min(1.0, open_frac + 0.020)
                        self.env.command_arm(arm, q_arm)
                        self.env.command_gripper(arm, open_frac)
                        self.brace.hold_step()
                        step_cb(SkillPhase.CLAMP)
                    break

                if (
                    (not straddled)
                    and (n1 > 0 or n2 > 0)
                    and fn >= 8.0
                    and attempt < max_retries
                ):
                    one_sided_ticks += 1
                    if one_sided_ticks >= 4:
                        break
                else:
                    one_sided_ticks = 0

                if n1 == 0 and n2 == 0:
                    d_open = 0.085
                elif not straddled:
                    d_open = 0.045
                elif fn < 130.0 or open_frac > 0.22:
                    d_open = 0.032
                else:
                    d_open = 0.016

                open_frac = max(0.0, open_frac - d_open)
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self.brace.hold_step()
                step_cb(SkillPhase.CLAMP)
                if open_frac <= 1e-4 and fn >= 95.0 and straddled and g_meas <= 0.25:
                    break

            # 4 settle ticks so GripperDelayFilter completes closure and both serrated jaws lock.
            for _ in range(4):
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self.brace.hold_step()
                step_cb(SkillPhase.CLAMP)

            jaw = self.env.get_jaw_straddle(arm, flash_side)
            straddled = bool(jaw["straddled"])
            fn = float(jaw["total_force_n"])
            n1 = int(jaw["jaw1_contacts"])
            n2 = int(jaw["jaw2_contacts"])
            if straddled and fn >= 75.0:
                return True, q_arm, open_frac, frenet

            # Retry with closed-loop Z & bite-depth correction.
            if attempt < max_retries:
                for _ in range(14):
                    open_frac = min(1.0, open_frac + 0.20)
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self.brace.hold_step()
                    step_cb(SkillPhase.RECOVERY)

                # Back STRAIGHT OUT along -z_ax at current height (NEVER lifting under the sheet!).
                p_tcp_b, r_tcp_b = self.env.get_site_pose(self.env.tcp_site_id[arm])
                p_back = p_tcp_b - 0.10 * z_ax
                p_back[2] = max(float(p_tcp_b[2]), min_tcp_z)
                q_arm = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_back,
                    r_tcp_b,
                    "tcp",
                    1.0,
                    SkillPhase.RECOVERY,
                    step_cb,
                    max_speed_mps=0.28,
                    pos_tol_m=0.015,
                    rot_tol_rad=0.18,
                    max_steps=30,
                    allow_tank_contact=False,
                    safe_margin=0.016,
                    stop_on_force_n=25.0,
                    brace_hold_cb=self.brace.hold_step,
                )
                p_tcp_now, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
                frenet_now = self.env.get_crack_tip_frenet(
                    flash_side, from_end=from_end, col_offset=col_offset
                )
                p_lip_now = np.asarray(frenet_now["lip_pos_3"], dtype=np.float64)
                if attempt == 0 and inject_approach_offset:
                    # Attempt 1 clears the injected offset automatically; avoid double-correcting.
                    dz_corr = 0.0
                elif n1 > n2:
                    # finger1 (lower jaw on BOTH L and R at clamp_orientation) hit top of sheet -> lower TCP.
                    dz_corr -= 0.014
                elif n2 > n1:
                    # finger2 (upper jaw on BOTH L and R) hit bottom of sheet -> raise TCP.
                    dz_corr += 0.014
                else:
                    # Missed in air: steer directly toward live lip height and deepen bite slightly.
                    dz_corr = float(np.clip(p_lip_now[2] - p_tcp_now[2], -0.018, 0.020))
                    bite_depth = min(0.056, bite_depth + 0.006)
                dz_corr = float(np.clip(dz_corr, -0.028, 0.028))

        jaw = self.env.get_jaw_straddle(arm, flash_side)
        return (
            bool(jaw["straddled"] and float(jaw["total_force_n"]) >= 40.0),
            q_arm,
            open_frac,
            frenet,
        )

    def peel_loop(
        self,
        arm: str,
        flash_side: str,
        from_end: str,
        spec: EpisodeSpec,
        q_arm: np.ndarray,
        open_frac: float,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_steps: int = 900,
        max_regrasps: int = 4,
    ) -> tuple[bool, np.ndarray, float, int]:
        """Execute force-capped velocity-admittance crack-tip peel with auto re-grasp."""
        q_arm = np.asarray(q_arm, dtype=np.float64).copy()
        open_frac = float(open_frac)

        is_cooled = spec.thermal_state == "cooled"
        if flash_side == "neg_y":
            f_soft = 52.0 if is_cooled else 48.0
            f_cap = 65.0 if is_cooled else 62.0
        else:
            f_soft = 42.0 if is_cooled else 39.0
            f_cap = 58.0 if is_cooled else 54.0
        # On neg_y, keeping out-of-plane angle >= 72 deg unlocks CAD Omega clips cleanly at < 68 N.
        min_theta_deg = 72.0 if flash_side == "neg_y" else 50.0
        base_theta_rad = math.radians(
            float(np.clip(spec.peel_angle_deg, min_theta_deg, 76.0))
        )
        speed_scale = float(np.clip(spec.peel_speed_scale, 0.75, 1.30))

        regrasps = 0
        slip_injected = False
        stall_ticks = 0
        low_force_ticks = 0
        v_scale_prev = 0.0
        seam_init = self.env.get_seam_state(flash_side)
        last_broken = int(seam_init["broken"])
        target_seams = max(int(spec.target_peel_seams), 6)

        p_sh = self.env.data.xpos[self.ik.shoulder_body_id[arm]].copy()
        min_z = self.env.station_spec.table_height_m + (
            0.086 if flash_side == "neg_y" else 0.065
        )
        _, rot_hold = self.env.get_site_pose(self.env.tcp_site_id[arm])
        rot_hold = rot_hold.copy()

        for tick in range(max_steps):
            seam = self.env.get_seam_state(flash_side)
            broken = int(seam["broken"])
            intact = int(seam["intact"])
            if intact == 0:
                break
            min_stop_ratio = 0.24 if flash_side == "neg_y" else 0.32
            if broken >= target_seams and broken >= int(
                math.ceil(min_stop_ratio * max(int(seam["total"]), 1))
            ):
                # Cleanly reached target peel count while keeping episodes crisp and high-yield.
                break

            if broken > last_broken:
                last_broken = broken
                stall_ticks = 0
            else:
                stall_ticks += 1

            # Optional structured mid-peel slip injection & force-guarded in-place re-bite recovery.
            if (
                spec.recovery_kind == RecoveryKind.MID_PEEL_SLIP_REBITE
                and not slip_injected
                and broken >= 1
                and tick >= 12
            ):
                slip_injected = True
                # 1. Realistic jaw slip: partially open jaws while arm holds position.
                for _ in range(5):
                    open_frac = min(0.46, open_frac + 0.08)
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self.brace.hold_step()
                    step_cb(SkillPhase.RECOVERY)
                # 2. Gentle force- & clearance-guarded in-place re-bite along TCP +Z.
                _, r_cur_s = self.env.get_site_pose(self.env.tcp_site_id[arm])
                z_cur_s = r_cur_s[:, 2]
                for _ in range(4):
                    f_reb, _ = _ext_wrench_world(self.env, arm)
                    if float(np.linalg.norm(f_reb)) > 28.0:
                        break
                    if (
                        self.ik.min_clearance(
                            self.env.data, arm, allow_tank_contact=False
                        )
                        < 0.018
                    ):
                        break
                    q_arm = self.ik.step_differential_ik(
                        arm,
                        0.04 * z_cur_s,
                        None,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.020,
                        check_clearance=True,
                        allow_tank_contact=False,
                        q_cur=q_arm,
                        safe_margin=0.016,
                    )
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self.brace.hold_step()
                    step_cb(SkillPhase.REGRASP)
                for _ in range(28):
                    jaw_r = self.env.get_jaw_straddle(arm, flash_side)
                    if (
                        bool(jaw_r["straddled"])
                        and float(jaw_r["total_force_n"]) >= 185.0
                        and open_frac <= 0.22
                    ):
                        break
                    open_frac = max(0.0, open_frac - 0.045)
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self.brace.hold_step()
                    step_cb(SkillPhase.REGRASP)
                regrasps += 1
                low_force_ticks = 0
                v_scale_prev = 0.0
                continue

            frenet = self.env.get_crack_tip_frenet(
                flash_side, from_end=from_end, col_offset=0
            )
            p_tip = np.asarray(frenet["pos_3"], dtype=np.float64)
            t_seam = _normalize(frenet["t_seam"], np.array([-1.0, 0.0, 0.0]))
            n_sheet = _normalize(frenet["n_sheet"], np.array([0.0, 0.0, 1.0]))
            if n_sheet[2] < 0.0:
                n_sheet = -n_sheet
            n_out = _normalize(frenet["n_out"], np.array([0.0, -1.0, 0.0]))
            is_clip = bool(frenet.get("is_clip", False))
            is_ear = bool(frenet.get("is_ear", False))

            p_tcp, r_tcp = self.env.get_site_pose(self.env.tcp_site_id[arm])
            jaw = self.env.get_jaw_straddle(arm, flash_side)
            straddled = bool(jaw["straddled"])
            fn_jaw = float(jaw["total_force_n"])
            span = float(np.linalg.norm(p_tcp - p_tip))
            reach_dist = float(np.linalg.norm(p_tcp - p_sh))

            if not straddled or fn_jaw < 12.0:
                low_force_ticks += 1
            else:
                low_force_ticks = 0

            # Automatic re-grasp trigger: jaw slip, long span, near reach limit, or prolonged stall.
            max_span_m = 0.29 if flash_side == "pos_y" else 0.44
            min_gate_seams = 5 if flash_side == "pos_y" else 7
            # If we already peeled past the target seam threshold and hit a span/reach/stall
            # ceiling, finish cleanly rather than forcing a mid-sheet regrasp near the brace arm.
            if (
                stall_ticks >= 160
                or reach_dist > 0.82
                or (tick >= 40 and span > max_span_m)
            ) and broken >= min_gate_seams:
                break
            need_regrasp = (
                low_force_ticks >= 4
                or (tick >= 40 and span > max_span_m)
                or reach_dist > 0.82
                or stall_ticks >= 160
            )
            if need_regrasp:
                # Re-check seam count in case momentum finished target_seams during slip.
                seam_now = self.env.get_seam_state(flash_side)
                if (
                    int(seam_now["broken"]) >= target_seams
                    or int(seam_now["intact"]) == 0
                ):
                    break
                if regrasps >= max_regrasps:
                    break
                regrasps += 1
                stall_ticks = 0
                low_force_ticks = 0

                # Open jaws cleanly (clearing ~93 ms GripperDelayFilter) before re-acquiring.
                for _ in range(14):
                    open_frac = min(1.0, open_frac + 0.20)
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self.brace.hold_step()
                    step_cb(SkillPhase.REGRASP)

                # Back straight OUT horizontally away from sheet FIRST (never lifting under the sheet
                # with open jaws), then lift clear before re-approaching.
                p_tcp_r, r_tcp_r = self.env.get_site_pose(self.env.tcp_site_id[arm])
                z_tcp_r = r_tcp_r[:, 2]
                p_back_r = p_tcp_r - 0.10 * z_tcp_r
                q_arm = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_back_r,
                    r_tcp_r,
                    "tcp",
                    1.0,
                    SkillPhase.REGRASP,
                    step_cb,
                    max_speed_mps=0.26,
                    pos_tol_m=0.018,
                    rot_tol_rad=0.25,
                    max_steps=24,
                    allow_tank_contact=False,
                    safe_margin=0.016,
                    stop_on_force_n=25.0,
                    brace_hold_cb=self.brace.hold_step,
                )
                p_tcp_r2, r_tcp_r2 = self.env.get_site_pose(self.env.tcp_site_id[arm])
                p_retreat = p_tcp_r2 + np.array([0.0, 0.0, 0.11], dtype=np.float64)
                q_arm = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_retreat,
                    r_tcp_r2,
                    "tcp",
                    1.0,
                    SkillPhase.REGRASP,
                    step_cb,
                    max_speed_mps=0.28,
                    pos_tol_m=0.018,
                    rot_tol_rad=0.25,
                    max_steps=22,
                    allow_tank_contact=False,
                    safe_margin=0.016,
                    brace_hold_cb=self.brace.hold_step,
                )

                ok_g, q_arm, open_frac, _ = self.acquire_straddle_clamp(
                    arm,
                    flash_side,
                    from_end,
                    spec,
                    step_cb,
                    col_offset=0,
                    inject_approach_offset=False,
                    phase_approach=SkillPhase.REGRASP,
                    max_retries=2,
                )
                v_scale_prev = 0.0
                if not ok_g:
                    break
                _, rot_hold = self.env.get_site_pose(self.env.tcp_site_id[arm])
                rot_hold = rot_hold.copy()
                continue

            # Compute peel direction in rigid tank + crack-tip Frenet frame.
            # Using rigid tank +Z as peel normal prevents deformed-sheet tilt from dragging
            # TCP horizontally over the tank or into the bracing arm, and guarantees true
            # out-of-plane angle > 55 deg (unlocking Omega clips > 32 deg & pos_y corners > 25 deg).
            theta = base_theta_rad
            if is_clip:
                # Steep out-of-plane peel (> 68 deg) unlocks CAD Omega-keyhole clips at < 60 N.
                theta = max(theta, math.radians(72.0))
            sticky_adapt = (
                spec.recovery_kind == RecoveryKind.STICKY_STALL_ADAPT
                and stall_ticks > 30
            ) or stall_ticks > 55
            if sticky_adapt:
                theta = min(math.radians(80.0), theta + math.radians(10.0))

            task = getattr(self.env, "task", None)
            if task is not None:
                n_up = _normalize(task.tank_rotmat()[:, 2], np.array([0.0, 0.0, 1.0]))
                p_tank_c = self.env.data.xpos[task.tank_body]
                out_from_tank = p_tip - p_tank_c
                out_from_tank[2] = 0.0
                n_away = _normalize(out_from_tank, n_out)
            else:
                n_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                n_away = _normalize(np.array([n_out[0], n_out[1], 0.0]), n_out)

            # Project seam tangent to the horizontal plane and limit forward lead ahead of
            # the active crack tip so tension concentrates on the crack tip (1.0x) rather
            # than running ahead into 2.5x-shielded interior nodes or the bracing arm.
            t_horiz = t_seam - float(np.dot(t_seam, n_up)) * n_up
            t_horiz = _normalize(t_horiz, t_seam)
            lead_m = float(np.dot(p_tcp - p_tip, t_horiz))
            if flash_side == "neg_y" and broken >= 1:
                # Once col 24 pops, maintain strong along-seam (-X) pull so the +X ear
                # unloads and tension drives straight through unshielded col 23 -> 18.
                t_weight = max(0.55, math.cos(theta))
            elif lead_m > 0.06:
                t_weight = 0.0
            elif lead_m > 0.02:
                t_weight = math.cos(theta) * (1.0 - (lead_m - 0.02) / 0.04)
            else:
                t_weight = math.cos(theta)

            dir_raw = t_weight * t_horiz + math.sin(theta) * n_up + 0.24 * n_away
            if sticky_adapt:
                wiggle = 0.16 * math.sin(0.25 * tick)
                dir_raw = dir_raw + wiggle * n_away
            dir_peel = _normalize(dir_raw, n_up)
            # Never command TCP downward into the tabletop.
            if p_tcp[2] < min_z + 0.03 and dir_peel[2] < 0.25:
                dir_peel = _normalize(dir_peel + np.array([0.0, 0.0, 0.45]))

            if is_ear:
                v_nom = max(0.36, 0.36 * speed_scale)
                phase = SkillPhase.EAR_PEEL
            elif is_clip:
                # Slow gently onto Omega clips so slack->taut shock never spikes > 75 N.
                v_nom = 0.16 * speed_scale
                phase = SkillPhase.CLIP_POP
            else:
                v_nom = (0.25 if flash_side == "neg_y" else 0.26) * speed_scale
                phase = SkillPhase.SEAM_PEEL
            if sticky_adapt:
                phase = SkillPhase.RECOVERY

            # C0-continuous force-capped velocity admittance.
            f_w, t_site = _ext_wrench_world(self.env, arm)
            f_mag = float(np.linalg.norm(f_w))
            t_mag = float(np.linalg.norm(t_site))
            _, _, _, tilt_deg = self.env.get_tank_pose_se2()

            if f_mag <= f_soft:
                v_scale_raw = 1.0
            elif f_mag <= f_cap:
                alpha = (f_mag - f_soft) / max(f_cap - f_soft, 1.0)
                v_scale_raw = 1.0 - alpha
            else:
                over = f_mag - f_cap
                v_scale_raw = -min(0.55, 0.08 * over)

            # Additional wrist-torque and smooth tank-tilt guards (keeps tilt < 2.6 deg).
            if t_mag > 16.0:
                v_scale_raw = min(v_scale_raw, -0.25)
            if tilt_deg > 1.8:
                tilt_alpha = min(1.0, (tilt_deg - 1.8) / 0.7)
                v_scale_raw = min(v_scale_raw, 1.0 - 1.25 * tilt_alpha)

            # Rate-limit forward acceleration so slack->taut never spikes wrist force.
            if v_scale_raw > v_scale_prev + 0.12:
                v_scale = v_scale_prev + 0.12
            else:
                v_scale = v_scale_raw
            v_scale_prev = v_scale

            v_cmd = (v_nom * v_scale) * dir_peel

            # Hold the verified dual-jaw straddle orientation (do not chase floppy sheet normals,
            # which pries one jaw off the sheet and drops clamped_break_ratio!).
            w_cmd = 0.7 * rotmat_to_rotvec(rot_hold @ r_tcp.T)

            dq_lim = 0.024 if is_clip else (0.048 if v_scale >= 0.0 else 0.036)
            q_next = self.ik.step_differential_ik(
                arm,
                v_cmd,
                w_cmd,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=dq_lim,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_arm,
                rot_weight=0.14,
                safe_margin=0.014,
            )
            # Release PD spring windup smoothly once force exceeds f_cap so clip pops
            # stay cleanly below the 75 N single-arm ceiling while still breaking at ~54-60 N.
            if f_mag > f_cap:
                q_live_arm = self.env.get_arm_qpos(arm)
                bleed = float(np.clip(0.24 + 0.08 * (f_mag - f_cap), 0.24, 0.75))
                q_next = q_next + bleed * (q_live_arm - q_next)
            q_arm = q_next

            # Keep jaws locked firmly closed throughout peel so both serrated jaws maintain
            # continuous dual-sided contact (clamped_break_ratio >= 0.90).
            open_frac = max(0.0, open_frac - 0.04)

            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            f_brace = self.brace.hold_step()
            if f_brace > 47.5:
                v_scale_prev = min(v_scale_prev, 0.0)
            step_cb(phase)

            # Hard safety relief well before the 75 N / 3 deg limits.
            f_hard = 67.5 if flash_side == "neg_y" else 62.0
            if f_mag > f_hard or tilt_deg > 2.45:
                q_live_arm = self.env.get_arm_qpos(arm)
                q_arm = q_arm + 0.60 * (q_live_arm - q_arm)
                for _ in range(3):
                    q_arm = self.ik.step_differential_ik(
                        arm,
                        -0.16 * dir_peel,
                        None,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.032,
                        check_clearance=True,
                        allow_tank_contact=False,
                        q_cur=q_arm,
                        safe_margin=0.014,
                    )
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self.brace.hold_step()
                    step_cb(SkillPhase.RECOVERY)

        seam_end = self.env.get_seam_state(flash_side)
        return (
            int(seam_end["broken"]) > int(seam_init["broken"]),
            q_arm,
            open_frac,
            regrasps,
        )

    def drop_and_retreat(
        self,
        arm: str,
        q_arm: np.ndarray,
        open_frac: float,
        step_cb: Callable[[SkillPhase], None],
    ) -> None:
        """Open jaws cleanly first (never yanking remaining seams), lift clear, then release brace."""
        # 1. Release jaws fully FIRST (14 ticks = 0.28 s to clear GripperDelayFilter deadtime).
        for _ in range(14):
            open_frac = min(1.0, open_frac + 0.20)
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            self.brace.hold_step()
            step_cb(SkillPhase.CARRY_DROP)

        # 2. Lift peel arm gently +10 cm straight UP in open air (zero flash snagging!).
        p_tcp, r_tcp = self.env.get_site_pose(self.env.tcp_site_id[arm])
        p_lift = p_tcp + np.array([0.0, -0.04, 0.10], dtype=np.float64)
        q_arm = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_lift,
            r_tcp,
            "tcp",
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.30,
            pos_tol_m=0.015,
            rot_tol_rad=0.25,
            max_steps=25,
            allow_tank_contact=False,
            safe_margin=0.016,
            brace_hold_cb=self.brace.hold_step,
        )

        # 3. Release brace pad gently upward.
        self.brace.release(step_cb, hold_other_arm_q=q_arm)


class TankSlideAlign:
    """Closed-loop silicone-pad sidewall push/pull tank alignment (force <= 45 N)."""

    def __init__(self, env: Any, ik: GuardedDiffIK) -> None:
        self.env = env
        self.ik = ik
        layout = getattr(getattr(env, "task", None), "layout", None) or {}
        raw = layout.get("sidewall_contour_xy") or []
        if len(raw) >= 16:
            pts = np.asarray(raw, dtype=np.float64)
            self._local_contour = np.column_stack([pts, np.full(len(pts), 0.14)])
        else:
            # Fallback rectangular tank sidewall at z_local = 0.14 m.
            pts_l = []
            for y in np.linspace(-0.40, 0.40, 17):
                pts_l.append([-0.22, y, 0.14])
                pts_l.append([0.21, y, 0.14])
            for x in np.linspace(-0.20, 0.18, 9):
                pts_l.append([x, -0.42, 0.14])
                pts_l.append([x, 0.42, 0.14])
            self._local_contour = np.asarray(pts_l, dtype=np.float64)

    def _sidewall_contact_for_push(
        self, push_dir_xy: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find rigid sidewall point whose inward normal aligns best with ``push_dir_xy``."""
        tx, ty, tyaw, _ = self.env.get_tank_pose_se2()
        c, s = math.cos(tyaw), math.sin(tyaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        p0 = np.array([tx, ty, self.env.station_spec.table_height_m], dtype=np.float64)
        pts = p0 + self._local_contour @ R.T
        u = _normalize(np.array([push_dir_xy[0], push_dir_xy[1], 0.0]))
        # Push from the back face opposite to u (minimum projection onto u).
        proj = (pts - p0) @ u
        idx = int(np.argmin(proj))
        p_wall = pts[idx].copy()
        n_out = _normalize(-u)
        return p_wall, n_out

    def align_to_target(
        self,
        target_xy_yaw: tuple[float, float, float],
        step_cb: Callable[[SkillPhase], None],
        *,
        pos_tol_m: float = 0.015,
        max_force_n: float = 42.0,
        max_steps: int = 220,
    ) -> tuple[bool, float]:
        """Slide tank smoothly toward ``target_xy_yaw`` using zero-normal-load sidewall pushes.

        Uses clean horizontal silicone-pad contact on the upper rigid tank sidewalls
        (z_local = 0.25 m, completely above both flashes and with >=15 mm metal/forearm
        clearance) while keeping the non-active arm parked in high ready air so the tank
        never collides with an idle arm:
          - Phase A (X push): L pushes -X wall (+X) or R pushes +X wall (-X).
          - Phase B (+Y push): R pushes robot-facing front wall (+Y) with cam bracket UP.
          - Phase C (-Y pull fallback): bimanual L+R sidewall pinch-slide if needed.
        Works effortlessly at any table friction up to mu=0.35 with F <= 44 N, tilt < 1.5 deg.
        """
        tx_t, ty_t, _ = target_xy_yaw
        x0, y0, _, _ = self.env.get_tank_pose_se2()
        err0 = math.hypot(tx_t - x0, ty_t - y0)
        if err0 <= pos_tol_m:
            return True, 0.0

        th = float(self.env.station_spec.table_height_m)
        q_ready = {s: self.env.get_arm_qpos(s).copy() for s in ("L", "R")}
        np.array([0.0, 1.0, 0.12], dtype=np.float64)

        def _wall_frames() -> tuple[
            np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
        ]:
            cx, cy, cyaw, _ = self.env.get_tank_pose_se2()
            c_y, s_y = math.cos(cyaw), math.sin(cyaw)
            R_t = np.array(
                [[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
            )
            p_t = np.array([cx, cy, th], dtype=np.float64)
            sgn = 1.0 if float(R_t[0, 0]) >= 0.0 else -1.0
            # Exact raycasted vertical sidewall faces of the asymmetric SX12-2 tank with
            # swept maximum-clearance pad orientations (L: 20 mm clr; R: 29 mm clr -> met=0!).
            p_wl = p_t + R_t @ np.array(
                [-0.228 * sgn, -0.24 * sgn, 0.22], dtype=np.float64
            )
            n_wl = _normalize(R_t @ np.array([-1.0 * sgn, 0.0, 0.0], dtype=np.float64))
            p_wr = p_t + R_t @ np.array(
                [0.215 * sgn, -0.24 * sgn, 0.18], dtype=np.float64
            )
            n_wr = _normalize(R_t @ np.array([1.0 * sgn, 0.0, 0.0], dtype=np.float64))
            fwd_l = _normalize(R_t @ np.array([0.0, 1.0 * sgn, 0.0], dtype=np.float64))
            fwd_r = _normalize(
                R_t @ np.array([0.0, 0.707 * sgn, -0.707], dtype=np.float64)
            )
            rot_l = pad_brace_orientation(
                n_wl, "L", forward_hint=fwd_l, jaw_lift_rad=0.22
            )
            rot_r = pad_brace_orientation(
                n_wr, "R", forward_hint=fwd_r, jaw_lift_rad=0.42
            )
            return p_wl, n_wl, rot_l, p_wr, n_wr, rot_r

        def _front_wall_frame(
            arm: str = "R",
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            cx, cy, cyaw, _ = self.env.get_tank_pose_se2()
            c_y, s_y = math.cos(cyaw), math.sin(cyaw)
            R_t = np.array(
                [[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
            )
            p_t = np.array([cx, cy, th], dtype=np.float64)
            sgn = 1.0 if float(R_t[1, 1]) >= 0.0 else -1.0
            # At x=-0.04, z=0.21 the front vertical nose face sits cleanly at y=-0.455.
            x_loc = -0.04 * sgn
            p_wf = p_t + R_t @ np.array([x_loc, -0.455 * sgn, 0.21], dtype=np.float64)
            n_wf = _normalize(R_t @ np.array([0.0, -1.0 * sgn, 0.0], dtype=np.float64))
            fwd_f = _normalize(
                R_t @ np.array([-1.0 * sgn if arm == "R" else 1.0 * sgn, 0.0, 0.0])
            )
            rot_f = pad_brace_orientation(
                n_wf, arm, forward_hint=fwd_f, jaw_lift_rad=0.38
            )
            return p_wf, n_wf, rot_f

        def _single_wall_push(
            push_arm: str,
            frame_fn: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray]],
            done_fn: Callable[[], bool],
            rem_fn: Callable[[], float],
            max_push_ticks: int = 125,
        ) -> None:
            idle_arm = "R" if push_arm == "L" else "L"
            q_idle = q_ready[idle_arm]
            p_w, n_w, rot_w = frame_fn()
            p_pre = p_w + 0.095 * n_w
            p_hov = p_pre.copy()
            p_hov[2] = max(float(p_pre[2]) + 0.20, th + 0.44)

            # 1. Solve ergonomic wrist-branch IK for hover and transit cleanly in high open air
            # so L/R never stall at a wrist joint limit before descending to p_pre.
            ik_hov = self.ik.solve_arm_ik(
                push_arm,
                p_hov,
                rot_w,
                site_kind="pad",
                q_init=self.ik._best_wrist_seed(
                    push_arm, rot_w, "pad", use_scratch_qpos=False
                ),
                rot_weight=0.35,
                max_iters=32,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.020,
                allow_reseed=True,
            )
            q_push = _safe_move_joint_guarded(
                self.env,
                self.ik,
                push_arm,
                ik_hov.q,
                0.0,
                SkillPhase.APPROACH,
                step_cb,
                max_step_rad=0.055,
                allow_tank_contact=False,
                avoid_flash_zone=True,
                hold_other_arm_q=q_idle,
            )
            # 2. Descend vertically to p_pre cleanly outside the tank wall.
            q_push = _move_cartesian_guarded(
                self.env,
                self.ik,
                push_arm,
                p_pre,
                rot_w,
                "pad",
                0.0,
                SkillPhase.APPROACH,
                step_cb,
                max_speed_mps=0.22,
                max_w_rps=2.0,
                pos_tol_m=0.012,
                rot_tol_rad=0.12,
                max_steps=50,
                max_dq_rad=0.042,
                allow_tank_contact=False,
                safe_margin=0.018,
                stop_on_force_n=10.0,
                hold_other_arm_q=q_idle,
            )

            # 3. Gentle horizontal contact touch on rigid tank sidewall (ignore light flash brush).
            # Check done_fn() every tick so low-friction tanks (mu=0.14) that slide during touch
            # stop cleanly at the target instead of overshooting and rotating into the jaw tips!
            for _ in range(85):
                if done_fn():
                    break
                tfn = float(
                    getattr(self.env.task, "_filtered_tank_fn", {}).get(push_arm, 0.0)
                )
                f_w, _ = _ext_wrench_world(self.env, push_arm)
                if tfn >= 8.0 or float(np.linalg.norm(f_w)) >= 22.0:
                    break
                p_w, n_w, rot_w = frame_fn()
                p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[push_arm])
                err_tan = (p_w - p_pad) - float(np.dot(p_w - p_pad, n_w)) * n_w
                v_tan = np.clip(3.2 * err_tan, -0.04, 0.04)
                v_cmd = -0.065 * n_w + v_tan
                w_cmd = 2.0 * rotmat_to_rotvec(rot_w @ r_pad.T)
                live_clr = self.ik.min_clearance(
                    self.env.data, push_arm, allow_tank_contact=True
                )
                q_push = self.ik.step_differential_ik(
                    push_arm,
                    v_cmd,
                    w_cmd,
                    site_kind="pad",
                    dt=0.02,
                    max_dq_rad=0.028,
                    check_clearance=(live_clr < 0.015),
                    allow_tank_contact=True,
                    q_cur=q_push,
                    rot_weight=0.48,
                    safe_margin=0.012,
                )
                self.env.command_arm(push_arm, q_push)
                self.env.command_arm(idle_arm, q_idle)
                self.env.command_gripper(push_arm, 0.0)
                self.env.command_gripper(idle_arm, 1.0)
                step_cb(SkillPhase.ALIGN_TANK)

            # 4. Force-regulated horizontal push along -n_w (strictly capped <= 42 N).
            for _ in range(max_push_ticks):
                if done_fn():
                    break
                p_w, n_w, rot_w = frame_fn()
                p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[push_arm])
                f_w, _ = _ext_wrench_world(self.env, push_arm)
                f_mag = float(np.linalg.norm(f_w))
                _, _, _, tilt_deg = self.env.get_tank_pose_se2()
                rem = abs(rem_fn())

                if f_mag > max_force_n or tilt_deg > 1.7:
                    v_in = -0.040 * max(1.0, (f_mag - max_force_n) * 0.25)
                elif f_mag > 36.0:
                    v_in = 0.045
                else:
                    v_in = min(0.18, max(0.10, 2.2 * rem))

                err_tan = (p_w - p_pad) - float(np.dot(p_w - p_pad, n_w)) * n_w
                v_tan = np.clip(3.2 * err_tan, -0.04, 0.04)
                v_cmd = -v_in * n_w + v_tan
                w_cmd = 2.0 * rotmat_to_rotvec(rot_w @ r_pad.T)
                live_clr = self.ik.min_clearance(
                    self.env.data, push_arm, allow_tank_contact=True
                )
                q_push = self.ik.step_differential_ik(
                    push_arm,
                    v_cmd,
                    w_cmd,
                    site_kind="pad",
                    dt=0.02,
                    max_dq_rad=0.028,
                    check_clearance=(live_clr < 0.015),
                    allow_tank_contact=True,
                    q_cur=q_push,
                    rot_weight=0.48,
                    safe_margin=0.012,
                )
                if f_mag > max_force_n + 2.0:
                    q_live = self.env.get_arm_qpos(push_arm)
                    q_push = q_push + 0.35 * (q_live - q_push)
                self.env.command_arm(push_arm, q_push)
                self.env.command_arm(idle_arm, q_idle)
                self.env.command_gripper(push_arm, 0.0)
                self.env.command_gripper(idle_arm, 1.0)
                step_cb(SkillPhase.ALIGN_TANK)

            # 5. Immediately zero PD spring preload (snap q_push to live qpos) and back off
            # cleanly along +n_w with jaws CLOSED so tank stops at target with zero jaw contact!
            q_push = self.env.get_arm_qpos(push_arm).copy()
            p_w, n_w, rot_w = frame_fn()
            for _ in range(18):
                _, r_pad = self.env.get_site_pose(self.env.pad_site_id[push_arm])
                w_cmd = 1.6 * rotmat_to_rotvec(rot_w @ r_pad.T)
                q_push = self.ik.step_differential_ik(
                    push_arm,
                    0.34 * n_w + np.array([0.0, 0.0, 0.08], dtype=np.float64),
                    w_cmd,
                    site_kind="pad",
                    dt=0.02,
                    max_dq_rad=0.055,
                    check_clearance=True,
                    allow_tank_contact=True,
                    q_cur=q_push,
                    rot_weight=0.30,
                    safe_margin=0.016,
                )
                self.env.command_arm(push_arm, q_push)
                self.env.command_arm(idle_arm, q_idle)
                # Keep jaws closed while backing off the tank wall so jaw tips never swing into the hull!
                self.env.command_gripper(push_arm, 0.0)
                self.env.command_gripper(idle_arm, 1.0)
                step_cb(SkillPhase.RETREAT)

            # Lift to high open air before returning to ready posture (never sweeps across tank).
            p_pad_now, _ = self.env.get_site_pose(self.env.pad_site_id[push_arm])
            p_lift = p_pad_now + 0.04 * n_w
            p_lift[2] = max(float(p_pad_now[2]) + 0.14, th + 0.44)
            _move_cartesian_guarded(
                self.env,
                self.ik,
                push_arm,
                p_lift,
                None,
                "pad",
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.38,
                pos_tol_m=0.025,
                max_steps=30,
                allow_tank_contact=False,
                safe_margin=0.018,
                hold_other_arm_q=q_idle,
            )

        # Phase A: Direct horizontal X sidewall push (L pushes +X, R pushes -X).
        cx, cy, _, _ = self.env.get_tank_pose_se2()
        dx_init = tx_t - cx
        if abs(dx_init) > 0.015:
            p_arm = "L" if dx_init > 0.0 else "R"

            def _x_frame() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                wl, nl, rl, wr, nr, rr = _wall_frames()
                return (wl, nl, rl) if p_arm == "L" else (wr, nr, rr)

            err_best = [math.hypot(tx_t - cx, ty_t - cy)]

            def _x_done() -> bool:
                nx_c, ny_c, _, _ = self.env.get_tank_pose_se2()
                rem_x = tx_t - nx_c
                if (rem_x <= 0.010) if dx_init > 0.0 else (rem_x >= -0.010):
                    return True
                e_now = math.hypot(tx_t - nx_c, ty_t - ny_c)
                if e_now < err_best[0]:
                    err_best[0] = e_now
                # Stop early if yaw-induced Y drift starts increasing total error after >= 2.8 cm gain.
                return (err0 - err_best[0]) >= 0.028 and e_now > err_best[0] + 0.004

            _single_wall_push(
                p_arm,
                _x_frame,
                done_fn=_x_done,
                rem_fn=lambda: tx_t - self.env.get_tank_pose_se2()[0],
                max_push_ticks=230,
            )

        # Phase B: Direct horizontal +Y push on robot-facing front wall (R arm, cam bracket UP).
        cx, cy, _, _ = self.env.get_tank_pose_se2()
        dy_rem = ty_t - cy
        if dy_rem > 0.018:
            _single_wall_push(
                "R",
                lambda: _front_wall_frame("R"),
                done_fn=lambda: (ty_t - self.env.get_tank_pose_se2()[1]) <= 0.008,
                rem_fn=lambda: ty_t - self.env.get_tank_pose_se2()[1],
                max_push_ticks=230,
            )

        # Phase C: Bimanual -X/+X sidewall pinch-pull ONLY if pure -Y offset remains and
        # Phases A+B haven't already achieved >= 2.5 cm alignment improvement.
        cx, cy, _, _ = self.env.get_tank_pose_se2()
        err_mid = math.hypot(tx_t - cx, ty_t - cy)
        if abs(dx_init) < 0.025 and (ty_t - cy) < -0.025 and (err0 - err_mid) < 0.025:
            p_wl, n_wl, rot_l, p_wr, n_wr, rot_r = _wall_frames()
            ik_l = self.ik.solve_arm_ik(
                "L",
                p_wl + 0.075 * n_wl,
                rot_l,
                site_kind="pad",
                q_init=self.ik._best_wrist_seed(
                    "L", rot_l, "pad", use_scratch_qpos=False
                ),
                rot_weight=0.35,
                max_iters=30,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.016,
                allow_reseed=True,
            )
            ik_r = self.ik.solve_arm_ik(
                "R",
                p_wr + 0.075 * n_wr,
                rot_r,
                site_kind="pad",
                q_init=self.ik._best_wrist_seed(
                    "R", rot_r, "pad", use_scratch_qpos=False
                ),
                rot_weight=0.35,
                max_iters=30,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.016,
                allow_reseed=True,
            )
            q_l = _safe_move_joint_guarded(
                self.env,
                self.ik,
                "L",
                ik_l.q,
                0.0,
                SkillPhase.APPROACH,
                step_cb,
                max_step_rad=0.055,
                allow_tank_contact=False,
                avoid_flash_zone=True,
                hold_other_arm_q=q_ready["R"],
            )
            q_r = _safe_move_joint_guarded(
                self.env,
                self.ik,
                "R",
                ik_r.q,
                0.0,
                SkillPhase.APPROACH,
                step_cb,
                max_step_rad=0.055,
                allow_tank_contact=False,
                avoid_flash_zone=True,
                hold_other_arm_q=q_l,
            )
            squeeze_target = 36.0
            for _ in range(55):
                fl_w, _ = _ext_wrench_world(self.env, "L")
                fr_w, _ = _ext_wrench_world(self.env, "R")
                fn_l = abs(float(np.dot(fl_w, n_wl)))
                fn_r = abs(float(np.dot(fr_w, n_wr)))
                if fn_l >= 28.0 and fn_r >= 28.0:
                    break
                for s, n_w, rot_w, p_w, fn_s, f_vec in (
                    ("L", n_wl, rot_l, p_wl, fn_l, fl_w),
                    ("R", n_wr, rot_r, p_wr, fn_r, fr_w),
                ):
                    q_s = q_l if s == "L" else q_r
                    p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[s])
                    f_mag_s = float(np.linalg.norm(f_vec))
                    v_n = (
                        0.03
                        if f_mag_s > 40.0
                        else (
                            -0.060
                            if fn_s < 4.0
                            else -min(0.032, 0.0022 * max(0.0, squeeze_target - fn_s))
                        )
                    )
                    v_z = float(np.clip(3.0 * (p_w[2] - p_pad[2]), -0.03, 0.03))
                    q_s = self.ik.step_differential_ik(
                        s,
                        v_n * n_w + np.array([0.0, 0.0, v_z]),
                        2.0 * rotmat_to_rotvec(rot_w @ r_pad.T),
                        site_kind="pad",
                        dt=0.02,
                        max_dq_rad=0.026,
                        check_clearance=(
                            self.ik.min_clearance(
                                self.env.data, s, allow_tank_contact=True
                            )
                            < 0.014
                        ),
                        allow_tank_contact=True,
                        q_cur=q_s,
                        rot_weight=0.30,
                        safe_margin=0.012,
                    )
                    if s == "L":
                        q_l = q_s
                    else:
                        q_r = q_s
                self.env.command_arm("L", q_l)
                self.env.command_arm("R", q_r)
                self.env.command_gripper("L", 0.0)
                self.env.command_gripper("R", 0.0)
                step_cb(SkillPhase.ALIGN_TANK)

            for _ in range(min(max_steps, 120)):
                cx, cy, _, tilt_deg = self.env.get_tank_pose_se2()
                if (ty_t - cy) >= -0.008:
                    break
                p_wl, n_wl, rot_l, p_wr, n_wr, rot_r = _wall_frames()
                fl_w, _ = _ext_wrench_world(self.env, "L")
                fr_w, _ = _ext_wrench_world(self.env, "R")
                f_max_pair = max(
                    float(np.linalg.norm(fl_w)), float(np.linalg.norm(fr_w))
                )
                v_y = (
                    0.0
                    if (f_max_pair > max_force_n + 2.0 or tilt_deg > 1.7)
                    else -min(0.085, max(0.045, 1.3 * abs(ty_t - cy)))
                )
                for s, n_w, rot_w, p_w, f_vec in (
                    ("L", n_wl, rot_l, p_wl, fl_w),
                    ("R", n_wr, rot_r, p_wr, fr_w),
                ):
                    q_s = q_l if s == "L" else q_r
                    p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[s])
                    fn_s = abs(float(np.dot(f_vec, n_w)))
                    f_mag_s = float(np.linalg.norm(f_vec))
                    v_n = (
                        min(0.06, 0.005 * max(fn_s - 36.0, f_mag_s - 40.0))
                        if (fn_s > 39.0 or f_mag_s > max_force_n)
                        else -float(
                            np.clip(0.0022 * (squeeze_target - fn_s), -0.03, 0.03)
                        )
                    )
                    v_z = float(
                        np.clip(2.5 * ((p_w[2] + 0.015) - p_pad[2]), -0.02, 0.03)
                    )
                    q_s = self.ik.step_differential_ik(
                        s,
                        v_n * n_w + np.array([0.0, v_y, v_z]),
                        2.0 * rotmat_to_rotvec(rot_w @ r_pad.T),
                        site_kind="pad",
                        dt=0.02,
                        max_dq_rad=0.026,
                        check_clearance=(
                            self.ik.min_clearance(
                                self.env.data, s, allow_tank_contact=True
                            )
                            < 0.014
                        ),
                        allow_tank_contact=True,
                        q_cur=q_s,
                        rot_weight=0.30,
                        safe_margin=0.012,
                    )
                    if s == "L":
                        q_l = q_s
                    else:
                        q_r = q_s
                self.env.command_arm("L", q_l)
                self.env.command_arm("R", q_r)
                self.env.command_gripper("L", 0.0)
                self.env.command_gripper("R", 0.0)
                step_cb(SkillPhase.ALIGN_TANK)

            p_wl, n_wl, rot_l, p_wr, n_wr, rot_r = _wall_frames()
            for _ in range(18):
                for s, n_w, rot_w in (("L", n_wl, rot_l), ("R", n_wr, rot_r)):
                    q_s = q_l if s == "L" else q_r
                    _, r_pad = self.env.get_site_pose(self.env.pad_site_id[s])
                    q_s = self.ik.step_differential_ik(
                        s,
                        0.14 * n_w + np.array([0.0, 0.0, 0.08]),
                        1.8 * rotmat_to_rotvec(rot_w @ r_pad.T),
                        site_kind="pad",
                        dt=0.02,
                        max_dq_rad=0.038,
                        check_clearance=True,
                        allow_tank_contact=True,
                        q_cur=q_s,
                        rot_weight=0.25,
                        safe_margin=0.014,
                    )
                    if s == "L":
                        q_l = q_s
                    else:
                        q_r = q_s
                self.env.command_arm("L", q_l)
                self.env.command_arm("R", q_r)
                self.env.command_gripper("L", 1.0)
                self.env.command_gripper("R", 1.0)
                step_cb(SkillPhase.RETREAT)

        xf, yf, _, _ = self.env.get_tank_pose_se2()
        err_f = math.hypot(tx_t - xf, ty_t - yf)
        improvement = err0 - err_f
        return bool(err_f <= pos_tol_m + 0.015 or improvement >= 0.02), float(
            improvement
        )


class SkillExecutor:
    """High-level executor for all deflashing, funnel, and chained skills with snapshot branching."""

    def __init__(self, env: Any, ik: GuardedDiffIK | None = None) -> None:
        self.env = env
        self.ik = ik if ik is not None else GuardedDiffIK(env)
        self.brace = BimanualBrace(self.env, self.ik)
        self.peel = CrackTipPeel(self.env, self.ik, self.brace)
        self.align = TankSlideAlign(self.env, self.ik)
        self._funnel: Any | None = None
        self._west_flash_pull: Any | None = None
        self._south_flash_pull: Any | None = None
        self._long_peeler: Any | None = None
        self._short_peeler: Any | None = None

    def _get_funnel(self) -> Any:
        """Lazily instantiate the base-frame-equivariant SE(2) planar funnel solver."""
        if self._funnel is None:
            from .funnel_align import PlanarSE2Funnel

            self._funnel = PlanarSE2Funnel(self.env, self.ik)
        return self._funnel

    def _get_west_flash_pull(self) -> Any:
        """Lazily instantiate the zero-tank-contact West flash-pull alignment solver."""
        if self._west_flash_pull is None:
            from .west_flash_pull import WestFlashPullAligner

            self._west_flash_pull = WestFlashPullAligner(self.env, self.ik)
        return self._west_flash_pull

    def _get_south_flash_pull(self) -> Any:
        """Lazily instantiate the zero-tank-contact South flash-pull alignment solver."""
        if self._south_flash_pull is None:
            from .south_flash_pull import SouthFlashPullAligner

            self._south_flash_pull = SouthFlashPullAligner(self.env, self.ik)
        return self._south_flash_pull

    def _get_long_peeler(self) -> Any:
        """Lazily instantiate the two-stage SE(2) equivariant long-flash solver."""
        if self._long_peeler is None:
            from .long_flash_two_stage import TwoStageLongFlashPeeler

            self._long_peeler = TwoStageLongFlashPeeler(self.env, self.ik)
        return self._long_peeler

    def _get_short_peeler(self) -> Any:
        """Lazily instantiate the two-stage alternating short-flash solver."""
        if self._short_peeler is None:
            from .short_flash_two_stage import TwoStageShortFlashPeeler

            self._short_peeler = TwoStageShortFlashPeeler(self.env, self.ik)
        return self._short_peeler

    def _select_flash_and_end(self, spec: EpisodeSpec) -> tuple[str, str]:
        """Select ``(flash_side, from_end)`` respecting clip-lock physics and tank yaw."""
        if spec.skill in (SkillKind.PEEL_SHORT_FIXED, SkillKind.PEEL_SHORT_WEST):
            return "pos_y", "neg_x"
        if spec.skill == SkillKind.RECOVERY_PEEL:
            _, u_fwd, _, _ = self.env.get_base_frame()
            byaw = math.atan2(float(u_fwd[1]), float(u_fwd[0]))
            _, _, yaw, _ = self.env.get_tank_pose_se2()
            if abs(_wrap_angle(yaw - (byaw + 0.5 * math.pi))) < 0.5 * math.pi:
                return "pos_y", "neg_x"
            return "neg_y", "pos_x"
        # Long flash (neg_y) MUST start from +X end (ear -> front apron -> -X clips) to avoid 3.6x lock!
        return "neg_y", "pos_x"

    def _execute_chained_cycle(
        self,
        spec: EpisodeSpec,
        *,
        is_west: bool,
        use_flash_pull: bool = False,
        capture_branch_snapshot: bool = False,
    ) -> RolloutResult:
        """Run alignment into target feasible basin and seamlessly continue into peeling."""
        prev_vel_ff = bool(getattr(self.env, "use_vel_ff", False))
        if hasattr(self.env, "set_use_vel_ff"):
            self.env.set_use_vel_ff(True)
        elif hasattr(self.env, "use_vel_ff"):
            self.env.use_vel_ff = True
        try:
            self.env.reset_episode(spec)
            init_qpos = self.env.data.qpos.copy()
            init_qvel = self.env.data.qvel.copy()
            init_eq_active = self.env.data.eq_active.astype(np.uint8).copy()
            steps: list[dict[str, Any]] = []

            def _raw_step_cb(phase: SkillPhase) -> None:
                steps.append(self.env.step_control(n_substeps=10, phase=phase))

            if use_flash_pull:
                aligner = (
                    self._get_west_flash_pull()
                    if is_west
                    else self._get_south_flash_pull()
                )
                _step_cb = (
                    aligner._wrap_f32_step_cb(_raw_step_cb)
                    if hasattr(aligner, "_wrap_f32_step_cb")
                    else _raw_step_cb
                )
                align_res = aligner.align_current_state(
                    spec,
                    steps=steps,
                    step_cb=_step_cb,
                    init_qpos=init_qpos,
                    init_qvel=init_qvel,
                    init_eq_active=init_eq_active,
                )
                funnel_metrics: dict[str, Any] = {"base_y_glide_m": 0.0}
                for opt_k in (
                    "funnel_in_basin",
                    "m1_in_basin",
                    "m2_in_basin",
                    "unreachable_initial_clamp",
                    "align_improvement_m",
                    "err_xy_init_m",
                    "err_xy_final_m",
                    "err_yaw_init_deg",
                    "err_yaw_final_deg",
                    "strokes_used",
                    "align_duration_s",
                    "stage_history",
                ):
                    if opt_k in align_res.metrics:
                        funnel_metrics[opt_k] = align_res.metrics[opt_k]
                if not align_res.success:
                    align_res.metrics["base_y_glide_m"] = 0.0
                    return align_res
                align_improvement_m = float(align_res.align_improvement_m)
            else:
                aligner = self._get_funnel()
                _step_cb = (
                    aligner._wrap_f32_step_cb(_raw_step_cb)
                    if hasattr(aligner, "_wrap_f32_step_cb")
                    else _raw_step_cb
                )
                for _ in range(2):
                    _step_cb(SkillPhase.IDLE)

                basin = self.env.station_spec.get_basin(
                    spec.skill, base_se2=spec.base_se2
                )
                from .funnel_align import _untuck_arms_equivariant

                _untuck_arms_equivariant(self.env, self.ik, _step_cb, open_frac=0.0)
                funnel_info = aligner.align_to_basin(basin, _step_cb, max_cycles=4)
                funnel_metrics = {
                    "funnel_in_basin": bool(funnel_info["in_basin"]),
                    "align_improvement_m": float(funnel_info["improvement_m"]),
                    "err_xy_init_m": float(funnel_info["err_xy_init_m"]),
                    "err_xy_final_m": float(funnel_info["err_xy_final_m"]),
                    "err_yaw_init_deg": float(funnel_info["err_yaw_init_deg"]),
                    "err_yaw_final_deg": float(funnel_info["err_yaw_final_deg"]),
                    "strokes_used": int(funnel_info["strokes_used"]),
                }
                align_improvement_m = float(funnel_info["improvement_m"])
                if not funnel_info["in_basin"]:
                    metrics = dict(self.env.get_safety_metrics())
                    metrics.update(funnel_metrics)
                    metrics["regrasps"] = 0
                    metrics["episode_steps_50hz"] = len(steps)
                    metrics["use_vel_ff"] = bool(getattr(self.env, "use_vel_ff", True))
                    return RolloutResult(
                        spec=spec,
                        success=False,
                        steps=steps,
                        init_qpos=init_qpos,
                        init_qvel=init_qvel,
                        init_eq_active=init_eq_active,
                        metrics=metrics,
                        branch_snapshot=None,
                        failure_reason=(
                            f"chained_funnel_out_of_basin(xy={funnel_info['err_xy_final_m'] * 1000:.1f}mm,"
                            f"yaw={funnel_info['err_yaw_final_deg']:.1f}deg)"
                        ),
                        regrasps=0,
                        align_improvement_m=align_improvement_m,
                    )

            peeler = self._get_short_peeler() if is_west else self._get_long_peeler()
            if hasattr(peeler, "continue_on_current_state"):
                res = peeler.continue_on_current_state(
                    spec=spec,
                    steps=steps,
                    step_cb=_step_cb,
                    init_qpos=init_qpos,
                    init_qvel=init_qvel,
                    init_eq_active=init_eq_active,
                    capture_branch_snapshot=capture_branch_snapshot,
                    untuck_first=True,
                )
                res.metrics.update(funnel_metrics)
                res.align_improvement_m = align_improvement_m
                return res

            # Fallback if TwoStageLongFlashPeeler exposes only run_episode (should be rare).
            _untuck_arms_to_ready(self.env, self.ik, _step_cb)
            ok, branch_snap, regrasps, failure_reason = self._execute_peel_skill(
                spec,
                "pos_y" if is_west else "neg_y",
                "neg_x" if is_west else "pos_x",
                steps,
                capture_branch_snapshot=capture_branch_snapshot,
            )
            metrics = dict(self.env.get_safety_metrics())
            metrics.update(funnel_metrics)
            metrics["regrasps"] = int(regrasps)
            metrics["episode_steps_50hz"] = len(steps)
            metrics["use_vel_ff"] = bool(getattr(self.env, "use_vel_ff", True))
            return RolloutResult(
                spec=spec,
                success=bool(ok and metrics.get("safety_envelope_ok", True)),
                steps=steps,
                init_qpos=init_qpos,
                init_qvel=init_qvel,
                init_eq_active=init_eq_active,
                metrics=metrics,
                branch_snapshot=branch_snap,
                failure_reason=failure_reason,
                regrasps=regrasps,
                align_improvement_m=align_improvement_m,
            )
        finally:
            if hasattr(self.env, "set_use_vel_ff"):
                self.env.set_use_vel_ff(prev_vel_ff)
            elif hasattr(self.env, "use_vel_ff"):
                self.env.use_vel_ff = prev_vel_ff

    def _execute_peel_skill(
        self,
        spec: EpisodeSpec,
        flash_side: str,
        from_end: str,
        steps: list[dict[str, Any]],
        *,
        capture_branch_snapshot: bool = False,
    ) -> tuple[bool, dict[str, Any] | None, int, str]:
        """Run bimanual brace + straddle clamp + crack-tip peel + drop/retreat."""

        def _step_cb(phase: SkillPhase) -> None:
            steps.append(self.env.step_control(n_substeps=10, phase=phase))

        frenet = _choose_exposed_lip_frenet(
            self.env, flash_side, from_end=from_end, col_offset=spec.clamp_col_offset
        )
        p_lip = np.asarray(frenet["lip_pos_3"], dtype=np.float64)
        p_tip = np.asarray(frenet["pos_3"], dtype=np.float64)
        bt = self.env.get_brace_target(flash_side, p_tip)
        p_brace = (
            np.asarray(bt["pos_3"], dtype=np.float64)
            if bt.get("valid", False)
            else p_tip + np.array([0.0, 0.15, 0.12])
        )
        peel_arm, brace_arm = self.ik.choose_bimanual_roles(p_lip, p_brace)

        # 1. Engage silicone-pad brace first so the tank is anchored before clamping.
        q_peel_hold = self.env.get_arm_qpos(peel_arm).copy()
        self.brace.engage(
            brace_arm,
            flash_side,
            p_tip,
            spec.brace_force_target_n,
            _step_cb,
            hold_other_arm_q=q_peel_hold,
            peel_lip_pos=p_lip,
        )

        # 2. Acquire verified dual-jaw straddle clamp directly on the flash lip
        # (direct main-apron entry pops col 24 -> 18 cleanly at < 1.2 deg tank tilt).
        inject_offset = spec.recovery_kind == RecoveryKind.APPROACH_OFFSET and any(
            abs(v) > 1e-5 for v in spec.approach_offset_xyz_m
        )
        clamped, q_peel, open_frac, _ = self.peel.acquire_straddle_clamp(
            peel_arm,
            flash_side,
            from_end,
            spec,
            _step_cb,
            col_offset=spec.clamp_col_offset,
            inject_approach_offset=inject_offset,
        )
        if not clamped:
            self.brace.release(_step_cb, hold_other_arm_q=q_peel)
            # If the ear flip already cleanly broke >= 7 seams (meeting the long-seam gate),
            # finish gracefully rather than discarding a clean high-yield episode.
            seam_chk = self.env.get_seam_state(flash_side)
            if flash_side == "neg_y" and int(seam_chk["broken"]) >= 7:
                return True, None, 0, ""
            return False, None, 0, "clamp_failed"

        # Capture post-grasp prefix snapshot if requested for K-way continuation branching.
        branch_snap: dict[str, Any] | None = None
        if capture_branch_snapshot:
            branch_snap = self.env.snapshot_state()
            branch_snap["_ctrl_meta"] = {
                "peel_arm": peel_arm,
                "brace_arm": brace_arm,
                "flash_side": flash_side,
                "from_end": from_end,
                "q_peel": q_peel.copy(),
                "open_frac": float(open_frac),
                "brace_state": self.brace.snapshot_controller_state(),
                "prefix_steps": list(steps),
                "init_qpos": steps[0]["qpos"].copy()
                if steps
                else self.env.data.qpos.copy(),
                "init_qvel": steps[0]["qvel"].copy()
                if steps
                else self.env.data.qvel.copy(),
                "init_eq_active": (
                    steps[0]["eq_active"].copy()
                    if steps
                    else self.env.data.eq_active.astype(np.uint8).copy()
                ),
            }

        # 3. Execute force-capped velocity-admittance peel.
        peeled, q_peel, open_frac, regrasps = self.peel.peel_loop(
            peel_arm,
            flash_side,
            from_end,
            spec,
            q_peel,
            open_frac,
            _step_cb,
            max_regrasps=1 if flash_side == "neg_y" else 4,
        )

        # 4. Release flash & retreat cleanly.
        self.peel.drop_and_retreat(peel_arm, q_peel, open_frac, _step_cb)
        return peeled, branch_snap, regrasps, ("" if peeled else "no_seams_broken")

    def run_episode(
        self, spec: EpisodeSpec, capture_branch_snapshot: bool = False
    ) -> RolloutResult:
        """Reset environment to ``spec`` and run the full closed-loop skill episode."""
        if spec.skill in (SkillKind.FUNNEL_SOUTH_DROP, SkillKind.FUNNEL_WEST_ALIGN):
            return self._get_funnel().run_episode(
                spec, capture_branch_snapshot=capture_branch_snapshot
            )
        if spec.skill == SkillKind.FLASH_PULL_WEST_ALIGN:
            return self._get_west_flash_pull().run_episode(
                spec, capture_branch_snapshot=capture_branch_snapshot
            )
        if spec.skill == SkillKind.FLASH_PULL_SOUTH_ALIGN:
            return self._get_south_flash_pull().run_episode(
                spec, capture_branch_snapshot=capture_branch_snapshot
            )
        if spec.skill == SkillKind.PEEL_LONG_FIXED:
            return self._get_long_peeler().run_episode(
                spec, capture_branch_snapshot=capture_branch_snapshot
            )
        if spec.skill in (SkillKind.PEEL_SHORT_FIXED, SkillKind.PEEL_SHORT_WEST):
            return self._get_short_peeler().run_episode(
                spec, capture_branch_snapshot=capture_branch_snapshot
            )
        if spec.skill == SkillKind.CHAINED_SOUTH_CYCLE:
            return self._execute_chained_cycle(
                spec, is_west=False, capture_branch_snapshot=capture_branch_snapshot
            )
        if spec.skill == SkillKind.CHAINED_WEST_CYCLE:
            return self._execute_chained_cycle(
                spec, is_west=True, capture_branch_snapshot=capture_branch_snapshot
            )
        if spec.skill == SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE:
            return self._execute_chained_cycle(
                spec,
                is_west=True,
                use_flash_pull=True,
                capture_branch_snapshot=capture_branch_snapshot,
            )
        if spec.skill == SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE:
            return self._execute_chained_cycle(
                spec,
                is_west=False,
                use_flash_pull=True,
                capture_branch_snapshot=capture_branch_snapshot,
            )
        self.env.reset_episode(spec)
        init_qpos = self.env.data.qpos.copy()
        init_qvel = self.env.data.qvel.copy()
        init_eq_active = self.env.data.eq_active.astype(np.uint8).copy()
        steps: list[dict[str, Any]] = []

        def _step_cb(phase: SkillPhase) -> None:
            steps.append(self.env.step_control(n_substeps=10, phase=phase))

        # Log 2 initial settle ticks in IDLE, then untuck both arms cleanly into high ready pose.
        for _ in range(2):
            _step_cb(SkillPhase.IDLE)
        _untuck_arms_to_ready(self.env, self.ik, _step_cb)

        branch_snap: dict[str, Any] | None = None
        regrasps = 0
        align_imp = 0.0
        failure_reason = ""
        ok = False

        if spec.skill == SkillKind.ALIGN_SOUTH_FIXED:
            ok, align_imp = self.align.align_to_target(
                self.env.station_spec.nominal_tank_xy_yaw, _step_cb
            )
            if not ok:
                failure_reason = "align_insufficient"
        elif spec.skill == SkillKind.FULL_STATION_CYCLE:
            tx, ty, _, _ = self.env.get_tank_pose_se2()
            nx, ny, nyaw = self.env.station_spec.nominal_tank_xy_yaw
            if math.hypot(tx - nx, ty - ny) > 0.04:
                _, align_imp = self.align.align_to_target((nx, ny, nyaw), _step_cb)
            ok, branch_snap, regrasps, failure_reason = self._execute_peel_skill(
                spec,
                "neg_y",
                "pos_x",
                steps,
                capture_branch_snapshot=capture_branch_snapshot,
            )
        else:
            flash_side, from_end = self._select_flash_and_end(spec)
            ok, branch_snap, regrasps, failure_reason = self._execute_peel_skill(
                spec,
                flash_side,
                from_end,
                steps,
                capture_branch_snapshot=capture_branch_snapshot,
            )

        if branch_snap is not None and "_ctrl_meta" in branch_snap:
            branch_snap["_ctrl_meta"]["init_qpos"] = init_qpos.copy()
            branch_snap["_ctrl_meta"]["init_qvel"] = init_qvel.copy()
            branch_snap["_ctrl_meta"]["init_eq_active"] = init_eq_active.copy()

        metrics = dict(self.env.get_safety_metrics())
        metrics["regrasps"] = int(regrasps)
        metrics["align_improvement_m"] = float(align_imp)
        metrics["episode_steps_50hz"] = len(steps)

        return RolloutResult(
            spec=spec,
            success=bool(ok and metrics.get("safety_envelope_ok", True)),
            steps=steps,
            init_qpos=init_qpos,
            init_qvel=init_qvel,
            init_eq_active=init_eq_active,
            metrics=metrics,
            branch_snapshot=branch_snap,
            failure_reason=failure_reason,
            regrasps=regrasps,
            align_improvement_m=align_imp,
        )

    def run_from_snapshot(
        self, spec: EpisodeSpec, snap: dict[str, Any]
    ) -> RolloutResult:
        """Restore a post-grasp prefix snapshot and run a branched continuation."""
        meta = snap.get("_ctrl_meta")
        if meta is not None and meta.get("two_stage_long"):
            return self._get_long_peeler().run_from_snapshot(spec, snap)
        if meta is not None and meta.get("two_stage_short"):
            return self._get_short_peeler().run_from_snapshot(spec, snap)
        self.env.restore_state(snap)
        if meta is not None:
            steps: list[dict[str, Any]] = list(meta.get("prefix_steps", []))
            init_qpos = np.asarray(meta["init_qpos"], dtype=np.float64).copy()
            init_qvel = np.asarray(meta["init_qvel"], dtype=np.float64).copy()
            init_eq_active = np.asarray(meta["init_eq_active"], dtype=np.uint8).copy()
            peel_arm = str(meta["peel_arm"])
            flash_side = str(meta["flash_side"])
            from_end = str(meta["from_end"])
            q_peel = np.asarray(meta["q_peel"], dtype=np.float64).copy()
            open_frac = float(meta["open_frac"])
            self.brace.restore_controller_state(meta["brace_state"])
        else:
            steps = []
            init_qpos = self.env.data.qpos.copy()
            init_qvel = self.env.data.qvel.copy()
            init_eq_active = self.env.data.eq_active.astype(np.uint8).copy()
            flash_side, from_end = self._select_flash_and_end(spec)
            frenet = self.env.get_crack_tip_frenet(flash_side, from_end=from_end)
            bt = self.env.get_brace_target(flash_side, np.asarray(frenet["pos_3"]))
            peel_arm, _ = self.ik.choose_bimanual_roles(
                np.asarray(frenet["lip_pos_3"]),
                np.asarray(bt.get("pos_3", frenet["pos_3"])),
            )
            q_peel = self.env.get_arm_qpos(peel_arm).copy()
            open_frac = 0.25

        def _step_cb(phase: SkillPhase) -> None:
            steps.append(self.env.step_control(n_substeps=10, phase=phase))

        peeled, q_peel, open_frac, regrasps = self.peel.peel_loop(
            peel_arm, flash_side, from_end, spec, q_peel, open_frac, _step_cb
        )
        self.peel.drop_and_retreat(peel_arm, q_peel, open_frac, _step_cb)

        metrics = dict(self.env.get_safety_metrics())
        metrics["regrasps"] = int(regrasps)
        metrics["align_improvement_m"] = 0.0
        metrics["episode_steps_50hz"] = len(steps)

        return RolloutResult(
            spec=spec,
            success=bool(peeled and metrics.get("safety_envelope_ok", True)),
            steps=steps,
            init_qpos=init_qpos,
            init_qvel=init_qvel,
            init_eq_active=init_eq_active,
            metrics=metrics,
            branch_snapshot=None,
            failure_reason="" if peeled else "no_seams_broken",
            regrasps=regrasps,
            align_improvement_m=0.0,
        )
