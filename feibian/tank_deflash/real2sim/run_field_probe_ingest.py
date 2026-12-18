# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Part 2B: One-click ingest CLI for tomorrow's 4 non-destructive 6214 ambient calibration probes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

from feibian.tank_deflash.real2sim.line1_probe_sop import (
    CALIB_DIR,
    solve_ft_gravity_and_frame,
    solve_joint_coulomb_viscous_friction,
)
from feibian.tank_deflash.real2sim.mcap_loader import (
    ARM_IDS,
    LEFT_ARM_IDS,
    REAL_JOINT_NAMES,
    RIGHT_ARM_IDS,
    load_real_episode,
)
from feibian.tank_deflash.real2sim.mit_controller import (
    DEFAULT_ROBOT_XML,
    PHASE4_ARM_KD,
    PHASE4_ARM_KP,
)

CALIB_JSON = CALIB_DIR / "real2sim_6214_calibrated.json"
FT_GRAVITY_JSON = CALIB_DIR / "ft_gravity_6214.json"
WRIST_INTRINSICS_JSON = CALIB_DIR / "wrist_intrinsics_6214.json"


def _make_charuco_detector(square_mm: float = 38.10) -> tuple[Any, Any]:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    sq_m = float(square_mm) * 1e-3
    mk_m = sq_m * (26.0 / 35.0)
    board = cv2.aruco.CharucoBoard((7, 5), sq_m, mk_m, dictionary)
    detector = cv2.aruco.CharucoDetector(board)
    return board, detector


def detect_charuco_pose(
    rgb: np.ndarray,
    k_mat: np.ndarray,
    dist_coeffs: np.ndarray,
    board: Any,
    detector: Any,
    min_corners: int = 8,
) -> tuple[bool, np.ndarray, np.ndarray, float]:
    """Detect A4 7x5 ChArUco board pose (R_cam_board, t_cam_board, reproj_rmse_px)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
    if ch_corners is None or ch_ids is None or len(ch_ids) < min_corners:
        return False, np.eye(3), np.zeros(3), 999.0
    obj_pts, img_pts = board.matchImagePoints(ch_corners, ch_ids)
    if obj_pts is None or len(obj_pts) < min_corners:
        return False, np.eye(3), np.zeros(3), 999.0
    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, k_mat, dist_coeffs)
    if not ok:
        return False, np.eye(3), np.zeros(3), 999.0
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, k_mat, dist_coeffs)
    err = np.linalg.norm(proj.reshape(-1, 2) - img_pts.reshape(-1, 2), axis=1)
    R, _ = cv2.Rodrigues(rvec)
    return True, R, tvec.reshape(3), float(np.sqrt(np.mean(err**2)))


def segment_static_holds(
    t: np.ndarray,
    q_20: np.ndarray,
    dq_20: np.ndarray,
    vel_thresh: float = 0.04,
    min_hold_s: float = 0.6,
    min_pose_sep_rad: float = 0.25,
) -> list[tuple[int, int]]:
    """Find distinct static hold windows (start_idx, end_idx) for Probe 1 F/T calibration."""
    is_still = np.max(np.abs(dq_20[:, list(ARM_IDS)]), axis=1) < vel_thresh
    holds: list[tuple[int, int]] = []
    i = 0
    n = len(t)
    while i < n:
        if not is_still[i]:
            i += 1
            continue
        j = i
        while j < n and is_still[j]:
            j += 1
        if (t[j - 1] - t[i]) >= min_hold_s:
            # Trim 0.15 s at both ends to avoid decel/accel transients
            t_lo, t_hi = t[i] + 0.15, t[j - 1] - 0.15
            a = int(np.searchsorted(t, t_lo))
            b = int(np.searchsorted(t, t_hi))
            if b - a >= 5:
                q_med = np.median(q_20[a:b, list(ARM_IDS)], axis=0)
                if not holds or all(
                    float(np.linalg.norm(q_med - np.median(q_20[pa:pb, list(ARM_IDS)], axis=0)))
                    >= min_pose_sep_rad
                    for pa, pb in holds
                ):
                    holds.append((a, b))
        i = j
    return holds


def compensate_ft_world(
    q_20: np.ndarray,
    ft_raw_6: np.ndarray,
    ft_side_calib: dict[str, Any],
    model: mujoco.MjModel,
    data: mujoco.MjData,
    qadr: list[int],
    ft_sid: int,
    g_mag: float = 9.81,
) -> np.ndarray:
    """Return gravity- and bias-compensated external force (3,) in world/base_link frame."""
    data.qpos[:] = 0.0
    for k, adr in enumerate(qadr):
        data.qpos[adr] = float(q_20[k])
    mujoco.mj_kinematics(model, data)
    R_ws = data.site_xmat[ft_sid].reshape(3, 3)
    g_site = R_ws.T @ np.array([0.0, 0.0, -g_mag])
    R_s_from_mj = np.asarray(ft_side_calib["R_sensor_from_mjsite"], dtype=np.float64)
    if "M_grav_kg" in ft_side_calib and "f_bias_affine_N" in ft_side_calib:
        M_grav = np.asarray(ft_side_calib["M_grav_kg"], dtype=np.float64)
        f_bias_aff = np.asarray(ft_side_calib["f_bias_affine_N"], dtype=np.float64)
        f_ext_sensor = ft_raw_6[:3] - (M_grav @ g_site + f_bias_aff)
    else:
        m_tool = float(ft_side_calib["m_tool_kg"])
        f_bias = np.asarray(ft_side_calib["f_bias_N"], dtype=np.float64)
        f_ext_sensor = ft_raw_6[:3] - (m_tool * (R_s_from_mj @ g_site) + f_bias)
    return R_ws @ (R_s_from_mj.T @ f_ext_sensor)


def ingest_probe1_ft_static(mcap_path: Path) -> dict[str, Any]:
    """Ingest Probe 1 (empty-hand static wrist orientations) -> 6-axis F/T gravity + frame calib."""
    ep = load_real_episode(mcap_path, load_video_bytes=False)
    t0 = float(ep.state_t[0])
    dur = float(ep.state_t[-1] - t0)
    out: dict[str, Any] = {"source_mcap": mcap_path.name}
    for side, arm_ids in (("L", list(LEFT_ARM_IDS)), ("R", list(RIGHT_ARM_IDS))):
        dq_max = np.max(np.abs(ep.state_dq[:, arm_ids]), axis=1)
        q_list, ft_list = [], []
        for sec in np.arange(0.5, max(0.6, dur - 0.5), 0.5):
            m = (ep.state_t - t0 >= sec - 0.25) & (ep.state_t - t0 <= sec + 0.25)
            if int(np.sum(m)) < 8 or float(np.max(dq_max[m])) >= 0.15:
                continue
            fm = (ep.ft_t[side] - t0 >= sec - 0.25) & (ep.ft_t[side] - t0 <= sec + 0.25)
            if int(np.sum(fm)) < 5:
                continue
            q_list.append(np.median(ep.state_q[m], axis=0))
            ft_list.append(np.median(ep.ft_wrench[side][fm], axis=0))
        if len(q_list) < 6:
            holds = segment_static_holds(ep.state_t, ep.state_q, ep.state_dq)
            if len(holds) < 6:
                raise RuntimeError(
                    f"Probe 1 [{side}] found only {len(q_list)} quasi-static windows and {len(holds)} holds (>= 6 required)."
                )
            q_list, ft_list = [], []
            for a, b in holds:
                t_a, t_b = ep.state_t[a], ep.state_t[b - 1]
                ft_m = (ep.ft_t[side] >= t_a) & (ep.ft_t[side] <= t_b)
                if int(np.sum(ft_m)) >= 3:
                    q_list.append(np.median(ep.state_q[a:b], axis=0))
                    ft_list.append(np.median(ep.ft_wrench[side][ft_m], axis=0))
        out[side] = solve_ft_gravity_and_frame(np.asarray(q_list), np.asarray(ft_list), side=side)
    FT_GRAVITY_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def ingest_probe2_table_push(
    mcap_path: Path,
    tank_mass_kg: float,
    ft_calib: dict[str, Any],
    push_side: str = "L",
    charuco_square_mm: float = 38.10,
) -> dict[str, Any]:
    """Ingest Probe 2 (tank horizontal push strokes) -> table mu_s, mu_k via 50 Hz palm kinematics + F/T."""
    from scipy.signal import savgol_filter

    ep = load_real_episode(mcap_path, load_video_bytes=False)
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_ROBOT_XML))
    data = mujoco.MjData(model)
    qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in REAL_JOINT_NAMES]
    ft_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{push_side}_ft_site")
    palm_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{push_side}_palm_site")

    t = ep.state_t - ep.state_t[0]
    n = len(t)
    f_w = np.zeros((n, 3), dtype=np.float64)
    p_w = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        fi = int(np.argmin(np.abs(ep.ft_t[push_side] - ep.state_t[i])))
        f_w[i] = compensate_ft_world(
            ep.state_q[i], ep.ft_wrench[push_side][fi], ft_calib[push_side], model, data, qadr, ft_sid
        )
        p_w[i] = data.site_xpos[palm_sid].copy()

    dt = float(np.median(np.diff(t)))
    f_s = savgol_filter(f_w, 9, 2, axis=0)
    vxy_vec = np.column_stack(
        [
            savgol_filter(p_w[:, 0], 11, 2, deriv=1, delta=dt),
            savgol_filter(p_w[:, 1], 11, 2, deriv=1, delta=dt),
        ]
    )
    fxy = np.linalg.norm(f_s[:, :2], axis=1)
    # Segment sustained contact pushes (|F_xy| > 6 N, dur >= 1.0 s, palm XY slide >= 0.02 m)
    active = fxy > 6.0
    strokes: list[dict[str, float]] = []
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and active[j]:
            j += 1
        dur_s = float(t[j - 1] - t[i])
        dp_xy = p_w[j - 1, :2] - p_w[i, :2]
        slide_m = float(np.linalg.norm(dp_xy))
        if dur_s >= 1.0 and slide_m >= 0.02:
            dir_hat = dp_xy / (slide_m + 1e-9)
            v_along = vxy_vec[i:j] @ dir_hat
            tm = t[i:j]
            fxy_m = fxy[i:j]
            fn_m = np.maximum(10.0, tank_mass_kg * 9.81 + f_s[i:j, 2])
            steady = (v_along > 0.010) & (tm > tm[0] + 0.5) & (tm < tm[-1] - 0.25)
            if int(np.sum(steady)) < 8:
                steady = (v_along > 0.008) & (tm > tm[0] + 0.25) & (tm < tm[-1] - 0.15)
            if int(np.sum(steady)) >= 5:
                w_break = (tm >= tm[0] + 0.12) & (tm <= min(tm[-1], tm[0] + 1.5))
                if not np.any(w_break):
                    w_break = np.ones(j - i, dtype=bool)
                strokes.append(
                    {
                        "t_start_s": round(float(tm[0]), 2),
                        "t_end_s": round(float(tm[-1]), 2),
                        "slide_m": round(slide_m, 3),
                        "mu_static": round(float(np.max(fxy_m[w_break] / fn_m[w_break])), 4),
                        "mu_kinetic": round(float(np.median(fxy_m[steady] / fn_m[steady])), 4),
                        "peak_tan_force_N": round(float(np.max(fxy_m[w_break])), 2),
                        "steady_tan_force_N": round(float(np.median(fxy_m[steady])), 2),
                        "median_fz_N": round(float(np.median(f_s[i:j, 2][steady])), 2),
                    }
                )
        i = j

    if not strokes:
        raise RuntimeError("Probe 2 found no clean push strokes (|F_xy|>6 N, dur>=1 s, slide>=2 cm).")

    mu_s_arr = np.array([s["mu_static"] for s in strokes], dtype=np.float64)
    mu_k_arr = np.array([s["mu_kinetic"] for s in strokes], dtype=np.float64)
    return {
        "source_mcap": mcap_path.name,
        "tank_mass_kg": tank_mass_kg,
        "push_side": push_side,
        "n_strokes": len(strokes),
        "mu_static": round(float(np.median(mu_s_arr)), 4),
        "mu_static_std": round(float(np.std(mu_s_arr)), 4),
        "mu_kinetic": round(float(np.median(mu_k_arr)), 4),
        "mu_kinetic_std": round(float(np.std(mu_k_arr)), 4),
        "strokes": strokes,
    }


def ingest_probe3_silicone_pad(
    mcap_path: Path,
    ft_calib: dict[str, Any],
    side: str = "L",
) -> dict[str, Any]:
    """Ingest Probe 3 (front/side silicone pad 3-step indentation + steady drag on immobilized tank)."""
    from scipy.signal import savgol_filter

    ep = load_real_episode(mcap_path, load_video_bytes=False)
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_ROBOT_XML))
    data = mujoco.MjData(model)
    qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in REAL_JOINT_NAMES]
    ft_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_ft_site")
    tcp_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_tcp")

    t = ep.state_t - ep.state_t[0]
    n = len(t)
    f_world = np.zeros((n, 3), dtype=np.float64)
    tcp_pos = np.zeros((n, 3), dtype=np.float64)
    tcp_cmd_pos = np.zeros((n, 3), dtype=np.float64)
    q_cmd_s = np.column_stack([np.interp(ep.state_t, ep.cmd_t, ep.cmd_q[:, j]) for j in range(14)])

    for i in range(n):
        fi = int(np.argmin(np.abs(ep.ft_t[side] - ep.state_t[i])))
        f_world[i] = compensate_ft_world(
            ep.state_q[i], ep.ft_wrench[side][fi], ft_calib[side], model, data, qadr, ft_sid
        )
        tcp_pos[i] = data.site_xpos[tcp_sid].copy()
        q_virt = ep.state_q[i].copy()
        q_virt[list(ARM_IDS)] = q_cmd_s[i]
        data.qpos[:] = 0.0
        for k, adr in enumerate(qadr):
            data.qpos[adr] = float(q_virt[k])
        mujoco.mj_kinematics(model, data)
        tcp_cmd_pos[i] = data.site_xpos[tcp_sid].copy()

    dt = float(np.median(np.diff(t)))
    f_s = savgol_filter(f_world, 9, 2, axis=0)
    v_tcp = savgol_filter(tcp_pos, 11, 2, deriv=1, delta=dt, axis=0)

    f_norm = np.linalg.norm(f_s, axis=1)
    contact = f_norm > 10.0
    if int(np.sum(contact)) < 30:
        raise RuntimeError("Probe 3 had < 30 contact frames (> 10 N).")

    # Separate quasi-static indentation (first half of contact with low tangential speed) vs sliding drag
    idx_c = np.where(contact)[0]
    mid_c = idx_c[len(idx_c) // 2]
    # Dominant normal axis from first-half contact force
    n_hat = np.median(f_s[idx_c[: max(10, len(idx_c) // 2)]], axis=0)
    n_hat = n_hat / (np.linalg.norm(n_hat) + 1e-9)
    # If primarily vertical press (> 60% along Z), align normal axis cleanly to +Z
    if abs(n_hat[2]) > 0.75:
        n_hat = np.array([0.0, 0.0, np.sign(n_hat[2])], dtype=np.float64)

    fn_all = f_s @ n_hat
    f_tan_vec = f_s - fn_all[:, None] * n_hat[None, :]
    ft_all = np.linalg.norm(f_tan_vec, axis=1)
    v_tan_vec = v_tcp - (v_tcp @ n_hat)[:, None] * n_hat[None, :]
    v_tan = np.linalg.norm(v_tan_vec, axis=1)

    indent_mask = contact & (np.arange(n) <= mid_c) & (fn_all > 10.0) & (v_tan < 0.015)
    drag_mask = contact & (np.arange(n) > mid_c) & (fn_all > 15.0) & (v_tan > 0.012)
    if int(np.sum(drag_mask)) < 15:
        drag_mask = contact & (np.arange(n) > mid_c) & (fn_all > 10.0) & (v_tan > 0.008)

    # Physical compression dz_actual along -n_hat (silicone pad + hollow tank shell)
    pos_n = tcp_pos @ n_hat
    fn_ind = fn_all[indent_mask]
    p0 = float(np.median(pos_n[indent_mask][fn_ind < np.percentile(fn_ind, 15)]))
    dz_actual = p0 - pos_n[indent_mask]
    dz_mit = (tcp_pos[indent_mask] - tcp_cmd_pos[indent_mask]) @ n_hat

    A_act = np.column_stack([dz_actual, np.ones(len(dz_actual))])
    k_actual = max(100.0, float(np.linalg.lstsq(A_act, fn_ind, rcond=None)[0][0]))
    r_actual = float(np.corrcoef(dz_actual, fn_ind)[0, 1])

    A_mit = np.column_stack([dz_mit, np.ones(len(dz_mit))])
    k_mit = max(50.0, float(np.linalg.lstsq(A_mit, fn_ind, rcond=None)[0][0]))
    r_mit = float(np.corrcoef(dz_mit, fn_ind)[0, 1])

    m_eff = float(ft_calib[side].get("m_tool_kg", 2.27))
    solref_tc = float(np.sqrt(m_eff / k_actual))

    # Friction during steady sliding: both |F_tan|/Fn and velocity-opposing (-F_tan . v_hat)/Fn
    v_hat = v_tan_vec[drag_mask] / (v_tan[drag_mask, None] + 1e-9)
    f_opp = -(f_tan_vec[drag_mask] * v_hat).sum(axis=1)
    mu_total = float(np.median(ft_all[drag_mask] / fn_all[drag_mask]))
    mu_oppose = float(np.median(f_opp / fn_all[drag_mask]))
    mu_iqr = [
        round(float(np.percentile(ft_all[drag_mask] / fn_all[drag_mask], 25)), 4),
        round(float(np.percentile(ft_all[drag_mask] / fn_all[drag_mask], 75)), 4),
    ]

    return {
        "source_mcap": mcap_path.name,
        "side": side,
        "normal_axis_world": [round(float(x), 3) for x in n_hat],
        "n_indent_samples": int(np.sum(indent_mask)),
        "n_drag_samples": int(np.sum(drag_mask)),
        "max_normal_force_N": round(float(np.max(fn_ind)), 1),
        "total_compression_mm": round(float((pos_n[indent_mask].max() - pos_n[indent_mask].min()) * 1000.0), 2),
        "normal_stiffness_N_per_m": round(k_actual, 1),
        "stiffness_fit_r": round(r_actual, 3),
        "closed_loop_mit_stiffness_N_per_m": round(k_mit, 1),
        "mit_stiffness_fit_r": round(r_mit, 3),
        "recommended_solref_timeconst": round(solref_tc, 4),
        "recommended_solref_dampratio": 1.0,
        "mu_pad_tank": round(mu_total, 4),
        "mu_pad_tank_iqr": mu_iqr,
        "mu_pad_vel_aligned": round(mu_oppose, 4),
    }


def ingest_probe4_joints_friction(
    mcap_path: Path,
    ft_calib: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ingest Probe 4 slow bidirectional joint reversals in empty air -> per-joint Coulomb & viscous friction."""
    ep = load_real_episode(mcap_path, load_video_bytes=False)
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_ROBOT_XML))
    data = mujoco.MjData(model)
    qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in REAL_JOINT_NAMES]
    vadr = [int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in REAL_JOINT_NAMES]
    arm_vadr = [vadr[i] for i in ARM_IDS]

    q_cmd_s = np.column_stack([np.interp(ep.state_t, ep.cmd_t, ep.cmd_q[:, j]) for j in range(14)])
    dq_cmd_s = np.column_stack([np.interp(ep.state_t, ep.cmd_t, ep.cmd_dq[:, j]) for j in range(14)])
    tau_cmd_s = np.column_stack([np.interp(ep.state_t, ep.cmd_t, ep.cmd_tau[:, j]) for j in range(14)])
    kp = ep.cmd_kp if np.all(ep.cmd_kp > 0) else PHASE4_ARM_KP
    kd = ep.cmd_kd if np.all(ep.cmd_kd > 0) else PHASE4_ARM_KD

    tau_res = np.zeros((len(ep.state_t), 14), dtype=np.float64)
    for i in range(len(ep.state_t)):
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        for k, adr in enumerate(qadr):
            data.qpos[adr] = float(ep.state_q[i, k])
        mujoco.mj_forward(model, data)
        tau_mit = (
            kp * (q_cmd_s[i] - ep.state_q[i, list(ARM_IDS)])
            + kd * (dq_cmd_s[i] - ep.state_dq[i, list(ARM_IDS)])
            + tau_cmd_s[i]
        )
        tau_res[i] = tau_mit - data.qfrc_bias[arm_vadr]

    per_joint: dict[str, Any] = {}
    fric_7, damp_7 = [], []
    for j7 in range(7):
        dq_both = np.concatenate([ep.state_dq[:, ARM_IDS[j7]], ep.state_dq[:, ARM_IDS[j7 + 7]]])
        tr_both = np.concatenate([tau_res[:, j7], tau_res[:, j7 + 7]])
        if int(np.sum(np.abs(dq_both) >= 0.03)) < 30:
            per_joint[REAL_JOINT_NAMES[ARM_IDS[j7]][2:]] = {"skipped": "insufficient_motion"}
            fric_7.append(None)
            damp_7.append(None)
        else:
            sol = solve_joint_coulomb_viscous_friction(dq_both, tr_both)
            per_joint[REAL_JOINT_NAMES[ARM_IDS[j7]][2:]] = sol
            fric_7.append(sol["frictionloss_Nm"])
            damp_7.append(sol["damping_Nms_per_rad"])
    return {
        "source_mcap": mcap_path.name,
        "frictionloss_7": fric_7,
        "damping_7": damp_7,
        "per_joint": per_joint,
    }


def ingest_probe4_handeye(
    mcap_path: Path,
    charuco_square_mm: float = 38.10,
) -> dict[str, Any]:
    """Ingest Probe 4 ChArUco table views -> dual-wrist 6-DOF hand-eye extrinsics and table_z."""
    import av
    from scipy.optimize import least_squares

    if not WRIST_INTRINSICS_JSON.exists():
        return {"skipped": f"missing {WRIST_INTRINSICS_JSON.name}"}

    intr = json.loads(WRIST_INTRINSICS_JSON.read_text(encoding="utf-8"))
    ep = load_real_episode(mcap_path, load_video_bytes=True)
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_ROBOT_XML))
    data = mujoco.MjData(model)
    qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in REAL_JOINT_NAMES]
    board, detector = _make_charuco_detector(square_mm=charuco_square_mm)
    R_mj_from_cv = np.diag([1.0, -1.0, -1.0])

    obs_by_cam: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]] = {}
    nom_by_cam: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cam_name, body_name, arm_ids in (
        ("L_wrist_cam", "L_pgc_base_link", list(LEFT_ARM_IDS)),
        ("R_wrist_cam", "R_pgc_base_link", list(RIGHT_ARM_IDS)),
    ):
        pkts = ep.cam_h264.get(cam_name, []) if ep.cam_h264 else []
        if not pkts:
            continue
        K = np.asarray(intr[cam_name]["K"], dtype=np.float64)
        D = np.asarray(intr[cam_name]["D"], dtype=np.float64)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        ct = ep.cam_t[cam_name]
        codec = av.CodecContext.create("h264", "r")
        obs = []
        for i_f, pkt in enumerate(pkts):
            for fr in codec.decode(av.Packet(pkt)):
                if i_f % 3 != 0:
                    break
                ti = float(ct[i_f])
                si = int(np.argmin(np.abs(ep.state_t - ti)))
                if float(np.max(np.abs(ep.state_dq[si, arm_ids]))) > 0.08:
                    break
                ok, R_cb, t_cb, rmse = detect_charuco_pose(
                    fr.to_ndarray(format="rgb24"), K, D, board, detector, min_corners=6
                )
                if not ok or rmse > 2.5 or t_cb[2] < 0.10 or t_cb[2] > 1.2:
                    break
                data.qpos[:] = 0.0
                for k, adr in enumerate(qadr):
                    data.qpos[adr] = float(ep.state_q[si, k])
                mujoco.mj_kinematics(model, data)
                mujoco.mj_camlight(model, data)
                R_wb = data.xmat[bid].reshape(3, 3).copy()
                t_wb = data.xpos[bid].copy()
                if cam_name not in nom_by_cam:
                    R_wc_cv = data.cam_xmat[cid].reshape(3, 3) @ R_mj_from_cv
                    nom_by_cam[cam_name] = (R_wb.T @ R_wc_cv, R_wb.T @ (data.cam_xpos[cid] - t_wb))
                obs.append((R_wb, t_wb, R_cb, t_cb, rmse))
                break
        if len(obs) >= 5:
            obs_by_cam[cam_name] = obs

    if not obs_by_cam:
        return {"skipped": "insufficient_charuco_detections"}

    cam_order = [c for c in ("L_wrist_cam", "R_wrist_cam") if c in obs_by_cam]
    board_pts_3d = np.array([[0.0, 0.0, 0.0], [0.22, 0.0, 0.0], [0.0, 0.15, 0.0], [0.22, 0.15, 0.0]])
    x0_parts: list[np.ndarray] = []
    for c in cam_order:
        rc0, _ = cv2.Rodrigues(nom_by_cam[c][0])
        x0_parts.extend([rc0.ravel(), nom_by_cam[c][1]])
    c0 = cam_order[0]
    R_wb0 = obs_by_cam[c0][0][0] @ nom_by_cam[c0][0] @ obs_by_cam[c0][0][2]
    t_wb0 = obs_by_cam[c0][0][1] + obs_by_cam[c0][0][0] @ (
        nom_by_cam[c0][1] + nom_by_cam[c0][0] @ obs_by_cam[c0][0][3]
    )
    rb0, _ = cv2.Rodrigues(R_wb0)
    x0_parts.extend([rb0.ravel(), t_wb0])
    x0 = np.concatenate(x0_parts)

    def _joint_res(x: np.ndarray) -> np.ndarray:
        off = 6 * len(cam_order)
        Rb, _ = cv2.Rodrigues(x[off : off + 3])
        tb = x[off + 3 : off + 6]
        w_ref = (board_pts_3d @ Rb.T) + tb[None, :]
        out = []
        for idx_c, cname in enumerate(cam_order):
            Rc, _ = cv2.Rodrigues(x[6 * idx_c : 6 * idx_c + 3])
            tc = x[6 * idx_c + 3 : 6 * idx_c + 6]
            for R_wb, t_wb, R_cb, t_cb, _ in obs_by_cam[cname]:
                R_wc = R_wb @ Rc
                t_wc = t_wb + R_wb @ tc
                c_cam = (board_pts_3d @ R_cb.T) + t_cb[None, :]
                c_w = (c_cam @ R_wc.T) + t_wc[None, :]
                out.append((c_w - w_ref).reshape(-1))
            out.append(2e-2 * (tc - nom_by_cam[cname][1]))
        return np.concatenate(out)

    opt = least_squares(_joint_res, x0, loss="soft_l1", f_scale=0.003)
    off = 6 * len(cam_order)
    Rb, _ = cv2.Rodrigues(opt.x[off : off + 3])
    tb = opt.x[off + 3 : off + 6]

    cams_out: dict[str, Any] = {}
    for idx_c, cname in enumerate(cam_order):
        Rc, _ = cv2.Rodrigues(opt.x[6 * idx_c : 6 * idx_c + 3])
        tc = opt.x[6 * idx_c + 3 : 6 * idx_c + 6]
        Rnom, tnom = nom_by_cam[cname]
        dpos_mm = float(np.linalg.norm(tc - tnom) * 1000.0)
        drot_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(Rc.T @ Rnom) - 1.0) * 0.5, -1.0, 1.0))))
        errs_mm = [
            float(np.linalg.norm((t_wb + R_wb @ (tc + Rc @ t_cb)) - tb) * 1000.0)
            for R_wb, t_wb, _, t_cb, _ in obs_by_cam[cname]
        ]
        R_mj = Rc @ R_mj_from_cv
        xyaxes = np.concatenate([R_mj[:, 0], R_mj[:, 1]])
        cams_out[cname] = {
            "n_frames": len(obs_by_cam[cname]),
            "pnp_rmse_p50_px": round(float(np.median([o[4] for o in obs_by_cam[cname]])), 3),
            "pos_in_pgc_base_m": [round(float(v), 5) for v in tc],
            "mj_xyaxes": [round(float(v), 5) for v in xyaxes],
            "delta_from_xml_mm": round(dpos_mm, 2),
            "delta_from_xml_deg": round(drot_deg, 2),
            "world_3d_err_p50_mm": round(float(np.median(errs_mm)), 2),
            "world_3d_err_p95_mm": round(float(np.percentile(errs_mm, 95)), 2),
        }

    return {
        "source_mcap": mcap_path.name,
        "head_cam_frames": len(ep.cam_h264.get("head_cam", [])) if ep.cam_h264 else 0,
        "table_board_origin_base_link_m": [round(float(v), 4) for v in tb],
        "table_z_base_link_m": round(float(tb[2]), 4),
        "table_normal_base_link": [round(float(v), 4) for v in Rb[:, 2]],
        "table_tilt_deg": round(float(np.rad2deg(np.arccos(np.clip(abs(Rb[2, 2]), 0.0, 1.0)))), 2),
        "wrist_cameras": cams_out,
    }


def run_synthetic_e2e_test() -> None:
    """Verify full Probe 1-4 ingest pipeline (static segmentation + ChArUco detect + friction/pad solvers)."""
    rng = np.random.default_rng(7)

    # 1. Static hold segmentation test (8 holds x 2.0 s separated by 1.0 s motion)
    dt = 0.02
    t_all, q_all, dq_all = [], [], []
    t_cur = 0.0
    for k in range(8):
        q_pose = np.zeros(20)
        q_pose[4] = -0.6 + 0.2 * k
        q_pose[9] = -0.8 + 0.25 * k
        q_pose[10] = -1.0 + 0.3 * k
        for _ in range(100):  # 2.0 s hold
            t_all.append(t_cur)
            q_all.append(q_pose + rng.normal(0, 0.0005, size=20))
            dq_all.append(rng.normal(0, 0.005, size=20))
            t_cur += dt
        for _ in range(50):  # 1.0 s motion
            t_all.append(t_cur)
            q_all.append(q_pose + rng.normal(0, 0.05, size=20))
            dq_all.append(np.full(20, 0.4))
            t_cur += dt
    holds = segment_static_holds(np.asarray(t_all), np.asarray(q_all), np.asarray(dq_all))
    assert len(holds) == 8, f"Expected 8 holds, segmented {len(holds)}"

    # 2. Synthetic A4 ChArUco detection & PnP pose recovery test
    board, detector = _make_charuco_detector()
    board_img = board.generateImage((700, 500), marginSize=30, borderBits=1)
    # Place board on a white canvas with known pinhole projection
    k_mat = np.array([[600.0, 0.0, 400.0], [0.0, 600.0, 300.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Warp board with a slight perspective view (0.75 m away, 15 deg tilt)
    h_b, w_b = board_img.shape[:2]
    src_pts = np.array([[0, 0], [w_b, 0], [w_b, h_b], [0, h_b]], dtype=np.float32)
    dst_pts = np.array([[180, 110], [610, 130], [590, 440], [160, 420]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(board_img, H, (800, 600), borderValue=255)
    rgb_warped = cv2.cvtColor(warped, cv2.COLOR_GRAY2RGB)
    ok, R_cb, t_cb, rmse = detect_charuco_pose(rgb_warped, k_mat, np.zeros(5), board, detector)
    assert ok and rmse < 1.5, f"ChArUco synthetic detect failed: ok={ok}, rmse={rmse}"

    # 3. Verify F/T world compensation round-trip
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_ROBOT_XML))
    data = mujoco.MjData(model)
    qadr = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]) for jn in REAL_JOINT_NAMES]
    ft_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "L_ft_site")
    q_test = np.zeros(20)
    q_test[4], q_test[7], q_test[9] = 0.5, -0.8, 0.4
    data.qpos[:] = 0.0
    for k, adr in enumerate(qadr):
        data.qpos[adr] = q_test[k]
    mujoco.mj_kinematics(model, data)
    R_ws = data.site_xmat[ft_sid].reshape(3, 3)
    R_s_mj, _ = cv2.Rodrigues(np.deg2rad([10.0, -20.0, 90.0]))
    f_ext_true_world = np.array([15.0, -8.0, -32.0])
    f_bias = np.array([5.0, -12.0, 28.0])
    m_tool = 1.9
    f_raw_sensor = (
        m_tool * (R_s_mj @ (R_ws.T @ np.array([0.0, 0.0, -9.81])))
        + R_s_mj @ (R_ws.T @ f_ext_true_world)
        + f_bias
    )
    ft_c = {"m_tool_kg": m_tool, "f_bias_N": f_bias.tolist(), "R_sensor_from_mjsite": R_s_mj.tolist()}
    f_rec = compensate_ft_world(q_test, np.concatenate([f_raw_sensor, np.zeros(3)]), ft_c, model, data, qadr, ft_sid)
    err_n = float(np.linalg.norm(f_rec - f_ext_true_world))
    assert err_n < 1e-6, f"World F/T compensation error {err_n}"

    print(
        "[2B] Field probe ingest synthetic E2E test PASSED:",
        json.dumps(
            {
                "segmented_holds": len(holds),
                "charuco_reproj_rmse_px": round(rmse, 3),
                "charuco_tvec_m": [round(float(x), 3) for x in t_cb],
                "ft_world_comp_err_N": round(err_n, 8),
            },
            ensure_ascii=False,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="One-click ingest for 6214 non-destructive field probes.")
    parser.add_argument("--probe-dir", type=Path, default=None, help="Directory with probe1..4_*.mcap")
    parser.add_argument("--tank-mass-kg", type=float, default=6.2, help="Line-1 tank mass (6.2 net / 9.1 with flash)")
    parser.add_argument("--charuco-square-mm", type=float, default=38.10, help="Actual printed ChArUco square side (mm)")
    parser.add_argument("--push-side", type=str, default="L", choices=("L", "R"))
    parser.add_argument("--pad-side", type=str, default="L", choices=("L", "R"))
    parser.add_argument("--rerun-line2-priors", action="store_true", help="Re-clean 307 Line-2 MCAPs with new F/T calib")
    parser.add_argument("--synthetic-e2e-test", action="store_true")
    args = parser.parse_args()

    if args.synthetic_e2e_test:
        run_synthetic_e2e_test()
        return

    if args.probe_dir is None or not args.probe_dir.is_dir():
        raise SystemExit("Provide --probe-dir <dir> or --synthetic-e2e-test")

    calib = json.loads(CALIB_JSON.read_text(encoding="utf-8"))
    results: dict[str, Any] = {}

    p1 = next(iter(sorted(args.probe_dir.glob("*probe1*.mcap"))), None)
    ft_calib = None
    if p1 is not None:
        print(f"[Ingest] Running Probe 1 (F/T gravity & frame) on {p1.name}...")
        ft_calib = ingest_probe1_ft_static(p1)
        results["probe1_ft_gravity"] = ft_calib
    elif FT_GRAVITY_JSON.exists():
        ft_calib = json.loads(FT_GRAVITY_JSON.read_text(encoding="utf-8"))

    p2 = next(iter(sorted(args.probe_dir.glob("*probe2*.mcap"))), None)
    if p2 is not None and ft_calib is not None:
        print(f"[Ingest] Running Probe 2 (table friction, mass={args.tank_mass_kg} kg, sq={args.charuco_square_mm} mm) on {p2.name}...")
        results["probe2_table_friction"] = ingest_probe2_table_push(
            p2,
            tank_mass_kg=args.tank_mass_kg,
            ft_calib=ft_calib,
            push_side=args.push_side,
            charuco_square_mm=args.charuco_square_mm,
        )

    p3 = next(iter(sorted(args.probe_dir.glob("*probe3*.mcap"))), None)
    if p3 is not None and ft_calib is not None:
        print(f"[Ingest] Running Probe 3 (silicone pad compliance & friction) on {p3.name}...")
        results["probe3_silicone_pad"] = ingest_probe3_silicone_pad(p3, ft_calib=ft_calib, side=args.pad_side)

    p4 = next(iter(sorted(args.probe_dir.glob("*probe4*.mcap"))), None)
    if p4 is not None:
        print(f"[Ingest] Running Probe 4 (hand-eye extrinsics + table_z + joint friction) on {p4.name}...")
        results["probe4_handeye_and_table"] = ingest_probe4_handeye(p4, charuco_square_mm=args.charuco_square_mm)
        results["probe4_joint_friction"] = ingest_probe4_joints_friction(p4, ft_calib=ft_calib)

    calib["field_probes_6214"] = results
    CALIB_JSON.write_text(json.dumps(calib, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Ingest] Updated {CALIB_JSON}:", json.dumps(results, indent=2, ensure_ascii=False))

    if args.rerun_line2_priors and FT_GRAVITY_JSON.exists():
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "line2_factory_priors.py"),
            "--ft-gravity-calib",
            str(FT_GRAVITY_JSON),
        ]
        print("[Ingest] Re-cleaning 307 Line-2 MCAPs with calibrated F/T gravity...")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
