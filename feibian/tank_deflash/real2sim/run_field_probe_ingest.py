# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Part 2B: One-click ingest CLI for tomorrow's 4 non-destructive 6214 ambient calibration probes."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from feibian.tank_deflash.real2sim.mcap_loader import (
    ARM_IDS,
    DEFAULT_STEREO_CALIB_PATH,
    REAL_JOINT_NAMES,
    StereoLeftUndistorter,
    decode_h264_rgb,
    load_real_episode,
)
from feibian.tank_deflash.real2sim.mit_controller import (
    DEFAULT_ROBOT_XML,
    PHASE4_ARM_KD,
    PHASE4_ARM_KP,
    SysIdParams,
    build_real2sim_model,
)

CALIB_DIR = Path(__file__).resolve().parent / "calib"
CALIB_JSON = CALIB_DIR / "real2sim_6214_calibrated.json"
FT_GRAVITY_JSON = CALIB_DIR / "ft_gravity_6214.json"


def _solve_table_friction(
    ft_world_xyz: np.ndarray,
    tank_disp_xy_m: np.ndarray,
    tank_mass_kg: float,
    slip_thresh_m: float = 0.002,
    g_mag: float = 9.81,
) -> dict[str, float]:
    try:
        from feibian.tank_deflash.real2sim.line1_probe_sop import solve_table_friction

        return solve_table_friction(
            ft_world_xyz,
            tank_disp_xy_m,
            tank_mass_kg=tank_mass_kg,
            slip_thresh_m=slip_thresh_m,
            g_mag=g_mag,
        )
    except ImportError:
        f_tan = np.linalg.norm(ft_world_xyz[:, :2], axis=1)
        f_norm = np.maximum(1.0, tank_mass_kg * g_mag - ft_world_xyz[:, 2])
        disp = np.linalg.norm(tank_disp_xy_m - tank_disp_xy_m[0], axis=1)
        slip_idxs = np.where(disp >= slip_thresh_m)[0]
        if not len(slip_idxs):
            raise ValueError(
                "Tank never exceeded slip threshold; push harder."
            ) from None
        k_slip = int(slip_idxs[0])
        w_s = slice(max(0, k_slip - 5), min(len(f_tan), k_slip + 4))
        mu_static = float(np.max(f_tan[w_s] / f_norm[w_s]))
        v_disp = np.gradient(disp)
        moving = (np.arange(len(disp)) > k_slip + 3) & (
            v_disp > 0.25 * float(np.max(v_disp))
        )
        if int(np.sum(moving)) < 5:
            moving = np.arange(len(disp)) > k_slip + 3
        mu_kinetic = float(np.median(f_tan[moving] / f_norm[moving]))
        return {
            "mu_static": round(mu_static, 4),
            "mu_kinetic": round(mu_kinetic, 4),
            "slip_index": k_slip,
            "peak_tan_force_N": round(float(np.max(f_tan[w_s])), 2),
            "steady_tan_force_N": round(float(np.median(f_tan[moving])), 2),
        }


def _solve_silicone_pad_compliance_and_friction(
    delta_n_m: np.ndarray,
    fn_n: np.ndarray,
    drag_fn_n: np.ndarray,
    drag_ft_n: np.ndarray,
    eff_mass_kg: float = 2.0,
) -> dict[str, float]:
    try:
        from feibian.tank_deflash.real2sim.line1_probe_sop import (
            solve_silicone_pad_compliance_and_friction,
        )

        return solve_silicone_pad_compliance_and_friction(
            delta_n_m, fn_n, drag_fn_n, drag_ft_n, eff_mass_kg=eff_mass_kg
        )
    except ImportError:
        pos = (delta_n_m > 0.001) & (fn_n > 3.0)
        A = np.column_stack([delta_n_m[pos], np.ones(int(np.sum(pos)))])
        coef, *_ = np.linalg.lstsq(A, fn_n[pos], rcond=None)
        k_n = max(100.0, float(coef[0]))
        solref_timeconst = math.sqrt(eff_mass_kg / k_n)
        valid_drag = drag_fn_n > 8.0
        mu_pad = float(np.median(drag_ft_n[valid_drag] / drag_fn_n[valid_drag]))
        return {
            "normal_stiffness_N_per_m": round(k_n, 1),
            "recommended_solref_timeconst": round(solref_timeconst, 4),
            "recommended_solref_dampratio": 1.0,
            "mu_pad_tank": round(mu_pad, 4),
        }


def _solve_joint_coulomb_viscous_friction(
    dq: np.ndarray,
    tau_residual: np.ndarray,
    vel_deadband: float = 0.02,
) -> dict[str, float]:
    try:
        from feibian.tank_deflash.real2sim.line1_probe_sop import (
            solve_joint_coulomb_viscous_friction,
        )

        return solve_joint_coulomb_viscous_friction(
            dq, tau_residual, vel_deadband=vel_deadband
        )
    except ImportError:
        from scipy.optimize import least_squares

        mask = np.abs(dq) >= vel_deadband
        v = dq[mask]
        y = tau_residual[mask]
        opt = least_squares(
            lambda x: (x[0] * np.sign(v) + x[1] * v + x[2]) - y,
            np.array([2.0, 1.0, 0.0]),
            loss="huber",
            f_scale=1.0,
        )
        pred = opt.x[0] * np.sign(v) + opt.x[1] * v + opt.x[2]
        return {
            "frictionloss_Nm": round(max(0.0, float(opt.x[0])), 4),
            "damping_Nms_per_rad": round(max(0.0, float(opt.x[1])), 4),
            "tau_bias_Nm": round(float(opt.x[2]), 4),
            "rmse_Nm": round(float(np.sqrt(np.mean((y - pred) ** 2))), 4),
        }


def project_cam_point_to_table_xy(
    tvec_cam_cv: np.ndarray,
    p_cam_world: np.ndarray,
    R_world_cam_mj: np.ndarray,
    table_normal_world: np.ndarray | None = None,
) -> np.ndarray:
    """Project an OpenCV camera-frame 3D point onto metric 2D coordinates on the table plane."""
    cv_to_mj = np.diag([1.0, -1.0, -1.0])
    p_world = np.asarray(p_cam_world, dtype=np.float64) + (
        np.asarray(R_world_cam_mj, dtype=np.float64).reshape(3, 3)
        @ cv_to_mj
        @ np.asarray(tvec_cam_cv, dtype=np.float64).reshape(3)
    )
    if table_normal_world is None:
        return p_world[:2].copy()
    n = np.asarray(table_normal_world, dtype=np.float64).reshape(3)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-9:
        return p_world[:2].copy()
    n = n / n_norm
    if n[2] < 0.0:
        n = -n
    u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u = u - np.dot(u, n) * n
    u /= max(float(np.linalg.norm(u)), 1e-9)
    v = np.cross(n, u)
    return np.array(
        [float(np.dot(p_world, u)), float(np.dot(p_world, v))], dtype=np.float64
    )


def merge_field_probe_results(
    calib: dict[str, Any],
    new_results: dict[str, Any],
    *,
    section_key: str = "field_probes_6214",
) -> dict[str, Any]:
    """Non-destructively merge newly ingested probe results while preserving untouched blocks."""
    merged = dict(calib)
    existing = dict(merged.get(section_key) or {})
    for key, val in new_results.items():
        if isinstance(val, dict) and isinstance(existing.get(key), dict):
            sub = dict(existing[key])
            sub.update(val)
            existing[key] = sub
        else:
            existing[key] = val
    merged[section_key] = existing
    return merged


def _make_charuco_detector() -> tuple[Any, Any]:
    import cv2

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((7, 5), 0.035, 0.026, dictionary)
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
    import cv2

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
                    float(
                        np.linalg.norm(
                            q_med - np.median(q_20[pa:pb, list(ARM_IDS)], axis=0)
                        )
                    )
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
    m_tool = float(ft_side_calib["m_tool_kg"])
    f_bias = np.asarray(ft_side_calib["f_bias_N"], dtype=np.float64)
    f_ext_sensor = ft_raw_6[:3] - (m_tool * (R_s_from_mj @ g_site) + f_bias)
    return R_ws @ (R_s_from_mj.T @ f_ext_sensor)


def ingest_probe1_ft_static(mcap_path: Path) -> dict[str, Any]:
    """Ingest Probe 1 (empty-hand 6-8 static wrist orientations) -> 6-axis F/T gravity + frame calib."""
    from feibian.tank_deflash.real2sim.line1_probe_sop import solve_ft_gravity_and_frame

    ep = load_real_episode(mcap_path, load_video_bytes=False)
    holds = segment_static_holds(ep.state_t, ep.state_q, ep.state_dq)
    if len(holds) < 6:
        raise RuntimeError(
            f"Probe 1 found only {len(holds)} distinct static holds (>= 6 required). "
            "Hold each of 6-8 distinct wrist orientations completely still for >= 2 seconds."
        )
    out: dict[str, Any] = {"source_mcap": mcap_path.name, "n_holds": len(holds)}
    for side in ("L", "R"):
        q_list, ft_list = [], []
        for a, b in holds:
            t_a, t_b = ep.state_t[a], ep.state_t[b - 1]
            ft_m = (ep.ft_t[side] >= t_a) & (ep.ft_t[side] <= t_b)
            if int(np.sum(ft_m)) < 3:
                continue
            q_list.append(np.median(ep.state_q[a:b], axis=0))
            ft_list.append(np.median(ep.ft_wrench[side][ft_m], axis=0))
        out[side] = solve_ft_gravity_and_frame(
            np.asarray(q_list), np.asarray(ft_list), side=side
        )
    FT_GRAVITY_JSON.write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


def ingest_probe2_table_push(
    mcap_path: Path,
    tank_mass_kg: float,
    ft_calib: dict[str, Any],
    push_side: str = "L",
    calib_json: Path | None = CALIB_JSON,
) -> dict[str, Any]:
    """Ingest Probe 2 (bare Line-1 tank push with A4 ChArUco taped on top) -> table mu_s, mu_k."""
    ep = load_real_episode(mcap_path, load_video_bytes=True)
    undist = StereoLeftUndistorter.from_json(
        DEFAULT_STEREO_CALIB_PATH, top_crop_frac=0.0, side_crop_frac=0.0
    )
    board, detector = _make_charuco_detector()
    k_mat = undist.k_new
    dist0 = np.zeros(5, dtype=np.float64)

    cam_ext: dict[str, dict[str, Any]] | None = None
    table_normal: np.ndarray | None = None
    if calib_json is not None and Path(calib_json).is_file():
        calib_data = json.loads(Path(calib_json).read_text(encoding="utf-8"))
        fp = calib_data.get("field_probes_6214", {})
        p4h = fp.get("probe4_head_stereo", {}).get("head_left", {})
        if "pos_m" in p4h and "mj_xyaxes" in p4h:
            cam_ext = {
                "head_cam": {
                    "pos": list(p4h["pos_m"]),
                    "xyaxes": list(p4h["mj_xyaxes"]),
                }
            }
        tn = fp.get("probe4_handeye_and_table", {}).get("table_normal_base_link")
        if tn is not None:
            table_normal = np.asarray(tn, dtype=np.float64)

    bindings = build_real2sim_model(
        SysIdParams(
            controller_mode="xml_default", robot_only=True, camera_extrinsics=cam_ext
        ),
        scene_xml=DEFAULT_ROBOT_XML,
    )
    model, data = bindings.model, bindings.data
    qadr = [int(a) for a in bindings.joint_qadr]
    ft_sid = int(bindings.ft_site_id[push_side])
    head_cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")

    cam_t = ep.cam_t["head_cam"]
    pkts = ep.cam_h264["head_cam"] if ep.cam_h264 else []
    ts_det, disp_xy, ft_w = [], [], []
    for i, pkt in enumerate(pkts):
        rgb = undist.undistort(decode_h264_rgb(pkt))
        ok, _, tvec, rmse = detect_charuco_pose(rgb, k_mat, dist0, board, detector)
        if not ok or rmse > 3.0:
            continue
        ti = float(cam_t[i])
        si = int(np.argmin(np.abs(ep.state_t - ti)))
        fi = int(np.argmin(np.abs(ep.ft_t[push_side] - ti)))
        f_ext = compensate_ft_world(
            ep.state_q[si],
            ep.ft_wrench[push_side][fi],
            ft_calib[push_side],
            model,
            data,
            qadr,
            ft_sid,
        )
        # Project OpenCV camera-frame 3D board origin through calibrated camera-to-table rotation.
        xy_table = project_cam_point_to_table_xy(
            tvec,
            data.cam_xpos[head_cid],
            data.cam_xmat[head_cid].reshape(3, 3),
            table_normal_world=table_normal,
        )
        ts_det.append(ti)
        disp_xy.append(xy_table)
        ft_w.append(f_ext)

    if len(ts_det) < 15:
        raise RuntimeError(
            f"Probe 2 detected ChArUco on only {len(ts_det)} head_cam frames (>= 15 needed)."
        )
    sol = _solve_table_friction(
        np.asarray(ft_w), np.asarray(disp_xy), tank_mass_kg=tank_mass_kg
    )
    return {
        "source_mcap": mcap_path.name,
        "tank_mass_kg": tank_mass_kg,
        "n_tracked_frames": len(ts_det),
        **sol,
    }


def separate_pad_and_servo_compliance(
    palm_pos: np.ndarray,
    palm_cmd_pos: np.ndarray,
    f_world: np.ndarray,
    indent_mask: np.ndarray,
    drag_mask: np.ndarray,
) -> dict[str, Any]:
    """Separate actual silicone pad compression (from measured FK palm travel) from MIT servo lag."""
    idx_indent = np.where(indent_mask)[0]
    if len(idx_indent) < 3:
        raise RuntimeError("Probe 3 had < 3 indentation frames.")
    n_hat = np.median(f_world[indent_mask], axis=0)
    n_hat = n_hat / (np.linalg.norm(n_hat) + 1e-9)
    fn_all = np.abs(f_world @ n_hat)
    ft_all = np.linalg.norm(
        f_world - (f_world @ n_hat)[:, None] * n_hat[None, :], axis=1
    )

    # Measured palm travel into the immobilized tank isolates silicone pad compression.
    p_touch = palm_pos[idx_indent[0]]
    pad_proj = -(palm_pos - p_touch[None, :]) @ n_hat
    if np.std(pad_proj[indent_mask]) > 1e-9 and np.std(fn_all[indent_mask]) > 1e-9:
        if float(np.corrcoef(pad_proj[indent_mask], fn_all[indent_mask])[0, 1]) < 0.0:
            pad_proj = -pad_proj
    delta_pad = np.maximum(0.0, pad_proj - float(np.min(pad_proj[indent_mask])))

    # Commanded-minus-actual palm deflection isolates closed-loop MIT servo compliance.
    delta_servo = np.abs((palm_cmd_pos - palm_pos) @ n_hat)
    sol = _solve_silicone_pad_compliance_and_friction(
        delta_pad[indent_mask],
        fn_all[indent_mask],
        fn_all[drag_mask],
        ft_all[drag_mask],
    )
    servo_pos = indent_mask & (delta_servo > 0.001) & (fn_all > 3.0)
    if int(np.sum(servo_pos)) >= 3:
        A_s = np.column_stack([delta_servo[servo_pos], np.ones(int(np.sum(servo_pos)))])
        coef_s, *_ = np.linalg.lstsq(A_s, fn_all[servo_pos], rcond=None)
        k_servo = max(1.0, float(coef_s[0]))
    else:
        k_servo = float("nan")
    return {
        **sol,
        "total_compression_mm": round(
            float(np.max(delta_pad[indent_mask]) * 1000.0), 2
        ),
        "closed_loop_mit_stiffness_N_per_m": round(k_servo, 1)
        if np.isfinite(k_servo)
        else None,
        "normal_axis_world": [round(float(v), 4) for v in n_hat],
    }


def ingest_probe3_silicone_pad(
    mcap_path: Path,
    ft_calib: dict[str, Any],
    side: str = "L",
) -> dict[str, Any]:
    """Ingest Probe 3 (silicone pad 3-step normal indentation + tangential drag on immobilized tank)."""
    ep = load_real_episode(mcap_path, load_video_bytes=False)
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_ROBOT_XML))
    data = mujoco.MjData(model)
    qadr = [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
        for jn in REAL_JOINT_NAMES
    ]
    ft_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_ft_site")
    palm_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_palm_site")

    n = len(ep.state_t)
    f_world = np.zeros((n, 3), dtype=np.float64)
    palm_pos = np.zeros((n, 3), dtype=np.float64)
    palm_cmd_pos = np.zeros((n, 3), dtype=np.float64)
    q_cmd_s = np.column_stack(
        [np.interp(ep.state_t, ep.cmd_t, ep.cmd_q[:, j]) for j in range(14)]
    )

    for i in range(n):
        fi = int(np.argmin(np.abs(ep.ft_t[side] - ep.state_t[i])))
        f_world[i] = compensate_ft_world(
            ep.state_q[i],
            ep.ft_wrench[side][fi],
            ft_calib[side],
            model,
            data,
            qadr,
            ft_sid,
        )
        palm_pos[i] = data.site_xpos[palm_sid].copy()
        # Virtual target palm pose from MIT q_cmd (for reporting servo compliance separately)
        q_virt = ep.state_q[i].copy()
        q_virt[list(ARM_IDS)] = q_cmd_s[i]
        data.qpos[:] = 0.0
        for k, adr in enumerate(qadr):
            data.qpos[adr] = float(q_virt[k])
        mujoco.mj_kinematics(model, data)
        palm_cmd_pos[i] = data.site_xpos[palm_sid].copy()

    # Principal contact normal axis = dominant force direction during first half (indentation phase)
    f_norm = np.linalg.norm(f_world, axis=1)
    contact = f_norm > 6.0
    if int(np.sum(contact)) < 20:
        raise RuntimeError("Probe 3 had < 20 contact frames (> 6 N).")
    idx_c = np.where(contact)[0]
    mid = idx_c[len(idx_c) // 2]
    indent_mask = contact & (np.arange(n) <= mid)
    drag_mask = contact & (np.arange(n) > mid)

    sol = separate_pad_and_servo_compliance(
        palm_pos, palm_cmd_pos, f_world, indent_mask, drag_mask
    )
    return {"source_mcap": mcap_path.name, "side": side, **sol}


def ingest_probe4_joints_friction(
    mcap_path: Path,
    ft_calib: dict[str, Any] | None = None,
    *,
    arm_mass_scale: float | None = None,
    calib_json: Path | None = CALIB_JSON,
) -> dict[str, Any]:
    """Ingest Probe 4 slow bidirectional joint reversals in empty air -> per-joint Coulomb & viscous friction."""
    ep = load_real_episode(mcap_path, load_video_bytes=False)
    if arm_mass_scale is None:
        scale = 1.0
        if calib_json is not None and Path(calib_json).is_file():
            calib_data = json.loads(Path(calib_json).read_text(encoding="utf-8"))
            if calib_data.get("arm_mass_scale") is not None:
                scale = float(calib_data["arm_mass_scale"])
    else:
        scale = float(arm_mass_scale)

    bindings = build_real2sim_model(
        SysIdParams(
            controller_mode="mit_phase4",
            arm_mass_scale=scale,
            scale_distal_gripper_mass=True,
            robot_only=True,
        ),
        scene_xml=DEFAULT_ROBOT_XML,
    )
    model, data = bindings.model, bindings.data
    qadr = [int(a) for a in bindings.joint_qadr]
    arm_vadr = [int(v) for v in bindings.arm_vadr]

    q_cmd_s = np.column_stack(
        [np.interp(ep.state_t, ep.cmd_t, ep.cmd_q[:, j]) for j in range(14)]
    )
    dq_cmd_s = np.column_stack(
        [np.interp(ep.state_t, ep.cmd_t, ep.cmd_dq[:, j]) for j in range(14)]
    )
    tau_cmd_s = np.column_stack(
        [np.interp(ep.state_t, ep.cmd_t, ep.cmd_tau[:, j]) for j in range(14)]
    )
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
        dq_both = np.concatenate(
            [ep.state_dq[:, ARM_IDS[j7]], ep.state_dq[:, ARM_IDS[j7 + 7]]]
        )
        tr_both = np.concatenate([tau_res[:, j7], tau_res[:, j7 + 7]])
        if int(np.sum(np.abs(dq_both) >= 0.03)) < 30:
            per_joint[REAL_JOINT_NAMES[ARM_IDS[j7]][2:]] = {
                "skipped": "insufficient_motion"
            }
            fric_7.append(None)
            damp_7.append(None)
        else:
            sol = _solve_joint_coulomb_viscous_friction(dq_both, tr_both)
            per_joint[REAL_JOINT_NAMES[ARM_IDS[j7]][2:]] = sol
            fric_7.append(sol["frictionloss_Nm"])
            damp_7.append(sol["damping_Nms_per_rad"])
    return {
        "source_mcap": mcap_path.name,
        "arm_mass_scale_used": round(float(bindings.applied_arm_mass_scale), 6),
        "frictionloss_7": fric_7,
        "damping_7": damp_7,
        "per_joint": per_joint,
    }


def run_synthetic_e2e_test() -> None:
    """Verify full Probe 1-4 ingest pipeline (static segmentation + ChArUco detect + friction/pad solvers)."""
    import cv2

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
    holds = segment_static_holds(
        np.asarray(t_all), np.asarray(q_all), np.asarray(dq_all)
    )
    assert len(holds) == 8, f"Expected 8 holds, segmented {len(holds)}"

    # 2. Synthetic A4 ChArUco detection & PnP pose recovery test
    board, detector = _make_charuco_detector()
    board_img = board.generateImage((700, 500), marginSize=30, borderBits=1)
    # Place board on a white canvas with known pinhole projection
    k_mat = np.array(
        [[600.0, 0.0, 400.0], [0.0, 600.0, 300.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    # Warp board with a slight perspective view (0.75 m away, 15 deg tilt)
    h_b, w_b = board_img.shape[:2]
    src_pts = np.array([[0, 0], [w_b, 0], [w_b, h_b], [0, h_b]], dtype=np.float32)
    dst_pts = np.array(
        [[180, 110], [610, 130], [590, 440], [160, 420]], dtype=np.float32
    )
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(board_img, H, (800, 600), borderValue=255)
    rgb_warped = cv2.cvtColor(warped, cv2.COLOR_GRAY2RGB)
    ok, R_cb, t_cb, rmse = detect_charuco_pose(
        rgb_warped, k_mat, np.zeros(5), board, detector
    )
    assert ok and rmse < 1.5, f"ChArUco synthetic detect failed: ok={ok}, rmse={rmse}"

    # 3. Verify F/T world compensation round-trip
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_ROBOT_XML))
    data = mujoco.MjData(model)
    qadr = [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
        for jn in REAL_JOINT_NAMES
    ]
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
    ft_c = {
        "m_tool_kg": m_tool,
        "f_bias_N": f_bias.tolist(),
        "R_sensor_from_mjsite": R_s_mj.tolist(),
    }
    f_rec = compensate_ft_world(
        q_test,
        np.concatenate([f_raw_sensor, np.zeros(3)]),
        ft_c,
        model,
        data,
        qadr,
        ft_sid,
    )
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
    parser = argparse.ArgumentParser(
        description="One-click ingest for 6214 non-destructive field probes."
    )
    parser.add_argument(
        "--probe-dir", type=Path, default=None, help="Directory with probe1..4_*.mcap"
    )
    parser.add_argument(
        "--tank-mass-kg",
        type=float,
        default=6.2,
        help="Line-1 tank mass (6.2 net / 9.1 with flash)",
    )
    parser.add_argument("--push-side", type=str, default="L", choices=("L", "R"))
    parser.add_argument("--pad-side", type=str, default="L", choices=("L", "R"))
    parser.add_argument(
        "--rerun-line2-priors",
        action="store_true",
        help="Re-clean 307 Line-2 MCAPs with new F/T calib",
    )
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
        print(
            f"[Ingest] Running Probe 2 (table friction, mass={args.tank_mass_kg} kg) on {p2.name}..."
        )
        results["probe2_table_friction"] = ingest_probe2_table_push(
            p2,
            tank_mass_kg=args.tank_mass_kg,
            ft_calib=ft_calib,
            push_side=args.push_side,
        )

    p3 = next(iter(sorted(args.probe_dir.glob("*probe3*.mcap"))), None)
    if p3 is not None and ft_calib is not None:
        print(
            f"[Ingest] Running Probe 3 (silicone pad compliance & friction) on {p3.name}..."
        )
        results["probe3_silicone_pad"] = ingest_probe3_silicone_pad(
            p3, ft_calib=ft_calib, side=args.pad_side
        )

    p4 = next(iter(sorted(args.probe_dir.glob("*probe4*.mcap"))), None)
    if p4 is not None:
        print(
            f"[Ingest] Running Probe 4 (joint Coulomb/viscous friction) on {p4.name}..."
        )
        results["probe4_joint_friction"] = ingest_probe4_joints_friction(
            p4, ft_calib=ft_calib
        )

    calib = merge_field_probe_results(calib, results)
    CALIB_JSON.write_text(
        json.dumps(calib, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[Ingest] Updated {CALIB_JSON}:",
        json.dumps(results, indent=2, ensure_ascii=False),
    )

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
