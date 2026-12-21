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

"""End-to-end Real2Sim calibration pipeline for Cruzr S2 #0980 from task MCAP archives.

Runs four modular stages on a ``.zip`` archive (streamed without full extraction) or a
directory of 0980 MCAP recordings:
  1. ``ft``: Free-air 6-axis F/T gravity, tool mass, CoM, bias, and mounting rotation
     (``ft_gravity_0980.json``), trained on 30 episodes and evaluated blind on 10.
  2. ``sysid``: MIT torque-law transport delay identification, static gravity mass scaling,
     and 11-parameter actuator SysID with transport delay + gravity-compensated free-space
     mask (``real2sim_0980_calibrated.json``), benchmarked blind against 6214 defaults.
  3. ``priors``: 40-episode gravity-compensated peeling force, impulse, wrist torque,
     gripper stroke/velocity, tracking error, and 6-camera H.264 latency distributions
     (``round2_0980_priors.json``).
  4. ``visual``: Stereo left/right epipolar rectification check, 194 mm head-extrinsic
     arbitration (baked 95 cm XML vs ``stereo_transform_0980.yaml``), C2b wrist camera
     self-projection overlay, and 0980 Filament photometry baseline.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize

from feibian.tank_deflash.real2sim.mcap_loader import (
    ARM_IDS,
    DEFAULT_STEREO_0980_CALIB_PATH,
    REAL_JOINT_NAMES,
    StereoLeftUndistorter,
    load_real_episode,
)
from feibian.tank_deflash.real2sim.mit_controller import (
    PHASE4_ARM_KD,
    PHASE4_ARM_KP,
    SysIdParams,
    build_real2sim_model,
)
from feibian.tank_deflash.real2sim.run_sysid import (
    armature_regularization_penalty,
    replay_mit_with_bias,
    unpack_sysid_vector,
)
from feibian.tank_deflash.real2sim.vla_contract import compensate_real_ft_gravity

try:
    from rlinf.utils.logging import get_logger as _get_rlinf_logger

    _LOGGER = _get_rlinf_logger()
except Exception:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    _LOGGER = logging.getLogger("real2sim.calibrate_0980")

CALIB_DIR = Path(__file__).resolve().parent / "calib"
ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
SCENE_95CM_XML = ASSETS_DIR / "scene_95cm_front" / "tank_deflash_95cm_front.xml"
ROBOT_95CM_XML = ASSETS_DIR / "scene_95cm_front" / "cruzr_s2_95cm_front.xml"
STEREO_0980_YAML = CALIB_DIR / "stereo_transform_0980.yaml"
DEFAULT_FT_0980_JSON = CALIB_DIR / "ft_gravity_0980.json"
DEFAULT_SYSID_0980_JSON = CALIB_DIR / "real2sim_0980_calibrated.json"
DEFAULT_PRIORS_0980_JSON = CALIB_DIR / "round2_0980_priors.json"
CALIB_6214_JSON = CALIB_DIR / "real2sim_6214_calibrated.json"


def _discover_sources(
    zip_path: Path | None, mcap_dir: Path | None
) -> list[tuple[Path, str | None]]:
    """Return sorted list of ``(path, zip_member)`` tuples for all MCAP recordings."""
    if zip_path is not None:
        zp = Path(zip_path)
        with zipfile.ZipFile(zp, "r") as zf:
            members = sorted(
                n
                for n in zf.namelist()
                if n.endswith(".mcap") and not Path(n).name.startswith(".")
            )
        return [(zp, m) for m in members]
    if mcap_dir is not None:
        md = Path(mcap_dir)
        files = sorted(p for p in md.rglob("*.mcap") if not p.name.startswith("."))
        return [(p, None) for p in files]
    raise ValueError("Provide either --zip-path or --mcap-dir")


def _split_cal_blind(n_total: int) -> tuple[list[int], list[int]]:
    """Deterministic stratified 75%/25% split spanning the entire recording session."""
    blind = [i for i in range(n_total) if (i % 4) == 3]
    cal = [i for i in range(n_total) if (i % 4) != 3]
    if not blind and n_total >= 2:
        blind = [n_total - 1]
        cal = list(range(n_total - 1))
    return cal, blind


def _extract_worker_summary(
    args: tuple[int, str, str | None, str],
) -> dict[str, Any]:
    """Worker-safe extractor for F/T free-air samples, delay, gripper, and latency stats."""
    idx, path_str, zip_member, xml_str = args
    ep = load_real_episode(
        path_str,
        load_video_bytes=False,
        zip_member=zip_member,
        extra_cam_topics=True,
    )
    m = mujoco.MjModel.from_xml_path(xml_str)
    d = mujoco.MjData(m)
    j_qpos = [m.jnt_qposadr[m.joint(jn).id] for jn in REAL_JOINT_NAMES]
    ft_sids = {"L": m.site("L_ft_site").id, "R": m.site("R_ft_site").id}
    tcp_sids = {"L": m.site("L_tcp").id, "R": m.site("R_tcp").id}
    palm_sids = {"L": m.site("L_palm_site").id, "R": m.site("R_palm_site").id}

    n_st = len(ep.state_t)
    if n_st < 10:
        return {"idx": idx, "name": ep.name, "valid": False}

    # Finite-difference joint acceleration for quasi-static gating
    ddq = np.zeros_like(ep.state_dq)
    if n_st >= 3:
        ddq = np.gradient(ep.state_dq, ep.state_t, axis=0)

    fa_G: dict[str, list[list[float]]] = {"L": [], "R": []}
    fa_F: dict[str, list[list[float]]] = {"L": [], "R": []}
    fa_T: dict[str, list[list[float]]] = {"L": [], "R": []}
    start_ft: dict[str, list[float]] = {}
    palm_min_z = {"L": 9.9, "R": 9.9}

    for side in ("L", "R"):
        if len(ep.ft_t[side]) >= 5:
            m0 = ep.ft_t[side] <= 1.0
            if int(np.sum(m0)) < 3:
                m0[: min(5, len(m0))] = True
            start_ft[side] = np.median(ep.ft_wrench[side][m0, :3], axis=0).tolist()

    g_world = np.array([0.0, 0.0, -9.80665], dtype=np.float64)
    for i in range(0, n_st, 2):
        d.qpos[:] = m.qpos0
        for j, qadr in enumerate(j_qpos):
            d.qpos[qadr] = ep.state_q[i, j]
        mujoco.mj_kinematics(m, d)
        t_cur = float(ep.state_t[i])
        for side, arm_sl in (("L", slice(4, 11)), ("R", slice(11, 18))):
            p_tcp = d.site_xpos[tcp_sids[side]]
            p_palm = d.site_xpos[palm_sids[side]]
            if float(p_palm[2]) < palm_min_z[side]:
                palm_min_z[side] = float(p_palm[2])
            if len(ep.ft_t[side]) < 5 or len(ep.grip_state_t[side]) < 2:
                continue
            fi = min(int(np.searchsorted(ep.ft_t[side], t_cur)), len(ep.ft_t[side]) - 1)
            gi = min(
                int(np.searchsorted(ep.grip_state_t[side], t_cur)),
                len(ep.grip_state_t[side]) - 1,
            )
            grip_open = float(ep.grip_state_pos[side][gi]) > 0.045
            dq_norm = float(np.linalg.norm(ep.state_dq[i, arm_sl]))
            ddq_norm = float(np.linalg.norm(ddq[i, arm_sl]))
            in_free_zone = (
                float(p_tcp[2]) > 1.18 or float(p_tcp[0]) < 0.45 or t_cur < 1.5
            )
            if grip_open and in_free_zone and dq_norm < 0.40 and ddq_norm < 2.0:
                r_site = d.site_xmat[ft_sids[side]].reshape(3, 3)
                g_site = r_site.T @ g_world
                fa_G[side].append(g_site.tolist())
                fa_F[side].append(ep.ft_wrench[side][fi, :3].tolist())
                fa_T[side].append(ep.ft_wrench[side][fi, 3:6].tolist())

    # Estimate MIT torque-law transport delay (0..16 ms)
    delay_rmse: dict[int, float] = {}
    if len(ep.cmd_t) > 100 and np.all(ep.cmd_kp > 0):
        t_st = ep.state_t
        kp = ep.cmd_kp
        kd = ep.cmd_kd
        q_arm = ep.state_q[:, list(ARM_IDS)]
        dq_arm = ep.state_dq[:, list(ARM_IDS)]
        tau_arm = ep.state_tau[:, list(ARM_IDS)]
        sl = slice(20, max(21, n_st - 20))
        for lag_ms in range(0, 17, 1):
            t_q = t_st - lag_ms * 1e-3
            q_c = np.column_stack(
                [np.interp(t_q, ep.cmd_t, ep.cmd_q[:, k]) for k in range(14)]
            )
            dq_c = np.column_stack(
                [np.interp(t_q, ep.cmd_t, ep.cmd_dq[:, k]) for k in range(14)]
            )
            tau_c = np.column_stack(
                [np.interp(t_q, ep.cmd_t, ep.cmd_tau[:, k]) for k in range(14)]
            )
            tau_pred = kp * (q_c - q_arm) + kd * (dq_c - dq_arm) + tau_c
            err = tau_arm[sl] - tau_pred[sl]
            delay_rmse[lag_ms] = float(np.sqrt(np.mean(err * err)))

    # Camera H.264 pipeline delays (log_time - header.stamp)
    cam_delays_ms: dict[str, dict[str, float]] = {}
    for cname, ct in ep.cam_t.items():
        clt = ep.cam_log_t.get(cname)
        if len(ct) > 0 and clt is not None and len(clt) == len(ct):
            d_ms = (clt - ct) * 1000.0
            cam_delays_ms[cname] = {
                "n": int(len(d_ms)),
                "p50_ms": float(np.median(d_ms)),
                "p95_ms": float(np.percentile(d_ms, 95)),
                "max_ms": float(np.max(d_ms)),
            }

    # Gripper stroke & empirical closing/opening speeds
    grip_stats: dict[str, dict[str, float]] = {}
    for side in ("L", "R"):
        gp = ep.grip_state_pos[side]
        gt = ep.grip_state_t[side]
        if len(gp) >= 5:
            dp_dt = np.gradient(gp, gt)
            close_v = -dp_dt[dp_dt < -0.02]
            open_v = dp_dt[dp_dt > 0.02]
            vel_msg = (
                ep.grip_state_vel[side]
                if ep.grip_state_vel is not None and len(ep.grip_state_vel[side])
                else np.zeros(1)
            )
            grip_stats[side] = {
                "min_mm": float(np.min(gp) * 1000.0),
                "max_mm": float(np.max(gp) * 1000.0),
                "close_dpdt_p90_mmps": float(np.percentile(close_v, 90) * 1000.0)
                if len(close_v) >= 3
                else 0.0,
                "open_dpdt_p90_mmps": float(np.percentile(open_v, 90) * 1000.0)
                if len(open_v) >= 3
                else 0.0,
                "vel_msg_max_mmps": float(np.max(np.abs(vel_msg)) * 1000.0),
                "has_cmd_topic": bool(len(ep.grip_cmd_t[side]) > 0),
            }

    return {
        "idx": idx,
        "name": ep.name,
        "t0": float(ep.t0),
        "duration_s": float(ep.duration_s),
        "valid": True,
        "torso_head_med": np.median(
            ep.state_q[:, [0, 1, 2, 3, 18, 19]], axis=0
        ).tolist(),
        "cmd_kp": ep.cmd_kp.tolist(),
        "cmd_kd": ep.cmd_kd.tolist(),
        "fa_G": fa_G,
        "fa_F": fa_F,
        "fa_T": fa_T,
        "start_ft": start_ft,
        "palm_min_z": palm_min_z,
        "delay_rmse": delay_rmse,
        "cam_delays_ms": cam_delays_ms,
        "grip_stats": grip_stats,
    }


def _fit_side_ft_gravity(
    g_cal: np.ndarray,
    f_cal: np.ndarray,
    t_cal: np.ndarray,
    g_blind: np.ndarray,
    f_blind: np.ndarray,
    t_blind: np.ndarray,
    side: str,
) -> dict[str, Any]:
    """Fit rigid-body & affine F/T gravity model via IRLS on cal and evaluate blind."""
    a_cal = np.column_stack([g_cal, np.ones(len(g_cal), dtype=np.float64)])
    w = np.ones(len(g_cal), dtype=np.float64)
    coef = np.zeros((4, 3), dtype=np.float64)
    for _ in range(30):
        coef, *_ = np.linalg.lstsq(a_cal * w[:, None], f_cal * w[:, None], rcond=None)
        res = np.linalg.norm(f_cal - a_cal @ coef, axis=1)
        mad = max(0.20, 1.4826 * float(np.median(res)))
        w = 1.0 / np.maximum(1.0, (res / (2.0 * mad)) ** 2)

    res_aff_cal = np.linalg.norm(f_cal - a_cal @ coef, axis=1)
    inl_thresh = min(3.0, max(1.8, 2.5 * float(np.median(res_aff_cal))))
    inl_cal = res_aff_cal < inl_thresh
    if int(np.sum(inl_cal)) < 20:
        inl_cal = res_aff_cal <= float(np.percentile(res_aff_cal, 60))

    # Re-fit affine strictly on free-air inliers
    coef_in, *_ = np.linalg.lstsq(a_cal[inl_cal], f_cal[inl_cal], rcond=None)
    m_grav = coef_in[:3, :].T  # F_sensor = M_grav @ g_site + f_bias_affine
    f_bias_aff = coef_in[3, :]
    _, s_m, _ = np.linalg.svd(m_grav)

    # Fit rigid-body Procrustes m_tool * R @ g_site + f_bias on inliers
    g_in = g_cal[inl_cal]
    f_in = f_cal[inl_cal]
    t_in = t_cal[inl_cal]
    g_c = g_in - g_in.mean(axis=0)
    f_c = f_in - f_in.mean(axis=0)
    h_mat = f_c.T @ g_c
    u_p, _, vt_p = np.linalg.svd(h_mat)
    r_est = u_p @ vt_p
    if np.linalg.det(r_est) < 0:
        u_p[:, -1] *= -1.0
        r_est = u_p @ vt_p
    m_tool = float(np.sum(f_c * (g_c @ r_est.T)) / max(float(np.sum(g_c * g_c)), 1e-9))
    f_bias_rigid = f_in.mean(axis=0) - m_tool * (g_in.mean(axis=0) @ r_est.T)

    # Orientation conditioning on normalized gravity vectors
    g_unit = g_in / 9.80665
    sv_ori = np.linalg.svd(g_unit - g_unit.mean(axis=0), compute_uv=False)
    ori_cond = float(sv_ori[0] / max(float(sv_ori[-1]), 1e-9))

    # Torque fit: T_sensor = com_sensor x (m_tool * R @ g_site) + t_bias
    fg_in = m_tool * (g_in @ r_est.T)
    n_in = len(fg_in)
    at_mat = np.zeros((3 * n_in, 6), dtype=np.float64)
    bt_vec = np.zeros(3 * n_in, dtype=np.float64)
    for k in range(n_in):
        fx, fy, fz = float(fg_in[k, 0]), float(fg_in[k, 1]), float(fg_in[k, 2])
        at_mat[3 * k + 0] = [0.0, fz, -fy, 1.0, 0.0, 0.0]
        at_mat[3 * k + 1] = [-fz, 0.0, fx, 0.0, 1.0, 0.0]
        at_mat[3 * k + 2] = [fy, -fx, 0.0, 0.0, 0.0, 1.0]
        bt_vec[3 * k : 3 * k + 3] = t_in[k]
    xt, *_ = np.linalg.lstsq(at_mat, bt_vec, rcond=None)
    com_s = xt[:3]
    t_bias = xt[3:6]

    # Cal inlier residuals
    res_rigid_cal = np.linalg.norm(
        f_in - (m_tool * (g_in @ r_est.T) + f_bias_rigid), axis=1
    )
    res_aff_in = np.linalg.norm(f_in - (g_in @ m_grav.T + f_bias_aff), axis=1)
    tres_cal = np.linalg.norm(t_in - (np.cross(com_s, fg_in) + t_bias), axis=1)

    # Blind evaluation on held-out episodes (filter obvious contact outliers > 5 N for free-air eval)
    res_aff_bl_all = np.linalg.norm(f_blind - (g_blind @ m_grav.T + f_bias_aff), axis=1)
    res_rig_bl_all = np.linalg.norm(
        f_blind - (m_tool * (g_blind @ r_est.T) + f_bias_rigid), axis=1
    )
    bl_free = res_aff_bl_all < 5.0
    if int(np.sum(bl_free)) < 10:
        bl_free = np.ones(len(res_aff_bl_all), dtype=bool)
    fg_bl = m_tool * (g_blind[bl_free] @ r_est.T)
    tres_bl = np.linalg.norm(
        t_blind[bl_free] - (np.cross(com_s, fg_bl) + t_bias), axis=1
    )

    return {
        "side": side,
        "n_cal_candidates": int(len(g_cal)),
        "n_poses": int(np.sum(inl_cal)),
        "n_blind_free": int(np.sum(bl_free)),
        "orientation_cond_number": round(ori_cond, 2),
        "m_tool_kg": round(m_tool, 4),
        "com_sensor_m": [round(float(v), 4) for v in com_s],
        "f_bias_N": [round(float(v), 3) for v in f_bias_rigid],
        "t_bias_Nm": [round(float(v), 4) for v in t_bias],
        "R_sensor_from_mjsite": [[round(float(v), 5) for v in row] for row in r_est],
        "M_grav_kg": [[round(float(v), 5) for v in row] for row in m_grav],
        "M_grav_singular_values_kg": [round(float(v), 4) for v in s_m],
        "M_grav_anisotropy_pct": round(
            float((s_m[0] - s_m[-1]) / max(float(np.mean(s_m)), 1e-6) * 100.0), 1
        ),
        "f_bias_affine_N": [round(float(v), 3) for v in f_bias_aff],
        "force_res_p50_N": round(float(np.median(res_rigid_cal)), 3),
        "force_res_p95_N": round(float(np.percentile(res_rigid_cal, 95)), 3),
        "force_res_max_N": round(float(np.max(res_rigid_cal)), 3),
        "affine_res_p50_N": round(float(np.median(res_aff_in)), 3),
        "affine_res_max_N": round(float(np.max(res_aff_in)), 3),
        "torque_res_p50_Nm": round(float(np.median(tres_cal)), 4),
        "blind_force_res_p50_N": round(float(np.median(res_rig_bl_all[bl_free])), 3),
        "blind_force_res_p95_N": round(
            float(np.percentile(res_rig_bl_all[bl_free], 95)), 3
        ),
        "blind_affine_res_p50_N": round(float(np.median(res_aff_bl_all[bl_free])), 3),
        "blind_affine_res_p95_N": round(
            float(np.percentile(res_aff_bl_all[bl_free], 95)), 3
        ),
        "blind_torque_res_p50_Nm": round(float(np.median(tres_bl)), 4),
    }


def run_stage1_ft(
    summaries: list[dict[str, Any]],
    cal_idx: list[int],
    blind_idx: list[int],
    source_desc: str,
    out_json: Path,
) -> dict[str, Any]:
    """Stage 1: Fit and blind-validate 0980 dual-arm F/T gravity and rotation model."""
    cal_set = set(cal_idx)
    blind_set = set(blind_idx)
    out: dict[str, Any] = {
        "source_mcap": source_desc,
        "station": "0980_95cm_c2b",
        "n_cal_episodes": len(cal_idx),
        "n_blind_episodes": len(blind_idx),
    }
    drift_summary: dict[str, Any] = {}
    for side in ("L", "R"):
        gc, fc, tc = [], [], []
        gb, fb, tb = [], [], []
        starts = []
        for s in summaries:
            if not s.get("valid"):
                continue
            if side in s.get("start_ft", {}):
                starts.append((s["t0"], s["start_ft"][side]))
            g_arr = s["fa_G"][side]
            if not g_arr:
                continue
            if s["idx"] in cal_set:
                gc.extend(g_arr)
                fc.extend(s["fa_F"][side])
                tc.extend(s["fa_T"][side])
            elif s["idx"] in blind_set:
                gb.extend(g_arr)
                fb.extend(s["fa_F"][side])
                tb.extend(s["fa_T"][side])
        out[side] = _fit_side_ft_gravity(
            np.asarray(gc, dtype=np.float64),
            np.asarray(fc, dtype=np.float64),
            np.asarray(tc, dtype=np.float64),
            np.asarray(gb, dtype=np.float64),
            np.asarray(fb, dtype=np.float64),
            np.asarray(tb, dtype=np.float64),
            side,
        )
        if starts:
            starts.sort(key=lambda item: item[0])
            arr = np.asarray([x[1] for x in starts], dtype=np.float64)
            drift_summary[side] = {
                "span_hours": round((starts[-1][0] - starts[0][0]) / 3600.0, 2),
                "start_ft_std_N": [round(float(v), 2) for v in np.std(arr, axis=0)],
                "start_ft_ptp_N": [round(float(v), 2) for v in np.ptp(arr, axis=0)],
            }
    out["session_bias_stability"] = drift_summary
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    _LOGGER.info("Saved 0980 F/T gravity calibration to %s", out_json)
    return out


def run_stage2_sysid(
    sources: list[tuple[Path, str | None]],
    summaries: list[dict[str, Any]],
    cal_idx: list[int],
    blind_idx: list[int],
    ft_calib: dict[str, Any],
    out_json: Path,
) -> dict[str, Any]:
    """Stage 2: Identify 0980 transport delay, arm mass scale, and actuator dynamics."""
    # Aggregate MIT torque-law delay curve across cal episodes
    lags = list(range(0, 17))
    lag_means: dict[int, float] = {}
    for lg in lags:
        vals = [
            summaries[i]["delay_rmse"][lg]
            for i in cal_idx
            if summaries[i].get("valid") and lg in summaries[i].get("delay_rmse", {})
        ]
        if vals:
            lag_means[lg] = float(np.mean(vals))
    best_lag_ms = min(lag_means, key=lambda k: lag_means[k]) if lag_means else 6
    cmd_delay_s = best_lag_ms * 1e-3
    _LOGGER.info(
        "0980 MIT torque-law optimal transport delay: %d ms (mean RMSE=%.3f Nm)",
        best_lag_ms,
        lag_means.get(best_lag_ms, 0.0),
    )

    # Load 8 diverse cal episodes (for gravity + Powell optimization) and all 10 blind episodes
    opt_indices = [
        cal_idx[int(k)] for k in np.linspace(0, len(cal_idx) - 1, min(8, len(cal_idx)))
    ]
    opt_eps = [
        load_real_episode(
            sources[i][0], load_video_bytes=False, zip_member=sources[i][1]
        )
        for i in opt_indices
    ]
    blind_eps = [
        load_real_episode(
            sources[i][0], load_video_bytes=False, zip_member=sources[i][1]
        )
        for i in blind_idx
    ]

    # Step 2a: Static gravity mass scaling on 95cm robot XML (scale=1.0 baseline)
    p_base = SysIdParams(
        controller_mode="mit_phase4",
        armature_7=(0.015,) * 7,
        damping_7=(0.8,) * 7,
        frictionloss_7=(0.02,) * 7,
        arm_mass_scale=1.0,
        arm_transport_delay_s=cmd_delay_s,
        use_mcap_tau_ff=False,
        robot_only=True,
        calib_station="0980",
    )
    b_base = build_real2sim_model(p_base, scene_xml=ROBOT_95CM_XML)

    sim_g_list, tau_mit_list, tau_real_list, tau_cmd_list = [], [], [], []
    for ep in opt_eps:
        # Gravity-compensated free-space mask
        r_net = {}
        for side in ("L", "R"):
            rw6 = np.column_stack(
                [
                    np.interp(ep.state_t, ep.ft_t[side], ep.ft_wrench[side][:, k])
                    for k in range(6)
                ]
            )
            net6, ok = compensate_real_ft_gravity(
                ep.state_t,
                ep.state_q,
                rw6,
                side,
                ft_calib,
                tare_window_s=0.5,
                apply_residual_tare=False,
                robot_xml=ROBOT_95CM_XML,
            )
            r_net[side] = (
                np.linalg.norm(net6[:, :3], axis=1)
                if ok
                else np.full(len(ep.state_t), 99.0)
            )
        dq_max = np.max(np.abs(ep.state_dq[:, list(ARM_IDS)]), axis=1)
        free_idx = np.where((r_net["L"] < 6.0) & (r_net["R"] < 6.0) & (dq_max < 0.25))[
            0
        ]
        if len(free_idx) < 10:
            free_idx = np.where((r_net["L"] < 8.0) & (r_net["R"] < 8.0))[0]
        if len(free_idx) > 60:
            free_idx = free_idx[np.linspace(0, len(free_idx) - 1, 60, dtype=int)]
        for i in free_idx:
            b_base.data.qpos[b_base.joint_qadr] = ep.state_q[i]
            b_base.data.qvel[:] = 0.0
            mujoco.mj_forward(b_base.model, b_base.data)
            sg = b_base.data.qfrc_bias[b_base.arm_vadr].copy()
            c_idx = int(np.argmin(np.abs(ep.cmd_t - (ep.state_t[i] - cmd_delay_s))))
            tau_mit = (
                ep.cmd_kp * (ep.cmd_q[c_idx] - ep.state_q[i, list(ARM_IDS)])
                + ep.cmd_kd * (ep.cmd_dq[c_idx] - ep.state_dq[i, list(ARM_IDS)])
                + ep.cmd_tau[c_idx]
            )
            sim_g_list.append(sg)
            tau_mit_list.append(tau_mit)
            tau_real_list.append(ep.state_tau[i, list(ARM_IDS)].copy())
            tau_cmd_list.append(ep.cmd_tau[c_idx].copy())

    sg_arr = np.asarray(sim_g_list, dtype=np.float64)
    tm_arr = np.asarray(tau_mit_list, dtype=np.float64)
    tr_arr = np.asarray(tau_real_list, dtype=np.float64)
    tc_arr = np.asarray(tau_cmd_list, dtype=np.float64)
    grav_cols = [0, 3, 5, 7, 10, 12]
    sg_flat = sg_arr[:, grav_cols].ravel()
    scale_mit = float(
        np.dot(sg_flat, tm_arr[:, grav_cols].ravel())
        / (np.dot(sg_flat, sg_flat) + 1e-6)
    )
    scale_meas = float(
        np.dot(sg_flat, tr_arr[:, grav_cols].ravel())
        / (np.dot(sg_flat, sg_flat) + 1e-6)
    )
    scale_cmd = float(
        np.dot(sg_flat, tc_arr[:, grav_cols].ravel())
        / (np.dot(sg_flat, sg_flat) + 1e-6)
    )
    arm_mass_scale = float(np.clip(scale_mit, 0.95, 1.35))
    tau_bias_14 = np.clip(
        np.median(arm_mass_scale * sg_arr - tm_arr, axis=0), -6.0, 6.0
    )
    _LOGGER.info(
        "0980 arm_mass_scale: mit=%.4f meas=%.4f cmd_tau=%.4f -> using %.4f",
        scale_mit,
        scale_meas,
        scale_cmd,
        arm_mass_scale,
    )

    p_s2 = SysIdParams(
        controller_mode="mit_phase4",
        armature_7=(0.10, 0.10, 0.07, 0.08, 0.04, 0.03, 0.02),
        damping_7=(2.0, 2.0, 1.6, 1.5, 1.0, 0.8, 0.6),
        frictionloss_7=(1.5, 1.2, 0.9, 1.2, 0.6, 0.5, 0.3),
        arm_mass_scale=arm_mass_scale,
        arm_transport_delay_s=cmd_delay_s,
        use_mcap_tau_ff=True,
        robot_only=True,
        calib_station="0980",
    )
    b_s2 = build_real2sim_model(p_s2, scene_xml=ROBOT_95CM_XML)

    # Optimize 11-D physical vector on 4 diverse episodes (fast stride=2), then validate on all 8 cal + 10 blind
    powell_eps = [opt_eps[0], opt_eps[2], opt_eps[5], opt_eps[-1]]

    def obj(x: np.ndarray) -> float:
        p, tb = unpack_sysid_vector(
            x, arm_mass_scale, tau_bias_14, arm_transport_delay_s=cmd_delay_s
        )
        losses = []
        for ep in powell_eps:
            r = replay_mit_with_bias(
                ep,
                b_s2,
                p,
                tb,
                stride=2,
                ft_calib=ft_calib,
                ft_robot_xml=ROBOT_95CM_XML,
            )
            losses.append(
                r["q_err_free_p95_rad"]
                + 0.5 * r["q_err_free_p50_rad"]
                + 0.002 * r["tau_err_free_p50_nm"]
            )
        return float(np.mean(losses)) + armature_regularization_penalty(x)

    x0 = np.array(
        [1.5, 1.2, 0.5, 2.0, 1.5, 0.8, 0.10, 0.06, 0.03, 1.0, 1.0], dtype=np.float64
    )
    loss0 = obj(x0)
    res_opt = minimize(
        obj,
        x0,
        method="Powell",
        options={"maxiter": 4, "maxfev": 70, "xtol": 0.04, "ftol": 0.0005},
    )
    p_s3, tb_s3 = unpack_sysid_vector(
        res_opt.x, arm_mass_scale, tau_bias_14, arm_transport_delay_s=cmd_delay_s
    )
    _LOGGER.info(
        "0980 SysID Powell: loss %.4f -> %.4f (nfev=%d), ar=%s, dp=%s, fl=%s",
        loss0,
        float(res_opt.fun),
        int(res_opt.nfev),
        [round(v, 3) for v in p_s3.armature_7],
        [round(v, 2) for v in p_s3.damping_7],
        [round(v, 2) for v in p_s3.frictionloss_7],
    )

    # Benchmark against legacy 6214 saturated params (with and without 0980 delay) on all 8 cal + 10 blind
    c6214 = json.loads(CALIB_6214_JSON.read_text(encoding="utf-8"))
    s3_6214 = c6214["s3_params"]
    p_legacy_6214 = SysIdParams(
        controller_mode="mit_phase4",
        armature_7=tuple(s3_6214["armature_7"]),
        damping_7=tuple(s3_6214["damping_7"]),
        frictionloss_7=tuple(s3_6214["frictionloss_7"]),
        arm_mass_scale=float(s3_6214["arm_mass_scale"]),
        arm_transport_delay_s=0.0,
        vel_ff_scale=float(s3_6214.get("vel_ff_scale", 1.0)),
        use_mcap_tau_ff=True,
        robot_only=True,
        calib_station="0980",
    )
    b_legacy = build_real2sim_model(p_legacy_6214, scene_xml=ROBOT_95CM_XML)

    p_s1 = SysIdParams(
        controller_mode="mit_phase4",
        armature_7=(0.015,) * 7,
        damping_7=(0.8,) * 7,
        frictionloss_7=(0.02,) * 7,
        arm_mass_scale=1.0,
        arm_transport_delay_s=cmd_delay_s,
        use_mcap_tau_ff=True,
        robot_only=True,
        calib_station="0980",
    )
    b_s1 = build_real2sim_model(p_s1, scene_xml=ROBOT_95CM_XML)

    # Also test S3 with zero runtime tau_bias (reflecting real simulation without s3_tau_bias_14)
    suites = {
        "S_legacy_6214_no_delay": (p_legacy_6214, b_legacy, np.zeros(14)),
        "S1_0980_uncalibrated_delay": (p_s1, b_s1, np.zeros(14)),
        "S3_0980_sysid_no_bias": (p_s3, b_s2, np.zeros(14)),
        "S3_0980_sysid_with_bias": (p_s3, b_s2, tb_s3),
    }
    eval_table: dict[str, Any] = {}
    for sname, (sp, sb, stb) in suites.items():
        cal_r = [
            replay_mit_with_bias(
                ep,
                sb,
                sp,
                stb,
                stride=1,
                ft_calib=ft_calib,
                ft_robot_xml=ROBOT_95CM_XML,
            )
            for ep in opt_eps
        ]
        bl_r = [
            replay_mit_with_bias(
                ep,
                sb,
                sp,
                stb,
                stride=1,
                ft_calib=ft_calib,
                ft_robot_xml=ROBOT_95CM_XML,
            )
            for ep in blind_eps
        ]
        eval_table[sname] = {
            "cal_free_q_p50_rad": round(
                float(np.mean([r["q_err_free_p50_rad"] for r in cal_r])), 5
            ),
            "cal_free_q_p95_rad": round(
                float(np.mean([r["q_err_free_p95_rad"] for r in cal_r])), 5
            ),
            "cal_free_tau_p50_nm": round(
                float(np.mean([r["tau_err_free_p50_nm"] for r in cal_r])), 3
            ),
            "blind_free_q_p50_rad": round(
                float(np.mean([r["q_err_free_p50_rad"] for r in bl_r])), 5
            ),
            "blind_free_q_p95_rad": round(
                float(np.mean([r["q_err_free_p95_rad"] for r in bl_r])), 5
            ),
            "blind_free_tau_p50_nm": round(
                float(np.mean([r["tau_err_free_p50_nm"] for r in bl_r])), 3
            ),
            "blind_free_tau_p95_nm": round(
                float(np.mean([r["tau_err_free_p95_nm"] for r in bl_r])), 3
            ),
        }

    # Aggregate 40-episode gripper speed & camera latency summaries
    cam_lat_agg: dict[str, Any] = {}
    for cname in (
        "head_cam",
        "stereo_right",
        "L_wrist_cam",
        "R_wrist_cam",
        "waist_cam",
    ):
        p50s = [
            s["cam_delays_ms"][cname]["p50_ms"]
            for s in summaries
            if s.get("valid") and cname in s.get("cam_delays_ms", {})
        ]
        p95s = [
            s["cam_delays_ms"][cname]["p95_ms"]
            for s in summaries
            if s.get("valid") and cname in s.get("cam_delays_ms", {})
        ]
        if p50s:
            cam_lat_agg[cname] = {
                "n_episodes": len(p50s),
                "p50_ms": round(float(np.median(p50s)), 2),
                "p95_ms": round(float(np.median(p95s)), 2),
                "range_p50_ms": [
                    round(float(np.min(p50s)), 2),
                    round(float(np.max(p50s)), 2),
                ],
            }

    grip_agg: dict[str, Any] = {}
    for side in ("L", "R"):
        mins = [
            s["grip_stats"][side]["min_mm"]
            for s in summaries
            if s.get("valid") and side in s.get("grip_stats", {})
        ]
        maxs = [
            s["grip_stats"][side]["max_mm"]
            for s in summaries
            if s.get("valid") and side in s.get("grip_stats", {})
        ]
        cv = [
            s["grip_stats"][side]["close_dpdt_p90_mmps"]
            for s in summaries
            if s.get("valid")
            and side in s.get("grip_stats", {})
            and s["grip_stats"][side]["close_dpdt_p90_mmps"] > 0
        ]
        ov = [
            s["grip_stats"][side]["open_dpdt_p90_mmps"]
            for s in summaries
            if s.get("valid")
            and side in s.get("grip_stats", {})
            and s["grip_stats"][side]["open_dpdt_p90_mmps"] > 0
        ]
        vm = [
            s["grip_stats"][side]["vel_msg_max_mmps"]
            for s in summaries
            if s.get("valid") and side in s.get("grip_stats", {})
        ]
        grip_agg[side] = {
            "min_mm_p05": round(float(np.percentile(mins, 5)), 2) if mins else 0.0,
            "max_mm_p95": round(float(np.percentile(maxs, 95)), 2) if maxs else 0.0,
            "close_speed_p50_mmps": round(float(np.median(cv)), 1) if cv else 0.0,
            "open_speed_p50_mmps": round(float(np.median(ov)), 1) if ov else 0.0,
            "vel_msg_max_p50_mmps": round(float(np.median(vm)), 1) if vm else 0.0,
            "deadtime_identifiable": False,
        }

    palm_z_all = [
        min(s["palm_min_z"]["L"], s["palm_min_z"]["R"])
        for s in summaries
        if s.get("valid")
    ]
    torso_med = np.median(
        [s["torso_head_med"] for s in summaries if s.get("valid")], axis=0
    )

    output = {
        "station": "0980_95cm_c2b",
        "robot_xml": str(
            ROBOT_95CM_XML.relative_to(Path(__file__).resolve().parents[3])
        ),
        "n_total_episodes": len(sources),
        "n_cal_episodes": len(cal_idx),
        "n_blind_episodes": len(blind_idx),
        "mit_gains_verified": {
            "kp_7": [round(float(v), 1) for v in PHASE4_ARM_KP[:7]],
            "kd_7": [round(float(v), 2) for v in PHASE4_ARM_KD[:7]],
        },
        "torso_head_posture_median": {
            "lifter_1_2_3": [round(float(v), 4) for v in torso_med[:3]],
            "waist_yaw": round(float(torso_med[3]), 4),
            "head_yaw": round(float(torso_med[4]), 4),
            "head_pitch": round(float(torso_med[5]), 4),
        },
        "transport_delay_sweep_rmse_nm": {
            str(k): round(v, 4) for k, v in sorted(lag_means.items())
        },
        "identified_transport_delay_s": cmd_delay_s,
        "mass_scale_estimates": {
            "from_mit_torque": round(scale_mit, 4),
            "from_meas_tau": round(scale_meas, 4),
            "from_cmd_tau": round(scale_cmd, 4),
            "selected": round(arm_mass_scale, 4),
        },
        "s3_params": p_s3.to_dict(),
        "s3_tau_bias_14": [round(float(v), 4) for v in tb_s3],
        "sysid_eval_table": eval_table,
        "camera_latencies_ms": cam_lat_agg,
        "gripper_telemetry_summary": grip_agg,
        "workspace_table_z_estimate_m": {
            "palm_min_z_p05_m": round(float(np.percentile(palm_z_all, 5)), 4),
            "estimated_table_z_m": round(
                float(np.percentile(palm_z_all, 5)) - 0.025, 4
            ),
            "sim_95cm_table_z_m": 0.817,
        },
        "unidentifiable_from_task_mcaps": [
            "gripper_deadtime_ms (no /ecat/*_grip/cmd topic)",
            "table_tank_friction_mu (no Probe 2 pure-slide segment)",
            "silicone_pad_solref_and_mu (no Probe 3 vertical-press + bare-drag segment)",
            "d405_wrist_intrinsics_and_submm_handeye (no ChArUco Probe 4 recording)",
        ],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    _LOGGER.info("Saved 0980 SysID calibration to %s", out_json)
    return output


def _priors_worker(
    args: tuple[str, str | None, dict[str, Any]],
) -> dict[str, Any]:
    """Extract gravity-compensated peeling force, impulse, torque, and tracking stats."""
    path_str, zip_member, ft_calib = args
    ep = load_real_episode(
        path_str,
        load_video_bytes=False,
        zip_member=zip_member,
        extra_cam_topics=False,
    )
    if len(ep.state_t) < 10 or len(ep.ft_t["L"]) < 10 or len(ep.ft_t["R"]) < 10:
        return {"name": ep.name, "valid": False}

    net_forces: dict[str, np.ndarray] = {}
    for side in ("L", "R"):
        ft_t = ep.ft_t[side]
        q_at_ft = np.column_stack(
            [np.interp(ft_t, ep.state_t, ep.state_q[:, j]) for j in range(20)]
        )
        net6, ok = compensate_real_ft_gravity(
            ft_t,
            q_at_ft,
            ep.ft_wrench[side],
            side,
            ft_calib,
            tare_window_s=0.5,
            apply_residual_tare=True,
            robot_xml=ROBOT_95CM_XML,
        )
        if not ok:
            return {"name": ep.name, "valid": False}
        net_forces[side] = np.linalg.norm(net6[:, :3], axis=1)

    dfl, dfr = net_forces["L"], net_forces["R"]
    dt_l = float(np.median(np.diff(ep.ft_t["L"])))
    dt_r = float(np.median(np.diff(ep.ft_t["R"])))
    arm_tau = np.abs(ep.state_tau[:, list(ARM_IDS)])
    wrist_j4_j6 = arm_tau[:, [4, 5, 6, 11, 12, 13]]
    wrist_j5_j6 = arm_tau[:, [5, 6, 12, 13]]
    sh_el_tau = arm_tau[:, [0, 1, 2, 3, 7, 8, 9, 10]]

    q_cmd_s = np.column_stack(
        [np.interp(ep.state_t, ep.cmd_t, ep.cmd_q[:, j]) for j in range(14)]
    )
    q_err = np.abs(q_cmd_s - ep.state_q[:, list(ARM_IDS)])

    return {
        "name": ep.name,
        "valid": True,
        "duration_s": round(float(ep.duration_s), 2),
        "max_F_L_N": round(float(np.max(dfl)), 2),
        "max_F_R_N": round(float(np.max(dfr)), 2),
        "max_F_N": round(float(max(np.max(dfl), np.max(dfr))), 2),
        "p95_F_L_N": round(float(np.percentile(dfl, 95)), 2),
        "p95_F_R_N": round(float(np.percentile(dfr, 95)), 2),
        "imp15_Ns": round(
            float(
                max(
                    np.sum(np.maximum(0.0, dfl - 15.0)) * dt_l,
                    np.sum(np.maximum(0.0, dfr - 15.0)) * dt_r,
                )
            ),
            2,
        ),
        "imp40_Ns": round(
            float(
                max(
                    np.sum(np.maximum(0.0, dfl - 40.0)) * dt_l,
                    np.sum(np.maximum(0.0, dfr - 40.0)) * dt_r,
                )
            ),
            2,
        ),
        "dur_over_50N_s": round(
            float(max(np.sum(dfl > 50.0) * dt_l, np.sum(dfr > 50.0) * dt_r)), 3
        ),
        "max_wrist_j4_j6_Nm": round(float(np.max(wrist_j4_j6)), 2),
        "p95_wrist_j4_j6_Nm": round(float(np.percentile(wrist_j4_j6, 95)), 2),
        "max_wrist_j5_j6_Nm": round(float(np.max(wrist_j5_j6)), 2),
        "max_sh_el_Nm": round(float(np.max(sh_el_tau)), 2),
        "track_err_p95_rad": round(float(np.percentile(q_err, 95)), 4),
        "track_err_max_rad": round(float(np.max(q_err)), 4),
    }


def _quantiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "p10": round(float(np.percentile(a, 10)), 3),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p90": round(float(np.percentile(a, 90)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "max": round(float(np.max(a)), 3),
    }


def _parse_stereo_yaml(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``translation`` (xyz) and ``rotation`` (xyzw) from ``stereo_transform_0980.yaml``."""
    trans = [0.0, 0.0, 0.0]
    rot = [0.0, 0.0, 0.0, 1.0]
    sec = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith(":"):
            sec = line[:-1]
            continue
        if ":" in line:
            k, v = [tok.strip() for tok in line.split(":", 1)]
            fv = float(v)
            if sec == "translation" and k in ("x", "y", "z"):
                trans["xyz".index(k)] = fv
            elif sec == "rotation" and k in ("x", "y", "z", "w"):
                rot["xyzw".index(k)] = fv
    return np.asarray(trans, dtype=np.float64), np.asarray(rot, dtype=np.float64)


def _quat_xyzw_to_mat(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q_xyzw]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _mat_to_mj_quat_wxyz(r_mat: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(r_mat.ravel(), dtype=np.float64))
    return q


def _decode_h264_at_index(packets: list[bytes], target_idx: int) -> np.ndarray:
    """Decode H.264 stream from nearest prior IDR packet up to ``target_idx``."""
    import av

    def _is_idr(pkt: bytes) -> bool:
        return (
            b"\x00\x00\x00\x01\x65" in pkt
            or b"\x00\x00\x01\x65" in pkt
            or b"\x00\x00\x00\x01\x67" in pkt
        )

    start = 0
    for k in range(min(target_idx, len(packets) - 1), -1, -1):
        if _is_idr(packets[k]):
            start = k
            break

    codec = av.CodecContext.create("h264", "r")
    last_frame = None
    for k in range(start, min(target_idx + 1, len(packets))):
        for fr in codec.decode(av.Packet(packets[k])):
            last_frame = fr
    if last_frame is None:
        for fr in codec.decode(None):
            last_frame = fr
    if last_frame is None:
        raise RuntimeError(f"Could not decode H.264 frame at index {target_idx}")
    return last_frame.to_ndarray(format="rgb24")


def _edge_map(rgb: np.ndarray) -> np.ndarray:
    """Simple Sobel gradient magnitude normalized to [0, 1] in pure NumPy."""
    g = (
        0.299 * rgb[..., 0].astype(np.float32)
        + 0.587 * rgb[..., 1].astype(np.float32)
        + 0.114 * rgb[..., 2].astype(np.float32)
    )
    gx = g[1:-1, 2:] - g[1:-1, :-2]
    gy = g[2:, 1:-1] - g[:-2, 1:-1]
    mag = np.hypot(gx, gy)
    p95 = float(np.percentile(mag, 95)) + 1e-6
    return np.clip(mag / p95, 0.0, 1.0)


def _measure_stereo_epipolar_vertical_disparity(
    img_l: np.ndarray, img_r: np.ndarray
) -> dict[str, Any]:
    """Measure horizontal & vertical patch-matching disparity on stereo L/R 1920x1536 pair."""
    # Downsample 2x (960x768) for fast, robust NCC matching
    gl = np.asarray(
        Image.fromarray(img_l).convert("L").resize((960, 768), Image.BILINEAR),
        dtype=np.float32,
    )
    gr = np.asarray(
        Image.fromarray(img_r).convert("L").resize((960, 768), Image.BILINEAR),
        dtype=np.float32,
    )
    gx = np.abs(gl[:, 2:] - gl[:, :-2])
    gy = np.abs(gl[2:, :] - gl[:-2, :])
    grad = gx[1:-1, :] + gy[:, 1:-1]

    patch = 15
    half = patch // 2
    dvs_px = []
    dus_px = []
    # Sample textured grid points across the workcell (middle 60% of image)
    for y in range(160, 620, 28):
        for x in range(180, 780, 32):
            if float(grad[y, x]) < 22.0:
                continue
            tpl = gl[y - half : y + half + 1, x - half : x + half + 1]
            t_std = float(np.std(tpl))
            if t_std < 12.0:
                continue
            t0 = (tpl - float(np.mean(tpl))) / t_std
            # Search right image: dx in [-110, +10] (x_R <= x_L for standard L/R stereo), dy in [-12, +12]
            best_ncc = -1.0
            best_dx = 0
            best_dy = 0
            for dy in range(-10, 11, 1):
                yy = y + dy
                if yy - half < 0 or yy + half + 1 > 768:
                    continue
                for dx in range(-100, 15, 2):
                    xx = x + dx
                    if xx - half < 0 or xx + half + 1 > 960:
                        continue
                    cand = gr[yy - half : yy + half + 1, xx - half : xx + half + 1]
                    c_std = float(np.std(cand))
                    if c_std < 8.0:
                        continue
                    ncc = float(np.mean(t0 * ((cand - float(np.mean(cand))) / c_std)))
                    if ncc > best_ncc:
                        best_ncc = ncc
                        best_dx = dx
                        best_dy = dy
            if best_ncc > 0.88:
                # Scale back from 960x768 to 1920x1536 (2x)
                dus_px.append(2.0 * best_dx)
                dvs_px.append(2.0 * best_dy)

    if not dvs_px:
        return {"n_matches": 0}
    du_a = np.asarray(dus_px, dtype=np.float64)
    dv_a = np.asarray(dvs_px, dtype=np.float64)
    return {
        "n_matches": int(len(dv_a)),
        "abs_dv_p50_px": round(float(np.median(np.abs(dv_a))), 2),
        "abs_dv_p90_px": round(float(np.percentile(np.abs(dv_a), 90)), 2),
        "dv_median_px": round(float(np.median(dv_a)), 2),
        "du_median_px": round(float(np.median(du_a)), 2),
        "du_p10_p90_px": [
            round(float(np.percentile(du_a, 10)), 1),
            round(float(np.percentile(du_a, 90)), 1),
        ],
        "left_right_sign_consistent": bool(np.median(du_a) < 0.0),
    }


def run_stage4_visual(
    sources: list[tuple[Path, str | None]],
    out_dir: Path,
) -> dict[str, Any]:
    """Stage 4: Stereo epipolar check, head 194 mm arbitration, C2b overlay, and photometry."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Pick 4 representative episodes across the session
    pick_idxs = sorted(
        {int(k) for k in np.linspace(0, len(sources) - 1, min(4, len(sources)))}
    )
    m_scene = mujoco.MjModel.from_xml_path(str(SCENE_95CM_XML))
    d_scene = mujoco.MjData(m_scene)
    j_qpos = [m_scene.jnt_qposadr[m_scene.joint(jn).id] for jn in REAL_JOINT_NAMES]
    head_cid = m_scene.camera("head_cam").id

    orig_head_pos = m_scene.cam_pos[head_cid].copy()
    orig_head_quat = m_scene.cam_quat[head_cid].copy()
    orig_head_fovy = float(m_scene.cam_fovy[head_cid])

    # Parse stereo_transform_0980.yaml (ROS optical frame -> MuJoCo camera frame flip diag(1,-1,-1))
    yaml_t, yaml_q_xyzw = _parse_stereo_yaml(STEREO_0980_YAML)
    r_yaml_raw = _quat_xyzw_to_mat(yaml_q_xyzw)
    flip_opt_to_mj = np.diag([1.0, -1.0, -1.0])
    q_yaml_opt_mj = _mat_to_mj_quat_wxyz(r_yaml_raw @ flip_opt_to_mj)
    q_yaml_direct = _mat_to_mj_quat_wxyz(r_yaml_raw)

    # Candidate head camera configs to arbitrate against real stereo_left (1920x1536)
    head_candidates: list[tuple[str, np.ndarray, np.ndarray, float]] = [
        ("A_xml_baked_90deg", orig_head_pos, orig_head_quat, 90.06),
        ("B_xml_baked_74deg", orig_head_pos, orig_head_quat, 74.17),
        ("C_yaml_opt_90deg", yaml_t, q_yaml_opt_mj, 90.06),
        ("D_yaml_opt_74deg", yaml_t, q_yaml_opt_mj, 74.17),
        ("E_yaml_direct_90deg", yaml_t, q_yaml_direct, 90.06),
    ]

    # Set up offscreen MuJoCo renderer (480x384 for 5:4 1920x1536 aspect; 640x480 for wrist)
    rend_head = mujoco.Renderer(m_scene, height=384, width=480)
    rend_wrist = mujoco.Renderer(m_scene, height=240, width=320)
    # Hide tank + flexcomp for pure robot-arm silhouette arbitration (tank pose varies per episode)
    opt_robot = mujoco.MjvOption()
    opt_robot.geomgroup[:] = 0
    opt_robot.geomgroup[2] = 1  # visual meshes only
    tank_gids = [
        g
        for g in range(m_scene.ngeom)
        if "tank"
        in (mujoco.mj_id2name(m_scene, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
    ]
    orig_tank_alpha = {g: float(m_scene.geom_rgba[g, 3]) for g in tank_gids}

    undist_0980 = StereoLeftUndistorter.from_json(
        DEFAULT_STEREO_0980_CALIB_PATH,
        top_crop_frac=0.15,
        bottom_crop_frac=0.10,
        side_crop_frac=0.0,
    )
    undist_0980_raw_L = StereoLeftUndistorter.from_json(
        DEFAULT_STEREO_0980_CALIB_PATH,
        cam_key="camL",
        input_is_rectified=False,
        use_publish_params_fov=True,
        top_crop_frac=0.0,
        bottom_crop_frac=0.0,
        side_crop_frac=0.0,
    )
    undist_0980_raw_R = StereoLeftUndistorter.from_json(
        DEFAULT_STEREO_0980_CALIB_PATH,
        cam_key="camR",
        input_is_rectified=False,
        use_publish_params_fov=True,
        top_crop_frac=0.0,
        bottom_crop_frac=0.0,
        side_crop_frac=0.0,
    )

    epipolar_results = []
    epipolar_undist_results = []
    undist_sheet_saved = False
    head_scores: dict[str, list[float]] = {c[0]: [] for c in head_candidates}
    real_luma: dict[str, list[list[float]]] = {
        "head_cam": [],
        "L_wrist_cam": [],
        "R_wrist_cam": [],
    }
    sim_luma: dict[str, list[list[float]]] = {
        "head_cam": [],
        "L_wrist_cam": [],
        "R_wrist_cam": [],
    }

    # Also measure real 0980 Filament PBR photometry baseline using SharedSceneRenderer
    fil_luma: dict[str, list[list[float]]] = {
        "head_cam": [],
        "L_wrist_cam": [],
        "R_wrist_cam": [],
    }
    fil_renderer = None
    try:
        from feibian.tank_deflash.batch_datagen.render_export import (
            SharedSceneRenderer,
        )

        fil_renderer = SharedSceneRenderer(
            m_scene,
            backend="filament",
            head_render_wh=(480, 384),
            wrist_render_wh=(320, 240),
        )
    except Exception as exc:
        _LOGGER.warning("Filament renderer unavailable for photometry audit: %s", exc)

    head_sheet_saved = False
    wrist_sheet_saved = False

    try:
        for ei, src_i in enumerate(pick_idxs):
            ep = load_real_episode(
                sources[src_i][0],
                load_video_bytes=True,
                zip_member=sources[src_i][1],
                extra_cam_topics=True,
            )
            assert ep.cam_h264 is not None
            # Pick a mid-episode frame where both arms are clearly raised in front of the head cam
            mid_t = 0.45 * ep.duration_s
            st_i = int(np.argmin(np.abs(ep.state_t - mid_t)))
            hl_i = int(np.argmin(np.abs(ep.cam_t["head_cam"] - mid_t)))
            hr_i = int(np.argmin(np.abs(ep.cam_t["stereo_right"] - mid_t)))
            lw_i = int(np.argmin(np.abs(ep.cam_t["L_wrist_cam"] - mid_t)))
            rw_i = int(np.argmin(np.abs(ep.cam_t["R_wrist_cam"] - mid_t)))

            img_hl = _decode_h264_at_index(ep.cam_h264["head_cam"], hl_i)
            img_hr = _decode_h264_at_index(ep.cam_h264["stereo_right"], hr_i)
            img_lw = _decode_h264_at_index(ep.cam_h264["L_wrist_cam"], lw_i)
            img_rw = _decode_h264_at_index(ep.cam_h264["R_wrist_cam"], rw_i)

            # 1. Stereo epipolar vertical disparity check: raw vs camL/camR undistorted (first 2 eps)
            if ei < 2:
                epip = _measure_stereo_epipolar_vertical_disparity(img_hl, img_hr)
                epip["episode"] = ep.name
                epip["raw_shape"] = list(img_hl.shape)
                epipolar_results.append(epip)
                img_hl_u = undist_0980_raw_L.undistort(img_hl)
                img_hr_u = undist_0980_raw_R.undistort(img_hr)
                epip_u = _measure_stereo_epipolar_vertical_disparity(img_hl_u, img_hr_u)
                epip_u["episode"] = ep.name
                epipolar_undist_results.append(epip_u)
            else:
                img_hl_u = None

            # 2. Photometry stats on real frames (head cropped 0.15/0.10 to match VLA view)
            hl_vla = undist_0980.undistort_and_crop(img_hl)
            real_luma["head_cam"].append(hl_vla.mean(axis=(0, 1)).tolist())
            real_luma["L_wrist_cam"].append(img_lw.mean(axis=(0, 1)).tolist())
            real_luma["R_wrist_cam"].append(img_rw.mean(axis=(0, 1)).tolist())

            # Pose MuJoCo robot at exact real state_q
            d_scene.qpos[:] = m_scene.qpos0
            for j, qadr in enumerate(j_qpos):
                d_scene.qpos[qadr] = ep.state_q[st_i, j]
            mujoco.mj_forward(m_scene, d_scene)

            # Full-scene sim photometry at baked head_cam + wrists
            m_scene.cam_pos[head_cid] = orig_head_pos
            m_scene.cam_quat[head_cid] = orig_head_quat
            m_scene.cam_fovy[head_cid] = orig_head_fovy
            mujoco.mj_forward(m_scene, d_scene)
            rend_head.update_scene(d_scene, camera="head_cam")
            sim_hl_full = rend_head.render()
            h_h = sim_hl_full.shape[0]
            sim_hl_crop = sim_hl_full[int(0.15 * h_h) : int(0.90 * h_h), :, :]
            sim_luma["head_cam"].append(sim_hl_crop.mean(axis=(0, 1)).tolist())
            rend_wrist.update_scene(d_scene, camera="L_wrist_cam")
            sim_lw = rend_wrist.render()
            sim_luma["L_wrist_cam"].append(sim_lw.mean(axis=(0, 1)).tolist())
            rend_wrist.update_scene(d_scene, camera="R_wrist_cam")
            sim_rw = rend_wrist.render()
            sim_luma["R_wrist_cam"].append(sim_rw.mean(axis=(0, 1)).tolist())

            if fil_renderer is not None:
                f_imgs = fil_renderer.render_step(d_scene)
                for c_key in ("head_cam", "L_wrist_cam", "R_wrist_cam"):
                    if c_key in f_imgs:
                        fil_luma[c_key].append(f_imgs[c_key].mean(axis=(0, 1)).tolist())

            # 3. Head extrinsic arbitration: score robot-only edges vs real stereo_left (480x384)
            real_hl_480 = np.asarray(
                Image.fromarray(img_hl).resize((480, 384), Image.BILINEAR)
            )
            e_real = _edge_map(real_hl_480)
            panels_head = []
            for cname, cpos, cquat, cfovy in head_candidates:
                m_scene.cam_pos[head_cid] = cpos
                m_scene.cam_quat[head_cid] = cquat
                m_scene.cam_fovy[head_cid] = cfovy
                mujoco.mj_forward(m_scene, d_scene)
                rend_head.update_scene(
                    d_scene, camera="head_cam", scene_option=opt_robot
                )
                sim_r = rend_head.render()
                e_sim = _edge_map(sim_r)
                # Edge correlation on upper/mid robot arm region (exclude bottom background)
                er_f = e_real[30:340, 20:460].ravel()
                es_f = e_sim[30:340, 20:460].ravel()
                corr = float(
                    np.corrcoef(er_f, es_f)[0, 1]
                    if np.std(er_f) > 1e-6 and np.std(es_f) > 1e-6
                    else 0.0
                )
                head_scores[cname].append(corr)
                if not head_sheet_saved:
                    # Cyan=sim edges, blended over real image
                    blend = 0.55 * real_hl_480.astype(np.float32) + 0.45 * sim_r.astype(
                        np.float32
                    )
                    blend = np.clip(blend, 0, 255).astype(np.uint8)
                    im_p = Image.fromarray(blend)
                    draw = ImageDraw.Draw(im_p)
                    draw.rectangle([0, 0, 480, 26], fill=(0, 0, 0))
                    draw.text(
                        (8, 6),
                        f"{cname} | edge_corr={corr:.3f}",
                        fill=(255, 255, 100),
                    )
                    panels_head.append(im_p)

            if not head_sheet_saved and panels_head:
                # 2x3 contact sheet: real + 5 candidates
                im_real_p = Image.fromarray(real_hl_480)
                d_r = ImageDraw.Draw(im_real_p)
                d_r.rectangle([0, 0, 480, 26], fill=(0, 0, 0))
                d_r.text(
                    (8, 6),
                    f"REAL {ep.name[:3]} stereo_left (1920x1536)",
                    fill=(120, 255, 120),
                )
                all_p = [im_real_p] + panels_head
                sheet = Image.new("RGB", (480 * 3, 384 * 2), (20, 20, 20))
                for idx_p, im_p in enumerate(all_p[:6]):
                    sheet.paste(im_p, ((idx_p % 3) * 480, (idx_p // 3) * 384))
                sheet.save(out_dir / "visual_0980_head_arbitration.png")
                head_sheet_saved = True

            if not undist_sheet_saved and img_hl_u is not None:
                m_scene.cam_pos[head_cid] = orig_head_pos
                m_scene.cam_quat[head_cid] = orig_head_quat
                m_scene.cam_fovy[head_cid] = 90.06
                mujoco.mj_forward(m_scene, d_scene)
                rend_head.update_scene(
                    d_scene, camera="head_cam", scene_option=opt_robot
                )
                sim_90 = rend_head.render()
                u_480 = np.asarray(
                    Image.fromarray(img_hl_u).resize((480, 384), Image.BILINEAR)
                )
                b_raw = np.clip(
                    0.55 * real_hl_480.astype(np.float32)
                    + 0.45 * sim_90.astype(np.float32),
                    0,
                    255,
                ).astype(np.uint8)
                b_und = np.clip(
                    0.55 * u_480.astype(np.float32) + 0.45 * sim_90.astype(np.float32),
                    0,
                    255,
                ).astype(np.uint8)
                usheet = Image.new("RGB", (480 * 2, 384 * 2), (20, 20, 20))
                for idx_u, (lbl_u, arr_u) in enumerate(
                    [
                        ("RAW stereo_left (curved table -> fisheye!)", real_hl_480),
                        ("UNDISTORTED camL -> 90.06 deg (straight table!)", u_480),
                        ("OVERLAY: RAW + XML head_cam 90.06 deg", b_raw),
                        ("OVERLAY: UNDISTORTED + XML head_cam 90.06 deg", b_und),
                    ]
                ):
                    imu = Image.fromarray(arr_u)
                    du = ImageDraw.Draw(imu)
                    du.rectangle([0, 0, 480, 24], fill=(0, 0, 0))
                    du.text((8, 5), lbl_u, fill=(120, 255, 160))
                    usheet.paste(imu, ((idx_u % 2) * 480, (idx_u // 2) * 384))
                usheet.save(out_dir / "visual_0980_undistort_proof.png")
                undist_sheet_saved = True

            # 4. Wrist C2b self-projection comparison sheet (first episode)
            if not wrist_sheet_saved:
                real_lw_320 = np.asarray(
                    Image.fromarray(img_lw).resize((320, 240), Image.BILINEAR)
                )
                real_rw_320 = np.asarray(
                    Image.fromarray(img_rw).resize((320, 240), Image.BILINEAR)
                )
                wsheet = Image.new("RGB", (320 * 3, 240 * 2), (20, 20, 20))
                for row_i, (lbl, r_im, s_im) in enumerate(
                    [
                        ("L_wrist_cam", real_lw_320, sim_lw),
                        ("R_wrist_cam", real_rw_320, sim_rw),
                    ]
                ):
                    bl = np.clip(
                        0.55 * r_im.astype(np.float32) + 0.45 * s_im.astype(np.float32),
                        0,
                        255,
                    ).astype(np.uint8)
                    for col_i, (tag, arr) in enumerate(
                        [
                            (f"REAL {lbl}", r_im),
                            (f"SIM C2b {lbl}", s_im),
                            (f"OVERLAY {lbl}", bl),
                        ]
                    ):
                        im_w = Image.fromarray(arr)
                        dw = ImageDraw.Draw(im_w)
                        dw.rectangle([0, 0, 320, 22], fill=(0, 0, 0))
                        dw.text((6, 4), tag, fill=(255, 255, 120))
                        wsheet.paste(im_w, (col_i * 320, row_i * 240))
                wsheet.save(out_dir / "visual_0980_wrist_overlay.png")
                wrist_sheet_saved = True
    finally:
        for g, a in orig_tank_alpha.items():
            m_scene.geom_rgba[g, 3] = a
        m_scene.cam_pos[head_cid] = orig_head_pos
        m_scene.cam_quat[head_cid] = orig_head_quat
        m_scene.cam_fovy[head_cid] = orig_head_fovy
        rend_head.close()
        rend_wrist.close()
        if fil_renderer is not None:
            fil_renderer.close()

    photometry: dict[str, Any] = {}
    photometry_filament: dict[str, Any] = {}
    for cname in ("head_cam", "L_wrist_cam", "R_wrist_cam"):
        r_m = np.mean(real_luma[cname], axis=0)
        s_m = np.mean(sim_luma[cname], axis=0)
        r_l = float(0.299 * r_m[0] + 0.587 * r_m[1] + 0.114 * r_m[2])
        s_l = float(0.299 * s_m[0] + 0.587 * s_m[1] + 0.114 * s_m[2])
        photometry[cname] = {
            "real_mean_rgb": [round(float(v), 1) for v in r_m],
            "sim_mean_rgb": [round(float(v), 1) for v in s_m],
            "real_luma": round(r_l, 1),
            "sim_luma": round(s_l, 1),
            "real_over_sim_gain": round(r_l / max(s_l, 1e-3), 3),
        }
        if fil_luma[cname]:
            f_m = np.mean(fil_luma[cname], axis=0)
            f_l = float(0.299 * f_m[0] + 0.587 * f_m[1] + 0.114 * f_m[2])
            photometry_filament[cname] = {
                "real_mean_rgb": [round(float(v), 1) for v in r_m],
                "filament_mean_rgb": [round(float(v), 1) for v in f_m],
                "real_luma": round(r_l, 1),
                "filament_luma": round(f_l, 1),
                "real_over_filament_gain": round(r_l / max(f_l, 1e-3), 3),
            }

    head_rank = {k: round(float(np.mean(v)), 4) for k, v in head_scores.items() if v}
    return {
        "n_episodes_inspected": len(pick_idxs),
        "stereo_epipolar_audit_raw": epipolar_results,
        "stereo_epipolar_audit_undistorted": epipolar_undist_results,
        "head_extrinsic_edge_corr": head_rank,
        "best_head_candidate": max(head_rank, key=lambda k: head_rank[k])
        if head_rank
        else "",
        "photometry_gl_vs_real_0980": photometry,
        "photometry_filament_vs_real_0980": photometry_filament,
        "artifacts": {
            "head_arbitration_png": str(out_dir / "visual_0980_head_arbitration.png"),
            "undistort_proof_png": str(out_dir / "visual_0980_undistort_proof.png"),
            "wrist_overlay_png": str(out_dir / "visual_0980_wrist_overlay.png"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate Cruzr S2 #0980 from task MCAPs."
    )
    parser.add_argument("--zip-path", type=Path, default=None)
    parser.add_argument("--mcap-dir", type=Path, default=None)
    parser.add_argument(
        "--stages",
        type=str,
        default="all",
        help="Comma-separated stages: ft,sysid,priors,visual or all",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--ft-out", type=Path, default=DEFAULT_FT_0980_JSON)
    parser.add_argument("--sysid-out", type=Path, default=DEFAULT_SYSID_0980_JSON)
    parser.add_argument("--priors-out", type=Path, default=DEFAULT_PRIORS_0980_JSON)
    parser.add_argument("--visual-dir", type=Path, default=CALIB_DIR)
    args = parser.parse_args()

    wanted = (
        {"ft", "sysid", "priors", "visual"}
        if args.stages.strip().lower() == "all"
        else {s.strip().lower() for s in args.stages.split(",") if s.strip()}
    )
    sources = _discover_sources(args.zip_path, args.mcap_dir)
    cal_idx, blind_idx = _split_cal_blind(len(sources))
    _LOGGER.info(
        "Discovered %d MCAPs (%d cal / %d blind); running stages=%s",
        len(sources),
        len(cal_idx),
        len(blind_idx),
        sorted(wanted),
    )

    summaries: list[dict[str, Any]] = []
    if wanted & {"ft", "sysid"}:
        tasks = [
            (i, str(p), zm, str(SCENE_95CM_XML)) for i, (p, zm) in enumerate(sources)
        ]
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            summaries = list(pool.map(_extract_worker_summary, tasks))
        summaries.sort(key=lambda r: r["idx"])

    ft_calib: dict[str, Any] | None = None
    if "ft" in wanted:
        desc = str(args.zip_path.name if args.zip_path else args.mcap_dir)
        ft_calib = run_stage1_ft(summaries, cal_idx, blind_idx, desc, args.ft_out)
    elif args.ft_out.is_file():
        ft_calib = json.loads(args.ft_out.read_text(encoding="utf-8"))

    sysid_res: dict[str, Any] | None = None
    if "sysid" in wanted:
        if ft_calib is None:
            raise RuntimeError(
                "Stage 'sysid' requires ft_gravity_0980.json (run stage 'ft' first)"
            )
        sysid_res = run_stage2_sysid(
            sources, summaries, cal_idx, blind_idx, ft_calib, args.sysid_out
        )

    visual_res: dict[str, Any] | None = None
    if "visual" in wanted:
        visual_res = run_stage4_visual(sources, args.visual_dir)
        if sysid_res is None and args.sysid_out.is_file():
            sysid_res = json.loads(args.sysid_out.read_text(encoding="utf-8"))
        if sysid_res is not None:
            sysid_res["visual_self_check"] = visual_res
            args.sysid_out.write_text(
                json.dumps(sysid_res, indent=2) + "\n", encoding="utf-8"
            )
        if "priors" not in wanted and args.priors_out.is_file():
            p_existing = json.loads(args.priors_out.read_text(encoding="utf-8"))
            p_existing["visual_self_check"] = visual_res
            args.priors_out.write_text(
                json.dumps(p_existing, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

    if "priors" in wanted:
        if ft_calib is None:
            raise RuntimeError(
                "Stage 'priors' requires ft_gravity_0980.json (run stage 'ft' first)"
            )
        ptasks = [(str(p), zm, ft_calib) for p, zm in sources]
        with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            prows = list(pool.map(_priors_worker, ptasks))
        valid_p = [r for r in prows if r.get("valid")]
        priors_out = {
            "station": "0980_95cm_c2b",
            "source": str(args.zip_path.name if args.zip_path else args.mcap_dir),
            "n_episodes": len(sources),
            "n_valid": len(valid_p),
            "gravity_compensated": True,
            "ft_calib_used": str(args.ft_out.name),
            "distributions": {
                "duration_s": _quantiles([r["duration_s"] for r in valid_p]),
                "max_F_L_N": _quantiles([r["max_F_L_N"] for r in valid_p]),
                "max_F_R_N": _quantiles([r["max_F_R_N"] for r in valid_p]),
                "max_F_N": _quantiles([r["max_F_N"] for r in valid_p]),
                "p95_F_L_N": _quantiles([r["p95_F_L_N"] for r in valid_p]),
                "p95_F_R_N": _quantiles([r["p95_F_R_N"] for r in valid_p]),
                "imp15_Ns": _quantiles([r["imp15_Ns"] for r in valid_p]),
                "imp40_Ns": _quantiles([r["imp40_Ns"] for r in valid_p]),
                "dur_over_50N_s": _quantiles([r["dur_over_50N_s"] for r in valid_p]),
                "max_wrist_j4_j6_Nm": _quantiles(
                    [r["max_wrist_j4_j6_Nm"] for r in valid_p]
                ),
                "p95_wrist_j4_j6_Nm": _quantiles(
                    [r["p95_wrist_j4_j6_Nm"] for r in valid_p]
                ),
                "max_wrist_j5_j6_Nm": _quantiles(
                    [r["max_wrist_j5_j6_Nm"] for r in valid_p]
                ),
                "max_sh_el_Nm": _quantiles([r["max_sh_el_Nm"] for r in valid_p]),
                "track_err_p95_rad": _quantiles(
                    [r["track_err_p95_rad"] for r in valid_p]
                ),
            },
            "visual_self_check": visual_res,
            "per_episode": valid_p,
        }
        args.priors_out.parent.mkdir(parents=True, exist_ok=True)
        args.priors_out.write_text(
            json.dumps(priors_out, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _LOGGER.info("Saved 0980 round-2 task priors to %s", args.priors_out)


if __name__ == "__main__":
    main()
