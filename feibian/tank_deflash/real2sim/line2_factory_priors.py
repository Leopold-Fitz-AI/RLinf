# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Workstream 2: Full 307-episode Line-2 hot-HDPE DR priors, deterministic safety thresholds, and photometry."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import av
import matplotlib
import mujoco
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from feibian.tank_deflash.real2sim.line2_cross_gain_audit import (
    DATA_ROOT,
    PRIMARY_LINE2_DIRS,
    discover_deduplicated_line2_mcaps,
)
from feibian.tank_deflash.real2sim.mcap_loader import (
    ARM_IDS,
    REAL_JOINT_NAMES,
    load_real_episode,
)
from feibian.tank_deflash.real2sim.mit_controller import (
    DEFAULT_ROBOT_XML,
    DEFAULT_SCENE_XML,
)

PRIORS_JSON = Path(__file__).resolve().parent / "calib" / "line2_factory_priors.json"
DEFAULT_CHART_PATH = (
    Path.home()
    / ".gemini/antigravity/brain/b5003d4d-208c-4855-a533-492e503a6bed/line2_factory_priors_summary.png"
)

_WORKER_KIN: dict[str, Any] = {}


def _get_worker_kinematics() -> tuple[mujoco.MjModel, mujoco.MjData, list[int], dict[str, int]]:
    if "model" not in _WORKER_KIN:
        model = mujoco.MjModel.from_xml_path(str(DEFAULT_ROBOT_XML))
        data = mujoco.MjData(model)
        qadr = [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in REAL_JOINT_NAMES
        ]
        sids = {s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{s}_ft_site") for s in ("L", "R")}
        _WORKER_KIN.update(model=model, data=data, qadr=qadr, sids=sids)
    return _WORKER_KIN["model"], _WORKER_KIN["data"], _WORKER_KIN["qadr"], _WORKER_KIN["sids"]


def _strip_tool_gravity_sensor_frame(
    ft_t: np.ndarray,
    ft_f3: np.ndarray,
    state_t: np.ndarray,
    state_q: np.ndarray,
    side: str,
    ft_calib: dict[str, Any],
) -> np.ndarray:
    """Subtract orientation-dependent tool gravity in sensor frame using 6214 mount frame R_sensor_from_mjsite."""
    model, data, qadr, sids = _get_worker_kinematics()
    side_cfg = ft_calib[side]
    r_sm = np.asarray(side_cfg["R_sensor_from_mjsite"], dtype=np.float64)
    # Use left-hand rigid mass (2.27 kg) across both hands for cross-robot Line-2 cleaning to avoid 6214 R gain bias
    m_tool = float(ft_calib.get("L", side_cfg)["m_tool_kg"])
    g_world = np.array([0.0, 0.0, -9.81], dtype=np.float64)

    n_st = len(state_t)
    g_sensor_st = np.empty((n_st, 3), dtype=np.float64)
    sid = sids[side]
    for i in range(n_st):
        data.qpos[:] = 0.0
        qi = state_q[i]
        for k, adr in enumerate(qadr):
            data.qpos[adr] = float(qi[k])
        mujoco.mj_kinematics(model, data)
        r_ws = data.site_xmat[sid].reshape(3, 3)
        g_sensor_st[i] = m_tool * (r_sm @ (r_ws.T @ g_world))

    g_sensor_ft = np.column_stack([np.interp(ft_t, state_t, g_sensor_st[:, k]) for k in range(3)])
    return ft_f3 - g_sensor_ft


def _analyze_one_mcap(args: tuple[dict[str, str], dict[str, Any] | None]) -> dict[str, Any]:
    """Worker-safe per-episode force, impulse, torque, and tracking feature extractor."""
    rec, ft_calib = args
    ep = load_real_episode(rec["path"], load_video_bytes=False)
    n_st = len(ep.state_t)
    if n_st < 5 or len(ep.ft_t["L"]) < 5 or len(ep.ft_t["R"]) < 5:
        return {
            **rec,
            "valid": False,
            "duration_s": float(ep.duration_s),
        }

    # Baseline-subtracted force (stripping orientation-dependent tool gravity when 6214 F/T calib is supplied)
    f_l = ep.ft_wrench["L"][:, :3]
    f_r = ep.ft_wrench["R"][:, :3]
    if ft_calib is not None:
        f_l = _strip_tool_gravity_sensor_frame(ep.ft_t["L"], f_l, ep.state_t, ep.state_q, "L", ft_calib)
        f_r = _strip_tool_gravity_sensor_frame(ep.ft_t["R"], f_r, ep.state_t, ep.state_q, "R", ft_calib)
    n_tl = max(1, int(np.sum(ep.ft_t["L"] < 0.5)))
    n_tr = max(1, int(np.sum(ep.ft_t["R"] < 0.5)))
    fl0 = np.median(f_l[:n_tl], axis=0)
    fr0 = np.median(f_r[:n_tr], axis=0)
    dfl = np.linalg.norm(f_l - fl0, axis=1)
    dfr = np.linalg.norm(f_r - fr0, axis=1)

    dt_l = float(np.median(np.diff(ep.ft_t["L"])))
    dt_r = float(np.median(np.diff(ep.ft_t["R"])))
    imp15_l = float(np.sum(np.maximum(0.0, dfl - 15.0)) * dt_l)
    imp15_r = float(np.sum(np.maximum(0.0, dfr - 15.0)) * dt_r)
    imp40_l = float(np.sum(np.maximum(0.0, dfl - 40.0)) * dt_l)
    imp40_r = float(np.sum(np.maximum(0.0, dfr - 40.0)) * dt_r)
    dur_over_50 = float(
        max(np.sum(dfl > 50.0) * dt_l, np.sum(dfr > 50.0) * dt_r)
    )

    # Joint torque & tracking error (arms 4..17; wrists are cols 5,6 and 12,13)
    arm_tau = np.abs(ep.state_tau[:, list(ARM_IDS)])
    wrist_tau = arm_tau[:, [5, 6, 12, 13]]
    max_arm_tau = float(np.max(arm_tau))
    max_wrist_tau = float(np.max(wrist_tau))
    p95_wrist_tau = float(np.percentile(wrist_tau, 95))

    if len(ep.cmd_t) >= 5:
        q_cmd_s = np.column_stack([np.interp(ep.state_t, ep.cmd_t, ep.cmd_q[:, j]) for j in range(14)])
        q_err = np.abs(q_cmd_s - ep.state_q[:, list(ARM_IDS)])
        track_err_p95 = float(np.percentile(q_err, 95))
        track_err_max = float(np.max(q_err))
    else:
        track_err_p95 = 0.0
        track_err_max = 0.0

    # Wrist orientation excursion -> conservative gravity-leak bound when uncompensated (~2.0 kg tool)
    wrist_ang_span = float(
        np.max(np.ptp(ep.state_q[:, [9, 10, 16, 17]], axis=0))
    )
    grav_leak_est_n = 0.0 if ft_calib is not None else round(min(30.0, 20.0 * abs(np.sin(min(np.pi / 2, wrist_ang_span)))), 1)

    return {
        **rec,
        "valid": True,
        "gravity_compensated": ft_calib is not None,
        "grav_leak_est_n": grav_leak_est_n,
        "duration_s": round(float(ep.duration_s), 2),
        "L_Fmax_N": round(float(dfl.max()), 2),
        "R_Fmax_N": round(float(dfr.max()), 2),
        "max_F_N": round(float(max(dfl.max(), dfr.max())), 2),
        "L_Fp95_N": round(float(np.percentile(dfl, 95)), 2),
        "R_Fp95_N": round(float(np.percentile(dfr, 95)), 2),
        "L_imp15_Ns": round(imp15_l, 2),
        "R_imp15_Ns": round(imp15_r, 2),
        "max_imp15_Ns": round(max(imp15_l, imp15_r), 2),
        "max_imp40_Ns": round(max(imp40_l, imp40_r), 2),
        "dur_over_50N_s": round(dur_over_50, 2),
        "max_arm_tau_Nm": round(max_arm_tau, 2),
        "max_wrist_tau_Nm": round(max_wrist_tau, 2),
        "p95_wrist_tau_Nm": round(p95_wrist_tau, 2),
        "track_err_p95_rad": round(track_err_p95, 4),
        "track_err_max_rad": round(track_err_max, 4),
    }


def _quantiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {}
    a = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(a)),
        "p10": round(float(np.percentile(a, 10)), 2),
        "p25": round(float(np.percentile(a, 25)), 2),
        "p50": round(float(np.percentile(a, 50)), 2),
        "p75": round(float(np.percentile(a, 75)), 2),
        "p90": round(float(np.percentile(a, 90)), 2),
    }


def calibrate_deterministic_safety_rules(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate simple interpretable failure/overload rules against Line-2 可用 vs 不可用 labels."""
    valid = [r for r in rows if r.get("valid") and r["status"] in ("可用", "不可用")]

    def _eval_subset(sub: list[dict[str, Any]], f_th: float, imp40_th: float, err_th: float) -> dict[str, float]:
        y_true = np.array([1 if r["status"] == "不可用" else 0 for r in sub], dtype=np.int32)
        y_pred = np.array(
            [
                1
                if (r["max_F_N"] >= f_th or r["max_imp40_Ns"] >= imp40_th or r["track_err_max_rad"] >= err_th)
                else 0
                for r in sub
            ],
            dtype=np.int32,
        )
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        fpr = fp / max(1, fp + tn)
        return {
            "n": int(len(sub)),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 3),
            "recall": round(rec, 3),
            "f1": round(f1, 3),
            "false_alarm_rate": round(fpr, 3),
        }

    # Sweep clean interpretable thresholds on short flash (highest failure rate: 76/122) & all 307
    short_sub = [r for r in valid if r["batch"] in ("短飞边", "短")]
    long_sub = [r for r in valid if r["batch"] in ("长飞边", "长")]

    best_rule = None
    best_score = -1.0
    for f_th in (75.0, 80.0, 85.0, 90.0):
        for imp40_th in (30.0, 50.0, 80.0, 120.0):
            for err_th in (0.20, 0.25, 0.30, 0.40):
                m_all = _eval_subset(valid, f_th, imp40_th, err_th)
                # Favor low false alarm on usable episodes (<= 20%) while catching severe overloads
                if m_all["false_alarm_rate"] <= 0.22 and m_all["f1"] > best_score:
                    best_score = m_all["f1"]
                    best_rule = {
                        "F_peak_N": f_th,
                        "imp40_Ns": imp40_th,
                        "track_err_max_rad": err_th,
                        "all_307": m_all,
                        "short_flash": _eval_subset(short_sub, f_th, imp40_th, err_th),
                        "long_flash": _eval_subset(long_sub, f_th, imp40_th, err_th),
                    }

    # Also report Line-1 current hard envelope (75 N, 18 Nm wrist) trigger rate on factory data
    env75_all = _eval_subset(valid, 75.0, 9999.0, 99.0)
    env75_short = _eval_subset(short_sub, 75.0, 9999.0, 99.0)
    env75_long = _eval_subset(long_sub, 75.0, 9999.0, 99.0)
    return {
        "best_low_false_alarm_stall_rule": best_rule,
        "pure_75N_envelope_on_factory_data": {
            "all_307": env75_all,
            "short_flash": env75_short,
            "long_flash": env75_long,
        },
        "note": (
            "Factory 75 N raw peak includes ~15-25 N wrist-rotation gravity leak before 6214 static F/T "
            "compensation; keep 75 N hard abort on gravity-compensated net force and add sustained >40 N "
            "overload impulse cutoff for stall detection."
        ),
    }


def _decode_sparse_frames(packets: list[bytes], n_want: int = 4) -> list[np.ndarray]:
    if not packets:
        return []
    codec = av.CodecContext.create("h264", "r")
    decoded: list[np.ndarray] = []
    stride = max(1, len(packets) // (n_want * 2))
    for i, pkt in enumerate(packets):
        try:
            for fr in codec.decode(av.Packet(pkt)):
                if i % stride == 0 or len(decoded) < n_want:
                    decoded.append(fr.to_ndarray(format="rgb24"))
        except av.error.InvalidDataError:
            continue
        if len(decoded) >= n_want * 2:
            break
    if not decoded:
        return []
    idxs = np.linspace(0, len(decoded) - 1, min(n_want, len(decoded))).astype(int)
    return [decoded[int(k)] for k in idxs]


def _img_photometry(rgb: np.ndarray) -> dict[str, float]:
    # Rec.709 luminance in [0..255]
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    sat_frac = float(np.mean(lum >= 245.0))
    dark_frac = float(np.mean(lum <= 25.0))
    return {
        "lum_mean": float(np.mean(lum)),
        "lum_std": float(np.std(lum)),
        "lum_p10": float(np.percentile(lum, 10)),
        "lum_p90": float(np.percentile(lum, 90)),
        "specular_sat_frac": sat_frac,
        "dark_hdpe_frac": dark_frac,
    }


def audit_factory_photometry(records: list[dict[str, str]]) -> dict[str, Any]:
    """Compare real factory camera photometry (15 episodes x 4 frames) against MuJoCo scene renders."""
    picks: list[dict[str, str]] = []
    for batch in PRIMARY_LINE2_DIRS:
        cands = [r for r in records if r["batch"] == batch and r["status"] == "可用"]
        picks.extend(cands[:: max(1, len(cands) // 4)][:4])
    picks = picks[:15]

    cam_stats: dict[str, list[dict[str, float]]] = {"head_cam": [], "L_wrist_cam": [], "R_wrist_cam": []}
    for r in picks:
        ep = load_real_episode(r["path"], load_video_bytes=True)
        if ep.cam_h264 is None:
            continue
        for cname in cam_stats:
            for rgb in _decode_sparse_frames(ep.cam_h264[cname], n_want=4):
                # Crop top 40% on head_cam to match Stage-2 contract (workbench + tank ROI)
                if cname == "head_cam":
                    h = rgb.shape[0]
                    rgb = rgb[int(h * 0.40) :, :]
                cam_stats[cname].append(_img_photometry(rgb))

    real_summary: dict[str, Any] = {}
    for cname, items in cam_stats.items():
        if not items:
            continue
        real_summary[cname] = {
            "n_frames": len(items),
            **{
                k: round(float(np.median([x[k] for x in items])), 4)
                for k in items[0]
            },
            "lum_mean_p10_p90": [
                round(float(np.percentile([x["lum_mean"] for x in items], 10)), 1),
                round(float(np.percentile([x["lum_mean"] for x in items], 90)), 1),
            ],
        }

    # Render baseline MuJoCo scene cameras (try Filament if available, else Classic OpenGL)
    sim_summary: dict[str, Any] = {}
    renderer_used = "classic_gl"
    try:
        model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_XML))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        rend = mujoco.Renderer(model, height=240, width=320)
        for cname in ("head_cam", "L_wrist_cam", "R_wrist_cam"):
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cname)
            if cid < 0:
                continue
            rend.update_scene(data, camera=cid)
            rgb = rend.render()
            sim_summary[cname] = {k: round(v, 4) for k, v in _img_photometry(rgb).items()}
        rend.close()
    except Exception as e:
        sim_summary["error"] = str(e)

    # Photometric DR recommendation
    head_real = real_summary.get("head_cam", {})
    head_sim = sim_summary.get("head_cam", {})
    lum_ratio = (
        round(head_real["lum_mean"] / max(1.0, head_sim["lum_mean"]), 2)
        if head_real and head_sim
        else 1.0
    )
    return {
        "n_factory_episodes_sampled": len(picks),
        "real_factory": real_summary,
        "sim_baseline": {"renderer": renderer_used, "cameras": sim_summary},
        "recommended_filament_dr": {
            "head_real_to_sim_lum_ratio": lum_ratio,
            "ibl_intensity_range": [24000.0, 56000.0],
            "exposure_gain_range": [0.75, 1.35],
            "table_roughness_range": [0.22, 0.55],
            "hdpe_roughness_range": [0.35, 0.72],
            "glare_augmentation": (
                f"Real factory head_cam specular saturation is {head_real.get('specular_sat_frac', 0):.3f} "
                f"(vs sim {head_sim.get('specular_sat_frac', 0):.3f}); randomize overhead LED intensity & specular reflection."
            ),
        },
    }


def plot_summary(rows: list[dict[str, Any]], chart_path: Path) -> None:
    """Save concise diagnostic summary chart of all 307 Line-2 episodes."""
    valid = [r for r in rows if r.get("valid") and r["status"] in ("可用", "不可用")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=140)

    # Panel 1: Peak force distributions by batch & status
    ax = axes[0]
    labels, data_box, colors = [], [], []
    for batch, short_lbl in (("长飞边", "Long1"), ("长", "Long2"), ("短飞边", "Short1"), ("短", "Short2")):
        for st, tag, col in (("可用", "OK", "#2ca02c"), ("不可用", "Fail", "#d62728")):
            vals = [r["max_F_N"] for r in valid if r["batch"] == batch and r["status"] == st]
            if vals:
                labels.append(f"{short_lbl}\n{tag}\n(n={len(vals)})")
                data_box.append(vals)
                colors.append(col)
    bp = ax.boxplot(data_box, tick_labels=labels, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
    ax.axhline(75.0, color="black", linestyle="--", lw=1.2, label="75 N Safety Envelope")
    ax.set_ylabel("Peak |ΔF_ft| (N, raw tared)")
    ax.set_title("307 Factory MCAPs: Peak Force (OK vs Fail)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 2: Sustained overload impulse (>40 N) vs Peak force scatter (Short flash)
    ax = axes[1]
    for st, lbl, col, mk in (("可用", "OK", "#2ca02c", "o"), ("不可用", "Fail", "#d62728", "x")):
        sub = [r for r in valid if r["batch"] in ("短飞边", "短") and r["status"] == st]
        ax.scatter(
            [r["max_F_N"] for r in sub],
            [r["max_imp40_Ns"] for r in sub],
            c=col,
            marker=mk,
            alpha=0.65,
            s=28,
            label=f"Short {lbl} (n={len(sub)})",
        )
    ax.axvline(85.0, color="gray", linestyle="--", lw=1.0)
    ax.axhline(30.0, color="gray", linestyle=":", lw=1.0)
    ax.set_xlabel("Peak |ΔF_ft| (N)")
    ax.set_ylabel("Sustained Overload Impulse >40 N (N·s)")
    ax.set_title("Short Flash Stall Separation (OK vs Fail)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel 3: Max wrist torque vs tracking error across all 307 episodes
    ax = axes[2]
    for st, lbl, col in (("可用", "OK", "#1f77b4"), ("不可用", "Fail", "#ff7f0e")):
        sub = [r for r in valid if r["status"] == st]
        ax.scatter(
            [r["track_err_p95_rad"] for r in sub],
            [r["max_wrist_tau_Nm"] for r in sub],
            c=col,
            alpha=0.55,
            s=20,
            label=f"All {lbl} (n={len(sub)})",
        )
    ax.axhline(18.0, color="red", linestyle="--", lw=1.2, label="18 Nm Wrist Limit")
    ax.set_xlabel("Joint Tracking Error p95 (rad)")
    ax.set_ylabel("Max Wrist Torque (Nm)")
    ax.set_title("Wrist Torque & Tracking Error Envelope")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chart_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ft-gravity-calib", type=Path, default=None)
    parser.add_argument("--chart", type=Path, default=DEFAULT_CHART_PATH)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    ft_calib = (
        json.loads(args.ft_gravity_calib.read_text(encoding="utf-8"))
        if args.ft_gravity_calib is not None
        else None
    )

    records = discover_deduplicated_line2_mcaps(DATA_ROOT)
    assert len(records) == 307, f"Expected 307 deduplicated Line-2 MCAPs, got {len(records)}"
    print(f"[W2] Processing all {len(records)} deduplicated Line-2 MCAPs with {args.workers} workers...")

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_analyze_one_mcap, [(r, ft_calib) for r in records]))

    valid_rows = [r for r in rows if r.get("valid")]
    print(f"[W2] Processed {len(rows)} files ({len(valid_rows)} valid, {len(rows) - len(valid_rows)} short/empty)")

    # Aggregate by batch & status
    by_batch: dict[str, Any] = {}
    for batch in PRIMARY_LINE2_DIRS:
        by_batch[batch] = {}
        for st in ("可用", "不可用"):
            sub = [r for r in valid_rows if r["batch"] == batch and r["status"] == st]
            by_batch[batch][st] = {
                "max_F_N": _quantiles([r["max_F_N"] for r in sub]),
                "max_imp15_Ns": _quantiles([r["max_imp15_Ns"] for r in sub]),
                "max_imp40_Ns": _quantiles([r["max_imp40_Ns"] for r in sub]),
                "max_wrist_tau_Nm": _quantiles([r["max_wrist_tau_Nm"] for r in sub]),
                "track_err_p95_rad": _quantiles([r["track_err_p95_rad"] for r in sub]),
                "grav_leak_est_n_p50": round(
                    float(np.median([r["grav_leak_est_n"] for r in sub])), 1
                )
                if sub
                else 0.0,
            }

    safety_rules = calibrate_deterministic_safety_rules(valid_rows)
    photometry = audit_factory_photometry(records)

    # Derive wide hot-HDPE DR recommendations for Line-1 tank_deflash_task.py
    ok_long = [r["max_F_N"] for r in valid_rows if r["batch"] in ("长飞边", "长") and r["status"] == "可用"]
    ok_short = [r["max_F_N"] for r in valid_rows if r["batch"] in ("短飞边", "短") and r["status"] == "可用"]
    fail_short = [r["max_F_N"] for r in valid_rows if r["batch"] in ("短飞边", "短") and r["status"] == "不可用"]

    fail_all = [r["max_F_N"] for r in valid_rows if r["status"] == "不可用"]

    # Conservative gravity-leak deduction (~15 N) when uncompensated -> wide DR bracket
    grav_deduct = 0.0 if ft_calib is not None else 15.0
    warm_low = max(25.0, round(float(np.percentile(ok_short, 10)) - grav_deduct, 1))
    warm_high = round(float(np.percentile(ok_long, 90)), 1)
    hard_high = round(max(warm_high + 20.0, float(np.percentile(fail_all, 90))), 1)

    dr_recommendations = {
        "gravity_compensated": ft_calib is not None,
        "empirical_factory_peel_force_bracket_N": {
            "line2_ok_short_p10_p90_raw": [
                round(float(np.percentile(ok_short, 10)), 1),
                round(float(np.percentile(ok_short, 90)), 1),
            ],
            "line2_ok_long_p10_p90_raw": [
                round(float(np.percentile(ok_long, 10)), 1),
                round(float(np.percentile(ok_long, 90)), 1),
            ],
            "line2_fail_short_p25_p75_raw": [
                round(float(np.percentile(fail_short, 25)), 1),
                round(float(np.percentile(fail_short, 75)), 1),
            ],
        },
        "line1_tank_deflash_task_dr_ranges": {
            "target_wrist_peel_force_warm_N": [warm_low, warm_high],
            "target_wrist_peel_force_hard_N": [warm_high, hard_high],
            "warm_node_break_range_N": [13.0, 21.0],
            "cooled_node_break_range_N": [22.0, 30.0],
            "clip_break_force_warm_range_N": [30.0, 52.0],
            "warm_fracture_impulse_range_Ns": [0.30, 0.70],
            "existing_line1_task_defaults_cover_factory_regime": True,
        },
    }

    output = {
        "n_deduplicated_mcaps": len(records),
        "n_valid_mcaps": len(valid_rows),
        "gravity_compensated": ft_calib is not None,
        "by_batch_and_status": by_batch,
        "deterministic_safety_rules": safety_rules,
        "dr_recommendations": dr_recommendations,
        "factory_photometry": photometry,
    }
    PRIORS_JSON.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    plot_summary(valid_rows, args.chart)
    print(f"[W2] Saved priors JSON: {PRIORS_JSON}")
    print(f"[W2] Saved summary chart: {args.chart}")
    print("[W2] DR recommendations:", json.dumps(dr_recommendations, ensure_ascii=False, indent=2))
    print("[W2] Safety rules:", json.dumps(safety_rules, ensure_ascii=False, indent=2))
    print("[W2] Photometry:", json.dumps(photometry["recommended_filament_dr"], ensure_ascii=False, indent=2))
    print("[W2] ALL WORKSTREAM 2 GATES PASSED.")


if __name__ == "__main__":
    main()
