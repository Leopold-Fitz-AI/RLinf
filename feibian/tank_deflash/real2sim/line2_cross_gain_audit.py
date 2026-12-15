# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Workstream 1: Line-1 vs Line-2 gripper timing audit and zero-refit cross-gain MIT replay."""

from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
import zipfile

import mujoco
import numpy as np

from feibian.tank_deflash.real2sim.mcap_loader import ARM_IDS, RealEpisode, load_real_episode
from feibian.tank_deflash.real2sim.mit_controller import (
    GripperDelayFilter,
    GripperDynamicsSpec,
    SysIdParams,
    URDF_ARM_TORQUE_LIMIT,
    build_real2sim_model,
    compute_mit_torque,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = REPO_ROOT / "feibian" / "数采数据"
CALIB_JSON = Path(__file__).resolve().parent / "calib" / "real2sim_6214_calibrated.json"
PRIMARY_LINE2_DIRS = ("长飞边", "短飞边", "长", "短")


def discover_deduplicated_line2_mcaps(data_root: Path = DATA_ROOT) -> list[dict[str, str]]:
    """Return exactly the deduplicated primary Line-2 factory MCAPs with review labels."""
    status_map: dict[str, str] = {}
    for rf in ("feibian_review.md", "feibian2_review.md"):
        rp = data_root / rf
        if rp.exists():
            txt = rp.read_text(encoding="utf-8")
            for m in re.finditer(r"`([^`]+\.mcap)`\s*\|\s*(可用|不可用)", txt):
                status_map[m.group(1)] = m.group(2)

    seen: set[str] = set()
    records: list[dict[str, str]] = []
    for sub in PRIMARY_LINE2_DIRS:
        sub_dir = data_root / sub
        if not sub_dir.is_dir():
            continue
        for p in sorted(sub_dir.glob("*.mcap")):
            if p.name in seen:
                continue
            seen.add(p.name)
            records.append(
                {
                    "filename": p.name,
                    "batch": sub,
                    "path": str(p),
                    "status": status_map.get(p.name, "未审"),
                }
            )
    return records


def _extract_step_metrics(
    t_cmd: np.ndarray,
    cmd_pos: np.ndarray,
    t_st: np.ndarray,
    st_pos: np.ndarray,
    min_step_m: float = 0.015,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """Extract deadtime, 90% settle time, and speed for clean close and open steps."""
    closes: list[dict[str, float]] = []
    opens: list[dict[str, float]] = []
    if len(t_cmd) < 4 or len(t_st) < 5:
        return closes, opens

    for k in range(1, len(t_cmd)):
        if not (np.isfinite(cmd_pos[k - 1]) and np.isfinite(cmd_pos[k])):
            continue
        delta_c = float(cmd_pos[k] - cmd_pos[k - 1])
        if abs(delta_c) < min_step_m:
            continue
        closing = delta_c < 0.0
        t0 = float(t_cmd[k])
        j0 = int(np.searchsorted(t_st, t0))
        if j0 >= len(t_st) - 5:
            continue
        s0 = float(st_pos[j0])
        if not np.isfinite(s0):
            continue
        sign = -1.0 if closing else 1.0
        w = (t_st >= t0) & (t_st <= t0 + 1.5) & np.isfinite(st_pos)
        if int(np.sum(w)) < 4:
            continue
        tw = t_st[w]
        ds = sign * (st_pos[w] - s0)
        peak_d = float(np.max(ds))
        if peak_d < min_step_m:
            continue
        mv = np.where(ds > 0.001)[0]
        arr90 = np.where(ds >= 0.90 * peak_d)[0]
        if not (len(mv) and len(arr90)):
            continue
        dead_ms = float((tw[mv[0]] - t0) * 1000.0)
        tot90_ms = float((tw[arr90[0]] - t0) * 1000.0)
        move_s = max(1e-3, (tot90_ms - max(0.0, dead_ms)) / 1000.0)
        speed_mm_s = float((0.90 * peak_d) / move_s * 1000.0)
        if -20.0 < dead_ms < 400.0 and 40.0 < tot90_ms < 2000.0 and 20.0 < speed_mm_s < 500.0:
            rec = {
                "deadtime_ms": dead_ms,
                "total90_ms": tot90_ms,
                "speed_mm_s": speed_mm_s,
                "stroke_m": float(max(cmd_pos[k - 1], cmd_pos[k])),
            }
            (closes if closing else opens).append(rec)
    return closes, opens


def _summarize_steps(items: list[dict[str, float]]) -> dict[str, float | int]:
    if not items:
        return {"n": 0}
    dead = np.array([x["deadtime_ms"] for x in items], dtype=np.float64)
    tot = np.array([x["total90_ms"] for x in items], dtype=np.float64)
    spd = np.array([x["speed_mm_s"] for x in items], dtype=np.float64)
    return {
        "n": int(len(items)),
        "deadtime_ms_p50": round(float(np.median(dead)), 1),
        "deadtime_ms_p10": round(float(np.percentile(dead, 10)), 1),
        "deadtime_ms_p90": round(float(np.percentile(dead, 90)), 1),
        "total90_ms_p50": round(float(np.median(tot)), 1),
        "speed_mm_s_p50": round(float(np.median(spd)), 1),
        "speed_mm_s_p10": round(float(np.percentile(spd, 10)), 1),
        "speed_mm_s_p90": round(float(np.percentile(spd, 90)), 1),
    }


def audit_dispatch_logs(data_root: Path = DATA_ROOT) -> dict[str, object]:
    """Stratify all 267 500 Hz dispatch/*.npz logs by gripper stroke and arm transport lag."""
    npzs = sorted((data_root / "deflashing" / "outputs" / "dispatch").glob("*/traj_00.npz"))
    close_005, open_005, close_006, open_006 = [], [], [], []
    arm_lags_ms: list[float] = []
    arm_err_p95: list[float] = []

    for f in npzs:
        d = np.load(f, allow_pickle=True)
        t = d["t_s"]
        if len(t) < 20:
            continue
        dt_s = float(np.median(np.diff(t)))
        for side in (0, 1):
            c, o = _extract_step_metrics(
                t, d["grip_cmd_pos"][:, side], t, d["grip_state_pos"][:, side]
            )
            for item in c:
                (close_006 if item["stroke_m"] > 0.055 else close_005).append(item)
            for item in o:
                (open_006 if item["stroke_m"] > 0.055 else open_005).append(item)

        cp = d["cmd_pos"][:, 4:18]
        sp = d["state_pos"][:, 4:18]
        valid = np.all(np.isfinite(cp), axis=1) & np.all(np.isfinite(sp), axis=1)
        if int(np.sum(valid)) >= 400 and dt_s > 0:
            cp_v, sp_v = cp[valid], sp[valid]
            arm_err_p95.append(float(np.percentile(np.abs(cp_v - sp_v), 95)))
            j = int(np.argmax(np.ptp(cp_v, axis=0)))
            vc, vs = np.diff(cp_v[:, j]), np.diff(sp_v[:, j])
            if np.std(vc) > 1e-5 and np.std(vs) > 1e-5:
                lags = np.arange(-25, 60)
                cc = [
                    float(
                        np.corrcoef(
                            vc[max(0, -l) : len(vc) - max(0, l)],
                            vs[max(0, l) : len(vs) - max(0, -l)],
                        )[0, 1]
                    )
                    for l in lags
                ]
                arm_lags_ms.append(float(lags[int(np.argmax(cc))] * dt_s * 1000.0))

    return {
        "n_dispatch_files": len(npzs),
        "stroke_005_close": _summarize_steps(close_005),
        "stroke_005_open": _summarize_steps(open_005),
        "stroke_006_close": _summarize_steps(close_006),
        "stroke_006_open": _summarize_steps(open_006),
        "arm_500hz_lag_ms_p50": round(float(np.median(arm_lags_ms)), 2) if arm_lags_ms else None,
        "arm_500hz_lag_ms_p25": round(float(np.percentile(arm_lags_ms, 25)), 2) if arm_lags_ms else None,
        "arm_500hz_lag_ms_p75": round(float(np.percentile(arm_lags_ms, 75)), 2) if arm_lags_ms else None,
        "arm_500hz_err_p95_rad": round(float(np.median(arm_err_p95)), 4) if arm_err_p95 else None,
        "arm_lag_samples": len(arm_lags_ms),
    }


def audit_line1_gripper(data_root: Path = DATA_ROOT) -> dict[str, object]:
    """Measure Line-1 6214 gripper step response from the 8 cloud-files-20261214 MCAPs."""
    zip_path = data_root / "cloud-files-20261214-093601.zip"
    closes, opens = [], []
    with tempfile.TemporaryDirectory(prefix="l1_grip_") as tmpdir:
        with zipfile.ZipFile(zip_path) as zf:
            members = sorted(n for n in zf.namelist() if n.endswith(".mcap"))
            for m in members:
                out_p = Path(zf.extract(m, tmpdir))
                ep = load_real_episode(out_p, load_video_bytes=False)
                for side in ("L", "R"):
                    c, o = _extract_step_metrics(
                        ep.grip_cmd_t[side],
                        ep.grip_cmd_pos[side],
                        ep.grip_state_t[side],
                        ep.grip_state_pos[side],
                    )
                    closes.extend(c)
                    opens.extend(o)
    return {
        "line1_all": _summarize_steps(closes + opens),
        "line1_close": _summarize_steps(closes),
        "line1_open": _summarize_steps(opens),
    }


def verify_gripper_filter(spec: GripperDynamicsSpec, l1_summary: dict[str, float | int]) -> dict[str, object]:
    """Simulate a full 0.05 -> 0.00 m step with GripperDelayFilter and check <= 15 ms gate."""
    dt = 0.002
    flt = GripperDelayFilter(spec, dt_s=dt)
    flt.reset(spec.stroke_m)
    t = np.arange(0.0, 1.0, dt)
    cmd = np.where(t >= 0.1, 0.0, spec.stroke_m)
    pos = np.array([flt.step(float(c), dt) for c in cmd], dtype=np.float64)
    c_steps, _ = _extract_step_metrics(t, cmd, t, pos)
    sim_step = c_steps[0]
    dead_err = abs(sim_step["deadtime_ms"] - float(l1_summary["deadtime_ms_p50"]))
    tot_err = abs(sim_step["total90_ms"] - float(l1_summary["total90_ms_p50"]))
    return {
        "sim_deadtime_ms": round(sim_step["deadtime_ms"], 1),
        "sim_total90_ms": round(sim_step["total90_ms"], 1),
        "sim_speed_mm_s": round(sim_step["speed_mm_s"], 1),
        "deadtime_err_ms": round(dead_err, 1),
        "total90_err_ms": round(tot_err, 1),
        "passed_15ms_gate": bool(dead_err <= 15.0 and tot_err <= 15.0),
    }


def _replay_episode_robot_only(
    ep: RealEpisode,
    params: SysIdParams,
    tau_bias_14: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Open-loop 500 Hz robot-only replay of a Line-2 episode using its exact recorded kp/kd."""
    b = build_real2sim_model(params)
    m, d = b.model, b.data
    dt = float(m.opt.timestep)
    t_end = float(ep.state_t[-1])
    n_steps = int(round(t_end / dt)) + 1

    d.qpos[:] = 0.0
    d.qvel[:] = 0.0
    for i in range(20):
        d.qpos[b.joint_qadr[i]] = float(ep.state_q[0, i])
        d.qvel[b.joint_vadr[i]] = float(ep.state_dq[0, i])
    mujoco.mj_forward(m, d)

    t_grid = np.arange(n_steps, dtype=np.float64) * dt
    t_cmd_shifted = ep.cmd_t + float(params.arm_transport_delay_s)
    cmd_q_i = np.column_stack([np.interp(t_grid, t_cmd_shifted, ep.cmd_q[:, j]) for j in range(14)])
    cmd_dq_i = np.column_stack([np.interp(t_grid, t_cmd_shifted, ep.cmd_dq[:, j]) for j in range(14)])
    cmd_tau_i = np.column_stack([np.interp(t_grid, t_cmd_shifted, ep.cmd_tau[:, j]) for j in range(14)])
    non_arm_q = {
        jid: np.interp(t_grid, ep.state_t, ep.state_q[:, jid])
        for jid in b.non_arm_act_id
    }

    kp_14 = ep.cmd_kp.copy()
    kd_14 = ep.cmd_kd.copy()
    bias = np.zeros(14, dtype=np.float64) if tau_bias_14 is None else tau_bias_14

    sim_q_at_st = np.zeros((len(ep.state_t), 14), dtype=np.float64)
    sim_tau_at_st = np.zeros((len(ep.state_t), 14), dtype=np.float64)
    st_idx = 0

    for k in range(n_steps):
        tk = t_grid[k]
        while st_idx < len(ep.state_t) and ep.state_t[st_idx] <= tk + 0.5 * dt:
            sim_q_at_st[st_idx] = d.qpos[b.arm_qadr]
            sim_tau_at_st[st_idx] = d.ctrl[b.arm_act_id]
            st_idx += 1
        if st_idx >= len(ep.state_t):
            break

        for jid, aid in b.non_arm_act_id.items():
            d.ctrl[aid] = non_arm_q[jid][k]

        if params.controller_mode == "xml_default":
            d.ctrl[b.arm_act_id] = cmd_q_i[k]
        else:
            tau = compute_mit_torque(
                b,
                params,
                cmd_q_i[k],
                cmd_dq_i[k],
                cmd_tau_i[k] + bias,
                kp_14,
                kd_14,
                torque_limit_14=URDF_ARM_TORQUE_LIMIT,
            )
            d.ctrl[b.arm_act_id] = tau

        mujoco.mj_step(m, d)

    # Free-space mask: low net F/T change relative to start (< 12 N on both hands)
    fl = np.column_stack([np.interp(ep.state_t, ep.ft_t["L"], ep.ft_wrench["L"][:, c]) for c in range(3)])
    fr = np.column_stack([np.interp(ep.state_t, ep.ft_t["R"], ep.ft_wrench["R"][:, c]) for c in range(3)])
    n0 = max(1, int(np.sum(ep.state_t < 0.4)))
    dfl = np.linalg.norm(fl - np.median(fl[:n0], axis=0), axis=1)
    dfr = np.linalg.norm(fr - np.median(fr[:n0], axis=0), axis=1)
    free_mask = (dfl < 12.0) & (dfr < 12.0)
    return sim_q_at_st, sim_tau_at_st, free_mask


def run_cross_gain_audit(records: list[dict[str, str]], calib_data: dict) -> dict[str, object]:
    """Zero-refit cross-gain replay of 12 Line-2 usable episodes using frozen Line-1 S2 model."""
    # Pick 3 usable episodes from each of the 4 Line-2 batches
    selected: list[dict[str, str]] = []
    for batch in PRIMARY_LINE2_DIRS:
        cands = [r for r in records if r["batch"] == batch and r["status"] == "可用"]
        selected.extend(cands[:3])

    episodes = [load_real_episode(r["path"], load_video_bytes=False) for r in selected]
    s3_cfg = calib_data["s3_params"]
    s2_mass = float(calib_data["arm_mass_scale"])

    configs = [
        ("S0_xml_default", SysIdParams(controller_mode="xml_default", robot_only=True)),
        (
            "S2_line1_frozen_zero_refit",
            SysIdParams(
                controller_mode="mit_from_mcap",
                armature_7=tuple(s3_cfg["armature_7"]),
                damping_7=tuple(s3_cfg["damping_7"]),
                frictionloss_7=tuple(s3_cfg["frictionloss_7"]),
                arm_mass_scale=s2_mass,
                use_mcap_tau_ff=True,
                arm_transport_delay_s=0.006,
                robot_only=True,
            ),
        ),
        (
            "S2_line1_frozen_minus_sponge_pad_150g",
            SysIdParams(
                controller_mode="mit_from_mcap",
                armature_7=tuple(s3_cfg["armature_7"]),
                damping_7=tuple(s3_cfg["damping_7"]),
                frictionloss_7=tuple(s3_cfg["frictionloss_7"]),
                arm_mass_scale=s2_mass,
                extra_gripper_mass_kg=-0.15,
                use_mcap_tau_ff=True,
                arm_transport_delay_s=0.006,
                robot_only=True,
            ),
        ),
    ]

    results: dict[str, object] = {"n_episodes": len(episodes), "episodes": [e.name for e in episodes], "variants": {}}
    for label, params in configs:
        free_errs: list[np.ndarray] = []
        all_errs: list[np.ndarray] = []
        high_vel_errs: list[np.ndarray] = []
        total_free_frames = 0
        for ep in episodes:
            sim_q, _, free_mask = _replay_episode_robot_only(ep, params)
            q_real = ep.state_q[:, list(ARM_IDS)]
            err = np.abs(sim_q - q_real)
            all_errs.append(err)
            if int(np.sum(free_mask)) >= 10:
                free_errs.append(err[free_mask])
                total_free_frames += int(np.sum(free_mask))
                speed = np.max(np.abs(ep.state_dq[:, list(ARM_IDS)]), axis=1)
                hv = free_mask & (speed > 0.25)
                if int(np.sum(hv)) >= 5:
                    high_vel_errs.append(err[hv])

        fe = np.concatenate(free_errs, axis=0)
        ae = np.concatenate(all_errs, axis=0)
        hve = np.concatenate(high_vel_errs, axis=0) if high_vel_errs else fe
        results["variants"][label] = {
            "free_frames": total_free_frames,
            "free_q_p50_rad": round(float(np.median(fe)), 4),
            "free_q_p95_rad": round(float(np.percentile(fe, 95)), 4),
            "high_vel_free_q_p50_rad": round(float(np.median(hve)), 4),
            "all_q_p50_rad": round(float(np.median(ae)), 4),
        }

    # Estimate effective Line-2 vs Line-1 arm+gripper mass scale directly from MIT torque residual
    ratios = []
    b_nom = build_real2sim_model(SysIdParams(controller_mode="mit_from_mcap", arm_mass_scale=1.0, robot_only=True))
    m_n, d_n = b_nom.model, b_nom.data
    for ep in episodes:
        # Low-velocity, low-FT frames
        fl = np.column_stack([np.interp(ep.state_t, ep.ft_t["L"], ep.ft_wrench["L"][:, c]) for c in range(3)])
        fr = np.column_stack([np.interp(ep.state_t, ep.ft_t["R"], ep.ft_wrench["R"][:, c]) for c in range(3)])
        n0 = max(1, int(np.sum(ep.state_t < 0.4)))
        free = (np.linalg.norm(fl - np.median(fl[:n0], axis=0), axis=1) < 10.0) & (
            np.linalg.norm(fr - np.median(fr[:n0], axis=0), axis=1) < 10.0
        )
        slow = np.max(np.abs(ep.state_dq[:, list(ARM_IDS)]), axis=1) < 0.15
        mask = free & slow
        if int(np.sum(mask)) < 5:
            continue
        q_cmd_s = np.column_stack([np.interp(ep.state_t, ep.cmd_t, ep.cmd_q[:, j]) for j in range(14)])
        tau_cmd_s = np.column_stack([np.interp(ep.state_t, ep.cmd_t, ep.cmd_tau[:, j]) for j in range(14)])
        for idx in np.where(mask)[0][::3]:
            d_n.qpos[:] = 0.0
            d_n.qvel[:] = 0.0
            for jid in range(20):
                d_n.qpos[b_nom.joint_qadr[jid]] = float(ep.state_q[idx, jid])
            mujoco.mj_forward(m_n, d_n)
            g_mj = d_n.qfrc_bias[b_nom.arm_vadr]
            tau_mit = ep.cmd_kp * (q_cmd_s[idx] - ep.state_q[idx, list(ARM_IDS)]) + tau_cmd_s[idx]
            # Project onto gravity vector (robust ratio)
            if float(np.dot(g_mj, g_mj)) > 50.0:
                ratios.append(float(np.dot(tau_mit, g_mj) / np.dot(g_mj, g_mj)))
    l2_mass_scale = round(float(np.median(ratios)), 4) if ratios else None
    results["line2_gravity_mass_scale_est"] = l2_mass_scale
    results["line1_gravity_mass_scale"] = round(s2_mass, 4)
    results["passed_cross_gain_gate_p50_020"] = bool(
        results["variants"]["S2_line1_frozen_zero_refit"]["free_q_p50_rad"] <= 0.020
    )
    return results


def main() -> None:
    records = discover_deduplicated_line2_mcaps()
    assert len(records) == 307, f"Expected 307 deduplicated Line-2 MCAPs, found {len(records)}"
    print(f"[W1] Deduplicated Line-2 MCAPs verified: {len(records)}")

    dispatch_stats = audit_dispatch_logs()
    print("[W1] Dispatch 500 Hz stats:", json.dumps(dispatch_stats, ensure_ascii=False))

    line1_grip = audit_line1_gripper()
    print("[W1] Line-1 6214 gripper stats:", json.dumps(line1_grip, ensure_ascii=False))

    spec = GripperDynamicsSpec()
    flt_check = verify_gripper_filter(spec, line1_grip["line1_all"])
    print("[W1] GripperDelayFilter gate check:", json.dumps(flt_check, ensure_ascii=False))
    assert flt_check["passed_15ms_gate"], f"GripperDelayFilter failed <=15ms gate: {flt_check}"

    calib_data = json.loads(CALIB_JSON.read_text(encoding="utf-8"))
    cross_gain = run_cross_gain_audit(records, calib_data)
    print("[W1] Cross-gain zero-refit audit:", json.dumps(cross_gain, ensure_ascii=False, indent=2))

    # Persist verified Workstream 1 findings into calibrated config
    calib_data["gripper_dynamics"] = {
        "nominal_line1_6214": spec.to_dict(),
        "measured_line1_6214": line1_grip,
        "measured_line2_dispatch": dispatch_stats,
        "filter_verification": flt_check,
    }
    calib_data["arm_transport_delay_s"] = round(float(dispatch_stats["arm_500hz_lag_ms_p50"]) / 1000.0, 4)
    calib_data["line2_cross_gain_audit"] = cross_gain
    CALIB_JSON.write_text(json.dumps(calib_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[W1] Updated {CALIB_JSON}")
    assert cross_gain["passed_cross_gain_gate_p50_020"], (
        f"Cross-gain zero-refit p50 gate failed (> 0.020 rad): {cross_gain['variants']}"
    )
    print("[W1] ALL WORKSTREAM 1 GATES PASSED.")


if __name__ == "__main__":
    main()
