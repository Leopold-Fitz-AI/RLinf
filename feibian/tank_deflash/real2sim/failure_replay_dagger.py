# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""WP5: Real 6214 failure replay in calibrated MuJoCo twin -> triage & targeted Sim-DAgger recovery seeds."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from feibian.tank_deflash.real2sim.mcap_loader import ARM_IDS, load_real_episode
from feibian.tank_deflash.real2sim.mit_controller import (
    DEFAULT_SCENE_XML,
    PHASE4_ARM_KD,
    PHASE4_ARM_KP,
    GripperDelayFilter,
    GripperDynamicsSpec,
    build_real2sim_model,
    load_calibrated_sysid_params,
    map_real_grip_to_finger_q,
)
from feibian.tank_deflash.real2sim.run_post_calib_verification import (
    CALIB_JSON,
    FT_GRAVITY_JSON,
    build_calibrated_scene_xml,
)


def _replay_mcap_window_in_twin(
    *,
    mcap_path: Path,
    t_fail_s: float,
    window_s: float,
    tank_x: float,
    tank_y: float,
    tank_yaw_deg: float,
    calib_json: Path,
    ft_gravity_json: Path,
) -> dict[str, Any]:
    """Open-loop replay [t_fail - window_s, t_fail] in the calibrated 6214 MuJoCo twin."""
    ep = load_real_episode(mcap_path, load_video_bytes=False)
    t0_abs = float(max(ep.state_t[0], ep.cmd_t[0]))
    t_rel_end = float(min(ep.state_t[-1], ep.cmd_t[-1]) - t0_abs)
    fail_rel = float(np.clip(t_fail_s, 0.5, t_rel_end))
    win_start = float(max(0.0, fail_rel - window_s))

    t_eval = np.arange(
        t0_abs + win_start, t0_abs + fail_rel + 1e-6, 0.02, dtype=np.float64
    )
    n_eval = len(t_eval)
    if n_eval < 5:
        raise ValueError(f"Replay window too short ({n_eval} steps) for {mcap_path}")

    q_real_20 = np.column_stack(
        [np.interp(t_eval, ep.state_t, ep.state_q[:, j]) for j in range(20)]
    )
    dq_real_20 = np.column_stack(
        [np.interp(t_eval, ep.state_t, ep.state_dq[:, j]) for j in range(20)]
    )
    q_cmd_14 = np.column_stack(
        [np.interp(t_eval, ep.cmd_t, ep.cmd_q[:, k]) for k in range(14)]
    )
    dq_cmd_14 = np.column_stack(
        [np.interp(t_eval, ep.cmd_t, ep.cmd_dq[:, k]) for k in range(14)]
    )
    tau_cmd_14 = np.column_stack(
        [np.interp(t_eval, ep.cmd_t, ep.cmd_tau[:, k]) for k in range(14)]
    )
    grip_l_m = np.interp(t_eval, ep.grip_state_t["L"], ep.grip_state_pos["L"])
    grip_r_m = np.interp(t_eval, ep.grip_state_t["R"], ep.grip_state_pos["R"])

    params = load_calibrated_sysid_params(calib_json, controller_mode="mit_phase4")
    ft_cal = (
        json.loads(ft_gravity_json.read_text(encoding="utf-8"))
        if ft_gravity_json.is_file()
        else {}
    )

    with tempfile.TemporaryDirectory(prefix="wp5_replay_") as tmpdir:
        scene_xml = build_calibrated_scene_xml(
            DEFAULT_SCENE_XML,
            Path(tmpdir) / "calibrated_scene.xml",
            tank_x=tank_x,
            tank_y=tank_y,
            tank_yaw_deg=tank_yaw_deg,
            table_z_m=params.table_z_m or 0.6365,
            keep_flexcomp=False,
        )
        bindings = build_real2sim_model(params, scene_xml=scene_xml)
        model = bindings.model
        data = bindings.data

        # Initialize twin to exact real robot state at win_start
        mujoco.mj_resetData(model, data)
        for j in range(20):
            data.qpos[bindings.joint_qadr[j]] = float(q_real_20[0, j])
            data.qvel[bindings.joint_vadr[j]] = float(dq_real_20[0, j])
        f_l0 = map_real_grip_to_finger_q(
            float(grip_l_m[0]), bindings.finger_open, bindings.finger_closed
        )
        f_r0 = map_real_grip_to_finger_q(
            float(grip_r_m[0]), bindings.finger_open, bindings.finger_closed
        )
        for adr in bindings.finger_qadr["L"]:
            data.qpos[adr] = f_l0
        for adr in bindings.finger_qadr["R"]:
            data.qpos[adr] = f_r0
        mujoco.mj_forward(model, data)

        # Compute gravity-free real F/T over the window
        real_ft_norm: dict[str, np.ndarray] = {}
        for side in ("L", "R"):
            ft_raw = np.column_stack(
                [
                    np.interp(t_eval, ep.ft_t[side], ep.ft_wrench[side][:, k])
                    for k in range(3)
                ]
            )
            if side in ft_cal:
                ft_net = np.zeros_like(ft_raw)
                sid = int(bindings.ft_site_id[side])
                m_grav = np.asarray(ft_cal[side]["M_grav_kg"], dtype=np.float64)
                f_bias = np.asarray(ft_cal[side]["f_bias_affine_N"], dtype=np.float64)
                g_w = np.array([0.0, 0.0, -9.80665], dtype=np.float64)
                qpos_save = data.qpos.copy()
                for i in range(n_eval):
                    for j in range(20):
                        data.qpos[bindings.joint_qadr[j]] = float(q_real_20[i, j])
                    mujoco.mj_kinematics(model, data)
                    g_s = data.site_xmat[sid].reshape(3, 3).T @ g_w
                    ft_net[i] = ft_raw[i] - f_bias - (m_grav @ g_s)
                data.qpos[:] = qpos_save
                mujoco.mj_forward(model, data)
                real_ft_norm[side] = np.linalg.norm(ft_net, axis=1)
            else:
                real_ft_norm[side] = np.linalg.norm(ft_raw - ft_raw[0], axis=1)

        # Roll forward twin with Phase-4 MIT torque control
        dt_sim = float(model.opt.timestep)
        substeps = max(1, int(round(0.02 / dt_sim)))
        kp14 = np.asarray(PHASE4_ARM_KP, dtype=np.float64)
        kd14 = np.asarray(PHASE4_ARM_KD, dtype=np.float64)
        gf_l = GripperDelayFilter(GripperDynamicsSpec(), dt_s=0.02)
        gf_r = GripperDelayFilter(GripperDynamicsSpec(), dt_s=0.02)
        gf_l.reset(float(grip_l_m[0]))
        gf_r.reset(float(grip_r_m[0]))

        q_sim_14 = np.zeros((n_eval, 14), dtype=np.float64)
        sim_ft_norm = {
            "L": np.zeros(n_eval, dtype=np.float64),
            "R": np.zeros(n_eval, dtype=np.float64),
        }
        sim_ft0 = {
            side: data.sensordata[
                bindings.ft_force_adr[side] : bindings.ft_force_adr[side] + 3
            ].copy()
            for side in ("L", "R")
        }

        for i in range(n_eval):
            q_sim_14[i] = data.qpos[bindings.arm_qadr]
            for side in ("L", "R"):
                f_cur = data.sensordata[
                    bindings.ft_force_adr[side] : bindings.ft_force_adr[side] + 3
                ]
                sim_ft_norm[side][i] = float(np.linalg.norm(f_cur - sim_ft0[side]))

            if i + 1 >= n_eval:
                break

            # Hold non-arm joints to real trajectory
            for j_idx, aid in bindings.non_arm_act_id.items():
                data.ctrl[aid] = float(q_real_20[i, j_idx])
            fl_cmd = map_real_grip_to_finger_q(
                gf_l.step(float(grip_l_m[i]), 0.02),
                bindings.finger_open,
                bindings.finger_closed,
            )
            fr_cmd = map_real_grip_to_finger_q(
                gf_r.step(float(grip_r_m[i]), 0.02),
                bindings.finger_open,
                bindings.finger_closed,
            )
            for aid in bindings.finger_act["L"]:
                data.ctrl[aid] = fl_cmd
            for aid in bindings.finger_act["R"]:
                data.ctrl[aid] = fr_cmd

            for _ in range(substeps):
                q_now = data.qpos[bindings.arm_qadr]
                dq_now = data.qvel[bindings.arm_vadr]
                tau_ff = (
                    tau_cmd_14[i]
                    if params.use_mcap_tau_ff
                    else data.qfrc_bias[bindings.arm_vadr]
                )
                tau = (
                    kp14 * (q_cmd_14[i] - q_now)
                    + kd14 * (dq_cmd_14[i] - dq_now)
                    + tau_ff
                )
                data.ctrl[bindings.arm_act_id] = np.clip(tau, -50.0, 50.0)
                mujoco.mj_step(model, data)

    q_real_14 = q_real_20[:, list(ARM_IDS)]
    q_err = np.abs(q_sim_14 - q_real_14)
    q_p50 = float(np.percentile(q_err, 50))
    q_p95 = float(np.percentile(q_err, 95))

    ft_metrics: dict[str, Any] = {}
    for side in ("L", "R"):
        r_pk = float(np.max(real_ft_norm[side]))
        s_pk = float(np.max(sim_ft_norm[side]))
        rel_err = abs(s_pk - r_pk) / max(r_pk, 1.0) * 100.0
        corr = (
            float(np.corrcoef(real_ft_norm[side], sim_ft_norm[side])[0, 1])
            if np.std(real_ft_norm[side]) > 0.5 and np.std(sim_ft_norm[side]) > 0.5
            else 1.0
        )
        ft_metrics[side] = {
            "real_peak_n": round(r_pk, 2),
            "sim_peak_n": round(s_pk, 2),
            "peak_rel_err_pct": round(float(rel_err), 1),
            "corr_r": round(float(corr), 3),
        }

    # Extract recovery seed ~1.5 s before failure
    rec_idx = max(0, n_eval - int(round(1.5 / 0.02)) - 1)
    recovery_seed = {
        "source_episode": ep.name,
        "failure_t_s": round(fail_rel, 3),
        "recovery_t_s": round(float(t_eval[rec_idx] - t0_abs), 3),
        "q_arm_14_init": [round(float(x), 5) for x in q_real_14[rec_idx]],
        "q_full_20_init": [round(float(x), 5) for x in q_real_20[rec_idx]],
        "grip_pos_2_init": [
            round(float(np.clip(grip_l_m[rec_idx] / 0.050, 0.0, 1.0)), 4),
            round(float(np.clip(grip_r_m[rec_idx] / 0.050, 0.0, 1.0)), 4),
        ],
        "tank_xy_yaw_deg": [float(tank_x), float(tank_y), float(tank_yaw_deg)],
        "suggested_dr_overrides": {
            "tank_xy_jitter_m": [0.04, 0.04],
            "tank_yaw_jitter_deg": 8.0,
            "rich_dr_ratio": 0.85,
            "n_recovery_trajectories": 20,
        },
    }

    return {
        "episode_name": ep.name,
        "window_s": [round(win_start, 3), round(fail_rel, 3)],
        "q_err_p50_rad": round(q_p50, 4),
        "q_err_p95_rad": round(q_p95, 4),
        "ft_metrics": ft_metrics,
        "recovery_seed": recovery_seed,
    }


def triage_and_generate_dagger_seeds(
    *,
    mcap_path: Path | None,
    deploy_record_path: Path | None,
    out_dir: Path,
    t_fail_s: float = 35.0,
    window_s: float = 3.0,
    tank_x: float = 0.76,
    tank_y: float = -0.02,
    tank_yaw_deg: float = 180.0,
    calib_json: Path = CALIB_JSON,
    ft_gravity_json: Path = FT_GRAVITY_JSON,
) -> dict[str, Any]:
    """Triage a real failure into sim_modeling_gap vs policy_ood_state and emit Sim-DAgger seeds."""
    out_dir.mkdir(parents=True, exist_ok=True)

    if deploy_record_path is not None:
        rec = json.loads(deploy_record_path.read_text(encoding="utf-8"))
        trace = np.load(rec["trace_npz"])
        t_arr = trace["t_s"]
        st = trace["state_56"]
        fail_idx = len(t_arr) - 1
        rec_idx = max(0, fail_idx - 25)
        diagnosis = "policy_ood_state"
        triage_reason = (
            rec["safety_trips"][0]["reason"]
            if rec.get("safety_trips")
            else "deploy_episode_marked_failed"
        )
        failure_record: dict[str, Any] = {
            "input_type": "deploy_record",
            "source_path": str(deploy_record_path),
            "episode_id": rec["episode_id"],
            "weights_sha256": rec.get("weights_sha256"),
            "diagnosis": diagnosis,
            "triage_reason": triage_reason,
            "failure_t_s": round(float(t_arr[fail_idx]), 3) if len(t_arr) else 0.0,
        }
        dagger_seeds = {
            "generated_from": str(deploy_record_path),
            "diagnosis": diagnosis,
            "seeds": [
                {
                    "source_episode": rec["episode_id"],
                    "failure_t_s": failure_record["failure_t_s"],
                    "recovery_t_s": round(float(t_arr[rec_idx]), 3)
                    if len(t_arr)
                    else 0.0,
                    "q_arm_14_init": [round(float(x), 5) for x in st[rec_idx, :14]],
                    "grip_pos_2_init": [round(float(x), 4) for x in st[rec_idx, 42:44]],
                    "tank_xy_yaw_deg": [
                        float(tank_x),
                        float(tank_y),
                        float(tank_yaw_deg),
                    ],
                    "suggested_dr_overrides": {
                        "tank_xy_jitter_m": [0.04, 0.04],
                        "tank_yaw_jitter_deg": 8.0,
                        "rich_dr_ratio": 0.85,
                        "n_recovery_trajectories": 20,
                    },
                }
            ],
        }
    elif mcap_path is not None:
        rep = _replay_mcap_window_in_twin(
            mcap_path=mcap_path,
            t_fail_s=t_fail_s,
            window_s=window_s,
            tank_x=tank_x,
            tank_y=tank_y,
            tank_yaw_deg=tank_yaw_deg,
            calib_json=calib_json,
            ft_gravity_json=ft_gravity_json,
        )
        # Triage rule: large joint divergence OR large contact force mismatch -> sim_modeling_gap
        ft_gap = any(
            m["real_peak_n"] > 15.0
            and m["peak_rel_err_pct"] > 35.0
            and m["corr_r"] < 0.55
            for m in rep["ft_metrics"].values()
        )
        if rep["q_err_p95_rad"] > 0.06 or ft_gap:
            diagnosis = "sim_modeling_gap"
            triage_reason = (
                f"Twin diverged over pre-failure window (q_p95={rep['q_err_p95_rad']} rad, ft={rep['ft_metrics']}); "
                "re-check tank pose / silicone compliance before generating DAgger data."
            )
        else:
            diagnosis = "policy_ood_state"
            triage_reason = (
                f"Twin faithfully reproduced pre-failure window (q_p95={rep['q_err_p95_rad']} rad); "
                "extracting recovery seeds for Pass-1 Sim-DAgger."
            )

        failure_record = {
            "input_type": "real_mcap",
            "source_path": str(mcap_path),
            "episode_name": rep["episode_name"],
            "window_s": rep["window_s"],
            "q_err_p50_rad": rep["q_err_p50_rad"],
            "q_err_p95_rad": rep["q_err_p95_rad"],
            "ft_metrics": rep["ft_metrics"],
            "diagnosis": diagnosis,
            "triage_reason": triage_reason,
            "tank_xy_yaw_deg": [float(tank_x), float(tank_y), float(tank_yaw_deg)],
        }
        dagger_seeds = {
            "generated_from": str(mcap_path),
            "diagnosis": diagnosis,
            "recommended_action": (
                "fix_real2sim_model_first"
                if diagnosis == "sim_modeling_gap"
                else "run_pass1_recovery_dagger"
            ),
            "seeds": [rep["recovery_seed"]],
        }
    else:
        raise ValueError("Provide either --mcap or --deploy-record")

    (out_dir / "failure_record.json").write_text(
        json.dumps(failure_record, indent=2), encoding="utf-8"
    )
    (out_dir / "dagger_recovery_seeds.json").write_text(
        json.dumps(dagger_seeds, indent=2), encoding="utf-8"
    )
    return {
        "failure_record": failure_record,
        "dagger_seeds_path": str(out_dir / "dagger_recovery_seeds.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="WP5: Real failure replay in 6214 twin & Sim-DAgger seed generator."
    )
    parser.add_argument(
        "--mcap", type=Path, default=None, help="Raw 6214 failure MCAP path"
    )
    parser.add_argument(
        "--deploy-record", type=Path, default=None, help="WP3 *_deploy_record.json path"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--t-fail-s",
        type=float,
        default=35.0,
        help="Relative failure timestamp in MCAP (s)",
    )
    parser.add_argument(
        "--window-s", type=float, default=3.0, help="Pre-failure replay window (s)"
    )
    parser.add_argument("--tank-x", type=float, default=0.76)
    parser.add_argument("--tank-y", type=float, default=-0.02)
    parser.add_argument("--tank-yaw-deg", type=float, default=180.0)
    args = parser.parse_args()

    out = triage_and_generate_dagger_seeds(
        mcap_path=args.mcap,
        deploy_record_path=args.deploy_record,
        out_dir=args.out_dir,
        t_fail_s=args.t_fail_s,
        window_s=args.window_s,
        tank_x=args.tank_x,
        tank_y=args.tank_y,
        tank_yaw_deg=args.tank_yaw_deg,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
