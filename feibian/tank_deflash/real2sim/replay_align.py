# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Stage-1 Real2Sim open-loop MCAP-to-MuJoCo replay, SysID calibration, and visual overlay."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from feibian.tank_deflash.real2sim.mcap_loader import (
    ARM_IDS,
    DEFAULT_STEREO_CALIB_PATH,
    REAL_JOINT_NAMES,
    RealEpisode,
    StereoLeftUndistorter,
    decode_h264_rgb,
    load_real_episode,
)
from feibian.tank_deflash.real2sim.mit_controller import (
    PHASE4_ARM_KD,
    PHASE4_ARM_KP,
    SimBindings,
    SysIdParams,
    build_real2sim_model,
    compute_mit_torque,
    map_real_grip_to_finger_q,
    read_sim_ft_wrench_gravity_free,
)

DEFAULT_MCAP_DIR = Path(
    "/Users/leopoldfitz/.gemini/antigravity/brain/b5003d4d-208c-4855-a533-492e503a6bed/scratch/new_mcap_audit/data"
)
DEFAULT_OUT_DIR = Path(
    "/Users/leopoldfitz/.gemini/antigravity/brain/b5003d4d-208c-4855-a533-492e503a6bed/scratch/real2sim_stage1"
)
ARTIFACT_DIR = Path(
    "/Users/leopoldfitz/.gemini/antigravity/brain/b5003d4d-208c-4855-a533-492e503a6bed"
)


def replay_episode_open_loop(
    ep: RealEpisode,
    params: SysIdParams,
    b: SimBindings | None = None,
    max_duration_s: float | None = None,
    return_series: bool = False,
) -> dict[str, Any]:
    """Replay real whole_body/cmd + gripper cmds open-loop in MuJoCo at 500 Hz."""
    if b is None:
        b = build_real2sim_model(params)
    model, data = b.model, b.data
    mujoco.mj_resetData(model, data)

    # Set initial robot pose from episode t=0
    q0 = ep.state_q[0]
    dq0 = ep.state_dq[0]
    data.qpos[b.joint_qadr] = q0
    data.qvel[b.joint_vadr] = dq0
    # Base pose
    for k in range(3):
        data.qpos[b.base_qadr[k]] = params.base_xy_yaw[k]
        data.ctrl[b.base_act[k]] = params.base_xy_yaw[k]
    # Non-arm joints held at initial pose (lifter, waist, head are fixed during episode)
    for jid, aid in b.non_arm_act_id.items():
        data.ctrl[aid] = float(q0[jid])
    # Initial gripper opening
    for side in ("L", "R"):
        g0 = float(ep.grip_state_pos[side][0]) if len(ep.grip_state_pos[side]) else 0.05
        qf = map_real_grip_to_finger_q(g0, b.finger_open, b.finger_closed)
        data.qpos[b.finger_qadr[side][0]] = qf
        data.qpos[b.finger_qadr[side][1]] = qf
        data.ctrl[b.finger_act[side][0]] = qf
        data.ctrl[b.finger_act[side][1]] = qf

    # Optional tank pose override
    if params.tank_xy_yaw is not None:
        tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tank")
        if tid >= 0:
            j_free = model.body_jntadr[tid]
            if j_free >= 0 and model.jnt_type[j_free] == mujoco.mjtJoint.mjJNT_FREE:
                qadr = model.jnt_qposadr[j_free]
                tx, ty, tyaw = params.tank_xy_yaw
                data.qpos[qadr + 0] = tx
                data.qpos[qadr + 1] = ty
                data.qpos[qadr + 3] = math.cos(tyaw * 0.5)
                data.qpos[qadr + 4] = 0.0
                data.qpos[qadr + 5] = 0.0
                data.qpos[qadr + 6] = math.sin(tyaw * 0.5)

    mujoco.mj_forward(model, data)

    dt = float(model.opt.timestep)  # 0.002 s (500 Hz)
    t_end = (
        ep.duration_s if max_duration_s is None else min(ep.duration_s, max_duration_s)
    )
    eval_mask = ep.state_t <= t_end
    eval_t = ep.state_t[eval_mask]
    eval_q_real = ep.state_q[eval_mask][:, list(ARM_IDS)]
    eval_tau_real = ep.state_tau[eval_mask][:, list(ARM_IDS)]

    n_eval = len(eval_t)
    sim_q = np.zeros((n_eval, 14), dtype=np.float64)
    sim_tau = np.zeros((n_eval, 14), dtype=np.float64)
    sim_ft_l = np.zeros((n_eval, 3), dtype=np.float64)
    sim_ft_r = np.zeros((n_eval, 3), dtype=np.float64)

    kp_14 = ep.cmd_kp if np.all(ep.cmd_kp > 0) else PHASE4_ARM_KP
    kd_14 = ep.cmd_kd if np.all(ep.cmd_kd > 0) else PHASE4_ARM_KD

    cmd_idx = 0
    n_cmd = len(ep.cmd_t)
    gc_idx = {"L": 0, "R": 0}
    grip_target = {
        s: float(ep.grip_state_pos[s][0]) if len(ep.grip_state_pos[s]) else 0.05
        for s in ("L", "R")
    }

    is_mit = params.controller_mode in ("mit_phase4", "mit_from_mcap")
    t_sim = float(eval_t[0])
    for i_ev in range(n_eval):
        target_t = float(eval_t[i_ev])
        while t_sim + 0.5 * dt < target_t:
            # Advance command pointer (zero-order hold, exact match to 500 Hz bridge)
            while cmd_idx + 1 < n_cmd and ep.cmd_t[cmd_idx + 1] <= t_sim:
                cmd_idx += 1
            for side in ("L", "R"):
                gct = ep.grip_cmd_t[side]
                while gc_idx[side] < len(gct) and gct[gc_idx[side]] <= t_sim:
                    grip_target[side] = float(ep.grip_cmd_pos[side][gc_idx[side]])
                    gc_idx[side] += 1
                qf = map_real_grip_to_finger_q(
                    grip_target[side], b.finger_open, b.finger_closed
                )
                data.ctrl[b.finger_act[side][0]] = qf
                data.ctrl[b.finger_act[side][1]] = qf

            qc = ep.cmd_q[cmd_idx]
            dqc = ep.cmd_dq[cmd_idx]
            tauc = ep.cmd_tau[cmd_idx]
            if is_mit:
                mujoco.mj_step1(model, data)
                tau_applied = compute_mit_torque(b, params, qc, dqc, tauc, kp_14, kd_14)
                data.ctrl[b.arm_act_id] = tau_applied
                mujoco.mj_step2(model, data)
            else:
                data.ctrl[b.arm_act_id] = qc
                mujoco.mj_step(model, data)
            t_sim += dt

        sim_q[i_ev] = data.qpos[b.arm_qadr]
        if is_mit:
            sim_tau[i_ev] = data.ctrl[b.arm_act_id]
        else:
            sim_tau[i_ev] = data.qfrc_actuator[b.arm_vadr]
        sim_ft_l[i_ev] = read_sim_ft_wrench_gravity_free(b, "L")[:3]
        sim_ft_r[i_ev] = read_sim_ft_wrench_gravity_free(b, "R")[:3]

    # Joint error metrics (real vs sim)
    q_err = np.abs(sim_q - eval_q_real)
    tau_err = np.abs(sim_tau - eval_tau_real)

    # Identify free-space frames (where real net F/T on both hands < 10 N)
    real_ft_net = {}
    sim_ft_net = {}
    for side, sft in (("L", sim_ft_l), ("R", sim_ft_r)):
        # Interpolate real F/T to eval_t
        rt = ep.ft_t[side]
        rw = ep.ft_wrench[side][:, :3]
        rw_interp = np.column_stack([np.interp(eval_t, rt, rw[:, k]) for k in range(3)])
        tare_m = (eval_t - eval_t[0]) <= 0.5
        if np.sum(tare_m) < 5:
            tare_m[: min(10, n_eval)] = True
        r_net = np.linalg.norm(rw_interp - np.mean(rw_interp[tare_m], axis=0), axis=1)
        s_net = np.linalg.norm(sft - np.mean(sft[tare_m], axis=0), axis=1)
        real_ft_net[side] = r_net
        sim_ft_net[side] = s_net

    free_mask = (real_ft_net["L"] < 10.0) & (real_ft_net["R"] < 10.0)
    if np.sum(free_mask) < 20:
        free_mask = np.ones(n_eval, dtype=bool)

    per_joint_p95 = {
        REAL_JOINT_NAMES[ARM_IDS[k]]: float(np.percentile(q_err[:, k], 95))
        for k in range(14)
    }
    per_joint_free_p95 = {
        REAL_JOINT_NAMES[ARM_IDS[k]]: float(np.percentile(q_err[free_mask, k], 95))
        for k in range(14)
    }

    # Contact force correlation & peak comparison
    ft_metrics = {}
    for side in ("L", "R"):
        rn, sn = real_ft_net[side], sim_ft_net[side]
        if np.std(rn) > 1e-6 and np.std(sn) > 1e-6:
            corr = float(np.corrcoef(rn, sn)[0, 1])
        else:
            corr = 0.0
        r_pk, s_pk = float(np.max(rn)), float(np.max(sn))
        ft_metrics[side] = {
            "real_peak_n": r_pk,
            "sim_peak_n": s_pk,
            "peak_rel_err_pct": float(100.0 * abs(s_pk - r_pk) / max(1.0, r_pk)),
            "corr_r": corr,
        }

    out: dict[str, Any] = {
        "episode": ep.name,
        "n_eval": n_eval,
        "free_frames": int(np.sum(free_mask)),
        "q_err_all_p50_rad": float(np.median(q_err)),
        "q_err_all_p95_rad": float(np.percentile(q_err, 95)),
        "q_err_free_p50_rad": float(np.median(q_err[free_mask])),
        "q_err_free_p95_rad": float(np.percentile(q_err[free_mask], 95)),
        "q_err_free_max_rad": float(np.max(q_err[free_mask])),
        "tau_err_free_p50_nm": float(np.median(tau_err[free_mask])),
        "tau_err_free_p95_nm": float(np.percentile(tau_err[free_mask], 95)),
        "per_joint_free_p95_rad": per_joint_free_p95,
        "per_joint_all_p95_rad": per_joint_p95,
        "ft_metrics": ft_metrics,
    }
    if return_series:
        out["series"] = {
            "t": eval_t,
            "q_real": eval_q_real,
            "q_sim": sim_q,
            "tau_real": eval_tau_real,
            "tau_sim": sim_tau,
            "ft_real_L": real_ft_net["L"],
            "ft_sim_L": sim_ft_net["L"],
            "ft_real_R": real_ft_net["R"],
            "ft_sim_R": sim_ft_net["R"],
        }
    return out


def inspect_gravity_mismatch(ep: RealEpisode, b: SimBindings) -> dict[str, Any]:
    """Compare real cmd_tau / state_tau vs MuJoCo qfrc_bias along real trajectory q_real."""
    model, data = b.model, b.data
    mujoco.mj_resetData(model, data)
    # Sample 40 low-velocity frames
    speeds = np.linalg.norm(ep.state_dq[:, list(ARM_IDS)], axis=1)
    idxs = np.where(speeds < 0.08)[0]
    if len(idxs) > 40:
        idxs = idxs[np.linspace(0, len(idxs) - 1, 40, dtype=int)]

    sim_g = []
    real_tau = []
    cmd_tau = []
    for i in idxs:
        data.qpos[b.joint_qadr] = ep.state_q[i]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        sim_g.append(data.qfrc_bias[b.arm_vadr].copy())
        real_tau.append(ep.state_tau[i, list(ARM_IDS)].copy())
        c_idx = int(np.argmin(np.abs(ep.cmd_t - ep.state_t[i])))
        cmd_tau.append(ep.cmd_tau[c_idx].copy())

    sim_g_arr = np.asarray(sim_g)
    real_tau_arr = np.asarray(real_tau)
    cmd_tau_arr = np.asarray(cmd_tau)
    ratios = {}
    for k in range(7):
        sg = np.concatenate([sim_g_arr[:, k], sim_g_arr[:, k + 7]])
        ct = np.concatenate([cmd_tau_arr[:, k], cmd_tau_arr[:, k + 7]])
        rt = np.concatenate([real_tau_arr[:, k], real_tau_arr[:, k + 7]])
        denom = float(np.dot(sg, sg)) + 1e-6
        ratios[REAL_JOINT_NAMES[4 + k][2:]] = {
            "cmd_tau_over_sim_g": round(float(np.dot(sg, ct) / denom), 3),
            "real_tau_over_sim_g": round(float(np.dot(sg, rt) / denom), 3),
            "mean_abs_sim_g_nm": round(float(np.mean(np.abs(sg))), 2),
            "mean_abs_cmd_tau_nm": round(float(np.mean(np.abs(ct))), 2),
            "mean_abs_real_tau_nm": round(float(np.mean(np.abs(rt))), 2),
        }
    return ratios


def render_visual_overlay_sheet(
    ep: RealEpisode,
    params_before: SysIdParams,
    params_after: SysIdParams,
    undistorter: StereoLeftUndistorter,
    out_path: Path,
    sample_times_s: tuple[float, ...] = (2.0, 12.0, 26.0),
) -> dict[str, Any]:
    """Render 3 cameras at identical q_real and alpha-blend over real decoded MCAP frames."""
    import cv2

    assert ep.cam_h264 is not None, (
        "Load episode with load_video_bytes=True for visual overlay"
    )
    b_bef = build_real2sim_model(params_before)
    b_aft = build_real2sim_model(params_after)

    # Render specs per camera
    # head_cam: undistorted full 1280x720 (or cropped) -> render at 640x360 for fast clean sheet
    cam_render_sizes = {
        "head_cam": (640, 360),
        "L_wrist_cam": (640, 480),
        "R_wrist_cam": (640, 480),
    }

    def _render_at_q(
        b: SimBindings,
        q20: np.ndarray,
        g_l: float,
        g_r: float,
        cam: str,
        w: int,
        h: int,
    ) -> np.ndarray:
        mujoco.mj_resetData(b.model, b.data)
        b.data.qpos[b.joint_qadr] = q20
        for side, gm in (("L", g_l), ("R", g_r)):
            qf = map_real_grip_to_finger_q(gm, b.finger_open, b.finger_closed)
            b.data.qpos[b.finger_qadr[side][0]] = qf
            b.data.qpos[b.finger_qadr[side][1]] = qf
        mujoco.mj_forward(b.model, b.data)
        renderer = mujoco.Renderer(b.model, height=h, width=w)
        try:
            renderer.update_scene(b.data, camera=cam)
            return renderer.render()
        finally:
            renderer.close()

    def _edge_overlay(
        real_rgb: np.ndarray, sim_rgb: np.ndarray
    ) -> tuple[np.ndarray, float]:
        # Alpha blend 55% real + 45% sim, plus green sim-Canny edges for crisp alignment check
        blend = (
            0.55 * real_rgb.astype(np.float32) + 0.45 * sim_rgb.astype(np.float32)
        ).astype(np.uint8)
        g_real = cv2.cvtColor(real_rgb, cv2.COLOR_RGB2GRAY)
        g_sim = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2GRAY)
        e_real = cv2.Canny(g_real, 60, 140)
        e_sim = cv2.Canny(g_sim, 60, 140)
        # Edge correlation (blurred edge maps for soft spatial overlap)
        b_real = cv2.GaussianBlur(e_real.astype(np.float32), (15, 15), 4.0)
        b_sim = cv2.GaussianBlur(e_sim.astype(np.float32), (15, 15), 4.0)
        denom = float(np.linalg.norm(b_real) * np.linalg.norm(b_sim)) + 1e-6
        edge_sim = float(np.sum(b_real * b_sim) / denom)
        # Highlight sim edges in cyan on blend
        mask = e_sim > 0
        blend[mask] = np.array([0, 255, 220], dtype=np.uint8)
        return blend, edge_sim

    # Build contact sheet: 3 rows (cameras) x 4 cols (Real, Before overlay, After overlay, After cropped ROI)
    # Use middle timestamp (sample_times_s[1]) for main 4-col comparison
    t_pick = sample_times_s[1]
    s_idx = int(np.argmin(np.abs(ep.state_t - t_pick)))
    q20 = ep.state_q[s_idx]
    g_l = float(
        ep.grip_state_pos["L"][np.argmin(np.abs(ep.grip_state_t["L"] - t_pick))]
    )
    g_r = float(
        ep.grip_state_pos["R"][np.argmin(np.abs(ep.grip_state_t["R"] - t_pick))]
    )

    tile_w, tile_h = 400, 270
    pad = 10
    hdr_h = 34
    canvas = Image.new(
        "RGB", (3 * tile_w + 4 * pad + 150, 3 * (tile_h + hdr_h) + pad), (18, 20, 24)
    )
    draw = ImageDraw.Draw(canvas)

    edge_scores: dict[str, Any] = {}
    for row_i, cam in enumerate(("head_cam", "L_wrist_cam", "R_wrist_cam")):
        c_idx = int(np.argmin(np.abs(ep.cam_t[cam] - t_pick)))
        raw_real = decode_h264_rgb(ep.cam_h264[cam][c_idx])
        rw, rh = cam_render_sizes[cam]
        if cam == "head_cam":
            real_undist = undistorter.undistort(raw_real)
            real_resized = cv2.resize(
                real_undist, (rw, rh), interpolation=cv2.INTER_AREA
            )
        else:
            real_resized = cv2.resize(raw_real, (rw, rh), interpolation=cv2.INTER_AREA)

        sim_bef = _render_at_q(b_bef, q20, g_l, g_r, cam, rw, rh)
        sim_aft = _render_at_q(b_aft, q20, g_l, g_r, cam, rw, rh)

        ov_bef, sc_bef = _edge_overlay(real_resized, sim_bef)
        ov_aft, sc_aft = _edge_overlay(real_resized, sim_aft)
        edge_scores[cam] = {
            "t_s": float(ep.cam_t[cam][c_idx]),
            "edge_overlap_before": round(sc_bef, 4),
            "edge_overlap_after": round(sc_aft, 4),
        }

        y0 = pad + row_i * (tile_h + hdr_h)
        draw.text(
            (10, y0 + hdr_h + tile_h // 2 - 12),
            f"{cam}\nt={ep.cam_t[cam][c_idx]:.1f}s",
            fill=(230, 235, 245),
        )
        panels = [
            (f"Real ({'undist ' if cam == 'head_cam' else ''}{rw}x{rh})", real_resized),
            (
                f"Overlay BEFORE (fovy={b_bef.model.cam_fovy[mujoco.mj_name2id(b_bef.model, mujoco.mjtObj.mjOBJ_CAMERA, cam)]:.1f}d, score={sc_bef:.3f})",
                ov_bef,
            ),
            (
                f"Overlay AFTER (fovy={b_aft.model.cam_fovy[mujoco.mj_name2id(b_aft.model, mujoco.mjtObj.mjOBJ_CAMERA, cam)]:.1f}d, score={sc_aft:.3f})",
                ov_aft,
            ),
        ]
        for col_i, (label, img_arr) in enumerate(panels):
            x0 = 150 + pad + col_i * (tile_w + pad)
            im = Image.fromarray(img_arr).resize(
                (tile_w, tile_h), Image.Resampling.BILINEAR
            )
            canvas.paste(im, (x0, y0 + hdr_h))
            draw.text((x0 + 4, y0 + 10), label, fill=(205, 225, 255))

    canvas.save(out_path, quality=92)
    return edge_scores


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage-1 Real2Sim open-loop replay & baseline audit."
    )
    parser.add_argument("--mcap-dir", type=Path, default=DEFAULT_MCAP_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--max-dur",
        type=float,
        default=None,
        help="Optional cap on replay duration (s)",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mcaps = sorted(args.mcap_dir.glob("*.mcap"))
    if not mcaps:
        raise FileNotFoundError(f"No .mcap files found in {args.mcap_dir}")

    undist = StereoLeftUndistorter.from_json(DEFAULT_STEREO_CALIB_PATH)
    print(
        f"Real stereo_left undistorted full_fovy={undist.full_fovy_deg:.2f} deg, cropped_fovy={undist.cropped_fovy_deg:.2f} deg, roi={undist.roi_xyxy}"
    )

    # Split: 003-008 calibration (6 eps), 001-002 held-out blind test (2 eps)
    eps = [load_real_episode(p, load_video_bytes=(i == 0)) for i, p in enumerate(mcaps)]
    print(f"Loaded {len(eps)} real episodes (cal=003..008, blind=001..002)")

    # 0. Inspect real gravity/torque vs MuJoCo gravity bias (robot-only XML -> 100x faster, no flexcomp)
    p_xml = SysIdParams(controller_mode="xml_default", robot_only=True)
    b_xml = build_real2sim_model(p_xml)
    grav_diag = inspect_gravity_mismatch(eps[0], b_xml)
    print("\n=== GRAVITY & TORQUE COMPARISON (ep001, low-speed frames) ===")
    for jn, gd in grav_diag.items():
        print(
            f"  {jn:16s}: cmd_tau/sim_g={gd['cmd_tau_over_sim_g']:6.3f} | real_tau/sim_g={gd['real_tau_over_sim_g']:6.3f} | |sim_g|={gd['mean_abs_sim_g_nm']:5.2f} |cmd_tau|={gd['mean_abs_cmd_tau_nm']:5.2f} |real_tau|={gd['mean_abs_real_tau_nm']:5.2f} Nm"
        )

    # 1. Baseline A: XML default position servos (robot-only free-space -> pure actuator gap)
    print("\n=== BASELINE A: XML DEFAULT POSITION SERVOS (free-space) ===")
    res_xml = [
        replay_episode_open_loop(ep, p_xml, b_xml, max_duration_s=args.max_dur)
        for ep in eps
    ]
    for r in res_xml:
        print(
            f"  {r['episode'][:3]}: free_q_p50={r['q_err_free_p50_rad']:.4f} p95={r['q_err_free_p95_rad']:.4f} rad | tau_p50={r['tau_err_free_p50_nm']:.2f} Nm"
        )

    # 2. Baseline B: Exact Phase-4 MIT with default XML friction (0.02) vs real harmonic stiction
    p_mit_ideal = SysIdParams(
        controller_mode="mit_phase4",
        armature_7=(0.015,) * 7,
        damping_7=(0.8,) * 7,
        frictionloss_7=(0.02,) * 7,
        use_mcap_tau_ff=False,
        robot_only=True,
    )
    b_mit_ideal = build_real2sim_model(p_mit_ideal)
    print("\n=== BASELINE B: PHASE-4 MIT (ideal low friction 0.02, sim gravity FF) ===")
    res_mit_ideal = [
        replay_episode_open_loop(
            ep, p_mit_ideal, b_mit_ideal, max_duration_s=args.max_dur
        )
        for ep in eps
    ]
    for r in res_mit_ideal:
        print(
            f"  {r['episode'][:3]}: free_q_p50={r['q_err_free_p50_rad']:.4f} p95={r['q_err_free_p95_rad']:.4f} rad | tau_p50={r['tau_err_free_p50_nm']:.2f} Nm"
        )

    p_mit_rawff = SysIdParams(
        controller_mode="mit_phase4",
        use_mcap_tau_ff=True,
        robot_only=True,
    )
    b_mit_rawff = build_real2sim_model(p_mit_rawff)
    print(
        "\n=== BASELINE C: PHASE-4 MIT (harmonic stiction prior + raw MCAP cmd_tau FF) ==="
    )
    res_mit_rawff = [
        replay_episode_open_loop(
            ep, p_mit_rawff, b_mit_rawff, max_duration_s=args.max_dur
        )
        for ep in eps
    ]
    for r in res_mit_rawff:
        print(
            f"  {r['episode'][:3]}: free_q_p50={r['q_err_free_p50_rad']:.4f} p95={r['q_err_free_p95_rad']:.4f} rad | tau_p50={r['tau_err_free_p50_nm']:.2f} Nm"
        )

    # 3. Visual overlay BEFORE (xml default fovy=56) vs AFTER (real undistorted fovy=80.1 deg)
    p_vis_bef = SysIdParams(controller_mode="xml_default", head_cam_fovy=None)
    p_vis_aft = SysIdParams(
        controller_mode="mit_phase4", head_cam_fovy=undist.full_fovy_deg
    )
    ov_path = ARTIFACT_DIR / "real2sim_visual_overlay_baseline.png"
    edge_scores = render_visual_overlay_sheet(
        eps[0], p_vis_bef, p_vis_aft, undist, ov_path
    )
    print("\n=== VISUAL OVERLAY SCORES (ep001) ===")
    print(json.dumps(edge_scores, indent=2))

    report = {
        "gravity_diag": grav_diag,
        "xml_default": res_xml,
        "mit_ideal": res_mit_ideal,
        "mit_rawff": res_mit_rawff,
        "visual_overlay_scores": edge_scores,
    }
    (args.out_dir / "stage1_baseline.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"Saved baseline report to {args.out_dir / 'stage1_baseline.json'}")
    print(f"Saved visual overlay to {ov_path}")


if __name__ == "__main__":
    main()
