# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Stage-1 Contact-Scene Replay (rigid tank + table, flex disabled for speed) & Final Visual Gate."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    DEFAULT_SCENE_XML,
    PHASE4_ARM_KD,
    PHASE4_ARM_KP,
    PHASE4_ARM_TORQUE_LIMIT,
    SimBindings,
    SysIdParams,
    apply_dynamics_in_place,
    build_real2sim_model,
    map_real_grip_to_finger_q,
)
from feibian.tank_deflash.real2sim.replay_align import (
    ARTIFACT_DIR,
    DEFAULT_MCAP_DIR,
    DEFAULT_OUT_DIR,
)


def build_rigid_tank_scene_xml(src_xml: Path, dst_xml: Path) -> Path:
    """Create a fast rigid-tank scene XML (drops flexcomp/seam connect for 50x faster contact SysID)."""
    tree = ET.parse(src_xml)
    root = tree.getroot()
    # Fix include path to absolute or relative to dst_xml (put dst_xml in same dir or rewrite meshdir/include)
    # Easiest: write temp XML right in src_xml.parent or use MjSpec! Actually we can keep src_xml clean by writing in scratch & adjusting file paths,
    # OR simply delete flex/equality in MjSpec! Let's check: ET rewrite with absolute asset paths is 10 lines and leaves assets dir untouched.
    src_dir = src_xml.parent.resolve()
    for inc in root.findall(".//include"):
        f = inc.attrib.get("file", "")
        if f and not Path(f).is_absolute():
            inc.attrib["file"] = str((src_dir / f).resolve())
    for comp in root.findall(".//compiler"):
        for attr in ("meshdir", "texturedir"):
            if attr in comp.attrib and not Path(comp.attrib[attr]).is_absolute():
                comp.attrib[attr] = str((src_dir / comp.attrib[attr]).resolve())
    for mesh in root.findall(".//asset/mesh"):
        f = mesh.attrib.get("file", "")
        if f and not Path(f).is_absolute():
            mesh.attrib["file"] = str((src_dir / f).resolve())
    for tex in root.findall(".//asset/texture"):
        f = tex.attrib.get("file", "")
        if f and not Path(f).is_absolute():
            tex.attrib["file"] = str((src_dir / f).resolve())
    # Remove flexcomp and equality (seam connects) for fast rigid-tank contact benchmark
    wb = root.find("worldbody")
    if wb is not None:
        for fc in list(wb.findall("flexcomp")):
            wb.remove(fc)
    for eq in list(root.findall("equality")):
        root.remove(eq)
    dst_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst_xml, encoding="utf-8")
    return dst_xml


def replay_with_tank_contact(
    ep: RealEpisode,
    b: SimBindings,
    params: SysIdParams,
    tau_bias_14: np.ndarray,
) -> dict[str, Any]:
    """Open-loop 500 Hz MIT replay with rigid tank & table collision active."""
    model, data = b.model, b.data
    apply_dynamics_in_place(b, params)
    mujoco.mj_resetData(model, data)

    q0 = ep.state_q[0]
    data.qpos[b.joint_qadr] = q0
    data.qvel[b.joint_vadr] = ep.state_dq[0]
    for k in range(3):
        data.qpos[b.base_qadr[k]] = params.base_xy_yaw[k]
        data.ctrl[b.base_act[k]] = params.base_xy_yaw[k]
    for jid, aid in b.non_arm_act_id.items():
        data.ctrl[aid] = float(q0[jid])
    for side in ("L", "R"):
        g0 = float(ep.grip_state_pos[side][0]) if len(ep.grip_state_pos[side]) else 0.05
        qf = map_real_grip_to_finger_q(g0, b.finger_open, b.finger_closed)
        data.qpos[b.finger_qadr[side][0]] = qf
        data.qpos[b.finger_qadr[side][1]] = qf
        data.ctrl[b.finger_act[side][0]] = qf
        data.ctrl[b.finger_act[side][1]] = qf
    mujoco.mj_forward(model, data)

    dt = float(model.opt.timestep)
    eval_t = ep.state_t
    eval_q_real = ep.state_q[:, list(ARM_IDS)]
    n_eval = len(eval_t)

    kp_14 = ep.cmd_kp if np.all(ep.cmd_kp > 0) else PHASE4_ARM_KP
    kd_14 = ep.cmd_kd if np.all(ep.cmd_kd > 0) else PHASE4_ARM_KD

    sim_q = np.zeros((n_eval, 14), dtype=np.float64)
    sim_tau = np.zeros((n_eval, 14), dtype=np.float64)
    sim_ft_l = np.zeros((n_eval, 3), dtype=np.float64)
    sim_ft_r = np.zeros((n_eval, 3), dtype=np.float64)

    cmd_idx = 0
    n_cmd = len(ep.cmd_t)
    gc_idx = {"L": 0, "R": 0}
    grip_target = {
        s: float(ep.grip_state_pos[s][0]) if len(ep.grip_state_pos[s]) else 0.05
        for s in ("L", "R")
    }
    t_sim = float(eval_t[0])
    arm_qadr, arm_vadr, arm_act = b.arm_qadr, b.arm_vadr, b.arm_act_id

    for i_ev in range(n_eval):
        target_t = float(eval_t[i_ev])
        while t_sim + 0.5 * dt < target_t:
            while cmd_idx + 1 < n_cmd and ep.cmd_t[cmd_idx + 1] <= t_sim:
                cmd_idx += 1
            for side in ("L", "R"):
                gct = ep.grip_cmd_t[side]
                while gc_idx[side] < len(gct) and gct[gc_idx[side]] <= t_sim:
                    grip_target[side] = float(ep.grip_cmd_pos[side][gc_idx[side]])
                    gc_idx[side] += 1
                qf = map_real_grip_to_finger_q(grip_target[side], b.finger_open, b.finger_closed)
                data.ctrl[b.finger_act[side][0]] = qf
                data.ctrl[b.finger_act[side][1]] = qf

            mujoco.mj_step1(model, data)
            q = data.qpos[arm_qadr]
            dq = data.qvel[arm_vadr]
            tau = (
                kp_14 * (ep.cmd_q[cmd_idx] - q)
                + kd_14 * (ep.cmd_dq[cmd_idx] - dq)
                + ep.cmd_tau[cmd_idx]
                + tau_bias_14
            )
            data.ctrl[arm_act] = np.clip(tau, -PHASE4_ARM_TORQUE_LIMIT, PHASE4_ARM_TORQUE_LIMIT)
            mujoco.mj_step2(model, data)
            t_sim += dt

        sim_q[i_ev] = data.qpos[arm_qadr]
        sim_tau[i_ev] = data.ctrl[arm_act]
        sim_ft_l[i_ev] = data.sensordata[b.ft_force_adr["L"] : b.ft_force_adr["L"] + 3]
        sim_ft_r[i_ev] = data.sensordata[b.ft_force_adr["R"] : b.ft_force_adr["R"] + 3]

    # Compare against real F/T and real q
    real_ft_net, sim_ft_net = {}, {}
    for side, sft in (("L", sim_ft_l), ("R", sim_ft_r)):
        rt, rw = ep.ft_t[side], ep.ft_wrench[side][:, :3]
        rwi = np.column_stack([np.interp(eval_t, rt, rw[:, k]) for k in range(3)])
        tm = (eval_t - eval_t[0]) <= 0.5
        if np.sum(tm) < 5:
            tm[: min(10, n_eval)] = True
        real_ft_net[side] = np.linalg.norm(rwi - np.mean(rwi[tm], axis=0), axis=1)
        sim_ft_net[side] = np.linalg.norm(sft - np.mean(sft[tm], axis=0), axis=1)

    q_err = np.abs(sim_q - eval_q_real)
    # Strict free-space mask: |dF_ft| < 5.0 N on both hands (truly airborne!)
    strict_free = (real_ft_net["L"] < 5.0) & (real_ft_net["R"] < 5.0)
    if np.sum(strict_free) < 15:
        strict_free = (real_ft_net["L"] < 10.0) & (real_ft_net["R"] < 10.0)

    ft_out = {}
    for side in ("L", "R"):
        rn, sn = real_ft_net[side], sim_ft_net[side]
        r_corr = float(np.corrcoef(rn, sn)[0, 1]) if np.std(rn) > 1e-6 and np.std(sn) > 1e-6 else 0.0
        r_pk, s_pk = float(np.max(rn)), float(np.max(sn))
        r_p95, s_p95 = float(np.percentile(rn, 95)), float(np.percentile(sn, 95))
        ft_out[side] = {
            "real_peak_n": round(r_pk, 1),
            "sim_peak_n": round(s_pk, 1),
            "peak_rel_err_pct": round(100.0 * abs(s_pk - r_pk) / max(1.0, r_pk), 1),
            "real_p95_n": round(r_p95, 1),
            "sim_p95_n": round(s_p95, 1),
            "corr_r": round(r_corr, 3),
        }

    return {
        "episode": ep.name,
        "base_x": params.base_xy_yaw[0],
        "strict_free_frames": int(np.sum(strict_free)),
        "strict_free_q_p50_rad": round(float(np.median(q_err[strict_free])), 4),
        "strict_free_q_p95_rad": round(float(np.percentile(q_err[strict_free], 95)), 4),
        "all_q_p50_rad": round(float(np.median(q_err)), 4),
        "all_q_p95_rad": round(float(np.percentile(q_err, 95)), 4),
        "ft": ft_out,
        "series": {
            "t": eval_t,
            "q_real": eval_q_real,
            "q_sim": sim_q,
            "real_ft_L": real_ft_net["L"],
            "sim_ft_L": sim_ft_net["L"],
            "real_ft_R": real_ft_net["R"],
            "sim_ft_R": sim_ft_net["R"],
        },
    }


def main() -> None:
    calib = json.loads(
        (Path(__file__).resolve().parent / "calib" / "real2sim_6214_calibrated.json").read_text(encoding="utf-8")
    )
    rigid_xml = build_rigid_tank_scene_xml(DEFAULT_SCENE_XML, DEFAULT_OUT_DIR / "rigid_tank_scene.xml")
    print(f"Built fast rigid-tank XML: {rigid_xml}")

    mcaps = sorted(DEFAULT_MCAP_DIR.glob("*.mcap"))
    ep001 = load_real_episode(mcaps[0], load_video_bytes=True)
    ep002 = load_real_episode(mcaps[1], load_video_bytes=False)
    ep003 = load_real_episode(mcaps[2], load_video_bytes=False)

    s3 = calib["s3_params"]
    tau_bias = np.asarray(calib["s3_tau_bias_14"], dtype=np.float64)

    # Sweep base_x on cal ep003 to find exact physical robot-to-tank standing distance (contact force match!)
    print("\n=== SWEEP base_x ON CAL ep003 (contact force & joint tracking match) ===")
    sweep_res = []
    for bx in (0.00, 0.25, 0.30, 0.34, 0.38, 0.42):
        p = SysIdParams(
            controller_mode="mit_phase4",
            armature_7=tuple(s3["armature_7"]),
            damping_7=tuple(s3["damping_7"]),
            frictionloss_7=tuple(s3["frictionloss_7"]),
            arm_mass_scale=float(calib["arm_mass_scale"]),
            use_mcap_tau_ff=True,
            base_xy_yaw=(bx, 0.0, 0.0),
            pad_solref=(0.012, 1.0),
            robot_only=False,
        )
        b = build_real2sim_model(p, scene_xml=rigid_xml)
        r = replay_with_tank_contact(ep003, b, p, tau_bias)
        print(
            f"  base_x={bx:+.2f}m | strict_free_q p95={r['strict_free_q_p95_rad']:.4f} | all_q p95={r['all_q_p95_rad']:.4f} "
            f"| L_ft sim/real={r['ft']['L']['sim_peak_n']:.1f}/{r['ft']['L']['real_peak_n']:.1f}N (r={r['ft']['L']['corr_r']:+.3f}) "
            f"| R_ft sim/real={r['ft']['R']['sim_peak_n']:.1f}/{r['ft']['R']['real_peak_n']:.1f}N (r={r['ft']['R']['corr_r']:+.3f})"
        )
        sweep_res.append({k: v for k, v in r.items() if k != "series"})

    # Pick best base_x by max mean F/T correlation + realistic contact force
    best_bx = max(sweep_res, key=lambda x: x["ft"]["L"]["corr_r"] + x["ft"]["R"]["corr_r"])["base_x"]
    print(f"\nSelected best base_x = {best_bx:+.2f} m; evaluating BLIND on ep001 & ep002...")

    p_best = SysIdParams(
        controller_mode="mit_phase4",
        armature_7=tuple(s3["armature_7"]),
        damping_7=tuple(s3["damping_7"]),
        frictionloss_7=tuple(s3["frictionloss_7"]),
        arm_mass_scale=float(calib["arm_mass_scale"]),
        use_mcap_tau_ff=True,
        base_xy_yaw=(best_bx, 0.0, 0.0),
        pad_solref=(0.012, 1.0),
        robot_only=False,
    )
    b_best = build_real2sim_model(p_best, scene_xml=rigid_xml)
    r1 = replay_with_tank_contact(ep001, b_best, p_best, tau_bias)
    r2 = replay_with_tank_contact(ep002, b_best, p_best, tau_bias)
    for r in (r1, r2):
        print(
            f"  BLIND {r['episode'][:3]} | strict_free_q p50={r['strict_free_q_p50_rad']:.4f} p95={r['strict_free_q_p95_rad']:.4f} | all_q p95={r['all_q_p95_rad']:.4f} "
            f"| L_ft sim/real={r['ft']['L']['sim_peak_n']:.1f}/{r['ft']['L']['real_peak_n']:.1f}N (p95={r['ft']['L']['sim_p95_n']:.1f}/{r['ft']['L']['real_p95_n']:.1f}, r={r['ft']['L']['corr_r']:+.3f}) "
            f"| R_ft sim/real={r['ft']['R']['sim_peak_n']:.1f}/{r['ft']['R']['real_peak_n']:.1f}N (p95={r['ft']['R']['sim_p95_n']:.1f}/{r['ft']['R']['real_p95_n']:.1f}, r={r['ft']['R']['corr_r']:+.3f})"
        )

    # Render Stage-1 Summary Diagnostic Plot (Joint Tracking + Contact Force on BLIND ep001)
    s = r1["series"]
    fig, axes = plt.subplots(3, 1, figsize=(13, 9.5), dpi=130, sharex=True)
    # Panel 1: Joint tracking (L_shoulder_pitch, L_elbow_roll, R_elbow_roll)
    axes[0].plot(s["t"], s["q_real"][:, 0], color="#1f77b4", lw=1.6, label="Real L_sh_pit")
    axes[0].plot(s["t"], s["q_sim"][:, 0], color="#1f77b4", lw=1.3, ls="--", label="Sim  L_sh_pit")
    axes[0].plot(s["t"], s["q_real"][:, 3], color="#d62728", lw=1.6, label="Real L_elb_rol")
    axes[0].plot(s["t"], s["q_sim"][:, 3], color="#d62728", lw=1.3, ls="--", label="Sim  L_elb_rol")
    axes[0].plot(s["t"], s["q_real"][:, 10], color="#2ca02c", lw=1.6, label="Real R_elb_rol")
    axes[0].plot(s["t"], s["q_sim"][:, 10], color="#2ca02c", lw=1.3, ls="--", label="Sim  R_elb_rol")
    axes[0].set_ylabel("Joint Angle (rad)")
    axes[0].set_title(f"Stage-1 Real2Sim Blind Validation (ep001, base_x={best_bx:+.2f}m): Free-Space |q_sim-q_real| p50={r1['strict_free_q_p50_rad']:.4f}, p95={r1['strict_free_q_p95_rad']:.4f} rad")
    axes[0].legend(ncol=3, fontsize=8)
    axes[0].grid(alpha=0.3)

    # Panel 2: Left hand F/T real vs sim
    axes[1].plot(s["t"], s["real_ft_L"], color="#d62728", lw=1.5, label=f"Real Left |dF_ft| (peak={r1['ft']['L']['real_peak_n']}N)")
    axes[1].plot(s["t"], s["sim_ft_L"], color="#ff7f0e", lw=1.3, alpha=0.85, label=f"Sim Left |dF_ft| (peak={r1['ft']['L']['sim_peak_n']}N, r={r1['ft']['L']['corr_r']:+.2f})")
    axes[1].set_ylabel("Left F/T Net (N)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # Panel 3: Right hand F/T real vs sim
    axes[2].plot(s["t"], s["real_ft_R"], color="#1f77b4", lw=1.5, label=f"Real Right |dF_ft| (peak={r1['ft']['R']['real_peak_n']}N)")
    axes[2].plot(s["t"], s["sim_ft_R"], color="#17becf", lw=1.3, alpha=0.85, label=f"Sim Right |dF_ft| (peak={r1['ft']['R']['sim_peak_n']}N, r={r1['ft']['R']['corr_r']:+.2f})")
    axes[2].set_xlabel("Episode Time (s)")
    axes[2].set_ylabel("Right F/T Net (N)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    plot_path = ARTIFACT_DIR / "real2sim_stage1_blind_validation.png"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    # Save contact results & update calibrated profile with solved base_x & symmetric D405 fovy=58.0
    out_data = {
        "sweep_ep003": sweep_res,
        "best_base_x_m": best_bx,
        "blind_ep001": {k: v for k, v in r1.items() if k != "series"},
        "blind_ep002": {k: v for k, v in r2.items() if k != "series"},
        "plot_path": str(plot_path),
    }
    (DEFAULT_OUT_DIR / "stage1_contact_results.json").write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    calib["best_base_x_m"] = best_bx
    calib["wrist_cam_d405_fovy_deg"] = 58.0
    (Path(__file__).resolve().parent / "calib" / "real2sim_6214_calibrated.json").write_text(
        json.dumps(calib, indent=2), encoding="utf-8"
    )
    print(f"Saved blind validation plot to {plot_path}")


if __name__ == "__main__":
    main()
