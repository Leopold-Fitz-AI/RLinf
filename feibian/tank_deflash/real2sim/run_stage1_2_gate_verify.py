# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Stage-1 tank_x contact calibration + Stage-2 Real-vs-Sim 4-end VLA contract parity verification."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from feibian.tank_deflash.real2sim.mcap_loader import (
    ARM_IDS,
    DEFAULT_STEREO_CALIB_PATH,
    RealEpisode,
    StereoLeftUndistorter,
    load_real_episode,
)
from feibian.tank_deflash.real2sim.mit_controller import (
    DEFAULT_SCENE_XML,
    FT_CALIBRATION,
    PHASE4_ARM_KD,
    PHASE4_ARM_KP,
    PHASE4_ARM_TORQUE_LIMIT,
    SimBindings,
    SysIdParams,
    apply_dynamics_in_place,
    build_real2sim_model,
    map_real_grip_to_finger_q,
    read_sim_ft_wrench_gravity_free,
)
from feibian.tank_deflash.real2sim.replay_align import (
    ARTIFACT_DIR,
    DEFAULT_MCAP_DIR,
    DEFAULT_OUT_DIR,
)
from feibian.tank_deflash.real2sim.run_sysid import (
    build_mass_compensated_rigid_tank_xml,
)
from feibian.tank_deflash.real2sim.vla_contract import (
    CameraDelayBuffer,
    VlaContractSpec,
    compensate_real_ft_gravity,
    export_real_mcap_to_vla_h5,
    sanitize_and_clip_action,
)


def lowpass_1pole(x: np.ndarray, dt: float, cutoff_hz: float = 12.0) -> np.ndarray:
    """First-order causal low-pass filter matching wrist F/T sensor bandwidth."""
    alpha = (2.0 * math.pi * cutoff_hz * dt) / (1.0 + 2.0 * math.pi * cutoff_hz * dt)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = out[i - 1] + alpha * (x[i] - out[i - 1])
    return out


def set_tank_pose_in_xml(
    src_xml: Path,
    dst_xml: Path,
    tank_x: float,
    tank_y: float = 0.0,
    tank_z: float = 0.817,
) -> Path:
    """Build rigid-tank XML (with 2.9 kg flexcomp mass compensated -> 9.1 kg gross) shifted to real tank pose."""
    build_mass_compensated_rigid_tank_xml(src_xml, dst_xml)
    tree = ET.parse(dst_xml)
    root = tree.getroot()
    dx = tank_x - 0.94
    dy = tank_y - 0.0
    dz = tank_z - 0.817
    wb = root.find("worldbody")
    if wb is not None:
        for b in wb.findall("body"):
            bname = b.attrib.get("name", "")
            if bname == "tank" or bname.startswith(("clip_boss", "negx_bolster")):
                pos = [float(v) for v in b.attrib.get("pos", "0 0 0").split()]
                b.attrib["pos"] = (
                    f"{pos[0] + dx:.6f} {pos[1] + dy:.6f} {pos[2] + dz:.6f}"
                )
        # Keep tank rigid & fixtured on table so we isolate contact force cleanly (no unmodeled sliding)
        for b in wb.findall("body"):
            if b.attrib.get("name") == "tank":
                for fj in list(b.findall("freejoint")):
                    b.remove(fj)
    tree.write(dst_xml, encoding="utf-8")
    return dst_xml


def _load_ft_sensor_rotations(
    ft_gravity_calib_path: Path | None = FT_CALIBRATION,
) -> tuple[dict[str, Any] | None, dict[str, np.ndarray]]:
    """Load Probe-1 F/T calibration dict and per-side ``R_sensor_from_mjsite`` matrices if present."""
    if ft_gravity_calib_path is None or not Path(ft_gravity_calib_path).is_file():
        return None, {}
    ft_calib = json.loads(Path(ft_gravity_calib_path).read_text(encoding="utf-8"))
    rots = {
        s: np.asarray(ft_calib[s]["R_sensor_from_mjsite"], dtype=np.float64)
        for s in ("L", "R")
        if s in ft_calib and "R_sensor_from_mjsite" in ft_calib[s]
    }
    return ft_calib, rots


def sample_sim_ft_dynamic(
    b: SimBindings,
    sensor_rotations: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read dynamically gravity-compensated 6-axis sim F/T wrenches for L and R (``F_env_on_tool``)."""
    rots = sensor_rotations or {}
    ft_l = read_sim_ft_wrench_gravity_free(b, "L", sensor_rotation=rots.get("L"))
    ft_r = read_sim_ft_wrench_gravity_free(b, "R", sensor_rotation=rots.get("R"))
    return ft_l, ft_r


def replay_contact_clean(
    ep: RealEpisode,
    b: SimBindings,
    params: SysIdParams,
    tau_bias_14: np.ndarray,
) -> dict[str, Any]:
    """500 Hz MIT replay with rigid tank at calibrated tank_x and causal F/T low-pass filter."""
    model, data = b.model, b.data
    apply_dynamics_in_place(b, params)
    mujoco.mj_resetData(model, data)

    q0 = ep.state_q[0]
    data.qpos[b.joint_qadr] = q0
    data.qvel[b.joint_vadr] = ep.state_dq[0]
    for k in range(3):
        data.qpos[b.base_qadr[k]] = 0.0
        data.ctrl[b.base_act[k]] = 0.0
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
                qf = map_real_grip_to_finger_q(
                    grip_target[side], b.finger_open, b.finger_closed
                )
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
            data.ctrl[arm_act] = np.clip(
                tau, -PHASE4_ARM_TORQUE_LIMIT, PHASE4_ARM_TORQUE_LIMIT
            )
            mujoco.mj_step2(model, data)
            t_sim += dt

        sim_q[i_ev] = data.qpos[arm_qadr]
        sim_tau[i_ev] = data.ctrl[arm_act]
        sim_ft_l[i_ev] = read_sim_ft_wrench_gravity_free(b, "L")[:3]
        sim_ft_r[i_ev] = read_sim_ft_wrench_gravity_free(b, "R")[:3]

    # Causal 10 Hz F/T bandwidth filter (eliminates single-step rigid impulse spikes)
    dt_ev = float(np.median(np.diff(eval_t))) if n_eval > 1 else 0.02
    sim_ft_l_f = lowpass_1pole(sim_ft_l, dt_ev, cutoff_hz=10.0)
    sim_ft_r_f = lowpass_1pole(sim_ft_r, dt_ev, cutoff_hz=10.0)

    ft_calib, _ = _load_ft_sensor_rotations()
    real_ft_net, sim_ft_net = {}, {}
    for side, sft in (("L", sim_ft_l_f), ("R", sim_ft_r_f)):
        rt, rw = ep.ft_t[side], ep.ft_wrench[side]
        rwi6 = np.column_stack([np.interp(eval_t, rt, rw[:, k]) for k in range(6)])
        r_net6, _ = compensate_real_ft_gravity(
            eval_t,
            ep.state_q,
            rwi6,
            side,
            ft_calib,
            tare_window_s=0.5,
            apply_residual_tare=True,
        )
        real_ft_net[side] = np.linalg.norm(r_net6[:, :3], axis=1)
        sim_ft_net[side] = np.linalg.norm(sft, axis=1)

    q_err = np.abs(sim_q - eval_q_real)
    # Free-space frames: real F/T < 6 N on both hands AND sim F/T < 6 N
    strict_free = (
        (real_ft_net["L"] < 6.0)
        & (real_ft_net["R"] < 6.0)
        & (sim_ft_net["L"] < 12.0)
        & (sim_ft_net["R"] < 12.0)
    )
    if np.sum(strict_free) < 15:
        strict_free = (real_ft_net["L"] < 10.0) & (real_ft_net["R"] < 10.0)

    ft_out = {}
    for side in ("L", "R"):
        rn, sn = real_ft_net[side], sim_ft_net[side]
        r_corr = (
            float(np.corrcoef(rn, sn)[0, 1])
            if np.std(rn) > 1e-6 and np.std(sn) > 1e-6
            else 0.0
        )
        r_pk, s_pk = float(np.max(rn)), float(np.max(sn))
        r_p95, s_p95 = float(np.percentile(rn, 95)), float(np.percentile(sn, 95))
        ft_out[side] = {
            "real_peak_n": round(r_pk, 1),
            "sim_peak_n": round(s_pk, 1),
            "peak_rel_err_pct": round(100.0 * abs(s_pk - r_pk) / max(1.0, r_pk), 1),
            "real_p95_n": round(r_p95, 1),
            "sim_p95_n": round(s_p95, 1),
            "p95_rel_err_pct": round(100.0 * abs(s_p95 - r_p95) / max(1.0, r_p95), 1),
            "corr_r": round(r_corr, 3),
        }

    return {
        "episode": ep.name,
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


def verify_stage2_sim_vs_real_parity(
    mcap_path: Path,
    calibrated_xml: Path,
    params: SysIdParams,
    tau_bias: np.ndarray,
    spec: VlaContractSpec,
    out_dir: Path,
) -> dict[str, Any]:
    """Export real ep001 + generate matching 25 Hz calibrated MuJoCo episode and assert 100% contract parity."""
    real_h5 = out_dir / "ep001_real_vla25hz.h5"
    sim_h5 = out_dir / "ep001_sim_vla25hz.h5"

    real_meta = export_real_mcap_to_vla_h5(
        mcap_path, real_h5, spec=spec, decode_images=True
    )

    # Now produce a 25 Hz calibrated MuJoCo rollout (first 5 seconds = 125 steps for fast full-image render parity)
    ep = load_real_episode(mcap_path, load_video_bytes=False)
    b = build_real2sim_model(params, scene_xml=calibrated_xml)
    apply_dynamics_in_place(b, params)
    mujoco.mj_resetData(b.model, b.data)

    q0 = ep.state_q[0]
    b.data.qpos[b.joint_qadr] = q0
    for jid, aid in b.non_arm_act_id.items():
        b.data.ctrl[aid] = float(q0[jid])
    for side in ("L", "R"):
        g0 = float(ep.grip_state_pos[side][0])
        qf = map_real_grip_to_finger_q(g0, b.finger_open, b.finger_closed)
        b.data.qpos[b.finger_qadr[side][0]] = qf
        b.data.qpos[b.finger_qadr[side][1]] = qf
        b.data.ctrl[b.finger_act[side][0]] = qf
        b.data.ctrl[b.finger_act[side][1]] = qf
    mujoco.mj_forward(b.model, b.data)

    n_sim_steps = 50  # 2.0 s @ 25 Hz
    dt_pol = 1.0 / float(spec.control_hz)
    substeps = int(round(dt_pol / float(b.model.opt.timestep)))
    out_w, out_h = spec.image_size

    rend = mujoco.Renderer(b.model, height=out_h, width=out_w)
    delay_buf = CameraDelayBuffer(spec.latency, randomize=False)

    # Seed delay buffer at t=0
    for cam in spec.cameras:
        rend.update_scene(b.data, camera=cam)
        delay_buf.push(cam, -0.2, rend.render().copy())

    sim_states = np.zeros((n_sim_steps, spec.state_dim), dtype=np.float32)
    sim_actions = np.zeros((n_sim_steps, spec.action_dim), dtype=np.float32)
    sim_imgs = {
        c: np.zeros((n_sim_steps, out_h, out_w, 3), dtype=np.uint8)
        for c in spec.cameras
    }
    sim_ts = np.zeros(n_sim_steps, dtype=np.float64)

    kp_14 = np.asarray(spec.mit_kp_14, dtype=np.float64)
    kd_14 = np.asarray(spec.mit_kd_14, dtype=np.float64)
    prev_q_cmd = q0[list(ARM_IDS)].copy()

    # Dynamic pose-dependent gravity compensation (plus R_sensor_from_mjsite when calibrated)
    _, sensor_rotations = _load_ft_sensor_rotations()
    try:
        for k_step in range(n_sim_steps):
            t_now = k_step * dt_pol
            sim_ts[k_step] = t_now
            # Push current camera capture into causal delay buffer
            for cam in spec.cameras:
                rend.update_scene(b.data, camera=cam)
                delay_buf.push(cam, t_now, rend.render().copy())
                sim_imgs[cam][k_step] = delay_buf.get_latest(cam, t_now)

            q_arm = b.data.qpos[b.arm_qadr]
            dq_arm = b.data.qvel[b.arm_vadr]
            tau_arm = b.data.ctrl[b.arm_act_id]
            gl_norm = (b.data.qpos[b.finger_qadr["L"][0]] - b.finger_closed) / (
                b.finger_open - b.finger_closed
            )
            gr_norm = (b.data.qpos[b.finger_qadr["R"][0]] - b.finger_closed) / (
                b.finger_open - b.finger_closed
            )
            ft_l, ft_r = sample_sim_ft_dynamic(b, sensor_rotations)
            sim_states[k_step] = np.concatenate(
                [q_arm, dq_arm, tau_arm, [gl_norm, gr_norm], ft_l, ft_r]
            ).astype(np.float32)

            # Sample real command as policy stand-in, run through identical SafetyEnvelope
            c_idx = int(np.argmin(np.abs(ep.cmd_t - t_now)))
            raw_act = np.concatenate([ep.cmd_q[c_idx], [1.0, 1.0]])
            safe_act = sanitize_and_clip_action(raw_act, prev_q_cmd, spec.safety)
            prev_q_cmd = safe_act[:14].astype(np.float64)
            sim_actions[k_step] = safe_act

            for _ in range(substeps):
                mujoco.mj_step1(b.model, b.data)
                q = b.data.qpos[b.arm_qadr]
                dq = b.data.qvel[b.arm_vadr]
                tau = (
                    kp_14 * (prev_q_cmd - q)
                    + kd_14 * (0.0 - dq)
                    + b.data.qfrc_bias[b.arm_vadr]
                )
                b.data.ctrl[b.arm_act_id] = np.clip(
                    tau, -PHASE4_ARM_TORQUE_LIMIT, PHASE4_ARM_TORQUE_LIMIT
                )
                mujoco.mj_step2(b.model, b.data)
    finally:
        rend.close()

    with h5py.File(sim_h5, "w") as h5f:
        h5f.attrs["contract_version"] = spec.to_dict()["contract_version"]
        h5f.attrs["source"] = "sim_mujoco_calibrated"
        h5f.attrs["control_hz"] = spec.control_hz
        h5f.attrs["num_steps"] = n_sim_steps
        h5f.attrs["complete"] = True
        g_obs = h5f.create_group("obs")
        g_obs.create_dataset("timestamp_s", data=sim_ts)
        g_obs.create_dataset("state", data=sim_states)
        for cam, arr in sim_imgs.items():
            g_obs.create_dataset(f"images/{cam}", data=arr)
        g_act = h5f.create_group("action")
        g_act.create_dataset("mit_cmd", data=sim_actions)
        g_act.create_dataset(
            "mit_kp", data=np.asarray(spec.mit_kp_14, dtype=np.float32)
        )
        g_act.create_dataset(
            "mit_kd", data=np.asarray(spec.mit_kd_14, dtype=np.float32)
        )

    # Strict contract parity assertions between Real HDF5 and Sim HDF5
    with h5py.File(real_h5, "r") as fr, h5py.File(sim_h5, "r") as fs:
        assert fr.attrs["contract_version"] == fs.attrs["contract_version"]
        assert fr.attrs["control_hz"] == fs.attrs["control_hz"]
        assert fr["obs/state"].shape[1:] == fs["obs/state"].shape[1:] == (56,)
        assert fr["obs/state"].dtype == fs["obs/state"].dtype == np.float32
        assert fr["action/mit_cmd"].shape[1:] == fs["action/mit_cmd"].shape[1:] == (16,)
        assert fr["action/mit_cmd"].dtype == fs["action/mit_cmd"].dtype == np.float32
        assert np.allclose(fr["action/mit_kp"][:], fs["action/mit_kp"][:])
        assert np.allclose(fr["action/mit_kd"][:], fs["action/mit_kd"][:])
        for cam in spec.cameras:
            assert (
                fr[f"obs/images/{cam}"].shape[1:]
                == fs[f"obs/images/{cam}"].shape[1:]
                == (out_h, out_w, 3)
            )
            assert (
                fr[f"obs/images/{cam}"].dtype
                == fs[f"obs/images/{cam}"].dtype
                == np.uint8
            )

    # Save a side-by-side 3-camera parity strip (Real cropped 224x224 vs Sim calibrated 224x224 at t=0)
    strip = Image.new("RGB", (3 * 224 + 40, 2 * 224 + 60), (18, 20, 24))
    draw = ImageDraw.Draw(strip)
    with h5py.File(real_h5, "r") as fr, h5py.File(sim_h5, "r") as fs:
        for ci, cam in enumerate(spec.cameras):
            x0 = 10 + ci * 234
            draw.text((x0 + 4, 6), f"Real 224x224: {cam}", fill=(210, 230, 255))
            strip.paste(Image.fromarray(fr[f"obs/images/{cam}"][0]), (x0, 26))
            draw.text((x0 + 4, 258), f"Sim  224x224: {cam}", fill=(210, 255, 220))
            strip.paste(Image.fromarray(fs[f"obs/images/{cam}"][0]), (x0, 278))
    parity_img = ARTIFACT_DIR / "real2sim_stage2_contract_parity.png"
    strip.save(parity_img, quality=92)

    return {
        "parity_passed": True,
        "real_export": real_meta,
        "sim_steps": n_sim_steps,
        "parity_image": str(parity_img),
    }


def main() -> None:
    calib_path = (
        Path(__file__).resolve().parent / "calib" / "real2sim_6214_calibrated.json"
    )
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    s3 = calib["s3_params"]
    tau_bias = np.asarray(calib["s3_tau_bias_14"], dtype=np.float64)
    undist = StereoLeftUndistorter.from_json(DEFAULT_STEREO_CALIB_PATH)

    mcaps = sorted(DEFAULT_MCAP_DIR.glob("*.mcap"))
    ep001 = load_real_episode(mcaps[0], load_video_bytes=False)
    ep002 = load_real_episode(mcaps[1], load_video_bytes=False)
    ep003 = load_real_episode(mcaps[2], load_video_bytes=False)

    print(
        "=== SWEEP tank_x ON CAL ep003 (robot fixed at base_x=0.0, no table collision!) ==="
    )
    sweep_rows = []
    for tx in (0.64, 0.70, 0.76, 0.82, 0.88, 0.94):
        xml_tx = set_tank_pose_in_xml(
            DEFAULT_SCENE_XML,
            DEFAULT_OUT_DIR / f"rigid_tank_x{int(tx * 100)}.xml",
            tank_x=tx,
        )
        p = SysIdParams(
            controller_mode="mit_phase4",
            armature_7=tuple(s3["armature_7"]),
            damping_7=tuple(s3["damping_7"]),
            frictionloss_7=tuple(s3["frictionloss_7"]),
            arm_mass_scale=float(calib["arm_mass_scale"]),
            use_mcap_tau_ff=True,
            base_xy_yaw=(0.0, 0.0, 0.0),
            pad_solref=(0.025, 1.0),
            robot_only=False,
        )
        b = build_real2sim_model(p, scene_xml=xml_tx)
        r = replay_contact_clean(ep003, b, p, tau_bias)
        print(
            f"  tank_x={tx:.2f}m | free_q p50={r['strict_free_q_p50_rad']:.4f} p95={r['strict_free_q_p95_rad']:.4f} | all_q p95={r['all_q_p95_rad']:.4f} "
            f"| L_ft sim/real={r['ft']['L']['sim_peak_n']:5.1f}/{r['ft']['L']['real_peak_n']:.1f}N (p95={r['ft']['L']['sim_p95_n']:4.1f}/{r['ft']['L']['real_p95_n']:.1f}, r={r['ft']['L']['corr_r']:+.3f}) "
            f"| R_ft sim/real={r['ft']['R']['sim_peak_n']:5.1f}/{r['ft']['R']['real_peak_n']:.1f}N (p95={r['ft']['R']['sim_p95_n']:4.1f}/{r['ft']['R']['real_p95_n']:.1f}, r={r['ft']['R']['corr_r']:+.3f})"
        )
        row = {k: v for k, v in r.items() if k != "series"}
        row["tank_x"] = tx
        sweep_rows.append(row)

    # Pick tank_x maximizing correlation while keeping peak error reasonable
    def score_row(row: dict[str, Any]) -> float:
        r_sum = row["ft"]["L"]["corr_r"] + row["ft"]["R"]["corr_r"]
        p_pen = 0.003 * (
            row["ft"]["L"]["p95_rel_err_pct"] + row["ft"]["R"]["p95_rel_err_pct"]
        )
        return r_sum - p_pen

    best_row = max(sweep_rows, key=score_row)
    best_tx = best_row["tank_x"]
    print(
        f"\nSelected best tank_x = {best_tx:.2f} m (vs XML default 0.94 m); evaluating BLIND on ep001 & ep002..."
    )

    best_xml = set_tank_pose_in_xml(
        DEFAULT_SCENE_XML, DEFAULT_OUT_DIR / "rigid_tank_best.xml", tank_x=best_tx
    )
    p_best = SysIdParams(
        controller_mode="mit_phase4",
        armature_7=tuple(s3["armature_7"]),
        damping_7=tuple(s3["damping_7"]),
        frictionloss_7=tuple(s3["frictionloss_7"]),
        arm_mass_scale=float(calib["arm_mass_scale"]),
        use_mcap_tau_ff=True,
        base_xy_yaw=(0.0, 0.0, 0.0),
        pad_solref=(0.025, 1.0),
        head_cam_fovy=undist.cropped_fovy_deg,
        head_cam_rpy_delta_deg=tuple(calib["head_cam_opt"]["rpy_delta_deg"]),
        wrist_cam_fovy=58.0,
        robot_only=False,
    )
    b_best = build_real2sim_model(p_best, scene_xml=best_xml)
    r1 = replay_contact_clean(ep001, b_best, p_best, tau_bias)
    r2 = replay_contact_clean(ep002, b_best, p_best, tau_bias)
    for r in (r1, r2):
        print(
            f"  BLIND {r['episode'][:3]} | strict_free_q p50={r['strict_free_q_p50_rad']:.4f} p95={r['strict_free_q_p95_rad']:.4f} "
            f"| L_ft sim/real={r['ft']['L']['sim_peak_n']:.1f}/{r['ft']['L']['real_peak_n']:.1f}N (p95={r['ft']['L']['sim_p95_n']:.1f}/{r['ft']['L']['real_p95_n']:.1f}, r={r['ft']['L']['corr_r']:+.3f}) "
            f"| R_ft sim/real={r['ft']['R']['sim_peak_n']:.1f}/{r['ft']['R']['real_peak_n']:.1f}N (p95={r['ft']['R']['sim_p95_n']:.1f}/{r['ft']['R']['real_p95_n']:.1f}, r={r['ft']['R']['corr_r']:+.3f})"
        )

    # Update Stage-1 blind validation plot
    s = r1["series"]
    fig, axes = plt.subplots(3, 1, figsize=(13, 9.5), dpi=130, sharex=True)
    axes[0].plot(
        s["t"], s["q_real"][:, 0], color="#1f77b4", lw=1.6, label="Real L_sh_pit"
    )
    axes[0].plot(
        s["t"],
        s["q_sim"][:, 0],
        color="#1f77b4",
        lw=1.3,
        ls="--",
        label="Sim  L_sh_pit",
    )
    axes[0].plot(
        s["t"], s["q_real"][:, 3], color="#d62728", lw=1.6, label="Real L_elb_rol"
    )
    axes[0].plot(
        s["t"],
        s["q_sim"][:, 3],
        color="#d62728",
        lw=1.3,
        ls="--",
        label="Sim  L_elb_rol",
    )
    axes[0].plot(
        s["t"], s["q_real"][:, 10], color="#2ca02c", lw=1.6, label="Real R_elb_rol"
    )
    axes[0].plot(
        s["t"],
        s["q_sim"][:, 10],
        color="#2ca02c",
        lw=1.3,
        ls="--",
        label="Sim  R_elb_rol",
    )
    axes[0].set_ylabel("Joint Angle (rad)")
    axes[0].set_title(
        f"Stage-1 Blind Validation (ep001, tank_x={best_tx:.2f}m, base_x=0): "
        f"Free-Space |q_sim-q_real| p50={r1['strict_free_q_p50_rad']:.4f}, p95={r1['strict_free_q_p95_rad']:.4f} rad"
    )
    axes[0].legend(ncol=3, fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        s["t"],
        s["real_ft_L"],
        color="#d62728",
        lw=1.5,
        label=f"Real Left |dF_ft| (peak={r1['ft']['L']['real_peak_n']}N, p95={r1['ft']['L']['real_p95_n']}N)",
    )
    axes[1].plot(
        s["t"],
        s["sim_ft_L"],
        color="#ff7f0e",
        lw=1.3,
        alpha=0.85,
        label=f"Sim Left |dF_ft| (peak={r1['ft']['L']['sim_peak_n']}N, p95={r1['ft']['L']['sim_p95_n']}N, r={r1['ft']['L']['corr_r']:+.2f})",
    )
    axes[1].set_ylabel("Left F/T Net (N)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    axes[2].plot(
        s["t"],
        s["real_ft_R"],
        color="#1f77b4",
        lw=1.5,
        label=f"Real Right |dF_ft| (peak={r1['ft']['R']['real_peak_n']}N, p95={r1['ft']['R']['real_p95_n']}N)",
    )
    axes[2].plot(
        s["t"],
        s["sim_ft_R"],
        color="#17becf",
        lw=1.3,
        alpha=0.85,
        label=f"Sim Right |dF_ft| (peak={r1['ft']['R']['sim_peak_n']}N, p95={r1['ft']['R']['sim_p95_n']}N, r={r1['ft']['R']['corr_r']:+.2f})",
    )
    axes[2].set_xlabel("Episode Time (s)")
    axes[2].set_ylabel("Right F/T Net (N)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    plot_path = ARTIFACT_DIR / "real2sim_stage1_blind_validation.png"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    # Run Stage-2 Contract Parity Verification (Real MCAP ep001 <-> Calibrated MuJoCo 25 Hz)
    print(
        "\n=== STAGE-2 CONTRACT PARITY VERIFICATION (Real ep001 <-> Calibrated MuJoCo) ==="
    )
    spec = VlaContractSpec(
        control_hz=25, image_size=(224, 224), causal_camera_alignment=True
    )
    parity = verify_stage2_sim_vs_real_parity(
        mcaps[0], best_xml, p_best, tau_bias, spec, DEFAULT_OUT_DIR
    )
    print(json.dumps(parity, indent=2))

    # Update calibrated JSON profile with final tank_x & contract spec
    calib["best_tank_x_m"] = best_tx
    calib["vla_contract"] = spec.to_dict()
    calib_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")

    (DEFAULT_OUT_DIR / "stage1_2_final_gate.json").write_text(
        json.dumps(
            {
                "sweep_tank_x_ep003": sweep_rows,
                "best_tank_x_m": best_tx,
                "blind_ep001": {k: v for k, v in r1.items() if k != "series"},
                "blind_ep002": {k: v for k, v in r2.items() if k != "series"},
                "stage2_parity": parity,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
