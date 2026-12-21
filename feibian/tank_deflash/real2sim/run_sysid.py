# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Stage-1 Real2Sim SysID: actuator/friction optimization, contact-cloud tank pose, and camera calibration."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize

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
    replay_episode_open_loop,
)
from feibian.tank_deflash.real2sim.vla_contract import compensate_real_ft_gravity

FLEXCOMP_TOTAL_MASS_KG = 2.900
SYSID_ARMATURE_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.005, 2.0),  # shoulder group
    (0.005, 1.5),  # elbow group
    (0.002, 0.5),  # wrist group
)
SYSID_ARMATURE_PRIOR: tuple[float, float, float] = (0.12, 0.08, 0.03)
SYSID_ARMATURE_PRIOR_SCALE: tuple[float, float, float] = (0.25, 0.18, 0.08)
SYSID_ARMATURE_REG_WEIGHT: float = 0.005


def build_mass_compensated_rigid_tank_xml(
    src_xml: Path,
    dst_xml: Path,
    *,
    flex_mass_kg: float | None = None,
) -> Path:
    """Create a fast rigid-tank SysID scene XML preserving gross 9.100 kg tank + flexcomp mass."""
    tree = ET.parse(src_xml)
    root = tree.getroot()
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

    wb = root.find("worldbody")
    removed_flex_mass = 0.0
    if wb is not None:
        for fc in list(wb.findall("flexcomp")):
            if "mass" in fc.attrib:
                removed_flex_mass += float(fc.attrib["mass"])
            wb.remove(fc)
        added_mass = (
            float(flex_mass_kg)
            if flex_mass_kg is not None
            else (
                removed_flex_mass if removed_flex_mass > 0.0 else FLEXCOMP_TOTAL_MASS_KG
            )
        )
        if added_mass > 0.0:
            for b in wb.findall("body"):
                if b.attrib.get("name") == "tank":
                    inert = b.find("inertial")
                    if inert is not None and "mass" in inert.attrib:
                        old_m = float(inert.attrib["mass"])
                        new_m = old_m + added_mass
                        scale = new_m / max(old_m, 1e-6)
                        inert.attrib["mass"] = f"{new_m:.6f}"
                        for attr in ("diaginertia", "fullinertia"):
                            if attr in inert.attrib:
                                vals = [
                                    float(v) * scale for v in inert.attrib[attr].split()
                                ]
                                inert.attrib[attr] = " ".join(f"{v:.6f}" for v in vals)
                    break

    for eq in list(root.findall("equality")):
        root.remove(eq)
    for kf in list(root.findall("keyframe")):
        root.remove(kf)
    dst_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst_xml, encoding="utf-8")
    return dst_xml


def unpack_sysid_vector(
    x: np.ndarray,
    arm_mass_scale: float,
    tau_bias_14: np.ndarray,
    *,
    arm_transport_delay_s: float = 0.006,
    robot_only: bool = True,
) -> tuple[SysIdParams, np.ndarray]:
    """Map 11-D SysID vector ``(fl3, dp3, ar3, vel_ff_scale, tau_bias_scale)`` into SysIdParams."""
    fl_sh, fl_el, fl_wr = np.clip(x[0:3], 0.0, 8.0)
    dp_sh, dp_el, dp_wr = np.clip(x[3:6], 0.1, 12.0)
    ar_sh = float(np.clip(x[6], *SYSID_ARMATURE_BOUNDS[0]))
    ar_el = float(np.clip(x[7], *SYSID_ARMATURE_BOUNDS[1]))
    ar_wr = float(np.clip(x[8], *SYSID_ARMATURE_BOUNDS[2]))
    vel_ff_scale = float(np.clip(x[9], 0.0, 1.5))
    tb_sc = float(np.clip(x[10], 0.0, 1.5))
    p = SysIdParams(
        controller_mode="mit_phase4",
        armature_7=(ar_sh, ar_sh, ar_sh * 0.7, ar_el, ar_el * 0.5, ar_wr, ar_wr * 0.7),
        damping_7=(dp_sh, dp_sh, dp_sh * 0.8, dp_el, dp_el * 0.6, dp_wr, dp_wr * 0.7),
        frictionloss_7=(
            fl_sh,
            fl_sh * 0.8,
            fl_sh * 0.6,
            fl_el,
            fl_el * 0.5,
            fl_wr,
            fl_wr * 0.6,
        ),
        arm_mass_scale=arm_mass_scale,
        arm_transport_delay_s=float(arm_transport_delay_s),
        vel_ff_scale=vel_ff_scale,
        use_mcap_tau_ff=True,
        robot_only=robot_only,
    )
    return p, tb_sc * tau_bias_14


def armature_regularization_penalty(x: np.ndarray) -> float:
    """Quadratic L2 prior penalty keeping reflected rotor inertia in a physical regime."""
    penalty = 0.0
    for idx, (lo, hi), ref, scale in zip(
        (6, 7, 8),
        SYSID_ARMATURE_BOUNDS,
        SYSID_ARMATURE_PRIOR,
        SYSID_ARMATURE_PRIOR_SCALE,
    ):
        val = float(np.clip(x[idx], lo, hi))
        penalty += ((val - ref) / scale) ** 2
    return SYSID_ARMATURE_REG_WEIGHT * penalty


def replay_mit_with_bias(
    ep: RealEpisode,
    b: SimBindings,
    params: SysIdParams,
    tau_bias_14: np.ndarray,
    kp_scale_7: np.ndarray | None = None,
    kd_scale_7: np.ndarray | None = None,
    free_thresh_n: float = 8.0,
    stride: int = 1,
    *,
    ft_calib: dict[str, Any] | None = None,
    ft_robot_xml: Path | None = None,
) -> dict[str, Any]:
    """Fast 500 Hz open-loop replay with per-joint residual bias & dynamics for SysID."""
    model, data = b.model, b.data
    apply_dynamics_in_place(b, params)
    mujoco.mj_resetData(model, data)

    q0 = ep.state_q[0]
    dq0 = ep.state_dq[0]
    data.qpos[b.joint_qadr] = q0
    data.qvel[b.joint_vadr] = dq0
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
    eval_t = ep.state_t[::stride]
    eval_q_real = ep.state_q[::stride][:, list(ARM_IDS)]
    eval_tau_real = ep.state_tau[::stride][:, list(ARM_IDS)]
    n_eval = len(eval_t)

    # Free-space mask from real F/T (pose-dependent gravity compensated when ft_calib is given)
    eval_q_full = ep.state_q[::stride]
    r_net_sides = {}
    for side in ("L", "R"):
        rt = ep.ft_t[side]
        rw6 = ep.ft_wrench[side]
        if ft_calib is not None and len(rt) >= 5:
            rw6_i = np.column_stack(
                [np.interp(eval_t, rt, rw6[:, k]) for k in range(6)]
            )
            ft_net_6, did_comp = compensate_real_ft_gravity(
                eval_t,
                eval_q_full,
                rw6_i,
                side,
                ft_calib,
                tare_window_s=0.5,
                apply_residual_tare=False,
                robot_xml=ft_robot_xml,
            )
            if did_comp:
                r_net_sides[side] = np.linalg.norm(ft_net_6[:, :3], axis=1)
                continue
        rw = rw6[:, :3]
        rwi = np.column_stack([np.interp(eval_t, rt, rw[:, k]) for k in range(3)])
        tm = (eval_t - eval_t[0]) <= 0.5
        if np.sum(tm) < 4:
            tm[: min(8, n_eval)] = True
        r_net_sides[side] = np.linalg.norm(rwi - np.mean(rwi[tm], axis=0), axis=1)
    free_mask = (r_net_sides["L"] < free_thresh_n) & (r_net_sides["R"] < free_thresh_n)
    if np.sum(free_mask) < 15:
        free_mask = np.ones(n_eval, dtype=bool)

    kp_14 = (ep.cmd_kp if np.all(ep.cmd_kp > 0) else PHASE4_ARM_KP).copy()
    kd_14 = (ep.cmd_kd if np.all(ep.cmd_kd > 0) else PHASE4_ARM_KD).copy()
    if kp_scale_7 is not None:
        kp_14 *= np.tile(kp_scale_7, 2)
    if kd_scale_7 is not None:
        kd_14 *= np.tile(kd_scale_7, 2)

    g_scale_14 = np.tile(np.asarray(params.gravity_ff_scale_7, dtype=np.float64), 2)
    sim_q = np.zeros((n_eval, 14), dtype=np.float64)
    sim_tau = np.zeros((n_eval, 14), dtype=np.float64)

    cmd_idx = 0
    n_cmd = len(ep.cmd_t)
    st_idx = 0
    n_st = len(ep.state_t)
    gc_idx = {"L": 0, "R": 0}
    grip_target = {
        s: float(ep.grip_state_pos[s][0]) if len(ep.grip_state_pos[s]) else 0.05
        for s in ("L", "R")
    }
    non_arm_items = list(b.non_arm_act_id.items())
    t_sim = float(eval_t[0])
    arm_qadr = b.arm_qadr
    arm_vadr = b.arm_vadr
    arm_act = b.arm_act_id
    cmd_delay_s = max(0.0, float(getattr(params, "arm_transport_delay_s", 0.0)))
    grip_src_t = {
        s: ep.grip_cmd_t[s] if len(ep.grip_cmd_t[s]) > 0 else ep.grip_state_t[s]
        for s in ("L", "R")
    }
    grip_src_p = {
        s: ep.grip_cmd_pos[s] if len(ep.grip_cmd_t[s]) > 0 else ep.grip_state_pos[s]
        for s in ("L", "R")
    }

    for i_ev in range(n_eval):
        target_t = float(eval_t[i_ev])
        while t_sim + 0.5 * dt < target_t:
            t_cmd = t_sim - cmd_delay_s
            while cmd_idx + 1 < n_cmd and ep.cmd_t[cmd_idx + 1] <= t_cmd:
                cmd_idx += 1
            # Replay non-arm joints (lifter, waist, head) smoothly instead of freezing at t=0
            if non_arm_items and n_st > 0:
                while st_idx + 1 < n_st and ep.state_t[st_idx + 1] <= t_sim:
                    st_idx += 1
                if st_idx + 1 < n_st and ep.state_t[st_idx + 1] > ep.state_t[st_idx]:
                    alpha = float(
                        np.clip(
                            (t_sim - ep.state_t[st_idx])
                            / (ep.state_t[st_idx + 1] - ep.state_t[st_idx]),
                            0.0,
                            1.0,
                        )
                    )
                    q_st_now = (1.0 - alpha) * ep.state_q[st_idx] + alpha * ep.state_q[
                        st_idx + 1
                    ]
                else:
                    q_st_now = ep.state_q[st_idx]
                for jid, aid in non_arm_items:
                    data.ctrl[aid] = float(q_st_now[jid])
            # Replay gripper commands (falling back to recorded gripper state if cmd topic absent)
            for side in ("L", "R"):
                gct = grip_src_t[side]
                while gc_idx[side] < len(gct) and gct[gc_idx[side]] <= t_sim:
                    grip_target[side] = float(grip_src_p[side][gc_idx[side]])
                    gc_idx[side] += 1
                qf = map_real_grip_to_finger_q(
                    grip_target[side], b.finger_open, b.finger_closed
                )
                data.ctrl[b.finger_act[side][0]] = qf
                data.ctrl[b.finger_act[side][1]] = qf
            mujoco.mj_step1(model, data)
            q = data.qpos[arm_qadr]
            dq = data.qvel[arm_vadr]
            if params.use_mcap_tau_ff:
                tau_ff = ep.cmd_tau[cmd_idx]
            else:
                tau_ff = g_scale_14 * data.qfrc_bias[arm_vadr]
            tau = (
                kp_14 * (ep.cmd_q[cmd_idx] - q)
                + kd_14 * (params.vel_ff_scale * ep.cmd_dq[cmd_idx] - dq)
                + tau_ff
                + tau_bias_14
            )
            data.ctrl[arm_act] = np.clip(
                tau, -PHASE4_ARM_TORQUE_LIMIT, PHASE4_ARM_TORQUE_LIMIT
            )
            mujoco.mj_step2(model, data)
            t_sim += dt

        sim_q[i_ev] = data.qpos[arm_qadr]
        sim_tau[i_ev] = data.ctrl[arm_act]

    q_err = np.abs(sim_q - eval_q_real)
    tau_err = np.abs(sim_tau - eval_tau_real)
    return {
        "episode": ep.name,
        "free_frames": int(np.sum(free_mask)),
        "q_err_free_p50_rad": float(np.median(q_err[free_mask])),
        "q_err_free_p95_rad": float(np.percentile(q_err[free_mask], 95)),
        "q_err_all_p95_rad": float(np.percentile(q_err, 95)),
        "tau_err_free_p50_nm": float(np.median(tau_err[free_mask])),
        "tau_err_free_p95_nm": float(np.percentile(tau_err[free_mask], 95)),
        "per_joint_free_p95": {
            REAL_JOINT_NAMES[ARM_IDS[k]]: float(np.percentile(q_err[free_mask, k], 95))
            for k in range(14)
        },
        "sim_q": sim_q,
        "eval_q_real": eval_q_real,
        "sim_tau": sim_tau,
        "eval_tau_real": eval_tau_real,
        "eval_t": eval_t,
        "free_mask": free_mask,
    }


def fit_actuator_sysid(
    cal_eps: list[RealEpisode], blind_eps: list[RealEpisode]
) -> dict[str, Any]:
    """Compare SysID subsets S0..S3 on 6 cal episodes and evaluate blind on 2 held-out episodes."""
    # Step 1: Identify exact real-to-sim gravity mass scaling + residual bias from free-space static frames
    p_base = SysIdParams(
        controller_mode="mit_phase4",
        armature_7=(0.015,) * 7,
        damping_7=(0.8,) * 7,
        frictionloss_7=(0.02,) * 7,
        arm_mass_scale=1.0,
        use_mcap_tau_ff=False,
        robot_only=True,
    )
    b_base = build_real2sim_model(p_base)

    # Collect free-space (|dF_ft| < 6 N) static/slow frames across all 6 cal episodes to measure real vs sim gravity & bias
    sim_g_list, real_qerr_tau_list, cmd_tau_list, real_tau_list = [], [], [], []
    for ep in cal_eps:
        rt_l, rw_l = ep.ft_t["L"], ep.ft_wrench["L"][:, :3]
        rt_r, rw_r = ep.ft_t["R"], ep.ft_wrench["R"][:, :3]
        fl = np.column_stack(
            [np.interp(ep.state_t, rt_l, rw_l[:, k]) for k in range(3)]
        )
        fr = np.column_stack(
            [np.interp(ep.state_t, rt_r, rw_r[:, k]) for k in range(3)]
        )
        tm = ep.state_t <= 0.5
        fn_l = np.linalg.norm(fl - np.mean(fl[tm], axis=0), axis=1)
        fn_r = np.linalg.norm(fr - np.mean(fr[tm], axis=0), axis=1)
        free_idx = np.where((fn_l < 6.0) & (fn_r < 6.0))[0]
        if len(free_idx) > 60:
            free_idx = free_idx[np.linspace(0, len(free_idx) - 1, 60, dtype=int)]
        for i in free_idx:
            b_base.data.qpos[b_base.joint_qadr] = ep.state_q[i]
            b_base.data.qvel[:] = 0.0
            mujoco.mj_forward(b_base.model, b_base.data)
            sg = b_base.data.qfrc_bias[b_base.arm_vadr].copy()
            c_idx = int(np.argmin(np.abs(ep.cmd_t - ep.state_t[i])))
            # Effective torque commanded by real MIT at q_real:
            tau_mit_real = (
                ep.cmd_kp * (ep.cmd_q[c_idx] - ep.state_q[i, list(ARM_IDS)])
                + ep.cmd_kd * (ep.cmd_dq[c_idx] - ep.state_dq[i, list(ARM_IDS)])
                + ep.cmd_tau[c_idx]
            )
            sim_g_list.append(sg)
            real_qerr_tau_list.append(tau_mit_real)
            cmd_tau_list.append(ep.cmd_tau[c_idx].copy())
            real_tau_list.append(ep.state_tau[i, list(ARM_IDS)].copy())

    SG = np.asarray(sim_g_list)  # (N, 14)
    TAU_MIT = np.asarray(real_qerr_tau_list)  # (N, 14)
    TAU_REAL = np.asarray(real_tau_list)  # (N, 14)

    # Fit per-joint gravity scale & constant torque offset: TAU_MIT ≈ alpha_j * SG + bias_j
    # Wait: in sim, if arm links have mass scaled by M_scale, then gravity torque is M_scale * SG.
    # For real robot with raw cmd_tau, residual unmodeled gravity + friction bias is (TAU_MIT - M_scale * SG).
    # Solve global arm_mass_scale from major gravity joints (sh_pit, elb_rol, wr_pit)
    grav_cols = [0, 3, 5, 7, 10, 12]
    sg_flat = SG[:, grav_cols].ravel()
    tm_flat = TAU_MIT[:, grav_cols].ravel()
    tr_flat = TAU_REAL[:, grav_cols].ravel()
    arm_mass_scale_mit = float(
        np.dot(sg_flat, tm_flat) / (np.dot(sg_flat, sg_flat) + 1e-6)
    )
    arm_mass_scale_meas = float(
        np.dot(sg_flat, tr_flat) / (np.dot(sg_flat, sg_flat) + 1e-6)
    )
    # Clamp to physically sensible [1.0, 1.40]
    arm_mass_scale = float(np.clip(arm_mass_scale_mit, 1.0, 1.40))
    print(
        f"[SysID] Identified arm_mass_scale: from_mit={arm_mass_scale_mit:.3f}, from_meas_tau={arm_mass_scale_meas:.3f} -> using {arm_mass_scale:.3f}"
    )

    # Now build S2 model with calibrated arm_mass_scale and raw MCAP cmd_tau
    p_s2 = SysIdParams(
        controller_mode="mit_phase4",
        armature_7=(0.015,) * 7,
        damping_7=(0.8,) * 7,
        frictionloss_7=(0.02,) * 7,
        arm_mass_scale=arm_mass_scale,
        use_mcap_tau_ff=True,
        robot_only=True,
    )
    b_s2 = build_real2sim_model(p_s2)

    # Fit per-joint residual static torque bias (models cable harness / calibration offset between L/R arms)
    # Using mean(cmd_tau_applied - M_scale * SG) vs mean(TAU_MIT - M_scale * SG)
    # Actually tau_bias_14 = mean(M_scale * SG - TAU_MIT) so that at q_real, net torque = 0!
    tau_bias_14 = np.median(arm_mass_scale * SG - TAU_MIT, axis=0)
    tau_bias_14 = np.clip(tau_bias_14, -6.0, 6.0)
    print(
        "[SysID] Fitted per-joint residual static torque bias (Nm):",
        np.round(tau_bias_14, 2).tolist(),
    )

    # Step 2: Optimize (frictionloss_7, damping_7, armature_7, vel_ff_scale, tau_bias_scale) on cal_eps.
    # Low-dimensional physical parameterization + L2 armature prior prevents boundary saturation.
    def unpack_x(x: np.ndarray) -> tuple[SysIdParams, np.ndarray]:
        return unpack_sysid_vector(x, arm_mass_scale, tau_bias_14)

    # Use 3 representative cal episodes (003, 005, 007) during optimization, then validate on ALL 6 cal + 2 blind!
    opt_eps = [cal_eps[0], cal_eps[2], cal_eps[4]]

    def obj(x: np.ndarray) -> float:
        p, tb = unpack_x(x)
        losses = []
        for ep in opt_eps:
            r = replay_mit_with_bias(ep, b_s2, p, tb, stride=3)
            losses.append(
                r["q_err_free_p95_rad"]
                + 0.5 * r["q_err_free_p50_rad"]
                + 0.002 * r["tau_err_free_p50_nm"]
            )
        return float(np.mean(losses)) + armature_regularization_penalty(x)

    x0 = np.array(
        [2.5, 2.5, 1.2, 1.5, 1.2, 0.8, 0.12, 0.08, 0.03, 1.0, 1.0], dtype=np.float64
    )
    print(
        "[SysID] Running Powell optimization on 3 cal episodes (11 physical params)..."
    )
    res_opt = minimize(
        obj,
        x0,
        method="Powell",
        options={"maxiter": 4, "maxfev": 65, "xtol": 0.05, "ftol": 0.001},
    )
    p_s3, tb_s3 = unpack_x(res_opt.x)
    print(
        f"[SysID] Done: loss {obj(x0):.4f} -> {res_opt.fun:.4f} (nfev={res_opt.nfev})"
    )
    print(f"  frictionloss_7 = {[round(v, 2) for v in p_s3.frictionloss_7]}")
    print(f"  damping_7      = {[round(v, 2) for v in p_s3.damping_7]}")
    print(f"  armature_7     = {[round(v, 3) for v in p_s3.armature_7]}")
    print(f"  vel_ff_scale   = {p_s3.vel_ff_scale:.3f}")

    # Evaluate S0, S1, S2, S3 across ALL 6 cal + 2 blind episodes at full stride=1
    p_s0 = SysIdParams(controller_mode="xml_default", robot_only=True)
    b_s0 = build_real2sim_model(p_s0)

    p_s1 = SysIdParams(
        controller_mode="mit_phase4",
        armature_7=(0.015,) * 7,
        damping_7=(0.8,) * 7,
        frictionloss_7=(0.02,) * 7,
        arm_mass_scale=1.0,
        use_mcap_tau_ff=False,
        robot_only=True,
    )
    b_s1 = build_real2sim_model(p_s1)

    suites = {
        "S0_xml_default": (p_s0, b_s0, np.zeros(14), False),
        "S1_mit_ideal": (p_s1, b_s1, np.zeros(14), True),
        "S2_mit_mass_bias": (p_s2, b_s2, tau_bias_14, True),
        "S3_mit_full_sysid": (p_s3, b_s2, tb_s3, True),
    }

    eval_table: dict[str, Any] = {}
    for sname, (sp, sb, stb, is_mit) in suites.items():
        cal_res, blind_res = [], []
        for grp_name, grp_eps, dst in (
            ("cal", cal_eps, cal_res),
            ("blind", blind_eps, blind_res),
        ):
            for ep in grp_eps:
                if is_mit:
                    r = replay_mit_with_bias(ep, sb, sp, stb, stride=1)
                else:
                    r = replay_episode_open_loop(ep, sp, sb)
                dst.append(
                    {
                        k: v
                        for k, v in r.items()
                        if k
                        not in (
                            "sim_q",
                            "eval_q_real",
                            "sim_tau",
                            "eval_tau_real",
                            "eval_t",
                            "free_mask",
                        )
                    }
                )
        eval_table[sname] = {
            "cal_free_q_p50_mean": float(
                np.mean([r["q_err_free_p50_rad"] for r in cal_res])
            ),
            "cal_free_q_p95_mean": float(
                np.mean([r["q_err_free_p95_rad"] for r in cal_res])
            ),
            "blind_free_q_p50_mean": float(
                np.mean([r["q_err_free_p50_rad"] for r in blind_res])
            ),
            "blind_free_q_p95_mean": float(
                np.mean([r["q_err_free_p95_rad"] for r in blind_res])
            ),
            "blind_tau_p50_mean": float(
                np.mean([r["tau_err_free_p50_nm"] for r in blind_res])
            ),
            "cal": cal_res,
            "blind": blind_res,
        }
        print(
            f"  [{sname:18s}] cal free_q p50={eval_table[sname]['cal_free_q_p50_mean']:.4f} p95={eval_table[sname]['cal_free_q_p95_mean']:.4f} | "
            f"BLIND free_q p50={eval_table[sname]['blind_free_q_p50_mean']:.4f} p95={eval_table[sname]['blind_free_q_p95_mean']:.4f} rad | "
            f"BLIND tau_p50={eval_table[sname]['blind_tau_p50_mean']:.2f} Nm"
        )

    return {
        "arm_mass_scale": arm_mass_scale,
        "tau_bias_14": tau_bias_14.tolist(),
        "s3_params": p_s3.to_dict(),
        "s3_tau_bias_14": tb_s3.tolist(),
        "eval_table": eval_table,
    }


def estimate_real_tank_pose_from_contact_cloud(
    cal_eps: list[RealEpisode], b_robot: SimBindings
) -> dict[str, Any]:
    """Compute exact 3D TCP contact cloud in base_link frame across all 6 cal episodes where |dF_ft| > 15 N."""
    model, data = b_robot.model, b_robot.data
    pts_l, pts_r, forces_l, forces_r = [], [], [], []
    for ep in cal_eps:
        rt_l, rw_l = ep.ft_t["L"], ep.ft_wrench["L"][:, :3]
        rt_r, rw_r = ep.ft_t["R"], ep.ft_wrench["R"][:, :3]
        fl = np.column_stack(
            [np.interp(ep.state_t, rt_l, rw_l[:, k]) for k in range(3)]
        )
        fr = np.column_stack(
            [np.interp(ep.state_t, rt_r, rw_r[:, k]) for k in range(3)]
        )
        tm = ep.state_t <= 0.5
        fn_l = np.linalg.norm(fl - np.mean(fl[tm], axis=0), axis=1)
        fn_r = np.linalg.norm(fr - np.mean(fr[tm], axis=0), axis=1)
        for i in range(0, len(ep.state_t), 3):
            if fn_l[i] < 15.0 and fn_r[i] < 15.0:
                continue
            data.qpos[b_robot.joint_qadr] = ep.state_q[i]
            data.qpos[b_robot.base_qadr[0]] = 0.0
            data.qpos[b_robot.base_qadr[1]] = 0.0
            data.qpos[b_robot.base_qadr[2]] = 0.0
            mujoco.mj_kinematics(model, data)
            if fn_l[i] >= 15.0:
                pts_l.append(data.site_xpos[b_robot.tcp_site_id["L"]].copy())
                forces_l.append(float(fn_l[i]))
            if fn_r[i] >= 15.0:
                pts_r.append(data.site_xpos[b_robot.tcp_site_id["R"]].copy())
                forces_r.append(float(fn_r[i]))

    pl = np.asarray(pts_l) if pts_l else np.zeros((0, 3))
    pr = np.asarray(pts_r) if pts_r else np.zeros((0, 3))
    all_pts = np.vstack([p for p in (pl, pr) if len(p)])
    # In tank_deflash_latest_gripper.xml, tank is centered at x=0.94, y=0.0, z_top≈0.96
    # So the robot standing offset base_x_in_sim ≈ 0.94 - mean(contact_x) (or closer: tank front seam is ~0.50-0.65 in base_link!)
    stats = {
        "n_pts_L": len(pl),
        "n_pts_R": len(pr),
        "contact_x_range_m": [
            round(float(np.percentile(all_pts[:, 0], 5)), 3),
            round(float(np.percentile(all_pts[:, 0], 95)), 3),
        ],
        "contact_y_range_m": [
            round(float(np.percentile(all_pts[:, 1], 5)), 3),
            round(float(np.percentile(all_pts[:, 1], 95)), 3),
        ],
        "contact_z_range_m": [
            round(float(np.percentile(all_pts[:, 2], 5)), 3),
            round(float(np.percentile(all_pts[:, 2], 95)), 3),
        ],
        "contact_mean_xyz_m": [round(float(v), 3) for v in np.mean(all_pts, axis=0)],
        "L_mean_xyz_m": [round(float(v), 3) for v in np.mean(pl, axis=0)]
        if len(pl)
        else None,
        "R_mean_xyz_m": [round(float(v), 3) for v in np.mean(pr, axis=0)]
        if len(pr)
        else None,
    }
    print(
        "\n=== REAL 3D TANK CONTACT CLOUD (base_link frame, |dF_ft|>=15N across 6 cal eps) ==="
    )
    print(json.dumps(stats, indent=2))
    return stats


def calibrate_cameras_and_render(
    cal_ep: RealEpisode,
    blind_ep: RealEpisode,
    undist: StereoLeftUndistorter,
    contact_stats: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Calibrate head_cam & L/R_wrist_cam extrinsics/FOV + robot base_x against real frames, verify blind on ep001."""
    import cv2

    # Estimate base_x from contact cloud: in XML, tank front-center working seam is near x=0.72..0.85,
    # while real contact_mean_x is contact_stats["contact_mean_xyz_m"][0].
    # Let's optimize (head_pitch_deg, head_yaw_deg, head_roll_deg, base_x, base_y) on cal_ep (ep007),
    # and independently optimize L_wrist_cam / R_wrist_cam (fovy, dx, dy, dz, drx, dry, drz) on cal_ep!
    assert cal_ep.cam_h264 is not None and blind_ep.cam_h264 is not None

    # Pre-extract real frames at 2 timestamps from cal_ep (t=10s, t=35s) and 1 timestamp from blind_ep (t=12s)
    def _prep_real(ep: RealEpisode, t_s: float) -> dict[str, Any]:
        s_idx = int(np.argmin(np.abs(ep.state_t - t_s)))
        q20 = ep.state_q[s_idx]
        gl = float(
            ep.grip_state_pos["L"][np.argmin(np.abs(ep.grip_state_t["L"] - t_s))]
        )
        gr = float(
            ep.grip_state_pos["R"][np.argmin(np.abs(ep.grip_state_t["R"] - t_s))]
        )
        imgs = {}
        edges = {}
        for cam, (rw, rh) in (
            ("head_cam", (640, 360)),
            ("L_wrist_cam", (320, 240)),
            ("R_wrist_cam", (320, 240)),
        ):
            ci = int(np.argmin(np.abs(ep.cam_t[cam] - t_s)))
            raw = decode_h264_rgb(ep.cam_h264[cam][ci])
            if cam == "head_cam":
                raw = undist.undistort(raw)
            img = cv2.resize(raw, (rw, rh), interpolation=cv2.INTER_AREA)
            imgs[cam] = img
            g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            e = cv2.Canny(g, 55, 130)
            b = cv2.GaussianBlur(e.astype(np.float32), (11, 11), 3.0)
            # For head_cam, focus alignment on lower 65% (workstation + arms + tank, ignore background people!)
            if cam == "head_cam":
                b[: int(rh * 0.35), :] = 0.0
            edges[cam] = b / (float(np.linalg.norm(b)) + 1e-6)
        return {"t": t_s, "q20": q20, "gl": gl, "gr": gr, "imgs": imgs, "edges": edges}

    cal_frame = _prep_real(cal_ep, 15.0)
    blind_frame = _prep_real(blind_ep, 12.0)

    # Compile ONE full scene model and mutate cam_pos / cam_quat / cam_fovy / base_qpos IN PLACE -> blazing fast!
    b_scene = build_real2sim_model(
        SysIdParams(controller_mode="xml_default", robot_only=False)
    )
    model, data = b_scene.model, b_scene.data

    head_cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
    lw_cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "L_wrist_cam")
    rw_cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "R_wrist_cam")

    orig_pos = {cid: model.cam_pos[cid].copy() for cid in (head_cid, lw_cid, rw_cid)}
    orig_quat = {cid: model.cam_quat[cid].copy() for cid in (head_cid, lw_cid, rw_cid)}
    orig_fovy = {cid: float(model.cam_fovy[cid]) for cid in (head_cid, lw_cid, rw_cid)}

    rend_head = mujoco.Renderer(model, height=360, width=640)
    rend_wrist = mujoco.Renderer(model, height=240, width=320)

    def _rot_quat(
        q_orig: np.ndarray, rx_d: float, ry_d: float, rz_d: float
    ) -> np.ndarray:
        rx, ry, rz = np.deg2rad([rx_d, ry_d, rz_d])
        cx, sx = np.cos(rx * 0.5), np.sin(rx * 0.5)
        cy, sy = np.cos(ry * 0.5), np.sin(ry * 0.5)
        cz, sz = np.cos(rz * 0.5), np.sin(rz * 0.5)
        dq = np.array(
            [
                cx * cy * cz - sx * sy * sz,
                sx * cy * cz + cx * sy * sz,
                cx * sy * cz - sx * cy * sz,
                cx * cy * sz + sx * sy * cz,
            ]
        )
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, q_orig, dq)
        return out

    def _eval_cam(
        frame: dict[str, Any],
        cam: str,
        cid: int,
        rend: mujoco.Renderer,
        base_xy: tuple[float, float],
    ) -> tuple[float, np.ndarray]:
        mujoco.mj_resetData(model, data)
        data.qpos[b_scene.joint_qadr] = frame["q20"]
        data.qpos[b_scene.base_qadr[0]] = base_xy[0]
        data.qpos[b_scene.base_qadr[1]] = base_xy[1]
        data.qpos[b_scene.base_qadr[2]] = 0.0
        for side, gm in (("L", frame["gl"]), ("R", frame["gr"])):
            qf = map_real_grip_to_finger_q(
                gm, b_scene.finger_open, b_scene.finger_closed
            )
            data.qpos[b_scene.finger_qadr[side][0]] = qf
            data.qpos[b_scene.finger_qadr[side][1]] = qf
        mujoco.mj_forward(model, data)
        rend.update_scene(data, camera=cam)
        sim_rgb = rend.render()
        g = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2GRAY)
        e = cv2.Canny(g, 55, 130)
        b_e = cv2.GaussianBlur(e.astype(np.float32), (11, 11), 3.0)
        if cam == "head_cam":
            b_e[: int(360 * 0.35), :] = 0.0
        b_e /= float(np.linalg.norm(b_e)) + 1e-6
        score = float(np.sum(b_e * frame["edges"][cam]))
        return score, sim_rgb

    # 1. Measure baseline scores on blind_frame
    base_scores = {}
    base_renders = {}
    for cam, cid, rend in (
        ("head_cam", head_cid, rend_head),
        ("L_wrist_cam", lw_cid, rend_wrist),
        ("R_wrist_cam", rw_cid, rend_wrist),
    ):
        sc, img = _eval_cam(blind_frame, cam, cid, rend, (0.0, 0.0))
        base_scores[cam] = sc
        base_renders[cam] = img

    # 2. Optimize head_cam (fovy fixed to exact undistorted stereo_params 82.5 deg; tune rx, ry, rz, base_x, base_y)
    model.cam_fovy[head_cid] = undist.full_fovy_deg

    def head_obj(v: np.ndarray) -> float:
        rx, ry, rz, bx, by = v
        if (
            abs(rx) > 25
            or abs(ry) > 15
            or abs(rz) > 15
            or abs(bx) > 0.55
            or abs(by) > 0.30
        ):
            return 1.0
        model.cam_quat[head_cid] = _rot_quat(orig_quat[head_cid], rx, ry, rz)
        sc, _ = _eval_cam(
            cal_frame, "head_cam", head_cid, rend_head, (float(bx), float(by))
        )
        return -sc

    # Coarse grid search over head pitch (rx) & base_x first (avoids local minima!)
    best_h = (1.0, np.array([0.0, 0.0, 0.0, 0.25, 0.0]))
    for rx in (-16.0, -10.0, -4.0, 2.0, 8.0, 14.0):
        for bx in (0.0, 0.18, 0.32, 0.42):
            val = head_obj(np.array([rx, 0.0, 0.0, bx, 0.0]))
            if val < best_h[0]:
                best_h = (val, np.array([rx, 0.0, 0.0, bx, 0.0]))
    res_h = minimize(
        head_obj,
        best_h[1],
        method="Nelder-Mead",
        options={"maxfev": 60, "xatol": 0.4, "fatol": 0.002},
    )
    h_rx, h_ry, h_rz, opt_bx, opt_by = [float(x) for x in res_h.x]
    model.cam_quat[head_cid] = _rot_quat(orig_quat[head_cid], h_rx, h_ry, h_rz)

    # 3. Optimize L_wrist_cam & R_wrist_cam (fovy, dx, dy, dz, rx, ry, rz) on cal_frame
    wrist_opt = {}
    for cam, cid in (("L_wrist_cam", lw_cid), ("R_wrist_cam", rw_cid)):

        def w_obj(v: np.ndarray) -> float:
            fovy, dx, dy, dz, rx, ry, rz = v
            if (
                not (45.0 <= fovy <= 82.0)
                or max(abs(dx), abs(dy), abs(dz)) > 0.045
                or max(abs(rx), abs(ry), abs(rz)) > 15.0
            ):
                return 1.0
            model.cam_fovy[cid] = float(fovy)
            model.cam_pos[cid] = orig_pos[cid] + np.array([dx, dy, dz])
            model.cam_quat[cid] = _rot_quat(orig_quat[cid], rx, ry, rz)
            sc, _ = _eval_cam(cal_frame, cam, cid, rend_wrist, (opt_bx, opt_by))
            return -sc

        # Coarse grid over fovy & lateral shift dy (the exact shift we saw visually!)
        best_w = (1.0, np.array([orig_fovy[cid], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        for fv in (54.0, 62.8, 70.0):
            for dy in (-0.020, -0.010, 0.0, 0.010, 0.020):
                for rx in (-6.0, 0.0, 6.0):
                    cand = np.array([fv, 0.0, dy, 0.0, rx, 0.0, 0.0])
                    val = w_obj(cand)
                    if val < best_w[0]:
                        best_w = (val, cand)
        res_w = minimize(
            w_obj,
            best_w[1],
            method="Nelder-Mead",
            options={"maxfev": 75, "xatol": 0.002, "fatol": 0.002},
        )
        w_fovy, dx, dy, dz, rx, ry, rz = [float(x) for x in res_w.x]
        model.cam_fovy[cid] = w_fovy
        model.cam_pos[cid] = orig_pos[cid] + np.array([dx, dy, dz])
        model.cam_quat[cid] = _rot_quat(orig_quat[cid], rx, ry, rz)
        wrist_opt[cam] = {
            "fovy": round(w_fovy, 2),
            "pos_delta_mm": [
                round(dx * 1000, 1),
                round(dy * 1000, 1),
                round(dz * 1000, 1),
            ],
            "rpy_delta_deg": [round(rx, 2), round(ry, 2), round(rz, 2)],
        }

    # 4. Evaluate AFTER calibration on HELD-OUT BLIND frame (ep001) + estimate pixel shift via phase correlation!
    after_scores = {}
    after_renders = {}
    px_shift_before = {}
    px_shift_after = {}
    for cam, cid, rend in (
        ("head_cam", head_cid, rend_head),
        ("L_wrist_cam", lw_cid, rend_wrist),
        ("R_wrist_cam", rw_cid, rend_wrist),
    ):
        sc, img = _eval_cam(blind_frame, cam, cid, rend, (opt_bx, opt_by))
        after_scores[cam] = sc
        after_renders[cam] = img
        # Estimate residual translation (px) between real and sim edge maps via OpenCV phaseCorrelate
        r_gray = cv2.cvtColor(blind_frame["imgs"][cam], cv2.COLOR_RGB2GRAY)
        r_e = cv2.GaussianBlur(
            cv2.Canny(r_gray, 55, 130).astype(np.float32), (9, 9), 2.5
        )
        for tag, sim_img, dst in (
            ("bef", base_renders[cam], px_shift_before),
            ("aft", img, px_shift_after),
        ):
            s_gray = cv2.cvtColor(sim_img, cv2.COLOR_RGB2GRAY)
            s_e = cv2.GaussianBlur(
                cv2.Canny(s_gray, 55, 130).astype(np.float32), (9, 9), 2.5
            )
            if cam == "head_cam":
                r_use, s_use = r_e[int(360 * 0.35) :, :], s_e[int(360 * 0.35) :, :]
            else:
                r_use, s_use = r_e, s_e
            (sx, sy), resp = cv2.phaseCorrelate(r_use, s_use)
            # Scale wrist shift to native 640x480 (x2 from 320x240)
            scale = 2.0 if "wrist" in cam else 2.0
            dst[cam] = {
                "shift_norm_px": round(float(math.hypot(sx, sy) * scale), 1),
                "dx_px": round(float(sx * scale), 1),
                "dy_px": round(float(sy * scale), 1),
                "resp": round(float(resp), 3),
            }

    # 5. Render clean Before-vs-After Visual Alignment Sheet on blind ep001
    def _blend_edges(real_rgb: np.ndarray, sim_rgb: np.ndarray) -> np.ndarray:
        blend = (
            0.55 * real_rgb.astype(np.float32) + 0.45 * sim_rgb.astype(np.float32)
        ).astype(np.uint8)
        e = cv2.Canny(cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2GRAY), 55, 130)
        blend[e > 0] = np.array([0, 255, 220], dtype=np.uint8)
        return blend

    tile_w, tile_h = 400, 270
    pad, hdr_h = 10, 34
    canvas = Image.new(
        "RGB", (3 * tile_w + 4 * pad + 150, 3 * (tile_h + hdr_h) + pad), (18, 20, 24)
    )
    draw = ImageDraw.Draw(canvas)
    for row_i, cam in enumerate(("head_cam", "L_wrist_cam", "R_wrist_cam")):
        y0 = pad + row_i * (tile_h + hdr_h)
        draw.text(
            (10, y0 + hdr_h + tile_h // 2 - 12),
            f"{cam}\n(blind ep001)",
            fill=(230, 235, 245),
        )
        panels = [
            ("Real MCAP frame", blind_frame["imgs"][cam]),
            (
                f"BEFORE (edge={base_scores[cam]:.3f}, shift={px_shift_before[cam]['shift_norm_px']:.1f}px)",
                _blend_edges(blind_frame["imgs"][cam], base_renders[cam]),
            ),
            (
                f"AFTER SysID (edge={after_scores[cam]:.3f}, shift={px_shift_after[cam]['shift_norm_px']:.1f}px)",
                _blend_edges(blind_frame["imgs"][cam], after_renders[cam]),
            ),
        ]
        for col_i, (lbl, arr) in enumerate(panels):
            x0 = 150 + pad + col_i * (tile_w + pad)
            im = Image.fromarray(arr).resize(
                (tile_w, tile_h), Image.Resampling.BILINEAR
            )
            canvas.paste(im, (x0, y0 + hdr_h))
            draw.text((x0 + 4, y0 + 10), lbl, fill=(205, 225, 255))

    sheet_path = ARTIFACT_DIR / "real2sim_visual_overlay_calibrated.png"
    canvas.save(sheet_path, quality=92)
    rend_head.close()
    rend_wrist.close()

    res = {
        "head_cam_opt": {
            "fovy": round(undist.full_fovy_deg, 2),
            "rpy_delta_deg": [round(h_rx, 2), round(h_ry, 2), round(h_rz, 2)],
            "base_xy_m": [round(opt_bx, 3), round(opt_by, 3)],
        },
        "wrist_cam_opt": wrist_opt,
        "blind_edge_overlap_before": {k: round(v, 4) for k, v in base_scores.items()},
        "blind_edge_overlap_after": {k: round(v, 4) for k, v in after_scores.items()},
        "blind_phase_shift_before_px": px_shift_before,
        "blind_phase_shift_after_px": px_shift_after,
        "sheet_path": str(sheet_path),
    }
    print(
        "\n=== CAMERA & WORKSTATION ALIGNMENT (calibrated on ep007, blind-tested on ep001) ==="
    )
    print(json.dumps(res, indent=2))
    return res


def main() -> None:
    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    mcaps = sorted(DEFAULT_MCAP_DIR.glob("*.mcap"))
    # Load video bytes ONLY for ep001 (blind) and ep007 (cal) to keep memory small
    eps = [
        load_real_episode(p, load_video_bytes=(i in (0, 6)))
        for i, p in enumerate(mcaps)
    ]
    blind_eps = eps[:2]  # 001, 002
    cal_eps = eps[2:]  # 003..008

    # 1A. Actuator & Harmonic-Drive SysID (S0..S3)
    print("=== EXPERIMENT 1A: ACTUATOR & HARMONIC-DRIVE SYSID (6 cal, 2 blind) ===")
    sysid_res = fit_actuator_sysid(cal_eps, blind_eps)

    # 1B. Real 3D Contact Cloud -> Tank Pose Discovery
    b_rob = build_real2sim_model(
        SysIdParams(controller_mode="xml_default", robot_only=True)
    )
    contact_stats = estimate_real_tank_pose_from_contact_cloud(cal_eps, b_rob)

    # 1C. 3-Camera Extrinsic & FOV Calibration (cal on ep007, blind on ep001)
    undist = StereoLeftUndistorter.from_json(DEFAULT_STEREO_CALIB_PATH)
    cam_res = calibrate_cameras_and_render(
        eps[6], eps[0], undist, contact_stats, DEFAULT_OUT_DIR
    )

    # Save unified Stage-1 calibrated parameter JSON
    full_out = {
        "actuator_sysid": sysid_res,
        "contact_cloud": contact_stats,
        "camera_calib": cam_res,
    }
    out_json = DEFAULT_OUT_DIR / "stage1_sysid_results.json"
    out_json.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    # Also save clean calibrated profile into repo real2sim/calib/
    calib_profile = {
        "arm_mass_scale": sysid_res["arm_mass_scale"],
        "s3_params": sysid_res["s3_params"],
        "s3_tau_bias_14": sysid_res["s3_tau_bias_14"],
        "head_cam_opt": cam_res["head_cam_opt"],
        "wrist_cam_opt": cam_res["wrist_cam_opt"],
        "contact_cloud_base_link": contact_stats,
    }
    (
        Path(__file__).resolve().parent / "calib" / "real2sim_6214_calibrated.json"
    ).write_text(json.dumps(calib_profile, indent=2), encoding="utf-8")
    print(f"\nSaved full Stage-1 SysID report to {out_json}")


if __name__ == "__main__":
    main()
