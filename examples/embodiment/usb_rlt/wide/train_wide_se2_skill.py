# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Train strictly SE(2)-invariant tool-frame WristSE2Actor for wide tabletop P4 & P7.

Imports ``WristSE2Actor``, ``extract_se2_tool_proprio``, ``render_wrist_hires_128``,
``tool_action_to_dq``, ``step_tool_frame_action``, and ``RobotOnlyKinematics`` verbatim
from ``wide_se2_local_skill.py`` for zero train/eval skew.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from pathlib import Path

for p in [
    str(Path(__file__).resolve().parent),
    "/root/v12b_usb_cycle_v1/runtime",
    "/tmp/wide_control_dev",
    "/tmp/wide_perception_dev",
    "/vla-cd/jy/v12b_usb_cycle_v1/holder_v2_rlt/code",
    "/vla-cd/jy/v12b_usb_cycle_v1/clean_rel256_phase12_v1/code",
    "/vla-cd/jy/v12b_usb_cycle_v1/clean_rel256_phase13_v1/code",
    "/vla-cd/jy/v12b_usb_cycle_v1/clean_rel256_phase13_v1/dependencies",
    "/vla-cd/jy/v12b_usb_cycle_v1/clean_rel256_phase13_v1/rlinf",
    "/vla-cd/jy/v12b_usb_cycle_v1",
    "/vla-cd/jy/v12b_usb_cycle_v1/approach_audit_v1",
    "/vla-cd/jy/v12b_usb_cycle_v1/revisions/teacher_axis_return_v1",
    "/root/v12b_usb_cycle_v1/base_code/scripts",
    "/root/v12b_usb_cycle_v1/base_code/src",
]:
    if p not in sys.path:
        sys.path.insert(0, p)

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from policy_executor import PolicyExecutor
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

from wide_coarse_transit import RobotOnlyKinematics
from wide_se2_local_skill import (
    SE2_PROPRIO_DIM,
    WristSE2Actor,
    close_wrist_hires_renderer,
    extract_se2_tool_proprio,
    render_wrist_hires_128,
    step_tool_frame_action,
    tool_action_to_dq,
)

_ARM_DOF_SLICE = slice(24, 31)
_ARM_ACT_SLICE = slice(24, 31)


def _fast_raw14(task) -> np.ndarray:
    """Zero-render raw14 matching PolicyExecutor state (extract_se2_tool_proprio only reads q_cur=[6:13])."""
    raw = np.zeros(14, dtype=np.float64)
    raw[6:13] = task.d.qpos[_ARM_DOF_SLICE]
    return raw


def compute_tool_frame_geom6(kin: RobotOnlyKinematics, task, q_cur: np.ndarray, subtask: str) -> np.ndarray:
    """Training-ONLY strictly SE(2)-invariant 6D alignment vector in current tool frame R_tool."""
    _, R_tool = kin.fk(q_cur)
    tip, Rp = task.object_pose()
    if subtask == "p4_insert":
        pos_tool = R_tool.T @ (tip - task.port)
        rot_tool = R_tool.T @ Rotation.from_matrix(task.S @ Rp.T).as_rotvec()
        g = np.concatenate([np.clip(pos_tool * 100.0, -3.0, 3.0), np.clip(rot_tool * 10.0, -3.0, 3.0)])
    else:
        pos_tool = R_tool.T @ (tip - task.initial_tip)
        rot_tool = R_tool.T @ Rotation.from_matrix(task.initial_rotation @ Rp.T).as_rotvec()
        g = np.concatenate([np.clip(pos_tool * 50.0, -3.0, 3.0), np.clip(rot_tool * 10.0, -3.0, 3.0)])
    return g.astype(np.float32)


def _infer_local_table_z(task, item: dict, subtask: str) -> float:
    """Training-ONLY local table-surface Z (matches deployment Stage B z_table_ref)."""
    key = "z_socket_true" if subtask == "p4_insert" else "z_holder_true"
    val = item.get(key)
    if val is not None and np.isfinite(val):
        return float(val)
    if subtask == "p4_insert":
        return float(task.port[2] - 0.0163)
    return float(task.initial_tip[2] - 0.0011)


def compute_subtask_potential(task, subtask: str) -> tuple[float, dict]:
    tip, _ = task.object_pose()
    if subtask == "p4_insert":
        met = task.insertion_metrics()
        dep_mm = float(met["depth_m"] * 1000.0)
        lat_mm = float(met["lateral_error_m"] * 1000.0)
        ang_deg = float(np.degrees(met["angle_error_rad"]))
        pot = -0.45 * min(lat_mm, 15.0) + 0.70 * float(np.clip(dep_mm, -15.0, 12.2)) - 0.18 * min(ang_deg, 15.0)
        return pot, dict(lat_mm=lat_mm, dep_mm=dep_mm, ang_deg=ang_deg)
    else:
        H_z = -task.initial_rotation[:, 2]
        delta = tip - task.initial_tip
        dz_ax = float(np.dot(delta, H_z))
        hxy_mm = float(np.linalg.norm(delta - dz_ax * H_z) * 1000.0)
        hdz_mm = float(abs(dz_ax) * 1000.0)
        pot = -0.45 * min(hxy_mm, 20.0) - 0.55 * min(hdz_mm, 30.0)
        return pot, dict(hxy_mm=hxy_mm, hdz_mm=hdz_mm)


def compute_tool_frame_expert_act6(
    kin: RobotOnlyKinematics,
    task,
    q_cur: np.ndarray,
    subtask: str,
    *,
    scale_xyz_m: float = 0.0018,
    scale_rot_rad: float = 0.022,
    ultra_mode: bool = False,
) -> np.ndarray:
    """Training-ONLY simulator expert expressed strictly in current tool frame R_tool."""
    p_tcp, R_tool = kin.fk(q_cur)
    tip, Rp = task.object_pose()
    r_lever = tip - p_tcp

    if subtask == "p4_insert":
        S = task.S
        met = task.insertion_metrics()
        dep = float(met["depth_m"])
        lat = float(met["lateral_error_m"])
        dp = tip - task.port
        lat_vec = dp - dep * S[:, 2]
        rotvec_err = Rotation.from_matrix(S @ Rp.T).as_rotvec()
        ang_rad = float(np.linalg.norm(rotvec_err))
        tgt_full = 0.01175 if ultra_mode else 0.01115
        if dep >= (0.0112 if ultra_mode else 0.0106) and lat <= 0.00065:
            dz_push = max(0.0, 0.25 * (tgt_full - dep))
            dp_tip = -0.25 * lat_vec + dz_push * S[:, 2]
            drot_w = np.clip(0.28 * rotvec_err, -scale_rot_rad, scale_rot_rad)
        elif dep >= 0.0012 and lat <= 0.0010:
            dz_push = max(0.0, (0.38 if ang_rad <= 0.042 else 0.14) * (tgt_full - dep))
            dp_tip = -0.50 * lat_vec + dz_push * S[:, 2]
            drot_w = np.clip(0.55 * rotvec_err, -scale_rot_rad, scale_rot_rad)
        elif lat <= 0.00045 and ang_rad <= 0.022:
            dp_tip = -0.65 * lat_vec + 0.42 * (tgt_full - dep) * S[:, 2]
            drot_w = np.clip(0.55 * rotvec_err, -scale_rot_rad, scale_rot_rad)
        else:
            align_err = max(lat / 0.00045, ang_rad / 0.022)
            tgt_dep = -float(np.clip(0.0015 + 0.0012 * (align_err - 1.0), 0.0015, 0.0045))
            dp_tip = -0.78 * lat_vec + 0.45 * (tgt_dep - dep) * S[:, 2]
            drot_w = np.clip(0.55 * rotvec_err, -scale_rot_rad, scale_rot_rad)
        dp_tcp_w = dp_tip - np.cross(drot_w, r_lever)
    else:
        H_z = -task.initial_rotation[:, 2]
        delta = task.initial_tip - tip
        dz = float(np.dot(tip - task.initial_tip, H_z))
        delta_lat = delta - np.dot(delta, H_z) * H_z
        hxy = float(np.linalg.norm(delta_lat))
        rotvec_err = Rotation.from_matrix(task.initial_rotation @ Rp.T).as_rotvec()
        ang = float(np.linalg.norm(rotvec_err))
        if dz <= 0.0022 and hxy <= 0.0018:
            dp_tip = 0.30 * delta_lat + (0.25 * (-dz)) * H_z
            drot_w = np.clip(0.25 * rotvec_err, -scale_rot_rad, scale_rot_rad)
        elif dz > 0.012:
            err_xy = max(0.0, (hxy - 0.00045) / 0.00105)
            err_ang = max(0.0, (ang - 0.020) / 0.025)
            gate = float(np.clip(1.0 - max(err_xy, err_ang), 0.0, 1.0))
            tgt_dz = max(0.016, min(dz, 0.024))
            dz_hold = 0.40 * (tgt_dz - dz)
            dz_desc = float(np.clip(0.45 * (-dz), -0.00115, 0.0))
            dz_cmd = gate * dz_desc + (1.0 - gate) * dz_hold
            dp_tip = 0.58 * delta_lat + dz_cmd * H_z
            drot_w = np.clip(0.50 * rotvec_err, -scale_rot_rad, scale_rot_rad)
        elif hxy > 0.00095 or ang > 0.032:
            dp_tip = 0.62 * delta_lat + 0.0014 * H_z
            drot_w = np.clip(0.50 * rotvec_err, -scale_rot_rad, scale_rot_rad)
        else:
            dz_cmd = float(np.clip(0.45 * (-dz), -0.0011, 0.0011))
            dp_tip = 0.55 * delta_lat + dz_cmd * H_z
            drot_w = np.clip(0.45 * rotvec_err, -scale_rot_rad, scale_rot_rad)
        dp_tcp_w = dp_tip - np.cross(drot_w, r_lever)

    dp_tcp_tool = R_tool.T @ dp_tcp_w
    drot_tool = R_tool.T @ drot_w
    act6_tool = np.concatenate([
        np.clip(dp_tcp_tool / max(scale_xyz_m, 1e-6), -1.0, 1.0),
        np.clip(drot_tool / max(scale_rot_rad, 1e-6), -1.0, 1.0),
    ])
    return act6_tool.astype(np.float32)


def apply_wide_handoff_perturbation(
    env: PolicyExecutor,
    kin: RobotOnlyKinematics,
    subtask: str,
    rng: np.random.Generator,
    *,
    eval_jitter: bool = False,
    ultra_mode: bool = False,
) -> bool:
    """Apply realistic SE(2) tool-frame Stage B handoff jitter and realistic in-hand plug slip."""
    t = env._task
    do_inhand_p7 = subtask == "p7_holder" and (not eval_jitter) and (rng.random() < (0.85 if ultra_mode else 0.78))
    do_inhand_p4 = subtask == "p4_insert" and ultra_mode and (not eval_jitter) and (rng.random() < 0.60)
    if do_inhand_p7 or do_inhand_p4:
        free_j = [i for i in range(t.m.njnt) if t.m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE]
        if free_j:
            jnt_id = free_j[0]
            qadr = int(t.m.jnt_qposadr[jnt_id])
            vadr = int(t.m.jnt_dofadr[jnt_id])
            q_cur = t.d.qpos[_ARM_DOF_SLICE].copy()
            tp, tR = kin.fk(q_cur)
            if do_inhand_p4:
                dx_l = float(rng.uniform(-0.0008, 0.0008))
                dy_l = float(rng.uniform(-0.0028, 0.0028))
                dz_l = float(rng.uniform(-0.0014, 0.0014))
                drx = float(np.deg2rad(rng.uniform(-3.0, 3.0)))
                dry = float(np.deg2rad(rng.uniform(-2.0, 2.0)))
            elif ultra_mode:
                dx_l = float(rng.uniform(-0.0010, 0.0010))
                dy_l = float(rng.uniform(-0.0046, 0.0046))
                dz_l = float(rng.uniform(-0.0032, 0.0022))
                drx = float(np.deg2rad(rng.uniform(-6.2, 6.2)))
                dry = float(np.deg2rad(rng.uniform(-3.4, 3.4)))
            else:
                dx_l = 0.0
                dy_l = float(rng.uniform(-0.0035, 0.0040))
                dz_l = float(rng.uniform(-0.0028, 0.0020))
                drx = float(np.deg2rad(rng.uniform(-4.5, 4.5)))
                dry = float(np.deg2rad(rng.uniform(-2.2, 2.2)))
            dpos_w = tR @ np.array([dx_l, dy_l, dz_l], dtype=np.float64)
            dR_w = tR @ Rotation.from_rotvec(np.array([drx, dry, 0.0], dtype=np.float64)).as_matrix() @ tR.T
            p_cur = t.d.qpos[qadr : qadr + 3].copy()
            q_wxyz = t.d.qpos[qadr + 3 : qadr + 7].copy()
            R_cur = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()
            p_new = tp + dR_w @ (p_cur - tp) + dpos_w
            R_new = dR_w @ R_cur
            q_xyzw = Rotation.from_matrix(R_new).as_quat()
            t.d.qpos[qadr : qadr + 3] = p_new
            t.d.qpos[qadr + 3 : qadr + 7] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
            t.d.qvel[vadr : vadr + 6] = 0.0
            mujoco.mj_forward(t.m, t.d)
            for _ in range(5):
                env.observe()
                cmd = np.zeros(8, dtype=np.float32)
                cmd[:7] = q_cur.astype(np.float32)
                cmd[7] = 0.98
                res = env.step(cmd)
                if res["terminated"] or res["truncated"]:
                    return False
            if float(np.sum(t.d.qpos[t.fq] - t.finger_lower)) < 0.00105:
                return False

    q_tgt = t.d.qpos[_ARM_DOF_SLICE].copy()
    if eval_jitter:
        n_steps = 10
        dz_lo, dz_hi = (-0.0040, 0.0015) if subtask == "p4_insert" else (-0.0120, 0.0010)
        dx_tool = np.array([
            rng.uniform(-0.0020, 0.0020),
            rng.uniform(-0.0020, 0.0020),
            rng.uniform(dz_lo, dz_hi),
            np.deg2rad(rng.uniform(-1.8 if ultra_mode else -1.5, 1.8 if ultra_mode else 1.5)),
            np.deg2rad(rng.uniform(-1.8 if ultra_mode else -1.5, 1.8 if ultra_mode else 1.5)),
            np.deg2rad(rng.uniform(-2.0 if ultra_mode else -1.8, 2.0 if ultra_mode else 1.8)),
        ], dtype=np.float64) / n_steps
    elif subtask == "p4_insert":
        if rng.random() < (0.28 if ultra_mode else 0.20):
            n_steps = 14
            dx_tool = np.array([
                rng.uniform(-0.0050, 0.0050),
                rng.uniform(-0.0050, 0.0050),
                rng.uniform(-0.0140, -0.0010),
                np.deg2rad(rng.uniform(-3.0 if ultra_mode else -2.6, 3.0 if ultra_mode else 2.6)),
                np.deg2rad(rng.uniform(-3.0 if ultra_mode else -2.6, 3.0 if ultra_mode else 2.6)),
                np.deg2rad(rng.uniform(-4.5, 4.5)),
            ], dtype=np.float64) / n_steps
        else:
            n_steps = 10
            xy_r = 0.0038 if ultra_mode else 0.0032
            rp_r = 2.6 if ultra_mode else 2.2
            dx_tool = np.array([
                rng.uniform(-xy_r, xy_r),
                rng.uniform(-xy_r, xy_r),
                rng.uniform(-0.0075, 0.0025),
                np.deg2rad(rng.uniform(-rp_r, rp_r)),
                np.deg2rad(rng.uniform(-rp_r, rp_r)),
                np.deg2rad(rng.uniform(-3.5 if ultra_mode else -3.0, 3.5 if ultra_mode else 3.0)),
            ], dtype=np.float64) / n_steps
    else:
        n_steps = 12
        xy_r = 0.0048 if ultra_mode else 0.0045
        rp_r = 3.0 if ultra_mode else 2.5
        dx_tool = np.array([
            rng.uniform(-xy_r, xy_r),
            rng.uniform(-xy_r, xy_r),
            rng.uniform(-0.0150, 0.0035),
            np.deg2rad(rng.uniform(-rp_r, rp_r)),
            np.deg2rad(rng.uniform(-rp_r, rp_r)),
            np.deg2rad(rng.uniform(-4.5 if ultra_mode else -4.0, 4.5 if ultra_mode else 4.0)),
        ], dtype=np.float64) / n_steps

    for _ in range(n_steps):
        env.observe()
        q_cur = t.d.qpos[_ARM_DOF_SLICE].copy()
        _, R_tool = kin.fk(q_cur)
        dx_w = np.concatenate([R_tool @ dx_tool[:3], R_tool @ dx_tool[3:]])
        J = kin.jacobian(q_cur)
        dq = np.clip(J.T @ np.linalg.solve(J @ J.T + (0.012 ** 2) * np.eye(6), dx_w), -0.020, 0.020)
        q_tgt = np.clip(q_cur + np.clip((q_tgt + dq) - q_cur, -0.022, 0.022), kin.lo + 0.002, kin.hi - 0.002)
        cmd = np.zeros(8, dtype=np.float32)
        cmd[:7] = q_tgt.astype(np.float32)
        cmd[7] = 0.98
        fq_m = np.asarray(t.d.qpos[t.fq] - t.finger_lower, dtype=np.float32)
        if float(np.min(fq_m)) < 0.00014:
            cmd[7] = 0.0
        res = env.step(cmd)
        if res["terminated"] or res["truncated"]:
            return False
    return float(np.sum(t.d.qpos[t.fq] - t.finger_lower)) >= 0.00105


class SE2ActionSkipQHead(nn.Module):
    """Training-ONLY Asymmetric Action-Skip Q-head (proprio37 + geom6 + act6 -> Q)."""

    def __init__(self, proprio_dim: int = SE2_PROPRIO_DIM, geom_dim: int = 6, action_dim: int = 6, hidden: int = 256):
        super().__init__()
        self.p_enc = nn.Sequential(nn.LayerNorm(proprio_dim), nn.Linear(proprio_dim, 64), nn.LayerNorm(64), nn.SiLU())
        self.g_enc = nn.Sequential(nn.Linear(geom_dim, 64), nn.LayerNorm(64), nn.SiLU())
        self.a_enc = nn.Sequential(nn.Linear(action_dim, 64), nn.LayerNorm(64), nn.SiLU())
        self.fc1 = nn.Sequential(nn.Linear(192, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.fc2 = nn.Sequential(nn.Linear(hidden + 64, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.out = nn.Linear(hidden + 64, 1)

    def forward(self, p: torch.Tensor, g: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        hp, hg, ha = self.p_enc(p), self.g_enc(g), self.a_enc(a)
        h1 = self.fc1(torch.cat([hp, hg, ha], dim=-1))
        h2 = self.fc2(torch.cat([h1, ha], dim=-1))
        return self.out(torch.cat([h2, ha], dim=-1))


class SE2TwinCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.q1 = SE2ActionSkipQHead()
        self.q2 = SE2ActionSkipQHead()

    def forward(self, p: torch.Tensor, g: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(p, g, a), self.q2(p, g, a)




def aug_proprio_batch(p: torch.Tensor, *, ultra_mode: bool = False) -> torch.Tensor:
    """Training-ONLY proprio domain randomization (zero eval/inference change).

    Eliminates spurious shortcuts between snapshot grasp finger asymmetry (pf[10:12]),
    tilted vs flat tool gravity (pf[7:10]), and table-Z hover offsets (pf[6]).
    """
    p = p.clone()
    B = p.shape[0]
    mask_fq = torch.rand((B,), device=p.device) < 0.92
    if mask_fq.any():
        n_m = int(mask_fq.sum().item())
        s = (p[mask_fq, 10] + p[mask_fq, 11]) * (0.82 + 0.36 * torch.rand((n_m,), device=p.device))
        u = 0.08 + 0.84 * torch.rand((n_m,), device=p.device)
        p[mask_fq, 10] = u * s
        p[mask_fq, 11] = (1.0 - u) * s
    g_std = 0.055 if ultra_mode else 0.025
    g = p[:, 7:10].clone()
    g[:, 0] = g[:, 0] + torch.randn((B,), device=p.device) * g_std
    g[:, 1] = g[:, 1] + torch.randn((B,), device=p.device) * g_std
    g = g / torch.clamp(g.norm(dim=-1, keepdim=True), min=1e-6)
    p[:, 7:10] = g
    p[:, 6] = p[:, 6] + torch.randn((B,), device=p.device) * (0.08 if ultra_mode else 0.06)
    p[:, 12:18] = p[:, 12:18] + torch.randn((B, 6), device=p.device) * 0.04
    return p


def _worker_collect_demo(job: tuple) -> dict:
    (
        idx, item, subtask, use_perturb, dart_sigma, max_steps,
        scale_xyz_m, scale_rot_rad, q_clamp_rad, seed_off, tmp_root, egl_gpu, ultra_mode,
    ) = job
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_gpu)
    rng = np.random.default_rng(50000 + seed_off + idx * 131)
    seed = int(item["seed"])
    snap_path = Path(item["p4_snap"] if subtask == "p4_insert" else item["p7_snap"])
    br = float(rng.uniform(0.75, 1.25))
    run_dir = Path(tmp_root) / f"w_{os.getpid()}_{idx}_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env = PolicyExecutor(Path(item["scene"]), run_dir, seed, brightness=br, render=False)
    try:
        env.reset(snapshot=snap_path)
        t = env._task
        kin = RobotOnlyKinematics(t)
        if use_perturb:
            ok_p = apply_wide_handoff_perturbation(env, kin, subtask, rng, eval_jitter=False, ultra_mode=ultra_mode)
            if not ok_p:
                env.reset(snapshot=snap_path)

        q0 = t.d.qpos[_ARM_DOF_SLICE].copy()
        tcp_entry, R_entry = kin.fk(q0)
        tau_entry = np.asarray(t.d.actuator_force[_ARM_ACT_SLICE], dtype=np.float64).copy()
        tau_g_entry = kin.gravity_torque(q0) if ultra_mode else None
        z_table_ref = (
            _infer_local_table_z(t, item, subtask) + float(np.clip(rng.normal(0.0, 0.0008), -0.0020, 0.0020))
            if ultra_mode
            else None
        )
        q_tgt = q0.copy()
        last_cmd_q7 = q0.copy()
        q_hist = [q0.copy()] * 5
        prev_act6 = np.zeros(6, dtype=np.float32)
        stall_steps = 0
        prev_fq_min = float(np.min(t.d.qpos[t.fq] - t.finger_lower))
        pot_prev, _ = compute_subtask_potential(t, subtask)

        trs = []
        success = False
        safety_stop = False
        p7_hold = 0
        is_p4 = (subtask == "p4_insert")
        rim_z_thr = 0.0055 if is_p4 else 0.0040
        H_z = -t.initial_rotation[:, 2]

        for step_i in range(0, max_steps, 2):
            raw14 = _fast_raw14(t)
            q_cur = raw14[6:13].copy()
            w_crop = render_wrist_hires_128(t)
            p_feat = extract_se2_tool_proprio(
                kin, t, raw14, last_cmd_q7, q_hist[0], tcp_entry, R_entry, tau_entry, stall_steps, prev_act6,
                z_table_ref=z_table_ref,
            )
            g_feat = compute_tool_frame_geom6(kin, t, q_cur, subtask)
            exp_act6 = compute_tool_frame_expert_act6(
                kin, t, q_cur, subtask, scale_xyz_m=scale_xyz_m, scale_rot_rad=scale_rot_rad, ultra_mode=ultra_mode,
            )
            if dart_sigma > 0.0 and step_i < max_steps - 60:
                exec_act6 = np.clip(exp_act6 + rng.normal(0.0, dart_sigma, size=6).astype(np.float32), -1.0, 1.0)
            else:
                exec_act6 = exp_act6

            dq = tool_action_to_dq(
                kin, q_cur, exec_act6, scale_xyz_m=scale_xyz_m, scale_rot_rad=scale_rot_rad, max_dq_rad=0.025, exact_nullspace=True
            )
            term_now = False
            for _ in range(2):
                env.observe()
                qc = t.d.qpos[_ARM_DOF_SLICE].copy()
                fq_m = np.asarray(t.d.qpos[t.fq] - t.finger_lower, dtype=np.float32)
                fq_min = float(np.min(fq_m))
                fq_vel = fq_min - prev_fq_min
                fq_slam = (fq_vel < -0.0005) and ((fq_min + fq_vel) < 0.00010)
                prev_fq_min = fq_min
                if ultra_mode:
                    p_now, _ = kin.fk(qc)
                    z_rel_now = float(p_now[2] - z_table_ref) if z_table_ref is not None else 0.02
                    cmd, q_tgt, _ = step_tool_frame_action(
                        kin, t, qc, q_tgt, 0.5 * dq, tau_entry, fq_m, fq_slam,
                        q_clamp_rad=q_clamp_rad, enable_admittance=True, admittance_force_n=5.5,
                        fq_min_thr=0.00010 if is_p4 else 0.00014,
                        tau_g_entry=tau_g_entry, wrench_damping=0.04,
                        above_rim=(z_rel_now > rim_z_thr), above_rim_admittance_n=2.8,
                        directional_admittance=True, enable_tactile_x_relief=True,
                    )
                else:
                    cmd, q_tgt, _ = step_tool_frame_action(
                        kin, t, qc, q_tgt, 0.5 * dq, tau_entry, fq_m, fq_slam,
                        q_clamp_rad=q_clamp_rad, enable_admittance=is_p4, admittance_force_n=5.5,
                        fq_min_thr=0.00010 if is_p4 else 0.00014,
                    )
                res = env.step(cmd)
                last_cmd_q7 = cmd[:7].astype(np.float64).copy()
                qc2 = t.d.qpos[_ARM_DOF_SLICE].copy()
                q_hist.append(qc2.copy())
                if len(q_hist) > 5:
                    q_hist.pop(0)
                stall_steps = (stall_steps + 1) if float(np.linalg.norm(qc2 - q_hist[0])) < 0.0020 else 0

                phys = env.outcomes()["physical"]
                if is_p4:
                    if "insert" in phys.get("event_times", {}):
                        success = True
                        term_now = True
                        break
                else:
                    tip_h, _ = t.object_pose()
                    delta_h = tip_h - t.initial_tip
                    dz_ax = float(np.dot(delta_h, H_z))
                    hxy_h = float(np.linalg.norm(delta_h - dz_ax * H_z) * 1000.0)
                    dz_h = float(abs(dz_ax) * 1000.0)
                    fq_s = float(np.sum(t.d.qpos[t.fq] - t.finger_lower))
                    if hxy_h < 2.0 and dz_h < 2.2 and fq_s >= 0.00105:
                        p7_hold += 1
                        if p7_hold >= 18:
                            success = True
                            term_now = True
                            break
                    else:
                        p7_hold = 0
                if res["terminated"] or res["truncated"]:
                    safety_stop = (phys.get("invalid_reason") == "safety_stop")
                    term_now = True
                    break

            pot_next, info_next = compute_subtask_potential(t, subtask)
            r_step = float(pot_next - pot_prev) - 0.005 * float(np.mean(exp_act6 ** 2)) - (0.04 if stall_steps >= 10 else 0.0)
            if is_p4:
                r_step += 0.08 * float(np.clip(info_next["dep_mm"], 0.0, 11.6)) / 11.6
            else:
                r_step += 0.08 * float(np.clip(18.0 - info_next["hdz_mm"], 0.0, 18.0)) / 18.0
                fq_min_now = float(np.min(t.d.qpos[t.fq] - t.finger_lower))
                if fq_min_now < 0.00020:
                    r_step -= 2.0
                elif fq_min_now < 0.00035:
                    r_step -= 0.4
            if success:
                r_step += 15.0
            elif safety_stop:
                r_step -= 10.0

            raw14_n = _fast_raw14(t)
            nw = render_wrist_hires_128(t)
            np_f = extract_se2_tool_proprio(
                kin, t, raw14_n, last_cmd_q7, q_hist[0], tcp_entry, R_entry, tau_entry, stall_steps, exec_act6,
                z_table_ref=z_table_ref,
            )
            ng_f = compute_tool_frame_geom6(kin, t, raw14_n[6:13], subtask)
            done_f = 1.0 if (success or safety_stop) else 0.0
            trs.append(dict(
                w=w_crop, p=p_feat, g=g_feat, a=exp_act6, r=float(r_step),
                nw=nw, np=np_f, ng=ng_f, done=float(done_f), ep_succ=False, is_expert=True, mc=0.0,
            ))
            prev_act6 = exec_act6.copy()
            pot_prev = pot_next
            if term_now:
                break

        G = 0.0
        for tr in reversed(trs):
            G = tr["r"] + 0.98 * G * (1.0 - tr["done"])
            tr["mc"] = float(G)
            tr["ep_succ"] = bool(success)
            tr["is_expert"] = bool(success)
        return dict(seed=seed, success=success, safety=safety_stop, trs=trs)
    finally:
        close_wrist_hires_renderer(env._task)
        env.close()
        shutil.rmtree(run_dir, ignore_errors=True)


def rollout_online_or_eval(
    item: dict,
    actor: WristSE2Actor,
    device: torch.device,
    *,
    subtask: str,
    max_steps: int,
    scale_xyz_m: float,
    scale_rot_rad: float,
    q_clamp_rad: float,
    deterministic: bool,
    explore_sigma: float,
    allow_takeover: bool,
    trig_range: tuple[int, int],
    apply_perturb: bool,
    eval_jitter: bool,
    rng: np.random.Generator,
    tmp_dir: Path,
    ultra_mode: bool = False,
) -> tuple[list[dict], dict]:
    sc = item["scene"] if "scene" in item and isinstance(item["scene"], dict) else item
    seed = int(sc["seed"])
    snap_path = Path(item["p4_snap"] if subtask == "p4_insert" else item["p7_snap"])
    br = float(sc["brightness"]) if deterministic else float(rng.uniform(0.75, 1.25))
    run_dir = tmp_dir / f"ep_{seed}_{int(rng.integers(0, 1_000_000))}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env = PolicyExecutor(Path(sc["scene"]), run_dir, seed, brightness=br, render=False)
    actor.eval()
    is_p4 = (subtask == "p4_insert")
    rim_z_thr = 0.0055 if is_p4 else 0.0040
    trs = []
    try:
        env.reset(snapshot=snap_path)
        t = env._task
        kin = RobotOnlyKinematics(t)
        if apply_perturb:
            ok_p = apply_wide_handoff_perturbation(
                env, kin, subtask, rng, eval_jitter=eval_jitter, ultra_mode=ultra_mode
            )
            if not ok_p:
                env.reset(snapshot=snap_path)

        q0 = t.d.qpos[_ARM_DOF_SLICE].copy()
        tcp_entry, R_entry = kin.fk(q0)
        tau_entry = np.asarray(t.d.actuator_force[_ARM_ACT_SLICE], dtype=np.float64).copy()
        tau_g_entry = kin.gravity_torque(q0) if ultra_mode else None
        z_table_ref = (
            _infer_local_table_z(t, item, subtask)
            + (0.0 if deterministic else float(np.clip(rng.normal(0.0, 0.0008), -0.0020, 0.0020)))
            if ultra_mode
            else None
        )
        H_z = -t.initial_rotation[:, 2]
        q_tgt = q0.copy()
        last_cmd_q7 = q0.copy()
        q_hist = [q0.copy()] * 5
        prev_act6 = np.zeros(6, dtype=np.float32)
        stall_steps = 0
        prev_fq_min = float(np.min(t.d.qpos[t.fq] - t.finger_lower))
        pot_prev, _ = compute_subtask_potential(t, subtask)

        success = False
        safety_stop = False
        step_done = 0
        p7_hold = 0
        expert_steps = 0
        takeover = False
        ep_allow_tk = bool(allow_takeover and (not deterministic))
        tk_trig = int(rng.integers(trig_range[0], max(trig_range[0] + 1, trig_range[1])))
        ep_drift = rng.normal(0.0, explore_sigma * 0.35, size=6).astype(np.float32) if not deterministic else np.zeros(6, dtype=np.float32)
        best_prog = -999.0 if is_p4 else 999.0

        for step_i in range(0, max_steps, 2):
            raw14 = _fast_raw14(t)
            q_cur = raw14[6:13].copy()
            w_crop = render_wrist_hires_128(t)
            p_feat = extract_se2_tool_proprio(
                kin, t, raw14, last_cmd_q7, q_hist[0], tcp_entry, R_entry, tau_entry, stall_steps, prev_act6,
                z_table_ref=z_table_ref,
            )
            g_feat = compute_tool_frame_geom6(kin, t, q_cur, subtask)

            if ep_allow_tk and (not takeover) and (stall_steps >= 10 or step_i >= tk_trig):
                takeover = True

            is_exp = False
            if takeover:
                act6 = compute_tool_frame_expert_act6(
                    kin, t, q_cur, subtask, scale_xyz_m=scale_xyz_m, scale_rot_rad=scale_rot_rad, ultra_mode=ultra_mode
                )
                is_exp = True
                expert_steps += 1
            else:
                with torch.no_grad():
                    a_mean = actor(
                        torch.from_numpy(w_crop[None]).to(device),
                        torch.from_numpy(p_feat[None]).to(device),
                    )[0].cpu().numpy().astype(np.float32)
                if deterministic:
                    act6 = a_mean
                else:
                    sig = explore_sigma * (1.25 if stall_steps >= 8 else 1.0)
                    act6 = np.clip(a_mean + ep_drift + rng.normal(0.0, sig, size=6).astype(np.float32), -1.0, 1.0)

            dq = tool_action_to_dq(
                kin, q_cur, act6, scale_xyz_m=scale_xyz_m, scale_rot_rad=scale_rot_rad, max_dq_rad=0.025, exact_nullspace=True
            )
            term_now = False
            for _ in range(2):
                env.observe()
                qc = t.d.qpos[_ARM_DOF_SLICE].copy()
                fq_m = np.asarray(t.d.qpos[t.fq] - t.finger_lower, dtype=np.float32)
                fq_min = float(np.min(fq_m))
                fq_vel = fq_min - prev_fq_min
                fq_slam = (fq_vel < -0.0005) and ((fq_min + fq_vel) < 0.00010)
                prev_fq_min = fq_min
                if ultra_mode:
                    p_now, _ = kin.fk(qc)
                    z_rel_now = float(p_now[2] - z_table_ref) if z_table_ref is not None else 0.02
                    cmd, q_tgt, _ = step_tool_frame_action(
                        kin, t, qc, q_tgt, 0.5 * dq, tau_entry, fq_m, fq_slam,
                        q_clamp_rad=q_clamp_rad, enable_admittance=True, admittance_force_n=5.5,
                        fq_min_thr=0.00010 if is_p4 else 0.00014,
                        tau_g_entry=tau_g_entry, wrench_damping=0.04,
                        above_rim=(z_rel_now > rim_z_thr), above_rim_admittance_n=2.8,
                        directional_admittance=True, enable_tactile_x_relief=True,
                    )
                else:
                    cmd, q_tgt, _ = step_tool_frame_action(
                        kin, t, qc, q_tgt, 0.5 * dq, tau_entry, fq_m, fq_slam,
                        q_clamp_rad=q_clamp_rad, enable_admittance=is_p4, admittance_force_n=5.5,
                        fq_min_thr=0.00010 if is_p4 else 0.00014,
                    )
                res = env.step(cmd)
                last_cmd_q7 = cmd[:7].astype(np.float64).copy()
                step_done += 1
                qc2 = t.d.qpos[_ARM_DOF_SLICE].copy()
                q_hist.append(qc2.copy())
                if len(q_hist) > 5:
                    q_hist.pop(0)
                stall_steps = (stall_steps + 1) if float(np.linalg.norm(qc2 - q_hist[0])) < 0.0020 else 0

                phys = env.outcomes()["physical"]
                if is_p4:
                    met = t.insertion_metrics()
                    best_prog = max(best_prog, float(met["depth_m"] * 1000.0))
                    if "insert" in phys.get("event_times", {}):
                        success = True
                        term_now = True
                        break
                else:
                    tip_h, _ = t.object_pose()
                    delta_h = tip_h - t.initial_tip
                    dz_ax = float(np.dot(delta_h, H_z))
                    hxy_h = float(np.linalg.norm(delta_h - dz_ax * H_z) * 1000.0)
                    dz_h = float(abs(dz_ax) * 1000.0)
                    best_prog = min(best_prog, dz_h)
                    fq_s = float(np.sum(t.d.qpos[t.fq] - t.finger_lower))
                    if hxy_h < 2.0 and dz_h < 2.2 and fq_s >= 0.00105:
                        p7_hold += 1
                        if p7_hold >= 18:
                            success = True
                            term_now = True
                            break
                    else:
                        p7_hold = 0
                if res["terminated"] or res["truncated"]:
                    safety_stop = (phys.get("invalid_reason") == "safety_stop")
                    term_now = True
                    break

            if not deterministic:
                pot_next, info_next = compute_subtask_potential(t, subtask)
                r_step = float(pot_next - pot_prev) - 0.005 * float(np.mean(act6 ** 2)) - (0.04 if stall_steps >= 10 else 0.0)
                if is_p4:
                    r_step += 0.08 * float(np.clip(info_next["dep_mm"], 0.0, 11.6)) / 11.6
                else:
                    r_step += 0.08 * float(np.clip(18.0 - info_next["hdz_mm"], 0.0, 18.0)) / 18.0
                    fq_min_now = float(np.min(t.d.qpos[t.fq] - t.finger_lower))
                    if fq_min_now < 0.00020:
                        r_step -= 2.0
                    elif fq_min_now < 0.00035:
                        r_step -= 0.4
                if success:
                    r_step += 15.0
                elif safety_stop:
                    r_step -= 10.0
                raw14_n = _fast_raw14(t)
                nw = render_wrist_hires_128(t)
                np_f = extract_se2_tool_proprio(
                    kin, t, raw14_n, last_cmd_q7, q_hist[0], tcp_entry, R_entry, tau_entry, stall_steps, act6,
                    z_table_ref=z_table_ref,
                )
                ng_f = compute_tool_frame_geom6(kin, t, raw14_n[6:13], subtask)
                trs.append(dict(
                    w=w_crop, p=p_feat, g=g_feat, a=act6, r=float(r_step),
                    nw=nw, np=np_f, ng=ng_f, done=float(1.0 if (success or safety_stop) else 0.0),
                    ep_succ=False, is_expert=bool(is_exp), mc=0.0,
                ))
                pot_prev = pot_next
            prev_act6 = act6.copy()
            if term_now:
                break

        if not deterministic:
            G = 0.0
            for tr in reversed(trs):
                G = tr["r"] + 0.98 * G * (1.0 - tr["done"])
                tr["mc"] = float(G)
                tr["ep_succ"] = bool(success)

        rep = dict(
            seed=seed, tier=sc.get("tier", sc.get("regime", "?")),
            success=bool(success), safety_stop=bool(safety_stop),
            steps=step_done, expert_steps=expert_steps,
            prog=round(best_prog if is_p4 else -best_prog, 2),
        )
        return trs, rep
    finally:
        close_wrist_hires_renderer(env._task)
        env.close()
        shutil.rmtree(run_dir, ignore_errors=True)


class DemoBuffer:
    def __init__(self, trs: list[dict]):
        self.w = np.stack([x["w"] for x in trs]).astype(np.uint8)
        self.p = np.stack([x["p"] for x in trs]).astype(np.float32)
        self.g = np.stack([x["g"] for x in trs]).astype(np.float32)
        self.a = np.stack([x["a"] for x in trs]).astype(np.float32)
        self.r = np.array([x["r"] for x in trs], dtype=np.float32)
        self.nw = np.stack([x["nw"] for x in trs]).astype(np.uint8)
        self.np_ = np.stack([x["np"] for x in trs]).astype(np.float32)
        self.ng = np.stack([x["ng"] for x in trs]).astype(np.float32)
        self.done = np.array([x["done"] for x in trs], dtype=np.float32)
        self.mc = np.array([x["mc"] for x in trs], dtype=np.float32)
        self.ep_succ = np.array([x["ep_succ"] for x in trs], dtype=bool)
        self.is_expert = np.array([x["is_expert"] for x in trs], dtype=bool)
        self.succ_idx = np.nonzero(self.ep_succ)[0]
        self.size = len(self.r)

    def sample(self, n: int, rng: np.random.Generator, *, only_succ: bool = False) -> dict[str, np.ndarray]:
        idx = self.succ_idx[rng.integers(0, len(self.succ_idx), size=n)] if (only_succ and len(self.succ_idx) > 0) else rng.integers(0, self.size, size=n)
        return dict(
            w=self.w[idx], p=self.p[idx], g=self.g[idx], a=self.a[idx], r=self.r[idx][:, None],
            nw=self.nw[idx], np_=self.np_[idx], ng=self.ng[idx], done=self.done[idx][:, None],
            mc=self.mc[idx][:, None], succ=self.ep_succ[idx].astype(np.float32)[:, None],
            exp=self.is_expert[idx].astype(np.float32)[:, None],
        )


def pack_list(items: list[dict]) -> dict[str, np.ndarray]:
    return dict(
        w=np.stack([x["w"] for x in items]).astype(np.uint8),
        p=np.stack([x["p"] for x in items]).astype(np.float32),
        g=np.stack([x["g"] for x in items]).astype(np.float32),
        a=np.stack([x["a"] for x in items]).astype(np.float32),
        r=np.array([[x["r"]] for x in items], dtype=np.float32),
        nw=np.stack([x["nw"] for x in items]).astype(np.uint8),
        np_=np.stack([x["np"] for x in items]).astype(np.float32),
        ng=np.stack([x["ng"] for x in items]).astype(np.float32),
        done=np.array([[x["done"]] for x in items], dtype=np.float32),
        mc=np.array([[x["mc"]] for x in items], dtype=np.float32),
        succ=np.array([[1.0 if x["ep_succ"] else 0.0] for x in items], dtype=np.float32),
        exp=np.array([[1.0 if x["is_expert"] else 0.0] for x in items], dtype=np.float32),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subtask", choices=("p4_insert", "p7_holder"), required=True)
    ap.add_argument("--train-json", default="/mlplatform/jy/wide_se2_train/train_wide_400.json")
    ap.add_argument("--extra-train-json", default="")
    ap.add_argument("--dev-val-json", default="/mlplatform/jy/wide_se2_train/dev_val_snaps.json")
    ap.add_argument("--extra-dev-val-json", default="")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--ultra-mode", action="store_true")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--export-pt", required=True)
    ap.add_argument("--egl-gpu", type=int, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--pretrain-steps", type=int, default=7500)
    ap.add_argument("--pretrain-lr", type=float, default=4e-4)
    ap.add_argument("--online-lr-start", type=float, default=1.5e-4)
    ap.add_argument("--online-lr-end", type=float, default=4e-5)
    ap.add_argument("--rounds", type=int, default=14)
    ap.add_argument("--eps-per-round", type=int, default=24)
    ap.add_argument("--updates-per-round", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=220)
    ap.add_argument("--scale-xyz-mm", type=float, default=1.8)
    ap.add_argument("--scale-rot-rad", type=float, default=0.022)
    ap.add_argument("--q-clamp-rad", type=float, default=0.020)
    ap.add_argument("--max-dq-rad", type=float, default=0.025)
    ap.add_argument("--q-w-max", type=float, default=-1.0)
    ap.add_argument("--seed", type=int, default=202)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/dev/shm/wide_se2_train_tmp") / f"{args.subtask}_{os.getpid()}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    base_train_items = json.loads(Path(args.train_json).read_text())
    extra_train_items = json.loads(Path(args.extra_train_json).read_text()) if args.extra_train_json else []
    train_items = base_train_items + extra_train_items
    dev_val_items = json.loads(Path(args.dev_val_json).read_text())
    extra_dev_val_items = json.loads(Path(args.extra_dev_val_json).read_text()) if args.extra_dev_val_json else []
    tr_seeds = {int(x["seed"]) for x in train_items}
    dv_seeds = {int(x["scene"]["seed"]) for x in dev_val_items}
    edv_seeds = {int(x["scene"]["seed"]) for x in extra_dev_val_items}
    assert tr_seeds.isdisjoint(dv_seeds | edv_seeds), "TRAIN/DEV SEED LEAKAGE!"
    assert all(850000 <= s < 865000 for s in tr_seeds), "Train seeds outside [850000, 865000)!"
    assert all(810000 <= s < 820000 for s in dv_seeds), "Dev val seeds outside [810000, 820000)!"
    assert all(869000 <= s < 870000 for s in edv_seeds), "Extra dev val seeds outside [869000, 870000)!"
    print(
        f"[INIT {args.subtask}] base_train={len(base_train_items)} extra_train={len(extra_train_items)} "
        f"dev_val={len(dev_val_items)} extra_dev_val={len(extra_dev_val_items)} ultra={args.ultra_mode} "
        f"init_ckpt={bool(args.init_ckpt)} egl_gpu={args.egl_gpu}",
        flush=True,
    )

    scale_xyz_m = args.scale_xyz_mm * 1e-3
    dart_sig = 0.16 if args.subtask == "p4_insert" else 0.14
    jobs = []
    for idx_it, it in enumerate(train_items):
        is_ultra_item = int(it["seed"]) >= 860000
        jobs.append((len(jobs), it, args.subtask, True, 0.0, args.max_steps, scale_xyz_m, args.scale_rot_rad, args.q_clamp_rad, 100, str(tmp_dir), args.egl_gpu, args.ultra_mode))
        if is_ultra_item or (idx_it % 2 == 0):
            jobs.append((len(jobs), it, args.subtask, True, dart_sig, args.max_steps, scale_xyz_m, args.scale_rot_rad, args.q_clamp_rad, 200, str(tmp_dir), args.egl_gpu, args.ultra_mode))
        if is_ultra_item and str(it.get("tier", "")).endswith(("tilt", "yaw_combo")):
            # Extra clean/perturbed coverage on extreme tilt and yaw+combo scenes
            jobs.append((len(jobs), it, args.subtask, True, 0.5 * dart_sig, args.max_steps, scale_xyz_m, args.scale_rot_rad, args.q_clamp_rad, 300, str(tmp_dir), args.egl_gpu, args.ultra_mode))
    print(f"[COLLECT {args.subtask}] Running {len(jobs)} DART+clean expert rollouts on {args.workers} EGL workers (GPU {args.egl_gpu})...", flush=True)
    ctx = mp.get_context("spawn")
    all_demo_trs = []
    n_ok = n_saf = 0
    with ctx.Pool(processes=args.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(_worker_collect_demo, jobs), 1):
            if res["success"]:
                n_ok += 1
                all_demo_trs.extend(res["trs"])
            elif len(all_demo_trs) < 5000 or (k % 8 == 0):
                all_demo_trs.extend(res["trs"])
            if res["safety"]:
                n_saf += 1
            if k % 200 == 0 or k == len(jobs):
                print(f"  [SIM {k}/{len(jobs)}] ok={n_ok}/{k} ({n_ok/k*100:.1f}%) saf={n_saf} trs={len(all_demo_trs)} elapsed={time.time()-t0:.1f}s", flush=True)
    demo_buf = DemoBuffer(all_demo_trs)
    del all_demo_trs
    print(f"[BUFFER {args.subtask}] size={demo_buf.size} succ_trs={len(demo_buf.succ_idx)} elapsed={time.time()-t0:.1f}s", flush=True)

    actor = WristSE2Actor(proprio_dim=SE2_PROPRIO_DIM, wrist_dim=128, proprio_embed_dim=64, hidden_dim=256, num_kp=48).to(device)
    if args.init_ckpt:
        ck0 = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        actor.load_state_dict(ck0["actor"], strict=True)
        print(f"[WARMSTART {args.subtask}] Loaded init actor weights from {args.init_ckpt}", flush=True)
    target_actor = copy.deepcopy(actor).eval().to(device)
    critic = SE2TwinCritic().to(device)
    target_critic = copy.deepcopy(critic).eval().to(device)
    for p in list(target_actor.parameters()) + list(target_critic.parameters()):
        p.requires_grad = False
    n_params = sum(p.numel() for p in actor.parameters())
    print(f"[MODEL {args.subtask}] WristSE2Actor params = {n_params:,}", flush=True)

    actor_opt = torch.optim.AdamW(actor.parameters(), lr=args.pretrain_lr, weight_decay=1e-4)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=4e-4, weight_decay=1e-4)

    is_p4 = (args.subtask == "p4_insert")
    aux_w = 2.0 if is_p4 else 1.4
    prop_drop = 0.10 if is_p4 else 0.15
    pa_drop = 0.25 if is_p4 else 0.45
    q_w_max = float(args.q_w_max) if args.q_w_max >= 0.0 else (0.035 if is_p4 else 0.030)
    w_g_vec = (
        torch.tensor([4.0, 4.0, 1.0, 4.0, 4.0, 2.0], device=device)
        if ((not is_p4) or args.ultra_mode)
        else torch.ones(6, device=device)
    )

    all_on: list[dict] = []
    succ_on: list[dict] = []
    max_on = 50000 if args.ultra_mode else 40000
    total_upd = 0
    upd_since_gate = 0
    gate_open = False

    def sample_batch(bs: int) -> dict[str, torch.Tensor]:
        parts = []
        if len(all_on) < 128:
            ns = int(bs * 0.80)
            parts.append(demo_buf.sample(ns, rng, only_succ=True))
            parts.append(demo_buf.sample(bs - ns, rng, only_succ=False))
        else:
            nd = bs // 2
            no = bs - nd
            parts.append(demo_buf.sample(nd, rng, only_succ=False))
            if len(succ_on) >= 32:
                nos = no // 2
                items = [succ_on[i] for i in rng.integers(0, len(succ_on), size=nos)] + [
                    all_on[i] for i in rng.integers(0, len(all_on), size=no - nos)
                ]
            else:
                items = [all_on[i] for i in rng.integers(0, len(all_on), size=no)]
            parts.append(pack_list(items))
        merged = {k: np.concatenate([pt[k] for pt in parts], axis=0) for k in parts[0]}
        return {k: torch.from_numpy(v).to(device) for k, v in merged.items()}

    def run_updates(n_steps: int, *, allow_q: bool) -> dict:
        nonlocal total_upd, upd_since_gate
        actor.train()
        critic.train()
        bc_v = aux_v = q_v = c_v = 0.0
        for _ in range(n_steps):
            b = sample_batch(args.batch_size)
            p_actor = aug_proprio_batch(b["p"], ultra_mode=args.ultra_mode)
            np_actor = aug_proprio_batch(b["np_"], ultra_mode=args.ultra_mode)
            with torch.no_grad():
                na = target_actor(b["nw"], np_actor)
                na = torch.clamp(na + torch.clamp(torch.randn_like(na) * 0.05, -0.12, 0.12), -1.0, 1.0)
                tq1, tq2 = target_critic(b["np_"], b["ng"], na)
                td_t = b["r"] + (1.0 - b["done"]) * 0.98 * torch.minimum(tq1, tq2)
                tgt_q = 0.80 * td_t + 0.20 * b["mc"]
            q1, q2 = critic(b["p"], b["g"], b["a"])
            c_loss = F.smooth_l1_loss(q1, tgt_q, beta=2.0) + F.smooth_l1_loss(q2, tgt_q, beta=2.0)
            critic_opt.zero_grad(set_to_none=True)
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
            critic_opt.step()
            c_v = float(c_loss.item())

            total_upd += 1
            if total_upd % 2 == 0:
                pred_a, pred_g = actor(
                    b["w"], p_actor,
                    proprio_dropout_prob=prop_drop,
                    prev_act_drop_prob=pa_drop,
                    augment=True,
                    shift_aug=False,
                    return_aux=True,
                )
                aux_loss = (F.smooth_l1_loss(pred_g, b["g"], reduction="none") * w_g_vec).mean()
                exp_mask = (b["exp"].squeeze(-1) > 0.5) & (b["succ"].squeeze(-1) > 0.5)
                if exp_mask.any():
                    bc_h = F.mse_loss(pred_a[exp_mask], b["a"][exp_mask]) + 0.5 * F.smooth_l1_loss(pred_a[exp_mask], b["a"][exp_mask])
                else:
                    bc_h = torch.zeros((), device=device)

                succ_mask = b["succ"].squeeze(-1) > 0.5
                if succ_mask.any():
                    with torch.no_grad():
                        qa1, qa2 = critic(b["p"][succ_mask], b["g"][succ_mask], b["a"][succ_mask])
                        qd = torch.minimum(qa1, qa2).squeeze(-1)
                        w_awr = torch.exp(((qd - qd.mean()) / 2.0).clamp(-3.0, 3.0))
                        w_awr = w_awr / w_awr.mean().clamp_min(1e-4)
                    awr_loss = (w_awr * (pred_a[succ_mask] - b["a"][succ_mask]).pow(2).mean(dim=-1)).mean()
                else:
                    awr_loss = torch.zeros((), device=device)

                q_loss = torch.zeros((), device=device)
                qw = 0.0
                if allow_q and gate_open:
                    upd_since_gate += 1
                    qw = q_w_max * min(1.0, upd_since_gate / 600.0)
                    qp1, qp2 = critic(b["p"], b["g"], pred_a)
                    qmin = torch.minimum(qp1, qp2)
                    q_loss = -(qmin / qmin.detach().abs().mean().clamp_min(1.0)).mean()
                    q_v = float(qmin.mean().item())

                a_loss = qw * q_loss + 2.5 * bc_h + 1.0 * awr_loss + aux_w * aux_loss + 0.002 * pred_a.pow(2).mean()
                actor_opt.zero_grad(set_to_none=True)
                a_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
                actor_opt.step()
                bc_v, aux_v = float(bc_h.item()), float(aux_loss.item())
                with torch.no_grad():
                    for tp, sp in zip(target_actor.parameters(), actor.parameters()):
                        tp.data.lerp_(sp.data, 0.005)
            with torch.no_grad():
                for tp, sp in zip(target_critic.parameters(), critic.parameters()):
                    tp.data.lerp_(sp.data, 0.005)
        return dict(c_loss=round(c_v, 4), bc_h=round(bc_v, 4), aux_g=round(aux_v, 4), q_pi=round(q_v, 3), gate=gate_open)

    def eval_dev(
        tag: str, eval_act: WristSE2Actor, items: list[dict], *, jitter: bool = False
    ) -> tuple[float, int, float, dict]:
        erng = np.random.default_rng(20261128)
        reps = []
        for it in items:
            _, r = rollout_online_or_eval(
                it, eval_act, device,
                subtask=args.subtask, max_steps=args.max_steps,
                scale_xyz_m=scale_xyz_m, scale_rot_rad=args.scale_rot_rad, q_clamp_rad=args.q_clamp_rad,
                deterministic=True, explore_sigma=0.0, allow_takeover=False, trig_range=(9999, 10000),
                apply_perturb=jitter, eval_jitter=jitter, rng=erng, tmp_dir=tmp_dir, ultra_mode=args.ultra_mode,
            )
            assert r["expert_steps"] == 0
            reps.append(r)
        nok = sum(1 for r in reps if r["success"])
        nsaf = sum(1 for r in reps if r["safety_stop"])
        rate = nok / max(1, len(reps))
        avg_p = float(np.mean([r["prog"] for r in reps]))
        by_t = {}
        for r in reps:
            tname = r["tier"][:6]
            by_t.setdefault(tname, [0, 0])
            by_t[tname][0] += int(r["success"])
            by_t[tname][1] += 1
        t_str = " ".join(f"{k}:{v[0]}/{v[1]}" for k, v in sorted(by_t.items()))
        print(f"[DEV {tag}] {args.subtask}: {nok}/{len(reps)} ({rate*100:.1f}%) saf={nsaf} prog={avg_p:.2f} | {t_str}", flush=True)
        return rate, nsaf, avg_p, dict(tag=tag, ok=nok, total=len(reps), rate=round(rate, 4), saf=nsaf, prog=round(avg_p, 2), by_tier=by_t, reps=reps)

    def eval_combined(tag: str, eval_act: WristSE2Actor) -> tuple[tuple[float, int, float], float, float, float]:
        rc, sc_, pc, _ = eval_dev(f"{tag}_flat_clean", eval_act, dev_val_items, jitter=False)
        rj, sj, pj, _ = eval_dev(f"{tag}_flat_jit", eval_act, dev_val_items, jitter=True)
        flat_r = 0.5 * (rc + rj)
        if extra_dev_val_items:
            ruc, suc, puc, _ = eval_dev(f"{tag}_ultra_clean", eval_act, extra_dev_val_items, jitter=False)
            ruj, suj, puj, _ = eval_dev(f"{tag}_ultra_jit", eval_act, extra_dev_val_items, jitter=True)
            ultra_r = 0.5 * (ruc + ruj)
            comb_r = 0.35 * flat_r + 0.65 * ultra_r
            tot_saf = sc_ + sj + suc + suj
            comb_p = 0.35 * 0.5 * (pc + pj) + 0.65 * 0.5 * (puc + puj)
            return (comb_r, -tot_saf, comb_p), flat_r, ultra_r, ruj
        return (flat_r, -(sc_ + sj), 0.5 * (pc + pj)), rc, rj, rj

    def make_ckpt_payload(act_mod: WristSE2Actor, val_clean: float, val_jit: float, rd: int, src: str, ultra_r: float = 0.0) -> dict:
        return dict(
            arch_version="wide_se2_wrist_v1",
            subtask=args.subtask,
            actor=act_mod.state_dict(),
            args=dict(
                subtask=args.subtask,
                proprio_dim=SE2_PROPRIO_DIM,
                wrist_dim=128,
                proprio_embed_dim=64,
                hidden_dim=256,
                num_kp=48,
                scale_xyz_mm=float(args.scale_xyz_mm),
                scale_rot_rad=float(args.scale_rot_rad),
                q_clamp_rad=float(args.q_clamp_rad),
                max_dq_rad=float(args.max_dq_rad),
                exact_nullspace=True,
                seed=int(args.seed),
            ),
            val_clean=round(val_clean, 4),
            val_jit=round(val_jit, 4),
            val_ultra=round(ultra_r, 4),
            eff_rate=round(0.5 * (val_clean + val_jit), 4),
            round=int(rd),
            val_src=src,
        )

    print(f"[PRETRAIN {args.subtask}] Running {args.pretrain_steps} offline BC+AuxGeom+Critic steps...", flush=True)
    for blk in range(0, args.pretrain_steps, 1500):
        nst = min(1500, args.pretrain_steps - blk)
        pm = run_updates(nst, allow_q=False)
        print(f"  [PRE {blk+nst}/{args.pretrain_steps}] elapsed={time.time()-t0:.1f}s {pm}", flush=True)

    best_score, v1, v2, _ = eval_combined("rd00", actor)
    best_path = out_dir / "best_wide_se2.pt"
    torch.save(make_ckpt_payload(actor, v1, v2, 0, "actor", ultra_r=v2 if extra_dev_val_items else 0.0), best_path)

    hard_pool: list[dict] = []
    for rd in range(1, args.rounds + 1):
        frac = float(rd - 1) / max(1.0, float(args.rounds - 1))
        lr_now = args.online_lr_end + 0.5 * (args.online_lr_start - args.online_lr_end) * (1.0 + float(np.cos(np.pi * frac)))
        for pg in actor_opt.param_groups:
            pg["lr"] = lr_now
        sigma = max(0.03, 0.10 * (0.90 ** (rd - 1)))
        tk_prob = max(0.25, 0.55 * (0.90 ** (rd - 1)))
        n_ao = n_an = n_eo = n_en = n_sf = 0
        next_hard: list[dict] = []
        for _ in range(args.eps_per_round):
            if extra_train_items:
                u_roll = rng.random()
                if hard_pool and u_roll < 0.30:
                    it = hard_pool[int(rng.integers(0, len(hard_pool)))]
                elif u_roll < 0.80:
                    it = extra_train_items[int(rng.integers(0, len(extra_train_items)))]
                else:
                    it = base_train_items[int(rng.integers(0, len(base_train_items)))]
            else:
                it = train_items[int(rng.integers(0, len(train_items)))]
            use_tk = bool(rng.random() < tk_prob)
            trs, rep = rollout_online_or_eval(
                it, actor, device,
                subtask=args.subtask, max_steps=args.max_steps,
                scale_xyz_m=scale_xyz_m, scale_rot_rad=args.scale_rot_rad, q_clamp_rad=args.q_clamp_rad,
                deterministic=False, explore_sigma=sigma, allow_takeover=use_tk, trig_range=(55, 115),
                apply_perturb=True, eval_jitter=False, rng=rng, tmp_dir=tmp_dir, ultra_mode=args.ultra_mode,
            )
            all_on.extend(trs)
            if rep["success"]:
                succ_on.extend(trs)
            else:
                next_hard.append(it)
            if rep["expert_steps"] > 0:
                n_en += 1; n_eo += int(rep["success"])
            else:
                n_an += 1; n_ao += int(rep["success"])
            n_sf += int(rep["safety_stop"])
        hard_pool = (hard_pool[-32:] + next_hard)[-48:]
        if len(all_on) > max_on:
            all_on = all_on[-max_on:]
        if len(succ_on) > max_on // 2:
            succ_on = succ_on[-(max_on // 2):]

        upd = run_updates(args.updates_per_round, allow_q=(rd >= 2))
        if (not gate_open) and len(all_on) >= 256:
            critic.eval()
            sub = all_on[-min(len(all_on), 1024):]
            with torch.no_grad():
                p_t = torch.from_numpy(np.stack([x["p"] for x in sub])).to(device)
                g_t = torch.from_numpy(np.stack([x["g"] for x in sub])).to(device)
                a_t = torch.from_numpy(np.stack([x["a"] for x in sub])).to(device)
                q1, q2 = critic(p_t, g_t, a_t)
                qv = torch.minimum(q1, q2).squeeze(-1).cpu().numpy()
            mc = np.array([x["mc"] for x in sub], dtype=np.float32)
            okm = np.array([x["ep_succ"] for x in sub], dtype=bool)
            sp = float(spearmanr(qv, mc).statistic) if np.std(qv) > 1e-8 and np.std(mc) > 1e-8 else 0.0
            gap = float(qv[okm].mean() - qv[~okm].mean()) if okm.any() and (~okm).any() else 0.0
            if np.isfinite(sp) and sp >= 0.45 and gap >= 0.6:
                gate_open = True
        print(f"[RD {rd:02d} {args.subtask}] t={time.time()-t0:.0f}s auto={n_ao}/{n_an} exp={n_eo}/{n_en} saf={n_sf} hard={len(hard_pool)} {upd}", flush=True)

        if rd % 2 == 0 or rd == args.rounds:
            for src_nm, act_cand in [("actor", actor), ("ema", target_actor)]:
                score, cv1, cv2, _ = eval_combined(f"rd{rd:02d}_{src_nm}", act_cand)
                if score >= best_score:
                    best_score = score
                    torch.save(make_ckpt_payload(act_cand, cv1, cv2, rd, src_nm, ultra_r=cv2 if extra_dev_val_items else 0.0), best_path)
                    print(f"  *** NEW BEST {args.subtask}: score={score[0]*100:.2f}% saf={-score[1]} flat={cv1*100:.1f}% ultra={cv2*100:.1f}% ({src_nm} rd{rd}) ***", flush=True)

    exp_p = Path(args.export_pt)
    exp_p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, exp_p)
    best_ck = torch.load(exp_p, map_location="cpu", weights_only=False)
    print(f"[DONE {args.subtask}] Exported {exp_p} (flat={best_ck['val_clean']*100:.1f}%, ultra/jit={best_ck['val_jit']*100:.1f}%, rd={best_ck['round']}, src={best_ck['val_src']}) in {time.time()-t0:.1f}s!", flush=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
