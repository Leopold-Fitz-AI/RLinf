# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Strictly SE(2)-invariant tool-frame local manipulation skills for wide tabletop placement.

Zero privileged pose, zero depth, zero global desktop XY/yaw, zero ``pi0.5`` / ``z_rl``,
zero static ``front`` or ``left_wrist`` crops, and zero absolute ``q_right`` / world ``rotvec``.

Components:
  1. ``render_wrist_hires_128`` / ``close_wrist_hires_renderer``: native 640x640 -> 128x128
     centered eye-in-hand wrist RGB crop honoring ``task.brightness`` and ``geomgroup[3] = 0``.
  2. ``extract_se2_tool_proprio``: strictly 37D tool-frame SE(2)-invariant contact proprioception.
  3. ``WristSE2Actor``: lightweight (<300k fp32) SpatialSoftmax wrist-RGB + 37D tool-proprio
     actor outputting bounded 6D tool-frame Cartesian step ``act6_tool in [-1, 1]^6`` plus a
     training-only 6D tool-frame auxiliary alignment head ``aux_geom_head``.
  4. ``step_tool_frame_action``: rotates ``act6_tool`` by ``R_tool`` into world twist, maps via
     robot-only URDF Jacobian with exact nullspace limit avoidance, and enforces ``5.5 N``
     motor-torque admittance compliance and Dex1-1 ``fq_slam_guard``.
  5. ``WristSE2LocalSkill``: closed-loop P4/P7 deployment controller (2-step persistent ``q_tgt``,
     depth-gated ``p4_above_rim`` unjam, ``5.5 N`` admittance).
  6. ``WideP1P2GraspController``: SE(2)-invariant Stage B wrist-aligned vertical descent +
     smooth position-before-force pinch (``0 -> 0.94 -> 0.98``) + pure axial ``+Z`` lift.
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

try:
    from .wide_coarse_transit import RobotOnlyKinematics, step_axial_z_jacobian
    from .wide_relative_switcher import clamp_gripper_command
    from .wide_types import (
        TABLE_NORMAL,
        TargetEstimate2D,
        resolve_table_normal,
        resolve_table_z,
        table_z_at,
        target_rotation_from_yaw,
        tool_axial_axis,
    )
except ImportError:
    from wide_coarse_transit import RobotOnlyKinematics, step_axial_z_jacobian
    from wide_relative_switcher import clamp_gripper_command
    from wide_types import (
        TABLE_NORMAL,
        TargetEstimate2D,
        resolve_table_normal,
        resolve_table_z,
        table_z_at,
        target_rotation_from_yaw,
        tool_axial_axis,
    )

_ARM_ACT_SLICE = slice(24, 31)
SE2_PROPRIO_DIM: int = 37


def render_wrist_hires_128(task) -> np.ndarray:
    """Render native 640x640 -> centered 128x128 eye-in-hand wrist ROI (uint8 CHW, zero privilege).

    Matches RealSense D405 optical resolution and ``ObserverObservation`` camera/brightness
    contract (``task.brightness`` applied, ``opt.geomgroup[3] = 0``).
    """
    rend = getattr(task, "_wide_hires_wrist_renderer", None)
    if rend is None:
        rend = mujoco.Renderer(task.m, 640, 640)
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = 0
        task._wide_hires_wrist_renderer = rend
        task._wide_hires_wrist_opt = opt
    rend.update_scene(task.d, camera="wrist", scene_option=task._wide_hires_wrist_opt)
    raw = rend.render()
    crop = raw[376:504, 256:384, :]
    br = float(getattr(task, "brightness", 1.0))
    if br != 1.0:
        crop = np.clip(crop.astype(np.float32) * br, 0.0, 255.0).astype(np.uint8)
    else:
        crop = np.asarray(crop, dtype=np.uint8)
    return np.ascontiguousarray(crop.transpose(2, 0, 1))


def close_wrist_hires_renderer(task) -> None:
    """Release custom MuJoCo EGL wrist renderer cleanly to prevent context leaks."""
    rend = getattr(task, "_wide_hires_wrist_renderer", None)
    if rend is not None:
        try:
            rend.close()
        except Exception:
            pass
        task._wide_hires_wrist_renderer = None


def estimate_tool_wrench(
    kin: RobotOnlyKinematics,
    task,
    q_cur: np.ndarray,
    R_tool: np.ndarray,
    tau_entry: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Estimate 6D contact wrench in tool frame and force norm [N] from robot torques + URDF J.

    Rotates world wrench ``[f_w(3), m_w(3)]`` blockwise via ``block_diag(R_tool.T, R_tool.T)``.
    """
    tau_cur = np.asarray(task.d.actuator_force[_ARM_ACT_SLICE], dtype=np.float64)
    J = kin.jacobian(q_cur)
    wrench_w = np.linalg.lstsq(J.T, -(tau_cur - tau_entry), rcond=1e-2)[0]
    f_tool = R_tool.T @ wrench_w[:3]
    m_tool = R_tool.T @ wrench_w[3:]
    wrench_tool = np.concatenate([f_tool, m_tool], axis=0)
    return wrench_tool, float(np.linalg.norm(f_tool))


def estimate_tool_wrench_damped(
    kin: RobotOnlyKinematics,
    task,
    q_cur: np.ndarray,
    R_tool: np.ndarray,
    tau_entry: np.ndarray,
    tau_g_entry: np.ndarray,
    *,
    damping: float = 0.04,
) -> tuple[np.ndarray, float]:
    """Estimate gravity-compensated damped 6D tool-frame wrench from robot torques + URDF J.

    Subtracts configuration-dependent URDF gravity shift ``tau_g(q_cur) - tau_g(q_entry)``
    and uses damped least squares so near-singular arm postures never amplify free-air
    gravity changes into phantom contact forces.
    """
    tau_cur = np.asarray(task.d.actuator_force[_ARM_ACT_SLICE], dtype=np.float64)
    dtau = (tau_cur - kin.gravity_torque(q_cur)) - (tau_entry - tau_g_entry)
    J = kin.jacobian(q_cur)
    jjt = J @ J.T + (float(damping) ** 2) * np.eye(6, dtype=np.float64)
    wrench_w = np.linalg.solve(jjt, J @ (-dtau))
    f_tool = R_tool.T @ wrench_w[:3]
    m_tool = R_tool.T @ wrench_w[3:]
    wrench_tool = np.concatenate([f_tool, m_tool], axis=0)
    return wrench_tool, float(np.linalg.norm(f_tool))


def extract_se2_tool_proprio(
    kin: RobotOnlyKinematics,
    task,
    raw_state: np.ndarray,
    last_cmd_q7: np.ndarray,
    q_prev4: np.ndarray,
    tcp_entry: np.ndarray,
    R_entry: np.ndarray,
    tau_entry: np.ndarray,
    stall_steps: int,
    prev_act6_tool: np.ndarray,
    *,
    z_table_ref: float | None = None,
) -> np.ndarray:
    """Build strictly 37D tool-frame SE(2)-invariant robot-only contact proprioception.

    Layout (37D, ZERO global XY, ZERO ``q_right``, ZERO world ``rotvec``, ZERO raw ``tau_act``):
      - ``[0:3]``   ``R_entry.T @ (tcp - tcp_entry) * 100`` (10 mm -> 1.0)
      - ``[3:6]``   ``rotvec(R_entry.T @ R_tool) * 10`` (0.1 rad -> 1.0)
      - ``[6:7]``   ``(tcp_z - z_table_ref) * 20`` (50 mm -> 1.0; falls back to ``table_z_at``)
      - ``[7:10]``  ``R_tool.T @ [0, 0, -1]`` (unit gravity in tool frame)
      - ``[10:12]`` ``fq_margin * 500`` (Dex1-1 finger encoder margins)
      - ``[12:18]`` tool-frame gravity-subtracted contact wrench ``[f_tool/5, m_tool/0.5]``
      - ``[18:24]`` tool-frame recent Cartesian velocity ``block_diag(R_tool.T) @ (J @ dq_recent)``
      - ``[24:30]`` tool-frame Cartesian servo lag ``block_diag(R_tool.T) @ (J @ q_err)``
      - ``[30:31]`` ``min(stall_steps / 30, 2.0)``
      - ``[31:37]`` ``prev_act6_tool`` in ``[-1, 1]^6``
    """
    raw14 = np.asarray(raw_state, dtype=np.float64)[:14]
    q_cur = raw14[6:13]
    p_tool, R_tool = kin.fk(q_cur)
    J = kin.jacobian(q_cur)

    # Entry-relative SE(2)-invariant displacement & orientation
    R_ent = np.asarray(R_entry, dtype=np.float64).reshape(3, 3)
    p_ent = np.asarray(tcp_entry, dtype=np.float64).reshape(3)
    delta_tcp_tool = np.clip((R_ent.T @ (p_tool - p_ent)) * 100.0, -5.0, 5.0)
    delta_rot_tool = np.clip(Rotation.from_matrix(R_ent.T @ R_tool).as_rotvec() * 10.0, -5.0, 5.0)

    # Local table-relative height & tool-frame gravity vector
    z_tbl = (
        float(z_table_ref)
        if (z_table_ref is not None and np.isfinite(z_table_ref))
        else float(table_z_at(float(p_tool[0]), float(p_tool[1])))
    )
    z_rel_table = np.clip(
        np.array([(float(p_tool[2]) - z_tbl) * 20.0]),
        -5.0,
        5.0,
    )
    grav_tool = R_tool.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

    # Real Dex1-1 finger encoder gap margins
    fq_margin = np.asarray(task.d.qpos[task.fq] - task.finger_lower, dtype=np.float64)
    fq_feat = np.clip(fq_margin * 500.0, -2.0, 10.0)

    # Gravity-subtracted contact wrench rotated blockwise into tool frame
    tau_cur = np.asarray(task.d.actuator_force[_ARM_ACT_SLICE], dtype=np.float64)
    wrench_w = np.linalg.lstsq(J.T, -(tau_cur - np.asarray(tau_entry, dtype=np.float64)), rcond=1e-2)[0]
    f_tool = np.clip((R_tool.T @ wrench_w[:3]) / 5.0, -5.0, 5.0)
    m_tool = np.clip((R_tool.T @ wrench_w[3:]) / 0.5, -5.0, 5.0)

    # Recent twist & tracking error rotated blockwise into tool frame
    dq_recent = q_cur - np.asarray(q_prev4, dtype=np.float64).reshape(7)
    twist_w = J @ dq_recent
    v_tool = np.clip((R_tool.T @ twist_w[:3]) * 200.0, -5.0, 5.0)
    w_tool = np.clip((R_tool.T @ twist_w[3:]) * 20.0, -5.0, 5.0)

    q_err = np.asarray(last_cmd_q7, dtype=np.float64).reshape(7) - q_cur
    err_w = J @ q_err
    ep_tool = np.clip((R_tool.T @ err_w[:3]) * 200.0, -5.0, 5.0)
    er_tool = np.clip((R_tool.T @ err_w[3:]) * 20.0, -5.0, 5.0)

    stall_norm = np.array([min(float(stall_steps) / 30.0, 2.0)], dtype=np.float64)
    prev_a = np.clip(np.asarray(prev_act6_tool, dtype=np.float64).reshape(6), -1.0, 1.0)

    feat = np.concatenate(
        [
            delta_tcp_tool,  # 3
            delta_rot_tool,  # 3
            z_rel_table,     # 1
            grav_tool,       # 3
            fq_feat,         # 2
            f_tool,          # 3
            m_tool,          # 3
            v_tool,          # 3
            w_tool,          # 3
            ep_tool,         # 3
            er_tool,         # 3
            stall_norm,      # 1
            prev_a,          # 6
        ],
        axis=0,
    ).astype(np.float32)
    assert feat.shape == (SE2_PROPRIO_DIM,) and np.isfinite(feat).all(), f"Bad SE2 proprio: {feat.shape}"
    return feat


class WristSpatialSoftmaxEncoder(nn.Module):
    """High-res SpatialSoftmax CNN on eye-in-hand 128x128 wrist RGB (32x32 spatial grid)."""

    def __init__(self, in_h: int = 128, in_w: int = 128, out_dim: int = 128, num_kp: int = 48) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, num_kp, kernel_size=1),
        )
        fh, fw = in_h // 4, in_w // 4
        xs = torch.linspace(-1.0, 1.0, fw)
        ys = torch.linspace(-1.0, 1.0, fh)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("gx", gx.reshape(1, 1, fh * fw))
        self.register_buffer("gy", gy.reshape(1, 1, fh * fw))
        self.log_temp = nn.Parameter(torch.zeros(1))
        self.proj = nn.Sequential(
            nn.Linear(num_kp * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(
        self,
        img_u8_or_f: torch.Tensor,
        *,
        augment: bool = False,
        shift_aug: bool = True,
    ) -> torch.Tensor:
        x = img_u8_or_f.float() / 255.0
        if augment and self.training:
            b, c, h, w = x.shape
            if shift_aug:
                pad = 2
                xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
                dy = int(torch.randint(0, 2 * pad + 1, (1,)).item())
                dx = int(torch.randint(0, 2 * pad + 1, (1,)).item())
                x = xp[:, :, dy : dy + h, dx : dx + w]
            if os.environ.get("STAGE2_GENTLE_PHOTO_AUG", "0") == "1":
                gain = 1.0 + (torch.rand((b, 1, 1, 1), device=x.device) - 0.5) * 0.16
                bias = (torch.rand((b, 1, 1, 1), device=x.device) - 0.5) * 0.04
                x = torch.clamp(x * gain + bias, 0.0, 1.0)
            else:
                gain = 1.0 + (torch.rand((b, 1, 1, 1), device=x.device) - 0.5) * 0.56
                ch_gain = 1.0 + (torch.rand((b, c, 1, 1), device=x.device) - 0.5) * 0.10
                bias = (torch.rand((b, 1, 1, 1), device=x.device) - 0.5) * 0.16
                noise = torch.randn_like(x) * 0.012
                x = torch.clamp(x * gain * ch_gain + bias + noise, 0.0, 1.0)
        feat = self.conv(x)
        b, k, fh, fw = feat.shape
        temp = torch.exp(self.log_temp.clamp(-2.0, 2.0))
        prob = F.softmax(feat.reshape(b, k, fh * fw) / temp, dim=-1)
        ex = (prob * self.gx).sum(dim=-1)
        ey = (prob * self.gy).sum(dim=-1)
        kp = torch.cat([ex, ey], dim=-1)
        return self.proj(kp)


class WristSE2Actor(nn.Module):
    """Lightweight (<300k fp32) strictly SE(2)-invariant tool-frame local actor for P4 / P7.

    Inputs:
      - ``wrist_crop``: ``(B, 3, 128, 128)`` uint8/float eye-in-hand wrist RGB crop.
      - ``proprio``: ``(B, 37)`` tool-frame SE(2)-invariant contact proprioception.

    Outputs:
      - ``act6_tool``: ``(B, 6)`` in ``[-1, 1]^6`` expressed in current tool frame ``R_tool``.
      - Optional training-only ``aux_geom``: ``(B, 6)`` predicted tool-frame alignment error
        (never read or needed at inference/eval).
    """

    def __init__(
        self,
        proprio_dim: int = SE2_PROPRIO_DIM,
        wrist_dim: int = 128,
        proprio_embed_dim: int = 64,
        hidden_dim: int = 256,
        num_kp: int = 48,
        action_dim: int = 6,
    ) -> None:
        super().__init__()
        self.w_enc = WristSpatialSoftmaxEncoder(in_h=128, in_w=128, out_dim=wrist_dim, num_kp=num_kp)
        self.p_enc = nn.Sequential(
            nn.LayerNorm(proprio_dim),
            nn.Linear(proprio_dim, proprio_embed_dim),
            nn.LayerNorm(proprio_embed_dim),
            nn.SiLU(),
            nn.Linear(proprio_embed_dim, proprio_embed_dim),
            nn.LayerNorm(proprio_embed_dim),
            nn.SiLU(),
        )
        self.backbone = nn.Sequential(
            nn.Linear(wrist_dim + proprio_embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.out = nn.Linear(hidden_dim, action_dim)
        nn.init.normal_(self.out.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.out.bias)
        # Training-ONLY auxiliary tool-frame alignment regression head (unused at inference/eval)
        self.aux_geom_head = nn.Linear(hidden_dim, 6)

    def encode_trunk(
        self,
        wrist_crop: torch.Tensor,
        proprio: torch.Tensor,
        *,
        proprio_dropout_prob: float = 0.0,
        prev_act_drop_prob: float = 0.0,
        augment: bool = False,
        shift_aug: bool = True,
    ) -> torch.Tensor:
        prop = proprio
        if self.training:
            if prev_act_drop_prob > 0.0 and prop.shape[-1] >= SE2_PROPRIO_DIM:
                keep_pa = (torch.rand((prop.shape[0], 1), device=prop.device) >= prev_act_drop_prob).to(prop.dtype)
                prop = prop.clone()
                prop[:, 31:37] = prop[:, 31:37] * keep_pa
            if proprio_dropout_prob > 0.0:
                keep_p = (torch.rand((prop.shape[0], 1), device=prop.device) >= proprio_dropout_prob).to(prop.dtype)
                prop = prop * keep_p
        hw = self.w_enc(wrist_crop, augment=augment, shift_aug=shift_aug)
        hp = self.p_enc(prop)
        return self.backbone(torch.cat([hw, hp], dim=-1))

    def forward(
        self,
        wrist_crop: torch.Tensor,
        proprio: torch.Tensor,
        *,
        proprio_dropout_prob: float = 0.0,
        prev_act_drop_prob: float = 0.0,
        augment: bool = False,
        shift_aug: bool = True,
        return_aux: bool = False,
    ):
        feat = self.encode_trunk(
            wrist_crop,
            proprio,
            proprio_dropout_prob=proprio_dropout_prob,
            prev_act_drop_prob=prev_act_drop_prob,
            augment=augment,
            shift_aug=shift_aug,
        )
        act = torch.tanh(self.out(feat))
        if return_aux:
            return act, self.aux_geom_head(feat)
        return act


def tool_action_to_dq(
    kin: RobotOnlyKinematics,
    q_cur: np.ndarray,
    act6_tool: np.ndarray,
    *,
    scale_xyz_m: float = 0.0018,
    scale_rot_rad: float = 0.022,
    max_dq_rad: float = 0.025,
    damping: float = 0.008,
    exact_nullspace: bool = True,
) -> np.ndarray:
    """Map tool-frame ``act6_tool in [-1, 1]^6`` to right-arm ``dq`` via URDF Jacobian.

    Applies ``dx_world = [R_tool @ (a[:3] * scale_xyz), R_tool @ (a[3:] * scale_rot)]``
    so identical wrist visual/tactile errors produce SE(2)-equivariant world motions.
    """
    a = np.clip(np.asarray(act6_tool, dtype=np.float64).reshape(6), -1.0, 1.0)
    qc = np.asarray(q_cur, dtype=np.float64).reshape(7)
    _, R_tool = kin.fk(qc)

    dx_w = np.empty(6, dtype=np.float64)
    dx_w[:3] = R_tool @ (a[:3] * float(scale_xyz_m))
    dx_w[3:] = R_tool @ (a[3:] * float(scale_rot_rad))

    J = kin.jacobian(qc)
    sigma_min = float(np.linalg.svd(J, compute_uv=False)[-1])
    base_damp = float(damping) if exact_nullspace else 0.02
    if sigma_min < 0.015:
        t_sing = max(0.0, (0.015 - sigma_min) / 0.015)
        eff_damp = max(base_damp, base_damp + 0.025 * t_sing)
    else:
        eff_damp = base_damp
    J_pinv = J.T @ np.linalg.inv(J @ J.T + (eff_damp ** 2) * np.eye(6))
    dq = J_pinv @ dx_w

    if exact_nullspace:
        ns_scale = float(np.clip((sigma_min - 0.005) / 0.010, 0.0, 1.0))
        if ns_scale > 0.0:
            push = np.zeros(7, dtype=np.float64)
            for k in range(7):
                if (qc[k] - kin.lo[k]) < 0.12:
                    push[k] = 0.12 - (qc[k] - kin.lo[k])
                elif (kin.hi[k] - qc[k]) < 0.12:
                    push[k] = -(0.12 - (kin.hi[k] - qc[k]))
            if np.any(push != 0.0):
                N_damp = np.eye(7) - J_pinv @ J
                dq = dq + (0.15 * ns_scale) * (N_damp @ push)

    # Uniformly scale dq (never elementwise clip!) so near-singular postures preserve the
    # exact Cartesian motion direction instead of inverting coupled axes.
    max_abs = float(np.max(np.abs(dq)))
    if max_abs > float(max_dq_rad):
        dq = dq * (float(max_dq_rad) / max_abs)
    return dq.astype(np.float64)


def step_tool_frame_action(
    kin: RobotOnlyKinematics,
    task,
    q_cur: np.ndarray,
    q_tgt: np.ndarray,
    dq_step: np.ndarray,
    tau_entry: np.ndarray,
    fq_margin: np.ndarray,
    fq_slam_guard: bool,
    *,
    q_clamp_rad: float = 0.028,
    enable_admittance: bool = True,
    admittance_force_n: float = 5.5,
    fq_min_thr: float = 0.00010,
    tau_g_entry: np.ndarray | None = None,
    wrench_damping: float = 0.04,
    above_rim: bool = False,
    above_rim_admittance_n: float = 2.8,
    directional_admittance: bool = True,
    enable_tactile_x_relief: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Advance persistent ``q_tgt`` by one substep with damped admittance and finger guard.

    When ``tau_g_entry`` is provided, uses gravity-compensated damped wrench estimation
    (``estimate_tool_wrench_damped``), above-rim low-force cutoff with directional unload
    (preserving ``-Z_tool`` retract while attenuating tangential rim drag), singularity-tightened
    servo lag cap, and optional early tactile ``tool_X`` relief for held objects.

    Returns:
        Tuple ``(cmd8, new_q_tgt, f_est_n)``.
    """
    qc = np.asarray(q_cur, dtype=np.float64).reshape(7)
    qt = np.asarray(q_tgt, dtype=np.float64).reshape(7)
    dq_s = np.asarray(dq_step, dtype=np.float64).reshape(7)
    q_cl = float(q_clamp_rad)

    _, R_tool = kin.fk(qc)
    use_damped = tau_g_entry is not None
    if use_damped:
        wrench_tool, f_est_n = estimate_tool_wrench_damped(
            kin, task, qc, R_tool, tau_entry, tau_g_entry, damping=wrench_damping
        )
    else:
        wrench_tool, f_est_n = estimate_tool_wrench(kin, task, qc, R_tool, tau_entry)

    J: np.ndarray | None = None
    sigma_min: float | None = None
    if use_damped or enable_tactile_x_relief:
        J = kin.jacobian(qc)
        sigma_min = float(np.linalg.svd(J, compute_uv=False)[-1])

    # Early tactile tool_X unloading for held objects before fq_min hits the hard guard floor.
    if enable_tactile_x_relief and J is not None and sigma_min is not None and sigma_min > 0.015:
        fq_sum = float(np.sum(fq_margin))
        fq_min = float(np.min(fq_margin))
        fq_asym = float(fq_margin[0] - fq_margin[1])
        if fq_sum >= 0.00090 and fq_min < 0.00035 and abs(fq_asym) > 0.00008:
            dx_tx = float(np.clip(-0.65 * fq_asym, -0.00028, 0.00028))
            dx_relief = np.zeros(6, dtype=np.float64)
            dx_relief[:3] = R_tool[:, 0] * dx_tx
            J_pinv_r = J.T @ np.linalg.inv(J @ J.T + (0.012 ** 2) * np.eye(6))
            dq_relief = J_pinv_r @ dx_relief
            max_r = float(np.max(np.abs(dq_relief)))
            if max_r > 0.008:
                dq_relief = dq_relief * (0.008 / max_r)
            dq_s = dq_s + dq_relief

    eff_adm_n = float(above_rim_admittance_n) if (use_damped and above_rim) else float(admittance_force_n)
    if enable_admittance and f_est_n > eff_adm_n:
        qt = qc + 0.80 * (qt - qc)
        q_cl = min(q_cl, 0.0090)
        if use_damped and directional_admittance and J is not None:
            twist_w = J @ dq_s
            dp_t = R_tool.T @ twist_w[:3]
            dr_t = R_tool.T @ twist_w[3:]
            if above_rim:
                # Never block force-relieving -Z_tool retract; attenuate tangential rim drag.
                dp_new = np.array([0.10 * dp_t[0], 0.10 * dp_t[1], min(float(dp_t[2]), 0.0)], dtype=np.float64)
                dr_new = np.zeros(3, dtype=np.float64)
            else:
                # Below rim: remove force-increasing component (-f_tool) while preserving -Z_tool retract.
                f_hat = wrench_tool[:3] / max(f_est_n, 1e-6)
                proj = float(np.dot(dp_t, f_hat))
                dp_new = dp_t - min(proj, 0.0) * f_hat
                if dp_t[2] < 0.0:
                    dp_new[2] = min(float(dp_new[2]), float(dp_t[2]))
                dr_new = 0.25 * dr_t
            dx_filt = np.concatenate([R_tool @ dp_new, R_tool @ dr_new], axis=0)
            damp_a = 0.025 if (sigma_min is not None and sigma_min < 0.015) else 0.012
            J_pinv_a = J.T @ np.linalg.inv(J @ J.T + (damp_a ** 2) * np.eye(6))
            dq_s = J_pinv_a @ dx_filt
            max_a = float(np.max(np.abs(dq_s)))
            if max_a > 0.010:
                dq_s = dq_s * (0.010 / max_a)
        else:
            dq_s = np.zeros_like(dq_s)

    if sigma_min is not None and sigma_min < 0.015:
        q_cl = min(q_cl, 0.010 + 0.012 * (sigma_min / 0.015))

    diff = (qt + dq_s) - qc
    max_diff = float(np.max(np.abs(diff)))
    if max_diff > q_cl:
        diff = diff * (q_cl / max_diff)
    qt_new = np.clip(qc + diff, kin.lo + 0.002, kin.hi - 0.002)
    cmd = np.zeros(8, dtype=np.float32)
    cmd[:7] = qt_new.astype(np.float32)
    cmd[7] = clamp_gripper_command(0.98, fq_margin, fq_slam_guard, fq_min_thr=fq_min_thr)
    return cmd, qt_new, f_est_n


def load_wrist_se2_actor(ckpt_path: str | Path, device: torch.device) -> tuple[WristSE2Actor, dict]:
    """Load a frozen ``WristSE2Actor`` checkpoint and its action-scaling metadata."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    a = ck.get("args", {})
    actor = WristSE2Actor(
        proprio_dim=int(a.get("proprio_dim", SE2_PROPRIO_DIM)),
        wrist_dim=int(a.get("wrist_dim", 128)),
        proprio_embed_dim=int(a.get("proprio_embed_dim", 64)),
        hidden_dim=int(a.get("hidden_dim", 256)),
        num_kp=int(a.get("num_kp", 48)),
    ).to(device).eval()
    actor.load_state_dict(ck["actor"], strict=True)
    cfg = dict(
        scale_xyz_m=float(a.get("scale_xyz_mm", 1.8)) * 1e-3,
        scale_rot_rad=float(a.get("scale_rot_rad", 0.022)),
        q_clamp_rad=float(a.get("q_clamp_rad", 0.028)),
        max_dq_rad=float(a.get("max_dq_rad", 0.025)),
        exact_nullspace=bool(a.get("exact_nullspace", True)),
        subtask=str(a.get("subtask", ck.get("subtask", "p4_insert"))),
    )
    return actor, cfg


class WristSE2LocalSkill:
    """Closed-loop deployment controller wrapping a trained ``WristSE2Actor`` for P4 or P7."""

    # Y-first Nyquist-dense probes unified with P7: re-center at anchor first, sweep X=0 Y-slip
    # out to +-3.30 mm before probing +-0.45 mm X so in-hand Y-slip on tilted sockets is caught
    # early before cumulative rim bumps push the plug further sideways.
    _RIM_SEARCH_OFFSETS_XY_M: tuple[tuple[float, float], ...] = (
        (0.00000, 0.00000),
        (0.00000, 0.00055),
        (0.00000, -0.00055),
        (0.00000, 0.00110),
        (0.00000, -0.00110),
        (0.00000, 0.00165),
        (0.00000, -0.00165),
        (0.00000, 0.00220),
        (0.00000, -0.00220),
        (0.00000, 0.00275),
        (0.00000, -0.00275),
        (0.00000, 0.00330),
        (0.00000, -0.00330),
        (0.00045, 0.00000),
        (-0.00045, 0.00000),
        (0.00045, 0.00055),
        (-0.00045, 0.00055),
        (0.00045, -0.00055),
        (-0.00045, -0.00055),
        (0.00045, 0.00110),
        (-0.00045, 0.00110),
        (0.00045, -0.00110),
        (-0.00045, -0.00110),
        (0.00045, 0.00165),
        (-0.00045, 0.00165),
        (0.00045, -0.00165),
        (-0.00045, -0.00165),
        (0.00045, 0.00220),
        (-0.00045, 0.00220),
        (0.00045, -0.00220),
        (-0.00045, -0.00220),
    )
    # P7 primary probes: identical to _RIM_SEARCH_OFFSETS_XY_M[0:15] (finishes X=0 Y-slip sweep
    # through +-3.85 mm before probing +-0.45 mm X, catching tilted P4->P7 slip before wall hits).
    _P7_PRIMARY_OFFSETS_XY_M: tuple[tuple[float, float], ...] = (
        (0.00000, 0.00000),
        (0.00000, 0.00055),
        (0.00000, -0.00055),
        (0.00000, 0.00110),
        (0.00000, -0.00110),
        (0.00000, 0.00165),
        (0.00000, -0.00165),
        (0.00000, 0.00220),
        (0.00000, -0.00220),
        (0.00000, 0.00275),
        (0.00000, -0.00275),
        (0.00000, 0.00330),
        (0.00000, -0.00330),
        (0.00000, 0.00385),
        (0.00000, -0.00385),
        (0.00045, 0.00000),
        (-0.00045, 0.00000),
        (0.00045, 0.00055),
        (-0.00045, 0.00055),
        (0.00045, -0.00055),
        (-0.00045, -0.00055),
        (0.00045, 0.00110),
        (-0.00045, 0.00110),
        (0.00045, -0.00110),
        (-0.00045, -0.00110),
    )
    # Bounded wider P7 retry probes after +18 mm lift (strictly within ±1.35 mm X, ±3.85 mm Y,
    # well inside the 22 mm holder slot pitch; tiles combined X/Y slip and tilted P2->P7 drift
    # with no unprobed corner at ±0.45/±0.90 mm X and ±2.75..±3.85 mm Y).
    _P7_EXTENDED_OFFSETS_XY_M: tuple[tuple[float, float], ...] = (
        (0.00045, 0.00165),
        (-0.00045, 0.00165),
        (0.00045, -0.00165),
        (-0.00045, -0.00165),
        (0.00045, 0.00220),
        (-0.00045, 0.00220),
        (0.00045, -0.00220),
        (-0.00045, -0.00220),
        (0.00090, 0.00000),
        (-0.00090, 0.00000),
        (0.00090, 0.00055),
        (-0.00090, 0.00055),
        (0.00090, -0.00055),
        (-0.00090, -0.00055),
        (0.00090, 0.00110),
        (-0.00090, 0.00110),
        (0.00090, -0.00110),
        (-0.00090, -0.00110),
        (0.00045, 0.00275),
        (-0.00045, 0.00275),
        (0.00045, -0.00275),
        (-0.00045, -0.00275),
        (0.00045, 0.00330),
        (-0.00045, 0.00330),
        (0.00045, -0.00330),
        (-0.00045, -0.00330),
        (0.00090, 0.00165),
        (-0.00090, 0.00165),
        (0.00090, -0.00165),
        (-0.00090, -0.00165),
        (0.00090, 0.00220),
        (-0.00090, 0.00220),
        (0.00090, -0.00220),
        (-0.00090, -0.00220),
        (0.00090, 0.00275),
        (-0.00090, 0.00275),
        (0.00090, -0.00275),
        (-0.00090, -0.00275),
        (0.00090, 0.00330),
        (-0.00090, 0.00330),
        (0.00090, -0.00330),
        (-0.00090, -0.00330),
        (0.00000, 0.00385),
        (0.00000, -0.00385),
        (0.00045, 0.00385),
        (-0.00045, 0.00385),
        (0.00045, -0.00385),
        (-0.00045, -0.00385),
        (0.00090, 0.00385),
        (-0.00090, 0.00385),
        (0.00090, -0.00385),
        (-0.00090, -0.00385),
        (0.00135, 0.00000),
        (-0.00135, 0.00000),
        (0.00135, 0.00110),
        (-0.00135, 0.00110),
        (0.00135, -0.00110),
        (-0.00135, -0.00110),
    )

    def __init__(
        self,
        kin: RobotOnlyKinematics,
        actor: WristSE2Actor,
        cfg: dict,
        device: torch.device,
        *,
        subtask: str = "p4_insert",
        enable_p4_unjam: bool = True,
        unjam_trigger_steps: int = 180,
        max_unjam_retries: int = 33,
    ) -> None:
        self.kin = kin
        self.actor = actor.eval()
        self.cfg = dict(cfg)
        self.device = device
        self.subtask = str(subtask)
        self.enable_p4_unjam = bool(enable_p4_unjam)
        self.unjam_trigger_steps = int(unjam_trigger_steps)
        self.max_unjam_retries = int(max_unjam_retries)

        # Phase-local runtime state
        self._q_tgt: np.ndarray | None = None
        self._last_cmd_q7: np.ndarray | None = None
        self._q_hist: list[np.ndarray] = []
        self._tcp_entry: np.ndarray | None = None
        self._R_entry: np.ndarray | None = None
        self._tau_entry: np.ndarray | None = None
        self._tau_g_entry: np.ndarray | None = None
        self._target_anchor_xy: np.ndarray | None = None
        self._target_anchor_z: float = 0.825
        self._z_table_ref: float | None = None
        self._table_normal: np.ndarray = resolve_table_normal()
        self._prev_act6: np.ndarray = np.zeros(6, dtype=np.float32)
        self._pending_dq: list[np.ndarray] = []
        self._stall_steps: int = 0
        self._local_step: int = 0
        self._rim_jam_steps: int = 0
        self._unjam_retries: int = 0
        self._unjam_stage: int = 0  # 0=idle, 1=lift, 2=shift_xy, 3=probe_down, 4=p7_retry_lift
        self._unjam_stage_steps: int = 0
        self._unjam_lift_steps: int = 0
        self._unjam_target_xy: np.ndarray | None = None
        self._unjam_target_p: np.ndarray | None = None
        self._unjam_stage_q_goal: np.ndarray | None = None
        self._unjam_probe_wps: list[np.ndarray] = []
        self._unjam_probe_wp_idx: int = 0
        self._unjam_lift_start_z: float = 0.0
        self._unjam_probe_ref_z: float = 0.0
        self._unjam_probe_hit_steps: int = 0
        self._active_offsets: tuple[tuple[float, float], ...] = (
            self._RIM_SEARCH_OFFSETS_XY_M if self.subtask == "p4_insert" else self._P7_PRIMARY_OFFSETS_XY_M
        )
        self._p7_extended_done: bool = False

        # Slip-invariant free-drop, tactile seating creep, and post-seat freeze state
        self._drop_start_z: float | None = None
        self._drop_min_z: float | None = None
        self._fz_free_samples: list[float] = []
        self.free_drop_verified: bool = False
        self._prev_tcp_z: float | None = None
        self._kiss_steps: int = 0
        self.p4_creeping: bool = False
        self._p4_creep_cmd_m: float = 0.0
        self.p7_creeping: bool = False
        self._p7_creep_cmd_m: float = 0.0
        self.seat_frozen: bool = False
        self._q_seat_hold: np.ndarray | None = None
        self._p7_unload_m: float = 0.0
        self.needs_retract_retry: bool = False
        self.last_f_est_n: float = 0.0
        self.last_wrench_tool: np.ndarray = np.zeros(6, dtype=np.float64)

    def _reset_free_drop(self) -> None:
        self._drop_start_z = None
        self._drop_min_z = None
        self._fz_free_samples = []
        self.free_drop_verified = False
        self._kiss_steps = 0
        self.p4_creeping = False
        self._p4_creep_cmd_m = 0.0
        self.p7_creeping = False
        self._p7_creep_cmd_m = 0.0
        self.seat_frozen = False
        self._q_seat_hold = None
        self._p7_unload_m = 0.0

    def _fz_free_median(self) -> float:
        if not self._fz_free_samples:
            return 0.0
        return float(np.median(self._fz_free_samples[-24:]))

    def _resolve_z_table(self, x: float, y: float) -> float:
        if self._z_table_ref is not None and np.isfinite(self._z_table_ref):
            return float(self._z_table_ref)
        return float(table_z_at(float(x), float(y)))

    def _update_free_drop(self, z_rel: float, wrench_tool: np.ndarray, f_damped: float) -> None:
        if self.free_drop_verified:
            return
        rim_z_thr = 0.0055
        if -0.0055 <= z_rel <= 0.0110 and f_damped < 2.2:
            fz_up = float(-wrench_tool[2])
            if self._drop_start_z is None or self._drop_min_z is None:
                self._drop_start_z = z_rel
                self._drop_min_z = z_rel
                if f_damped < 1.6:
                    self._fz_free_samples = [fz_up]
            elif z_rel <= self._drop_min_z + 0.0018:
                if z_rel < self._drop_min_z:
                    self._drop_min_z = z_rel
                    if f_damped < 1.6:
                        self._fz_free_samples.append(fz_up)
                drop_m = self._drop_start_z - self._drop_min_z
                if (drop_m >= 0.0050 and self._drop_min_z <= rim_z_thr) or (
                    drop_m >= 0.0038 and self._drop_min_z <= 0.0020 and f_damped < 0.8
                ):
                    self.free_drop_verified = True
            else:
                self._drop_start_z = z_rel
                self._drop_min_z = z_rel
                self._fz_free_samples = [fz_up] if f_damped < 1.6 else []
        else:
            self._drop_start_z = None
            self._drop_min_z = None
            self._fz_free_samples = []

    def measure_wrench(self, task, q_cur: np.ndarray, R_cur: np.ndarray) -> tuple[np.ndarray, float]:
        """Return unified gravity-compensated damped tool wrench and force norm [N]."""
        if self._tau_entry is None or self._tau_g_entry is None:
            return np.zeros(6, dtype=np.float64), 0.0
        w_d, f_d = estimate_tool_wrench_damped(
            self.kin, task, q_cur, R_cur, self._tau_entry, self._tau_g_entry, damping=0.04
        )
        self.last_wrench_tool = w_d
        self.last_f_est_n = f_d
        return w_d, f_d

    def reset_phase(
        self,
        phase: int,
        obs: dict,
        task,
        target_est: TargetEstimate2D | None = None,
        *,
        z_table_ref: float | None = None,
    ) -> None:
        raw14 = np.asarray(obs["observation.state"][:14], dtype=np.float64)
        q_cur = raw14[6:13].copy()
        p_cur, R_cur = self.kin.fk(q_cur)
        self._q_tgt = q_cur.copy()
        self._last_cmd_q7 = q_cur.copy()
        self._q_hist = [q_cur.copy()] * 5
        self._tcp_entry = p_cur.copy()
        self._R_entry = R_cur.copy()
        self._tau_entry = np.asarray(task.d.actuator_force[_ARM_ACT_SLICE], dtype=np.float64).copy()
        self._tau_g_entry = self.kin.gravity_torque(q_cur)
        z_est = (
            float(z_table_ref)
            if (z_table_ref is not None and np.isfinite(z_table_ref))
            else getattr(target_est, "z_table_m", None)
        )
        self._z_table_ref = float(z_est) if (z_est is not None and np.isfinite(z_est)) else None
        self._table_normal = resolve_table_normal(target_est)
        if self.subtask == "p4_insert" and target_est is not None:
            self._target_anchor_xy = np.array([float(target_est.xy_m[0]), float(target_est.xy_m[1])], dtype=np.float64)
            self._target_anchor_z = (
                self._resolve_z_table(float(target_est.xy_m[0]), float(target_est.xy_m[1])) + 0.0203
            )
        else:
            self._target_anchor_xy = p_cur[:2].copy()
            self._target_anchor_z = float(p_cur[2])
        self._prev_act6 = np.zeros(6, dtype=np.float32)
        self._pending_dq = []
        self._stall_steps = 0
        self._local_step = 0
        self._rim_jam_steps = 0
        self._unjam_retries = 0
        self._unjam_stage = 0
        self._unjam_stage_steps = 0
        self._unjam_lift_steps = 0
        self._unjam_target_xy = None
        self._unjam_target_p = None
        self._unjam_stage_q_goal = None
        self._unjam_probe_wps = []
        self._unjam_probe_wp_idx = 0
        self._unjam_lift_start_z = float(p_cur[2])
        self._unjam_probe_ref_z = float(p_cur[2])
        self._unjam_probe_hit_steps = 0
        self._active_offsets = (
            self._RIM_SEARCH_OFFSETS_XY_M if self.subtask == "p4_insert" else self._P7_PRIMARY_OFFSETS_XY_M
        )
        self._p7_extended_done = False
        self._prev_tcp_z = float(p_cur[2])
        self._reset_free_drop()
        self.needs_retract_retry = False
        self.last_f_est_n = 0.0
        self.last_wrench_tool = np.zeros(6, dtype=np.float64)

    def _solve_rim_ik(self, p_goal: np.ndarray, R_goal: np.ndarray, q_seed: np.ndarray) -> np.ndarray | None:
        q_gn, ep, er = self.kin._damped_gn_ik(
            p_goal, R_goal, q_seed, damping=0.006, max_iters=30, nullspace_gain=0.0, joint_pad=0.004
        )
        if ep <= 0.0004 and er <= np.deg2rad(0.8):
            return q_gn
        q_s, info = self.kin.solve_ik(
            p_goal, R_goal, q_seed, min_interarm_m=0.023, min_self_m=0.002, min_table_m=-0.008, prefer_continuity=True
        )
        if float(info["pos_err_m"]) <= 0.0015 and float(info["rot_err_rad"]) <= np.deg2rad(2.0):
            return q_s
        return q_gn if (ep <= 0.0015 and er <= np.deg2rad(2.0)) else None

    def _start_next_rim_search(
        self,
        p_cur: np.ndarray,
        q_cur: np.ndarray | None = None,
        R_cur: np.ndarray | None = None,
    ) -> None:
        del R_cur
        assert self._tcp_entry is not None and self._R_entry is not None
        is_p4 = self.subtask == "p4_insert"
        axis_up = tool_axial_axis(table_normal=self._table_normal)
        anchor_xy = self._target_anchor_xy if self._target_anchor_xy is not None else self._tcp_entry[:2]
        anchor_z = float(self._target_anchor_z)
        z_tbl = self._resolve_z_table(float(anchor_xy[0]), float(anchor_xy[1]))
        z_nom_clear = z_tbl + (0.0155 if is_p4 else 0.0145)
        z_clear = max(float(p_cur[2]) + 0.0045, z_nom_clear) if float(p_cur[2]) < (z_tbl + 0.0125) else max(float(p_cur[2]) + 0.0020, z_nom_clear)

        idx = min(self._unjam_retries, len(self._active_offsets) - 1)
        off_x, off_y = self._active_offsets[idx]
        self._unjam_retries += 1

        # Project anchor along tool_axial_axis (+TABLE_NORMAL) to z_clear so tilted table introduces zero XY bias.
        anchor_3d = np.array([float(anchor_xy[0]), float(anchor_xy[1]), anchor_z], dtype=np.float64)
        anchor_at_z = anchor_3d + ((z_clear - anchor_3d[2]) / max(float(axis_up[2]), 1e-6)) * axis_up
        delta_w = self._R_entry @ np.array([off_x, off_y, 0.0], dtype=np.float64)
        p_stage2 = anchor_at_z + delta_w
        self._unjam_target_p = p_stage2.copy()
        self._unjam_target_xy = p_stage2[:2].copy()

        self._unjam_stage = 1
        self._unjam_stage_steps = 14
        self._unjam_lift_steps = 14
        self._unjam_lift_start_z = float(p_cur[2])
        self._unjam_probe_hit_steps = 0
        self._unjam_probe_wps = []
        self._unjam_probe_wp_idx = 0
        if q_cur is not None:
            p_stage1 = p_cur + ((z_clear - float(p_cur[2])) / max(float(axis_up[2]), 1e-6)) * axis_up
            self._unjam_stage_q_goal = self._solve_rim_ik(p_stage1, self._R_entry, q_cur)
        else:
            self._unjam_stage_q_goal = None
        self._pending_dq.clear()
        self._rim_jam_steps = 0
        self._stall_steps = 0
        self._reset_free_drop()
        self._prev_act6 = np.zeros(6, dtype=np.float32)

    def _step_rim_search(
        self,
        q_cur: np.ndarray,
        p_cur: np.ndarray,
        R_cur: np.ndarray,
        z_rel: float,
        dz_step: float,
        wrench_tool: np.ndarray,
        f_est_n: float,
        fq_margin: np.ndarray,
        fq_slam_guard: bool,
        is_p4: bool,
        task,
    ) -> np.ndarray:
        assert (
            self._q_tgt is not None
            and self._R_entry is not None
            and self._tau_entry is not None
            and self._tau_g_entry is not None
        )
        fq_thr = 0.00010 if is_p4 else 0.00014
        axis_up = tool_axial_axis(table_normal=self._table_normal)
        R_ref = self._R_entry
        self._unjam_stage_steps -= 1
        if self._unjam_stage == 4:
            # P7 extended retract-and-retry: +18 mm free-air lift, refresh (tau, tau_g), wider X/Y probes.
            cmd, self._q_tgt = step_axial_z_jacobian(
                self.kin,
                q_cur,
                self._q_tgt,
                +0.0009,
                grip_cmd=0.98,
                fq_margin=fq_margin,
                fq_slam_guard=fq_slam_guard,
                q_clamp_rad=0.018,
                max_dq_rad=0.018,
                axis_w=axis_up,
                fq_min_thr=fq_thr,
            )
            if self._unjam_stage_steps <= 0:
                # Keep the stationary free-air (tau_entry, tau_g_entry) baseline from P7 entry;
                # refreshing torque mid-lift captures velocity/PD lag and under-reports rim force.
                self._active_offsets = self._P7_EXTENDED_OFFSETS_XY_M
                self._unjam_retries = 0
                self._p7_extended_done = True
                self._q_tgt = q_cur.copy()
                self._start_next_rim_search(p_cur, q_cur)
            self._last_cmd_q7 = cmd[:7].astype(np.float64).copy()
            return cmd

        assert self._unjam_target_xy is not None and self._unjam_target_p is not None
        if self._unjam_stage == 1:
            # Stage 1: direct Cartesian-IK axial lift until genuinely unloaded in free air above the rim.
            self._unjam_lift_steps = self._unjam_stage_steps
            if self._unjam_stage_q_goal is not None:
                diff1 = self._unjam_stage_q_goal - q_cur
                max_d1 = float(np.max(np.abs(diff1)))
                step1 = diff1 * min(1.0, (0.022 if is_p4 else 0.018) / max(max_d1, 1e-9))
                self._q_tgt = np.clip(q_cur + step1, self.kin.lo + 0.002, self.kin.hi - 0.002)
                cmd = np.zeros(8, dtype=np.float32)
                cmd[:7] = self._q_tgt.astype(np.float32)
                cmd[7] = clamp_gripper_command(0.98, fq_margin, fq_slam_guard, fq_min_thr=fq_thr)
            else:
                cmd, self._q_tgt = step_axial_z_jacobian(
                    self.kin,
                    q_cur,
                    self._q_tgt,
                    +0.0010,
                    grip_cmd=0.98,
                    fq_margin=fq_margin,
                    fq_slam_guard=fq_slam_guard,
                    q_clamp_rad=0.018,
                    max_dq_rad=0.018,
                    axis_w=axis_up,
                    fq_min_thr=fq_thr,
                )
            min_clear_z_rel = 0.0145 if is_p4 else 0.0135
            z_tbl_cur = self._resolve_z_table(float(p_cur[0]), float(p_cur[1]))
            lifted_ok = (
                ((float(p_cur[2]) - self._unjam_lift_start_z) >= 0.0038 or float(self._unjam_lift_start_z) >= (z_tbl_cur + min_clear_z_rel))
                and z_rel >= min_clear_z_rel
                and f_est_n < 0.55
            )
            if lifted_ok or self._unjam_stage_steps <= 0:
                self._unjam_stage = 2
                xy_dist_m = float(np.linalg.norm(self._unjam_target_p[:2] - p_cur[:2]))
                self._unjam_stage_steps = max(14, int(np.ceil(xy_dist_m / 0.0008)) + 8)
                self._q_tgt = q_cur.copy()
                self._unjam_stage_q_goal = self._solve_rim_ik(self._unjam_target_p, R_ref, q_cur)
        elif self._unjam_stage == 2:
            # Stage 2: zero-overshoot Cartesian-IK lateral alignment in free air to Nyquist-bracketed XY.
            err_xy = self._unjam_target_p[:2] - p_cur[:2]
            if self._unjam_stage_q_goal is not None:
                diff2 = self._unjam_stage_q_goal - q_cur
                max_d2 = float(np.max(np.abs(diff2)))
                step2 = diff2 * min(1.0, (0.016 if is_p4 else 0.014) / max(max_d2, 1e-9))
                self._q_tgt = np.clip(q_cur + step2, self.kin.lo + 0.002, self.kin.hi - 0.002)
                cmd = np.zeros(8, dtype=np.float32)
                cmd[:7] = self._q_tgt.astype(np.float32)
                cmd[7] = clamp_gripper_command(0.98, fq_margin, fq_slam_guard, fq_min_thr=fq_thr)
                settled2 = float(np.linalg.norm(err_xy)) < 0.00025 and max_d2 < 0.008
            else:
                err_w = np.array([err_xy[0], err_xy[1], 0.0], dtype=np.float64)
                err_t = R_cur.T @ err_w
                act_xy = np.clip(err_t / 0.0007, -1.0, 1.0)
                rot_err_t = R_cur.T @ Rotation.from_matrix(R_ref @ R_cur.T).as_rotvec()
                act6 = np.array(
                    [
                        act_xy[0],
                        act_xy[1],
                        0.0,
                        np.clip(rot_err_t[0] / 0.02, -0.5, 0.5),
                        np.clip(rot_err_t[1] / 0.02, -0.5, 0.5),
                        np.clip(rot_err_t[2] / 0.02, -0.5, 0.5),
                    ],
                    dtype=np.float64,
                )
                dq = tool_action_to_dq(
                    self.kin, q_cur, act6, scale_xyz_m=0.0007, scale_rot_rad=0.012, max_dq_rad=0.014, exact_nullspace=True
                )
                self._q_tgt = np.clip(q_cur + dq, self.kin.lo + 0.002, self.kin.hi - 0.002)
                cmd = np.zeros(8, dtype=np.float32)
                cmd[:7] = self._q_tgt.astype(np.float32)
                cmd[7] = clamp_gripper_command(0.98, fq_margin, fq_slam_guard, fq_min_thr=fq_thr)
                settled2 = float(np.linalg.norm(err_xy)) < 0.00025
            if settled2 or self._unjam_stage_steps <= 0:
                # Pre-solve exact pure-axial Cartesian-IK probe waypoints down to z_rel = +2.0 mm
                z_tbl = self._resolve_z_table(float(self._unjam_target_p[0]), float(self._unjam_target_p[1]))
                z_bot = z_tbl + 0.0020
                dz_tot = max(0.006, float(p_cur[2]) - z_bot)
                self._unjam_stage = 3
                self._unjam_stage_steps = max(32, int(np.ceil(dz_tot / 0.00040)) + 4)
                self._unjam_probe_ref_z = float(p_cur[2])
                self._unjam_probe_hit_steps = 0
                self._q_tgt = q_cur.copy()
                self._unjam_probe_wps = []
                self._unjam_probe_wp_idx = 0
                q_seed = q_cur.copy()
                wps_p: list[np.ndarray] = []
                for k in range(1, 6):
                    pk = self._unjam_target_p - ((float(k) / 5.0) * dz_tot / max(float(axis_up[2]), 1e-6)) * axis_up
                    qk = self._solve_rim_ik(pk, R_ref, q_seed)
                    if qk is None:
                        wps_p = []
                        break
                    wps_p.append(qk)
                    q_seed = qk
                self._unjam_probe_wps = wps_p
        else:
            # Stage 3: gentle zero-slip axial Cartesian-IK drop probe (<=0.38 mm/step); abort
            # immediately on light contact above the rim (f >= 0.65 N) to prevent in-hand slip or
            # chamfer penetration, while allowing normal sliding friction (up to 1.60 N) once below
            # the rim band inside the bore/chamfer so entered plugs finish clearing z_clear_thr.
            self._update_free_drop(z_rel, wrench_tool, f_est_n)
            # Socket rim is at z_rel ~ +12.5 mm; holder rim is at z_rel ~ +9.5 mm. Drop to +5.0 mm
            # (0.5 mm below rim_z_thr=+5.5 mm) so free_drop_verified is guaranteed True before handoff.
            z_clear_thr = 0.0050
            max_retries = len(self._active_offsets) if self._p7_extended_done else min(self.max_unjam_retries, len(self._active_offsets))
            dropped_m = self._unjam_probe_ref_z - float(p_cur[2])
            above_rim_band = z_rel > (0.0095 if is_p4 else 0.0075)
            force_hit_rim = above_rim_band and f_est_n >= 0.65 and dropped_m > 0.0005
            force_hit_in = (not above_rim_band) and f_est_n >= 1.60 and dropped_m > 0.0005
            arrest_hit = dropped_m > 0.0012 and dz_step < 0.00010 and f_est_n >= (0.30 if above_rim_band else 0.65)
            dead_stop = is_p4 and above_rim_band and dropped_m > 0.0012 and dz_step < 0.00004
            if (force_hit_rim or force_hit_in or arrest_hit or dead_stop) and z_rel > z_clear_thr:
                self._unjam_probe_hit_steps += 1
            else:
                self._unjam_probe_hit_steps = 0
            hit_abort = (
                (force_hit_rim and z_rel > z_clear_thr)
                or ((force_hit_in or arrest_hit) and self._unjam_probe_hit_steps >= 2)
                or (dead_stop and self._unjam_probe_hit_steps >= 4)
            )
            if hit_abort:
                if self._unjam_retries < max_retries:
                    self._start_next_rim_search(p_cur, q_cur)
                else:
                    self._unjam_stage = 0
                    self._q_tgt = q_cur.copy()
                cmd = np.zeros(8, dtype=np.float32)
                cmd[:7] = q_cur.astype(np.float32)
                cmd[7] = clamp_gripper_command(0.98, fq_margin, fq_slam_guard, fq_min_thr=fq_thr)
            else:
                drop_step_m = 0.00038
                if self._unjam_probe_wps:
                    while self._unjam_probe_wp_idx < len(self._unjam_probe_wps) - 1:
                        if float(np.max(np.abs(self._unjam_probe_wps[self._unjam_probe_wp_idx] - q_cur))) < 0.008:
                            self._unjam_probe_wp_idx += 1
                        else:
                            break
                    diff3 = self._unjam_probe_wps[self._unjam_probe_wp_idx] - q_cur
                    max_d3 = float(np.max(np.abs(diff3)))
                    step3 = diff3 * min(1.0, 0.012 / max(max_d3, 1e-9))
                    dp3 = float(np.linalg.norm(self.kin.jacobian(q_cur)[:3] @ step3))
                    if dp3 > drop_step_m:
                        step3 = step3 * (drop_step_m / dp3)
                    self._q_tgt = np.clip(q_cur + step3, self.kin.lo + 0.002, self.kin.hi - 0.002)
                    cmd = np.zeros(8, dtype=np.float32)
                    cmd[:7] = self._q_tgt.astype(np.float32)
                    cmd[7] = clamp_gripper_command(0.98, fq_margin, fq_slam_guard, fq_min_thr=fq_thr)
                else:
                    cmd, self._q_tgt = step_axial_z_jacobian(
                        self.kin,
                        q_cur,
                        self._q_tgt,
                        -drop_step_m,
                        grip_cmd=0.98,
                        fq_margin=fq_margin,
                        fq_slam_guard=fq_slam_guard,
                        q_clamp_rad=0.012,
                        max_dq_rad=0.012,
                        axis_w=axis_up,
                        fq_min_thr=fq_thr,
                    )
                if z_rel <= z_clear_thr:
                    # Dropped inside chamfer -> both P4 and P7 continue straight into axial seating
                    # creep (with P7 wall-friction bailout at f >= 2.6 N handing back to compliant
                    # WristSE2Actor) so OOD shifted wrist views cannot stall above the slot floor.
                    self._unjam_stage = 0
                    self._unjam_lift_steps = 0
                    self._local_step = 0
                    self._rim_jam_steps = 0
                    self._q_tgt = q_cur.copy()
                    self._pending_dq.clear()
                    if self.free_drop_verified:
                        if is_p4:
                            self.p4_creeping = True
                            self._p4_creep_cmd_m = 0.0
                        else:
                            self.p7_creeping = True
                            self._p7_creep_cmd_m = 0.0
                elif self._unjam_stage_steps <= 0:
                    # Never yank out a plug that is still freely descending down a bore/slot.
                    if dropped_m > 0.0020 and dz_step >= 0.00008 and f_est_n < 0.65:
                        self._unjam_stage_steps = 12
                    elif self._unjam_retries < max_retries:
                        self._start_next_rim_search(p_cur, q_cur)
                    else:
                        self._unjam_stage = 0
                        self._unjam_lift_steps = 0
                        self._local_step = 0
                        self._rim_jam_steps = 0
                        self._q_tgt = q_cur.copy()
                        self._pending_dq.clear()
        self._last_cmd_q7 = cmd[:7].astype(np.float64).copy()
        return cmd

    def compute_action(
        self,
        phase: int,
        step: int,
        obs: dict,
        task,
        fq_margin: np.ndarray,
        fq_slam_guard: bool,
        target_est: TargetEstimate2D | None = None,
        *,
        p4_above_rim: bool = True,
        switcher_settle_steps: int = 0,
        remaining_steps: int = 3600,
        z_table_ref: float | None = None,
    ) -> np.ndarray:
        raw14 = np.asarray(obs["observation.state"][:14], dtype=np.float64)
        q_cur = raw14[6:13]
        if self._q_tgt is None:
            self.reset_phase(phase, obs, task, target_est=target_est, z_table_ref=z_table_ref)
        elif z_table_ref is not None and np.isfinite(z_table_ref):
            self._z_table_ref = float(z_table_ref)
        assert (
            self._q_tgt is not None
            and self._tcp_entry is not None
            and self._R_entry is not None
            and self._tau_entry is not None
            and self._tau_g_entry is not None
        )

        self._q_hist.append(q_cur.copy())
        if len(self._q_hist) > 5:
            self._q_hist.pop(0)
        self._stall_steps = (
            (self._stall_steps + 1) if float(np.linalg.norm(q_cur - self._q_hist[0])) < 0.0020 else 0
        )

        is_p4 = self.subtask == "p4_insert"
        fq_thr = 0.00010 if is_p4 else 0.00014
        p_cur, R_cur = self.kin.fk(q_cur)
        z_rel = float(p_cur[2] - self._resolve_z_table(float(p_cur[0]), float(p_cur[1])))
        dz_step = abs(float(p_cur[2]) - self._prev_tcp_z) if self._prev_tcp_z is not None else 1.0
        self._prev_tcp_z = float(p_cur[2])

        wrench_tool, f_est_n = self.measure_wrench(task, q_cur, R_cur)

        # Active rim-search or P7 extended retry lift (pure robot torque + table height, zero privilege)
        if self._unjam_stage > 0:
            return self._step_rim_search(
                q_cur, p_cur, R_cur, z_rel, dz_step, wrench_tool, f_est_n, fq_margin, fq_slam_guard, is_p4, task
            )

        # Update slip-invariant free-drop channel tracker
        self._update_free_drop(z_rel, wrench_tool, f_est_n)
        delta_fz = float(-wrench_tool[2]) - self._fz_free_median()
        desc_from_entry = float(self._tcp_entry[2]) - float(p_cur[2])

        # Post-seat freeze (P4: lock q_tgt = q_cur during 1.17s hold; P7: gentle shoulder unload/hold)
        if self.seat_frozen and self._q_seat_hold is not None:
            if (not is_p4) and f_est_n >= 2.0 and self._p7_unload_m < 0.0008:
                cmd_u, self._q_seat_hold = step_axial_z_jacobian(
                    self.kin,
                    q_cur,
                    self._q_seat_hold,
                    +0.00015,
                    grip_cmd=0.98,
                    fq_margin=fq_margin,
                    fq_slam_guard=fq_slam_guard,
                    q_clamp_rad=0.008,
                    max_dq_rad=0.008,
                    axis_w=tool_axial_axis(table_normal=self._table_normal),
                    fq_min_thr=fq_thr,
                )
                self._p7_unload_m += 0.00015
                self._q_tgt = self._q_seat_hold.copy()
                self._last_cmd_q7 = cmd_u[:7].astype(np.float64).copy()
                self._local_step += 1
                return cmd_u
            cmd = np.zeros(8, dtype=np.float32)
            cmd[:7] = self._q_seat_hold.astype(np.float32)
            cmd[7] = clamp_gripper_command(0.98, fq_margin, fq_slam_guard, fq_min_thr=fq_thr)
            self._q_tgt = self._q_seat_hold.copy()
            self._last_cmd_q7 = cmd[:7].astype(np.float64).copy()
            self._local_step += 1
            return cmd

        # Match free-drop threshold (+5.5 mm) plus 0.7 mm headroom so OOD actor pull-back inside a
        # verified bore is caught immediately with zero dead zone.
        p4_seat_z_thr = 0.0062
        if is_p4 and self.free_drop_verified and z_rel <= p4_seat_z_thr and desc_from_entry >= 0.015:
            if delta_fz >= 1.85 and dz_step < 0.00006:
                self._kiss_steps += 1
            else:
                self._kiss_steps = 0
            if self._kiss_steps >= 3 or z_rel <= -0.0045 or self._p4_creep_cmd_m >= 0.0095 or (self.p4_creeping and f_est_n >= 4.5):
                self.seat_frozen = True
                self.p4_creeping = False
                self._q_seat_hold = q_cur.copy()
                self._q_tgt = q_cur.copy()
                self._pending_dq.clear()
                cmd = np.zeros(8, dtype=np.float32)
                cmd[:7] = self._q_seat_hold.astype(np.float32)
                cmd[7] = clamp_gripper_command(0.98, fq_margin, fq_slam_guard, fq_min_thr=fq_thr)
                self._last_cmd_q7 = cmd[:7].astype(np.float64).copy()
                self._local_step += 1
                return cmd

            # Engage pure-axial seating creep once either (a) deep inside the rigid bore
            # (z_rel <= +3.8 mm, preventing late WristSE2Actor wrist-twist bending against bore walls)
            # or (b) actor stalls/pulls back anywhere inside the verified bore (z_rel <= +6.2 mm).
            if (not self.p4_creeping) and (
                z_rel <= 0.0038
                or (self._local_step >= 10 and float(self._prev_act6[2]) < 0.08 and delta_fz < 1.4)
            ):
                self.p4_creeping = True
                self._q_tgt = q_cur.copy()
                self._pending_dq.clear()
            if self.p4_creeping:
                cmd, self._q_tgt = step_axial_z_jacobian(
                    self.kin,
                    q_cur,
                    self._q_tgt,
                    -0.00025,
                    grip_cmd=0.98,
                    fq_margin=fq_margin,
                    fq_slam_guard=fq_slam_guard,
                    q_clamp_rad=0.012,
                    max_dq_rad=0.012,
                    axis_w=tool_axial_axis(table_normal=self._table_normal),
                    fq_min_thr=fq_thr,
                )
                self._p4_creep_cmd_m += 0.00025
                self._last_cmd_q7 = cmd[:7].astype(np.float64).copy()
                self._local_step += 1
                return cmd

        if (not is_p4) and self.free_drop_verified and z_rel <= 0.0055 and desc_from_entry >= 0.014:
            # Only allow P7 post-seat freeze near the true holder floor (z_rel <= -1.8 mm) so a
            # brief wall rub higher in the 18 mm slot cannot freeze the plug above bottom. During
            # axial p7_creeping, require either nominal floor depth (z_rel <= -2.6 mm) or stronger
            # floor contact so steady ~1.9 N tilted wall friction above -2.6 mm does not freeze early.
            if self.p7_creeping:
                floor_kiss = (
                    (z_rel <= -0.0026 and (delta_fz >= 1.4 or f_est_n >= 2.2))
                    or (z_rel <= -0.0018 and (delta_fz >= 1.8 or f_est_n >= 2.8))
                ) and dz_step < 0.00006
            else:
                floor_kiss = z_rel <= -0.0018 and (delta_fz >= 1.4 or f_est_n >= 1.75) and dz_step < 0.00006
            if floor_kiss:
                self._kiss_steps += 1
            else:
                self._kiss_steps = 0
            if (
                self._kiss_steps >= 3
                or z_rel <= -0.0050
                or self._p7_creep_cmd_m >= 0.0110
                or (self.p7_creeping and z_rel <= -0.0018 and f_est_n >= 4.0)
            ):
                self.seat_frozen = True
                self.p7_creeping = False
                self._q_seat_hold = q_cur.copy()
                self._q_tgt = q_cur.copy()
                self._pending_dq.clear()
                cmd = np.zeros(8, dtype=np.float32)
                cmd[:7] = self._q_seat_hold.astype(np.float32)
                cmd[7] = clamp_gripper_command(0.98, fq_margin, fq_slam_guard, fq_min_thr=fq_thr)
                self._last_cmd_q7 = cmd[:7].astype(np.float64).copy()
                self._local_step += 1
                return cmd

            # If creeping hits rising wall friction above the floor band, hand back to compliant actor.
            if self.p7_creeping and z_rel > -0.0018 and f_est_n >= 2.6:
                self.p7_creeping = False
                self._q_tgt = q_cur.copy()
                self._pending_dq.clear()

            # Tactile P7 seating creep: engage pure-axial creep once unwedged (f < 1.25 N) deep
            # inside the verified holder slot (z_rel <= +2.2 mm, or on actor pullback <= +3.0 mm);
            # if still straightening against a wall (f >= 1.25 N), stay in compliant XY actor.
            if (
                (not self.p7_creeping)
                and f_est_n < 1.25
                and delta_fz < 1.4
                and (
                    z_rel <= 0.0022
                    or (self._local_step >= 10 and float(self._prev_act6[2]) < 0.08)
                )
            ):
                self.p7_creeping = True
                self._q_tgt = q_cur.copy()
                self._pending_dq.clear()
            if self.p7_creeping:
                cmd, self._q_tgt = step_axial_z_jacobian(
                    self.kin,
                    q_cur,
                    self._q_tgt,
                    -0.00025,
                    grip_cmd=0.98,
                    fq_margin=fq_margin,
                    fq_slam_guard=fq_slam_guard,
                    q_clamp_rad=0.012,
                    max_dq_rad=0.012,
                    axis_w=tool_axial_axis(table_normal=self._table_normal),
                    fq_min_thr=fq_thr,
                )
                self._p7_creep_cmd_m += 0.00025
                self._last_cmd_q7 = cmd[:7].astype(np.float64).copy()
                self._local_step += 1
                return cmd

        # Early slip-preventing rim-jam detection: abort before rim force tilts the held plug.
        rim_z_thr = 0.0055
        rim_f_thr = (1.80 if z_rel > 0.0085 else 2.0) if is_p4 else (1.55 if z_rel > 0.0065 else 2.0)
        if z_rel > rim_z_thr and f_est_n >= rim_f_thr:
            self._rim_jam_steps += 1
        elif z_rel <= rim_z_thr - 0.0015:
            self._rim_jam_steps = 0
        elif f_est_n < rim_f_thr - 0.35:
            self._rim_jam_steps = max(0, self._rim_jam_steps - 1)

        jam_steps_req = (5 if z_rel > 0.0085 else 10) if is_p4 else (4 if z_rel > 0.0065 else 10)
        corridor_ref_xy = (
            self._target_anchor_xy if (is_p4 and self._target_anchor_xy is not None) else self._tcp_entry[:2]
        )
        rot_drift_rad = float(np.linalg.norm(Rotation.from_matrix(self._R_entry.T @ R_cur).as_rotvec()))
        corridor_drift = (
            (not self.free_drop_verified)
            and z_rel > rim_z_thr
            and (
                float(np.linalg.norm(p_cur[:2] - corridor_ref_xy)) > 0.0085
                or rot_drift_rad > np.deg2rad(6.0)
            )
        )
        jam_detected = (self._rim_jam_steps >= jam_steps_req) or corridor_drift
        timeout_above_rim = (
            self._local_step >= self.unjam_trigger_steps
            and switcher_settle_steps < 5
            and (z_rel > rim_z_thr)
            and (p4_above_rim if is_p4 else True)
        )
        max_retries = len(self._active_offsets) if self._p7_extended_done else min(self.max_unjam_retries, len(self._active_offsets))
        # Safe hover hold if all rim retries + outer retries are exhausted with no verified drop:
        # prevents blind actor downward crushing that pops the plug onto the table.
        exhausted_unverified = (
            self.enable_p4_unjam
            and (not self.free_drop_verified)
            and self._unjam_retries >= max_retries
            and (self.needs_retract_retry if is_p4 else self._p7_extended_done)
        )
        if exhausted_unverified:
            if z_rel < 0.015:
                cmd, self._q_tgt = step_axial_z_jacobian(
                    self.kin,
                    q_cur,
                    self._q_tgt,
                    +0.0007,
                    grip_cmd=0.98,
                    fq_margin=fq_margin,
                    fq_slam_guard=fq_slam_guard,
                    q_clamp_rad=0.014,
                    max_dq_rad=0.014,
                    axis_w=tool_axial_axis(table_normal=self._table_normal),
                    fq_min_thr=fq_thr,
                )
            else:
                cmd = np.zeros(8, dtype=np.float32)
                cmd[:7] = q_cur.astype(np.float32)
                cmd[7] = clamp_gripper_command(0.98, fq_margin, fq_slam_guard, fq_min_thr=fq_thr)
                self._q_tgt = q_cur.copy()
            self._last_cmd_q7 = cmd[:7].astype(np.float64).copy()
            self._local_step += 1
            return cmd

        if self.enable_p4_unjam and (jam_detected or timeout_above_rim):
            if self._unjam_retries < max_retries:
                self._start_next_rim_search(p_cur, q_cur, R_cur)
                return self._step_rim_search(
                    q_cur, p_cur, R_cur, z_rel, dz_step, wrench_tool, f_est_n, fq_margin, fq_slam_guard, is_p4, task
                )
            if not self.free_drop_verified:
                if is_p4:
                    self.needs_retract_retry = True
                elif (not self._p7_extended_done) and remaining_steps > 480:
                    # Trigger +18 mm P7 retract-and-retry with wider X/Y probes
                    self._unjam_stage = 4
                    self._unjam_stage_steps = 20
                    self._pending_dq.clear()
                    self._rim_jam_steps = 0
                    self._reset_free_drop()
                    self._q_tgt = q_cur.copy()
                    return self._step_rim_search(
                        q_cur, p_cur, R_cur, z_rel, dz_step, wrench_tool, f_est_n, fq_margin, fq_slam_guard, is_p4, task
                    )
        elif (
            self.enable_p4_unjam
            and self._unjam_retries >= max_retries
            and (not self.free_drop_verified)
            and self._local_step >= (45 if is_p4 else 12)
            and z_rel > rim_z_thr
        ):
            if is_p4:
                self.needs_retract_retry = True
            elif (not self._p7_extended_done) and remaining_steps > 480:
                self._unjam_stage = 4
                self._unjam_stage_steps = 20
                self._pending_dq.clear()
                self._rim_jam_steps = 0
                self._reset_free_drop()
                self._q_tgt = q_cur.copy()
                return self._step_rim_search(
                    q_cur, p_cur, R_cur, z_rel, dz_step, wrench_tool, f_est_n, fq_margin, fq_slam_guard, is_p4, task
                )

        if not self._pending_dq:
            w_crop = render_wrist_hires_128(task)
            p_feat = extract_se2_tool_proprio(
                self.kin,
                task,
                raw14,
                self._last_cmd_q7,
                self._q_hist[0],
                self._tcp_entry,
                self._R_entry,
                self._tau_entry,
                self._stall_steps,
                self._prev_act6,
                z_table_ref=self._z_table_ref,
            )
            with torch.no_grad():
                act6 = (
                    self.actor(
                        torch.from_numpy(w_crop[None]).to(self.device),
                        torch.from_numpy(p_feat[None]).to(self.device),
                    )[0]
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
            # Without a verified bore drop, never drive downward under contact near/below the rim.
            if not self.free_drop_verified:
                if z_rel <= (0.0020 if is_p4 else 0.0010):
                    act6[2] = min(float(act6[2]), -0.15)
                elif z_rel <= (0.0065 if is_p4 else 0.0055) and f_est_n >= 1.5:
                    act6[2] = min(float(act6[2]), 0.0)
            elif is_p4:
                # Inside verified P4 bore: keep compliant XY centering and axial descent, but zero
                # wrist rotations so the actor cannot torque the plug against rigid bore walls.
                act6[3:6] = 0.0
            else:
                # Inside verified P7 holder slot: zero wrist rotations so the actor cannot torque
                # the fingers off the plug, and forbid upward pullback above the floor band.
                act6[3:6] = 0.0
                if 0.0003 < z_rel <= 0.0040 and f_est_n < 2.5:
                    act6[2] = max(float(act6[2]), 0.20)
                elif 0.0040 < z_rel <= 0.0060 and f_est_n < 2.5:
                    act6[2] = max(float(act6[2]), 0.05)
                elif -0.0018 < z_rel <= 0.0003 and 1.25 <= f_est_n < 2.8:
                    act6[2] = max(float(act6[2]), 0.12)
            dq = tool_action_to_dq(
                self.kin,
                q_cur,
                act6,
                scale_xyz_m=self.cfg["scale_xyz_m"],
                scale_rot_rad=self.cfg["scale_rot_rad"],
                max_dq_rad=self.cfg["max_dq_rad"],
                exact_nullspace=self.cfg["exact_nullspace"],
            )
            self._prev_act6 = act6.copy()
            self._pending_dq = [0.5 * dq, 0.5 * dq]

        dq_step = self._pending_dq.pop(0)
        cmd, self._q_tgt, self.last_f_est_n = step_tool_frame_action(
            self.kin,
            task,
            q_cur,
            self._q_tgt,
            dq_step,
            self._tau_entry,
            fq_margin,
            fq_slam_guard,
            q_clamp_rad=self.cfg["q_clamp_rad"],
            enable_admittance=True,
            admittance_force_n=5.5,
            fq_min_thr=fq_thr,
            tau_g_entry=self._tau_g_entry,
            wrench_damping=0.04,
            above_rim=(z_rel > rim_z_thr),
            above_rim_admittance_n=2.8,
            directional_admittance=True,
            enable_tactile_x_relief=True,
        )
        self._last_cmd_q7 = cmd[:7].astype(np.float64).copy()
        self._local_step += 1
        return cmd


class WideP1P2GraspController:
    """SE(2)-invariant Stage B wrist-aligned compliant P1 approach + P2 grasp-and-lift.

    Uses tilted ``table_z_at(x, y) - 0.0025 m`` (centering fingers on the USB overmold with
    ``+7.2 mm`` clearance above the holder rim everywhere on the workbench), smooth
    position-before-force pinch (``0 -> 0.94 -> 0.98``), ``fq_slam_guard``, and pure axial ``+Z`` lift.
    """

    def __init__(
        self,
        kin: RobotOnlyKinematics,
        *,
        grasp_z_offset_m: float = -0.0025,
        descend_step_m: float = 0.00085,
        lift_target_dz_m: float = 0.036,
        lift_step_m: float = 0.00095,
        stage1_pinch_steps: int = 44,
        center_hold_steps: int = 12,
        max_center_hold_steps: int = 48,
        stage2_force_steps: int = 12,
        close_confirm_steps: int = 10,
        contact_force_guard_n: float = 15.0,
    ) -> None:
        self.kin = kin
        self.grasp_z_offset_m = float(grasp_z_offset_m)
        self.descend_step_m = float(descend_step_m)
        self.lift_target_dz_m = float(lift_target_dz_m)
        self.lift_step_m = float(lift_step_m)
        self.stage1_pinch_steps = int(stage1_pinch_steps)
        self.center_hold_steps = int(center_hold_steps)
        self.max_center_hold_steps = int(max_center_hold_steps)
        self.stage2_force_steps = int(stage2_force_steps)
        self.close_confirm_steps = int(close_confirm_steps)
        self.contact_force_guard_n = float(contact_force_guard_n)

        self._q_tgt: np.ndarray | None = None
        self._q_hold: np.ndarray | None = None
        self._tau_free: np.ndarray | None = None
        self._tau_g_free: np.ndarray | None = None
        self._xy_target: np.ndarray | None = None
        self._R_target: np.ndarray | None = None
        self._table_normal: np.ndarray = resolve_table_normal()
        self._z_grasp_target: float = 0.7985
        self._z_grasp_actual: float = 0.7985
        self._p1_waypoints: list[np.ndarray] = []
        self._p1_wp_idx: int = 0
        self._p2_lift_waypoints: list[np.ndarray] = []
        self._p2_lift_idx: int = 0
        self._p_hold: np.ndarray | None = None
        self._R_hold: np.ndarray | None = None
        self._p_lift_start: np.ndarray | None = None
        self._cum_center_dx_m: float = 0.0
        self._close_step: int = 0
        self._center_steps: int = 0
        self._center_done: bool = False
        self._force_step: int = 0
        self._firm_steps: int = 0
        self._lifting: bool = False

    def reset_phase(
        self,
        phase: int,
        obs: dict,
        task,
        target_est: TargetEstimate2D | None = None,
        *,
        z_table_ref: float | None = None,
    ) -> None:
        raw14 = np.asarray(obs["observation.state"][:14], dtype=np.float64)
        q_cur = raw14[6:13].copy()
        p_cur, R_cur = self.kin.fk(q_cur)
        self._q_tgt = q_cur.copy()
        self._q_hold = q_cur.copy()
        self._tau_free = np.asarray(task.d.actuator_force[_ARM_ACT_SLICE], dtype=np.float64).copy()
        self._tau_g_free = self.kin.gravity_torque(q_cur)
        self._table_normal = resolve_table_normal(target_est)

        if phase == 1:
            if target_est is not None:
                self._xy_target = np.array([float(target_est.xy_m[0]), float(target_est.xy_m[1])], dtype=np.float64)
                self._R_target = target_rotation_from_yaw(target_est.yaw_rad, table_normal=self._table_normal)
            else:
                self._xy_target = p_cur[:2].copy()
                self._R_target = R_cur.copy()
            z_t = resolve_table_z(self._xy_target, target_est, z_table_ref)
            self._z_grasp_target = z_t + self.grasp_z_offset_m
            # Pre-solve exact bounded-TRF Cartesian-IK axial descent along -tool_axial_axis() so
            # TCP stays centered to < 0.3 mm even near the q[3]=1.44 elbow extension wall.
            self._p1_waypoints = []
            self._p1_wp_idx = 0
            n_wp = 8
            q_seed = q_cur.copy()
            wps: list[np.ndarray] = []
            ok_ik = True
            axis_up = tool_axial_axis(table_normal=self._table_normal)
            # Project holder_est.xy_m (seated plug tip at z_t + 5.4 mm) along tilt delta down to
            # grasp TCP height so fingers stay centered on tilted plugs (bit-exact on nominal table).
            d_tip_to_grasp = self.grasp_z_offset_m - 0.00540
            delta_n = axis_up - TABLE_NORMAL
            p_grasp_end = np.array(
                [
                    float(self._xy_target[0]) + d_tip_to_grasp * float(delta_n[0]),
                    float(self._xy_target[1]) + d_tip_to_grasp * float(delta_n[1]),
                    self._z_grasp_target,
                ],
                dtype=np.float64,
            )
            dz_p1 = max(0.0, float(p_cur[2]) - self._z_grasp_target)
            p_start_ax = p_grasp_end + (dz_p1 / max(float(axis_up[2]), 1e-6)) * axis_up
            for k in range(1, n_wp + 1):
                s = float(k) / float(n_wp)
                pk = (1.0 - s) * p_start_ax + s * p_grasp_end
                qk, info_k = self.kin.solve_ik(
                    pk, self._R_target, q_seed, min_table_m=-0.005, allow_pos_priority=True
                )
                if float(info_k["pos_err_m"]) > 0.0015 or float(info_k["rot_err_rad"]) > np.deg2rad(2.5):
                    ok_ik = False
                    break
                wps.append(qk)
                q_seed = qk
            if ok_ik and wps:
                self._p1_waypoints = wps
        elif phase == 2:
            self._z_grasp_actual = float(p_cur[2])
            self._p_hold = p_cur.copy()
            self._R_hold = R_cur.copy()
            self._p_lift_start = p_cur.copy()
            self._cum_center_dx_m = 0.0
            self._p2_lift_waypoints = []
            self._p2_lift_idx = 0
            self._close_step = 0
            self._center_steps = 0
            self._center_done = False
            self._force_step = 0
            self._firm_steps = 0
            self._lifting = False

    def _step_p1(self, q_cur: np.ndarray, task) -> np.ndarray:
        assert (
            self._q_tgt is not None
            and self._xy_target is not None
            and self._R_target is not None
            and self._tau_free is not None
            and self._tau_g_free is not None
        )
        p_cur, R_cur = self.kin.fk(q_cur)
        w_d, f_n = estimate_tool_wrench_damped(
            self.kin, task, q_cur, R_cur, self._tau_free, self._tau_g_free, damping=0.05
        )
        contact_blocked = f_n > self.contact_force_guard_n or abs(float(w_d[2])) > 12.0

        if self._p1_waypoints:
            if contact_blocked:
                cmd = np.zeros(8, dtype=np.float32)
                cmd[:7] = q_cur.astype(np.float32)
                cmd[7] = 0.0
                return cmd
            while self._p1_wp_idx < len(self._p1_waypoints) - 1:
                if float(np.max(np.abs(self._p1_waypoints[self._p1_wp_idx] - q_cur))) < 0.012:
                    self._p1_wp_idx += 1
                else:
                    break
            q_goal = self._p1_waypoints[self._p1_wp_idx]
            diff = q_goal - q_cur
            max_abs = float(np.max(np.abs(diff)))
            step_dq = diff * min(1.0, 0.016 / max(max_abs, 1e-9))
            self._q_tgt = np.clip(q_cur + step_dq, self.kin.lo + 0.002, self.kin.hi - 0.002)
            cmd = np.zeros(8, dtype=np.float32)
            cmd[:7] = self._q_tgt.astype(np.float32)
            cmd[7] = 0.0
            return cmd

        err_xy = self._xy_target - p_cur[:2]
        dx_xy = np.clip(0.35 * err_xy, -0.0008, 0.0008)
        err_z = self._z_grasp_target - float(p_cur[2])
        dz = 0.0 if (contact_blocked and err_z < 0.0) else float(np.clip(0.45 * err_z, -self.descend_step_m, self.descend_step_m))
        drot = np.clip(0.30 * Rotation.from_matrix(self._R_target @ R_cur.T).as_rotvec(), -0.015, 0.015)

        dx_w = np.array([dx_xy[0], dx_xy[1], dz, drot[0], drot[1], drot[2]], dtype=np.float64)
        J = self.kin.jacobian(q_cur)
        sigma_min = float(np.linalg.svd(J, compute_uv=False)[-1])
        eff_damp = 0.010 if sigma_min >= 0.015 else (0.010 + 0.025 * (0.015 - sigma_min) / 0.015)
        J_pinv = J.T @ np.linalg.inv(J @ J.T + (eff_damp ** 2) * np.eye(6))
        dq = J_pinv @ dx_w

        ns_scale = float(np.clip((sigma_min - 0.005) / 0.010, 0.0, 1.0))
        if ns_scale > 0.0:
            push = np.zeros(7, dtype=np.float64)
            for k in range(7):
                if (q_cur[k] - self.kin.lo[k]) < 0.12:
                    push[k] = 0.12 - (q_cur[k] - self.kin.lo[k])
                elif (self.kin.hi[k] - q_cur[k]) < 0.12:
                    push[k] = -(0.12 - (self.kin.hi[k] - q_cur[k]))
            if np.any(push != 0.0):
                N_damp = np.eye(7) - J_pinv @ J
                dq = dq + (0.15 * ns_scale) * (N_damp @ push)

        max_dq = float(np.max(np.abs(dq)))
        if max_dq > 0.018:
            dq = dq * (0.018 / max_dq)
        diff_t = (self._q_tgt + dq) - q_cur
        max_dt = float(np.max(np.abs(diff_t)))
        if max_dt > 0.020:
            diff_t = diff_t * (0.020 / max_dt)
        self._q_tgt = np.clip(q_cur + diff_t, self.kin.lo + 0.002, self.kin.hi - 0.002)
        cmd = np.zeros(8, dtype=np.float32)
        cmd[:7] = self._q_tgt.astype(np.float32)
        cmd[7] = 0.0
        return cmd

    def _step_p2(self, raw14: np.ndarray, fq_margin: np.ndarray, fq_slam_guard: bool) -> np.ndarray:
        assert self._q_hold is not None and self._q_tgt is not None
        q_cur = raw14[6:13].astype(np.float64)
        grip_meas = float(raw14[13])
        fq_sum = float(np.sum(fq_margin))
        fq_min = float(np.min(fq_margin))

        if not self._lifting:
            self._close_step += 1
            # 3-stage tactile self-centering pinch (100% real Dex1-1 encoders, zero privilege):
            #   1) Ramp position-mode 0.0 -> 0.969 (< 0.97 force mode) for gentle initial touch.
            #   2) Hold at 0.969 while self-centering TCP along tool X from (fq_m[0] - fq_m[1])
            #      until |fq_asym| < 0.05 mm (up to max_center_hold_steps) so off-center contact
            #      never wedges the plug nose into the rigid holder wall when force mode activates.
            #   3) Smoothly engage 0.969 -> 0.980 force mode while continuing mild tool-X compliance.
            s1_end = self.stage1_pinch_steps
            fq_asym = float(fq_margin[0] - fq_margin[1])
            if self._close_step <= s1_end:
                grip_des = 0.969 * (float(self._close_step) / max(float(s1_end), 1.0))
                ramp_done = False
                center_gain = 1.2 if self._close_step >= (s1_end - 8) else 0.0
            elif not self._center_done:
                self._center_steps += 1
                grip_des = 0.969
                ramp_done = False
                center_gain = 2.0
                if (
                    self._center_steps >= self.center_hold_steps and abs(fq_asym) < 0.00005
                ) or self._center_steps >= self.max_center_hold_steps:
                    self._center_done = True
            else:
                self._force_step += 1
                s2 = min(1.0, float(self._force_step) / max(float(self.stage2_force_steps), 1.0))
                grip_des = 0.969 + 0.011 * s2
                ramp_done = s2 >= 1.0
                center_gain = 0.9

            # Tactile encoder centering strictly along tool X via zero-drift Cartesian IK:
            # finger_1 (fq[0]) sits on -X_tool, so fq_m[0] > fq_m[1] shifts p_hold along -X_tool
            # with zero parasitic Y/Z drift even near the q[3]=1.44 elbow extension wall.
            if (
                center_gain > 0.0
                and abs(fq_asym) > 0.00003
                and self._p_hold is not None
                and self._R_hold is not None
            ):
                dx_t_x = float(np.clip(-center_gain * fq_asym, -0.00035, 0.00035))
                new_cum = float(np.clip(self._cum_center_dx_m + dx_t_x, -0.0018, 0.0018))
                dx_eff = new_cum - self._cum_center_dx_m
                if abs(dx_eff) > 1e-6:
                    p_cand = self._p_hold + self._R_hold @ np.array([dx_eff, 0.0, 0.0], dtype=np.float64)
                    q_cand, ep_c, er_c = self.kin._damped_gn_ik(
                        p_cand, self._R_hold, self._q_hold, damping=0.004, max_iters=20, nullspace_gain=0.0, joint_pad=0.004
                    )
                    if ep_c < 0.0005 and er_c < np.deg2rad(1.0):
                        self._p_hold = p_cand
                        self._cum_center_dx_m = new_cum
                        diff_h = q_cand - q_cur
                        max_dh = float(np.max(np.abs(diff_h)))
                        if max_dh > 0.012:
                            diff_h = diff_h * (0.012 / max_dh)
                        self._q_hold = np.clip(q_cur + diff_h, self.kin.lo + 0.002, self.kin.hi - 0.002)
                    else:
                        # Wall fallback (e.g. q[3] near 1.48): pure tool-X damped step without nullspace drift.
                        dx_wall = float(np.clip(-center_gain * fq_asym, -0.00045, 0.00045))
                        dq_ctr = tool_action_to_dq(
                            self.kin,
                            q_cur,
                            np.array([dx_wall / 0.001, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
                            scale_xyz_m=0.001,
                            scale_rot_rad=0.0,
                            max_dq_rad=0.010,
                            damping=0.008,
                            exact_nullspace=False,
                        )
                        diff_h = (self._q_hold + dq_ctr) - q_cur
                        max_dh = float(np.max(np.abs(diff_h)))
                        if max_dh > 0.012:
                            diff_h = diff_h * (0.012 / max_dh)
                        self._q_hold = np.clip(q_cur + diff_h, self.kin.lo + 0.002, self.kin.hi - 0.002)

            cmd_grip = clamp_gripper_command(grip_des, fq_margin, fq_slam_guard)
            if grip_des >= 0.85 and cmd_grip < 0.10:
                self._close_step = max(0, s1_end - 8)
                self._center_steps = 0
                self._center_done = False
                self._force_step = 0
                self._firm_steps = 0
            else:
                firm_now = ramp_done and grip_meas >= 0.80 and fq_sum >= 0.00110 and fq_min >= 0.00028
                self._firm_steps = (self._firm_steps + 1) if firm_now else 0
            if self._firm_steps >= self.close_confirm_steps:
                self._lifting = True
                self._q_tgt = q_cur.copy()
                p_cur, R_cur = self.kin.fk(q_cur)
                self._z_grasp_actual = float(p_cur[2])
                self._p_lift_start = p_cur.copy()
                # Pre-solve exact Cartesian-IK axial lift along +tool_axial_axis() (+TABLE_NORMAL)
                # with dense 2 mm waypoints over the first 12 mm slot breakaway.
                self._p2_lift_waypoints = []
                self._p2_lift_idx = 0
                q_seed = q_cur.copy()
                wps_l: list[np.ndarray] = []
                ok_l = True
                axis_up = tool_axial_axis(table_normal=self._table_normal)
                breakaway_m = min(0.012, self.lift_target_dz_m)
                dists = [
                    *(breakaway_m * (float(k) / 6.0) for k in range(1, 7)),
                    *(breakaway_m + (self.lift_target_dz_m - breakaway_m) * (float(k) / 6.0) for k in range(1, 7)),
                ]
                for dist_k in dists:
                    pk = p_cur + (dist_k / max(float(axis_up[2]), 1e-6)) * axis_up
                    qk, info_k = self.kin.solve_ik(pk, R_cur, q_seed, min_table_m=-0.005)
                    if float(info_k["pos_err_m"]) > 0.0015 or float(info_k["rot_err_rad"]) > np.deg2rad(2.0):
                        ok_l = False
                        break
                    wps_l.append(qk)
                    q_seed = qk
                if ok_l and wps_l:
                    self._p2_lift_waypoints = wps_l

            cmd = np.zeros(8, dtype=np.float32)
            cmd[:7] = self._q_hold.astype(np.float32)
            cmd[7] = cmd_grip
            return cmd

        p_cur, _ = self.kin.fk(q_cur)
        axis_up = tool_axial_axis(table_normal=self._table_normal)
        lifted_m = (
            float(np.dot(p_cur - self._p_lift_start, axis_up))
            if self._p_lift_start is not None
            else (float(p_cur[2]) - self._z_grasp_actual)
        )
        in_breakaway = lifted_m < 0.012

        if self._p2_lift_waypoints:
            wp_tol = 0.008 if in_breakaway else 0.014
            while self._p2_lift_idx < len(self._p2_lift_waypoints) - 1:
                if float(np.max(np.abs(self._p2_lift_waypoints[self._p2_lift_idx] - self._q_tgt))) < wp_tol:
                    self._p2_lift_idx += 1
                else:
                    break
            # Advance persistent _q_tgt smoothly along waypoints at 0.35 mm/step during first 12 mm
            # breakaway (bounded servo lag <= 0.016 rad) so PD smoothly overcomes static slot friction
            # without yanking or stalling.
            diff_l = self._p2_lift_waypoints[self._p2_lift_idx] - self._q_tgt
            max_dl = float(np.max(np.abs(diff_l)))
            dq_cap = 0.012 if in_breakaway else 0.018
            step_l = diff_l * min(1.0, dq_cap / max(max_dl, 1e-9))
            if in_breakaway:
                dp_step = float(np.linalg.norm(self.kin.jacobian(q_cur)[:3] @ step_l))
                if dp_step > 0.00035:
                    step_l = step_l * (0.00035 / dp_step)
            lag = (self._q_tgt + step_l) - q_cur
            max_lag = float(np.max(np.abs(lag)))
            lag_cap = 0.016 if in_breakaway else 0.022
            if max_lag > lag_cap:
                lag = lag * (lag_cap / max_lag)
            self._q_tgt = np.clip(q_cur + lag, self.kin.lo + 0.002, self.kin.hi - 0.002)
            cmd = np.zeros(8, dtype=np.float32)
            cmd[:7] = self._q_tgt.astype(np.float32)
            cmd[7] = clamp_gripper_command(0.98, fq_margin, fq_slam_guard)
            return cmd

        rem_z = (self._z_grasp_actual + self.lift_target_dz_m) - float(p_cur[2])
        step_cap = 0.00035 if in_breakaway else self.lift_step_m
        dz_cmd = float(np.clip(0.35 * rem_z, 0.0, step_cap))
        cmd, self._q_tgt = step_axial_z_jacobian(
            self.kin,
            q_cur,
            self._q_tgt,
            dz_cmd,
            grip_cmd=0.98,
            fq_margin=fq_margin,
            fq_slam_guard=fq_slam_guard,
            q_clamp_rad=0.012 if in_breakaway else 0.018,
            max_dq_rad=0.012 if in_breakaway else 0.018,
            axis_w=axis_up,
        )
        return cmd

    def compute_action(
        self,
        phase: int,
        step: int,
        obs: dict,
        task,
        fq_margin: np.ndarray,
        fq_slam_guard: bool,
        target_est: TargetEstimate2D | None = None,
    ) -> np.ndarray:
        raw14 = np.asarray(obs["observation.state"][:14], dtype=np.float64)
        q_cur = raw14[6:13]
        if self._q_tgt is None:
            self.reset_phase(phase, obs, task, target_est=target_est)
        if phase == 1:
            return self._step_p1(q_cur, task)
        if phase == 2:
            return self._step_p2(raw14, fq_margin, fq_slam_guard)
        raise ValueError(f"WideP1P2GraspController handles phases 1 and 2, got {phase}")
