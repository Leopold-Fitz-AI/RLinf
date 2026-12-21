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

"""Strictly SE(2)-invariant bimanual tool-frame local skill for tank deflashing.

Mirrors the verified USB 100% ``wide_se2_local_skill.py`` architecture while leveraging
Cruzr S2's real 6-axis wrist F/T sensors and 30 Hz dual-wrist D405 RGB streams:
  - ZERO privileged tank/flash/table poses, ZERO ``eq_active``, ZERO raw wrist depth.
  - ZERO global desktop XY/yaw, ZERO absolute ``q_arm_14``, ZERO world ``rotvec``.
  - Inputs: dual 128x128 eye-in-hand wrist RGB ROIs + 78-D strictly tool-frame SE(2)-invariant
    bimanual proprioception (relative entry displacement, table-Z height, tool-frame gravity,
    real 6-axis gravity-free F/T, gripper opening, tool-frame velocity/servo lag, inter-hand
    tool-frame vector, stall steps, previous normalized 14-D tool action).
  - Outputs: ``act14_tool in [-1, 1]^14`` (``[d_xyz_L(3), d_rot_L(3), grip_L(1), d_xyz_R(3),
    d_rot_R(3), grip_R(1)]``) + training-only ``aux_geom(12)`` alignment head.
  - Actuation: rotated via ``R_tool[L/R]`` into world twists -> robot-only damped Jacobian
    + 6-axis F/T admittance compliance -> ``MIT_PHASE4`` 16-D command ``[q_cmd_14, grip_2]``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from .deflash_coarse_transit import RobotOnlyDeflashKinematics

BIMANUAL_SE2_PROPRIO_DIM: int = 78
BIMANUAL_TOOL_ACTION_DIM: int = 14
BIMANUAL_AUX_GEOM_DIM: int = 12


@dataclass(frozen=True)
class ToolActionScaleSpec:
    """Per-25Hz-step Cartesian tool-frame scaling & 6-axis F/T admittance bounds."""

    scale_xyz_m: float = 0.010
    scale_rot_rad: float = 0.055
    max_dq_rad: float = 0.055
    jacobian_damping: float = 0.035
    nullspace_gain: float = 0.05
    brace_admittance_force_n: float = 46.0
    ext_admittance_force_n: float = 65.0
    admittance_gain_m_per_n: float = 0.00045
    admittance_max_shift_m: float = 0.012


def _extract_single_arm_se2_features(
    *,
    p_tool: np.ndarray,
    R_tool: np.ndarray,
    p_other: np.ndarray,
    p_entry: np.ndarray,
    R_entry: np.ndarray,
    z_table_ref: float,
    grip_open: float,
    ft_tool_6: np.ndarray,
    J: np.ndarray,
    dq_recent: np.ndarray,
    q_err: np.ndarray,
    stall_steps: int,
) -> np.ndarray:
    """Build 32-D strictly SE(2)-invariant tool-frame feature vector for one arm."""
    R_t = np.asarray(R_tool, dtype=np.float64).reshape(3, 3)
    R_e = np.asarray(R_entry, dtype=np.float64).reshape(3, 3)

    # 1. Entry-relative displacement & rotation in entry tool frame (6D)
    dp_entry = np.clip((R_e.T @ (p_tool - p_entry)) * 10.0, -5.0, 5.0)
    drot_entry = np.clip(Rotation.from_matrix(R_e.T @ R_t).as_rotvec() * 5.0, -5.0, 5.0)

    # 2. Local table-relative height (from Stage A RANSAC z_table_m) & tool-frame gravity (4D)
    z_rel = np.clip(
        np.array([(float(p_tool[2]) - float(z_table_ref)) * 5.0]), -5.0, 5.0
    )
    grav_tool = R_t.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

    # 3. Gripper opening fraction [0=closed, 1=open] (1D)
    grip_feat = np.clip(np.array([float(grip_open)], dtype=np.float64), 0.0, 1.0)

    # 4. Real 6-axis gravity-free wrist F/T in tool frame (6D)
    ft = np.asarray(ft_tool_6, dtype=np.float64).reshape(6)
    f_feat = np.clip(ft[:3] / 20.0, -5.0, 5.0)
    m_feat = np.clip(ft[3:6] / 2.5, -5.0, 5.0)

    # 5. Tool-frame recent Cartesian velocity & servo tracking lag (12D)
    twist_w = J @ np.asarray(dq_recent, dtype=np.float64).reshape(7)
    v_tool = np.clip((R_t.T @ twist_w[:3]) * 50.0, -5.0, 5.0)
    w_tool = np.clip((R_t.T @ twist_w[3:6]) * 10.0, -5.0, 5.0)

    err_w = J @ np.asarray(q_err, dtype=np.float64).reshape(7)
    ep_tool = np.clip((R_t.T @ err_w[:3]) * 50.0, -5.0, 5.0)
    er_tool = np.clip((R_t.T @ err_w[3:6]) * 10.0, -5.0, 5.0)

    # 6. Stall counter (1D) + SE(2)-invariant inter-hand relative vector in tool XY (2D)
    stall_norm = np.array([min(float(stall_steps) / 30.0, 2.0)], dtype=np.float64)
    rel_other = np.clip((R_t.T @ (p_other - p_tool))[:2] * 2.0, -3.0, 3.0)

    feat = np.concatenate(
        [
            dp_entry,  # 3
            drot_entry,  # 3
            z_rel,  # 1
            grav_tool,  # 3
            grip_feat,  # 1
            f_feat,  # 3
            m_feat,  # 3
            v_tool,  # 3
            w_tool,  # 3
            ep_tool,  # 3
            er_tool,  # 3
            stall_norm,  # 1
            rel_other,  # 2
        ],
        axis=0,
    )
    assert feat.shape == (32,)
    return feat


def extract_bimanual_se2_proprio(
    kin: RobotOnlyDeflashKinematics,
    *,
    q_cur_14: np.ndarray,
    q_prev_14: np.ndarray,
    q_cmd_prev_14: np.ndarray,
    grip_2: np.ndarray,
    ft_L_6: np.ndarray,
    ft_R_6: np.ndarray,
    entry_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    z_table_ref: float,
    stall_steps_L: int,
    stall_steps_R: int,
    prev_act14_tool: np.ndarray,
) -> np.ndarray:
    """Build strictly 78-D tool-frame SE(2)-invariant bimanual contact proprioception.

    Invariance guarantee: rotating & translating the entire robot+table+tank world by any
    planar SE(2) transform leaves all 78 entries bit-identical (up to float32 rounding).
    """
    q_cur = np.asarray(q_cur_14, dtype=np.float64).reshape(14)
    q_prev = np.asarray(q_prev_14, dtype=np.float64).reshape(14)
    q_cmd = np.asarray(q_cmd_prev_14, dtype=np.float64).reshape(14)
    g2 = np.asarray(grip_2, dtype=np.float64).reshape(2)

    p_L, R_L = kin.fk("L", q_cur[:7])
    p_R, R_R = kin.fk("R", q_cur[7:14])
    J_L = kin.jacobian("L", q_cur[:7])
    J_R = kin.jacobian("R", q_cur[7:14])

    feat_L = _extract_single_arm_se2_features(
        p_tool=p_L,
        R_tool=R_L,
        p_other=p_R,
        p_entry=entry_poses["L"][0],
        R_entry=entry_poses["L"][1],
        z_table_ref=z_table_ref,
        grip_open=float(g2[0]),
        ft_tool_6=ft_L_6,
        J=J_L,
        dq_recent=q_cur[:7] - q_prev[:7],
        q_err=q_cmd[:7] - q_cur[:7],
        stall_steps=stall_steps_L,
    )
    feat_R = _extract_single_arm_se2_features(
        p_tool=p_R,
        R_tool=R_R,
        p_other=p_L,
        p_entry=entry_poses["R"][0],
        R_entry=entry_poses["R"][1],
        z_table_ref=z_table_ref,
        grip_open=float(g2[1]),
        ft_tool_6=ft_R_6,
        J=J_R,
        dq_recent=q_cur[7:14] - q_prev[7:14],
        q_err=q_cmd[7:14] - q_cur[7:14],
        stall_steps=stall_steps_R,
    )
    prev_a = np.clip(
        np.asarray(prev_act14_tool, dtype=np.float64).reshape(BIMANUAL_TOOL_ACTION_DIM),
        -1.0,
        1.0,
    )
    out = np.concatenate([feat_L, feat_R, prev_a], axis=0).astype(np.float32)
    if out.shape != (BIMANUAL_SE2_PROPRIO_DIM,) or not np.all(np.isfinite(out)):
        raise ValueError(f"Malformed bimanual SE(2) proprio vector: shape={out.shape}")
    return out


def step_bimanual_tool_action(
    kin: RobotOnlyDeflashKinematics,
    *,
    q_cur_14: np.ndarray,
    act14_tool: np.ndarray,
    ft_L_6: np.ndarray,
    ft_R_6: np.ndarray,
    brace_arm: str | None = "L",
    scale: ToolActionScaleSpec = ToolActionScaleSpec(),
) -> tuple[np.ndarray, np.ndarray]:
    """Map normalized 14-D tool-frame action -> compliant 16-D MIT command ``[q_cmd_14, grip_2]``.

    Applies directional 6-axis F/T admittance compliance on both arms so neither the bracing
    arm nor the peeling arm can spike beyond safe contact force envelopes.
    """
    q_cur = np.asarray(q_cur_14, dtype=np.float64).reshape(14)
    act = np.clip(
        np.asarray(act14_tool, dtype=np.float64).reshape(BIMANUAL_TOOL_ACTION_DIM),
        -1.0,
        1.0,
    )
    ft_map = {
        "L": np.asarray(ft_L_6, dtype=np.float64).reshape(6),
        "R": np.asarray(ft_R_6, dtype=np.float64).reshape(6),
    }
    act_slices = {"L": act[0:7], "R": act[7:14]}
    q_slices = {"L": q_cur[0:7], "R": q_cur[7:14]}

    q_cmd_parts: list[np.ndarray] = []
    grip_cmds: list[float] = []

    for side in ("L", "R"):
        q7 = q_slices[side]
        a7 = act_slices[side]
        ft = ft_map[side]
        _, R_tool = kin.fk(side, q7)
        J = kin.jacobian(side, q7)

        dp_tool = a7[:3] * float(scale.scale_xyz_m)
        drot_tool = a7[3:6] * float(scale.scale_rot_rad)

        # Directional 6-axis F/T admittance compliance in tool frame
        f_tool = ft[:3]
        f_norm = float(np.linalg.norm(f_tool))
        f_lim = (
            float(scale.brace_admittance_force_n)
            if side == brace_arm
            else float(scale.ext_admittance_force_n)
        )
        if f_norm > f_lim:
            excess = f_norm - f_lim
            relief_mag = min(
                excess * float(scale.admittance_gain_m_per_n),
                float(scale.admittance_max_shift_m),
            )
            # env_on_tool force points along direction environment pushes tool; yielding along +f_tool relieves load
            f_dir = f_tool / max(f_norm, 1e-6)
            dp_tool = dp_tool + relief_mag * f_dir

        twist_w = np.concatenate([R_tool @ dp_tool, R_tool @ drot_tool], axis=0)
        jjt = J @ J.T + (float(scale.jacobian_damping) ** 2) * np.eye(
            6, dtype=np.float64
        )
        J_pinv = J.T @ np.linalg.inv(jjt)
        dq = J_pinv @ twist_w

        # Nullspace joint-limit centering
        lo, hi = kin.q_lo[side], kin.q_hi[side]
        q_mid = 0.5 * (lo + hi)
        N = np.eye(7, dtype=np.float64) - J_pinv @ J
        dq = dq + float(scale.nullspace_gain) * (N @ (q_mid - q7))

        max_abs = float(np.max(np.abs(dq)))
        if max_abs > float(scale.max_dq_rad):
            dq = dq * (float(scale.max_dq_rad) / max_abs)

        q_next = np.clip(q7 + dq, lo + 0.02, hi - 0.02)
        q_cmd_parts.append(q_next)
        # Map normalized grip action [-1, 1] -> [0, 1] open fraction
        grip_cmds.append(float(np.clip(0.5 * (a7[6] + 1.0), 0.0, 1.0)))

    q_cmd_14 = np.concatenate(q_cmd_parts, axis=0).astype(np.float32)
    grip_2 = np.asarray(grip_cmds, dtype=np.float32)
    return q_cmd_14, grip_2


def build_bimanual_wrist_se2_actor(
    *,
    proprio_dim: int = BIMANUAL_SE2_PROPRIO_DIM,
    wrist_dim: int = 128,
    proprio_embed_dim: int = 128,
    hidden_dim: int = 256,
    num_kp: int = 48,
    action_dim: int = BIMANUAL_TOOL_ACTION_DIM,
    aux_geom_dim: int = BIMANUAL_AUX_GEOM_DIM,
    shared_wrist_encoder: bool = True,
) -> Any:
    """Instantiate PyTorch ``BimanualWristSE2Actor`` (~0.55M-0.75M fp32 params, zero π0.5).

    Lazy-imports ``torch`` so pure-NumPy/MuJoCo tools remain runnable without PyTorch.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class WristSpatialSoftmaxEncoder(nn.Module):
        """High-res SpatialSoftmax CNN on eye-in-hand 128x128 wrist RGB (32x32 grid)."""

        def __init__(
            self,
            in_h: int = 128,
            in_w: int = 128,
            out_dim: int = 128,
            n_kp: int = 48,
        ) -> None:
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
                nn.Conv2d(64, n_kp, kernel_size=1),
            )
            fh, fw = in_h // 4, in_w // 4
            xs = torch.linspace(-1.0, 1.0, fw)
            ys = torch.linspace(-1.0, 1.0, fh)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer("gx", gx.reshape(1, 1, fh * fw))
            self.register_buffer("gy", gy.reshape(1, 1, fh * fw))
            self.log_temp = nn.Parameter(torch.zeros(1))
            self.proj = nn.Sequential(
                nn.Linear(n_kp * 2, out_dim),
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
            x = img_u8_or_f.float()
            if x.max() > 1.5:
                x = x / 255.0
            if augment and self.training:
                b, c, h, w = x.shape
                if shift_aug:
                    pad = 3
                    xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
                    dy = int(torch.randint(0, 2 * pad + 1, (1,)).item())
                    dx = int(torch.randint(0, 2 * pad + 1, (1,)).item())
                    x = xp[:, :, dy : dy + h, dx : dx + w]
                if os.environ.get("SE2_GENTLE_PHOTO_AUG", "0") == "1":
                    gain = (
                        1.0 + (torch.rand((b, 1, 1, 1), device=x.device) - 0.5) * 0.16
                    )
                    bias = (torch.rand((b, 1, 1, 1), device=x.device) - 0.5) * 0.04
                    x = torch.clamp(x * gain + bias, 0.0, 1.0)
                else:
                    gain = (
                        1.0 + (torch.rand((b, 1, 1, 1), device=x.device) - 0.5) * 0.50
                    )
                    ch_gain = (
                        1.0 + (torch.rand((b, c, 1, 1), device=x.device) - 0.5) * 0.10
                    )
                    bias = (torch.rand((b, 1, 1, 1), device=x.device) - 0.5) * 0.14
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

    class BimanualWristSE2Actor(nn.Module):
        """Compact (~0.6M fp32) strictly SE(2)-invariant bimanual local deflashing actor."""

        def __init__(self) -> None:
            super().__init__()
            self.shared_wrist_encoder = bool(shared_wrist_encoder)
            self.w_enc_L = WristSpatialSoftmaxEncoder(
                in_h=128, in_w=128, out_dim=wrist_dim, n_kp=num_kp
            )
            self.w_enc_R = (
                self.w_enc_L
                if self.shared_wrist_encoder
                else WristSpatialSoftmaxEncoder(
                    in_h=128, in_w=128, out_dim=wrist_dim, n_kp=num_kp
                )
            )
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
                nn.Linear(wrist_dim * 2 + proprio_embed_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.action_head = nn.Linear(hidden_dim, action_dim)
            self.aux_geom_head = nn.Linear(hidden_dim, aux_geom_dim)

        def forward(
            self,
            wrist_L: torch.Tensor,
            wrist_R: torch.Tensor,
            proprio: torch.Tensor,
            *,
            augment: bool = False,
            return_aux: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            h_l = self.w_enc_L(wrist_L, augment=augment)
            h_r = self.w_enc_R(wrist_R, augment=augment)
            h_p = self.p_enc(proprio)
            h = self.backbone(torch.cat([h_l, h_r, h_p], dim=-1))
            act = torch.tanh(self.action_head(h))
            if return_aux:
                return act, self.aux_geom_head(h)
            return act

    return BimanualWristSE2Actor()
