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

"""Offline BC + aux_geom + Asymmetric Twin-Critic RLPD trainer for BimanualWristSE2Actor.

Architecture mirrors ``examples/embodiment/usb_rlt/wide/train_wide_se2_skill.py``:
  - Actor (``~0.6M`` fp32): sees ONLY dual 128x128 wrist RGB ROIs + 78-D SE(2) proprio.
  - Asymmetric Twin Critic (training-only): sees ``proprio(78) + aux_geom(12) + act14(14)``
    with action-skip connections for fast TD convergence.
  - Trains with Huber BC + auxiliary tool-frame geometry regression + optional Q-weighted
    RLPD actor improvement + EMA weight tracking.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bimanual_se2_skill import (
    BIMANUAL_AUX_GEOM_DIM,
    BIMANUAL_SE2_PROPRIO_DIM,
    BIMANUAL_TOOL_ACTION_DIM,
    build_bimanual_wrist_se2_actor,
)

try:
    from rlinf.utils.logging import get_logger as _get_rlinf_logger

    _LOGGER = _get_rlinf_logger()
except Exception:
    _LOGGER = logging.getLogger("se2_small_net.train")


class SE2BimanualActionSkipQHead(nn.Module):
    """Training-ONLY Asymmetric Action-Skip Q-head (proprio78 + geom12 + act14 -> Q)."""

    def __init__(
        self,
        proprio_dim: int = BIMANUAL_SE2_PROPRIO_DIM,
        geom_dim: int = BIMANUAL_AUX_GEOM_DIM,
        action_dim: int = BIMANUAL_TOOL_ACTION_DIM,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        self.p_enc = nn.Sequential(
            nn.LayerNorm(proprio_dim),
            nn.Linear(proprio_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.g_enc = nn.Sequential(nn.Linear(geom_dim, 64), nn.LayerNorm(64), nn.SiLU())
        self.a_enc = nn.Sequential(
            nn.Linear(action_dim, 64), nn.LayerNorm(64), nn.SiLU()
        )
        self.fc1 = nn.Sequential(
            nn.Linear(96 + 64 + 64, hidden), nn.LayerNorm(hidden), nn.SiLU()
        )
        self.fc2 = nn.Sequential(
            nn.Linear(hidden + 64, hidden), nn.LayerNorm(hidden), nn.SiLU()
        )
        self.out = nn.Linear(hidden + 64, 1)

    def forward(
        self, p: torch.Tensor, g: torch.Tensor, a: torch.Tensor
    ) -> torch.Tensor:
        hp, hg, ha = self.p_enc(p), self.g_enc(g), self.a_enc(a)
        h1 = self.fc1(torch.cat([hp, hg, ha], dim=-1))
        h2 = self.fc2(torch.cat([h1, ha], dim=-1))
        return self.out(torch.cat([h2, ha], dim=-1))


class SE2BimanualTwinCritic(nn.Module):
    """Training-only Twin Q-network for RLPD policy evaluation & Q-guided BC."""

    def __init__(self) -> None:
        super().__init__()
        self.q1 = SE2BimanualActionSkipQHead()
        self.q2 = SE2BimanualActionSkipQHead()

    def forward(
        self, p: torch.Tensor, g: torch.Tensor, a: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(p, g, a), self.q2(p, g, a)


def aug_bimanual_proprio_batch(p: torch.Tensor) -> torch.Tensor:
    """Training-only proprio DR: table-Z hover jitter, gravity tilt jitter, and F/T noise."""
    p = p.clone()
    b = p.shape[0]
    for off in (0, 32):
        # z_rel_table jitter (~+-12 mm)
        p[:, off + 6] = p[:, off + 6] + torch.randn((b,), device=p.device) * 0.06
        # Tool-frame gravity slight tilt jitter
        g = p[:, off + 7 : off + 10].clone()
        g[:, 0] = g[:, 0] + torch.randn((b,), device=p.device) * 0.03
        g[:, 1] = g[:, 1] + torch.randn((b,), device=p.device) * 0.03
        g = g / torch.clamp(g.norm(dim=-1, keepdim=True), min=1e-6)
        p[:, off + 7 : off + 10] = g
        # Real 6-axis F/T measurement noise (~0.6 N force, ~0.08 Nm torque)
        p[:, off + 11 : off + 17] = (
            p[:, off + 11 : off + 17] + torch.randn((b, 6), device=p.device) * 0.03
        )
    return p


def train_bimanual_se2_from_npz(
    *,
    dataset_npz: Path,
    out_dir: Path,
    num_steps: int = 2000,
    batch_size: int = 64,
    lr_actor: float = 3e-4,
    lr_critic: float = 3e-4,
    aux_weight: float = 0.25,
    rlpd_q_weight: float = 0.05,
    gamma: float = 0.98,
    ema_tau: float = 0.005,
    seed: int = 42,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Train ``BimanualWristSE2Actor`` + ``SE2BimanualTwinCritic`` from collected SE(2) transitions."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    if device_str is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)

    data = np.load(dataset_npz)
    wL = data["wrist_L"]  # (N, 3, 128, 128) uint8
    wR = data["wrist_R"]
    prop = data["proprio"].astype(np.float32)  # (N, 78)
    aux = data["aux_geom"].astype(np.float32)  # (N, 12)
    act = data["act14_tool"].astype(np.float32)  # (N, 14)
    rew = data["reward"].astype(np.float32)
    done = data["done"].astype(np.float32)
    n_total = int(len(act))
    if n_total < 2:
        raise ValueError(f"Expected >= 2 transitions in {dataset_npz}, got {n_total}")

    # Build next-state indices safely within episode boundaries
    next_idx = np.minimum(np.arange(n_total) + 1, n_total - 1)
    next_idx = np.where(done > 0.5, np.arange(n_total), next_idx)

    actor = build_bimanual_wrist_se2_actor().to(device)
    actor_ema = copy.deepcopy(actor).eval()
    critic = SE2BimanualTwinCritic().to(device)
    critic_tgt = copy.deepcopy(critic).eval()

    opt_actor = torch.optim.AdamW(actor.parameters(), lr=lr_actor, weight_decay=1e-4)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=lr_critic, weight_decay=1e-4)

    n_actor_params = sum(p.numel() for p in actor.parameters())
    rng = np.random.default_rng(int(seed))
    last_metrics: dict[str, float] = {}

    actor.train()
    critic.train()
    for step in range(1, int(num_steps) + 1):
        idx = rng.integers(0, n_total, size=min(int(batch_size), n_total))
        n_idx = next_idx[idx]

        b_wL = torch.from_numpy(wL[idx]).to(device)
        b_wR = torch.from_numpy(wR[idx]).to(device)
        b_p = aug_bimanual_proprio_batch(torch.from_numpy(prop[idx]).to(device))
        b_g = torch.from_numpy(aux[idx]).to(device)
        b_a = torch.from_numpy(act[idx]).to(device)
        b_r = torch.from_numpy(rew[idx]).unsqueeze(-1).to(device)
        b_d = torch.from_numpy(done[idx]).unsqueeze(-1).to(device)

        b_np = torch.from_numpy(prop[n_idx]).to(device)
        b_ng = torch.from_numpy(aux[n_idx]).to(device)
        b_nwL = torch.from_numpy(wL[n_idx]).to(device)
        b_nwR = torch.from_numpy(wR[n_idx]).to(device)

        # 1. Asymmetric Twin-Critic TD update
        with torch.no_grad():
            na = actor_ema(b_nwL, b_nwR, b_np, augment=False, return_aux=False)
            nq1, nq2 = critic_tgt(b_np, b_ng, na)
            q_target = b_r + float(gamma) * (1.0 - b_d) * torch.minimum(nq1, nq2)

        q1, q2 = critic(b_p, b_g, b_a)
        critic_loss = F.smooth_l1_loss(q1, q_target) + F.smooth_l1_loss(q2, q_target)
        opt_critic.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
        opt_critic.step()

        # 2. Actor BC + aux_geom + Q-guided RLPD update
        pred_a, pred_g = actor(b_wL, b_wR, b_p, augment=True, return_aux=True)
        bc_loss = F.smooth_l1_loss(pred_a, b_a, beta=0.1)
        aux_loss = F.smooth_l1_loss(pred_g, b_g, beta=0.2)
        q_pi_1, q_pi_2 = critic(b_p, b_g, pred_a)
        q_pi = torch.minimum(q_pi_1, q_pi_2)
        q_norm = q_pi.abs().mean().detach().clamp(min=1.0)
        rl_loss = -q_pi.mean() / q_norm
        actor_loss = (
            bc_loss + float(aux_weight) * aux_loss + float(rlpd_q_weight) * rl_loss
        )

        opt_actor.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
        opt_actor.step()

        # 3. Polyak EMA updates
        with torch.no_grad():
            for p_src, p_dst in zip(actor.parameters(), actor_ema.parameters()):
                p_dst.data.mul_(1.0 - ema_tau).add_(p_src.data, alpha=ema_tau)
            for p_src, p_dst in zip(critic.parameters(), critic_tgt.parameters()):
                p_dst.data.mul_(1.0 - ema_tau).add_(p_src.data, alpha=ema_tau)

        if (
            step == 1
            or step % max(1, int(num_steps) // 10) == 0
            or step == int(num_steps)
        ):
            last_metrics = {
                "step": float(step),
                "actor_loss": float(actor_loss.item()),
                "bc_loss": float(bc_loss.item()),
                "aux_loss": float(aux_loss.item()),
                "critic_loss": float(critic_loss.item()),
            }
            _LOGGER.info(
                "SE(2) train step %d/%d | bc=%.4f aux=%.4f critic=%.4f",
                step,
                num_steps,
                last_metrics["bc_loss"],
                last_metrics["aux_loss"],
                last_metrics["critic_loss"],
            )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_root / "bimanual_se2_actor_ema.pt"
    torch.save(
        {
            "actor_state_dict": actor_ema.state_dict(),
            "n_actor_params": int(n_actor_params),
            "proprio_dim": BIMANUAL_SE2_PROPRIO_DIM,
            "action_dim": BIMANUAL_TOOL_ACTION_DIM,
            "aux_geom_dim": BIMANUAL_AUX_GEOM_DIM,
            "metrics": last_metrics,
        },
        ckpt_path,
    )
    summary = {
        "checkpoint": str(ckpt_path),
        "n_actor_params": int(n_actor_params),
        "device": str(device),
        "num_transitions": n_total,
        "final_metrics": last_metrics,
    }
    (out_root / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train BimanualWristSE2Actor (BC + aux_geom + Asymmetric RLPD)."
    )
    parser.add_argument("--dataset-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = train_bimanual_se2_from_npz(
        dataset_npz=args.dataset_npz,
        out_dir=args.out_dir,
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    _LOGGER.info("Training finished: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
