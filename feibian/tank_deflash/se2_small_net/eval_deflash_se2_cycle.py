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

"""Zero-privilege closed-loop evaluator for the SE(2) small-network deflashing stack.

Wires together:
  - Stage A ``HeadRGBDTankLocalizer`` (960x576 head stereo RGB-D RANSAC + SX12-2 ICP)
  - ``DeflashCoarseTransit`` (robot-only FK/Jacobian staging from ``TankPoseEstimate``)
  - ``DeflashRelativeSwitcher`` (F/T + encoder + relative displacement phase switcher)
  - ``BimanualWristSE2Actor`` (30 Hz dual-wrist 128x128 RGB + 78-D SE(2) proprio)

Strict telemetry isolation: ground-truth seam counts and tank pose are queried ONLY
after the episode completes for reporting, never feeding perception or control.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from feibian.tank_deflash.batch_datagen.config import (
    BatchGenConfig,
    ControlMode,
    SkillKind,
    StationKind,
)
from feibian.tank_deflash.batch_datagen.env_adapter import CalibratedDeflashEnv
from feibian.tank_deflash.batch_datagen.sampler import FeasibleStratifiedSampler

from .bimanual_se2_skill import (
    BIMANUAL_TOOL_ACTION_DIM,
    ToolActionScaleSpec,
    build_bimanual_wrist_se2_actor,
    extract_bimanual_se2_proprio,
    step_bimanual_tool_action,
)
from .deflash_coarse_transit import DeflashCoarseTransit, RobotOnlyDeflashKinematics
from .deflash_relative_switcher import (
    DeflashCyclePhase,
    DeflashRelativeSwitcher,
    SwitcherConfig,
)
from .deflash_rgbd_localizer import (
    HeadRGBDTankLocalizer,
    SimHeadRGBDStream,
    render_wrist_roi_128,
)
from .deflash_types import TankPoseEstimate

try:
    from rlinf.utils.logging import get_logger as _get_rlinf_logger

    _LOGGER = _get_rlinf_logger()
except Exception:
    _LOGGER = logging.getLogger("se2_small_net.eval")


def evaluate_se2_small_net(
    *,
    checkpoint_path: Path | None,
    out_dir: Path,
    skill: SkillKind = SkillKind.PEEL_LONG_FIXED,
    num_episodes: int = 8,
    max_steps: int = 400,
    base_seed: int = 990001,
) -> dict[str, Any]:
    """Evaluate zero-privilege SE(2) small-network stack on unseen DR seeds."""
    import torch

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    actor = build_bimanual_wrist_se2_actor().to(device).eval()
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        actor.load_state_dict(ckpt["actor_state_dict"])

    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.MIT_PHASE4,
    )
    stream = SimHeadRGBDStream(env.model)
    localizer = HeadRGBDTankLocalizer()
    kin = RobotOnlyDeflashKinematics(env.model)
    transit = DeflashCoarseTransit(kin)
    scale = ToolActionScaleSpec()

    if int(env.model.vis.global_.offwidth) < 640:
        env.model.vis.global_.offwidth = 640
    if int(env.model.vis.global_.offheight) < 480:
        env.model.vis.global_.offheight = 480
    w_opt = mujoco.MjvOption()
    w_opt.geomgroup[3] = 0
    w_rend = mujoco.Renderer(env.model, height=480, width=640)

    cfg = BatchGenConfig(
        out_dir=out_root,
        station=StationKind.FRONT_95CM,
        skills=(skill,),
        control_mode=ControlMode.MIT_PHASE4,
        num_episodes=int(num_episodes),
        base_seed=int(base_seed),
    )
    sampler = FeasibleStratifiedSampler(cfg)
    episodes: list[dict[str, Any]] = []

    try:
        for ep_i in range(int(num_episodes)):
            spec = sampler.next_spec()
            if spec is None:
                break
            env.reset_episode(spec)
            env.set_use_vel_ff(True)
            kin.sync_robot_base_and_torso(env.data.qpos)

            # Stage A: Zero-privilege head RGB-D localization
            base_pos, u_fwd, _, _ = env.get_base_frame()
            base_se2 = (
                float(base_pos[0]),
                float(base_pos[1]),
                math.atan2(float(u_fwd[1]), float(u_fwd[0])),
            )
            cap = stream.capture(env.data, rng=np.random.default_rng(spec.seed + ep_i))
            tank_est: TankPoseEstimate = localizer.localize(
                cap["depth_m"],
                cap["cam_pos_w"],
                cap["cam_xmat_w"],
                base_se2,
                robot_link_centers_w=cap["robot_link_centers_w"],
                ransac_seed=ep_i,
            )

            switcher = DeflashRelativeSwitcher(SwitcherConfig())
            switcher.reset(DeflashCyclePhase.P2_APPROACH_STAGING)
            staging = transit.compute_south_staging_poses(tank_est)

            q0 = np.concatenate([env.get_arm_qpos("L"), env.get_arm_qpos("R")], axis=0)
            q_prev = q0.copy()
            q_cmd_prev = q0.copy()
            entry_poses = {"L": kin.fk("L", q0[:7]), "R": kin.fk("R", q0[7:14])}
            prev_act14 = np.zeros(BIMANUAL_TOOL_ACTION_DIM, dtype=np.float32)

            for step in range(int(max_steps)):
                q_cur = np.concatenate(
                    [env.get_arm_qpos("L"), env.get_arm_qpos("R")], axis=0
                )
                grip_2 = env.read_gripper_open_frac()
                ft_L = env.read_real_sensor_ft_wrench("L")
                ft_R = env.read_real_sensor_ft_wrench("R")
                p_L, _ = kin.fk("L", q_cur[:7])
                p_R, _ = kin.fk("R", q_cur[7:14])

                if switcher.phase == DeflashCyclePhase.P2_APPROACH_STAGING:
                    qL_nxt, prog_L = transit.step_toward_pose(
                        "L", q_cur[:7], staging["L"][0], staging["L"][1], ft_L
                    )
                    qR_nxt, prog_R = transit.step_toward_pose(
                        "R", q_cur[7:14], staging["R"][0], staging["R"][1], ft_R
                    )
                    q_cmd_14 = np.concatenate([qL_nxt, qR_nxt], axis=0)
                    grip_cmd_2 = np.array([0.0, 1.0], dtype=np.float32)
                    arrived = bool(prog_L.arrived and prog_R.arrived)
                else:
                    w_rend.update_scene(
                        env.data, camera="L_wrist_cam", scene_option=w_opt
                    )
                    wL = render_wrist_roi_128(
                        np.asarray(w_rend.render(), dtype=np.uint8)
                    )
                    w_rend.update_scene(
                        env.data, camera="R_wrist_cam", scene_option=w_opt
                    )
                    wR = render_wrist_roi_128(
                        np.asarray(w_rend.render(), dtype=np.uint8)
                    )
                    p78 = extract_bimanual_se2_proprio(
                        kin,
                        q_cur_14=q_cur,
                        q_prev_14=q_prev,
                        q_cmd_prev_14=q_cmd_prev,
                        grip_2=grip_2,
                        ft_L_6=ft_L,
                        ft_R_6=ft_R,
                        entry_poses=entry_poses,
                        z_table_ref=tank_est.z_table_m,
                        stall_steps_L=0,
                        stall_steps_R=0,
                        prev_act14_tool=prev_act14,
                    )
                    with torch.no_grad():
                        t_wL = torch.from_numpy(wL[None]).to(device)
                        t_wR = torch.from_numpy(wR[None]).to(device)
                        t_p = torch.from_numpy(p78[None]).to(device)
                        act14 = (
                            actor(t_wL, t_wR, t_p, augment=False, return_aux=False)
                            .squeeze(0)
                            .cpu()
                            .numpy()
                        )
                    q_cmd_14, grip_cmd_2 = step_bimanual_tool_action(
                        kin,
                        q_cur_14=q_cur,
                        act14_tool=act14,
                        ft_L_6=ft_L,
                        ft_R_6=ft_R,
                        brace_arm="L",
                        scale=scale,
                    )
                    prev_act14 = act14.astype(np.float32)
                    arrived = False

                env.command_arm("L", q_cmd_14[:7])
                env.command_arm("R", q_cmd_14[7:14])
                env.command_gripper("L", float(grip_cmd_2[0]))
                env.command_gripper("R", float(grip_cmd_2[1]))
                env.step_control(n_substeps=20, use_vel_ff=True)

                old_phase = switcher.phase
                new_phase = switcher.update(
                    step=step,
                    tcp_L=p_L,
                    tcp_R=p_R,
                    ft_L=ft_L,
                    ft_R=ft_R,
                    grip_2=grip_2,
                    tank_est=tank_est,
                    transit_arrived=arrived,
                )
                if new_phase != old_phase:
                    entry_poses = {
                        "L": kin.fk("L", q_cur[:7]),
                        "R": kin.fk("R", q_cur[7:14]),
                    }
                q_prev = q_cur
                q_cmd_prev = q_cmd_14
                if new_phase == DeflashCyclePhase.DONE:
                    break

            # Strictly post-action isolated telemetry
            sm = env.get_safety_metrics()
            episodes.append(
                {
                    "episode_idx": ep_i,
                    "seed": int(spec.seed),
                    "final_phase": int(switcher.phase),
                    "broken_neg_y": int(sm["broken_neg_y"]),
                    "total_neg_y": int(sm["total_neg_y"]),
                    "safety_envelope_ok": bool(sm["safety_envelope_ok"]),
                    "tank_est_confidence": round(float(tank_est.confidence), 3),
                    "tank_est_icp_rmse_mm": round(float(tank_est.icp_rmse_m * 1e3), 2),
                }
            )
    finally:
        w_rend.close()
        stream.close()
        env.close()

    summary = {
        "skill": skill.value,
        "num_episodes": len(episodes),
        "episodes": episodes,
    }
    (out_root / "eval_se2_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-privilege closed-loop evaluator for BimanualWristSE2Actor."
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--skill",
        type=str,
        default=SkillKind.PEEL_LONG_FIXED.value,
        choices=[s.value for s in SkillKind],
    )
    parser.add_argument("--num-episodes", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=400)
    args = parser.parse_args()
    summary = evaluate_se2_small_net(
        checkpoint_path=args.checkpoint,
        out_dir=args.out_dir,
        skill=SkillKind(args.skill),
        num_episodes=args.num_episodes,
        max_steps=args.max_steps,
    )
    _LOGGER.info("SE(2) eval summary: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
