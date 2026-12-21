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

"""Training-ONLY snapshot & tool-frame transition collector for BimanualWristSE2Actor.

Reuses the verified 100% ``batch_datagen`` ``CalibratedDeflashEnv`` + ``SkillExecutor``
to extract:
  1. Bit-exact stage-entry MuJoCo snapshots (for online handoff-jittered RLPD/DAgger).
  2. Offline BC/DART warm-start transitions containing:
     - ``wrist_L`` / ``wrist_R``: ``(3, 128, 128)`` uint8 eye-in-hand D405 RGB ROIs.
     - ``proprio``: ``(78,)`` strictly SE(2)-invariant bimanual tool-frame proprioception.
     - ``aux_geom``: ``(12,)`` training-only tool-frame alignment labels (brace + crack tip).
     - ``act14_tool``: ``(14,)`` expert Cartesian tool-frame incremental action in ``[-1, 1]``.
     - ``reward`` / ``done`` / ``phase_id`` for Asymmetric Twin-Critic RLPD warm-start.

Note: Training-only privileged labels (``aux_geom``, dense seam progress reward) live
strictly inside this collector and are never read by inference or evaluation controllers.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from feibian.tank_deflash.batch_datagen.config import (
    BatchGenConfig,
    ControlMode,
    SkillKind,
    StationKind,
)
from feibian.tank_deflash.batch_datagen.env_adapter import CalibratedDeflashEnv
from feibian.tank_deflash.batch_datagen.ik_solver import GuardedDiffIK
from feibian.tank_deflash.batch_datagen.primitives import SkillExecutor
from feibian.tank_deflash.batch_datagen.sampler import FeasibleStratifiedSampler
from feibian.tank_deflash.batch_datagen.tape import build_tape_from_rollout

from .bimanual_se2_skill import (
    BIMANUAL_AUX_GEOM_DIM,
    BIMANUAL_TOOL_ACTION_DIM,
    ToolActionScaleSpec,
    extract_bimanual_se2_proprio,
)
from .deflash_coarse_transit import RobotOnlyDeflashKinematics
from .deflash_rgbd_localizer import render_wrist_roi_128

try:
    from rlinf.utils.logging import get_logger as _get_rlinf_logger

    _LOGGER = _get_rlinf_logger()
except Exception:
    _LOGGER = logging.getLogger("se2_small_net.collect_stage_snapshots")


def compute_training_only_aux_geom12(
    env: CalibratedDeflashEnv,
    kin: RobotOnlyDeflashKinematics,
    q_cur_14: np.ndarray,
    flash_side: str = "neg_y",
) -> np.ndarray:
    """Training-ONLY 12-D tool-frame alignment target ``[L_to_brace(6), R_to_crack(6)]``."""
    p_L, R_L = kin.fk("L", q_cur_14[:7])
    p_R, R_R = kin.fk("R", q_cur_14[7:14])
    crack_info = env.get_crack_tip_frenet(flash_side)
    crack_w = np.asarray(crack_info.get("pos_3", p_R), dtype=np.float64).reshape(3)
    tang_w = np.asarray(
        crack_info.get("t_seam", np.array([1.0, 0.0, 0.0])), dtype=np.float64
    ).reshape(3)
    brace_info = env.get_brace_target(flash_side, crack_w)
    brace_w = np.asarray(brace_info.get("pos_3", p_L), dtype=np.float64).reshape(3)
    norm_w = np.asarray(
        brace_info.get("normal_3", np.array([0.0, 0.0, 1.0])), dtype=np.float64
    ).reshape(3)

    l_pos_tool = np.clip((R_L.T @ (brace_w - p_L)) * 10.0, -3.0, 3.0)
    l_dir_tool = np.clip(R_L.T @ norm_w, -1.0, 1.0)
    r_pos_tool = np.clip((R_R.T @ (crack_w - p_R)) * 10.0, -3.0, 3.0)
    r_dir_tool = np.clip(R_R.T @ tang_w, -1.0, 1.0)
    out = np.concatenate([l_pos_tool, l_dir_tool, r_pos_tool, r_dir_tool], axis=0)
    assert out.shape == (BIMANUAL_AUX_GEOM_DIM,)
    return out.astype(np.float32)


def _compute_expert_tool_action14(
    kin: RobotOnlyDeflashKinematics,
    q_cur_14: np.ndarray,
    q_next_cmd_14: np.ndarray,
    grip_next_2: np.ndarray,
    scale: ToolActionScaleSpec,
) -> np.ndarray:
    """Convert consecutive expert MIT joint commands into normalized 14-D tool-frame step."""
    parts: list[np.ndarray] = []
    for idx, side in enumerate(("L", "R")):
        q_c = q_cur_14[7 * idx : 7 * idx + 7]
        q_n = q_next_cmd_14[7 * idx : 7 * idx + 7]
        p_c, R_c = kin.fk(side, q_c)
        p_n, R_n = kin.fk(side, q_n)
        dp_tool = R_c.T @ (p_n - p_c)
        drot_tool = Rotation.from_matrix(R_c.T @ R_n).as_rotvec()
        a_xyz = np.clip(dp_tool / max(scale.scale_xyz_m, 1e-6), -1.0, 1.0)
        a_rot = np.clip(drot_tool / max(scale.scale_rot_rad, 1e-6), -1.0, 1.0)
        a_grip = np.array(
            [float(np.clip(2.0 * float(grip_next_2[idx]) - 1.0, -1.0, 1.0))]
        )
        parts.append(np.concatenate([a_xyz, a_rot, a_grip], axis=0))
    out = np.concatenate(parts, axis=0).astype(np.float32)
    assert out.shape == (BIMANUAL_TOOL_ACTION_DIM,)
    return out


def collect_offline_se2_dataset(
    *,
    out_dir: Path,
    skill: SkillKind = SkillKind.PEEL_LONG_FIXED,
    num_episodes: int = 16,
    base_seed: int = 20261221,
    policy_stride: int = 2,
    scale: ToolActionScaleSpec = ToolActionScaleSpec(),
) -> dict[str, Any]:
    """Collect bit-exact entry snapshots + 25 Hz SE(2) tool-frame transitions for small-net training."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    snap_dir = out_root / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.MIT_PHASE4,
    )
    ik = GuardedDiffIK(env)
    executor = SkillExecutor(env, ik)
    kin = RobotOnlyDeflashKinematics(env.model)
    cfg = BatchGenConfig(
        out_dir=out_root,
        station=StationKind.FRONT_95CM,
        skills=(skill,),
        control_mode=ControlMode.MIT_PHASE4,
        num_episodes=int(num_episodes),
        base_seed=int(base_seed),
    )
    sampler = FeasibleStratifiedSampler(cfg, reachability_fn=ik.check_pose_reachability)

    # Offscreen 640x480 D405 wrist RGB renderer for exact 128x128 ROI extraction
    if int(env.model.vis.global_.offwidth) < 640:
        env.model.vis.global_.offwidth = 640
    if int(env.model.vis.global_.offheight) < 480:
        env.model.vis.global_.offheight = 480
    w_opt = mujoco.MjvOption()
    w_opt.geomgroup[3] = 0
    w_rend = mujoco.Renderer(env.model, height=480, width=640)

    flash_side = (
        "pos_y"
        if skill
        in (
            SkillKind.PEEL_SHORT_WEST,
            SkillKind.PEEL_SHORT_FIXED,
            SkillKind.CHAINED_WEST_CYCLE,
        )
        else "neg_y"
    )

    wrist_l_list: list[np.ndarray] = []
    wrist_r_list: list[np.ndarray] = []
    proprio_list: list[np.ndarray] = []
    aux_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    rew_list: list[float] = []
    done_list: list[float] = []
    ep_id_list: list[int] = []
    snapshot_manifest: list[dict[str, Any]] = []

    accepted = 0
    attempted = 0
    max_attempts = max(int(num_episodes) * 3, 6)

    try:
        while accepted < int(num_episodes) and attempted < max_attempts:
            spec = sampler.next_spec()
            if spec is None:
                break
            attempted += 1
            res = executor.run_episode(spec, capture_branch_snapshot=True)
            if not res.success:
                continue

            tape = build_tape_from_rollout(res, env)
            n_50 = tape.num_steps
            if n_50 < 2 * policy_stride + 2:
                continue

            # Save bit-exact entry snapshot (initial + optional branch post-grasp snapshot)
            snap_path = snap_dir / f"ep_{accepted:04d}_seed{spec.seed}.npz"
            np.savez_compressed(
                snap_path,
                init_qpos=tape.init_qpos,
                init_qvel=tape.init_qvel,
                init_eq_active=tape.init_eq_active,
                spec_json=np.array(tape.spec_json),
            )
            snapshot_manifest.append(
                {
                    "episode_idx": accepted,
                    "seed": int(spec.seed),
                    "skill": skill.value,
                    "snapshot_path": str(snap_path),
                    "num_50hz_steps": int(n_50),
                }
            )

            # Replay recorded lossless qpos along 25 Hz policy stride to extract crisp 128x128
            # wrist RGB ROIs + 78D SE(2) proprio + 12D aux_geom + 14D expert tool-frame actions
            kin.sync_robot_base_and_torso(tape.init_qpos)
            q0_14 = tape.q_arm[0].astype(np.float64)
            entry_poses = {"L": kin.fk("L", q0_14[:7]), "R": kin.fk("R", q0_14[7:14])}
            z_table_ref = 0.817  # Nominal table top; randomized during training DR
            prev_act14 = np.zeros(BIMANUAL_TOOL_ACTION_DIM, dtype=np.float32)
            prev_broken = 0

            indices = list(range(0, n_50 - policy_stride, policy_stride))
            for k_idx, t_i in enumerate(indices):
                t_next = t_i + policy_stride
                env.data.qpos[:] = tape.qpos[t_i]
                env.data.qvel[:] = tape.qvel[t_i]
                env.data.eq_active[:] = tape.eq_active[t_i]
                mujoco.mj_forward(env.model, env.data)
                kin.sync_robot_base_and_torso(env.data.qpos)

                w_rend.update_scene(env.data, camera="L_wrist_cam", scene_option=w_opt)
                wL = render_wrist_roi_128(np.asarray(w_rend.render(), dtype=np.uint8))
                w_rend.update_scene(env.data, camera="R_wrist_cam", scene_option=w_opt)
                wR = render_wrist_roi_128(np.asarray(w_rend.render(), dtype=np.uint8))

                q_cur = tape.q_arm[t_i].astype(np.float64)
                q_prev = tape.q_arm[max(0, t_i - policy_stride)].astype(np.float64)
                q_cmd_prev = tape.q_cmd[max(0, t_i - policy_stride)].astype(np.float64)
                p78 = extract_bimanual_se2_proprio(
                    kin,
                    q_cur_14=q_cur,
                    q_prev_14=q_prev,
                    q_cmd_prev_14=q_cmd_prev,
                    grip_2=tape.grip_state[t_i],
                    ft_L_6=tape.ft_ext_L[t_i],
                    ft_R_6=tape.ft_ext_R[t_i],
                    entry_poses=entry_poses,
                    z_table_ref=z_table_ref,
                    stall_steps_L=0,
                    stall_steps_R=0,
                    prev_act14_tool=prev_act14,
                )
                aux12 = compute_training_only_aux_geom12(env, kin, q_cur, flash_side)
                exp_act14 = _compute_expert_tool_action14(
                    kin,
                    q_cur_14=q_cur,
                    q_next_cmd_14=tape.q_cmd[t_next].astype(np.float64),
                    grip_next_2=tape.grip_cmd[t_next],
                    scale=scale,
                )

                seam_now = int(env.get_seam_state(flash_side)["broken"])
                d_broken = max(0, seam_now - prev_broken)
                prev_broken = seam_now
                is_last = k_idx == len(indices) - 1
                reward = float(d_broken) * 1.0 - 0.005 * float(np.mean(exp_act14**2))
                if is_last:
                    reward += 10.0

                wrist_l_list.append(wL)
                wrist_r_list.append(wR)
                proprio_list.append(p78)
                aux_list.append(aux12)
                act_list.append(exp_act14)
                rew_list.append(reward)
                done_list.append(1.0 if is_last else 0.0)
                ep_id_list.append(accepted)
                prev_act14 = exp_act14

            accepted += 1
            _LOGGER.info(
                "Collected SE(2) episode %d/%d (seed=%d, transitions=%d)",
                accepted,
                num_episodes,
                spec.seed,
                len(indices),
            )
    finally:
        w_rend.close()
        env.close()

    if not act_list:
        raise RuntimeError(
            f"Collected 0 accepted SE(2) episodes out of {attempted} attempts for {skill.value}."
        )

    dataset_path = out_root / f"se2_demo_{skill.value}.npz"
    np.savez_compressed(
        dataset_path,
        wrist_L=np.stack(wrist_l_list, axis=0),
        wrist_R=np.stack(wrist_r_list, axis=0),
        proprio=np.stack(proprio_list, axis=0),
        aux_geom=np.stack(aux_list, axis=0),
        act14_tool=np.stack(act_list, axis=0),
        reward=np.asarray(rew_list, dtype=np.float32),
        done=np.asarray(done_list, dtype=np.float32),
        episode_id=np.asarray(ep_id_list, dtype=np.int32),
    )
    summary = {
        "skill": skill.value,
        "accepted_episodes": accepted,
        "attempted_episodes": attempted,
        "num_transitions": len(act_list),
        "dataset_path": str(dataset_path),
        "snapshots": snapshot_manifest,
    }
    (out_root / "manifest_se2_snapshots.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect SE(2) tool-frame snapshots and 128x128 wrist ROI demos."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--skill",
        type=str,
        default=SkillKind.PEEL_LONG_FIXED.value,
        choices=[s.value for s in SkillKind],
    )
    parser.add_argument("--num-episodes", type=int, default=16)
    parser.add_argument("--base-seed", type=int, default=20261221)
    args = parser.parse_args()
    summary = collect_offline_se2_dataset(
        out_dir=args.out_dir,
        skill=SkillKind(args.skill),
        num_episodes=args.num_episodes,
        base_seed=args.base_seed,
    )
    _LOGGER.info("SE(2) snapshot collection complete: %s", json.dumps(summary))


if __name__ == "__main__":
    main()
