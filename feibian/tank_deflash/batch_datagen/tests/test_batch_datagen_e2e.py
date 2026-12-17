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

"""End-to-end unit and integration tests for batch_datagen."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from feibian.tank_deflash.batch_datagen.config import (
    BatchGenConfig,
    ControlMode,
    EpisodeSpec,
    QualityGateSpec,
    SkillKind,
    StationKind,
    VisualDRSpec,
    VlaContractConfig,
)
from feibian.tank_deflash.batch_datagen.env_adapter import CalibratedDeflashEnv
from feibian.tank_deflash.batch_datagen.ik_solver import GuardedDiffIK
from feibian.tank_deflash.batch_datagen.orchestrator import run_full_batch
from feibian.tank_deflash.batch_datagen.primitives import SkillExecutor
from feibian.tank_deflash.batch_datagen.render_export import (
    CausalCameraDelayBuffer,
    RunningStatsAccumulator,
    assign_parent_splits,
    verify_lerobot_v21_export,
)
from feibian.tank_deflash.batch_datagen.sampler import (
    FeasibleStratifiedSampler,
    make_branch_specs,
)
from feibian.tank_deflash.batch_datagen.tape import (
    build_tape_from_rollout,
    derive_policy_steps,
    evaluate_quality_gate,
    read_tape_h5,
    verify_tape_replay,
    write_tape_h5,
)


def test_sampler_determinism_yaw_convention_and_branching(tmp_path: Path) -> None:
    cfg = BatchGenConfig(
        out_dir=tmp_path,
        skills=(
            SkillKind.FUNNEL_SOUTH_DROP,
            SkillKind.PEEL_LONG_FIXED,
            SkillKind.FUNNEL_WEST_ALIGN,
            SkillKind.PEEL_SHORT_WEST,
        ),
        num_episodes=8,
        base_seed=1234,
    )
    s1 = FeasibleStratifiedSampler(cfg)
    s2 = FeasibleStratifiedSampler(cfg)
    specs1 = [s1.next_spec() for _ in range(8)]
    specs2 = [s2.next_spec() for _ in range(8)]
    assert all(sp is not None for sp in specs1)
    assert [sp.to_dict() for sp in specs1 if sp is not None] == [
        sp.to_dict() for sp in specs2 if sp is not None
    ]

    for sp in specs1:
        assert sp is not None
        if sp.skill in (SkillKind.PEEL_LONG_FIXED, SkillKind.FUNNEL_SOUTH_DROP):
            assert abs(sp.tank_yaw_rad) < 0.6
        elif sp.skill in (SkillKind.PEEL_SHORT_WEST, SkillKind.FUNNEL_WEST_ALIGN):
            delta = abs(((sp.tank_yaw_rad - 0.5 * math.pi + math.pi) % (2 * math.pi)) - math.pi)
            assert delta < 0.6

    assert specs1[0] is not None
    branches = make_branch_specs(specs1[0], 3)
    assert len(branches) == 3
    assert all(b.parent_episode_id == specs1[0].parent_episode_id for b in branches)
    assert len({b.seed for b in branches}) == 3


def test_causal_camera_delay_and_parent_grouped_splits() -> None:
    contract = VlaContractConfig()
    buf = CausalCameraDelayBuffer(contract, rng=np.random.default_rng(7))
    for k in range(10):
        t = k * 0.04
        frame = np.full((8, 8, 3), k, dtype=np.uint8)
        buf.push("head_cam", t, frame)
        delayed = buf.get_latest("head_cam", t)
        assert int(delayed[0, 0, 0]) <= k
        if k >= 4:
            assert int(delayed[0, 0, 0]) < k

    parents = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    split_map = assign_parent_splits(parents, val_fraction=0.2, seed=42)
    assert set(split_map.keys()) == {0, 1, 2, 3, 4}
    assert "train" in split_map.values()
    assert "val" in split_map.values()


def test_running_stats_accumulator_exact_merge() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(loc=2.5, scale=0.7, size=(200, 4)).astype(np.float32)
    b = rng.normal(loc=-1.0, scale=1.3, size=(150, 4)).astype(np.float32)
    acc1 = RunningStatsAccumulator(dim=4, max_reservoir=500, seed=1)
    acc2 = RunningStatsAccumulator(dim=4, max_reservoir=500, seed=2)
    acc1.update_batch(a)
    acc2.update_batch(b)
    acc1.merge_payload(acc2.to_payload())
    summary = acc1.finalize()
    combined = np.concatenate([a, b], axis=0)
    np.testing.assert_allclose(summary["mean"], combined.mean(axis=0), atol=1e-4)
    np.testing.assert_allclose(summary["std"], combined.std(axis=0), atol=1e-3)
    np.testing.assert_allclose(summary["min"], combined.min(axis=0), atol=1e-5)
    np.testing.assert_allclose(summary["max"], combined.max(axis=0), atol=1e-5)


def test_ik_reachability_and_real_peel_rollout_replay(tmp_path: Path) -> None:
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.POSITION_FF,
    )
    try:
        ik = GuardedDiffIK(env)
        executor = SkillExecutor(env, ik)

        ok_nom, _ = ik.check_pose_reachability(0.90, -0.24, 0.0, SkillKind.PEEL_LONG_FIXED)
        ok_short, _ = ik.check_pose_reachability(0.90, -0.24, math.pi, SkillKind.PEEL_SHORT_FIXED)
        ok_west, _ = ik.check_pose_reachability(0.96, 0.0, 0.5 * math.pi, SkillKind.PEEL_SHORT_WEST)
        ok_oob, _ = ik.check_pose_reachability(2.50, 2.50, 0.0, SkillKind.PEEL_LONG_FIXED)
        assert ok_nom is True
        assert ok_short is True
        assert ok_west is True
        assert ok_oob is False

        spec = EpisodeSpec(
            episode_id=1,
            seed=101,
            parent_episode_id=1,
            skill=SkillKind.ALIGN_SOUTH_FIXED,
            station=StationKind.FRONT_95CM,
            control_mode=ControlMode.POSITION_FF,
            tank_x=0.83,
            tank_y=-0.24,
            tank_yaw_rad=0.0,
            thermal_state="warm",
            adhesion_level="nominal",
        )
        res = executor.run_episode(spec, capture_branch_snapshot=False)
        assert res.success, f"Rollout failed: {res.failure_reason}"

        tape = build_tape_from_rollout(res, env)
        gate_ok, reasons = evaluate_quality_gate(tape, QualityGateSpec())
        assert gate_ok, f"Quality gate failed: {reasons}"
        assert float(np.std(tape.tau_arm)) > 0.1
        assert float(np.max(np.linalg.norm(tape.ft_ext_L[:, :3], axis=-1))) > 5.0 or float(
            np.max(np.linalg.norm(tape.ft_ext_R[:, :3], axis=-1))
        ) > 5.0

        tape_path = tmp_path / "ep_000001.h5"
        write_tape_h5(tape, tape_path)
        loaded = read_tape_h5(tape_path)
        np.testing.assert_allclose(loaded.qpos, tape.qpos)
        np.testing.assert_allclose(loaded.tau_arm, tape.tau_arm)
        np.testing.assert_allclose(loaded.ft_ext_L, tape.ft_ext_L)

        derived = derive_policy_steps(loaded, policy_hz=25.0)
        assert derived["state_56"].shape[1] == 56
        assert derived["state_28"].shape[1] == 28
        assert derived["action_16"].shape[1] == 16

        replay = verify_tape_replay(loaded, env, max_rmse_mm=5.0)
        assert replay["passed"], f"Replay failed: {replay}"
        assert replay["max_tcp_rmse_mm"] < 2.0
    finally:
        env.close()


def test_end_to_end_multiprocess_batch_with_filament_export(tmp_path: Path) -> None:
    cfg = BatchGenConfig(
        out_dir=tmp_path / "e2e_batch",
        station=StationKind.FRONT_95CM,
        skills=(
            SkillKind.FUNNEL_SOUTH_DROP,
            SkillKind.PEEL_LONG_FIXED,
            SkillKind.FUNNEL_WEST_ALIGN,
            SkillKind.PEEL_SHORT_WEST,
        ),
        control_mode=ControlMode.MIT_PHASE4,
        num_episodes=4,
        base_seed=777,
        pass1_workers=4,
        pass2_workers=2,
        branches_per_prefix=1,
        target_peel_seams=8,
        visual_dr=VisualDRSpec(num_dr_copies=2, render_backend="filament"),
        verify_replay_fraction=0.5,
    )
    report = run_full_batch(cfg)
    assert report["pass1"]["num_accepted"] == 4
    assert report["pass2"]["total_episodes"] == 8
    lerobot_dir = cfg.out_dir / "lerobot_v21"
    verify = verify_lerobot_v21_export(lerobot_dir)
    assert verify["verified"], f"LeRobot verification failed: {verify}"
