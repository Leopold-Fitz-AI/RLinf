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

"""Integration tests for base-frame-equivariant SE(2) planar funnels (South & West)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from feibian.tank_deflash.batch_datagen.config import (
    ControlMode,
    EpisodeSpec,
    QualityGateSpec,
    SkillKind,
    SkillPhase,
    StationKind,
)
from feibian.tank_deflash.batch_datagen.env_adapter import CalibratedDeflashEnv
from feibian.tank_deflash.batch_datagen.funnel_align import (
    PlanarSE2Funnel,
    _untuck_arms_equivariant,
)
from feibian.tank_deflash.batch_datagen.ik_solver import GuardedDiffIK
from feibian.tank_deflash.batch_datagen.primitives import SkillExecutor
from feibian.tank_deflash.batch_datagen.tape import (
    build_tape_from_rollout,
    evaluate_quality_gate,
    verify_tape_replay,
)


@pytest.mark.parametrize(
    (
        "label",
        "tank_x",
        "tank_y",
        "tank_yaw_deg",
        "table_friction",
        "pad_friction",
        "expect_motion",
    ),
    [
        ("south_nominal", 0.90, -0.24, 0.0, 0.16, 0.47, False),
        ("south_skewed_offcenter", 0.80, -0.12, 16.0, 0.14, 0.46, True),
    ],
    ids=["south_nominal", "south_skewed_offcenter"],
)
def test_funnel_south_drop_and_vla_replay(
    label: str,
    tank_x: float,
    tank_y: float,
    tank_yaw_deg: float,
    table_friction: float,
    pad_friction: float,
    expect_motion: bool,
) -> None:
    """Verify FUNNEL_SOUTH_DROP lands inside South long-flash basin with 0/0/0 contacts & <2 mm replay."""
    del label
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.MIT_PHASE4,
    )
    try:
        ik = GuardedDiffIK(env)
        executor = SkillExecutor(env, ik)
        spec = EpisodeSpec(
            episode_id=201 if expect_motion else 200,
            seed=201 if expect_motion else 200,
            parent_episode_id=201 if expect_motion else 200,
            skill=SkillKind.FUNNEL_SOUTH_DROP,
            station=StationKind.FRONT_95CM,
            control_mode=ControlMode.MIT_PHASE4,
            tank_x=tank_x,
            tank_y=tank_y,
            tank_yaw_rad=math.radians(tank_yaw_deg),
            table_friction=table_friction,
            pad_friction=pad_friction,
        )
        assert env.use_vel_ff is False
        result = executor.run_episode(spec)
        assert env.use_vel_ff is False
        assert result.success, f"South funnel rollout failed: {result.failure_reason}"

        metrics = result.metrics
        assert metrics["use_vel_ff"] is True
        assert metrics["funnel_in_basin"] is True
        assert metrics["broken_neg_y"] == 0
        assert metrics["broken_pos_y"] == 0
        assert metrics["robot_table_contacts"] == 0
        assert metrics["metal_tank_contacts"] == 0
        assert metrics["non_hand_tank_contacts"] == 0
        assert metrics["peak_ext_force_max"] <= 75.0
        assert metrics["peak_brace_force"] <= 52.0
        assert metrics["max_tank_tilt_deg"] <= 3.0

        if expect_motion:
            assert metrics["strokes_used"] >= 1
            assert metrics["align_improvement_m"] >= 0.08
            assert metrics["err_yaw_final_deg"] <= 5.0

            tape = build_tape_from_rollout(result, env)
            assert bool(tape.metrics.get("use_vel_ff")) is True
            gate_ok, reasons = evaluate_quality_gate(tape, QualityGateSpec())
            assert gate_ok, f"South funnel quality gate failed: {reasons}"
            assert float(np.std(tape.tau_arm)) > 0.1

            replay = verify_tape_replay(tape, env, max_rmse_mm=2.0)
            assert replay["passed"], (
                f"South funnel open-loop VLA replay failed: {replay}"
            )
            assert replay["broken_match"] is True
            assert replay["max_tcp_rmse_mm"] < 2.0
    finally:
        env.close()


def test_funnel_west_align_skewed_offcenter_and_vla_replay() -> None:
    """Verify FUNNEL_WEST_ALIGN lands inside West short-flash basin with 0/0/0 contacts & <2 mm replay."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.MIT_PHASE4,
    )
    try:
        ik = GuardedDiffIK(env)
        executor = SkillExecutor(env, ik)
        spec = EpisodeSpec(
            episode_id=202,
            seed=202,
            parent_episode_id=202,
            skill=SkillKind.FUNNEL_WEST_ALIGN,
            station=StationKind.FRONT_95CM,
            control_mode=ControlMode.MIT_PHASE4,
            tank_x=0.86,
            tank_y=-0.12,
            tank_yaw_rad=math.radians(74.0),
            table_friction=0.13,
            pad_friction=0.44,
        )
        assert env.use_vel_ff is False
        result = executor.run_episode(spec)
        assert env.use_vel_ff is False
        assert result.success, f"West funnel rollout failed: {result.failure_reason}"

        metrics = result.metrics
        assert metrics["use_vel_ff"] is True
        assert metrics["funnel_in_basin"] is True
        assert metrics["strokes_used"] >= 1
        assert metrics["align_improvement_m"] >= 0.08
        assert metrics["err_yaw_final_deg"] <= 4.5
        assert metrics["broken_neg_y"] == 0
        assert metrics["broken_pos_y"] == 0
        assert metrics["robot_table_contacts"] == 0
        assert metrics["metal_tank_contacts"] == 0
        assert metrics["non_hand_tank_contacts"] == 0
        assert metrics["peak_ext_force_max"] <= 75.0
        assert metrics["peak_brace_force"] <= 52.0
        assert metrics["max_tank_tilt_deg"] <= 3.0

        tape = build_tape_from_rollout(result, env)
        assert bool(tape.metrics.get("use_vel_ff")) is True
        gate_ok, reasons = evaluate_quality_gate(tape, QualityGateSpec())
        assert gate_ok, f"West funnel quality gate failed: {reasons}"
        assert float(np.std(tape.tau_arm)) > 0.1

        replay = verify_tape_replay(tape, env, max_rmse_mm=2.0)
        assert replay["passed"], f"West funnel open-loop VLA replay failed: {replay}"
        assert replay["broken_match"] is True
        assert replay["max_tcp_rmse_mm"] < 2.0
    finally:
        env.close()


def test_planar_se2_funnel_align_to_basin_contract() -> None:
    """Verify PlanarSE2Funnel.align_to_basin public return contract directly on skewed West tank."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.MIT_PHASE4,
    )
    try:
        ik = GuardedDiffIK(env)
        funnel = PlanarSE2Funnel(env, ik)
        spec = EpisodeSpec(
            episode_id=203,
            seed=203,
            parent_episode_id=203,
            skill=SkillKind.FUNNEL_WEST_ALIGN,
            station=StationKind.FRONT_95CM,
            control_mode=ControlMode.MIT_PHASE4,
            tank_x=0.88,
            tank_y=0.12,
            tank_yaw_rad=math.radians(104.0),
            table_friction=0.15,
            pad_friction=0.48,
        )
        env.reset_episode(spec)

        step_count = 0

        def _step_cb(phase: SkillPhase) -> None:
            nonlocal step_count
            env.step_control(n_substeps=10, phase=phase)
            step_count += 1

        _untuck_arms_equivariant(env, ik, _step_cb, open_frac=0.0)
        basin = env.station_spec.get_basin(spec.skill)
        info = funnel.align_to_basin(basin, _step_cb, max_cycles=4)

        required_keys = (
            "in_basin",
            "err_xy_init_m",
            "err_xy_final_m",
            "err_yaw_init_deg",
            "err_yaw_final_deg",
            "improvement_m",
            "strokes_used",
        )
        for key in required_keys:
            assert key in info, f"Missing required key {key!r} from align_to_basin()"

        assert info["in_basin"] is True
        assert info["improvement_m"] > 0.08
        assert info["strokes_used"] >= 1
        assert step_count >= 100

        safety = env.get_safety_metrics()
        assert safety["broken_neg_y"] == 0
        assert safety["broken_pos_y"] == 0
        assert safety["robot_table_contacts"] == 0
        assert safety["metal_tank_contacts"] == 0
        assert safety["non_hand_tank_contacts"] == 0
        assert safety["max_tank_tilt_deg"] <= 3.0
    finally:
        env.close()
