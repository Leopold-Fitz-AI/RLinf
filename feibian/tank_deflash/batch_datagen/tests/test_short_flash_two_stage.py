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

"""Integration tests for two-stage alternating-hand short-flash (pos_y) removal."""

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
from feibian.tank_deflash.batch_datagen.ik_solver import GuardedDiffIK
from feibian.tank_deflash.batch_datagen.primitives import SkillExecutor
from feibian.tank_deflash.batch_datagen.tape import (
    build_tape_from_rollout,
    evaluate_quality_gate,
    verify_tape_replay,
)


@pytest.mark.parametrize(
    "control_mode",
    [ControlMode.POSITION_FF, ControlMode.MIT_PHASE4],
    ids=["position_ff", "mit_phase4"],
)
def test_two_stage_short_flash_full_detachment_and_replay(
    control_mode: ControlMode,
) -> None:
    """Verify full 21/21 short-flash detachment, zero contacts, and exact open-loop replay."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=control_mode,
    )
    try:
        ik = GuardedDiffIK(env)
        executor = SkillExecutor(env, ik)
        spec = EpisodeSpec(
            episode_id=101,
            seed=101,
            parent_episode_id=101,
            skill=SkillKind.PEEL_SHORT_FIXED,
            station=StationKind.FRONT_95CM,
            control_mode=control_mode,
            tank_x=0.90,
            tank_y=-0.24,
            tank_yaw_rad=math.pi,
            thermal_state="warm",
            adhesion_level="nominal",
            peel_angle_deg=62.0,
        )
        result = executor.run_episode(spec, capture_branch_snapshot=True)
        assert result.success, f"Rollout failed: {result.failure_reason}"
        assert result.branch_snapshot is not None
        assert "_ctrl_meta" in result.branch_snapshot
        assert result.branch_snapshot["_ctrl_meta"].get("two_stage_short") is True

        tape = build_tape_from_rollout(result, env)
        strict_gate = QualityGateSpec(
            min_broken_seams_short=21,
            min_broken_ratio_short=1.0,
        )
        gate_ok, reasons = evaluate_quality_gate(tape, strict_gate)
        assert gate_ok, f"Strict 21/21 quality gate failed ({control_mode.value}): {reasons}"

        metrics = result.metrics
        assert metrics["broken_pos_y"] == 21
        assert metrics["robot_table_contacts"] == 0
        assert metrics["metal_tank_contacts"] == 0
        assert metrics["non_hand_tank_contacts"] == 0
        assert metrics["pos_y_sheet_tear"] is False
        assert metrics["clamped_break_ratio"] >= 0.70
        assert metrics["max_tank_tilt_deg"] <= 3.0

        # Confirm both Stage-1 and Stage-2 brace + peel + carry-drop phases occurred.
        phase_ids = {int(p) for p in tape.phase_id.tolist()}
        assert int(SkillPhase.BRACE_PRESS) in phase_ids
        assert int(SkillPhase.SEAM_PEEL) in phase_ids
        assert int(SkillPhase.CARRY_DROP) in phase_ids
        assert float(np.std(tape.tau_arm)) > 0.1

        replay = verify_tape_replay(tape, env, max_rmse_mm=5.0)
        assert replay["passed"], f"Open-loop VLA replay failed: {replay}"
        assert replay["broken_match"] is True
        assert replay["max_tcp_rmse_mm"] < 2.0

        # Verify K-way snapshot continuation via SkillExecutor.run_from_snapshot.
        if control_mode == ControlMode.MIT_PHASE4:
            branch_spec = EpisodeSpec(
                episode_id=102,
                seed=102,
                parent_episode_id=101,
                skill=SkillKind.PEEL_SHORT_FIXED,
                station=StationKind.FRONT_95CM,
                control_mode=control_mode,
                tank_x=0.90,
                tank_y=-0.24,
                tank_yaw_rad=math.pi,
                thermal_state="warm",
                adhesion_level="nominal",
                peel_angle_deg=60.0,
            )
            branch_res = executor.run_from_snapshot(branch_spec, result.branch_snapshot)
            assert branch_res.success, f"Branch continuation failed: {branch_res.failure_reason}"
            assert branch_res.metrics["broken_pos_y"] == 21
            assert branch_res.metrics["robot_table_contacts"] == 0
            assert branch_res.metrics["metal_tank_contacts"] == 0
            assert branch_res.metrics["non_hand_tank_contacts"] == 0
    finally:
        env.close()
