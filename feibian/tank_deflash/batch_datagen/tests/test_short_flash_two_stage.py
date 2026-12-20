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


def _build_nominal_short_spec(
    env: CalibratedDeflashEnv,
    skill: SkillKind,
    control_mode: ControlMode,
    *,
    episode_id: int,
    parent_episode_id: int,
    peel_angle_deg: float = 62.0,
) -> EpisodeSpec:
    """Build a basin-center ``EpisodeSpec`` for South-fixed or West short-flash peel."""
    basin = env.station_spec.get_basin(skill)
    base_se2 = (
        env.station_spec.west_base_se2
        if skill == SkillKind.PEEL_SHORT_WEST
        else env.station_spec.base_se2
    )
    return EpisodeSpec(
        episode_id=episode_id,
        seed=episode_id,
        parent_episode_id=parent_episode_id,
        skill=skill,
        station=StationKind.FRONT_95CM,
        control_mode=control_mode,
        tank_x=basin.center_x,
        tank_y=basin.center_y,
        tank_yaw_rad=basin.center_yaw_rad,
        base_se2=base_se2,
        thermal_state="warm",
        adhesion_level="nominal",
        peel_angle_deg=peel_angle_deg,
    )


def _assert_zero_contacts(metrics: dict[str, object], context: str) -> None:
    """Assert zero contact violations across all six monitored contact channels."""
    for key in (
        "robot_table_contacts",
        "metal_tank_contacts",
        "non_hand_tank_contacts",
        "robot_conveyor_contacts",
        "robot_plc_contacts",
        "robot_self_contacts",
    ):
        assert int(metrics.get(key, 0)) == 0, f"{context}: expected {key}==0, got {metrics.get(key)}"


@pytest.mark.parametrize(
    ("skill", "control_mode"),
    [
        (SkillKind.PEEL_SHORT_FIXED, ControlMode.POSITION_FF),
        (SkillKind.PEEL_SHORT_FIXED, ControlMode.MIT_PHASE4),
        (SkillKind.PEEL_SHORT_WEST, ControlMode.POSITION_FF),
        (SkillKind.PEEL_SHORT_WEST, ControlMode.MIT_PHASE4),
    ],
    ids=[
        "fixed_position_ff",
        "fixed_mit_phase4",
        "west_position_ff",
        "west_mit_phase4",
    ],
)
def test_two_stage_short_flash_full_detachment_and_replay(
    skill: SkillKind,
    control_mode: ControlMode,
) -> None:
    """Verify 21/21 short-flash detachment, zero contacts, <2 mm replay, and branching."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=control_mode,
    )
    try:
        ik = GuardedDiffIK(env)
        executor = SkillExecutor(env, ik)
        base_id = 101 if skill == SkillKind.PEEL_SHORT_FIXED else 201
        spec = _build_nominal_short_spec(
            env,
            skill,
            control_mode,
            episode_id=base_id,
            parent_episode_id=base_id,
            peel_angle_deg=62.0,
        )
        result = executor.run_episode(spec, capture_branch_snapshot=True)
        tag = f"{skill.value}/{control_mode.value}"
        assert result.success, f"Rollout failed ({tag}): {result.failure_reason}"
        assert result.branch_snapshot is not None
        assert "_ctrl_meta" in result.branch_snapshot
        assert result.branch_snapshot["_ctrl_meta"].get("two_stage_short") is True

        tape = build_tape_from_rollout(result, env)
        strict_gate = QualityGateSpec(
            min_broken_seams_short=21,
            min_broken_ratio_short=1.0,
        )
        gate_ok, reasons = evaluate_quality_gate(tape, strict_gate)
        assert gate_ok, f"Strict 21/21 quality gate failed ({tag}): {reasons}"

        metrics = result.metrics
        assert metrics["broken_pos_y"] == 21
        assert metrics["pos_y_sheet_tear"] is False
        assert metrics["clamped_break_ratio"] >= 0.70
        assert metrics["use_vel_ff"] is True
        _assert_zero_contacts(metrics, tag)

        cam_peaks = metrics.get("camera_flash_peak_n") or {}
        cam_max = max((float(v) for v in cam_peaks.values()), default=0.0)
        assert cam_max <= 3.0, f"{tag}: camera_flash_peak_n={cam_max:.2f} N > 3.0 N"
        assert float(metrics["peak_brace_force"]) <= 52.0
        assert float(metrics["peak_ext_force_max"]) <= 75.0
        assert float(metrics["max_tank_tilt_deg"]) <= 3.0

        # Confirm both Stage-1 and Stage-2 brace + peel + carry-drop phases occurred.
        phase_ids = {int(p) for p in tape.phase_id.tolist()}
        assert int(SkillPhase.BRACE_PRESS) in phase_ids
        assert int(SkillPhase.SEAM_PEEL) in phase_ids
        assert int(SkillPhase.CARRY_DROP) in phase_ids
        assert float(np.std(tape.tau_arm)) > 0.1

        replay = verify_tape_replay(tape, env, max_rmse_mm=2.0)
        assert replay["passed"], f"Open-loop VLA replay failed ({tag}): {replay}"
        assert replay["broken_match"] is True
        assert replay["max_tcp_rmse_mm"] < 2.0

        # Verify K-way snapshot continuation via SkillExecutor.run_from_snapshot.
        if control_mode == ControlMode.MIT_PHASE4:
            branch_spec = _build_nominal_short_spec(
                env,
                skill,
                control_mode,
                episode_id=base_id + 1,
                parent_episode_id=base_id,
                peel_angle_deg=60.0,
            )
            branch_res = executor.run_from_snapshot(branch_spec, result.branch_snapshot)
            assert branch_res.success, f"Branch continuation failed ({tag}): {branch_res.failure_reason}"
            assert branch_res.metrics["broken_pos_y"] == 21
            assert branch_res.metrics["pos_y_sheet_tear"] is False
            assert branch_res.metrics["use_vel_ff"] is True
            _assert_zero_contacts(branch_res.metrics, f"{tag}/branch")
    finally:
        env.close()
