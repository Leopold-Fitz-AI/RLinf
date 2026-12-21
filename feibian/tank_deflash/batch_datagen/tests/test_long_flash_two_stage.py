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

"""Integration tests for two-stage SE(2) tank-frame long-flash (neg_y) removal."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

from feibian.tank_deflash.batch_datagen import long_flash_two_stage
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
from feibian.tank_deflash.batch_datagen.long_flash_two_stage import (
    TwoStageLongFlashPeeler,
)
from feibian.tank_deflash.batch_datagen.primitives import SkillExecutor
from feibian.tank_deflash.batch_datagen.tape import (
    build_tape_from_rollout,
    evaluate_quality_gate,
    verify_tape_replay,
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
        assert int(metrics.get(key, 0)) == 0, (
            f"{context}: expected {key}==0, got {metrics.get(key)}"
        )


@pytest.mark.parametrize(
    "control_mode",
    [ControlMode.POSITION_FF, ControlMode.MIT_PHASE4],
    ids=["position_ff", "mit_phase4"],
)
def test_long_flash_full_strip_detachment_and_replay(
    control_mode: ControlMode,
) -> None:
    """Verify 33/33 long-flash detachment, zero contacts, <2 mm replay, and branching."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=control_mode,
    )
    try:
        ik = GuardedDiffIK(env)
        executor = SkillExecutor(env, ik)
        spec = EpisodeSpec(
            episode_id=201,
            seed=201,
            parent_episode_id=201,
            skill=SkillKind.PEEL_LONG_FIXED,
            station=StationKind.FRONT_95CM,
            control_mode=control_mode,
            tank_x=0.90,
            tank_y=-0.24,
            tank_yaw_rad=0.0,
            thermal_state="warm",
            adhesion_level="nominal",
            peel_angle_deg=62.0,
        )
        tag = f"peel_long_fixed/{control_mode.value}"
        result = executor.run_episode(spec, capture_branch_snapshot=True)
        assert result.success, f"Long peel failed ({tag}): {result.failure_reason}"
        assert result.branch_snapshot is not None
        assert "_ctrl_meta" in result.branch_snapshot
        assert result.branch_snapshot["_ctrl_meta"].get("two_stage_long") is True

        tape = build_tape_from_rollout(result, env)
        strict_gate = QualityGateSpec(
            min_broken_seams_long=33,
            min_broken_ratio_long=1.0,
            require_no_ear_premature_break=True,
        )
        gate_ok, reasons = evaluate_quality_gate(tape, strict_gate)
        assert gate_ok, f"Strict 33/33 quality gate failed ({tag}): {reasons}"

        metrics = result.metrics
        assert metrics["broken_neg_y"] == 33
        assert metrics["clips_broken"] == 3
        assert metrics["ear_premature_break"] is False
        assert metrics["clamped_break_ratio"] >= 0.70
        assert metrics["use_vel_ff"] is True
        _assert_zero_contacts(metrics, tag)

        cam_peaks = metrics.get("camera_flash_peak_n") or {}
        cam_max = max((float(v) for v in cam_peaks.values()), default=0.0)
        assert cam_max <= 3.0, f"{tag}: camera_flash_peak_n={cam_max:.2f} N > 3.0 N"
        assert float(metrics["peak_brace_force"]) <= 52.0
        assert float(metrics["peak_ext_force_max"]) <= 75.0
        assert float(metrics["max_tank_tilt_deg"]) <= 3.0

        phase_ids = {int(p) for p in tape.phase_id.tolist()}
        assert int(SkillPhase.BRACE_PRESS) in phase_ids
        assert int(SkillPhase.EAR_PEEL) in phase_ids
        assert int(SkillPhase.SEAM_PEEL) in phase_ids
        assert int(SkillPhase.CLIP_POP) in phase_ids
        assert int(SkillPhase.CARRY_DROP) in phase_ids
        assert float(np.std(tape.tau_arm)) > 0.1

        replay = verify_tape_replay(tape, env, max_rmse_mm=2.0)
        assert replay["passed"], f"Open-loop VLA replay failed ({tag}): {replay}"
        assert replay["broken_match"] is True
        assert replay["max_tcp_rmse_mm"] < 2.0

        if control_mode == ControlMode.MIT_PHASE4:
            branch_spec = EpisodeSpec(
                episode_id=202,
                seed=202,
                parent_episode_id=201,
                skill=SkillKind.PEEL_LONG_FIXED,
                station=StationKind.FRONT_95CM,
                control_mode=control_mode,
                tank_x=0.90,
                tank_y=-0.24,
                tank_yaw_rad=0.0,
                thermal_state="warm",
                adhesion_level="nominal",
                peel_angle_deg=66.0,
            )
            branch_res = executor.run_from_snapshot(branch_spec, result.branch_snapshot)
            assert branch_res.success, (
                f"Long branch failed ({tag}): {branch_res.failure_reason}"
            )
            assert branch_res.metrics["broken_neg_y"] == 33
            assert branch_res.metrics["clips_broken"] == 3
            assert branch_res.metrics["ear_premature_break"] is False
            assert branch_res.metrics["use_vel_ff"] is True
            _assert_zero_contacts(branch_res.metrics, f"{tag}/branch")
    finally:
        env.close()


def test_long_flash_has_no_hidden_label_branching() -> None:
    """Assert long_flash_two_stage never reads hidden thermal/adhesion simulator labels."""
    src_path = Path(inspect.getsourcefile(long_flash_two_stage) or "")
    assert src_path.is_file(), f"Could not locate source file: {src_path}"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden = {
        "thermal_state",
        "adhesion_level",
        "episode_thermal_state",
        "is_cooled",
        "is_heavy",
        "is_hard",
    }
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden:
            found.append(f"L{node.lineno}:.{node.attr}")
        elif isinstance(node, ast.Name) and node.id in forbidden:
            found.append(f"L{node.lineno}:{node.id}")
    assert not found, (
        f"Expected zero hidden-label references in {src_path.name}, found {found}"
    )


@pytest.mark.parametrize(
    "control_mode",
    [ControlMode.POSITION_FF, ControlMode.MIT_PHASE4],
    ids=["position_ff", "mit_phase4"],
)
def test_quantize_commands_f32_preserves_vel_ff_and_qd(
    control_mode: ControlMode,
) -> None:
    """Verify _quantize_commands_f32 quantizes to float32 without wiping vel-FF or qd."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=control_mode,
    )
    try:
        ik = GuardedDiffIK(env)
        peeler = TwoStageLongFlashPeeler(env, ik)
        q_l = env.get_arm_qpos("L") + np.array(
            [0.0123456789, -0.0234567891, 0.0034567892, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        q_r = env.get_arm_qpos("R") + np.array(
            [-0.0111111111, 0.0222222222, -0.0033333333, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )
        qd_l = np.array([0.1, -0.2, 0.05, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        grip_l = 0.333333333333
        grip_r = 0.666666666666

        env.command_arm("L", q_l, qd_des=qd_l, hold_contact=False)
        env.command_arm("R", q_r, qd_des=None, hold_contact=True)
        q_l_clipped = env._q_cmd["L"].copy()
        q_r_clipped = env._q_cmd["R"].copy()
        env.command_gripper("L", grip_l)
        env.command_gripper("R", grip_r)

        peeler._quantize_commands_f32()

        np.testing.assert_array_equal(
            env._q_cmd["L"],
            np.asarray(q_l_clipped, dtype=np.float32).astype(np.float64),
        )
        np.testing.assert_array_equal(
            env._q_cmd["R"],
            np.asarray(q_r_clipped, dtype=np.float32).astype(np.float64),
        )
        assert "L" not in env._vel_ff_hold_arms, (
            "Expected 'L' (explicit qd_des) to remain outside _vel_ff_hold_arms"
        )
        assert "R" in env._vel_ff_hold_arms, (
            "Expected _vel_ff_hold_arms to preserve 'R' after f32 quantization"
        )
        assert env._qd_explicit["L"] is True
        np.testing.assert_allclose(env._qd_cmd["L"], qd_l, atol=1e-12)
        assert env._qd_explicit["R"] is False
        assert env._grip_cmd_frac["L"] == float(np.float32(grip_l))
        assert env._grip_cmd_frac["R"] == float(np.float32(grip_r))

        calls: list[SkillPhase] = []
        wrapped = peeler._wrap_f32_step_cb(calls.append)
        assert peeler._wrap_f32_step_cb(wrapped) is wrapped
        wrapped(SkillPhase.SEAM_PEEL)
        assert calls == [SkillPhase.SEAM_PEEL]
    finally:
        env.close()
