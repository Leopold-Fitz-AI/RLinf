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

import ast
import inspect

import numpy as np
import pytest

from feibian.tank_deflash.batch_datagen import short_flash_two_stage as short_mod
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
        assert int(metrics.get(key, 0)) == 0, (
            f"{context}: expected {key}==0, got {metrics.get(key)}"
        )


def test_overload_unload_velocity_opposes_tool_on_env_force() -> None:
    """Verify overload backoff strictly unloads along -f_w (F_tool_on_env convention)."""
    peel_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    out_robot = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    for f_w in (
        np.array([0.0, 0.0, 68.0], dtype=np.float64),
        np.array([45.0, -30.0, 15.0], dtype=np.float64),
        np.array([-20.0, 50.0, -25.0], dtype=np.float64),
    ):
        v_cmd = short_mod._overload_unload_velocity(
            f_w,
            peel_dir,
            out_robot,
            v_scale=-0.45,
            p_tcp_z=0.35,
            min_z=0.14,
        )
        expected = -0.05 * 0.45 * (f_w / np.linalg.norm(f_w))
        assert float(np.dot(v_cmd, f_w)) < 0.0, (
            f"Expected unloading against +f_w={f_w}, got {v_cmd}"
        )
        assert np.allclose(v_cmd, expected, atol=1e-9)

    # Near table floor, clamp downward unloading while keeping horizontal opposition.
    f_up_lat = np.array([30.0, -10.0, 60.0], dtype=np.float64)
    v_floor = short_mod._overload_unload_velocity(
        f_up_lat,
        peel_dir,
        out_robot,
        v_scale=-0.45,
        p_tcp_z=0.145,
        min_z=0.14,
    )
    assert float(v_floor[2]) >= 0.0
    assert float(np.dot(v_floor[:2], f_up_lat[:2])) < 0.0

    # Zero-force fallback retreats opposite peel_dir.
    v_zero = short_mod._overload_unload_velocity(
        np.zeros(3, dtype=np.float64),
        peel_dir,
        out_robot,
        v_scale=-0.30,
        p_tcp_z=0.35,
        min_z=0.14,
    )
    assert np.allclose(v_zero, np.array([0.0, 0.0, -0.015]), atol=1e-9)


def test_short_solver_has_no_hidden_label_branching() -> None:
    """Verify short-flash solver has zero pre-contact branching on hidden EpisodeSpec labels."""
    tree = ast.parse(inspect.getsource(short_mod))
    forbidden = {"thermal_state", "adhesion_level"}
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden:
            found.append(f"attr:{node.attr}")
        elif isinstance(node, ast.Name) and node.id in forbidden:
            found.append(f"name:{node.id}")
    assert not found, (
        f"Hidden-label references found in short_flash_two_stage.py: {found}"
    )

    cfg = short_mod.TwoStageShortConfig()
    assert cfg.stage1_split_seams == 8
    assert cfg.brace_force_s1_default_n > 0.0
    assert cfg.brace_force_s2_default_n > 0.0


@pytest.mark.parametrize(
    "control_mode",
    [ControlMode.MIT_PHASE4, ControlMode.POSITION_FF],
    ids=["mit_phase4", "position_ff"],
)
def test_quantize_commands_f32_preserves_hold_and_qd_explicit(
    control_mode: ControlMode,
) -> None:
    """Verify _quantize_commands_f32 snaps to float32 while preserving hold_contact & qd_explicit."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=control_mode,
    )
    try:
        ik = GuardedDiffIK(env)
        peeler = short_mod.TwoStageShortFlashPeeler(env, ik)
        q_l = env.get_arm_qpos("L") + np.linspace(0.011111111, 0.077777777, 7)
        q_r = env.get_arm_qpos("R") + np.linspace(0.012345678, 0.076543219, 7)
        qd_l = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7])
        env.command_arm("L", q_l, qd_des=qd_l, hold_contact=False)
        env.command_arm("R", q_r, qd_des=None, hold_contact=True)
        q_l_clipped = env._q_cmd["L"].copy()
        q_r_clipped = env._q_cmd["R"].copy()
        env.command_gripper("L", 0.123456789)
        env.command_gripper("R", 0.876543219)

        peeler._quantize_commands_f32()

        assert np.array_equal(
            env._q_cmd["L"], q_l_clipped.astype(np.float32).astype(np.float64)
        )
        assert np.array_equal(
            env._q_cmd["R"], q_r_clipped.astype(np.float32).astype(np.float64)
        )
        assert env._grip_cmd_frac["L"] == float(np.float32(0.123456789))
        assert env._grip_cmd_frac["R"] == float(np.float32(0.876543219))
        assert "L" not in env._vel_ff_hold_arms
        assert "R" in env._vel_ff_hold_arms
        assert env._qd_explicit["L"] is True
        assert env._qd_explicit["R"] is False
        assert np.allclose(env._qd_cmd["L"], qd_l)
    finally:
        env.close()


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
            assert branch_res.success, (
                f"Branch continuation failed ({tag}): {branch_res.failure_reason}"
            )
            assert branch_res.metrics["broken_pos_y"] == 21
            assert branch_res.metrics["pos_y_sheet_tear"] is False
            assert branch_res.metrics["use_vel_ff"] is True
            _assert_zero_contacts(branch_res.metrics, f"{tag}/branch")
    finally:
        env.close()
