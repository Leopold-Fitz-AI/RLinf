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

"""Unit and integration tests for West zero-tank-contact flash-pull alignment."""

from __future__ import annotations

import ast
from pathlib import Path

import mujoco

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
    derive_policy_steps,
    evaluate_quality_gate,
    verify_tape_replay,
)

_HIDDEN_DR_LABELS = frozenset(
    {
        "thermal_state",
        "adhesion_level",
        "table_friction",
        "pad_friction",
        "pad_solref_time",
        "gripper_deadtime_s",
        "gripper_speed_mps",
        "sticky_force_scale",
        "seam_strength_scale",
    }
)


def _make_sobol_ep12_spec(skill: SkillKind) -> EpisodeSpec:
    """Deterministic post-South FRONT_90CM EpisodeSpec matching Sobol DR episode 12."""
    return EpisodeSpec(
        episode_id=12,
        seed=20261236,
        parent_episode_id=12,
        skill=skill,
        station=StationKind.FRONT_90CM,
        control_mode=ControlMode.MIT_PHASE4,
        tank_x=0.9611446153372527,
        tank_y=-0.3764014138840139,
        tank_yaw_rad=0.2256786920652823,
        thermal_state="warm",
        adhesion_level="heavy",
        table_friction=0.16855700253974648,
        pad_friction=0.406612885594368,
        pad_solref_time=0.023375811396166683,
        gripper_deadtime_s=0.08209446049295366,
        gripper_speed_mps=0.15693102397024633,
        neg_y_removed=True,
        base_se2=(-0.132, 0.0, 0.0),
    )


def test_west_flash_pull_no_hidden_label_branching() -> None:
    """Controller source must never read hidden DR labels from specs or physics."""
    src_path = Path(__file__).resolve().parent.parent / "west_flash_pull.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _HIDDEN_DR_LABELS:
            found.append(f"attr:{node.attr}")
        elif isinstance(node, ast.Name) and node.id in _HIDDEN_DR_LABELS:
            found.append(f"name:{node.id}")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value in _HIDDEN_DR_LABELS
        ):
            found.append(f"const:{node.value}")
    assert not found, f"Hidden DR label access detected in west_flash_pull.py: {found}"


def test_tank_unsupported_steps_detects_real_lift() -> None:
    """Substep-aware support tracking still trips immediately when tank lifts off table."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_90CM,
        control_mode=ControlMode.MIT_PHASE4,
        use_vel_ff=True,
    )
    try:
        spec = _make_sobol_ep12_spec(SkillKind.FLASH_PULL_WEST_ALIGN)
        env.reset_episode(spec)
        env.step_control(n_substeps=10, phase=SkillPhase.ALIGN_TANK)
        m_on = env.get_safety_metrics()
        assert m_on["tank_supported_on_table"] is True
        assert int(m_on["tank_unsupported_steps"]) == 0

        # Lift the tank 40 mm off the table so all 10 substeps of the next step are unsupported.
        tadr = env.task.tank_qadr
        env.data.qpos[tadr + 2] += 0.040
        mujoco.mj_forward(env.model, env.data)
        env.step_control(n_substeps=10, phase=SkillPhase.ALIGN_TANK)
        m_off = env.get_safety_metrics()
        assert m_off["tank_supported_on_table"] is False
        assert int(m_off["tank_unsupported_steps"]) >= 1
    finally:
        env.close()


def test_flash_pull_west_align_standalone_strict_gates_and_replay() -> None:
    """Standalone FLASH_PULL_WEST_ALIGN passes all strict gates, fixed base_se2, and 25 Hz replay."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_90CM,
        control_mode=ControlMode.MIT_PHASE4,
        use_vel_ff=True,
    )
    try:
        ik = GuardedDiffIK(env)
        executor = SkillExecutor(env, ik)
        spec = _make_sobol_ep12_spec(SkillKind.FLASH_PULL_WEST_ALIGN)
        base_y_init = float(spec.base_se2[1])  # type: ignore[index]

        res = executor.run_episode(spec)
        tape = build_tape_from_rollout(res, env)
        gate_ok, gate_reasons = evaluate_quality_gate(tape, QualityGateSpec())
        m = tape.metrics

        assert res.success is True, f"Rollout failed: {res.failure_reason}"
        assert gate_ok is True, f"QualityGate failed: {gate_reasons}"
        assert bool(m["m1_in_basin"]) is True
        assert bool(m["m2_in_basin"]) is True
        assert float(m["base_y_glide_m"]) == 0.0
        assert int(m["robot_tank_contacts"]) == 0
        assert float(m["camera_all_peak_max_n"]) == 0.0
        assert int(m["broken_pos_y"]) == 0
        assert int(m["broken_neg_y"]) == 0
        assert bool(m["tank_supported_on_table"]) is True
        assert int(m["tank_unsupported_steps"]) == 0
        assert float(m["max_tank_tilt_deg"]) <= 3.0
        assert float(m["peak_wrist_j4_j6_torque_nm"]) <= 18.0
        assert float(m["peak_ext_force_max"]) <= 75.0
        assert float(m["duration_s"]) <= 30.0

        # Standalone alignment must keep base_se2 strictly fixed so 16-D replay is bit-exact.
        base_y_end = float(env.data.qpos[env.task.base_qadr[1]])
        assert abs(base_y_end - base_y_init) < 1e-4

        policy = derive_policy_steps(tape, policy_hz=25.0)
        assert policy["action_16"].shape[1] == 16

        rep = verify_tape_replay(tape, env, max_rmse_mm=2.0)
        assert rep["passed"] is True, f"25 Hz replay failed: {rep}"
        assert float(rep["max_tcp_rmse_mm"]) < 2.0
    finally:
        env.close()


def test_chained_west_flash_pull_cycle_21_of_21() -> None:
    """Unreset fixed-base CHAINED_WEST_FLASH_PULL_CYCLE aligns, peels 21/21, and replays < 2 mm."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_90CM,
        control_mode=ControlMode.MIT_PHASE4,
        use_vel_ff=True,
    )
    try:
        ik = GuardedDiffIK(env)
        executor = SkillExecutor(env, ik)
        spec = _make_sobol_ep12_spec(SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE)
        base_y_init = float(spec.base_se2[1])  # type: ignore[index]

        res = executor.run_episode(spec)
        tape = build_tape_from_rollout(res, env)
        gate_ok, gate_reasons = evaluate_quality_gate(tape, QualityGateSpec())
        m = tape.metrics

        assert res.success is True, f"Chained rollout failed: {res.failure_reason}"
        assert gate_ok is True, f"Chained QualityGate failed: {gate_reasons}"
        assert float(m["base_y_glide_m"]) == 0.0
        assert int(m["broken_pos_y"]) == 21
        assert float(m["clamped_break_ratio"]) >= 0.70
        assert float(m["hard_zone_brace_fn_ratio"]) >= 0.95
        assert int(m["align_phase_robot_tank_contacts"]) == 0
        assert float(m["align_phase_camera_all_peak_max_n"]) == 0.0
        assert float(m["max_tank_tilt_deg"]) <= 3.0
        assert bool(m["tank_supported_on_table"]) is True
        assert int(m["tank_unsupported_steps"]) == 0

        # Base must stay fixed at global west_base_se2=(-0.132, 0.0, 0.0) throughout the cycle.
        base_y_end = float(env.data.qpos[env.task.base_qadr[1]])
        assert abs(base_y_end - base_y_init) < 1e-4

        policy = derive_policy_steps(tape, policy_hz=25.0)
        assert policy["action_16"].shape[1] == 16

        rep = verify_tape_replay(tape, env, max_rmse_mm=2.0)
        assert rep["passed"] is True, f"Chained single-tape 16-D replay failed: {rep}"
        assert float(rep["max_tcp_rmse_mm"]) < 2.0
    finally:
        env.close()
