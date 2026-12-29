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

"""Unit and integration tests for South real-chute pure-flash-pull alignment and chaining."""

from __future__ import annotations

import ast
import math
from pathlib import Path

from feibian.tank_deflash.batch_datagen.config import (
    ControlMode,
    EpisodeSpec,
    QualityGateSpec,
    SkillKind,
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
        "chute_dx_m",
        "chute_ds_m",
        "chute_dyaw_deg",
        "chute_friction",
    }
)


def _make_south_chute_spec(
    skill: SkillKind,
    *,
    chute_dx_m: float = 0.0,
    chute_ds_m: float = 0.0,
    chute_dyaw_deg: float = 0.0,
    chute_friction: float = 0.38,
    episode_id: int = 101,
    seed: int = 20261299,
) -> EpisodeSpec:
    """Deterministic FRONT_90CM real 56-deg chute-drop EpisodeSpec with fixed South base."""
    return EpisodeSpec(
        episode_id=episode_id,
        seed=seed,
        parent_episode_id=episode_id,
        skill=skill,
        station=StationKind.FRONT_90CM,
        control_mode=ControlMode.MIT_PHASE4,
        tank_x=0.90,
        tank_y=-0.43,
        tank_yaw_rad=0.0,
        thermal_state="warm",
        adhesion_level="nominal",
        table_friction=0.145,
        pad_friction=0.47,
        pad_solref_time=0.018,
        gripper_deadtime_s=0.0931,
        gripper_speed_mps=0.1623,
        base_se2=(0.90, -1.352, 0.5 * math.pi),
        from_chute=True,
        chute_dx_m=chute_dx_m,
        chute_ds_m=chute_ds_m,
        chute_dyaw_deg=chute_dyaw_deg,
        chute_friction=chute_friction,
    )


def test_south_flash_pull_no_hidden_label_branching() -> None:
    """Controller source must never read hidden DR or chute labels from specs or physics."""
    src_path = Path(__file__).resolve().parent.parent / "south_flash_pull.py"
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
    assert not found, f"Hidden DR label access detected in south_flash_pull.py: {found}"


def test_flash_pull_south_align_chute_drop_strict_gates_and_replay() -> None:
    """Real 56-deg chute drop aligns via FLASH_PULL_SOUTH_ALIGN with strict gates and < 2 mm replay."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_90CM,
        control_mode=ControlMode.MIT_PHASE4,
        use_vel_ff=True,
    )
    try:
        ik = GuardedDiffIK(env)
        executor = SkillExecutor(env, ik)
        spec = _make_south_chute_spec(
            SkillKind.FLASH_PULL_SOUTH_ALIGN,
            chute_dx_m=0.0,
            chute_ds_m=0.0,
            chute_dyaw_deg=0.0,
            chute_friction=0.38,
        )

        res = executor.run_episode(spec)
        tape = build_tape_from_rollout(res, env)
        gate_ok, gate_reasons = evaluate_quality_gate(tape, QualityGateSpec())
        m = tape.metrics

        assert res.success is True, f"South align failed: {res.failure_reason}"
        assert gate_ok is True, f"South QualityGate failed: {gate_reasons}"
        assert bool(m["from_chute"]) is True
        assert int(m["chute_broken_during_slide"]) == 0
        assert bool(m["chute_arrival_accepted"]) is True
        assert bool(m["funnel_in_basin"]) is True
        assert bool(m["unreachable_initial_clamp"]) is False
        assert int(m["robot_tank_contacts"]) == 0
        assert float(m["camera_all_peak_max_n"]) == 0.0
        assert int(m["broken_neg_y"]) == 0
        assert int(m["broken_pos_y"]) == 0
        assert float(m["max_norm_seam_damage_neg_y"]) < 1.0
        assert bool(m["tank_supported_on_table"]) is True
        assert int(m["tank_unsupported_steps"]) == 0
        assert float(m["max_tank_tilt_deg"]) <= 3.0
        assert float(m["peak_wrist_j4_j6_torque_nm"]) <= 18.0
        assert float(m["peak_ext_force_max"]) <= 75.0
        assert float(m["duration_s"]) <= 35.0

        # Base must stay strictly fixed at South base_se2=(0.90, -1.352, pi/2).
        assert abs(float(env.data.ctrl[env.task.base_act[0]]) - 0.90) < 1e-9
        assert abs(float(env.data.ctrl[env.task.base_act[1]]) - (-1.352)) < 1e-9
        assert abs(float(env.data.qpos[env.task.base_qadr[0]]) - 0.90) < 1e-3
        assert abs(float(env.data.qpos[env.task.base_qadr[1]]) - (-1.352)) < 1e-3

        policy = derive_policy_steps(tape, policy_hz=25.0)
        assert policy["action_16"].shape[1] == 16

        rep = verify_tape_replay(tape, env, max_rmse_mm=2.0)
        assert rep["passed"] is True, f"South 25 Hz replay failed: {rep}"
        assert float(rep["max_tcp_rmse_mm"]) < 2.0
    finally:
        env.close()


def test_flash_pull_south_align_unreachable_far_north_clean_abort() -> None:
    """Far-North unreachable chute drop aborts cleanly with 0 tank/cam contact and 0 broken seams."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_90CM,
        control_mode=ControlMode.MIT_PHASE4,
        use_vel_ff=True,
    )
    try:
        ik = GuardedDiffIK(env)
        executor = SkillExecutor(env, ik)
        spec = _make_south_chute_spec(
            SkillKind.FLASH_PULL_SOUTH_ALIGN,
            chute_dx_m=0.0,
            chute_ds_m=-0.16,
            chute_dyaw_deg=0.0,
            chute_friction=0.38,
            episode_id=102,
        )

        res = executor.run_episode(spec)
        m = res.metrics

        assert res.success is False
        assert res.failure_reason == "unreachable_initial_clamp"
        assert bool(m["unreachable_initial_clamp"]) is True
        assert int(m["robot_tank_contacts"]) == 0
        assert float(m["camera_all_peak_max_n"]) == 0.0
        assert int(m["broken_neg_y"]) == 0
        assert int(m["broken_pos_y"]) == 0
    finally:
        env.close()


def test_chained_south_flash_pull_cycle_33_of_33_and_single_tape_replay() -> None:
    """Unreset real-chute CHAINED_SOUTH_FLASH_PULL_CYCLE peels 33/33 and replays < 2 mm."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_90CM,
        control_mode=ControlMode.MIT_PHASE4,
        use_vel_ff=True,
    )
    try:
        ik = GuardedDiffIK(env)
        executor = SkillExecutor(env, ik)
        spec = _make_south_chute_spec(
            SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE,
            chute_dx_m=0.0,
            chute_ds_m=0.0,
            chute_dyaw_deg=0.0,
            chute_friction=0.38,
            episode_id=103,
        )

        res = executor.run_episode(spec)
        tape = build_tape_from_rollout(res, env)
        gate_ok, gate_reasons = evaluate_quality_gate(tape, QualityGateSpec())
        m = tape.metrics

        assert res.success is True, (
            f"Chained South rollout failed: {res.failure_reason}"
        )
        assert gate_ok is True, f"Chained South QualityGate failed: {gate_reasons}"
        assert bool(m["from_chute"]) is True
        assert int(m["chute_broken_during_slide"]) == 0
        assert bool(m["chute_arrival_accepted"]) is True
        assert bool(m["funnel_in_basin"]) is True
        assert int(m["broken_neg_y"]) == int(m["total_neg_y"]) == 33
        assert float(m["clamped_break_ratio"]) >= 0.70
        assert float(m["hard_zone_brace_fn_ratio"]) >= 0.95
        assert int(m["align_phase_robot_tank_contacts"]) == 0
        assert float(m["align_phase_camera_all_peak_max_n"]) == 0.0
        assert float(m["peak_wrist_j4_j6_torque_nm"]) <= 20.5
        assert float(m["max_tank_tilt_deg"]) <= 3.0
        assert bool(m["tank_supported_on_table"]) is True
        assert int(m["tank_unsupported_steps"]) == 0
        assert float(m["duration_s"]) <= 115.0

        # Base must stay strictly fixed at South base_se2=(0.90, -1.352, pi/2).
        assert abs(float(env.data.ctrl[env.task.base_act[0]]) - 0.90) < 1e-9
        assert abs(float(env.data.ctrl[env.task.base_act[1]]) - (-1.352)) < 1e-9
        assert abs(float(env.data.qpos[env.task.base_qadr[0]]) - 0.90) < 1e-3
        assert abs(float(env.data.qpos[env.task.base_qadr[1]]) - (-1.352)) < 1e-3

        policy = derive_policy_steps(tape, policy_hz=25.0)
        assert policy["action_16"].shape[1] == 16

        rep = verify_tape_replay(tape, env, max_rmse_mm=2.0)
        assert rep["passed"] is True, f"Chained South single-tape replay failed: {rep}"
        assert float(rep["max_tcp_rmse_mm"]) < 2.0
    finally:
        env.close()
