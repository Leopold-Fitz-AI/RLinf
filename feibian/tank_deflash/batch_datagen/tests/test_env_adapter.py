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

"""Unit & physics verification tests for ``CalibratedDeflashEnv``."""

from __future__ import annotations

import math
import time

import mujoco
import numpy as np
import pytest

from feibian.tank_deflash.batch_datagen.config import (
    ControlMode,
    EpisodeSpec,
    SkillKind,
    SkillPhase,
    StationKind,
)
from feibian.tank_deflash.batch_datagen.env_adapter import CalibratedDeflashEnv
from feibian.tank_deflash.batch_datagen.ik_solver import (
    GuardedDiffIK,
    pad_brace_orientation,
)
from feibian.tank_deflash.tank_deflash_task import tool_rot


def _make_spec(
    station: StationKind,
    control_mode: ControlMode,
    *,
    seed: int = 42,
    tank_x: float = 0.90,
    tank_y: float = -0.24,
    tank_yaw_rad: float = 0.0,
    table_friction: float = 0.165,
    pad_friction: float = 0.51,
    pad_solref_time: float = 0.021,
    sticky_force_scale: float = 1.15,
    adhesion_level: str = "nominal",
    thermal_state: str = "warm",
) -> EpisodeSpec:
    return EpisodeSpec(
        episode_id=1,
        seed=seed,
        parent_episode_id=1,
        skill=SkillKind.PEEL_LONG_FIXED if abs(tank_yaw_rad) < 1.0 else SkillKind.PEEL_SHORT_FIXED,
        station=station,
        control_mode=control_mode,
        tank_x=tank_x,
        tank_y=tank_y,
        tank_yaw_rad=tank_yaw_rad,
        thermal_state=thermal_state,
        adhesion_level=adhesion_level,
        table_friction=table_friction,
        pad_friction=pad_friction,
        pad_solref_time=pad_solref_time,
        sticky_force_scale=sticky_force_scale,
    )


@pytest.fixture(
    scope="module",
    params=[
        (StationKind.FRONT_95CM, ControlMode.POSITION_FF),
        (StationKind.FRONT_95CM, ControlMode.MIT_PHASE4),
        (StationKind.FRONT_77CM, ControlMode.POSITION_FF),
        (StationKind.FRONT_77CM, ControlMode.MIT_PHASE4),
    ],
    ids=[
        "95cm-pos_ff",
        "95cm-mit_phase4",
        "77cm-pos_ff",
        "77cm-mit_phase4",
    ],
)
def calibrated_env(request: pytest.FixtureRequest) -> CalibratedDeflashEnv:
    station, mode = request.param
    env = CalibratedDeflashEnv(station=station, control_mode=mode)
    yield env
    env.close()


def test_public_contract_and_post_reset_dr_idempotency(
    calibrated_env: CalibratedDeflashEnv,
) -> None:
    env = calibrated_env
    # Public attributes contract
    for attr in (
        "task",
        "model",
        "data",
        "station_spec",
        "control_mode",
        "calib",
        "mit_params",
        "arm_qpos_idx",
        "arm_dof_idx",
        "arm_act_idx",
        "grip_act_idx",
        "tcp_site_id",
        "ft_site_id",
        "pad_site_id",
        "elbow_body_id",
    ):
        assert hasattr(env, attr), f"Missing required attribute {attr}"

    for s in ("L", "R"):
        assert env.arm_qpos_idx[s].shape == (7,)
        assert env.arm_dof_idx[s].shape == (7,)
        assert env.arm_act_idx[s].shape == (7,)
        assert isinstance(env.grip_act_idx[s], int) and env.grip_act_idx[s] >= 0
        assert env.tcp_site_id[s] >= 0
        assert env.ft_site_id[s] >= 0
        assert env.pad_site_id[s] >= 0
        assert env.elbow_body_id[s] >= 0

    spec1 = _make_spec(
        env.station_spec.kind,
        env.control_mode,
        table_friction=0.172,
        pad_friction=0.525,
        pad_solref_time=0.022,
        sticky_force_scale=1.18,
    )
    info1 = env.reset_episode(spec1)
    assert info1["sim_time"] == pytest.approx(0.0, abs=1e-9)
    assert env.ee_mass["L"] > 1.8 and env.ee_mass["R"] > 1.8

    # Verify tank pose & zero tilt
    tx, ty, tyaw, tilt = env.get_tank_pose_se2()
    assert abs(tx - spec1.tank_x) < 0.015
    assert abs(ty - spec1.tank_y) < 0.015
    assert abs(tyaw - spec1.tank_yaw_rad) < 0.05
    assert tilt < 1.5

    # Verify table_top friction NOT clobbered by task.reset()
    table_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    assert env.model.geom_friction[table_gid, 0] == pytest.approx(0.172, abs=1e-6)

    # Verify silicone pad friction & solref applied while serrated jaws stay high-friction
    palm_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "L_side_palm_pad_col")
    assert env.model.geom_friction[palm_gid, 0] == pytest.approx(0.525, abs=1e-6)
    assert env.model.geom_solref[palm_gid, 0] == pytest.approx(0.022, abs=1e-6)
    assert env.model.geom_solref[palm_gid, 1] == pytest.approx(1.0, abs=1e-6)

    serr_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "L_jaw1_serrated_pad_col")
    assert env.model.geom_friction[serr_gid, 0] >= 1.5

    # Verify calibrated camera FOVs (0980 head stereo 90.06 deg, D405 wrist 62.82 deg)
    head_cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
    lw_cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "L_wrist_cam")
    assert 88.0 <= float(env.model.cam_fovy[head_cid]) <= 92.0
    assert 60.0 <= float(env.model.cam_fovy[lw_cid]) <= 65.0

    # Verify arm_mass_scale idempotency across repeated reset_episode() calls
    masses_1 = env.model.body_mass.copy()
    inertias_1 = env.model.body_inertia.copy()
    sticky_eqs = sorted(env.task._sticky_seam_eqs)
    assert len(sticky_eqs) >= 2
    sticky_force_118 = env.task.eq_break_force[sticky_eqs[0]]

    spec2 = _make_spec(
        env.station_spec.kind,
        env.control_mode,
        table_friction=0.1393,
        pad_friction=0.4706,
        pad_solref_time=0.018,
        sticky_force_scale=1.0,
    )
    env.reset_episode(spec2)
    assert np.allclose(env.model.body_mass, masses_1, rtol=0.0, atol=1e-12)
    assert np.allclose(env.model.body_inertia, inertias_1, rtol=0.0, atol=1e-12)
    assert env.model.geom_friction[table_gid, 0] == pytest.approx(0.1393, abs=1e-6)
    sticky_force_100 = env.task.eq_break_force[sticky_eqs[0]]
    assert sticky_force_118 == pytest.approx(sticky_force_100 * 1.18, rel=1e-4)


def test_zero_gravity_sag_torques_gripper_delay_and_telemetry(
    calibrated_env: CalibratedDeflashEnv,
) -> None:
    env = calibrated_env
    spec = _make_spec(env.station_spec.kind, env.control_mode)
    env.reset_episode(spec)

    p0_L, _ = env.get_site_pose(env.tcp_site_id["L"])
    p0_R, _ = env.get_site_pose(env.tcp_site_id["R"])
    q0_L = env.get_arm_qpos("L")
    q0_R = env.get_arm_qpos("R")

    # Fixed base must ignore command_base_se2
    base_before = env.data.qpos[env.task.base_qadr].copy()
    env.command_base_se2(0.0, 0.0, 0.0)

    # Hold static target for 20 steps (0.4 s) -> zero gravity sag (< 2 mm)
    expected_keys = {
        "sim_time",
        "qpos",
        "qvel",
        "q_arm_14",
        "qd_arm_14",
        "tau_arm_14",
        "q_cmd_14",
        "grip_state_2",
        "grip_cmd_2",
        "ft_ext_L_6",
        "ft_ext_R_6",
        "eq_active",
        "phase_id",
    }
    step_out = {}
    for _ in range(20):
        env.command_arm("L", q0_L)
        env.command_arm("R", q0_R)
        step_out = env.step_control(n_substeps=10, phase=SkillPhase.APPROACH)

    assert set(step_out.keys()) == expected_keys
    assert step_out["phase_id"] == int(SkillPhase.APPROACH)
    assert step_out["sim_time"] == pytest.approx(0.40, abs=1e-6)
    assert step_out["q_arm_14"].shape == (14,)
    assert step_out["qd_arm_14"].shape == (14,)
    assert step_out["tau_arm_14"].shape == (14,)
    assert step_out["q_cmd_14"].shape == (14,)
    assert step_out["grip_state_2"].shape == (2,)
    assert step_out["grip_cmd_2"].shape == (2,)
    assert step_out["ft_ext_L_6"].shape == (6,)
    assert step_out["ft_ext_R_6"].shape == (6,)
    assert np.all(np.isfinite(step_out["tau_arm_14"]))

    # Zero gravity sag (< 2 mm)
    p1_L, _ = env.get_site_pose(env.tcp_site_id["L"])
    p1_R, _ = env.get_site_pose(env.tcp_site_id["R"])
    sag_L_mm = float(np.linalg.norm(p1_L - p0_L)) * 1000.0
    sag_R_mm = float(np.linalg.norm(p1_R - p0_R)) * 1000.0
    assert sag_L_mm < 2.0, f"L TCP sag too large: {sag_L_mm:.3f} mm"
    assert sag_R_mm < 2.0, f"R TCP sag too large: {sag_R_mm:.3f} mm"

    # Base did not move on fixed-base station
    assert np.allclose(env.data.qpos[env.task.base_qadr], base_before, atol=1e-3)

    # True non-zero arm torques (NEVER zeros!)
    tau_14 = env.read_arm_torques()
    assert float(np.linalg.norm(tau_14[:7])) > 5.0
    assert float(np.linalg.norm(tau_14[7:])) > 5.0

    # Gripper delay filter: deadtime (~93 ms) followed by smooth ramp to closed
    assert env.read_gripper_open_frac()[1] > 0.90
    env.command_gripper("R", 0.0)
    # After 3 steps (60 ms < 93 ms deadtime), gripper should still be near fully open
    for _ in range(3):
        env.step_control(n_substeps=10, phase=SkillPhase.CLAMP)
    assert env.read_gripper_open_frac()[1] > 0.85
    # After 25 more steps (500 ms total > deadtime + stroke/speed), gripper should be closed
    for _ in range(25):
        env.step_control(n_substeps=10, phase=SkillPhase.CLAMP)
    assert env.read_gripper_open_frac()[1] < 0.15


def test_ft_wrench_free_air_tank_press_and_flex_pull() -> None:
    """Verify gravity-free F/T across: (a) 5 free-air wrist orientations, (b) tank press, (c) flex pull."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.POSITION_FF,
    )
    try:
        spec = _make_spec(StationKind.FRONT_95CM, ControlMode.POSITION_FF)
        env.reset_episode(spec)

        # (a) 5 wildly different wrist orientations in free air -> ||ft_ext[:3]|| < 0.5 N
        wrist_orientations = [
            (0.0, 0.0, 0.0),
            (-0.6, -0.9, 1.1),
            (0.7, 0.7, -1.2),
            (-1.2, -0.4, 1.5),
            (1.1, 0.5, -0.8),
        ]
        # Open-air shoulder/elbow posture clear of table, torso, and PLC cabinet for arbitrary wrist rolls
        q_L_air = np.array([0.65, -1.25, 0.25, -1.05, 0.0, 0.0, 0.0], dtype=np.float64)
        q_R_air = np.array([-0.65, -1.25, -0.25, -1.05, 0.0, 0.0, 0.0], dtype=np.float64)
        for ey_off, wp, wr in wrist_orientations:
            q_L = q_L_air.copy()
            q_R = q_R_air.copy()
            q_L[4] = np.clip(
                q_L[4] + ey_off,
                env.task.arm_limits["L"][0][4] + 0.15,
                env.task.arm_limits["L"][1][4] - 0.15,
            )
            q_R[4] = np.clip(
                q_R[4] - ey_off,
                env.task.arm_limits["R"][0][4] + 0.15,
                env.task.arm_limits["R"][1][4] - 0.15,
            )
            q_L[5] = np.clip(
                wp,
                env.task.arm_limits["L"][0][5] + 0.15,
                env.task.arm_limits["L"][1][5] - 0.15,
            )
            q_L[6] = np.clip(
                wr,
                env.task.arm_limits["L"][0][6] + 0.15,
                env.task.arm_limits["L"][1][6] - 0.15,
            )
            q_R[5] = np.clip(
                -wp,
                env.task.arm_limits["R"][0][5] + 0.15,
                env.task.arm_limits["R"][1][5] - 0.15,
            )
            q_R[6] = np.clip(
                -wr,
                env.task.arm_limits["R"][0][6] + 0.15,
                env.task.arm_limits["R"][1][6] - 0.15,
            )
            env.data.qpos[env.arm_qpos_idx["L"]] = q_L
            env.data.qpos[env.arm_qpos_idx["R"]] = q_R
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            env.command_arm("L", q_L)
            env.command_arm("R", q_R)
            # Refresh static torso gravity FF after teleporting both arms
            g_bias = env._compute_static_gravity_torques()
            for k, aid in enumerate(env.task.lifter_act):
                kp_l = max(float(env.model.actuator_gainprm[aid, 0]), 1.0)
                env._set_position_ctrl(
                    int(aid),
                    float(env.station_spec.torso_work_q[k] + g_bias[env._lifter_dofadr[k]] / kp_l),
                )
            for _ in range(30):
                env.step_control(n_substeps=10, phase=SkillPhase.IDLE)

            for s in ("L", "R"):
                w_can = env.read_canonical_ft_wrench(s)
                w_sens = env.read_sensor_ft_gravity_compensated(s)
                assert float(np.linalg.norm(w_can[:3])) < 0.5, (
                    f"{s} canonical free-air F/T {w_can[:3]} exceeded 0.5 N at ({ey_off}, {wp}, {wr})"
                )
                assert float(np.linalg.norm(w_sens[:3])) < 0.5, (
                    f"{s} sensor-minus-gravity free-air F/T {w_sens[:3]} exceeded 0.5 N at ({ey_off}, {wp}, {wr})"
                )

        # (b) Tank press: descend L silicone pad onto neg_y_front_edge -> reports true ~30-45 N normal force
        env.reset_episode(spec)
        ik_press = GuardedDiffIK(env)
        frenet_l = env.get_crack_tip_frenet("neg_y", from_end="neg_x")
        bt = env.get_brace_target("neg_y", frenet_l["pos_3"])
        assert bt["valid"] is True
        p_press = bt["pos_3"]
        n_press = np.asarray(bt["normal_3"], dtype=np.float64)
        _, u_fwd_p, _, _ = env.get_base_frame()
        R_press = pad_brace_orientation(n_press, "L", robot_fwd=u_fwd_p)
        dz = 0.025
        q_press = ik_press.solve_arm_ik(
            "L",
            p_press + np.array([0.0, 0.0, dz]),
            R_press,
            site_kind="pad",
            q_init=ik_press.ergo_seed["L"],
            max_iters=60,
            check_clearance=False,
            allow_tank_contact=True,
        ).q
        env.data.qpos[env.arm_qpos_idx["L"]] = q_press
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)
        env.command_arm("L", q_press)
        env.command_gripper("L", 0.0)
        env.command_arm("R", env.get_arm_qpos("R"))
        env._reset_peak_trackers()
        for _ in range(60):
            fn = float(np.linalg.norm(env.read_canonical_ft_wrench("L")[:3]))
            if fn < 38.0:
                dz -= 0.0020
            elif fn > 43.0:
                dz += 0.0012
            q_press = ik_press.solve_arm_ik(
                "L",
                p_press + np.array([0.0, 0.0, dz]),
                R_press,
                site_kind="pad",
                q_init=q_press,
                max_iters=24,
                check_clearance=False,
                allow_tank_contact=True,
            ).q
            env.command_arm("L", q_press)
            env.step_control(n_substeps=10, phase=SkillPhase.BRACE_PRESS)

        w_press = env.read_canonical_ft_wrench("L")
        w_press_sens = env.read_sensor_ft_gravity_compensated("L")
        f_press_mag = float(np.linalg.norm(w_press[:3]))
        assert 30.0 <= f_press_mag <= 48.0, f"Unexpected tank press force: {f_press_mag:.2f} N"
        assert float(np.linalg.norm(w_press[:3] - w_press_sens[:3])) < 4.0
        metrics = env.get_safety_metrics()
        assert metrics["peak_brace_force"] >= 25.0
        assert metrics["metal_tank_contacts"] == 0

        # (c) Flash contact/pull: straddle deformable neg_y flex lip and pull -> reports true peel force
        env.reset_episode(spec)
        frenet = env.get_crack_tip_frenet("neg_y", from_end="pos_x", col_offset=-6)
        lip_p = frenet["lip_pos_3"]
        t_in = -frenet["n_out"]
        n_sh = frenet["n_sheet"]
        R_grasp = tool_rot(t_in, n_sh)
        p_grasp = lip_p + 0.015 * t_in
        q_grasp = env.task.ik("R", p_grasp, R_grasp, iters=250, rot_weight=0.5)
        env.data.qpos[env.arm_qpos_idx["R"]] = q_grasp
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)
        env.command_arm("L", env.get_arm_qpos("L"))
        env.command_arm("R", q_grasp)
        env.command_gripper("R", 0.0)
        for _ in range(25):
            env.step_control(n_substeps=10, phase=SkillPhase.CLAMP)

        jaw = env.get_jaw_straddle("R", "neg_y")
        assert jaw["straddled"] is True, f"Expected verified dual-jaw straddle, got {jaw}"
        assert jaw["total_force_n"] > 20.0

        peak_peel_f = 0.0
        for k in range(18):
            p_pull = p_grasp + np.array([0.0, -0.02, 0.14]) * ((k + 1) / 18.0)
            q_pull = env.task.ik("R", p_pull, R_grasp, iters=50, rot_weight=0.4)
            env.command_arm("R", q_pull)
            step_out = env.step_control(n_substeps=10, phase=SkillPhase.SEAM_PEEL)
            peak_peel_f = max(peak_peel_f, float(np.linalg.norm(step_out["ft_ext_R_6"][:3])))
        assert peak_peel_f > 10.0, f"Expected true flex peel force > 10 N, got {peak_peel_f:.3f} N"
    finally:
        env.close()


def test_geometry_queries_and_safety_metrics() -> None:
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.POSITION_FF,
    )
    try:
        # Long flash (neg_y) at yaw=0
        env.reset_episode(_make_spec(StationKind.FRONT_95CM, ControlMode.POSITION_FF, tank_yaw_rad=0.0))
        seam_neg = env.get_seam_state("neg_y")
        assert seam_neg["total"] == 33
        assert seam_neg["broken"] == 0
        assert seam_neg["intact"] == 33
        assert seam_neg["broken_ratio"] == pytest.approx(0.0)
        assert seam_neg["crack_tip_col"] == 24
        assert seam_neg["ear_broken"] == 0
        assert seam_neg["ear_premature_break"] is False
        assert seam_neg["pos_y_sheet_tear"] is False

        fr_neg = env.get_crack_tip_frenet("neg_y", from_end="pos_x")
        for k in ("col", "pos_3", "lip_pos_3", "t_seam", "n_sheet", "n_out", "is_clip", "is_ear", "zone"):
            assert k in fr_neg
        assert float(np.linalg.norm(fr_neg["t_seam"])) == pytest.approx(1.0, abs=1e-6)
        assert float(np.linalg.norm(fr_neg["n_sheet"])) == pytest.approx(1.0, abs=1e-6)
        assert float(np.linalg.norm(fr_neg["n_out"])) == pytest.approx(1.0, abs=1e-6)
        assert fr_neg["n_sheet"][2] >= 0.0
        assert float(np.linalg.norm(fr_neg["lip_pos_3"] - fr_neg["pos_3"])) <= 0.225

        bt_neg = env.get_brace_target("neg_y", fr_neg["pos_3"])
        assert bt_neg["valid"] is True
        assert float(np.linalg.norm(bt_neg["normal_3"])) == pytest.approx(1.0, abs=1e-6)

        jaw = env.get_jaw_straddle("R", "neg_y")
        assert set(jaw.keys()) == {"straddled", "jaw1_contacts", "jaw2_contacts", "total_force_n"}
        assert jaw["straddled"] is False

        # Short flash (pos_y) at yaw=pi (facing fixed-base robot)
        env.reset_episode(
            _make_spec(StationKind.FRONT_95CM, ControlMode.POSITION_FF, tank_yaw_rad=math.pi)
        )
        seam_pos = env.get_seam_state("pos_y")
        assert seam_pos["total"] == 21
        assert seam_pos["intact"] == 21
        fr_pos = env.get_crack_tip_frenet("pos_y", from_end="pos_x")
        assert float(np.linalg.norm(fr_pos["lip_pos_3"] - fr_pos["pos_3"])) <= 0.225
        bt_pos = env.get_brace_target("pos_y", fr_pos["pos_3"])
        assert bt_pos["valid"] is True

        # Safety metrics schema
        sm = env.get_safety_metrics()
        expected_safety_keys = {
            "peak_ext_force_L",
            "peak_ext_force_R",
            "peak_ext_force_max",
            "peak_brace_force",
            "peak_wrist_torque_nm",
            "max_tank_tilt_deg",
            "robot_table_contacts",
            "metal_tank_contacts",
            "non_hand_tank_contacts",
            "clamped_break_ratio",
            "broken_neg_y",
            "total_neg_y",
            "broken_pos_y",
            "total_pos_y",
            "ear_premature_break",
            "pos_y_sheet_tear",
            "camera_flash_peak_n",
            "sim_time_s",
            "safety_envelope_ok",
        }
        assert set(sm.keys()) == expected_safety_keys
        assert sm["safety_envelope_ok"] is True
    finally:
        env.close()


def test_reversible_mode_switch_and_fast_bit_exact_snapshot_restore() -> None:
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_77CM,
        control_mode=ControlMode.MIT_PHASE4,
    )
    try:
        spec = _make_spec(StationKind.FRONT_77CM, ControlMode.MIT_PHASE4)
        env.reset_episode(spec)

        # Reversible MIT_PHASE4 -> POSITION_FF -> MIT_PHASE4
        env.set_control_mode(ControlMode.POSITION_FF)
        assert env.control_mode == ControlMode.POSITION_FF
        assert env.model.actuator_gainprm[env.arm_act_idx["L"][0], 0] == pytest.approx(260.0)
        env.step_control(n_substeps=10, phase=SkillPhase.IDLE)

        env.set_control_mode(ControlMode.MIT_PHASE4)
        assert env.control_mode == ControlMode.MIT_PHASE4
        assert env.model.actuator_gainprm[env.arm_act_idx["L"][0], 0] == pytest.approx(1.0)

        # Drive a motion & gripper transition so queues are populated before snapshot
        q_target_L = env.get_arm_qpos("L") + np.array([0.05, 0.0, 0.0, -0.04, 0.0, 0.03, 0.0])
        env.command_arm("L", q_target_L)
        env.command_gripper("L", 0.2)
        for _ in range(5):
            env.step_control(n_substeps=10, phase=SkillPhase.APPROACH)

        # Benchmark snapshot_state (< 2 ms)
        t0 = time.perf_counter()
        snap = {}
        for _ in range(10):
            snap = env.snapshot_state()
        snap_ms = (time.perf_counter() - t0) * 100.0
        assert snap_ms < 2.0, f"snapshot_state took {snap_ms:.3f} ms (expected < 2 ms)"

        # Run branch A (8 steps)
        q_branch = q_target_L + np.array([0.04, 0.02, 0.0, 0.03, 0.0, -0.02, 0.0])
        env.command_arm("L", q_branch)
        env.command_gripper("L", 0.0)
        traj_A = [env.step_control(n_substeps=10, phase=SkillPhase.SEAM_PEEL) for _ in range(8)]

        # Perturb state heavily (break a seam, move joints) then restore
        env.data.eq_active[env.task.seam_eqs["neg_y"][0]] = 0
        env.command_arm("R", env.get_arm_qpos("R") + 0.15)
        env.step_control(n_substeps=10, phase=SkillPhase.RECOVERY)

        t1 = time.perf_counter()
        env.restore_state(snap)
        restore_ms = (time.perf_counter() - t1) * 1000.0
        assert restore_ms < 5.0, f"restore_state took {restore_ms:.3f} ms"

        # Re-run exact same branch A -> bit-exact match
        env.command_arm("L", q_branch)
        env.command_gripper("L", 0.0)
        traj_B = [env.step_control(n_substeps=10, phase=SkillPhase.SEAM_PEEL) for _ in range(8)]

        for a, b in zip(traj_A, traj_B):
            assert a["sim_time"] == pytest.approx(b["sim_time"], abs=1e-12)
            assert np.allclose(a["qpos"], b["qpos"], atol=1e-10)
            assert np.allclose(a["qvel"], b["qvel"], atol=1e-10)
            assert np.allclose(a["tau_arm_14"], b["tau_arm_14"], atol=1e-10)
            assert np.allclose(a["grip_state_2"], b["grip_state_2"], atol=1e-10)
            assert np.array_equal(a["eq_active"], b["eq_active"])
    finally:
        env.close()
