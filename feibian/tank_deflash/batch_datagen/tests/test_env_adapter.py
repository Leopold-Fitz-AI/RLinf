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
    UPRIGHT_ERGO_SEED,
    GuardedDiffIK,
    clamp_orientation,
    human_forehand_clamp_orientation,
    pad_brace_orientation,
)
from feibian.tank_deflash.batch_datagen.primitives import (
    CoupledImpedanceBrace,
    _untuck_arms_to_ready,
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
        skill=SkillKind.PEEL_LONG_FIXED
        if abs(tank_yaw_rad) < 1.0
        else SkillKind.PEEL_SHORT_FIXED,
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
    palm_gid = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_GEOM, "L_side_palm_pad_col"
    )
    assert env.model.geom_friction[palm_gid, 0] == pytest.approx(0.525, abs=1e-6)
    assert env.model.geom_solref[palm_gid, 0] == pytest.approx(0.022, abs=1e-6)
    assert env.model.geom_solref[palm_gid, 1] == pytest.approx(1.0, abs=1e-6)

    serr_gid = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_GEOM, "L_jaw1_serrated_pad_col"
    )
    assert env.model.geom_friction[serr_gid, 0] >= 1.5

    # Verify station-isolated calibrated camera FOVs (0980 90.06 deg on 95cm, 6214 80.08 deg on 77cm)
    head_cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
    lw_cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "L_wrist_cam")
    if env.station_spec.kind == StationKind.FRONT_95CM:
        assert 89.5 <= float(env.model.cam_fovy[head_cid]) <= 90.6
    else:
        assert 79.5 <= float(env.model.cam_fovy[head_cid]) <= 80.6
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
        sticky_force_scale=0.90,
    )
    env.reset_episode(spec2)
    assert np.allclose(env.model.body_mass, masses_1, rtol=0.0, atol=1e-12)
    assert np.allclose(env.model.body_inertia, inertias_1, rtol=0.0, atol=1e-12)
    assert env.model.geom_friction[table_gid, 0] == pytest.approx(0.1393, abs=1e-6)
    sticky_force_090 = env.task.eq_break_force[sticky_eqs[0]]
    assert (sticky_force_118 / 1.18) == pytest.approx(sticky_force_090 / 0.90, rel=1e-4)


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
        "ft_sensor_L_6",
        "ft_sensor_R_6",
        "eq_active",
        "phase_id",
        "vel_ff_hold_mask",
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
    assert step_out["ft_sensor_L_6"].shape == (6,)
    assert step_out["ft_sensor_R_6"].shape == (6,)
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
        q_R_air = np.array(
            [-0.65, -1.25, -0.25, -1.05, 0.0, 0.0, 0.0], dtype=np.float64
        )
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
                    float(
                        env.station_spec.torso_work_q[k]
                        + g_bias[env._lifter_dofadr[k]] / kp_l
                    ),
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
        assert 30.0 <= f_press_mag <= 48.0, (
            f"Unexpected tank press force: {f_press_mag:.2f} N"
        )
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
        assert jaw["straddled"] is True, (
            f"Expected verified dual-jaw straddle, got {jaw}"
        )
        assert jaw["total_force_n"] > 20.0

        peak_peel_f = 0.0
        for k in range(18):
            p_pull = p_grasp + np.array([0.0, -0.02, 0.14]) * ((k + 1) / 18.0)
            q_pull = env.task.ik("R", p_pull, R_grasp, iters=50, rot_weight=0.4)
            env.command_arm("R", q_pull)
            step_out = env.step_control(n_substeps=10, phase=SkillPhase.SEAM_PEEL)
            peak_peel_f = max(
                peak_peel_f, float(np.linalg.norm(step_out["ft_ext_R_6"][:3]))
            )
        assert peak_peel_f > 10.0, (
            f"Expected true flex peel force > 10 N, got {peak_peel_f:.3f} N"
        )
    finally:
        env.close()


def test_geometry_queries_and_safety_metrics() -> None:
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.POSITION_FF,
    )
    try:
        # Long flash (neg_y) at yaw=0
        env.reset_episode(
            _make_spec(
                StationKind.FRONT_95CM, ControlMode.POSITION_FF, tank_yaw_rad=0.0
            )
        )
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
        for k in (
            "col",
            "pos_3",
            "lip_pos_3",
            "t_seam",
            "n_sheet",
            "n_out",
            "is_clip",
            "is_ear",
            "zone",
        ):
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
        assert set(jaw.keys()) == {
            "straddled",
            "jaw1_contacts",
            "jaw2_contacts",
            "total_force_n",
        }
        assert jaw["straddled"] is False

        # Short flash (pos_y) at yaw=pi (facing fixed-base robot)
        env.reset_episode(
            _make_spec(
                StationKind.FRONT_95CM, ControlMode.POSITION_FF, tank_yaw_rad=math.pi
            )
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
            "peak_wrist_j4_j6_torque_nm",
            "wrist_within_deploy_18nm",
            "max_tank_tilt_deg",
            "robot_table_contacts",
            "robot_conveyor_contacts",
            "robot_plc_contacts",
            "robot_self_contacts",
            "metal_tank_contacts",
            "non_hand_tank_contacts",
            "robot_tank_contacts",
            "align_phase_robot_tank_contacts",
            "robot_tank_peak_n",
            "clamped_break_ratio",
            "neg_y_removed",
            "init_broken_neg_y",
            "broken_neg_y",
            "total_neg_y",
            "broken_pos_y",
            "total_pos_y",
            "max_norm_seam_damage_pos_y",
            "max_norm_seam_damage_neg_y",
            "from_chute",
            "chute_broken_during_slide",
            "chute_arrival_accepted",
            "chute_settled_pose_xy_yaw_deg",
            "chute_slide_duration_s",
            "ear_premature_break",
            "pos_y_sheet_tear",
            "camera_flash_peak_n",
            "camera_all_peak_n",
            "camera_all_peak_max_n",
            "align_phase_camera_all_peak_max_n",
            "min_camera_clearance_mm",
            "min_camera_clearance_pair",
            "min_wrist_camera_clearance_mm",
            "min_wrist_camera_clearance_pair",
            "tank_supported_on_table",
            "tank_unsupported_steps",
            "hard_zone_brace_fn_ratio",
            "hard_zone_brace_total_fn_n",
            "soft_zone_brace_peak_fn_n",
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
        assert env.model.actuator_gainprm[env.arm_act_idx["L"][0], 0] == pytest.approx(
            260.0
        )
        env.step_control(n_substeps=10, phase=SkillPhase.IDLE)

        env.set_control_mode(ControlMode.MIT_PHASE4)
        assert env.control_mode == ControlMode.MIT_PHASE4
        assert env.model.actuator_gainprm[env.arm_act_idx["L"][0], 0] == pytest.approx(
            1.0
        )

        # Drive a motion & gripper transition so queues are populated before snapshot
        q_target_L = env.get_arm_qpos("L") + np.array(
            [0.05, 0.0, 0.0, -0.04, 0.0, 0.03, 0.0]
        )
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
        traj_A = [
            env.step_control(n_substeps=10, phase=SkillPhase.SEAM_PEEL)
            for _ in range(8)
        ]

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
        traj_B = [
            env.step_control(n_substeps=10, phase=SkillPhase.SEAM_PEEL)
            for _ in range(8)
        ]

        for a, b in zip(traj_A, traj_B):
            assert a["sim_time"] == pytest.approx(b["sim_time"], abs=1e-12)
            assert np.allclose(a["qpos"], b["qpos"], atol=1e-10)
            assert np.allclose(a["qvel"], b["qvel"], atol=1e-10)
            assert np.allclose(a["tau_arm_14"], b["tau_arm_14"], atol=1e-10)
            assert np.allclose(a["grip_state_2"], b["grip_state_2"], atol=1e-10)
            assert np.array_equal(a["eq_active"], b["eq_active"])
    finally:
        env.close()


def test_mit_vel_ff_tracking_and_continuous_lifter_gravity_ff() -> None:
    """Verify automatic ``qd_des`` FF cuts MIT_PHASE4 lag (<8 mm) & continuous lifter FF (<0.15 deg)."""
    env = CalibratedDeflashEnv(
        station=StationKind.LATEST_MOBILE,
        control_mode=ControlMode.MIT_PHASE4,
    )
    try:
        spec = _make_spec(
            StationKind.LATEST_MOBILE,
            ControlMode.MIT_PHASE4,
            tank_x=0.90,
            tank_y=-0.44,
            tank_yaw_rad=0.0,
        )
        ik = GuardedDiffIK(env)

        def _run_arc(use_vel_ff: bool) -> float:
            env.use_vel_ff = use_vel_ff
            env.reset_episode(spec)
            q0_l = UPRIGHT_ERGO_SEED["L"].copy()
            q0_r = UPRIGHT_ERGO_SEED["R"].copy()
            env.data.qpos[env.arm_qpos_idx["L"]] = q0_l
            env.data.qpos[env.arm_qpos_idx["R"]] = q0_r
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            env.command_arm("L", q0_l)
            env.command_arm("R", q0_r)
            for _ in range(15):
                env.step_control(phase=SkillPhase.APPROACH)

            p_start, r_start = env.get_site_pose(env.tcp_site_id["L"])
            q_prev = env.get_arm_qpos("L").copy()
            errs_mm: list[float] = []
            z_cur = 0.0
            # 0.25 m/s linear open-air upward sweep with 6-tick smooth ramp-in
            for k in range(1, 37):
                v_z = 0.25 * min(1.0, float(k) / 6.0)
                z_cur += v_z * 0.02
                p_tgt = p_start + np.array([0.0, 0.0, z_cur], dtype=np.float64)
                res = ik.solve_arm_ik(
                    "L",
                    p_tgt,
                    r_start,
                    site_kind="tcp",
                    q_init=q_prev,
                    max_iters=24,
                    check_clearance=False,
                )
                q_prev = res.q.copy()
                env.step_arm_targets(
                    q_L=q_prev,
                    q_R=q0_r,
                    use_vel_ff=use_vel_ff,
                    hold_arms=("R",),
                    phase=SkillPhase.APPROACH,
                )
                if use_vel_ff:
                    assert float(np.max(np.abs(env._qd_cmd["R"]))) == pytest.approx(
                        0.0, abs=1e-12
                    )
                p_live, _ = env.get_site_pose(env.tcp_site_id["L"])
                if k >= 8:
                    errs_mm.append(float(np.linalg.norm(p_live - p_tgt)) * 1000.0)
            return float(np.mean(errs_mm))

        lag_off_mm = _run_arc(use_vel_ff=False)
        lag_on_mm = _run_arc(use_vel_ff=True)
        assert lag_off_mm > 25.0, (
            f"Expected baseline MIT lag > 25 mm without qd_des FF, got {lag_off_mm:.2f} mm"
        )
        assert lag_on_mm < 8.0, (
            f"Expected MIT lag < 8.0 mm with qd_des FF, got {lag_on_mm:.2f} mm"
        )

        # Continuous lifter static gravity FF holds fixed upright torso < 0.15 deg under
        # full forward arm extension + simultaneous bimanual brace/peel load (was ~1.04 deg sag).
        env_up = CalibratedDeflashEnv(
            station=StationKind.FRONT_95CM,
            control_mode=ControlMode.MIT_PHASE4,
        )
        try:
            spec_up = _make_spec(
                StationKind.FRONT_95CM,
                ControlMode.MIT_PHASE4,
                tank_x=0.90,
                tank_y=-0.24,
                tank_yaw_rad=0.0,
            )
            env_up.reset_episode(spec_up)
            torso_q0 = env_up.data.qpos[env_up.task.lifter_qadr].copy()
            q_ext_l = np.array(
                [0.85, -1.25, 0.25, -0.55, -2.58, -0.45, -0.88], dtype=np.float64
            )
            q_ext_r = np.array(
                [-0.85, -1.25, -0.25, -0.55, 2.58, 0.45, -0.88], dtype=np.float64
            )
            env_up.data.qpos[env_up.arm_qpos_idx["L"]] = q_ext_l
            env_up.data.qpos[env_up.arm_qpos_idx["R"]] = q_ext_r
            env_up.data.qvel[:] = 0.0
            mujoco.mj_forward(env_up.model, env_up.data)
            l_body = int(env_up.model.site_bodyid[env_up.tcp_site_id["L"]])
            r_body = int(env_up.model.site_bodyid[env_up.tcp_site_id["R"]])
            env_up.data.xfrc_applied[l_body, :3] = np.array([0.0, 0.0, 32.0])
            env_up.data.xfrc_applied[r_body, :3] = np.array([0.0, 10.0, -32.0])
            max_torso_deg = 0.0
            for _ in range(30):
                env_up.step_arm_targets(
                    q_L=q_ext_l, q_R=q_ext_r, phase=SkillPhase.SEAM_PEEL
                )
                dq_deg = float(
                    np.max(
                        np.abs(
                            np.rad2deg(
                                env_up.data.qpos[env_up.task.lifter_qadr] - torso_q0
                            )
                        )
                    )
                )
                max_torso_deg = max(max_torso_deg, dq_deg)
            env_up.data.xfrc_applied[l_body, :] = 0.0
            env_up.data.xfrc_applied[r_body, :] = 0.0
            assert max_torso_deg < 0.15, (
                f"Expected upright torso drift < 0.15 deg, got {max_torso_deg:.4f} deg"
            )
        finally:
            env_up.close()
    finally:
        env.close()


def test_upright_ergo_seed_clearance_branch_and_untuck() -> None:
    """Verify ``UPRIGHT_ERGO_SEED`` clears table/tank by >40 mm with no 177 deg R j4 flip & clean untuck."""
    env = CalibratedDeflashEnv(
        station=StationKind.LATEST_MOBILE,
        control_mode=ControlMode.MIT_PHASE4,
    )
    try:
        spec = _make_spec(
            StationKind.LATEST_MOBILE,
            ControlMode.MIT_PHASE4,
            tank_x=0.90,
            tank_y=-0.44,
            tank_yaw_rad=0.0,
        )
        env.reset_episode(spec)
        ik = GuardedDiffIK(env)

        q_dc = {s: env.get_arm_qpos(s).copy() for s in ("L", "R")}
        for s in ("L", "R"):
            q_seed = UPRIGHT_ERGO_SEED[s]
            j4_diff_deg = abs(math.degrees(float(q_seed[4] - q_dc[s][4])))
            assert j4_diff_deg < 15.0, (
                f"{s} UPRIGHT_ERGO_SEED j4 flipped by {j4_diff_deg:.1f} deg from DATA_COLLECT_POSE_LEFT"
            )
            dmin, det, *_ = ik.clearance_breakdown(
                q_seed,
                s,
                allow_tank_contact=False,
                avoid_flex_sides=("neg_y", "pos_y"),
            )
            assert dmin > 0.040, (
                f"{s} UPRIGHT_ERGO_SEED min clearance {dmin * 1000:.1f} mm <= 40 mm ({det})"
            )
            assert det["d_table"] > 0.040
            assert det["d_tank_hand"] > 0.040
            assert det["d_tank_non_hand"] > 0.040
            assert det["d_flex"] > 0.040

        # Untuck from DATA_COLLECT_POSE_LEFT to ready pose: zero contacts, <2 mm error, zero branch jump
        _untuck_arms_to_ready(env, ik, lambda ph: env.step_control(phase=ph))
        sm = env.get_safety_metrics()
        assert sm["robot_table_contacts"] == 0
        assert sm["robot_conveyor_contacts"] == 0
        assert sm["robot_plc_contacts"] == 0
        assert sm["robot_self_contacts"] == 0
        assert sm["metal_tank_contacts"] == 0
        for s in ("L", "R"):
            q_end = env.get_arm_qpos(s)
            assert abs(float(q_end[4] - q_dc[s][4])) < 0.25, (
                f"{s} untuck had j4 branch jump"
            )
            ik._scratch.qpos[:] = env.data.qpos
            ik._scratch.qpos[ik.arm_qpos_idx[s]] = UPRIGHT_ERGO_SEED[s]
            mujoco.mj_kinematics(env.model, ik._scratch)
            p_tgt = ik._scratch.site_xpos[env.tcp_site_id[s]].copy()
            p_live, _ = env.get_site_pose(env.tcp_site_id[s])
            err_mm = float(np.linalg.norm(p_live - p_tgt)) * 1000.0
            assert err_mm < 2.0, f"{s} untuck final error {err_mm:.2f} mm >= 2.0 mm"
    finally:
        env.close()


def test_mirror_symmetric_human_forehand_outward_c2b_orientation() -> None:
    """Verify C2b ``+X_pgc`` points outward-forward into open air on BOTH L and R arms on FRONT_95CM."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.MIT_PHASE4,
    )
    try:
        spec = _make_spec(
            StationKind.FRONT_95CM,
            ControlMode.MIT_PHASE4,
            tank_x=0.90,
            tank_y=-0.24,
            tank_yaw_rad=0.0,
        )
        env.reset_episode(spec)
        # Verify FRONT_95CM actually contains the C2b wrist camera bracket collision geoms
        for cname in ("L_base_cam_bracket_col", "R_base_cam_bracket_col"):
            assert mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, cname) >= 0
        ik = GuardedDiffIK(env)
        base_pos, u_fwd, u_left, u_up = env.get_base_frame()
        th = float(env.station_spec.table_height_m)

        for arm, expected_outward, expected_y_sign in (
            ("L", u_left, +1.0),
            ("R", -u_left, -1.0),
        ):
            r_forehand = human_forehand_clamp_orientation(
                arm,
                u_fwd,
                u_up,
                pitch_into_sheet_rad=0.04,
                robot_fwd=u_fwd,
                robot_left=u_left,
            )
            r_clamp_out = clamp_orientation(
                -u_fwd,
                u_up,
                arm,
                pitch_into_sheet_rad=0.04,
                robot_fwd=u_fwd,
                outward_c2b=True,
            )
            r_clamp_legacy = clamp_orientation(
                -u_fwd,
                u_up,
                arm,
                pitch_into_sheet_rad=0.04,
                robot_fwd=u_fwd,
                outward_c2b=False,
            )
            assert np.allclose(r_forehand, r_clamp_out, atol=1e-6)
            # Legacy clamp_orientation keeps Y_tcp = +n_sheet on both arms for backward compatibility
            assert float(np.dot(r_clamp_legacy[:, 1], u_up)) > 0.9

            # Verify actual MuJoCo L_pgc_base_link / R_pgc_base_link +X_pgc camera axis after IK
            p_tgt = base_pos + 0.56 * u_fwd + (0.26 if arm == "L" else -0.26) * u_left
            p_tgt[2] = th + 0.40
            res = ik.solve_arm_ik(
                arm,
                p_tgt,
                r_forehand,
                site_kind="tcp",
                q_init=UPRIGHT_ERGO_SEED[arm],
                max_iters=40,
                check_clearance=True,
                allow_reseed=True,
            )
            assert res.success, f"{arm} forehand clamp IK failed: {res}"
            d_sc = ik._scratch
            d_sc.qpos[:] = env.data.qpos
            d_sc.qpos[ik.arm_qpos_idx[arm]] = res.q
            mujoco.mj_kinematics(env.model, d_sc)
            pgc_bid = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_BODY, f"{arm}_pgc_base_link"
            )
            assert pgc_bid >= 0
            r_pgc = d_sc.xmat[pgc_bid].reshape(3, 3)
            x_pgc = r_pgc[:, 0]
            y_pgc = r_pgc[:, 1]
            assert float(np.dot(x_pgc, expected_outward)) > 0.85, (
                f"{arm} C2b +X_pgc={x_pgc} did not point outward along {expected_outward}"
            )
            assert float(np.dot(y_pgc, u_up)) * expected_y_sign > 0.85, (
                f"{arm} +Y_pgc={y_pgc} did not match expected sign {expected_y_sign}"
            )
    finally:
        env.close()


def test_coupled_impedance_brace_snap_unload_both_arms() -> None:
    """Verify ``CoupledImpedanceBrace`` holds peak <=45 N & tilt <=2.0 deg on 45 N snap-unload (L & R)."""
    env = CalibratedDeflashEnv(
        station=StationKind.LATEST_MOBILE,
        control_mode=ControlMode.MIT_PHASE4,
    )
    try:
        ik = GuardedDiffIK(env)
        spec = _make_spec(
            StationKind.LATEST_MOBILE,
            ControlMode.MIT_PHASE4,
            tank_x=0.90,
            tank_y=-0.44,
            tank_yaw_rad=0.0,
        )
        for arm, loc_xy, peel_loc, u_dir_raw in (
            (
                "L",
                (-0.02, -0.22),
                np.array([0.14, -0.26, 0.14]),
                np.array([0.22, -0.46, 0.86]),
            ),
            (
                "R",
                (0.04, -0.22),
                np.array([-0.14, -0.26, 0.14]),
                np.array([-0.22, -0.46, 0.86]),
            ),
        ):
            env.reset_episode(spec)
            _untuck_arms_to_ready(env, ik, lambda ph: env.step_control(phase=ph))
            other = "R" if arm == "L" else "L"
            q_other = env.get_arm_qpos(other).copy()
            br = CoupledImpedanceBrace(env, ik)
            crack_pos = env.get_crack_tip_frenet("neg_y")["pos_3"]
            engaged = br.engage(
                arm,
                "neg_y",
                crack_pos,
                34.0,
                lambda ph: env.step_control(phase=ph),
                hold_other_arm_q=q_other,
                target_local_xy=loc_xy,
                press_mode="flat_pad",
                jaw_lift_rad=0.02,
            )
            assert engaged is True, f"{arm} CoupledImpedanceBrace failed to engage"

            env._reset_peak_trackers()
            tk_b = env.task.tank_body
            u_dir = u_dir_raw / float(np.linalg.norm(u_dir_raw))
            welds = 33
            for k in range(55):
                if k < 10:
                    pf = 45.0 * (k + 1) / 10.0
                elif k < 25:
                    pf = 45.0
                else:
                    pf = 0.0
                    welds = 32
                r_tk = env.task.tank_rotmat()
                p_tk = env.data.xpos[tk_b]
                p_app = p_tk + r_tk @ peel_loc
                f_app = pf * u_dir
                env.data.xfrc_applied[tk_b, :3] = f_app
                env.data.xfrc_applied[tk_b, 3:] = np.cross(
                    p_app - env.data.xipos[tk_b], f_app
                )
                br.hold_step(
                    active_welds=welds, peel_force_n=pf, peel_force_vec_world=f_app
                )
                env.command_arm(other, q_other)
                env.step_control(phase=SkillPhase.SEAM_PEEL)
            env.data.xfrc_applied[tk_b, :] = 0.0

            sm = env.get_safety_metrics()
            assert sm["peak_brace_force"] <= 45.0, (
                f"{arm} snap-unload peak_brace_force={sm['peak_brace_force']:.1f} N > 45.0 N"
            )
            assert sm["max_tank_tilt_deg"] <= 2.0, (
                f"{arm} snap-unload tilt={sm['max_tank_tilt_deg']:.2f} deg > 2.0 deg"
            )
            assert sm["peak_wrist_j4_j6_torque_nm"] <= 16.0
            assert sm["metal_tank_contacts"] == 0
            assert sm["non_hand_tank_contacts"] == 0
            assert int(env.task.metrics.soft_top_hits) == 0
    finally:
        env.close()


def test_raycast_tank_collision_hull_and_two_stage_feasibility() -> None:
    """Verify ``raycast_tank_surface`` hits true collision hulls (~0.238 m, not 0.2157 m visual) & 2-stage check."""
    env = CalibratedDeflashEnv(
        station=StationKind.LATEST_MOBILE,
        control_mode=ControlMode.MIT_PHASE4,
    )
    try:
        spec = _make_spec(
            StationKind.LATEST_MOBILE,
            ControlMode.MIT_PHASE4,
            tank_x=0.90,
            tank_y=-0.44,
            tank_yaw_rad=0.0,
        )
        env.reset_episode(spec)
        ik = GuardedDiffIK(env)

        hit = env.raycast_tank_surface_local(0.06, 0.12, normal_out=True)
        assert hit is not None
        p_w, n_w = hit
        p_loc = env.task.tank_rotmat().T @ (p_w - env.data.xpos[env.task.tank_body])
        # True collision hull Z at (+0.06, +0.12) is ~0.2377 m (visual mesh is 0.2157 m, -22 mm error!)
        assert 0.232 <= float(p_loc[2]) <= 0.244, (
            f"Expected collision hull z_loc ~0.238 m at (+0.06, +0.12), got {p_loc[2]:.4f} m"
        )
        assert float(np.linalg.norm(n_w)) == pytest.approx(1.0, abs=1e-6)
        assert float(n_w[2]) > 0.85

        # Direct world-frame raycast matches local-frame raycast identically
        hit_w = env.raycast_tank_surface(
            (float(p_w[0]), float(p_w[1])), normal_out=True
        )
        assert hit_w is not None
        assert np.allclose(hit_w[0], p_w, atol=1e-6)
        assert np.allclose(hit_w[1], n_w, atol=1e-6)

        # Full two-stage feasibility certifies nominal South long & West short poses and rejects OOB
        ok_long, info_long = ik.check_full_two_stage_feasibility(
            0.90, -0.44, 0.0, SkillKind.PEEL_LONG_FIXED
        )
        assert ok_long is True, (
            f"Nominal PEEL_LONG_FIXED should be feasible: {info_long}"
        )
        assert info_long["min_sigma"] >= 0.02

        ok_west, info_west = ik.check_full_two_stage_feasibility(
            0.96, 0.0, math.pi / 2.0, SkillKind.PEEL_SHORT_WEST
        )
        assert ok_west is True, (
            f"Nominal PEEL_SHORT_WEST should be feasible: {info_west}"
        )
        assert info_west["min_sigma"] >= 0.02

        ok_oob, _ = ik.check_full_two_stage_feasibility(
            1.65, -0.44, 0.0, SkillKind.PEEL_LONG_FIXED
        )
        assert ok_oob is False
    finally:
        env.close()


def test_real_sensor_ft_sign_rotation_and_tape_recording() -> None:
    """Verify ``read_real_sensor_ft_wrench`` applies ``-R_sensor_from_mjsite`` & matches real 6214 / wrist_sensors."""
    from feibian.tank_deflash.batch_datagen.tape import build_tape_from_rollout

    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.POSITION_FF,
    )
    try:
        spec = _make_spec(StationKind.FRONT_95CM, ControlMode.POSITION_FF)
        env.reset_episode(spec)
        q_l = env.get_arm_qpos("L")
        q_r = env.get_arm_qpos("R")
        env.command_arm("L", q_l)
        env.command_arm("R", q_r)

        f_up_world = np.array([0.0, 0.0, 10.0], dtype=np.float64)
        for s in ("L", "R"):
            ft_sid = env.ft_site_id[s]
            ee_body = int(env.model.site_bodyid[ft_sid])
            r_s_from_mj = env._ft_R_sensor_from_mjsite[s]
            # Apply +10 N upward world force at gripper CoM (also generates non-zero torque about ft_site)
            env.data.xfrc_applied[ee_body, :3] = f_up_world
            env.data.xfrc_applied[ee_body, 3:6] = np.array(
                [0.4, -0.3, 0.2], dtype=np.float64
            )
            mujoco.mj_forward(env.model, env.data)

            w_can = env.read_canonical_ft_wrench(s)
            w_real = env.read_real_sensor_ft_wrench(s)
            expected = np.concatenate(
                [-(r_s_from_mj @ w_can[:3]), -(r_s_from_mj @ w_can[3:6])]
            )
            np.testing.assert_allclose(w_real, expected, atol=1e-10)

            # Verify exact sign & frame parity with real 6214 / wrist_sensors(): +10 N along sensor up-axis
            r_ft = env.data.site_xmat[ft_sid].reshape(3, 3)
            u_up_sensor = r_s_from_mj @ (
                r_ft.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            assert float(np.dot(w_real[:3], u_up_sensor)) == pytest.approx(
                10.0, abs=1e-3
            )

            # Cross-check against MuJoCo <force> sensor convention used by wrist_sensors() after static settle
            for _ in range(45):
                env.data.xfrc_applied[ee_body, :3] = f_up_world
                env.data.xfrc_applied[ee_body, 3:6] = np.array(
                    [0.4, -0.3, 0.2], dtype=np.float64
                )
                env.step_control(n_substeps=10, phase=SkillPhase.IDLE)
            mujoco.mj_forward(env.model, env.data)
            fa = env.task.ft_force_adr[s]
            r_ft_now = env.data.site_xmat[ft_sid].reshape(3, 3)
            support = -env.ee_mass[s] * env.model.opt.gravity
            f_wrist_sensors_equiv = r_s_from_mj @ (
                r_ft_now.T @ support - env.data.sensordata[fa : fa + 3]
            )
            w_real_after = env.read_real_sensor_ft_wrench(s)
            np.testing.assert_allclose(
                w_real_after[:3], f_wrist_sensors_equiv, atol=0.25
            )

            env.data.xfrc_applied[ee_body, :] = 0.0

        # Verify step_control emits BOTH untouched ft_ext_* (canonical) and ft_sensor_* (real sensor),
        # and build_tape_from_rollout records ft_sensor_* into tape.ft_ext_L / tape.ft_ext_R.
        ee_l = int(env.model.site_bodyid[env.ft_site_id["L"]])
        ee_r = int(env.model.site_bodyid[env.ft_site_id["R"]])
        env.data.xfrc_applied[ee_l, :3] = f_up_world
        env.data.xfrc_applied[ee_r, :3] = f_up_world
        steps = [
            env.step_control(n_substeps=10, phase=SkillPhase.IDLE) for _ in range(3)
        ]
        env.data.xfrc_applied[ee_l, :] = 0.0
        env.data.xfrc_applied[ee_r, :] = 0.0

        for st in steps:
            np.testing.assert_allclose(
                st["ft_sensor_L_6"],
                env.canonical_to_real_sensor_ft("L", st["ft_ext_L_6"]),
                atol=1e-10,
            )
            np.testing.assert_allclose(
                st["ft_sensor_R_6"],
                env.canonical_to_real_sensor_ft("R", st["ft_ext_R_6"]),
                atol=1e-10,
            )
        tape = build_tape_from_rollout({"spec": spec, "steps": steps}, env)
        np.testing.assert_allclose(
            tape.ft_ext_L[0], steps[0]["ft_sensor_L_6"], atol=1e-5
        )
        np.testing.assert_allclose(
            tape.ft_ext_R[0], steps[0]["ft_sensor_R_6"], atol=1e-5
        )
        assert tape.metrics.get("ft_tape_frame") == "real_sensor_env_on_tool"
    finally:
        env.close()


def test_station_isolated_calibration_packs_and_head_cam_fov() -> None:
    """Verify FRONT_77CM/LATEST_MOBILE keep 6214 ~80.08 deg FOV while FRONT_95CM keeps 0980 ~90.06 deg."""
    from feibian.tank_deflash.batch_datagen.config import (
        load_calibration_bundle,
        load_vla_contract_config,
    )

    b_77 = load_calibration_bundle(station=StationKind.FRONT_77CM)
    b_95 = load_calibration_bundle(station=StationKind.FRONT_95CM)
    assert b_77["calib_pack"] == "6214_77cm"
    assert b_95["calib_pack"] == "0980_95cm_c2b"
    assert b_77["ft_gravity"]["source_mcap"] == "probe1_ft_static.mcap"
    assert b_95["ft_gravity"]["station"] == "0980_95cm_c2b"
    vla_95 = load_vla_contract_config(station=StationKind.FRONT_95CM)
    assert vla_95.camera_latency_ms["head_cam"] == pytest.approx(90.53, abs=0.5)
    assert "stereo_params_6214" not in b_77
    assert "stereo_params_6214" not in b_95
    assert b_77["real2sim"]["head_cam_opt"]["fovy"] == pytest.approx(80.08, abs=0.05)
    assert b_95["real2sim"]["head_cam_opt"]["fovy"] == pytest.approx(90.06, abs=0.05)

    for station, expected_head_fovy in (
        (StationKind.FRONT_77CM, 80.08),
        (StationKind.LATEST_MOBILE, 80.08),
        (StationKind.FRONT_95CM, 90.06),
    ):
        env = CalibratedDeflashEnv(station=station, control_mode=ControlMode.MIT_PHASE4)
        try:
            head_cid = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam"
            )
            lw_cid = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_CAMERA, "L_wrist_cam"
            )
            rw_cid = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_CAMERA, "R_wrist_cam"
            )
            assert float(env.model.cam_fovy[head_cid]) == pytest.approx(
                expected_head_fovy, abs=0.2
            )
            assert float(env.model.cam_fovy[lw_cid]) == pytest.approx(62.82, abs=0.2)
            assert float(env.model.cam_fovy[rw_cid]) == pytest.approx(62.82, abs=0.2)
        finally:
            env.close()


def test_reset_episode_station_mode_guard_sticky_seams_and_controller_sync() -> None:
    """Verify station mismatch raises ValueError, mode updates cleanly, sticky seams seed by spec.seed."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.MIT_PHASE4,
    )
    try:
        # Station mismatch must raise ValueError instead of silently ignoring
        bad_spec = _make_spec(StationKind.FRONT_77CM, ControlMode.MIT_PHASE4)
        with pytest.raises(ValueError, match="station"):
            env.reset_episode(bad_spec)

        # Control mode change inside reset_episode must update env.control_mode & reconfigure actuators
        pos_spec = _make_spec(StationKind.FRONT_95CM, ControlMode.POSITION_FF, seed=101)
        info_pos = env.reset_episode(pos_spec)
        assert env.control_mode == ControlMode.POSITION_FF
        assert info_pos["control_mode"] == ControlMode.POSITION_FF.value
        assert env.model.actuator_gainprm[env.arm_act_idx["L"][0], 0] == pytest.approx(
            260.0
        )

        mit_spec = _make_spec(StationKind.FRONT_95CM, ControlMode.MIT_PHASE4, seed=101)
        info_mit = env.reset_episode(mit_spec)
        assert env.control_mode == ControlMode.MIT_PHASE4
        assert info_mit["control_mode"] == ControlMode.MIT_PHASE4.value
        assert env.model.actuator_gainprm[env.arm_act_idx["L"][0], 0] == pytest.approx(
            1.0
        )

        # Deterministic seeded sticky seams when DR active (sticky_force_scale != 1.0):
        # same seed repeats identically, distinct seeds diversify; nominal scale == 1.0 stays nominal.
        sticky_by_seed: dict[int, frozenset[int]] = {}
        for sd in (101, 202, 303, 404):
            env.reset_episode(
                _make_spec(
                    StationKind.FRONT_95CM,
                    ControlMode.MIT_PHASE4,
                    seed=sd,
                    sticky_force_scale=1.08,
                )
            )
            sticky_by_seed[sd] = frozenset(env.task._sticky_seam_eqs)
            assert len(sticky_by_seed[sd]) >= 2
        assert len(set(sticky_by_seed.values())) >= 2, (
            f"Expected seeded sticky seams to vary across seeds, got {sticky_by_seed}"
        )
        env.reset_episode(
            _make_spec(
                StationKind.FRONT_95CM,
                ControlMode.MIT_PHASE4,
                seed=101,
                sticky_force_scale=1.08,
            )
        )
        assert frozenset(env.task._sticky_seam_eqs) == sticky_by_seed[101]

        # Nominal sticky_force_scale == 1.0 preserves representative nominal sticky spots
        env.reset_episode(
            _make_spec(
                StationKind.FRONT_95CM,
                ControlMode.MIT_PHASE4,
                seed=101,
                sticky_force_scale=1.0,
            )
        )
        nominal_101 = frozenset(env.task._sticky_seam_eqs)
        env.reset_episode(
            _make_spec(
                StationKind.FRONT_95CM,
                ControlMode.MIT_PHASE4,
                seed=202,
                sticky_force_scale=1.0,
            )
        )
        assert frozenset(env.task._sticky_seam_eqs) == nominal_101

        # sync_controllers_to_current_state resyncs queues, prev cmd, and gripper filters to live qpos
        q_perturbed = env.get_arm_qpos("L") + np.array(
            [0.08, -0.05, 0.0, 0.04, 0.0, 0.0, 0.0]
        )
        env.command_arm("L", q_perturbed)
        env.command_gripper("L", 0.0)
        env.step_control(n_substeps=10, phase=SkillPhase.APPROACH)
        env.data.qpos[env.arm_qpos_idx["L"]] = env.home_q["L"]
        env.data.qpos[env.task.finger_qadr["L"]] = env.task.finger_open
        mujoco.mj_forward(env.model, env.data)
        env.sync_controllers_to_current_state()
        np.testing.assert_allclose(env._q_cmd["L"], env.home_q["L"], atol=1e-10)
        np.testing.assert_allclose(
            env._q_cmd_prev_step["L"], env.home_q["L"], atol=1e-10
        )
        assert env._mit_buf_ptr["L"] == 0
        if env._mit_delay_steps > 0:
            np.testing.assert_allclose(
                env._mit_q_buf["L"][0], env.home_q["L"], atol=1e-10
            )
        assert env._grip_filters["L"]._pos_m == pytest.approx(
            env.mit_params.gripper_stroke_m, abs=1e-4
        )
    finally:
        env.close()


def test_snapshot_restore_task_metrics_and_live_soft_top_front_edge() -> None:
    """Verify snapshot/restore isolates ALL task.metrics fields and live front-edge/soft_top checks work."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.POSITION_FF,
    )
    try:
        spec = _make_spec(StationKind.FRONT_95CM, ControlMode.POSITION_FF)
        env.reset_episode(spec)

        # (1) Snapshot/restore must isolate ALL task.metrics fields
        snap = env.snapshot_state()
        assert env.task.metrics.safety_stop is False
        assert env.task.metrics.soft_top_hits == 0
        assert env.task.metrics.front_edge_pressed_neg_y is False

        env.task.metrics.safety_stop = True
        env.task.metrics.soft_top_hits = 11
        env.task.metrics.front_edge_pressed_neg_y = True
        env.task._front_edge_pressed["neg_y"] = True
        env.task.metrics.first_failures_s["tilt"] = 1.23
        env.task.metrics.camera_flash_peak_n["L_base_cam_bracket_col"] = 14.5

        env.restore_state(snap)
        assert env.task.metrics.safety_stop is False
        assert env.task.metrics.soft_top_hits == 0
        assert env.task.metrics.front_edge_pressed_neg_y is False
        assert env.task._front_edge_pressed["neg_y"] is False
        assert env.task.metrics.first_failures_s == {}
        assert env.task.metrics.camera_flash_peak_n == {}

        # (2) Live front-edge press check: legitimate press <= 50 N sets front_edge_pressed with 0 soft_top_hits;
        #     excessive press > 50 N or unbraced top press fires soft_top_hits > 0.
        ik = GuardedDiffIK(env)
        frenet_l = env.get_crack_tip_frenet("neg_y", from_end="neg_x")
        bt = env.get_brace_target("neg_y", frenet_l["pos_3"])
        p_press = bt["pos_3"]
        n_press = np.asarray(bt["normal_3"], dtype=np.float64)
        _, u_fwd, _, _ = env.get_base_frame()
        r_press = pad_brace_orientation(n_press, "L", robot_fwd=u_fwd)
        dz = 0.025
        q_press = ik.solve_arm_ik(
            "L",
            p_press + np.array([0.0, 0.0, dz]),
            r_press,
            site_kind="pad",
            q_init=ik.ergo_seed["L"],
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
        env.set_active_front_press("L", "neg_y")
        for _ in range(45):
            fn = float(np.linalg.norm(env.read_canonical_ft_wrench("L")[:3]))
            if fn < 30.0:
                dz -= 0.0018
            elif fn > 36.0:
                dz += 0.0012
            q_press = ik.solve_arm_ik(
                "L",
                p_press + np.array([0.0, 0.0, dz]),
                r_press,
                site_kind="pad",
                q_init=q_press,
                max_iters=20,
                check_clearance=False,
                allow_tank_contact=True,
            ).q
            env.command_arm("L", q_press)
            env.step_control(n_substeps=10, phase=SkillPhase.BRACE_PRESS)

        assert env.task.metrics.front_edge_pressed_neg_y is True
        assert env.task.metrics.soft_top_hits == 0

        # Push down excessively (> 50 N) while active_front_press is set -> soft_top_hits must fire!
        for _ in range(25):
            dz -= 0.0025
            q_press = ik.solve_arm_ik(
                "L",
                p_press + np.array([0.0, 0.0, dz]),
                r_press,
                site_kind="pad",
                q_init=q_press,
                max_iters=20,
                check_clearance=False,
                allow_tank_contact=True,
            ).q
            env.command_arm("L", q_press)
            env.step_control(n_substeps=10, phase=SkillPhase.BRACE_PRESS)
        assert env.task.metrics.soft_top_hits > 0
    finally:
        env.close()


def test_derive_policy_steps_causality_and_binary_gripper() -> None:
    """Verify zero 20 ms backward causal leak and crisp binary gripper commands in derive_policy_steps."""
    import json

    from feibian.tank_deflash.batch_datagen.tape import (
        CompactPhysicsTape,
        derive_policy_steps,
    )

    spec = _make_spec(StationKind.FRONT_95CM, ControlMode.MIT_PHASE4)
    n = 8
    dt = 0.02
    init_q = np.full(14, 0.10, dtype=np.float64)
    init_qd = np.zeros(14, dtype=np.float64)
    q_cmd = np.stack(
        [np.full(14, 0.20 + 0.10 * i, dtype=np.float32) for i in range(n)], axis=0
    )
    # Post-step state at step i reflects command q_cmd[i] having just executed (t_i -> t_{i+1})
    q_arm = q_cmd.copy()
    # Odd-tick binary gripper switch at i=3 (1.0 -> 0.0)
    grip_cmd = np.array(
        [
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.float32,
    )
    tape = CompactPhysicsTape(
        sim_time=np.arange(1, n + 1, dtype=np.float64) * dt,
        qpos=q_arm.copy(),
        qvel=np.zeros((n, 14), dtype=np.float32),
        q_arm=q_arm,
        qd_arm=np.zeros((n, 14), dtype=np.float32),
        tau_arm=np.ones((n, 14), dtype=np.float32) * 3.0,
        q_cmd=q_cmd,
        grip_state=grip_cmd.copy(),
        grip_cmd=grip_cmd,
        ft_ext_L=np.zeros((n, 6), dtype=np.float32),
        ft_ext_R=np.zeros((n, 6), dtype=np.float32),
        eq_active=np.ones((n, 4), dtype=np.uint8),
        phase_id=np.full(n, int(SkillPhase.SEAM_PEEL), dtype=np.uint8),
        init_qpos=init_q,
        init_qvel=init_qd,
        init_eq_active=np.ones(4, dtype=np.uint8),
        spec_json=json.dumps(spec.to_dict()),
        metrics_json=json.dumps({}),
    )

    derived = derive_policy_steps(tape, policy_hz=25.0)
    assert derived["state_56"].shape == (4, 56)
    assert derived["state_28"].shape == (4, 28)
    assert derived["action_16"].shape == (4, 16)
    np.testing.assert_allclose(
        derived["sim_time"], np.array([0.0, 0.04, 0.08, 0.12]), atol=1e-9
    )

    # k=0 (t=0.00): pre-action state is init_q (0.10), causal action is q_cmd[1] (0.30)
    np.testing.assert_allclose(
        derived["state_56"][0, 0:14], init_q.astype(np.float32), atol=1e-6
    )
    np.testing.assert_allclose(derived["action_16"][0, 0:14], q_cmd[1], atol=1e-6)

    # k=1 (i=2, t=0.04): pre-action state is tape[1] (0.30), causal action is q_cmd[3] (0.50)
    np.testing.assert_allclose(derived["state_56"][1, 0:14], q_arm[1], atol=1e-6)
    np.testing.assert_allclose(derived["action_16"][1, 0:14], q_cmd[3], atol=1e-6)
    # Gripper flipped at i=3 (odd tick): action must be crisp 0.0, NEVER 0.5!
    np.testing.assert_allclose(
        derived["action_16"][1, 14:16], np.array([0.0, 1.0], dtype=np.float32)
    )
    # k=2 (i=4, t=0.08): gripper R flipped at i=5 -> crisp [0.0, 0.0]
    np.testing.assert_allclose(
        derived["action_16"][2, 14:16], np.array([0.0, 0.0], dtype=np.float32)
    )
    assert set(np.unique(derived["action_16"][:, 14:16]).tolist()).issubset({0.0, 1.0})


def test_wrist_j4_j6_torque_gate_and_orchestrator_safety_envelope(tmp_path) -> None:
    """Verify j4..j6 actuator torque is audited directly from tau_arm & orchestrator never masks unsafe tapes."""
    import json

    from feibian.tank_deflash.batch_datagen.config import QualityGateSpec
    from feibian.tank_deflash.batch_datagen.orchestrator import _evaluate_and_save_tape
    from feibian.tank_deflash.batch_datagen.tape import (
        CompactPhysicsTape,
        QualityGate,
        evaluate_quality_gate,
    )

    spec = _make_spec(StationKind.FRONT_95CM, ControlMode.MIT_PHASE4)
    n = 50

    def _base_tape(
        tau_j4: float = 8.0,
        ft_moment: float = 5.0,
        metrics_override: dict | None = None,
    ) -> CompactPhysicsTape:
        tau = np.linspace(1.0, 5.0, n, dtype=np.float32)[:, None] * np.ones(
            (1, 14), dtype=np.float32
        )
        tau[20, 4] = tau_j4  # L_j4 actuator torque
        ft_l = np.zeros((n, 6), dtype=np.float32)
        ft_l[20, 3] = ft_moment
        metrics = {
            "broken_neg_y": 33,
            "total_neg_y": 33,
            "broken_pos_y": 0,
            "total_pos_y": 21,
            "clamped_break_ratio": 0.95,
            "peak_brace_force": 35.0,
            "max_tank_tilt_deg": 0.5,
            "robot_table_contacts": 0,
            "robot_conveyor_contacts": 0,
            "robot_plc_contacts": 0,
            "robot_self_contacts": 0,
            "metal_tank_contacts": 0,
            "non_hand_tank_contacts": 0,
            "safety_envelope_ok": True,
        }
        if metrics_override:
            metrics.update(metrics_override)
        return CompactPhysicsTape(
            sim_time=np.arange(1, n + 1, dtype=np.float64) * 0.02,
            qpos=np.zeros((n, 14), dtype=np.float32),
            qvel=np.zeros((n, 14), dtype=np.float32),
            q_arm=np.zeros((n, 14), dtype=np.float32),
            qd_arm=np.zeros((n, 14), dtype=np.float32),
            tau_arm=tau,
            q_cmd=np.zeros((n, 14), dtype=np.float32),
            grip_state=np.ones((n, 2), dtype=np.float32),
            grip_cmd=np.ones((n, 2), dtype=np.float32),
            ft_ext_L=ft_l,
            ft_ext_R=np.zeros((n, 6), dtype=np.float32),
            eq_active=np.zeros((n, 4), dtype=np.uint8),
            phase_id=np.full(n, int(SkillPhase.SEAM_PEEL), dtype=np.uint8),
            init_qpos=np.zeros(14, dtype=np.float64),
            init_qvel=np.zeros(14, dtype=np.float64),
            init_eq_active=np.ones(4, dtype=np.uint8),
            spec_json=json.dumps(spec.to_dict()),
            metrics_json=json.dumps(metrics),
        )

    gate_spec = QualityGateSpec()
    ok_clean, reasons_clean = evaluate_quality_gate(
        _base_tape(tau_j4=15.0, ft_moment=12.0), gate_spec
    )
    assert ok_clean is True and reasons_clean == []

    # High j4 actuator torque (22.5 > 20.5 Nm) with 0 external F/T moment MUST be caught from tau_arm
    ok_j4, reasons_j4 = evaluate_quality_gate(
        _base_tape(tau_j4=22.5, ft_moment=0.0), gate_spec
    )
    assert ok_j4 is False
    assert any(r.startswith("peak_wrist_torque_exceeded:") for r in reasons_j4)

    # High external F/T moment (27.0 > 25.0 Nm) with low j4..j6 torque MUST trip separate ext moment gate
    ok_mom, reasons_mom = evaluate_quality_gate(
        _base_tape(tau_j4=8.0, ft_moment=27.0), gate_spec
    )
    assert ok_mom is False
    assert any(r.startswith("peak_wrist_ext_moment_exceeded:") for r in reasons_mom)
    assert not any(r.startswith("peak_wrist_torque_exceeded:") for r in reasons_mom)

    # Orchestrator _evaluate_and_save_tape must NEVER overwrite safety_envelope_ok with accepted
    def _rollout_dict(metrics_ov: dict) -> dict:
        t = _base_tape(tau_j4=10.0, ft_moment=5.0, metrics_override=metrics_ov)
        steps = [
            {
                "sim_time": float(t.sim_time[i]),
                "qpos": t.qpos[i],
                "qvel": t.qvel[i],
                "q_arm_14": t.q_arm[i],
                "qd_arm_14": t.qd_arm[i],
                "tau_arm_14": t.tau_arm[i],
                "q_cmd_14": t.q_cmd[i],
                "grip_state_2": t.grip_state[i],
                "grip_cmd_2": t.grip_cmd[i],
                "ft_sensor_L_6": t.ft_ext_L[i],
                "ft_sensor_R_6": t.ft_ext_R[i],
                "eq_active": t.eq_active[i],
                "phase_id": int(t.phase_id[i]),
            }
            for i in range(n)
        ]
        return {"spec": spec, "steps": steps, "metrics": t.metrics}

    # Permissive gate allows self-contacts, but safety_envelope_ok stays False and blocks acceptance!
    ctx_permissive = {
        "env": None,
        "gate": QualityGate(QualityGateSpec(max_robot_self_contacts=10)),
        "tapes_dir": tmp_path,
    }
    out_unsafe = _evaluate_and_save_tape(
        ctx_permissive,
        _rollout_dict({"robot_self_contacts": 2, "safety_envelope_ok": False}),
        spec,
        wall_s=0.1,
    )
    assert out_unsafe["metrics"]["safety_envelope_ok"] is False
    assert out_unsafe["accepted"] is False
    assert out_unsafe["tape_path"] is None

    # Safe rollout that only failed seam progress must keep safety_envelope_ok=True while accepted=False
    ctx_strict = {
        "env": None,
        "gate": QualityGate(QualityGateSpec()),
        "tapes_dir": tmp_path,
    }
    out_incomplete = _evaluate_and_save_tape(
        ctx_strict,
        _rollout_dict({"broken_neg_y": 10, "safety_envelope_ok": True}),
        spec,
        wall_s=0.1,
    )
    assert out_incomplete["metrics"]["safety_envelope_ok"] is True
    assert out_incomplete["accepted"] is False


def test_autopsy_table_geom_detection_and_step_arm_targets_compat() -> None:
    """Verify autopsy detects robot-table contacts via table_geom_ids & handles step_arm_targets kwargs."""
    from dataclasses import asdict

    from feibian.tank_deflash.batch_datagen import autopsy
    from feibian.tank_deflash.batch_datagen.config import QualityGateSpec

    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.MIT_PHASE4,
    )
    try:
        spec = _make_spec(StationKind.FRONT_95CM, ControlMode.MIT_PHASE4)
        env.reset_episode(spec)

        # Confirm real autopsy._run_one_autopsy monkeypatch handles step_arm_targets kwargs (no TypeError)
        class _StepArmTargetsExecutor:
            def run_episode(
                self, ep_spec: EpisodeSpec, capture_branch_snapshot: bool = False
            ):
                del capture_branch_snapshot
                env.reset_episode(ep_spec)
                q_l = env.get_arm_qpos("L")
                q_r = env.get_arm_qpos("R")
                steps = [
                    env.step_arm_targets(
                        q_L=q_l,
                        q_R=q_r,
                        use_vel_ff=True,
                        hold_arms=("R",),
                        phase=SkillPhase.APPROACH,
                    )
                    for _ in range(3)
                ]
                return type(
                    "_Res",
                    (),
                    {
                        "spec": ep_spec,
                        "steps": steps,
                        "metrics": env.get_safety_metrics(),
                    },
                )()

        prev_env, prev_ex = autopsy._WORKER_ENV, autopsy._WORKER_EX
        autopsy._WORKER_ENV = env
        autopsy._WORKER_EX = _StepArmTargetsExecutor()  # type: ignore[assignment]
        try:
            rec = autopsy._run_one_autopsy(spec.to_dict(), asdict(QualityGateSpec()))
            assert not any(str(r).startswith("exception:") for r in rec["reasons"]), (
                f"autopsy._run_one_autopsy raised unexpected exception: {rec}"
            )
        finally:
            autopsy._WORKER_ENV = prev_env
            autopsy._WORKER_EX = prev_ex

        # Drive L arm into table_top so a real MuJoCo robot-table contact exists and verify autopsy catches it
        ik = GuardedDiffIK(env)
        p_tbl = np.array(
            [0.85, -0.60, env.station_spec.table_height_m - 0.03], dtype=np.float64
        )
        res = ik.solve_arm_ik(
            "L",
            p_tbl,
            None,
            site_kind="tcp",
            q_init=ik.ergo_seed["L"],
            max_iters=60,
            check_clearance=False,
            allow_tank_contact=True,
        )
        env.data.qpos[env.arm_qpos_idx["L"]] = res.q
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)
        env.command_arm("L", res.q)
        tel_hit = env.step_control(n_substeps=10, phase=SkillPhase.APPROACH)
        viol = autopsy._find_first_violation(env, 1, SkillPhase.APPROACH, tel_hit)
        assert viol is not None and viol["kind"] == "table", (
            f"Expected live table violation via table_geom_ids, got {viol}"
        )
    finally:
        env.close()


def test_sampler_latest_mobile_bounds_and_non_starvation(tmp_path) -> None:
    """Verify LATEST_MOBILE ALIGN_SOUTH_FIXED clip bounds, non-starvation on rejection, and branch specs."""
    from feibian.tank_deflash.batch_datagen.config import BatchGenConfig
    from feibian.tank_deflash.batch_datagen.sampler import (
        FeasibleStratifiedSampler,
        make_branch_specs,
    )

    # (1) LATEST_MOBILE ALIGN_SOUTH_FIXED must not collapse ty to -0.455 via a_min > a_max clip
    cfg_mob = BatchGenConfig(
        out_dir=tmp_path / "mob",
        station=StationKind.LATEST_MOBILE,
        skills=(SkillKind.ALIGN_SOUTH_FIXED,),
        num_episodes=16,
        base_seed=99,
    )
    sampler_mob = FeasibleStratifiedSampler(cfg_mob)
    specs_mob = sampler_mob.sample_specs(16)
    tys = [sp.tank_y for sp in specs_mob]
    assert len({round(y, 4) for y in tys}) > 4, f"LATEST_MOBILE tank_y collapsed: {tys}"
    assert min(tys) < -0.46 and max(tys) <= -0.455 + 1e-6

    # (2) Infeasible skill A must NOT starve feasible skill B in multi-skill round-robin sampling
    cfg_multi = BatchGenConfig(
        out_dir=tmp_path / "multi",
        station=StationKind.FRONT_95CM,
        skills=(SkillKind.PEEL_LONG_FIXED, SkillKind.PEEL_SHORT_WEST),
        num_episodes=6,
        base_seed=77,
    )

    def _reject_long_only(_x: float, _y: float, _yaw: float, sk: SkillKind):
        if sk == SkillKind.PEEL_LONG_FIXED:
            return False, {"reason": "mock_long_unreachable"}
        return True, {}

    sampler_multi = FeasibleStratifiedSampler(
        cfg_multi, reachability_fn=_reject_long_only
    )
    got = sampler_multi.sample_specs(6)
    assert len(got) == 6
    assert all(sp.skill == SkillKind.PEEL_SHORT_WEST for sp in got)

    # (3) make_branch_specs produces distinct deterministic branches covering post-grasp recoveries
    branches = make_branch_specs(got[0], 4)
    assert len(branches) == 4
    assert [b.branch_index for b in branches] == [0, 1, 2, 3]
    assert len({b.peel_angle_deg for b in branches}) == 4


def test_tank_hard_zones_bevel_orientation_and_quality_gate() -> None:
    """Verify CAD hard-zone predicates, 45-deg bevel orientation/geoms, and QualityGate soft-zone rejection."""
    from feibian.tank_deflash.batch_datagen.config import (
        TANK_HARD_ZONES,
        QualityGateSpec,
        is_point_in_tank_hard_zone,
    )
    from feibian.tank_deflash.batch_datagen.ik_solver import (
        BEVEL_BRACE_PITCH_RAD,
        SILICONE_BEVEL_OFFSET_IN_TCP,
        bevel_brace_orientation,
    )
    from feibian.tank_deflash.batch_datagen.orchestrator import (
        _compute_safety_envelope_ok,
    )
    from feibian.tank_deflash.batch_datagen.tape import (
        CompactPhysicsTape,
        evaluate_quality_gate,
    )

    # (1) All 4 registered CAD hard zones classify their centers; soft interior returns False
    assert set(TANK_HARD_ZONES.keys()) == {
        "long_X_A",
        "long_X_B",
        "short_X_A",
        "short_X_B",
    }
    for hz in TANK_HARD_ZONES.values():
        assert is_point_in_tank_hard_zone(*hz.safe_center_xy) is True
    for soft_xy in ((0.0, 0.0), (-0.04, -0.22), (0.05, 0.20), (-0.14, 0.14)):
        assert is_point_in_tank_hard_zone(*soft_xy) is False

    # (2) 45-deg bevel orientation points dorsal +X_pgc skyward and bevel normal downward
    n_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    R_bev = bevel_brace_orientation(
        n_up,
        "L",
        pitch_rad=BEVEL_BRACE_PITCH_RAD,
        robot_fwd=np.array([0.0, 1.0, 0.0]),
        robot_left=np.array([-1.0, 0.0, 0.0]),
    )
    assert float(R_bev[2, 0]) > 0.60  # +X_pgc (C2b camera) aimed skyward
    n_bevel_world = R_bev @ np.array([-math.sqrt(0.5), 0.0, math.sqrt(0.5)])
    assert float(np.dot(n_bevel_world, -n_up)) > 0.99
    assert float(np.linalg.norm(SILICONE_BEVEL_OFFSET_IN_TCP)) > 0.02

    # (3) FRONT_95CM XML carries all 4 calibrated 45-deg silicone bevel collision boxes
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM, control_mode=ControlMode.MIT_PHASE4
    )
    try:
        for side in ("L", "R"):
            for jaw in ("jaw1", "jaw2"):
                gid = mujoco.mj_name2id(
                    env.model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    f"{side}_{jaw}_silicone_bevel_col",
                )
                assert gid >= 0, f"Missing {side}_{jaw}_silicone_bevel_col"
                assert gid in env.task.soft_pad_geom_ids
                assert gid not in env.task.metal_hand_geom_ids
    finally:
        env.close()

    # (4) QualityGate & safety envelope reject soft-zone bracing on peel skills, exempt funnel
    def _dummy_tape(skill: SkillKind, hz_ratio: float) -> CompactPhysicsTape:
        n = 60
        spec = EpisodeSpec(
            episode_id=1,
            seed=1,
            parent_episode_id=1,
            skill=skill,
            station=StationKind.FRONT_95CM,
            control_mode=ControlMode.MIT_PHASE4,
            tank_x=0.90,
            tank_y=-0.24,
            tank_yaw_rad=0.0,
        )
        is_fun = skill in (
            SkillKind.FUNNEL_SOUTH_DROP,
            SkillKind.FUNNEL_WEST_ALIGN,
            SkillKind.ALIGN_SOUTH_FIXED,
        )
        metrics = {
            "peak_ext_force_max": 35.0,
            "peak_brace_force": 32.0,
            "peak_wrist_j4_j6_torque_nm": 12.0,
            "peak_wrist_torque_nm": 12.0,
            "max_tank_tilt_deg": 0.5,
            "robot_table_contacts": 0,
            "robot_conveyor_contacts": 0,
            "robot_plc_contacts": 0,
            "robot_self_contacts": 0,
            "metal_tank_contacts": 0,
            "non_hand_tank_contacts": 0,
            "clamped_break_ratio": 1.0,
            "broken_neg_y": 0 if is_fun else 33,
            "total_neg_y": 33,
            "broken_pos_y": 0 if is_fun else 21,
            "total_pos_y": 21,
            "funnel_in_basin": True,
            "hard_zone_brace_fn_ratio": hz_ratio,
            "hard_zone_brace_total_fn_n": 1000.0,
            "soft_zone_brace_peak_fn_n": 0.0 if hz_ratio >= 0.99 else 25.0,
            "safety_envelope_ok": True,
        }
        import json

        tau = np.linspace(1.0, 2.0, n * 14, dtype=np.float32).reshape(n, 14)
        return CompactPhysicsTape(
            sim_time=np.arange(1, n + 1, dtype=np.float64) * 0.02,
            qpos=np.zeros((n, 14), dtype=np.float32),
            qvel=np.zeros((n, 14), dtype=np.float32),
            q_arm=np.zeros((n, 14), dtype=np.float32),
            qd_arm=np.zeros((n, 14), dtype=np.float32),
            tau_arm=tau,
            q_cmd=np.zeros((n, 14), dtype=np.float32),
            grip_state=np.zeros((n, 2), dtype=np.float32),
            grip_cmd=np.zeros((n, 2), dtype=np.float32),
            ft_ext_L=np.zeros((n, 6), dtype=np.float32),
            ft_ext_R=np.zeros((n, 6), dtype=np.float32),
            eq_active=np.zeros((n, 54), dtype=np.uint8),
            phase_id=np.full((n,), int(SkillPhase.SEAM_PEEL), dtype=np.uint8),
            init_qpos=np.zeros(14, dtype=np.float64),
            init_qvel=np.zeros(14, dtype=np.float64),
            init_eq_active=np.ones(54, dtype=np.uint8),
            spec_json=json.dumps(spec.to_dict()),
            metrics_json=json.dumps(metrics),
        )

    gate = QualityGateSpec()
    bad_peel = _dummy_tape(SkillKind.PEEL_LONG_FIXED, hz_ratio=0.72)
    ok_bad, reasons_bad = evaluate_quality_gate(bad_peel, gate)
    assert not ok_bad and any("soft_zone_brace_violation" in r for r in reasons_bad)
    assert not _compute_safety_envelope_ok(bad_peel, bad_peel.metrics, gate)

    good_peel = _dummy_tape(SkillKind.PEEL_LONG_FIXED, hz_ratio=0.98)
    ok_good, reasons_good = evaluate_quality_gate(good_peel, gate)
    assert ok_good, f"Expected pass, got {reasons_good}"
    assert _compute_safety_envelope_ok(good_peel, good_peel.metrics, gate)

    funnel_tape = _dummy_tape(SkillKind.FUNNEL_WEST_ALIGN, hz_ratio=0.0)
    ok_fun, reasons_fun = evaluate_quality_gate(funnel_tape, gate)
    assert ok_fun, f"Funnel must be exempt from hard-zone brace gate: {reasons_fun}"


def test_flash_pull_west_neg_y_removal_and_strict_gates() -> None:
    """Verify Recipe-A neg_y removal, snapshot roundtrip, equivariant basin, and strict flash-pull gates."""
    import json

    from feibian.tank_deflash.batch_datagen.config import (
        CAM_FLASH_EXEMPT_SKILLS,
        HARD_ZONE_BRACE_EXEMPT_SKILLS,
        BatchGenConfig,
        QualityGateSpec,
    )
    from feibian.tank_deflash.batch_datagen.orchestrator import (
        _compute_safety_envelope_ok,
    )
    from feibian.tank_deflash.batch_datagen.sampler import FeasibleStratifiedSampler
    from feibian.tank_deflash.batch_datagen.tape import (
        CompactPhysicsTape,
        evaluate_quality_gate,
    )

    assert SkillKind.FLASH_PULL_WEST_ALIGN not in CAM_FLASH_EXEMPT_SKILLS
    assert SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE not in CAM_FLASH_EXEMPT_SKILLS
    assert SkillKind.FLASH_PULL_SOUTH_ALIGN not in CAM_FLASH_EXEMPT_SKILLS
    assert SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE not in CAM_FLASH_EXEMPT_SKILLS
    assert SkillKind.FLASH_PULL_WEST_ALIGN in HARD_ZONE_BRACE_EXEMPT_SKILLS
    assert SkillKind.FLASH_PULL_SOUTH_ALIGN in HARD_ZONE_BRACE_EXEMPT_SKILLS
    assert SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE not in HARD_ZONE_BRACE_EXEMPT_SKILLS
    assert SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE not in HARD_ZONE_BRACE_EXEMPT_SKILLS

    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_90CM, control_mode=ControlMode.MIT_PHASE4
    )
    try:
        # Equivariant West basin shifts center_y when base_se2 is passed and keeps 0.0 when None
        b_def = env.station_spec.get_basin(SkillKind.FLASH_PULL_WEST_ALIGN)
        b_sh = env.station_spec.get_basin(
            SkillKind.FLASH_PULL_WEST_ALIGN, base_se2=(-0.132, -0.25, 0.0)
        )
        assert b_def.center_y == pytest.approx(0.0, abs=1e-9)
        assert b_sh.center_y == pytest.approx(-0.25, abs=1e-9)
        assert b_sh.center_x == pytest.approx(0.845, abs=1e-9)

        # Sampler sets neg_y_removed=True, fixed west_base_se2=(-0.132, 0.0, 0.0), recovery=NONE
        cfg = BatchGenConfig(
            out_dir="/tmp/test_fp_sampler",
            station=StationKind.FRONT_90CM,
            skills=(SkillKind.FLASH_PULL_WEST_ALIGN,),
            control_mode=ControlMode.MIT_PHASE4,
            num_episodes=4,
            base_seed=42,
        )
        sp_sampled = FeasibleStratifiedSampler(cfg).sample_specs(4)
        assert len(sp_sampled) == 4
        for s in sp_sampled:
            assert s.neg_y_removed is True
            assert s.base_se2 == (-0.132, 0.0, 0.0)
            assert 0.80 <= s.tank_x <= 1.00
            assert -0.50 <= s.tank_y <= -0.20

        # South flash-pull sampler sets from_chute=True with calibrated chute DR bounds
        cfg_south = BatchGenConfig(
            out_dir="/tmp/test_fp_south_sampler",
            station=StationKind.FRONT_90CM,
            skills=(
                SkillKind.FLASH_PULL_SOUTH_ALIGN,
                SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE,
            ),
            control_mode=ControlMode.MIT_PHASE4,
            num_episodes=4,
            base_seed=43,
        )
        sp_south_sampled = FeasibleStratifiedSampler(cfg_south).sample_specs(4)
        assert len(sp_south_sampled) == 4
        for s in sp_south_sampled:
            assert s.from_chute is True
            assert s.neg_y_removed is False
            assert -0.10 <= s.chute_dx_m <= 0.06
            assert -0.16 <= s.chute_ds_m <= 0.08
            assert -8.0 <= s.chute_dyaw_deg <= 8.0
            assert s.chute_friction == pytest.approx(0.38, abs=1e-9)
            assert s.base_se2 is not None
            assert s.base_se2[0] == pytest.approx(0.90, abs=1e-9)
            assert s.base_se2[1] == pytest.approx(-1.352, abs=1e-9)
            # Round-trip serialization + backward compatibility when chute keys are absent
            raw_d = s.to_dict()
            s_rt = EpisodeSpec.from_dict(raw_d)
            assert s_rt.from_chute is True
            assert s_rt.chute_dx_m == pytest.approx(s.chute_dx_m, abs=1e-9)
            assert s_rt.chute_ds_m == pytest.approx(s.chute_ds_m, abs=1e-9)
            assert s_rt.chute_dyaw_deg == pytest.approx(s.chute_dyaw_deg, abs=1e-9)
            assert s_rt.chute_friction == pytest.approx(0.38, abs=1e-9)
            for k_ch in (
                "from_chute",
                "chute_dx_m",
                "chute_ds_m",
                "chute_dyaw_deg",
                "chute_friction",
            ):
                raw_d.pop(k_ch)
            s_legacy = EpisodeSpec.from_dict(raw_d)
            assert s_legacy.from_chute is False
            assert s_legacy.chute_friction == pytest.approx(0.38, abs=1e-9)

        # Recipe-A neg_y removal inside reset_episode: zero model mutation, bit-exact snapshot, episode-delta broken_neg_y
        sp = EpisodeSpec(
            episode_id=10,
            seed=10,
            parent_episode_id=10,
            skill=SkillKind.FLASH_PULL_WEST_ALIGN,
            station=StationKind.FRONT_90CM,
            control_mode=ControlMode.MIT_PHASE4,
            tank_x=0.845,
            tank_y=-0.30,
            tank_yaw_rad=0.0,
            base_se2=(-0.132, -0.05, 0.0),
            neg_y_removed=True,
        )
        env.reset_episode(sp)
        snap = env.snapshot_state()
        for _ in range(5):
            env.step_control(n_substeps=10, phase=SkillPhase.ALIGN_TANK)
        m1 = env.get_safety_metrics()
        assert m1["neg_y_removed"] is True
        assert m1["init_broken_neg_y"] == 33
        assert m1["broken_neg_y"] == 0
        assert m1["broken_pos_y"] == 0
        assert m1["robot_tank_contacts"] == 0
        assert m1["camera_all_peak_max_n"] == 0.0
        assert m1["tank_supported_on_table"] is True
        assert m1["tank_unsupported_steps"] == 0
        assert m1["min_wrist_camera_clearance_mm"] is not None
        assert float(m1["min_wrist_camera_clearance_mm"]) > 20.0
        assert m1["safety_envelope_ok"] is True

        # Snapshot/restore bit-exactness with neg_y removed
        qpos_ref = env.data.qpos.copy()
        env.restore_state(snap)
        for _ in range(5):
            env.step_control(n_substeps=10, phase=SkillPhase.ALIGN_TANK)
        np.testing.assert_array_equal(env.data.qpos, qpos_ref)

        # Episode-delta clamped_break_ratio stays 1.0 when pos_y is peeled with neg_y pre-removed
        env.task._clamped_breaks["pos_y"] = 21
        for eq in env.task.seam_eqs["pos_y"]:
            env.data.eq_active[eq] = 0
        m_peeled = env.get_safety_metrics()
        assert m_peeled["broken_neg_y"] == 0
        assert m_peeled["broken_pos_y"] == 21
        assert m_peeled["clamped_break_ratio"] == pytest.approx(1.0, abs=1e-6)
    finally:
        env.close()

    # Strict QualityGate + orchestrator safety envelope reject every single flash-pull violation
    def _fp_tape(
        metric_overrides: dict[str, object] | None = None,
        n_steps: int = 100,
    ) -> CompactPhysicsTape:
        sp_t = EpisodeSpec(
            episode_id=1,
            seed=1,
            parent_episode_id=1,
            skill=SkillKind.FLASH_PULL_WEST_ALIGN,
            station=StationKind.FRONT_90CM,
            control_mode=ControlMode.MIT_PHASE4,
            tank_x=0.845,
            tank_y=-0.30,
            tank_yaw_rad=0.0,
            neg_y_removed=True,
        )
        base_m: dict[str, object] = {
            "peak_ext_force_max": 25.0,
            "peak_brace_force": 0.0,
            "peak_wrist_j4_j6_torque_nm": 14.0,
            "peak_wrist_torque_nm": 14.0,
            "max_tank_tilt_deg": 0.2,
            "robot_table_contacts": 0,
            "robot_conveyor_contacts": 0,
            "robot_plc_contacts": 0,
            "robot_self_contacts": 0,
            "metal_tank_contacts": 0,
            "non_hand_tank_contacts": 0,
            "robot_tank_contacts": 0,
            "camera_flash_peak_n": {},
            "camera_all_peak_max_n": 0.0,
            "max_norm_seam_damage_pos_y": 0.1,
            "tank_supported_on_table": True,
            "tank_unsupported_steps": 0,
            "broken_neg_y": 0,
            "total_neg_y": 33,
            "broken_pos_y": 0,
            "total_pos_y": 21,
            "funnel_in_basin": True,
            "safety_envelope_ok": True,
        }
        if metric_overrides:
            base_m.update(metric_overrides)
        tau = np.linspace(1.0, 2.0, n_steps * 14, dtype=np.float32).reshape(n_steps, 14)
        return CompactPhysicsTape(
            sim_time=np.arange(1, n_steps + 1, dtype=np.float64) * 0.02,
            qpos=np.zeros((n_steps, 14), dtype=np.float32),
            qvel=np.zeros((n_steps, 14), dtype=np.float32),
            q_arm=np.zeros((n_steps, 14), dtype=np.float32),
            qd_arm=np.zeros((n_steps, 14), dtype=np.float32),
            tau_arm=tau,
            q_cmd=np.zeros((n_steps, 14), dtype=np.float32),
            grip_state=np.zeros((n_steps, 2), dtype=np.float32),
            grip_cmd=np.zeros((n_steps, 2), dtype=np.float32),
            ft_ext_L=np.zeros((n_steps, 6), dtype=np.float32),
            ft_ext_R=np.zeros((n_steps, 6), dtype=np.float32),
            eq_active=np.zeros((n_steps, 69), dtype=np.uint8),
            phase_id=np.full((n_steps,), int(SkillPhase.ALIGN_TANK), dtype=np.uint8),
            init_qpos=np.zeros(14, dtype=np.float64),
            init_qvel=np.zeros(14, dtype=np.float64),
            init_eq_active=np.zeros(69, dtype=np.uint8),
            spec_json=json.dumps(sp_t.to_dict()),
            metrics_json=json.dumps(base_m),
        )

    gate = QualityGateSpec()
    ok_clean, r_clean = evaluate_quality_gate(_fp_tape(), gate)
    assert ok_clean, f"Clean flash_pull_west_align should pass: {r_clean}"
    assert _compute_safety_envelope_ok(_fp_tape(), _fp_tape().metrics, gate) is True

    for overrides, expected_tok, n_st in (
        ({"robot_tank_contacts": 1}, "robot_tank_contacts:", 100),
        ({"camera_all_peak_max_n": 0.25}, "camera_all_contact_exceeded:", 100),
        ({"peak_wrist_j4_j6_torque_nm": 18.5}, "peak_wrist_torque_exceeded:", 100),
        ({"max_norm_seam_damage_pos_y": 1.0}, "seam_damage_exceeded:", 100),
        ({"tank_supported_on_table": False}, "tank_not_supported_on_table", 100),
        ({"tank_unsupported_steps": 2}, "tank_unsupported_steps:", 100),
        ({}, "duration_exceeded:", 1600),
    ):
        t_bad = _fp_tape(overrides, n_steps=n_st)
        ok_b, r_b = evaluate_quality_gate(t_bad, gate)
        assert not ok_b and any(expected_tok in r for r in r_b), (
            f"Expected {expected_tok!r} failure for {overrides}, got ok={ok_b} reasons={r_b}"
        )
        assert _compute_safety_envelope_ok(t_bad, t_bad.metrics, gate) is False

    # Verify South flash-pull strict gates (35 s cap, neg_y seam damage, zero tank/cam contact)
    def _south_fp_tape(
        skill: SkillKind,
        metric_overrides: dict[str, object] | None = None,
        n_steps: int = 100,
    ) -> CompactPhysicsTape:
        sp_s = EpisodeSpec(
            episode_id=2,
            seed=2,
            parent_episode_id=2,
            skill=skill,
            station=StationKind.FRONT_90CM,
            control_mode=ControlMode.MIT_PHASE4,
            tank_x=0.90,
            tank_y=-0.43,
            tank_yaw_rad=0.0,
            from_chute=True,
        )
        is_chained = skill == SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE
        base_m: dict[str, object] = {
            "peak_ext_force_max": 25.0,
            "peak_brace_force": 34.0 if is_chained else 0.0,
            "peak_wrist_j4_j6_torque_nm": 19.0 if is_chained else 15.0,
            "peak_wrist_torque_nm": 19.0 if is_chained else 15.0,
            "max_tank_tilt_deg": 0.3,
            "robot_table_contacts": 0,
            "robot_conveyor_contacts": 0,
            "robot_plc_contacts": 0,
            "robot_self_contacts": 0,
            "metal_tank_contacts": 0,
            "non_hand_tank_contacts": 0,
            "robot_tank_contacts": 0,
            "align_phase_robot_tank_contacts": 0,
            "camera_flash_peak_n": {},
            "camera_all_peak_max_n": 0.0,
            "align_phase_camera_all_peak_max_n": 0.0,
            "max_norm_seam_damage_neg_y": 0.1,
            "hard_zone_brace_total_fn_n": 500.0 if is_chained else 0.0,
            "hard_zone_brace_fn_ratio": 0.99 if is_chained else 1.0,
            "clamped_break_ratio": 1.0 if is_chained else 0.0,
            "tank_supported_on_table": True,
            "tank_unsupported_steps": 0,
            "broken_neg_y": 33 if is_chained else 0,
            "total_neg_y": 33,
            "broken_pos_y": 0,
            "total_pos_y": 21,
            "funnel_in_basin": True,
            "safety_envelope_ok": True,
        }
        if metric_overrides:
            base_m.update(metric_overrides)
        tau = np.linspace(1.0, 2.0, n_steps * 14, dtype=np.float32).reshape(n_steps, 14)
        return CompactPhysicsTape(
            sim_time=np.arange(1, n_steps + 1, dtype=np.float64) * 0.02,
            qpos=np.zeros((n_steps, 14), dtype=np.float32),
            qvel=np.zeros((n_steps, 14), dtype=np.float32),
            q_arm=np.zeros((n_steps, 14), dtype=np.float32),
            qd_arm=np.zeros((n_steps, 14), dtype=np.float32),
            tau_arm=tau,
            q_cmd=np.zeros((n_steps, 14), dtype=np.float32),
            grip_state=np.zeros((n_steps, 2), dtype=np.float32),
            grip_cmd=np.zeros((n_steps, 2), dtype=np.float32),
            ft_ext_L=np.zeros((n_steps, 6), dtype=np.float32),
            ft_ext_R=np.zeros((n_steps, 6), dtype=np.float32),
            eq_active=np.zeros((n_steps, 69), dtype=np.uint8),
            phase_id=np.full((n_steps,), int(SkillPhase.ALIGN_TANK), dtype=np.uint8),
            init_qpos=np.zeros(14, dtype=np.float64),
            init_qvel=np.zeros(14, dtype=np.float64),
            init_eq_active=np.zeros(69, dtype=np.uint8),
            spec_json=json.dumps(sp_s.to_dict()),
            metrics_json=json.dumps(base_m),
        )

    t_s_ok = _south_fp_tape(SkillKind.FLASH_PULL_SOUTH_ALIGN, n_steps=1700)
    ok_s, r_s = evaluate_quality_gate(t_s_ok, gate)
    assert ok_s, f"Clean 34s flash_pull_south_align should pass: {r_s}"
    assert _compute_safety_envelope_ok(t_s_ok, t_s_ok.metrics, gate) is True

    for overrides, expected_tok, n_st in (
        ({"robot_tank_contacts": 1}, "robot_tank_contacts:", 100),
        ({"camera_all_peak_max_n": 0.1}, "camera_all_contact_exceeded:", 100),
        ({"peak_wrist_j4_j6_torque_nm": 18.5}, "peak_wrist_torque_exceeded:", 100),
        ({"max_norm_seam_damage_neg_y": 1.0}, "seam_damage_exceeded:", 100),
        ({}, "duration_exceeded:", 1800),
    ):
        t_sb = _south_fp_tape(SkillKind.FLASH_PULL_SOUTH_ALIGN, overrides, n_steps=n_st)
        ok_sb, r_sb = evaluate_quality_gate(t_sb, gate)
        assert not ok_sb and any(expected_tok in r for r in r_sb), (
            f"Expected {expected_tok!r} failure for South {overrides}, got ok={ok_sb} reasons={r_sb}"
        )
        assert _compute_safety_envelope_ok(t_sb, t_sb.metrics, gate) is False

    t_cs_ok = _south_fp_tape(SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE)
    ok_cs, r_cs = evaluate_quality_gate(t_cs_ok, gate)
    assert ok_cs, f"Clean chained_south_flash_pull_cycle should pass: {r_cs}"
    assert _compute_safety_envelope_ok(t_cs_ok, t_cs_ok.metrics, gate) is True

    for overrides, expected_tok in (
        ({"align_phase_robot_tank_contacts": 1}, "align_phase_robot_tank_contacts:"),
        (
            {"align_phase_camera_all_peak_max_n": 0.1},
            "align_phase_camera_contact_exceeded:",
        ),
        ({"hard_zone_brace_fn_ratio": 0.90}, "soft_zone_brace_violation:"),
        ({"broken_neg_y": 32}, "insufficient_long_seams:"),
    ):
        t_csb = _south_fp_tape(SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE, overrides)
        ok_csb, r_csb = evaluate_quality_gate(t_csb, gate)
        assert not ok_csb and any(expected_tok in r for r in r_csb), (
            f"Expected {expected_tok!r} failure for chained South {overrides}, got ok={ok_csb} reasons={r_csb}"
        )
