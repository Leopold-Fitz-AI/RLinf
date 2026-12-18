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
"""Behavioral unit tests for lpg300_latest control, clearance, and state-snapshot invariants."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from feibian.tank_deflash import demo_scripted, peel_primitives
from feibian.tank_deflash.safe_motion import (
    CLEARANCE_APPROACH,
    SafeMotionController,
)
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, TaskConfig


@pytest.fixture(scope="module")
def lpg300_task():
    cfg = TaskConfig(gripper_mode="lpg300_latest", primary_side="both")
    with TankDeflashTask(cfg) as task:
        yield task


def test_peel_primitives_single_module_identity() -> None:
    """Package import of demo_scripted must share the exact peel_primitives module instance."""
    assert demo_scripted.pp is peel_primitives


def test_save_load_state_bit_exact_kinematics(lpg300_task: TankDeflashTask) -> None:
    """save_state/load_state must preserve flexvert_xpos and site_xpos with zero drift."""
    t = lpg300_task
    t.reset(seed=0, thermal_state="warm", randomize=False, from_chute=True)
    for _ in range(15):
        t.step(10)
    flex_before = t.data.flexvert_xpos.copy()
    site_before = t.data.site_xpos.copy()
    snap = t.save_state()

    for _ in range(10):
        t.step(10)
    assert float(np.max(np.abs(t.data.flexvert_xpos - flex_before))) > 1e-4

    t.load_state(snap)
    flex_err = float(np.max(np.abs(t.data.flexvert_xpos - flex_before)))
    site_err = float(np.max(np.abs(t.data.site_xpos - site_before)))
    assert flex_err == 0.0, (
        f"Expected bit-exact flexvert_xpos after load_state, got {flex_err}"
    )
    assert site_err == 0.0, (
        f"Expected bit-exact site_xpos after load_state, got {site_err}"
    )


def test_command_arm_ff_reset_history_zero_kick(lpg300_task: TankDeflashTask) -> None:
    """reset_arm_ff_history must prevent velocity-FF derivative impulse after a discontinuous q_des jump."""
    t = lpg300_task
    t.reset(seed=0, thermal_state="warm", randomize=False, from_chute=False)
    q_a = t.data.qpos[t.arm_qadr["R"]].copy()
    q_b = np.clip(q_a + 0.20, t.arm_limits["R"][0], t.arm_limits["R"][1])

    # Without reset: jumping q_a -> q_b produces a velocity feedforward boost.
    t.reset_arm_ff_history("R")
    t.command_arm_ff("R", q_a, dt_s=0.020, vel_gain=0.85)
    cmd_jump = t.command_arm_ff("R", q_b, dt_s=0.020, vel_gain=0.85)

    # With reset before q_b: command must match pure static gravity FF (zero velocity kick).
    t.reset_arm_ff_history("R")
    cmd_reset = t.command_arm_ff("R", q_b, dt_s=0.020, vel_gain=0.85)
    cmd_zero_vel = t.command_arm_ff(
        "R", q_b, dt_s=0.020, qdot_des=np.zeros(7, dtype=np.float64), vel_gain=0.85
    )

    assert np.allclose(cmd_reset, cmd_zero_vel, atol=1e-12)
    assert float(np.max(np.abs(cmd_jump - cmd_reset))) > 0.05, (
        "Expected velocity FF to boost ctrl when history is not reset"
    )


def test_guarded_ik_tracks_plc_lifter_and_clears_table(
    lpg300_task: TankDeflashTask,
) -> None:
    """SafeMotionController must include PLC/lifter obstacles and lift table-penetrating IK targets."""
    t = lpg300_task
    t.reset(seed=0, thermal_state="warm", randomize=False, from_chute=False)
    safe = SafeMotionController(t)
    assert len(safe._plc_geoms) > 0, (
        "Expected PLC cabinet collision geoms in SafeMotionController"
    )
    assert any(
        "lifter_pitch_2_link" == t.robot_non_hand_geom_ids.get(gi, "")
        for gi in safe._torso_col_geoms
    ), "Expected lifter_pitch_2_link in torso self-collision set"

    # Place base at south staging and request an intentionally table-penetrating target for R.
    t.set_base_se2(1.18, -1.18, float(np.deg2rad(115.0)))
    t.data.qpos[t.base_qadr[0]] = 1.18
    t.data.qpos[t.base_qadr[1]] = -1.18
    t.data.qpos[t.base_yaw_qadr] = float(np.deg2rad(115.0))
    t.step(2)
    tz = float(t.layout["table_height"])
    p_low = np.array([1.22, -0.58, tz - 0.02], dtype=np.float64)

    q_bare, _ = safe.solve_ik_current_se2("R", p_low, None, t.ergo_seed["R"])
    wm_bare, *_ = safe.worst_clearance_margin("R", q_bare, profile=CLEARANCE_APPROACH)
    q_guard, _, wm_guard, _ = safe.solve_guarded_ik(
        "R", p_low, None, t.ergo_seed["R"], profile=CLEARANCE_APPROACH
    )
    assert wm_bare < 0.0, (
        f"Expected bare IK to violate table clearance, got {wm_bare:.4f}"
    )
    assert wm_guard > wm_bare, (
        f"Expected guarded IK margin ({wm_guard:.4f}) > bare IK margin ({wm_bare:.4f})"
    )


def test_latest_push_rot_rl_symmetry() -> None:
    """latest_push_rot must apply matching d_tilt=-0.14 inward jaw retreat on both L and R arms."""
    d_xy = np.array([1.0, 0.0], dtype=np.float64)
    rot_l = SafeMotionController.latest_push_rot("L", d_xy)
    rot_r = SafeMotionController.latest_push_rot("R", d_xy)
    # Side sponge pad normal (-Y on L, +Y on R) must align with push direction d_xy.
    assert float(np.dot(-rot_l[:, 1], np.array([1.0, 0.0, 0.0]))) > 0.98
    assert float(np.dot(+rot_r[:, 1], np.array([1.0, 0.0, 0.0]))) > 0.98
    # Tool +Z (jaw tips) must retreat away from the tank wall (dot(z, d_xy) < -0.10) on BOTH arms.
    z_dot_l = float(np.dot(rot_l[:, 2], np.array([1.0, 0.0, 0.0])))
    z_dot_r = float(np.dot(rot_r[:, 2], np.array([1.0, 0.0, 0.0])))
    assert z_dot_l < -0.10, f"Expected L jaw retreat dot < -0.10, got {z_dot_l:.4f}"
    assert z_dot_r < -0.10, f"Expected R jaw retreat dot < -0.10, got {z_dot_r:.4f}"
    assert abs(z_dot_l - z_dot_r) < 0.02, (
        f"Expected symmetric L/R inward jaw retreat, got L={z_dot_l:.4f}, R={z_dot_r:.4f}"
    )


def test_silicone_geoms_in_soft_pad(lpg300_task: TankDeflashTask) -> None:
    """Exterior 5 mm silicone wrap geoms on lpg300_latest must be classified as non-marring soft pads."""
    t = lpg300_task
    silicone_gids = [
        gi
        for gi in range(t.model.ngeom)
        if "_silicone_" in (t.model.geom(gi).name or "")
        and t.model.geom_contype[gi] > 0
    ]
    assert len(silicone_gids) > 0, (
        "Expected colliding _silicone_ wrap geoms in lpg300_latest XML"
    )
    missing = [
        t.model.geom(gi).name for gi in silicone_gids if gi not in t.soft_pad_geom_ids
    ]
    in_metal = [
        t.model.geom(gi).name for gi in silicone_gids if gi in t.metal_hand_geom_ids
    ]
    assert not missing, f"Silicone geoms missing from soft_pad_geom_ids: {missing}"
    assert not in_metal, (
        f"Silicone geoms wrongly classified as metal_hand_geom_ids: {in_metal}"
    )


def test_latest_scene_excludes_south_stops(lpg300_task: TankDeflashTask) -> None:
    """Latest workstation scene must omit -Y workbench stop blocks and keep SafeMotionController clean."""
    t = lpg300_task
    geom_names = {t.model.geom(gi).name or "" for gi in range(t.model.ngeom)}
    for stop_name in ("table_south_stop_l", "table_south_stop_r"):
        assert stop_name not in geom_names, (
            f"Unexpected stop geom {stop_name} in lpg300_latest scene"
        )
    safe = SafeMotionController(t)
    assert safe._stop_geoms == [], f"Expected empty _stop_geoms, got {safe._stop_geoms}"


def test_latest_scene_table_dimensions_1x1p8x0p95(lpg300_task: TankDeflashTask) -> None:
    """Latest workstation table must match exact 1.00 m (X) x 1.80 m (Y) x 0.95 m (H) physical spec."""
    t = lpg300_task
    tid = mujoco.mj_name2id(t.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    fid = mujoco.mj_name2id(t.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    tpos = t.model.geom_pos[tid]
    tsize = t.model.geom_size[tid]
    fpos = t.model.geom_pos[fid]
    assert np.isclose(2.0 * float(tsize[0]), 1.00, atol=1e-4), (
        f"Expected X width 1.00 m, got {2.0 * tsize[0]}"
    )
    assert np.isclose(2.0 * float(tsize[1]), 1.80, atol=1e-4), (
        f"Expected Y length 1.80 m, got {2.0 * tsize[1]}"
    )
    top_z = float(tpos[2]) + float(tsize[2])
    assert np.isclose(top_z - float(fpos[2]), 0.95, atol=1e-4), (
        f"Expected height 0.95 m, got {top_z - fpos[2]}"
    )
    assert np.isclose(float(tpos[0]) - float(tsize[0]), 0.40, atol=1e-4)
    assert np.isclose(float(tpos[1]) + float(tsize[1]), 0.78, atol=1e-4)
    assert np.isclose(float(t.layout["table_front"]), 0.40, atol=1e-4)
    assert np.isclose(float(t.layout["table_depth"]), 1.00, atol=1e-4)
    assert np.isclose(float(t.layout["table_width"]), 1.80, atol=1e-4)
    assert np.allclose(t.layout["table_y_range"], [-1.02, 0.78], atol=1e-4)


def test_station_mit_gains_transport_and_reset() -> None:
    """The torque controller inherits the 6214 command profile and geometry survives reset."""
    from feibian.tank_deflash.real2sim.mit_controller import (
        PHASE4_ARM_KD,
        PHASE4_ARM_KP,
        PHASE4_ARM_TORQUE_LIMIT,
    )

    cfg = TaskConfig(gripper_mode="lpg300_latest", controller_mode="mit_phase4")
    with TankDeflashTask(cfg) as task:
        task.reset(seed=1, randomize=True)
        mit = task.mit
        np.testing.assert_array_equal(mit.kp, PHASE4_ARM_KP)
        np.testing.assert_array_equal(mit.kd, PHASE4_ARM_KD)
        np.testing.assert_allclose(
            task.model.actuator_ctrlrange[mit.b.arm_act_id, 1], PHASE4_ARM_TORQUE_LIMIT
        )
        assert task.model.geom("table_top").friction[0] == pytest.approx(0.1393)
        assert task.layout["table_height"] == pytest.approx(0.817)
        prior = task.q_target.copy()
        task.set_arm("L", prior[:7] + 0.01)
        task.set_gripper("R", task.finger_closed, slam_guard=False)
        task.step(3)
        np.testing.assert_allclose(mit.applied[0], prior)
        task.step(2)
        np.testing.assert_allclose(mit.applied[0], task.q_target)
        assert task.data.ctrl[task.finger_act["R"][0]] == task.finger_open
        state = task.save_state()
        task.step(60)
        response = task.data.qpos.copy()
        assert task.data.ctrl[task.finger_act["R"][0]] > task.finger_open
        task.load_state(state)
        task.step(60)
        np.testing.assert_allclose(task.data.qpos, response, atol=1e-11, rtol=0)
        cfg.table_friction_range = (0.165, 0.165)
        task.reset(seed=1, randomize=True)
        assert task.model.geom("table_top").friction[0] == pytest.approx(0.165)
        assert np.all(task.grip_target == 1)
        task.reset(seed=1, randomize=False)
        assert task.model.geom("table_top").friction[0] == pytest.approx(0.1393)


def test_mit_logged_torque_replaces_gravity() -> None:
    """A logged command includes its own feedforward even when it is zero."""
    from feibian.tank_deflash.real2sim.mit_controller import (
        DEFAULT_ROBOT_XML,
        StationMIT,
    )

    mit = StationMIT(DEFAULT_ROBOT_XML)
    b = mit.b
    mujoco.mj_forward(b.model, b.data)
    mit.reset()
    q = b.data.qpos[b.arm_qadr].copy()
    tau = np.linspace(-5, 5, 14)
    for _ in range(mit.delay + 1):
        mit.command(q, np.zeros(14), np.ones(2), tau)
    np.testing.assert_array_equal(b.data.ctrl[b.arm_act_id], tau)


def test_station_safety_reports_all_failures(lpg300_task: TankDeflashTask) -> None:
    task = lpg300_task
    task.reset(seed=2, randomize=False)
    task.metrics.peak_press_hold_force = 51
    task.metrics.whole_body_peak_tank_force_n = 65
    task.metrics.peak_rail_pitch_moment_nm = task.rail_mp_allow_nm + 1
    task.metrics.peak_single_arm_force_n = 76
    task.locked_base = (*task.base_xy(), task.base_yaw() + 0.05)
    task.step(5)
    assert {
        "press",
        "whole_body",
        "wrist",
        "rail",
        "base_drift",
    } <= task.metrics.first_failures_s.keys()
    recorded = dict(task.metrics.first_failures_s)
    task.step(5)
    for reason, when in recorded.items():
        assert task.metrics.first_failures_s[reason] == when
    task.reset(seed=2, randomize=False)
    assert task.metrics.first_failures_s == {}


def test_fixed_station_free_air_and_base_lock() -> None:
    """Tare the unloaded sensor in hardware axes and refuse commanded base motion."""
    cfg = TaskConfig(gripper_mode="lpg300_latest", controller_mode="mit_phase4")
    with TankDeflashTask(cfg) as task:
        task.reset(seed=0, randomize=False)
        task.locked_base = (0.0, 0.0, 0.0)
        task.set_base_se2(0.2, -0.2, 0.3)
        task.set_base(0.1, -0.2)
        np.testing.assert_array_equal(task.data.ctrl[task.base_act], [0.0, 0.0])
        assert task.data.ctrl[task.base_yaw_act] == 0
        task.tare_wrists()
        assert np.linalg.norm(task.wrist_sensors()[:, :3], axis=1).max() < 2
        assert np.linalg.norm(task.ft_tare[:, :3], axis=1).max() < 2


def test_short_peel_grasps_only_opposing_ends() -> None:
    """The second hand may only use intact columns on the far end."""
    from feibian.tank_deflash.fixed_base_deflash_controller import short_end_columns

    intact = list(range(21))
    right = short_end_columns("R", intact)
    left = short_end_columns("L", intact)
    assert right and left and max(right) < 8 and min(left) > 12
    assert not short_end_columns("L", list(range(13)))
    assert short_end_columns("L", [6, 14]) == (14,)


def test_short_peel_rejects_break_without_support(lpg300_task: TankDeflashTask) -> None:
    """No replay credit for a loose fracture or an unengaged press hand."""
    from feibian.tank_deflash.fixed_base_deflash_controller import (
        BimanualCoupledPress,
        FixedBaseDeflashConfig,
        ShortPeelAudit,
    )

    task = lpg300_task
    task.reset(seed=0, randomize=False)
    press = BimanualCoupledPress(
        task,
        SafeMotionController(task),
        "L",
        "pos_y",
        FixedBaseDeflashConfig().west_base_se2,
    )
    assert not press.supported()
    audit = ShortPeelAudit()
    audit.observe(task)
    assert not audit.failure and not audit.finished_left
    task.data.eq_active[task.seam_eqs["pos_y"][0]] = 0
    task.step(5)
    audit.observe(task)
    assert audit.failure == "wrong_end_or_lost_bite"
    assert not audit.finished_left
    task.reset(seed=0, randomize=False)


def test_projection_requires_the_entire_padded_strip_outside() -> None:
    from feibian.tank_deflash.timed_peel import projected_clearance

    tank = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    angle = 0.39
    axes = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    strip = np.array([[1.2, -0.4], [1.1, 0.4], [1.04, 0.2]])
    assert projected_clearance(tank @ axes, strip @ axes, 0.01) == pytest.approx(0.03)
    for x in (1.005, 0.8, -1.4):
        strip[-1, 0] = x
        assert projected_clearance(tank @ axes, strip @ axes, 0.01) < 0


def test_handoff_is_distinct_from_regrasp() -> None:
    from feibian.tank_deflash.timed_peel import is_recovery

    events = [
        {"stage": "close", "arm": "R"},
        {"stage": "fold", "arm": "R"},
        {"stage": "release_sheet", "arm": "R"},
        {"stage": "close", "arm": "L"},
        {"stage": "peel", "arm": "L"},
    ]
    assert not is_recovery(events)
    assert is_recovery([*events, {"stage": "close", "arm": "L"}])
    assert is_recovery([*events, {"stage": "lost_press", "attempt": 1}])


def test_timed_peel_checks_ear_and_transport(lpg300_task: TankDeflashTask) -> None:
    from feibian.tank_deflash.timed_peel import footprint, terminal_check

    t = lpg300_task
    t.reset(seed=0, randomize=False)
    _, strip, radius = footprint(t, "neg_y")
    assert len(strip) == t.flex_vert_count["neg_y"] + t.ear_vert_count
    assert radius >= t.model.flex_radius[t.ear_flex_id]
    for side, limit in (("pos_y", 15.0), ("neg_y", 25.0)):
        report = terminal_check(t, side, limit)
        assert "cycle_time" not in report["failures"]
        assert "transport_grip" in report["failures"]
        assert "cycle_time" in terminal_check(t, side, limit + 0.002)["failures"]
