# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Behavioral and physics tests for the 95 cm front-facing Real2Sim2Real scene and pullback controller."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from feibian.tank_deflash.front_pull_controller import (
    FrontPullController,
    FrontTargetBox,
)
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, TaskConfig


@pytest.fixture(scope="module")
def front_95cm_task():
    cfg = TaskConfig(gripper_mode="lpg300_95cm_front")
    with TankDeflashTask(cfg) as task:
        yield task


def test_95cm_front_scene_geometry_and_calibrated_physics(front_95cm_task: TankDeflashTask) -> None:
    """Scene must preserve 95.0 cm table height, omit south stops, and bake Real2Sim friction/pads."""
    t = front_95cm_task
    m = t.model
    geom_names = {m.geom(gi).name or "" for gi in range(m.ngeom)}
    assert "table_south_stop_l" not in geom_names
    assert "table_south_stop_r" not in geom_names

    tbl_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    flr_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert tbl_gid >= 0 and flr_gid >= 0
    table_h = float(m.geom_pos[tbl_gid, 2] + m.geom_size[tbl_gid, 2] - m.geom_pos[flr_gid, 2])
    assert abs(table_h - 0.95) < 1e-4, f"Expected 0.950 m table height, got {table_h:.4f} m"
    table_w_x = float(2.0 * m.geom_size[tbl_gid, 0])
    table_l_y = float(2.0 * m.geom_size[tbl_gid, 1])
    assert abs(table_w_x - 1.00) < 1e-4, f"Expected 1.00 m table width (X), got {table_w_x:.4f} m"
    assert abs(table_l_y - 1.80) < 1e-4, f"Expected 1.80 m table length (Y), got {table_l_y:.4f} m"

    t.reset(seed=0, randomize=False)
    assert abs(float(m.geom_friction[tbl_gid, 0]) - 0.1393) < 1e-3
    assert math.isclose(math.degrees(t.base_yaw()), 90.0, abs_tol=0.5)
    # Default standing pose must stay safely outside table edge y=-0.82 (chassis radius 0.342m + >=5cm margin).
    assert float(t.base_xy()[1]) <= -0.82 - 0.342 - 0.05 + 1e-3
    assert t.is_lpg300_latest is True

    # Verify silicone pad friction & compliance overrides are applied while inner teeth remain crisp.
    pad_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_side_palm_pad_col")
    assert pad_gid >= 0
    assert abs(float(m.geom_friction[pad_gid, 0]) - 0.4706) < 2e-3
    assert abs(float(m.geom_solref[pad_gid, 0]) - 0.018) < 1e-3

    # Verify zero initial collisions and zero broken seams.
    assert t.metrics.broken == 0
    assert t.metrics.robot_table_contacts == 0
    assert t.metrics.non_hand_tank_contacts == 0


def test_legacy_latest_scene_defaults_preserved() -> None:
    """Adding initial_base_se2/default_table_friction must not change legacy lpg300_latest defaults."""
    with TankDeflashTask(TaskConfig(gripper_mode="lpg300_latest")) as task:
        task.reset(seed=0, randomize=False)
        assert np.allclose(task.base_xy(), [0.0, 0.0], atol=1e-3)
        assert abs(math.degrees(task.base_yaw())) < 0.5
        tbl_gid = mujoco.mj_name2id(task.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        assert abs(float(task.model.geom_friction[tbl_gid, 0]) - 0.30) < 1e-4


def test_front_pull_controller_aligns_offset_rotated_tank() -> None:
    """Fixed-base front pullback must pull and align an offset+rotated tank safely into target box."""
    base_se2 = (0.90, -1.06, math.pi / 2.0)
    with TankDeflashTask(
        TaskConfig(gripper_mode="lpg300_95cm_front", initial_base_se2=base_se2)
    ) as task:
        task.reset(seed=0, randomize=False, tank_pose=(0.95, -0.10, math.radians(16.0)))
        ctrl = FrontPullController(task)
        tbox = FrontTargetBox(x_center=base_se2[0])
        res = ctrl.run(target_box=tbox)
        assert res.success, f"Expected front pullback success, got {res}"
        assert res.broken_seams == 0
        assert res.robot_table_contacts == 0
        assert res.non_hand_tank_contacts == 0
        assert res.non_pad_metal_tank_contacts == 0
        assert res.peak_single_arm_force_n <= 75.0
        assert res.max_tank_tilt_deg <= 3.0
        # Base must remain strictly locked at initial_base_se2.
        assert np.allclose(task.base_xy(), base_se2[:2], atol=5e-3)
        assert abs(math.degrees(task.base_yaw() - base_se2[2])) < 1.0


def test_front_pull_controller_long_flash_deep_tank() -> None:
    """Deep tank beyond sidewall reach must be pulled in via neg_y long flash from a safe no-collision stance."""
    # 10 cm chassis standoff outside y=-0.82 (center at -1.262 m) with upright forward-lean torso (6.0 cm full-body clearance).
    base_se2 = (0.90, -1.262, math.pi / 2.0)
    torso_q = (-1.00, 0.75, 0.25)
    with TankDeflashTask(
        TaskConfig(
            gripper_mode="lpg300_95cm_front",
            initial_base_se2=base_se2,
            torso_work_q=torso_q,
        )
    ) as task:
        task.home_q = {
            "L": np.array([1.40, -1.40, -0.30, -1.00, -1.10, 0.0, 0.0]),
            "R": np.array([-1.40, -1.40, 0.30, -1.00, 1.10, 0.0, 0.0]),
        }
        task.reset(seed=0, randomize=False, tank_pose=(0.90, 0.06, 0.0))
        ctrl = FrontPullController(task)
        tbox = FrontTargetBox(x_center=base_se2[0])
        res = ctrl.run(target_box=tbox)
        assert res.success, f"Expected safe-standoff long-flash + sidewall pullback success, got {res}"
        assert any(m.startswith("flash_pull_") for m in res.modes_used), (
            f"Expected neg_y long-flash pull mode to be used, got {res.modes_used}"
        )
        assert res.broken_seams == 0
        assert res.robot_table_contacts == 0
        assert res.non_hand_tank_contacts == 0
        assert res.non_pad_metal_tank_contacts == 0
        assert res.peak_single_arm_force_n <= 75.0
        assert res.max_tank_tilt_deg <= 3.0
        assert np.allclose(task.base_xy(), base_se2[:2], atol=5e-3)
        assert abs(math.degrees(task.base_yaw() - base_se2[2])) < 1.0
