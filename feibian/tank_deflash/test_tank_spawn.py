# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, TaskConfig
from feibian.tank_deflash.tank_spawn import (
    Rect2D,
    TankSpawnMode,
    TankSpawnSpec,
    is_table_pose_valid,
    sample_tank_pose,
)


@pytest.fixture(scope="module")
def latest_task():
    with TankDeflashTask(TaskConfig(gripper_mode="lpg300_latest")) as task:
        yield task


def _tank_tilt_deg(task: TankDeflashTask) -> float:
    R = task.data.xmat[task.tank_body].reshape(3, 3)
    return float(math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))))


def _tank_forbidden_contacts(task: TankDeflashTask) -> list[tuple[str, str]]:
    m, d = task.model, task.data
    hits: list[tuple[str, str]] = []
    for i in range(int(d.ncon)):
        c = d.contact[i]
        if float(c.dist) > 1e-4:
            continue
        b1 = int(m.geom_bodyid[c.geom1])
        b2 = int(m.geom_bodyid[c.geom2])
        if b1 != task.tank_body and b2 != task.tank_body:
            continue
        other_g = c.geom2 if b1 == task.tank_body else c.geom1
        other_b = b2 if b1 == task.tank_body else b1
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other_g) or f"g{other_g}"
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other_b) or f"b{other_b}"
        if gname in ("table_top", "floor") or gname.startswith("chute_floor"):
            continue
        if bname.startswith(("flash_", "clip_", "bolster")):
            continue
        hits.append((bname, gname))
    return hits


def _tank_contour_world_xy(task: TankDeflashTask) -> np.ndarray:
    R = task.data.xmat[task.tank_body].reshape(3, 3)
    p = task.data.xpos[task.tank_body]
    local = task.spawn_geometry.tank_contour_xy
    pts3 = np.column_stack([local, np.zeros(len(local), dtype=np.float64)])
    world3 = p + pts3 @ R.T
    return world3[:, :2]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "invalid_mode"},
        {"x_range": (1.2, 0.5)},
        {"y_range": (0.3, -0.3)},
        {"yaw_range_deg": (90.0, -90.0)},
        {"chute_dx_range_m": (0.2, -0.2)},
        {"chute_ds_range_m": (0.1, -0.1)},
        {"chute_dyaw_range_deg": (15.0, -15.0)},
        {"table_margin_m": -0.01},
        {"obstacle_clearance_m": -0.005},
        {"flash_obstacle_clearance_m": -0.001},
        {"max_attempts": 0},
        {"max_attempts": -5},
        {"x_range": (float("nan"), 1.0)},
    ],
)
def test_spawn_spec_rejects_invalid_inputs(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        TankSpawnSpec(**kwargs)


def test_determinism_and_workbench_spread(latest_task: TankDeflashTask) -> None:
    geom = latest_task.spawn_geometry
    spec = TankSpawnSpec(mode=TankSpawnMode.TABLE_RANDOM)

    p_a = sample_tank_pose(geom, spec, np.random.default_rng(42))
    p_b = sample_tank_pose(geom, spec, np.random.default_rng(42))
    assert np.array_equal(p_a.pos, p_b.pos)
    assert np.array_equal(p_a.quat, p_b.quat)
    assert p_a.yaw_rad == p_b.yaw_rad
    assert p_a.attempts == p_b.attempts

    samples = [
        sample_tank_pose(geom, spec, np.random.default_rng(seed))
        for seed in range(24)
    ]
    xs = [float(s.pos[0]) for s in samples]
    ys = [float(s.pos[1]) for s in samples]
    yaws_deg = [float(math.degrees(s.yaw_rad)) for s in samples]

    assert len({(round(x, 4), round(y, 4), round(w, 2)) for x, y, w in zip(xs, ys, yaws_deg)}) == 24
    assert max(xs) - min(xs) > 0.20
    assert max(ys) - min(ys) > 0.30
    assert max(yaws_deg) - min(yaws_deg) > 180.0


def test_table_random_physics_validity_20_seeds(latest_task: TankDeflashTask) -> None:
    spec = TankSpawnSpec(mode=TankSpawnMode.TABLE_RANDOM)
    table_rect: Rect2D = latest_task.spawn_geometry.table_rect

    for seed in range(20):
        m = latest_task.reset(seed=seed, randomize=False, tank_spawn=spec)
        latest_task.step()
        assert m.spawn_mode == TankSpawnMode.TABLE_RANDOM.value
        assert latest_task.metrics.broken == 0, f"seed {seed} broke seams during settle"
        tilt = _tank_tilt_deg(latest_task)
        assert tilt < 1.5, f"seed {seed} tilted {tilt:.2f} deg"
        assert latest_task.metrics.max_tank_tilt_deg < 1.5, (
            f"seed {seed} max_tank_tilt_deg={latest_task.metrics.max_tank_tilt_deg:.2f}"
        )
        bad_contacts = _tank_forbidden_contacts(latest_task)
        assert not bad_contacts, f"seed {seed} hit forbidden contacts: {bad_contacts}"
        contour_world = _tank_contour_world_xy(latest_task)
        assert table_rect.contains_points(contour_world), (
            f"seed {seed} settled tank contour outside table_top"
        )


def test_custom_subranges_and_impossible_range(latest_task: TankDeflashTask) -> None:
    sub_spec = TankSpawnSpec(
        mode=TankSpawnMode.TABLE_RANDOM,
        x_range=(0.76, 1.04),
        y_range=(-0.42, 0.18),
        yaw_range_deg=(-30.0, 30.0),
    )
    for seed in range(10):
        sp = sample_tank_pose(
            latest_task.spawn_geometry, sub_spec, np.random.default_rng(seed)
        )
        assert 0.76 <= float(sp.pos[0]) <= 1.04
        assert -0.42 <= float(sp.pos[1]) <= 0.18
        assert -30.0 <= math.degrees(sp.yaw_rad) <= 30.0
        assert is_table_pose_valid(
            latest_task.spawn_geometry, float(sp.pos[0]), float(sp.pos[1]), sp.yaw_rad, sub_spec
        )

    impossible_box = TankSpawnSpec(
        mode=TankSpawnMode.TABLE_RANDOM,
        x_range=(0.0, 0.2),
        y_range=(-0.1, 0.1),
    )
    with pytest.raises(RuntimeError):
        sample_tank_pose(
            latest_task.spawn_geometry, impossible_box, np.random.default_rng(0)
        )

    impossible_stop = TankSpawnSpec(
        mode=TankSpawnMode.TABLE_RANDOM,
        x_range=(0.55, 0.65),
        y_range=(-0.79, -0.77),
        max_attempts=16,
    )
    with pytest.raises(RuntimeError):
        sample_tank_pose(
            latest_task.spawn_geometry, impossible_stop, np.random.default_rng(0)
        )


def test_explicit_tank_pose(latest_task: TankDeflashTask) -> None:
    target = (0.98, 0.08, math.radians(-75.0))
    m = latest_task.reset(seed=0, randomize=False, tank_pose=target)
    sp = latest_task.last_spawn_pose
    assert sp is not None
    assert sp.mode == TankSpawnMode.FIXED
    assert np.allclose(sp.pos[:2], [target[0], target[1]], atol=1e-6)
    assert math.isclose(sp.yaw_rad, target[2], abs_tol=1e-6)
    assert np.allclose(m.initial_tank_xy, [0.98, 0.08], atol=1e-3)
    assert math.isclose(m.initial_tank_yaw_deg, -75.0, abs_tol=0.1)
    assert np.linalg.norm(latest_task.data.xpos[latest_task.tank_body][:2] - np.array([0.98, 0.08])) < 0.02
    assert latest_task.metrics.broken == 0

    pose_obj = SimpleNamespace(x=0.95, y=-0.05, yaw=math.radians(-100.0))
    latest_task.reset(seed=0, randomize=False, tank_pose=pose_obj)
    assert latest_task.last_spawn_pose is not None
    assert np.allclose(latest_task.last_spawn_pose.pos[:2], [0.95, -0.05], atol=1e-6)
    assert math.isclose(latest_task.last_spawn_pose.yaw_rad, math.radians(-100.0), abs_tol=1e-6)


def test_chute_random_slide_6_seeds(latest_task: TankDeflashTask) -> None:
    spec = TankSpawnSpec(mode=TankSpawnMode.CHUTE_RANDOM)
    table_z = float(latest_task.layout["table_height"])
    chute_join_y = float(latest_task.layout["chute"]["join_y"])
    landing_poses: list[tuple[float, float, float]] = []

    for seed in range(6):
        latest_task.reset(seed=seed, randomize=False, tank_spawn=spec)
        assert latest_task.metrics.spawn_mode == TankSpawnMode.CHUTE_RANDOM.value
        assert latest_task.metrics.broken == 0, f"chute seed {seed} broke seams on spawn"
        bad_spawn_contacts = _tank_forbidden_contacts(latest_task)
        assert not bad_spawn_contacts, f"chute seed {seed} hit chute rail on spawn: {bad_spawn_contacts}"
        slide = latest_task.wait_for_tank_slide_down()
        latest_task.step()
        assert slide["broken_during_slide"] <= 1, f"chute seed {seed} broke {slide['broken_during_slide']} seams"
        pos = latest_task.data.xpos[latest_task.tank_body]
        assert float(pos[1]) < chute_join_y, f"chute seed {seed} did not reach table: y={pos[1]}"
        assert float(pos[2]) < table_z + 0.05, f"chute seed {seed} did not land flat: z={pos[2]}"
        tilt = _tank_tilt_deg(latest_task)
        assert tilt < 2.0, f"chute seed {seed} landed tilted {tilt:.2f} deg"
        assert latest_task.metrics.max_tank_tilt_deg < 2.0
        landing_poses.append((round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(slide["final_yaw_deg"]), 1)))

    assert len(set(landing_poses)) >= 4, f"chute landings were not distinct: {landing_poses}"


def test_save_and_load_state_preserves_spawn_metadata(latest_task: TankDeflashTask) -> None:
    spec = TankSpawnSpec(mode=TankSpawnMode.TABLE_RANDOM)
    latest_task.reset(seed=7, randomize=False, tank_spawn=spec)
    saved_sp = latest_task.last_spawn_pose
    assert saved_sp is not None
    saved_mode = latest_task.metrics.spawn_mode
    saved_xy = list(latest_task.metrics.initial_tank_xy)
    saved_yaw = float(latest_task.metrics.initial_tank_yaw_deg)
    snap = latest_task.save_state()

    latest_task.reset(seed=13, randomize=False, tank_spawn=spec)
    assert latest_task.last_spawn_pose is not None
    assert not np.allclose(latest_task.last_spawn_pose.pos, saved_sp.pos)

    latest_task.load_state(snap)
    assert latest_task.last_spawn_pose is not None
    assert np.array_equal(latest_task.last_spawn_pose.pos, saved_sp.pos)
    assert np.array_equal(latest_task.last_spawn_pose.quat, saved_sp.quat)
    assert latest_task.last_spawn_pose.mode == saved_sp.mode
    assert latest_task.last_spawn_pose.attempts == saved_sp.attempts
    assert latest_task.metrics.spawn_mode == saved_mode
    assert latest_task.metrics.initial_tank_xy == saved_xy
    assert latest_task.metrics.initial_tank_yaw_deg == saved_yaw

    legacy_snap = latest_task.save_state()
    legacy_snap["task"].pop("last_spawn_pose", None)
    latest_task.load_state(legacy_snap)
    assert latest_task.last_spawn_pose is None


def test_legacy_fixed_reset_backward_compatibility(latest_task: TankDeflashTask) -> None:
    m = latest_task.reset(seed=0, randomize=False, from_chute=False)
    assert m.spawn_mode == TankSpawnMode.FIXED.value
    assert np.allclose(latest_task.episode_tank_xy, latest_task.tank_pose0[:2], atol=1e-6)
    assert math.isclose(math.degrees(latest_task.episode_yaw0), -90.0, abs_tol=1e-3)
    assert np.allclose(latest_task.data.xpos[latest_task.tank_body][:2], latest_task.tank_pose0[:2], atol=5e-3)
    assert math.isclose(math.degrees(latest_task.tank_yaw()), -90.0, abs_tol=0.5)
    assert latest_task.metrics.broken == 0


def test_mit_reception_detects_torso_impact_before_fracture() -> None:
    """An intact sheet hitting the lifter cannot qualify as a clean arrival."""
    from dataclasses import replace

    from feibian.tank_deflash import station_benchmark as bench
    from feibian.tank_deflash.traj_schema import SkillId

    cfg = replace(
        bench.config("south", "warm"),
        skill=SkillId.ALIGN_SOUTH_FIXED,
        timed_peel=False,
        spawn_mode=TankSpawnMode.CHUTE_RANDOM,
    )
    with bench.TankDeflashTask(
        bench.collector._collection_task_config(cfg, None)
    ) as task:
        bench.collector.prepare_station_episode(
            task,
            bench.SafeMotionController(task),
            cfg,
            7720115,
            "warm",
            np.random.default_rng(7720115),
        )
        assert "non_hand" in task.metrics.first_failures_s
        assert not task.arrival["accepted"]
        assert task.arrival["chute_peak_tilt_deg"] > 40
        assert task.arrival["table_peak_tilt_deg"] > 3
        assert "tilt" in task.safety_failures()
        assert task.metrics.first_failures_s["tilt"] >= task.arrival["table_start_s"]
