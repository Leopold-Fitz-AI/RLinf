# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Initial table alignment from the west stand while both sheets are attached."""

from __future__ import annotations

import argparse
import hashlib
import math
import pickle
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, get_args

import mujoco
import numpy as np

from feibian.tank_deflash import fixed_base_deflash_controller as fixed
from feibian.tank_deflash import se2_skill_collector as collector
from feibian.tank_deflash.pose_solver import TankPoseSE2, wrap_angle_deg
from feibian.tank_deflash.real2sim.vla_contract import sanitize_and_clip_action
from feibian.tank_deflash.safe_motion import SafeMotionController
from feibian.tank_deflash.se2_skill_collector import StepTapeRecorder
from feibian.tank_deflash.stage_bench import UnsafeStage
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, tool_rot
from feibian.tank_deflash.tank_spawn import is_table_pose_valid
from feibian.tank_deflash.traj_schema import (
    SCHEMA_VERSION,
    SkillId,
    TapeMetadata,
    write_physics_tape_h5,
)

DrawMode = Literal["equal", "differential", "arc", "feedback"]
_BASE = fixed.FixedBaseDeflashConfig.west_base_se2
_SIDES = {"L": "pos_y", "R": "neg_y"}
_PHASES = (
    "clearance",
    "approach",
    "insert",
    "grasp",
    "draw",
    "open",
    "withdraw",
    "home",
)


class _DrawAudit(fixed.CorrectionAudit):
    """Apply the same no-touch and intact-seam conditions to expert and replay."""

    def __init__(self, task: TankDeflashTask) -> None:
        self.start_event = len(task.stage_events)
        super().__init__(
            task,
            fixed.PeelSubstepAudit(
                "neg_y", task.stage_events, event_start=self.start_event
            ),
        )
        if task.locked_base != _BASE or task.held_action is not None:
            raise UnsafeStage("expected_west_table_start")
        if task.arrival is not None or task._active_front_press is not None:
            raise UnsafeStage("expected_unbraced_table_start")
        self.max_xy_excursion = 0.0
        self.max_yaw_excursion = 0.0
        self.fixed_axes = [
            *task.base_act,
            task.base_yaw_act,
            task.waist_act,
            *task.lifter_act,
        ]
        self.commands = task.data.ctrl[self.fixed_axes].copy()
        self.robot = np.array(sorted(task.robot_all_geom_ids))
        self.tank = np.array(sorted(task.tank_geom_ids))
        radii = task.model.geom_rbound
        self.radii = radii[self.robot, None] + radii[self.tank]
        self.gap = 1.0
        self.base_drift = 0.0
        self.draw_steps = 0
        self.min_grip = dict.fromkeys(_SIDES, math.inf)
        self.min_bite = dict.fromkeys(_SIDES, math.inf)

    def observe(self, task: TankDeflashTask, loads: dict[str, float]) -> None:
        super().observe(task, loads)
        pose = TankPoseSE2.from_task(task)
        self.max_xy_excursion = max(
            self.max_xy_excursion,
            math.hypot(pose.x - self.initial.x, pose.y - self.initial.y),
        )
        self.max_yaw_excursion = max(
            self.max_yaw_excursion,
            abs(wrap_angle_deg(pose.yaw_deg - self.initial.yaw_deg)),
        )
        if not np.array_equal(task.data.ctrl[self.fixed_axes], self.commands):
            raise UnsafeStage("moving_stand_or_torso")
        for contact in task.data.contact:
            a, b = contact.geom
            if (a in task.robot_all_geom_ids and b in task.tank_geom_ids) or (
                b in task.robot_all_geom_ids and a in task.tank_geom_ids
            ):
                raise UnsafeStage("robot_tank_contact")
        # Bounding spheres prune pairs, never substitute for the actual surface gap.
        xyz = task.data.geom_xpos
        delta = xyz[self.robot, None] - xyz[self.tank]
        near = np.einsum("ijk,ijk->ij", delta, delta) < (self.radii + self.gap) ** 2
        for i, j in np.argwhere(near):
            self.gap = min(
                self.gap,
                mujoco.mj_geomDistance(
                    task.model, task.data, self.robot[i], self.tank[j], self.gap, None
                ),
            )
        if not self.gap > 0:
            raise UnsafeStage("robot_tank_overlap")
        self.base_drift = max(
            self.base_drift, float(np.linalg.norm(task.base_xy() - _BASE[:2]))
        )
        if self.peak_delta > 0:
            raise UnsafeStage("draw_seam_damage")
        if len(task.stage_events) <= self.start_event:
            raise UnsafeStage("missing_draw_phase")
        if task.stage_events[-1]["stage"] == "draw":
            self.draw_steps += 1
            for arm, side in _SIDES.items():
                both, force = task._last_clamp_map[arm, side]
                if not both or not force >= 25:
                    raise UnsafeStage(f"lost_flash_{arm}")
                self.min_grip[arm] = min(self.min_grip[arm], float(force))
                if self.draw_steps % 20 == 1:
                    _, depth = fixed.measure_bite(task, arm, side)
                    if not depth >= 0.004:
                        raise UnsafeStage(f"shallow_flash_{arm}")
                    self.min_bite[arm] = min(self.min_bite[arm], float(depth))

    def finish(self, task: TankDeflashTask) -> dict[str, Any]:
        events = task.stage_events[self.start_event :]
        if tuple(e["stage"] for e in events) != _PHASES or not self.draw_steps:
            raise UnsafeStage("incomplete_flash_draw")
        return {
            **super().finish(task),
            "robot_tank_contacts": 0,
            "min_robot_tank_gap_m": self.gap,
            "max_base_drift_m": self.base_drift,
            "max_xy_excursion_m": self.max_xy_excursion,
            "max_yaw_excursion_deg": self.max_yaw_excursion,
            "draw_substeps": self.draw_steps,
            "min_grip_n": self.min_grip,
            "min_bite_m": self.min_bite,
        }


def _approach(
    task: TankDeflashTask, safe: SafeMotionController, grasp: int
) -> np.ndarray:
    # The second right-elbow branch grazes the lip from below at full extension.
    plans = []
    steep = TankPoseSE2.from_task(task).yaw_deg > 20.5
    right = (
        ((2, -33, 0.001), (1, -15, 0.004), (2, -35, 0.004))
        if steep
        else ((2, -19, 0.004), (2, -15, 0.004), (2, -25, 0.004))
    )
    for arm, col, yaw, depth, up in (("L", 5, -25, 0.015, 1), ("R", *right[grasp], -1)):
        side = _SIDES[arm]
        lip = task.flex_vertices_world(side).reshape(
            -1, task.flex_sides[side]["nu"], 3
        )[-1, col]
        angle = math.radians(yaw)
        rot = tool_rot([math.cos(angle), math.sin(angle), 0], [0, 0, up])
        tip = lip + depth * rot[:, 2] + [0, 0, 0.003]
        pre = tip - 0.098 * rot[:, 2] + [0, 0, 0.002]
        seed = (
            task.arm_target(arm)
            if arm == "L"
            else np.array([-1, -0.4, 1.15, -0.6, 1.65, 0.2, 0.2])
        )
        jaw, e1 = safe.solve_ik_current_se2(
            arm, tip, rot, seed, iters=66, rot_weight=0.26
        )
        near, e2 = safe.solve_ik_current_se2(
            arm, pre, rot, jaw, iters=90, rot_weight=0.25
        )
        high, e3 = safe.solve_ik_current_se2(
            arm,
            pre + ([0.03, 0, 0.12] if arm == "L" else [0, 0, 0.18]),
            rot,
            near,
            iters=90,
            rot_weight=0.14,
        )
        if not max(e1, e2, e3) <= 0.008:
            raise UnsafeStage(f"unreachable_flash_{arm}")
        plans.append((high, near, jaw))
    return np.stack(plans, axis=1)


def _tcp(
    task: TankDeflashTask, safe: SafeMotionController, arm: str, q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    safe._set_scratch(side=arm, q_arm=q)
    site = task.tcp_site[arm]
    return safe._scratch.site_xpos[site].copy(), safe._scratch.site_xmat[site].reshape(
        3, 3
    ).copy()


def _draw(
    task: TankDeflashTask, safe: SafeMotionController, mode: DrawMode, grasp: int
) -> None:
    opened = np.full(2, task.finger_open)

    def step(q: np.ndarray, grip: np.ndarray) -> None:
        for j, arm in enumerate(_SIDES):
            task.set_arm(arm, q[j])
            task.set_gripper(arm, grip[j], slam_guard=False)
        for _ in range(2):
            task.step(10)
            failures = task.metrics.first_failures_s or task.safety_failures()
            if failures:
                raise UnsafeStage(next(iter(failures)))

    def move(goal: np.ndarray, ticks: int, settle: int = 0) -> None:
        start = np.array([task.arm_target(arm) for arm in _SIDES])
        for i in range(ticks + settle):
            step(start + (goal - start) * fixed._q5(min(1, (i + 1) / ticks)), opened)

    high, near, jaw = _approach(task, safe, grasp)
    task.mark_stage("clearance", 3)
    move(high, 46, 1)
    task.mark_stage("approach", 3)
    move(near, 20, 4)
    task.mark_stage("insert", 3)
    move(jaw, 17, 5)
    task.mark_stage("grasp", 3)
    grip = np.full(2, -0.004)
    for i in range(24):
        step(jaw, opened + (grip - opened) * fixed._q5(min(1, (i + 1) / 16)))
    for arm, side in _SIDES.items():
        both, force, *_ = task.flash_clamp_detail(arm, side)
        if not (
            both and force >= 25 and fixed.measure_bite(task, arm, side)[1] >= 0.004
        ):
            raise UnsafeStage(f"missing_grasp_{arm}")

    pose = TankPoseSE2.from_task(task)
    box = fixed.south_alignment_box()
    displacement = np.array(box.errors(pose))
    task.mark_stage(
        "draw", 3, mode=mode, grasp=grasp, start=[pose.x, pose.y, pose.yaw_deg]
    )
    q = jaw.copy()
    origins = [_tcp(task, safe, arm, q[j]) for j, arm in enumerate(_SIDES)]
    # Coordinates are world X and Y in metres and a wrapped yaw error in degrees.
    correction = np.zeros(3)
    rate = np.array([0.008, 0.008, 0.8])
    limit = np.array([0.012, 0.012, 1.1])
    for i in range(52):
        u = fixed._q5(min(1, (i + 1) / 42))
        if mode == "feedback":
            # Compare with the delayed reference so actuator lag is not integrated as slip.
            delayed = fixed._q5(min(1, max(0, (i - 4) / 42)))
            residual = (
                np.array(box.errors(TankPoseSE2.from_task(task)))
                - (1 - delayed) * displacement
            )
            correction = np.clip(
                correction + 0.08 * np.clip(residual, -rate, rate), -limit, limit
            )
        dx, dy, turn = u * displacement + correction
        theta = math.radians(turn)
        co, si = math.cos(theta), math.sin(theta)
        rotation = np.array([[co, -si], [si, co]])
        for j, (arm, side) in enumerate(_SIDES.items()):
            p, rot = origins[j]
            if mode in ("equal", "differential"):
                trim = (
                    -0.0015 + 0.0055 * (14.42 - pose.yaw_deg)
                    if mode == "differential"
                    else 0.0
                )
                delta = np.array([dx, dy]) + u * np.array(
                    [-0.009 + (2 * j - 1) * trim, -0.014]
                )
            else:
                radius = p[:2] - pose.xy
                delta = np.array([dx, dy]) + rotation @ radius - radius
            target = p + np.r_[delta, 0.0]
            q[j], _ = safe.solve_ik_current_se2(
                arm, target, rot, q[j], iters=14, rot_weight=0.20
            )
            grip[j] = fixed._reg_gripper_peel(
                task, arm, side, grip[j], lo_fn=120, hi_fn=165
            )
        step(q, grip)

    task.mark_stage("open", 3)
    right, _ = _tcp(task, safe, "R", q[1])
    offset = np.zeros(3)
    # Clear the flank pad on clockwise turns and unload the hook after a push.
    if displacement[2] < -5:
        offset[0] = -0.012
    elif displacement[0] > 0.008 or displacement[1] > 0.012:
        offset = np.array([0.006, -0.008, -0.008])
    for i in range(19):
        if np.any(offset) and i >= 7:
            back = fixed._q5((i - 6) / 13)
            q[1], _ = safe.solve_ik_current_se2(
                "R",
                right + offset * back,
                origins[1][1],
                q[1],
                iters=14,
                rot_weight=0.20,
            )
        step(q, grip + (opened - grip) * fixed._q5(min(1, (i + 1) / 16)))
    task.mark_stage("withdraw", 3)
    for j, arm in enumerate(_SIDES):
        p, _ = _tcp(task, safe, arm, q[j])
        rot = origins[j][1]
        q[j], _ = safe.solve_ik_current_se2(
            arm, p - 0.091 * rot[:, 2], rot, q[j], iters=80, rot_weight=0.15
        )
    move(q, 20)
    move(high, 23)
    task.mark_stage("home", 3)
    move(np.array([task.home_q[arm] for arm in _SIDES]), 48, 8)


def _replay_commands(
    task: TankDeflashTask,
    raw: dict[str, np.ndarray],
    events: list[dict[str, Any]],
) -> dict[str, float]:
    """Replay only the 25 Hz action stream after a fresh reset and wrist tare.

    The caller owns the contact observer and the terminal pose audit. Events
    must belong to this correction and include their original simulation times.
    """
    if task.action_tick is not None or task.held_action is not None or not task.mit:
        raise UnsafeStage("expected_unlatched_mit_replay")
    actions, targets = raw["policy_action"], raw["target"]
    n = len(actions)
    if (
        tuple(e["stage"] for e in events) != _PHASES
        or not n
        or n % 20
        or actions.shape != (n, 16)
        or targets.shape != actions.shape
        or raw["dq_target"].shape != (n, 14)
        or np.any(raw["dq_target"])
        or task.model.opt.timestep != 0.002
        or not np.array_equal(raw["step_lengths"], np.full(n // 10, 10))
        or not np.array_equal(actions, np.repeat(actions[::20], 20, axis=0))
        or not np.array_equal(targets, np.repeat(targets[::20], 20, axis=0))
        or any(not np.isfinite(v).all() for v in raw.values())
    ):
        raise UnsafeStage("invalid_correction_tape")

    pending = iter(events)
    event = next(pending, None)
    previous = task.data.qpos[task.mit.b.arm_qadr]
    with StepTapeRecorder(task) as rec:
        for k in range(0, n + 1, 10):
            while event is not None and event["time_s"] == task.data.time:
                fields = {
                    a: b for a, b in event.items() if a not in ("time_s", "stage")
                }
                task.mark_stage(event["stage"], 3, **fields)
                event = next(pending, None)
            if k == n:
                break
            if k % 20 == 0:
                cmd = sanitize_and_clip_action(targets[k], previous)
                if not np.array_equal(actions[k], cmd):
                    raise UnsafeStage(f"invalid_command_at_{k}")
                previous = actions[k, :14]
            task.apply_policy_action(actions[k], 10)
            if task.metrics.first_failures_s or task.safety_failures():
                raise UnsafeStage("correction_replay_safety_failure")
    if event is not None or not np.array_equal(rec._steps, raw["step_lengths"]):
        raise UnsafeStage("correction_replay_clock")

    delta = {}
    for key, samples in rec._raw.items():
        # Expert targets precede policy clipping. Compare the executed dynamics.
        if key in ("target", "dq_target"):
            continue
        if not np.array_equal(samples, raw[key]):
            raise UnsafeStage(f"correction_replay_mismatch_{key}")
        delta[key] = 0.0
    return delta


def align_by_flash(
    task: TankDeflashTask,
    safe: SafeMotionController,
    *,
    mode: DrawMode = "feedback",
    grasp: int = 0,
) -> dict[str, Any]:
    """Pull both attached sheets from the locked west stand into the south window.

    Entry requires a tared table episode with both arms in compact ready pose.
    A failed attempt raises UnsafeStage and must not be followed by a peel.
    """
    if grasp not in range(3):
        raise ValueError(f"Expected grasp index 0, 1 or 2, got {grasp}")
    if mode not in get_args(DrawMode):
        raise ValueError(f"Unknown draw mode {mode}")
    audit = _DrawAudit(task)
    previous = task.post_step_observer
    task.post_step_observer = audit.observe
    task.action_tick = 0
    try:
        _draw(task, safe, mode, grasp)
        return audit.finish(task)
    finally:
        task.post_step_observer = previous
        task.action_tick = None
        task.held_action = None


def collect_flash_alignment(
    out_dir: Path,
    seed: int,
    thermal: str = "warm",
    *,
    initial: TankPoseSE2 | None = None,
    mode: DrawMode = "feedback",
    grasp: int = 0,
) -> dict[str, Any]:
    """Verify one motion from a fresh reset, optionally at an explicit table pose.

    Fixed probes report their eligibility for random placement separately. Each
    grasp is a full independent attempt. No regrasp occurs inside a trajectory.
    """
    cfg = replace(
        collector.TablePoseRanges().south_config(thermal), south_base_se2=_BASE
    )
    if initial is not None:
        if not np.isfinite([initial.x, initial.y, initial.yaw]).all():
            raise ValueError("Expected a finite explicit table pose")
        cfg = replace(
            cfg,
            tank_x_range_m=(initial.x,) * 2,
            tank_y_range_m=(initial.y,) * 2,
            tank_yaw_range_deg=(initial.yaw_deg,) * 2,
        )
    task_cfg = collector._collection_task_config(cfg, None)
    out_dir.mkdir(parents=True, exist_ok=False)
    versions = collector.collection_versions(cfg)
    versions["flash_alignment"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    result = {
        "seed": seed,
        "thermal": thermal,
        "base": _BASE,
        "mode": mode,
        "grasp": grasp,
        "versions": versions,
        "passed": False,
    }
    with TankDeflashTask(task_cfg) as task:
        safe = SafeMotionController(task)
        _, spawn = collector.prepare_random_table_pair(task, safe, cfg, seed, thermal)
        task.tare_wrists()
        result["spawn"] = spawn
        result["entry"] = [
            *TankPoseSE2.from_task(task).xy,
            TankPoseSE2.from_task(task).yaw_deg,
        ]
        result["random_placement_valid"] = bool(
            is_table_pose_valid(
                task.spawn_geometry,
                *spawn["pose"][:2],
                math.radians(spawn["pose"][2]),
                collector._build_spawn_spec(cfg),
            )
        )
        state = pickle.dumps(task.save_state())
        start_event = len(task.stage_events)
        try:
            with StepTapeRecorder(task) as rec:
                report = align_by_flash(task, safe, mode=mode, grasp=grasp)
        except UnsafeStage as exc:
            result.update(
                failure=str(exc),
                failure_pose=[
                    *TankPoseSE2.from_task(task).xy,
                    TankPoseSE2.from_task(task).yaw_deg,
                ],
                time_s=task.data.time,
                events=task.stage_events[start_event:],
            )
            collector._atomic_write_json(out_dir / "result.json", result)
            return result
        events = task.stage_events[start_event:]
        metrics = collector._snapshot_metrics_dict(
            task,
            {
                "alignment": report,
                "events": events,
                "versions": versions,
                "random_placement_valid": result["random_placement_valid"],
            },
        )
        meta = TapeMetadata(
            SCHEMA_VERSION,
            seed,
            cfg.gripper_mode,
            SkillId.ALIGN_SOUTH_FIXED.value,
            "fixed" if initial is not None else "table_random",
            thermal,
            task.cfg.adhesion_level,
            "both",
            "both",
            "west",
            tuple(report["entry"][:2]),
            report["entry"][2],
            True,
            "",
            False,
            metrics,
        )
        result.update(alignment=report, events=events)
        tape = rec.to_tape(meta, state)
    with TankDeflashTask(task_cfg) as replay:
        collector.prepare_random_table_pair(
            replay, SafeMotionController(replay), cfg, seed, thermal
        )
        replay.tare_wrists()
        try:
            audit = _DrawAudit(replay)
            replay.post_step_observer = audit.observe
            result["max_abs_error"] = _replay_commands(
                replay, tape.raw, tape.meta.metrics["events"]
            )
            result["replay"] = audit.finish(replay)
            if result["replay"] != report:
                raise UnsafeStage("different_draw_outcome")
            write_physics_tape_h5(out_dir / "alignment.h5", tape)
            result["passed"] = True
        except UnsafeStage as exc:
            result["failure"] = str(exc)
        finally:
            replay.post_step_observer = None
    collector._atomic_write_json(out_dir / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--thermal", choices=("warm", "cooled"), default="warm")
    parser.add_argument("--mode", choices=get_args(DrawMode), default="feedback")
    parser.add_argument("--grasp", type=int, choices=range(3), default=0)
    parser.add_argument(
        "--pose", nargs=3, metavar=("X_M", "Y_M", "YAW_DEG"), type=float
    )
    args = parser.parse_args()
    initial = (
        TankPoseSE2(args.pose[0], args.pose[1], math.radians(args.pose[2]))
        if args.pose
        else None
    )
    result = collect_flash_alignment(
        args.out_dir,
        args.seed,
        args.thermal,
        initial=initial,
        mode=args.mode,
        grasp=args.grasp,
    )
    if not result["passed"]:
        raise SystemExit(result["failure"])
