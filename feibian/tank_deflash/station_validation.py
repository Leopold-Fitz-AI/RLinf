# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Offline station selection against a common five-pose dynamic test set."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from feibian.tank_deflash import fixed_base_deflash_controller as fixed
from feibian.tank_deflash import se2_skill_collector as collector
from feibian.tank_deflash.safe_motion import SafeMotionController
from feibian.tank_deflash.stage_bench import save_failure_diagnostics
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask
from feibian.tank_deflash.tank_spawn import TankSpawnMode
from feibian.tank_deflash.traj_schema import (
    CollectionConfig,
    PhysicsTape,
    SkillId,
    derive_actions_from_tape,
    read_physics_tape_h5,
    verify_tape_replay,
    write_physics_tape_h5,
)

POSES = {
    "south": (
        (0.85, -0.53, 14.5),
        (0.838, -0.53, 13.8),
        (0.862, -0.53, 15.2),
        (0.84, -0.51, 14.0),
        (0.86, -0.55, 15.0),
    ),
    "west": (
        (0.89, -0.15, 90.0),
        (0.87, -0.18, 87.0),
        (0.91, -0.13, 93.0),
        (0.88, -0.12, 88.0),
        (0.90, -0.17, 92.0),
    ),
}


def _screen(
    task: TankDeflashTask,
    safe: SafeMotionController,
    side: str,
    base: tuple[float, float, float],
) -> float:
    west = side == "west"
    sheet = "pos_y" if west else "neg_y"
    task.initial_base_se2 = base
    task.home_q = {a: fixed.compact_ready_arm_q(task, safe, a, base) for a in "LR"}
    margins = []
    for x, y, yaw in POSES[side]:
        task.reset(
            seed=0,
            randomize=False,
            thermal_state="warm",
            tank_pose=(x, y, math.radians(yaw)),
        )
        task.tare_wrists()
        if task.metrics.first_failures_s:
            return -1.0
        press = fixed.BimanualCoupledPress(task, safe, "L", sheet, base)
        point = task.front_edge_press_world(sheet)[0] + task.tank_rotmat() @ [
            *fixed.PRESS_OFFSETS[sheet],
            0.0,
        ]
        point[2] += 0.048
        seeds = (
            task.home_q["L"],
            task.ergo_seed["L"],
            np.array([0.76, -0.03, -0.56, -2.16, -2.42, 0.57, 1.39]),
            np.array([0.4, 0.1, -1.25, -2.15, -2.55, 0.4, -0.6]),
        )
        q, err = min(
            (
                safe.solve_ik_current_se2(
                    "L",
                    point,
                    press.rot_p,
                    seed,
                    iters=110,
                    rot_weight=press.rw,
                    site_id=press.sid,
                )
                for seed in seeds
            ),
            key=lambda pair: pair[1],
        )
        if err > 0.025:
            return -1.0
        lo, hi = task.arm_limits["L"]
        margins.append(float(np.min(np.minimum(q - lo, hi - q) / (hi - lo))))
        if west:
            columns = fixed.short_end_columns(
                "R", list(range(len(task.seam_eqs[sheet])))
            )
            plan = fixed.plan_fixed_base_grasp(
                task,
                safe,
                "R",
                sheet,
                columns,
                base,
                task.home_q["L"],
                bite_depth=0.039,
            )
        else:
            plan = fixed._ear_plan(task, safe)
            if plan is None:
                plan = fixed.plan_fixed_base_grasp(
                    task, safe, "R", sheet, (23, 22, 21), base, q
                )
        if plan is None:
            return -1.0
        obs = collector._build_obstacle_geoms(task)
        route = fixed._clear_transit(
            task,
            "R",
            task.home_q["R"],
            plan["q_lh"],
            task.home_q["L"] if west else q,
            obs,
            fixed._all_env_geoms(task, obs),
        )
        if route is None:
            return -1.0
        if (
            plan.get("ear")
            and fixed._clear_transit(
                task,
                "R",
                plan["q_lh"],
                plan["q_pre"],
                q,
                obs,
                fixed._all_env_geoms(task, obs),
            )
            is None
        ):
            return -1.0
        lo, hi = task.arm_limits["R"]
        path = np.stack(
            [plan[key] for key in ("q_lh", "q_pre", "q_lp", "q_lb") if key in plan]
        )
        margins.append(float(np.min(np.minimum(path - lo, hi - path) / (hi - lo))))
        if "min_clearance" in plan:
            margins.append(plan["min_clearance"] / 0.1)
    return min(margins)


def _validate_demo(
    tape: PhysicsTape,
    path: Path,
    cfg: CollectionConfig,
    report: Path,
    *,
    promote_to: Path | None = None,
) -> tuple[bool, str, Path]:
    """Require replay from reset and exclude recoveries from timed results."""
    if not tape.meta.accepted:
        return False, tape.meta.reject_reason, path
    if cfg.timed_peel and tape.meta.perturbed_recovery:
        return False, "recovery", path
    audit = verify_tape_replay(path, control_hz=cfg.control_hz)
    if audit.passed and promote_to is not None:
        promote_to.parent.mkdir(parents=True, exist_ok=True)
        path = path.replace(promote_to)
        audit = replace(audit, tape_path=str(path))
    collector._atomic_write_json(report, asdict(audit))
    return audit.passed, "" if audit.passed else "replay_failed", path


def _evaluate(job: tuple[CollectionConfig, int, Path]) -> dict:
    cfg, seed, directory = job
    with TankDeflashTask(collector._collection_task_config(cfg, None)) as task:
        safe = SafeMotionController(task)
        tape = collector.execute_se2_skill_episode(
            task, safe, fixed.WorkspaceBounds.from_layout(task.layout), cfg, seed
        )
        tape.meta.metrics["versions"] = collector.collection_versions(cfg)
        accepted, reason = tape.meta.accepted, tape.meta.reject_reason
        category = "validation" if accepted and not cfg.timed_peel else "diagnostics"
        if cfg.timed_peel and tape.meta.perturbed_recovery:
            category = "recovery"
        out = directory / category / f"pose_{seed:02d}.h5"
        write_physics_tape_h5(out, tape)
        if cfg.timed_peel and accepted:
            accepted, reason, out = _validate_demo(
                tape,
                out,
                cfg,
                directory / "replays" / f"{out.stem}.json",
                promote_to=directory / "validation" / out.name,
            )
        if not tape.meta.accepted:
            save_failure_diagnostics(
                task, tape, out.with_suffix(""), task.diagnostic_checkpoint
            )
        return {
            "pose": seed,
            "versions": tape.meta.metrics["versions"],
            "accepted": accepted,
            "reason": reason,
            "tape": str(out),
            "events": task.stage_events,
            "outcome": tape.meta.metrics["outcome"],
        }


def validate_pose(
    side: str,
    pose: int,
    out_dir: Path,
    *,
    render: bool = False,
    timed_peel: bool = False,
) -> dict:
    """Collect one fixed warm pose, then replay its saved 25 Hz commands from reset."""
    if side not in POSES or not 1 <= pose <= len(POSES[side]):
        raise ValueError(
            f"Expected a station and one-based pose index, got {side=} {pose=}"
        )
    x, y, yaw = POSES[side][pose - 1]
    cfg = CollectionConfig(
        skill=SkillId.PEEL_SHORT_FIXED if side == "west" else SkillId.PEEL_LONG_FIXED,
        spawn_mode=TankSpawnMode.FIXED,
        randomize_physics=False,
        thermal_modes=("warm",),
        timed_peel=timed_peel,
        tank_x_range_m=(x, x),
        tank_y_range_m=(y, y),
        tank_yaw_range_deg=(yaw, yaw),
    )
    directory = out_dir / side
    collector.run_pass1_physics(cfg, [pose], directory, workers=1)
    name = f"ep_{pose:06d}.h5"
    paths = [directory / label / name for label in ("tapes", "recovery", "diagnostics")]
    (path,) = [p for p in paths if p.is_file()]
    tape = read_physics_tape_h5(path)
    result = {
        "tape": str(path),
        "outcome": tape.meta.metrics["outcome"],
        "passed": False,
    }
    result["passed"], result["reason"], _ = _validate_demo(
        tape, path, cfg, directory / "replay.json"
    )
    if result["passed"] and render:
        tape.meta.metrics["replay_passed"] = True
        result["policy"] = _render_pose(tape, cfg, path.parent / "vla_25hz.h5")
    collector._atomic_write_json(directory / "result.json", result)
    return result


def _render_pose(tape: PhysicsTape, cfg: CollectionConfig, path: Path) -> dict:
    """Render calibrated camera streams without mixing recoveries into clean demos."""
    import pickle

    import mujoco

    from feibian.tank_deflash.real2sim import sim_collector_bridge as bridge

    calib = bridge.load_real2sim_profile()["calib"]
    with TankDeflashTask(collector._collection_task_config(cfg, None)) as task:
        task.load_state(pickle.loads(tape.init_state_bytes))
        actions = derive_actions_from_tape(tape, task, control_hz=cfg.control_hz)
        bridge.apply_calibrated_cameras_to_model(task.model, calib)
        width, height = cfg.image_size
        images = {
            camera: np.empty(
                (len(actions.step_indices), height, width, 3), dtype=np.uint8
            )
            for camera in cfg.cameras
        }
        for k, step in enumerate(actions.step_indices):
            task.data.qpos[:] = tape.qpos[step]
            task.data.qvel[:] = tape.qvel[step]
            task.data.eq_active[:] = tape.eq_active[step]
            mujoco.mj_forward(task.model, task.data)
            for camera in cfg.cameras:
                images[camera][k] = bridge.render_calibrated_camera(
                    task, camera, cfg.image_size, cfg.render_backend, calib
                )
        return bridge.export_pass1_tape_to_vla_contract_h5(
            tape=tape,
            actions=actions,
            task=task,
            rgb_by_cam=images,
            out_h5_path=path,
            delay_seed=tape.meta.seed,
        )


def validate_stations(
    side: str,
    out_dir: Path,
    workers: int = 1,
    search: bool = False,
    *,
    timed_peel: bool = False,
) -> dict:
    """Evaluate a fixed center or screen neighboring stances and rank by worst pose."""
    if side not in POSES or workers <= 0:
        raise ValueError(
            f"Expected south or west and positive workers, got {side=} {workers=}"
        )
    west = side == "west"
    skill = SkillId.PEEL_SHORT_FIXED if west else SkillId.PEEL_LONG_FIXED
    config = CollectionConfig(
        skill=skill,
        timed_peel=timed_peel,
        spawn_mode=TankSpawnMode.FIXED,
        randomize_physics=False,
        thermal_modes=("warm",),
    )
    field = side + "_base_se2"
    center = getattr(fixed.FixedBaseDeflashConfig(), field)
    offsets = [(0.0, 0.0, 0.0)]
    if search:
        if west:
            offsets.extend(
                (dx, dy, math.radians(angle))
                for dx in (0.0, 0.04, 0.08)
                for dy in (0.06, 0.12, 0.18)
                for angle in (-24, -12)
            )
        for sign in (-1, 1):
            offsets.extend(
                [
                    (sign * 0.03, 0.0, 0.0),
                    (0.0, sign * 0.03, 0.0),
                    (0.0, 0.0, sign * math.radians(4)),
                ]
            )
    candidates = []
    with TankDeflashTask(collector._collection_task_config(config, None)) as task:
        safe = SafeMotionController(task)
        for offset in offsets:
            base = tuple(float(x + d) for x, d in zip(center, offset))
            margin = _screen(task, safe, side, base) if search else None
            candidates.append({"base_se2": base, "margin": margin, "results": []})
    jobs = []
    screened = []
    for index, candidate in enumerate(candidates):
        if search and candidate["margin"] <= 0:
            continue
        screened.append(candidate)
        for i, (x, y, yaw) in enumerate(POSES[side], 1):
            cfg = replace(
                config,
                tank_x_range_m=(x, x),
                tank_y_range_m=(y, y),
                tank_yaw_range_deg=(yaw, yaw),
                **{field: candidate["base_se2"]},
            )
            jobs.append((cfg, i, out_dir / f"station_{index}"))
    # Keep one pool for the entire search. Ordered map preserves pose order.
    if workers == 1 or not jobs:
        results = list(map(_evaluate, jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            results = list(pool.map(_evaluate, jobs))
    width = len(POSES[side])
    for index, candidate in enumerate(screened):
        candidate["results"] = results[index * width : (index + 1) * width]
        candidate["passed"] = sum(r["accepted"] for r in candidate["results"])
    qualified = [c for c in candidates if c.get("passed", 0) == len(POSES[side])]
    best = max(qualified, key=lambda c: c["margin"] or 0, default=None)
    report = {
        "side": side,
        "poses_xy_deg": POSES[side],
        "candidates": candidates,
        "selected_base_se2": best["base_se2"] if best else None,
    }
    collector._atomic_write_json(out_dir / "stations.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=POSES, required=True)
    parser.add_argument("--workers", type=int, default=1)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--search", action="store_true")
    modes.add_argument(
        "--pose", type=int, help="Collect and independently replay one pose (1–5)"
    )
    parser.add_argument(
        "--render", action="store_true", help="Export the verified pose with RGB"
    )
    parser.add_argument(
        "--timed-peel",
        action="store_true",
        help="Use the timed MIT profile and require complete carry-out",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.pose is not None:
        result = validate_pose(
            args.side,
            args.pose,
            args.out_dir,
            render=args.render,
            timed_peel=args.timed_peel,
        )
        raise SystemExit(0 if result["passed"] else 1)
    if args.render:
        parser.error("--render requires --pose")
    validate_stations(
        args.side, args.out_dir, args.workers, args.search, timed_peel=args.timed_peel
    )
