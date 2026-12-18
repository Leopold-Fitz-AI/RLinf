# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Replay a station cycle from the original reset without loading any checkpoints."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from feibian.tank_deflash import fixed_base_deflash_controller as fixed
from feibian.tank_deflash import se2_skill_collector as collector
from feibian.tank_deflash.chute_reception import brake_home
from feibian.tank_deflash.pose_solver import TankPoseSE2
from feibian.tank_deflash.safe_motion import SafeMotionController
from feibian.tank_deflash.stage_bench import UnsafeStage
from feibian.tank_deflash.station_benchmark import config
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask
from feibian.tank_deflash.tank_spawn import TankSpawnMode
from feibian.tank_deflash.timed_peel import terminal_check
from feibian.tank_deflash.traj_schema import read_physics_tape_h5


def _commands(
    task: TankDeflashTask,
    raw: dict[str, np.ndarray],
    events: list[dict[str, Any]],
    name: str,
    station: fixed.FixedBaseDeflashConfig,
) -> None:
    """Reissue commands, preserving native integration intervals during navigation."""
    if name == "tare":
        task.tare_wrists()
        return
    native = name in ("south", "west", "arrival")
    if native:
        action = raw["policy_action"]
        # A skill may finish during the final hold. Replay every recorded substep.
        if not np.array_equal(
            action, np.repeat(action[::20], 20, axis=0)[: len(action)]
        ):
            raise UnsafeStage("invalid_action_clock")
    else:
        task.locked_base = None
    base = [*task.base_act, task.base_yaw_act]
    idx = 0
    tick = 0
    for interval in raw["step_lengths"]:
        k = tick
        tick += int(interval)
        # The physical settle routine owns the discrete adhesion/thermal transition.
        if raw["time"][k] < task.data.time - 1e-7:
            continue
        if abs(raw["time"][k] - task.data.time) > 1e-7:
            raise UnsafeStage("non_contiguous_clock")
        while idx < len(events) and events[idx]["time_s"] <= task.data.time + 1e-7:
            e = events[idx]
            idx += 1
            if e["stage"] == "press":
                task.set_active_front_press(e["arm"], e["side"])
            elif e["stage"] == "release_press":
                task.set_active_front_press(None, None)
            elif e["stage"] == "settle_arrival":
                task.wait_for_tank_slide_down()
                if not task.arrival["accepted"]:
                    raise UnsafeStage("arrival_rejected")
            elif e["stage"] == "belt_release":
                if not task.mark_conveyor_release_clamp(e["arm"], e["side"]):
                    raise UnsafeStage("unverified_belt_release")
            elif e["stage"] == "home_lock":
                task.locked_base = station.south_base_se2
        if task.data.time > raw["time"][k] + 1e-7:
            continue
        if native:
            task.apply_policy_action(action[k], int(interval))
        else:
            task.set_base_se2(*raw["ctrl"][k, base])
            target = raw["target"][k]
            for i, arm in enumerate("LR"):
                task.set_arm(arm, target[7 * i : 7 * i + 7])
            task.grip_target[:] = target[14:]
            task.step(int(interval))
        if task.metrics.first_failures_s:
            raise UnsafeStage(str(task.metrics.first_failures_s))
    if name == "arrival":
        # Tare holds the final unquantized setpoint after releasing the 25 Hz latch.
        task.q_target[:] = raw["target"][-1, :14]
        task.grip_target[:] = raw["target"][-1, 14:]
    if name == "transfer":
        task.locked_base = station.west_base_se2


def _segment(
    task: TankDeflashTask,
    directory: Path,
    name: str,
    station: fixed.FixedBaseDeflashConfig,
    report: dict[str, Any],
    versions: dict[str, dict[str, str]],
) -> None:
    """Check the entire response, including both arms, both sensors and actuator controls."""
    start = float(task.data.time)
    table_station = "table_spawn" in report and name in ("south", "west")
    if name in ("south", "west"):
        path = directory / name / "pair.h5"
        tape = read_physics_tape_h5(path)
        m = tape.meta.metrics
        replay = json.loads((path.parent / "replay.json").read_text())
        if (
            not tape.meta.accepted
            or tape.meta.perturbed_recovery
            or m["versions"] != versions[name]
            or tape.meta.seed != report["seed"]
            or not replay["passed"]
            or replay["control_hz"] != 25
            or m["root_episode_id"]
            != report.setdefault("root_episode_id", m["root_episode_id"])
        ):
            raise UnsafeStage("station_provenance")
        raw, events = tape.raw, m["events"]
        if table_station:
            stages = [e["stage"] for e in events]
            if name == "south" and (
                not fixed.in_south_draw_window(TankPoseSE2.from_task(task))
                or "wall_draw" not in stages
            ):
                raise UnsafeStage("missing_two_arm_correction")
            if (
                stages.count("alignment_complete") != 1
                or stages[-1] != "transport_ready"
            ):
                raise UnsafeStage("missing_station_transition")
    else:
        path = directory / (name + ".npz")
        with np.load(path, allow_pickle=False) as data:
            events = json.loads(str(data["events"]))
            raw = {k: data[k] for k in data.files if k != "events"}
    with collector.StepTapeRecorder(task) as rec:
        _commands(task, raw, events, name, station)
    if not np.array_equal(rec._steps, raw["step_lengths"]):
        raise UnsafeStage("step_sequence")
    delta = {}
    for key in (
        "time",
        "response_q",
        "response_dq",
        "response_tau",
        "response_ft",
        "applied",
        "ctrl",
    ):
        actual = np.asarray(rec._raw[key])
        if actual.shape != raw[key].shape:
            raise UnsafeStage(
                f"expected {raw[key].shape} for {key}, found {actual.shape}"
            )
        diff = np.abs(actual - raw[key])
        delta[key] = float(diff.max())
        if not delta[key] == 0:
            first = int(np.flatnonzero(diff.reshape(len(diff), -1).any(axis=1))[0])
            raise UnsafeStage(
                f"{key} diverged at substep {first}, max error {delta[key]}"
            )
    if task.metrics.first_failures_s or task.safety_failures():
        raise UnsafeStage("safety_failure")
    if table_station:
        side = "neg_y" if name == "south" else "pos_y"
        elapsed = float(task.data.time) - start - m["alignment"]["duration_s"]
        transport = terminal_check(task, side, elapsed)
        if transport["failures"] or not fixed.peel_complete(task, side):
            raise UnsafeStage("incomplete_transport")
        report.setdefault("transport", {})[name] = transport
    report["segments"][name] = {
        "start_s": start,
        "end_s": float(task.data.time),
        "substeps": len(raw["time"]),
        "worst_abs_delta": delta,
        "broken": task.metrics.broken,
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def verify_station_cycle(
    directory: Path, seed: int, thermal: str = "warm"
) -> dict[str, Any]:
    """Replay tabletop pairs to west carry-out and chute cycles to return home."""
    path = directory / "table_spawn.json"
    if path.is_file():
        spawn = json.loads(path.read_text())
        cfg = collector.TablePoseRanges(**spawn["bounds"]).south_config(thermal)
        stages = ("tare", "south", "transfer", "west")
    else:
        spawn = None
        cfg = replace(config("south", thermal), spawn_mode=TankSpawnMode.CHUTE_RANDOM)
        stages = ("arrival", "tare", "south", "transfer", "west", "return")
    station = fixed.FixedBaseDeflashConfig(thermal_state=thermal)
    versions = {
        "south": collector.collection_versions(cfg),
        "west": collector.collection_versions(config("west", thermal)),
    }
    report = {
        "seed": seed,
        "thermal": thermal,
        "passed": False,
        "segments": {},
        "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with TankDeflashTask(collector._collection_task_config(cfg, None)) as task:
        if spawn is None:
            task.initial_base_se2 = station.south_base_se2
            task.home_q = brake_home(task, station.south_base_se2)
            task.reset(
                seed=seed,
                randomize=cfg.randomize_physics,
                thermal_state=thermal,
                tank_spawn=collector._build_spawn_spec(cfg),
            )
            task.locked_base = station.south_base_se2
        else:
            station, actual = collector.prepare_random_table_pair(
                task, SafeMotionController(task), cfg, seed, thermal
            )
            if actual != spawn or (directory / "arrival.npz").exists():
                report.update(failed_segment="reset", reason="table_spawn_mismatch")
                return report
            report["table_spawn"] = actual
        for name in stages:
            try:
                _segment(task, directory, name, station, report, versions)
            except UnsafeStage as exc:
                report.update(failed_segment=name, reason=str(exc))
                break
        m = task.metrics
        if spawn is not None:
            report.update(
                duration_s=float(task.data.time),
                failure_times=m.first_failures_s,
                long_travel_m=m.conveyor_travel_neg_y_m,
                passed=bool(
                    len(report["segments"]) == len(stages)
                    and task.locked_base == station.west_base_se2
                    and not m.first_failures_s
                    and m.conveyor_deposited_neg_y
                    and m.pad_release_clean_neg_y
                    and m.carry_clamped_neg_y
                    and fixed.peel_complete(task, "pos_y")
                ),
            )
            return report
        home = task.locked_base == station.south_base_se2 and not task.safety_failures()
        report.update(
            duration_s=float(task.data.time),
            failure_times=m.first_failures_s,
            task_success=m.success,
            home=home,
            takt_time_ok=m.takt_time_ok,
            travel_m=[m.conveyor_travel_neg_y_m, m.conveyor_travel_pos_y_m],
            arrival=task.arrival,
            passed=bool(
                len(report["segments"]) == 6
                and m.success
                and home
                and task.arrival["accepted"]
                and not m.first_failures_s
                and m.conveyor_deposited_neg_y
                and m.conveyor_deposited_pos_y
                and m.pad_release_clean_pos_y
                and m.pad_release_clean_neg_y
                and m.carry_clamped_neg_y
                and m.carry_clamped_pos_y
            ),
        )
    return report
