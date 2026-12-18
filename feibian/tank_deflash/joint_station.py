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
"""Single-draw tabletop experiment with continuous dynamics and independent replay."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

from feibian.tank_deflash import fixed_base_deflash_controller as fixed
from feibian.tank_deflash import flash_alignment as flash
from feibian.tank_deflash import se2_skill_collector as collector
from feibian.tank_deflash import station_replay, timed_peel
from feibian.tank_deflash.safe_motion import SafeMotionController
from feibian.tank_deflash.stage_bench import StageProbe, UnsafeStage
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask

_STATION = fixed.FixedBaseDeflashConfig(west_base_se2=(-0.12, 0.09, -0.15))
_PHASES = ("draw", "transit", "south", "transfer", "west", "return")
_PEELS = {"south": "neg_y", "west": "pos_y"}


def _navigate(task: TankDeflashTask, safe: SafeMotionController) -> None:
    goal = _STATION.south_base_se2
    task.locked_base = None
    hold = {arm: task.arm_target(arm) for arm in "LR"}
    with StageProbe(task, stop_on_failure=True):
        for waypoint in [
            (-0.22, -1.64, 0.0),
            (-0.22, -1.64, 1.60),
            (goal[0] + 0.12, -1.64, goal[2]),
            goal,
        ]:
            safe.nav_se2_segment(*waypoint, hold_arm_q=hold, max_acc_mps2=1.6)
        for _ in range(25):
            task.set_base_se2(*goal)
            task.step(10)
    task.locked_base = goal


def _execute(
    task: TankDeflashTask,
    safe: SafeMotionController,
    phase: str,
    grip: float,
    row: dict,
) -> float:
    if phase == "draw":
        row["alignment"] = flash.align_by_flash(task, safe)
    elif phase == "transit":
        _navigate(task, safe)
    elif phase in _PEELS:
        outcome, grip = timed_peel.solve_timed_peel(
            task,
            safe,
            _PEELS[phase],
            variant="inboard" if phase == "south" else "direct",
            after_correction=phase == "south",
        )
        row["outcome"] = outcome.to_dict()
        if not outcome.success:
            raise UnsafeStage(outcome.reason)
    elif phase == "transfer":
        fixed.deliver_long_and_lock_west(task, safe, grip, _STATION)
    elif phase == "return":
        fixed.deliver_short_and_return(task, safe, grip, _STATION, direct=True)
    else:
        raise ValueError(f"Unknown station phase {phase!r}")
    return grip


def _check(task: TankDeflashTask, phase: str, events: list[dict], row: dict) -> None:
    if task.metrics.first_failures_s or task.safety_failures():
        raise UnsafeStage(f"{task.metrics.first_failures_s} {task.safety_failures()}")
    if phase in _PEELS:
        side = _PEELS[phase]
        report = timed_peel.terminal_check(task, side, task.data.time - row["start_s"])
        row["transport"] = report
        if not fixed.peel_complete(task, side) or report["failures"]:
            raise UnsafeStage("incomplete_transport")
        if timed_peel.is_recovery(events):
            raise UnsafeStage("recovery")
        if not events or events[-1]["stage"] != "transport_ready":
            raise UnsafeStage("missing_transport_event")
    if phase in ("transfer", "return"):
        side = "neg_y" if phase == "transfer" else "pos_y"
        if not (
            getattr(task.metrics, "conveyor_deposited_" + side)
            and getattr(task.metrics, "pad_release_clean_" + side)
        ):
            raise UnsafeStage("unconfirmed_deposit")
    if phase == "transfer" and task.metrics.broken_pos_y:
        raise UnsafeStage("short_prebreak")
    if phase == "return" and not task.metrics.success:
        raise UnsafeStage("station_incomplete")


def _pose(task: TankDeflashTask) -> list[float]:
    return [*task.data.xpos[task.tank_body, :2], float(np.rad2deg(task.tank_yaw()))]


def _replay(task: TankDeflashTask, phase: str, path: Path, row: dict) -> None:
    with np.load(path, allow_pickle=False) as data:
        events = json.loads(str(data["events"]))
        raw = {
            k: data[k]
            for k in data.files
            if k not in ("events", "qpos", "qvel", "eq_active", "sim_time")
        }
    if phase == "draw":
        audit = flash._DrawAudit(task)
        task.post_step_observer = audit.observe
        row["max_error"] = flash._replay_commands(task, raw, events)
        row["alignment"] = audit.finish(task)
        return
    task.stage_events.extend(events)
    with collector.StepTapeRecorder(task) as rec:
        station_replay._commands(task, raw, events, phase, _STATION)
    if phase == "transit":
        task.locked_base = _STATION.south_base_se2
    if not np.array_equal(raw["step_lengths"], rec._steps):
        raise UnsafeStage("step_sequence")
    row["max_error"] = {}
    for key in (
        "time",
        "ctrl",
        "applied",
        "response_q",
        "response_dq",
        "response_tau",
        "response_ft",
    ):
        if not np.array_equal(raw[key], rec._raw[key]):
            raise UnsafeStage("replay_mismatch_" + key)
        row["max_error"][key] = 0.0


def run_joint_station(
    directory: Path, seed: int, thermal: str = "warm", *, replay: bool = False
) -> dict[str, Any]:
    """Record a fresh tabletop attempt or independently replay its recorded prefix.

    Both passes stop at the first unsuccessful phase. Only a completed return
    with matching physics in the second pass qualifies the whole cycle.
    """
    cfg = replace(
        collector.TablePoseRanges().south_config(thermal), south_base_se2=flash._BASE
    )
    versions = collector.collection_versions(cfg)
    for module in (flash, station_replay):
        versions[module.__name__] = hashlib.sha256(
            Path(module.__file__).read_bytes()
        ).hexdigest()
    versions["joint"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    directory = Path(directory)
    if not replay:
        directory.mkdir(parents=True, exist_ok=False)
    source = json.loads((directory / "attempt.json").read_text()) if replay else None
    report = {
        "passed": False,
        "seed": seed,
        "thermal": thermal,
        "stations": asdict(_STATION),
        "versions": versions,
        "segments": {},
    }
    dest = directory / ("replay.json" if replay else "attempt.json")
    with TankDeflashTask(collector._collection_task_config(cfg, None)) as task:
        safe = SafeMotionController(task)
        _, spawn = collector.prepare_random_table_pair(task, safe, cfg, seed, thermal)
        if replay and (source["spawn"] != spawn or source["versions"] != versions):
            raise UnsafeStage("reset_or_version_mismatch")
        report["spawn"] = spawn
        task.tare_wrists()
        grip = task.finger_open
        for phase in _PHASES:
            row = {"start_s": float(task.data.time), "entry": _pose(task)}
            report["segments"][phase] = row
            start = len(task.stage_events)
            path = directory / (phase + ".npz")
            audit = None
            if phase in _PEELS or phase == "transit":
                audit = fixed.PeelSubstepAudit(
                    _PEELS.get(phase, "neg_y"),
                    task.stage_events,
                    timed=phase in _PEELS,
                    event_start=start,
                )
                task.post_step_observer = audit.observe
            try:
                if replay:
                    if (
                        phase not in source["segments"]
                        or hashlib.sha256(path.read_bytes()).hexdigest()
                        != source["segments"][phase]["sha256"]
                    ):
                        raise UnsafeStage("trajectory_mismatch")
                    _replay(task, phase, path, row)
                else:
                    rec = collector.StepTapeRecorder(task)
                    try:
                        with rec:
                            grip = _execute(task, safe, phase, grip, row)
                    finally:
                        np.savez_compressed(
                            path,
                            **rec._raw,
                            step_lengths=rec._steps,
                            events=json.dumps(task.stage_events[start:]),
                            qpos=rec.qpos,
                            qvel=rec.qvel,
                            sim_time=rec.sim_time,
                            eq_active=rec.eq_active,
                        )
                _check(task, phase, task.stage_events[start:], row)
                if replay and phase == source.get("failed_segment"):
                    raise UnsafeStage("reproduced_failed_phase")
            except UnsafeStage as exc:
                report.update(failed_segment=phase, reason=str(exc))
                break
            finally:
                task.post_step_observer = None
                if not replay and path.is_file():
                    row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                if audit:
                    row["audit"] = audit.summary()
                row.update(
                    end_s=task.data.time,
                    exit=_pose(task),
                    long=task.metrics.broken_neg_y,
                    short=task.metrics.broken_pos_y,
                    failures=task.metrics.first_failures_s.copy(),
                    safety=task.safety_failures(),
                )
                dest.write_text(json.dumps(report, indent=2))
        else:
            report["passed"] = not replay or source["passed"]
        report["elapsed_s"] = float(task.data.time)
        report["metrics"] = asdict(task.metrics)
        dest.write_text(json.dumps(report, indent=2))
    return report
