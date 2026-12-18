# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Paired fixed-station trials with separate first and searched replay scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from feibian.tank_deflash import se2_skill_collector as collector
from feibian.tank_deflash import timed_peel
from feibian.tank_deflash.safe_motion import SafeMotionController
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask
from feibian.tank_deflash.traj_schema import (
    CollectionConfig,
    SkillId,
    verify_tape_replay,
    write_physics_tape_h5,
)


def cases(n: int, start: int) -> list[tuple[str, int, str]]:
    """Use disjoint seeds, cycling both temperature strata on each side."""
    return [
        (s, start + 2 * i + j, ("warm", "cooled")[i % 2])
        for i in range(n)
        for j, s in enumerate(("south", "west"))
    ]


def config(side: str, thermal: str) -> CollectionConfig:
    """Use the measured sliding friction mean plus or minus one standard deviation."""
    from feibian.tank_deflash.real2sim.mit_controller import DEFAULT_CALIBRATION

    probe = json.loads(Path(DEFAULT_CALIBRATION).read_text())["field_probes_6214"][
        "probe2_table_friction"
    ]
    mu, sd = probe["mu_kinetic"], probe["mu_kinetic_std"]
    return CollectionConfig(
        skill=SkillId.PEEL_LONG_FIXED if side == "south" else SkillId.PEEL_SHORT_FIXED,
        timed_peel=True,
        thermal_modes=(thermal,),
        table_friction_range=(mu - sd, mu + sd),
    )


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _trial(job: tuple) -> dict:
    root, side, seed, thermal, versions = job
    directory = root / side / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    report = directory / "result.json"
    if report.is_file():
        row = json.loads(report.read_text())
        if (
            row["versions"] != versions
            or row["seed"] != seed
            or row["side"] != side
            or row["thermal"] != thermal
        ):
            raise ValueError(f"Cached trial does not match {job[:4]}")
        if row["searched"]:
            tape = directory / (row["selected"] + ".h5")
            replay = tape.with_suffix(".json")
            if (
                not replay.is_file()
                or not json.loads(replay.read_text())["passed"]
                or not tape.is_file()
                or _sha256(tape) != row["tape_sha256"]
            ):
                raise ValueError(f"Missing or modified replay evidence for {report}")
        return row
    cfg = config(side, thermal)
    t0 = time.perf_counter()
    with TankDeflashTask(collector._collection_task_config(cfg, None)) as task:
        safe = SafeMotionController(task)
        rng = np.random.default_rng(seed)
        station = collector.prepare_station_episode(task, safe, cfg, seed, thermal, rng)
        task.tare_wrists()
        state = pickle.dumps(task.save_state())
        (directory / "initial.pkl").write_bytes(state)
        row = {
            "seed": seed,
            "side": side,
            "thermal": thermal,
            "versions": versions,
            "base": station[1],
            "pose": [
                *task.data.xpos[task.tank_body, :2],
                float(np.rad2deg(task.tank_yaw())),
            ],
            "friction": float(task.model.geom("table_top").friction[0]),
            "node_n": task.episode_node_break,
            "sticky": sorted(map(int, task._sticky_seam_eqs)),
            "attempts": [],
            "first": False,
            "searched": False,
        }
        skipped: set[str] = set()
        for idx, profile in enumerate(
            timed_peel.candidate_trials(station[2], thermal, skipped)
        ):
            if idx:
                task.load_state(pickle.loads(state))
            tape = collector._record_station_attempt(
                task, safe, cfg, seed, thermal, station, state, profile
            )
            meta = tape.meta
            m = meta.metrics
            m["versions"] = versions
            outcome = m["outcome"]
            events = m["events"]
            failures = outcome["failures_s"]
            reason = min(failures, key=failures.get) if failures else meta.reject_reason
            if meta.perturbed_recovery:
                reason = "recovery"
            entry = {
                "profile": profile,
                "accepted": meta.accepted,
                "broken": outcome["broken_" + station[2]],
                "stage": events[-1]["stage"] if events else "start",
                "arm": events[-1].get("arm") if events else None,
                "failures": failures,
                "reason": reason,
                "outcome": outcome,
                "events": events,
                "audit": m["substep_audit"],
                "passed": False,
            }
            row["attempts"].append(entry)
            m["planning_attempts"] = [
                {
                    "profile": a["profile"],
                    "broken": a["broken"],
                    "sim_duration_s": a["outcome"]["sim_duration_s"],
                    "failures_s": a["failures"],
                    "accepted": a["accepted"],
                    "recovery": a["reason"] == "recovery",
                    "reason": a["outcome"]["reason"],
                }
                for a in row["attempts"]
            ]
            if meta.accepted and not meta.perturbed_recovery:
                path = directory / (profile + ".h5")
                write_physics_tape_h5(path, tape)
                replay = verify_tape_replay(path, control_hz=25)
                collector._atomic_write_json(path.with_suffix(".json"), asdict(replay))
                if replay.passed:
                    row.update(first=idx == 0, searched=True, selected=profile)
                    row["tape_sha256"] = _sha256(path)
                    entry["passed"] = True
                    break
                entry["reason"] = "replay_failed"
            skipped.update(
                timed_peel.shared_failure_profiles(
                    station[2], profile, entry["broken"], events
                )
            )
        for attempt in row["attempts"]:
            attempt["reason"] = failure_reason(attempt)
        row["wall_s"] = time.perf_counter() - t0
        collector._atomic_write_json(report, row)
        return row


def failure_reason(attempt: dict) -> str:
    """Identify the earliest actionable failure, retaining the original timestamps."""
    if attempt["passed"]:
        return ""
    if attempt["reason"] in ("recovery", "replay_failed"):
        return attempt["reason"]
    failures = attempt["failures"]
    causes = failures.keys() - {
        "incomplete_neg_y",
        "incomplete_pos_y",
        "lost_material",
        "peel_stopped",
        "unsafe",
    }
    if causes:
        return min(causes, key=lambda k: (failures[k], k))
    if attempt["stage"] == "unload":
        event = attempt["events"][-1]
        if event.get("slip") or event.get("load_n", 25) < 25:
            return "slip"
        if event.get("stall_s", 0) > 1.6:
            return "stall"
        if "clearance_m" in event:
            return "clearance"
    if "peel_stopped" in failures:
        return "peel_stopped"
    return attempt["reason"] or "unclassified"


def deepest(row: dict) -> dict:
    """Select one representative attempt per case, preferring more progress."""
    return max(
        row["attempts"],
        key=lambda a: (a["passed"], a["broken"], a["outcome"]["sim_duration_s"]),
    )


def _wilson_pct(successes: int, n: int) -> list[float] | None:
    """Return a two-sided 95% Wilson interval on the case success percentage."""
    if not n:
        return None
    z = 1.959963984540054
    center = successes + z**2 / 2
    radius = z * math.sqrt(successes * (1 - successes / n) + z**2 / 4)
    return [100 * (center + delta) / (n + z**2) for delta in (-radius, radius)]


def _counts(rows: list[dict]) -> dict:
    first = sum(r["first"] for r in rows)
    searched = sum(r["searched"] for r in rows)
    attempts = sum(len(r["attempts"]) for r in rows)
    # Identical prefixes pruned before simulation do not consume a physical try.
    ranks = [len(r["attempts"]) for r in rows if r["searched"]]
    worker_s = (
        sum(r["wall_s"] for r in rows)
        if rows and all("wall_s" in r for r in rows)
        else None
    )
    return {
        "n": len(rows),
        "first": first,
        "top3": sum(rank <= 3 for rank in ranks),
        "top5": sum(rank <= 5 for rank in ranks),
        "searched": searched,
        "first_ci95_pct": _wilson_pct(first, len(rows)),
        "searched_ci95_pct": _wilson_pct(searched, len(rows)),
        "additional": searched - first,
        "first_pct": 100 * first / len(rows) if rows else None,
        "searched_pct": 100 * searched / len(rows) if rows else None,
        "attempts": attempts,
        "mean_attempts": attempts / len(rows) if rows else None,
        "worker_s": worker_s,
        "worker_s_per_success": worker_s / searched
        if worker_s is not None and searched
        else None,
        "selected": dict(Counter(r["selected"] for r in rows if r["searched"])),
        "first_failures": dict(
            Counter(failure_reason(r["attempts"][0]) for r in rows if not r["first"])
        ),
        "reasons": dict(
            Counter(failure_reason(deepest(r)) for r in rows if not r["searched"])
        ),
    }


def summarize(rows: list[dict]) -> dict:
    """Count unique physical cases with a normal, safe, replayed demonstration."""
    if len({(r["side"], r["seed"]) for r in rows}) != len(rows):
        raise ValueError("Expected one result per station and seed, found duplicates")
    result = {}
    for side in ("south", "west"):
        group = [r for r in rows if r["side"] == side]
        result[side] = _counts(group)
        result[side]["thermal"] = {
            t: _counts([r for r in group if r["thermal"] == t])
            for t in ("warm", "cooled")
        }
    return result


def benchmark(directory: Path, count: int, first_seed: int, workers: int) -> dict:
    """Run the frozen case list, refusing to mix versions during resume."""
    if min(count, workers) <= 0 or first_seed < 0:
        raise ValueError(
            f"Expected positive count and workers and nonnegative seed, got {count, workers, first_seed}"
        )
    directory.mkdir(exist_ok=True, parents=True)
    schedule = cases(count, first_seed)
    versions = {
        s + "-" + t: collector.collection_versions(config(s, t))
        for s, t in {(s, t) for s, _, t in schedule}
    }
    spec = {
        "cases": schedule,
        "versions": versions,
        "benchmark": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    path = directory / "spec.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(spec)):
        raise ValueError(f"Incompatible benchmark at {directory}")
    collector._atomic_write_json(path, spec)
    jobs = [(directory, s, i, t, versions[s + "-" + t]) for s, i, t in schedule]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_trial, jobs))
    result = summarize(rows)
    collector._atomic_write_json(directory / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--first-seed", type=int, default=6214000)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    benchmark(args.directory, args.count, args.first_seed, args.workers)
