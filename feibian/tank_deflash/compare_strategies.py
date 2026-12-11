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

"""Paired A/B strategy benchmark: Plan A (south_nav) vs Plan B (in_place) on V2 tank deflash."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from demo_scripted import BimanualDeformableDeflashDemo
from tank_deflash_task import TankDeflashTask, TaskConfig


def _run_one(
    gripper_mode: str,
    strategy: str,
    thermal_state: str,
    seed: int,
    randomize: bool,
    adhesion_level: str = "nominal",
) -> dict:
    """Execute one headless chute-to-exit episode and return its structured report."""
    t_wall0 = time.perf_counter()
    cfg = TaskConfig(
        gripper_mode=gripper_mode,
        primary_side="both",
        thermal_state=thermal_state,
        from_chute=True,
        adhesion_level=adhesion_level,
    )
    with TankDeflashTask(cfg) as task:
        demo = BimanualDeformableDeflashDemo(task, record=False)
        report = demo.run(
            seed=seed,
            thermal_state=thermal_state,
            randomize=randomize,
            from_chute=True,
            strategy=strategy,
        )
    report["randomize"] = bool(randomize)
    report["wall_time_s"] = round(time.perf_counter() - t_wall0, 2)
    return report


def _summarize_group(rows: list[dict]) -> dict:
    """Aggregate pass rate, takt time, forces, and contact violations over a list of episodes."""
    if not rows:
        return {}
    n = len(rows)
    n_pass = sum(1 for r in rows if bool(r.get("success", False)))
    stage_keys = (
        "stage0_slide",
        "stage1_align",
        "phase1_neg_y",
        "phase2_rotate",
        "phase3_pos_y",
        "stage4_exit",
    )
    mean_stages = {
        k: round(
            float(np.mean([float(r.get("stage_times_s", {}).get(k, 0.0)) for r in rows])),
            2,
        )
        for k in stage_keys
    }
    return {
        "episodes": n,
        "passes": n_pass,
        "pass_rate": round(n_pass / float(n), 4),
        "mean_cycle_time_s": round(
            float(np.mean([float(r.get("cycle_time_s", 0.0)) for r in rows])), 2
        ),
        "max_cycle_time_s": round(
            float(np.max([float(r.get("cycle_time_s", 0.0)) for r in rows])), 2
        ),
        "mean_stage_times_s": mean_stages,
        "mean_clips_broken": round(
            float(np.mean([int(r.get("clips_broken", 0)) for r in rows])), 2
        ),
        "mean_ear_broken_seam": round(
            float(np.mean([int(r.get("ear_broken_seam", 0)) for r in rows])), 2
        ),
        "max_peak_single_arm_force_n": round(
            float(np.max([float(r.get("peak_single_arm_force_n", 0.0)) for r in rows])),
            2,
        ),
        "max_whole_body_tank_force_n": round(
            float(
                np.max([float(r.get("whole_body_peak_tank_force_n", 0.0)) for r in rows])
            ),
            2,
        ),
        "max_tank_tilt_deg": round(
            float(np.max([float(r.get("max_tank_tilt_deg", 0.0)) for r in rows])), 2
        ),
        "total_table_contacts": sum(
            int(r.get("robot_table_contacts", 0)) for r in rows
        ),
        "total_soft_top_hits": sum(int(r.get("soft_top_hits", 0)) for r in rows),
        "total_metal_contacts": sum(
            int(r.get("non_pad_metal_tank_contacts", 0)) for r in rows
        ),
        "total_safety_stops": sum(1 for r in rows if bool(r.get("safety_stop", False))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paired A/B benchmark for south_nav (Plan A) vs in_place (Plan B)."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3],
        help="Random seeds for --randomize DR sweep",
    )
    parser.add_argument(
        "--thermals",
        nargs="+",
        choices=("warm", "cooled"),
        default=["warm", "cooled"],
        help="Thermal states to benchmark",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=("south_nav", "in_place"),
        default=["south_nav", "in_place"],
        help="Strategies to compare",
    )
    parser.add_argument(
        "--adhesion",
        choices=("off", "nominal", "heavy"),
        default="nominal",
        help="Hot-HDPE flash adhesion level: off, nominal (default), or heavy",
    )
    parser.add_argument(
        "--skip-dr",
        action="store_true",
        help="Run deterministic comparison only",
    )
    parser.add_argument(
        "--skip-pgc",
        action="store_true",
        help="Skip canonical pgc regression episodes",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=THIS_DIR / "out" / "strategy_ab_comparison.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    det_runs: dict[str, list[dict]] = {s: [] for s in args.strategies}
    dr_runs: dict[str, list[dict]] = {s: [] for s in args.strategies}
    pgc_runs: list[dict] = []

    print("=== 1. Deterministic Paired A/B (lpg300_flexspin, from_chute=True) ===", flush=True)
    for strat in args.strategies:
        for thermal in args.thermals:
            seed = 0 if thermal == "warm" else 2
            rep = _run_one("lpg300_flexspin", strat, thermal, seed=seed, randomize=False, adhesion_level=args.adhesion)
            det_runs[strat].append(rep)
            print(
                f"[DET {strat:9s} {thermal:6s}] success={rep['success']} "
                f"broken={rep['broken_total']} clips={rep['clips_broken']}/3 "
                f"zones={rep.get('clip_zones_broken', '2/2')} "
                f"sticky={rep.get('sticky_seam_broken', '0/0')} "
                f"pad_ok={rep.get('pad_release_clean_neg_y', True)}/{rep.get('pad_release_clean_pos_y', True)} "
                f"ear={rep['ear_broken_seam']}/8 t={rep['cycle_time_s']:.2f}s "
                f"arm={rep['peak_single_arm_force_n']:.1f}N "
                f"wb={rep['whole_body_peak_tank_force_n']:.1f}N "
                f"tilt={rep['max_tank_tilt_deg']:.2f}deg "
                f"tbl={rep['robot_table_contacts']} top={rep['soft_top_hits']} "
                f"mtl={rep['non_pad_metal_tank_contacts']}",
                flush=True,
            )

    if not args.skip_dr:
        print("\n=== 2. Domain-Randomized Paired A/B (--randomize) ===", flush=True)
        for strat in args.strategies:
            for thermal in args.thermals:
                for seed in args.seeds:
                    rep = _run_one("lpg300_flexspin", strat, thermal, seed=seed, randomize=True, adhesion_level=args.adhesion)
                    dr_runs[strat].append(rep)
                    print(
                        f"[DR  {strat:9s} {thermal:6s} s={seed}] success={rep['success']} "
                        f"broken={rep['broken_total']} clips={rep['clips_broken']}/3 "
                        f"ear={rep['ear_broken_seam']}/8 t={rep['cycle_time_s']:.2f}s "
                        f"arm={rep['peak_single_arm_force_n']:.1f}N "
                        f"tilt={rep['max_tank_tilt_deg']:.2f}deg "
                        f"tbl={rep['robot_table_contacts']} top={rep['soft_top_hits']}",
                        flush=True,
                    )

    if not args.skip_pgc:
        print("\n=== 3. Canonical pgc Regression (from_chute=True) ===", flush=True)
        for thermal in args.thermals:
            seed = 0 if thermal == "warm" else 2
            rep = _run_one("pgc", "in_place", thermal, seed=seed, randomize=False, adhesion_level="off")
            pgc_runs.append(rep)
            print(
                f"[PGC in_place  {thermal:6s}] success={rep['success']} "
                f"broken={rep['broken_total']} clips={rep['clips_broken']}/3 "
                f"ear={rep['ear_broken_seam']}/8 t={rep['cycle_time_s']:.2f}s "
                f"arm={rep['peak_single_arm_force_n']:.1f}N "
                f"tilt={rep['max_tank_tilt_deg']:.2f}deg",
                flush=True,
            )

    payload = {
        "deterministic": det_runs,
        "randomized_dr": dr_runs,
        "pgc_regression": pgc_runs,
        "summary": {
            "deterministic": {s: _summarize_group(v) for s, v in det_runs.items()},
            "randomized_dr": {s: _summarize_group(v) for s, v in dr_runs.items()},
            "pgc_regression": _summarize_group(pgc_runs),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved comparison report to {args.out}", flush=True)
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
