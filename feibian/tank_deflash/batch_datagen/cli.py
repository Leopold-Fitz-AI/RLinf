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

"""Command-line interface for the batch SX12-2 tank deflashing data generator."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

if __package__ in (None, ""):
    _pkg_parent = str(Path(__file__).resolve().parent.parent)
    if _pkg_parent not in sys.path:
        sys.path.insert(0, _pkg_parent)
    __package__ = "batch_datagen"

from .config import (
    DEFAULT_CALIB_DIR,
    BatchGenConfig,
    ControlMode,
    QualityGateSpec,
    SkillKind,
    StationKind,
    VisualDRSpec,
    load_vla_contract_config,
)
from .render_export import (
    _atomic_write_json,
    run_parallel_render_and_export,
    verify_lerobot_v21_export,
)

try:
    from rlinf.utils.logging import get_logger as _get_rlinf_logger

    _LOGGER = _get_rlinf_logger()
except Exception:
    _LOGGER = logging.getLogger("batch_datagen.cli")


def _write_stdout(text: str) -> None:
    sys.stdout.write(text)
    if not text.endswith("\n"):
        sys.stdout.write("\n")
    sys.stdout.flush()


def _parse_skills(raw: str | Sequence[str]) -> tuple[SkillKind, ...]:
    if isinstance(raw, str):
        tokens = [t.strip() for t in raw.split(",") if t.strip()]
    else:
        tokens = []
        for item in raw:
            tokens.extend(t.strip() for t in str(item).split(",") if t.strip())
    if not tokens:
        raise ValueError("At least one skill must be specified")
    return tuple(SkillKind(tok) for tok in tokens)


def _discover_tapes(
    tapes_dir: Path | None, explicit_tapes: Sequence[Path]
) -> list[Path]:
    paths: list[Path] = [Path(p) for p in explicit_tapes]
    if tapes_dir is not None:
        tdir = Path(tapes_dir)
        if tdir.is_file() and tdir.suffix == ".h5":
            paths.append(tdir)
        elif tdir.is_dir():
            paths.extend(sorted(tdir.glob("*.h5")))
        else:
            raise FileNotFoundError(f"Tapes path does not exist: {tdir}")
    # Deduplicate while preserving deterministic order
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


DEFAULT_PRODUCTION_SKILLS = (
    "funnel_south_drop,peel_long_fixed,funnel_west_align,peel_short_west"
)


def _build_batch_config(args: argparse.Namespace) -> BatchGenConfig:
    visual_dr = VisualDRSpec(
        num_dr_copies=int(getattr(args, "num_dr_copies", 2)),
        clean_first_copy=not bool(getattr(args, "no_clean_first_copy", False)),
        render_backend=str(getattr(args, "render_backend", "filament")),
        allow_backend_fallback=bool(getattr(args, "allow_backend_fallback", False)),
    )
    calib_dir = Path(getattr(args, "calib_dir", DEFAULT_CALIB_DIR))
    skills = _parse_skills(getattr(args, "skills", DEFAULT_PRODUCTION_SKILLS))
    station = StationKind(args.station)
    return BatchGenConfig(
        out_dir=Path(args.out_dir),
        station=station,
        skills=skills,
        control_mode=ControlMode(args.control_mode),
        num_episodes=int(getattr(args, "num_episodes", 32)),
        base_seed=int(getattr(args, "base_seed", 20261216)),
        pass1_workers=int(getattr(args, "pass1_workers", 6)),
        pass2_workers=int(getattr(args, "pass2_workers", 4)),
        branches_per_prefix=int(getattr(args, "branches_per_prefix", 1)),
        target_peel_seams=int(getattr(args, "target_peel_seams", 10)),
        max_oversample_factor=float(getattr(args, "max_oversample_factor", 3.0)),
        calib_dir=calib_dir,
        assets_root=Path(args.assets_root)
        if getattr(args, "assets_root", None)
        else None,
        visual_dr=visual_dr,
        vla_contract=load_vla_contract_config(calib_dir, station=station),
        val_fraction=float(getattr(args, "val_fraction", 0.15)),
        openpi_compat=not bool(getattr(args, "full_state56", False)),
        verify_replay_fraction=float(getattr(args, "verify_replay_fraction", 0.25)),
    )


def _add_common_env_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--station",
        type=str,
        default=StationKind.FRONT_95CM.value,
        choices=[s.value for s in StationKind],
        help="MuJoCo deflashing station geometry.",
    )
    parser.add_argument(
        "--control-mode",
        type=str,
        default=ControlMode.MIT_PHASE4.value,
        choices=[c.value for c in ControlMode],
        help="Pass-1 low-level arm actuation law.",
    )
    parser.add_argument(
        "--calib-dir",
        type=Path,
        default=DEFAULT_CALIB_DIR,
        help="Directory holding Probe-1..4 calibration JSONs.",
    )
    parser.add_argument(
        "--assets-root",
        type=Path,
        default=None,
        help="Optional override for feibian/tank_deflash/assets directory.",
    )


def _add_pass1_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--skills",
        type=str,
        default=DEFAULT_PRODUCTION_SKILLS,
        help=(
            "Comma-separated SkillKind names to sample "
            f"(available: {', '.join(s.value for s in SkillKind)})."
        ),
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=32,
        help="Target number of accepted Pass-1 tapes.",
    )
    parser.add_argument(
        "--base-seed", type=int, default=20261216, help="Base deterministic RNG seed."
    )
    parser.add_argument(
        "--pass1-workers", type=int, default=6, help="Parallel Pass-1 physics workers."
    )
    parser.add_argument(
        "--branches-per-prefix",
        type=int,
        default=1,
        help="Post-grasp prefix continuations per episode (>1 enables prefix branching).",
    )
    parser.add_argument(
        "--target-peel-seams",
        type=int,
        default=10,
        help="Target seam breaks per peel episode.",
    )
    parser.add_argument(
        "--max-oversample-factor",
        type=float,
        default=3.0,
        help="Maximum Pass-1 candidate oversampling multiplier before stopping.",
    )


def _add_pass2_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--pass2-workers",
        type=int,
        default=4,
        help="Parallel Pass-2 render/export workers.",
    )
    parser.add_argument(
        "--num-dr-copies",
        type=int,
        default=2,
        help="Visual DR copies rendered per physics tape.",
    )
    parser.add_argument(
        "--no-clean-first-copy",
        action="store_true",
        help="Disable clean factory baseline on DR copy 0 (apply visual DR to all copies).",
    )
    parser.add_argument(
        "--render-backend",
        type=str,
        default="filament",
        choices=["filament", "classic"],
        help="Offscreen renderer backend.",
    )
    parser.add_argument(
        "--allow-backend-fallback",
        action="store_true",
        help="Allow falling back from filament to classic OpenGL with a loud warning.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.15,
        help="Parent-grouped validation fraction.",
    )
    parser.add_argument(
        "--full-state56",
        action="store_true",
        help="Export full 56-D observation.state instead of 28-D OpenPI Cruzr compact state.",
    )
    parser.add_argument(
        "--verify-export",
        action="store_true",
        help="Run round-trip LeRobot v2.1 schema, MP4, and zero-leakage verification after Pass-2.",
    )


def _cmd_generate(args: argparse.Namespace) -> int:
    from .orchestrator import run_full_batch

    cfg = _build_batch_config(args)
    report = run_full_batch(
        cfg,
        block_export_on_replay_fail=bool(
            getattr(args, "block_export_on_replay_fail", True)
        ),
    )
    if args.verify_export and not report.get("stage2", {}).get("skipped", False):
        report["export_verification"] = verify_lerobot_v21_export(
            cfg.out_dir / "lerobot_v21"
        )
    _write_stdout(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_pass1(args: argparse.Namespace) -> int:
    from .orchestrator import run_stage1_batch

    cfg = _build_batch_config(args)
    manifest = run_stage1_batch(cfg)
    _write_stdout(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def _cmd_pass2(args: argparse.Namespace) -> int:
    cfg = _build_batch_config(args)
    tapes_dir = (
        args.tapes_dir if args.tapes_dir is not None else (cfg.out_dir / "tapes")
    )
    tape_paths = _discover_tapes(
        tapes_dir if not args.tape else args.tapes_dir, args.tape
    )
    if not tape_paths:
        raise FileNotFoundError(
            f"No .h5 physics tapes found (checked tapes_dir={tapes_dir}, explicit={args.tape})"
        )

    try:
        from .orchestrator import run_stage2_render_export

        manifest = run_stage2_render_export(cfg, tape_paths=tape_paths)
    except ImportError:
        manifest = run_parallel_render_and_export(cfg, tape_paths=tape_paths)

    if args.verify_export:
        manifest["export_verification"] = verify_lerobot_v21_export(
            cfg.out_dir / "lerobot_v21"
        )
    _write_stdout(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    from .tape import evaluate_quality_gate, read_tape_h5, verify_tape_replay

    tape_paths = _discover_tapes(args.tapes_dir, args.tape)
    if not tape_paths and args.lerobot_dir is None:
        raise FileNotFoundError(
            "Provide --tapes-dir / --tape and/or --lerobot-dir to audit."
        )

    gate = QualityGateSpec(max_replay_tcp_rmse_mm=float(args.max_replay_rmse_mm))
    report: dict[str, Any] = {
        "tapes_checked": len(tape_paths),
        "quality_gate_passed": 0,
        "quality_gate_failed": 0,
        "replay_checked": 0,
        "replay_passed": 0,
        "replay_failed": 0,
        "max_tcp_rmse_mm": 0.0,
        "tapes": [],
    }

    replay_indices: set[int] = set()
    if tape_paths and not args.skip_replay and float(args.replay_fraction) > 0.0:
        n_replay = max(
            1, int(round(len(tape_paths) * min(1.0, float(args.replay_fraction))))
        )
        step = max(1, len(tape_paths) // n_replay)
        replay_indices = set(range(0, len(tape_paths), step)[:n_replay])

    envs_by_station: dict[StationKind, Any] = {}
    try:
        for idx, tp in enumerate(tape_paths):
            tape = read_tape_h5(tp)
            qg_ok, reasons = evaluate_quality_gate(tape, gate)
            if qg_ok:
                report["quality_gate_passed"] += 1
            else:
                report["quality_gate_failed"] += 1

            entry: dict[str, Any] = {
                "tape_path": str(tp),
                "quality_gate_ok": bool(qg_ok),
                "failure_reasons": list(reasons),
            }

            if idx in replay_indices:
                tape_spec = tape.spec
                env = envs_by_station.get(tape_spec.station)
                if env is None:
                    from .env_adapter import CalibratedDeflashEnv

                    env = CalibratedDeflashEnv(
                        station=tape_spec.station,
                        control_mode=tape_spec.control_mode,
                        calib_dir=Path(args.calib_dir),
                        assets_root=Path(args.assets_root)
                        if args.assets_root
                        else None,
                    )
                    envs_by_station[tape_spec.station] = env
                rres = verify_tape_replay(
                    tape, env, max_rmse_mm=float(args.max_replay_rmse_mm)
                )
                report["replay_checked"] += 1
                if rres.get("passed", False):
                    report["replay_passed"] += 1
                else:
                    report["replay_failed"] += 1
                rmse = float(rres.get("max_tcp_rmse_mm", 0.0))
                report["max_tcp_rmse_mm"] = max(float(report["max_tcp_rmse_mm"]), rmse)
                entry["replay"] = rres

            report["tapes"].append(entry)
    finally:
        for env in envs_by_station.values():
            close_fn = getattr(env, "close", None)
            if callable(close_fn):
                close_fn()

    if args.lerobot_dir is not None:
        report["lerobot_verification"] = verify_lerobot_v21_export(
            Path(args.lerobot_dir)
        )

    report["all_passed"] = (
        report["quality_gate_failed"] == 0
        and report["replay_failed"] == 0
        and (
            args.lerobot_dir is None
            or bool(report["lerobot_verification"].get("verified", False))
        )
    )

    if args.out_json is not None:
        _atomic_write_json(Path(args.out_json), report)
    _write_stdout(json.dumps(report, indent=2, ensure_ascii=False))
    if args.strict and not report["all_passed"]:
        return 1
    return 0


def _format_benchmark_table(summary: dict[str, Any]) -> str:
    rows = [
        ("Station", str(summary["station"])),
        ("Control Mode", str(summary["control_mode"])),
        ("Render Backend", str(summary["render_backend_used"])),
        ("Data Format / Codec", f"{summary['data_format']} / {summary['video_codec']}"),
        ("Total Wall Time (s)", f"{summary['total_wall_s']:.2f}"),
        (
            "Pass-1 Accepted / Attempted",
            f"{summary['pass1_accepted']} / {summary['pass1_attempted']}",
        ),
        ("Pass-1 Yield (%)", f"{summary['pass1_yield_pct']:.1f}%"),
        ("Pass-1 Throughput (ep/min)", f"{summary['pass1_episodes_per_min']:.2f}"),
        (
            "Pass-2 Episodes (Train/Val)",
            f"{summary['pass2_total_episodes']} ({summary['pass2_train_episodes']}/{summary['pass2_val_episodes']})",
        ),
        ("Pass-2 Policy FPS", f"{summary['pass2_policy_fps']:.2f} fps"),
        ("Pass-2 Camera Renders/s", f"{summary['pass2_cam_renders_per_s']:.2f} cam/s"),
        (
            "Peak Ext Force Max (N)",
            f"{summary['peak_ext_force_max_n']:.2f} N (limit <= 75.0)",
        ),
        (
            "Max Tank Tilt (deg)",
            f"{summary['max_tank_tilt_deg']:.2f} deg (limit <= 3.0)",
        ),
        (
            "Total Storage (MB)",
            f"{summary['total_disk_mb']:.2f} MB (video {summary['video_disk_mb']:.2f} / data {summary['data_disk_mb']:.2f})",
        ),
        ("Peak RAM (MB)", f"{summary['peak_ram_mb']:.1f} MB"),
        ("Parent Split Leakage", str(summary["parent_leakage_count"])),
    ]
    per_skill_yield = summary.get("per_skill_yield") or {}
    for sk_name, sk_info in sorted(per_skill_yield.items()):
        acc = int(sk_info.get("accepted", 0))
        att = int(sk_info.get("attempted", 0))
        ypct = float(sk_info.get("yield_pct", 0.0))
        rows.append((f"Yield [{sk_name}]", f"{acc}/{att} ({ypct:.1f}%)"))
    key_w = max(len(k) for k, _ in rows) + 2
    val_w = max(len(v) for _, v in rows) + 2
    border = f"+{'-' * (key_w + 2)}+{'-' * (val_w + 2)}+"
    header = f"| {'Metric'.ljust(key_w)} | {'Value'.ljust(val_w)} |"
    lines = [border, header, border]
    for k, v in rows:
        lines.append(f"| {k.ljust(key_w)} | {v.ljust(val_w)} |")
    lines.append(border)
    return "\n".join(lines)


def _cmd_benchmark(args: argparse.Namespace) -> int:
    from .orchestrator import run_full_batch

    cfg = _build_batch_config(args)
    cfg = replace(
        cfg,
        num_episodes=int(args.num_episodes),
        verify_replay_fraction=float(args.verify_replay_fraction),
    )

    t0 = time.perf_counter()
    report = run_full_batch(cfg)
    total_wall_s = time.perf_counter() - t0

    verify_res = verify_lerobot_v21_export(cfg.out_dir / "lerobot_v21")
    p1 = report.get("pass1", {})
    p2 = report.get("pass2", {})

    accepted = int(p1.get("accepted_episodes", p2.get("accepted_tapes", 0)))
    attempted = int(p1.get("attempted_episodes", accepted))
    yield_pct = float(
        p1.get("yield_pct", (100.0 * accepted / attempted) if attempted > 0 else 0.0)
    )
    p1_wall_s = max(1e-6, float(p1.get("wall_time_s", total_wall_s)))
    ep_per_min = float(p1.get("episodes_per_min", (accepted / p1_wall_s) * 60.0))

    # Extract peak force / tilt across accepted tapes from manifest or telemetry summary
    phys = p1.get("physics_summary", p1.get("telemetry", {}))
    peak_force = float(
        phys.get("peak_ext_force_max_n", phys.get("peak_ext_force_max", 0.0))
    )
    max_tilt = float(phys.get("max_tank_tilt_deg", 0.0))

    summary = {
        "station": cfg.station.value,
        "control_mode": cfg.control_mode.value,
        "skills": [s.value for s in cfg.skills],
        "render_backend_used": p2.get(
            "render_backend_used", cfg.visual_dr.render_backend
        ),
        "data_format": p2.get("data_format", "unknown"),
        "video_codec": p2.get("video_codec", "h264"),
        "total_wall_s": round(total_wall_s, 3),
        "pass1_accepted": accepted,
        "pass1_attempted": attempted,
        "pass1_yield_pct": round(yield_pct, 2),
        "pass1_episodes_per_min": round(ep_per_min, 2),
        "per_skill_yield": p1.get("per_skill_yield", {}),
        "pass2_total_episodes": int(p2.get("total_episodes", 0)),
        "pass2_train_episodes": int(p2.get("train_episodes", 0)),
        "pass2_val_episodes": int(p2.get("val_episodes", 0)),
        "pass2_policy_fps": float(p2.get("policy_fps", 0.0)),
        "pass2_cam_renders_per_s": float(p2.get("cam_renders_per_s", 0.0)),
        "peak_ext_force_max_n": round(peak_force, 2),
        "max_tank_tilt_deg": round(max_tilt, 2),
        "total_disk_mb": float(p2.get("total_disk_mb", 0.0)),
        "video_disk_mb": float(p2.get("video_disk_mb", 0.0)),
        "data_disk_mb": float(p2.get("data_disk_mb", 0.0)),
        "peak_ram_mb": float(p2.get("peak_ram_mb", 0.0)),
        "parent_leakage_count": int(verify_res.get("parent_leakage_count", 0)),
        "export_verified": bool(verify_res.get("verified", False)),
    }
    _atomic_write_json(cfg.out_dir / "benchmark_summary.json", summary)
    _write_stdout(_format_benchmark_table(summary))
    if args.json:
        _write_stdout(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build top-level CLI ArgumentParser with generate, pass1, pass2, audit, and benchmark subcommands."""
    parser = argparse.ArgumentParser(
        prog="batch_datagen",
        description="First-principles high-throughput SX12-2 tank deflashing batch data generator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. generate
    p_gen = sub.add_parser(
        "generate",
        help="Run full Pass-1 -> replay audit -> Pass-2 streaming export pipeline.",
    )
    p_gen.add_argument(
        "--out-dir", type=Path, required=True, help="Output batch root directory."
    )
    _add_common_env_args(p_gen)
    _add_pass1_args(p_gen)
    _add_pass2_args(p_gen)
    p_gen.add_argument(
        "--verify-replay-fraction",
        type=float,
        default=0.25,
        help="Fraction of Pass-1 tapes audited with dual-arm open-loop physics replay.",
    )
    p_gen.add_argument(
        "--no-block-on-replay-fail",
        dest="block_export_on_replay_fail",
        action="store_false",
        default=True,
        help="Continue Stage-2 export even if open-loop replay audit detects failures.",
    )
    p_gen.set_defaults(func=_cmd_generate)

    # 2. pass1
    p_p1 = sub.add_parser(
        "pass1", help="Run Stage-1 parallel physics tape collection only."
    )
    p_p1.add_argument(
        "--out-dir", type=Path, required=True, help="Output batch root directory."
    )
    _add_common_env_args(p_p1)
    _add_pass1_args(p_p1)
    p_p1.set_defaults(func=_cmd_pass1)

    # 3. pass2
    p_p2 = sub.add_parser(
        "pass2",
        help="Run Stage-2 parallel render and O(1) RAM LeRobot v2.1 streaming export.",
    )
    p_p2.add_argument(
        "--out-dir", type=Path, required=True, help="Output batch root directory."
    )
    p_p2.add_argument(
        "--tapes-dir",
        type=Path,
        default=None,
        help="Directory containing Pass-1 .h5 tapes (defaults to <out-dir>/tapes).",
    )
    p_p2.add_argument(
        "--tape",
        type=Path,
        action="append",
        default=[],
        help="Explicit tape .h5 path (repeatable).",
    )
    p_p2.add_argument(
        "--base-seed",
        type=int,
        default=20261216,
        help="Deterministic seed for splits & visual DR.",
    )
    _add_common_env_args(p_p2)
    _add_pass2_args(p_p2)
    p_p2.set_defaults(func=_cmd_pass2)

    # 4. audit
    p_aud = sub.add_parser(
        "audit",
        help="Run standalone strict quality-gate and dual-arm replay audit on tapes.",
    )
    p_aud.add_argument(
        "--tapes-dir",
        type=Path,
        default=None,
        help="Directory of Pass-1 .h5 tapes to audit.",
    )
    p_aud.add_argument(
        "--tape",
        type=Path,
        action="append",
        default=[],
        help="Explicit tape .h5 path (repeatable).",
    )
    p_aud.add_argument(
        "--lerobot-dir",
        type=Path,
        default=None,
        help="Optional exported lerobot_v21 directory to round-trip verify.",
    )
    p_aud.add_argument(
        "--replay-fraction",
        type=float,
        default=1.0,
        help="Fraction of tapes to open-loop replay.",
    )
    p_aud.add_argument(
        "--skip-replay",
        action="store_true",
        help="Skip MuJoCo open-loop replay (quality gate only).",
    )
    p_aud.add_argument(
        "--max-replay-rmse-mm",
        type=float,
        default=5.0,
        help="Max allowed dual-arm TCP replay RMSE.",
    )
    p_aud.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to write audit report JSON.",
    )
    p_aud.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any audited check fails.",
    )
    _add_common_env_args(p_aud)
    p_aud.set_defaults(func=_cmd_audit)

    # 5. benchmark
    p_bench = sub.add_parser(
        "benchmark",
        help="Run a standardized small batch benchmark and print a formatted summary table.",
    )
    p_bench.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for benchmark artifacts.",
    )
    _add_common_env_args(p_bench)
    _add_pass1_args(p_bench)
    _add_pass2_args(p_bench)
    p_bench.set_defaults(
        num_episodes=4, pass1_workers=4, pass2_workers=4, num_dr_copies=2
    )
    p_bench.add_argument(
        "--verify-replay-fraction",
        type=float,
        default=0.25,
        help="Fraction of tapes audited with dual-arm physics replay during benchmark.",
    )
    p_bench.add_argument(
        "--json",
        action="store_true",
        help="Also emit machine-readable JSON after the table.",
    )
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
