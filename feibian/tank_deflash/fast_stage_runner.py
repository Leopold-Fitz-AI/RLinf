# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Fast stage-checkpoint runner, kinematic pre-filter, and parallel sweep for tank deflashing.

Provides four subcommands without modifying ``demo_scripted.py`` or ``safe_motion.py``:
  - ``capture``: Run one full ``south_nav`` episode and save exact stage-boundary checkpoints.
  - ``resume``: Restore a stage checkpoint and run only the target stage(s).
  - ``prefilter``: Screen candidate base poses via pure kinematics and ``mj_geomDistance`` (<0.5 s).
  - ``sweep``: Run multiple ``(thermal, seed)`` cases concurrently across CPU cores.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

STAGE_ORDER = ("stage0", "phase1", "phase2", "phase3", "stage4")
CKPT_BEFORE_STAGE = {
    "phase1": "after_stage0.pkl",
    "phase2": "after_phase1.pkl",
    "phase3": "after_phase2.pkl",
    "stage4": "after_phase3.pkl",
}
DEFAULT_CKPT_ROOT = THIS_DIR / "out" / "checkpoints"


class _StopAfterStage(Exception):
    """Sentinel used to halt ``demo.run()`` right after ``--until-stage``."""


def checkpoint_dir(
    root: Path, gripper_mode: str, thermal_state: str, seed: int
) -> Path:
    return root / f"{gripper_mode}_{thermal_state}_s{seed}"


def _save_pickle(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pkl.tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as f:
        return pickle.load(f)


def _metrics_summary(task: Any, wall_s: float, sim_start_s: float) -> dict[str, Any]:
    m = task.metrics
    return {
        "wall_s": round(wall_s, 3),
        "sim_start_s": round(sim_start_s, 3),
        "sim_end_s": round(float(task.data.time), 3),
        "sim_delta_s": round(float(task.data.time) - sim_start_s, 3),
        "success": bool(m.success),
        "broken_neg_y": f"{m.broken_neg_y}/{m.total_neg_y}",
        "broken_pos_y": f"{m.broken_pos_y}/{m.total_pos_y}",
        "broken_total": f"{m.broken}/{m.total}",
        "clips_broken": int(m.clips_broken),
        "ear_broken_seam": int(m.ear_broken_seam),
        "clamped_break_ratio_neg_y": m.clamped_break_ratio_neg_y,
        "clamped_break_ratio_pos_y": m.clamped_break_ratio_pos_y,
        "unclamped_whack_breaks": int(m.unclamped_whack_breaks),
        "conveyor_deposited_neg_y": bool(m.conveyor_deposited_neg_y),
        "conveyor_deposited_pos_y": bool(m.conveyor_deposited_pos_y),
        "non_hand_tank_contacts": int(m.non_hand_tank_contacts),
        "non_pad_metal_tank_contacts": int(m.non_pad_metal_tank_contacts),
        "robot_table_contacts": int(m.robot_table_contacts),
        "robot_conveyor_contacts": int(m.robot_conveyor_contacts),
        "soft_top_hits": int(m.soft_top_hits),
        "detached_flash_tank_contacts": int(m.detached_flash_tank_contacts),
        "peak_press_hold_force_n": float(m.peak_press_hold_force),
        "peak_single_arm_force_n": float(m.peak_single_arm_force_n),
        "peak_rail_pitch_moment_nm": float(m.peak_rail_pitch_moment_nm),
        "peak_rail_roll_moment_nm": float(m.peak_rail_roll_moment_nm),
        "rail_moment_safe": bool(m.rail_moment_safe),
        "max_tank_tilt_deg": float(m.max_tank_tilt_deg),
        "safety_stop": bool(m.safety_stop),
        "cycle_time_s": float(m.cycle_time_s),
        "takt_time_ok": bool(m.takt_time_ok),
        "tank_xy": np.round(task.data.xpos[task.tank_body][:2], 3).tolist(),
        "tank_yaw_deg": round(float(np.rad2deg(task.tank_yaw())), 2),
    }


def _install_no_render_obs(task: Any) -> None:
    """Bypass 4-camera offscreen OpenGL rendering at the end of ``demo.run()``."""

    def _fast_obs(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "q_R": task.data.qpos[task.arm_qadr["R"]].copy(),
            "dq_R": task.data.qvel[task.arm_dofadr["R"]].copy(),
            "tcp_pos_R": task.data.site_xpos[task.tcp_site["R"]].copy(),
            "tcp_rot_R": task.data.site_xmat[task.tcp_site["R"]].reshape(3, 3).copy(),
        }

    task.get_observation = _fast_obs


def capture_checkpoints(
    *,
    gripper_mode: str = "lpg300_latest",
    thermal_state: str = "warm",
    seed: int = 0,
    out_root: Path = DEFAULT_CKPT_ROOT,
    render_obs: bool = False,
) -> dict[str, Any]:
    """Run one full ``south_nav`` episode and persist checkpoints at every stage boundary."""
    from demo_scripted import BimanualDeformableDeflashDemo
    from tank_deflash_task import TankDeflashTask, TaskConfig

    cdir = checkpoint_dir(out_root, gripper_mode, thermal_state, seed)
    cdir.mkdir(parents=True, exist_ok=True)
    stage_wall: dict[str, float] = {}
    stage_results: dict[str, Any] = {}

    t_all0 = time.perf_counter()
    with TankDeflashTask(
        TaskConfig(
            gripper_mode=gripper_mode,
            primary_side="both",
            from_chute=True,
            thermal_state=thermal_state,
        )
    ) as task:
        if not render_obs:
            _install_no_render_obs(task)
        demo = BimanualDeformableDeflashDemo(task, record=False)

        orig_p1 = demo._peel_neg_y_v2_lpg300
        orig_p3 = demo._peel_pos_y_lpg300
        orig_s4 = demo._slide_clean_tank_to_exit
        t_mark = [time.perf_counter()]

        def wrap_p1(*args: Any, **kwargs: Any) -> dict:
            stage_wall["stage0"] = round(time.perf_counter() - t_mark[0], 3)
            _save_pickle(cdir / "after_stage0.pkl", task.save_state())
            t0 = time.perf_counter()
            res = orig_p1(*args, **kwargs)
            stage_wall["phase1"] = round(time.perf_counter() - t0, 3)
            stage_results["phase1"] = res
            _save_pickle(cdir / "after_phase1.pkl", task.save_state())
            t_mark[0] = time.perf_counter()
            return res

        def wrap_p3(*args: Any, **kwargs: Any) -> dict:
            stage_wall["phase2"] = round(time.perf_counter() - t_mark[0], 3)
            _save_pickle(cdir / "after_phase2.pkl", task.save_state())
            t0 = time.perf_counter()
            res = orig_p3(*args, **kwargs)
            stage_wall["phase3"] = round(time.perf_counter() - t0, 3)
            stage_results["phase3"] = res
            _save_pickle(cdir / "after_phase3.pkl", task.save_state())
            t_mark[0] = time.perf_counter()
            return res

        def wrap_s4(*args: Any, **kwargs: Any) -> dict:
            t0 = time.perf_counter()
            res = orig_s4(*args, **kwargs)
            stage_wall["stage4"] = round(time.perf_counter() - t0, 3)
            stage_results["stage4"] = res
            return res

        demo._peel_neg_y_v2_lpg300 = wrap_p1
        demo._peel_pos_y_lpg300 = wrap_p3
        demo._slide_clean_tank_to_exit = wrap_s4

        full_res = demo.run(
            seed=seed,
            from_chute=True,
            strategy="south_nav",
            thermal_state=thermal_state,
        )
        wall_total = time.perf_counter() - t_all0
        meta = {
            "gripper_mode": gripper_mode,
            "thermal_state": thermal_state,
            "seed": seed,
            "wall_total_s": round(wall_total, 3),
            "stage_wall_s": stage_wall,
            "stage_results": stage_results,
            "summary": _metrics_summary(task, wall_total, 0.0),
            "full_res": full_res,
        }
        (cdir / "meta.json").write_text(
            json.dumps(meta, indent=2, default=str), encoding="utf-8"
        )
        return meta


def resume_from_stage(
    *,
    from_stage: str,
    until_stage: str = "stage4",
    gripper_mode: str = "lpg300_latest",
    thermal_state: str = "warm",
    seed: int = 0,
    ckpt_root: Path = DEFAULT_CKPT_ROOT,
    render_obs: bool = False,
) -> dict[str, Any]:
    """Restore a stage checkpoint and execute ``[from_stage .. until_stage]``."""
    from demo_scripted import BimanualDeformableDeflashDemo
    from tank_deflash_task import TankDeflashTask, TaskConfig

    if from_stage not in CKPT_BEFORE_STAGE:
        raise ValueError(
            f"Unsupported from_stage '{from_stage}'; expected one of {tuple(CKPT_BEFORE_STAGE)}"
        )
    if until_stage not in STAGE_ORDER or STAGE_ORDER.index(until_stage) < STAGE_ORDER.index(from_stage):
        raise ValueError(
            f"Invalid until_stage '{until_stage}' for from_stage '{from_stage}'"
        )

    cdir = checkpoint_dir(ckpt_root, gripper_mode, thermal_state, seed)
    ckpt_path = cdir / CKPT_BEFORE_STAGE[from_stage]
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint {ckpt_path}. Run `capture` first for "
            f"{gripper_mode}/{thermal_state}/seed={seed}."
        )
    meta_path = cdir / "meta.json"
    saved_meta = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    state = _load_pickle(ckpt_path)

    t0 = time.perf_counter()
    with TankDeflashTask(
        TaskConfig(
            gripper_mode=gripper_mode,
            primary_side="both",
            from_chute=True,
            thermal_state=thermal_state,
        )
    ) as task:
        if not render_obs:
            _install_no_render_obs(task)
        demo = BimanualDeformableDeflashDemo(task, record=False)
        task.load_state(state)
        sim_start = float(task.data.time)
        stage_out: dict[str, Any] = {}

        if from_stage in ("phase3", "stage4"):
            if from_stage == "phase3":
                stage_out["phase3"] = demo._peel_pos_y_lpg300(
                    thermal_state=thermal_state
                )
            if until_stage == "stage4":
                stage_out["stage4"] = demo._slide_clean_tank_to_exit()
        else:
            orig_reset = task.reset
            orig_slide = task.wait_for_tank_slide_down
            orig_nav = demo.safe.nav_se2_segment
            orig_p1 = demo._peel_neg_y_v2_lpg300
            orig_p3 = demo._peel_pos_y_lpg300
            orig_s4 = demo._slide_clean_tank_to_exit
            skipped_s0_nav = [False]

            def restore_stage0_hooks() -> None:
                task.reset = orig_reset
                task.wait_for_tank_slide_down = orig_slide
                demo.safe.nav_se2_segment = orig_nav

            def noop_reset(*_a: Any, **_kw: Any) -> Any:
                return task.metrics

            def noop_slide(*_a: Any, **_kw: Any) -> dict:
                return {}

            def skip_first_nav(*args: Any, **kwargs: Any) -> None:
                if not skipped_s0_nav[0]:
                    skipped_s0_nav[0] = True
                    return
                orig_nav(*args, **kwargs)

            def wrap_p1(*args: Any, **kwargs: Any) -> dict:
                restore_stage0_hooks()
                task.load_state(state)
                if from_stage == "phase2":
                    return saved_meta.get("stage_results", {}).get("phase1", {})
                res = orig_p1(*args, **kwargs)
                stage_out["phase1"] = res
                if until_stage == "phase1":
                    raise _StopAfterStage()
                return res

            def wrap_p3(*args: Any, **kwargs: Any) -> dict:
                if until_stage == "phase2":
                    raise _StopAfterStage()
                res = orig_p3(*args, **kwargs)
                stage_out["phase3"] = res
                if until_stage == "phase3":
                    raise _StopAfterStage()
                return res

            def wrap_s4(*args: Any, **kwargs: Any) -> dict:
                res = orig_s4(*args, **kwargs)
                stage_out["stage4"] = res
                return res

            task.reset = noop_reset
            task.wait_for_tank_slide_down = noop_slide
            demo.safe.nav_se2_segment = skip_first_nav
            demo._peel_neg_y_v2_lpg300 = wrap_p1
            demo._peel_pos_y_lpg300 = wrap_p3
            demo._slide_clean_tank_to_exit = wrap_s4

            try:
                demo.run(
                    seed=seed,
                    from_chute=True,
                    strategy="south_nav",
                    thermal_state=thermal_state,
                )
            except _StopAfterStage:
                pass
            finally:
                restore_stage0_hooks()

        wall_s = time.perf_counter() - t0
        return {
            "from_stage": from_stage,
            "until_stage": until_stage,
            "summary": _metrics_summary(task, wall_s, sim_start),
            "stage_out": stage_out,
        }


def prefilter_base_grid(
    *,
    arm: str,
    target_xyz: tuple[float, float, float],
    bx_grid: list[float],
    by_grid: list[float],
    bw_deg_grid: list[float],
    site: str = "palm",
    rot_mode: str = "press",
    push_dir_xy: tuple[float, float] = (1.0, 0.0),
    gripper_mode: str = "lpg300_latest",
    thermal_state: str = "warm",
    seed: int = 0,
    ckpt_stage: str | None = None,
    ckpt_root: Path = DEFAULT_CKPT_ROOT,
    min_tank_m: float = 0.015,
    min_table_m: float = 0.032,
    min_conv_m: float = 0.020,
    max_pos_err_m: float = 0.012,
) -> dict[str, Any]:
    """Screen candidate SE(2) base stations purely with kinematics and ``mj_geomDistance``."""
    from demo_scripted import BimanualDeformableDeflashDemo
    from tank_deflash_task import TankDeflashTask, TaskConfig

    t0 = time.perf_counter()
    with TankDeflashTask(
        TaskConfig(
            gripper_mode=gripper_mode,
            primary_side="both",
            from_chute=True,
            thermal_state=thermal_state,
        )
    ) as task:
        demo = BimanualDeformableDeflashDemo(task, record=False)
        if ckpt_stage is not None:
            cdir = checkpoint_dir(ckpt_root, gripper_mode, thermal_state, seed)
            ckpt_file = cdir / CKPT_BEFORE_STAGE[ckpt_stage]
            task.load_state(_load_pickle(ckpt_file))
        else:
            task.reset(seed=seed, from_chute=True, thermal_state=thermal_state)

        sid = task.palm_site[arm] if site == "palm" else task.tcp_site[arm]
        tgt = np.asarray(target_xyz, dtype=np.float64)
        q_seed = task.ergo_seed[arm].copy()
        d_push = np.asarray(push_dir_xy, dtype=np.float64)

        results: list[dict[str, Any]] = []
        for bx in bx_grid:
            for by in by_grid:
                for bw_deg in bw_deg_grid:
                    bw = float(np.deg2rad(bw_deg))
                    task.data.qpos[task.base_qadr[0]] = bx
                    task.data.qpos[task.base_qadr[1]] = by
                    if task.has_base_yaw:
                        task.data.qpos[task.base_yaw_qadr] = bw
                    mujoco.mj_kinematics(task.model, task.data)

                    if rot_mode == "press":
                        rot_w = (
                            demo._rot_press_latest(arm, bw)
                            if task.is_lpg300_latest
                            else demo._rot_press_at(bw)
                        )
                        rw = 0.35
                    elif rot_mode == "push":
                        rot_w = demo.safe.latest_push_rot(arm, d_push)
                        rw = 0.40
                    else:
                        rot_w = None
                        rw = 0.0

                    q_sol, pos_err = demo.safe.solve_ik_current_se2(
                        arm, tgt, rot_w, q_seed, iters=65, rot_weight=rw, site_id=sid
                    )
                    d_tank, d_tbl, d_conv = demo.safe.min_env_clearance(arm, q_sol)
                    d_hand = demo.safe.min_hand_tank_distance(arm, q_sol)
                    feasible = (
                        pos_err <= max_pos_err_m
                        and d_tank >= min_tank_m
                        and d_tbl >= min_table_m
                        and d_conv >= min_conv_m
                    )
                    margin = min(
                        d_tank - min_tank_m,
                        d_tbl - min_table_m,
                        d_conv - min_conv_m,
                    )
                    results.append(
                        {
                            "bx": round(bx, 3),
                            "by": round(by, 3),
                            "bw_deg": round(bw_deg, 1),
                            "feasible": bool(feasible),
                            "pos_err_mm": round(pos_err * 1000.0, 2),
                            "d_tank_mm": round(d_tank * 1000.0, 1),
                            "d_table_mm": round(d_tbl * 1000.0, 1),
                            "d_conv_mm": round(d_conv * 1000.0, 1),
                            "d_hand_mm": round(d_hand * 1000.0, 1),
                            "margin_mm": round(margin * 1000.0, 1),
                        }
                    )

        results.sort(
            key=lambda r: (
                not r["feasible"],
                r["pos_err_mm"] if not r["feasible"] else -r["margin_mm"],
            )
        )
        wall_s = time.perf_counter() - t0
        n_feas = sum(1 for r in results if r["feasible"])
        return {
            "wall_s": round(wall_s, 3),
            "n_total": len(results),
            "n_feasible": n_feas,
            "top_candidates": results[:12],
        }


def _sweep_worker(job: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    label = job["label"]
    if job["from_stage"] is not None:
        out = resume_from_stage(
            from_stage=job["from_stage"],
            until_stage=job["until_stage"],
            gripper_mode=job["gripper_mode"],
            thermal_state=job["thermal_state"],
            seed=job["seed"],
            ckpt_root=Path(job["ckpt_root"]),
        )
        return {"label": label, "summary": out["summary"]}

    from demo_scripted import BimanualDeformableDeflashDemo
    from tank_deflash_task import TankDeflashTask, TaskConfig

    t0 = time.perf_counter()
    with TankDeflashTask(
        TaskConfig(
            gripper_mode=job["gripper_mode"],
            primary_side="both",
            from_chute=True,
            thermal_state=job["thermal_state"],
        )
    ) as task:
        _install_no_render_obs(task)
        demo = BimanualDeformableDeflashDemo(task, record=False)
        demo.run(
            seed=job["seed"],
            from_chute=True,
            strategy="south_nav",
            thermal_state=job["thermal_state"],
        )
        wall_s = time.perf_counter() - t0
        return {"label": label, "summary": _metrics_summary(task, wall_s, 0.0)}


def run_sweep(
    *,
    cases: list[tuple[str, int]],
    gripper_mode: str = "lpg300_latest",
    from_stage: str | None = None,
    until_stage: str = "stage4",
    ckpt_root: Path = DEFAULT_CKPT_ROOT,
    workers: int = 4,
) -> dict[str, Any]:
    """Run multiple ``(thermal_state, seed)`` cases concurrently across CPU cores."""
    t0 = time.perf_counter()
    jobs = [
        {
            "label": f"{th}_s{sd}",
            "gripper_mode": gripper_mode,
            "thermal_state": th,
            "seed": sd,
            "from_stage": from_stage,
            "until_stage": until_stage,
            "ckpt_root": str(ckpt_root),
        }
        for th, sd in cases
    ]
    rows: list[dict[str, Any]] = []
    n_workers = max(1, min(workers, len(jobs)))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(_sweep_worker, j): j["label"] for j in jobs}
        for fut in as_completed(futs):
            rows.append(fut.result())
    order = {j["label"]: idx for idx, j in enumerate(jobs)}
    rows.sort(key=lambda r: order[r["label"]])
    wall_s = time.perf_counter() - t0
    return {
        "wall_s": round(wall_s, 3),
        "workers": n_workers,
        "from_stage": from_stage,
        "until_stage": until_stage,
        "rows": rows,
    }


def _parse_linspace(spec: str) -> list[float]:
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) == 3:
        lo, hi, n = float(parts[0]), float(parts[1]), int(parts[2])
        return [float(v) for v in np.linspace(lo, hi, max(1, n))]
    return [float(p) for p in spec.split(",") if p.strip()]


def _parse_cases(spec: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        th, sd = item.split(":")
        out.append((th.strip(), int(sd.strip())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capture", help="Capture exact stage-boundary checkpoints.")
    p_cap.add_argument("--gripper", default="lpg300_latest")
    p_cap.add_argument("--thermal", default="warm", choices=("warm", "cooled"))
    p_cap.add_argument("--seed", type=int, default=0)
    p_cap.add_argument("--ckpt-root", type=Path, default=DEFAULT_CKPT_ROOT)

    p_res = sub.add_parser("resume", help="Resume from a saved stage checkpoint.")
    p_res.add_argument(
        "--from-stage", required=True, choices=tuple(CKPT_BEFORE_STAGE)
    )
    p_res.add_argument(
        "--until-stage", default="stage4", choices=("phase1", "phase2", "phase3", "stage4")
    )
    p_res.add_argument("--gripper", default="lpg300_latest")
    p_res.add_argument("--thermal", default="warm", choices=("warm", "cooled"))
    p_res.add_argument("--seed", type=int, default=0)
    p_res.add_argument("--ckpt-root", type=Path, default=DEFAULT_CKPT_ROOT)

    p_pre = sub.add_parser(
        "prefilter", help="Kinematic + clearance pre-filter over a base SE(2) grid."
    )
    p_pre.add_argument("--arm", required=True, choices=("L", "R"))
    p_pre.add_argument("--target", required=True, help="x,y,z target in world meters")
    p_pre.add_argument("--bx", required=True, help="lo:hi:n or comma-separated list")
    p_pre.add_argument("--by", required=True, help="lo:hi:n or comma-separated list")
    p_pre.add_argument("--bw", required=True, help="deg lo:hi:n or comma-separated list")
    p_pre.add_argument("--site", default="palm", choices=("palm", "tcp"))
    p_pre.add_argument("--rot-mode", default="press", choices=("press", "push", "free"))
    p_pre.add_argument("--push-dir", default="1.0,0.0")
    p_pre.add_argument("--gripper", default="lpg300_latest")
    p_pre.add_argument("--thermal", default="warm", choices=("warm", "cooled"))
    p_pre.add_argument("--seed", type=int, default=0)
    p_pre.add_argument("--ckpt-stage", default=None, choices=tuple(CKPT_BEFORE_STAGE))
    p_pre.add_argument("--ckpt-root", type=Path, default=DEFAULT_CKPT_ROOT)

    p_sw = sub.add_parser("sweep", help="Parallel multi-core sweep across cases.")
    p_sw.add_argument("--cases", default="warm:0,cooled:2", help="e.g. warm:0,cooled:2")
    p_sw.add_argument("--gripper", default="lpg300_latest")
    p_sw.add_argument("--from-stage", default=None, choices=tuple(CKPT_BEFORE_STAGE))
    p_sw.add_argument(
        "--until-stage", default="stage4", choices=("phase1", "phase2", "phase3", "stage4")
    )
    p_sw.add_argument("--workers", type=int, default=4)
    p_sw.add_argument("--ckpt-root", type=Path, default=DEFAULT_CKPT_ROOT)

    raw_argv = list(sys.argv[1:])
    norm_argv: list[str] = []
    i = 0
    _neg_value_flags = {"--bx", "--by", "--bw", "--target", "--push-dir"}
    while i < len(raw_argv):
        tok = raw_argv[i]
        if tok in _neg_value_flags and i + 1 < len(raw_argv) and raw_argv[i + 1].startswith("-"):
            norm_argv.append(f"{tok}={raw_argv[i + 1]}")
            i += 2
        else:
            norm_argv.append(tok)
            i += 1
    args = ap.parse_args(norm_argv)
    if args.cmd == "capture":
        meta = capture_checkpoints(
            gripper_mode=args.gripper,
            thermal_state=args.thermal,
            seed=args.seed,
            out_root=args.ckpt_root,
        )
        print(
            json.dumps(
                {
                    "wall_total_s": meta["wall_total_s"],
                    "stage_wall_s": meta["stage_wall_s"],
                    "summary": meta["summary"],
                },
                indent=2,
            )
        )
    elif args.cmd == "resume":
        out = resume_from_stage(
            from_stage=args.from_stage,
            until_stage=args.until_stage,
            gripper_mode=args.gripper,
            thermal_state=args.thermal,
            seed=args.seed,
            ckpt_root=args.ckpt_root,
        )
        print(json.dumps(out["summary"], indent=2))
    elif args.cmd == "prefilter":
        tx, ty, tz = (float(v) for v in args.target.split(","))
        px, py = (float(v) for v in args.push_dir.split(","))
        out = prefilter_base_grid(
            arm=args.arm,
            target_xyz=(tx, ty, tz),
            bx_grid=_parse_linspace(args.bx),
            by_grid=_parse_linspace(args.by),
            bw_deg_grid=_parse_linspace(args.bw),
            site=args.site,
            rot_mode=args.rot_mode,
            push_dir_xy=(px, py),
            gripper_mode=args.gripper,
            thermal_state=args.thermal,
            seed=args.seed,
            ckpt_stage=args.ckpt_stage,
            ckpt_root=args.ckpt_root,
        )
        print(json.dumps(out, indent=2))
    elif args.cmd == "sweep":
        out = run_sweep(
            cases=_parse_cases(args.cases),
            gripper_mode=args.gripper,
            from_stage=args.from_stage,
            until_stage=args.until_stage,
            ckpt_root=args.ckpt_root,
            workers=args.workers,
        )
        print(
            f"SWEEP wall={out['wall_s']}s workers={out['workers']} "
            f"from={out['from_stage']} until={out['until_stage']}"
        )
        print(
            f"{'case':10s} {'wall':>6s} {'sim':>6s} {'ok':>5s} {'brk':>6s} "
            f"{'clip':>4s} {'nh':>3s} {'mt':>3s} {'tb':>3s} {'st':>3s} "
            f"{'Mp':>6s} {'armF':>6s}"
        )
        for row in out["rows"]:
            s = row["summary"]
            print(
                f"{row['label']:10s} {s['wall_s']:6.2f} {s['sim_delta_s']:6.2f} "
                f"{str(s['success']):>5s} {s['broken_total']:>6s} "
                f"{s['clips_broken']:4d} {s['non_hand_tank_contacts']:3d} "
                f"{s['non_pad_metal_tank_contacts']:3d} {s['robot_table_contacts']:3d} "
                f"{s['soft_top_hits']:3d} {s['peak_rail_pitch_moment_nm']:6.2f} "
                f"{s['peak_single_arm_force_n']:6.1f}"
            )


if __name__ == "__main__":
    main()
