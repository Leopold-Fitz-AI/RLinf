# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Systematic robot-table initial-pose and tank drop-zone feasibility evaluator (95 cm front scene).

Quantifies the coupled feasible region between Cruzr S2's fixed initial standing pose on the
``-Y`` side (facing ``+Y`` toward the falling tank chute) and randomized fuel-tank drop poses
on the 95.0 cm Real2Sim2Real workbench:

  1. Exact static clearance map (``base_x x base_y``) separating Regime A (no under-table tuck,
     ``base_y <= -1.162 m``) from Regime B (under-table chassis tuck, ``57 mm`` apron clearance).
  2. Multiprocess closed-loop physics sweep over candidate fixed standing poses and stratified
     randomized tabletop tank drop poses ``(tank_x, tank_y, tank_yaw)``.
  3. Optional cross-check against real ``+Y`` curved-chute drop distributions (``CHUTE_RANDOM``).
  4. Automated JSON report, 4-panel feasibility heatmap figure, and visual rollout storyboard.

Usage::

    PYTHONPATH=$(pwd):$(pwd)/feibian/tank_deflash .venv-sim/bin/python \
        feibian/tank_deflash/eval_95cm_feasibility.py --workers 4 --samples-per-stance 40
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from feibian.tank_deflash.front_pull_controller import (
    FrontPullConfig,
    FrontPullController,
    FrontTargetBox,
)
from feibian.tank_deflash.pose_solver import TankPoseSE2
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, TaskConfig
from feibian.tank_deflash.tank_spawn import (
    TankSpawnMode,
    TankSpawnSpec,
    is_table_pose_valid,
)

DEFAULT_OUT_DIR = Path("feibian/tank_deflash/out/feasibility_95cm")
TABLE_Y_EDGE_M = -0.82
CHASSIS_RADIUS_M = 0.342
NO_TUCK_BASE_Y_MAX_M = TABLE_Y_EDGE_M - CHASSIS_RADIUS_M  # -1.162 m


def _torso_q_for_base_y(base_y: float) -> tuple[float, float, float]:
    """Select collision-free working torso lean (reduces lean automatically for deep under-table tuck)."""
    if base_y <= -1.03:
        return (-0.42, 0.38, 0.04)
    if base_y <= -0.96:
        return (-0.12, 0.11, 0.01)
    return (0.0, 0.0, 0.0)


def compute_standing_clearance_map(
    scene_xml: Path,
    *,
    bx_vals: np.ndarray,
    by_vals: np.ndarray,
    base_yaw_rad: float = math.pi / 2.0,
) -> dict[str, Any]:
    """Compute exact ``mj_geomDistance`` between Cruzr S2 body/base and the 95 cm table."""
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    bx_adr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "base_x_joint")])
    by_adr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "base_y_joint")])
    bw_adr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "base_yaw_joint")])
    lq_adrs = [
        int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"lifter_pitch_{i}_joint")])
        for i in (1, 2, 3)
    ]

    tbl_gids = [
        gi for gi in range(m.ngeom) if m.geom_contype[gi] > 0 and (m.geom(gi).name or "").startswith("table_")
    ]
    rob_gids = [
        gi
        for gi in range(m.ngeom)
        if m.geom_contype[gi] > 0
        and any(
            k in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gi])) or "")
            for k in ("base_link", "lifter", "waist", "torso", "head")
        )
    ]
    ft = np.zeros(6, dtype=np.float64)

    dist_work = np.zeros((len(by_vals), len(bx_vals)), dtype=np.float64)
    dist_adaptive = np.zeros((len(by_vals), len(bx_vals)), dtype=np.float64)

    for iy, by in enumerate(by_vals):
        for ix, bx in enumerate(bx_vals):
            for grid, tq in (
                (dist_work, (-0.42, 0.38, 0.04)),
                (dist_adaptive, _torso_q_for_base_y(float(by))),
            ):
                d.qpos[:] = 0.0
                d.qpos[bx_adr] = float(bx)
                d.qpos[by_adr] = float(by)
                d.qpos[bw_adr] = float(base_yaw_rad)
                for adr, val in zip(lq_adrs, tq):
                    d.qpos[adr] = float(val)
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                dmin = 1.0
                for gi in rob_gids:
                    for tg in tbl_gids:
                        v = float(mujoco.mj_geomDistance(m, d, gi, tg, dmin, ft))
                        if v < dmin:
                            dmin = v
                grid[iy, ix] = dmin

    return {
        "bx_vals": [round(float(v), 4) for v in bx_vals],
        "by_vals": [round(float(v), 4) for v in by_vals],
        "dist_work_m": np.round(dist_work, 4).tolist(),
        "dist_adaptive_m": np.round(dist_adaptive, 4).tolist(),
        "no_tuck_base_y_max_m": NO_TUCK_BASE_Y_MAX_M,
        "table_y_edge_m": TABLE_Y_EDGE_M,
    }


def generate_stratified_drop_poses(
    *,
    n_samples: int,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    yaw_range_deg: tuple[float, float],
    seed: int = 2026,
) -> list[tuple[float, float, float]]:
    """Generate deterministic stratified collision-free tabletop tank poses ``(x, y, yaw_rad)``."""
    rng = np.random.default_rng(int(seed))
    with TankDeflashTask(TaskConfig(gripper_mode="lpg300_95cm_front")) as task:
        geom = task.spawn_geometry
        spec = TankSpawnSpec(
            mode=TankSpawnMode.TABLE_RANDOM,
            x_range=x_range,
            y_range=y_range,
            yaw_range_deg=yaw_range_deg,
            table_margin_m=0.015,
            obstacle_clearance_m=0.015,
            flash_obstacle_clearance_m=0.010,
        )

        # Stratified Latin-Hypercube over (x, y, yaw) with rejection fallback for guaranteed table support.
        poses: list[tuple[float, float, float]] = []
        n_y = max(4, int(round(math.sqrt(n_samples))))
        n_x = max(3, int(math.ceil(n_samples / float(n_y))))
        y_edges = np.linspace(y_range[0], y_range[1], n_y + 1)
        x_edges = np.linspace(x_range[0], x_range[1], n_x + 1)

        cells: list[tuple[int, int]] = [(ix, iy) for iy in range(n_y) for ix in range(n_x)]
        rng.shuffle(cells)

        for ix, iy in cells:
            if len(poses) >= n_samples:
                break
            x0, x1 = float(x_edges[ix]), float(x_edges[ix + 1])
            y0, y1 = float(y_edges[iy]), float(y_edges[iy + 1])
            for _ in range(40):
                tx = float(rng.uniform(x0, x1))
                ty = float(rng.uniform(y0, y1))
                yw = math.radians(float(rng.uniform(yaw_range_deg[0], yaw_range_deg[1])))
                if is_table_pose_valid(geom, tx, ty, yw, spec):
                    poses.append((round(tx, 4), round(ty, 4), round(yw, 5)))
                    break

        # Top up with uniform valid samples if boundary cells were rejected by table support.
        attempts = 0
        while len(poses) < n_samples and attempts < n_samples * 80:
            attempts += 1
            tx = float(rng.uniform(x_range[0], x_range[1]))
            ty = float(rng.uniform(y_range[0], y_range[1]))
            yw = math.radians(float(rng.uniform(yaw_range_deg[0], yaw_range_deg[1])))
            if is_table_pose_valid(geom, tx, ty, yw, spec):
                poses.append((round(tx, 4), round(ty, 4), round(yw, 5)))

    return poses


def _eval_stance_chunk(
    args: tuple[
        tuple[float, float, float],
        list[tuple[int, tuple[float, float, float]]],
        dict[str, Any],
    ],
) -> list[dict[str, Any]]:
    """Worker process evaluating a chunk of tank drop poses for one fixed initial robot stance."""
    base_se2, indexed_poses, opts = args
    torso_q = _torso_q_for_base_y(base_se2[1])
    cfg_task = TaskConfig(
        gripper_mode="lpg300_95cm_front",
        initial_base_se2=base_se2,
        torso_work_q=torso_q,
    )
    pull_cfg = FrontPullConfig(
        max_strokes=int(opts.get("max_strokes", 3)),
        max_steps_per_stroke=int(opts.get("max_steps_per_stroke", 260)),
    )
    tbox = FrontTargetBox(
        x_center=float(base_se2[0]),
        x_half_width=float(opts.get("target_x_tol", 0.08)),
        y_min=float(opts.get("target_y_min", -0.36)),
        y_max=float(opts.get("target_y_max", -0.20)),
        y_target=float(opts.get("target_y_target", -0.28)),
        yaw_target_deg=0.0,
        yaw_tol_deg=float(opts.get("target_yaw_tol_deg", 12.0)),
    )

    out: list[dict[str, Any]] = []
    with TankDeflashTask(cfg_task) as task:
        ctrl = FrontPullController(task, cfg=pull_cfg)
        for pid, tk_pose in indexed_poses:
            task.reset(seed=int(pid), randomize=False, tank_pose=tk_pose)
            res = ctrl.run(target_box=tbox)
            rec = res.to_dict()
            rec["pose_id"] = int(pid)
            rec["regime"] = "Regime_A_no_tuck" if base_se2[1] <= NO_TUCK_BASE_Y_MAX_M else "Regime_B_tuck"
            rec["chassis_gap_m"] = round(TABLE_Y_EDGE_M - (base_se2[1] + CHASSIS_RADIUS_M), 4)
            rec["center_to_edge_m"] = round(TABLE_Y_EDGE_M - base_se2[1], 4)
            rec["torso_work_q"] = list(torso_q)
            out.append(rec)
    return out


def _eval_chute_check(
    base_se2: tuple[float, float, float],
    n_chute_seeds: int,
    opts: dict[str, Any],
) -> list[dict[str, Any]]:
    """Drop tanks down the +Y chute (CHUTE_RANDOM) and evaluate fixed-base alignment."""
    torso_q = _torso_q_for_base_y(base_se2[1])
    cfg_task = TaskConfig(
        gripper_mode="lpg300_95cm_front",
        initial_base_se2=base_se2,
        torso_work_q=torso_q,
        from_chute=True,
    )
    tbox = FrontTargetBox(
        x_center=float(base_se2[0]),
        x_half_width=float(opts.get("target_x_tol", 0.08)),
        y_min=float(opts.get("target_y_min", -0.36)),
        y_max=float(opts.get("target_y_max", -0.20)),
        y_target=float(opts.get("target_y_target", -0.28)),
        yaw_target_deg=0.0,
        yaw_tol_deg=float(opts.get("target_yaw_tol_deg", 12.0)),
    )
    chute_spec = TankSpawnSpec(mode=TankSpawnMode.CHUTE_RANDOM)
    records: list[dict[str, Any]] = []
    with TankDeflashTask(cfg_task) as task:
        ctrl = FrontPullController(task)
        for seed in range(n_chute_seeds):
            task.reset(seed=seed, randomize=False, from_chute=True, tank_spawn=chute_spec)
            slide = task.wait_for_tank_slide_down(max_time_s=4.5)
            tk_land = TankPoseSE2.from_task(task)
            res = ctrl.run(target_box=tbox)
            rec = res.to_dict()
            rec["chute_seed"] = int(seed)
            rec["chute_slide"] = slide
            rec["land_pose"] = [round(tk_land.x, 4), round(tk_land.y, 4), round(tk_land.yaw_deg, 2)]
            records.append(rec)
    return records


def summarize_stance(base_se2: tuple[float, float, float], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute feasible bounding boxes, depth reach, and failure histograms for one fixed stance."""
    n = len(rows)
    ok_rows = [r for r in rows if r["success"]]
    n_ok = len(ok_rows)
    hist: dict[str, int] = {}
    for r in rows:
        key = "success" if r["success"] else str(r["failure_reason"]).split("(")[0]
        hist[key] = hist.get(key, 0) + 1

    if ok_rows:
        xs = [float(r["initial_pose"][0]) for r in ok_rows]
        ys = [float(r["initial_pose"][1]) for r in ok_rows]
        yaws = [float(r["initial_pose"][2]) for r in ok_rows]
        feasible_box = {
            "x_range_m": [round(min(xs), 3), round(max(xs), 3)],
            "y_range_m": [round(min(ys), 3), round(max(ys), 3)],
            "max_depth_from_edge_m": round(max(ys) - TABLE_Y_EDGE_M, 3),
            "yaw_range_deg": [round(min(yaws), 1), round(max(yaws), 1)],
            "max_abs_yaw_deg": round(max(abs(v) for v in yaws), 1),
            "mean_strokes": round(float(np.mean([r["strokes"] for r in ok_rows])), 2),
            "mean_duration_s": round(float(np.mean([r["duration_s"] for r in ok_rows])), 2),
            "max_peak_force_n": round(max(float(r["peak_single_arm_force_n"]) for r in ok_rows), 1),
        }
    else:
        feasible_box = {
            "x_range_m": None,
            "y_range_m": None,
            "max_depth_from_edge_m": 0.0,
            "yaw_range_deg": None,
            "max_abs_yaw_deg": 0.0,
            "mean_strokes": 0.0,
            "mean_duration_s": 0.0,
            "max_peak_force_n": 0.0,
        }

    return {
        "base_se2": [round(base_se2[0], 4), round(base_se2[1], 4), round(math.degrees(base_se2[2]), 1)],
        "regime": "Regime_A_no_tuck" if base_se2[1] <= NO_TUCK_BASE_Y_MAX_M else "Regime_B_tuck",
        "center_to_edge_m": round(TABLE_Y_EDGE_M - base_se2[1], 4),
        "chassis_gap_m": round(TABLE_Y_EDGE_M - (base_se2[1] + CHASSIS_RADIUS_M), 4),
        "n_trials": n,
        "n_success": n_ok,
        "success_rate_pct": round(100.0 * n_ok / max(n, 1), 1),
        "feasible_box": feasible_box,
        "outcome_histogram": hist,
    }


def render_feasibility_figure(
    clearance: dict[str, Any],
    summaries: list[dict[str, Any]],
    all_rows_by_stance: dict[str, list[dict[str, Any]]],
    out_png: Path,
) -> None:
    """Create a 4-panel feasibility summary figure covering stance clearance, XY drop zones, depth, and yaw."""
    fig = plt.figure(figsize=(18, 12), dpi=150)
    gs = fig.add_gridspec(2, 2, hspace=0.30, wspace=0.25)

    # Panel 1: Robot Standing Clearance Map (base_x x base_y)
    ax1 = fig.add_subplot(gs[0, 0])
    bxs = np.asarray(clearance["bx_vals"])
    bys = np.asarray(clearance["by_vals"])
    dist_cm = np.asarray(clearance["dist_adaptive_m"]) * 100.0
    im = ax1.contourf(bxs, bys, dist_cm, levels=np.linspace(-4, 24, 15), cmap="RdYlGn", extend="both")
    ax1.contour(bxs, bys, dist_cm, levels=[0.0, 2.0], colors=["black", "navy"], linewidths=[2.0, 1.2], linestyles=["-", "--"])
    ax1.axhline(NO_TUCK_BASE_Y_MAX_M, color="tab:blue", linestyle="--", linewidth=1.8, label="No-tuck limit (y=-1.162m)")
    ax1.axhline(TABLE_Y_EDGE_M, color="dimgray", linestyle="-", linewidth=2.0, label="Table -Y edge (y=-0.82m)")
    # Mark tested stances
    for s in summaries:
        bx, by = s["base_se2"][0], s["base_se2"][1]
        ax1.scatter([bx], [by], s=70, c="white", edgecolors="black", zorder=5)
        ax1.annotate(f"{s['success_rate_pct']:.0f}%", (bx + 0.02, by - 0.015), fontsize=8, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, shrink=0.92)
    cbar.set_label("Min robot-table clearance (cm)")
    ax1.set_title("1. Robot Standing Clearance Map (95 cm Table, Yaw=+90°)")
    ax1.set_xlabel("Robot base_x (m) [Chute center = 0.90 m]")
    ax1.set_ylabel("Robot base_y (m)")
    ax1.legend(loc="lower left", fontsize=8)
    ax1.grid(alpha=0.25)

    # Panel 2: Success Rate & Max Reachable Tabletop Depth vs base_y (at base_x=0.90)
    ax2 = fig.add_subplot(gs[0, 1])
    center_summaries = sorted(
        [s for s in summaries if abs(s["base_se2"][0] - 0.90) < 0.02],
        key=lambda item: item["base_se2"][1],
    )
    by_s = [s["base_se2"][1] for s in center_summaries]
    sr_s = [s["success_rate_pct"] for s in center_summaries]
    depth_s = [s["feasible_box"]["max_depth_from_edge_m"] * 100.0 for s in center_summaries]

    ax2.axvspan(min(by_s) - 0.03, NO_TUCK_BASE_Y_MAX_M, color="#e8f1fa", alpha=0.65, label="Regime A (no under-table tuck)")
    ax2.axvspan(NO_TUCK_BASE_Y_MAX_M, max(by_s) + 0.03, color="#eaf7ea", alpha=0.65, label="Regime B (under-table tuck)")
    ax2.axvline(NO_TUCK_BASE_Y_MAX_M, color="tab:blue", linestyle="--", linewidth=1.6)
    l1 = ax2.plot(by_s, sr_s, "o-", color="tab:green", linewidth=2.2, markersize=7, label="Pullback success rate (%)")
    ax2.set_xlabel("Robot base_y (m) [closer to 0 = closer to -Y edge]")
    ax2.set_ylabel("Pullback & Align Success Rate (%)", color="tab:green")
    ax2.set_ylim(-5, 108)
    ax2.grid(alpha=0.25)
    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(by_s, depth_s, "s--", color="tab:orange", linewidth=2.0, markersize=6, label="Max feasible tank depth from -Y edge (cm)")
    ax2_r.set_ylabel("Max Feasible Tank-Center Depth from -Y Edge (cm)", color="tab:orange")
    ax2_r.set_ylim(0, 130)
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc="upper left", fontsize=8)
    ax2.set_title("2. Feasibility vs Robot Distance to 95 cm Table (base_x=0.90 m)")

    # Panel 3: 2D Tank Drop-Zone Feasible Map (Best Regime A vs Best Regime B)
    ax3 = fig.add_subplot(gs[1, 0])
    reg_a = [s for s in center_summaries if s["regime"] == "Regime_A_no_tuck"]
    reg_b = [s for s in center_summaries if s["regime"] == "Regime_B_tuck"]
    best_a = max(reg_a, key=lambda s: s["success_rate_pct"]) if reg_a else None
    best_b = max(reg_b, key=lambda s: s["success_rate_pct"]) if reg_b else None

    # Draw 95 cm workbench outline & target box
    ax3.add_patch(mpatches.Rectangle((0.34, -0.82), 1.26, 1.60, fill=True, facecolor="#f4f6f8", edgecolor="black", linewidth=1.6))
    ax3.add_patch(mpatches.Rectangle((0.82, -0.36), 0.16, 0.16, fill=True, facecolor="#d7f3d7", edgecolor="green", linewidth=1.8, linestyle="--", label="Target Box (x=0.90±0.08, y∈[-0.36,-0.20])"))

    def _key(s: dict[str, Any]) -> str:
        return f"{s['base_se2'][0]:.2f}_{s['base_se2'][1]:.2f}"

    if best_b is not None:
        rows_b = all_rows_by_stance[_key(best_b)]
        ok_b = [r for r in rows_b if r["success"]]
        fail_b = [r for r in rows_b if not r["success"]]
        if fail_b:
            ax3.scatter([r["initial_pose"][0] for r in fail_b], [r["initial_pose"][1] for r in fail_b], c="lightcoral", marker="x", s=45, alpha=0.7, label=f"Fail @ Regime B (y={best_b['base_se2'][1]:.2f})")
        if ok_b:
            ax3.scatter([r["initial_pose"][0] for r in ok_b], [r["initial_pose"][1] for r in ok_b], c="tab:green", marker="o", s=55, alpha=0.85, label=f"Pass @ Regime B (y={best_b['base_se2'][1]:.2f}, {best_b['success_rate_pct']:.0f}%)")
    if best_a is not None:
        rows_a = all_rows_by_stance[_key(best_a)]
        ok_a = [r for r in rows_a if r["success"]]
        if ok_a:
            ax3.scatter([r["initial_pose"][0] for r in ok_a], [r["initial_pose"][1] for r in ok_a], facecolors="none", edgecolors="tab:blue", marker="D", s=80, linewidths=1.6, label=f"Pass @ Regime A (y={best_a['base_se2'][1]:.2f}, {best_a['success_rate_pct']:.0f}%)")

    ax3.set_xlim(0.28, 1.66)
    ax3.set_ylim(-0.90, 0.65)
    ax3.set_xlabel("Initial tank_x (m)")
    ax3.set_ylabel("Initial tank_y (m) [Chute at +Y = +0.78 m]")
    ax3.set_title("3. Feasible Initial Tank Drop Zone on 95 cm Workbench")
    ax3.legend(loc="upper right", fontsize=7.5)
    ax3.grid(alpha=0.25)

    # Panel 4: Yaw Tolerance Curve (Success Rate vs |initial_yaw|)
    ax4 = fig.add_subplot(gs[1, 1])
    yaw_bins = [(0, 15), (15, 30), (30, 45), (45, 65)]
    bin_labels = [f"{lo}°-{hi}°" for lo, hi in yaw_bins]
    x_pos = np.arange(len(yaw_bins))
    width = 0.34
    for offset, st, color, tag in (
        (-width / 2, best_b, "tab:green", "Best Regime B (tuck)"),
        (+width / 2, best_a, "tab:blue", "Best Regime A (no tuck)"),
    ):
        if st is None:
            continue
        rows = all_rows_by_stance[_key(st)]
        rates = []
        for lo, hi in yaw_bins:
            sub = [r for r in rows if lo <= abs(float(r["initial_pose"][2])) < hi]
            rates.append(100.0 * sum(1 for r in sub if r["success"]) / max(len(sub), 1))
        ax4.bar(x_pos + offset, rates, width=width, color=color, alpha=0.85, label=f"{tag} (by={st['base_se2'][1]:.2f})")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(bin_labels)
    ax4.set_ylim(0, 110)
    ax4.set_xlabel("|Initial tank_yaw| bin (deg)")
    ax4.set_ylabel("Success rate (%)")
    ax4.set_title("4. Pullback & Alignment Success vs Initial Tank Yaw")
    ax4.legend(loc="upper right", fontsize=8)
    ax4.grid(axis="y", alpha=0.25)

    fig.suptitle("95 cm Front-Facing Real2Sim2Real Feasibility Study (Cruzr S2 Fixed Base, Yaw=+90°)", fontsize=14, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[feasibility] saved summary figure -> {out_png}")


def record_sample_rollouts(
    samples: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]],
    out_dir: Path,
    opts: dict[str, Any],
) -> list[dict[str, Any]]:
    """Record visual storyboard PNG + MP4 for representative successful trials."""
    import imageio.v2 as iio

    saved: list[dict[str, Any]] = []
    storyboard_rows: list[np.ndarray] = []

    for label, base_se2, tk_pose in samples:
        torso_q = _torso_q_for_base_y(base_se2[1])
        frames: list[np.ndarray] = []
        with TankDeflashTask(
            TaskConfig(gripper_mode="lpg300_95cm_front", initial_base_se2=base_se2, torso_work_q=torso_q)
        ) as task:
            task.reset(seed=0, randomize=False, tank_pose=tk_pose)

            def _snap() -> None:
                im_f = task.render("front_station_cam", width=640, height=480, backend="classic")
                im_o = task.render("overhead", width=640, height=480, backend="classic")
                frames.append(np.hstack([im_f, im_o]))

            ctrl = FrontPullController(
                task,
                cfg=FrontPullConfig(
                    max_strokes=int(opts.get("max_strokes", 3)),
                    max_steps_per_stroke=int(opts.get("max_steps_per_stroke", 260)),
                    record_every=4,
                ),
                on_frame=_snap,
            )
            res = ctrl.run(target_box=FrontTargetBox(x_center=base_se2[0]))
            _snap()

        mp4_path = out_dir / f"rollout_{label}.mp4"
        if frames:
            iio.mimwrite(
                mp4_path,
                frames,
                fps=20,
                codec="libx264",
                pixelformat="yuv420p",
                output_params=["-crf", "18", "-movflags", "+faststart"],
            )
            picks = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, 4, dtype=int)]
            thumbs = [np.asarray(Image.fromarray(f).resize((640, 240), Image.Resampling.LANCZOS)) for f in picks]
            strip = np.hstack(thumbs)
            im_s = Image.fromarray(strip)
            draw = ImageDraw.Draw(im_s)
            txt = f"{label} | base=({base_se2[0]:.2f},{base_se2[1]:.2f}) | init={res.initial_pose} -> final={res.final_pose} | ok={res.success} ({res.modes_used})"
            draw.rectangle([0, 0, strip.shape[1], 24], fill=(20, 24, 30))
            draw.text((8, 4), txt, fill=(255, 255, 255))
            storyboard_rows.append(np.asarray(im_s))
        saved.append({"label": label, "mp4": str(mp4_path), "result": res.to_dict()})

    if storyboard_rows:
        sb_path = out_dir / "rollout_storyboard.png"
        Image.fromarray(np.vstack(storyboard_rows)).save(sb_path)
        print(f"[feasibility] saved rollout storyboard -> {sb_path}")
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate 95 cm front-facing robot-table pullback feasibility.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--samples-per-stance", type=int, default=36)
    ap.add_argument("--base-y-list", type=str, default="-0.98,-1.06,-1.12,-1.18,-1.24,-1.32,-1.40")
    ap.add_argument("--lateral-base-x-list", type=str, default="0.80,1.00,1.10")
    ap.add_argument("--x-range", type=float, nargs=2, default=(0.55, 1.30))
    ap.add_argument("--y-range", type=float, nargs=2, default=(-0.45, 0.45))
    ap.add_argument("--yaw-range", type=float, nargs=2, default=(-60.0, 60.0))
    ap.add_argument("--include-chute-check", action="store_true")
    ap.add_argument("--chute-seeds", type=int, default=8)
    ap.add_argument("--record-samples", type=int, default=2)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_xml = Path("feibian/tank_deflash/assets/scene_95cm_front/tank_deflash_95cm_front.xml")

    print("[feasibility] 1/4 Computing exact robot-table standing clearance map...", flush=True)
    clearance = compute_standing_clearance_map(
        scene_xml,
        bx_vals=np.linspace(0.45, 1.45, 21),
        by_vals=np.linspace(-1.46, -0.88, 30),
    )

    print(f"[feasibility] 2/4 Generating {args.samples_per_stance} stratified collision-free drop poses...", flush=True)
    drop_poses = generate_stratified_drop_poses(
        n_samples=int(args.samples_per_stance),
        x_range=(float(args.x_range[0]), float(args.x_range[1])),
        y_range=(float(args.y_range[0]), float(args.y_range[1])),
        yaw_range_deg=(float(args.yaw_range[0]), float(args.yaw_range[1])),
    )
    print(f"[feasibility] sampled {len(drop_poses)} valid tabletop drop poses.", flush=True)

    base_y_list = [float(v.strip()) for v in args.base_y_list.split(",") if v.strip()]
    stances: list[tuple[float, float, float]] = [(0.90, by, math.pi / 2.0) for by in base_y_list]
    opts: dict[str, Any] = {"max_strokes": 5, "max_steps_per_stroke": 280}

    print(f"[feasibility] 3/4 Running closed-loop physics sweep across {len(stances)} stances x {len(drop_poses)} poses ({args.workers} workers)...", flush=True)
    all_rows_by_stance: dict[str, list[dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []

    def _run_stance(st: tuple[float, float, float]) -> list[dict[str, Any]]:
        indexed = list(enumerate(drop_poses))
        n_w = max(1, min(int(args.workers), len(indexed)))
        if n_w == 1:
            return _eval_stance_chunk((st, indexed, opts))
        chunks = [indexed[i::n_w] for i in range(n_w) if indexed[i::n_w]]
        rows_st: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            futs = [pool.submit(_eval_stance_chunk, (st, ch, opts)) for ch in chunks]
            for fut in as_completed(futs):
                rows_st.extend(fut.result())
        rows_st.sort(key=lambda r: int(r["pose_id"]))
        return rows_st

    for st in stances:
        rows_st = _run_stance(st)
        key = f"{st[0]:.2f}_{st[1]:.2f}"
        all_rows_by_stance[key] = rows_st
        sm = summarize_stance(st, rows_st)
        summaries.append(sm)
        print(
            f"  stance base=({st[0]:.2f}, {st[1]:+.2f}) [{sm['regime']:16s}]: "
            f"{sm['n_success']:2d}/{sm['n_trials']} ({sm['success_rate_pct']:5.1f}%) "
            f"depth={sm['feasible_box']['max_depth_from_edge_m']*100:4.1f}cm "
            f"yaw={sm['feasible_box']['yaw_range_deg']} hist={sm['outcome_histogram']}",
            flush=True,
        )

    # Lateral base_x sensitivity check at best Regime B & best Regime A base_y.
    reg_b_s = [s for s in summaries if s["regime"] == "Regime_B_tuck"]
    best_by = max(reg_b_s, key=lambda s: s["success_rate_pct"])["base_se2"][1] if reg_b_s else base_y_list[0]
    lat_xs = [float(v.strip()) for v in args.lateral_base_x_list.split(",") if v.strip()]
    lateral_summaries: list[dict[str, Any]] = []
    for bx_lat in lat_xs:
        st_lat = (bx_lat, float(best_by), math.pi / 2.0)
        rows_lat = _run_stance(st_lat)
        key_lat = f"{st_lat[0]:.2f}_{st_lat[1]:.2f}"
        all_rows_by_stance[key_lat] = rows_lat
        sm_lat = summarize_stance(st_lat, rows_lat)
        lateral_summaries.append(sm_lat)
        print(
            f"  lateral base=({st_lat[0]:.2f}, {st_lat[1]:+.2f}): "
            f"{sm_lat['n_success']:2d}/{sm_lat['n_trials']} ({sm_lat['success_rate_pct']:5.1f}%)",
            flush=True,
        )

    chute_report: dict[str, Any] | None = None
    if args.include_chute_check:
        reg_a_s = [s for s in summaries if s["regime"] == "Regime_A_no_tuck"]
        best_a = max(reg_a_s, key=lambda s: s["success_rate_pct"]) if reg_a_s else None
        best_b = max(reg_b_s, key=lambda s: s["success_rate_pct"]) if reg_b_s else None
        chute_report = {}
        for tag, st_sm in (("best_regime_b", best_b), ("best_regime_a", best_a)):
            if st_sm is None:
                continue
            st_pose = (float(st_sm["base_se2"][0]), float(st_sm["base_se2"][1]), math.pi / 2.0)
            c_rows = _eval_chute_check(st_pose, int(args.chute_seeds), opts)
            n_ok = sum(1 for r in c_rows if r["success"])
            chute_report[tag] = {
                "base_se2": st_sm["base_se2"],
                "n_chute_seeds": len(c_rows),
                "n_success": n_ok,
                "success_rate_pct": round(100.0 * n_ok / max(len(c_rows), 1), 1),
                "trials": c_rows,
            }
            print(f"  chute check [{tag} @ {st_sm['base_se2'][:2]}]: {n_ok}/{len(c_rows)} passed", flush=True)

    print("[feasibility] 4/4 Rendering feasibility plots and representative rollouts...", flush=True)
    render_feasibility_figure(
        clearance, summaries, all_rows_by_stance, out_dir / "feasibility_summary.png"
    )

    recorded: list[dict[str, Any]] = []
    if args.record_samples > 0:
        sample_specs: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = []
        reg_a_s = [s for s in summaries if s["regime"] == "Regime_A_no_tuck"]
        for tag, pool_s in (("regime_b", reg_b_s), ("regime_a", reg_a_s)):
            if not pool_s:
                continue
            best_s = max(pool_s, key=lambda s: s["success_rate_pct"])
            key = f"{best_s['base_se2'][0]:.2f}_{best_s['base_se2'][1]:.2f}"
            ok_candidates = [r for r in all_rows_by_stance[key] if r["success"] and r["strokes"] >= 1]
            ok_candidates.sort(key=lambda r: float(r["initial_pose"][1]), reverse=True)
            if ok_candidates:
                pick = ok_candidates[0]
                ip = pick["initial_pose"]
                sample_specs.append(
                    (
                        f"{tag}_by{abs(best_s['base_se2'][1]):.2f}",
                        (float(best_s["base_se2"][0]), float(best_s["base_se2"][1]), math.pi / 2.0),
                        (float(ip[0]), float(ip[1]), math.radians(float(ip[2]))),
                    )
                )
        if sample_specs:
            recorded = record_sample_rollouts(sample_specs[: int(args.record_samples)], out_dir, opts)

    report = {
        "scene_xml": str(scene_xml),
        "wall_s": round(time.perf_counter() - t0, 2),
        "drop_pose_spec": {
            "n_samples": len(drop_poses),
            "x_range_m": list(args.x_range),
            "y_range_m": list(args.y_range),
            "yaw_range_deg": list(args.yaw_range),
        },
        "target_box_default": {
            "x_half_width_m": 0.08,
            "y_range_m": [-0.36, -0.20],
            "yaw_tol_deg": 12.0,
        },
        "standing_clearance_map": clearance,
        "stance_summaries": summaries,
        "lateral_summaries": lateral_summaries,
        "chute_check": chute_report,
        "recorded_samples": recorded,
        "trials_by_stance": all_rows_by_stance,
    }
    res_json = out_dir / "feasibility_results.json"
    res_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[feasibility] DONE in {report['wall_s']} s -> {res_json}", flush=True)


if __name__ == "__main__":
    main()
