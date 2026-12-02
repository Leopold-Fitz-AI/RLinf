# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Modular, strictly zero-privileged-pose wide tabletop full-cycle evaluator.

Wires together:
  - ``wide_rgb_localizer`` (Stage A front RGB + Stage B wrist RGB overhead refinement)
  - ``wide_coarse_transit`` (robot-only kinematics, high-clearance arcs, P5/P8/P9/P10/P11)
  - ``wide_relative_switcher`` (world-XY-free relative phase state machine + finger guards)
  - ``wide_se2_local_skill`` (SE(2)-invariant ``WideP1P2GraspController`` + ``WristSE2LocalSkill`` for P4/P7)

Preserves pure friction MuJoCo 4.0 (``weld=False``, ``attachment_active=False``,
``teacher_planner_used=False``) and all ``PolicyExecutor`` safety guards. Telemetry reads
(``task.object_pose``, ``task.insertion_metrics``) are strictly isolated AFTER action output
and never enter perception, switching, transit, or local control.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace as dc_replace
from pathlib import Path

import av
import numpy as np
import torch

ROOT = Path("/vla-cd/jy/v12b_usb_cycle_v1")
EXP12 = ROOT / "clean_rel256_phase12_v1"
EXP13 = ROOT / "clean_rel256_phase13_v1"
H2 = ROOT / "holder_v2_rlt"

for _p in [
    "/root/v12b_usb_cycle_v1/runtime",
    str(H2 / "code"),
    str(EXP12 / "code"),
    str(EXP13 / "code"),
    str(EXP13 / "dependencies"),
    str(EXP13 / "rlinf"),
    str(ROOT),
    str(ROOT / "approach_audit_v1"),
    str(ROOT / "revisions/teacher_axis_return_v1"),
    "/root/v12b_usb_cycle_v1/base_code/scripts",
    "/root/v12b_usb_cycle_v1/base_code/src",
    "/tmp/wide_perception_dev",
    "/tmp/wide_control_dev",
]:
    if _p not in sys.path:
        sys.path.append(_p)

from policy_executor import PolicyExecutor

try:
    from . import wide_rgb_localizer as wloc
    from .wide_coarse_transit import (
        RobotOnlyKinematics,
        WideCoarseTransit,
        should_record_p0_trace,
        step_axial_z_jacobian,
        step_home_brake,
        step_smooth_release,
    )
    from .wide_relative_switcher import (
        WideRelativeSwitcher,
        clamp_gripper_command,
        compute_fq_slam_guard,
    )
    from .wide_se2_local_skill import (
        WideP1P2GraspController,
        WristSE2LocalSkill,
        close_wrist_hires_renderer,
        load_wrist_se2_actor,
    )
    from .wide_types import (
        BLIND_TABLE_Z_SAFETY_PAD_M,
        TABLE_NORMAL,
        Z_CLEAR_ABOVE_PLUG_REL_M,
        Z_HOLDER_HOVER_REL_M,
        Z_HOLDER_INSPECT_BLIND_MIN,
        Z_HOLDER_INSPECT_REL_M,
        Z_OVER_TABLE_FLOOR_REL_M,
        Z_SOCKET_HOVER_REL_M,
        Z_SOCKET_INSPECT_REL_M,
        Z_SOCKET_TRANSIT_REL_M,
        TargetEstimate2D,
        TransitPlan,
        TransitStatus,
        resolve_table_normal,
        resolve_table_z,
        table_z_at,
        tool_axial_axis,
    )
except ImportError:
    import wide_rgb_localizer as wloc
    from wide_coarse_transit import (
        RobotOnlyKinematics,
        WideCoarseTransit,
        should_record_p0_trace,
        step_axial_z_jacobian,
        step_home_brake,
        step_smooth_release,
    )
    from wide_relative_switcher import (
        WideRelativeSwitcher,
        clamp_gripper_command,
        compute_fq_slam_guard,
    )
    from wide_se2_local_skill import (
        WideP1P2GraspController,
        WristSE2LocalSkill,
        close_wrist_hires_renderer,
        load_wrist_se2_actor,
    )
    from wide_types import (
        BLIND_TABLE_Z_SAFETY_PAD_M,
        TABLE_NORMAL,
        Z_CLEAR_ABOVE_PLUG_REL_M,
        Z_HOLDER_HOVER_REL_M,
        Z_HOLDER_INSPECT_BLIND_MIN,
        Z_HOLDER_INSPECT_REL_M,
        Z_OVER_TABLE_FLOOR_REL_M,
        Z_SOCKET_HOVER_REL_M,
        Z_SOCKET_INSPECT_REL_M,
        Z_SOCKET_TRANSIT_REL_M,
        TargetEstimate2D,
        TransitPlan,
        TransitStatus,
        resolve_table_normal,
        resolve_table_z,
        table_z_at,
        tool_axial_axis,
    )

CAMERAS = ("front", "left_wrist", "wrist")
_ARM_ACT_SLICE = slice(24, 31)


def _hover_target_for_tilt(
    est: TargetEstimate2D,
    normal: np.ndarray,
    dz_above_ref_m: float,
) -> TargetEstimate2D:
    """Shift hover XY along the tilt delta so approach stays collinear with the tilted bore axis.

    Bit-exact on nominal ``TABLE_NORMAL`` scenes where ``normal == TABLE_NORMAL``.
    """
    dn = np.asarray(normal, dtype=np.float64).reshape(3) - TABLE_NORMAL
    if float(np.hypot(dn[0], dn[1])) <= 1e-9:
        return est
    return dc_replace(
        est,
        xy_m=(
            float(est.xy_m[0]) + float(dz_above_ref_m) * float(dn[0]),
            float(est.xy_m[1]) + float(dz_above_ref_m) * float(dn[1]),
        ),
    )


class _HoldStubSkill:
    """Safe stationary placeholder when no P4 or P7 checkpoint is supplied."""

    free_drop_verified: bool = True
    p4_creeping: bool = False
    seat_frozen: bool = False
    needs_retract_retry: bool = False

    def measure_wrench(self, task, q_cur: np.ndarray, R_cur: np.ndarray) -> tuple[np.ndarray, float]:
        del task, q_cur, R_cur
        return np.zeros(6, dtype=np.float64), 0.0

    def reset_phase(
        self,
        phase: int,
        obs: dict,
        task,
        target_est: TargetEstimate2D | None = None,
        **kwargs,
    ) -> None:
        del phase, task, target_est, kwargs
        self._q_hold = np.asarray(obs["observation.state"][6:13], dtype=np.float32).copy()

    def compute_action(
        self,
        phase: int,
        step: int,
        obs: dict,
        task,
        fq_margin: np.ndarray,
        fq_slam_guard: bool,
        target_est: TargetEstimate2D | None = None,
        **kwargs,
    ) -> np.ndarray:
        cmd = np.zeros(8, dtype=np.float32)
        cmd[:7] = getattr(self, "_q_hold", np.asarray(obs["observation.state"][6:13], dtype=np.float32))
        cmd[7] = clamp_gripper_command(0.98 if phase in (4, 7) else 0.0, fq_margin, fq_slam_guard)
        return cmd


def _record_eval_telemetry(
    task,
    cur_phase: int,
    raw_st: np.ndarray,
    q_home0: np.ndarray,
    stats: dict[str, float],
) -> None:
    """Strictly eval-only ground-truth telemetry (NEVER passed to any controller/perception)."""
    if cur_phase == 4:
        met = task.insertion_metrics()
        stats["min_lat_p4"] = min(stats["min_lat_p4"], float(met["lateral_error_m"] * 1000.0))
        stats["max_dep_p4"] = max(stats["max_dep_p4"], float(met["depth_m"] * 1000.0))
    elif cur_phase == 7:
        tip, _ = task.object_pose()
        stats["min_holder_dz"] = min(stats["min_holder_dz"], float(abs(tip[2] - task.initial_tip[2]) * 1000.0))
    elif cur_phase >= 10:
        stats["min_home_err"] = min(stats["min_home_err"], float(np.max(np.abs(raw_st[6:13] - q_home0))))


def run_episode(
    sc: dict,
    run_dir: Path,
    args: argparse.Namespace,
    *,
    p4_bundle: tuple | None = None,
    p7_bundle: tuple | None = None,
    device: torch.device | None = None,
) -> dict:
    """Run one strictly zero-privileged-pose wide tabletop episode."""
    t0 = time.time()
    seed = int(sc["seed"])
    run_dir.mkdir(parents=True, exist_ok=True)
    env = PolicyExecutor(
        Path(sc["scene"]),
        run_dir,
        seed,
        brightness=float(sc.get("brightness", 1.0)),
        render=True,
    )
    video = None
    stream = None
    try:
        env.reset()
        task = env._task
        obs0 = env.observe()
        q_home0 = np.asarray(obs0["observation.state"][6:13], dtype=np.float32).copy()

        if args.save_video:
            video = av.open(str(run_dir / "rollout.mp4"), mode="w")
            stream = video.add_stream("h264", rate=25)
            stream.width = 224 * 3
            stream.height = 224
            stream.pix_fmt = "yuv420p"

        kin = RobotOnlyKinematics(task)
        transit = WideCoarseTransit(kin)
        sw = WideRelativeSwitcher(start_phase=0, max_grasp_retries=args.max_grasp_retries)

        p12_skill = WideP1P2GraspController(kin)
        dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        p4_skill = (
            WristSE2LocalSkill(kin, p4_bundle[0], p4_bundle[1], dev, subtask="p4_insert")
            if p4_bundle is not None
            else _HoldStubSkill()
        )
        p7_skill = (
            WristSE2LocalSkill(kin, p7_bundle[0], p7_bundle[1], dev, subtask="p7_holder", enable_p4_unjam=True)
            if p7_bundle is not None
            else _HoldStubSkill()
        )

        # Stage A: Coarse tabletop localization from front RGB + robot camera FK (zero privilege)
        t_loc_a = time.time()
        holder_est_a, socket_est_a = wloc.localize_coarse_front(task, obs0)
        dt_loc_a_ms = (time.time() - t_loc_a) * 1000.0
        holder_est: TargetEstimate2D = holder_est_a
        socket_est: TargetEstimate2D = socket_est_a
        z_holder_a = getattr(holder_est_a, "z_table_m", None)
        z_socket_a = getattr(socket_est_a, "z_table_m", None)
        z_holder_tbl = resolve_table_z(holder_est_a.xy_m, holder_est_a)
        z_socket_tbl = resolve_table_z(socket_est_a.xy_m, socket_est_a)
        loc_diag: dict[str, float | str | int | None] = dict(
            stage_a_ms=round(dt_loc_a_ms, 1),
            holder_a_conf=round(float(holder_est_a.confidence), 3),
            socket_a_conf=round(float(socket_est_a.confidence), 3),
            holder_a_slot=getattr(holder_est_a, "occupied_slot_idx", None),
            holder_a_z_m=round(float(z_holder_a), 5) if (z_holder_a is not None and np.isfinite(z_holder_a)) else None,
            socket_a_z_m=round(float(z_socket_a), 5) if (z_socket_a is not None and np.isfinite(z_socket_a)) else None,
        )

        # Conservative table-AABB safety ceiling during initial P0 transit (before Stage B).
        dz_a_h = (
            (z_holder_tbl - float(table_z_at(*holder_est_a.xy_m)))
            if (z_holder_a is not None and np.isfinite(z_holder_a))
            else 0.0
        )
        if z_holder_a is not None and np.isfinite(z_holder_a) and float(holder_est_a.confidence) >= 0.7:
            kin.set_table_z_ref(holder_est_a.xy_m, z_holder_tbl, safety_pad_m=0.018)
            p0_z_inspect = float(np.clip(z_holder_tbl + Z_HOLDER_INSPECT_REL_M, 0.790, 0.905))
        else:
            kin.set_table_z_offset(max(BLIND_TABLE_Z_SAFETY_PAD_M, dz_a_h + 0.012))
            p0_z_inspect = float(Z_HOLDER_INSPECT_BLIND_MIN)
        p0_z_high = min(0.914, p0_z_inspect + 0.012)
        active_plan: TransitPlan | None = transit.plan_home_to_holder_inspect(
            q_home0.astype(np.float64), holder_est_a, z_high=p0_z_high, z_inspect=p0_z_inspect
        )
        holder_normal = resolve_table_normal()
        socket_normal = resolve_table_normal()
        p0_refined = False
        p0_reinspect_done = False
        p0_prev_cand: TargetEstimate2D | None = None
        p3_refined = False
        last_transit_status: TransitStatus = TransitStatus(active=True, arrived=False)

        cur_phase = 0
        phase_step = 0
        p0_q_trace: list[np.ndarray] = [q_home0.astype(np.float64).copy()]
        q_tgt: np.ndarray = q_home0.astype(np.float64).copy()
        q_p8_hold: np.ndarray = q_home0.astype(np.float32).copy()
        p5_ik_wps: list[np.ndarray] = []
        p5_ik_idx: int = 0
        p9_ik_wps: list[np.ndarray] = []
        p9_ik_idx: int = 0
        p4_retry_stage: int = 0  # 0=none, 1=lifting, 2=descending
        p4_retry_count: int = 0
        p4_retry_settle: int = 0
        p4_retry_plan: TransitPlan | None = None
        prev_fq_min = 0.050
        step_done = 0

        stats = dict(
            min_lat_p4=float("inf"),
            max_dep_p4=float("-inf"),
            min_holder_dz=float("inf"),
            min_home_err=float("inf"),
        )

        for i in range(args.max_steps):
            obs = env.observe()
            raw_st = np.asarray(obs["observation.state"], dtype=np.float32)
            q_cur = raw_st[6:13].astype(np.float64)
            fq_qpos = np.asarray(task.d.qpos[task.fq], dtype=np.float32)
            fq_margin = np.asarray(fq_qpos - task.finger_lower, dtype=np.float32)
            fq_slam_guard, prev_fq_min = compute_fq_slam_guard(fq_margin, prev_fq_min)

            if cur_phase == 0 and (not p0_refined) and should_record_p0_trace(raw_st[:3], z_floor=p0_z_inspect - 0.002):
                p0_q_trace.append(q_cur.copy())

            f_est_n = None
            free_drop_ok: bool | None = None
            p4_creeping = False
            p4_seat_frozen = False
            p7_creeping = False
            if cur_phase == 4:
                _, R_cur = kin.fk(q_cur)
                _, f_est_n = p4_skill.measure_wrench(task, q_cur, R_cur)
                free_drop_ok = bool(getattr(p4_skill, "free_drop_verified", True))
                p4_creeping = bool(getattr(p4_skill, "p4_creeping", False))
                p4_seat_frozen = bool(getattr(p4_skill, "seat_frozen", False))
            elif cur_phase == 7:
                _, R_cur = kin.fk(q_cur)
                _, f_est_n = p7_skill.measure_wrench(task, q_cur, R_cur)
                free_drop_ok = bool(getattr(p7_skill, "free_drop_verified", True))
                p7_creeping = bool(getattr(p7_skill, "p7_creeping", False))

            sw_transit_status: TransitStatus | None = last_transit_status
            if cur_phase == 0 and not p0_refined:
                sw_transit_status = TransitStatus(active=True, arrived=False, reason="awaiting_stage_b_holder")
            elif cur_phase == 3 and not p3_refined:
                sw_transit_status = TransitStatus(active=True, arrived=False, reason="awaiting_stage_b_socket")

            active_z_table_ref = z_socket_tbl if cur_phase in (3, 4, 5) else z_holder_tbl
            new_phase, cmd_ov = sw.step_update(
                i,
                raw_st,
                fq_margin,
                q_home0,
                transit_status=sw_transit_status,
                fq_qpos=fq_qpos,
                f_est_n=f_est_n,
                free_drop_verified=free_drop_ok,
                p4_creeping=p4_creeping,
                p4_seat_frozen=p4_seat_frozen,
                p4_retrying=(cur_phase == 4 and p4_retry_stage > 0),
                p7_creeping=p7_creeping,
                z_table_ref=active_z_table_ref,
            )

            if new_phase != cur_phase:
                cur_phase = new_phase
                phase_step = 0
                q_tgt = q_cur.copy()
                last_transit_status = TransitStatus(active=False, arrived=False)
                active_plan = None
                p5_ik_wps = []
                p5_ik_idx = 0
                p9_ik_wps = []
                p9_ik_idx = 0
                p4_retry_stage = 0
                p4_retry_settle = 0
                p4_retry_plan = None

                if args.stop_after_phase is not None and cur_phase >= args.stop_after_phase:
                    break

                if cur_phase == 0:
                    kin.set_table_z_ref(holder_est.xy_m, z_holder_tbl)
                    z_holder_hover = z_holder_tbl + Z_HOLDER_HOVER_REL_M
                    holder_hover_est = _hover_target_for_tilt(
                        holder_est, holder_normal, Z_HOLDER_HOVER_REL_M - wloc.HOLDER_PLUG_TIP_Z_M
                    )
                    active_plan = transit.plan_vertical_align_and_descend(
                        q_cur, holder_hover_est, z_holder_hover, hold_usb=False, description="p0_retry_align"
                    )
                    last_transit_status = TransitStatus(active=True, arrived=False)
                elif cur_phase == 1:
                    kin.set_table_z_ref(holder_est.xy_m, z_holder_tbl)
                    p12_skill.reset_phase(1, obs, task, target_est=holder_est, z_table_ref=z_holder_tbl)
                elif cur_phase == 2:
                    kin.set_table_z_ref(holder_est.xy_m, z_holder_tbl)
                    p12_skill.reset_phase(2, obs, task, target_est=holder_est, z_table_ref=z_holder_tbl)
                elif cur_phase == 3:
                    p3_refined = False
                    has_z_sock_a = z_socket_a is not None and np.isfinite(z_socket_a)
                    z_sock_prior_a = (
                        resolve_table_z(socket_est_a.xy_m, socket_est_a)
                        if has_z_sock_a
                        else z_holder_tbl
                    )
                    # Conservative ceiling accounts for up to ±4 deg table tilt across 300 mm separation.
                    z_sock_base = max(z_holder_tbl, z_sock_prior_a) if not has_z_sock_a else z_sock_prior_a
                    z_sock_ceiling = (
                        max(z_holder_tbl, z_sock_prior_a) + 0.012
                        if has_z_sock_a
                        else z_holder_tbl + 0.024
                    )
                    z_socket_tbl = z_sock_prior_a
                    kin.set_table_z_ref(socket_est_a.xy_m, z_sock_ceiling)
                    z_sock_inspect = float(np.clip(z_sock_base + Z_SOCKET_INSPECT_REL_M, 0.785, 0.905))
                    z_sock_transit = min(
                        0.914,
                        max(z_sock_inspect, max(z_holder_tbl, z_sock_base) + Z_SOCKET_TRANSIT_REL_M),
                    )
                    sock_a_tilted = dc_replace(
                        socket_est_a,
                        table_normal=(float(holder_normal[0]), float(holder_normal[1]), float(holder_normal[2])),
                    )
                    active_plan = transit.plan_holder_to_socket_inspect(
                        q_cur, sock_a_tilted, z_transit=z_sock_transit, z_inspect=z_sock_inspect
                    )
                    last_transit_status = TransitStatus(active=True, arrived=False)
                elif cur_phase == 4:
                    p4_retry_count = 0
                    kin.set_table_z_ref(socket_est.xy_m, z_socket_tbl)
                    p4_skill.reset_phase(4, obs, task, target_est=socket_est, z_table_ref=z_socket_tbl)
                elif cur_phase == 5:
                    kin.set_table_z_ref(socket_est.xy_m, z_socket_tbl)
                    if float(q_cur[3]) > 1.25 or kin.min_singular_value(q_cur) < 0.02:
                        p5_ik_wps = transit.plan_vertical_lift_waypoints(
                            q_cur,
                            0.042,
                            axis_w=tool_axial_axis(table_normal=socket_normal),
                            n_waypoints=10,
                            min_table_m=-0.010,
                        )
                elif cur_phase == 6:
                    dz_h = z_holder_tbl - float(table_z_at(*holder_est.xy_m))
                    dz_s = z_socket_tbl - float(table_z_at(*socket_est.xy_m))
                    kin.set_table_z_offset(max(dz_h, dz_s) + 0.008)
                    z_p6_transit = min(0.914, max(z_holder_tbl, z_socket_tbl) + Z_SOCKET_TRANSIT_REL_M)
                    q_mem = sw.q_p2_lift_mem.astype(np.float64) if sw.q_p2_lift_mem is not None else q_cur
                    active_plan = transit.plan_socket_to_holder_mem(q_cur, q_mem, z_transit=z_p6_transit)
                    last_transit_status = TransitStatus(active=True, arrived=False)
                elif cur_phase == 7:
                    kin.set_table_z_ref(holder_est.xy_m, z_holder_tbl)
                    p7_skill.reset_phase(7, obs, task, target_est=holder_est, z_table_ref=z_holder_tbl)
                elif cur_phase == 8:
                    q_p8_hold = raw_st[6:13].copy()
                elif cur_phase == 9:
                    kin.set_table_z_ref(holder_est.xy_m, z_holder_tbl)
                    if float(q_cur[3]) > 1.25 or kin.min_singular_value(q_cur) < 0.02:
                        z_clear9 = z_holder_tbl + Z_CLEAR_ABOVE_PLUG_REL_M
                        z_tgt9_init = max(
                            z_clear9,
                            sw.min_clear_z + 0.060 if np.isfinite(sw.min_clear_z) else z_clear9,
                        )
                        dz9_init = max(0.030, z_tgt9_init - float(raw_st[2]))
                        p9_ik_wps = transit.plan_vertical_lift_waypoints(
                            q_cur,
                            dz9_init,
                            axis_w=tool_axial_axis(table_normal=holder_normal),
                            n_waypoints=8,
                            min_table_m=-0.008,
                        )
                elif cur_phase == 10:
                    dz_h = z_holder_tbl - float(table_z_at(*holder_est.xy_m))
                    dz_s = z_socket_tbl - float(table_z_at(*socket_est.xy_m))
                    kin.set_table_z_offset(max(dz_h, dz_s) + 0.008)
                    z_clear_p10 = min(0.910, max(z_holder_tbl + Z_CLEAR_ABOVE_PLUG_REL_M, p0_z_inspect))
                    z_floor_p10 = max(z_holder_tbl + Z_OVER_TABLE_FLOOR_REL_M, z_socket_tbl + 0.055)
                    active_plan = transit.plan_clear_to_home(
                        q_cur,
                        p0_q_trace,
                        q_home0.astype(np.float64),
                        z_clear=z_clear_p10,
                        z_over_table_floor=z_floor_p10,
                    )
                    last_transit_status = TransitStatus(active=True, arrived=False)

            if cmd_ov is not None:
                cmd = cmd_ov
            elif cur_phase == 0:
                assert active_plan is not None
                cmd, last_transit_status = transit.step_plan(active_plan, q_cur, fq_margin, fq_slam_guard)
                if (not p0_refined) and last_transit_status.arrived:
                    t_lb = time.time()
                    cand_h = wloc.refine_overhead_wrist(
                        task, obs, "holder", holder_est_a, z_table_hint=z_holder_a, estimate_tilt=True
                    )
                    jump_m = float(np.linalg.norm(np.array(cand_h.xy_m) - np.array(holder_est_a.xy_m)))
                    z_cand_h = resolve_table_z(cand_h.xy_m, cand_h)
                    too_high_zoom = (float(raw_st[2]) - z_cand_h) > 0.115
                    low_conf_or_jump = (
                        float(cand_h.confidence) < 0.55
                        or (float(holder_est_a.confidence) >= 0.80 and jump_m > 0.015)
                        or too_high_zoom
                    )
                    if low_conf_or_jump and not p0_reinspect_done:
                        p0_reinspect_done = True
                        p0_prev_cand = cand_h
                        loc_diag["holder_b_retry_trigger_conf"] = round(float(cand_h.confidence), 3)
                        z_retry_tbl = resolve_table_z(
                            holder_est_a.xy_m,
                            cand_h if getattr(cand_h, "z_table_m", None) is not None else holder_est_a,
                        )
                        z_reinspect = float(np.clip(z_retry_tbl + Z_HOLDER_INSPECT_REL_M, 0.795, 0.903))
                        kin.set_table_z_ref(holder_est_a.xy_m, z_retry_tbl, safety_pad_m=0.012)
                        reinspect_tgt = cand_h if float(cand_h.confidence) >= 0.65 else holder_est_a
                        active_plan = transit.plan_vertical_align_and_descend(
                            q_cur,
                            reinspect_tgt,
                            z_reinspect,
                            hold_usb=False,
                            description="p0_lowconf_reinspect",
                            arrive_pos_tol_m=0.0010,
                        )
                        last_transit_status = TransitStatus(active=True, arrived=False)
                    else:
                        if p0_prev_cand is not None and float(p0_prev_cand.confidence) > float(cand_h.confidence) + 0.10:
                            holder_est = p0_prev_cand
                        else:
                            holder_est = cand_h
                        z_holder_tbl = resolve_table_z(holder_est.xy_m, holder_est)
                        holder_normal = resolve_table_normal(holder_est)
                        loc_diag["holder_b_ms"] = round((time.time() - t_lb) * 1000.0, 1)
                        loc_diag["holder_b_conf"] = round(float(holder_est.confidence), 3)
                        loc_diag["holder_b_slot"] = getattr(holder_est, "occupied_slot_idx", None)
                        loc_diag["holder_b_z_m"] = round(z_holder_tbl, 5)
                        loc_diag["holder_b_normal"] = [round(float(v), 5) for v in holder_normal]
                        p0_refined = True
                        kin.set_table_z_ref(holder_est.xy_m, z_holder_tbl)
                        z_holder_hover = z_holder_tbl + Z_HOLDER_HOVER_REL_M
                        holder_hover_est = _hover_target_for_tilt(
                            holder_est, holder_normal, Z_HOLDER_HOVER_REL_M - wloc.HOLDER_PLUG_TIP_Z_M
                        )
                        active_plan = transit.plan_vertical_align_and_descend(
                            q_cur, holder_hover_est, z_holder_hover, hold_usb=False, description="p0_refine_descend"
                        )
                        last_transit_status = TransitStatus(active=True, arrived=False)
            elif cur_phase in (1, 2):
                cmd = p12_skill.compute_action(
                    cur_phase, phase_step, obs, task, fq_margin, fq_slam_guard, target_est=holder_est
                )
            elif cur_phase == 3:
                assert active_plan is not None
                cmd, last_transit_status = transit.step_plan(active_plan, q_cur, fq_margin, fq_slam_guard)
                if (not p3_refined) and last_transit_status.arrived:
                    t_lb = time.time()
                    z_sock_hint_b = z_socket_a if (z_socket_a is not None and np.isfinite(z_socket_a)) else z_holder_tbl
                    socket_est = wloc.refine_overhead_wrist(
                        task,
                        obs,
                        "socket",
                        socket_est_a,
                        z_table_hint=z_sock_hint_b,
                        normal_hint=holder_normal,
                        estimate_tilt=False,
                    )
                    z_socket_tbl = resolve_table_z(socket_est.xy_m, socket_est)
                    # Fuse the 79 mm optical plumb-bob normal with the holder-to-socket Z slope
                    # via variance-weighted Kalman update (never overwrite with flat-puck tilt noise).
                    sn_before = resolve_table_normal(socket_est)
                    fused_n_t = wloc.fuse_table_normal_with_pair_slope(
                        holder_normal,
                        holder_est.xy_m,
                        z_holder_tbl,
                        socket_est.xy_m,
                        z_socket_tbl,
                    )
                    dn_sock = np.asarray(fused_n_t, dtype=np.float64) - sn_before
                    socket_est = dc_replace(
                        socket_est,
                        xy_m=(
                            float(socket_est.xy_m[0]) + wloc.SOCKET_TOP_HEIGHT_M * float(dn_sock[0]),
                            float(socket_est.xy_m[1]) + wloc.SOCKET_TOP_HEIGHT_M * float(dn_sock[1]),
                        ),
                        table_normal=fused_n_t,
                    )
                    socket_normal = resolve_table_normal(socket_est)
                    holder_est = dc_replace(holder_est, table_normal=fused_n_t)
                    holder_normal = resolve_table_normal(holder_est)
                    loc_diag["socket_b_ms"] = round((time.time() - t_lb) * 1000.0, 1)
                    loc_diag["socket_b_conf"] = round(float(socket_est.confidence), 3)
                    loc_diag["socket_b_z_m"] = round(z_socket_tbl, 5)
                    loc_diag["fused_normal"] = [round(float(v), 5) for v in socket_normal]
                    p3_refined = True
                    kin.set_table_z_ref(socket_est.xy_m, z_socket_tbl)
                    z_socket_hover = z_socket_tbl + Z_SOCKET_HOVER_REL_M
                    socket_hover_est = _hover_target_for_tilt(
                        socket_est, socket_normal, Z_SOCKET_HOVER_REL_M - wloc.SOCKET_TOP_HEIGHT_M
                    )
                    active_plan = transit.plan_vertical_align_and_descend(
                        q_cur, socket_hover_est, z_socket_hover, hold_usb=True, description="p3_refine_descend"
                    )
                    last_transit_status = TransitStatus(active=True, arrived=False)
            elif cur_phase == 4:
                if (
                    p4_retry_stage == 0
                    and getattr(p4_skill, "needs_retract_retry", False)
                    and p4_retry_count < 1
                    and i < args.max_steps - 900
                ):
                    p4_retry_count += 1
                    p4_retry_settle = 0
                    p_cur4, _ = kin.fk(q_cur)
                    z_retry_insp = float(np.clip(z_socket_tbl + Z_SOCKET_INSPECT_REL_M, 0.785, 0.905))
                    dz_retry = max(0.025, z_retry_insp - float(p_cur4[2]))
                    p4_retry_plan = transit.plan_vertical_retract(
                        q_cur,
                        dz_retry,
                        hold_usb=True,
                        axis_w=tool_axial_axis(table_normal=socket_normal),
                        description="p4_retract_retry_lift",
                    )
                    p4_retry_stage = 1
                if p4_retry_stage == 1:
                    assert p4_retry_plan is not None
                    cmd, st_r = transit.step_plan(p4_retry_plan, q_cur, fq_margin, fq_slam_guard)
                    if st_r.arrived:
                        new_sock = wloc.refine_overhead_wrist(
                            task,
                            obs,
                            "socket",
                            socket_est,
                            z_table_hint=z_socket_tbl,
                            normal_hint=socket_normal,
                            estimate_tilt=False,
                        )
                        shift_m = float(np.linalg.norm(np.array(new_sock.xy_m) - np.array(socket_est.xy_m)))
                        if np.isfinite(shift_m) and shift_m <= 0.0025 and float(new_sock.confidence) > 0.0:
                            z_new_s = resolve_table_z(new_sock.xy_m, new_sock)
                            fused_n_r = wloc.fuse_table_normal_with_pair_slope(
                                holder_normal,
                                holder_est.xy_m,
                                z_holder_tbl,
                                new_sock.xy_m,
                                z_new_s,
                            )
                            dn_r = np.asarray(fused_n_r, dtype=np.float64) - resolve_table_normal(new_sock)
                            socket_est = dc_replace(
                                new_sock,
                                xy_m=(
                                    float(new_sock.xy_m[0]) + wloc.SOCKET_TOP_HEIGHT_M * float(dn_r[0]),
                                    float(new_sock.xy_m[1]) + wloc.SOCKET_TOP_HEIGHT_M * float(dn_r[1]),
                                ),
                                table_normal=fused_n_r,
                            )
                            z_socket_tbl = z_new_s
                            socket_normal = resolve_table_normal(socket_est)
                            kin.set_table_z_ref(socket_est.xy_m, z_socket_tbl)
                            loc_diag["socket_b_retry_conf"] = round(float(socket_est.confidence), 3)
                            loc_diag["socket_b_retry_z_m"] = round(z_socket_tbl, 5)
                        z_socket_hover = z_socket_tbl + Z_SOCKET_HOVER_REL_M
                        socket_hover_est = _hover_target_for_tilt(
                            socket_est, socket_normal, Z_SOCKET_HOVER_REL_M - wloc.SOCKET_TOP_HEIGHT_M
                        )
                        p4_retry_plan = transit.plan_vertical_align_and_descend(
                            q_cur, socket_hover_est, z_socket_hover, hold_usb=True, description="p4_retry_descend"
                        )
                        p4_retry_stage = 2
                        p4_retry_settle = 0
                elif p4_retry_stage == 2:
                    assert p4_retry_plan is not None
                    cmd, st_r = transit.step_plan(p4_retry_plan, q_cur, fq_margin, fq_slam_guard)
                    if st_r.arrived:
                        p4_retry_settle += 1
                        if p4_retry_settle >= 2:
                            p4_skill.reset_phase(4, obs, task, target_est=socket_est, z_table_ref=z_socket_tbl)
                            sw.p4_entry_z = float(raw_st[2])
                            p4_retry_stage = 0
                            p4_retry_plan = None
                else:
                    cmd = p4_skill.compute_action(
                        4,
                        phase_step,
                        obs,
                        task,
                        fq_margin,
                        fq_slam_guard,
                        target_est=socket_est,
                        p4_above_rim=sw.p4_above_rim(float(raw_st[2])),
                        switcher_settle_steps=sw.settle_steps,
                        remaining_steps=args.max_steps - i,
                        z_table_ref=z_socket_tbl,
                    )
            elif cur_phase == 5:
                if p5_ik_wps:
                    while p5_ik_idx < len(p5_ik_wps) - 1:
                        if float(np.max(np.abs(p5_ik_wps[p5_ik_idx] - q_cur))) < 0.012:
                            p5_ik_idx += 1
                        else:
                            break
                    diff5 = p5_ik_wps[p5_ik_idx] - q_cur
                    max_d5 = float(np.max(np.abs(diff5)))
                    dq_cap5 = 0.012 if p5_ik_idx < 3 else 0.018
                    step5 = diff5 * min(1.0, dq_cap5 / max(max_d5, 1e-9))
                    q_tgt = np.clip(q_cur + step5, kin.lo + 0.002, kin.hi - 0.002)
                    cmd = np.zeros(8, dtype=np.float32)
                    cmd[:7] = q_tgt.astype(np.float32)
                    cmd[7] = clamp_gripper_command(0.98, fq_margin, fq_slam_guard)
                else:
                    rem_w = (sw.min_dock_z + 0.042) - float(raw_st[2]) if np.isfinite(sw.min_dock_z) else 0.042
                    dz_w = float(np.clip(0.35 * rem_w, 0.0, 0.0010))
                    cmd, q_tgt = step_axial_z_jacobian(
                        kin,
                        q_cur,
                        q_tgt,
                        dz_w,
                        grip_cmd=0.98,
                        fq_margin=fq_margin,
                        fq_slam_guard=fq_slam_guard,
                        axis_w=tool_axial_axis(table_normal=socket_normal),
                    )
            elif cur_phase == 6:
                assert active_plan is not None
                cmd, last_transit_status = transit.step_plan(active_plan, q_cur, fq_margin, fq_slam_guard)
            elif cur_phase == 7:
                cmd = p7_skill.compute_action(
                    7,
                    phase_step,
                    obs,
                    task,
                    fq_margin,
                    fq_slam_guard,
                    target_est=holder_est,
                    switcher_settle_steps=sw.settle_steps,
                    remaining_steps=args.max_steps - i,
                    z_table_ref=z_holder_tbl,
                )
            elif cur_phase == 8:
                cmd = step_smooth_release(q_p8_hold, phase_step, ramp_steps=30, start_grip=0.98)
            elif cur_phase == 9:
                if p9_ik_wps:
                    while p9_ik_idx < len(p9_ik_wps) - 1:
                        if float(np.max(np.abs(p9_ik_wps[p9_ik_idx] - q_cur))) < 0.015:
                            p9_ik_idx += 1
                        else:
                            break
                    diff9 = p9_ik_wps[p9_ik_idx] - q_cur
                    max_d9 = float(np.max(np.abs(diff9)))
                    step9 = diff9 * min(1.0, 0.024 / max(max_d9, 1e-9))
                    q_tgt = np.clip(q_cur + step9, kin.lo + 0.002, kin.hi - 0.002)
                    cmd = np.zeros(8, dtype=np.float32)
                    cmd[:7] = q_tgt.astype(np.float32)
                    cmd[7] = 0.0
                else:
                    z_clear9 = z_holder_tbl + Z_CLEAR_ABOVE_PLUG_REL_M
                    z_tgt9 = max(
                        z_clear9,
                        sw.min_clear_z + 0.060 if np.isfinite(sw.min_clear_z) else z_clear9,
                    )
                    rem9 = z_tgt9 - float(raw_st[2])
                    dz9 = float(np.clip(0.40 * rem9, 0.0, 0.0014))
                    cmd, q_tgt = step_axial_z_jacobian(
                        kin,
                        q_cur,
                        q_tgt,
                        dz9,
                        grip_cmd=0.0,
                        fq_margin=fq_margin,
                        fq_slam_guard=fq_slam_guard,
                        axis_w=tool_axial_axis(table_normal=holder_normal),
                    )
            elif cur_phase == 10:
                assert active_plan is not None
                cmd, last_transit_status = transit.step_plan(active_plan, q_cur, fq_margin, fq_slam_guard)
            else:
                cmd = step_home_brake(q_cur, q_home0.astype(np.float64), max_dq_rad=0.030)

            # Eval-only ground-truth telemetry AFTER action computation (zero leakage to controller)
            _record_eval_telemetry(task, cur_phase, raw_st, q_home0, stats)

            res = env.step(cmd)
            step_done += 1
            phase_step += 1

            if video is not None:
                panel = np.concatenate([obs["observation.images." + c] for c in CAMERAS], axis=1)
                frame = av.VideoFrame.from_ndarray(panel, format="rgb24")
                for pkt in stream.encode(frame):
                    video.mux(pkt)
            if res["terminated"] or res["truncated"]:
                break

        if video is not None:
            for pkt in stream.encode():
                video.mux(pkt)
            video.close()
            video = None

        out = env.outcomes()
        phys = out["physical"]
        h_loc_mm = float(np.linalg.norm(np.array(holder_est.xy_m) - task.initial_tip[:2]) * 1000.0)
        s_loc_mm = float(np.linalg.norm(np.array(socket_est.xy_m) - task.port[:2]) * 1000.0)
        loc_diag["holder_final_err_mm"] = round(h_loc_mm, 3)
        loc_diag["socket_final_err_mm"] = round(s_loc_mm, 3)

        rep = dict(
            seed=seed,
            steps=step_done,
            elapsed_s=round(time.time() - t0, 1),
            success=bool(phys.get("success", False)),
            events=phys.get("event_times", {}),
            min_lat_p4_mm=round(stats["min_lat_p4"], 3) if np.isfinite(stats["min_lat_p4"]) else None,
            max_dep_p4_mm=round(stats["max_dep_p4"], 3) if np.isfinite(stats["max_dep_p4"]) else None,
            min_holder_dz_mm=round(stats["min_holder_dz"], 3) if np.isfinite(stats["min_holder_dz"]) else None,
            min_home_err_rad=round(stats["min_home_err"], 5) if np.isfinite(stats["min_home_err"]) else None,
            final_phase=int(cur_phase),
            grasp_retries=sw.grasp_retries,
            empty_grasp_events=sw.empty_grasp_events,
            invalid_reason=phys.get("invalid_reason"),
            reason=out.get("reason"),
            teacher_planner_used=bool(out.get("teacher_planner_used", False)),
            attachment_active=bool(out.get("attachment_active", False)),
            localization=loc_diag,
            phase_transitions=sw.transitions,
        )
        (run_dir / "report.json").write_text(json.dumps(rep, indent=2) + "\n")
        return rep
    finally:
        if video is not None:
            try:
                video.close()
            except Exception:
                pass
        wloc.close_wide_rgb_renderers(env._task)
        close_wrist_hires_renderer(env._task)
        env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-privileged-pose wide tabletop full-cycle evaluator.")
    ap.add_argument("--label", required=True)
    ap.add_argument("--scenes-json", required=True)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--p4-se2-ckpt", default="")
    ap.add_argument("--p7-se2-ckpt", default="")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=3600)
    ap.add_argument("--max-grasp-retries", type=int, default=2)
    ap.add_argument("--stop-after-phase", type=int, default=None)
    ap.add_argument("--save-video", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p4_bundle = load_wrist_se2_actor(args.p4_se2_ckpt, device) if args.p4_se2_ckpt else None
    p7_bundle = load_wrist_se2_actor(args.p7_se2_ckpt, device) if args.p7_se2_ckpt else None

    raw_sc = json.loads(Path(args.scenes_json).read_text())
    if args.seeds:
        ord_m = {s: i for i, s in enumerate(args.seeds)}
        raw_sc = [s for s in raw_sc if int(s["seed"]) in ord_m]
        raw_sc.sort(key=lambda s: ord_m[int(s["seed"])])
    elif args.limit < len(raw_sc):
        idxs = np.linspace(0, len(raw_sc) - 1, min(args.limit, len(raw_sc)), dtype=int)
        raw_sc = [raw_sc[i] for i in idxs]
    if args.num_shards > 1:
        raw_sc = [s for i, s in enumerate(raw_sc) if i % args.num_shards == args.shard_idx]

    dest = Path(args.out_dir) if args.out_dir else (H2 / "eval" / args.label)
    dest.mkdir(parents=True, exist_ok=True)

    reports = []
    t_all = time.time()
    for sc in raw_sc:
        rep = run_episode(
            sc,
            dest / str(int(sc["seed"])),
            args,
            p4_bundle=p4_bundle,
            p7_bundle=p7_bundle,
            device=device,
        )
        print(json.dumps({k: v for k, v in rep.items() if k != "phase_transitions"}), flush=True)
        reports.append(rep)

    ev_names = ("lift", "insert", "withdraw", "return", "release", "home")
    counts = {e: sum(1 for r in reports if e in r["events"]) for e in ev_names}
    summary = dict(
        completed=True,
        label=args.label,
        scenes_json=str(args.scenes_json),
        p4_se2_ckpt=str(args.p4_se2_ckpt),
        p7_se2_ckpt=str(args.p7_se2_ckpt),
        total=len(reports),
        full_success=sum(1 for r in reports if r["success"]),
        safety_stops=sum(1 for r in reports if r["invalid_reason"] == "safety_stop"),
        event_counts=counts,
        elapsed_total_s=round(time.time() - t_all, 1),
        reports=reports,
    )
    fname = "summary.json" if args.num_shards == 1 else f"summary_shard{args.shard_idx}.json"
    (dest / fname).write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"SUMMARY {args.label}: full={summary['full_success']}/{summary['total']} "
        f"safety={summary['safety_stops']} events={counts} time={summary['elapsed_total_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
