# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""World-coordinate-free, strictly robot-only relative phase switcher for wide placement.

Eliminates every hardcoded desktop (x, y) box from ``SafePhase12SwitcherV2`` while preserving
all Dex1-1 finger safety guards, empty-grasp retract retries, depth-gated insertion checks,
and OutcomeTracker-aligned settle holds. ZERO privileged object/socket/holder pose is read.
"""

from __future__ import annotations

import numpy as np

try:
    from .wide_types import Z_TABLE_TOP, TransitStatus, table_z_at
except ImportError:
    from wide_types import Z_TABLE_TOP, TransitStatus, table_z_at


def compute_fq_slam_guard(
    fq_margin: np.ndarray,
    prev_fq_min: float,
) -> tuple[bool, float]:
    """Predict 1-step empty-air finger slams before PolicyExecutor's lower - 0.00015 guard.

    Args:
        fq_margin: 2D array ``qpos[fq] - finger_lower`` from real Dex1-1 finger encoders.
        prev_fq_min: Previous control step's ``min(fq_margin)``.

    Returns:
        Tuple ``(fq_slam_guard, fq_min_now)``.
    """
    fq_min_now = float(np.min(fq_margin))
    fq_min_vel = fq_min_now - float(prev_fq_min)
    fq_slam_guard = (
        (fq_min_now < 0.00065)
        and (fq_min_vel < -0.0005)
        and ((fq_min_now + fq_min_vel) < 0.00010)
    )
    return fq_slam_guard, fq_min_now


def clamp_gripper_command(
    cmd_grip: float,
    fq_margin: np.ndarray,
    fq_slam_guard: bool,
    *,
    fq_min_thr: float = 0.00010,
) -> float:
    """Apply real-encoder single-finger safety clamp so fingers never violate lower limit.

    In empty air (``fq_sum < 0.00090``), drops immediately to ``0.0`` so empty fingers never
    slam past ``finger_lower``. When an object is firmly held between the fingers
    (``fq_sum >= 0.00090``), relieves pinch down to position-hold mode (``0.93`` / ``0.86``,
    below the ``0.97`` force-mode threshold) instead of flinging open to ``0.0``, preventing
    mid-insertion plug drops and open-close chatter cycles while still protecting the lower stop.
    """
    grip = float(np.clip(cmd_grip, 0.0, 1.0))
    fq_min = float(np.min(fq_margin))
    fq_sum = float(np.sum(fq_margin))
    if fq_sum < 0.00090:
        if grip >= 0.50 and (
            (fq_min < 0.00025 and fq_sum < 0.00085) or fq_min < float(fq_min_thr) or fq_slam_guard
        ):
            return 0.0
        return grip
    if grip < 0.85:
        return grip
    if fq_min < 0.00004:
        return 0.950
    # For held objects, gate the velocity slam predictor on fq_min < 0.18 mm so post-clamp
    # re-closing from 1.7 -> 0.27 mm cannot trigger a resonant 15 Hz open-close bang-bang cycle.
    if fq_min < float(fq_min_thr) or (fq_slam_guard and fq_min < 0.00018):
        return 0.962
    return grip


class WideRelativeSwitcher:
    """World-XY-free 12-phase switcher anchored on relative TCP motion, encoders, and compliance.

    Phase numbering matches the frozen 12-phase cycle:
      - P0:  raise_to_holder_hover (coarse transit Home -> holder hover + Stage B wrist refine)
      - P1:  approach_holder (descend vertically to grasp height)
      - P2:  grasp_and_lift (close gripper with bilateral finger confirmation + axial +Z lift)
      - P3:  transit_to_socket_hover (coarse transit -> socket hover + Stage B wrist refine)
      - P4:  align_and_insert (local insertion + 5.5 N admittance compliance + 1.17s seat hold)
      - P5:  withdraw_from_socket (pure axial +Z withdraw >= 36 mm)
      - P6:  transit_back_to_holder_hover (coarse transit -> P2 encoder memory q_p2_lift_mem)
      - P7:  align_and_return_holder (local return into exact original slot)
      - P8:  release_in_holder (zero-motion smooth release, min(fq) > 0.010 for 1.2s)
      - P9:  clear_holder (pure axial +Z open-gripper lift >= 26 mm)
      - P10: return_to_home (reversed collision-free P0 joint breadcrumbs -> q_home0)
      - P11: home_brake_and_hold (exact joint brake to q_home0 < 0.01 rad for 1.0s)
    """

    def __init__(
        self,
        start_phase: int = 0,
        *,
        max_grasp_retries: int = 2,
        z_table_top: float = Z_TABLE_TOP,
        max_local_lat_drift_m: float = 0.028,
    ) -> None:
        self.phase = int(start_phase)
        self.max_grasp_retries = int(max_grasp_retries)
        self.z_table_top = float(z_table_top)
        self.max_local_lat_drift_m = float(max_local_lat_drift_m)

        # Motion & settle histories (strictly robot proprioception)
        self.hist_q: list[np.ndarray] = []
        self.hist_z: list[float] = []
        self.hist_tcp: list[np.ndarray] = []
        self.settle_steps: int = 0
        self.open_steps: int = 0
        self.p3_hover_settle: int = 0
        self.p4_zslip_settle: int = 0
        self.p7_bottom_settle: int = 0
        self.p7_fq_settle: int = 0
        self.p7_reached_bottom: bool = False

        # Relative height & encoder memories (ZERO world XY hardcoding)
        self.saw_raise_high: bool = False
        self.phase_entry_tcp: np.ndarray | None = None
        self.p1_entry_q: np.ndarray | None = None
        self.p4_entry_z: float | None = None
        self.min_grasp_z: float = float("inf")
        self.min_grasp_z_rel: float = float("inf")
        self.min_dock_z: float = float("inf")
        self.min_clear_z: float = float("inf")
        self.tcp_grasp_mem: np.ndarray | None = None
        self.q_p2_lift_mem: np.ndarray | None = None
        self.tcp_p2_lift_mem: np.ndarray | None = None

        # Finger guard & retry state
        self.grasp_retries: int = 0
        self.empty_grasp_events: int = 0
        self.empty_grasp_streak: int = 0
        self.retract_steps: int = 0
        self.retract_q_target: np.ndarray | None = None
        self.open_lift_steps: int = 0

        self.transitions: list[dict] = []

    def p4_above_rim(self, tcp_z: float) -> bool:
        """Return True only when TCP has not yet descended >= 15 mm into the socket."""
        return self.p4_entry_z is None or (self.p4_entry_z - float(tcp_z)) < 0.015

    def _record_motion_hist(self, raw14: np.ndarray) -> tuple[float, float, float, float]:
        tcp = np.asarray(raw14[:3], dtype=np.float64)
        q = np.asarray(raw14[6:13], dtype=np.float64)
        self.hist_q.append(q.copy())
        if len(self.hist_q) > 10:
            self.hist_q.pop(0)
        dq5 = float(np.linalg.norm(q - self.hist_q[-6])) if len(self.hist_q) >= 6 else 1.0

        self.hist_z.append(float(tcp[2]))
        if len(self.hist_z) > 10:
            self.hist_z.pop(0)
        dz5 = abs(float(tcp[2]) - self.hist_z[-6]) if len(self.hist_z) >= 6 else 1.0
        z_drop5 = (self.hist_z[-6] - float(tcp[2])) if len(self.hist_z) >= 6 else 1.0

        self.hist_tcp.append(tcp.copy())
        if len(self.hist_tcp) > 10:
            self.hist_tcp.pop(0)
        dtcp5 = float(np.linalg.norm(tcp - self.hist_tcp[-6])) if len(self.hist_tcp) >= 6 else 1.0
        return dq5, dz5, dtcp5, z_drop5

    def _advance(self, step: int, new_phase: int, reason: str, raw14: np.ndarray) -> None:
        tcp = np.asarray(raw14[:3], dtype=np.float64)
        self.transitions.append(
            dict(
                step=int(step),
                from_phase=int(self.phase),
                to_phase=int(new_phase),
                reason=str(reason),
                tcp=[round(float(x), 4) for x in tcp],
                grip=round(float(raw14[13]), 4),
            )
        )
        prev = self.phase
        self.phase = int(new_phase)
        self.settle_steps = 0
        self.open_steps = 0
        self.p3_hover_settle = 0
        self.p4_zslip_settle = 0
        self.p7_bottom_settle = 0
        self.p7_fq_settle = 0
        self.phase_entry_tcp = tcp.copy()

        if self.phase == 1:
            self.p1_entry_q = np.asarray(raw14[6:13], dtype=np.float32).copy()
        elif self.phase == 2:
            self.tcp_grasp_mem = tcp.copy()
        elif prev == 2 and self.phase == 3:
            self.q_p2_lift_mem = np.asarray(raw14[6:13], dtype=np.float32).copy()
            self.tcp_p2_lift_mem = tcp.copy()
        elif self.phase == 4:
            self.p4_entry_z = float(tcp[2])
        elif self.phase == 7:
            self.p7_reached_bottom = False

    @staticmethod
    def _resolve_z_table(tcp: np.ndarray, z_table_ref: float | None) -> float:
        if z_table_ref is not None and np.isfinite(z_table_ref):
            return float(z_table_ref)
        return float(table_z_at(float(tcp[0]), float(tcp[1])))

    def _guard_step(
        self,
        step: int,
        raw14: np.ndarray,
        fq_margin: np.ndarray,
        *,
        z_table_ref: float | None = None,
    ) -> tuple[int | None, np.ndarray | None, bool, bool]:
        """Dex1-1 empty-grasp retract retry + P2/P4 progression safety gates (zero privilege)."""
        grip = float(raw14[13])
        q_cur = np.asarray(raw14[6:13], dtype=np.float32)
        tcp_z = float(raw14[2])
        fq_sum = float(np.sum(fq_margin))
        fq_min = float(np.min(fq_margin))

        if self.phase == 1 and self.p1_entry_q is None:
            self.p1_entry_q = q_cur.copy()

        # Active vertical retract to P1 entry pregrasp posture after empty grasp
        if self.retract_steps > 0:
            self.retract_steps -= 1
            tgt = self.retract_q_target if self.retract_q_target is not None else q_cur
            diff_r = tgt - q_cur
            max_dr = float(np.max(np.abs(diff_r)))
            step_r = diff_r * min(1.0, 0.016 / max(max_dr, 1e-9))
            cmd = np.zeros(8, dtype=np.float32)
            cmd[:7] = q_cur + step_r
            cmd[7] = 0.0
            if max_dr < 0.015 or self.retract_steps == 0:
                self.retract_steps = 0
                self.phase = 1
                self.settle_steps = 0
                self.phase_entry_tcp = np.asarray(raw14[:3], dtype=np.float64).copy()
                self.transitions.append(
                    dict(
                        step=int(step),
                        from_phase=0,
                        to_phase=1,
                        reason=f"empty_grasp_retry_{self.grasp_retries}",
                        tcp=[round(float(x), 4) for x in raw14[:3]],
                        grip=0.0,
                    )
                )
            return self.phase, cmd, True, False

        # Empty-grasp abort BEFORE PolicyExecutor's lower - 0.00015 guard.
        # Require 3 consecutive steps (or severe <0.05 mm margin) so a 1-step force-mode
        # engagement bounce does not abort a valid grasp while clamp_gripper_command guards per-step.
        empty_now = (
            self.phase in (1, 2)
            and grip >= 0.65
            and ((fq_sum < 0.00080 and fq_min < 0.00022) or fq_min < 0.00010)
        )
        if empty_now:
            self.empty_grasp_streak += 1
        else:
            self.empty_grasp_streak = 0
        if empty_now and (self.empty_grasp_streak >= 3 or fq_min < 0.00004):
            self.empty_grasp_streak = 0
            self.empty_grasp_events += 1
            if self.grasp_retries < self.max_grasp_retries:
                self.grasp_retries += 1
                self.retract_steps = 60
                self.retract_q_target = (
                    self.p1_entry_q.copy() if self.p1_entry_q is not None else q_cur.copy()
                )
                self.transitions.append(
                    dict(
                        step=int(step),
                        from_phase=int(self.phase),
                        to_phase=0,
                        reason=f"empty_grasp_abort_fqsum_{fq_sum * 1000:.2f}mm",
                        tcp=[round(float(x), 4) for x in raw14[:3]],
                        grip=round(grip, 4),
                    )
                )
                self.phase = 0
                self.settle_steps = 0
                self.min_grasp_z = float("inf")
                self.min_grasp_z_rel = float("inf")
                self.tcp_grasp_mem = None
                cmd = np.zeros(8, dtype=np.float32)
                cmd[:7] = q_cur
                cmd[7] = 0.0
                return self.phase, cmd, True, False
            # Even after exhausting grasp retries, never allow empty fingers to collide.
            cmd = np.zeros(8, dtype=np.float32)
            cmd[:7] = q_cur
            cmd[7] = 0.0
            return self.phase, cmd, True, False

        # Open-gripper stall recovery in P2: if TCP rose >= 20 mm without closing, re-descend via P1
        if (
            self.phase == 2
            and grip < 0.15
            and self.min_grasp_z < 10.0
            and (tcp_z - self.min_grasp_z) >= 0.020
        ):
            self.open_lift_steps += 1
            if self.open_lift_steps >= 25 and self.grasp_retries < self.max_grasp_retries:
                self.grasp_retries += 1
                self.open_lift_steps = 0
                self.phase = 1
                self.settle_steps = 0
                self.phase_entry_tcp = np.asarray(raw14[:3], dtype=np.float64).copy()
                self.transitions.append(
                    dict(
                        step=int(step),
                        from_phase=2,
                        to_phase=1,
                        reason=f"open_lift_retry_{self.grasp_retries}",
                        tcp=[round(float(x), 4) for x in raw14[:3]],
                        grip=round(grip, 3),
                    )
                )
                cmd = np.zeros(8, dtype=np.float32)
                cmd[:7] = q_cur
                cmd[7] = 0.0
                return self.phase, cmd, True, False
        else:
            self.open_lift_steps = 0

        # Never advance P2 -> P3 unless BOTH fingers firmly hold the USB overmold
        block_p2 = self.phase == 2 and (fq_sum < 0.00110 or fq_min < 0.00028)

        # Never advance P4 -> P5 unless TCP descended >= 14 mm from P4 entry AND sits near grasp height
        block_p4 = False
        if self.phase == 4:
            if self.p4_entry_z is None:
                self.p4_entry_z = tcp_z
            if (self.p4_entry_z - tcp_z) < 0.014:
                block_p4 = True
            z_table_here = self._resolve_z_table(raw14[:3], z_table_ref)
            z_rel_table = tcp_z - z_table_here
            deep_desc = (self.p4_entry_z - tcp_z) >= 0.021 and z_rel_table <= 0.0045
            if not deep_desc:
                if np.isfinite(self.min_grasp_z_rel):
                    if (z_rel_table - self.min_grasp_z_rel) > 0.0068:
                        block_p4 = True
                elif self.min_grasp_z < 10.0 and (tcp_z - self.min_grasp_z) > 0.0058:
                    block_p4 = True

        return None, None, block_p2, block_p4

    def _entry_lat_drift(self, tcp: np.ndarray) -> float:
        if self.phase_entry_tcp is None:
            return 0.0
        return float(np.linalg.norm(tcp[:2] - self.phase_entry_tcp[:2]))

    def _update_relative(
        self,
        step: int,
        raw14: np.ndarray,
        fq_sum: float,
        fq_min: float,
        q_home0: np.ndarray,
        dq5: float,
        dz5: float,
        dtcp5: float,
        z_drop5: float,
        transit_status: TransitStatus | None,
        fq_qpos: np.ndarray | None,
        f_est_n: float | None,
        *,
        free_drop_verified: bool | None = None,
        p4_creeping: bool = False,
        p4_seat_frozen: bool = False,
        p4_retrying: bool = False,
        p7_creeping: bool = False,
        z_table_ref: float | None = None,
    ) -> int:
        tcp = np.asarray(raw14[:3], dtype=np.float64)
        q_cur = np.asarray(raw14[6:13], dtype=np.float64)
        grip = float(raw14[13])
        z_table_here = self._resolve_z_table(tcp, z_table_ref)
        z_rel_table = float(tcp[2]) - z_table_here
        if self.phase_entry_tcp is None:
            self.phase_entry_tcp = tcp.copy()
        entry_z = float(self.phase_entry_tcp[2])
        lat_drift = self._entry_lat_drift(tcp)

        if self.phase == 0:
            if z_rel_table >= 0.014:
                self.saw_raise_high = True
            arrived_ok = bool(transit_status is not None and transit_status.arrived)
            hover_z_ok = 0.012 <= z_rel_table <= 0.068
            if self.saw_raise_high and grip < 0.05 and arrived_ok and hover_z_ok and dq5 < 0.055:
                self.settle_steps += 1
            else:
                self.settle_steps = 0
            if self.settle_steps >= 4:
                self._advance(step, 1, "arrived_pregrasp_relative", raw14)

        elif self.phase == 1:
            descended = (entry_z - float(tcp[2])) >= 0.014 or z_rel_table <= 0.0042
            in_grasp_band = descended and (z_rel_table <= 0.0062) and (lat_drift <= self.max_local_lat_drift_m)
            if in_grasp_band and grip >= 0.25:
                self.min_grasp_z = float(tcp[2])
                self.min_grasp_z_rel = float(z_rel_table)
                self._advance(step, 2, "arrived_grasp_closing_relative", raw14)
            elif in_grasp_band and dq5 < 0.006:
                self.settle_steps += 1
                if self.settle_steps >= 6:
                    self.min_grasp_z = float(tcp[2])
                    self.min_grasp_z_rel = float(z_rel_table)
                    self._advance(step, 2, "arrived_grasp_height_relative", raw14)
            else:
                self.settle_steps = 0

        elif self.phase == 2:
            self.min_grasp_z = min(self.min_grasp_z, float(tcp[2]))
            self.min_grasp_z_rel = min(self.min_grasp_z_rel, float(z_rel_table))
            lift_dz = float(tcp[2]) - self.min_grasp_z
            firm_hold = grip >= 0.80 and fq_sum >= 0.00110 and fq_min >= 0.00028
            if firm_hold and lift_dz >= 0.027 and dq5 < 0.006:
                self.settle_steps += 1
            else:
                self.settle_steps = 0
            if self.settle_steps >= 8:
                self._advance(step, 3, "grasped_and_lifted", raw14)
            elif firm_hold and lift_dz >= 0.075:
                self._advance(step, 3, "grasped_and_lifted_overshoot_75mm", raw14)

        elif self.phase == 3:
            holding = grip >= 0.80 and fq_sum >= 0.00105 and fq_min >= 0.00028
            arrived_mouth = (
                holding
                and transit_status is not None
                and transit_status.arrived
                and (z_rel_table <= 0.032)
            )
            if arrived_mouth:
                self.settle_steps += 1
                if self.settle_steps >= 3:
                    self._advance(step, 4, "arrived_port_mouth_relative", raw14)
            else:
                self.settle_steps = 0
                over_dock_settled = (
                    holding
                    and transit_status is not None
                    and transit_status.pos_err_m <= 0.008
                    and (z_rel_table <= 0.056)
                    and dq5 < 0.005
                )
                self.p3_hover_settle = (self.p3_hover_settle + 1) if over_dock_settled else 0
                if self.p3_hover_settle >= 25:
                    self._advance(step, 4, "arrived_port_hover_settled_relative", raw14)

        elif self.phase == 4:
            # Guarded above by p4_entry_z - tcp_z >= 14mm AND grasp-relative height check.
            # Table-plane-relative Z band matches canonical [0.7945, 0.8048] m at x=0.392
            # (table_z_at = 0.80136 m) and tracks the tilted workbench across all tabletop X/Y.
            if p4_retrying or p4_creeping:
                self.settle_steps = 0
                self.p4_zslip_settle = 0
                return self.phase
            p4_drop_ok = True if free_drop_verified is None else bool(free_drop_verified)
            rim_blocked = (not p4_drop_ok) or (
                f_est_n is not None and f_est_n > 3.5 and (not p4_seat_frozen) and z_rel_table > 0.0025
            )
            in_local_xy = lat_drift <= self.max_local_lat_drift_m
            in_seat_z = -0.0120 <= z_rel_table <= 0.0045
            if (
                grip >= 0.80
                and fq_sum >= 0.00105
                and in_local_xy
                and in_seat_z
                and (not rim_blocked)
                and z_drop5 <= (0.00008 if z_rel_table > -0.0007 else 0.00022)
                and (dq5 < 0.0035 or (dtcp5 < 0.00070 and dz5 < 0.00035))
            ):
                self.settle_steps += 1
            else:
                self.settle_steps = 0
            req_p4_settle = 35 if p4_seat_frozen else (52 if (-0.0007 < z_rel_table <= 0.0005) else 35)
            if self.settle_steps >= req_p4_settle:
                self.min_dock_z = float(tcp[2])
                self._advance(step, 5, "seated_in_dock_relative", raw14)
            else:
                grasp_rel_ok = (
                    ((z_rel_table - self.min_grasp_z_rel) <= 0.0060)
                    if np.isfinite(self.min_grasp_z_rel)
                    else (self.min_grasp_z >= 10.0 or (float(tcp[2]) - self.min_grasp_z) <= 0.0045)
                )
                zslip_ok = (
                    grip >= 0.80
                    and fq_sum >= 0.00105
                    and in_local_xy
                    and (-0.0125 <= z_rel_table <= 0.0050)
                    and (not rim_blocked)
                    and grasp_rel_ok
                    and (self.p4_entry_z is not None and (self.p4_entry_z - float(tcp[2])) >= 0.018)
                    and z_drop5 <= 0.00028
                    and (dq5 < 0.0040 or dtcp5 < 0.00080)
                    and dz5 < 0.00038
                )
                self.p4_zslip_settle = (self.p4_zslip_settle + 1) if zslip_ok else 0
                if self.p4_zslip_settle >= 60:
                    self.min_dock_z = float(tcp[2])
                    self._advance(step, 5, "seated_in_dock_zslip_relative", raw14)

        elif self.phase == 5:
            self.min_dock_z = min(self.min_dock_z, float(tcp[2]))
            if (
                grip >= 0.80
                and fq_sum >= 0.00105
                and (float(tcp[2]) - self.min_dock_z) >= 0.036
                and dq5 < 0.006
            ):
                self.settle_steps += 1
            else:
                self.settle_steps = 0
            if self.settle_steps >= 8:
                self._advance(step, 6, "withdrawn_clear", raw14)

        elif self.phase == 6:
            holding = grip >= 0.80 and fq_sum >= 0.00105
            at_mem = (
                self.q_p2_lift_mem is not None
                and float(np.max(np.abs(q_cur - self.q_p2_lift_mem))) <= 0.035
            )
            arrived_holder = (transit_status is not None and transit_status.arrived) or at_mem
            if holding and arrived_holder and (z_rel_table <= 0.060) and dq5 < 0.012:
                self.settle_steps += 1
            else:
                self.settle_steps = 0
            if self.settle_steps >= 5:
                self._advance(step, 7, "returned_above_holder_relative", raw14)

        elif self.phase == 7:
            if p7_creeping:
                self.settle_steps = 0
                self.p7_bottom_settle = 0
                self.p7_fq_settle = 0
                return self.phase
            z_rel_ok = (
                (-0.0075 <= float(tcp[2]) - self.min_grasp_z <= 0.0015)
                if self.min_grasp_z < 10.0
                else (z_rel_table <= 0.0015)
            )
            # Anchor P7 XY guard on the seated P1->P2 floor grasp TCP (eliminating tilted-descent
            # projection bias from hover); 15 mm allows compliant wrist-tilt straightening (~100 mm
            # lever arm) while staying strictly below the 22 mm adjacent-slot pitch.
            p7_xy_ref = self.tcp_grasp_mem[:2] if self.tcp_grasp_mem is not None else self.phase_entry_tcp[:2]
            in_local_xy = float(np.linalg.norm(tcp[:2] - p7_xy_ref)) <= 0.015
            in_holder_z = (-0.0110 <= z_rel_table <= 0.0035) and (
                (entry_z - float(tcp[2])) >= 0.014 or z_rel_table <= 0.0025
            )
            p7_drop_ok = True if free_drop_verified is None else bool(free_drop_verified)
            p7_force_ok = (f_est_n is None) or (f_est_n < 2.2)
            p7_interlock_ok = in_local_xy and in_holder_z and z_rel_ok and p7_drop_ok and p7_force_ok
            if p7_interlock_ok:
                self.p7_reached_bottom = True
            # Early-release handoff if finger clamp already released the plug inside the holder
            if self.p7_reached_bottom and (grip < 0.25 or fq_sum < 0.00085):
                self._advance(step, 8, "released_after_holder_seat", raw14)
                return self.phase
            seated_basic = (
                grip >= 0.80
                and fq_sum >= 0.00105
                and p7_interlock_ok
                and dq5 < 0.0025
            )
            if seated_basic:
                self.settle_steps += 1
            else:
                self.settle_steps = 0
            if self.settle_steps >= 7:
                self._advance(step, 8, "seated_in_holder_relative", raw14)
            else:
                seated_floor = (
                    grip >= 0.80
                    and fq_sum >= 0.00105
                    and p7_interlock_ok
                    and dz5 < 0.00035
                    and dtcp5 < 0.00075
                )
                self.p7_bottom_settle = (self.p7_bottom_settle + 1) if seated_floor else 0
                if self.p7_bottom_settle >= 7:
                    self._advance(step, 8, "seated_in_holder_floor_relative", raw14)
                elif (
                    grip >= 0.80
                    and p7_interlock_ok
                    and fq_min < 0.00010
                    and dz5 < 0.00050
                ):
                    self.p7_fq_settle += 1
                    if self.p7_fq_settle >= 5:
                        self._advance(step, 8, "seated_in_holder_fq_release_relative", raw14)
                else:
                    self.p7_fq_settle = 0

        elif self.phase == 8:
            # Confirm real Dex1-1 encoder satisfies OutcomeTracker finger_open (> 0.010 m)
            finger_open_ok = fq_qpos is None or float(np.min(fq_qpos)) > 0.010
            if grip <= 0.04 and finger_open_ok and dq5 < 0.004:
                self.open_steps += 1
            else:
                self.open_steps = 0
            if self.open_steps >= 36:
                self.min_clear_z = float(tcp[2])
                self._advance(step, 9, "released_in_holder", raw14)

        elif self.phase == 9:
            self.min_clear_z = min(self.min_clear_z, float(tcp[2]))
            cleared = (float(tcp[2]) - self.min_clear_z) >= 0.026 and (z_rel_table >= 0.078 or (float(tcp[2]) - self.min_clear_z) >= 0.055)
            if grip <= 0.05 and cleared and dq5 < 0.006:
                self.settle_steps += 1
            else:
                self.settle_steps = 0
            if self.settle_steps >= 6:
                self._advance(step, 10, "cleared_holder_high", raw14)

        elif self.phase == 10:
            herr = float(np.max(np.abs(q_cur - np.asarray(q_home0, dtype=np.float64))))
            wps_done = (
                transit_status is None
                or (not transit_status.active)
                or transit_status.arrived
                or transit_status.waypoint_idx >= max(0, transit_status.num_waypoints - 1)
            )
            if grip <= 0.05 and wps_done and herr <= 0.16:
                self._advance(step, 11, "entered_home_brake_basin", raw14)

        return self.phase

    def step_update(
        self,
        step: int,
        raw_state: np.ndarray,
        fq_margin: np.ndarray,
        q_home0: np.ndarray,
        *,
        transit_status: TransitStatus | None = None,
        fq_qpos: np.ndarray | None = None,
        f_est_n: float | None = None,
        free_drop_verified: bool | None = None,
        p4_creeping: bool = False,
        p4_seat_frozen: bool = False,
        p4_retrying: bool = False,
        p7_creeping: bool = False,
        z_table_ref: float | None = None,
    ) -> tuple[int, np.ndarray | None]:
        """Advance phase state machine using strictly robot-only signals.

        Args:
            step: Current episode control step index.
            raw_state: 14D, 21D, or 28D robot state (first 14 entries are right-arm state).
            fq_margin: 2D array ``qpos[fq] - finger_lower`` from Dex1-1 encoders.
            q_home0: 7D home joint configuration recorded at episode start.
            transit_status: Optional status from ``WideCoarseTransit`` during transit phases.
            fq_qpos: Optional 2D raw finger encoder positions ``qpos[fq]`` for P8 release check.
            f_est_n: Optional Jacobian-estimated damped contact force norm [N] (robot torques + URDF J).
            free_drop_verified: Optional verified low-force free-drop gate from P4/P7 local skill.
            p4_creeping: True while P4 tactile bottom-out seating creep is still advancing.
            p4_seat_frozen: True once P4 post-seat freeze locked ``q_tgt = q_cur`` after free drop.
            p4_retrying: True during P4 budget-gated retract-and-retry lift/refine/descend.
            z_table_ref: Optional RGB-estimated local workbench top-surface height Z [m].

        Returns:
            Tuple ``(phase, override_cmd_or_None)``. When ``override_cmd_or_None`` is not None,
            callers must execute it directly and discard pending action chunks.
        """
        raw14 = np.asarray(raw_state, dtype=np.float32)[:14]
        dq5, dz5, dtcp5, z_drop5 = self._record_motion_hist(raw14)
        ph_ov, cmd_ov, block_p2, block_p4 = self._guard_step(
            step, raw14, fq_margin, z_table_ref=z_table_ref
        )
        if cmd_ov is not None:
            return int(ph_ov), cmd_ov
        if block_p2 or block_p4:
            self.settle_steps = 0
            self.p3_hover_settle = 0
            self.p4_zslip_settle = 0
            return self.phase, None

        fq_sum = float(np.sum(fq_margin))
        fq_min = float(np.min(fq_margin))
        new_phase = self._update_relative(
            step=step,
            raw14=raw14,
            fq_sum=fq_sum,
            fq_min=fq_min,
            q_home0=q_home0,
            dq5=dq5,
            dz5=dz5,
            dtcp5=dtcp5,
            z_drop5=z_drop5,
            transit_status=transit_status,
            fq_qpos=fq_qpos,
            f_est_n=f_est_n,
            free_drop_verified=free_drop_verified,
            p4_creeping=p4_creeping,
            p4_seat_frozen=p4_seat_frozen,
            p4_retrying=p4_retrying,
            p7_creeping=p7_creeping,
            z_table_ref=z_table_ref,
        )
        return new_phase, None
