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

"""Zero-privilege relative phase state machine for full-cycle tank deflashing.

Strict zero-privilege Red Line:
  - Phase transitions depend ONLY on Stage A ``TankPoseEstimate``, real 6-axis
    gravity-free wrist F/T sensors, gripper opening encoders, and relative TCP
    displacements since phase entry.
  - ZERO reads of MuJoCo ``eq_active``, ``clips_broken``, or ground-truth tank pose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

from .deflash_coarse_transit import DeflashCoarseTransit
from .deflash_types import TankPoseEstimate


class DeflashCyclePhase(IntEnum):
    """Unified 8-phase zero-privilege cycle for South/West tank deflashing."""

    P0_OBSERVE_LOCALIZE = 0
    P1_FUNNEL_ALIGN = 1
    P2_APPROACH_STAGING = 2
    P3_BRACE_AND_CLAMP = 3
    P4_PEEL_STAGE1_LOCAL = 4
    P5_HANDOVER_STAGE2 = 5
    P6_PEEL_STAGE2_LOCAL = 6
    P7_CARRY_AND_PARK = 7
    DONE = 8


@dataclass
class SwitcherConfig:
    """Observable F/T, encoder, and relative-displacement phase-switching thresholds."""

    basin_center: tuple[float, float, float] = (0.90, -0.24, 0.0)
    basin_half: tuple[float, float, float] = (0.038, 0.038, 0.0785)
    min_localization_confidence: float = 0.50
    brace_contact_force_n: float = 16.0
    brace_hold_steps: int = 4
    clamp_closed_frac_max: float = 0.25
    peel_peak_force_arm_n: float = 10.0
    peel_release_force_n: float = 3.5
    peel_release_hold_steps: int = 8
    stage1_min_travel_m: float = 0.16
    stage2_min_travel_m: float = 0.12
    stage1_max_steps: int = 360
    stage2_max_steps: int = 320
    carry_lift_m: float = 0.12
    carry_hold_steps: int = 12


@dataclass
class DeflashRelativeSwitcher:
    """Observable-only phase switcher anchored on F/T, encoders, and relative TCP motion."""

    cfg: SwitcherConfig = field(default_factory=SwitcherConfig)
    phase: DeflashCyclePhase = DeflashCyclePhase.P0_OBSERVE_LOCALIZE
    phase_steps: int = 0
    phase_entry_tcp: dict[str, np.ndarray] = field(default_factory=dict)
    brace_contact_streak: int = 0
    peel_peak_force_n: float = 0.0
    peel_drop_streak: int = 0
    carry_streak: int = 0
    transitions: list[dict[str, Any]] = field(default_factory=list)

    def reset(
        self, start_phase: DeflashCyclePhase = DeflashCyclePhase.P0_OBSERVE_LOCALIZE
    ) -> None:
        self.phase = start_phase
        self.phase_steps = 0
        self.phase_entry_tcp.clear()
        self.brace_contact_streak = 0
        self.peel_peak_force_n = 0.0
        self.peel_drop_streak = 0
        self.carry_streak = 0
        self.transitions.clear()

    def _enter(
        self,
        new_phase: DeflashCyclePhase,
        step: int,
        tcp_L: np.ndarray,
        tcp_R: np.ndarray,
        reason: str,
    ) -> DeflashCyclePhase:
        old = self.phase
        self.transitions.append(
            {
                "step": int(step),
                "from": int(old),
                "to": int(new_phase),
                "reason": str(reason),
            }
        )
        self.phase = new_phase
        self.phase_steps = 0
        self.phase_entry_tcp = {
            "L": np.asarray(tcp_L, dtype=np.float64).copy(),
            "R": np.asarray(tcp_R, dtype=np.float64).copy(),
        }
        self.brace_contact_streak = 0
        self.peel_peak_force_n = 0.0
        self.peel_drop_streak = 0
        self.carry_streak = 0
        return self.phase

    def update(
        self,
        *,
        step: int,
        tcp_L: np.ndarray,
        tcp_R: np.ndarray,
        ft_L: np.ndarray,
        ft_R: np.ndarray,
        grip_2: np.ndarray,
        tank_est: TankPoseEstimate | None = None,
        transit_arrived: bool = False,
        enable_stage2: bool = True,
    ) -> DeflashCyclePhase:
        """Advance state machine using strictly non-privileged robot + RGB-D observations."""
        if not self.phase_entry_tcp:
            self.phase_entry_tcp = {
                "L": np.asarray(tcp_L, dtype=np.float64).copy(),
                "R": np.asarray(tcp_R, dtype=np.float64).copy(),
            }
        self.phase_steps += 1
        fL_n = float(np.linalg.norm(np.asarray(ft_L[:3], dtype=np.float64)))
        fR_n = float(np.linalg.norm(np.asarray(ft_R[:3], dtype=np.float64)))
        gL, gR = float(grip_2[0]), float(grip_2[1])
        travel_L = float(
            np.linalg.norm(
                np.asarray(tcp_L, dtype=np.float64) - self.phase_entry_tcp["L"]
            )
        )
        travel_R = float(
            np.linalg.norm(
                np.asarray(tcp_R, dtype=np.float64) - self.phase_entry_tcp["R"]
            )
        )

        if self.phase == DeflashCyclePhase.P0_OBSERVE_LOCALIZE:
            if (
                tank_est is not None
                and tank_est.confidence >= self.cfg.min_localization_confidence
            ):
                if DeflashCoarseTransit.is_estimate_in_basin(
                    tank_est, self.cfg.basin_center, self.cfg.basin_half
                ):
                    return self._enter(
                        DeflashCyclePhase.P2_APPROACH_STAGING,
                        step,
                        tcp_L,
                        tcp_R,
                        "already_in_basin",
                    )
                return self._enter(
                    DeflashCyclePhase.P1_FUNNEL_ALIGN,
                    step,
                    tcp_L,
                    tcp_R,
                    "needs_funnel_align",
                )

        elif self.phase == DeflashCyclePhase.P1_FUNNEL_ALIGN:
            if (
                tank_est is not None
                and tank_est.confidence >= self.cfg.min_localization_confidence
                and DeflashCoarseTransit.is_estimate_in_basin(
                    tank_est, self.cfg.basin_center, self.cfg.basin_half
                )
            ):
                return self._enter(
                    DeflashCyclePhase.P2_APPROACH_STAGING,
                    step,
                    tcp_L,
                    tcp_R,
                    "funnel_basin_reached",
                )

        elif self.phase == DeflashCyclePhase.P2_APPROACH_STAGING:
            if transit_arrived:
                return self._enter(
                    DeflashCyclePhase.P3_BRACE_AND_CLAMP,
                    step,
                    tcp_L,
                    tcp_R,
                    "staging_arrived",
                )

        elif self.phase == DeflashCyclePhase.P3_BRACE_AND_CLAMP:
            if fL_n >= self.cfg.brace_contact_force_n:
                self.brace_contact_streak += 1
            else:
                self.brace_contact_streak = 0
            if (
                self.brace_contact_streak >= self.cfg.brace_hold_steps
                and gR <= self.cfg.clamp_closed_frac_max
            ):
                return self._enter(
                    DeflashCyclePhase.P4_PEEL_STAGE1_LOCAL,
                    step,
                    tcp_L,
                    tcp_R,
                    "brace_and_ear_clamped",
                )

        elif self.phase == DeflashCyclePhase.P4_PEEL_STAGE1_LOCAL:
            self.peel_peak_force_n = max(self.peel_peak_force_n, fR_n)
            if (
                self.peel_peak_force_n >= self.cfg.peel_peak_force_arm_n
                and travel_R >= self.cfg.stage1_min_travel_m
                and fR_n <= self.cfg.peel_release_force_n
            ):
                self.peel_drop_streak += 1
            else:
                self.peel_drop_streak = 0
            if (
                self.peel_drop_streak >= self.cfg.peel_release_hold_steps
                or self.phase_steps >= self.cfg.stage1_max_steps
            ):
                nxt = (
                    DeflashCyclePhase.P5_HANDOVER_STAGE2
                    if enable_stage2
                    else DeflashCyclePhase.P7_CARRY_AND_PARK
                )
                return self._enter(
                    nxt,
                    step,
                    tcp_L,
                    tcp_R,
                    "stage1_peel_load_released",
                )

        elif self.phase == DeflashCyclePhase.P5_HANDOVER_STAGE2:
            if (
                transit_arrived
                and fR_n >= self.cfg.brace_contact_force_n
                and gL <= self.cfg.clamp_closed_frac_max
            ):
                return self._enter(
                    DeflashCyclePhase.P6_PEEL_STAGE2_LOCAL,
                    step,
                    tcp_L,
                    tcp_R,
                    "stage2_handover_clamped",
                )

        elif self.phase == DeflashCyclePhase.P6_PEEL_STAGE2_LOCAL:
            self.peel_peak_force_n = max(self.peel_peak_force_n, fL_n)
            if (
                self.peel_peak_force_n >= self.cfg.peel_peak_force_arm_n
                and travel_L >= self.cfg.stage2_min_travel_m
                and fL_n <= self.cfg.peel_release_force_n
            ):
                self.peel_drop_streak += 1
            else:
                self.peel_drop_streak = 0
            if (
                self.peel_drop_streak >= self.cfg.peel_release_hold_steps
                or self.phase_steps >= self.cfg.stage2_max_steps
            ):
                return self._enter(
                    DeflashCyclePhase.P7_CARRY_AND_PARK,
                    step,
                    tcp_L,
                    tcp_R,
                    "stage2_peel_detached",
                )

        elif self.phase == DeflashCyclePhase.P7_CARRY_AND_PARK:
            dz_L = float(tcp_L[2] - self.phase_entry_tcp["L"][2])
            dz_R = float(tcp_R[2] - self.phase_entry_tcp["R"][2])
            if max(dz_L, dz_R) >= self.cfg.carry_lift_m or transit_arrived:
                self.carry_streak += 1
            else:
                self.carry_streak = 0
            if self.carry_streak >= self.cfg.carry_hold_steps:
                return self._enter(
                    DeflashCyclePhase.DONE,
                    step,
                    tcp_L,
                    tcp_R,
                    "carry_and_park_complete",
                )

        return self.phase
