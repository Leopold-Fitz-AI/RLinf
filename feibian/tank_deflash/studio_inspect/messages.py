# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Shared Studio messages for the interactive SX12 Tank Clip & Flash Inspector."""

from __future__ import annotations

import dataclasses
from typing import Literal

from mujoco.studio import messages

ActionName = Literal[
    "manual",
    "lock_nx",
    "peel_negy",
    "break_ear_slow",
    "peel_ear_fast",
    "peel_posy",
    "reset",
    "randomize_tank",
]


@dataclasses.dataclass(frozen=True)
class ActionCommandEvent(messages.Event):
    """UI -> sim: switch active interactive peeling/pulling demo or reset tank."""

    action: ActionName = "manual"


@dataclasses.dataclass(frozen=True)
class PhysicsParamsSnapshot(messages.Snapshot):
    """UI -> sim: live tunable thermal mode and CAD clip fracture thresholds."""

    thermal_state: str = "warm"  # warm | cooled
    clip_break_force_n: float = 38.0
    clip_inplane_lock_mult: float = 2.0
    clip_wrong_side_lock_mult: float = 3.6
    ear_neck_break_force_n: float = 11.5
    pull_force_n: float = 68.0


@dataclasses.dataclass(frozen=True)
class ClipRow:
    """Per-clip live telemetry entry."""

    name: str
    force_n: float
    eff_threshold_n: float
    peel_angle_deg: float
    seq_locked: bool
    broken: bool
    break_time_s: float | None = None


@dataclasses.dataclass(frozen=True)
class InspectorTelemetry(messages.Snapshot):
    """sim -> UI: latest-wins live fracture & clip force telemetry."""

    sim_time: float = 0.0
    action: str = "manual"
    thermal_state: str = "warm"
    neg_y_broken: int = 0
    neg_y_total: int = 0
    pos_y_broken: int = 0
    pos_y_total: int = 0
    ear_seam_broken: int = 0
    ear_seam_total: int = 0
    ear_neck_broken: int = 0
    ear_neck_total: int = 0
    ear_premature_break: bool = False
    ear_pull_speed_mps: float = 0.0
    ear_neck_eff_n: float = 11.5
    tank_shift_mm: float = 0.0
    clips: tuple[ClipRow, ...] = ()
