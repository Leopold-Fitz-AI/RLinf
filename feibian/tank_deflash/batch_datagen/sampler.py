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

"""Feasibility-conditioned low-discrepancy stratified sampler for batch deflash datagen."""

from __future__ import annotations

import json
import logging
import math
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import qmc

from .config import (
    BatchGenConfig,
    ControlMode,
    EpisodeSpec,
    PhysicsDRSpec,
    RecoveryKind,
    SkillKind,
    StationKind,
    resolve_station_spec,
)

logger = logging.getLogger(__name__)

# Active recovery regimes (excluding NONE) for structured DAgger-like coverage.
_ACTIVE_RECOVERY_KINDS: tuple[RecoveryKind, ...] = (
    RecoveryKind.APPROACH_OFFSET,
    RecoveryKind.MID_PEEL_SLIP_REBITE,
    RecoveryKind.STICKY_STALL_ADAPT,
)

# Number of quasi-random uniform [0, 1) coordinates consumed per candidate episode:
#  0: tank_x
#  1: tank_y
#  2: tank_yaw_jitter
#  3: thermal_state (categorical)
#  4: adhesion_level (categorical)
#  5: table_friction
#  6: pad_friction
#  7: pad_solref_time
#  8: peel_angle_deg
#  9: peel_speed_scale
# 10: clamp_col_offset (discrete int)
# 11: brace_force_target_n
# 12: gripper_deadtime_s
# 13: gripper_speed_mps
# 14: sticky_force_scale
# 15: recovery_trigger / kind
# 16: approach_offset_x
# 17: approach_offset_y
# 18: approach_offset_z
_QMC_DIM = 19

ReachabilityFn = Callable[[float, float, float, SkillKind], tuple[bool, dict[str, Any]]]


def _lerp(u: float, lo: float, hi: float) -> float:
    return float(lo + np.clip(u, 0.0, 1.0) * (hi - lo))


def _sample_categorical(
    u: float,
    choices: tuple[str, ...],
    weights: tuple[float, ...],
) -> str:
    if not choices:
        raise ValueError("Categorical choices must be non-empty")
    if len(choices) != len(weights):
        raise ValueError(
            f"Categorical choices/weights length mismatch: {len(choices)} != {len(weights)}"
        )
    w = np.asarray(weights, dtype=np.float64)
    total = float(np.sum(w))
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError(
            f"Categorical weights must sum to a positive finite value, got {weights!r}"
        )
    cdf = np.cumsum(w / total)
    idx = int(np.searchsorted(cdf, float(np.clip(u, 0.0, 1.0 - 1e-12)), side="right"))
    idx = min(idx, len(choices) - 1)
    return str(choices[idx])


def _sample_int_inclusive(u: float, lo: int, hi: int) -> int:
    if lo > hi:
        raise ValueError(f"Integer bounds must satisfy lo <= hi, got ({lo}, {hi})")
    span = hi - lo + 1
    offset = min(span - 1, int(math.floor(float(np.clip(u, 0.0, 1.0 - 1e-12)) * span)))
    return int(lo + offset)


def _center_yaw_for_skill(skill: SkillKind) -> float:
    """Return nominal tank yaw (rad) so the target flash faces the robot stance."""
    if skill == SkillKind.PEEL_SHORT_FIXED:
        # Short flash lives on +Y in tank frame; rotating by pi puts it facing -Y toward South base.
        return math.pi
    if skill in (
        SkillKind.PEEL_SHORT_WEST,
        SkillKind.FUNNEL_WEST_ALIGN,
        SkillKind.CHAINED_WEST_CYCLE,
    ):
        # On West corridor (base facing +X), yaw=+pi/2 puts +Y short flash facing -X toward base.
        return 0.5 * math.pi
    return 0.0


def _derive_episode_seed(base_seed: int, index: int, salt: int = 0) -> int:
    """Deterministic 31-bit non-negative seed derived from (base_seed, index, salt)."""
    seq = np.random.SeedSequence(
        [int(base_seed) & 0xFFFFFFFF, int(index) & 0xFFFFFFFF, int(salt) & 0xFFFFFFFF]
    )
    return int(seq.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)


def _sample_approach_offset(
    ux: float,
    uy: float,
    uz: float,
) -> tuple[float, float, float]:
    """Sample a structured approach-offset perturbation (m) that reliably exercises recovery."""
    dx = _lerp(ux, -0.015, 0.015)
    dy = _lerp(uy, -0.015, 0.015)
    # Keep Z offset non-negative so low-table recovery passes do not force tabletop strikes.
    dz = _lerp(uz, 0.0, 0.014)
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    min_norm = 0.006
    if norm < min_norm:
        if norm < 1e-9:
            dx = min_norm
        else:
            scale = min_norm / norm
            dx, dy, dz = dx * scale, dy * scale, dz * scale
    return (round(dx, 5), round(dy, 5), round(dz, 5))


def make_branch_specs(
    parent: EpisodeSpec,
    num_branches: int,
    *,
    dr: PhysicsDRSpec | None = None,
    start_episode_id: int | None = None,
) -> list[EpisodeSpec]:
    """Generate K diverse post-grasp continuation specs sharing a parent prefix snapshot.

    Branch 0 preserves the exact parent continuation parameters; branches 1..K-1 vary
    peel angle, peel speed, sticky force scale, brace target force, and post-grasp
    recovery mode via deterministic low-discrepancy Sobol shifts while keeping the
    pre-grasp tank pose, station, and thermal/adhesion state identical.
    """
    if num_branches < 1:
        raise ValueError(f"num_branches must be >= 1, got {num_branches}")

    dr_spec = dr if dr is not None else PhysicsDRSpec()
    base_ep_id = (
        parent.episode_id if start_episode_id is None else int(start_episode_id)
    )
    root_parent_id = parent.parent_episode_id

    branch0 = replace(
        parent,
        episode_id=base_ep_id,
        parent_episode_id=root_parent_id,
        branch_index=0,
    )
    if num_branches == 1:
        return [branch0]

    extra = num_branches - 1
    m = max(1, int(math.ceil(math.log2(extra))))
    engine = qmc.Sobol(
        d=4,
        scramble=True,
        rng=np.random.default_rng(
            _derive_episode_seed(parent.seed, root_parent_id, salt=7919)
        ),
    )
    samples = engine.random_base2(m)[:extra]

    post_grasp_recoveries: tuple[RecoveryKind, ...] = (
        RecoveryKind.NONE,
        RecoveryKind.MID_PEEL_SLIP_REBITE,
        RecoveryKind.STICKY_STALL_ADAPT,
    )

    specs: list[EpisodeSpec] = [branch0]
    for b_idx in range(1, num_branches):
        u = samples[b_idx - 1]
        peel_angle = _lerp(float(u[0]), *dr_spec.peel_angle_deg_range)
        peel_speed = _lerp(float(u[1]), *dr_spec.peel_speed_scale_range)
        sticky_scale = _lerp(float(u[2]), *dr_spec.sticky_force_scale_range)
        brace_force = _lerp(float(u[3]), *dr_spec.brace_force_target_range_n)
        # Ensure branches cover both nominal and post-grasp recovery regimes cleanly.
        rec_kind = post_grasp_recoveries[int(b_idx % len(post_grasp_recoveries))]

        specs.append(
            replace(
                parent,
                episode_id=base_ep_id + b_idx,
                seed=_derive_episode_seed(parent.seed, b_idx, salt=104729),
                parent_episode_id=root_parent_id,
                peel_angle_deg=round(peel_angle, 3),
                peel_speed_scale=round(peel_speed, 4),
                sticky_force_scale=round(sticky_scale, 4),
                brace_force_target_n=round(brace_force, 3),
                recovery_kind=rec_kind,
                approach_offset_xyz_m=(0.0, 0.0, 0.0),
                branch_index=b_idx,
            )
        )
    return specs


def load_dagger_seeds(
    path: Path,
    *,
    cfg: BatchGenConfig | None = None,
    base_episode_id: int = 0,
) -> list[EpisodeSpec]:
    """Ingest external ``dagger_recovery_seeds.json`` (or raw EpisodeSpec list) into Pass-1 specs.

    Supports two schemas seamlessly:
    1. Real2Sim WP5 ``failure_replay_dagger.py`` format:
       ``{"seeds": [{"tank_xy_yaw_deg": [x, y, deg], "suggested_dr_overrides": {...}, ...}]}``
       which expands each failure seed into low-discrepancy jittered recovery specs.
    2. Direct JSON list (or ``{"specs": [...]}``) of serialized ``EpisodeSpec`` dicts.
    """
    seed_path = Path(path)
    if not seed_path.is_file():
        raise FileNotFoundError(f"DAgger seed file not found: {seed_path}")

    with open(seed_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    # Case 1: direct list of serialized EpisodeSpec dicts.
    if isinstance(payload, list):
        return [EpisodeSpec.from_dict(item) for item in payload]
    if isinstance(payload, dict) and isinstance(payload.get("specs"), list):
        return [EpisodeSpec.from_dict(item) for item in payload["specs"]]

    if not isinstance(payload, dict) or not isinstance(payload.get("seeds"), list):
        raise ValueError(
            f"Unrecognized DAgger seed JSON format in '{seed_path}': expected 'seeds' list or EpisodeSpec list"
        )

    station = cfg.station if cfg is not None else StationKind.FRONT_95CM
    control_mode = cfg.control_mode if cfg is not None else ControlMode.MIT_PHASE4
    dr = cfg.physics_dr if cfg is not None else PhysicsDRSpec()
    base_seed = cfg.base_seed if cfg is not None else 20261216
    target_seams = cfg.target_peel_seams if cfg is not None else 10

    specs: list[EpisodeSpec] = []
    ep_id = int(base_episode_id)

    for seed_idx, entry in enumerate(payload["seeds"]):
        if not isinstance(entry, dict):
            raise ValueError(
                f"DAgger seed entry #{seed_idx} must be a dict, got {type(entry).__name__}"
            )

        # If the entry itself is already a complete EpisodeSpec dict, load directly.
        if all(
            k in entry
            for k in (
                "skill",
                "station",
                "control_mode",
                "tank_x",
                "tank_y",
                "tank_yaw_rad",
            )
        ):
            spec = EpisodeSpec.from_dict(entry)
            specs.append(spec)
            ep_id = max(ep_id, spec.episode_id + 1)
            continue

        pose = entry.get("tank_xy_yaw_deg")
        if pose is None or len(pose) != 3:
            raise ValueError(
                f"DAgger seed entry #{seed_idx} missing 3-element 'tank_xy_yaw_deg', got {pose!r}"
            )
        tx0, ty0, yaw0_deg = float(pose[0]), float(pose[1]), float(pose[2])
        yaw0_rad = math.radians(yaw0_deg)

        overrides = entry.get("suggested_dr_overrides") or {}
        xy_jit = overrides.get("tank_xy_jitter_m", [0.04, 0.04])
        dx_jit = (
            float(xy_jit[0])
            if isinstance(xy_jit, (list, tuple)) and len(xy_jit) >= 1
            else 0.04
        )
        dy_jit = (
            float(xy_jit[1])
            if isinstance(xy_jit, (list, tuple)) and len(xy_jit) >= 2
            else dx_jit
        )
        yaw_jit_deg = float(overrides.get("tank_yaw_jitter_deg", 8.0))
        n_traj = max(1, int(overrides.get("n_recovery_trajectories", 1)))

        skill_raw = entry.get("skill")
        if skill_raw is not None:
            skill = SkillKind(skill_raw)
        else:
            skill = SkillKind.RECOVERY_PEEL

        m = max(1, int(math.ceil(math.log2(n_traj))))
        qmc_engine = qmc.Sobol(
            d=_QMC_DIM,
            scramble=True,
            rng=np.random.default_rng(
                _derive_episode_seed(base_seed, seed_idx, salt=31337)
            ),
        )
        u_batch = qmc_engine.random_base2(m)[:n_traj]

        for j in range(n_traj):
            u = u_batch[j]
            tx = float(tx0 + _lerp(float(u[0]), -dx_jit, dx_jit))
            ty = float(ty0 + _lerp(float(u[1]), -dy_jit, dy_jit))
            tyaw = float(
                yaw0_rad + math.radians(_lerp(float(u[2]), -yaw_jit_deg, yaw_jit_deg))
            )

            rec_kind = _ACTIVE_RECOVERY_KINDS[j % len(_ACTIVE_RECOVERY_KINDS)]
            if "recovery_kind" in entry:
                rec_kind = RecoveryKind(entry["recovery_kind"])

            approach_offset = (
                _sample_approach_offset(float(u[16]), float(u[17]), float(u[18]))
                if rec_kind == RecoveryKind.APPROACH_OFFSET
                else (0.0, 0.0, 0.0)
            )

            specs.append(
                EpisodeSpec(
                    episode_id=ep_id,
                    seed=_derive_episode_seed(base_seed, ep_id, salt=55555),
                    parent_episode_id=ep_id,
                    skill=skill,
                    station=station,
                    control_mode=control_mode,
                    tank_x=round(tx, 5),
                    tank_y=round(ty, 5),
                    tank_yaw_rad=round(tyaw, 6),
                    thermal_state=str(
                        entry.get(
                            "thermal_state",
                            _sample_categorical(
                                float(u[3]), dr.thermal_states, dr.thermal_weights
                            ),
                        )
                    ),
                    adhesion_level=str(
                        entry.get(
                            "adhesion_level",
                            _sample_categorical(
                                float(u[4]), dr.adhesion_levels, dr.adhesion_weights
                            ),
                        )
                    ),
                    table_friction=round(
                        _lerp(float(u[5]), *dr.table_friction_range), 5
                    ),
                    pad_friction=round(_lerp(float(u[6]), *dr.pad_friction_range), 5),
                    pad_solref_time=round(
                        _lerp(float(u[7]), *dr.pad_solref_time_range), 5
                    ),
                    peel_angle_deg=round(
                        _lerp(float(u[8]), *dr.peel_angle_deg_range), 3
                    ),
                    peel_speed_scale=round(
                        _lerp(float(u[9]), *dr.peel_speed_scale_range), 4
                    ),
                    clamp_col_offset=_sample_int_inclusive(
                        float(u[10]), *dr.clamp_col_offset_range
                    ),
                    brace_force_target_n=round(
                        _lerp(float(u[11]), *dr.brace_force_target_range_n), 3
                    ),
                    gripper_deadtime_s=round(
                        _lerp(float(u[12]), *dr.gripper_deadtime_s_range), 5
                    ),
                    gripper_speed_mps=round(
                        _lerp(float(u[13]), *dr.gripper_speed_mps_range), 5
                    ),
                    sticky_force_scale=round(
                        _lerp(float(u[14]), *dr.sticky_force_scale_range), 4
                    ),
                    recovery_kind=rec_kind,
                    approach_offset_xyz_m=approach_offset,
                    target_peel_seams=target_seams,
                    branch_index=0,
                )
            )
            ep_id += 1

    logger.info("Loaded %d DAgger recovery specs from %s", len(specs), seed_path)
    return specs


class FeasibleStratifiedSampler:
    """Deterministic QMC stratified DR sampler with kinematic reachability pre-filtering."""

    def __init__(
        self,
        cfg: BatchGenConfig,
        *,
        method: str = "sobol",
        reachability_fn: ReachabilityFn | None = None,
        dagger_seeds: list[EpisodeSpec] | None = None,
        filter_dagger_seeds: bool = True,
        start_episode_id: int = 0,
    ) -> None:
        if method not in ("sobol", "lhs"):
            raise ValueError(
                f"Unsupported QMC method {method!r}; expected 'sobol' or 'lhs'"
            )
        if not cfg.skills:
            raise ValueError("BatchGenConfig.skills must be non-empty")

        self.cfg = cfg
        self.dr = cfg.physics_dr
        self.method = method
        self.reachability_fn = reachability_fn
        self.filter_dagger_seeds = bool(filter_dagger_seeds)
        self._skills: tuple[SkillKind, ...] = tuple(cfg.skills)
        self._station_spec = resolve_station_spec(
            cfg.station, assets_root=cfg.assets_root
        )
        self._nominal_tank_xy: tuple[float, float] = (
            float(self._station_spec.nominal_tank_xy_yaw[0]),
            float(self._station_spec.nominal_tank_xy_yaw[1]),
        )
        self._skill_cursor = 0
        self._next_episode_id = int(start_episode_id)
        self._candidate_index = 0

        # Per-skill independent QMC streams ensure balanced low-discrepancy coverage per skill.
        self._qmc_engines: dict[SkillKind, Any] = {}
        self._qmc_buffers: dict[SkillKind, np.ndarray] = {}
        self._qmc_pos: dict[SkillKind, int] = {}
        self._qmc_chunk_pow2 = 6  # 64 points per power-of-2 batch
        for idx, skill in enumerate(self._skills):
            rng = np.random.default_rng(
                _derive_episode_seed(cfg.base_seed, idx, salt=9187)
            )
            if method == "sobol":
                self._qmc_engines[skill] = qmc.Sobol(d=_QMC_DIM, scramble=True, rng=rng)
            else:
                self._qmc_engines[skill] = qmc.LatinHypercube(
                    d=_QMC_DIM, scramble=True, rng=rng
                )
            self._qmc_buffers[skill] = np.empty((0, _QMC_DIM), dtype=np.float64)
            self._qmc_pos[skill] = 0

        self._dagger_queue: list[EpisodeSpec] = (
            list(dagger_seeds) if dagger_seeds else []
        )
        self._dagger_cursor = 0

        # Pre-filter telemetry stats.
        self._total_candidates = 0
        self._accepted_candidates = 0
        self._rejected_unreachable = 0
        self._dagger_accepted = 0
        self._dagger_rejected = 0
        self._prefilter_total_ms = 0.0
        self._prefilter_calls = 0
        self._per_skill_accepted: Counter[str] = Counter()
        self._per_skill_rejected: Counter[str] = Counter()
        self._rejection_reasons: Counter[str] = Counter()

    def _next_qmc_vector(self, skill: SkillKind) -> np.ndarray:
        buf = self._qmc_buffers[skill]
        pos = self._qmc_pos[skill]
        if pos >= len(buf):
            engine = self._qmc_engines[skill]
            # Use random(n) instead of random_base2(m): Sobol.random_base2 raises
            # ValueError on the 3rd chunk (128 + 64 = 192 is not a power of 2).
            buf = engine.random(1 << self._qmc_chunk_pow2)
            self._qmc_buffers[skill] = buf
            pos = 0
        self._qmc_pos[skill] = pos + 1
        return buf[pos]

    def _build_candidate_spec(
        self, skill: SkillKind, u: np.ndarray, ep_id: int
    ) -> EpisodeSpec:
        dr = self.dr
        base_se2 = self._station_spec.get_base_se2(skill)
        basin = self._station_spec.get_basin(skill)
        from_chute = False
        chute_dx_m = 0.0
        chute_ds_m = 0.0
        chute_dyaw_deg = 0.0
        chute_friction = float(dr.flash_pull_south_chute_friction)

        if skill in (SkillKind.FUNNEL_SOUTH_DROP, SkillKind.CHAINED_SOUTH_CYCLE):
            # Wide production drop distribution shifted to the station's South nominal center.
            shift_x = basin.center_x - 0.90
            shift_y = basin.center_y - (-0.24)
            tx = _lerp(
                float(u[0]),
                dr.funnel_south_x_range[0] + shift_x,
                dr.funnel_south_x_range[1] + shift_x,
            )
            ty = _lerp(
                float(u[1]),
                dr.funnel_south_y_range[0] + shift_y,
                dr.funnel_south_y_range[1] + shift_y,
            )
            tyaw = math.radians(_lerp(float(u[2]), *dr.funnel_south_yaw_deg_range))
        elif skill in (
            SkillKind.FLASH_PULL_SOUTH_ALIGN,
            SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE,
        ):
            # Real 56-deg chute drops with fixed South stance base_se2.
            from_chute = True
            chute_dx_m = round(
                _lerp(float(u[0]), *dr.flash_pull_south_chute_dx_range_m), 5
            )
            chute_ds_m = round(
                _lerp(float(u[1]), *dr.flash_pull_south_chute_ds_range_m), 5
            )
            chute_dyaw_deg = round(
                _lerp(float(u[2]), *dr.flash_pull_south_chute_dyaw_deg_range), 3
            )
            tx = basin.center_x
            ty = basin.center_y
            tyaw = basin.center_yaw_rad
        elif skill in (SkillKind.FUNNEL_WEST_ALIGN, SkillKind.CHAINED_WEST_CYCLE):
            # Wide skewed west-side distribution shifted to the station's West nominal center.
            shift_x = basin.center_x - 0.96
            shift_y = basin.center_y - 0.0
            tx = _lerp(
                float(u[0]),
                dr.funnel_west_x_range[0] + shift_x,
                dr.funnel_west_x_range[1] + shift_x,
            )
            ty = _lerp(
                float(u[1]),
                dr.funnel_west_y_range[0] + shift_y,
                dr.funnel_west_y_range[1] + shift_y,
            )
            tyaw = math.radians(_lerp(float(u[2]), *dr.funnel_west_yaw_deg_range))
        elif skill in (
            SkillKind.FLASH_PULL_WEST_ALIGN,
            SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE,
        ):
            # Post-South wide distribution with neg_y removed and fixed global west_base_se2.
            tx = _lerp(float(u[0]), *dr.flash_pull_west_x_range)
            ty = _lerp(float(u[1]), *dr.flash_pull_west_y_range)
            tyaw = math.radians(_lerp(float(u[2]), *dr.flash_pull_west_yaw_deg_range))
            base_se2 = self._station_spec.west_base_se2
        elif skill in (
            SkillKind.PEEL_LONG_FIXED,
            SkillKind.PEEL_SHORT_FIXED,
            SkillKind.PEEL_SHORT_WEST,
            SkillKind.RECOVERY_PEEL,
        ):
            # Sample strictly inside the empirically verified feasible peel basin.
            if skill == SkillKind.RECOVERY_PEEL:
                target_skill = (
                    SkillKind.PEEL_SHORT_FIXED
                    if (self._per_skill_accepted[skill.value] % 2 == 1)
                    else SkillKind.PEEL_LONG_FIXED
                )
                peel_basin = self._station_spec.get_basin(target_skill)
            else:
                peel_basin = basin
            hx = min(peel_basin.half_x_m, dr.peel_basin_half_xy_m)
            hy = min(peel_basin.half_y_m, dr.peel_basin_half_xy_m)
            hyaw_deg = min(peel_basin.half_yaw_deg, dr.peel_basin_half_yaw_deg)
            tx = peel_basin.center_x + _lerp(float(u[0]), -hx, hx)
            ty = peel_basin.center_y + _lerp(float(u[1]), -hy, hy)
            tyaw = peel_basin.center_yaw_rad + math.radians(
                _lerp(float(u[2]), -hyaw_deg, hyaw_deg)
            )
        else:
            nx, ny = self._nominal_tank_xy
            shift_x = nx - 0.90
            shift_y = ny - (-0.24)
            x_lo = dr.tank_x_range[0] + shift_x
            x_hi = dr.tank_x_range[1] + shift_x
            y_lo = dr.tank_y_range[0] + shift_y
            y_hi = dr.tank_y_range[1] + shift_y
            tx = _lerp(float(u[0]), x_lo, x_hi)
            ty = _lerp(float(u[1]), y_lo, y_hi)
            if skill == SkillKind.ALIGN_SOUTH_FIXED:
                # Keep tank south of nominal Y (-1.5 cm margin) so direct zero-normal-load
                # +X/-X/+Y sidewall pushes always reduce alignment error by >= 4 cm at any mu_table.
                y_hi_align = min(y_hi, ny - 0.015)
                y_lo_align = min(y_lo, y_hi_align)
                ty = min(ty, y_hi_align)
                dx = tx - nx
                dy = ty - ny
                dist = math.hypot(dx, dy)
                min_offset = 0.065
                if dist < min_offset:
                    if dist < 1e-6:
                        ang = -math.pi * float(
                            u[16]
                        )  # lower hemisphere (south / left / right)
                        ux_d, uy_d = math.cos(ang), math.sin(ang)
                    else:
                        ux_d, uy_d = dx / dist, dy / dist
                    target_r = min_offset + 0.025 * float(u[17])
                    tx = float(np.clip(nx + ux_d * target_r, x_lo, x_hi))
                    ty = float(np.clip(ny + uy_d * target_r, y_lo_align, y_hi_align))
                    rem_dy = ty - ny
                    if math.hypot(tx - nx, rem_dy) < min_offset:
                        req_dx = math.sqrt(
                            max(0.0, min_offset * min_offset - rem_dy * rem_dy)
                        )
                        sign_x = 1.0 if ux_d >= 0.0 else -1.0
                        cand_x = nx + sign_x * req_dx
                        if x_lo <= cand_x <= x_hi:
                            tx = cand_x
                        else:
                            tx = float(np.clip(nx - sign_x * req_dx, x_lo, x_hi))
            yaw_center = _center_yaw_for_skill(skill)
            yaw_jitter_rad = math.radians(_lerp(float(u[2]), *dr.tank_yaw_deg_range))
            tyaw = yaw_center + yaw_jitter_rad

        thermal = _sample_categorical(
            float(u[3]), dr.thermal_states, dr.thermal_weights
        )
        adhesion = _sample_categorical(
            float(u[4]), dr.adhesion_levels, dr.adhesion_weights
        )
        table_fric = _lerp(float(u[5]), *dr.table_friction_range)
        pad_fric = _lerp(float(u[6]), *dr.pad_friction_range)
        pad_solref = _lerp(float(u[7]), *dr.pad_solref_time_range)
        peel_angle = _lerp(float(u[8]), *dr.peel_angle_deg_range)
        peel_speed = _lerp(float(u[9]), *dr.peel_speed_scale_range)
        clamp_col_offset = _sample_int_inclusive(
            float(u[10]), *dr.clamp_col_offset_range
        )
        brace_force = _lerp(float(u[11]), *dr.brace_force_target_range_n)
        grip_deadtime = _lerp(float(u[12]), *dr.gripper_deadtime_s_range)
        grip_speed = _lerp(float(u[13]), *dr.gripper_speed_mps_range)
        sticky_scale = _lerp(float(u[14]), *dr.sticky_force_scale_range)

        u_rec = float(u[15])
        if skill in (
            SkillKind.FUNNEL_SOUTH_DROP,
            SkillKind.FUNNEL_WEST_ALIGN,
            SkillKind.FLASH_PULL_WEST_ALIGN,
            SkillKind.FLASH_PULL_SOUTH_ALIGN,
            SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE,
            SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE,
        ):
            recovery_kind = RecoveryKind.NONE
        elif skill == SkillKind.RECOVERY_PEEL:
            rec_idx = min(
                len(_ACTIVE_RECOVERY_KINDS) - 1,
                int(u_rec * len(_ACTIVE_RECOVERY_KINDS)),
            )
            recovery_kind = _ACTIVE_RECOVERY_KINDS[rec_idx]
        elif dr.recovery_prob > 0.0 and u_rec < dr.recovery_prob:
            scaled = u_rec / max(dr.recovery_prob, 1e-12)
            rec_idx = min(
                len(_ACTIVE_RECOVERY_KINDS) - 1,
                int(scaled * len(_ACTIVE_RECOVERY_KINDS)),
            )
            recovery_kind = _ACTIVE_RECOVERY_KINDS[rec_idx]
        else:
            recovery_kind = RecoveryKind.NONE

        approach_offset = (
            _sample_approach_offset(float(u[16]), float(u[17]), float(u[18]))
            if recovery_kind == RecoveryKind.APPROACH_OFFSET
            else (0.0, 0.0, 0.0)
        )

        ep_seed = _derive_episode_seed(
            self.cfg.base_seed, self._candidate_index, salt=17
        )
        self._candidate_index += 1

        return EpisodeSpec(
            episode_id=ep_id,
            seed=ep_seed,
            parent_episode_id=ep_id,
            skill=skill,
            station=self.cfg.station,
            control_mode=self.cfg.control_mode,
            tank_x=round(tx, 5),
            tank_y=round(ty, 5),
            tank_yaw_rad=round(tyaw, 6),
            thermal_state=thermal,
            adhesion_level=adhesion,
            table_friction=round(table_fric, 5),
            pad_friction=round(pad_fric, 5),
            pad_solref_time=round(pad_solref, 5),
            peel_angle_deg=round(peel_angle, 3),
            peel_speed_scale=round(peel_speed, 4),
            clamp_col_offset=clamp_col_offset,
            brace_force_target_n=round(brace_force, 3),
            gripper_deadtime_s=round(grip_deadtime, 5),
            gripper_speed_mps=round(grip_speed, 5),
            sticky_force_scale=round(sticky_scale, 4),
            recovery_kind=recovery_kind,
            approach_offset_xyz_m=approach_offset,
            target_peel_seams=self.cfg.target_peel_seams,
            branch_index=0,
            base_se2=base_se2,
            neg_y_removed=skill
            in (
                SkillKind.FLASH_PULL_WEST_ALIGN,
                SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE,
            ),
            from_chute=from_chute,
            chute_dx_m=chute_dx_m,
            chute_ds_m=chute_ds_m,
            chute_dyaw_deg=chute_dyaw_deg,
            chute_friction=chute_friction,
        )

    def _check_feasible(self, spec: EpisodeSpec) -> tuple[bool, dict[str, Any]]:
        if self.reachability_fn is None:
            return True, {}
        t0 = time.perf_counter()
        ok, info = self.reachability_fn(
            spec.tank_x, spec.tank_y, spec.tank_yaw_rad, spec.skill
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._prefilter_total_ms += elapsed_ms
        self._prefilter_calls += 1
        return bool(ok), (info if isinstance(info, dict) else {})

    def next_spec(
        self,
        *,
        max_rejections: int = 256,
        id_stride: int = 1,
    ) -> EpisodeSpec | None:
        """Draw the next feasible EpisodeSpec, pre-filtering unreachable poses in < 2 ms."""
        if id_stride < 1:
            raise ValueError(f"id_stride must be >= 1, got {id_stride}")

        rejections = 0

        # 1. Drain any queued DAgger recovery seeds first.
        while self._dagger_cursor < len(self._dagger_queue):
            raw = self._dagger_queue[self._dagger_cursor]
            self._dagger_cursor += 1
            self._total_candidates += 1

            ep_id = self._next_episode_id
            candidate = replace(
                raw, episode_id=ep_id, parent_episode_id=ep_id, branch_index=0
            )

            if self.filter_dagger_seeds and self.reachability_fn is not None:
                ok, info = self._check_feasible(candidate)
                if not ok:
                    self._rejected_unreachable += 1
                    self._dagger_rejected += 1
                    self._per_skill_rejected[candidate.skill.value] += 1
                    reason = str(info.get("reason", "unreachable"))
                    self._rejection_reasons[reason] += 1
                    rejections += 1
                    if rejections >= max_rejections:
                        return None
                    continue

            self._next_episode_id += id_stride
            self._accepted_candidates += 1
            self._dagger_accepted += 1
            self._per_skill_accepted[candidate.skill.value] += 1
            return candidate

        # 2. Sample stratified QMC candidates round-robin across configured skills.
        while rejections < max_rejections:
            skill = self._skills[self._skill_cursor % len(self._skills)]
            self._skill_cursor += 1
            u = self._next_qmc_vector(skill)
            ep_id = self._next_episode_id
            candidate = self._build_candidate_spec(skill, u, ep_id)
            self._total_candidates += 1

            ok, info = self._check_feasible(candidate)
            if ok:
                self._next_episode_id += id_stride
                self._accepted_candidates += 1
                self._per_skill_accepted[skill.value] += 1
                return candidate

            self._rejected_unreachable += 1
            self._per_skill_rejected[skill.value] += 1
            reason = str(info.get("reason", "unreachable"))
            self._rejection_reasons[reason] += 1
            rejections += 1

        logger.warning(
            "Pre-filter exhausted max_rejections=%d across skills=%s (acceptance=%.1f%%)",
            max_rejections,
            [s.value for s in self._skills],
            self.get_stats()["acceptance_rate"] * 100.0,
        )
        return None

    def sample_specs(
        self,
        count: int,
        *,
        max_attempts: int | None = None,
        id_stride: int = 1,
    ) -> list[EpisodeSpec]:
        """Sample up to ``count`` feasible EpisodeSpecs, logging pre-filter acceptance rate."""
        if count < 0:
            raise ValueError(f"count must be >= 0, got {count}")
        if count == 0:
            return []

        budget = max_attempts if max_attempts is not None else max(count * 8, 64)
        results: list[EpisodeSpec] = []
        start_total = self._total_candidates

        while len(results) < count:
            used = self._total_candidates - start_total
            remaining = budget - used
            if remaining <= 0:
                break
            spec = self.next_spec(max_rejections=remaining, id_stride=id_stride)
            if spec is None:
                break
            results.append(spec)

        stats = self.get_stats()
        logger.info(
            "Stratified sampler produced %d/%d specs (prefilter pass=%.1f%%, avg=%.2f ms, rejected=%d)",
            len(results),
            count,
            stats["acceptance_rate"] * 100.0,
            stats["avg_prefilter_ms"],
            stats["rejected_unreachable"],
        )
        return results

    def make_branch_specs(
        self,
        parent: EpisodeSpec,
        num_branches: int,
        *,
        start_episode_id: int | None = None,
    ) -> list[EpisodeSpec]:
        """Delegate to module-level ``make_branch_specs`` using this sampler's PhysicsDRSpec."""
        return make_branch_specs(
            parent,
            num_branches,
            dr=self.dr,
            start_episode_id=start_episode_id,
        )

    @staticmethod
    def load_dagger_seeds(
        path: Path,
        *,
        cfg: BatchGenConfig | None = None,
        base_episode_id: int = 0,
    ) -> list[EpisodeSpec]:
        """Delegate to module-level ``load_dagger_seeds``."""
        return load_dagger_seeds(path, cfg=cfg, base_episode_id=base_episode_id)

    def get_stats(self) -> dict[str, Any]:
        """Return pre-filter acceptance rate, timing, and per-skill candidate counters."""
        acceptance = (
            float(self._accepted_candidates) / float(self._total_candidates)
            if self._total_candidates > 0
            else 1.0
        )
        avg_ms = (
            self._prefilter_total_ms / float(self._prefilter_calls)
            if self._prefilter_calls > 0
            else 0.0
        )
        return {
            "method": self.method,
            "total_candidates": self._total_candidates,
            "accepted_candidates": self._accepted_candidates,
            "rejected_unreachable": self._rejected_unreachable,
            "acceptance_rate": round(acceptance, 4),
            "prefilter_pass_pct": round(acceptance * 100.0, 2),
            "prefilter_calls": self._prefilter_calls,
            "avg_prefilter_ms": round(avg_ms, 3),
            "dagger_accepted": self._dagger_accepted,
            "dagger_rejected": self._dagger_rejected,
            "per_skill_accepted": dict(self._per_skill_accepted),
            "per_skill_rejected": dict(self._per_skill_rejected),
            "rejection_reasons": dict(self._rejection_reasons),
        }
