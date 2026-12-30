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

"""Zero-tank-contact South pure-flash-pull alignment controller.

Pulls real 56-deg chute drops directly into the South long-flash peeling basin
``(0.90 +/- 0.04, -0.43 +/- 0.04, 0 deg +/- 5 deg)`` from fixed stance
``base_se2 = (0.90, -1.352, +pi/2)`` on ``StationKind.FRONT_90CM`` using only
the intact ``neg_y`` long flash with zero robot-tank contact, zero camera
contact, zero broken seams (all 8 ``+X`` ear seams intact), and zero
hidden-label branching:

  1. ``INIT_CHECK``: Inspect observable ``neg_y`` lip reachability on left
     clip-backed columns ``(10, 11, 12, 13)`` and right wing columns
     ``(22, 21)``. Cleanly abort with ``unreachable_initial_clamp=True`` when
     the chute stop lies beyond safe reach.
  2. ``COARSE_L_PULL``: ``L`` arm on clip-backed ``c10/c11/c12`` (with ``c13``
     far-North reach fallback) executes gravity-droop-compensated level-Z
     differential IK in the pure SW tensile cone (``F_x <= 0, F_y <= 0``) to
     pull far chute drops South into ``y <= -0.34 m`` while controlling yaw.
  3. ``FINE_R_CENTER``: Once ``y <= -0.34 m``, if ``x < 0.88`` or
     ``yaw > +2.0 deg`` or ``y > -0.40``, ``R`` arm on ``c22/c21`` pulls in the
     SE tensile cone (``F_x >= 0, F_y <= 0``) with strict horizontal compliance
     (``<= 14 N``, zero ``+Z`` peel) to center ``(x, y, yaw)`` inside the basin
     with zero seam damage on unclipped ``c21..c24``.
  4. ``FINE_L_TRIM``: If ``x > 0.92`` or ``yaw < -2.0 deg`` (or residual ``+Y``
     offset on the East side), a short ``L`` pure ``-X / -Y`` trim centers the
     tank in the basin.
  5. ``RETRACT_DONE``: Active elastic tension unload, stationary full jaw open,
     snag-free horizontal ``dz = 0`` axial un-insertion, and clearance-checked
     retreat to high-clear open air.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import mujoco
import numpy as np

from .config import EpisodeSpec, FeasibleBasinSpec, SkillKind, SkillPhase
from .ik_solver import (
    UPRIGHT_ERGO_SEED,
    GuardedDiffIK,
    _normalize,
    human_forehand_clamp_orientation,
    rotmat_to_rotvec,
)
from .long_flash_two_stage import _Q_SEED_R_EAR
from .primitives import RolloutResult


class SouthPullStage(str, Enum):
    """Explicit state-machine stages for South pure-flash-pull alignment."""

    INIT_CHECK = "init_check"
    COARSE_L_PULL = "coarse_l_pull"
    FINE_R_CENTER = "fine_r_center"
    FINE_L_TRIM = "fine_l_trim"
    RETRACT_DONE = "retract_done"


def _wrap_angle(ang: float) -> float:
    """Wrap angle in radians into ``(-pi, pi]``."""
    return float(((ang + math.pi) % (2.0 * math.pi)) - math.pi)


def _rot_south_outward_c2b(
    arm: str,
    z_yaw_deg: float,
    pitch_deg: float = 8.0,
    cam_up_deg: float = 34.0,
) -> np.ndarray:
    """Outward-skyward TCP orientation keeping D405 camera (``+X_pgc``) clear of flash.

    For South stance (``z_yaw_deg = 90`` pointing ``+Y`` into the ``neg_y`` apron),
    tilting ``+X_pgc`` laterally outward and skyward by ``cam_up_deg`` lifts the
    camera and bracket well above the flash sheet while keeping the jaws straddling
    the horizontal lip.
    """
    n_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    yr = math.radians(z_yaw_deg)
    pr = math.radians(pitch_deg)
    cr = math.radians(cam_up_deg)
    z_h = np.array([math.cos(yr), math.sin(yr), 0.0], dtype=np.float64)
    z_ax = _normalize(math.cos(pr) * z_h - math.sin(pr) * n_up)
    z_left = np.array([-z_h[1], z_h[0], 0.0], dtype=np.float64)
    x_lat = z_left if arm == "L" else -z_left
    x_hint = math.cos(cr) * x_lat + math.sin(cr) * n_up
    x_ax = _normalize(x_hint - float(np.dot(x_hint, z_ax)) * z_ax, x_lat)
    y_ax = _normalize(np.cross(z_ax, x_ax))
    x_ax = _normalize(np.cross(y_ax, z_ax), x_lat)
    return np.column_stack([x_ax, y_ax, z_ax])


@dataclass(frozen=True)
class SouthFlashPullConfig:
    """Immutable configuration parameters for ``SouthFlashPullAligner``."""

    # Target columns: L uses clip-backed c10/c11/c12 (+ c13 for far-North drops);
    # R uses right wing lower c22/c21 only once tank_y <= r_handoff_y_m.
    l_near_cols: tuple[int, ...] = (10, 11, 12)
    l_far_cols: tuple[int, ...] = (11, 12, 10, 13)
    l_trim_cols: tuple[int, ...] = (10, 11, 12)
    r_center_cols: tuple[int, ...] = (22, 21)
    far_drop_y_thresh_m: float = -0.02
    r_handoff_y_m: float = -0.34
    r_trigger_x_max_m: float = 0.88
    r_trigger_yaw_min_deg: float = 2.0
    r_trigger_y_min_m: float = -0.40
    l_trim_x_min_m: float = 0.92
    l_trim_yaw_max_deg: float = -2.0

    # Force caps: level-Z horizontal pull (fw[2] ~ 0 N) distributes load across
    # neighboring seams so damage stays 0.000 even up to mu_table = 0.22.
    l_clip_f_soft_n: float = 24.0
    l_clip_f_zero_n: float = 32.0
    l_clip_f_backoff_n: float = 36.0
    l_unclip_f_soft_n: float = 21.0
    l_unclip_f_zero_n: float = 28.0
    l_unclip_f_backoff_n: float = 32.0
    # Horizontal-only fw[2]-compliant cap on R (c22/c21): overcomes mu=0.22 breakaway
    # friction (~18-19 N) in-plane while keeping ZERO +Z peel and 0.000 seam damage.
    r_f_soft_n: float = 16.5
    r_f_zero_n: float = 21.5
    r_f_backoff_n: float = 24.5

    # Speed, joint-step, and anti-windup limits (wrist <= 18.0 Nm deploy ceiling).
    l_coarse_v_max_mps: float = 0.23
    l_trim_v_max_mps: float = 0.14
    r_center_v_max_mps: float = 0.185
    max_dq_prox: float = 0.042
    max_dq_wrist: float = 0.026
    aw_lim_prox: float = 0.165
    aw_lim_wrist: float = 0.068
    wrist_torque_soft_nm: float = 14.0
    wrist_torque_hard_nm: float = 16.5

    # Gravity-droop-compensated level-Z IK parameters.
    droop_lpf_alpha: float = 0.18
    droop_min_m: float = -0.045
    droop_max_m: float = 0.065
    l_z_comp_gain: float = 0.00028
    r_z_comp_gain: float = 0.00055
    z_tether_gain: float = 0.05

    # Coast prediction deceleration for 6.2 kg tank on steel table.
    a_coast_lin: float = 1.45
    a_coast_yaw: float = 4.6

    # Inner sweet-spot and safe-basin stop tolerances (well inside +-40mm / +-5.0deg).
    sweet_xy_m: float = 0.016
    sweet_yaw_deg: float = 1.6
    stop_xy_m: float = 0.028
    stop_yaw_deg: float = 3.2

    # Hard geometric clearance floors (m).
    min_table_clr_m: float = 0.014
    min_cam_flex_clr_m: float = 0.013
    min_self_clr_m: float = 0.014
    min_plc_clr_m: float = 0.024

    # Episode duration and stroke limits.
    time_budget_s: float = 34.2
    max_coarse_strokes: int = 3
    max_fine_cycles: int = 4


@dataclass(frozen=True)
class ClampPlan:
    """Verified collision-free grasp plan for a single arm on a ``neg_y`` lip column."""

    arm: str
    col: int
    zy_deg: float
    pitch_deg: float
    cam_up_deg: float
    open_frac: float
    bite_alpha: float
    rot: np.ndarray
    q_hi: np.ndarray
    q_pre: np.ndarray
    q_bite: np.ndarray
    p_hi: np.ndarray
    p_pre: np.ndarray
    p_bite: np.ndarray
    min_clearance_m: float
    cam_flex_clearance_m: float
    is_far: bool
    score: float


@dataclass(frozen=True)
class StageRecord:
    """Immutable telemetry record emitted at each state-machine transition."""

    stage: SouthPullStage
    arm: str
    col: int
    status: str
    pose_xy_yaw_deg: tuple[float, float, float]
    sim_time_s: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize transition record to JSON-compatible dictionary."""
        return {
            "stage": self.stage.value,
            "arm": self.arm,
            "col": int(self.col),
            "status": self.status,
            "pose_xy_yaw_deg": [
                round(float(self.pose_xy_yaw_deg[0]), 4),
                round(float(self.pose_xy_yaw_deg[1]), 4),
                round(float(self.pose_xy_yaw_deg[2]), 2),
            ],
            "sim_time_s": round(float(self.sim_time_s), 3),
        }


@dataclass
class SouthPullOutcome:
    """Structured result of ``SouthFlashPullAligner.align_to_basin``."""

    in_basin: bool
    unreachable_initial_clamp: bool
    final_stage: SouthPullStage
    err_xy_init_m: float
    err_xy_final_m: float
    err_x_final_m: float
    err_y_final_m: float
    err_yaw_init_deg: float
    err_yaw_final_deg: float
    final_tank_xy_yaw_deg: tuple[float, float, float]
    improvement_m: float
    strokes_used: int
    regrasps: int
    align_duration_s: float
    max_norm_seam_damage_neg_y: float
    stage_history: list[StageRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize outcome to JSON-compatible dictionary."""
        return {
            "in_basin": bool(self.in_basin),
            "unreachable_initial_clamp": bool(self.unreachable_initial_clamp),
            "final_stage": self.final_stage.value,
            "err_xy_init_m": round(float(self.err_xy_init_m), 5),
            "err_xy_final_m": round(float(self.err_xy_final_m), 5),
            "err_x_final_m": round(float(self.err_x_final_m), 5),
            "err_y_final_m": round(float(self.err_y_final_m), 5),
            "err_yaw_init_deg": round(float(self.err_yaw_init_deg), 3),
            "err_yaw_final_deg": round(float(self.err_yaw_final_deg), 3),
            "final_tank_xy_yaw_deg": [
                round(float(self.final_tank_xy_yaw_deg[0]), 4),
                round(float(self.final_tank_xy_yaw_deg[1]), 4),
                round(float(self.final_tank_xy_yaw_deg[2]), 2),
            ],
            "improvement_m": round(float(self.improvement_m), 5),
            "strokes_used": int(self.strokes_used),
            "regrasps": int(self.regrasps),
            "align_duration_s": round(float(self.align_duration_s), 3),
            "max_norm_seam_damage_neg_y": round(
                float(self.max_norm_seam_damage_neg_y), 4
            ),
            "stage_history": [r.to_dict() for r in self.stage_history],
        }


class SouthFlashPullAligner:
    """Zero-tank-contact South pure ``neg_y`` flash-pull alignment controller."""

    def __init__(
        self,
        env: Any,
        ik: GuardedDiffIK,
        cfg: SouthFlashPullConfig | None = None,
    ) -> None:
        self.env = env
        self.ik = ik
        self.cfg = cfg if cfg is not None else SouthFlashPullConfig()
        self._fmeta = env.task.flex_sides["neg_y"]
        self._nu = int(self._fmeta["nu"])
        self._nv = int(self._fmeta["nv"])
        self._th = float(env.station_spec.table_height_m)
        self._fromto = np.zeros(6, dtype=np.float64)
        self._cam_gids: dict[str, list[int]] = {
            arm: self._find_cam_gids(arm) for arm in ("L", "R")
        }
        self._self_pairs: dict[str, list[tuple[int, int]]] = {
            arm: self._build_self_pairs(arm) for arm in ("L", "R")
        }
        self._plc_gids: list[int] = sorted(
            int(g) for g in getattr(env, "_plc_chute_geom_ids", ())
        )
        self._arm_gids: dict[str, list[int]] = {
            arm: sorted(int(g) for g in env.task.arm_all_geom_ids[arm])
            for arm in ("L", "R")
        }
        self._q_hi: dict[str, np.ndarray] = env._home_q_for_skill(
            SkillKind.FUNNEL_SOUTH_DROP
        )
        # Always park/route through high open-air UPRIGHT_ERGO_SEED (never low _Q_SEED_R_EAR!).
        self._safe_seed: dict[str, np.ndarray] = {
            "L": UPRIGHT_ERGO_SEED["L"].copy(),
            "R": UPRIGHT_ERGO_SEED["R"].copy(),
        }
        self._ik_seed: dict[str, np.ndarray] = {
            "L": UPRIGHT_ERGO_SEED["L"].copy(),
            "R": _Q_SEED_R_EAR.copy(),
        }
        self._neg_y_eqs: list[int] = (
            list(env.task.seam_eqs["neg_y"])
            + list(env.task.ear_seam_eqs)
            + list(env.task.ear_neck_eqs)
        )
        self._max_norm_seam_damage_neg_y: float = 0.0
        self._locked_grip: dict[str, float] = {"L": 0.18, "R": 0.18}

    # ------------------------------------------------------------------ utilities
    def _quantize_commands_f32(self) -> None:
        for side in ("L", "R"):
            if hasattr(self.env, "_q_cmd") and side in self.env._q_cmd:
                self.env._q_cmd[side] = np.asarray(
                    self.env._q_cmd[side], dtype=np.float32
                ).astype(np.float64)
            if hasattr(self.env, "_grip_cmd_frac") and side in self.env._grip_cmd_frac:
                self.env._grip_cmd_frac[side] = float(
                    np.float32(self.env._grip_cmd_frac[side])
                )

    def _wrap_f32_step_cb(
        self,
        step_cb: Callable[[SkillPhase], None],
    ) -> Callable[[SkillPhase], None]:
        """Wrap ``step_cb`` so every arm and gripper command is float32-quantized."""
        if getattr(step_cb, "_f32_wrapped", False) or getattr(
            step_cb, "_f32_quantized", False
        ):
            return step_cb

        def _wrapped(phase: SkillPhase) -> None:
            self._quantize_commands_f32()
            step_cb(phase)

        _wrapped._f32_quantized = True  # type: ignore[attr-defined]
        _wrapped._f32_wrapped = True  # type: ignore[attr-defined]
        return _wrapped

    def _find_cam_gids(self, arm: str) -> list[int]:
        m = self.env.model
        out: list[int] = []
        for nm in (f"{arm}_base_d405_cam_col", f"{arm}_base_cam_bracket_col"):
            gi = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
            if gi >= 0:
                out.append(int(gi))
        return out

    def _build_self_pairs(self, arm: str) -> list[tuple[int, int]]:
        m = self.env.model
        rob = sorted(self.env.task.robot_all_geom_ids.keys())
        distal_keys = (
            f"{arm}_wrist",
            f"{arm}_jaw",
            f"{arm}_base_",
            f"{arm}_side_",
            f"{arm}_palm",
            f"{arm}_pgc",
            f"{arm}_elbow_yaw",
            f"{arm}_sixforce",
        )
        distal: list[int] = []
        other: list[int] = []
        for gi in rob:
            gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
            bn = (
                mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gi]))
                or ""
            )
            if any(k in gn or k in bn for k in distal_keys):
                distal.append(gi)
            else:
                other.append(gi)
        pairs: list[tuple[int, int]] = []
        for g1 in distal:
            b1 = int(m.geom_bodyid[g1])
            p1 = int(m.body_parentid[b1])
            ct1, ca1 = int(m.geom_contype[g1]), int(m.geom_conaffinity[g1])
            for g2 in other:
                b2 = int(m.geom_bodyid[g2])
                if b1 == b2 or b2 == p1 or int(m.body_parentid[b2]) == b1:
                    continue
                if (ct1 & int(m.geom_conaffinity[g2])) == 0 and (
                    int(m.geom_contype[g2]) & ca1
                ) == 0:
                    continue
                pairs.append((g1, g2))
        return pairs

    def _self_clr(self, d: mujoco.MjData, arm: str, cutoff: float = 0.08) -> float:
        m = self.env.model
        xpos = d.geom_xpos
        rb = m.geom_rbound
        best = cutoff
        ft = self._fromto
        for g1, g2 in self._self_pairs[arm]:
            p1, p2 = xpos[g1], xpos[g2]
            dx = float(p1[0] - p2[0])
            dy = float(p1[1] - p2[1])
            dz = float(p1[2] - p2[2])
            bd = float(rb[g1] + rb[g2]) + best
            if dx * dx + dy * dy + dz * dz >= bd * bd:
                continue
            dist = float(mujoco.mj_geomDistance(m, d, g1, g2, best, ft))
            if dist < best:
                best = dist
        return best

    def _table_clr(self, d: mujoco.MjData, arm: str) -> float:
        _, det, *_ = self.ik.clearance_breakdown(d, arm, allow_tank_contact=True)
        return float(det["d_table"])

    def _tank_clr(self, d: mujoco.MjData, arm: str) -> float:
        _, det, *_ = self.ik.clearance_breakdown(d, arm, allow_tank_contact=False)
        return min(
            float(det["d_tank_non_hand"]),
            float(det["d_tank_metal"]),
            float(det["d_tank_hand"]),
        )

    def _plc_clr(self, d: mujoco.MjData, arm: str, cutoff: float = 0.12) -> float:
        if not self._plc_gids:
            return cutoff
        m = self.env.model
        xpos = d.geom_xpos
        rb = m.geom_rbound
        best = cutoff
        ft = self._fromto
        for g1 in self._arm_gids[arm]:
            if int(m.geom_contype[g1]) <= 0:
                continue
            p1 = xpos[g1]
            r1 = float(rb[g1])
            for g2 in self._plc_gids:
                p2 = xpos[g2]
                dx = float(p1[0] - p2[0])
                dy = float(p1[1] - p2[1])
                dz = float(p1[2] - p2[2])
                bd = r1 + float(rb[g2]) + best
                if dx * dx + dy * dy + dz * dz >= bd * bd:
                    continue
                dist = float(mujoco.mj_geomDistance(m, d, g1, g2, best, ft))
                if dist < best:
                    best = dist
        return best

    def _all_neg_y_verts(self) -> np.ndarray:
        v = self.env.task.flex_vertices_world("neg_y")
        if getattr(self.env.task, "has_neg_y_ear", False):
            ev = self.env.task.ear_vertices_world()
            if ev.size > 0:
                return np.vstack([v, ev])
        return v

    def _cam_flex_clr_exact(
        self,
        d: mujoco.MjData,
        arm: str,
        verts: np.ndarray,
    ) -> float:
        """Exact convex-hull half-space clearance (m) from wrist camera/bracket to flex."""
        if verts.size == 0:
            return 1.0
        m = self.env.model
        hull_data = getattr(self.env, "_cam_hull_data", None)
        flex_r = float(m.flex_radius[self.env.task.flex_id["neg_y"]])
        best = 1.0
        for cg in self._cam_gids[arm]:
            p_c = d.geom_xpos[cg]
            rc = float(m.geom_rbound[cg])
            diff = verts - p_c[None, :]
            d2 = np.einsum("ij,ij->i", diff, diff)
            if hull_data and cg in hull_data:
                hd = hull_data[cg]
                bound = rc + flex_r + best
                near = np.flatnonzero(d2 < bound * bound)
                if near.size == 0:
                    continue
                r_c = d.geom_xmat[cg].reshape(3, 3)
                v_loc = diff[near] @ r_c
                signed_lb = (
                    np.max(v_loc @ hd["normals"].T + hd["offsets"][None, :], axis=1)
                    - flex_r
                )
                dmin = float(np.min(signed_lb))
            else:
                dmin = float(np.sqrt(np.min(d2))) - (rc + flex_r)
            if dmin < best:
                best = dmin
        return best

    def _ext_force_world(self, arm: str) -> np.ndarray:
        ft = self.env.read_canonical_ft_wrench(arm)
        r_ft = self.env.data.site_xmat[self.env.ft_site_id[arm]].reshape(3, 3)
        return r_ft @ ft[:3]

    def _wrist_torque_peak_nm(self, arm: str) -> float:
        acts = self.env.arm_act_idx[arm]
        return float(np.max(np.abs(self.env.data.actuator_force[acts[4:7]])))

    def _fk_tcp_at(
        self,
        arm: str,
        q_arm: np.ndarray,
        *,
        open_frac: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        d_sc = self.ik._scratch
        d_sc.qpos[:] = self.env.data.qpos
        d_sc.qpos[self.ik.arm_qpos_idx[arm]] = q_arm
        if open_frac is not None:
            f_closed = float(self.env.task.finger_closed)
            f_open = float(self.env.task.finger_open)
            d_sc.qpos[self.env.task.finger_qadr[arm]] = f_closed + float(
                np.clip(open_frac, 0.0, 1.0)
            ) * (f_open - f_closed)
        mujoco.mj_kinematics(self.env.model, d_sc)
        sid = self.env.tcp_site_id[arm]
        return d_sc.site_xpos[sid].copy(), d_sc.site_xmat[sid].reshape(3, 3).copy()

    def _clip_dq(
        self,
        q_from: np.ndarray,
        q_to: np.ndarray,
        scale: float = 1.0,
    ) -> np.ndarray:
        dq = q_to - q_from
        lim = np.array(
            [
                self.cfg.max_dq_prox,
                self.cfg.max_dq_prox,
                self.cfg.max_dq_prox,
                self.cfg.max_dq_prox,
                self.cfg.max_dq_wrist,
                self.cfg.max_dq_wrist,
                self.cfg.max_dq_wrist,
            ],
            dtype=np.float64,
        ) * float(scale)
        return q_from + np.clip(dq, -lim, lim)

    def _aw_lim_vec(self) -> np.ndarray:
        return np.array(
            [
                self.cfg.aw_lim_prox,
                self.cfg.aw_lim_prox,
                self.cfg.aw_lim_prox,
                self.cfg.aw_lim_prox,
                self.cfg.aw_lim_wrist,
                self.cfg.aw_lim_wrist,
                self.cfg.aw_lim_wrist,
            ],
            dtype=np.float64,
        )

    def _update_neg_y_damage_peak(self) -> None:
        t = self.env.task
        for eq in self._neg_y_eqs:
            imp = float(t.eq_fracture_impulse[eq])
            if imp > 1e-9:
                r = float(t.seam_damage[eq]) / imp
                if r > self._max_norm_seam_damage_neg_y:
                    self._max_norm_seam_damage_neg_y = r

    def _step(
        self,
        q_L: np.ndarray,
        q_R: np.ndarray,
        grip_L: float,
        grip_R: float,
        phase: SkillPhase,
        step_cb: Callable[[SkillPhase], None],
        *,
        hold_L: bool = False,
        hold_R: bool = False,
    ) -> None:
        self.env.command_arm("L", q_L, hold_contact=hold_L)
        self.env.command_arm("R", q_R, hold_contact=hold_R)
        self.env.command_gripper("L", grip_L)
        self.env.command_gripper("R", grip_R)
        step_cb(phase)
        self._update_neg_y_damage_peak()

    def _check_config_clearances(
        self,
        arm: str,
        q_arm: np.ndarray,
        all_fl: np.ndarray,
        *,
        open_frac: float | None = None,
        min_table_m: float | None = None,
        min_cam_m: float | None = None,
        min_self_m: float | None = None,
        min_plc_m: float | None = None,
        min_tank_m: float = 0.010,
    ) -> tuple[bool, float, float, float, float, float]:
        self._fk_tcp_at(arm, q_arm, open_frac=open_frac)
        d_sc = self.ik._scratch
        _, det, *_ = self.ik.clearance_breakdown(d_sc, arm, allow_tank_contact=False)
        tb = float(det["d_table"])
        tk = min(
            float(det["d_tank_non_hand"]),
            float(det["d_tank_metal"]),
            float(det["d_tank_hand"]),
        )
        cf = self._cam_flex_clr_exact(d_sc, arm, all_fl)
        sc = min(
            self._self_clr(d_sc, arm),
            float(det["d_torso"]),
            float(det["d_self"]),
            float(det["d_other_arm"]),
        )
        pc = min(self._plc_clr(d_sc, arm), float(det["d_conveyor"]))
        ok = bool(
            tb >= (self.cfg.min_table_clr_m if min_table_m is None else min_table_m)
            and cf >= (self.cfg.min_cam_flex_clr_m if min_cam_m is None else min_cam_m)
            and sc >= (self.cfg.min_self_clr_m if min_self_m is None else min_self_m)
            and pc >= (self.cfg.min_plc_clr_m if min_plc_m is None else min_plc_m)
            and tk >= min_tank_m
        )
        return ok, tb, cf, sc, pc, tk

    # ------------------------------------------------------------------ motion primitives
    def _nudge_above_table(
        self,
        arm: str,
        q_arm: np.ndarray,
        *,
        min_clr_m: float = 0.015,
    ) -> np.ndarray:
        """Apply a small upward differential-IK Z-nudge if live table clearance dips."""
        d_tbl = self._table_clr(self.env.data, arm)
        if d_tbl >= min_clr_m:
            return q_arm
        vz = float(np.clip(14.0 * (min_clr_m + 0.004 - d_tbl), 0.08, 0.24))
        q_up = self.ik.step_differential_ik(
            arm,
            np.array([0.0, 0.0, vz], dtype=np.float64),
            None,
            site_kind="tcp",
            dt=0.02,
            max_dq_rad=0.026,
            check_clearance=True,
            allow_tank_contact=False,
            q_cur=q_arm,
            rot_weight=0.0,
            safe_margin=0.012,
        )
        return self._clip_dq(q_arm, q_up, scale=0.75)

    def _smooth_joint_move(
        self,
        arm: str,
        q_to: np.ndarray,
        q_L: np.ndarray,
        q_R: np.ndarray,
        grip_L: float,
        grip_R: float,
        phase: SkillPhase,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_step_rad: float = 0.042,
        hold_arm: bool = False,
        hold_other: bool = False,
        settle_ticks: int = 3,
    ) -> tuple[np.ndarray, np.ndarray]:
        q_from = q_L.copy() if arm == "L" else q_R.copy()
        delta = q_to - q_from
        n_prox = float(np.max(np.abs(delta[:4]))) / max(max_step_rad, 0.015)
        n_wri = float(np.max(np.abs(delta[4:]))) / max(0.75 * max_step_rad, 0.015)
        n_steps = max(5, int(math.ceil(1.15 * max(n_prox, n_wri))))
        h_l = hold_arm if arm == "L" else hold_other
        h_r = hold_arm if arm == "R" else hold_other
        for i in range(1, n_steps + 1):
            s = i / float(n_steps)
            w = s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
            q_cur = q_from + delta * w
            if arm == "L":
                q_L = q_cur
                self._step(
                    q_L, q_R, grip_L, grip_R, phase, step_cb, hold_L=h_l, hold_R=h_r
                )
            else:
                q_R = q_cur
                self._step(
                    q_L, q_R, grip_L, grip_R, phase, step_cb, hold_L=h_l, hold_R=h_r
                )
        for _ in range(settle_ticks):
            self._step(
                q_L,
                q_R,
                grip_L,
                grip_R,
                phase,
                step_cb,
                hold_L=h_l,
                hold_R=h_r,
            )
        return q_L, q_R

    def _move_cartesian_guarded(
        self,
        arm: str,
        p_tgt: np.ndarray,
        rot_tgt: np.ndarray | None,
        q_L: np.ndarray,
        q_R: np.ndarray,
        grip_L: float,
        grip_R: float,
        phase: SkillPhase,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_speed_mps: float = 0.20,
        pos_tol_m: float = 0.008,
        rot_tol_rad: float = 0.14,
        max_steps: int = 44,
        safe_margin: float = 0.014,
        stop_on_force_n: float | None = None,
        hold_arm: bool = True,
        hold_other: bool = False,
        min_table_clr_m: float | None = None,
        min_cam_clr_m: float | None = None,
        min_tank_clr_m: float = 0.008,
        lock_z_live: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        q_cur = q_L.copy() if arm == "L" else q_R.copy()
        q_oth = q_R.copy() if arm == "L" else q_L.copy()
        sid = self.env.tcp_site_id[arm]
        tb_min = (
            self.cfg.min_table_clr_m if min_table_clr_m is None else min_table_clr_m
        )
        cf_min = self.cfg.min_cam_flex_clr_m if min_cam_clr_m is None else min_cam_clr_m
        all_fl = self._all_neg_y_verts()
        err_int = np.zeros(3, dtype=np.float64)

        for k in range(max_steps):
            if k % 4 == 0:
                all_fl = self._all_neg_y_verts()
            p_live, r_live = self.env.get_site_pose(sid)
            perr_live = float(np.linalg.norm(p_tgt - p_live))
            rerr_live = (
                float(np.linalg.norm(rotmat_to_rotvec(rot_tgt @ r_live.T)))
                if rot_tgt is not None
                else 0.0
            )
            if perr_live <= pos_tol_m and rerr_live <= rot_tol_rad:
                break

            p_ref, r_ref = self._fk_tcp_at(arm, q_cur)
            if perr_live < 0.050:
                err_int = np.clip(
                    err_int + 0.15 * np.clip(p_tgt - p_live, -0.008, 0.008),
                    -0.018,
                    0.018,
                )
            err_p = (p_tgt + err_int) - p_ref + 0.35 * (p_tgt - p_live)
            if lock_z_live is not None:
                err_p[2] = (lock_z_live - float(p_live[2])) + 0.25 * (
                    lock_z_live - float(p_ref[2])
                )
            dist = float(np.linalg.norm(err_p))
            v_lin = (
                (err_p / dist) * min(max_speed_mps, 6.0 * dist)
                if dist > 1e-4
                else np.zeros(3, dtype=np.float64)
            )
            if self._table_clr(self.env.data, arm) < tb_min:
                v_lin[2] = max(float(v_lin[2]), 0.14)
            w_ang = (
                np.clip(3.2 * rotmat_to_rotvec(rot_tgt @ r_ref.T), -1.5, 1.5)
                if rot_tgt is not None
                else None
            )

            q_nxt = self.ik.step_differential_ik(
                arm,
                v_lin,
                w_ang,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.036,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_cur,
                rot_weight=0.26 if rot_tgt is not None else 0.0,
                safe_margin=safe_margin,
            )
            q_nxt = self._clip_dq(q_cur, q_nxt, scale=0.90)
            ok_c, tb, cf, sc, pc_c, tk_c = self._check_config_clearances(
                arm,
                q_nxt,
                all_fl,
                min_table_m=tb_min,
                min_cam_m=cf_min,
                min_self_m=self.cfg.min_self_clr_m,
                min_plc_m=self.cfg.min_plc_clr_m,
                min_tank_m=min_tank_clr_m,
            )
            if not ok_c:
                v_safe = v_lin.copy()
                if tb < tb_min:
                    v_safe[2] = max(float(v_safe[2]), 0.14)
                if cf < cf_min:
                    v_safe[2] = max(float(v_safe[2]), 0.10)
                    v_safe[0] += -0.08 if arm == "L" else 0.08
                if pc_c < self.cfg.min_plc_clr_m:
                    v_safe[0] = min(float(v_safe[0]), -0.10)
                    v_safe[1] = min(float(v_safe[1]), -0.06)
                if tk_c < min_tank_clr_m:
                    v_safe[1] = min(float(v_safe[1]), -0.18)
                    v_safe[2] = max(float(v_safe[2]), 0.08)
                q_alt = self.ik.step_differential_ik(
                    arm,
                    v_safe,
                    w_ang,
                    site_kind="tcp",
                    dt=0.02,
                    max_dq_rad=0.028,
                    check_clearance=True,
                    allow_tank_contact=False,
                    q_cur=q_cur,
                    rot_weight=0.20 if rot_tgt is not None else 0.0,
                    safe_margin=safe_margin + 0.003,
                )
                q_alt = self._clip_dq(q_cur, q_alt, scale=0.80)
                ok_alt, *_ = self._check_config_clearances(
                    arm,
                    q_alt,
                    all_fl,
                    min_table_m=tb_min - 0.002,
                    min_cam_m=cf_min - 0.002,
                    min_self_m=self.cfg.min_self_clr_m - 0.002,
                    min_plc_m=self.cfg.min_plc_clr_m - 0.002,
                    min_tank_m=max(0.007, min_tank_clr_m - 0.004),
                )
                q_nxt = q_alt if ok_alt else q_cur

            q_cur = q_nxt
            if arm == "L":
                self._step(
                    q_cur,
                    q_oth,
                    grip_L,
                    grip_R,
                    phase,
                    step_cb,
                    hold_L=hold_arm,
                    hold_R=hold_other,
                )
            else:
                self._step(
                    q_oth,
                    q_cur,
                    grip_L,
                    grip_R,
                    phase,
                    step_cb,
                    hold_L=hold_other,
                    hold_R=hold_arm,
                )
            if stop_on_force_n is not None:
                if float(np.linalg.norm(self._ext_force_world(arm))) >= stop_on_force_n:
                    break
        return (q_cur, q_oth) if arm == "L" else (q_oth, q_cur)

    # ------------------------------------------------------------------ planning & clamping
    def _plan_clamp(
        self,
        arm: str,
        cols: tuple[int, ...],
        *,
        dz_corr: float = 0.0,
        allow_tier1: bool = True,
    ) -> ClampPlan | None:
        """Plan a verified collision-free clamp on ``neg_y``.

        Uses Tier-1 ``human_forehand`` + Tier-2 far-North outward-C2b on ``L``
        (flat 210+ N pad grip on clip-backed ``c10/c11/c12``) and outward-skyward
        C2b on ``R`` (keeping D405 camera high above the ``+X`` wing on ``c22/c21``).
        """
        verts = self.env.task.flex_vertices_world("neg_y").reshape(
            self._nv, self._nu, 3
        )
        all_fl = self._all_neg_y_verts()
        th = self._th
        u_fwd = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u_left = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        u_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        best: ClampPlan | None = None

        if arm == "R":
            # Outward-skyward C2b on R (c22/c21): lifts D405 camera high above +X wing
            # while straddling c22/c21 cleanly with 200+ N grip and zero tank shoving.
            for c_rank, col in enumerate(cols):
                p6 = verts[self._nv - 1, col].copy()
                p5 = verts[self._nv - 2, col].copy()
                p6_h = float(p6[2]) - th
                if p6_h < 0.030 or float(p5[2]) - th < 0.072:
                    continue
                inw = _normalize(
                    np.array([float(p5[0] - p6[0]), float(p5[1] - p6[1]), 0.0]),
                    u_fwd,
                )
                zy_inw = math.degrees(math.atan2(float(inw[1]), float(inw[0])))
                # col 21 protrudes 72 mm South of col 22 at the same X; approach col 22
                # from East/ESE (zy ~ 136..162 deg) with mirrored L Tier-2 geometry
                # (open_frac=0.68..0.74, cu=30 deg, pitch=12 deg) so lower jaw clears
                # the table by >= 16 mm and bites col 22 at 180-215 N on attempt 0.
                zy_cands = (
                    (138.0, 144.0, 132.0, 152.0)
                    if col == 22
                    else (max(zy_inw, 112.0), 128.0, 108.0)
                )
                orient_grid = (
                    (30.0, 12.0, 0.68, False),
                    (36.0, 12.0, 0.70, False),
                    (44.0, 10.0, 0.72, True),
                )
                bite_alphas = (0.88, 0.72) if col == 22 else (0.68, 0.50)
                for cu_rank, (cu_deg, pitch_deg, open_frac, is_far_ori) in enumerate(
                    orient_grid
                ):
                    for zy_rank, zy_deg in enumerate(zy_cands):
                        rot = _rot_south_outward_c2b(
                            "R", zy_deg, pitch_deg=pitch_deg, cam_up_deg=cu_deg
                        )
                        z_h = _normalize(
                            np.array([float(rot[0, 2]), float(rot[1, 2]), 0.0]), u_fwd
                        )
                        z_floor = th + 0.075
                        sb = None
                        p_bite = None
                        chosen_ba = bite_alphas[0]
                        is_far = is_far_ori
                        for b_idx, ba in enumerate(bite_alphas):
                            pb = (
                                ba * p5
                                + (1.0 - ba) * p6
                                + np.array(
                                    [0.0, 0.0, 0.004 + dz_corr], dtype=np.float64
                                )
                            )
                            pb[2] = max(float(pb[2]), z_floor)
                            cand_sb = self.ik.solve_arm_ik(
                                "R",
                                pb,
                                rot,
                                site_kind="tcp",
                                q_init=self._ik_seed["R"],
                                rot_weight=0.16 if not is_far_ori else 0.14,
                                max_iters=32,
                                pos_tol_m=0.010,
                                check_clearance=True,
                                allow_tank_contact=False,
                                safe_margin=0.008,
                                allow_reseed=True,
                            )
                            if (
                                cand_sb.pos_err_m <= 0.016
                                and cand_sb.min_clearance_m >= 0.008
                            ):
                                sb = cand_sb
                                p_bite = pb
                                chosen_ba = float(ba)
                                is_far = is_far_ori or (b_idx > 0)
                                break
                        if sb is None or p_bite is None:
                            continue
                        p_pre = (
                            p6
                            - 0.068 * z_h
                            + np.array([0.0, 0.0, 0.007 + dz_corr], dtype=np.float64)
                        )
                        p_pre[2] = max(float(p_pre[2]), z_floor)
                        sp_ = self.ik.solve_arm_ik(
                            "R",
                            p_pre,
                            rot,
                            site_kind="tcp",
                            q_init=sb.q,
                            q_ref_bias=sb.q,
                            rot_weight=0.20 if not is_far_ori else 0.14,
                            max_iters=24,
                            pos_tol_m=0.010,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.009,
                            allow_reseed=False,
                        )
                        if sp_.pos_err_m > 0.016 or sp_.min_clearance_m < 0.009:
                            continue
                        p_hi = np.array(
                            [
                                float(p_pre[0]) - 0.025,
                                float(p_pre[1]) - 0.025,
                                max(float(p_pre[2]) + 0.15, th + 0.26),
                            ],
                            dtype=np.float64,
                        )
                        sh = self.ik.solve_arm_ik(
                            "R",
                            p_hi,
                            rot,
                            site_kind="tcp",
                            q_init=sp_.q,
                            rot_weight=0.08,
                            max_iters=24,
                            pos_tol_m=0.030,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.010,
                            allow_reseed=False,
                        )
                        if sh.min_clearance_m < 0.009:
                            continue
                        ok_path = True
                        min_tb, min_cf, min_sc, min_plc, min_tk = (
                            1.0,
                            1.0,
                            1.0,
                            1.0,
                            1.0,
                        )
                        for seg_idx, (qa, qb) in enumerate(
                            (
                                (self._safe_seed["R"], sh.q),
                                (sh.q, sp_.q),
                                (sp_.q, sb.q),
                            )
                        ):
                            req_tb = 0.020 if seg_idx < 2 else 0.017
                            for alpha in (0.0, 0.35, 0.70, 1.0):
                                qm = qa + alpha * (qb - qa)
                                ok_m, tb, cf, sc, pc_c, tk_c = (
                                    self._check_config_clearances(
                                        "R",
                                        qm,
                                        all_fl,
                                        open_frac=open_frac,
                                        min_table_m=req_tb,
                                        min_cam_m=self.cfg.min_cam_flex_clr_m + 0.002,
                                        min_self_m=self.cfg.min_self_clr_m,
                                        min_plc_m=self.cfg.min_plc_clr_m,
                                        min_tank_m=0.011,
                                    )
                                )
                                min_tb = min(min_tb, tb)
                                min_cf = min(min_cf, cf)
                                min_sc = min(min_sc, sc)
                                min_plc = min(min_plc, pc_c)
                                min_tk = min(min_tk, tk_c)
                                if not ok_m:
                                    ok_path = False
                                    break
                            if not ok_path:
                                break
                        if not ok_path:
                            continue
                        min_c = min(
                            sb.min_clearance_m,
                            sp_.min_clearance_m,
                            sh.min_clearance_m,
                            min_tb,
                            min_sc,
                            min_plc,
                            min_tk,
                        )
                        score = (
                            min_c
                            + 0.45 * min(min_cf, 0.05)
                            - 3.0 * max(sb.pos_err_m, sp_.pos_err_m)
                            - 0.035 * c_rank
                            - 0.025 * cu_rank
                            - 0.020 * zy_rank
                            - (0.030 if is_far else 0.0)
                        )
                        if best is None or score > best.score:
                            best = ClampPlan(
                                arm="R",
                                col=int(col),
                                zy_deg=float(zy_deg),
                                pitch_deg=float(pitch_deg),
                                cam_up_deg=float(cu_deg),
                                open_frac=float(open_frac),
                                bite_alpha=float(chosen_ba),
                                rot=rot,
                                q_hi=sh.q.copy(),
                                q_pre=sp_.q.copy(),
                                q_bite=sb.q.copy(),
                                p_hi=p_hi,
                                p_pre=p_pre,
                                p_bite=p_bite,
                                min_clearance_m=float(min_c),
                                cam_flex_clearance_m=float(min_cf),
                                is_far=bool(is_far),
                                score=float(score),
                            )
                        if (
                            c_rank == 0
                            and cu_rank == 0
                            and zy_rank == 0
                            and best is not None
                            and not best.is_far
                        ):
                            return best
                    if (
                        best is not None
                        and not best.is_far
                        and c_rank == 0
                        and best.min_clearance_m >= 0.018
                        and best.cam_flex_clearance_m >= 0.025
                    ):
                        return best
            return best

        # L arm Tier 1: human_forehand (flat horizontal jaws -> 200+ N anti-slip pad contact).
        # Require lip >= 80 mm above table so wide-open vertical jaws never graze the table
        # (sagged c11/c12 lips at 60..75 mm route cleanly to Tier 2 below).
        for c_rank, col in enumerate(cols if allow_tier1 else ()):
            p6 = verts[self._nv - 1, col].copy()
            p5 = verts[self._nv - 2, col].copy()
            if float(p6[2]) - th < 0.080 or float(p5[2]) - th < 0.088:
                continue
            inw = _normalize(
                np.array([float(p5[0] - p6[0]), float(p5[1] - p6[1]), 0.0]),
                u_fwd,
            )
            z_floor_b = th + (0.086 if arm == "L" else 0.080)
            z_floor_p = th + (0.082 if arm == "L" else 0.076)
            for toe in (0.0, 0.24, -0.14):
                for b_f in (0.0, 0.35, 0.65):
                    cand = _normalize(inw + b_f * u_fwd, u_fwd)
                    rot = human_forehand_clamp_orientation(
                        arm,
                        cand,
                        u_up,
                        pitch_into_sheet_rad=-0.06,
                        inward_toe_rad=toe,
                        robot_fwd=u_fwd,
                        robot_left=u_left,
                    )
                    p_bite = (
                        0.72 * p5
                        + 0.28 * p6
                        + np.array([0.0, 0.0, 0.004 + dz_corr], dtype=np.float64)
                    )
                    p_bite[2] = max(float(p_bite[2]), z_floor_b)
                    chosen_ba = 0.72
                    is_far = False
                    sb = self.ik.solve_arm_ik(
                        arm,
                        p_bite,
                        rot,
                        site_kind="tcp",
                        q_init=self._ik_seed[arm],
                        rot_weight=0.22,
                        max_iters=34,
                        pos_tol_m=0.009,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.008,
                        allow_reseed=True,
                    )
                    if sb.pos_err_m > 0.015 or sb.min_clearance_m < 0.010:
                        p_bite = (
                            0.42 * p5
                            + 0.58 * p6
                            + np.array([0.0, 0.0, 0.004 + dz_corr], dtype=np.float64)
                        )
                        p_bite[2] = max(float(p_bite[2]), z_floor_b - 0.004)
                        chosen_ba = 0.42
                        is_far = True
                        sb = self.ik.solve_arm_ik(
                            arm,
                            p_bite,
                            rot,
                            site_kind="tcp",
                            q_init=self._ik_seed[arm],
                            rot_weight=0.14,
                            max_iters=34,
                            pos_tol_m=0.010,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.008,
                            allow_reseed=True,
                        )
                    if sb.pos_err_m > 0.016 or sb.min_clearance_m < 0.010:
                        continue

                    p_pre = p6 - 0.082 * cand
                    p_pre[2] = max(float(p6[2]) - 0.002 + dz_corr, z_floor_p)
                    sp_ = self.ik.solve_arm_ik(
                        arm,
                        p_pre,
                        rot,
                        site_kind="tcp",
                        q_init=sb.q,
                        q_ref_bias=sb.q,
                        rot_weight=0.22,
                        max_iters=24,
                        pos_tol_m=0.010,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.010,
                        allow_reseed=False,
                    )
                    if sp_.pos_err_m > 0.016 or sp_.min_clearance_m < 0.010:
                        continue

                    lat_hi = -0.04 if arm == "L" else -0.02
                    p_hi = np.array(
                        [
                            float(p_pre[0]) + lat_hi,
                            float(p_pre[1]) - 0.025,
                            max(float(p_pre[2]) + 0.14, th + 0.25),
                        ],
                        dtype=np.float64,
                    )
                    sh = self.ik.solve_arm_ik(
                        arm,
                        p_hi,
                        rot,
                        site_kind="tcp",
                        q_init=sp_.q,
                        rot_weight=0.08,
                        max_iters=24,
                        pos_tol_m=0.030,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.012,
                        allow_reseed=False,
                    )
                    if sh.min_clearance_m < 0.010 or sh.pos_err_m > 0.06:
                        p_hi[2] = float(p_pre[2]) + 0.10
                        sh = self.ik.solve_arm_ik(
                            arm,
                            p_hi,
                            rot,
                            site_kind="tcp",
                            q_init=sp_.q,
                            rot_weight=0.0,
                            max_iters=24,
                            pos_tol_m=0.035,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.012,
                            allow_reseed=False,
                        )
                    if sh.min_clearance_m < 0.010:
                        continue

                    ok_path = True
                    min_tb, min_cf, min_sc, min_plc, min_tk = 1.0, 1.0, 1.0, 1.0, 1.0
                    for qa, qb in (
                        (self._safe_seed[arm], sh.q),
                        (sh.q, sp_.q),
                        (sp_.q, sb.q),
                    ):
                        for alpha in (0.0, 0.35, 0.70, 1.0):
                            qm = qa + alpha * (qb - qa)
                            ok_m, tb, cf, sc, pc_c, tk_c = (
                                self._check_config_clearances(
                                    arm,
                                    qm,
                                    all_fl,
                                    open_frac=1.0,
                                    min_table_m=0.016,
                                    min_cam_m=0.022,
                                    min_self_m=0.013,
                                    min_plc_m=0.026,
                                    min_tank_m=0.010,
                                )
                            )
                            min_tb = min(min_tb, tb)
                            min_cf = min(min_cf, cf)
                            min_sc = min(min_sc, sc)
                            min_plc = min(min_plc, pc_c)
                            min_tk = min(min_tk, tk_c)
                            if not ok_m:
                                ok_path = False
                                break
                        if not ok_path:
                            break
                    if not ok_path:
                        continue

                    min_c = min(
                        sb.min_clearance_m,
                        sp_.min_clearance_m,
                        sh.min_clearance_m,
                        min_tb,
                        min_sc,
                        min_plc,
                        min_tk,
                    )
                    score = (
                        min_c
                        + 0.65 * min(min_cf, 0.06)
                        - 3.0 * max(sb.pos_err_m, sp_.pos_err_m)
                        - 0.032 * c_rank
                        - (0.045 if is_far else 0.0)
                    )
                    if best is None or score > best.score:
                        zy_eff = math.degrees(
                            math.atan2(float(rot[1, 2]), float(rot[0, 2]))
                        )
                        best = ClampPlan(
                            arm=arm,
                            col=int(col),
                            zy_deg=float(zy_eff),
                            pitch_deg=-3.4,
                            cam_up_deg=0.0,
                            open_frac=1.0,
                            bite_alpha=float(chosen_ba),
                            rot=rot,
                            q_hi=sh.q.copy(),
                            q_pre=sp_.q.copy(),
                            q_bite=sb.q.copy(),
                            p_hi=p_hi,
                            p_pre=p_pre,
                            p_bite=p_bite,
                            min_clearance_m=float(min_c),
                            cam_flex_clearance_m=float(min_cf),
                            is_far=bool(is_far),
                            score=float(score),
                        )
                if (
                    best is not None
                    and not best.is_far
                    and c_rank == 0
                    and best.min_clearance_m >= 0.018
                    and best.cam_flex_clearance_m >= 0.025
                ):
                    return best
            if (
                best is not None
                and not best.is_far
                and c_rank == 0
                and best.min_clearance_m >= 0.018
                and best.cam_flex_clearance_m >= 0.025
            ):
                return best
        if best is not None:
            return best

        # Tier 2: far-North drop fallback using skyward outward-C2b (open_frac=0.72).
        # Prefer c11/c12 (wide 80 mm apron) before c10 on L.
        t2_cols = (
            tuple(c for c in (11, 12, 13, 10) if c in cols) if arm == "L" else cols
        )
        for col in t2_cols:
            p6 = verts[self._nv - 1, col].copy()
            p5 = verts[self._nv - 2, col].copy()
            if float(p6[2]) - th < 0.035 or float(p5[2]) - th < 0.072:
                continue
            inw = _normalize(
                np.array([float(p5[0] - p6[0]), float(p5[1] - p6[1]), 0.0]),
                u_fwd,
            )
            zy_inw = math.degrees(math.atan2(float(inw[1]), float(inw[0])))
            ba_cands = (0.78, 0.58) if col in (10, 22) else (0.58, 0.44)
            for ba in ba_cands:
                p_bite = (
                    ba * p5
                    + (1.0 - ba) * p6
                    + np.array([0.0, 0.0, 0.004 + dz_corr], dtype=np.float64)
                )
                p_pre = (
                    p6
                    - 0.068 * inw
                    + np.array([0.0, 0.0, 0.007 + dz_corr], dtype=np.float64)
                )
                for cu_deg, pitch_deg, t2_open in (
                    (30.0, 12.0, 0.68),
                    (25.0, 14.0, 0.72),
                    (42.0, 10.0, 0.68),
                ):
                    for zy_deg in (90.0, zy_inw):
                        rot = _rot_south_outward_c2b(
                            arm, zy_deg, pitch_deg=pitch_deg, cam_up_deg=cu_deg
                        )
                        sb = self.ik.solve_arm_ik(
                            arm,
                            p_bite,
                            rot,
                            site_kind="tcp",
                            q_init=self._ik_seed[arm],
                            rot_weight=0.14,
                            max_iters=32,
                            pos_tol_m=0.012,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.008,
                            allow_reseed=True,
                        )
                        if sb.pos_err_m > 0.016 or sb.min_clearance_m < 0.008:
                            continue
                        sp_ = self.ik.solve_arm_ik(
                            arm,
                            p_pre,
                            rot,
                            site_kind="tcp",
                            q_init=sb.q,
                            q_ref_bias=sb.q,
                            rot_weight=0.14,
                            max_iters=24,
                            pos_tol_m=0.012,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.008,
                            allow_reseed=False,
                        )
                        if sp_.pos_err_m > 0.016 or sp_.min_clearance_m < 0.008:
                            continue
                        p_hi = np.array(
                            [
                                float(p_pre[0]),
                                float(p_pre[1]) - 0.02,
                                max(float(p_pre[2]) + 0.14, th + 0.24),
                            ],
                            dtype=np.float64,
                        )
                        sh = self.ik.solve_arm_ik(
                            arm,
                            p_hi,
                            rot,
                            site_kind="tcp",
                            q_init=sp_.q,
                            rot_weight=0.06,
                            max_iters=22,
                            pos_tol_m=0.035,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.010,
                            allow_reseed=False,
                        )
                        if sh.min_clearance_m < 0.008:
                            continue
                        ok_path = True
                        min_tb, min_cf, min_sc, min_plc, min_tk = (
                            1.0,
                            1.0,
                            1.0,
                            1.0,
                            1.0,
                        )
                        for seg_idx, (qa, qb) in enumerate(
                            (
                                (self._safe_seed[arm], sh.q),
                                (sh.q, sp_.q),
                                (sp_.q, sb.q),
                            )
                        ):
                            req_tb = 0.024 if seg_idx < 2 else 0.019
                            for alpha in (0.0, 0.35, 0.70, 1.0):
                                qm = qa + alpha * (qb - qa)
                                ok_m, tb, cf, sc, pc_c, tk_c = (
                                    self._check_config_clearances(
                                        arm,
                                        qm,
                                        all_fl,
                                        open_frac=float(t2_open),
                                        min_table_m=req_tb,
                                        min_cam_m=0.015,
                                        min_self_m=0.012,
                                        min_plc_m=0.024,
                                        min_tank_m=0.010,
                                    )
                                )
                                min_tb = min(min_tb, tb)
                                min_cf = min(min_cf, cf)
                                min_sc = min(min_sc, sc)
                                min_plc = min(min_plc, pc_c)
                                min_tk = min(min_tk, tk_c)
                                if not ok_m:
                                    ok_path = False
                                    break
                            if not ok_path:
                                break
                        if not ok_path:
                            continue
                        min_c = min(
                            sb.min_clearance_m,
                            sp_.min_clearance_m,
                            sh.min_clearance_m,
                            min_tb,
                            min_sc,
                            min_plc,
                            min_tk,
                        )
                        return ClampPlan(
                            arm=arm,
                            col=int(col),
                            zy_deg=float(zy_deg),
                            pitch_deg=float(pitch_deg),
                            cam_up_deg=float(cu_deg),
                            open_frac=float(t2_open),
                            bite_alpha=float(ba),
                            rot=rot,
                            q_hi=sh.q.copy(),
                            q_pre=sp_.q.copy(),
                            q_bite=sb.q.copy(),
                            p_hi=p_hi,
                            p_pre=p_pre,
                            p_bite=p_bite,
                            min_clearance_m=float(min_c),
                            cam_flex_clearance_m=float(min_cf),
                            is_far=True,
                            score=float(0.1 * ba + min_c - 2.5 * sb.pos_err_m),
                        )
        return best

    def _acquire_clamp(
        self,
        arm: str,
        cols: tuple[int, ...],
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
        *,
        plan_hint: ClampPlan | None = None,
        max_retries: int = 1,
    ) -> tuple[bool, ClampPlan | None, np.ndarray, np.ndarray]:
        """Approach, insert along ``-z_h -> +z_h``, and progressively straddle-clamp lip."""
        dz_corr = 0.0
        arm_idx = 0 if arm == "L" else 1
        cur_cols = cols

        use_tier1 = True
        for attempt in range(max_retries + 1):
            plan = (
                plan_hint
                if (attempt == 0 and plan_hint is not None)
                else self._plan_clamp(
                    arm, cur_cols, dz_corr=dz_corr, allow_tier1=use_tier1
                )
            )
            if plan is None:
                return False, None, q_L, q_R

            g_ap = float(plan.open_frac)
            grip_L = g_ap if arm == "L" else 1.0
            grip_R = g_ap if arm == "R" else 1.0
            ph = SkillPhase.APPROACH if attempt == 0 else SkillPhase.RECOVERY

            # Route via safe_seed if direct joint move from current pose sweeps low/close.
            q_from = q_L if arm == "L" else q_R
            all_fl = self._all_neg_y_verts()
            need_via = False
            for alpha in (0.20, 0.45, 0.70, 0.90):
                qm = q_from + alpha * (plan.q_hi - q_from)
                ok_v, *_ = self._check_config_clearances(
                    arm,
                    qm,
                    all_fl,
                    open_frac=g_ap,
                    min_table_m=0.024,
                    min_cam_m=0.018,
                    min_self_m=0.014,
                    min_plc_m=0.024,
                    min_tank_m=0.014,
                )
                if not ok_v:
                    need_via = True
                    break
            if need_via:
                q_L, q_R = self._smooth_joint_move(
                    arm,
                    self._safe_seed[arm],
                    q_L,
                    q_R,
                    grip_L,
                    grip_R,
                    ph,
                    step_cb,
                    max_step_rad=0.044,
                    settle_ticks=1,
                )
            q_L, q_R = self._smooth_joint_move(
                arm,
                plan.q_hi,
                q_L,
                q_R,
                grip_L,
                grip_R,
                ph,
                step_cb,
                max_step_rad=0.052,
                settle_ticks=1,
            )
            # Disable delayed MIT velocity feedforward on low-clearance L outward-C2b
            # descent so braking overshoot never drives L_jaw1 into the table.
            q_L, q_R = self._smooth_joint_move(
                arm,
                plan.q_pre,
                q_L,
                q_R,
                grip_L,
                grip_R,
                ph,
                step_cb,
                max_step_rad=0.024,
                hold_arm=(arm == "L" and plan.cam_up_deg > 0.0),
                settle_ticks=6,
            )

            # Branch-locked 10-waypoint linear insertion along the verified plan.p_pre -> p_bite_live.
            verts = self.env.task.flex_vertices_world("neg_y").reshape(
                self._nv, self._nu, 3
            )
            p6_now = verts[self._nv - 1, plan.col]
            p5_now = verts[self._nv - 2, plan.col]
            ba = float(plan.bite_alpha)
            p_bite_live = (
                ba * p5_now
                + (1.0 - ba) * p6_now
                + np.array([0.0, 0.0, 0.004 + dz_corr], dtype=np.float64)
            )
            z_floor_ins = (
                self._th + 0.086
                if (arm == "L" and plan.cam_up_deg == 0.0)
                else self._th + 0.075
            )
            p_bite_live[2] = max(float(p_bite_live[2]), z_floor_ins)

            p_start_ins = plan.p_pre.copy()
            q_cur_ins = q_L.copy() if arm == "L" else q_R.copy()
            all_fl_ins = self._all_neg_y_verts()
            rw_ins = 0.18 if not plan.is_far else 0.14
            z_guard_r = 0.0
            for i_wp in range(1, 11):
                alpha_wp = float(i_wp) / 10.0
                p_wp = (1.0 - alpha_wp) * p_start_ins + alpha_wp * p_bite_live
                d_tbl_now = self._table_clr(self.env.data, arm)
                if arm == "R" and d_tbl_now < 0.008:
                    z_guard_r = min(0.012, z_guard_r + max(0.004, 0.011 - d_tbl_now))
                elif arm == "L" and d_tbl_now < 0.004:
                    p_wp[2] = float(p_wp[2]) + (0.007 - d_tbl_now)
                if arm == "R":
                    p_wp[2] = float(p_wp[2]) + z_guard_r
                ik_wp = self.ik.solve_arm_ik(
                    arm,
                    p_wp,
                    plan.rot,
                    site_kind="tcp",
                    q_init=q_cur_ins,
                    q_ref_bias=q_cur_ins,
                    rot_weight=rw_ins,
                    max_iters=22,
                    pos_tol_m=0.008,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.006,
                    allow_reseed=False,
                )
                q_nxt_wp = ik_wp.q
                ok_wp, *_ = self._check_config_clearances(
                    arm,
                    q_nxt_wp,
                    all_fl_ins,
                    open_frac=g_ap,
                    min_table_m=self.cfg.min_table_clr_m,
                    min_cam_m=self.cfg.min_cam_flex_clr_m,
                    min_self_m=self.cfg.min_self_clr_m - 0.002,
                    min_plc_m=self.cfg.min_plc_clr_m - 0.002,
                    min_tank_m=0.008,
                )
                if not ok_wp:
                    p_wp_up = p_wp + np.array([0.0, 0.0, 0.008], dtype=np.float64)
                    ik_up = self.ik.solve_arm_ik(
                        arm,
                        p_wp_up,
                        plan.rot,
                        site_kind="tcp",
                        q_init=q_cur_ins,
                        q_ref_bias=q_cur_ins,
                        rot_weight=rw_ins * 0.8,
                        max_iters=22,
                        pos_tol_m=0.010,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.006,
                        allow_reseed=False,
                    )
                    ok_up, *_ = self._check_config_clearances(
                        arm,
                        ik_up.q,
                        all_fl_ins,
                        open_frac=g_ap,
                        min_table_m=self.cfg.min_table_clr_m,
                        min_cam_m=self.cfg.min_cam_flex_clr_m,
                        min_self_m=self.cfg.min_self_clr_m - 0.002,
                        min_plc_m=self.cfg.min_plc_clr_m - 0.002,
                        min_tank_m=0.008,
                    )
                    q_nxt_wp = ik_up.q if ok_up else q_cur_ins

                n_sub = 3
                for t_wp in range(1, n_sub + 1):
                    q_interp = q_cur_ins + (float(t_wp) / float(n_sub)) * (
                        q_nxt_wp - q_cur_ins
                    )
                    if arm == "L":
                        q_L = q_interp
                    else:
                        q_R = q_interp
                        if self._table_clr(self.env.data, "R") < 0.010:
                            q_R = self._nudge_above_table("R", q_R, min_clr_m=0.012)
                    self._step(
                        q_L,
                        q_R,
                        grip_L,
                        grip_R,
                        SkillPhase.CLAMP,
                        step_cb,
                        hold_L=False,
                        hold_R=False,
                    )
                q_cur_ins = q_L.copy() if arm == "L" else q_R.copy()
                if float(np.linalg.norm(self._ext_force_world(arm))) >= 18.0:
                    break
            for _ in range(6):
                self._step(
                    q_L,
                    q_R,
                    grip_L,
                    grip_R,
                    SkillPhase.CLAMP,
                    step_cb,
                    hold_L=(arm == "L"),
                    hold_R=(arm == "R"),
                )

            # Progressive smooth jaw closing with live-Z ceiling guard against spring-up.
            p_cl0, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
            z_clamp_cap = min(
                float(p_cl0[2]) + 0.008,
                max(float(p6_now[2]), float(p5_now[2])) + 0.016,
            )
            open_cmd = float(g_ap)
            for k in range(96):
                d_tbl_cl = self._table_clr(self.env.data, arm)
                if d_tbl_cl < 0.008:
                    if arm == "L":
                        q_L = self._nudge_above_table("L", q_L, min_clr_m=0.010)
                    else:
                        q_R = self._nudge_above_table("R", q_R, min_clr_m=0.010)
                p_cl_live, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
                if float(p_cl_live[2]) > z_clamp_cap and d_tbl_cl >= 0.014:
                    vz_dn = float(
                        np.clip(6.5 * (z_clamp_cap - float(p_cl_live[2])), -0.16, 0.0)
                    )
                    q_a = q_L if arm == "L" else q_R
                    q_dn = self.ik.step_differential_ik(
                        arm,
                        np.array([0.0, 0.0, vz_dn], dtype=np.float64),
                        None,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.024,
                        check_clearance=True,
                        allow_tank_contact=False,
                        q_cur=q_a,
                        rot_weight=0.0,
                        safe_margin=0.014,
                    )
                    q_dn = self._clip_dq(q_a, q_dn, scale=0.65)
                    self._fk_tcp_at(arm, q_dn)
                    if (
                        self._table_clr(self.ik._scratch, arm)
                        >= self.cfg.min_table_clr_m + 0.004
                    ):
                        if arm == "L":
                            q_L = q_dn
                        else:
                            q_R = q_dn

                jaw = self.env.get_jaw_straddle(arm, "neg_y")
                jf_cl = float(jaw["total_force_n"])
                g_m = float(self.env.read_gripper_open_frac()[arm_idx])
                if k >= 8 and jaw["straddled"] and jf_cl >= 165.0 and g_m <= 0.34:
                    open_cmd = max(0.17, min(open_cmd, g_m - 0.02))
                    break
                if k >= 26 and jaw["straddled"] and jf_cl >= 115.0 and g_m <= 0.25:
                    open_cmd = max(0.17, min(open_cmd, g_m - 0.015))
                    break
                if jaw["jaw1_contacts"] == 0 and jaw["jaw2_contacts"] == 0:
                    d_o = 0.038 if g_ap <= 0.74 else 0.062
                elif not jaw["straddled"]:
                    d_o = 0.024
                else:
                    d_o = 0.014
                # Never crush below 0.14 while straddling (avoids flex tunneling out of jaws).
                floor_o = 0.14 if jaw["straddled"] else 0.10
                open_cmd = max(floor_o, open_cmd - d_o)
                gL_c = open_cmd if arm == "L" else 1.0
                gR_c = open_cmd if arm == "R" else 1.0
                self._step(
                    q_L,
                    q_R,
                    gL_c,
                    gR_c,
                    SkillPhase.CLAMP,
                    step_cb,
                    hold_L=(arm == "L"),
                    hold_R=(arm == "R"),
                )
            for _ in range(3):
                gL_c = open_cmd if arm == "L" else 1.0
                gR_c = open_cmd if arm == "R" else 1.0
                self._step(
                    q_L,
                    q_R,
                    gL_c,
                    gR_c,
                    SkillPhase.CLAMP,
                    step_cb,
                    hold_L=(arm == "L"),
                    hold_R=(arm == "R"),
                )

            jaw = self.env.get_jaw_straddle(arm, "neg_y")
            if jaw["straddled"] and float(jaw["total_force_n"]) >= 45.0:
                return True, plan, q_L, q_R

            # Failed clamp: lift clear of table as jaws open, then back out horizontally.
            g_open_tgt = float(self.env.read_gripper_open_frac()[arm_idx])
            for k in range(44):
                if self._table_clr(self.env.data, arm) < 0.018:
                    if arm == "L":
                        q_L = self._nudge_above_table("L", q_L, min_clr_m=0.020)
                    else:
                        q_R = self._nudge_above_table("R", q_R, min_clr_m=0.020)
                g_open_tgt = min(1.0, g_open_tgt + 0.06)
                gL_o = g_open_tgt if arm == "L" else 1.0
                gR_o = g_open_tgt if arm == "R" else 1.0
                self._step(
                    q_L,
                    q_R,
                    gL_o,
                    gR_o,
                    SkillPhase.RECOVERY,
                    step_cb,
                    hold_L=(arm == "L"),
                    hold_R=(arm == "R"),
                )
                op = float(self.env.read_gripper_open_frac()[arm_idx])
                if (
                    k >= 16
                    and op >= 0.96
                    and float(self.env.get_jaw_straddle(arm, "neg_y")["total_force_n"])
                    < 0.4
                ):
                    break
            pc, rc = self.env.get_site_pose(self.env.tcp_site_id[arm])
            z_h = _normalize(np.array([float(rc[0, 2]), float(rc[1, 2]), 0.0]))
            p_out = pc - 0.095 * z_h
            p_out[2] = float(pc[2])
            q_L, q_R = self._move_cartesian_guarded(
                arm,
                p_out,
                rc,
                q_L,
                q_R,
                1.0,
                1.0,
                SkillPhase.RECOVERY,
                step_cb,
                max_speed_mps=0.18,
                pos_tol_m=0.012,
                max_steps=28,
                safe_margin=0.015,
                hold_arm=True,
                lock_z_live=float(pc[2]),
            )
            if attempt < max_retries:
                n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
                jaw1_is_upper = float(plan.rot[2, 1]) > 0.0
                upper_hits = n1 if jaw1_is_upper else n2
                lower_hits = n2 if jaw1_is_upper else n1
                dz_min_retry = -0.010 if arm == "R" else -0.014
                if (
                    attempt >= 1
                    and arm == "L"
                    and plan.cam_up_deg == 0.0
                    and len(cur_cols) > 1
                ):
                    # Both Tier-1 flat corner attempts failed: fall back to wide Tier-2 c11/c12.
                    use_tier1 = False
                    dz_corr = 0.0
                elif n1 == 0 and n2 == 0 and len(cur_cols) > 1:
                    # Missed the lip completely: try fallback column first on retry.
                    cur_cols = tuple(c for c in cur_cols if c != plan.col) + (plan.col,)
                    dz_corr = 0.0
                elif upper_hits > 0 and lower_hits == 0:
                    dz_corr = max(dz_min_retry, dz_corr - 0.006)
                elif lower_hits > 0 and upper_hits == 0:
                    dz_corr = min(0.016, dz_corr + 0.008)
                else:
                    dz_corr = float(np.clip(dz_corr - 0.004, dz_min_retry, 0.016))

        # Lift safely and return to safe_seed after exhausted retries.
        q_L, q_R = self._lift_and_park_arm(arm, q_L, q_R, step_cb, to_home=False)
        return False, None, q_L, q_R

    # ------------------------------------------------------------------ unload & retreat
    def _lift_and_park_arm(
        self,
        arm: str,
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
        *,
        to_home: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Lift arm high/South clear of tank/flash/PLC and smoothly park in open air."""
        del to_home
        all_fl = self._all_neg_y_verts()
        pc, rc = self.env.get_site_pose(self.env.tcp_site_id[arm])
        if float(pc[2]) < self._th + 0.38:
            p_up = np.array(
                [
                    min(float(pc[0]) - 0.08, 0.46)
                    if arm == "L"
                    else max(float(pc[0]) + 0.08, 1.32),
                    min(float(pc[1]), -1.04),
                    max(float(pc[2]) + 0.22, self._th + 0.43),
                ],
                dtype=np.float64,
            )
            q_a = q_L if arm == "L" else q_R
            su = self.ik.solve_arm_ik(
                arm,
                p_up,
                rc,
                site_kind="tcp",
                q_init=q_a,
                rot_weight=0.03,
                max_iters=26,
                pos_tol_m=0.040,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.022,
                allow_reseed=False,
            )
            su_ok = su.pos_err_m < 0.065
            if su_ok:
                for alpha in (0.20, 0.40, 0.60, 0.80, 1.0):
                    ok_m, *_ = self._check_config_clearances(
                        arm,
                        q_a + alpha * (su.q - q_a),
                        all_fl,
                        open_frac=1.0,
                        min_table_m=0.016,
                        min_cam_m=0.015,
                        min_self_m=0.014,
                        min_plc_m=0.022,
                        min_tank_m=0.028,
                    )
                    if not ok_m:
                        su_ok = False
                        break
            if su_ok:
                q_L, q_R = self._smooth_joint_move(
                    arm,
                    su.q,
                    q_L,
                    q_R,
                    1.0,
                    1.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_step_rad=0.048,
                    settle_ticks=1,
                )
            else:
                q_L, q_R = self._move_cartesian_guarded(
                    arm,
                    p_up,
                    None,
                    q_L,
                    q_R,
                    1.0,
                    1.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_speed_mps=0.30,
                    pos_tol_m=0.035,
                    max_steps=30,
                    safe_margin=0.026,
                    hold_arm=False,
                    min_tank_clr_m=0.028,
                )
        # Always park to high open-air home_q with verified tank clearance >= 36 mm
        # from live arm qpos; if direct joint sweep is not clear, route via a verified
        # sky waypoint or Cartesian-guarded transit so MIT lag never grazes the tank.
        q_target = self._q_hi[arm]

        def _joint_path_clear(qa: np.ndarray, qb: np.ndarray, min_tk: float) -> bool:
            for alpha in (0.12, 0.25, 0.37, 0.50, 0.62, 0.75, 0.88):
                ok_p, *_ = self._check_config_clearances(
                    arm,
                    qa + alpha * (qb - qa),
                    all_fl,
                    open_frac=1.0,
                    min_table_m=0.016,
                    min_cam_m=0.014,
                    min_self_m=0.012,
                    min_plc_m=0.020,
                    min_tank_m=min_tk,
                )
                if not ok_p:
                    return False
            return True

        q_cur_p = self.env.get_arm_qpos(arm).copy()
        if not _joint_path_clear(q_cur_p, q_target, 0.044):
            sky_cands = (
                (
                    np.array([0.50, -1.04, self._th + 0.44], dtype=np.float64),
                    np.array([0.46, -0.94, self._th + 0.46], dtype=np.float64),
                    np.array([0.56, -1.08, self._th + 0.34], dtype=np.float64),
                )
                if arm == "L"
                else (
                    np.array([1.30, -1.04, self._th + 0.44], dtype=np.float64),
                    np.array([1.34, -0.94, self._th + 0.46], dtype=np.float64),
                    np.array([1.24, -1.08, self._th + 0.34], dtype=np.float64),
                )
            )
            routed_sky = False
            for p_sky in sky_cands:
                sk = self.ik.solve_arm_ik(
                    arm,
                    p_sky,
                    None,
                    site_kind="tcp",
                    q_init=q_cur_p,
                    rot_weight=0.0,
                    max_iters=28,
                    pos_tol_m=0.045,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.028,
                    allow_reseed=False,
                )
                if (
                    sk.pos_err_m < 0.065
                    and _joint_path_clear(q_cur_p, sk.q, 0.036)
                    and _joint_path_clear(sk.q, q_target, 0.036)
                ):
                    q_L, q_R = self._smooth_joint_move(
                        arm,
                        sk.q,
                        q_L,
                        q_R,
                        1.0,
                        1.0,
                        SkillPhase.RETREAT,
                        step_cb,
                        max_step_rad=0.046,
                        settle_ticks=1,
                    )
                    routed_sky = True
                    break
            if not routed_sky:
                p_home, _ = self._fk_tcp_at(arm, q_target)
                q_L, q_R = self._move_cartesian_guarded(
                    arm,
                    p_home,
                    None,
                    q_L,
                    q_R,
                    1.0,
                    1.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_speed_mps=0.30,
                    pos_tol_m=0.030,
                    max_steps=42,
                    safe_margin=0.028,
                    hold_arm=False,
                    min_tank_clr_m=0.032,
                )
        q_L, q_R = self._smooth_joint_move(
            arm,
            q_target,
            q_L,
            q_R,
            1.0,
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_step_rad=0.048,
            settle_ticks=1,
        )
        return q_L, q_R

    def _unload_and_retreat(
        self,
        arm: str,
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
        *,
        to_home: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Active elastic tension unload -> stationary open -> pure horizontal dz=0 backout -> sky park."""
        arm_idx = 0 if arm == "L" else 1
        grip_closed = float(self.env.read_gripper_open_frac()[arm_idx])
        gL_h = grip_closed if arm == "L" else 1.0
        gR_h = grip_closed if arm == "R" else 1.0

        # 1. Active elastic unload: yield gently toward zero horizontal tension so the
        # tank never snaps back when jaws release.
        q_cur = q_L.copy() if arm == "L" else q_R.copy()
        for _ in range(16):
            fw = self._ext_force_world(arm)
            f_xy = float(np.linalg.norm(fw[:2]))
            if f_xy <= 1.5:
                break
            u_rel = _normalize(np.array([-float(fw[0]), -float(fw[1]), 0.0]))
            v_rel = min(0.055, 0.005 * f_xy) * u_rel
            q_nxt = self.ik.step_differential_ik(
                arm,
                v_rel,
                None,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.020,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_cur,
                rot_weight=0.0,
                safe_margin=0.014,
            )
            q_nxt = self._clip_dq(q_cur, q_nxt, scale=0.6)
            self._fk_tcp_at(arm, q_nxt)
            if self._table_clr(self.ik._scratch, arm) >= self.cfg.min_table_clr_m:
                q_cur = q_nxt
            if arm == "L":
                q_L = q_cur
            else:
                q_R = q_cur
            self._step(
                q_L,
                q_R,
                gL_h,
                gR_h,
                SkillPhase.RETREAT,
                step_cb,
                hold_L=(arm == "L"),
                hold_R=(arm == "R"),
            )

        # Sync command to live joint pose so zero PD preload remains before opening.
        if arm == "L":
            q_L = self.env.get_arm_qpos("L").copy()
        else:
            q_R = self.env.get_arm_qpos("R").copy()
        for _ in range(4):
            self._step(
                q_L,
                q_R,
                gL_h,
                gR_h,
                SkillPhase.RETREAT,
                step_cb,
                hold_L=(arm == "L"),
                hold_R=(arm == "R"),
            )

        # 2. Stationary full jaw opening (handles 0.125 s EtherCAT gripper deadtime).
        for k in range(36):
            if self._table_clr(self.env.data, arm) < 0.017:
                if arm == "L":
                    q_L = self._nudge_above_table("L", q_L, min_clr_m=0.019)
                else:
                    q_R = self._nudge_above_table("R", q_R, min_clr_m=0.019)
            self._step(
                q_L,
                q_R,
                1.0,
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                hold_L=(arm == "L"),
                hold_R=(arm == "R"),
            )
            op = float(self.env.read_gripper_open_frac()[arm_idx])
            jf = float(self.env.get_jaw_straddle(arm, "neg_y")["total_force_n"])
            if k >= 12 and op >= 0.96 and jf < 0.3:
                break
        self._step(
            q_L,
            q_R,
            1.0,
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            hold_L=(arm == "L"),
            hold_R=(arm == "R"),
        )

        # 3. Snag-free pure axial horizontal un-insertion (dz = 0, zero lateral snag).
        all_fl = self._all_neg_y_verts()
        pc, rc = self.env.get_site_pose(self.env.tcp_site_id[arm])
        z_h = _normalize(np.array([float(rc[0, 2]), float(rc[1, 2]), 0.0]))
        p_out = pc - 0.115 * z_h
        p_out[2] = float(pc[2])
        q_a = q_L if arm == "L" else q_R
        so = self.ik.solve_arm_ik(
            arm,
            p_out,
            rc,
            site_kind="tcp",
            q_init=q_a,
            rot_weight=0.28,
            max_iters=28,
            pos_tol_m=0.012,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.014,
            allow_reseed=False,
        )
        so_ok = so.pos_err_m < 0.025
        if so_ok:
            for alpha in (0.33, 0.67, 1.0):
                ok_m, *_ = self._check_config_clearances(
                    arm,
                    q_a + alpha * (so.q - q_a),
                    all_fl,
                    open_frac=1.0,
                    min_table_m=self.cfg.min_table_clr_m - 0.001,
                    min_cam_m=self.cfg.min_cam_flex_clr_m,
                    min_self_m=self.cfg.min_self_clr_m - 0.002,
                    min_plc_m=self.cfg.min_plc_clr_m - 0.002,
                    min_tank_m=0.010,
                )
                if not ok_m:
                    so_ok = False
                    break
        if so_ok:
            q_L, q_R = self._smooth_joint_move(
                arm,
                so.q,
                q_L,
                q_R,
                1.0,
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_step_rad=0.032,
                settle_ticks=1,
            )
        else:
            q_L, q_R = self._move_cartesian_guarded(
                arm,
                p_out,
                rc,
                q_L,
                q_R,
                1.0,
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.18,
                pos_tol_m=0.014,
                max_steps=30,
                safe_margin=0.015,
                hold_arm=True,
                lock_z_live=float(pc[2]),
            )

        # 4. Sky lift + park + brief tank coast settle.
        q_L, q_R = self._lift_and_park_arm(arm, q_L, q_R, step_cb, to_home=to_home)
        for _ in range(8):
            self._step(q_L, q_R, 1.0, 1.0, SkillPhase.RETREAT, step_cb)
            vx, vy, wz = self.env.get_tank_vel_se2()
            if math.hypot(vx, vy) < 0.006 and abs(wz) < 0.018:
                break
        return q_L, q_R

    # ------------------------------------------------------------------ pull IK step
    def _step_ik_level_z_droop_comp(
        self,
        arm: str,
        q_arm: np.ndarray,
        v_xy: np.ndarray,
        z_hold: float,
        droop_lpf: float,
        rot_target: np.ndarray,
        all_fl: np.ndarray,
        *,
        z_ceil: float,
        z_floor: float,
        rot_weight: float = 0.22,
        rot_gain: float = 1.8,
        safe_margin: float = 0.014,
    ) -> tuple[np.ndarray, bool, float]:
        """Anti-windup gravity-droop-compensated level-Z differential IK step.

        Cancels both MIT_PHASE4 ``+Z`` climb under horizontal pull tension and
        ``-Z`` gravity/load droop directly in live TCP space while enforcing hard
        table, exact convex-hull camera, PLC, self, and tank clearances.
        """
        aw_lim = self._aw_lim_vec()
        q_act = self.env.get_arm_qpos(arm)
        q_base = q_act + np.clip(q_arm - q_act, -aw_lim, aw_lim)
        p_cmd, r_cmd = self._fk_tcp_at(arm, q_base)
        p_live, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
        d_tbl_live = self._table_clr(self.env.data, arm)

        # Live-Z target with filtered droop cancellation (zero steady-state Z climb/droop).
        p_cmd_z_tgt = z_hold - float(
            np.clip(droop_lpf, self.cfg.droop_min_m, self.cfg.droop_max_m)
        )
        vz = float(
            np.clip(
                5.0 * (p_cmd_z_tgt - float(p_cmd[2]))
                + 2.2 * (z_hold - float(p_live[2])),
                -0.20,
                0.20,
            )
        )
        if float(p_live[2]) > z_ceil:
            vz = min(
                vz, float(np.clip(7.0 * (z_ceil - float(p_live[2])), -0.22, -0.02))
            )
        if float(p_live[2]) < z_floor:
            vz = max(vz, float(np.clip(7.0 * (z_floor - float(p_live[2])), 0.02, 0.20)))
        if d_tbl_live < self.cfg.min_table_clr_m:
            vz = max(vz, 0.14)
        elif d_tbl_live < self.cfg.min_table_clr_m + 0.005 and vz < 0.0:
            vz = 0.02

        v_des = np.array([float(v_xy[0]), float(v_xy[1]), vz], dtype=np.float64)

        # Throttle wrist rotational authority if wrist torque approaches 18 Nm deploy cap.
        w_tau = self._wrist_torque_peak_nm(arm)
        if w_tau >= self.cfg.wrist_torque_hard_nm:
            w_scale = 0.15
            rw_eff = 0.05
        elif w_tau >= self.cfg.wrist_torque_soft_nm:
            frac = (self.cfg.wrist_torque_hard_nm - w_tau) / max(
                self.cfg.wrist_torque_hard_nm - self.cfg.wrist_torque_soft_nm, 0.5
            )
            w_scale = 0.15 + 0.85 * frac
            rw_eff = rot_weight * w_scale
        else:
            w_scale = 1.0
            rw_eff = rot_weight

        rv = rotmat_to_rotvec(rot_target @ r_cmd.T)
        rv[2] = float(np.clip(rv[2], -0.28, 0.28))
        w_cmd = (rot_gain * w_scale) * rv

        q_nxt = self.ik.step_differential_ik(
            arm,
            v_des,
            w_cmd,
            site_kind="tcp",
            dt=0.02,
            max_dq_rad=0.036,
            check_clearance=True,
            allow_tank_contact=False,
            q_cur=q_base,
            rot_weight=rw_eff,
            safe_margin=safe_margin,
        )
        q_nxt = self._clip_dq(q_base, q_nxt, scale=0.88)
        q_nxt = q_act + np.clip(q_nxt - q_act, -aw_lim, aw_lim)
        p_nxt, _ = self._fk_tcp_at(arm, q_nxt)

        # Translation priority: if reach/wrist limits + rot_weight stall v_xy, re-solve
        # purely for linear TCP motion (w_cmd=None) ONLY while all clearances stay safe.
        v_xy_norm2 = float(v_xy[0] * v_xy[0] + v_xy[1] * v_xy[1])
        if v_xy_norm2 > 1e-4:
            v_act_xy = (p_nxt[:2] - p_cmd[:2]) / 0.02
            if float(np.dot(v_act_xy, v_xy[:2])) < 0.25 * v_xy_norm2:
                q_lin = self.ik.step_differential_ik(
                    arm,
                    v_des,
                    None,
                    site_kind="tcp",
                    dt=0.02,
                    max_dq_rad=0.036,
                    check_clearance=True,
                    allow_tank_contact=False,
                    q_cur=q_base,
                    rot_weight=0.0,
                    safe_margin=safe_margin,
                )
                q_lin = q_act + np.clip(
                    self._clip_dq(q_base, q_lin, scale=0.88) - q_act, -aw_lim, aw_lim
                )
                p_lin, _ = self._fk_tcp_at(arm, q_lin)
                ok_lin, *_ = self._check_config_clearances(
                    arm,
                    q_lin,
                    all_fl,
                    min_table_m=self.cfg.min_table_clr_m,
                    min_cam_m=self.cfg.min_cam_flex_clr_m,
                    min_self_m=self.cfg.min_self_clr_m,
                    min_plc_m=self.cfg.min_plc_clr_m,
                    min_tank_m=0.009,
                )
                v_lin_xy = (p_lin[:2] - p_cmd[:2]) / 0.02
                if ok_lin and float(np.dot(v_lin_xy, v_xy[:2])) > float(
                    np.dot(v_act_xy, v_xy[:2])
                ):
                    q_nxt = q_lin

        ok_c, tb, cf, sc, pc_c, tk_c = self._check_config_clearances(
            arm,
            q_nxt,
            all_fl,
            min_table_m=self.cfg.min_table_clr_m,
            min_cam_m=self.cfg.min_cam_flex_clr_m,
            min_self_m=self.cfg.min_self_clr_m,
            min_plc_m=self.cfg.min_plc_clr_m,
            min_tank_m=0.009,
        )

        # Skyward camera clearance guard: roll camera further skyward if convex-hull clr dips.
        if cf < self.cfg.min_cam_flex_clr_m:
            zy_cur = math.degrees(math.atan2(float(r_cmd[1, 2]), float(r_cmd[0, 2])))
            rot_cam = _rot_south_outward_c2b(
                arm, zy_cur, pitch_deg=10.0, cam_up_deg=56.0
            )
            rv_cam = rotmat_to_rotvec(rot_cam @ r_cmd.T)
            v_cam = np.array(
                [0.55 * float(v_xy[0]), 0.55 * float(v_xy[1]), max(vz, 0.02)],
                dtype=np.float64,
            )
            q_cam = self.ik.step_differential_ik(
                arm,
                v_cam,
                2.0 * rv_cam,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.032,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_base,
                rot_weight=0.36,
                safe_margin=safe_margin,
            )
            q_cam = q_act + np.clip(
                self._clip_dq(q_base, q_cam, scale=0.80) - q_act, -aw_lim, aw_lim
            )
            ok_cam, _, cf_try, *_ = self._check_config_clearances(
                arm,
                q_cam,
                all_fl,
                min_table_m=self.cfg.min_table_clr_m,
                min_cam_m=self.cfg.min_cam_flex_clr_m - 0.002,
                min_self_m=self.cfg.min_self_clr_m,
                min_plc_m=self.cfg.min_plc_clr_m,
                min_tank_m=0.009,
            )
            if ok_cam and cf_try > cf + 1e-4:
                q_nxt, ok_c, cf = q_cam, True, cf_try

        if not ok_c:
            v_rec = np.array(
                [
                    0.35 * float(v_xy[0]),
                    0.35 * float(v_xy[1]),
                    max(vz, 0.08 if tb < self.cfg.min_table_clr_m else vz),
                ],
                dtype=np.float64,
            )
            if pc_c < self.cfg.min_plc_clr_m:
                v_rec[0] = min(float(v_rec[0]), -0.06)
            if tk_c < 0.009:
                v_rec[1] = min(float(v_rec[1]), -0.08)
            q_try = self.ik.step_differential_ik(
                arm,
                v_rec,
                w_cmd,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.026,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_base,
                rot_weight=rw_eff,
                safe_margin=safe_margin + 0.003,
            )
            q_try = q_act + np.clip(
                self._clip_dq(q_base, q_try, scale=0.65) - q_act, -aw_lim, aw_lim
            )
            ok_try, _, cf_try, *_ = self._check_config_clearances(
                arm,
                q_try,
                all_fl,
                min_table_m=self.cfg.min_table_clr_m - 0.001,
                min_cam_m=self.cfg.min_cam_flex_clr_m - 0.002,
                min_self_m=self.cfg.min_self_clr_m - 0.002,
                min_plc_m=self.cfg.min_plc_clr_m - 0.002,
                min_tank_m=0.008,
            )
            if ok_try:
                return q_try, True, cf_try
            return q_base, False, cf

        return q_nxt, True, cf

    # ------------------------------------------------------------------ pull stages
    def _run_l_pull_stroke(
        self,
        stage: SouthPullStage,
        plan: ClampPlan,
        basin: FeasibleBasinSpec,
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
        t_start: float,
        *,
        y_stop_override: float | None = None,
        max_ticks: int = 340,
    ) -> tuple[str, np.ndarray, np.ndarray]:
        """Run ``COARSE_L_PULL`` or ``FINE_L_TRIM`` in the SW tensile cone (``F_x <= 0, F_y <= 0``)."""
        sid = self.env.tcp_site_id["L"]
        p_live0, r_live0 = self.env.get_site_pose(sid)
        p_cmd0, _ = self._fk_tcp_at("L", q_L)
        verts0 = self.env.task.flex_vertices_world("neg_y").reshape(
            self._nv, self._nu, 3
        )
        seam_z0 = float(verts0[0, plan.col, 2])
        # Under horizontal tension the sagged lip straightens toward seam height z_seam.
        # Anchor z_hold at live clamped height and let it relax smoothly toward z_seam
        # (never ripping downward off the taut sheet, and never climbing into +Z peel).
        z_ref = float(
            np.clip(
                float(p_live0[2]),
                self._th + 0.084,
                min(self._th + 0.142, seam_z0 + 0.004),
            )
        )
        z_hold = z_ref
        z_max_allowed = min(self._th + 0.148, max(z_ref + 0.012, seam_z0 + 0.006))
        z_min_allowed = max(self._th + 0.082, z_ref - 0.014)
        droop_lpf = float(
            np.clip(
                float(p_live0[2] - p_cmd0[2]),
                self.cfg.droop_min_m,
                self.cfg.droop_max_m,
            )
        )
        # Hold exact clamped jaw orientation (flat parallel jaws -> 200+ N anti-slip!).
        # Camera clearance guard inside _step_ik_level_z_droop_comp rolls skyward only if needed.
        rot_hold = r_live0.copy()
        # Hold locked straddle aperture >= 0.14 so flex never tunnels out of jaws.
        grip_l = max(0.15, float(self.env.read_gripper_open_frac()[0]) - 0.03)
        is_clip_backed = plan.col == 10
        f_soft = (
            self.cfg.l_clip_f_soft_n if is_clip_backed else self.cfg.l_unclip_f_soft_n
        )
        f_zero = (
            self.cfg.l_clip_f_zero_n if is_clip_backed else self.cfg.l_unclip_f_zero_n
        )
        f_back = (
            self.cfg.l_clip_f_backoff_n
            if is_clip_backed
            else self.cfg.l_unclip_f_backoff_n
        )
        vmax_base = (
            self.cfg.l_coarse_v_max_mps
            if stage == SouthPullStage.COARSE_L_PULL
            else self.cfg.l_trim_v_max_mps
        )

        all_fl = self._all_neg_y_verts()
        slip = 0
        clr_stalls = 0

        for k in range(max_ticks):
            if float(self.env.data.time) - t_start >= self.cfg.time_budget_s - 2.5:
                return f"time_budget@{k}", q_L, q_R
            if k % 4 == 0:
                all_fl = self._all_neg_y_verts()

            tx, ty, tyaw, tilt = self.env.get_tank_pose_se2()
            vx, vy, wz = self.env.get_tank_vel_se2()
            vn = math.hypot(vx, vy)
            txp = tx + vx * vn / (2.0 * self.cfg.a_coast_lin)
            typ = ty + vy * vn / (2.0 * self.cfg.a_coast_lin)
            yawp = _wrap_angle(tyaw + wz * abs(wz) / (2.0 * self.cfg.a_coast_yaw))
            yawp_deg = math.degrees(yawp)

            ex = basin.center_x - txp
            ey = basin.center_y - typ
            eyaw = _wrap_angle(basin.center_yaw_rad - yawp)
            eyaw_deg = math.degrees(eyaw)

            # Check stop conditions.
            if (
                abs(ex) <= self.cfg.sweet_xy_m
                and abs(ey) <= self.cfg.sweet_xy_m
                and abs(eyaw_deg) <= self.cfg.sweet_yaw_deg
            ):
                return f"sweet@{k}", q_L, q_R
            if (
                k >= 12
                and abs(ex) <= self.cfg.stop_xy_m
                and abs(ey) <= self.cfg.stop_xy_m
                and abs(eyaw_deg) <= self.cfg.stop_yaw_deg
            ):
                return f"basin@{k}", q_L, q_R

            if y_stop_override is not None and typ <= y_stop_override:
                return f"y_stage@{k}", q_L, q_R

            if stage == SouthPullStage.COARSE_L_PULL:
                # Zero-torque cone handoff to R (col 22 zero-torque ratio ux/|uy| ~ 0.56):
                # Once y <= -0.16 m (R's 216 N gold zone), hand off as soon as
                # ex >= 0.44 * rem_y (so R can pull tx -> 0.90 along its zero-torque
                # line without yaw spin and before L drags tx < 0.78), OR at y <= -0.34 m.
                rem_y = max(0.0, typ - basin.center_y)
                if typ <= -0.16 and ex >= max(0.065, 0.44 * rem_y):
                    return f"r_cone_handoff@{k}", q_L, q_R
                if typ <= self.cfg.r_handoff_y_m and (
                    txp <= self.cfg.r_trigger_x_max_m + 0.005
                    or yawp_deg >= self.cfg.r_trigger_yaw_min_deg
                ):
                    return f"r_handoff@{k}", q_L, q_R
                # Never overshoot South basin floor before R can center X/yaw.
                if typ <= basin.center_y + 0.015:
                    return f"y_floor@{k}", q_L, q_R
            else:
                # FINE_L_TRIM: stop if we hit West or South margin so we never overshoot.
                if (
                    typ <= basin.center_y - 0.028
                    or txp <= 0.845
                    or (txp <= basin.center_x - 0.025 and eyaw_deg > -2.0)
                ):
                    return f"trim_limit@{k}", q_L, q_R

            jaw = self.env.get_jaw_straddle("L", "neg_y")
            jf_l = float(jaw["total_force_n"])
            op_l = float(self.env.read_gripper_open_frac()[0])
            rebite_pause_l = False
            if jaw["straddled"]:
                if jf_l < 115.0:
                    grip_l = max(0.14, grip_l - 0.020)
                    if jf_l < 95.0 and op_l > 0.175:
                        rebite_pause_l = True
                elif jf_l < 155.0:
                    grip_l = max(0.14, grip_l - 0.008)
                elif jf_l > 240.0:
                    grip_l = min(0.28, grip_l + 0.003)
            if not jaw["straddled"] and jf_l < 4.0 and k > 14:
                slip += 1
                if slip >= 6:
                    return f"slip@{k}", q_L, q_R
            else:
                slip = 0

            # Pure SW tensile cone on L (ux <= 0, uy <= 0):
            # Regulate yaw near 0 deg (zero-torque angle is ux/uy ~ +0.50 -> (-0.45, -0.89))
            # so CCW spin never swings tank CoM West via -L*sin(yaw).
            if eyaw_deg < -6.0 and txp > 0.845 and ey < -0.02:
                # Strong +yaw: pure -X pull on left corner zeroes +yaw with minimal -Y burn.
                u_xy = _normalize(np.array([-0.94, -0.34], dtype=np.float64))
            elif (
                stage == SouthPullStage.FINE_L_TRIM
                and abs(ey) < 0.022
                and eyaw_deg < -2.2
            ):
                u_xy = _normalize(np.array([-0.98, -0.18], dtype=np.float64))
            else:
                uy_raw = (
                    min(ey, -0.025)
                    if y_stop_override is None
                    else (y_stop_override - 0.05 - typ)
                )
                uy_raw = min(uy_raw, -0.015) if ey < -0.01 else 0.0
                if eyaw_deg > 1.5 and txp <= 0.915:
                    # Tank has -yaw (CW): pull pure -Y to rotate CCW toward 0 deg.
                    ux_raw = 0.0
                elif txp < 0.855 and eyaw_deg > -6.0:
                    # Tank is already West of 0.855: pull pure -Y (no extra -X drag!).
                    ux_raw = 0.0
                else:
                    # Blend -X correction for East offset (ex < 0) and CCW yaw (eyaw < 0).
                    ux_raw = min(0.0, 2.2 * min(ex, 0.0) + 1.85 * min(eyaw, 0.0))
                vec = np.array([ux_raw, uy_raw], dtype=np.float64)
                if float(np.linalg.norm(vec)) < 1e-4:
                    return f"cone_done@{k}", q_L, q_R
                u_xy = _normalize(vec)

            fw = self._ext_force_world("L")
            f_xy = float(np.linalg.norm(fw[:2]))
            ramp = min(1.0, (k + 1) / 10.0)
            err_mag = math.hypot(min(ex, 0.0), min(ey, 0.0)) + 0.45 * abs(eyaw)
            spd = float(np.clip(0.055 + 0.75 * err_mag, 0.055, vmax_base)) * ramp
            if vn < 0.014 and f_xy < f_soft:
                spd = max(spd, min(0.145, vmax_base)) * ramp
            if tilt > 0.75:
                spd *= max(0.0, (1.5 - tilt) / 0.75)

            if rebite_pause_l:
                v_xy = np.zeros(2, dtype=np.float64)
            elif f_xy >= f_back or tilt > 1.45:
                v_xy = 0.035 * _normalize(np.array([-float(fw[0]), -float(fw[1])]))
            else:
                if f_xy >= f_zero:
                    spd = 0.0
                elif f_xy > f_soft:
                    spd *= float((f_zero - f_xy) / max(f_zero - f_soft, 1.0))
                v_xy = spd * u_xy

            # Update compliant live Z & filtered gravity/load droop.
            p_live, _ = self.env.get_site_pose(sid)
            p_cmd_cur, _ = self._fk_tcp_at("L", q_L)
            droop_lpf = (1.0 - self.cfg.droop_lpf_alpha) * droop_lpf + (
                self.cfg.droop_lpf_alpha * float(p_live[2] - p_cmd_cur[2])
            )
            z_hold = float(
                np.clip(
                    z_hold
                    - float(
                        np.clip(self.cfg.l_z_comp_gain * float(fw[2]), -0.0018, 0.0018)
                    )
                    + self.cfg.z_tether_gain * (z_ref - z_hold),
                    z_min_allowed,
                    z_max_allowed,
                )
            )
            q_nxt, ok_ik, _ = self._step_ik_level_z_droop_comp(
                "L",
                q_L,
                v_xy,
                z_hold,
                droop_lpf,
                rot_hold,
                all_fl,
                z_ceil=z_max_allowed + 0.010,
                z_floor=z_min_allowed,
                rot_weight=0.20,
                rot_gain=1.6,
                safe_margin=0.014,
            )
            if not ok_ik:
                clr_stalls += 1
                if clr_stalls >= 8 or float(p_live[1]) <= -1.16:
                    return f"clr_stop@{k}", q_L, q_R
            else:
                clr_stalls = 0

            q_L = q_nxt
            self._step(
                q_L, q_R, grip_l, 1.0, SkillPhase.ALIGN_TANK, step_cb, hold_L=False
            )
        return "max_ticks", q_L, q_R

    def _run_r_center_stroke(
        self,
        plan: ClampPlan,
        basin: FeasibleBasinSpec,
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
        t_start: float,
        *,
        max_ticks: int = 280,
    ) -> tuple[str, np.ndarray, np.ndarray]:
        """Run ``FINE_R_CENTER`` on ``c22/c21`` with strict ``<= 14 N`` horizontal compliance."""
        sid = self.env.tcp_site_id["R"]
        p_live0, r_live0 = self.env.get_site_pose(sid)
        p_cmd0, _ = self._fk_tcp_at("R", q_R)
        verts0 = self.env.task.flex_vertices_world("neg_y").reshape(
            self._nv, self._nu, 3
        )
        seam_z0 = float(verts0[0, plan.col, 2])
        # Track the unclipped c22/c21 seam plane (z_seam ~ th + 0.097..0.104 m) so
        # fw[2] stays near 0 N (zero +Z peel AND zero downward slip-off).
        z_ref = float(
            np.clip(
                max(float(p_live0[2]), seam_z0 - 0.004),
                self._th + 0.082,
                min(self._th + 0.118, seam_z0 + 0.004),
            )
        )
        z_hold = float(np.clip(float(p_live0[2]), self._th + 0.078, self._th + 0.118))
        z_max_allowed = min(self._th + 0.124, seam_z0 + 0.010)
        z_min_allowed = max(self._th + 0.078, float(p_live0[2]) - 0.014)
        droop_lpf = float(
            np.clip(
                float(p_live0[2] - p_cmd0[2]),
                self.cfg.droop_min_m,
                self.cfg.droop_max_m,
            )
        )
        # Hold exact clamped jaw orientation (flat parallel jaws -> zero slip on c22/c21).
        rot_hold = r_live0.copy()
        # Hold locked straddle aperture >= 0.14 so flex never tunnels out of jaws.
        grip_r = max(0.15, float(self.env.read_gripper_open_frac()[1]) - 0.03)

        all_fl = self._all_neg_y_verts()
        slip = 0
        clr_stalls = 0

        for k in range(max_ticks):
            if float(self.env.data.time) - t_start >= self.cfg.time_budget_s - 2.5:
                return f"time_budget@{k}", q_L, q_R
            if k % 4 == 0:
                all_fl = self._all_neg_y_verts()

            tx, ty, tyaw, tilt = self.env.get_tank_pose_se2()
            vx, vy, wz = self.env.get_tank_vel_se2()
            vn = math.hypot(vx, vy)
            txp = tx + vx * vn / (2.0 * self.cfg.a_coast_lin)
            typ = ty + vy * vn / (2.0 * self.cfg.a_coast_lin)
            yawp = _wrap_angle(tyaw + wz * abs(wz) / (2.0 * self.cfg.a_coast_yaw))

            ex = basin.center_x - txp
            ey = basin.center_y - typ
            eyaw = _wrap_angle(basin.center_yaw_rad - yawp)
            eyaw_deg = math.degrees(eyaw)

            if (
                abs(ex) <= self.cfg.sweet_xy_m
                and abs(ey) <= self.cfg.sweet_xy_m
                and abs(eyaw_deg) <= self.cfg.sweet_yaw_deg
            ):
                return f"sweet@{k}", q_L, q_R
            if (
                k >= 10
                and abs(ex) <= self.cfg.stop_xy_m
                and abs(ey) <= self.cfg.stop_xy_m
                and abs(eyaw_deg) <= self.cfg.stop_yaw_deg
            ):
                return f"basin@{k}", q_L, q_R

            # Guard against overshooting East or South basin boundaries.
            if ex < -0.028 or typ < basin.center_y - 0.032:
                return f"r_limit@{k}", q_L, q_R

            jaw = self.env.get_jaw_straddle("R", "neg_y")
            jf_r = float(jaw["total_force_n"])
            op_r = float(self.env.read_gripper_open_frac()[1])
            rebite_pause_r = False
            if jaw["straddled"]:
                if jf_r < 115.0:
                    grip_r = max(0.14, grip_r - 0.020)
                    if jf_r < 95.0 and op_r > 0.175:
                        rebite_pause_r = True
                elif jf_r < 155.0:
                    grip_r = max(0.14, grip_r - 0.008)
                elif jf_r > 240.0:
                    grip_r = min(0.28, grip_r + 0.003)
            if not jaw["straddled"] and jf_r < 4.0 and k > 14:
                slip += 1
                if slip >= 6:
                    return f"slip@{k}", q_L, q_R
            else:
                slip = 0

            # Pure SE tensile cone (ux >= 0, uy <= 0): R NEVER pushes -X or +Y!
            # Col 22 zero-torque pull ratio is ux/|uy| ~ 0.56. Regulate ux/|uy| around
            # 0.56 so R moves East & South simultaneously while converging yaw -> 0 deg.
            ux_raw = max(0.0, 2.6 * max(ex, 0.0) + 1.6 * max(eyaw, 0.0))
            uy_raw = min(0.0, 2.5 * min(ey, 0.0) + 2.0 * min(eyaw, 0.0))
            if eyaw_deg < -1.5 and typ > basin.center_y - 0.020:
                uy_raw = min(uy_raw, -0.05)
                ux_raw = min(ux_raw, 0.52 * abs(uy_raw))
            elif eyaw_deg > 1.5 and txp < basin.center_x + 0.020 and uy_raw < -0.02:
                ux_raw = max(ux_raw, 0.72 * abs(uy_raw))
            if typ <= basin.center_y - 0.022 and eyaw_deg > -3.5:
                uy_raw = 0.0
            if txp >= basin.center_x + 0.018 and eyaw_deg < 2.5:
                ux_raw = 0.0
            vec = np.array([ux_raw, uy_raw], dtype=np.float64)
            if float(np.linalg.norm(vec)) < 1e-4:
                return f"cone_done@{k}", q_L, q_R
            u_xy = _normalize(vec)

            fw = self._ext_force_world("R")
            f_xy = float(np.linalg.norm(fw[:2]))
            ramp = min(1.0, (k + 1) / 10.0)
            err_mag = math.hypot(max(ex, 0.0), min(ey, 0.0)) + 0.45 * abs(eyaw)
            spd = (
                float(
                    np.clip(0.048 + 0.65 * err_mag, 0.048, self.cfg.r_center_v_max_mps)
                )
                * ramp
            )
            if vn < 0.012 and f_xy < self.cfg.r_f_soft_n:
                spd = max(spd, 0.105) * ramp
            if tilt > 0.65:
                spd *= max(0.0, (1.3 - tilt) / 0.65)

            # Strict horizontal force ceiling (zero damage on unclipped c21..c24).
            if rebite_pause_r:
                v_xy = np.zeros(2, dtype=np.float64)
            elif f_xy >= self.cfg.r_f_backoff_n or tilt > 1.30:
                v_xy = 0.030 * _normalize(np.array([-float(fw[0]), -float(fw[1])]))
            else:
                if f_xy >= self.cfg.r_f_zero_n:
                    spd = 0.0
                elif f_xy > self.cfg.r_f_soft_n:
                    spd *= float(
                        (self.cfg.r_f_zero_n - f_xy)
                        / max(self.cfg.r_f_zero_n - self.cfg.r_f_soft_n, 1.0)
                    )
                v_xy = spd * u_xy

            # Strong fw[2] Z-compliance: ZERO +Z vertical peel on unclipped c21..c24!
            p_live, _ = self.env.get_site_pose(sid)
            p_cmd_cur, _ = self._fk_tcp_at("R", q_R)
            droop_lpf = (1.0 - self.cfg.droop_lpf_alpha) * droop_lpf + (
                self.cfg.droop_lpf_alpha * float(p_live[2] - p_cmd_cur[2])
            )
            fz_step = float(
                np.clip(self.cfg.r_z_comp_gain * float(fw[2]), -0.0016, 0.0024)
            )
            z_hold = float(
                np.clip(
                    z_hold - fz_step + 0.05 * (z_ref - z_hold),
                    z_min_allowed,
                    z_max_allowed,
                )
            )
            q_nxt, ok_ik, _ = self._step_ik_level_z_droop_comp(
                "R",
                q_R,
                v_xy,
                z_hold,
                droop_lpf,
                rot_hold,
                all_fl,
                z_ceil=z_max_allowed + 0.008,
                z_floor=z_min_allowed,
                rot_weight=0.22,
                rot_gain=1.6,
                safe_margin=0.014,
            )
            if not ok_ik:
                clr_stalls += 1
                if clr_stalls >= 8 or float(p_live[1]) <= -1.16:
                    return f"clr_stop@{k}", q_L, q_R
            else:
                clr_stalls = 0

            q_R = q_nxt
            self._step(
                q_L, q_R, 1.0, grip_r, SkillPhase.ALIGN_TANK, step_cb, hold_R=False
            )
        return "max_ticks", q_L, q_R

    # ------------------------------------------------------------------ state machine
    def _park_both_high(
        self,
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ensure both arms finish strictly parked in high-clear open air."""
        for arm in ("L", "R"):
            q_a = q_L if arm == "L" else q_R
            if float(np.max(np.abs(q_a - self._q_hi[arm]))) > 0.06:
                q_L, q_R = self._lift_and_park_arm(arm, q_L, q_R, step_cb, to_home=True)
        for _ in range(4):
            self._step(q_L, q_R, 1.0, 1.0, SkillPhase.RETREAT, step_cb)
        return q_L, q_R

    def _need_r_center(self, tx: float, ty: float, tyaw_deg: float) -> bool:
        if tx > 0.922 or (ty < -0.458 and tyaw_deg < 0.0):
            return False
        in_r_cone = ty <= -0.15 and (tx < 0.885 or tyaw_deg > 1.5)
        return bool(
            in_r_cone
            or (
                ty <= self.cfg.r_handoff_y_m + 0.04
                and (
                    tx < self.cfg.r_trigger_x_max_m
                    or tyaw_deg > self.cfg.r_trigger_yaw_min_deg
                    or (ty > self.cfg.r_trigger_y_min_m and tx <= 0.915)
                )
            )
        )

    def _need_l_trim(self, tx: float, ty: float, tyaw_deg: float) -> bool:
        return bool(
            ty <= self.cfg.r_handoff_y_m + 0.06
            and (
                tx > self.cfg.l_trim_x_min_m
                or tyaw_deg < self.cfg.l_trim_yaw_max_deg
                or (ty > -0.39 and tx >= 0.865 and tyaw_deg <= 1.5)
            )
        )

    def _make_record(
        self,
        stage: SouthPullStage,
        arm: str,
        col: int,
        status: str,
    ) -> StageRecord:
        tx, ty, tyaw, _ = self.env.get_tank_pose_se2()
        return StageRecord(
            stage=stage,
            arm=arm,
            col=int(col),
            status=status,
            pose_xy_yaw_deg=(float(tx), float(ty), float(math.degrees(tyaw))),
            sim_time_s=float(self.env.data.time),
        )

    def align_to_basin(
        self,
        basin: FeasibleBasinSpec,
        step_cb: Callable[[SkillPhase], None],
    ) -> SouthPullOutcome:
        """Execute the 5-stage South pure-flash-pull state machine into ``basin``."""
        step_cb = self._wrap_f32_step_cb(step_cb)
        self._max_norm_seam_damage_neg_y = 0.0
        t_start = float(self.env.data.time)
        tx0, ty0, tyaw0, _ = self.env.get_tank_pose_se2()
        ex0, ey0, eyaw0 = basin.error_to_center(tx0, ty0, tyaw0)
        err_xy_init = math.hypot(ex0, ey0)
        err_yaw_init_deg = abs(math.degrees(eyaw0))

        q_L = self.env.get_arm_qpos("L").copy()
        q_R = self.env.get_arm_qpos("R").copy()
        strokes_used = 0
        regrasps = 0
        history: list[StageRecord] = []
        stage = SouthPullStage.INIT_CHECK
        unreachable_initial_clamp = False

        # --- Stage 1: INIT_CHECK ---
        if basin.contains(tx0, ty0, tyaw0):
            history.append(self._make_record(stage, "-", -1, "already_in_basin"))
            stage = SouthPullStage.RETRACT_DONE
        else:
            init_l_cols = (
                self.cfg.l_far_cols
                if ty0 > self.cfg.far_drop_y_thresh_m
                else self.cfg.l_near_cols
            )
            init_plan_l = self._plan_clamp("L", init_l_cols)
            init_plan_r = (
                self._plan_clamp("R", self.cfg.r_center_cols) if ty0 <= -0.24 else None
            )
            if init_plan_l is None and init_plan_r is None:
                unreachable_initial_clamp = True
                history.append(
                    self._make_record(stage, "-", -1, "unreachable_initial_clamp")
                )
                stage = SouthPullStage.RETRACT_DONE
            else:
                history.append(
                    self._make_record(
                        stage,
                        "L" if init_plan_l is not None else "R",
                        init_plan_l.col if init_plan_l is not None else init_plan_r.col,
                        "reachable",
                    )
                )
                if (
                    init_plan_r is not None
                    and ty0 <= -0.26
                    and tx0 < self.cfg.r_trigger_x_max_m
                    and self._need_r_center(tx0, ty0, math.degrees(tyaw0))
                ):
                    stage = SouthPullStage.FINE_R_CENTER
                elif ty0 > self.cfg.r_handoff_y_m and init_plan_l is not None:
                    stage = SouthPullStage.COARSE_L_PULL
                elif init_plan_r is not None and self._need_r_center(
                    tx0, ty0, math.degrees(tyaw0)
                ):
                    stage = SouthPullStage.FINE_R_CENTER
                elif init_plan_l is not None:
                    stage = SouthPullStage.FINE_L_TRIM
                else:
                    stage = SouthPullStage.FINE_R_CENTER

        # --- Stage 2: COARSE_L_PULL ---
        if stage == SouthPullStage.COARSE_L_PULL:
            first_plan_hint: ClampPlan | None = init_plan_l
            for c_idx in range(self.cfg.max_coarse_strokes):
                tx_c, ty_c, tyaw_c, _ = self.env.get_tank_pose_se2()
                if basin.contains(tx_c, ty_c, tyaw_c):
                    break
                if ty_c <= self.cfg.r_handoff_y_m:
                    break
                if float(self.env.data.time) - t_start >= self.cfg.time_budget_s - 4.0:
                    break
                cols_c = (
                    self.cfg.l_far_cols
                    if ty_c > self.cfg.far_drop_y_thresh_m
                    else self.cfg.l_near_cols
                )
                ok_l, plan_l, q_L, q_R = self._acquire_clamp(
                    "L",
                    cols_c,
                    q_L,
                    q_R,
                    step_cb,
                    plan_hint=first_plan_hint if c_idx == 0 else None,
                    max_retries=2 if c_idx == 0 else 1,
                )
                first_plan_hint = None
                if not ok_l or plan_l is None:
                    history.append(
                        self._make_record(stage, "L", -1, f"clamp_fail_{c_idx}")
                    )
                    break
                if c_idx > 0:
                    regrasps += 1
                strokes_used += 1
                st_l, q_L, q_R = self._run_l_pull_stroke(
                    stage,
                    plan_l,
                    basin,
                    q_L,
                    q_R,
                    step_cb,
                    t_start,
                    y_stop_override=None,
                    max_ticks=360,
                )
                history.append(self._make_record(stage, "L", plan_l.col, st_l))
                q_L, q_R = self._unload_and_retreat(
                    "L", q_L, q_R, step_cb, to_home=False
                )
                if st_l.startswith(
                    (
                        "r_cone_handoff",
                        "r_handoff",
                        "x_west_handoff",
                        "y_floor",
                        "sweet",
                        "basin",
                    )
                ):
                    break

            tx_p, ty_p, tyaw_p, _ = self.env.get_tank_pose_se2()
            if basin.contains(tx_p, ty_p, tyaw_p):
                stage = SouthPullStage.RETRACT_DONE
            elif self._need_r_center(tx_p, ty_p, math.degrees(tyaw_p)):
                stage = SouthPullStage.FINE_R_CENTER
            elif self._need_l_trim(tx_p, ty_p, math.degrees(tyaw_p)):
                stage = SouthPullStage.FINE_L_TRIM
            else:
                stage = SouthPullStage.RETRACT_DONE

        # --- Stages 3 & 4: FINE_R_CENTER / FINE_L_TRIM alternating fine convergence ---
        for _ in range(self.cfg.max_fine_cycles):
            if stage == SouthPullStage.RETRACT_DONE:
                break
            tx_f, ty_f, tyaw_f, _ = self.env.get_tank_pose_se2()
            if basin.contains(tx_f, ty_f, tyaw_f):
                stage = SouthPullStage.RETRACT_DONE
                break
            if float(self.env.data.time) - t_start >= self.cfg.time_budget_s - 4.0:
                stage = SouthPullStage.RETRACT_DONE
                break

            if stage == SouthPullStage.FINE_R_CENTER:
                ok_r, plan_r, q_L, q_R = self._acquire_clamp(
                    "R",
                    self.cfg.r_center_cols,
                    q_L,
                    q_R,
                    step_cb,
                    max_retries=1,
                )
                if ok_r and plan_r is not None:
                    strokes_used += 1
                    st_r, q_L, q_R = self._run_r_center_stroke(
                        plan_r, basin, q_L, q_R, step_cb, t_start, max_ticks=260
                    )
                    history.append(self._make_record(stage, "R", plan_r.col, st_r))
                    q_L, q_R = self._unload_and_retreat(
                        "R", q_L, q_R, step_cb, to_home=False
                    )
                else:
                    history.append(self._make_record(stage, "R", -1, "clamp_fail"))

                tx_n, ty_n, tyaw_n, _ = self.env.get_tank_pose_se2()
                tyaw_n_deg = math.degrees(tyaw_n)
                if basin.contains(tx_n, ty_n, tyaw_n):
                    stage = SouthPullStage.RETRACT_DONE
                elif not ok_r and ty_n > self.cfg.r_handoff_y_m + 0.02:
                    regrasps += 1
                    stage = SouthPullStage.FINE_L_TRIM
                elif (
                    ok_r
                    and tx_n < 0.895
                    and tyaw_n_deg >= -1.5
                    and self._need_r_center(tx_n, ty_n, tyaw_n_deg)
                ):
                    regrasps += 1
                    stage = SouthPullStage.FINE_R_CENTER
                elif self._need_l_trim(tx_n, ty_n, tyaw_n_deg):
                    stage = SouthPullStage.FINE_L_TRIM
                elif ok_r and self._need_r_center(tx_n, ty_n, tyaw_n_deg):
                    regrasps += 1
                    stage = SouthPullStage.FINE_R_CENTER
                else:
                    stage = SouthPullStage.RETRACT_DONE

            elif stage == SouthPullStage.FINE_L_TRIM:
                ok_l, plan_l, q_L, q_R = self._acquire_clamp(
                    "L",
                    self.cfg.l_trim_cols,
                    q_L,
                    q_R,
                    step_cb,
                    max_retries=1,
                )
                if ok_l and plan_l is not None:
                    strokes_used += 1
                    st_l, q_L, q_R = self._run_l_pull_stroke(
                        stage,
                        plan_l,
                        basin,
                        q_L,
                        q_R,
                        step_cb,
                        t_start,
                        max_ticks=240,
                    )
                    history.append(self._make_record(stage, "L", plan_l.col, st_l))
                    q_L, q_R = self._unload_and_retreat(
                        "L", q_L, q_R, step_cb, to_home=False
                    )
                else:
                    history.append(self._make_record(stage, "L", -1, "clamp_fail"))

                tx_n, ty_n, tyaw_n, _ = self.env.get_tank_pose_se2()
                if basin.contains(tx_n, ty_n, tyaw_n):
                    stage = SouthPullStage.RETRACT_DONE
                elif self._need_r_center(tx_n, ty_n, math.degrees(tyaw_n)):
                    stage = SouthPullStage.FINE_R_CENTER
                elif ok_l and self._need_l_trim(tx_n, ty_n, math.degrees(tyaw_n)):
                    regrasps += 1
                    stage = SouthPullStage.FINE_L_TRIM
                else:
                    stage = SouthPullStage.RETRACT_DONE

        # --- Stage 5: RETRACT_DONE ---
        stage = SouthPullStage.RETRACT_DONE
        if not unreachable_initial_clamp:
            q_L, q_R = self._park_both_high(q_L, q_R, step_cb)

        txf, tyf, tyawf, _ = self.env.get_tank_pose_se2()
        exf, eyf, eyawf = basin.error_to_center(txf, tyf, tyawf)
        err_xy_final = math.hypot(exf, eyf)
        err_yaw_final_deg = abs(math.degrees(eyawf))
        in_basin = bool(basin.contains(txf, tyf, tyawf))

        return SouthPullOutcome(
            in_basin=in_basin,
            unreachable_initial_clamp=unreachable_initial_clamp,
            final_stage=stage,
            err_xy_init_m=float(err_xy_init),
            err_xy_final_m=float(err_xy_final),
            err_x_final_m=float(exf),
            err_y_final_m=float(eyf),
            err_yaw_init_deg=float(err_yaw_init_deg),
            err_yaw_final_deg=float(err_yaw_final_deg),
            final_tank_xy_yaw_deg=(
                float(txf),
                float(tyf),
                float(math.degrees(tyawf)),
            ),
            improvement_m=float(err_xy_init - err_xy_final),
            strokes_used=int(strokes_used),
            regrasps=int(regrasps),
            align_duration_s=float(self.env.data.time) - t_start,
            max_norm_seam_damage_neg_y=float(self._max_norm_seam_damage_neg_y),
            stage_history=history,
        )

    # ------------------------------------------------------------------ RolloutResult APIs
    def align_current_state(
        self,
        spec: EpisodeSpec,
        *,
        steps: list[dict[str, Any]] | None = None,
        step_cb: Callable[[SkillPhase], None] | None = None,
        init_qpos: np.ndarray | None = None,
        init_qvel: np.ndarray | None = None,
        init_eq_active: np.ndarray | None = None,
    ) -> RolloutResult:
        """Align the live current simulation state (e.g., post-chute-drop) into the South basin."""
        prev_vel_ff = bool(getattr(self.env, "use_vel_ff", False))
        if hasattr(self.env, "set_use_vel_ff"):
            self.env.set_use_vel_ff(True)
        elif hasattr(self.env, "use_vel_ff"):
            self.env.use_vel_ff = True

        try:
            q0 = self.env.data.qpos.copy() if init_qpos is None else init_qpos
            qd0 = self.env.data.qvel.copy() if init_qvel is None else init_qvel
            eq0 = (
                self.env.data.eq_active.astype(np.uint8).copy()
                if init_eq_active is None
                else init_eq_active
            )
            step_log: list[dict[str, Any]] = [] if steps is None else steps
            if step_cb is None:

                def _raw_cb(phase: SkillPhase) -> None:
                    step_log.append(self.env.step_control(n_substeps=10, phase=phase))

                cb = self._wrap_f32_step_cb(_raw_cb)
            else:
                cb = self._wrap_f32_step_cb(step_cb)

            for _ in range(2):
                cb(SkillPhase.IDLE)

            basin = self.env.station_spec.get_basin(
                SkillKind.FUNNEL_SOUTH_DROP, base_se2=spec.base_se2
            )
            if hasattr(self.env, "set_align_phase_active"):
                self.env.set_align_phase_active(True)
            try:
                outcome = self.align_to_basin(basin, cb)
            finally:
                if hasattr(self.env, "set_align_phase_active"):
                    self.env.set_align_phase_active(False)

            metrics = dict(self.env.get_safety_metrics())
            metrics["funnel_in_basin"] = bool(outcome.in_basin)
            metrics["unreachable_initial_clamp"] = bool(
                outcome.unreachable_initial_clamp
            )
            metrics["align_improvement_m"] = round(float(outcome.improvement_m), 5)
            metrics["err_xy_init_m"] = round(float(outcome.err_xy_init_m), 5)
            metrics["err_xy_final_m"] = round(float(outcome.err_xy_final_m), 5)
            metrics["err_yaw_init_deg"] = round(float(outcome.err_yaw_init_deg), 3)
            metrics["err_yaw_final_deg"] = round(float(outcome.err_yaw_final_deg), 3)
            metrics["strokes_used"] = int(outcome.strokes_used)
            metrics["regrasps"] = int(outcome.regrasps)
            metrics["align_duration_s"] = round(float(outcome.align_duration_s), 3)
            metrics["max_norm_seam_damage_neg_y"] = round(
                float(outcome.max_norm_seam_damage_neg_y), 4
            )
            metrics["episode_steps_50hz"] = len(step_log)
            metrics["use_vel_ff"] = bool(getattr(self.env, "use_vel_ff", True))
            metrics["stage_history"] = [r.to_dict() for r in outcome.stage_history]

            no_broken = (
                int(metrics.get("broken_neg_y", 0)) == 0
                and int(metrics.get("broken_pos_y", 0)) == 0
                and not bool(metrics.get("ear_premature_break", False))
            )
            zero_illegal = (
                int(metrics.get("robot_table_contacts", 0)) == 0
                and int(metrics.get("robot_conveyor_contacts", 0)) == 0
                and int(metrics.get("robot_plc_contacts", 0)) == 0
                and int(metrics.get("robot_self_contacts", 0)) == 0
                and int(metrics.get("metal_tank_contacts", 0)) == 0
                and int(metrics.get("non_hand_tank_contacts", 0)) == 0
                and int(metrics.get("robot_tank_contacts", 0)) == 0
            )
            strict_ok = bool(
                no_broken
                and zero_illegal
                and float(metrics.get("camera_all_peak_max_n", 0.0)) <= 0.0
                and float(metrics.get("peak_wrist_j4_j6_torque_nm", 0.0)) <= 18.0
                and float(metrics.get("max_tank_tilt_deg", 0.0)) <= 3.0
                and float(outcome.max_norm_seam_damage_neg_y) < 1.0
                and float(outcome.align_duration_s) <= 35.0
            )
            ok = bool(outcome.in_basin and strict_ok)

            failure_reason = ""
            if outcome.unreachable_initial_clamp:
                failure_reason = "unreachable_initial_clamp"
            elif not outcome.in_basin:
                failure_reason = (
                    f"south_flash_pull_out_of_basin("
                    f"x_err={outcome.err_x_final_m * 1000:+.1f}mm,"
                    f"y_err={outcome.err_y_final_m * 1000:+.1f}mm,"
                    f"yaw_err={outcome.err_yaw_final_deg:.1f}deg)"
                )
            elif not no_broken:
                failure_reason = (
                    f"flash_broken_during_align(neg_y={metrics.get('broken_neg_y', 0)},"
                    f"ear={metrics.get('ear_premature_break', False)})"
                )
            elif not strict_ok:
                failure_reason = (
                    f"safety_envelope_violated(rt={metrics.get('robot_tank_contacts')},"
                    f"cam={metrics.get('camera_all_peak_max_n')},"
                    f"w={metrics.get('peak_wrist_j4_j6_torque_nm')},"
                    f"tilt={metrics.get('max_tank_tilt_deg')},"
                    f"dmg={outcome.max_norm_seam_damage_neg_y:.3f},"
                    f"t={outcome.align_duration_s:.2f}s)"
                )

            return RolloutResult(
                spec=spec,
                success=ok,
                steps=step_log,
                init_qpos=q0,
                init_qvel=qd0,
                init_eq_active=eq0,
                metrics=metrics,
                branch_snapshot=None,
                failure_reason=failure_reason,
                regrasps=int(outcome.regrasps),
                align_improvement_m=float(outcome.improvement_m),
            )
        finally:
            if hasattr(self.env, "set_use_vel_ff"):
                self.env.set_use_vel_ff(prev_vel_ff)
            elif hasattr(self.env, "use_vel_ff"):
                self.env.use_vel_ff = prev_vel_ff

    def run_episode(
        self,
        spec: EpisodeSpec,
        capture_branch_snapshot: bool = False,
    ) -> RolloutResult:
        """Reset env to ``spec`` (keeping ``base_se2`` fixed) and run standalone South flash-pull."""
        del capture_branch_snapshot
        self.env.reset_episode(spec)
        return self.align_current_state(spec)
