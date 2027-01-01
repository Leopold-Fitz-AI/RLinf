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

"""Zero-tank-contact fixed-base Mode-M1 West flash-pull alignment controller.

Aligns a post-South tank (``neg_y`` removed) directly into the West short-flash peel
basin ``(center_x ± 0.035 m, center_y ± 0.040 m, +90 deg ± 4.5 deg)`` while keeping
the robot base strictly stationary (``glide == 0.0 m``, e.g. ``base_se2 = (-0.132, 0.0, 0.0)``)
and pulling exclusively on the intact ``pos_y`` short flash with zero robot-tank
contact and zero camera contact:

  1. Stage 0 (``L`` arm North-Lift): camera-safe ``side_x`` straddle clamp on gold
     interior columns ``(4, 5, 3)`` (or ``(5, 4, 3)`` for high initial yaw) + yaw-regulated
     North lift above ``basin.center_y`` (with one optional gentle relay on slip) to
     pre-position the tank north of center so Stage-2 R-Finish lands on ``basin.center_y``.
  2. Stage 1 (``L`` arm Y-aware CCW Arc): polar-alpha CCW pivot toward ``+64 deg``
     steering ``(tx, ty)`` onto the Stage-2 handoff manifold while skyward-tilting the
     wrist camera clear of the rotating flash.
  3. Stage 2 (``R`` arm Compact-Approach Finish): compact-gripper approach (0.45 -> open
     1.0 at pre-grasp) with oblique-droop-aware vertical-jaw ``front_z`` straddle on
     ``(4, 5, 3)`` + adaptive-pullout polar-alpha CCW finish into the strict Mode-M1 basin.
  4. Unload & park: elastic tension unload, stationary full jaw open, snag-reactive
     horizontal un-insertion, vertical lift, and high-clear open-air park.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import mujoco
import numpy as np

from .config import EpisodeSpec, FeasibleBasinSpec, SkillPhase
from .ik_solver import GuardedDiffIK, _normalize, rotmat_to_rotvec
from .primitives import RolloutResult
from .short_flash_two_stage import _move_cartesian_guarded

_M2_Y_MIN = -0.575
_M2_Y_MAX = 0.185


def _wrap_angle(ang: float) -> float:
    return float(((ang + math.pi) % (2.0 * math.pi)) - math.pi)


def _rot_outward_c2b(
    arm: str,
    z_yaw_deg: float,
    pitch_deg: float = 5.0,
    cam_up_deg: float = 24.0,
) -> np.ndarray:
    """Outward-skyward TCP orientation keeping D405 camera (+X_pgc) clear of tank and flash."""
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
class StageRecord:
    """Compact structured telemetry for one alignment stage execution."""

    stage: str
    col: int
    status: str
    pose: tuple[float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stage": self.stage,
            "col": int(self.col),
            "status": self.status,
        }
        if self.pose is not None:
            out["pose"] = [
                round(self.pose[0], 4),
                round(self.pose[1], 4),
                round(self.pose[2], 2),
            ]
        return out


@dataclass
class WestFlashPullConfig:
    """Tunable parameters for fixed-base Mode-M1 ``WestFlashPullAligner``."""

    # Gold interior columns (avoiding crack tips 0/20, fragile col 2, cooled col 6, weak cols 7..8)
    s1_cols: tuple[int, ...] = (4, 5, 3)
    s1_high_yaw_cols: tuple[int, ...] = (5, 4, 3)
    s2_r_cols: tuple[int, ...] = (4, 5, 3)
    # Stage-0 North-Lift & Stage-1 L-Arc handoff targets (relative to basin.center_y)
    s0_ty_goal_offset_m: float = 0.114
    s0_y_cap_rel_m: float = 0.71
    s0_relay_y_cap_east_rel_m: float = 0.692
    s1_handoff_x_m: float = 0.824
    s1_handoff_y_offset_m: float = 0.052
    s1_handoff_yaw_deg: float = 64.0
    # Base-relative +Y fence when x < 0.35 m (world left_conv_nose sits at x <= 0.312, y >= 0.544)
    y_tcp_max_rel_m: float = 0.46
    # Speed & force limits (keep seam damage << 1.0 and wrist j4..j6 <= 18 Nm)
    s1_v_max_mps: float = 0.28
    s2_v_max_mps: float = 0.24
    f_soft_n: float = 22.0
    f_zero_n: float = 31.0
    f_backoff_n: float = 35.0
    s2_f_soft_n: float = 20.0
    s2_f_zero_n: float = 28.0
    s2_f_backoff_n: float = 32.0
    max_dq_prox: float = 0.044
    max_dq_wrist: float = 0.030
    # Coast prediction deceleration for 6.2 kg tank on steel table
    a_coast_lin: float = 1.45
    a_coast_yaw: float = 4.6
    # Tethered compliant z_hold parameters
    z_comp_gain: float = 0.00030
    z_tether_gain: float = 0.04
    # Time budgets (strict standalone cap is 30.0 s)
    s0_time_budget_s: float = 11.5
    s0_relay_time_budget_s: float = 15.0
    s1_time_budget_s: float = 18.8
    s1_relay_time_budget_s: float = 21.5
    s2_time_budget_s: float = 27.4
    # Stage-1 relay & Stage-2 convergence/recovery bounds
    s1_relay_force_yaw_deg: float = 50.0
    s1_relay_max_yaw_deg: float = 50.0
    s2_convm1s_min_yaw_deg: float = 86.5
    s2_nw_recovery_time_cap_s: float = 27.1


class WestFlashPullAligner:
    """Fixed-base Mode-M1 zero-tank-contact ``pos_y`` flash-pull alignment controller."""

    def __init__(
        self,
        env: Any,
        ik: GuardedDiffIK,
        cfg: WestFlashPullConfig | None = None,
    ) -> None:
        self.env = env
        self.ik = ik
        self.cfg = cfg if cfg is not None else WestFlashPullConfig()
        self._fmeta = env.task.flex_sides["pos_y"]
        self._nu = int(self._fmeta["nu"])
        self._nv = int(self._fmeta["nv"])
        self._verts_local = np.asarray(
            self._fmeta["vertices_in_tank"], dtype=np.float64
        ).reshape(self._nv, self._nu, 3)
        self._th = float(env.station_spec.table_height_m)
        self._fromto = np.zeros(6, dtype=np.float64)
        self._self_pairs: dict[str, list[tuple[int, int]]] = {
            arm: self._build_self_pairs(arm) for arm in ("L", "R")
        }
        self._cam_gids: dict[str, list[int]] = {
            arm: self._find_cam_gids(arm) for arm in ("L", "R")
        }
        self._q_hi: dict[str, np.ndarray] = {
            "L": np.array(
                [2.052, -1.390, 0.543, -1.009, -2.609, -0.420, -1.117], dtype=np.float64
            ),
            "R": np.array(
                [-2.055, -1.391, -0.540, -1.007, 2.611, 0.420, -1.117], dtype=np.float64
            ),
        }

    # ------------------------------------------------------------ Low-level guards & kinematics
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
        distal, other = [], []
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

    def _cam_flex_clr(self, d: mujoco.MjData, arm: str, verts: np.ndarray) -> float:
        if verts.size == 0:
            return 1.0
        m = self.env.model
        best = 1.0
        for cg in self._cam_gids[arm]:
            p_c = d.geom_xpos[cg]
            rc = float(m.geom_rbound[cg])
            dd = verts - p_c[None, :]
            dmin = float(np.sqrt(np.min(np.einsum("ij,ij->i", dd, dd)))) - (rc + 0.008)
            if dmin < best:
                best = dmin
        return best

    def _cam_flex_clr_exact(
        self, d: mujoco.MjData, arm: str, verts: np.ndarray
    ) -> float:
        """Exact convex-hull half-space clearance (m) from wrist camera/bracket to flex vertices."""
        if verts.size == 0:
            return 1.0
        hull_data = getattr(self.env, "_cam_hull_data", None)
        if not hull_data:
            return self._cam_flex_clr(d, arm, verts)
        m = self.env.model
        pos_y_r = float(m.flex_radius[self.env.task.flex_id["pos_y"]])
        best = 1.0
        for cg in self._cam_gids[arm]:
            hd = hull_data.get(cg)
            if hd is None:
                continue
            p_c = d.geom_xpos[cg]
            rc = float(m.geom_rbound[cg])
            diff = verts - p_c[None, :]
            d2 = np.einsum("ij,ij->i", diff, diff)
            bound = rc + pos_y_r + best
            near = np.flatnonzero(d2 < bound * bound)
            if near.size == 0:
                continue
            r_c = d.geom_xmat[cg].reshape(3, 3)
            v_loc = diff[near] @ r_c
            signed_lb = (
                np.max(v_loc @ hd["normals"].T + hd["offsets"][None, :], axis=1)
                - pos_y_r
            )
            dmin = float(np.min(signed_lb))
            if dmin < best:
                best = dmin
        return best

    def _hand_flex_min_dist(self, arm: str) -> float:
        verts = self.env.task.flex_vertices_world("pos_y")
        if verts.size == 0:
            return 1.0
        geoms_a = self.ik.hand_all_geoms[arm]
        r_a = self.ik._r_hand_all[arm]
        pos_a = self.env.data.geom_xpos[geoms_a]
        diff = pos_a[:, None, :] - verts[None, :, :]
        cdist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        return float(np.min(np.min(cdist, axis=1) - (r_a + 0.007)))

    def _ext_force_world(self, arm: str) -> np.ndarray:
        ft = self.env.read_canonical_ft_wrench(arm)
        r_ft = self.env.data.site_xmat[self.env.ft_site_id[arm]].reshape(3, 3)
        return r_ft @ ft[:3]

    def _fk_tcp_at(self, arm: str, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d_sc = self.ik._scratch
        d_sc.qpos[:] = self.env.data.qpos
        d_sc.qpos[self.ik.arm_qpos_idx[arm]] = q_arm
        mujoco.mj_kinematics(self.env.model, d_sc)
        sid = self.env.tcp_site_id[arm]
        return d_sc.site_xpos[sid].copy(), d_sc.site_xmat[sid].reshape(3, 3).copy()

    def _clip_dq(
        self, q_from: np.ndarray, q_to: np.ndarray, scale: float = 1.0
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

    def _table_clr(self, d: mujoco.MjData, arm: str) -> float:
        _, det, *_ = self.ik.clearance_breakdown(d, arm, allow_tank_contact=True)
        return float(det["d_table"])

    def _update_compliant_z(self, z_hold: float, z_ref: float, fw_z: float) -> float:
        """Tethered compliant z_hold relieving vertical pry forces to keep tank tilt near zero."""
        dz = -float(np.clip(self.cfg.z_comp_gain * fw_z, -0.0018, 0.0018))
        dz += self.cfg.z_tether_gain * (z_ref - z_hold)
        return float(
            np.clip(
                z_hold + dz,
                max(self._th + 0.096, z_ref - 0.016),
                min(self._th + 0.228, z_ref + 0.016),
            )
        )

    def _step_ik_level_z(
        self,
        arm: str,
        q_arm: np.ndarray,
        v_xy: np.ndarray,
        z_hold: float,
        rot_target: np.ndarray | None,
        *,
        lock_yaw: bool = False,
        rot_gain: float = 1.6,
        rot_weight: float = 0.18,
        max_dq_rad: float = 0.036,
        min_self_clr: float = 0.020,
        safe_margin: float = 0.018,
        min_table_clr_m: float = 0.014,
        verts_sub: np.ndarray | None = None,
        min_cam_clr_m: float = 0.012,
        z_ceil: float | None = None,
        z_floor_live: float | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """Anti-windup differential IK anchored to live q_act with level-Z, table, and camera guards."""
        q_act = self.env.get_arm_qpos(arm)
        q_base = q_act + np.clip(q_arm - q_act, -0.115, 0.115)
        p_cmd, r_cmd = self._fk_tcp_at(arm, q_base)
        p_live, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
        d_tbl_live = self._table_clr(self.env.data, arm)

        vz = float(np.clip(5.0 * (z_hold - float(p_cmd[2])), -0.18, 0.24))
        if z_ceil is not None and float(p_live[2]) > z_ceil:
            vz = min(
                vz, float(np.clip(6.0 * (z_ceil - float(p_live[2])), -0.22, -0.02))
            )
        if z_floor_live is not None and float(p_live[2]) < z_floor_live:
            vz = max(
                vz,
                float(np.clip(6.5 * (z_floor_live - float(p_live[2])), 0.02, 0.20)),
            )
        if d_tbl_live < min_table_clr_m:
            vz = max(vz, 0.12)
        elif d_tbl_live < min_table_clr_m + 0.006 and vz < 0.0:
            vz = 0.02

        v = np.array([float(v_xy[0]), float(v_xy[1]), vz], dtype=np.float64)
        if rot_target is not None:
            rv = rotmat_to_rotvec(rot_target @ r_cmd.T)
            if lock_yaw:
                rv[2] = 0.0
            else:
                rv[2] = float(np.clip(rv[2], -0.32, 0.32))
            w_cmd: np.ndarray | None = rot_gain * rv
        else:
            w_cmd = None

        q_nxt = self.ik.step_differential_ik(
            arm,
            v,
            w_cmd,
            site_kind="tcp",
            dt=0.02,
            max_dq_rad=max_dq_rad,
            check_clearance=True,
            allow_tank_contact=False,
            q_cur=q_base,
            rot_weight=rot_weight,
            safe_margin=safe_margin,
        )
        q_nxt = self._clip_dq(q_base, q_nxt)
        p_nxt, _ = self._fk_tcp_at(arm, q_nxt)
        cam_clr = (
            self._cam_flex_clr_exact(self.ik._scratch, arm, verts_sub)
            if verts_sub is not None
            else 1.0
        )

        v_xy_norm2 = float(v_xy[0] * v_xy[0] + v_xy[1] * v_xy[1])
        if w_cmd is not None and v_xy_norm2 > 1e-4:
            v_act_xy = (p_nxt[:2] - p_cmd[:2]) / 0.02
            if float(np.dot(v_act_xy, v_xy[:2])) < 0.25 * v_xy_norm2:
                q_lin = self.ik.step_differential_ik(
                    arm,
                    v,
                    None,
                    site_kind="tcp",
                    dt=0.02,
                    max_dq_rad=max_dq_rad,
                    check_clearance=True,
                    allow_tank_contact=False,
                    q_cur=q_base,
                    rot_weight=0.0,
                    safe_margin=safe_margin,
                )
                q_lin = self._clip_dq(q_base, q_lin)
                p_lin, _ = self._fk_tcp_at(arm, q_lin)
                cam_lin = (
                    self._cam_flex_clr_exact(self.ik._scratch, arm, verts_sub)
                    if verts_sub is not None
                    else 1.0
                )
                v_lin_xy = (p_lin[:2] - p_cmd[:2]) / 0.02
                if float(np.dot(v_lin_xy, v_xy[:2])) > float(
                    np.dot(v_act_xy, v_xy[:2])
                ) and cam_lin >= min(min_cam_clr_m, cam_clr):
                    q_nxt, p_nxt, cam_clr = q_lin, p_lin, cam_lin

        if verts_sub is not None and cam_clr < min_cam_clr_m:
            zy_cur = math.degrees(math.atan2(float(r_cmd[1, 2]), float(r_cmd[0, 2])))
            rot_cam = _rot_outward_c2b(arm, zy_cur, pitch_deg=5.0, cam_up_deg=44.0)
            rv_cam = rotmat_to_rotvec(rot_cam @ r_cmd.T)
            v_cam = np.array(
                [0.65 * float(v_xy[0]), 0.65 * float(v_xy[1]), max(vz, 0.03)],
                dtype=np.float64,
            )
            q_cam = self.ik.step_differential_ik(
                arm,
                v_cam,
                2.2 * rv_cam,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=max_dq_rad,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_base,
                rot_weight=0.42,
                safe_margin=safe_margin,
            )
            q_cam = self._clip_dq(q_base, q_cam)
            p_cam, _ = self._fk_tcp_at(arm, q_cam)
            cam_try = self._cam_flex_clr_exact(self.ik._scratch, arm, verts_sub)
            if cam_try > cam_clr + 1e-4:
                q_nxt, p_nxt, cam_clr = q_cam, p_cam, cam_try

        z_floor = max(self._th + 0.096, z_hold - 0.010)
        if float(p_nxt[2]) < z_floor:
            v_fix = np.array(
                [0.45 * float(v_xy[0]), 0.45 * float(v_xy[1]), max(vz, 0.24)],
                dtype=np.float64,
            )
            q_fix = self.ik.step_differential_ik(
                arm,
                v_fix,
                0.5 * w_cmd if w_cmd is not None else None,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=max_dq_rad,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_base,
                rot_weight=0.08,
                safe_margin=safe_margin,
            )
            q_fix = self._clip_dq(q_base, q_fix)
            p_fix, _ = self._fk_tcp_at(arm, q_fix)
            if float(p_fix[2]) > float(p_nxt[2]):
                q_nxt, p_nxt = q_fix, p_fix

        self._fk_tcp_at(arm, q_nxt)
        d_tbl_nxt = self._table_clr(self.ik._scratch, arm)
        if d_tbl_nxt < min_table_clr_m:
            v_up = np.array(
                [0.4 * float(v_xy[0]), 0.4 * float(v_xy[1]), max(vz, 0.16)],
                dtype=np.float64,
            )
            q_up = self.ik.step_differential_ik(
                arm,
                v_up,
                w_cmd,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=max_dq_rad,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_base,
                rot_weight=rot_weight,
                safe_margin=safe_margin,
            )
            q_up = self._clip_dq(q_base, q_up)
            self._fk_tcp_at(arm, q_up)
            if self._table_clr(self.ik._scratch, arm) > d_tbl_nxt:
                q_nxt = q_up

        self._fk_tcp_at(arm, q_nxt)
        sc = self._self_clr(self.ik._scratch, arm)
        if sc < min_self_clr:
            v2 = np.array(
                [max(float(v[0]), 0.12), float(v[1]), max(vz, 0.01)], dtype=np.float64
            )
            q_try = self.ik.step_differential_ik(
                arm,
                v2,
                w_cmd,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.032,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_base,
                rot_weight=rot_weight,
                safe_margin=safe_margin + 0.005,
            )
            q_try = self._clip_dq(q_base, q_try)
            self._fk_tcp_at(arm, q_try)
            sc_try = self._self_clr(self.ik._scratch, arm)
            if sc_try >= sc:
                q_nxt, sc = q_try, sc_try
            else:
                q_nxt = q_base
        if verts_sub is not None:
            self._fk_tcp_at(arm, q_nxt)
            cam_clr = self._cam_flex_clr_exact(self.ik._scratch, arm, verts_sub)
        return q_nxt, sc, cam_clr

    def _segment_min_self_clr(
        self, arm: str, q_a: np.ndarray, q_b: np.ndarray, n: int = 11
    ) -> float:
        """Minimum kinematic self-clearance (m) sampled along the joint segment ``q_a -> q_b``."""
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx[arm]
        best = 1.0
        for al in np.linspace(0.08, 0.92, n):
            d_sc.qpos[:] = self.env.data.qpos
            d_sc.qpos[qadr] = (1.0 - float(al)) * q_a + float(al) * q_b
            mujoco.mj_kinematics(self.env.model, d_sc)
            best = min(best, self._self_clr(d_sc, arm))
        return best

    def _smooth_joint_move(
        self,
        arm: str,
        q_start: np.ndarray,
        q_end: np.ndarray,
        q_other: np.ndarray,
        open_frac: float,
        phase: SkillPhase,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_step_rad: float = 0.044,
        other_open: float = 1.0,
        min_self_clr: float | None = None,
        wri_step_rad: float = 0.072,
    ) -> np.ndarray:
        other = "R" if arm == "L" else "L"
        delta = q_end - q_start
        prox_floor = 0.032 if min_self_clr is not None else 0.040
        n_prox = float(np.max(np.abs(delta[:4]))) / max(max_step_rad, prox_floor)
        n_wri = float(np.max(np.abs(delta[4:]))) / wri_step_rad
        n_st = max(14, int(math.ceil(1.35 * max(n_prox, n_wri))))
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx[arm]
        lo, hi = self.ik.arm_limits[arm]
        q_cur = q_start.copy()
        for k in range(1, n_st + 1):
            t = k / float(n_st)
            s5 = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
            q_cur = q_start + delta * s5
            if min_self_clr is not None:
                d_sc.qpos[:] = self.env.data.qpos
                d_sc.qpos[qadr] = q_cur
                mujoco.mj_kinematics(self.env.model, d_sc)
                sc0 = self._self_clr(d_sc, arm)
                if sc0 < min_self_clr:
                    for _ in range(8):
                        best_q = q_cur
                        best_sc = sc0
                        for j in (0, 1, 2, 3):
                            for sgn in (-0.035, 0.035):
                                qt = q_cur.copy()
                                qt[j] = float(
                                    np.clip(qt[j] + sgn, lo[j] + 0.04, hi[j] - 0.04)
                                )
                                d_sc.qpos[:] = self.env.data.qpos
                                d_sc.qpos[qadr] = qt
                                mujoco.mj_kinematics(self.env.model, d_sc)
                                sc_t = self._self_clr(d_sc, arm)
                                if (
                                    sc_t > best_sc + 1e-4
                                    and self.ik.min_clearance(
                                        d_sc, arm, allow_tank_contact=False
                                    )
                                    >= 0.018
                                ):
                                    best_sc = sc_t
                                    best_q = qt
                        if best_sc <= sc0 + 1e-4:
                            break
                        q_cur = best_q
                        sc0 = best_sc
                        if sc0 >= min_self_clr:
                            break
            self.env.command_arm(arm, q_cur)
            self.env.command_arm(other, q_other)
            self.env.command_gripper(arm, open_frac)
            self.env.command_gripper(other, other_open)
            step_cb(phase)
        return q_cur

    def _move_cartesian_hold(
        self,
        arm: str,
        p_target: np.ndarray,
        rot_target: np.ndarray,
        q_init: np.ndarray,
        q_other: np.ndarray,
        open_frac: float,
        phase: SkillPhase,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_speed_mps: float = 0.16,
        pos_tol_m: float = 0.007,
        rot_tol_rad: float = 0.15,
        max_steps: int = 48,
        safe_margin: float = 0.014,
        stop_on_force_n: float | None = 22.0,
        hold_contact: bool = True,
        min_table_clr_m: float | None = 0.014,
        min_cam_clr_m: float | None = None,
    ) -> np.ndarray:
        """Clearance-guarded Cartesian slide with ``hold_contact=True`` and strict table floor."""
        other = "R" if arm == "L" else "L"
        site_id = self.env.tcp_site_id[arm]
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx[arm]
        q_cmd = q_init.copy()
        tgt_p = np.asarray(p_target, dtype=np.float64)
        err_int = np.zeros(3, dtype=np.float64)
        verts_sub = (
            self.env.task.flex_vertices_world("pos_y")[::2]
            if min_cam_clr_m is not None
            else None
        )

        for step_i in range(max_steps):
            if min_cam_clr_m is not None and step_i % 2 == 0:
                verts_sub = self.env.task.flex_vertices_world("pos_y")[::2]
            d_sc.qpos[:] = self.env.data.qpos
            d_sc.qpos[qadr] = q_cmd
            mujoco.mj_kinematics(self.env.model, d_sc)
            p_ref = d_sc.site_xpos[site_id].copy()
            r_ref = d_sc.site_xmat[site_id].reshape(3, 3).copy()
            d_tbl_prev = (
                self._table_clr(d_sc, arm) if min_table_clr_m is not None else 1.0
            )

            p_live, r_live = self.env.get_site_pose(site_id)
            dp_live = float(np.linalg.norm(tgt_p - p_live))
            dr_live = float(np.linalg.norm(rotmat_to_rotvec(rot_target @ r_live.T)))
            if dp_live <= pos_tol_m and dr_live <= rot_tol_rad:
                break

            if dp_live < 0.045 and float(np.linalg.norm(tgt_p - p_ref)) < 0.040:
                step_trim = np.clip(tgt_p - p_live, -0.008, 0.008)
                if min_table_clr_m is not None and float(step_trim[2]) < 0.0:
                    step_trim[2] = 0.0
                err_int = np.clip(err_int + 0.16 * step_trim, -0.012, 0.012)
                if min_table_clr_m is not None and float(err_int[2]) < 0.0:
                    err_int[2] = 0.0
            err_p = (tgt_p + err_int) - p_ref
            dp = float(np.linalg.norm(err_p))
            v_cmd = (
                (err_p / dp) * min(max_speed_mps, 5.8 * dp)
                if dp > 1e-3
                else np.zeros(3, dtype=np.float64)
            )
            if min_table_clr_m is not None:
                d_tbl_live = self._table_clr(self.env.data, arm)
                if d_tbl_live < min_table_clr_m:
                    v_cmd[2] = max(float(v_cmd[2]), 0.14)
                elif d_tbl_live < min_table_clr_m + 0.008 and float(v_cmd[2]) < 0.0:
                    v_cmd[2] = 0.04
            rv = rotmat_to_rotvec(rot_target @ r_ref.T)
            dr = float(np.linalg.norm(rv))
            w_cmd = (rv / dr) * min(1.5, 2.8 * dr) if dr > 5e-3 else None

            q_next = self.ik.step_differential_ik(
                arm,
                v_cmd,
                w_cmd,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.038,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_cmd,
                rot_weight=0.24,
                safe_margin=safe_margin,
            )
            q_next = self._clip_dq(q_cmd, q_next)
            if min_table_clr_m is not None:
                self._fk_tcp_at(arm, q_next)
                d_tbl_nxt = self._table_clr(self.ik._scratch, arm)
                if d_tbl_nxt < min_table_clr_m and d_tbl_nxt < d_tbl_prev:
                    v_up = v_cmd.copy()
                    v_up[2] = max(float(v_up[2]), 0.14)
                    q_up = self.ik.step_differential_ik(
                        arm,
                        v_up,
                        w_cmd,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.038,
                        check_clearance=True,
                        allow_tank_contact=False,
                        q_cur=q_cmd,
                        rot_weight=0.20,
                        safe_margin=safe_margin,
                    )
                    q_up = self._clip_dq(q_cmd, q_up)
                    self._fk_tcp_at(arm, q_up)
                    if self._table_clr(self.ik._scratch, arm) >= min(
                        d_tbl_prev, min_table_clr_m
                    ):
                        q_next = q_up
                    else:
                        q_next = q_cmd
            if not hold_contact:
                self._fk_tcp_at(arm, q_next)
                sc_m = self._self_clr(self.ik._scratch, arm)
                if sc_m < 0.026:
                    y_out = 0.18 if arm == "L" else -0.18
                    v_def = np.array(
                        [max(float(v_cmd[0]), 0.10), y_out, min(float(v_cmd[2]), 0.04)],
                        dtype=np.float64,
                    )
                    q_def = self.ik.step_differential_ik(
                        arm,
                        v_def,
                        None,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.038,
                        check_clearance=True,
                        allow_tank_contact=False,
                        q_cur=q_cmd,
                        rot_weight=0.0,
                        safe_margin=safe_margin,
                    )
                    q_def = self._clip_dq(q_cmd, q_def)
                    self._fk_tcp_at(arm, q_def)
                    if self._self_clr(self.ik._scratch, arm) > sc_m:
                        q_next = q_def
            if min_cam_clr_m is not None and verts_sub is not None:
                sc_prev = self._self_clr(d_sc, arm)
                self._fk_tcp_at(arm, q_next)
                cam_nxt = self._cam_flex_clr_exact(self.ik._scratch, arm, verts_sub)
                sc_nxt = self._self_clr(self.ik._scratch, arm)
                if cam_nxt < min_cam_clr_m:
                    v_sky = np.array(
                        [
                            0.55 * float(v_cmd[0]),
                            0.55 * float(v_cmd[1]),
                            max(float(v_cmd[2]), 0.16),
                        ],
                        dtype=np.float64,
                    )
                    q_sky = self.ik.step_differential_ik(
                        arm,
                        v_sky,
                        w_cmd,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.038,
                        check_clearance=True,
                        allow_tank_contact=False,
                        q_cur=q_cmd,
                        rot_weight=0.20,
                        safe_margin=safe_margin,
                    )
                    q_sky = self._clip_dq(q_cmd, q_sky)
                    self._fk_tcp_at(arm, q_sky)
                    if self._cam_flex_clr_exact(
                        self.ik._scratch, arm, verts_sub
                    ) > cam_nxt and self._self_clr(self.ik._scratch, arm) >= min(
                        sc_prev, 0.022
                    ):
                        q_next = q_sky
                    else:
                        q_next = q_cmd
                elif sc_nxt < 0.024 and sc_nxt < sc_prev:
                    y_out = 0.18 if arm == "L" else -0.18
                    v_def = np.array(
                        [
                            max(float(v_cmd[0]), 0.10),
                            y_out,
                            max(float(v_cmd[2]), 0.12),
                        ],
                        dtype=np.float64,
                    )
                    q_def = self.ik.step_differential_ik(
                        arm,
                        v_def,
                        None,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.036,
                        check_clearance=True,
                        allow_tank_contact=False,
                        q_cur=q_cmd,
                        rot_weight=0.0,
                        safe_margin=safe_margin,
                    )
                    q_def = self._clip_dq(q_cmd, q_def)
                    self._fk_tcp_at(arm, q_def)
                    if self._self_clr(self.ik._scratch, arm) > sc_nxt:
                        q_next = q_def
                    else:
                        q_next = q_cmd
            q_cmd = q_next
            self.env.command_arm(arm, q_cmd, hold_contact=hold_contact)
            self.env.command_arm(other, q_other)
            self.env.command_gripper(arm, open_frac)
            self.env.command_gripper(other, 1.0)
            step_cb(phase)

            if stop_on_force_n is not None:
                if float(np.linalg.norm(self._ext_force_world(arm))) >= stop_on_force_n:
                    break
        return q_cmd

    # ------------------------------------------------------------ Stage 0 / Stage 1 (L arm)
    def _acquire_l_stage0_clamp(
        self,
        cand_cols: tuple[int, ...],
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_retries: int = 2,
    ) -> tuple[bool, int, float, float, np.ndarray]:
        """Acquire flat-jaw ``side_x`` straddle on gold columns for yaw < +18 deg."""
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx["L"]
        th = self._th
        dz_corr = 0.0

        for attempt in range(max_retries + 1):
            verts = self.env.task.flex_vertices_world("pos_y").reshape(
                self._nv, self._nu, 3
            )
            verts_sub = verts.reshape(-1, 3)[::2]
            cols_try = list(cand_cols)
            if 4 in cols_try and 5 in cols_try:
                p_sh = self.env.data.body("L_shoulder_pitch_link").xpos
                if float(np.linalg.norm(verts[self._nv - 1, 5] - p_sh)) > 0.855:
                    cols_try.remove(4)
                    cols_try.insert(0, 4)
            best = None
            for c_rank, col in enumerate(cols_try):
                p_lip = verts[self._nv - 1, col].copy()
                p_r5 = verts[self._nv - 2, col].copy()
                p_r4 = verts[self._nv - 3, col].copy()
                if float(p_lip[2]) - th < 0.050:
                    continue
                for cu_rank, cu in enumerate((22.0, 26.0)):
                    for zy in (-10.0, -2.0, -18.0, 6.0):
                        rot = _rot_outward_c2b("L", zy, pitch_deg=5.0, cam_up_deg=cu)
                        x_ax, z_ax = rot[:, 0], rot[:, 2]
                        p_bite = 0.48 * p_r5 + 0.52 * p_r4
                        p_bite[2] = max(
                            float(0.42 * p_lip[2] + 0.58 * p_r5[2]) + dz_corr,
                            th + 0.102,
                        )
                        pre_z_shift = -0.050 if float(p_lip[0]) >= 0.72 else 0.0
                        p_pre = p_lip + 0.072 * x_ax + pre_z_shift * z_ax
                        p_pre[2] = max(float(p_lip[2]) + dz_corr, th + 0.104)
                        p_hi = p_pre.copy()
                        p_hi[2] = max(float(p_pre[2]) + 0.095, th + 0.235)

                        q_seed = self.ik._best_wrist_seed(
                            "L", rot, "tcp", use_scratch_qpos=False
                        )
                        lo_l, hi_l = self.ik.arm_limits["L"]
                        best_sb = None
                        best_sb_sc = -1e9
                        for q_init_try, reseed_flag in (
                            (q_seed, True),
                            (self._q_hi["L"], False),
                        ):
                            sb_c = self.ik.solve_arm_ik(
                                "L",
                                p_bite,
                                rot,
                                site_kind="tcp",
                                q_init=q_init_try,
                                rot_weight=0.34,
                                max_iters=36,
                                pos_tol_m=0.008,
                                check_clearance=True,
                                allow_tank_contact=False,
                                safe_margin=0.014,
                                allow_reseed=reseed_flag,
                            )
                            if sb_c.pos_err_m > 0.014 or sb_c.min_clearance_m < 0.012:
                                continue
                            jlim_m = float(
                                min(np.min(sb_c.q - lo_l), np.min(hi_l - sb_c.q))
                            )
                            sc_c = (
                                sb_c.min_clearance_m
                                - 2.5 * sb_c.pos_err_m
                                + 0.04 * min(jlim_m, 0.45)
                                - (0.045 if float(sb_c.q[1]) > -0.20 else 0.0)
                                - (0.030 if abs(float(sb_c.q[6])) > 1.65 else 0.0)
                            )
                            if sc_c > best_sb_sc:
                                best_sb_sc = sc_c
                                best_sb = sb_c
                        if best_sb is None:
                            continue
                        sb = best_sb
                        sp_ = self.ik.solve_arm_ik(
                            "L",
                            p_pre,
                            rot,
                            site_kind="tcp",
                            q_init=sb.q,
                            rot_weight=0.34,
                            max_iters=24,
                            pos_tol_m=0.008,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.014,
                            allow_reseed=False,
                        )
                        if sp_.pos_err_m > 0.014 or sp_.min_clearance_m < 0.012:
                            continue
                        sh = self.ik.solve_arm_ik(
                            "L",
                            p_hi,
                            rot,
                            site_kind="tcp",
                            q_init=sp_.q,
                            rot_weight=0.34,
                            max_iters=24,
                            pos_tol_m=0.010,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.015,
                            allow_reseed=False,
                        )
                        d_sc.qpos[:] = self.env.data.qpos
                        d_sc.qpos[qadr] = sb.q
                        mujoco.mj_kinematics(self.env.model, d_sc)
                        scb = self._self_clr(d_sc, "L")
                        cfb = self._cam_flex_clr(d_sc, "L", verts_sub)
                        tbb = self._table_clr(d_sc, "L")
                        d_sc.qpos[qadr] = sp_.q
                        mujoco.mj_kinematics(self.env.model, d_sc)
                        scp = self._self_clr(d_sc, "L")
                        cfp = self._cam_flex_clr(d_sc, "L", verts_sub)
                        tbp = self._table_clr(d_sc, "L")
                        min_c = min(
                            sb.min_clearance_m,
                            sp_.min_clearance_m,
                            sh.min_clearance_m,
                            scb,
                            scp,
                        )
                        min_cf = min(cfb, cfp)
                        if min_c < 0.014 or min_cf < 0.010 or min(tbb, tbp) < 0.014:
                            continue
                        max_e = max(sb.pos_err_m, sp_.pos_err_m)
                        jlim_pen = (0.040 if float(sb.q[1]) > -0.20 else 0.0) + (
                            0.025 if abs(float(sb.q[6])) > 1.65 else 0.0
                        )
                        score = (
                            min_c
                            + 0.55 * min(min_cf, 0.06)
                            - 3.5 * max_e
                            - 0.04 * c_rank
                            - 0.008 * cu_rank
                            - jlim_pen
                        )
                        if max_e <= 0.008 and min_c >= 0.018 and jlim_pen == 0.0:
                            score += 1.0
                        if best is None or score > best[0]:
                            best = (score, col, zy, cu, rot, sh.q.copy(), p_hi.copy())
                    if best is not None and cu_rank == 0 and best[0] >= 1.02:
                        break
                if best is not None and c_rank == 0 and best[0] >= 1.02:
                    break

            if best is None:
                return False, -1, -10.0, 22.0, q_L

            _, col, zy, cu, rot, q_hi, p_hi_tgt = best
            ph = SkillPhase.APPROACH if attempt == 0 else SkillPhase.RECOVERY
            if attempt == 0:
                q_mid = 0.5 * (q_L + q_hi)
                self._fk_tcp_at("L", q_mid)
                mid_clr = self.ik.min_clearance(
                    self.ik._scratch, "L", allow_tank_contact=False
                )
                mid_sc = self._self_clr(self.ik._scratch, "L")
                p_now, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                if (
                    float(self.env.data.time) > 1.0
                    and float(p_now[2]) >= th + 0.34
                    and (mid_clr < 0.022 or mid_sc < 0.022)
                ):
                    p_hi_safe = p_hi_tgt.copy()
                    p_hi_safe[0] = max(float(p_hi_safe[0]), 0.24)
                    p_hi_safe[2] = max(float(p_hi_safe[2]), th + 0.36)
                    q_L = self._move_cartesian_hold(
                        "L",
                        p_hi_safe,
                        rot,
                        q_L,
                        q_R,
                        1.0,
                        ph,
                        step_cb,
                        max_speed_mps=0.30,
                        pos_tol_m=0.020,
                        rot_tol_rad=0.22,
                        max_steps=44,
                        safe_margin=0.020,
                        stop_on_force_n=None,
                        hold_contact=False,
                    )
                else:
                    q_L = self._smooth_joint_move(
                        "L", q_L, q_hi, q_R, 1.0, ph, step_cb, max_step_rad=0.044
                    )

            verts = self.env.task.flex_vertices_world("pos_y").reshape(
                self._nv, self._nu, 3
            )
            p_lip, p_r5, p_r4 = (
                verts[self._nv - 1, col],
                verts[self._nv - 2, col],
                verts[self._nv - 3, col],
            )
            pre_z_shift = -0.050 if float(p_lip[0]) >= 0.72 else 0.0
            p_pre = p_lip + 0.072 * rot[:, 0] + pre_z_shift * rot[:, 2]
            p_pre[2] = max(float(p_lip[2]) + dz_corr, th + 0.106)
            q_L = _move_cartesian_guarded(
                self.env,
                self.ik,
                "L",
                p_pre,
                rot,
                "tcp",
                1.0,
                ph,
                step_cb,
                max_speed_mps=0.24,
                pos_tol_m=0.006,
                rot_tol_rad=0.14,
                max_steps=44,
                max_dq_rad=0.038,
                allow_tank_contact=False,
                safe_margin=0.018,
                hold_other_arm_q=q_R,
                q_init=q_L,
                min_table_clr_m=0.018,
            )

            verts = self.env.task.flex_vertices_world("pos_y").reshape(
                self._nv, self._nu, 3
            )
            p_lip, p_r5, p_r4 = (
                verts[self._nv - 1, col],
                verts[self._nv - 2, col],
                verts[self._nv - 3, col],
            )
            p_bite = 0.48 * p_r5 + 0.52 * p_r4
            p_bite[2] = max(
                float(0.42 * p_lip[2] + 0.58 * p_r5[2]) + dz_corr, th + 0.104
            )
            q_L = self._move_cartesian_hold(
                "L",
                p_bite,
                rot,
                q_L,
                q_R,
                1.0,
                SkillPhase.CLAMP,
                step_cb,
                max_speed_mps=0.15,
                pos_tol_m=0.007,
                max_steps=56,
                safe_margin=0.018,
                stop_on_force_n=22.0,
                hold_contact=True,
                min_table_clr_m=0.015,
            )

            p_cl0, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
            z_clamp_cap = min(
                float(p_cl0[2]) + 0.006,
                max(float(p_lip[2]), float(p_r5[2])) + 0.004,
            )
            for k in range(34):
                p_cl_live, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                if float(p_cl_live[2]) > z_clamp_cap:
                    vz_damp = float(
                        np.clip(7.0 * (z_clamp_cap - float(p_cl_live[2])), -0.18, 0.0)
                    )
                    q_dn = self.ik.step_differential_ik(
                        "L",
                        np.array([0.0, 0.0, vz_damp], dtype=np.float64),
                        None,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.025,
                        check_clearance=True,
                        allow_tank_contact=False,
                        q_cur=q_L,
                        rot_weight=0.0,
                        safe_margin=0.016,
                    )
                    q_dn = self._clip_dq(q_L, q_dn, scale=0.7)
                    self._fk_tcp_at("L", q_dn)
                    if self._table_clr(self.ik._scratch, "L") >= 0.015:
                        q_L = q_dn
                self.env.command_arm("L", q_L, hold_contact=True)
                self.env.command_arm("R", q_R)
                self.env.command_gripper("L", 0.0)
                self.env.command_gripper("R", 1.0)
                step_cb(SkillPhase.CLAMP)
                jaw = self.env.get_jaw_straddle("L", "pos_y")
                open_l = float(self.env.read_gripper_open_frac()[0])
                if (
                    k >= 16
                    and open_l <= 0.52
                    and jaw["straddled"]
                    and jaw["total_force_n"] >= 145.0
                ):
                    break

            jaw = self.env.get_jaw_straddle("L", "pos_y")
            if jaw["straddled"] and jaw["total_force_n"] >= 85.0:
                return True, col, zy, cu, q_L

            for k in range(44):
                self.env.command_arm("L", q_L, hold_contact=True)
                self.env.command_arm("R", q_R)
                self.env.command_gripper("L", 1.0)
                self.env.command_gripper("R", 1.0)
                step_cb(SkillPhase.RECOVERY)
                if (
                    k >= 16
                    and float(self.env.read_gripper_open_frac()[0]) >= 0.98
                    and self.env.get_jaw_straddle("L", "pos_y")["total_force_n"] < 0.2
                ):
                    break
            for _ in range(2):
                self.env.command_arm("L", q_L, hold_contact=True)
                self.env.command_arm("R", q_R)
                self.env.command_gripper("L", 1.0)
                self.env.command_gripper("R", 1.0)
                step_cb(SkillPhase.RECOVERY)
            pc, rc = self.env.get_site_pose(self.env.tcp_site_id["L"])
            x_h = _normalize(np.array([float(rc[0, 0]), float(rc[1, 0]), 0.0]))
            z_h = _normalize(np.array([float(rc[0, 2]), float(rc[1, 2]), 0.0]))
            pout = pc + 0.105 * _normalize(0.78 * x_h - 0.62 * z_h)
            pout[2] = float(pc[2])
            q_L = self._move_cartesian_hold(
                "L",
                pout,
                rc,
                q_L,
                q_R,
                1.0,
                SkillPhase.RECOVERY,
                step_cb,
                max_speed_mps=0.20,
                pos_tol_m=0.012,
                max_steps=30,
                safe_margin=0.018,
                stop_on_force_n=40.0,
                hold_contact=True,
                min_table_clr_m=0.015,
            )
            if attempt < max_retries:
                n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
                if n1 > 0 and n2 == 0:
                    dz_corr = max(-0.012, dz_corr - 0.008)
                elif n2 > 0 and n1 == 0:
                    dz_corr = min(0.020, dz_corr + 0.008)
                else:
                    dz_corr = float(np.clip(dz_corr - 0.006, -0.012, 0.020))
            else:
                pc2, rc2 = self.env.get_site_pose(self.env.tcp_site_id["L"])
                p_up = np.array(
                    [float(pc2[0]), float(pc2[1]), th + 0.46], dtype=np.float64
                )
                q_L = self._move_cartesian_hold(
                    "L",
                    p_up,
                    rc2,
                    q_L,
                    q_R,
                    1.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_speed_mps=0.28,
                    pos_tol_m=0.025,
                    max_steps=34,
                    safe_margin=0.022,
                    stop_on_force_n=None,
                    hold_contact=False,
                )

        return False, -1, -10.0, 28.0, q_L

    def _acquire_l_live_lipz(
        self,
        cand_cols: tuple[int, ...],
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_retries: int = 2,
        deep_debounce: bool = False,
        fast_entry: bool = False,
    ) -> tuple[bool, int, float, float, np.ndarray]:
        """Two-stage live-lip-Z closed-loop ``side_x`` L clamp for positive-yaw and NW poses.

        When ``deep_debounce`` is True, drives deeper toward row 4 with a 2-tick force debounce
        and tank-displacement cap so transient lip brush contacts do not abort insertion early.
        """
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx["L"]
        th = self._th
        dz_corr = 0.0
        failed_cols: set[int] = set()

        for attempt in range(max_retries + 1):
            verts = self.env.task.flex_vertices_world("pos_y").reshape(
                self._nv, self._nu, 3
            )
            verts_sub = verts.reshape(-1, 3)[::2]
            cols_order = [c for c in cand_cols if c not in failed_cols] + [
                c for c in cand_cols if c in failed_cols
            ]
            best = None
            for c_rank, col in enumerate(cols_order):
                p_lip = verts[self._nv - 1, col].copy()
                p_r5 = verts[self._nv - 2, col].copy()
                p_r4 = verts[self._nv - 3, col].copy()
                if float(p_lip[2]) - th < 0.050:
                    continue
                cu_order = (28.0, 22.0) if col == 4 else (22.0, 28.0)
                for cu_rank, cu in enumerate(cu_order):
                    for zy in (-10.0, -18.0, -2.0, 6.0, -26.0):
                        rot = _rot_outward_c2b("L", zy, pitch_deg=5.0, cam_up_deg=cu)
                        x_ax, z_ax = rot[:, 0], rot[:, 2]
                        if deep_debounce:
                            p_bite = 0.05 * p_lip + 0.55 * p_r5 + 0.40 * p_r4
                            p_bite[2] = max(
                                float(0.35 * p_lip[2] + 0.65 * p_r5[2]) + dz_corr,
                                th + 0.102,
                            )
                        else:
                            p_bite = 0.25 * p_lip + 0.55 * p_r5 + 0.20 * p_r4
                            p_bite[2] = max(
                                float(0.50 * p_lip[2] + 0.50 * p_r5[2]) + dz_corr,
                                th + 0.102,
                            )
                        p_pre = p_lip + 0.068 * x_ax - 0.055 * z_ax
                        p_pre[2] = max(float(p_lip[2]) + dz_corr, th + 0.104)
                        p_hi = p_pre.copy()
                        p_hi[2] = max(float(p_pre[2]) + 0.11, th + 0.25)

                        q_seed = self.ik._best_wrist_seed(
                            "L", rot, "tcp", use_scratch_qpos=False
                        )
                        sb = self.ik.solve_arm_ik(
                            "L",
                            p_bite,
                            rot,
                            site_kind="tcp",
                            q_init=q_seed,
                            rot_weight=0.34,
                            max_iters=36,
                            pos_tol_m=0.008,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.014,
                            allow_reseed=True,
                        )
                        if sb.pos_err_m > 0.014 or sb.min_clearance_m < 0.014:
                            continue
                        sp_ = self.ik.solve_arm_ik(
                            "L",
                            p_pre,
                            rot,
                            site_kind="tcp",
                            q_init=sb.q,
                            rot_weight=0.34,
                            max_iters=24,
                            pos_tol_m=0.008,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.014,
                            allow_reseed=False,
                        )
                        if sp_.pos_err_m > 0.014 or sp_.min_clearance_m < 0.014:
                            continue
                        sh = self.ik.solve_arm_ik(
                            "L",
                            p_hi,
                            rot,
                            site_kind="tcp",
                            q_init=sp_.q,
                            rot_weight=0.34,
                            max_iters=24,
                            pos_tol_m=0.012,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.015,
                            allow_reseed=False,
                        )
                        d_sc.qpos[:] = self.env.data.qpos
                        d_sc.qpos[qadr] = sb.q
                        mujoco.mj_kinematics(self.env.model, d_sc)
                        scb = self._self_clr(d_sc, "L")
                        cfb = self._cam_flex_clr_exact(d_sc, "L", verts_sub)
                        tbb = self._table_clr(d_sc, "L")
                        d_sc.qpos[qadr] = sp_.q
                        mujoco.mj_kinematics(self.env.model, d_sc)
                        scp = self._self_clr(d_sc, "L")
                        cfp = self._cam_flex_clr_exact(d_sc, "L", verts_sub)
                        tbp = self._table_clr(d_sc, "L")
                        min_c = min(
                            sb.min_clearance_m,
                            sp_.min_clearance_m,
                            sh.min_clearance_m,
                            scb,
                            scp,
                        )
                        min_cf = min(cfb, cfp)
                        if min_c < 0.014 or min_cf < 0.012 or min(tbb, tbp) < 0.014:
                            continue
                        zy_pen = 0.0020 * max(0.0, -zy - 14.0) + 0.0035 * max(
                            0.0, zy + 6.0
                        )
                        score = (
                            min_c
                            + 0.55 * min(min_cf, 0.06)
                            - 3.5 * max(sb.pos_err_m, sp_.pos_err_m)
                            - 0.04 * c_rank
                            - 0.008 * cu_rank
                            - zy_pen
                        )
                        if best is None or score > best[0]:
                            best = (score, col, zy, cu, rot, sh.q.copy(), p_hi.copy())
            if best is None:
                if not deep_debounce:
                    return self._acquire_l_stage0_clamp(
                        cand_cols, q_L, q_R, step_cb, max_retries=max_retries
                    )
                return False, -1, -10.0, 22.0, q_L

            _, col, zy, cu, rot, q_hi, p_hi_tgt = best
            ph = SkillPhase.APPROACH if attempt == 0 else SkillPhase.RECOVERY
            if attempt == 0:
                q_mid = 0.5 * (q_L + q_hi)
                self._fk_tcp_at("L", q_mid)
                mid_clr = self.ik.min_clearance(
                    self.ik._scratch, "L", allow_tank_contact=False
                )
                mid_sc = self._self_clr(self.ik._scratch, "L")
                p_now, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                if (
                    float(self.env.data.time) > 1.0
                    and float(p_now[2]) >= th + 0.34
                    and (mid_clr < 0.022 or mid_sc < 0.022)
                ):
                    p_hi_safe = p_hi_tgt.copy()
                    p_hi_safe[0] = max(float(p_hi_safe[0]), 0.24)
                    p_hi_safe[2] = max(float(p_hi_safe[2]), th + 0.36)
                    q_L = self._move_cartesian_hold(
                        "L",
                        p_hi_safe,
                        rot,
                        q_L,
                        q_R,
                        1.0,
                        ph,
                        step_cb,
                        max_speed_mps=0.30,
                        pos_tol_m=0.020,
                        rot_tol_rad=0.22,
                        max_steps=44,
                        safe_margin=0.020,
                        stop_on_force_n=None,
                        hold_contact=False,
                    )
                else:
                    use_fast = fast_entry and (col != 3)
                    q_L = self._smooth_joint_move(
                        "L",
                        q_L,
                        q_hi,
                        q_R,
                        1.0,
                        ph,
                        step_cb,
                        max_step_rad=0.058 if use_fast else 0.048,
                        wri_step_rad=0.078 if use_fast else 0.072,
                    )

            use_fast = fast_entry and (col != 3)
            verts = self.env.task.flex_vertices_world("pos_y").reshape(
                self._nv, self._nu, 3
            )
            p_lip = verts[-1, col]
            p_pre = p_lip + 0.068 * rot[:, 0] - 0.055 * rot[:, 2]
            p_pre[2] = max(float(p_lip[2]) - 0.004 + dz_corr, th + 0.102)
            q_L = _move_cartesian_guarded(
                self.env,
                self.ik,
                "L",
                p_pre,
                rot,
                "tcp",
                1.0,
                ph,
                step_cb,
                max_speed_mps=0.30 if use_fast else 0.25,
                pos_tol_m=0.006,
                rot_tol_rad=0.14,
                max_steps=40 if use_fast else 44,
                max_dq_rad=0.044 if use_fast else 0.038,
                allow_tank_contact=False,
                safe_margin=0.018,
                hold_other_arm_q=q_R,
                q_init=q_L,
                min_table_clr_m=0.015,
            )

            sid = self.env.tcp_site_id["L"]
            q_cmd = q_L.copy()
            tx_ref, ty_ref, _, _ = self.env.get_tank_pose_se2()
            stages = (
                [
                    (0.85, 0.15, 0.0, 0.90, 24, 38.0),
                    (0.05, 0.55, 0.40, 0.35, 50, 28.0),
                ]
                if deep_debounce
                else [
                    (0.85, 0.15, 0.0, 0.90, 24, 16.5),
                    (0.25, 0.55, 0.20, 0.50, 42, 17.5),
                ]
            )
            v_lim = 0.16 if deep_debounce else 0.17
            kp_p = 5.5 if deep_debounce else 5.8
            dq_lim = 0.036 if deep_debounce else 0.038
            hit = False
            for w_lip, w_r5, w_r4, z_wl, n_st, f_stop in stages:
                f_cnt = 0
                for _ in range(n_st):
                    verts = self.env.task.flex_vertices_world("pos_y").reshape(
                        self._nv, self._nu, 3
                    )
                    p_lip, p_r5, p_r4 = verts[-1, col], verts[-2, col], verts[-3, col]
                    p_tgt = w_lip * p_lip + w_r5 * p_r5 + w_r4 * p_r4
                    p_tgt[2] = max(
                        z_wl * float(p_lip[2])
                        + (1.0 - z_wl) * float(p_r5[2])
                        + dz_corr,
                        th + 0.102,
                    )
                    p_ref, r_ref = self._fk_tcp_at("L", q_cmd)
                    p_live, _ = self.env.get_site_pose(sid)
                    if float(np.linalg.norm(p_tgt - p_live)) < 0.008:
                        break
                    err_p = (p_tgt - p_ref) + 0.45 * (p_tgt - p_live)
                    dp = float(np.linalg.norm(err_p))
                    v_cmd = (err_p / max(dp, 1e-4)) * min(v_lim, kp_p * dp)
                    if self._table_clr(self.env.data, "L") < 0.015:
                        v_cmd[2] = max(float(v_cmd[2]), 0.14)
                    rv = rotmat_to_rotvec(rot @ r_ref.T)
                    dr = float(np.linalg.norm(rv))
                    w_cmd = (rv / dr) * min(1.5, 2.8 * dr) if dr > 5e-3 else None
                    q_nxt = self._clip_dq(
                        q_cmd,
                        self.ik.step_differential_ik(
                            "L",
                            v_cmd,
                            w_cmd,
                            site_kind="tcp",
                            dt=0.02,
                            max_dq_rad=dq_lim,
                            check_clearance=True,
                            allow_tank_contact=False,
                            q_cur=q_cmd,
                            rot_weight=0.24,
                            safe_margin=0.016,
                        ),
                    )
                    self._fk_tcp_at("L", q_nxt)
                    if self._table_clr(self.ik._scratch, "L") >= 0.014:
                        q_cmd = q_nxt
                    self.env.command_arm("L", q_cmd, hold_contact=False)
                    self.env.command_arm("R", q_R)
                    self.env.command_gripper("L", 1.0)
                    self.env.command_gripper("R", 1.0)
                    step_cb(SkillPhase.CLAMP)
                    fm = float(np.linalg.norm(self._ext_force_world("L")))
                    if deep_debounce:
                        tx_n, ty_n, _, _ = self.env.get_tank_pose_se2()
                        td_m = math.hypot(tx_n - tx_ref, ty_n - ty_ref)
                        f_cnt = f_cnt + 1 if fm >= f_stop else 0
                        if f_cnt >= 2 or td_m >= 0.018:
                            hit = True
                            break
                    elif fm >= f_stop:
                        hit = True
                        break
                if hit:
                    break

            q_L = q_cmd
            for k in range(34):
                self.env.command_arm("L", q_L, hold_contact=True)
                self.env.command_arm("R", q_R)
                self.env.command_gripper("L", 0.0)
                self.env.command_gripper("R", 1.0)
                step_cb(SkillPhase.CLAMP)
                jaw = self.env.get_jaw_straddle("L", "pos_y")
                if (
                    k >= 16
                    and float(self.env.read_gripper_open_frac()[0]) <= 0.55
                    and jaw["straddled"]
                    and jaw["total_force_n"] >= 145.0
                ):
                    break
            jaw = self.env.get_jaw_straddle("L", "pos_y")
            if jaw["straddled"] and jaw["total_force_n"] >= 85.0:
                return True, col, zy, cu, q_L
            for k in range(44):
                self.env.command_arm("L", q_L, hold_contact=True)
                self.env.command_arm("R", q_R)
                self.env.command_gripper("L", 1.0)
                self.env.command_gripper("R", 1.0)
                step_cb(SkillPhase.RECOVERY)
                if (
                    k >= 16
                    and float(self.env.read_gripper_open_frac()[0]) >= 0.98
                    and self.env.get_jaw_straddle("L", "pos_y")["total_force_n"] < 0.2
                ):
                    break
            pc, rc = self.env.get_site_pose(sid)
            x_h = _normalize(np.array([float(rc[0, 0]), float(rc[1, 0]), 0.0]))
            z_h = _normalize(np.array([float(rc[0, 2]), float(rc[1, 2]), 0.0]))
            pout = pc + 0.105 * _normalize(0.70 * x_h - 0.71 * z_h)
            pout[2] = float(pc[2])
            q_L = self._move_cartesian_hold(
                "L",
                pout,
                rc,
                q_L,
                q_R,
                1.0,
                SkillPhase.RECOVERY,
                step_cb,
                max_speed_mps=0.20,
                pos_tol_m=0.012,
                max_steps=30,
                safe_margin=0.018,
                stop_on_force_n=40.0,
                hold_contact=True,
                min_table_clr_m=0.015,
            )
            failed_cols.add(int(col))
            if attempt < max_retries:
                n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
                if n1 > 0 and n2 == 0:
                    dz_corr = max(-0.012, dz_corr - 0.008)
                elif n2 > 0 and n1 == 0:
                    dz_corr = min(0.020, dz_corr + 0.008)
                else:
                    dz_corr = float(np.clip(dz_corr - 0.006, -0.012, 0.020))
            else:
                pc2, rc2 = self.env.get_site_pose(sid)
                p_up = np.array(
                    [float(pc2[0]), float(pc2[1]), th + 0.46], dtype=np.float64
                )
                q_L = self._move_cartesian_hold(
                    "L",
                    p_up,
                    rc2,
                    q_L,
                    q_R,
                    1.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_speed_mps=0.28,
                    pos_tol_m=0.025,
                    max_steps=34,
                    safe_margin=0.022,
                    stop_on_force_n=None,
                    hold_contact=False,
                )
        return False, -1, -18.0, 24.0, q_L

    def _acquire_l_stage0_clamp_ext(
        self,
        cand_cols: tuple[int, ...],
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_retries: int = 2,
    ) -> tuple[bool, int, float, float, np.ndarray]:
        """Dispatch L ``side_x`` clamp to live-lip-Z insertion for yaw >= +18 deg."""
        _, _, tyaw_now, _ = self.env.get_tank_pose_se2()
        if math.degrees(tyaw_now) < 18.0:
            return self._acquire_l_stage0_clamp(
                cand_cols, q_L, q_R, step_cb, max_retries=max_retries
            )
        return self._acquire_l_live_lipz(
            cand_cols, q_L, q_R, step_cb, max_retries=max_retries, deep_debounce=False
        )

    def _acquire_l_shallow_neg(
        self,
        cand_cols: tuple[int, ...],
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_retries: int = 2,
        far_south: bool = False,
    ) -> tuple[bool, int, float, float, np.ndarray]:
        """Shallow-bite ``side_x`` clamp for negative initial yaw (<= -10.8 deg) avoiding seam root."""
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx["L"]
        th = self._th
        lo_l, hi_l = self.ik.arm_limits["L"]
        dz_corr = 0.0

        for attempt in range(max_retries + 1):
            verts = self.env.task.flex_vertices_world("pos_y").reshape(
                self._nv, self._nu, 3
            )
            verts_sub = verts.reshape(-1, 3)[::2]
            best = None
            for c_rank, col in enumerate(cand_cols):
                p_lip = verts[self._nv - 1, col].copy()
                p_r5 = verts[self._nv - 2, col].copy()
                p_r4 = verts[self._nv - 3, col].copy()
                if float(p_lip[2]) - th < 0.050:
                    continue
                use_c5_live = far_south and col == 5
                w_l = 0.30 if (far_south or col == 3) else 0.25
                z_wl = 0.55 if (far_south or col == 3) else 0.50
                for cu_rank, cu in enumerate((22.0, 26.0)):
                    for zy in (-10.0, -2.0, -18.0, 6.0):
                        rot = _rot_outward_c2b("L", zy, pitch_deg=5.0, cam_up_deg=cu)
                        x_ax, z_ax = rot[:, 0], rot[:, 2]
                        if use_c5_live:
                            p_bite = 0.15 * p_lip + 0.55 * p_r5 + 0.30 * p_r4
                            p_bite[2] = max(
                                float(0.45 * p_lip[2] + 0.55 * p_r5[2]) + dz_corr,
                                th + 0.102,
                            )
                        else:
                            p_bite = w_l * p_lip + (1.0 - w_l) * p_r5
                            p_bite[2] = max(
                                float(z_wl * p_lip[2] + (1.0 - z_wl) * p_r5[2])
                                + dz_corr,
                                th + 0.102,
                            )
                        pre_z = (
                            -0.055
                            if use_c5_live
                            else (-0.050 if float(p_lip[0]) >= 0.72 else 0.0)
                        )
                        p_pre = (
                            p_lip
                            + (0.068 if use_c5_live else 0.072) * x_ax
                            + pre_z * z_ax
                        )
                        p_pre[2] = max(float(p_lip[2]) + dz_corr, th + 0.104)
                        p_hi = p_pre.copy()
                        p_hi[2] = max(
                            float(p_pre[2]) + (0.11 if use_c5_live else 0.095),
                            th + (0.25 if use_c5_live else 0.235),
                        )

                        q_seed = self.ik._best_wrist_seed(
                            "L", rot, "tcp", use_scratch_qpos=False
                        )
                        best_sb = None
                        best_sb_sc = -1e9
                        for qi, rf in ((q_seed, True), (self._q_hi["L"], False)):
                            sb_c = self.ik.solve_arm_ik(
                                "L",
                                p_bite,
                                rot,
                                site_kind="tcp",
                                q_init=qi,
                                rot_weight=0.34,
                                max_iters=36,
                                pos_tol_m=0.008,
                                check_clearance=True,
                                allow_tank_contact=False,
                                safe_margin=0.014,
                                allow_reseed=rf,
                            )
                            if sb_c.pos_err_m > 0.014 or sb_c.min_clearance_m < 0.012:
                                continue
                            jlim_m = float(
                                min(np.min(sb_c.q - lo_l), np.min(hi_l - sb_c.q))
                            )
                            sc_c = (
                                sb_c.min_clearance_m
                                - 2.5 * sb_c.pos_err_m
                                + 0.04 * min(jlim_m, 0.45)
                                - (0.045 if float(sb_c.q[1]) > -0.20 else 0.0)
                                - (0.030 if abs(float(sb_c.q[6])) > 1.65 else 0.0)
                            )
                            if sc_c > best_sb_sc:
                                best_sb_sc = sc_c
                                best_sb = sb_c
                        if best_sb is None:
                            continue
                        sb = best_sb
                        sp_ = self.ik.solve_arm_ik(
                            "L",
                            p_pre,
                            rot,
                            site_kind="tcp",
                            q_init=sb.q,
                            rot_weight=0.34,
                            max_iters=24,
                            pos_tol_m=0.008,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.014,
                            allow_reseed=False,
                        )
                        if sp_.pos_err_m > 0.014 or sp_.min_clearance_m < 0.012:
                            continue
                        sh = self.ik.solve_arm_ik(
                            "L",
                            p_hi,
                            rot,
                            site_kind="tcp",
                            q_init=sp_.q,
                            rot_weight=0.34,
                            max_iters=24,
                            pos_tol_m=0.012 if far_south else 0.010,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.015,
                            allow_reseed=False,
                        )
                        d_sc.qpos[:] = self.env.data.qpos
                        d_sc.qpos[qadr] = sb.q
                        mujoco.mj_kinematics(self.env.model, d_sc)
                        scb = self._self_clr(d_sc, "L")
                        cfb = self._cam_flex_clr_exact(d_sc, "L", verts_sub)
                        tbb = self._table_clr(d_sc, "L")
                        d_sc.qpos[qadr] = sp_.q
                        mujoco.mj_kinematics(self.env.model, d_sc)
                        scp = self._self_clr(d_sc, "L")
                        cfp = self._cam_flex_clr_exact(d_sc, "L", verts_sub)
                        tbp = self._table_clr(d_sc, "L")
                        min_c = min(
                            sb.min_clearance_m,
                            sp_.min_clearance_m,
                            sh.min_clearance_m,
                            scb,
                            scp,
                        )
                        min_cf = min(cfb, cfp)
                        cf_req = 0.011 if far_south else 0.010
                        if min_c < 0.014 or min_cf < cf_req or min(tbb, tbp) < 0.014:
                            continue
                        max_e = max(sb.pos_err_m, sp_.pos_err_m)
                        jlim_pen = (0.040 if float(sb.q[1]) > -0.20 else 0.0) + (
                            0.025 if abs(float(sb.q[6])) > 1.65 else 0.0
                        )
                        zy_pen = (
                            0.0020 * max(0.0, -zy - 10.0)
                            if (far_south or col == 3)
                            else 0.0
                        )
                        c_pen = (0.05 if far_south else 0.04) * c_rank
                        score = (
                            min_c
                            + 0.55 * min(min_cf, 0.06)
                            - 3.5 * max_e
                            - c_pen
                            - 0.008 * cu_rank
                            - jlim_pen
                            - zy_pen
                        )
                        if (
                            max_e <= 0.008
                            and min_c >= 0.018
                            and jlim_pen == 0.0
                            and zy_pen == 0.0
                        ):
                            score += 1.0
                        if best is None or score > best[0]:
                            best = (
                                score,
                                col,
                                zy,
                                cu,
                                rot,
                                sh.q.copy(),
                                pre_z,
                                w_l,
                                z_wl,
                            )
                    if best is not None and cu_rank == 0 and best[0] >= 1.02:
                        break
                if best is not None and c_rank == 0 and best[0] >= 1.02:
                    break

            if best is None:
                return False, -1, -10.0, 22.0, q_L
            _, col, zy, cu, rot, q_hi, pre_z, w_l, z_wl = best
            ph = SkillPhase.APPROACH if attempt == 0 else SkillPhase.RECOVERY
            if attempt == 0:
                q_L = self._smooth_joint_move(
                    "L",
                    q_L,
                    q_hi,
                    q_R,
                    1.0,
                    ph,
                    step_cb,
                    max_step_rad=0.046 if far_south else 0.044,
                )
            verts = self.env.task.flex_vertices_world("pos_y").reshape(
                self._nv, self._nu, 3
            )
            p_lip = verts[-1, col]
            p_pre = p_lip + 0.072 * rot[:, 0] + pre_z * rot[:, 2]
            p_pre[2] = max(
                float(p_lip[2]) + dz_corr, th + (0.104 if far_south else 0.106)
            )
            q_L = _move_cartesian_guarded(
                self.env,
                self.ik,
                "L",
                p_pre,
                rot,
                "tcp",
                1.0,
                ph,
                step_cb,
                max_speed_mps=0.25 if far_south else 0.24,
                pos_tol_m=0.006,
                rot_tol_rad=0.14,
                max_steps=44,
                max_dq_rad=0.038,
                allow_tank_contact=False,
                safe_margin=0.018,
                hold_other_arm_q=q_R,
                q_init=q_L,
                min_table_clr_m=0.018,
            )
            verts = self.env.task.flex_vertices_world("pos_y").reshape(
                self._nv, self._nu, 3
            )
            p_lip, p_r5 = verts[-1, col], verts[-2, col]
            p_bite = w_l * p_lip + (1.0 - w_l) * p_r5
            p_bite[2] = max(
                float(z_wl * p_lip[2] + (1.0 - z_wl) * p_r5[2]) + dz_corr, th + 0.104
            )
            q_L = self._move_cartesian_hold(
                "L",
                p_bite,
                rot,
                q_L,
                q_R,
                1.0,
                SkillPhase.CLAMP,
                step_cb,
                max_speed_mps=0.15,
                pos_tol_m=0.007,
                max_steps=56,
                safe_margin=0.018,
                stop_on_force_n=22.0,
                hold_contact=True,
                min_table_clr_m=0.015,
            )
            sid = self.env.tcp_site_id["L"]
            p_cl0, _ = self.env.get_site_pose(sid)
            z_clamp_cap = min(
                float(p_cl0[2]) + 0.006,
                max(float(p_lip[2]), float(p_r5[2])) + 0.004,
            )
            for k in range(34):
                if far_south:
                    p_cl_live, _ = self.env.get_site_pose(sid)
                    if float(p_cl_live[2]) > z_clamp_cap:
                        vz_damp = float(
                            np.clip(
                                7.0 * (z_clamp_cap - float(p_cl_live[2])), -0.18, 0.0
                            )
                        )
                        q_dn = self._clip_dq(
                            q_L,
                            self.ik.step_differential_ik(
                                "L",
                                np.array([0.0, 0.0, vz_damp], dtype=np.float64),
                                None,
                                site_kind="tcp",
                                dt=0.02,
                                max_dq_rad=0.025,
                                check_clearance=True,
                                allow_tank_contact=False,
                                q_cur=q_L,
                                rot_weight=0.0,
                                safe_margin=0.016,
                            ),
                            scale=0.7,
                        )
                        self._fk_tcp_at("L", q_dn)
                        if self._table_clr(self.ik._scratch, "L") >= 0.015:
                            q_L = q_dn
                self.env.command_arm("L", q_L, hold_contact=True)
                self.env.command_arm("R", q_R)
                self.env.command_gripper("L", 0.0)
                self.env.command_gripper("R", 1.0)
                step_cb(SkillPhase.CLAMP)
                jaw = self.env.get_jaw_straddle("L", "pos_y")
                open_thr = 0.55 if far_south else 0.52
                if (
                    k >= 16
                    and float(self.env.read_gripper_open_frac()[0]) <= open_thr
                    and jaw["straddled"]
                    and jaw["total_force_n"] >= 145.0
                ):
                    break
            jaw = self.env.get_jaw_straddle("L", "pos_y")
            if jaw["straddled"] and jaw["total_force_n"] >= 85.0:
                return True, col, zy, cu, q_L
            for k in range(44):
                self.env.command_arm("L", q_L, hold_contact=True)
                self.env.command_arm("R", q_R)
                self.env.command_gripper("L", 1.0)
                self.env.command_gripper("R", 1.0)
                step_cb(SkillPhase.RECOVERY)
                if (
                    k >= 16
                    and float(self.env.read_gripper_open_frac()[0]) >= 0.98
                    and self.env.get_jaw_straddle("L", "pos_y")["total_force_n"] < 0.2
                ):
                    break
            pc, rc = self.env.get_site_pose(sid)
            x_h = _normalize(np.array([float(rc[0, 0]), float(rc[1, 0]), 0.0]))
            z_h = _normalize(np.array([float(rc[0, 2]), float(rc[1, 2]), 0.0]))
            pout = pc + 0.105 * _normalize(0.78 * x_h - 0.62 * z_h)
            pout[2] = float(pc[2])
            q_L = self._move_cartesian_hold(
                "L",
                pout,
                rc,
                q_L,
                q_R,
                1.0,
                SkillPhase.RECOVERY,
                step_cb,
                max_speed_mps=0.20,
                pos_tol_m=0.012,
                max_steps=30,
                safe_margin=0.018,
                stop_on_force_n=40.0,
                hold_contact=True,
                min_table_clr_m=0.015,
            )
            dz_corr = float(np.clip(dz_corr - 0.006, -0.012, 0.020))
        return False, -1, -10.0, 22.0, q_L

    def _acquire_l_west_relay(
        self,
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
        *,
        cols: tuple[int, ...] = (4, 5, 3),
        min_dot_in: float = 0.20,
    ) -> tuple[bool, int, float, float, np.ndarray]:
        """West free-air (``-z_ax``) L re-clamp after an early Stage-1 slip north of center."""
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx["L"]
        th = self._th
        verts = self.env.task.flex_vertices_world("pos_y").reshape(
            self._nv, self._nu, 3
        )
        verts_all = verts.reshape(-1, 3)
        best = None
        for c_rank, col in enumerate(cols):
            p_lip = verts[-1, col].copy()
            p_r5 = verts[-2, col].copy()
            p_seam = verts[0, col].copy()
            if float(p_lip[2]) - th < 0.050:
                continue
            u_in = p_seam - p_lip
            u_in[2] = 0.0
            u_in = _normalize(u_in, np.array([1.0, -0.3, 0.0], dtype=np.float64))
            for cu_rank, cu in enumerate((24.0, 30.0, 36.0, 18.0, 12.0, 8.0)):
                for zy in (-18.0, -10.0, -2.0, 6.0, -26.0, 14.0, -34.0):
                    rot = _rot_outward_c2b("L", zy, pitch_deg=5.0, cam_up_deg=cu)
                    z_ax = rot[:, 2]
                    if float(np.dot(z_ax[:2], u_in[:2])) < min_dot_in:
                        continue
                    p_bite = 0.50 * p_lip + 0.50 * p_r5
                    p_bite[2] = max(float(0.50 * p_lip[2] + 0.50 * p_r5[2]), th + 0.096)
                    p_pre = p_bite - 0.100 * z_ax
                    p_pre[2] = max(float(0.45 * p_lip[2] + 0.55 * p_r5[2]), th + 0.096)
                    p_hi = p_pre.copy()
                    p_hi[2] = max(float(p_pre[2]) + 0.14, th + 0.34)
                    q_seed = self.ik._best_wrist_seed(
                        "L", rot, "tcp", use_scratch_qpos=False
                    )
                    sb = self.ik.solve_arm_ik(
                        "L",
                        p_bite,
                        rot,
                        site_kind="tcp",
                        q_init=q_seed,
                        rot_weight=0.28,
                        max_iters=28,
                        pos_tol_m=0.009,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.020,
                        allow_reseed=True,
                    )
                    if sb.pos_err_m > 0.014 or sb.min_clearance_m < 0.020:
                        continue
                    sp_ = self.ik.solve_arm_ik(
                        "L",
                        p_pre,
                        rot,
                        site_kind="tcp",
                        q_init=sb.q,
                        q_ref_bias=sb.q,
                        rot_weight=0.28,
                        max_iters=22,
                        pos_tol_m=0.009,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.020,
                        allow_reseed=False,
                    )
                    if sp_.pos_err_m > 0.014 or sp_.min_clearance_m < 0.020:
                        continue
                    sh = self.ik.solve_arm_ik(
                        "L",
                        p_hi,
                        rot,
                        site_kind="tcp",
                        q_init=sp_.q,
                        q_ref_bias=sp_.q,
                        rot_weight=0.20,
                        max_iters=20,
                        pos_tol_m=0.022,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.020,
                        allow_reseed=False,
                    )
                    if sh.min_clearance_m < 0.020:
                        continue
                    ok_p = True
                    min_c = min(
                        sb.min_clearance_m, sp_.min_clearance_m, sh.min_clearance_m
                    )
                    min_cf = 1.0
                    for q_chk in (
                        sb.q,
                        sp_.q,
                        sh.q,
                        0.5 * (sp_.q + sb.q),
                    ):
                        d_sc.qpos[:] = self.env.data.qpos
                        d_sc.qpos[qadr] = q_chk
                        mujoco.mj_kinematics(self.env.model, d_sc)
                        sc_ = self._self_clr(d_sc, "L")
                        cf_ = self._cam_flex_clr_exact(d_sc, "L", verts_all)
                        tb_ = self._table_clr(d_sc, "L")
                        tk_ = self.ik.min_clearance(d_sc, "L", allow_tank_contact=False)
                        min_c = min(min_c, sc_, tk_)
                        min_cf = min(min_cf, cf_)
                        if min_c < 0.018 or cf_ < 0.020 or tb_ < 0.015:
                            ok_p = False
                            break
                    if not ok_p:
                        continue
                    score = (
                        min_c
                        + 0.50 * min(min_cf, 0.06)
                        - 3.0 * max(sb.pos_err_m, sp_.pos_err_m)
                        - 0.03 * c_rank
                        - 0.005 * cu_rank
                    )
                    if best is None or score > best[0]:
                        best = (
                            score,
                            col,
                            zy,
                            cu,
                            rot,
                            sh.q.copy(),
                            sp_.q.copy(),
                            p_pre,
                        )
            if best is not None and c_rank == 0 and best[0] >= 0.055:
                break
        if best is None:
            return False, -1, -10.0, 24.0, q_L

        _, col, zy, cu, rot, q_hi, q_pre, p_pre = best
        lo_l, hi_l = self.ik.arm_limits["L"]
        direct_sc_l = self._segment_min_self_clr("L", q_L, q_hi, n=17)
        if direct_sc_l < 0.026:
            q_mid_l = 0.5 * (q_L + q_hi)
            wps_l = [self._q_hi["L"]]
            for dq0 in (-0.35, 0.0, 0.35):
                for dq1 in (-0.35, -0.15, 0.15):
                    for dq2 in (-0.35, 0.0, 0.35):
                        c = q_mid_l.copy()
                        c[0] += dq0
                        c[1] += dq1
                        c[2] += dq2
                        wps_l.append(np.clip(c, lo_l + 0.05, hi_l - 0.05))
            best_wp_l = None
            best_sc_l = direct_sc_l
            for wp in wps_l:
                sc2 = min(
                    self._segment_min_self_clr("L", q_L, wp, n=11),
                    self._segment_min_self_clr("L", wp, q_hi, n=11),
                )
                if sc2 > best_sc_l:
                    best_sc_l = sc2
                    best_wp_l = wp
            if best_wp_l is not None and best_sc_l > direct_sc_l:
                q_L = self._smooth_joint_move(
                    "L",
                    q_L,
                    best_wp_l,
                    q_R,
                    1.0,
                    SkillPhase.RECOVERY,
                    step_cb,
                    max_step_rad=0.054,
                    min_self_clr=0.022,
                    wri_step_rad=0.078,
                )
        q_L = self._smooth_joint_move(
            "L",
            q_L,
            q_hi,
            q_R,
            1.0,
            SkillPhase.RECOVERY,
            step_cb,
            max_step_rad=0.056 if direct_sc_l < 0.026 else 0.062,
            min_self_clr=0.022 if direct_sc_l < 0.026 else None,
            wri_step_rad=0.078,
        )
        # Descend in Cartesian space at p_pre (10 cm West of lip) so L never bows East into flash.
        q_L = self._move_cartesian_hold(
            "L",
            p_pre,
            rot,
            q_L,
            q_R,
            1.0,
            SkillPhase.RECOVERY,
            step_cb,
            max_speed_mps=0.30,
            pos_tol_m=0.010,
            rot_tol_rad=0.16,
            max_steps=36,
            safe_margin=0.020,
            stop_on_force_n=12.0,
            hold_contact=False,
            min_table_clr_m=0.015,
        )
        sid = self.env.tcp_site_id["L"]
        for ks in range(8):
            self.env.command_arm("L", q_L, hold_contact=False)
            self.env.command_arm("R", q_R)
            self.env.command_gripper("L", 1.0)
            self.env.command_gripper("R", 1.0)
            step_cb(SkillPhase.RECOVERY)
            pl, _ = self.env.get_site_pose(sid)
            if ks >= 2 and float(np.linalg.norm(pl - p_pre)) < 0.014:
                break

        dz_wr = 0.0
        for wr_att in range(2):
            verts = self.env.task.flex_vertices_world("pos_y").reshape(
                self._nv, self._nu, 3
            )
            verts_all = verts.reshape(-1, 3)
            p_lip, p_r5 = verts[-1, col], verts[-2, col]
            p_pre_live = (0.50 * p_lip + 0.50 * p_r5) - 0.100 * rot[:, 2]
            p_pre_live[2] = max(
                float(0.45 * p_lip[2] + 0.55 * p_r5[2]) + dz_wr, th + 0.096
            )
            p_bite_live = 0.50 * p_lip + 0.50 * p_r5
            p_bite_live[2] = max(
                float(0.50 * p_lip[2] + 0.50 * p_r5[2]) + dz_wr, th + 0.096
            )
            if wr_att > 0:
                q_L = self._move_cartesian_hold(
                    "L",
                    p_pre_live,
                    rot,
                    q_L,
                    q_R,
                    1.0,
                    SkillPhase.RECOVERY,
                    step_cb,
                    max_speed_mps=0.26,
                    pos_tol_m=0.010,
                    rot_tol_rad=0.18,
                    max_steps=28,
                    safe_margin=0.020,
                    stop_on_force_n=14.0,
                    hold_contact=False,
                    min_table_clr_m=0.015,
                )
            p_start_wr = p_pre if wr_att == 0 else p_pre_live
            q_cur = q_L.copy()
            for i_wp in range(1, 9):
                al = float(i_wp) / 8.0
                p_wp = (1.0 - al) * p_start_wr + al * p_bite_live
                ik_wp = self.ik.solve_arm_ik(
                    "L",
                    p_wp,
                    rot,
                    site_kind="tcp",
                    q_init=q_cur,
                    q_ref_bias=q_cur,
                    rot_weight=0.22,
                    max_iters=20,
                    pos_tol_m=0.009,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.020,
                    allow_reseed=False,
                )
                d_sc.qpos[:] = self.env.data.qpos
                d_sc.qpos[qadr] = ik_wp.q
                mujoco.mj_kinematics(self.env.model, d_sc)
                ok_wp = (
                    self.ik.min_clearance(d_sc, "L", allow_tank_contact=False) >= 0.018
                    and self._self_clr(d_sc, "L") >= 0.018
                    and self._cam_flex_clr_exact(d_sc, "L", verts_all) >= 0.015
                    and self._table_clr(d_sc, "L") >= 0.014
                )
                q_nxt = ik_wp.q if ok_wp else q_cur
                for sub in range(1, 3):
                    q_L = q_cur + (sub / 2.0) * (q_nxt - q_cur)
                    self.env.command_arm("L", q_L, hold_contact=False)
                    self.env.command_arm("R", q_R)
                    self.env.command_gripper("L", 1.0)
                    self.env.command_gripper("R", 1.0)
                    step_cb(SkillPhase.CLAMP)
                q_cur = q_L.copy()
                if float(np.linalg.norm(self._ext_force_world("L"))) >= 20.0:
                    break

            for k in range(36):
                self.env.command_arm("L", q_L, hold_contact=True)
                self.env.command_arm("R", q_R)
                self.env.command_gripper("L", 0.0)
                self.env.command_gripper("R", 1.0)
                step_cb(SkillPhase.CLAMP)
                jaw = self.env.get_jaw_straddle("L", "pos_y")
                if (
                    k >= 14
                    and float(self.env.read_gripper_open_frac()[0]) <= 0.52
                    and jaw["straddled"]
                    and jaw["total_force_n"] >= 145.0
                ):
                    break
            jaw = self.env.get_jaw_straddle("L", "pos_y")
            if jaw["straddled"] and float(jaw["total_force_n"]) >= 45.0:
                return True, int(col), float(zy), float(cu), q_L
            for k in range(28):
                self.env.command_arm("L", q_L, hold_contact=True)
                self.env.command_arm("R", q_R)
                self.env.command_gripper("L", 1.0)
                self.env.command_gripper("R", 1.0)
                step_cb(SkillPhase.RECOVERY)
                if k >= 12 and float(self.env.read_gripper_open_frac()[0]) >= 0.96:
                    break
            pc, rc = self.env.get_site_pose(sid)
            z_h = _normalize(np.array([float(rc[0, 2]), float(rc[1, 2]), 0.0]))
            pout = pc - 0.105 * z_h
            pout[2] = float(pc[2])
            q_L = self._move_cartesian_hold(
                "L",
                pout,
                rc,
                q_L,
                q_R,
                1.0,
                SkillPhase.RECOVERY,
                step_cb,
                max_speed_mps=0.22,
                pos_tol_m=0.012,
                max_steps=26,
                safe_margin=0.020,
                stop_on_force_n=25.0,
                hold_contact=True,
                min_table_clr_m=0.015,
            )
            n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
            if n1 > 0 and n2 == 0:
                dz_wr = -0.008
            elif n2 > 0 and n1 == 0:
                dz_wr = 0.008
            else:
                dz_wr = -0.006
            if float(self.env.data.time) >= 20.8:
                break
        return False, -1, -10.0, 24.0, q_L

    def _run_north_lift_l(
        self,
        col: int,
        q_L: np.ndarray,
        q_R: np.ndarray,
        base_y: float,
        basin: FeasibleBasinSpec,
        step_cb: Callable[[SkillPhase], None],
        *,
        ty_goal: float,
        time_budget_s: float = 11.5,
        max_ticks: int = 250,
        gentle: bool = False,
        is_relay: bool = False,
    ) -> tuple[str, np.ndarray]:
        """Stage-0 yaw-regulated North (+Y) lift bringing tank north of ``basin.center_y``."""
        del basin
        phi_s = math.atan2(
            float(self._verts_local[0, col, 1]), float(self._verts_local[0, col, 0])
        )
        p_c0, r_c0 = self.env.get_site_pose(self.env.tcp_site_id["L"])
        verts0 = self.env.task.flex_vertices_world("pos_y").reshape(
            self._nv, self._nu, 3
        )
        lip_z0 = float(verts0[-1, col, 2])
        seam_z0 = float(verts0[0, col, 2])
        z_ref = float(
            np.clip(
                float(p_c0[2]),
                self._th + 0.098,
                min(self._th + 0.218, max(lip_z0, seam_z0) + 0.012),
            )
        )
        z_hold = z_ref
        rot_init = r_c0.copy()
        slip = 0
        verts_sub = verts0.reshape(-1, 3)[::2]

        ramp_div = 14.0 if gentle else 9.0
        spd_lo = 0.095 if gentle else 0.105
        spd_hi = 0.27 if gentle else 0.29
        spd_slope = 1.30 if gentle else 1.40
        f_soft = 19.0 if gentle else 22.0
        f_zero = 28.0 if gentle else 31.0
        f_back = 31.0 if gentle else 33.0
        max_dq = 0.040 if gentle else 0.044
        nc_x = 0.355 if gentle else 0.350
        nc_y = 0.505 if gentle else 0.510
        cam_abort = 0.011 if gentle else 0.010

        for k in range(max_ticks):
            if k % 3 == 0:
                verts_sub = self.env.task.flex_vertices_world("pos_y")[::2]
            tx, ty, tyaw, tilt = self.env.get_tank_pose_se2()
            tyd = math.degrees(tyaw)
            vx, vy, _ = self.env.get_tank_vel_se2()
            vn = math.hypot(vx, vy)
            txp = tx + vx * vn / (2.0 * self.cfg.a_coast_lin)
            typ = ty + vy * vn / (2.0 * self.cfg.a_coast_lin)

            if typ >= ty_goal:
                return f"north_ok@{k}", q_L

            jaw = self.env.get_jaw_straddle("L", "pos_y")
            if not jaw["straddled"] and jaw["total_force_n"] < 4.0 and k > 15:
                slip += 1
                if slip >= 5:
                    return f"n_slip@{k}", q_L
            else:
                slip = 0

            pc, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
            p_cam = self.env.data.geom_xpos[self._cam_gids["L"][0]]
            rel_y = float(pc[1]) - base_y
            y_cap_hi = (
                self.cfg.s0_relay_y_cap_east_rel_m
                if (is_relay and txp > 0.75)
                else self.cfg.s0_y_cap_rel_m
            )
            y_cap = y_cap_hi if float(pc[0]) >= 0.35 else 0.49
            near_conv = float(p_cam[0]) < nc_x and float(p_cam[1]) >= nc_y
            if rel_y >= y_cap or near_conv:
                return f"n_fence@{k}", q_L

            p_sr_L = self.env.data.body("L_shoulder_roll_link").xpos
            if float(np.linalg.norm(pc - p_sr_L)) > 0.880 and rel_y > 0.42:
                return f"n_reach@{k}", q_L

            ang_r = tyaw + phi_s
            r_x = math.cos(ang_r)
            r_y = math.sin(ang_r)
            ux_zero_tq = float(np.clip(r_x / max(r_y, 0.35), -0.45, -0.05))
            if tyd > 10.0:
                ux = float(np.clip(0.30 * ux_zero_tq + 1.0 * (0.86 - txp), -0.25, 0.14))
            elif tyd > 2.0:
                frac = (10.0 - tyd) / 8.0
                ux = frac * ux_zero_tq
            else:
                ux = ux_zero_tq - float(np.clip(0.022 * (4.0 - tyd), 0.0, 0.18))
            if float(p_cam[0]) < 0.44 and float(p_cam[1]) > 0.32:
                ux = max(ux, 0.25)
            elif txp < 0.78 and tyd > -4.0:
                ux = max(ux, -0.18)
            ux = float(np.clip(ux, -0.46, 0.28))
            u = _normalize(np.array([ux, 1.0], dtype=np.float64))

            fw = self._ext_force_world("L")
            fm = float(np.linalg.norm(fw))
            z_hold = self._update_compliant_z(z_hold, z_ref, float(fw[2]))

            rem_y = max(0.0, ty_goal - typ)
            ramp = min(1.0, (k + 1) / ramp_div)
            spd = float(np.clip(spd_lo + spd_slope * rem_y, spd_lo, spd_hi)) * ramp
            if tilt > 0.45:
                spd *= max(0.0, (1.3 - tilt) / 0.85)
            if fm >= f_back or tilt > 1.25:
                v_xy = 0.04 * _normalize(np.array([-float(fw[0]), -float(fw[1])]))
            else:
                if fm > f_soft:
                    spd *= max(0.0, (f_zero - fm) / max(f_zero - f_soft, 1.0))
                v_xy = spd * u

            q_nxt, sc, cam_clr = self._step_ik_level_z(
                "L",
                q_L,
                v_xy,
                z_hold,
                rot_init,
                lock_yaw=True,
                rot_gain=0.7,
                rot_weight=0.14,
                max_dq_rad=max_dq,
                min_self_clr=0.022,
                safe_margin=0.018,
                min_table_clr_m=0.014,
                verts_sub=verts_sub,
                min_cam_clr_m=0.016,
                z_ceil=z_ref + 0.014,
            )
            if sc < 0.020:
                return f"n_sc@{k}", q_L
            if cam_clr < cam_abort:
                return f"n_cam@{k}", q_L

            q_L = q_nxt
            self.env.command_arm("L", q_L, hold_contact=True)
            self.env.command_arm("R", q_R)
            self.env.command_gripper("L", 0.0)
            self.env.command_gripper("R", 1.0)
            step_cb(SkillPhase.ALIGN_TANK)

            if float(self.env.data.time) >= time_budget_s:
                return f"n_tout@{k}", q_L

        return "n_max", q_L

    def _run_stage1_l_arc(
        self,
        col: int,
        q_L: np.ndarray,
        q_R: np.ndarray,
        base_y: float,
        basin: FeasibleBasinSpec,
        step_cb: Callable[[SkillPhase], None],
        *,
        cu: float = 24.0,
        handoff_yaw_deg: float = 64.0,
        handoff_x_target: float = 0.840,
        handoff_y_target: float = 0.052,
        time_budget_s: float = 18.8,
        max_ticks: int = 380,
        grip_l_cmd: float = 0.0,
        early_cu_ramp: bool = False,
    ) -> tuple[str, np.ndarray]:
        """Stage-1 Y-aware L-arm CCW pivot onto the Stage-2 handoff manifold."""
        phi_s = math.atan2(
            float(self._verts_local[0, col, 1]), float(self._verts_local[0, col, 0])
        )
        p_c0, r_c0 = self.env.get_site_pose(self.env.tcp_site_id["L"])
        verts0 = self.env.task.flex_vertices_world("pos_y").reshape(
            self._nv, self._nu, 3
        )
        lip_z0 = float(verts0[-1, col, 2])
        seam_z0 = float(verts0[0, col, 2])
        z_ref = float(
            np.clip(
                float(p_c0[2]),
                self._th + 0.098,
                min(self._th + 0.218, max(lip_z0, seam_z0) + 0.012),
            )
        )
        z_hold = z_ref
        rot_init = r_c0.copy()
        zy0_live = math.degrees(math.atan2(float(r_c0[1, 2]), float(r_c0[0, 2])))
        slip = 0
        verts_sub = verts0.reshape(-1, 3)[::2]
        cy = float(basin.center_y)

        for k in range(max_ticks):
            if k % 3 == 0:
                verts_sub = self.env.task.flex_vertices_world("pos_y")[::2]
            tx, ty, tyaw, tilt = self.env.get_tank_pose_se2()
            tyd = math.degrees(tyaw)
            vx, vy, wz = self.env.get_tank_vel_se2()
            vn = math.hypot(vx, vy)
            txp = tx + vx * vn / (2.0 * self.cfg.a_coast_lin)
            typ = ty + vy * vn / (2.0 * self.cfg.a_coast_lin)
            typ_rel = typ - cy
            yawp = _wrap_angle(tyaw + wz * abs(wz) / (2.0 * self.cfg.a_coast_yaw))

            if math.degrees(yawp) >= handoff_yaw_deg and txp >= 0.800:
                return f"handoff@{k}", q_L
            hi_off = 2.0 if txp < 0.77 else 4.0
            if math.degrees(yawp) >= handoff_yaw_deg + hi_off:
                return f"handoff_hi@{k}", q_L

            if (
                k % 6 == 0
                and tyd >= 60.0
                and 0.810 <= txp <= 0.895
                and (
                    (0.048 <= typ_rel <= 0.095)
                    or (tyd >= 62.5 and 0.028 <= typ_rel <= 0.095)
                )
            ):
                p_r = self._plan_r_stage2(min_clr_m=0.016)
                if (
                    p_r is not None
                    and p_r["col"] in (4, 5)
                    and p_r["clr_m"] >= 0.016
                    and p_r["cam_fl_m"] >= 0.028
                ):
                    return f"r_ready@{k}", q_L

            jaw = self.env.get_jaw_straddle("L", "pos_y")
            if not jaw["straddled"] and jaw["total_force_n"] < 4.0 and k > 14:
                slip += 1
                if slip >= 5:
                    return f"slip@{k}", q_L
            else:
                slip = 0

            pc, rc = self.env.get_site_pose(self.env.tcp_site_id["L"])
            rel_tcp_y = float(pc[1]) - base_y
            p_cam = self.env.data.geom_xpos[self._cam_gids["L"][0]]
            near_world_conv = float(p_cam[0]) < 0.360 and float(p_cam[1]) >= 0.500

            ang_r = tyaw + phi_s
            e_rad = np.array([math.cos(ang_r), math.sin(ang_r)], dtype=np.float64)
            e_tan = np.array([-math.sin(ang_r), math.cos(ang_r)], dtype=np.float64)

            ex_ho = handoff_x_target - txp
            ty_gs = cy + (
                0.054
                if txp >= 0.840
                else float(np.clip(0.056 + 0.0010 * max(0.0, 62.0 - tyd), 0.056, 0.072))
            )
            ty_tgt = max(handoff_y_target, ty_gs) if tyd >= 18.0 else handoff_y_target
            ey_ho = ty_tgt - typ

            if tyd < 6.0:
                a = float(
                    np.clip(
                        math.radians(88.0) + 1.5 * ex_ho,
                        math.radians(78.0),
                        math.radians(96.0),
                    )
                )
                u = math.cos(a) * e_rad + math.sin(a) * e_tan
            else:
                if txp > 0.852 or (txp > 0.835 and typ_rel > 0.074):
                    ty_ov_thr = (
                        min(0.066 + 0.0020 * max(0.0, 62.0 - tyd), 0.095)
                        if (txp < (0.872 if col == 4 else 0.855) and typ_rel <= 0.110)
                        else 0.056
                    )
                    if typ_rel > ty_ov_thr:
                        a_ov = math.radians(
                            74.0
                            if (txp > 0.872 and tyd < 48.0)
                            else (82.0 if typ_rel > ty_ov_thr + 0.022 else 85.0)
                        )
                        u_ov = math.cos(a_ov) * e_rad + math.sin(a_ov) * e_tan
                        w_ov_cap = 0.35 if (txp > 0.872 and tyd < 48.0) else 0.84
                        w_ov_s = float(
                            np.clip(
                                9.0 * (typ_rel - (ty_ov_thr - 0.004)), 0.20, w_ov_cap
                            )
                        )
                        if vy < -0.08 and typ_rel < ty_ov_thr + 0.022:
                            w_ov_s *= 0.45
                        u_sw = _normalize(
                            np.array(
                                [-0.50 if (txp > 0.872 and tyd < 48.0) else 0.0, -1.0],
                                dtype=np.float64,
                            )
                        )
                        u = _normalize((1.0 - w_ov_s) * u_ov + w_ov_s * u_sw, u_ov)
                    else:
                        a_ov = float(
                            np.clip(
                                math.radians(76.0) - 3.2 * (txp - 0.858),
                                math.radians(64.0),
                                math.radians(76.0),
                            )
                        )
                        u = math.cos(a_ov) * e_rad + math.sin(a_ov) * e_tan
                else:
                    a_tan = float(
                        np.clip(
                            math.radians(85.0) - 1.5 * max(0.0, ey_ho),
                            math.radians(76.0),
                            math.radians(88.0),
                        )
                    )
                    u_tan = math.cos(a_tan) * e_rad + math.sin(a_tan) * e_tan
                    se_x = (
                        float(np.clip(1.6 * (0.815 - txp), 0.0, 0.16))
                        if (tyd >= 14.0 and typ_rel >= 0.005)
                        else 0.0
                    )
                    u_sth = _normalize(np.array([se_x, -1.0], dtype=np.float64))
                    ey_gain = 7.5 if ey_ho < 0.0 else 4.8
                    w_s = float(
                        np.clip(0.18 + 4.4 * ex_ho - ey_gain * ey_ho, 0.0, 0.70)
                    )
                    if float(pc[0]) < 0.22 and txp < 0.835 and typ_rel > 0.045:
                        w_s = max(w_s, 0.42)
                    if typ_rel > 0.068 and txp > 0.810:
                        w_s = max(
                            w_s, float(np.clip(8.5 * (typ_rel - 0.060), 0.25, 0.62))
                        )
                    if ey_ho > 0.032 and float(pc[0]) >= 0.20:
                        w_s = min(w_s, 0.18)
                    if txp >= 0.810 and typ_rel < 0.044:
                        w_s = 0.0
                    if txp > 0.842 and typ_rel <= 0.060:
                        w_s *= float(np.clip((0.858 - txp) / 0.016, 0.0, 1.0))
                    if vy < -0.09 and ey_ho > 0.015:
                        w_s *= 0.35
                    u = _normalize((1.0 - w_s) * u_tan + w_s * u_sth, u_tan)

            if tyd < 16.0:
                x_h = _normalize(np.array([float(rc[0, 0]), float(rc[1, 0])]))
                po_x = float(np.dot(u, x_h))
                po_cap = 0.06 if tyd < 6.0 else 0.16
                if po_x > po_cap:
                    u = _normalize(u - po_x * x_h + po_cap * x_h, e_tan)

            y_cap_rel = 0.70 if float(pc[0]) >= 0.35 else self.cfg.y_tcp_max_rel_m
            if (rel_tcp_y >= y_cap_rel or near_world_conv) and float(u[1]) > 0.0:
                u = _normalize(np.array([min(float(u[0]), -0.85), 0.0]))
            if tyd >= 6.0 and txp < 0.75 and float(u[0]) < 0.0:
                u_safe = _normalize(
                    np.array([0.0, float(u[1]) if float(u[1]) < -0.2 else -1.0])
                )
                if float(np.dot(u_safe, e_rad)) >= -0.28:
                    u = u_safe

            fw = self._ext_force_world("L")
            fm = float(np.linalg.norm(fw))
            z_hold = self._update_compliant_z(z_hold, z_ref, float(fw[2]))

            rem_rad = max(0.0, math.radians(handoff_yaw_deg + 4.0) - yawp)
            errc = abs(ex_ho) + 0.58 * rem_rad
            ramp = min(1.0, (k + 1) / 9.0)
            vmax_eff = 0.295 if txp > 0.858 else self.cfg.s1_v_max_mps
            spd = float(np.clip(0.100 + 1.18 * errc, 0.100, vmax_eff)) * ramp
            if vy < -0.09 and ey_ho > 0.015:
                spd *= max(0.60, 1.0 + 2.5 * (vy + 0.09))
            if tilt > 0.45:
                spd *= max(0.0, (1.3 - tilt) / 0.85)
            if fm >= self.cfg.f_backoff_n or tilt > 1.25:
                v_xy = 0.04 * _normalize(np.array([-float(fw[0]), -float(fw[1])]))
            else:
                if fm > self.cfg.f_soft_n:
                    spd *= max(
                        0.0,
                        (self.cfg.f_zero_n - fm)
                        / max(self.cfg.f_zero_n - self.cfg.f_soft_n, 1.0),
                    )
                v_xy = spd * u

            cu_start = 16.0 if early_cu_ramp else 24.0
            cu_end = 50.0 if early_cu_ramp else 44.0
            if tyd <= cu_start:
                rot_f = rot_init
                lock_yaw = True
                rg_eff = 0.7
                rw_eff = 0.14
            else:
                cu_span = 28.0 if early_cu_ramp else 30.0
                frac_cu = float(np.clip((tyd - cu_start) / cu_span, 0.0, 1.0))
                cu_cmd = float(cu) + (cu_end - float(cu)) * frac_cu
                zy_cmd = (
                    min(zy0_live + 14.0 * frac_cu, 10.0)
                    if early_cu_ramp
                    else (zy0_live + 24.0 * frac_cu)
                )
                rot_f = _rot_outward_c2b("L", zy_cmd, pitch_deg=5.0, cam_up_deg=cu_cmd)
                lock_yaw = False if tyd > 38.0 else True
                rg_eff = 0.60 if tyd > 38.0 else 0.75
                rw_eff = 0.08 if tyd > 38.0 else 0.12

            cam_min_eff = 0.019 if tyd >= 44.0 else 0.013
            q_nxt, sc, cam_clr = self._step_ik_level_z(
                "L",
                q_L,
                v_xy,
                z_hold,
                rot_f,
                lock_yaw=lock_yaw,
                rot_gain=rg_eff,
                rot_weight=rw_eff,
                max_dq_rad=0.038,
                min_self_clr=0.022,
                safe_margin=0.018,
                min_table_clr_m=0.014,
                verts_sub=verts_sub,
                min_cam_clr_m=cam_min_eff,
                z_ceil=z_ref + 0.014,
            )
            sc_eff = min(sc, self._self_clr(self.env.data, "L"))
            if (
                (sc_eff < 0.023 and tyd >= 62.0)
                or (sc_eff < 0.019 and tyd >= 55.0)
                or (sc_eff < 0.012 and tyd >= 42.0)
            ):
                return f"sc_ho@{k}", q_L
            cam_ho_thr = (
                0.022
                if tyd >= 62.5
                else (
                    0.0165
                    if tyd >= 56.5
                    else (0.014 if (tyd < 57.5 and typ_rel < 0.045) else 0.0155)
                )
            )
            cam_ho_min_yaw = 49.5 if (early_cu_ramp and txp <= 0.850) else 47.0
            if (cam_clr < cam_ho_thr and tyd >= 53.0) or (
                cam_clr < 0.0135 and tyd >= cam_ho_min_yaw
            ):
                return f"cam_ho@{k}", q_L

            q_L = q_nxt
            self.env.command_arm("L", q_L, hold_contact=True)
            self.env.command_arm("R", q_R)
            self.env.command_gripper("L", grip_l_cmd)
            self.env.command_gripper("R", 1.0)
            step_cb(SkillPhase.ALIGN_TANK)

            if float(self.env.data.time) >= time_budget_s:
                return f"tout@{k}", q_L

        return "max1", q_L

    def _acquire_l_sidex_wide_relay(
        self,
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
    ) -> tuple[bool, int, float, float, np.ndarray]:
        """Widened-yaw ``side_x`` fallback used only when primary ``s0_north_relay`` clamp fails."""
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx["L"]
        th = self._th
        verts = self.env.task.flex_vertices_world("pos_y").reshape(
            self._nv, self._nu, 3
        )
        verts_sub = verts.reshape(-1, 3)[::2]
        best = None
        for c_rank, col in enumerate((4, 5, 6)):
            p_lip = verts[-1, col].copy()
            p_r5 = verts[-2, col].copy()
            p_r4 = verts[-3, col].copy()
            if float(p_lip[2]) - th < 0.050:
                continue
            for cu in (22.0, 28.0):
                for zy in (-26.0, -18.0, -34.0, -10.0, -2.0, 6.0):
                    rot = _rot_outward_c2b("L", zy, pitch_deg=5.0, cam_up_deg=cu)
                    x_ax, z_ax = rot[:, 0], rot[:, 2]
                    p_bite = 0.48 * p_r5 + 0.52 * p_r4
                    p_bite[2] = max(float(0.42 * p_lip[2] + 0.58 * p_r5[2]), th + 0.100)
                    p_pre = p_lip + 0.068 * x_ax - 0.055 * z_ax
                    p_pre[2] = max(float(p_lip[2]), th + 0.104)
                    p_hi = p_pre.copy()
                    p_hi[2] = max(float(p_pre[2]) + 0.11, th + 0.25)
                    q_seed = self.ik._best_wrist_seed(
                        "L", rot, "tcp", use_scratch_qpos=False
                    )
                    sb = self.ik.solve_arm_ik(
                        "L",
                        p_bite,
                        rot,
                        site_kind="tcp",
                        q_init=q_seed,
                        rot_weight=0.28,
                        max_iters=30,
                        pos_tol_m=0.009,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.016,
                        allow_reseed=True,
                    )
                    if sb.pos_err_m > 0.016 or sb.min_clearance_m < 0.016:
                        continue
                    sp_ = self.ik.solve_arm_ik(
                        "L",
                        p_pre,
                        rot,
                        site_kind="tcp",
                        q_init=sb.q,
                        rot_weight=0.28,
                        max_iters=22,
                        pos_tol_m=0.009,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.016,
                        allow_reseed=False,
                    )
                    if sp_.pos_err_m > 0.016 or sp_.min_clearance_m < 0.016:
                        continue
                    sh = self.ik.solve_arm_ik(
                        "L",
                        p_hi,
                        rot,
                        site_kind="tcp",
                        q_init=sp_.q,
                        rot_weight=0.20,
                        max_iters=22,
                        pos_tol_m=0.016,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.016,
                        allow_reseed=False,
                    )
                    d_sc.qpos[:] = self.env.data.qpos
                    d_sc.qpos[qadr] = sb.q
                    mujoco.mj_kinematics(self.env.model, d_sc)
                    scb = self._self_clr(d_sc, "L")
                    cfb = self._cam_flex_clr_exact(d_sc, "L", verts_sub)
                    tbb = self._table_clr(d_sc, "L")
                    d_sc.qpos[qadr] = sp_.q
                    mujoco.mj_kinematics(self.env.model, d_sc)
                    scp = self._self_clr(d_sc, "L")
                    cfp = self._cam_flex_clr_exact(d_sc, "L", verts_sub)
                    tbp = self._table_clr(d_sc, "L")
                    min_c = min(
                        sb.min_clearance_m,
                        sp_.min_clearance_m,
                        sh.min_clearance_m,
                        scb,
                        scp,
                    )
                    min_cf = min(cfb, cfp)
                    if min_c < 0.016 or min_cf < 0.015 or min(tbb, tbp) < 0.014:
                        continue
                    sc_val = (
                        min_c
                        + 0.55 * min(min_cf, 0.06)
                        - 3.5 * max(sb.pos_err_m, sp_.pos_err_m)
                        - 0.04 * c_rank
                    )
                    if best is None or sc_val > best[0]:
                        best = (sc_val, col, zy, cu, rot, sh.q.copy())
        if best is None:
            return False, -1, -10.0, 26.0, q_L
        _, col, zy, cu, rot, q_hi = best
        q_L = self._smooth_joint_move(
            "L", q_L, q_hi, q_R, 1.0, SkillPhase.RECOVERY, step_cb, max_step_rad=0.048
        )
        verts = self.env.task.flex_vertices_world("pos_y").reshape(
            self._nv, self._nu, 3
        )
        p_lip, p_r5, p_r4 = verts[-1, col], verts[-2, col], verts[-3, col]
        p_pre = p_lip + 0.068 * rot[:, 0] - 0.055 * rot[:, 2]
        p_pre[2] = max(float(p_lip[2]), th + 0.104)
        q_L = _move_cartesian_guarded(
            self.env,
            self.ik,
            "L",
            p_pre,
            rot,
            "tcp",
            1.0,
            SkillPhase.RECOVERY,
            step_cb,
            max_speed_mps=0.25,
            pos_tol_m=0.007,
            rot_tol_rad=0.15,
            max_steps=44,
            max_dq_rad=0.038,
            allow_tank_contact=False,
            safe_margin=0.018,
            hold_other_arm_q=q_R,
            q_init=q_L,
            min_table_clr_m=0.016,
        )
        verts = self.env.task.flex_vertices_world("pos_y").reshape(
            self._nv, self._nu, 3
        )
        p_lip, p_r5, p_r4 = verts[-1, col], verts[-2, col], verts[-3, col]
        p_bite = 0.48 * p_r5 + 0.52 * p_r4
        p_bite[2] = max(float(0.42 * p_lip[2] + 0.58 * p_r5[2]), th + 0.102)
        q_L = self._move_cartesian_hold(
            "L",
            p_bite,
            rot,
            q_L,
            q_R,
            1.0,
            SkillPhase.CLAMP,
            step_cb,
            max_speed_mps=0.16,
            pos_tol_m=0.007,
            max_steps=56,
            safe_margin=0.018,
            stop_on_force_n=22.0,
            hold_contact=True,
            min_table_clr_m=0.015,
        )
        for k in range(34):
            self.env.command_arm("L", q_L, hold_contact=True)
            self.env.command_arm("R", q_R)
            self.env.command_gripper("L", 0.0)
            self.env.command_gripper("R", 1.0)
            step_cb(SkillPhase.CLAMP)
            jaw = self.env.get_jaw_straddle("L", "pos_y")
            if (
                k >= 16
                and float(self.env.read_gripper_open_frac()[0]) <= 0.52
                and jaw["straddled"]
                and jaw["total_force_n"] >= 145.0
            ):
                break
        jaw = self.env.get_jaw_straddle("L", "pos_y")
        if jaw["straddled"] and jaw["total_force_n"] >= 85.0:
            return True, col, zy, cu, q_L
        return False, -1, -10.0, 26.0, q_L

    def _safe_unload_and_clear_l(
        self,
        q_L: np.ndarray,
        q_R: np.ndarray,
        col: int,
        base_y: float,
        step_cb: Callable[[SkillPhase], None],
        *,
        post_s1: bool = True,
        tuck_far_north: bool = False,
        fast_park: bool = False,
    ) -> np.ndarray:
        """Elastic unload, jaw open, camera/flex-safe outward pull, and reach-safe sky park."""
        sid = self.env.tcp_site_id["L"]
        jaw0 = self.env.get_jaw_straddle("L", "pos_y")
        already_free = (
            not jaw0["straddled"]
            and float(jaw0["total_force_n"]) < 2.0
            and float(np.linalg.norm(self._ext_force_world("L"))) < 3.0
        )
        n_el = 0 if already_free else (16 if post_s1 else 10)
        f_el = 2.2 if post_s1 else 3.0
        for _ in range(n_el):
            self.env.command_arm("L", q_L, hold_contact=True)
            self.env.command_arm("R", q_R)
            self.env.command_gripper("L", 0.0)
            self.env.command_gripper("R", 1.0)
            step_cb(SkillPhase.RETREAT)
            verts_el = self.env.task.flex_vertices_world("pos_y")[::2]
            if (
                float(np.linalg.norm(self._ext_force_world("L"))) < f_el
                or self._self_clr(self.env.data, "L") < 0.014
                or self._cam_flex_clr_exact(self.env.data, "L", verts_el) < 0.026
            ):
                break
        for k in range(36):
            self.env.command_arm("L", q_L, hold_contact=True)
            self.env.command_arm("R", q_R)
            self.env.command_gripper("L", 1.0)
            self.env.command_gripper("R", 1.0)
            step_cb(SkillPhase.RETREAT)
            open_f = float(self.env.read_gripper_open_frac()[0])
            jaw_fn = float(self.env.get_jaw_straddle("L", "pos_y")["total_force_n"])
            if k >= (6 if already_free else 12) and open_f >= 0.98 and jaw_fn < 0.2:
                break
            if already_free and jaw_fn < 0.2:
                verts_k = self.env.task.flex_vertices_world("pos_y")[::2]
                if self._cam_flex_clr_exact(self.env.data, "L", verts_k) < 0.026:
                    break
            if k >= 10 and open_f >= 0.82 and jaw_fn < 0.5:
                verts_k = self.env.task.flex_vertices_world("pos_y")[::2]
                if (
                    self._cam_flex_clr_exact(self.env.data, "L", verts_k) < 0.020
                    or self._self_clr(self.env.data, "L") < 0.012
                ):
                    break
        pc, rc = self.env.get_site_pose(sid)
        verts = self.env.task.flex_vertices_world("pos_y").reshape(
            self._nv, self._nu, 3
        )
        cam_clr_now = self._cam_flex_clr_exact(
            self.env.data, "L", verts.reshape(-1, 3)[::2]
        )
        u_out = verts[-1, col] - verts[0, col]
        u_out[2] = 0.0
        u_out = _normalize(u_out, np.array([-1.0, 0.0, 0.0]))
        p_out = pc + 0.125 * u_out
        sc_ret_now = self._self_clr(self.env.data, "L")
        if sc_ret_now < 0.026:
            p_out[0] = max(float(p_out[0]), float(pc[0]) + 0.010)
            p_out[1] = max(float(p_out[1]), float(pc[1]) + 0.060)
        else:
            p_out[0] = max(float(p_out[0]), min(float(pc[0]) - 0.035, 0.16))
        p_out[2] = float(pc[2]) + (
            0.032
            if (already_free and cam_clr_now < 0.030)
            else (0.022 if (post_s1 and cam_clr_now < 0.028) else 0.0)
        )
        q_L = self._move_cartesian_hold(
            "L",
            p_out,
            rc,
            q_L,
            q_R,
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.28,
            pos_tol_m=0.015,
            rot_tol_rad=0.28,
            max_steps=28,
            safe_margin=0.022,
            stop_on_force_n=22.0,
            hold_contact=True,
            min_table_clr_m=0.015,
            min_cam_clr_m=0.020,
        )
        if self._hand_flex_min_dist("L") < 0.055:
            pc_e, rc_e = self.env.get_site_pose(sid)
            p_out2 = pc_e + 0.085 * u_out
            p_out2[0] = max(float(p_out2[0]), min(float(pc_e[0]) - 0.035, 0.15))
            p_out2[2] = float(pc_e[2]) + (
                0.012 if (post_s1 and cam_clr_now < 0.028) else 0.0
            )
            q_L = self._move_cartesian_hold(
                "L",
                p_out2,
                rc_e,
                q_L,
                q_R,
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.26,
                pos_tol_m=0.015,
                rot_tol_rad=0.32,
                max_steps=22,
                safe_margin=0.022,
                stop_on_force_n=20.0,
                hold_contact=True,
                min_table_clr_m=0.015,
                min_cam_clr_m=0.020,
            )
        pc2, rc2 = self.env.get_site_pose(sid)
        # When far North near the +Y reach shell without a straddle, tuck Y/X inward for clear lift.
        far_north = tuck_far_north and (float(pc2[1]) - base_y) > 0.56
        x_up = min(float(pc2[0]), 0.30) if far_north else float(pc2[0])
        y_up = min(float(pc2[1]), base_y + 0.52) if far_north else float(pc2[1])
        p_up = np.array(
            [x_up, y_up, max(float(pc2[2]) + 0.25, self._th + 0.45)],
            dtype=np.float64,
        )
        q_L = self._move_cartesian_hold(
            "L",
            p_up,
            rc2,
            q_L,
            q_R,
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=(0.48 if fast_park else 0.42)
            if post_s1
            else (0.40 if fast_park else 0.34),
            pos_tol_m=(0.030 if fast_park else 0.025)
            if post_s1
            else (0.030 if fast_park else 0.025),
            rot_tol_rad=(0.38 if fast_park else 0.35)
            if post_s1
            else (0.38 if fast_park else 0.35),
            max_steps=30
            if far_north
            else ((16 if fast_park else 20) if post_s1 else (22 if fast_park else 26)),
            safe_margin=0.026,
            stop_on_force_n=None,
            hold_contact=False,
        )
        pc3, rc3 = self.env.get_site_pose(sid)
        p_park = np.array(
            [
                0.32,
                max(float(pc3[1]), base_y + 0.36),
                max(float(pc3[2]), self._th + 0.48),
            ]
        )
        q_L = self._move_cartesian_hold(
            "L",
            p_park,
            rc3,
            q_L,
            q_R,
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=(0.50 if fast_park else 0.44)
            if post_s1
            else (0.42 if fast_park else 0.36),
            pos_tol_m=(0.040 if fast_park else 0.032)
            if post_s1
            else (0.040 if fast_park else 0.032),
            rot_tol_rad=(0.48 if fast_park else 0.45)
            if post_s1
            else (0.48 if fast_park else 0.45),
            max_steps=(14 if fast_park else 16)
            if post_s1
            else (18 if fast_park else 22),
            safe_margin=0.028,
            stop_on_force_n=None,
            hold_contact=False,
        )
        return q_L

    # ------------------------------------------------------------ Stage 2 (R arm)
    def _plan_r_stage2(
        self,
        cand_cols: tuple[int, ...] | None = None,
        *,
        dz_corr: float = 0.0,
        min_clr_m: float = 0.015,
        bite_extra_m: float = 0.0,
    ) -> dict[str, Any] | None:
        """Vertical-jaw R Stage-2 planner preferring cu=24..30 deg for clean Attempt-0 straddle."""
        cols = self.cfg.s2_r_cols if cand_cols is None else cand_cols
        verts = self.env.task.flex_vertices_world("pos_y").reshape(
            self._nv, self._nu, 3
        )
        verts_sub = verts.reshape(-1, 3)[::2]
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx["R"]
        th = self._th

        best: dict[str, Any] | None = None
        best_score = -1e9
        _, _, tyaw_cur, _ = self.env.get_tank_pose_se2()
        tyaw_cur_deg = math.degrees(tyaw_cur)

        for c_rank, col in enumerate(cols):
            if col == 3 and (best is not None or tyaw_cur_deg < 48.0):
                continue
            p_lip = verts[-1, col].copy()
            p_r5 = verts[-2, col].copy()
            p_r4 = verts[-3, col].copy()
            p_seam = verts[0, col].copy()
            if float(p_lip[2]) - th < 0.055 or float(p_lip[0]) < 0.13:
                continue
            u_in = p_seam - p_lip
            u_in[2] = 0.0
            u_in = _normalize(u_in, np.array([1.0, 0.0, 0.0], dtype=np.float64))
            zy_nom = math.degrees(math.atan2(float(u_in[1]), float(u_in[0])))

            zy_cands = [
                float(np.clip(zy_nom, -12.0, 72.0)),
                40.0,
                50.0,
                30.0,
                60.0,
                20.0,
                70.0,
                10.0,
                0.0,
            ]
            cu_cands = (24.0, 30.0, 36.0, 44.0)

            for cu in cu_cands:
                for zy in zy_cands:
                    rot = _rot_outward_c2b("R", zy, pitch_deg=5.0, cam_up_deg=cu)
                    z_ax = rot[:, 2]
                    if float(np.dot(z_ax[:2], u_in[:2])) < 0.24:
                        continue
                    p_pre = p_lip - 0.068 * z_ax
                    p_pre[2] = max(float(p_lip[2]) - 0.004 + dz_corr, th + 0.092)
                    p_bite = 0.42 * p_r5 + 0.58 * p_r4 + float(bite_extra_m) * z_ax
                    p_bite[2] = max(
                        float(0.42 * p_r5[2] + 0.58 * p_r4[2]) - 0.004 + dz_corr,
                        th + 0.092,
                    )
                    p_hi = p_pre.copy()
                    p_hi[2] = max(float(p_pre[2]) + 0.16, th + 0.36)

                    q_seed = self.ik._best_wrist_seed(
                        "R", rot, "tcp", use_scratch_qpos=False
                    )
                    sb = self.ik.solve_arm_ik(
                        "R",
                        p_bite,
                        rot,
                        site_kind="tcp",
                        q_init=q_seed,
                        rot_weight=0.34,
                        max_iters=32,
                        pos_tol_m=0.008,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.014,
                        allow_reseed=True,
                    )
                    if sb.pos_err_m > 0.012 or sb.min_clearance_m < min_clr_m:
                        continue
                    sp_ = self.ik.solve_arm_ik(
                        "R",
                        p_pre,
                        rot,
                        site_kind="tcp",
                        q_init=sb.q,
                        rot_weight=0.34,
                        max_iters=22,
                        pos_tol_m=0.008,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.014,
                        allow_reseed=False,
                    )
                    if sp_.pos_err_m > 0.012 or sp_.min_clearance_m < min_clr_m:
                        continue
                    sh = self.ik.solve_arm_ik(
                        "R",
                        p_hi,
                        rot,
                        site_kind="tcp",
                        q_init=sp_.q,
                        rot_weight=0.22,
                        max_iters=22,
                        pos_tol_m=0.020,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.015,
                        allow_reseed=False,
                    )
                    if sh.min_clearance_m < 0.015:
                        continue
                    d_sc.qpos[:] = self.env.data.qpos
                    d_sc.qpos[qadr] = sb.q
                    mujoco.mj_kinematics(self.env.model, d_sc)
                    scb = self._self_clr(d_sc, "R")
                    cfb = self._cam_flex_clr_exact(d_sc, "R", verts_sub)
                    tbb = self._table_clr(d_sc, "R")
                    d_sc.qpos[qadr] = sp_.q
                    mujoco.mj_kinematics(self.env.model, d_sc)
                    scp = self._self_clr(d_sc, "R")
                    cfp = self._cam_flex_clr_exact(d_sc, "R", verts_sub)
                    tbp = self._table_clr(d_sc, "R")
                    sch = 1.0
                    if col == 3:
                        d_sc.qpos[qadr] = sh.q
                        mujoco.mj_kinematics(self.env.model, d_sc)
                        sch = self._self_clr(d_sc, "R")
                    min_c = min(
                        sb.min_clearance_m,
                        sp_.min_clearance_m,
                        sh.min_clearance_m,
                        scb,
                        scp,
                        sch,
                    )
                    min_cf = min(cfb, cfp)
                    req_cf = 0.022 if col == 3 else 0.018
                    if (
                        min_c < min_clr_m
                        or (col == 3 and min(scb, scp, sch) < 0.020)
                        or min_cf < req_cf
                        or min(tbb, tbp) < 0.014
                    ):
                        continue
                    max_e = max(sb.pos_err_m, sp_.pos_err_m)
                    cu_bonus = 0.022 if cu <= 30.0 else (0.010 if cu <= 36.0 else 0.0)
                    align_bonus = 0.012 * float(np.dot(z_ax[:2], u_in[:2]))
                    score = (
                        min_c
                        + 0.45 * min(min_cf, 0.05)
                        + cu_bonus
                        + align_bonus
                        - 3.0 * max_e
                        - 0.045 * c_rank
                    )
                    if score > best_score:
                        best_score = score
                        best = {
                            "col": int(col),
                            "zy": float(zy),
                            "cu": float(cu),
                            "rot": rot,
                            "q_hi": sh.q.copy(),
                            "p_hi": p_hi.copy(),
                            "p_pre": p_pre,
                            "p_bite": p_bite,
                            "clr_m": float(min_c),
                            "cam_fl_m": float(min_cf),
                        }
                if (
                    best is not None
                    and c_rank == 0
                    and best["cu"] <= 30.0
                    and best["clr_m"] >= 0.020
                ):
                    break
            if best is not None and c_rank == 0 and best["clr_m"] >= 0.020:
                break
        if best is not None:
            return best
        return self._plan_r_stage2_fallback(
            dz_corr=dz_corr, min_clr_m=min_clr_m, bite_extra_m=bite_extra_m
        )

    def _plan_r_stage2_fallback(
        self,
        *,
        dz_corr: float = 0.0,
        min_clr_m: float = 0.015,
        bite_extra_m: float = 0.0,
    ) -> dict[str, Any] | None:
        """Widened R Stage-2 fallback with capped ``p_hi`` height and shallow-lip second pass."""
        _, _, tyaw_cur, _ = self.env.get_tank_pose_se2()
        if math.degrees(tyaw_cur) < 40.5:
            return None
        verts = self.env.task.flex_vertices_world("pos_y").reshape(
            self._nv, self._nu, 3
        )
        verts_all = verts.reshape(-1, 3)
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx["R"]
        th = self._th

        for shallow, pre_off in ((False, 0.068), (True, 0.068), (True, 0.052)):
            best: dict[str, Any] | None = None
            best_score = -1e9
            cols = (4, 3, 5) if shallow else (4, 5, 3, 6)
            for c_rank, col in enumerate(cols):
                p_lip = verts[-1, col].copy()
                p_r5 = verts[-2, col].copy()
                p_r4 = verts[-3, col].copy()
                p_seam = verts[0, col].copy()
                if float(p_lip[2]) - th < 0.055 or float(p_lip[0]) < 0.13:
                    continue
                u_in = p_seam - p_lip
                u_in[2] = 0.0
                u_in = _normalize(u_in, np.array([1.0, 0.0, 0.0], dtype=np.float64))
                zy_nom = math.degrees(math.atan2(float(u_in[1]), float(u_in[0])))
                if shallow:
                    cu_cands = (24.0, 32.0, 40.0, 48.0)
                    zy_cands = [55.0, 65.0, 70.0, 45.0, 75.0, 35.0, 82.0, 25.0, 15.0]
                else:
                    cu_cands = (24.0, 30.0, 38.0, 46.0)
                    zy_cands = [
                        float(np.clip(zy_nom, -15.0, 85.0)),
                        float(np.clip(zy_nom + 10.0, -15.0, 85.0)),
                        float(np.clip(zy_nom - 10.0, -15.0, 85.0)),
                        50.0,
                        60.0,
                        40.0,
                        70.0,
                        30.0,
                        80.0,
                        20.0,
                        10.0,
                        0.0,
                        -10.0,
                    ]
                for cu in cu_cands:
                    for zy in zy_cands:
                        rot = _rot_outward_c2b("R", zy, pitch_deg=5.0, cam_up_deg=cu)
                        z_ax = rot[:, 2]
                        if float(np.dot(z_ax[:2], u_in[:2])) < (
                            0.12 if shallow else 0.22
                        ):
                            continue
                        p_pre = p_lip - pre_off * z_ax
                        p_pre[2] = max(float(p_lip[2]) - 0.004 + dz_corr, th + 0.092)
                        if shallow:
                            p_bite = (
                                0.30 * p_lip + 0.70 * p_r5 + float(bite_extra_m) * z_ax
                            )
                            p_bite[2] = max(
                                float(0.35 * p_lip[2] + 0.65 * p_r5[2])
                                - 0.004
                                + dz_corr,
                                th + 0.092,
                            )
                            p_hi = p_pre.copy()
                            p_hi[2] = min(
                                max(float(p_pre[2]) + 0.11, th + 0.34), th + 0.42
                            )
                        else:
                            p_bite = (
                                0.42 * p_r5 + 0.58 * p_r4 + float(bite_extra_m) * z_ax
                            )
                            p_bite[2] = max(
                                float(0.42 * p_r5[2] + 0.58 * p_r4[2])
                                - 0.004
                                + dz_corr,
                                th + 0.092,
                            )
                            p_hi = p_pre.copy()
                            p_hi[2] = min(
                                max(float(p_pre[2]) + 0.12, th + 0.34), th + 0.40
                            )

                        q_seed = self.ik._best_wrist_seed(
                            "R", rot, "tcp", use_scratch_qpos=False
                        )
                        rw = 0.26 if shallow else 0.30
                        err_lim = 0.014 if shallow else 0.013
                        sb = self.ik.solve_arm_ik(
                            "R",
                            p_bite,
                            rot,
                            site_kind="tcp",
                            q_init=q_seed,
                            rot_weight=rw,
                            max_iters=32,
                            pos_tol_m=0.010 if shallow else 0.009,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.015,
                            allow_reseed=True,
                        )
                        if sb.pos_err_m > err_lim or sb.min_clearance_m < min_clr_m:
                            continue
                        sp_ = self.ik.solve_arm_ik(
                            "R",
                            p_pre,
                            rot,
                            site_kind="tcp",
                            q_init=sb.q,
                            q_ref_bias=sb.q,
                            rot_weight=rw,
                            max_iters=22,
                            pos_tol_m=0.010 if shallow else 0.009,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.015,
                            allow_reseed=False,
                        )
                        if sp_.pos_err_m > err_lim or sp_.min_clearance_m < min_clr_m:
                            continue
                        sh = self.ik.solve_arm_ik(
                            "R",
                            p_hi,
                            rot,
                            site_kind="tcp",
                            q_init=sp_.q,
                            q_ref_bias=sp_.q,
                            rot_weight=0.18 if shallow else 0.20,
                            max_iters=22,
                            pos_tol_m=0.028 if shallow else 0.025,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.016,
                            allow_reseed=False,
                        )
                        if sh.min_clearance_m < 0.016:
                            continue
                        ok_all = True
                        min_c = min(
                            sb.min_clearance_m, sp_.min_clearance_m, sh.min_clearance_m
                        )
                        min_cf = 1.0
                        for q_chk in (
                            sb.q,
                            sp_.q,
                            0.5 * (sp_.q + sb.q),
                            0.5 * (sh.q + sp_.q),
                        ):
                            d_sc.qpos[:] = self.env.data.qpos
                            d_sc.qpos[qadr] = q_chk
                            mujoco.mj_kinematics(self.env.model, d_sc)
                            sc_ = self._self_clr(d_sc, "R")
                            cf_ = self._cam_flex_clr_exact(d_sc, "R", verts_all)
                            tb_ = self._table_clr(d_sc, "R")
                            tk_ = self.ik.min_clearance(
                                d_sc, "R", allow_tank_contact=False
                            )
                            min_c = min(min_c, sc_, tk_)
                            min_cf = min(min_cf, cf_)
                            if min_c < min_clr_m or cf_ < 0.015 or tb_ < 0.014:
                                ok_all = False
                                break
                        if not ok_all:
                            continue
                        score = (
                            min_c
                            + 0.45 * min(min_cf, 0.05)
                            - 3.0 * max(sb.pos_err_m, sp_.pos_err_m)
                            - 0.045 * c_rank
                        )
                        if score > best_score:
                            best_score = score
                            best = {
                                "col": int(col),
                                "zy": float(zy),
                                "cu": float(cu),
                                "rot": rot,
                                "q_hi": sh.q.copy(),
                                "p_hi": p_hi.copy(),
                                "p_pre": p_pre,
                                "p_bite": p_bite,
                                "clr_m": float(min_c),
                                "cam_fl_m": float(min_cf),
                                "shallow": bool(shallow),
                                "pre_off": float(pre_off),
                            }
                if best is not None and c_rank == 0 and best["clr_m"] >= 0.020:
                    return best
            if best is not None:
                return best
        return None

    def _acquire_r_stage2_clamp(
        self,
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_retries: int = 2,
        fast_acq: bool = False,
    ) -> tuple[bool, int, float, float, np.ndarray]:
        """Compact-gripper approach (0.45 -> open 1.0 at p_pre) + oblique-droop-aware R clamp."""
        th = self._th
        dz_corr = 0.0
        bite_extra = 0.0
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx["R"]
        lo_r, hi_r = self.ik.arm_limits["R"]

        need_sc_guard = False
        plan0 = self._plan_r_stage2(min_clr_m=0.0145)
        if plan0 is not None:
            direct_sc = self._segment_min_self_clr("R", q_R, plan0["q_hi"], n=17)
            d_sc.qpos[:] = self.env.data.qpos
            d_sc.qpos[qadr] = plan0["q_hi"]
            mujoco.mj_kinematics(self.env.model, d_sc)
            qhi_sc = self._self_clr(d_sc, "R")
            if direct_sc < 0.055 or qhi_sc < 0.040 or int(plan0["col"]) == 3:
                for _ in range(16):
                    if float(self.env.read_gripper_open_frac()[1]) <= 0.15:
                        break
                    self.env.command_arm("R", q_R)
                    self.env.command_arm("L", q_L)
                    self.env.command_gripper("R", 0.0)
                    self.env.command_gripper("L", 1.0)
                    step_cb(SkillPhase.APPROACH)
            if direct_sc < 0.036 or qhi_sc < 0.026 or int(plan0["col"]) == 3:
                need_sc_guard = True
                q_mid = 0.5 * (q_R + plan0["q_hi"])
                wps = [self._q_hi["R"]]
                for dq0 in (-0.35, 0.0, 0.35):
                    for dq1 in (-0.35, -0.15, 0.15):
                        for dq2 in (-0.35, 0.0, 0.35):
                            c = q_mid.copy()
                            c[0] += dq0
                            c[1] += dq1
                            c[2] += dq2
                            wps.append(np.clip(c, lo_r + 0.05, hi_r - 0.05))
                best_wp = None
                best_sc = direct_sc
                for wp in wps:
                    sc2 = min(
                        self._segment_min_self_clr("R", q_R, wp, n=11),
                        self._segment_min_self_clr("R", wp, plan0["q_hi"], n=11),
                    )
                    if sc2 > best_sc:
                        best_sc = sc2
                        best_wp = wp
                if best_wp is not None and best_sc > direct_sc:
                    q_R = self._smooth_joint_move(
                        "R",
                        q_R,
                        best_wp,
                        q_L,
                        0.0,
                        SkillPhase.APPROACH,
                        step_cb,
                        max_step_rad=0.040,
                        min_self_clr=0.028,
                        wri_step_rad=0.076 if fast_acq else 0.072,
                    )

        for attempt in range(max_retries + 1):
            plan = self._plan_r_stage2(
                dz_corr=dz_corr, min_clr_m=0.0145, bite_extra_m=bite_extra
            )
            if plan is None:
                return False, -1, 0.0, 30.0, q_R
            col = int(plan["col"])
            zy = float(plan["zy"])
            cu = float(plan["cu"])
            rot = plan["rot"]
            ph = SkillPhase.APPROACH if attempt == 0 else SkillPhase.RECOVERY
            sm = min(0.015, max(0.013, float(plan["clr_m"]) - 0.002))

            # Closed jaws during free-air transit keep R finger1 silicone pad clear of torso_link.
            grip_app = 0.0 if attempt == 0 else 1.0
            if attempt == 0:
                q_R = self._smooth_joint_move(
                    "R",
                    q_R,
                    plan["q_hi"],
                    q_L,
                    grip_app,
                    ph,
                    step_cb,
                    max_step_rad=0.038
                    if need_sc_guard
                    else (0.060 if fast_acq else 0.056),
                    min_self_clr=0.028 if need_sc_guard else None,
                    wri_step_rad=(0.076 if need_sc_guard else 0.080)
                    if fast_acq
                    else 0.072,
                )

            verts = self.env.task.flex_vertices_world("pos_y").reshape(
                self._nv, self._nu, 3
            )
            p_lip, p_r5, p_r4 = verts[-1, col], verts[-2, col], verts[-3, col]
            droop_m = float(p_r4[2]) - float(p_lip[2])
            is_shallow_plan = bool(plan.get("shallow", False))
            is_oblique_droop = is_shallow_plan or (
                (col == 4) and (droop_m > 0.012) and (zy >= 45.0)
            )
            z_bias = -0.004 if is_oblique_droop else -0.001

            pre_off = float(plan.get("pre_off", 0.068))
            p_pre = p_lip - pre_off * rot[:, 2]
            p_pre[2] = max(float(p_lip[2]) + z_bias + dz_corr, th + 0.092)
            q_R = self._move_cartesian_hold(
                "R",
                p_pre,
                rot,
                q_R,
                q_L,
                grip_app,
                ph,
                step_cb,
                max_speed_mps=0.33 if fast_acq else 0.28,
                pos_tol_m=0.007,
                rot_tol_rad=0.14,
                max_steps=38 if fast_acq else 42,
                safe_margin=sm,
                stop_on_force_n=14.0,
                hold_contact=False,
                min_table_clr_m=0.015,
            )

            if attempt == 0:
                for k in range(28 if fast_acq else 30):
                    self.env.command_arm("R", q_R, hold_contact=True)
                    self.env.command_arm("L", q_L)
                    self.env.command_gripper("R", 1.0)
                    self.env.command_gripper("L", 1.0)
                    step_cb(SkillPhase.APPROACH)
                    if k >= (8 if fast_acq else 10) and float(
                        self.env.read_gripper_open_frac()[1]
                    ) >= (0.94 if fast_acq else 0.96):
                        break

            verts = self.env.task.flex_vertices_world("pos_y").reshape(
                self._nv, self._nu, 3
            )
            p_lip, p_r5, p_r4 = verts[-1, col], verts[-2, col], verts[-3, col]
            if is_oblique_droop:
                p_mid = p_lip - 0.012 * rot[:, 2]
                p_mid[2] = max(
                    float(0.80 * p_lip[2] + 0.20 * p_r5[2]) + z_bias + dz_corr,
                    th + 0.092,
                )
            else:
                p_bite0 = 0.35 * p_r5 + 0.65 * p_r4 + float(bite_extra) * rot[:, 2]
                p_bite0[2] = max(
                    float(0.35 * p_r5[2] + 0.65 * p_r4[2]) + z_bias + dz_corr,
                    th + 0.092,
                )
                p_mid = 0.50 * p_pre + 0.50 * p_bite0
                p_mid[2] = p_bite0[2]
            q_R = self._move_cartesian_hold(
                "R",
                p_mid,
                rot,
                q_R,
                q_L,
                1.0,
                SkillPhase.CLAMP,
                step_cb,
                max_speed_mps=0.17,
                pos_tol_m=0.008,
                max_steps=28 if is_oblique_droop else 26,
                safe_margin=sm,
                stop_on_force_n=15.0,
                hold_contact=True,
                min_table_clr_m=0.014,
            )

            verts = self.env.task.flex_vertices_world("pos_y").reshape(
                self._nv, self._nu, 3
            )
            p_lip, p_r5, p_r4 = verts[-1, col], verts[-2, col], verts[-3, col]
            if is_shallow_plan:
                p_bite = 0.25 * p_lip + 0.75 * p_r5 + float(bite_extra) * rot[:, 2]
                p_bite[2] = max(
                    float(0.35 * p_lip[2] + 0.65 * p_r5[2]) + z_bias + dz_corr,
                    th + 0.092,
                )
            elif col == 3:
                p_bite = 0.42 * p_r5 + 0.58 * p_r4 + float(bite_extra) * rot[:, 2]
                p_bite[2] = max(
                    float(0.42 * p_r5[2] + 0.58 * p_r4[2]) + z_bias + dz_corr,
                    th + 0.092,
                )
            else:
                p_bite = 0.30 * p_r5 + 0.70 * p_r4 + float(bite_extra) * rot[:, 2]
                if is_oblique_droop:
                    p_bite[2] = max(
                        float(0.40 * p_lip[2] + 0.60 * p_r5[2]) + z_bias + dz_corr,
                        th + 0.092,
                    )
                else:
                    p_bite[2] = max(
                        float(0.32 * p_r5[2] + 0.68 * p_r4[2]) + z_bias + dz_corr,
                        th + 0.092,
                    )
            q_R = self._move_cartesian_hold(
                "R",
                p_bite,
                rot,
                q_R,
                q_L,
                1.0,
                SkillPhase.CLAMP,
                step_cb,
                max_speed_mps=0.15,
                pos_tol_m=0.007,
                max_steps=38,
                safe_margin=sm,
                stop_on_force_n=14.0 if col == 3 else 18.0,
                hold_contact=True,
                min_table_clr_m=0.014,
            )

            for k in range(44):
                self.env.command_arm("R", q_R, hold_contact=True)
                self.env.command_arm("L", q_L)
                self.env.command_gripper("R", 0.0)
                self.env.command_gripper("L", 1.0)
                step_cb(SkillPhase.CLAMP)
                jaw = self.env.get_jaw_straddle("R", "pos_y")
                if (
                    k >= 16
                    and float(self.env.read_gripper_open_frac()[1]) <= 0.45
                    and jaw["straddled"]
                    and jaw["total_force_n"] >= 135.0
                ):
                    break

            jaw = self.env.get_jaw_straddle("R", "pos_y")
            min_fn = 55.0 if attempt == 0 else 20.0
            if jaw["straddled"] and jaw["total_force_n"] >= min_fn:
                return True, col, zy, cu, q_R

            for k in range(34):
                self.env.command_arm("R", q_R, hold_contact=True)
                self.env.command_arm("L", q_L)
                self.env.command_gripper("R", 1.0)
                self.env.command_gripper("L", 1.0)
                step_cb(SkillPhase.RECOVERY)
                if (
                    k >= 12
                    and float(self.env.read_gripper_open_frac()[1]) >= 0.98
                    and self.env.get_jaw_straddle("R", "pos_y")["total_force_n"] < 0.2
                ):
                    break
            pc, rc = self.env.get_site_pose(self.env.tcp_site_id["R"])
            z_h = _normalize(np.array([float(rc[0, 2]), float(rc[1, 2]), 0.0]))
            pout = pc - 0.085 * z_h
            pout[2] = float(pc[2])
            q_R = self._move_cartesian_hold(
                "R",
                pout,
                rc,
                q_R,
                q_L,
                1.0,
                SkillPhase.RECOVERY,
                step_cb,
                max_speed_mps=0.22,
                pos_tol_m=0.012,
                max_steps=26,
                safe_margin=sm,
                stop_on_force_n=35.0,
                hold_contact=True,
                min_table_clr_m=0.014,
            )
            n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
            if n2 > 0 and n1 == 0:
                dz_corr = max(-0.018, dz_corr - 0.010)
            elif n1 > 0 and n2 == 0:
                dz_corr = min(0.018, dz_corr + 0.010)
            else:
                bite_extra = min(0.018, bite_extra + 0.010)

        return False, -1, 0.0, 30.0, q_R

    def _run_stage2_r_finish(
        self,
        col: int,
        zy_init: float,
        cu: float,
        q_L: np.ndarray,
        q_R: np.ndarray,
        basin: FeasibleBasinSpec,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_ticks: int = 340,
        rnw2_end_cap_s: float = 27.6,
        fast_s2: bool = False,
    ) -> tuple[str, np.ndarray]:
        """Stage-2 R-arm CCW finish with adaptive pullout cap targeting strict Mode-M1 basin."""
        phi_s = math.atan2(
            float(self._verts_local[0, col, 1]), float(self._verts_local[0, col, 0])
        )
        p_c0, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
        verts0 = self.env.task.flex_vertices_world("pos_y").reshape(
            self._nv, self._nu, 3
        )
        z_ref = float(np.clip(float(p_c0[2]), self._th + 0.096, self._th + 0.218))
        z_hold = z_ref
        slip = 0
        verts_sub = verts0.reshape(-1, 3)[::2]
        need_nw = False
        ty0_s2_rel = float(self.env.get_tank_pose_se2()[1]) - float(basin.center_y)
        vy_ema = 0.0
        fm_ema = 12.0
        low_fric_glide = False

        for k in range(max_ticks):
            if k % 3 == 0:
                verts_sub = self.env.task.flex_vertices_world("pos_y")[::2]
            tx, ty, tyaw, tilt = self.env.get_tank_pose_se2()
            tyd = math.degrees(tyaw)
            vx, vy, wz = self.env.get_tank_vel_se2()
            vy_ema = 0.85 * vy_ema + 0.15 * vy
            vn = math.hypot(vx, vy)
            txp = tx + vx * vn / (2.0 * self.cfg.a_coast_lin)
            typ = ty + vy * vn / (2.0 * self.cfg.a_coast_lin)
            yawp = _wrap_angle(tyaw + wz * abs(wz) / (2.0 * self.cfg.a_coast_yaw))
            yawp_deg = math.degrees(yawp)

            ex = basin.center_x - txp
            ey = basin.center_y - typ
            eyaw = _wrap_angle(basin.center_yaw_rad - yawp)
            eyaw_deg = math.degrees(eyaw)

            if abs(ex) <= 0.018 and abs(ey) <= 0.024 and abs(eyaw_deg) <= 2.0:
                return f"convM1@{k}", q_R
            if (
                abs(ex) <= 0.026
                and -0.025 <= ey <= 0.032
                and abs(eyaw_deg) <= 3.2
                and yawp_deg >= 87.2
                and tyd >= 86.2
            ):
                return f"convM1m@{k}", q_R
            if (
                abs(ex) <= 0.031
                and 0.020 <= ey <= 0.0385
                and yawp_deg >= self.cfg.s2_convm1s_min_yaw_deg
            ):
                return f"convM1s@{k}", q_R
            if (
                float(self.env.data.time) >= 27.1
                and abs(ex) <= 0.032
                and abs(ey) <= 0.037
                and abs(eyaw_deg) <= 4.25
            ):
                return f"convM1t@{k}", q_R
            ycap_lim = 93.4 if ey < -0.030 else (93.2 if ey > 0.032 else 92.6)
            if yawp_deg >= ycap_lim:
                if (
                    ey > 0.030
                    and float(self.env.data.time) < self.cfg.s2_nw_recovery_time_cap_s
                ):
                    need_nw = True
                    break
                return f"yaw_cap@{k}", q_R
            if ey > 0.032 and yawp_deg >= 89.0 and float(self.env.data.time) >= 24.9:
                need_nw = True
                break
            if (
                ey > 0.042
                and yawp_deg >= 90.5
                and float(self.env.data.time) < self.cfg.s2_nw_recovery_time_cap_s
            ):
                need_nw = True
                break

            jaw = self.env.get_jaw_straddle("R", "pos_y")
            if not jaw["straddled"] and jaw["total_force_n"] < 4.0 and k > 15:
                slip += 1
                if slip >= 6:
                    return f"slip2@{k}", q_R
            else:
                slip = 0

            ang_r = tyaw + phi_s
            e_rad = np.array([math.cos(ang_r), math.sin(ang_r)], dtype=np.float64)
            e_tan = np.array([-math.sin(ang_r), math.cos(ang_r)], dtype=np.float64)

            if tyd < 86.8:
                rem_yaw = max(0.20, basin.center_yaw_rad - tyaw)
                kx_bias = 9.0 if ex < -0.028 else 5.8
                x_bias = kx_bias * (ex / rem_yaw)
                # u_y = sin(ang_r + alpha) => d(u_y)/d(alpha) = cos(ang_r + alpha).
                duy_da = math.cos(ang_r + math.radians(88.5))
                y_bias = (
                    float(np.clip(1.6 * duy_da * (ey / rem_yaw), -0.35, 0.25))
                    if (txp <= 0.855 or ey < 0.0)
                    else 0.0
                )
                a_max = (
                    math.radians(128.0)
                    if (col == 3 and ex > 0.065 and tyd >= 62.0)
                    else (
                        math.radians(114.0)
                        if (ex > 0.035 and tyd >= 62.0)
                        else (math.radians(101.0) if ex > 0.025 else math.radians(96.0))
                    )
                )
                a_min = (
                    math.radians(74.0)
                    if (ey > 0.015 and ex > -0.022)
                    else math.radians(52.0)
                )
                alpha = float(
                    np.clip(
                        math.radians(88.5) + x_bias + y_bias,
                        a_min,
                        a_max,
                    )
                )
                u = math.cos(alpha) * e_rad + math.sin(alpha) * e_tan
            else:
                if abs(ex) <= 0.0315 and -0.034 <= ey <= 0.035 and abs(eyaw_deg) <= 3.8:
                    return f"convM1e@{k}", q_R
                if ex < -0.012:
                    u = _normalize(0.72 * e_rad + 0.69 * e_tan)
                elif ey < -0.034 and ex < 0.013:
                    u = _normalize(0.86 * e_rad + 0.51 * e_tan)
                elif ey < -0.034:
                    u = _normalize(0.05 * e_rad + 0.999 * e_tan)
                elif ey < -0.024:
                    u = _normalize(0.20 * e_rad + 0.980 * e_tan)
                elif ex > 0.015 or ey > 0.015:
                    u = _normalize(-0.20 * e_rad + 0.980 * e_tan)
                elif eyaw > 0.0:
                    u = _normalize(0.05 * e_rad + 0.998 * e_tan)
                else:
                    return f"done2@{k}", q_R

            if txp <= 0.75 and float(u[0]) < 0.0:
                u = _normalize(np.array([0.0, min(float(u[1]), -0.8)]))

            _, rc = self.env.get_site_pose(self.env.tcp_site_id["R"])
            z_h = _normalize(np.array([float(rc[0, 2]), float(rc[1, 2])]))
            po_z = float(np.dot(u, -z_h))
            po_cap = float(np.clip(0.52 + 6.0 * (txp - 0.820), 0.46, 0.78))
            if ey < -0.034 and tyd >= 85.0:
                po_cap = max(po_cap, 0.84)
            elif ey < -0.024 and tyd >= 76.0:
                po_cap = max(po_cap, 0.78)
            elif (
                low_fric_glide
                and ty0_s2_rel < 0.072
                and not fast_s2
                and (typ - float(basin.center_y)) < 0.035
                and tyd < 86.8
                and float(self.env.data.time) < 22.8
            ):
                po_cap = max(po_cap, 0.80)
            if po_z > po_cap:
                u_perp = u - po_z * (-z_h)
                np_len = float(np.linalg.norm(u_perp))
                if np_len > 1e-4:
                    u_perp = u_perp / np_len
                else:
                    t1 = np.array([float(z_h[1]), -float(z_h[0])])
                    u_perp = t1 if float(np.dot(t1, e_tan)) >= 0.0 else -t1
                u = math.sqrt(1.0 - po_cap * po_cap) * u_perp + po_cap * (-z_h)

            fw = self._ext_force_world("R")
            fm = float(np.linalg.norm(fw))
            if k >= 5:
                fm_ema = 0.85 * fm_ema + 0.15 * fm
            if k >= 6 and (
                vy_ema < -0.026 or (fm_ema < 9.8 and (vn > 0.018 or wz > 0.10))
            ):
                low_fric_glide = True
            fw_z = float(fw[2])
            z_hold = self._update_compliant_z(z_hold, z_ref, fw_z)

            ramp = min(1.0, (k + 1) / 8.0)
            errc = abs(ex) + 0.50 * abs(ey) + 0.42 * abs(eyaw)
            vmax_s2 = (
                0.355
                if (fast_s2 and tyd < 81.0)
                else (
                    0.335
                    if (fast_s2 and tyd < 84.0)
                    else (
                        0.295
                        if (float(self.env.data.time) >= 22.0 and tyd < 78.0)
                        else (
                            0.280
                            if float(self.env.data.time) >= 20.0
                            else self.cfg.s2_v_max_mps
                        )
                    )
                )
            )
            if (
                low_fric_glide
                and ty0_s2_rel < 0.072
                and not fast_s2
                and (typ - float(basin.center_y)) < 0.068
                and tyd < 86.8
                and float(self.env.data.time) < 22.8
            ):
                vmax_s2 = min(vmax_s2, 0.098)
            spd = float(np.clip(0.055 + 1.35 * errc, 0.055, vmax_s2)) * ramp
            if tyd >= 86.8 and ey < -0.034:
                spd = min(spd, 0.088)
            elif tyd >= 84.5 and ey > 0.015:
                spd = min(spd, 0.068)
            elif tyd >= 83.0:
                spd = min(spd, 0.115)
            if abs(fw_z) > 5.0:
                spd *= max(0.25, (11.0 - abs(fw_z)) / 6.0)
            if tilt > 0.45:
                spd *= max(0.0, (1.3 - tilt) / 0.85)
            if fm >= self.cfg.s2_f_backoff_n or tilt > 1.25:
                v_xy = 0.04 * _normalize(np.array([-float(fw[0]), -float(fw[1])]))
            else:
                if fm > self.cfg.s2_f_soft_n:
                    spd *= max(
                        0.0,
                        (self.cfg.s2_f_zero_n - fm)
                        / max(self.cfg.s2_f_zero_n - self.cfg.s2_f_soft_n, 1.0),
                    )
                v_xy = spd * u

            zy_live_r = math.degrees(math.atan2(float(rc[1, 2]), float(rc[0, 2])))
            if zy_init > 16.0 or cu < 34.0:
                frac_r = float(np.clip((tyd - 48.0) / 38.0, 0.0, 1.0))
                zy_tgt_r = (
                    zy_init + (12.0 - zy_init) * frac_r if zy_init > 16.0 else zy_init
                )
                slew = 0.35 if k < 15 else 0.85
                zy_cmd_r = float(np.clip(zy_tgt_r, zy_live_r - slew, zy_live_r + slew))
                cu_tgt_r = max(cu, cu + (36.0 - cu) * frac_r)
                rot_hold = _rot_outward_c2b(
                    "R", zy_cmd_r, pitch_deg=5.0, cam_up_deg=cu_tgt_r
                )
                lock_r_yaw = False
            else:
                rot_hold = _rot_outward_c2b("R", zy_init, pitch_deg=5.0, cam_up_deg=cu)
                lock_r_yaw = True

            q_nxt, sc, _ = self._step_ik_level_z(
                "R",
                q_R,
                v_xy,
                z_hold,
                rot_hold,
                lock_yaw=lock_r_yaw,
                rot_gain=1.2,
                rot_weight=0.14,
                max_dq_rad=0.044
                if (fast_s2 and tyd < 80.0)
                else (
                    0.038
                    if (float(self.env.data.time) >= 22.0 and tyd < 78.0)
                    else 0.036
                ),
                min_self_clr=0.025,
                safe_margin=0.018,
                min_table_clr_m=0.014,
                verts_sub=verts_sub,
                min_cam_clr_m=0.016,
                z_ceil=z_ref + 0.016,
            )
            if min(sc, self._self_clr(self.env.data, "R")) < 0.020 and tyd >= 85.0:
                return f"sc2@{k}", q_R

            q_R = q_nxt
            self.env.command_arm("R", q_R, hold_contact=True)
            self.env.command_arm("L", q_L)
            self.env.command_gripper("R", 0.0)
            self.env.command_gripper("L", 1.0)
            step_cb(SkillPhase.ALIGN_TANK)

            if float(self.env.data.time) >= self.cfg.s2_time_budget_s:
                return f"tout2@{k}", q_R

        if need_nw:
            jaw = self.env.get_jaw_straddle("R", "pos_y")
            if jaw["straddled"] and jaw["total_force_n"] >= 12.0:
                p_c0, r_c0 = self.env.get_site_pose(self.env.tcp_site_id["R"])
                z_ref_n = float(
                    np.clip(float(p_c0[2]), self._th + 0.096, self._th + 0.218)
                )
                z_hold = z_ref_n
                zy_n0 = math.degrees(math.atan2(float(r_c0[1, 2]), float(r_c0[0, 2])))
                rot_nw = _rot_outward_c2b(
                    "R", zy_n0, pitch_deg=5.0, cam_up_deg=max(cu, 38.0)
                )
                cy = float(basin.center_y)
                for k in range(160):
                    if k % 3 == 0:
                        verts_sub = self.env.task.flex_vertices_world("pos_y")[::2]
                    tx, ty, tyaw, tilt = self.env.get_tank_pose_se2()
                    vx, vy, wz = self.env.get_tank_vel_se2()
                    vn = math.hypot(vx, vy)
                    txp = tx + vx * vn / (2.0 * self.cfg.a_coast_lin)
                    typ = ty + vy * vn / (2.0 * self.cfg.a_coast_lin)
                    yawp_deg = math.degrees(
                        _wrap_angle(tyaw + wz * abs(wz) / (2.0 * self.cfg.a_coast_yaw))
                    )
                    ex = basin.center_x - txp
                    ey = cy - typ
                    if (
                        abs(ex) <= 0.025
                        and abs(ey) <= 0.025
                        and 86.7 <= yawp_deg <= 93.4
                    ):
                        return f"r_nw_ok@{k}", q_R
                    if abs(ex) <= 0.032 and abs(ey) <= 0.036 and yawp_deg <= 86.8:
                        return f"r_nw_yaw@{k}", q_R
                    if yawp_deg <= 86.4:
                        if rnw2_end_cap_s <= 0.0:
                            return f"r_nw_yfloor@{k}", q_R
                        return self._run_stage2_r_nw_recharge(
                            col,
                            cu,
                            q_L,
                            q_R,
                            basin,
                            step_cb,
                            f"r_nw_yfloor@{k}",
                            end_cap_s=rnw2_end_cap_s,
                        )
                    jaw = self.env.get_jaw_straddle("R", "pos_y")
                    if not jaw["straddled"] and jaw["total_force_n"] < 4.0 and k > 10:
                        return f"r_nw_slip@{k}", q_R
                    ux_lo = -0.35 if ey > 0.035 else -1.15
                    ux = float(
                        np.clip(9.5 * (basin.center_x - 0.008 - txp), ux_lo, 0.75)
                    )
                    u = _normalize(np.array([ux, 1.0], dtype=np.float64))
                    _, rc = self.env.get_site_pose(self.env.tcp_site_id["R"])
                    z_h = _normalize(np.array([float(rc[0, 2]), float(rc[1, 2])]))
                    po_z = float(np.dot(u, -z_h))
                    if po_z > 0.80:
                        u_perp = u - po_z * (-z_h)
                        n_p = float(np.linalg.norm(u_perp))
                        if n_p > 1e-4:
                            u = math.sqrt(1.0 - 0.80 * 0.80) * (u_perp / n_p) + 0.80 * (
                                -z_h
                            )
                    fw = self._ext_force_world("R")
                    fm = float(np.linalg.norm(fw))
                    z_hold = self._update_compliant_z(z_hold, z_ref_n, float(fw[2]))
                    spd = float(np.clip(0.085 + 1.45 * abs(ey), 0.085, 0.195)) * min(
                        1.0, (k + 1) / 8.0
                    )
                    if tilt > 0.45:
                        spd *= max(0.0, (1.3 - tilt) / 0.85)
                    if fm > 16.0:
                        spd *= max(0.0, (25.0 - fm) / 9.0)
                    q_nxt, sc, cam_clr = self._step_ik_level_z(
                        "R",
                        q_R,
                        spd * u,
                        z_hold,
                        rot_nw,
                        lock_yaw=False,
                        rot_gain=0.9,
                        rot_weight=0.10,
                        max_dq_rad=0.036,
                        min_self_clr=0.025,
                        safe_margin=0.022,
                        min_table_clr_m=0.014,
                        verts_sub=verts_sub,
                        min_cam_clr_m=0.025,
                    )
                    if sc < 0.021 or cam_clr < 0.017:
                        return f"r_nw_clr@{k}", q_R
                    q_R = q_nxt
                    self.env.command_arm("R", q_R, hold_contact=True)
                    self.env.command_arm("L", q_L)
                    self.env.command_gripper("R", 0.0)
                    self.env.command_gripper("L", 1.0)
                    step_cb(SkillPhase.ALIGN_TANK)
                    if float(self.env.data.time) >= self.cfg.s2_nw_recovery_time_cap_s:
                        return f"r_nw_tout@{k}", q_R

        return "max2", q_R

    def _run_stage2_r_nw_recharge(
        self,
        col: int,
        cu: float,
        q_L: np.ndarray,
        q_R: np.ndarray,
        basin: FeasibleBasinSpec,
        step_cb: Callable[[SkillPhase], None],
        base_status: str,
        *,
        end_cap_s: float = 27.6,
    ) -> tuple[str, np.ndarray]:
        """Bounded one-cycle CCW yaw recharge + NW pull when primary ``r_nw`` hits yaw floor."""
        tx, ty, tyaw, _ = self.env.get_tank_pose_se2()
        if basin.contains(tx, ty, tyaw) or float(self.env.data.time) >= end_cap_s - 0.4:
            return base_status, q_R
        jaw = self.env.get_jaw_straddle("R", "pos_y")
        if not (jaw["straddled"] and jaw["total_force_n"] >= 12.0):
            return base_status, q_R

        phi_s = math.atan2(
            float(self._verts_local[0, col, 1]), float(self._verts_local[0, col, 0])
        )
        p_c0, r_c0 = self.env.get_site_pose(self.env.tcp_site_id["R"])
        z_ref = float(np.clip(float(p_c0[2]), self._th + 0.096, self._th + 0.218))
        z_hold = z_ref
        zy_n0 = math.degrees(math.atan2(float(r_c0[1, 2]), float(r_c0[0, 2])))
        rot_nw = _rot_outward_c2b("R", zy_n0, pitch_deg=5.0, cam_up_deg=max(cu, 38.0))
        verts_sub = self.env.task.flex_vertices_world("pos_y")[::2]
        cy = float(basin.center_y)

        for k in range(70):
            if k % 3 == 0:
                verts_sub = self.env.task.flex_vertices_world("pos_y")[::2]
            tx, ty, tyaw, _ = self.env.get_tank_pose_se2()
            vx, vy, wz = self.env.get_tank_vel_se2()
            vn = math.hypot(vx, vy)
            txp = tx + vx * vn / (2.0 * self.cfg.a_coast_lin)
            typ = ty + vy * vn / (2.0 * self.cfg.a_coast_lin)
            yawp_deg = math.degrees(
                _wrap_angle(tyaw + wz * abs(wz) / (2.0 * self.cfg.a_coast_yaw))
            )
            ex, ey = basin.center_x - txp, cy - typ
            if abs(ex) <= 0.028 and abs(ey) <= 0.032 and 86.5 <= yawp_deg <= 93.4:
                return f"r_nw2_ccw@{k}", q_R
            if yawp_deg >= 92.2 or float(self.env.data.time) >= end_cap_s - 0.3:
                break
            jaw = self.env.get_jaw_straddle("R", "pos_y")
            if not jaw["straddled"] and jaw["total_force_n"] < 4.0 and k > 8:
                return f"r_nw2_slip@{k}", q_R
            ang_r = tyaw + phi_s
            e_rad = np.array([math.cos(ang_r), math.sin(ang_r)], dtype=np.float64)
            e_tan = np.array([-math.sin(ang_r), math.cos(ang_r)], dtype=np.float64)
            u = _normalize(float(np.clip(-4.5 * ex, -0.25, 0.60)) * e_rad + e_tan)
            fw = self._ext_force_world("R")
            fm = float(np.linalg.norm(fw))
            z_hold = self._update_compliant_z(z_hold, z_ref, float(fw[2]))
            spd = (
                0.145
                * min(1.0, (k + 1) / 6.0)
                * (max(0.0, (25.0 - fm) / 9.0) if fm > 16.0 else 1.0)
            )
            q_nxt, sc, cam_clr = self._step_ik_level_z(
                "R",
                q_R,
                spd * u,
                z_hold,
                rot_nw,
                lock_yaw=False,
                rot_gain=0.9,
                rot_weight=0.10,
                max_dq_rad=0.036,
                min_self_clr=0.025,
                safe_margin=0.022,
                min_table_clr_m=0.014,
                verts_sub=verts_sub,
                min_cam_clr_m=0.022,
            )
            if sc < 0.020 or cam_clr < 0.015:
                return f"r_nw2_clr@{k}", q_R
            q_R = q_nxt
            self.env.command_arm("R", q_R, hold_contact=True)
            self.env.command_arm("L", q_L)
            self.env.command_gripper("R", 0.0)
            self.env.command_gripper("L", 1.0)
            step_cb(SkillPhase.ALIGN_TANK)

        for k in range(110):
            if k % 3 == 0:
                verts_sub = self.env.task.flex_vertices_world("pos_y")[::2]
            tx, ty, tyaw, _ = self.env.get_tank_pose_se2()
            vx, vy, wz = self.env.get_tank_vel_se2()
            vn = math.hypot(vx, vy)
            txp = tx + vx * vn / (2.0 * self.cfg.a_coast_lin)
            typ = ty + vy * vn / (2.0 * self.cfg.a_coast_lin)
            yawp_deg = math.degrees(
                _wrap_angle(tyaw + wz * abs(wz) / (2.0 * self.cfg.a_coast_yaw))
            )
            ex, ey = basin.center_x - txp, cy - typ
            if abs(ex) <= 0.026 and abs(ey) <= 0.028 and 86.5 <= yawp_deg <= 93.4:
                return f"r_nw2_ok@{k}", q_R
            if abs(ex) <= 0.032 and abs(ey) <= 0.036 and yawp_deg <= 86.8:
                return f"r_nw2_yaw@{k}", q_R
            if yawp_deg <= 86.0 or float(self.env.data.time) >= end_cap_s:
                return f"r_nw2_end@{k}", q_R
            jaw = self.env.get_jaw_straddle("R", "pos_y")
            if not jaw["straddled"] and jaw["total_force_n"] < 4.0 and k > 8:
                return f"r_nw2_slip2@{k}", q_R
            ux_lo = -0.35 if ey > 0.035 else -1.25
            ux = float(np.clip(10.0 * (basin.center_x - 0.008 - txp), ux_lo, 0.85))
            u = _normalize(np.array([ux, 1.0], dtype=np.float64))
            fw = self._ext_force_world("R")
            fm = float(np.linalg.norm(fw))
            z_hold = self._update_compliant_z(z_hold, z_ref, float(fw[2]))
            spd = (
                float(np.clip(0.095 + 1.5 * abs(ey), 0.095, 0.21))
                * min(1.0, (k + 1) / 6.0)
                * (max(0.0, (25.0 - fm) / 9.0) if fm > 16.0 else 1.0)
            )
            q_nxt, sc, cam_clr = self._step_ik_level_z(
                "R",
                q_R,
                spd * u,
                z_hold,
                rot_nw,
                lock_yaw=False,
                rot_gain=0.9,
                rot_weight=0.10,
                max_dq_rad=0.036,
                min_self_clr=0.025,
                safe_margin=0.022,
                min_table_clr_m=0.014,
                verts_sub=verts_sub,
                min_cam_clr_m=0.022,
            )
            if sc < 0.020 or cam_clr < 0.015:
                return f"r_nw2_clr2@{k}", q_R
            q_R = q_nxt
            self.env.command_arm("R", q_R, hold_contact=True)
            self.env.command_arm("L", q_L)
            self.env.command_gripper("R", 0.0)
            self.env.command_gripper("L", 1.0)
            step_cb(SkillPhase.ALIGN_TANK)
        return "r_nw2_max", q_R

    # ------------------------------------------------------------ Unload & park
    def _unload_and_retreat(
        self,
        arm: str,
        q_arm: np.ndarray,
        q_other: np.ndarray,
        base_y: float,
        step_cb: Callable[[SkillPhase], None],
        *,
        mode: str = "front_z",
        to_ready: bool = True,
    ) -> np.ndarray:
        """Elastic unload + full open + jaw centering + snag-free horizontal exit + vertical lift."""
        jaw_r0 = self.env.get_jaw_straddle("R", "pos_y") if arm == "R" else None
        r_slipped_free = (
            jaw_r0 is not None
            and not jaw_r0["straddled"]
            and float(jaw_r0["total_force_n"]) < 2.0
            and float(np.linalg.norm(self._ext_force_world("R"))) < 3.0
        )
        if (
            arm == "R"
            and not to_ready
            and (float(self.env.data.time) >= 26.8 or r_slipped_free)
        ):
            sid = self.env.tcp_site_id["R"]
            q_R = q_arm.copy()
            for _ in range(0 if r_slipped_free else 12):
                self.env.command_arm("R", q_R, hold_contact=True)
                self.env.command_arm("L", q_other)
                self.env.command_gripper("R", 0.0)
                self.env.command_gripper("L", 1.0)
                step_cb(SkillPhase.RETREAT)
                vx_u, vy_u, wz_u = self.env.get_tank_vel_se2()
                if (
                    float(np.linalg.norm(self._ext_force_world("R"))) < 3.5
                    and math.hypot(vx_u, vy_u) < 0.015
                    and abs(wz_u) < 0.04
                ):
                    break
            for k in range(36):
                self.env.command_arm("R", q_R, hold_contact=True)
                self.env.command_arm("L", q_other)
                self.env.command_gripper("R", 1.0)
                self.env.command_gripper("L", 1.0)
                step_cb(SkillPhase.RETREAT)
                if (
                    k >= (6 if r_slipped_free else 7)
                    and float(self.env.read_gripper_open_frac()[1]) >= 0.96
                    and self.env.get_jaw_straddle("R", "pos_y")["total_force_n"] < 0.2
                ):
                    break
            pc, rc = self.env.get_site_pose(sid)
            z_h = _normalize(np.array([float(rc[0, 2]), float(rc[1, 2]), 0.0]))
            p_out = pc - 0.105 * z_h
            p_out[0] = max(float(p_out[0]), 0.16)
            p_out[2] = float(pc[2])
            q_R = self._move_cartesian_hold(
                "R",
                p_out,
                rc,
                q_R,
                q_other,
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.34,
                pos_tol_m=0.020,
                rot_tol_rad=0.55,
                max_steps=20,
                safe_margin=0.020,
                stop_on_force_n=25.0,
                hold_contact=True,
                min_table_clr_m=0.015,
            )
            if self._hand_flex_min_dist("R") < 0.045:
                pc_e, rc_e = self.env.get_site_pose(sid)
                p_out2 = pc_e - 0.070 * z_h
                p_out2[0] = max(float(p_out2[0]), 0.14)
                p_out2[2] = float(pc_e[2])
                q_R = self._move_cartesian_hold(
                    "R",
                    p_out2,
                    rc_e,
                    q_R,
                    q_other,
                    1.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_speed_mps=0.32,
                    pos_tol_m=0.018,
                    rot_tol_rad=0.55,
                    max_steps=16,
                    safe_margin=0.020,
                    stop_on_force_n=22.0,
                    hold_contact=True,
                    min_table_clr_m=0.015,
                )
            pc2, rc2 = self.env.get_site_pose(sid)
            p_up = np.array(
                [
                    float(pc2[0]),
                    float(pc2[1]),
                    max(float(pc2[2]) + 0.20, self._th + 0.40),
                ],
                dtype=np.float64,
            )
            return self._move_cartesian_hold(
                "R",
                p_up,
                rc2,
                q_R,
                q_other,
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.50,
                pos_tol_m=0.036,
                rot_tol_rad=0.65,
                max_steps=14,
                safe_margin=0.022,
                stop_on_force_n=None,
                hold_contact=False,
            )

        del q_arm
        other = "R" if arm == "L" else "L"
        arm_idx = 0 if arm == "L" else 1
        th = self._th
        sid = self.env.tcp_site_id[arm]
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx[arm]
        q_cur = self.env.get_arm_qpos(arm).copy()

        p_s, _ = self.env.get_site_pose(sid)
        unload_steps = 8 if float(self.env.data.time) >= 25.8 else 16
        for _ in range(unload_steps):
            fw = self._ext_force_world(arm)
            pc, _ = self.env.get_site_pose(sid)
            if (
                float(np.linalg.norm(fw)) < 1.5
                or float(np.linalg.norm(pc[:2] - p_s[:2])) >= 0.016
            ):
                break
            q_nxt = self.ik.step_differential_ik(
                arm,
                0.04 * _normalize(np.array([-float(fw[0]), -float(fw[1]), 0.0])),
                None,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.015,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_cur,
                safe_margin=0.020,
            )
            q_cur = self._clip_dq(q_cur, q_nxt, scale=0.6)
            self.env.command_arm(arm, q_cur, hold_contact=True)
            self.env.command_arm(other, q_other)
            self.env.command_gripper(arm, 0.0)
            self.env.command_gripper(other, 1.0)
            step_cb(SkillPhase.RETREAT)

        q_cur = self.env.get_arm_qpos(arm).copy()
        for k in range(50):
            self.env.command_arm(arm, q_cur, hold_contact=True)
            self.env.command_arm(other, q_other)
            self.env.command_gripper(arm, 1.0)
            self.env.command_gripper(other, 1.0)
            step_cb(SkillPhase.RETREAT)
            if (
                k >= 16
                and float(self.env.read_gripper_open_frac()[arm_idx]) >= 0.98
                and self.env.get_jaw_straddle(arm, "pos_y")["total_force_n"] < 0.2
            ):
                break
            if k >= 28 and float(self.env.read_gripper_open_frac()[arm_idx]) >= 0.99:
                break
        for _ in range(2):
            self.env.command_arm(arm, q_cur, hold_contact=True)
            self.env.command_arm(other, q_other)
            self.env.command_gripper(arm, 1.0)
            self.env.command_gripper(other, 1.0)
            step_cb(SkillPhase.RETREAT)

        p_c0, r_c0 = self.env.get_site_pose(sid)
        ctr_stop_n = 3.0
        ctr_spd = 0.050 if arm == "R" else 0.085
        ctr_max_m = 0.010 if arm == "R" else 0.018
        init_single_side = 0
        for _ in range(16):
            jaw = self.env.get_jaw_straddle(arm, "pos_y")
            j_fn_c = float(jaw["total_force_n"])
            if j_fn_c < ctr_stop_n:
                break
            n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
            if init_single_side == 0:
                if n1 > 0 and n2 == 0:
                    init_single_side = 1
                elif n2 > 0 and n1 == 0:
                    init_single_side = 2
            elif (init_single_side == 1 and n2 > 0) or (
                init_single_side == 2 and n1 > 0
            ):
                break
            p_live, r_live = self.env.get_site_pose(sid)
            if float(np.linalg.norm(p_live - p_c0)) >= ctr_max_m:
                break
            fw_c = self._ext_force_world(arm)
            y_ax = r_live[:, 1]
            fy = float(np.dot(fw_c, y_ax))
            if n1 > 0 and n2 == 0:
                v_ctr = -ctr_spd * y_ax
            elif n2 > 0 and n1 == 0:
                v_ctr = ctr_spd * y_ax
            elif abs(fy) >= 0.5:
                v_ctr = float(np.clip(-0.020 * fy, -0.065, 0.065)) * y_ax
            else:
                break
            if self._table_clr(self.env.data, arm) < 0.016 and float(v_ctr[2]) < 0.0:
                v_ctr[2] = 0.0
            rv_c = rotmat_to_rotvec(r_c0 @ r_live.T)
            q_nxt = self.ik.step_differential_ik(
                arm,
                v_ctr,
                1.8 * rv_c,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.026 if arm == "R" else 0.030,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_cur,
                rot_weight=0.28,
                safe_margin=0.018,
            )
            q_nxt = self._clip_dq(q_cur, q_nxt, scale=0.80 if arm == "R" else 0.85)
            self._fk_tcp_at(arm, q_nxt)
            if self._table_clr(self.ik._scratch, arm) >= 0.014:
                q_cur = q_nxt
            self.env.command_arm(arm, q_cur, hold_contact=True)
            self.env.command_arm(other, q_other)
            self.env.command_gripper(arm, 1.0)
            self.env.command_gripper(other, 1.0)
            step_cb(SkillPhase.RETREAT)

        p_s3, r_s3 = self.env.get_site_pose(sid)
        _, _, tyaw_s3, _ = self.env.get_tank_pose_se2()
        x_h = _normalize(np.array([float(r_s3[0, 0]), float(r_s3[1, 0]), 0.0]))
        z_h = _normalize(np.array([float(r_s3[0, 2]), float(r_s3[1, 2]), 0.0]))
        u_out = _normalize(
            np.array([-math.sin(tyaw_s3), math.cos(tyaw_s3), 0.0], dtype=np.float64)
        )
        u_south = _normalize(
            np.array([-math.cos(tyaw_s3), -math.sin(tyaw_s3), 0.0], dtype=np.float64)
        )
        if mode == "front_z":
            if arm == "R" and math.degrees(tyaw_s3) >= 75.0:
                bdir = _normalize(0.82 * u_out + 0.57 * u_south, -z_h)
            else:
                bdir = -z_h
        elif math.degrees(tyaw_s3) >= 35.0:
            bdir = _normalize(0.45 * u_out + 0.55 * (-z_h), u_out)
        else:
            bdir = _normalize(0.76 * x_h - 0.65 * z_h)
        pbak = p_s3 + (0.195 if arm == "R" else 0.175) * bdir
        pbak[0] = max(float(pbak[0]), 0.05)
        if arm == "L":
            y_hi_lim = (
                min(base_y + 0.46, 0.46) if float(pbak[0]) < 0.42 else (base_y + 0.46)
            )
            y_hi_lim = max(y_hi_lim, float(p_s3[1]) + 0.02)
            pbak[1] = float(
                np.clip(pbak[1], min(base_y - 0.34, float(p_s3[1]) - 0.02), y_hi_lim)
            )
        else:
            y_lo_lim = min(base_y - 0.54, float(p_s3[1]) - 0.12)
            pbak[1] = float(
                np.clip(pbak[1], y_lo_lim, max(base_y + 0.32, float(p_s3[1]) + 0.02))
            )
        pbak[2] = float(p_s3[2])

        z_exit = float(p_s3[2])
        z_exit_lo = max(th + 0.100, float(p_s3[2]) - 0.022)
        z_exit_hi = min(th + 0.250, float(p_s3[2]) + 0.024)
        unhook_steps = 0
        for _ in range(66):
            p_live, r_live = self.env.get_site_pose(sid)
            moved = float(np.dot(p_live[:2] - p_s3[:2], bdir[:2]))
            jaw = self.env.get_jaw_straddle(arm, "pos_y")
            j_fn = float(jaw["total_force_n"])
            fast_exit = float(self.env.data.time) >= 25.8
            req_moved = 0.090 if fast_exit else 0.125
            req_clr = 0.060 if fast_exit else 0.080
            if (
                moved >= req_moved
                and j_fn < 0.2
                and self._hand_flex_min_dist(arm) >= req_clr
            ) or (
                float(np.linalg.norm(pbak[:2] - p_live[:2])) <= 0.012
                and j_fn < 0.2
                and self._hand_flex_min_dist(arm) >= 0.060
            ):
                break
            d_sc.qpos[:] = self.env.data.qpos
            d_sc.qpos[qadr] = q_cur
            mujoco.mj_kinematics(self.env.model, d_sc)
            p_ref = d_sc.site_xpos[sid].copy()
            r_ref = d_sc.site_xmat[sid].reshape(3, 3).copy()
            err_p = pbak - p_ref
            err_p[2] = 0.0
            dp_xy = float(np.linalg.norm(err_p[:2]))
            fw = self._ext_force_world(arm)
            fm = float(np.linalg.norm(fw))
            n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
            single_jaw_hook = j_fn > 6.0 and ((n1 > 0) != (n2 > 0))
            if (
                single_jaw_hook
                and unhook_steps < 8
                and float(p_live[2]) > z_exit_lo + 0.002
            ):
                unhook_steps += 1
                y_ax = r_live[:, 1]
                sign_y = -1.0 if (n1 > 0 and n2 == 0) else 1.0
                lat_unseat = (0.025 * z_h) if arm == "R" else (0.060 * bdir)
                v_cmd = (0.090 * sign_y) * y_ax + lat_unseat
                z_exit = float(
                    np.clip(
                        float(p_live[2]) + 0.020 * float(v_cmd[2]),
                        z_exit_lo,
                        z_exit_hi,
                    )
                )
            else:
                snagged = j_fn > 2.5 or fm > 5.0
                spd_b = 0.14 if snagged else (0.24 if fast_exit else 0.20)
                v_cmd = (
                    (err_p / dp_xy) * min(spd_b, 5.5 * dp_xy)
                    if dp_xy > 1e-3
                    else np.zeros(3, dtype=np.float64)
                )
                v_cmd[2] = float(
                    np.clip(
                        5.5 * (z_exit - float(p_live[2])),
                        -0.12,
                        0.12,
                    )
                )
                if snagged:
                    y_ax = r_live[:, 1]
                    if n1 > 0 and n2 == 0:
                        dz_unhook = -0.055 * float(y_ax[2])
                        z_exit = float(
                            np.clip(
                                z_exit + 0.040 * dz_unhook,
                                z_exit_lo,
                                z_exit_hi,
                            )
                        )
                        v_cmd[2] = float(
                            np.clip(float(v_cmd[2]) + dz_unhook, -0.10, 0.10)
                        )
                    elif n2 > 0 and n1 == 0:
                        dz_unhook = 0.055 * float(y_ax[2])
                        z_exit = float(
                            np.clip(
                                z_exit + 0.040 * dz_unhook,
                                z_exit_lo,
                                z_exit_hi,
                            )
                        )
                        v_cmd[2] = float(
                            np.clip(float(v_cmd[2]) + dz_unhook, -0.10, 0.10)
                        )
                    else:
                        fw_z = float(fw[2])
                        if abs(fw_z) >= 1.2:
                            vz_rel = float(np.clip(-0.010 * fw_z, -0.055, 0.055))
                            v_cmd[2] = float(
                                np.clip(float(v_cmd[2]) + vz_rel, -0.10, 0.10)
                            )
                            z_exit = float(
                                np.clip(
                                    z_exit + 0.010 * vz_rel,
                                    z_exit_lo,
                                    z_exit_hi,
                                )
                            )
            if self._table_clr(self.env.data, arm) < 0.015 and float(v_cmd[2]) < 0.0:
                v_cmd[2] = 0.05
            rv_h = rotmat_to_rotvec(r_s3 @ r_ref.T)
            q_nxt = self.ik.step_differential_ik(
                arm,
                v_cmd,
                1.6 * rv_h,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.036,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_cur,
                rot_weight=0.22,
                safe_margin=0.018,
            )
            q_nxt = self._clip_dq(q_cur, q_nxt)
            self._fk_tcp_at(arm, q_nxt)
            if self._table_clr(self.ik._scratch, arm) >= 0.013:
                q_cur = q_nxt
            self.env.command_arm(arm, q_cur, hold_contact=True)
            self.env.command_arm(other, q_other)
            self.env.command_gripper(arm, 1.0)
            self.env.command_gripper(other, 1.0)
            step_cb(SkillPhase.RETREAT)
            if fm >= 38.0:
                break

        for _ in range(18):
            jaw = self.env.get_jaw_straddle(arm, "pos_y")
            if float(jaw["total_force_n"]) < 0.5:
                break
            _, r_live = self.env.get_site_pose(sid)
            y_ax = r_live[:, 1]
            n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
            if n1 > 0 and n2 == 0:
                v_uh = -0.085 * y_ax + 0.10 * bdir
            elif n2 > 0 and n1 == 0:
                v_uh = 0.085 * y_ax + 0.10 * bdir
            else:
                v_uh = 0.16 * bdir
            if self._table_clr(self.env.data, arm) < 0.015 and float(v_uh[2]) < 0.0:
                v_uh[2] = 0.0
            q_nxt = self.ik.step_differential_ik(
                arm,
                v_uh,
                None,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.032,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_cur,
                rot_weight=0.0,
                safe_margin=0.018,
            )
            q_nxt = self._clip_dq(q_cur, q_nxt, scale=0.85)
            self._fk_tcp_at(arm, q_nxt)
            if self._table_clr(self.ik._scratch, arm) >= 0.013:
                q_cur = q_nxt
            self.env.command_arm(arm, q_cur, hold_contact=True)
            self.env.command_arm(other, q_other)
            self.env.command_gripper(arm, 1.0)
            self.env.command_gripper(other, 1.0)
            step_cb(SkillPhase.RETREAT)

        pc2, rc2 = self.env.get_site_pose(sid)
        if (
            arm == "R"
            and self._hand_flex_min_dist("R") < 0.085
            and float(pc2[0]) > 0.175
        ):
            p_clr_w = np.array(
                [min(float(pc2[0]) - 0.075, 0.165), float(pc2[1]), float(pc2[2])],
                dtype=np.float64,
            )
            q_cur = self._move_cartesian_hold(
                "R",
                p_clr_w,
                rc2,
                q_cur,
                q_other,
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.20,
                pos_tol_m=0.014,
                rot_tol_rad=0.35,
                max_steps=26,
                safe_margin=0.018,
                stop_on_force_n=22.0,
                hold_contact=True,
                min_table_clr_m=0.014,
            )
            pc2, _ = self.env.get_site_pose(sid)
        y_lift = (
            max(float(pc2[1]), base_y + 0.34)
            if arm == "L"
            else min(float(pc2[1]), base_y - 0.36)
        )
        fast_lift = float(self.env.data.time) >= 25.8
        z_lift_done = th + (0.36 if fast_lift else 0.41)
        v_lift_max = 0.40 if fast_lift else 0.32
        p_lift_up = np.array(
            [float(pc2[0]), float(y_lift), th + 0.45], dtype=np.float64
        )
        for _ in range(44):
            p_live, _ = self.env.get_site_pose(sid)
            if float(p_live[2]) >= z_lift_done:
                break
            d_sc.qpos[:] = self.env.data.qpos
            d_sc.qpos[qadr] = q_cur
            mujoco.mj_kinematics(self.env.model, d_sc)
            p_ref = d_sc.site_xpos[sid].copy()
            err_l = p_lift_up - p_ref
            if float(p_live[2]) < th + 0.34 and float(err_l[0]) > 0.0:
                err_l[0] = 0.0
            dl = float(np.linalg.norm(err_l))
            v_l = (
                (err_l / dl) * min(v_lift_max, 6.0 * dl)
                if dl > 1e-3
                else np.zeros(3, dtype=np.float64)
            )
            q_nxt = self.ik.step_differential_ik(
                arm,
                v_l,
                None,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.042,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_cur,
                rot_weight=0.0,
                safe_margin=0.022,
            )
            q_nxt = self._clip_dq(q_cur, q_nxt)
            self._fk_tcp_at(arm, q_nxt)
            if self._self_clr(self.ik._scratch, arm) < 0.024:
                y_out = 0.22 if arm == "L" else -0.22
                v_def = np.array([0.0, y_out, max(float(v_l[2]), 0.16)])
                q_def = self.ik.step_differential_ik(
                    arm,
                    v_def,
                    None,
                    site_kind="tcp",
                    dt=0.02,
                    max_dq_rad=0.042,
                    check_clearance=True,
                    allow_tank_contact=False,
                    q_cur=q_cur,
                    rot_weight=0.0,
                    safe_margin=0.022,
                )
                q_nxt = self._clip_dq(q_cur, q_def)
            q_cur = q_nxt
            self.env.command_arm(arm, q_cur)
            self.env.command_arm(other, q_other)
            self.env.command_gripper(arm, 1.0)
            self.env.command_gripper(other, 1.0)
            step_cb(SkillPhase.RETREAT)

        if to_ready:
            pc3, rc3 = self.env.get_site_pose(sid)
            if float(pc3[2]) >= th + 0.36:
                if arm == "L":
                    y_sky = base_y + 0.43
                    x_sky = 0.36
                else:
                    y_sky = base_y - 0.43
                    x_sky = 0.26
                p_sky = np.array([x_sky, float(y_sky), th + 0.46], dtype=np.float64)
                q_cur = self._move_cartesian_hold(
                    arm,
                    p_sky,
                    rc3,
                    q_cur,
                    q_other,
                    1.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_speed_mps=0.30,
                    pos_tol_m=0.025,
                    rot_tol_rad=0.50,
                    max_steps=38,
                    safe_margin=0.024,
                    stop_on_force_n=None,
                    hold_contact=False,
                    min_table_clr_m=0.014,
                )
            for _ in range(6):
                self.env.command_arm(arm, q_cur)
                self.env.command_arm(other, q_other)
                self.env.command_gripper(arm, 1.0)
                self.env.command_gripper(other, 1.0)
                step_cb(SkillPhase.RETREAT)
                vx, vy, wz = self.env.get_tank_vel_se2()
                if math.hypot(vx, vy) < 0.006 and abs(wz) < 0.02:
                    break
        return q_cur

    def _park_both_high(
        self,
        q_L: np.ndarray,
        q_R: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
        *,
        base_y_target: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ensure both arms sit safely in open sky (z >= table_height + 0.34 m) with open grippers."""
        th = self._th
        pL, rL = self.env.get_site_pose(self.env.tcp_site_id["L"])
        pR, rR = self.env.get_site_pose(self.env.tcp_site_id["R"])
        if float(pL[2]) < th + 0.34:
            p_up = np.array([float(pL[0]), float(pL[1]), th + 0.45], dtype=np.float64)
            q_L = self._move_cartesian_hold(
                "L",
                p_up,
                rL,
                q_L,
                q_R,
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.28,
                pos_tol_m=0.025,
                rot_tol_rad=0.30,
                max_steps=34,
                safe_margin=0.022,
                stop_on_force_n=None,
                hold_contact=False,
            )
        if float(pR[2]) < th + 0.34:
            p_up = np.array([float(pR[0]), float(pR[1]), th + 0.45], dtype=np.float64)
            q_R = self._move_cartesian_hold(
                "R",
                p_up,
                rR,
                q_R,
                q_L,
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.28,
                pos_tol_m=0.025,
                rot_tol_rad=0.30,
                max_steps=34,
                safe_margin=0.022,
                stop_on_force_n=None,
                hold_contact=False,
            )
        for _ in range(4):
            self.env.command_arm("L", q_L)
            self.env.command_arm("R", q_R)
            self.env.command_gripper("L", 1.0)
            self.env.command_gripper("R", 1.0)
            step_cb(SkillPhase.RETREAT)
        if base_y_target is not None:
            for _ in range(14):
                by_now = float(self.env.data.qpos[self.env.task.base_qadr[1]])
                if (
                    abs(by_now - base_y_target) < 0.08e-3
                    or float(self.env.data.time) >= 29.6
                ):
                    break
                self.env.command_arm("L", q_L)
                self.env.command_arm("R", q_R)
                self.env.command_gripper("L", 1.0)
                self.env.command_gripper("R", 1.0)
                step_cb(SkillPhase.RETREAT)
        return q_L, q_R

    # ------------------------------------------------------------ Top-level orchestration
    @staticmethod
    def _eval_m2_in_basin(
        tx: float, ty: float, tyaw: float, basin: FeasibleBasinSpec
    ) -> bool:
        dx, _, dyaw = basin.error_to_center(tx, ty, tyaw)
        return bool(
            abs(dx) <= basin.half_x_m
            and abs(math.degrees(dyaw)) <= basin.half_yaw_deg
            and _M2_Y_MIN <= ty <= _M2_Y_MAX
        )

    def align_to_basin(
        self,
        basin: FeasibleBasinSpec,
        step_cb: Callable[[SkillPhase], None],
    ) -> dict[str, Any]:
        """Execute fixed-base Mode-M1 alignment directly into ``basin`` (zero base glide)."""
        t_start = float(self.env.data.time)
        base_y = float(self.env.get_base_frame()[0][1])
        tx_i, ty_i, tyaw_i, _ = self.env.get_tank_pose_se2()
        dx_i, dy_i, dyaw_i = basin.error_to_center(tx_i, ty_i, tyaw_i)
        err_xy_init = math.hypot(dx_i, dy_i)
        err_yaw_init_deg = abs(math.degrees(dyaw_i))

        verts_i = self.env.task.flex_vertices_world("pos_y").reshape(
            self._nv, self._nu, 3
        )
        tyd_i = math.degrees(tyaw_i)
        lip5_y_rel = float(verts_i[-1, 5, 1]) - base_y
        ty_i_rel = ty_i - float(basin.center_y)
        gentle_s0 = (
            (ty_i_rel < -0.43 and tx_i > 0.95)
            or (ty_i_rel < -0.44 and tyd_i < 5.0)
            or (tyd_i >= 22.0 and ty_i_rel < -0.40)
            or (tyd_i >= 27.0)
            or (tyd_i <= -10.5)
            or (-10.0 < tyd_i <= -2.0 and ty_i_rel < -0.35)
        )

        q_L = self.env.get_arm_qpos("L").copy()
        q_R = self.env.get_arm_qpos("R").copy()

        strokes_used = 0
        regrasps = 0
        stage_history: list[StageRecord] = []
        used_n_relay = False
        cy = float(basin.center_y)
        s0_ty_goal = cy + self.cfg.s0_ty_goal_offset_m

        if tyd_i >= 18.0:
            ok0, col0, _, cu0, q_L = self._acquire_l_live_lipz(
                self.cfg.s1_high_yaw_cols,
                q_L,
                q_R,
                step_cb,
                max_retries=2,
                deep_debounce=False,
            )
        elif tyd_i >= 8.0:
            ok0, col0, _, cu0, q_L = self._acquire_l_live_lipz(
                self.cfg.s1_high_yaw_cols,
                q_L,
                q_R,
                step_cb,
                max_retries=2,
                deep_debounce=True,
                fast_entry=False,
            )
        elif tyd_i <= -12.0 and ty_i_rel < -0.40:
            ok0, col0, _, cu0, q_L = self._acquire_l_shallow_neg(
                self.cfg.s1_high_yaw_cols,
                q_L,
                q_R,
                step_cb,
                max_retries=2,
                far_south=True,
            )
        elif tyd_i <= -10.5:
            ok0, col0, _, cu0, q_L = self._acquire_l_shallow_neg(
                self.cfg.s1_high_yaw_cols,
                q_L,
                q_R,
                step_cb,
                max_retries=2,
                far_south=False,
            )
        elif -10.0 < tyd_i <= -2.0 and ty_i_rel < -0.35:
            low_neg_cols = (
                self.cfg.s1_cols if lip5_y_rel > 0.405 else self.cfg.s1_high_yaw_cols
            )
            ok0, col0, _, cu0, q_L = self._acquire_l_shallow_neg(
                low_neg_cols,
                q_L,
                q_R,
                step_cb,
                max_retries=2,
                far_south=False,
            )
        else:
            # Prefer col 5 (161 mm flap keeps L wrist camera clear of col 5/6 during Stage-1 CCW arc),
            # except when col 5's lip sits > 40.5 cm north of base_y (where p_pre hits the +Y reach shell).
            low_yaw_cols = (
                self.cfg.s1_cols if lip5_y_rel > 0.405 else self.cfg.s1_high_yaw_cols
            )
            ok0, col0, _, cu0, q_L = self._acquire_l_live_lipz(
                low_yaw_cols,
                q_L,
                q_R,
                step_cb,
                max_retries=2,
                deep_debounce=False,
                fast_entry=(lip5_y_rel <= 0.405),
            )

        acq_oL = float(self.env.read_gripper_open_frac()[0]) if ok0 else 0.0

        if ok0:
            strokes_used += 1
            _, ty_a, tyaw_a, _ = self.env.get_tank_pose_se2()
            s0_ty_goal_eff = cy + 0.088 if col0 == 3 else s0_ty_goal
            if ty_a < s0_ty_goal_eff - 0.02 and math.degrees(tyaw_a) < 38.0:
                stn, q_L = self._run_north_lift_l(
                    col0,
                    q_L,
                    q_R,
                    base_y,
                    basin,
                    step_cb,
                    ty_goal=s0_ty_goal_eff,
                    time_budget_s=self.cfg.s0_time_budget_s,
                    max_ticks=250,
                    gentle=gentle_s0,
                    is_relay=False,
                )
                txn, tyn, tyawn, _ = self.env.get_tank_pose_se2()
                tyn_rel = tyn - cy
                stage_history.append(
                    StageRecord("s0_north", col0, stn, (txn, tyn, math.degrees(tyawn)))
                )
                if (
                    stn.startswith("n_slip")
                    and float(self.env.data.time) < 14.5
                    and tyn_rel < 0.045
                    and not (col0 == 5 and tyn_rel >= 0.0 and txn < 0.68)
                ):
                    q_L = self._safe_unload_and_clear_l(
                        q_L, q_R, col0, base_y, step_cb, post_s1=False, fast_park=True
                    )
                    regrasps += 1
                    s0r_cols = (4, 5) if col0 == 5 else (5, 4)
                    ok0, col0, _, cu0, q_L = self._acquire_l_live_lipz(
                        s0r_cols,
                        q_L,
                        q_R,
                        step_cb,
                        max_retries=1,
                        deep_debounce=(col0 == 5),
                        fast_entry=True,
                    )
                    if ok0:
                        strokes_used += 1
                        _, tyn2, tyawn2, _ = self.env.get_tank_pose_se2()
                        if tyn2 < cy + 0.045 and math.degrees(tyawn2) < 38.0:
                            used_n_relay = True
                            s0r_gentle = not (tyn_rel < -0.18 and col0 == 4)
                            s0r_tb = min(
                                max(16.5, float(self.env.data.time) + 3.5), 18.5
                            )
                            stn2, q_L = self._run_north_lift_l(
                                col0,
                                q_L,
                                q_R,
                                base_y,
                                basin,
                                step_cb,
                                ty_goal=s0_ty_goal,
                                time_budget_s=s0r_tb,
                                max_ticks=240,
                                gentle=s0r_gentle,
                                is_relay=True,
                            )
                            txn2, tyn2, tyawn2, _ = self.env.get_tank_pose_se2()
                            stage_history.append(
                                StageRecord(
                                    "s0_north_relay",
                                    col0,
                                    stn2,
                                    (txn2, tyn2, math.degrees(tyawn2)),
                                )
                            )
                    elif tyn_rel >= -0.05:
                        ok0 = True

            if ok0:
                jaw_pre_s1 = self.env.get_jaw_straddle("L", "pos_y")
                if not jaw_pre_s1["straddled"] and jaw_pre_s1["total_force_n"] < 4.0:
                    st1 = "slip@0"
                else:
                    s1_tb = (
                        self.cfg.s1_relay_time_budget_s
                        if used_n_relay
                        else self.cfg.s1_time_budget_s
                    )
                    s1_ho_y_eff = cy + self.cfg.s1_handoff_y_offset_m
                    st1, q_L = self._run_stage1_l_arc(
                        col0,
                        q_L,
                        q_R,
                        base_y,
                        basin,
                        step_cb,
                        cu=cu0,
                        handoff_yaw_deg=self.cfg.s1_handoff_yaw_deg,
                        handoff_x_target=self.cfg.s1_handoff_x_m,
                        handoff_y_target=s1_ho_y_eff,
                        time_budget_s=s1_tb,
                        max_ticks=380,
                    )
                tx1, ty1, tyaw1, _ = self.env.get_tank_pose_se2()
                stage_history.append(
                    StageRecord("s1_l_arc", col0, st1, (tx1, ty1, math.degrees(tyaw1)))
                )
                q_L = self._safe_unload_and_clear_l(
                    q_L,
                    q_R,
                    col0,
                    base_y,
                    step_cb,
                    post_s1=(not st1.startswith("slip")) or math.degrees(tyaw1) >= 45.0,
                    tuck_far_north=acq_oL < 0.25,
                    fast_park=used_n_relay
                    or (
                        st1.startswith("slip")
                        and col0 != 3
                        and math.degrees(tyaw1) < 45.0
                    ),
                )

                used_s1_relay = False
                last_s1_st = st1
                for _relay_idx in range(2):
                    txc, tyc, tyawc, _ = self.env.get_tank_pose_se2()
                    tyc_rel = tyc - cy
                    tyawc_deg = math.degrees(tyawc)
                    p_r_chk = self._plan_r_stage2(min_clr_m=0.015)
                    r_is_shallow = p_r_chk is not None and bool(
                        p_r_chk.get("shallow", False)
                    )
                    if _relay_idx == 0:
                        want_relay = (
                            last_s1_st.startswith("slip")
                            or p_r_chk is None
                            or (
                                not used_n_relay
                                and float(self.env.data.time) < 17.5
                                and (
                                    (tyawc_deg < 56.0 and tyc_rel < 0.036)
                                    or (tyawc_deg < 55.5 and tyc_rel < 0.048)
                                )
                            )
                            or (
                                float(self.env.data.time) < 19.2
                                and (
                                    r_is_shallow
                                    or (
                                        not used_n_relay
                                        and float(self.env.data.time) < 18.6
                                        and (
                                            tyawc_deg < 48.0
                                            or (
                                                tyawc_deg < 48.5
                                                and (
                                                    float(p_r_chk["zy"]) >= 58.0
                                                    or float(p_r_chk["cu"]) >= 40.0
                                                )
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    else:
                        want_relay = (
                            (last_s1_st.startswith("slip") or p_r_chk is None)
                            and tyawc_deg
                            < (
                                56.0
                                if (
                                    p_r_chk is None
                                    or (
                                        last_s1_st.startswith("slip")
                                        and float(self.env.data.time) < 18.8
                                    )
                                )
                                else 50.5
                            )
                            and float(self.env.data.time)
                            < (21.2 if p_r_chk is None else 19.5)
                        )
                    if not (
                        want_relay
                        and txc >= 0.55
                        and tyc_rel >= -0.08
                        and not basin.contains(txc, tyc, tyawc)
                        and tyawc_deg
                        < (
                            56.0
                            if (
                                last_s1_st.startswith("slip")
                                or p_r_chk is None
                                or r_is_shallow
                                or (
                                    tyc_rel < 0.048 and float(self.env.data.time) < 17.5
                                )
                            )
                            else 54.0
                        )
                        and float(self.env.data.time)
                        < (21.5 if (p_r_chk is None or r_is_shallow) else 19.5)
                    ):
                        break
                    regrasps += 1
                    if tyawc_deg < 5.0:
                        ok1, col1, _, cu1, q_L = self._acquire_l_live_lipz(
                            self.cfg.s1_high_yaw_cols,
                            q_L,
                            q_R,
                            step_cb,
                            max_retries=1,
                            deep_debounce=False,
                            fast_entry=True,
                        )
                        if not ok1:
                            ok1, col1, _, cu1, q_L = self._acquire_l_west_relay(
                                q_L,
                                q_R,
                                step_cb,
                                cols=self.cfg.s1_high_yaw_cols,
                                min_dot_in=0.08,
                            )
                    else:
                        relay_cols = (
                            self.cfg.s1_cols
                            if (tyawc_deg < 25.0 and (col0 == 3 or txc >= 0.755))
                            else self.cfg.s1_high_yaw_cols
                        )
                        ok1, col1, _, cu1, q_L = self._acquire_l_west_relay(
                            q_L, q_R, step_cb, cols=relay_cols
                        )
                        if (
                            not ok1
                            and tyawc_deg < 25.0
                            and relay_cols != self.cfg.s1_high_yaw_cols
                        ):
                            ok1, col1, _, cu1, q_L = self._acquire_l_west_relay(
                                q_L, q_R, step_cb, cols=self.cfg.s1_high_yaw_cols
                            )
                    if not ok1:
                        break
                    used_s1_relay = True
                    strokes_used += 1
                    _, ty_r0, tyaw_r0, _ = self.env.get_tank_pose_se2()
                    if (
                        ty_r0 < cy + 0.02
                        and math.degrees(tyaw_r0) < 20.0
                        and float(self.env.data.time) < 18.0
                    ):
                        st_rn, q_L = self._run_north_lift_l(
                            col1,
                            q_L,
                            q_R,
                            base_y,
                            basin,
                            step_cb,
                            ty_goal=cy + 0.085,
                            time_budget_s=min(float(self.env.data.time) + 3.0, 19.0),
                            max_ticks=150,
                            gentle=True,
                            is_relay=True,
                        )
                        txrn, tyrn, tyawrn, _ = self.env.get_tank_pose_se2()
                        stage_history.append(
                            StageRecord(
                                "s1_l_relay_n",
                                col1,
                                st_rn,
                                (txrn, tyrn, math.degrees(tyawrn)),
                            )
                        )
                    st1b, q_L = self._run_stage1_l_arc(
                        col1,
                        q_L,
                        q_R,
                        base_y,
                        basin,
                        step_cb,
                        cu=max(cu1, 22.0),
                        handoff_yaw_deg=self.cfg.s1_handoff_yaw_deg,
                        handoff_x_target=0.785,
                        handoff_y_target=cy + 0.105,
                        time_budget_s=min(
                            max(22.2, float(self.env.data.time) + 3.5), 24.4
                        ),
                        max_ticks=320,
                        early_cu_ramp=True,
                    )
                    last_s1_st = st1b
                    tx1b, ty1b, tyaw1b, _ = self.env.get_tank_pose_se2()
                    stage_history.append(
                        StageRecord(
                            "s1_l_relay",
                            col1,
                            st1b,
                            (tx1b, ty1b, math.degrees(tyaw1b)),
                        )
                    )
                    q_L = self._safe_unload_and_clear_l(
                        q_L,
                        q_R,
                        col1,
                        base_y,
                        step_cb,
                        post_s1=True,
                        fast_park=(col1 != 4 and not st1b.startswith("sc_ho")),
                    )

                txc, tyc, tyawc, _ = self.env.get_tank_pose_se2()
                if (
                    not basin.contains(txc, tyc, tyawc)
                    and float(self.env.data.time) < 26.2
                ):
                    ok2, col2, zy2, cu2, q_R = self._acquire_r_stage2_clamp(
                        q_L,
                        q_R,
                        step_cb,
                        max_retries=2,
                        fast_acq=used_n_relay or used_s1_relay,
                    )
                    if ok2:
                        strokes_used += 1
                        orig_nw_cap = self.cfg.s2_nw_recovery_time_cap_s
                        orig_s2_tb = self.cfg.s2_time_budget_s
                        if col2 == 3:
                            self.cfg.s2_nw_recovery_time_cap_s = 0.0
                        elif used_s1_relay:
                            self.cfg.s2_nw_recovery_time_cap_s = 27.5
                        if used_n_relay:
                            self.cfg.s2_time_budget_s = 28.20
                        elif used_s1_relay and float(self.env.data.time) >= 23.0:
                            self.cfg.s2_time_budget_s = 28.22
                        try:
                            st2, q_R = self._run_stage2_r_finish(
                                col2,
                                zy2,
                                cu2,
                                q_L,
                                q_R,
                                basin,
                                step_cb,
                                max_ticks=340,
                                rnw2_end_cap_s=0.0 if col2 == 3 else 27.6,
                                fast_s2=used_n_relay
                                or (
                                    used_s1_relay and float(self.env.data.time) >= 18.5
                                ),
                            )
                        finally:
                            self.cfg.s2_nw_recovery_time_cap_s = orig_nw_cap
                            self.cfg.s2_time_budget_s = orig_s2_tb
                        tx2, ty2, tyaw2, _ = self.env.get_tank_pose_se2()
                        stage_history.append(
                            StageRecord(
                                "s2_r", col2, st2, (tx2, ty2, math.degrees(tyaw2))
                            )
                        )
                        q_R = self._unload_and_retreat(
                            "R",
                            q_R,
                            q_L,
                            base_y,
                            step_cb,
                            mode="front_z",
                            to_ready=False,
                        )
                        txc2, tyc2, tyawc2, _ = self.env.get_tank_pose_se2()
                        retry_t_lim = 26.5 if math.degrees(tyawc2) >= 70.0 else 25.8
                        if (
                            st2.startswith("slip2")
                            and not basin.contains(txc2, tyc2, tyawc2)
                            and float(self.env.data.time) < retry_t_lim
                        ):
                            regrasps += 1
                            ok2b, col2b, zy2b, cu2b, q_R = self._acquire_r_stage2_clamp(
                                q_L, q_R, step_cb, max_retries=1
                            )
                            if ok2b:
                                strokes_used += 1
                                orig_nw_cap2 = self.cfg.s2_nw_recovery_time_cap_s
                                orig_s2_tb2 = self.cfg.s2_time_budget_s
                                if col2b == 3 or math.degrees(tyawc2) >= 70.0:
                                    self.cfg.s2_nw_recovery_time_cap_s = 0.0
                                if math.degrees(tyawc2) >= 70.0:
                                    self.cfg.s2_time_budget_s = 28.45
                                try:
                                    st2b, q_R = self._run_stage2_r_finish(
                                        col2b,
                                        zy2b,
                                        cu2b,
                                        q_L,
                                        q_R,
                                        basin,
                                        step_cb,
                                        max_ticks=220,
                                        rnw2_end_cap_s=0.0,
                                    )
                                finally:
                                    self.cfg.s2_nw_recovery_time_cap_s = orig_nw_cap2
                                    self.cfg.s2_time_budget_s = orig_s2_tb2
                                tx2b, ty2b, tyaw2b, _ = self.env.get_tank_pose_se2()
                                stage_history.append(
                                    StageRecord(
                                        "s2_r_retry",
                                        col2b,
                                        st2b,
                                        (tx2b, ty2b, math.degrees(tyaw2b)),
                                    )
                                )
                                q_R = self._unload_and_retreat(
                                    "R",
                                    q_R,
                                    q_L,
                                    base_y,
                                    step_cb,
                                    mode="front_z",
                                    to_ready=False,
                                )
                    else:
                        stage_history.append(StageRecord("s2_r", -1, "r_clamp_failed"))
        else:
            stage_history.append(StageRecord("s1_l0", -1, "unreachable_initial_clamp"))

        if ok0:
            pL, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
            pR, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
            if (
                float(pL[2]) >= self._th + 0.24
                and float(pR[2]) >= self._th + 0.24
                and float(self.env.data.time) >= 27.2
            ):
                for _ in range(2):
                    self.env.command_arm("L", q_L)
                    self.env.command_arm("R", q_R)
                    self.env.command_gripper("L", 1.0)
                    self.env.command_gripper("R", 1.0)
                    step_cb(SkillPhase.RETREAT)
            else:
                q_L, q_R = self._park_both_high(q_L, q_R, step_cb, base_y_target=base_y)

        tx_f, ty_f, tyaw_f, _ = self.env.get_tank_pose_se2()
        dx_f, dy_f, dyaw_f = basin.error_to_center(tx_f, ty_f, tyaw_f)
        err_xy_final = math.hypot(dx_f, dy_f)
        err_yaw_final_deg = abs(math.degrees(dyaw_f))
        m1_in_basin = bool(basin.contains(tx_f, ty_f, tyaw_f))
        m2_in_basin = self._eval_m2_in_basin(tx_f, ty_f, tyaw_f, basin)

        return {
            "in_basin": m1_in_basin,
            "m1_in_basin": m1_in_basin,
            "m2_in_basin": m2_in_basin,
            "unreachable_initial_clamp": bool(not ok0 and strokes_used == 0),
            "err_xy_init_m": round(err_xy_init, 5),
            "err_xy_final_m": round(err_xy_final, 5),
            "err_yaw_init_deg": round(err_yaw_init_deg, 3),
            "err_yaw_final_deg": round(err_yaw_final_deg, 3),
            "err_x_final_m": round(dx_f, 5),
            "err_y_final_m": round(dy_f, 5),
            "improvement_m": round(err_xy_init - err_xy_final, 5),
            "strokes_used": int(strokes_used),
            "regrasps": int(regrasps),
            "align_duration_s": round(float(self.env.data.time) - t_start, 3),
            "base_y_glide_m": 0.0,
            "stage_history": [r.to_dict() for r in stage_history],
        }

    # ------------------------------------------------------------ RolloutResult APIs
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
        """Align the live simulation state into the West Mode-M1 basin with zero base motion."""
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

                def _raw_step_cb(phase: SkillPhase) -> None:
                    step_log.append(self.env.step_control(n_substeps=10, phase=phase))

                cb = self._wrap_f32_step_cb(_raw_step_cb)
            else:
                cb = self._wrap_f32_step_cb(step_cb)

            for _ in range(2):
                cb(SkillPhase.IDLE)

            basin = self.env.station_spec.get_basin(spec.skill, base_se2=spec.base_se2)
            if hasattr(self.env, "set_align_phase_active"):
                self.env.set_align_phase_active(True)
            try:
                info = self.align_to_basin(basin, cb)
            finally:
                if hasattr(self.env, "set_align_phase_active"):
                    self.env.set_align_phase_active(False)

            metrics = dict(self.env.get_safety_metrics())
            metrics["funnel_in_basin"] = bool(info["in_basin"])
            metrics["m1_in_basin"] = bool(info["m1_in_basin"])
            metrics["m2_in_basin"] = bool(info["m2_in_basin"])
            metrics["unreachable_initial_clamp"] = bool(
                info.get("unreachable_initial_clamp", False)
            )
            metrics["align_improvement_m"] = float(info["improvement_m"])
            metrics["err_xy_init_m"] = float(info["err_xy_init_m"])
            metrics["err_xy_final_m"] = float(info["err_xy_final_m"])
            metrics["err_yaw_init_deg"] = float(info["err_yaw_init_deg"])
            metrics["err_yaw_final_deg"] = float(info["err_yaw_final_deg"])
            metrics["strokes_used"] = int(info["strokes_used"])
            metrics["align_duration_s"] = float(info["align_duration_s"])
            metrics["base_y_glide_m"] = 0.0
            metrics["regrasps"] = int(info["regrasps"])
            metrics["episode_steps_50hz"] = len(step_log)
            metrics["use_vel_ff"] = bool(getattr(self.env, "use_vel_ff", True))
            metrics["stage_history"] = info["stage_history"]

            no_broken = (
                int(metrics.get("broken_neg_y", 0)) == 0
                and int(metrics.get("broken_pos_y", 0)) == 0
                and not bool(metrics.get("pos_y_sheet_tear", False))
            )
            safety_ok = bool(metrics.get("safety_envelope_ok", True))
            ok = bool(info["in_basin"] and no_broken and safety_ok)

            failure_reason = ""
            if bool(info.get("unreachable_initial_clamp", False)):
                failure_reason = "unreachable_initial_clamp"
            elif not info["in_basin"]:
                failure_reason = (
                    f"flash_pull_out_of_basin(x_err={info['err_x_final_m'] * 1000:+.1f}mm,"
                    f"y_err={info['err_y_final_m'] * 1000:+.1f}mm,"
                    f"yaw_err={info['err_yaw_final_deg']:.1f}deg)"
                )
            elif not no_broken:
                failure_reason = (
                    f"flash_broken_during_align(pos_y={metrics.get('broken_pos_y', 0)},"
                    f"tear={metrics.get('pos_y_sheet_tear', False)})"
                )
            elif not safety_ok:
                failure_reason = (
                    f"safety_envelope_violated(rt={metrics.get('robot_tank_contacts')},"
                    f"cam={metrics.get('camera_all_peak_max_n')},"
                    f"F={metrics.get('peak_ext_force_max')},"
                    f"w={metrics.get('peak_wrist_j4_j6_torque_nm')},"
                    f"tilt={metrics.get('max_tank_tilt_deg')},"
                    f"t={metrics.get('sim_time_s')})"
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
                regrasps=int(info["regrasps"]),
                align_improvement_m=float(info["improvement_m"]),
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
        """Reset env to ``spec`` (keeping ``base_se2`` fixed) and run standalone flash-pull align."""
        del capture_branch_snapshot
        self.env.reset_episode(spec)
        return self.align_current_state(spec)
