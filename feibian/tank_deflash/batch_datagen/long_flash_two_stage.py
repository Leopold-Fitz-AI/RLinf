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

"""Two-stage SE(2) tank-frame equivariant long-flash (neg_y) bimanual peeler.

Implements human-like alternating brace-and-peel removal of the 33-seam long
HDPE flash (``neg_y``: 8-seam ``+X`` fragile ear + 25-seam main skirt with 3
Omega clips) using live tank-frame SE(2) transforms and strict zero-contact
clearance guards:

  Stage 1 (左压右撕 — Left Brace, Right Ear Flip + Front Apron & Clip 1):
    - Left arm engages a closed-jaw silicone-pad brace on the flat front-crown
      zone near the ``+X`` moment arm, regulating 36–42 N normal preload.
    - Right arm straddle-clamps the ``+X`` ear north tip with verified metal
      and table clearances, pulls briskly (>= 0.36 m/s) to viscoelastic-harden
      the ear neck (3.0x) and unzip 8/8 ear seams, then sweeps continuously
      upward/outward in a folded-sheet arc to peel the front apron + Clip 1
      (~16–20/33 seams) without pausing or releasing.
    - Right arm slackens tension, opens jaws, backs out away from the tank,
      and parks high before Left lifts off the crown.

  Stage 2 (右压左撕 — Guarded Right Brace, Left Clips 2 & 3 + -X Spear):
    - Right arm transits cleanly above the crown (avoiding ``plc_post_se``)
      to brace the tank while Left plans a scratch-verified collision-free
      straddle clamp on the intact ``-X`` lip (``col 10..12``).
    - If Stage-2 brace or clamp cannot be planned with >= 12 mm metal/table
      clearance, Stage 2 aborts gracefully so Stage 1's clean peel is never
      compromised. Otherwise Left peels >= 60 deg out-of-plane to unlock
      Clips 2 & 3, zips the ``-X`` spear toward 33/33, carries out, and drops.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import mujoco
import numpy as np

from .config import ControlMode, EpisodeSpec, SkillPhase
from .env_adapter import CalibratedDeflashEnv
from .ik_solver import (
    GuardedDiffIK,
    pad_brace_orientation,
    rotmat_to_rotvec,
    tool_rot,
)
from .primitives import (
    BimanualBrace,
    RolloutResult,
    _ext_wrench_world,
    _move_cartesian_guarded,
    _normalize,
    _safe_move_joint_guarded,
    _untuck_arms_to_ready,
)


@dataclass
class TwoStageLongConfig:
    """Physical and safety parameters for two-stage long-flash (neg_y) removal."""

    # Stage-1 Left silicone-pad brace on East-sloping crown (+0.04, -0.18) aligned to true
    # surface normal (+0.32, 0, +0.95): +107% anti-tilt moment arm AND natural -X shear counter!
    stage1_brace_xy_local: tuple[float, float] = (0.04, -0.18)
    stage1_brace_fallback_xy_local: tuple[float, float] = (0.04, -0.15)
    stage1_brace_force_warm_n: float = 40.0
    stage1_brace_force_cooled_n: float = 42.0

    # Stage-1 Right +X ear north-tip bite in tank-local frame (scratch-guarded d_tm >= 3.6 mm).
    ear_bite_local: tuple[float, float, float] = (0.2665, -0.240, 0.0830)
    ear_bite_posff_dz_m: float = 0.0
    ear_z_in_local: tuple[float, float, float] = (-0.50, 0.84, -0.22)
    ear_roll_deg: float = -5.0
    ear_y_sign: float = -1.0
    ear_min_x_local: float = 0.264
    ear_min_tcp_z_offset_m: float = 0.0815
    ear_pre_metal_margin_m: float = 0.0036
    ear_pre_table_margin_m: float = 0.0110

    # Stage-1 speed & force envelope (warm vs cooled).
    ear_flip_speed_warm_mps: float = 0.36
    ear_flip_speed_cooled_mps: float = 0.36
    apron_speed_warm_mps: float = 0.28
    apron_speed_cooled_mps: float = 0.26
    peel_f_soft_warm_n: float = 40.0
    peel_f_cap_warm_n: float = 52.0
    peel_f_soft_cooled_n: float = 42.0
    peel_f_cap_cooled_n: float = 56.0
    max_tilt_throttle_deg: float = 1.15
    max_tilt_hold_deg: float = 1.65
    max_world_x_ear_m: float = 1.54
    max_world_x_seam_m: float = 1.46

    # Stage-2 guarded handoff parameters (右压左撕 — R braces same-side -X left shoulder).
    enable_stage2: bool = True
    stage2_brace_xy_local: tuple[float, float] = (-0.06, -0.22)
    stage2_brace_force_warm_n: float = 34.0
    stage2_brace_force_cooled_n: float = 36.0
    stage2_min_plan_clearance_m: float = 0.010
    stage2_max_plan_pos_err_m: float = 0.018
    stage2_peel_speed_warm_mps: float = 0.28
    stage2_peel_speed_cooled_mps: float = 0.22

    # Final carry-out offset after full detachment.
    carry_lift_z_m: float = 0.14
    carry_out_m: float = 0.12


class TwoStageLongFlashPeeler:
    """Two-stage SE(2) tank-frame equivariant solver for long-flash (neg_y) removal."""

    def __init__(
        self,
        env: CalibratedDeflashEnv,
        ik: GuardedDiffIK,
        cfg: TwoStageLongConfig | None = None,
    ) -> None:
        self.env = env
        self.ik = ik
        self.cfg = cfg if cfg is not None else TwoStageLongConfig()
        self.brace = BimanualBrace(env, ik)
        self.brace.hold_step = self._hold_brace_step  # type: ignore[method-assign]
        self._brace_anchor_local_xy: tuple[float, float] | None = None
        self._brace_contact_q: np.ndarray | None = None
        self._brace_wrist_lock: np.ndarray | None = None
        self._brace_tank_xy0: np.ndarray | None = None
        self._brace_anchor_world_xy: np.ndarray | None = None
        self._brace_anchor_local_3: np.ndarray | None = None
        self._brace_force_cmd: float = 36.0

    def _true_metal_clearance(self, arm: str, data: mujoco.MjData | None = None) -> float:
        """Return exact minimum distance between all 29 ``metal_hand_geom_ids`` of ``arm`` and tank."""
        d_q = self.env.data if data is None else data
        task = self.env.task
        prefix = f"{arm}_"
        arm_geoms = [
            g
            for g in task.metal_hand_geom_ids
            if (mujoco.mj_id2name(self.env.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(
                prefix
            )
        ]
        f2t = np.zeros(6, dtype=np.float64)
        min_d = 1.0
        for g1 in arm_geoms:
            for g2 in task.tank_geom_ids:
                dist = float(mujoco.mj_geomDistance(self.env.model, d_q, g1, g2, 0.08, f2t))
                if dist < min_d:
                    min_d = dist
        return min_d

    def _true_table_clearance(self, arm: str, data: mujoco.MjData | None = None) -> float:
        """Return exact minimum distance between hand/wrist geoms of ``arm`` and ``table_top``."""
        d_q = self.env.data if data is None else data
        task = self.env.task
        tbl_gid = mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        if tbl_gid < 0:
            return 1.0
        prefix = f"{arm}_"
        hand_set = set(task.hand_geom_ids.get(arm, ())) if isinstance(task.hand_geom_ids, dict) else set(task.hand_geom_ids)
        arm_geoms = [
            g
            for g in (set(task.metal_hand_geom_ids) | hand_set)
            if (mujoco.mj_id2name(self.env.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(
                prefix
            )
        ]
        f2t = np.zeros(6, dtype=np.float64)
        min_d = 1.0
        for g1 in arm_geoms:
            dist = float(mujoco.mj_geomDistance(self.env.model, d_q, g1, tbl_gid, 0.12, f2t))
            if dist < min_d:
                min_d = dist
        return min_d

    # ------------------------------------------------------------------ tank-frame helpers
    def _tank_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return live tank body world position ``p_tk`` and rotation matrix ``R_tk``."""
        task = self.env.task
        p_tk = self.env.data.xpos[task.tank_body].copy()
        r_tk = task.tank_rotmat().copy()
        return p_tk, r_tk

    def _raycast_tank_crown(
        self,
        lx: float,
        ly: float,
        fallback_xy: tuple[float, float] | None = None,
        *,
        use_surface_normal: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Raycast vertically onto the tank top surface at tank-local ``(lx, ly)``."""
        p_tk, r_tk = self._tank_pose()
        gid = np.zeros(1, dtype=np.int32)

        def _hit(x: float, y: float) -> np.ndarray | None:
            dist = mujoco.mj_ray(
                self.env.model,
                self.env.data,
                np.array([x, y, 1.65], dtype=np.float64),
                np.array([0.0, 0.0, -1.0], dtype=np.float64),
                None,
                1,
                -1,
                gid,
            )
            if dist > 0.0 and int(gid[0]) >= 0:
                gname = self.env.model.geom(int(gid[0])).name
                if "tank" in gname:
                    return np.array([x, y, 1.65 - float(dist)], dtype=np.float64)
            return None

        # Direct vertical raycast at primary (lx, ly) first (matches verified crown anchor).
        for cx, cy in ((lx, ly),) + ((fallback_xy,) if fallback_xy is not None else ()):
            pw = p_tk + r_tk @ np.array([cx, cy, 0.0], dtype=np.float64)
            p0 = _hit(float(pw[0]), float(pw[1]))
            if p0 is not None:
                n_out = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                if use_surface_normal:
                    pwx = p_tk + r_tk @ np.array([cx + 0.015, cy, 0.0], dtype=np.float64)
                    pwy = p_tk + r_tk @ np.array([cx, cy + 0.015, 0.0], dtype=np.float64)
                    px = _hit(float(pwx[0]), float(pwx[1]))
                    py = _hit(float(pwy[0]), float(pwy[1]))
                    if px is not None and py is not None:
                        n_c = np.cross(px - p0, py - p0)
                        if float(n_c[2]) < 0.0:
                            n_c = -n_c
                        n_c = _normalize(n_c, n_out)
                        if float(n_c[2]) >= 0.85:
                            n_out = n_c
                return p0, n_out, True
        return np.zeros(3, dtype=np.float64), np.array([0.0, 0.0, 1.0], dtype=np.float64), False

    # ------------------------------------------------------------------ brace control
    def _hold_brace_step(
        self,
        target_force_n: float | None = None,
        *,
        oppose_dir_xy: np.ndarray | None = None,
        peel_force_n: float = 0.0,
    ) -> float:
        """Closed-loop brace normal force + anti-slip shear counter capped below 46 N."""
        b = self.brace
        if not b.active:
            return 0.0
        is_mit = self.env.control_mode == ControlMode.MIT_PHASE4
        f_des = (
            b.target_force_n
            if target_force_n is None
            else float(np.clip(target_force_n, 16.0, 42.0))
        )
        p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[b.arm])
        f_w, _ = _ext_wrench_world(self.env, b.arm)
        n_s = b.normal
        f_n = abs(float(np.dot(f_w, n_s)))
        f_mag = float(np.linalg.norm(f_w))
        tfn = float(self.env.task._filtered_tank_fn.get(b.arm, 0.0))
        f_norm_eff = max(f_n, tfn)
        f_eff = max(f_norm_eff, f_mag)
        _, _, _, tilt_deg = self.env.get_tank_pose_se2()

        if tilt_deg > 0.7 and target_force_n is None:
            f_des = min(45.0, f_des + 5.0 * min(1.0, tilt_deg - 0.7))

        d_met_b = self._true_metal_clearance(b.arm)
        _, det_b, *_ = self.ik.clearance_breakdown(
            self.env.data, b.arm, allow_tank_contact=True
        )
        d_nh_b = float(det_b.get("d_tank_non_hand", 1.0))
        d_clr_b = min(d_met_b, d_nh_b)
        p_tk, r_tk = self._tank_pose()
        p_pad_loc = r_tk.T @ (p_pad - p_tk)
        off_crown = (
            float(p_pad[2]) < float(b.anchor_pos[2]) - 0.030
            or (b.arm == "L" and float(p_pad_loc[0]) < -0.20)
        )
        over_thr = 39.5 if b.arm == "R" else 42.5
        over_force = f_norm_eff > over_thr or f_mag > (over_thr + 6.0)
        relieving = over_force or d_clr_b < 0.008 or off_crown

        # Jacobian-transpose MIT stiffness force preload + anti-slip XY shear counter
        # (absorbed from BimanualCoupledPress) for Stage-2 R left-shoulder brace:
        # maps desired 3D pad force directly to dq = J^T F / kp with anchored contact_q.
        if (
            is_mit
            and b.arm == "R"
            and target_force_n is None
            and d_clr_b >= 0.010
            and not off_crown
            and self._brace_contact_q is not None
            and self._brace_wrist_lock is not None
            and self._brace_tank_xy0 is not None
            and self._brace_anchor_world_xy is not None
            and self._brace_anchor_local_3 is not None
        ):
            live_anchor = p_tk + r_tk @ self._brace_anchor_local_3
            if peel_force_n > 0.0:
                drift_xy = p_tk[:2] - self._brace_tank_xy0
                corr_xy = -np.clip(0.70 * drift_xy, -0.024, 0.024)
                shift_xy = corr_xy
                if oppose_dir_xy is not None and peel_force_n > 14.0:
                    od = np.asarray(oppose_dir_xy[:2], dtype=np.float64)
                    od_n = float(np.linalg.norm(od))
                    if od_n > 1e-6:
                        alpha = float(np.clip((peel_force_n - 14.0) / 36.0, 0.0, 1.0))
                        shift_xy = corr_xy + (od / od_n) * (0.012 * alpha)
                p_xy_tgt = live_anchor[:2] + np.clip(
                    self._brace_anchor_world_xy + shift_xy - live_anchor[:2], -0.014, 0.014
                )
                f_cmd_hi = 41.0
            else:
                # During APPROACH / CLAMP: zero lateral push so the tank never shifts before bite.
                p_xy_tgt = live_anchor[:2]
                f_cmd_hi = 36.0
            f_cmd_tgt = min(f_des, f_cmd_hi)
            if over_force:
                f_cmd_tgt = max(18.0, f_cmd_tgt - 12.0)
            self._brace_force_cmd = float(
                np.clip(
                    self._brace_force_cmd + np.clip(f_cmd_tgt - self._brace_force_cmd, -3.5, 1.5),
                    18.0,
                    f_cmd_hi,
                )
            )
            jac = np.zeros((3, self.env.model.nv), dtype=np.float64)
            mujoco.mj_jacSite(
                self.env.model, self.env.data, jac, None, self.env.pad_site_id[b.arm]
            )
            err_xy = p_xy_tgt - p_pad[:2]
            xy_cap = 8.0 if peel_force_n > 0.0 else 4.0
            f_vec = np.array(
                [
                    float(np.clip(800.0 * err_xy[0], -xy_cap, xy_cap)),
                    float(np.clip(800.0 * err_xy[1], -xy_cap, xy_cap)),
                    -self._brace_force_cmd,
                ],
                dtype=np.float64,
            )
            kp = self.env.get_arm_mit_kp(b.arm)
            dq_f = (jac[:, self.env.arm_dof_idx[b.arm]].T @ f_vec) / kp
            q_act = self.env.get_arm_qpos(b.arm)
            if b.arm == "L":
                self._brace_contact_q = self._brace_contact_q + np.clip(
                    q_act - self._brace_contact_q, -0.0008, 0.0008
                )
            desired = self._brace_contact_q + dq_f
            q_next = b.q_cmd + np.clip(desired - b.q_cmd, -0.008, 0.008)
            w_cap = 11.5 if b.arm == "R" else 9.5
            q_next[4:] = q_act[4:] + np.clip(
                self._brace_wrist_lock - q_act[4:], -w_cap / kp[4:], w_cap / kp[4:]
            )
            bleed_fn_thr = 40.0 if b.arm == "R" else 42.5
            if f_norm_eff > bleed_fn_thr or f_mag > bleed_fn_thr + 4.0:
                bleed = float(
                    np.clip(0.50 + 0.07 * max(f_norm_eff - bleed_fn_thr, f_mag - bleed_fn_thr - 4.0), 0.50, 0.85)
                )
                q_next = q_next + bleed * (q_act - q_next)
            b.q_cmd = q_next
            self.env.command_arm(b.arm, q_next)
            self.env.command_gripper(b.arm, 0.0)
            return f_eff
        if d_clr_b < 0.008:
            v_n = 0.055 if d_clr_b < 0.004 else 0.042
        elif off_crown:
            # Never plunge L pad off the sloping -X shoulder into tank_body_hull_2_geom.
            v_n = 0.045 if float(p_pad[2]) < float(b.anchor_pos[2]) - 0.012 else 0.0
        elif over_force:
            over = max(f_norm_eff - 41.0, f_mag - 47.0, 0.0)
            v_n = min(0.068, 0.0070 * over) if is_mit else min(0.022, 0.0018 * over)
        else:
            f_err = f_des - f_eff
            gain = 0.0028 if is_mit else 0.0014
            v_cap = 0.035 if is_mit else 0.020
            v_n = 0.0 if abs(f_err) < 1.5 else -float(np.clip(gain * f_err, -v_cap, v_cap))
            # Never keep driving pad downward once total reaction force >= f_des or past safe depth.
            z_floor_off = 0.009 if b.arm == "R" else 0.016
            if (f_mag >= f_des or float(p_pad[2]) <= float(b.anchor_pos[2]) - z_floor_off) and v_n < 0.0:
                v_n = 0.0
        # During post-peel jaw-open/retreat (target_force_n is set), never drive brace downward;
        # when target_force_n <= 15 N, gently lift off the crown so L wrist never grazes as flash relaxes.
        if target_force_n is not None:
            if target_force_n <= 15.0 or d_clr_b < 0.022:
                v_n = max(v_n, 0.085)
            elif d_clr_b < 0.028:
                v_n = max(v_n, 0.065)
            else:
                v_n = max(v_n, 0.0)

        err_pos = b.anchor_pos - p_pad
        err_tan = err_pos - float(np.dot(err_pos, n_s)) * n_s
        tan_k = 1.6 if b.arm == "R" else 2.6
        tan_cap = 0.025 if b.arm == "R" else 0.045
        v_tan = np.clip(tan_k * err_tan, -tan_cap, tan_cap)

        v_cmd = v_tan + v_n * n_s
        w_cmd = 2.4 * rotmat_to_rotvec(b.rot_target @ r_pad.T)

        q_next = self.ik.step_differential_ik(
            b.arm,
            v_cmd,
            w_cmd,
            site_kind="pad",
            dt=0.02,
            max_dq_rad=0.034 if relieving else (0.030 if is_mit else 0.018),
            check_clearance=(target_force_n is not None and d_clr_b < 0.018),
            allow_tank_contact=True,
            q_cur=b.q_cmd,
            rot_weight=0.42,
            safe_margin=0.014,
        )
        bleed_fn_thr = 40.5 if b.arm == "R" else 43.5
        bleed_fm_thr = 45.0 if b.arm == "R" else 48.0
        if d_clr_b < (0.018 if target_force_n is not None else 0.0045):
            # Bleed downward MIT preload immediately if L jaw/base/wrist nears tank hull.
            q_live = self.env.get_arm_qpos(b.arm)
            thr_b = 0.018 if target_force_n is not None else 0.0045
            bleed_m = float(np.clip(0.50 + 120.0 * (thr_b - d_clr_b), 0.50, 0.90))
            q_next = q_next + bleed_m * (q_live - q_next)
        elif f_norm_eff > bleed_fn_thr or f_mag > bleed_fm_thr:
            q_live = self.env.get_arm_qpos(b.arm)
            bleed = float(
                np.clip(
                    0.55 + 0.08 * max(f_norm_eff - bleed_fn_thr, f_mag - bleed_fm_thr),
                    0.55,
                    0.85,
                )
            )
            q_next = q_next + bleed * (q_live - q_next)
        b.q_cmd = q_next
        self.env.command_arm(b.arm, q_next)
        self.env.command_gripper(b.arm, 0.0)
        return f_eff

    def _engage_crown_brace(
        self,
        arm: str,
        lx: float,
        ly: float,
        f_tgt: float,
        step_cb: Callable[[SkillPhase], None],
        hold_other_q: np.ndarray,
        *,
        fallback_xy: tuple[float, float] | None = None,
        require_strict_plan: bool = False,
    ) -> bool:
        """Engage closed-jaw silicone pad cleanly onto flat tank crown at ``(lx, ly)``."""
        # Guard L crown brace against the torso-clearance barrier when tank_y shifts South in DR.
        if arm == "L":
            base_pos_b, u_fwd_b, _, _ = self.env.get_base_frame()
            p_tk_b, r_tk_b = self._tank_pose()
            p_try = p_tk_b + r_tk_b @ np.array([lx, ly, 0.0], dtype=np.float64)
            fwd_d = float(np.dot(p_try - base_pos_b, u_fwd_b))
            if fwd_d < 0.725:
                ly = min(-0.14, ly + (0.725 - fwd_d))
        p_br, n_surf, ok_ray = self._raycast_tank_crown(
            lx, ly, fallback_xy=fallback_xy, use_surface_normal=True
        )
        if not ok_ray:
            return False
        # Align silicone pad orientation to local surface normal (flat +21 mm metal clearance),
        # while keeping the press-force vector purely vertical [0,0,1] so low-friction tanks
        # never spin yaw during brace engagement.
        n_br = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        _, u_fwd, u_left, _ = self.env.get_base_frame()
        if arm == "R":
            fwd_hint = _normalize(0.85 * u_fwd + 0.52 * u_left)
            rot_br = pad_brace_orientation(
                n_surf, "R", forward_hint=fwd_hint, jaw_lift_rad=0.00, env=self.env
            )
        else:
            fwd_hint = _normalize(0.92 * u_fwd - 0.38 * u_left)
            rot_br = pad_brace_orientation(
                n_surf, "L", forward_hint=fwd_hint, jaw_lift_rad=0.00, env=self.env
            )

        th = float(self.env.station_spec.table_height_m)
        z_hov = max(float(p_br[2]) + 0.17, th + 0.44)
        p_hov = np.array([float(p_br[0]), float(p_br[1]), z_hov], dtype=np.float64)
        p_pre = p_br + (0.095 if arm == "R" else 0.032) * n_br

        # Verify IK feasibility & clearance on scratch MjData before moving the arm.
        q_seed = self.ik._best_wrist_seed(arm, rot_br, "pad", use_scratch_qpos=False)
        ik_t = self.ik.solve_arm_ik(
            arm,
            p_br,
            rot_br,
            site_kind="pad",
            q_init=q_seed,
            rot_weight=0.35,
            max_iters=36,
            check_clearance=True,
            allow_tank_contact=True,
            safe_margin=0.010,
            allow_reseed=True,
        )
        ik_h = self.ik.solve_arm_ik(
            arm,
            p_hov,
            rot_br,
            site_kind="pad",
            q_init=ik_t.q,
            rot_weight=0.32,
            max_iters=30,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.016,
        )
        if require_strict_plan:
            if (
                ik_h.pos_err_m > 0.025
                or ik_h.min_clearance_m < self.cfg.stage2_min_plan_clearance_m
                or ik_t.min_clearance_m < 0.014
            ):
                return False

        b = self.brace
        b.arm = arm
        b.flash_side = "neg_y"
        b.target_force_n = float(np.clip(f_tgt, 24.0, 45.0))
        b.grip_open_frac = 0.0
        self._brace_anchor_local_xy = (float(lx), float(ly))
        other = "R" if arm == "L" else "L"

        # Close jaws completely in open air before transiting above tank.
        q_c = self.env.get_arm_qpos(arm).copy()
        for _ in range(10):
            self.env.command_arm(arm, q_c)
            self.env.command_gripper(arm, 0.0)
            self.env.command_arm(other, hold_other_q)
            step_cb(SkillPhase.APPROACH)

        if arm == "R":
            # From q_R_ready (z ~ 1.30 m), straight high-air Cartesian transit keeps R pad
            # strictly >= 1.26 m above the 1.11 m tank crown (never dips in a joint-space arc).
            _move_cartesian_guarded(
                self.env,
                self.ik,
                "R",
                p_hov,
                rot_br,
                "pad",
                0.0,
                SkillPhase.APPROACH,
                step_cb,
                max_speed_mps=0.28,
                pos_tol_m=0.018,
                rot_tol_rad=0.18,
                max_steps=95,
                allow_tank_contact=False,
                safe_margin=0.016,
                hold_other_arm_q=hold_other_q,
            )
        else:
            _safe_move_joint_guarded(
                self.env,
                self.ik,
                arm,
                ik_h.q,
                0.0,
                SkillPhase.APPROACH,
                step_cb,
                max_step_rad=0.055,
                allow_tank_contact=False,
                avoid_flash_zone=True,
                hold_other_arm_q=hold_other_q,
            )

        b.q_cmd = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_pre,
            rot_br,
            "pad",
            0.0,
            SkillPhase.BRACE_PRESS,
            step_cb,
            max_speed_mps=0.10 if arm == "R" else 0.15,
            pos_tol_m=0.010,
            max_steps=130 if arm == "R" else 110,
            allow_tank_contact=(arm != "R"),
            safe_margin=0.012 if arm == "R" else 0.004,
            stop_on_force_n=1.0 if arm == "R" else 2.0,
            hold_other_arm_q=hold_other_q,
        )
        # Bleed any MIT spring lead accumulated during pre-descent before closed-loop preload.
        f_pre_w, _ = _ext_wrench_world(self.env, arm)
        if float(np.linalg.norm(f_pre_w)) > 2.0:
            b.q_cmd = self.env.get_arm_qpos(arm).copy()

        # Closed-loop gentle normal descent to full target preload.
        engaged = False
        is_mit = self.env.control_mode == ControlMode.MIT_PHASE4
        for _ in range(220 if arm == "R" else 130):
            p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[arm])
            f_w, _ = _ext_wrench_world(self.env, arm)
            fn = abs(float(np.dot(f_w, n_br)))
            fm = float(np.linalg.norm(f_w))
            tfn = float(self.env.task._filtered_tank_fn.get(arm, 0.0))
            f_eff = max(fn, fm, tfn)
            _, _, _, tilt_eng = self.env.get_tank_pose_se2()
            if arm == "R" and (tilt_eng > 1.8 or f_eff > 52.0):
                b.normal = n_br.copy()
                b.rot_target = rot_br.copy()
                b.active = True
                self._release_brace_high(step_cb, hold_other_q)
                return False
            if f_eff >= 0.85 * b.target_force_n:
                # Bleed touchdown spring lead cleanly so peak_brace_force stays < 46 N.
                q_live_td = self.env.get_arm_qpos(arm)
                bleed_td = 0.55 if arm == "R" else 0.30
                b.q_cmd = b.q_cmd + bleed_td * (q_live_td - b.q_cmd)
                engaged = True
                break
            if arm == "R":
                v_desc = -0.026 if f_eff < 1.0 else -0.008
            elif f_eff < 4.0:
                v_desc = -0.044
            elif is_mit:
                v_desc = -0.020
            else:
                v_desc = -0.012
            e_tan = (p_br - p_pad) - float(np.dot(p_br - p_pad, n_br)) * n_br
            b.q_cmd = self.ik.step_differential_ik(
                arm,
                np.clip(1.6 * e_tan, -0.030, 0.030) + v_desc * n_br,
                2.2 * rotmat_to_rotvec(rot_br @ r_pad.T),
                site_kind="pad",
                dt=0.02,
                max_dq_rad=0.026 if is_mit else 0.016,
                check_clearance=False,
                allow_tank_contact=True,
                q_cur=b.q_cmd,
                rot_weight=0.38,
            )
            self.env.command_arm(arm, b.q_cmd)
            self.env.command_gripper(arm, 0.0)
            self.env.command_arm(other, hold_other_q)
            step_cb(SkillPhase.BRACE_PRESS)

        p_pad_end, _ = self.env.get_site_pose(self.env.pad_site_id[arm])
        p_tk_end, r_tk_end = self._tank_pose()
        b.anchor_pos = p_pad_end.copy()
        b.normal = n_br.copy()
        b.rot_target = rot_br.copy()
        b.active = True
        b._last_reposition_time = float(self.env.data.time)
        self._brace_contact_q = self.env.get_arm_qpos(arm).copy()
        self._brace_wrist_lock = b.q_cmd[4:].copy()
        self._brace_tank_xy0 = p_tk_end[:2].copy()
        self._brace_anchor_world_xy = p_pad_end[:2].copy()
        self._brace_anchor_local_3 = r_tk_end.T @ (p_pad_end - p_tk_end)
        self._brace_force_cmd = float(b.target_force_n)
        # Settle preload firmly for 8 ticks before peel arm moves so tank is pinned.
        for _ in range(8):
            self._hold_brace_step()
            self.env.command_arm(other, hold_other_q)
            step_cb(SkillPhase.BRACE_PRESS)
        return engaged or True

    def _release_brace_high(
        self,
        step_cb: Callable[[SkillPhase], None],
        hold_other_q: np.ndarray,
    ) -> None:
        """Lift active silicone-pad brace straight up to high open air keeping jaw-lift orientation."""
        b = self.brace
        if not b.active:
            return
        arm = b.arm
        other = "R" if arm == "L" else "L"
        th = float(self.env.station_spec.table_height_m)
        # Bleed 100% of downward normal preload and lift straight UP (+Z) out of contact
        # unconditionally (never let a clearance barrier trap the pad on the tank crown!).
        q_live = self.env.get_arm_qpos(arm)
        b.q_cmd = q_live.copy()
        for _ in range(18):
            _, r_pad = self.env.get_site_pose(self.env.pad_site_id[arm])
            w_hold = 2.0 * rotmat_to_rotvec(b.rot_target @ r_pad.T)
            b.q_cmd = self.ik.step_differential_ik(
                arm,
                np.array([0.0, 0.0, 0.14], dtype=np.float64),
                w_hold,
                site_kind="pad",
                dt=0.02,
                max_dq_rad=0.036,
                check_clearance=False,
                allow_tank_contact=True,
                q_cur=b.q_cmd,
                rot_weight=0.30,
            )
            self.env.command_arm(arm, b.q_cmd)
            self.env.command_gripper(arm, 0.0)
            self.env.command_arm(other, hold_other_q)
            step_cb(SkillPhase.RETREAT)
        p_pad, _ = self.env.get_site_pose(self.env.pad_site_id[arm])
        p_hi = np.array(
            [float(p_pad[0]), float(p_pad[1]), max(float(p_pad[2]) + 0.16, th + 0.48)],
            dtype=np.float64,
        )
        b.q_cmd = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_hi,
            b.rot_target if arm == "R" else None,
            "pad",
            0.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.26,
            pos_tol_m=0.020,
            max_steps=38,
            allow_tank_contact=True,
            safe_margin=0.010,
            hold_other_arm_q=hold_other_q,
        )
        b.active = False
        self._brace_anchor_local_xy = None
        self._brace_contact_q = None
        self._brace_wrist_lock = None
        self._brace_tank_xy0 = None
        self._brace_anchor_world_xy = None
        self._brace_anchor_local_3 = None

    def _release_and_lift_peel_arm(
        self,
        arm: str,
        q_arm: np.ndarray,
        open_frac: float,
        step_cb: Callable[[SkillPhase], None],
        *,
        drop_phase: SkillPhase = SkillPhase.RETREAT,
    ) -> np.ndarray:
        """Bleed tension, open jaws cleanly, back away from tank, then lift high."""
        th = float(self.env.station_spec.table_height_m)
        _, u_fwd, _, _ = self.env.get_base_frame()
        p0, r0 = self.env.get_site_pose(self.env.tcp_site_id[arm])
        clr0 = min(
            self.ik.min_clearance(self.env.data, arm, allow_tank_contact=False),
            self._true_metal_clearance(arm),
        )
        if clr0 >= 0.036:
            _, r_tk_sl = self._tank_pose()
            ex_tk_sl = r_tk_sl @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
            # Slacken slightly North-East (toward table) so the hanging flash catenary
            # drops away from torso_link and R_shoulder_roll_link instead of swinging South.
            shift_sl = (0.05 * u_fwd + 0.04 * ex_tk_sl) if arm == "R" else np.zeros(3)
            p_slack = np.array(
                [
                    float(p0[0] + shift_sl[0]),
                    float(p0[1] + shift_sl[1]),
                    max(float(p0[2]) - 0.035, th + 0.14),
                ],
                dtype=np.float64,
            )
            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_slack,
                r0,
                "tcp",
                open_frac,
                drop_phase,
                step_cb,
                max_speed_mps=0.14,
                max_steps=16,
                allow_tank_contact=False,
                safe_margin=0.018,
                brace_hold_cb=lambda: self._hold_brace_step(target_force_n=26.0),
            )

        # 1) Open peel jaws FIRST while holding brace arm firmly on the crown (never release
        # brace before peel arm backs cleanly clear of the hanging flash sheet!).
        other_arm = "L" if arm == "R" else "R"
        for _ in range(36):
            open_frac = min(1.0, open_frac + 0.14)
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            if self.brace.active:
                self._hold_brace_step(target_force_n=26.0)
            step_cb(drop_phase)
            idx_g = 0 if arm == "L" else 1
            jaw_now = self.env.get_jaw_straddle(arm, "neg_y")
            if (
                float(self.env.read_gripper_open_frac()[idx_g]) >= 0.92
                and float(jaw_now["total_force_n"]) < 3.0
            ):
                break

        # 2) Back peel arm South-Outward away from the hanging flash & tank BEFORE lifting,
        # while the brace arm keeps the tank pinned flat (prevents RETREAT tank tilt/bump!).
        brace_cb_ret = (
            (lambda: self._hold_brace_step(target_force_n=26.0))
            if self.brace.active
            else None
        )
        q_other_held = self.env.get_arm_qpos(other_arm).copy()
        hold_q_ret = None if self.brace.active else q_other_held

        p1, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
        _, r_tk_ret = self._tank_pose()
        ex_tk_ret = r_tk_ret @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        out_x = 0.11 * ex_tk_ret if arm == "R" else -0.055 * ex_tk_ret
        p_back = p1 - (0.09 if arm == "R" else 0.12) * u_fwd + out_x
        p_back[2] = max(float(p1[2]) + 0.08, th + 0.20)
        q_arm = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_back,
            None,
            "tcp",
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.22,
            pos_tol_m=0.020,
            max_steps=28,
            safe_margin=0.018,
            brace_hold_cb=brace_cb_ret,
            hold_other_arm_q=hold_q_ret,
        )
        p2, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
        p_up = np.array(
            [float(p2[0]), float(p2[1]), max(float(p2[2]) + 0.14, th + 0.54)],
            dtype=np.float64,
        )
        q_arm = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_up,
            None,
            "tcp",
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.28,
            pos_tol_m=0.020,
            max_steps=30,
            safe_margin=0.018,
            brace_hold_cb=brace_cb_ret,
            hold_other_arm_q=hold_q_ret,
        )

        # 3) Now that peel arm is completely clear and parked high, lift brace cleanly.
        if self.brace.active and drop_phase == SkillPhase.RETREAT:
            self._release_brace_high(step_cb, q_arm)
        return q_arm

    # ------------------------------------------------------------------ Stage-1 ear clamp
    def _acquire_stage1_ear_clamp(
        self,
        spec: EpisodeSpec,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_retries: int = 1,
    ) -> tuple[bool, np.ndarray, float]:
        """Acquire verified zero-contact R dual-jaw straddle on the +X ear north tip."""
        arm = "R"
        th = float(self.env.station_spec.table_height_m)
        is_mit = spec.control_mode == ControlMode.MIT_PHASE4
        min_tcp_z = th + self.cfg.ear_min_tcp_z_offset_m
        bl_base = np.asarray(self.cfg.ear_bite_local, dtype=np.float64)

        # Map clamp_col_offset in {-1, 0, +1} strictly INSIDE the ear (never north of col 7!).
        col_dy = {
            -1: -0.003,
            0: 0.0,
            1: 0.0,
        }.get(int(np.clip(spec.clamp_col_offset, -1, 1)), 0.0)
        dz_corr = 0.0
        dx_extra = 0.0
        q_arm = self.env.get_arm_qpos(arm).copy()
        open_frac = 1.0
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx[arm]

        for attempt in range(max_retries + 1):
            p_tk, r_tk = self._tank_pose()
            mode_dz = 0.0 if is_mit else float(self.cfg.ear_bite_posff_dz_m)
            bl = bl_base + np.array([dx_extra, col_dy, dz_corr + mode_dz], dtype=np.float64)
            bl[0] = max(float(bl[0]), self.cfg.ear_min_x_local)
            z_in = _normalize(r_tk @ np.asarray(self.cfg.ear_z_in_local, dtype=np.float64))
            rad_r = math.radians(float(self.cfg.ear_roll_deg))
            y_hint = _normalize(
                r_tk
                @ np.array(
                    [math.sin(rad_r), 0.0, float(self.cfg.ear_y_sign) * math.cos(rad_r)],
                    dtype=np.float64,
                )
            )
            rot_c = tool_rot(z_in, y_hint)

            p_pre = p_tk + r_tk @ (bl + np.array([0.070, 0.0, 0.036], dtype=np.float64))
            p_pre[2] = max(float(p_pre[2]), min_tcp_z + 0.030)
            p_hov = p_pre + np.array([0.0, 0.0, 0.16], dtype=np.float64)
            p_near = p_tk + r_tk @ (bl + np.array([0.026, 0.0, 0.004], dtype=np.float64))
            p_near[2] = max(float(p_near[2]), th + 0.088)

            ph = SkillPhase.APPROACH if attempt == 0 else SkillPhase.RECOVERY
            if attempt == 0:
                q_arm = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_hov,
                    rot_c,
                    "tcp",
                    1.0,
                    ph,
                    step_cb,
                    max_speed_mps=0.28,
                    pos_tol_m=0.012,
                    rot_tol_rad=0.08,
                    max_steps=95,
                    allow_tank_contact=False,
                    safe_margin=0.016,
                    brace_hold_cb=self._hold_brace_step,
                )
            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_pre,
                rot_c,
                "tcp",
                1.0,
                ph,
                step_cb,
                max_speed_mps=0.20,
                pos_tol_m=0.010,
                rot_tol_rad=0.10,
                max_steps=70,
                allow_tank_contact=False,
                safe_margin=0.016,
                brace_hold_cb=self._hold_brace_step,
            )
            # Linear Cartesian slide to 22 mm stand-off prevents joint-chord Z droop into table_top.
            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_near,
                rot_c,
                "tcp",
                1.0,
                ph,
                step_cb,
                max_speed_mps=0.14,
                pos_tol_m=0.008,
                rot_tol_rad=0.10,
                max_steps=45,
                allow_tank_contact=False,
                safe_margin=0.012,
                brace_hold_cb=self._hold_brace_step,
            )

            # Closed-loop trim guarding PHYSICAL (q_live + dq) metal & table clearance so both
            # MIT and POSITION_FF spring lead converge cleanly to lv_cur ~ 0.2665 without ever
            # colliding with hull_2 or table_top.
            if not is_mit:
                met_margin_eff = max(self.cfg.ear_pre_metal_margin_m, 0.0044)
            elif attempt > 0:
                met_margin_eff = max(self.cfg.ear_pre_metal_margin_m, 0.0040)
            else:
                met_margin_eff = self.cfg.ear_pre_metal_margin_m
            ei_loc = np.array([0.0, 0.0, 0.016 if is_mit else 0.002], dtype=np.float64)
            n_tr = 84 if is_mit else 76
            for k_tr in range(n_tr):
                p_tk, r_tk = self._tank_pose()
                d_tm = self._true_metal_clearance(arm)
                d_tbl = self._true_table_clearance(arm)
                p_live = p_tk + r_tk @ bl
                p_live[2] = max(float(p_live[2]), min_tcp_z)
                if is_mit and d_tbl < 0.0125:
                    p_live[2] += min(0.012, 1.4 * (0.0125 - d_tbl))
                p_cur, r_cur = self.env.get_site_pose(self.env.tcp_site_id[arm])
                er = p_live - p_cur
                err_norm = float(np.linalg.norm(er))
                if k_tr >= 16 and err_norm < 0.0022:
                    break
                if err_norm < (0.052 if is_mit else 0.048):
                    er_loc = r_tk.T @ er
                    dx_int = (
                        0.16 * float(er_loc[0])
                        if (er_loc[0] >= 0.0 or d_tm >= met_margin_eff + 0.0004)
                        else 0.0
                    )
                    if attempt > 0:
                        x_int_lo = -0.028
                    elif is_mit and k_tr >= 28 and d_tm >= 0.0105 and err_norm > 0.007:
                        # Unstick MIT arm if flexcomp ear edge stalls convergence (>10.5 mm from tank).
                        x_int_lo = -0.044
                    else:
                        x_int_lo = -0.030
                    ei_loc[0] = float(np.clip(ei_loc[0] + dx_int, x_int_lo, 0.012))
                    ei_loc[1] = float(np.clip(ei_loc[1] + 0.14 * float(er_loc[1]), -0.018, 0.018))
                    ei_loc[2] = float(np.clip(ei_loc[2] + 0.14 * float(er_loc[2]), -0.010, 0.026))
                ei_b = r_tk @ ei_loc
                res = self.ik.solve_arm_ik(
                    arm,
                    p_live + ei_b + np.clip(0.40 * er, -0.009, 0.009),
                    rot_c,
                    site_kind="tcp",
                    q_init=q_arm,
                    rot_weight=0.28,
                    max_iters=24,
                    check_clearance=False,
                )
                if is_mit:
                    step_cap = 0.014 if d_tm < 0.008 else 0.024
                else:
                    step_cap = 0.010 if d_tm < 0.010 else 0.018
                dq_full = np.clip(res.q - q_arm, -step_cap, step_cap)
                q_live = self.env.get_arm_qpos(arm)
                # Always guard predicted PHYSICAL pose (q_live + dq) on scratch MjData.
                accepted = False
                for alpha in (1.0, 0.5, 0.25):
                    dq_try = alpha * dq_full
                    d_sc.qpos[:] = self.env.data.qpos
                    d_sc.qpos[qadr] = q_live + dq_try
                    mujoco.mj_kinematics(self.env.model, d_sc)
                    d_met_try = self._true_metal_clearance(arm, d_sc)
                    d_tbl_try = self._true_table_clearance(arm, d_sc)
                    met_ok = (d_met_try >= met_margin_eff) or (d_met_try >= d_tm)
                    tbl_ok = (d_tbl_try >= self.cfg.ear_pre_table_margin_m) or (d_tbl_try >= d_tbl)
                    if met_ok and tbl_ok:
                        q_arm = q_arm + dq_try
                        accepted = True
                        break
                if (not accepted) and (
                    d_tm < met_margin_eff
                    or d_tbl < self.cfg.ear_pre_table_margin_m
                ):
                    # Gentle East/Up backoff WITH full orientation lock (never w_cmd=None!).
                    if is_mit and d_tm < met_margin_eff:
                        q_arm = q_arm + 0.55 * (q_live - q_arm)
                    v_out = np.zeros(3, dtype=np.float64)
                    if d_tm < met_margin_eff:
                        v_out += 0.045 * (r_tk @ np.array([1.0, 0.0, 0.0], dtype=np.float64))
                    if d_tbl < self.cfg.ear_pre_table_margin_m:
                        v_out[2] += 0.14 if (is_mit and d_tbl < 0.0070) else 0.050
                    w_hold = 2.0 * rotmat_to_rotvec(rot_c @ r_cur.T)
                    q_arm = self.ik.step_differential_ik(
                        arm,
                        v_out,
                        w_hold,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.018 if (is_mit and d_tbl < 0.0070) else 0.010,
                        check_clearance=False,
                        q_cur=q_arm,
                        rot_weight=0.45,
                    )
                elif is_mit and d_tbl < 0.0065:
                    w_hold = 2.0 * rotmat_to_rotvec(rot_c @ r_cur.T)
                    q_arm = self.ik.step_differential_ik(
                        arm,
                        np.array([0.0, 0.0, 0.055], dtype=np.float64),
                        w_hold,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.011,
                        check_clearance=False,
                        q_cur=q_arm,
                        rot_weight=0.45,
                    )
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, 1.0)
                self._hold_brace_step()
                step_cb(ph)

            # Release stored westward MIT spring preload before jaws close so closing R_jaw1
            # stays parked cleanly without lunging West into tank_body_hull_2_geom.
            if self._true_metal_clearance(arm) < 0.0060:
                q_live_pre = self.env.get_arm_qpos(arm)
                q_arm = q_arm + 0.50 * (q_live_pre - q_arm)

            # Close jaws smoothly to dual-sided straddle on the +X ear, guarding live metal clr.
            open_frac = 1.0
            for _ in range(130):
                jaw = self.env.get_jaw_straddle(arm, "neg_y")
                fn = float(jaw["total_force_n"])
                g_m = float(self.env.read_gripper_open_frac()[1])
                if jaw["straddled"] and fn >= 185.0 and g_m <= 0.28:
                    open_frac = max(0.0, g_m - 0.06)
                    break
                if jaw["jaw1_contacts"] == 0 and jaw["jaw2_contacts"] == 0:
                    d_o = 0.035
                elif not jaw["straddled"]:
                    d_o = 0.016
                elif fn < 110.0:
                    d_o = 0.010
                else:
                    d_o = 0.005
                open_frac = max(0.0, open_frac - d_o)
                d_tm_c = self._true_metal_clearance(arm)
                d_tbl_c = self._true_table_clearance(arm)
                if d_tm_c < 0.0044:
                    q_live_c = self.env.get_arm_qpos(arm)
                    q_arm = q_arm + 0.65 * (q_live_c - q_arm)
                if d_tm_c < 0.0034 or d_tbl_c < 0.0085:
                    _, r_tk_c = self._tank_pose()
                    _, r_cur_c = self.env.get_site_pose(self.env.tcp_site_id[arm])
                    v_out = np.zeros(3, dtype=np.float64)
                    if d_tm_c < 0.0034:
                        v_out += 0.065 * (r_tk_c @ np.array([1.0, 0.0, 0.0], dtype=np.float64))
                    if d_tbl_c < 0.0085:
                        v_out[2] += 0.050
                    w_hold = 2.0 * rotmat_to_rotvec(rot_c @ r_cur_c.T)
                    q_arm = self.ik.step_differential_ik(
                        arm, v_out, w_hold, site_kind="tcp", dt=0.02,
                        max_dq_rad=0.012, check_clearance=False, q_cur=q_arm,
                        rot_weight=0.45,
                    )
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self._hold_brace_step()
                step_cb(SkillPhase.CLAMP)

            for _ in range(6):
                d_tm_c = self._true_metal_clearance(arm)
                d_tbl_c = self._true_table_clearance(arm)
                if d_tm_c < 0.0044:
                    q_live_c = self.env.get_arm_qpos(arm)
                    q_arm = q_arm + 0.65 * (q_live_c - q_arm)
                if d_tm_c < 0.0034 or d_tbl_c < 0.0085:
                    _, r_tk_c = self._tank_pose()
                    _, r_cur_c = self.env.get_site_pose(self.env.tcp_site_id[arm])
                    v_out = np.zeros(3, dtype=np.float64)
                    if d_tm_c < 0.0034:
                        v_out += 0.065 * (r_tk_c @ np.array([1.0, 0.0, 0.0], dtype=np.float64))
                    if d_tbl_c < 0.0085:
                        v_out[2] += 0.050
                    w_hold = 2.0 * rotmat_to_rotvec(rot_c @ r_cur_c.T)
                    q_arm = self.ik.step_differential_ik(
                        arm, v_out, w_hold, site_kind="tcp", dt=0.02,
                        max_dq_rad=0.012, check_clearance=False, q_cur=q_arm,
                        rot_weight=0.45,
                    )
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self._hold_brace_step()
                step_cb(SkillPhase.CLAMP)

            jaw = self.env.get_jaw_straddle(arm, "neg_y")
            if bool(jaw["straddled"]) and float(jaw["total_force_n"]) >= 80.0:
                return True, q_arm, open_frac

            if attempt < max_retries:
                q_arm = self.env.get_arm_qpos(arm).copy()
                for _ in range(14):
                    open_frac = min(1.0, open_frac + 0.18)
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self._hold_brace_step()
                    step_cb(SkillPhase.RECOVERY)
                d_tm_ret = self._true_metal_clearance(arm)
                d_tbl_ret = self._true_table_clearance(arm)
                # Back out +X_tank AND lift off table with strict zero-contact guard before retrying.
                _, r_tk_r = self._tank_pose()
                p_rec, r_rec = self.env.get_site_pose(self.env.tcp_site_id[arm])
                ex_tk = r_tk_r @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
                p_rec_out = p_rec + 0.055 * ex_tk + np.array([0.0, 0.0, 0.050], dtype=np.float64)
                p_rec_out[2] = max(float(p_rec_out[2]), th + 0.135)
                q_arm = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_rec_out,
                    r_rec,
                    "tcp",
                    1.0,
                    SkillPhase.RECOVERY,
                    step_cb,
                    max_speed_mps=0.18,
                    pos_tol_m=0.012,
                    max_steps=26,
                    allow_tank_contact=False,
                    safe_margin=0.014,
                    brace_hold_cb=self._hold_brace_step,
                )
                n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
                if d_tm_ret >= 0.0100:
                    dx_extra = max(-0.0015, dx_extra - 0.0015)
                if n1 > 0 and n2 == 0:
                    dz_corr = min(0.004, dz_corr + 0.003)
                elif d_tbl_ret >= 0.012:
                    dz_corr = max(-0.0025, dz_corr - (0.0025 if (n2 > 0 and n1 == 0) else 0.0020))

        return False, q_arm, open_frac

    # ------------------------------------------------------------------ Tank-frame sweep
    def _sweep_tank_waypoints(
        self,
        arm: str,
        q_arm: np.ndarray,
        open_frac: float,
        wps_spec: tuple[tuple[np.ndarray, float, float, float], ...],
        stop_fn: Callable[[], bool],
        phase_fn: Callable[[], SkillPhase],
        step_cb: Callable[[SkillPhase], None],
        *,
        rot_pull_loc: np.ndarray | None = None,
        early_next_fn: Callable[[int, np.ndarray], bool] | None = None,
        min_x_local: float | None = None,
        min_z_world: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Force-capped, tilt-capped, clearance-safe tank-local waypoint peel sweep."""
        idx = 0 if arm == "L" else 1
        p_sh = self.env.data.xpos[self.ik.shoulder_body_id[arm]].copy()
        th = float(self.env.station_spec.table_height_m)
        z_floor = min_z_world if min_z_world is not None else (th + 0.084)

        for wp_idx, (wp_l, v_nom, f_soft, f_cap) in enumerate(wps_spec):
            for k_wp in range(180):
                if stop_fn():
                    return q_arm, open_frac

                p_tk, r_tk = self._tank_pose()
                p_tcp, r_tcp = self.env.get_site_pose(self.env.tcp_site_id[arm])
                p_loc = r_tk.T @ (p_tcp - p_tk)
                if early_next_fn is not None and early_next_fn(wp_idx, p_loc):
                    break

                jaw = self.env.get_jaw_straddle(arm, "neg_y")
                fn = float(jaw["total_force_n"])
                sm = self.env.get_seam_state("neg_y")
                if not jaw["straddled"] and fn < 6.0 and int(sm["intact"]) > 2:
                    return q_arm, open_frac

                p_tgt = p_tk + r_tk @ wp_l
                p_tgt[2] = max(float(p_tgt[2]), z_floor)
                x_cap = self.cfg.max_world_x_ear_m if wp_idx == 0 else self.cfg.max_world_x_seam_m
                if arm == "R":
                    p_tgt[0] = min(float(p_tgt[0]), x_cap)
                    if wp_idx >= 1:
                        # Hard world-Y safety wall north of torso_link so neither R_base_cam_bracket_col
                        # nor the hanging peeled flash skirt ever strikes torso_link.
                        y_min_torso = float(self.env.get_base_frame()[0][1]) + 0.46
                        p_tgt[1] = max(float(p_tgt[1]), y_min_torso)
                d_sh = float(np.linalg.norm(p_tcp - p_sh))
                d_sh_tgt = float(np.linalg.norm(p_tgt - p_sh))
                if d_sh > 0.885 and d_sh_tgt > d_sh - 0.01:
                    break

                err = p_tgt - p_tcp
                dist = float(np.linalg.norm(err))
                if dist < 0.025:
                    break

                fw, _ = _ext_wrench_world(self.env, arm)
                fm = float(np.linalg.norm(fw))
                _, _, _, tilt = self.env.get_tank_pose_se2()

                if fm < f_soft:
                    v_sc = 1.0
                elif fm < f_cap:
                    v_sc = max(0.14, 1.0 - (fm - f_soft) / max(f_cap - f_soft, 1.0))
                else:
                    v_sc = -0.20

                is_mit_sw = self.env.control_mode == ControlMode.MIT_PHASE4
                if arm == "L":
                    tilt_hold_eff, tilt_throt_eff = 1.55, 1.00
                elif wp_idx == 0:
                    tilt_hold_eff, tilt_throt_eff = (1.28, 0.85) if is_mit_sw else (2.05, 1.35)
                else:
                    tilt_hold_eff, tilt_throt_eff = 1.15, 0.75
                if tilt > tilt_hold_eff:
                    v_sc = 0.0
                elif tilt > tilt_throt_eff:
                    frac = (tilt - tilt_throt_eff) / max(
                        tilt_hold_eff - tilt_throt_eff, 0.1
                    )
                    v_sc = min(v_sc, max(0.10, 0.45 * (1.0 - frac)))
                if arm == "L" and float(self.env.task._filtered_tank_fn.get("R", 0.0)) > 43.0:
                    v_sc = 0.0

                # Crisp 3-tick ramp on wp 0 delivers clean dynamic ear snap before tank tilts.
                ramp = min(1.0, (k_wp + 1) / 3.0) if wp_idx == 0 else 1.0
                if v_sc > 0.0:
                    v_cmd = (v_nom * v_sc * ramp) * (err / dist)
                elif (wp_idx >= 1 or arm == "L") and tilt > tilt_hold_eff + 0.50:
                    # Stronger settle ONLY in high air (never plunge into table_top during wp 0!).
                    v_cmd = np.array([0.0, 0.0, -0.08], dtype=np.float64)
                elif (wp_idx >= 1 or arm == "L") and tilt > tilt_hold_eff + 0.35:
                    # Gently lower tension back toward table so tilted tank settles flat.
                    v_cmd = np.array([0.0, 0.0, -0.04], dtype=np.float64)
                elif fm > f_cap and fm > 1.0:
                    # Shed excess peel tension directly along the force-relief direction.
                    v_cmd = 0.06 * (fw / fm)
                else:
                    v_cmd = np.zeros(3, dtype=np.float64)

                # Hard world-X safety wall west of plc_cabinet_body (x=1.70) & plc_post_se (x=1.73).
                if arm == "R" and float(p_tcp[0]) >= x_cap - 0.02:
                    if wp_idx == 0:
                        break
                    if float(v_cmd[0]) > 0.0:
                        v_cmd[0] = 0.0

                # Enforce outward +X wall guard only while beside the +X tank wall (y > -0.35, z < 0.24).
                if (
                    min_x_local is not None
                    and float(p_loc[0]) < min_x_local
                    and float(p_loc[1]) > -0.35
                    and float(p_loc[2]) < 0.24
                ):
                    ex_w = r_tk @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    vx = float(np.dot(v_cmd, ex_w))
                    if vx < 0.04:
                        v_cmd = v_cmd + (0.04 - vx) * ex_w
                if float(p_tcp[2]) < z_floor and float(v_cmd[2]) < 0.02 and v_sc > 0.0:
                    v_cmd[2] = 0.03
                in_ear_exit = arm == "R" and wp_idx == 0
                low_r_table = arm == "R" and (wp_idx == 0 or float(p_tcp[2]) < th + 0.18)
                d_tbl_wp = self._true_table_clearance(arm) if low_r_table else 1.0
                if in_ear_exit:
                    if d_tbl_wp < 0.0095:
                        v_cmd[2] = max(float(v_cmd[2]), 0.14 if d_tbl_wp < 0.0070 else 0.095)
                    elif d_tbl_wp < 0.017 and v_sc > 0.0:
                        v_cmd[2] = max(float(v_cmd[2]), 0.078 if d_tbl_wp < 0.013 else 0.055)
                elif low_r_table and d_tbl_wp < 0.011:
                    v_cmd[2] = max(float(v_cmd[2]), 0.16 if d_tbl_wp < 0.0065 else 0.10)

                w_cmd: np.ndarray | None = None
                if tilt > self.cfg.max_tilt_hold_deg and d_tbl_wp >= 0.014:
                    w_cmd = None
                elif in_ear_exit or (low_r_table and d_tbl_wp < 0.011):
                    # Hold upright roll=-2 deg (-0.5 deg if d_tbl < 11 mm) on ear exit or
                    # whenever R is low near table_top so R_base_d405_cam_col stays clear.
                    z_h = _normalize(r_tk @ np.asarray(self.cfg.ear_z_in_local, dtype=np.float64))
                    rad_h = math.radians(-0.5 if d_tbl_wp < 0.011 else -2.0)
                    y_h = _normalize(
                        r_tk
                        @ np.array(
                            [math.sin(rad_h), 0.0, float(self.cfg.ear_y_sign) * math.cos(rad_h)],
                            dtype=np.float64,
                        )
                    )
                    rot_hold = tool_rot(z_h, y_h)
                    w_cmd = 2.2 * rotmat_to_rotvec(rot_hold @ r_tcp.T)
                elif rot_pull_loc is not None and (wp_idx >= 1 or arm == "L"):
                    x_f = r_tcp[:, 0].copy()
                    z_p = r_tk @ rot_pull_loc
                    z_p = _normalize(z_p - float(np.dot(z_p, x_f)) * x_f)
                    y_p = _normalize(np.cross(z_p, x_f))
                    w_cmd = 1.4 * rotmat_to_rotvec(np.column_stack([x_f, y_p, z_p]) @ r_tcp.T)

                _, det_live, *_ = self.ik.clearance_breakdown(
                    self.env.data, arm, allow_tank_contact=True
                )
                d_met_live = float(det_live.get("d_tank_metal", 1.0))
                d_tbl_live = float(det_live.get("d_table", 1.0))
                d_obs_live = min(
                    float(det_live.get("d_conveyor", 1.0)),
                    float(det_live.get("d_torso", 1.0)),
                    float(det_live.get("d_self", 1.0)),
                    float(det_live.get("d_other_arm", 1.0)),
                )
                need_clr_guard = (d_obs_live < 0.030) or (
                    (not in_ear_exit) and ((d_met_live < 0.009) or (d_tbl_live < 0.015))
                )

                q_next = self.ik.step_differential_ik(
                    arm,
                    v_cmd,
                    w_cmd,
                    site_kind="tcp",
                    dt=0.02,
                    max_dq_rad=0.072 if v_nom >= 0.36 else 0.048,
                    check_clearance=need_clr_guard,
                    allow_tank_contact=True,
                    q_cur=q_arm,
                    rot_weight=0.36 if in_ear_exit else 0.14,
                    safe_margin=0.012,
                )
                bleed_fm = 55.0 if (arm == "R" and wp_idx == 0) else 47.0
                if fm > bleed_fm and (not in_ear_exit or d_tbl_wp >= 0.015):
                    bleed_p = float(np.clip(0.35 + 0.045 * (fm - bleed_fm), 0.35, 0.75))
                    q_next = q_next + bleed_p * (self.env.get_arm_qpos(arm) - q_next)
                elif tilt > self.cfg.max_tilt_hold_deg + 0.45 and (not in_ear_exit or d_tbl_wp >= 0.015):
                    bleed_t = float(
                        np.clip(0.55 + 0.45 * (tilt - (self.cfg.max_tilt_hold_deg + 0.45)), 0.55, 0.85)
                    )
                    q_next = q_next + bleed_t * (self.env.get_arm_qpos(arm) - q_next)
                elif tilt > self.cfg.max_tilt_hold_deg + 0.20 and (not in_ear_exit or d_tbl_wp >= 0.015):
                    bleed_t = float(
                        np.clip(0.25 + 0.25 * (tilt - (self.cfg.max_tilt_hold_deg + 0.20)), 0.25, 0.55)
                    )
                    q_next = q_next + bleed_t * (self.env.get_arm_qpos(arm) - q_next)
                if is_mit_sw and arm == "L":
                    # Joint-space MIT wrist-torque spring clamp on Stage-2 L peel
                    # (absorbed from real_action_replay): bounds L wrist torque cleanly.
                    kp_sw = self.env.get_arm_mit_kp(arm)
                    q_act_sw = self.env.get_arm_qpos(arm)
                    tau_w_live = float(
                        np.max(np.abs(self.env.data.qfrc_actuator[self.env.arm_dof_idx[arm]][4:]))
                    )
                    w_lim = 2.8 if tau_w_live > 13.0 else 7.2
                    q_next[4:] = q_act_sw[4:] + np.clip(
                        q_next[4:] - q_act_sw[4:], -w_lim / kp_sw[4:], w_lim / kp_sw[4:]
                    )
                q_arm = q_next

                # Maintain firm dual-jaw grip without locking stiff cooled ears into roll torque.
                g_m = float(self.env.read_gripper_open_frac()[idx])
                fn_hi = 330.0
                if fn > fn_hi:
                    open_frac = min(0.40, max(open_frac + 0.005, g_m + 0.002))
                elif fn < 185.0:
                    open_frac = max(0.0, min(open_frac - 0.038, g_m - 0.095))
                elif fn < 255.0:
                    open_frac = max(0.0, min(open_frac - 0.020, g_m - 0.055))

                opp_loc = (
                    np.array([-0.30, 0.95, 0.0], dtype=np.float64)
                    if arm == "R"
                    else np.array([0.55, 0.83, 0.0], dtype=np.float64)
                )
                opp_xy = (r_tk @ opp_loc)[:2]
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self._hold_brace_step(oppose_dir_xy=opp_xy, peel_force_n=fm)
                step_cb(phase_fn())

        return q_arm, open_frac

    # ------------------------------------------------------------------ Stage-2 guarded clamp
    def _plan_stage2_left_clamp(
        self,
        col: int,
    ) -> dict[str, Any] | None:
        """Scratch-verify a collision-free L straddle clamp plan on ``neg_y`` ``col``."""
        task = self.env.task
        th = float(self.env.station_spec.table_height_m)
        _, r_tk = self._tank_pose()
        vn = task.flex_vertices_world("neg_y").reshape(7, 25, 3)
        p5 = vn[5, col].copy()
        p6 = vn[6, col].copy()

        z_min_bite = th + 0.120
        z_local_cands = (
            np.array([0.99, 0.00, -0.05], dtype=np.float64),
            np.array([0.99, -0.14, -0.05], dtype=np.float64),
            np.array([0.98, 0.16, -0.05], dtype=np.float64),
            np.array([0.92, 0.38, -0.06], dtype=np.float64),
            np.array([0.82, 0.57, -0.06], dtype=np.float64),
            np.array([0.65, 0.76, -0.06], dtype=np.float64),
            np.array([0.45, 0.89, -0.05], dtype=np.float64),
        )
        y_signs = (1.0, -1.0)

        best: dict[str, Any] | None = None
        for z_loc in z_local_cands:
            z_w = _normalize(r_tk @ z_loc)
            z_xy = _normalize(np.array([float(z_w[0]), float(z_w[1]), 0.0], dtype=np.float64))
            for y_s in y_signs:
                # Slight 18-deg roll keeps L_side_palm_pad_col ~50 mm clear of table_top
                # while straddling the horizontal -X sidewall lip cleanly.
                y_vec = _normalize(r_tk @ np.array([0.0, 0.25 * y_s, 0.97 * y_s], dtype=np.float64))
                rot_l = tool_rot(z_w, y_vec)
                bite_d = 0.024 if col <= 9 else 0.032
                p_bite = p6 + bite_d * z_xy
                p_bite[2] = max(float(0.5 * (p5[2] + p6[2])), z_min_bite)
                p_pre = p6 - 0.075 * z_xy
                p_pre[2] = max(float(p_bite[2]) + 0.006, z_min_bite + 0.006)
                p_hov = p_pre - 0.045 * z_xy + np.array([0.0, 0.0, 0.24], dtype=np.float64)
                p_hov[2] = max(float(p_hov[2]), th + 0.36)

                q_seed = self.ik._best_wrist_seed("L", rot_l, "tcp", use_scratch_qpos=False)
                ik_bite = self.ik.solve_arm_ik(
                    "L",
                    p_bite,
                    rot_l,
                    site_kind="tcp",
                    q_init=q_seed,
                    rot_weight=0.28,
                    max_iters=36,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.012,
                    allow_reseed=True,
                )
                if ik_bite.pos_err_m > self.cfg.stage2_max_plan_pos_err_m:
                    continue
                if ik_bite.min_clearance_m < self.cfg.stage2_min_plan_clearance_m:
                    continue
                ik_pre = self.ik.solve_arm_ik(
                    "L",
                    p_pre,
                    rot_l,
                    site_kind="tcp",
                    q_init=ik_bite.q,
                    rot_weight=0.28,
                    max_iters=30,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.014,
                )
                ik_hov = self.ik.solve_arm_ik(
                    "L",
                    p_hov,
                    rot_l,
                    site_kind="tcp",
                    q_init=ik_pre.q,
                    rot_weight=0.26,
                    max_iters=28,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.016,
                )
                min_clr = min(
                    float(ik_bite.min_clearance_m),
                    float(ik_pre.min_clearance_m),
                    float(ik_hov.min_clearance_m),
                )
                max_err_bp = max(
                    float(ik_bite.pos_err_m),
                    float(ik_pre.pos_err_m),
                )
                if (
                    min_clr >= self.cfg.stage2_min_plan_clearance_m - 0.002
                    and max_err_bp <= self.cfg.stage2_max_plan_pos_err_m + 0.004
                    and float(ik_hov.pos_err_m) <= 0.045
                ):
                    score = min_clr - 0.5 * max_err_bp
                    if best is None or score > best["score"]:
                        best = {
                            "score": score,
                            "z_xy": z_xy,
                            "rot_l": rot_l,
                            "ik_hov": ik_hov,
                            "ik_pre": ik_pre,
                            "ik_bite": ik_bite,
                        }
        return best

    def _acquire_stage2_left_clamp(
        self,
        col: int,
        plan: dict[str, Any],
        step_cb: Callable[[SkillPhase], None],
    ) -> tuple[bool, np.ndarray, float]:
        """Execute scratch-verified L straddle clamp on intact ``-X`` flash lip."""
        task = self.env.task
        th = float(self.env.station_spec.table_height_m)
        z_xy = plan["z_xy"]
        rot_l = plan["rot_l"]

        def _light_brace_cb() -> float:
            return self._hold_brace_step(target_force_n=16.0)

        q_L = _safe_move_joint_guarded(
            self.env,
            self.ik,
            "L",
            plan["ik_hov"].q,
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            max_step_rad=0.055,
            allow_tank_contact=False,
            avoid_flash_zone=True,
            brace_hold_cb=_light_brace_cb,
        )

        open_L = 1.0
        is_mit_l = self.env.control_mode == ControlMode.MIT_PHASE4
        dz_trials = (+0.002, -0.006) if is_mit_l else (-0.007, -0.013)
        for att, dz_l in enumerate(dz_trials):
            vn = task.flex_vertices_world("neg_y").reshape(7, 25, 3)
            p5_l, p6_l = vn[5, col].copy(), vn[6, col].copy()
            p_pre_l = p6_l - 0.070 * z_xy
            p_pre_l[2] = max(float(0.5 * (p5_l[2] + p6_l[2])) + dz_l + 0.006, th + 0.122)
            ph = SkillPhase.APPROACH if att == 0 else SkillPhase.RECOVERY
            q_L = _move_cartesian_guarded(
                self.env,
                self.ik,
                "L",
                p_pre_l,
                rot_l,
                "tcp",
                1.0,
                ph,
                step_cb,
                max_speed_mps=0.18,
                pos_tol_m=0.010,
                max_steps=65,
                allow_tank_contact=False,
                safe_margin=0.016,
                brace_hold_cb=_light_brace_cb,
            )

            ei_l = np.zeros(3, dtype=np.float64)
            bite_d_l = 0.032 if col <= 9 else 0.044
            # Snapshot untouched lip target in tank-local frame BEFORE sliding onto the sheet
            # so L never chases self-induced flexcomp deflection downward!
            vn_snap = task.flex_vertices_world("neg_y").reshape(7, 25, 3)
            p5_s, p6_s = vn_snap[5, col].copy(), vn_snap[6, col].copy()
            p_bite_w0 = p6_s + bite_d_l * z_xy
            p_bite_w0[2] = max(float(0.5 * (p5_s[2] + p6_s[2])) + dz_l, th + 0.120)
            p_tk0, r_tk0 = self._tank_pose()
            p_bite_loc = r_tk0.T @ (p_bite_w0 - p_tk0)
            for k_tr in range(70):
                p_tk_k, r_tk_k = self._tank_pose()
                p_live = p_tk_k + r_tk_k @ p_bite_loc
                p_live[2] = max(float(p_live[2]), th + 0.120)
                p_cur, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                er = p_live - p_cur
                if k_tr >= 14 and float(np.linalg.norm(er)) < 0.004:
                    break
                f_l_w, _ = _ext_wrench_world(self.env, "L")
                _, det_l, *_ = self.ik.clearance_breakdown(
                    self.env.data, "L", allow_tank_contact=False
                )
                d_met_l = float(det_l.get("d_tank_metal", 1.0))
                if k_tr >= 6 and (
                    d_met_l < 0.012
                    or float(det_l.get("d_table", 1.0)) < 0.004
                    or (d_met_l < 0.024 and float(np.linalg.norm(f_l_w)) >= 18.0)
                    or float(np.linalg.norm(f_l_w)) >= 32.0
                ):
                    break
                ei_l = np.clip(ei_l + 0.14 * er, -0.022, 0.022)
                res = self.ik.solve_arm_ik(
                    "L",
                    p_live + ei_l + np.clip(0.35 * er, -0.010, 0.010),
                    rot_l,
                    site_kind="tcp",
                    q_init=q_L,
                    rot_weight=0.24,
                    max_iters=22,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.012,
                )
                q_L = q_L + np.clip(res.q - q_L, -0.016, 0.016)
                self.env.command_arm("L", q_L)
                self.env.command_gripper("L", 1.0)
                _light_brace_cb()
                step_cb(ph)

            open_L = 1.0
            for _ in range(135):
                jaw = self.env.get_jaw_straddle("L", "neg_y")
                fn = float(jaw["total_force_n"])
                g_m = float(self.env.read_gripper_open_frac()[0])
                if jaw["straddled"] and fn >= 195.0 and g_m <= 0.25:
                    open_L = max(0.0, g_m - 0.035)
                    break
                j1 = int(jaw["jaw1_contacts"])
                j2 = int(jaw["jaw2_contacts"])
                if j1 == 0 and j2 == 0:
                    d_o = 0.035
                elif not jaw["straddled"]:
                    d_o = 0.016
                elif fn < 110.0:
                    d_o = 0.010
                else:
                    d_o = 0.005
                open_L = max(0.0, open_L - d_o)
                self.env.command_arm("L", q_L)
                self.env.command_gripper("L", open_L)
                _light_brace_cb()
                step_cb(SkillPhase.CLAMP)

            for _ in range(6):
                self.env.command_arm("L", q_L)
                self.env.command_gripper("L", open_L)
                _light_brace_cb()
                step_cb(SkillPhase.CLAMP)

            jaw_l = self.env.get_jaw_straddle("L", "neg_y")
            if bool(jaw_l["straddled"]) and float(jaw_l["total_force_n"]) >= 80.0:
                return True, q_L, open_L

            for _ in range(14):
                open_L = min(1.0, open_L + 0.18)
                self.env.command_arm("L", q_L)
                self.env.command_gripper("L", open_L)
                self._hold_brace_step()
                step_cb(SkillPhase.RECOVERY)

        return False, q_L, open_L

    # ------------------------------------------------------------------ public API
    def run_episode(
        self,
        spec: EpisodeSpec,
        capture_branch_snapshot: bool = False,
    ) -> RolloutResult:
        """Reset environment to ``spec`` and run two-stage long-flash removal."""
        self.env.reset_episode(spec)
        self.brace.active = False
        self._brace_anchor_local_xy = None

        init_qpos = self.env.data.qpos.copy()
        init_qvel = self.env.data.qvel.copy()
        init_eq_active = self.env.data.eq_active.astype(np.uint8).copy()

        steps: list[dict[str, Any]] = []

        def step_cb(phase: SkillPhase) -> None:
            steps.append(self.env.step_control(n_substeps=10, phase=phase))

        for _ in range(2):
            step_cb(SkillPhase.IDLE)
        _untuck_arms_to_ready(self.env, self.ik, step_cb)

        return self.continue_on_current_state(
            spec=spec,
            steps=steps,
            step_cb=step_cb,
            init_qpos=init_qpos,
            init_qvel=init_qvel,
            init_eq_active=init_eq_active,
            capture_branch_snapshot=capture_branch_snapshot,
            untuck_first=False,
        )

    def continue_on_current_state(
        self,
        spec: EpisodeSpec,
        steps: list[dict[str, Any]],
        step_cb: Callable[[SkillPhase], None],
        *,
        init_qpos: np.ndarray,
        init_qvel: np.ndarray,
        init_eq_active: np.ndarray,
        capture_branch_snapshot: bool = False,
        untuck_first: bool = True,
    ) -> RolloutResult:
        """Execute two-stage long-flash removal starting from the current env state."""
        self.brace.active = False
        self._brace_anchor_local_xy = None
        branch_snapshot: dict[str, Any] | None = None

        if untuck_first:
            _untuck_arms_to_ready(self.env, self.ik, step_cb)
        q_L_ready = self.env.get_arm_qpos("L").copy()
        q_R_ready = self.env.get_arm_qpos("R").copy()

        is_cooled = spec.thermal_state == "cooled"
        brace_f_s1 = float(
            np.clip(
                max(
                    spec.brace_force_target_n,
                    self.cfg.stage1_brace_force_cooled_n
                    if is_cooled
                    else self.cfg.stage1_brace_force_warm_n,
                ),
                36.0,
                45.0,
            )
        )

        # =====================================================================
        # STAGE 1: 左压右撕 (L crown brace -> R brisk +X ear flip + front apron & Clip 1)
        # =====================================================================
        lx1, ly1 = self.cfg.stage1_brace_xy_local
        self._engage_crown_brace(
            "L",
            lx1,
            ly1,
            brace_f_s1,
            step_cb,
            q_R_ready,
            fallback_xy=self.cfg.stage1_brace_fallback_xy_local,
        )

        ok_r, q_R, open_R = self._acquire_stage1_ear_clamp(
            spec=spec,
            step_cb=step_cb,
            max_retries=1,
        )
        if not ok_r:
            q_R = self._release_and_lift_peel_arm("R", q_R, open_R, step_cb)
            self._release_brace_high(step_cb, q_R)
            return self._finish(
                spec,
                steps,
                init_qpos,
                init_qvel,
                init_eq_active,
                branch_snapshot,
                0,
                "stage1_ear_clamp_failed",
            )

        if capture_branch_snapshot:
            branch_snapshot = self.env.snapshot_state()
            branch_snapshot["_ctrl_meta"] = {
                "two_stage_long": True,
                "peel_arm": "R",
                "brace_arm": "L",
                "flash_side": "neg_y",
                "from_end": "pos_x",
                "q_peel": q_R.copy(),
                "open_frac": float(open_R),
                "q_L_ready": q_L_ready.copy(),
                "q_R_ready": q_R_ready.copy(),
                "brace_f": float(brace_f_s1),
                "brace_state": self.brace.snapshot_controller_state(),
                "brace_anchor_local_xy": self._brace_anchor_local_xy,
                "brace_contact_q": None if self._brace_contact_q is None else self._brace_contact_q.copy(),
                "brace_wrist_lock": None if self._brace_wrist_lock is None else self._brace_wrist_lock.copy(),
                "brace_tank_xy0": None if self._brace_tank_xy0 is None else self._brace_tank_xy0.copy(),
                "brace_anchor_world_xy": None if self._brace_anchor_world_xy is None else self._brace_anchor_world_xy.copy(),
                "brace_anchor_local_3": None if self._brace_anchor_local_3 is None else self._brace_anchor_local_3.copy(),
                "brace_force_cmd": float(self._brace_force_cmd),
                "prefix_steps": list(steps),
                "init_qpos": init_qpos.copy(),
                "init_qvel": init_qvel.copy(),
                "init_eq_active": init_eq_active.copy(),
            }

        return self._run_post_stage1_clamp(
            spec=spec,
            q_R=q_R,
            open_R=open_R,
            q_L_ready=q_L_ready,
            q_R_ready=q_R_ready,
            steps=steps,
            step_cb=step_cb,
            init_qpos=init_qpos,
            init_qvel=init_qvel,
            init_eq_active=init_eq_active,
            branch_snapshot=branch_snapshot,
        )

    def run_from_snapshot(
        self,
        spec: EpisodeSpec,
        snap: dict[str, Any],
    ) -> RolloutResult:
        """Restore a post-Stage-1-clamp snapshot and run a branched continuation."""
        self.env.restore_state(snap)
        meta = snap.get("_ctrl_meta") or {}
        steps: list[dict[str, Any]] = list(meta.get("prefix_steps", []))
        init_qpos = np.asarray(
            meta.get("init_qpos", self.env.data.qpos), dtype=np.float64
        ).copy()
        init_qvel = np.asarray(
            meta.get("init_qvel", self.env.data.qvel), dtype=np.float64
        ).copy()
        init_eq_active = np.asarray(
            meta.get("init_eq_active", self.env.data.eq_active), dtype=np.uint8
        ).copy()
        q_R = np.asarray(
            meta.get("q_peel", self.env.get_arm_qpos("R")), dtype=np.float64
        ).copy()
        open_R = float(meta.get("open_frac", 0.0))
        q_L_ready = np.asarray(
            meta.get("q_L_ready", self.env.get_arm_qpos("L")), dtype=np.float64
        ).copy()
        q_R_ready = np.asarray(
            meta.get("q_R_ready", self.env.get_arm_qpos("R")), dtype=np.float64
        ).copy()
        if "brace_state" in meta:
            self.brace.restore_controller_state(meta["brace_state"])
        anchor_xy = meta.get("brace_anchor_local_xy")
        self._brace_anchor_local_xy = (
            (float(anchor_xy[0]), float(anchor_xy[1])) if anchor_xy is not None else None
        )
        self._brace_contact_q = (
            None if meta.get("brace_contact_q") is None else np.asarray(meta["brace_contact_q"], dtype=np.float64).copy()
        )
        self._brace_wrist_lock = (
            None if meta.get("brace_wrist_lock") is None else np.asarray(meta["brace_wrist_lock"], dtype=np.float64).copy()
        )
        self._brace_tank_xy0 = (
            None if meta.get("brace_tank_xy0") is None else np.asarray(meta["brace_tank_xy0"], dtype=np.float64).copy()
        )
        self._brace_anchor_world_xy = (
            None if meta.get("brace_anchor_world_xy") is None else np.asarray(meta["brace_anchor_world_xy"], dtype=np.float64).copy()
        )
        self._brace_anchor_local_3 = (
            None if meta.get("brace_anchor_local_3") is None else np.asarray(meta["brace_anchor_local_3"], dtype=np.float64).copy()
        )
        self._brace_force_cmd = float(meta.get("brace_force_cmd", 36.0))

        def step_cb(phase: SkillPhase) -> None:
            steps.append(self.env.step_control(n_substeps=10, phase=phase))

        return self._run_post_stage1_clamp(
            spec=spec,
            q_R=q_R,
            open_R=open_R,
            q_L_ready=q_L_ready,
            q_R_ready=q_R_ready,
            steps=steps,
            step_cb=step_cb,
            init_qpos=init_qpos,
            init_qvel=init_qvel,
            init_eq_active=init_eq_active,
            branch_snapshot=None,
        )

    def _run_post_stage1_clamp(
        self,
        *,
        spec: EpisodeSpec,
        q_R: np.ndarray,
        open_R: float,
        q_L_ready: np.ndarray,
        q_R_ready: np.ndarray,
        steps: list[dict[str, Any]],
        step_cb: Callable[[SkillPhase], None],
        init_qpos: np.ndarray,
        init_qvel: np.ndarray,
        init_eq_active: np.ndarray,
        branch_snapshot: dict[str, Any] | None,
    ) -> RolloutResult:
        """Run Stage-1 brisk ear flip + front apron sweep, clean handoff, and guarded Stage 2."""
        task = self.env.task
        th = float(self.env.station_spec.table_height_m)
        is_cooled = spec.thermal_state == "cooled"
        spd_scale = float(np.clip(spec.peel_speed_scale, 0.88, 1.18))
        v_ear = max(
            0.38,
            (
                self.cfg.ear_flip_speed_cooled_mps
                if is_cooled
                else self.cfg.ear_flip_speed_warm_mps
            )
            * spd_scale,
        )
        v_apron = (
            self.cfg.apron_speed_cooled_mps if is_cooled else self.cfg.apron_speed_warm_mps
        ) * spd_scale
        f_soft = self.cfg.peel_f_soft_cooled_n if is_cooled else self.cfg.peel_f_soft_warm_n
        f_cap = self.cfg.peel_f_cap_cooled_n if is_cooled else self.cfg.peel_f_cap_warm_n

        # Stage-1 tank-local waypoints (Stroke 1: 左压右撕 — vertical +Z peel above seam line):
        # Lifting vertically (+Z) directly above the +X ear & front apron keeps horizontal drag
        # F_xy < 12 N (well below 35 N static friction => tank stays pinned near (0.90,-0.24,0 deg))
        # while giving >70 deg out-of-plane peel angle (dir_mult=1.0, f_eff=38 N on Clip 1).
        s1_wps = (
            (np.array([0.33, -0.36, 0.22], dtype=np.float64), v_ear, f_soft + 2.0, f_cap + 2.0),
            (np.array([0.26, -0.51, 0.36], dtype=np.float64), v_apron, f_soft + 2.0, f_cap),
            (np.array([0.20, -0.52, 0.44], dtype=np.float64), v_apron, f_soft + 2.0, f_cap),
            (np.array([0.16, -0.52, 0.50], dtype=np.float64), 0.95 * v_apron, f_soft + 2.0, f_cap),
            (np.array([0.14, -0.52, 0.54], dtype=np.float64), 0.90 * v_apron, f_soft, f_cap - 2.0),
        )
        q_R, open_R = self._sweep_tank_waypoints(
            "R",
            q_R,
            open_R,
            s1_wps,
            stop_fn=lambda: bool(
                int(self.env.get_seam_state("neg_y")["ear_broken"]) == 8
                and self.env.get_seam_state("neg_y")["active_cols"]
                and max(self.env.get_seam_state("neg_y")["active_cols"]) <= 14
                and int(task.metrics.clips_broken) >= 1
            ),
            phase_fn=lambda: (
                SkillPhase.EAR_PEEL
                if int(self.env.get_seam_state("neg_y")["ear_broken"]) < 8
                else SkillPhase.SEAM_PEEL
            ),
            step_cb=step_cb,
            rot_pull_loc=None,
            early_next_fn=lambda wp_i, pl: (
                wp_i == 0
                and int(self.env.get_seam_state("neg_y")["ear_broken"]) == 8
                and float(pl[2]) >= 0.16
            ),
            min_x_local=self.cfg.ear_min_x_local,
            min_z_world=th + self.cfg.ear_min_tcp_z_offset_m,
        )

        # Clean Stage-1 release.
        q_R = self._release_and_lift_peel_arm("R", q_R, open_R, step_cb)
        self._release_brace_high(step_cb, q_R)

        # =====================================================================
        # STAGE 2: Guarded 右压左撕 (R brace -> L remaining seams & clips -> carry & drop)
        # Matches real-robot 长飞边-左右均按压.mp4 two-stage alternating handoff.
        # Only engage Stage 2 if Stage 1 popped Clip 1 cleanly and tank remains well on table.
        # =====================================================================
        sm_mid = self.env.get_seam_state("neg_y")
        active_mid = list(sm_mid["active_cols"])
        tx_mid, ty_mid, tyaw_mid, _ = self.env.get_tank_pose_se2()
        y_table_safe = float(self.env.station_spec.table_y_range[0]) + 0.41
        if (
            self.cfg.enable_stage2
            and int(sm_mid["intact"]) > 0
            and int(sm_mid["ear_broken"]) == 8
            and int(task.metrics.clips_broken) >= 1
            and float(ty_mid) > y_table_safe
            and 0.87 <= float(tx_mid) <= 0.93
            and abs(float(tyaw_mid)) <= 0.14
            and active_mid
        ):
            q_L_held = self.env.get_arm_qpos("L").copy()
            base_pos_r, u_fwd_r, u_left_r, _ = self.env.get_base_frame()
            p_r_clear = base_pos_r + 0.32 * u_fwd_r - 0.34 * u_left_r
            p_r_clear[2] = th + 0.54
            q_R = _move_cartesian_guarded(
                self.env,
                self.ik,
                "R",
                p_r_clear,
                None,
                "tcp",
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.35,
                pos_tol_m=0.025,
                max_steps=38,
                allow_tank_contact=False,
                safe_margin=0.018,
                hold_other_arm_q=q_L_held,
            )
            plan_l = None
            target_col = min(12, max(active_mid))
            cand_cols_s2 = [
                c for c in (12, 13, 11, 10, 9, 8, 7, 6) if c in active_mid
            ]
            if not cand_cols_s2:
                cand_cols_s2 = [active_mid[-1]]
            for tc in cand_cols_s2:
                plan_l = self._plan_stage2_left_clamp(tc)
                if plan_l is not None:
                    target_col = tc
                    break
            if plan_l is not None:
                p_tk_s2, _ = self._tank_pose()
                p_l_clear = np.array(
                    [float(p_tk_s2[0]) - 0.38, float(p_tk_s2[1]) - 0.32, th + 0.48],
                    dtype=np.float64,
                )
                q_L = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    "L",
                    p_l_clear,
                    None,
                    "tcp",
                    1.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_speed_mps=0.35,
                    pos_tol_m=0.025,
                    max_steps=32,
                    allow_tank_contact=False,
                    safe_margin=0.018,
                    hold_other_arm_q=q_R,
                )
                lx2, ly2 = self.cfg.stage2_brace_xy_local
                brace_f_s2 = float(
                    np.clip(
                        self.cfg.stage2_brace_force_cooled_n
                        if is_cooled
                        else self.cfg.stage2_brace_force_warm_n,
                        24.0,
                        42.0,
                    )
                )
                ok_br2 = False
                for cx2, cy2 in (
                    (lx2, ly2),
                    (-0.02, -0.20),
                    (0.02, -0.20),
                    (-0.04, -0.22),
                    (0.00, -0.22),
                ):
                    ok_br2 = self._engage_crown_brace(
                        "R",
                        cx2,
                        cy2,
                        brace_f_s2,
                        step_cb,
                        q_L,
                        fallback_xy=(-0.02, -0.20),
                        require_strict_plan=True,
                    )
                    if ok_br2:
                        break
                    # If R actually descended and aborted due to tilt/force, never drag across crown!
                    if (
                        float(self.env.get_tank_pose_se2()[3]) > 1.6
                        or float(self.env.get_safety_metrics().get("peak_brace_force", 0.0)) > 46.0
                    ):
                        break
                if ok_br2:
                    # Re-plan L clamp on the live post-brace tank pose so any brace shift is absorbed.
                    sm_post = self.env.get_seam_state("neg_y")
                    active_post = list(sm_post["active_cols"])
                    plan_live = None
                    for tc in [c for c in (12, 13, 11, 10, 9, 8, 7, 6) if c in active_post] or active_post[-1:]:
                        plan_live = self._plan_stage2_left_clamp(tc)
                        if plan_live is not None:
                            target_col = tc
                            break
                    ok_l = False
                    open_L = 1.0
                    if plan_live is not None:
                        ok_l, q_L, open_L = self._acquire_stage2_left_clamp(
                            target_col, plan_live, step_cb
                        )
                    if ok_l:
                        v_s2 = (
                            self.cfg.stage2_peel_speed_cooled_mps
                            if is_cooled
                            else self.cfg.stage2_peel_speed_warm_mps
                        ) * spd_scale
                        # Stroke 2 (右压左撕 — absorbed SE(2) West-South-Up arc from real_action_replay):
                        # stays inside L's fixed-torso reachable sphere while maintaining >65 deg peel
                        # angle to unlock Clips 2 & 3 and unzip seams 14 -> 0 toward 33/33!
                        s2_wps = (
                            (np.array([-0.28, -0.44, 0.42], dtype=np.float64), 0.72 * v_s2, f_soft + 4.0, f_cap + 4.0),
                            (np.array([-0.36, -0.36, 0.54], dtype=np.float64), 0.85 * v_s2, f_soft + 4.0, f_cap + 4.0),
                            (np.array([-0.42, -0.28, 0.64], dtype=np.float64), 0.95 * v_s2, f_soft + 4.0, f_cap + 4.0),
                            (np.array([-0.46, -0.22, 0.72], dtype=np.float64), 1.00 * v_s2, f_soft + 4.0, f_cap + 4.0),
                            (np.array([-0.42, -0.26, 0.78], dtype=np.float64), 1.00 * v_s2, f_soft + 4.0, f_cap + 4.0),
                        )
                        q_L, open_L = self._sweep_tank_waypoints(
                            "L",
                            q_L,
                            open_L,
                            s2_wps,
                            stop_fn=lambda: int(self.env.get_seam_state("neg_y")["intact"]) == 0,
                            phase_fn=lambda: (
                                SkillPhase.CLIP_POP
                                if int(task.metrics.clips_broken) < 3
                                else SkillPhase.SEAM_PEEL
                            ),
                            step_cb=step_cb,
                            rot_pull_loc=None,
                            min_z_world=th + 0.118,
                        )
                        # Carry detached flash straight upward before opening jaws (zero metal graze).
                        p_tcp_l, r_tcp_l = self.env.get_site_pose(self.env.tcp_site_id["L"])
                        p_carry = p_tcp_l + np.array([0.0, 0.0, self.cfg.carry_lift_z_m], dtype=np.float64)
                        q_L = _move_cartesian_guarded(
                            self.env,
                            self.ik,
                            "L",
                            p_carry,
                            r_tcp_l,
                            "tcp",
                            open_L,
                            SkillPhase.CARRY_DROP,
                            step_cb,
                            max_speed_mps=0.20,
                            pos_tol_m=0.020,
                            rot_tol_rad=0.25,
                            max_steps=34,
                            allow_tank_contact=False,
                            safe_margin=0.016,
                            brace_hold_cb=self._hold_brace_step,
                        )
                    q_L = self._release_and_lift_peel_arm(
                        "L", q_L, open_L, step_cb, drop_phase=SkillPhase.CARRY_DROP
                    )
                    self._release_brace_high(step_cb, q_L)

        sm_final = self.env.get_seam_state("neg_y")
        failure_reason = ""
        if int(sm_final["broken"]) < 6:
            failure_reason = f"insufficient_long_peel:{sm_final['broken']}/{sm_final['total']}"
        return self._finish(
            spec,
            steps,
            init_qpos,
            init_qvel,
            init_eq_active,
            branch_snapshot,
            0,
            failure_reason,
        )

    def _finish(
        self,
        spec: EpisodeSpec,
        steps: list[dict[str, Any]],
        init_qpos: np.ndarray,
        init_qvel: np.ndarray,
        init_eq_active: np.ndarray,
        branch_snapshot: dict[str, Any] | None,
        regrasps: int,
        failure_reason: str,
    ) -> RolloutResult:
        metrics = dict(self.env.get_safety_metrics())
        metrics["regrasps"] = int(regrasps)
        metrics["align_improvement_m"] = 0.0
        metrics["episode_steps_50hz"] = len(steps)
        metrics["clips_broken"] = int(self.env.task.metrics.clips_broken)
        return RolloutResult(
            spec=spec,
            success=bool((not failure_reason) and metrics.get("safety_envelope_ok", True)),
            steps=steps,
            init_qpos=init_qpos,
            init_qvel=init_qvel,
            init_eq_active=init_eq_active,
            metrics=metrics,
            branch_snapshot=branch_snapshot,
            failure_reason=failure_reason,
            regrasps=regrasps,
            align_improvement_m=0.0,
        )
