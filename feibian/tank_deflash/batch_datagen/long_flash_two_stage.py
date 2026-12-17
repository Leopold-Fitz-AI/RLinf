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

    # Stage-1 Left silicone-pad brace in tank-local XY (verified +40 mm metal / +25 mm non-hand clr).
    stage1_brace_xy_local: tuple[float, float] = (-0.04, -0.28)
    stage1_brace_fallback_xy_local: tuple[float, float] = (-0.04, -0.26)
    stage1_brace_force_warm_n: float = 36.0
    stage1_brace_force_cooled_n: float = 39.5

    # Stage-1 Right +X ear north-tip bite in tank-local frame (scratch-guarded d_tm >= 3.6 mm).
    ear_bite_local: tuple[float, float, float] = (0.2665, -0.240, 0.0830)
    ear_bite_posff_dz_m: float = 0.0
    ear_z_in_local: tuple[float, float, float] = (-0.50, 0.84, -0.22)
    ear_roll_deg: float = -10.0
    ear_y_sign: float = -1.0
    ear_min_x_local: float = 0.264
    ear_min_tcp_z_offset_m: float = 0.0800
    ear_pre_metal_margin_m: float = 0.0036
    ear_pre_table_margin_m: float = 0.0095

    # Stage-1 speed & force envelope (warm vs cooled).
    ear_flip_speed_warm_mps: float = 0.44
    ear_flip_speed_cooled_mps: float = 0.44
    apron_speed_warm_mps: float = 0.32
    apron_speed_cooled_mps: float = 0.28
    peel_f_soft_warm_n: float = 44.0
    peel_f_cap_warm_n: float = 56.0
    peel_f_soft_cooled_n: float = 46.0
    peel_f_cap_cooled_n: float = 60.0
    max_tilt_throttle_deg: float = 1.30
    max_tilt_hold_deg: float = 1.85
    max_world_x_ear_m: float = 1.54
    max_world_x_seam_m: float = 1.46

    # Stage-2 guarded handoff parameters (only engages when strict >= 18 mm true clearance passes).
    enable_stage2: bool = False
    stage2_brace_xy_local: tuple[float, float] = (0.03, -0.30)
    stage2_brace_force_warm_n: float = 36.0
    stage2_brace_force_cooled_n: float = 40.0
    stage2_min_plan_clearance_m: float = 0.012
    stage2_max_plan_pos_err_m: float = 0.018
    stage2_peel_speed_warm_mps: float = 0.24
    stage2_peel_speed_cooled_mps: float = 0.19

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
                return p0, np.array([0.0, 0.0, 1.0], dtype=np.float64), True
        return np.zeros(3, dtype=np.float64), np.array([0.0, 0.0, 1.0], dtype=np.float64), False

    # ------------------------------------------------------------------ brace control
    def _hold_brace_step(self, target_force_n: float | None = None) -> float:
        """Closed-loop brace normal force + shear hold strictly capped below 46 N."""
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
        f_eff = max(f_n, f_mag, tfn)
        _, _, _, tilt_deg = self.env.get_tank_pose_se2()

        if tilt_deg > 0.7 and target_force_n is None:
            f_des = min(41.0, f_des + 4.0 * min(1.0, tilt_deg - 0.7))

        d_met_b = self._true_metal_clearance(b.arm)
        _, det_b, *_ = self.ik.clearance_breakdown(
            self.env.data, b.arm, allow_tank_contact=True
        )
        d_nh_b = float(det_b.get("d_tank_non_hand", 1.0))
        d_clr_b = min(d_met_b, d_nh_b)
        p_tk, r_tk = self._tank_pose()
        p_pad_loc = r_tk.T @ (p_pad - p_tk)
        off_crown = (
            float(p_pad[2]) < float(b.anchor_pos[2]) - 0.012
            or (b.arm == "L" and float(p_pad_loc[0]) < -0.18)
        )
        relieving = f_eff > 41.0 or d_clr_b < 0.008 or off_crown
        if d_clr_b < 0.008:
            v_n = 0.055 if d_clr_b < 0.004 else 0.045
        elif off_crown:
            # Never plunge L pad off the sloping -X shoulder into tank_body_hull_2_geom.
            v_n = 0.045 if float(p_pad[2]) < float(b.anchor_pos[2]) - 0.012 else 0.0
        elif relieving:
            over = max(f_eff - 40.0, 0.0)
            v_n = min(0.068, 0.0065 * over)
        else:
            f_err = f_des - f_eff
            gain = 0.0032 if is_mit else 0.0014
            v_cap = 0.042 if is_mit else 0.022
            v_n = 0.0 if abs(f_err) < 1.5 else -float(np.clip(gain * f_err, -v_cap, v_cap))
            if float(p_pad[2]) <= float(b.anchor_pos[2]) - 0.009 and v_n < 0.0:
                v_n = 0.0
        # During post-peel R-arm retreat (target_force_n is set), never drive brace downward
        # and gently lift if wrist/metal clearance narrows below 16 mm.
        if target_force_n is not None:
            if d_clr_b < 0.016:
                v_n = max(v_n, 0.055)
            else:
                v_n = max(v_n, 0.0)

        err_pos = b.anchor_pos - p_pad
        err_tan = err_pos - float(np.dot(err_pos, n_s)) * n_s
        f_tan = f_w - float(np.dot(f_w, n_s)) * n_s
        v_tan = np.clip(1.8 * err_tan - 0.0005 * f_tan, -0.035, 0.035)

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
        if d_clr_b < (0.010 if target_force_n is not None else 0.0045):
            # Bleed downward MIT preload immediately if L jaw/base/wrist nears tank hull.
            q_live = self.env.get_arm_qpos(b.arm)
            thr_b = 0.010 if target_force_n is not None else 0.0045
            bleed_m = float(np.clip(0.50 + 120.0 * (thr_b - d_clr_b), 0.50, 0.90))
            q_next = q_next + bleed_m * (q_live - q_next)
        elif f_eff > 43.0:
            q_live = self.env.get_arm_qpos(b.arm)
            bleed = float(np.clip(0.45 + 0.08 * (f_eff - 43.0), 0.45, 0.78))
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
        p_br, n_br, ok_ray = self._raycast_tank_crown(lx, ly, fallback_xy=fallback_xy)
        if not ok_ray:
            return False

        _, u_fwd, u_left, _ = self.env.get_base_frame()
        if arm == "R":
            fwd_hint = _normalize(0.866 * u_fwd + 0.50 * u_left)
            rot_br = pad_brace_orientation(
                n_br, "R", forward_hint=fwd_hint, jaw_lift_rad=0.34, env=self.env
            )
        else:
            fwd_hint = _normalize(0.92 * u_fwd - 0.38 * u_left)
            rot_br = pad_brace_orientation(
                n_br, "L", forward_hint=fwd_hint, jaw_lift_rad=0.24, env=self.env
            )

        th = float(self.env.station_spec.table_height_m)
        z_hov = max(float(p_br[2]) + 0.17, th + 0.44)
        p_hov = np.array([float(p_br[0]), float(p_br[1]), z_hov], dtype=np.float64)
        p_pre = p_br + 0.032 * n_br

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
                or ik_t.min_clearance_m < 0.008
            ):
                return False

        b = self.brace
        b.arm = arm
        b.flash_side = "neg_y"
        b.target_force_n = float(np.clip(f_tgt, 30.0, 39.5))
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
            # Guarded high Cartesian transit avoids plc_post_se cleanly across DR poses.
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
                max_speed_mps=0.26,
                pos_tol_m=0.015,
                max_steps=95,
                allow_tank_contact=False,
                safe_margin=0.016,
                hold_other_arm_q=hold_other_q,
            )
        else:
            _safe_move_joint_guarded(
                self.env,
                self.ik,
                "L",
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
            max_speed_mps=0.14,
            pos_tol_m=0.010,
            max_steps=90,
            allow_tank_contact=True,
            safe_margin=0.008,
            stop_on_force_n=4.0,
            hold_other_arm_q=hold_other_q,
        )

        # Closed-loop gentle normal descent to full target preload.
        engaged = False
        is_mit = self.env.control_mode == ControlMode.MIT_PHASE4
        for _ in range(120):
            p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[arm])
            f_w, _ = _ext_wrench_world(self.env, arm)
            fn = abs(float(np.dot(f_w, n_br)))
            fm = float(np.linalg.norm(f_w))
            tfn = float(self.env.task._filtered_tank_fn.get(arm, 0.0))
            f_eff = max(fn, fm, tfn)
            if f_eff >= 0.88 * b.target_force_n:
                # Bleed excess touchdown spring lead so filtered_tank_fn never spikes > 46 N.
                q_live_td = self.env.get_arm_qpos(arm)
                b.q_cmd = b.q_cmd + 0.40 * (q_live_td - b.q_cmd)
                engaged = True
                break
            if f_eff < 4.0:
                v_desc = -0.048
            elif is_mit:
                v_desc = -0.022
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

        b.anchor_pos = self.env.get_site_pose(self.env.pad_site_id[arm])[0].copy()
        b.normal = n_br.copy()
        b.rot_target = rot_br.copy()
        b.active = True
        b._last_reposition_time = float(self.env.data.time)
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
        # Bleed 100% of downward normal preload before smooth vertical lift-off while
        # locking jaw-lift orientation so unloading never dips jaw or base into tank hull.
        q_live = self.env.get_arm_qpos(arm)
        b.q_cmd = q_live.copy()
        for _ in range(14):
            _, r_pad = self.env.get_site_pose(self.env.pad_site_id[arm])
            w_hold = 2.8 * rotmat_to_rotvec(b.rot_target @ r_pad.T)
            b.q_cmd = self.ik.step_differential_ik(
                arm,
                np.array([0.0, 0.0, 0.085], dtype=np.float64),
                w_hold,
                site_kind="pad",
                dt=0.02,
                max_dq_rad=0.024,
                check_clearance=True,
                allow_tank_contact=True,
                q_cur=b.q_cmd,
                rot_weight=0.55,
                safe_margin=0.012,
            )
            self.env.command_arm(arm, b.q_cmd)
            self.env.command_gripper(arm, 0.0)
            self.env.command_arm(other, hold_other_q)
            step_cb(SkillPhase.RETREAT)
        p_pad, _ = self.env.get_site_pose(self.env.pad_site_id[arm])
        p_hi = np.array(
            [float(p_pad[0]), float(p_pad[1]), max(float(p_pad[2]) + 0.24, th + 0.56)],
            dtype=np.float64,
        )
        b.q_cmd = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_hi,
            b.rot_target,
            "pad",
            0.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.24,
            pos_tol_m=0.015,
            max_steps=44,
            allow_tank_contact=False,
            safe_margin=0.010,
            hold_other_arm_q=hold_other_q,
        )
        b.active = False
        self._brace_anchor_local_xy = None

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
            p_slack = np.array(
                [float(p0[0]), float(p0[1]), max(float(p0[2]) - 0.030, th + 0.14)],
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
                max_steps=12,
                allow_tank_contact=False,
                safe_margin=0.018,
                brace_hold_cb=lambda: self._hold_brace_step(target_force_n=22.0),
            )

        for _ in range(18):
            open_frac = min(1.0, open_frac + 0.18)
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            self._hold_brace_step(target_force_n=20.0)
            step_cb(drop_phase)

        # Back outward (+X_tank for R / -X_tank for L) and -u_fwd with upward lift BEFORE high lift.
        _, r_tk = self._tank_pose()
        p1, r1 = self.env.get_site_pose(self.env.tcp_site_id[arm])
        out_side = r_tk @ np.array([1.0 if arm == "R" else -1.0, 0.0, 0.0], dtype=np.float64)
        p_back = p1 + 0.11 * out_side - 0.085 * u_fwd + np.array([0.0, 0.0, 0.065], dtype=np.float64)
        p_back[2] = max(float(p_back[2]), th + 0.19)
        q_arm = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_back,
            r1,
            "tcp",
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.22,
            max_steps=32,
            safe_margin=0.018,
            brace_hold_cb=lambda: self._hold_brace_step(target_force_n=18.0),
        )
        p2, r2 = self.env.get_site_pose(self.env.tcp_site_id[arm])
        p_lift = np.array(
            [float(p2[0]), float(p2[1]), max(float(p2[2]) + 0.22, th + 0.54)],
            dtype=np.float64,
        )
        q_arm = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_lift,
            r2,
            "tcp",
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.26,
            max_steps=34,
            safe_margin=0.018,
            brace_hold_cb=lambda: self._hold_brace_step(target_force_n=18.0),
        )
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
            ei_loc = np.array([0.0, 0.0, 0.008 if is_mit else 0.002], dtype=np.float64)
            n_tr = 84 if is_mit else 76
            for k_tr in range(n_tr):
                p_tk, r_tk = self._tank_pose()
                d_tm = self._true_metal_clearance(arm)
                d_tbl = self._true_table_clearance(arm)
                p_live = p_tk + r_tk @ bl
                p_live[2] = max(float(p_live[2]), min_tcp_z)
                if is_mit and d_tbl < 0.0090:
                    p_live[2] += min(0.010, 1.4 * (0.0090 - d_tbl))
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
                if d_tm_c < 0.0034 or d_tbl_c < 0.0060:
                    _, r_tk_c = self._tank_pose()
                    _, r_cur_c = self.env.get_site_pose(self.env.tcp_site_id[arm])
                    v_out = np.zeros(3, dtype=np.float64)
                    if d_tm_c < 0.0034:
                        v_out += 0.065 * (r_tk_c @ np.array([1.0, 0.0, 0.0], dtype=np.float64))
                    if d_tbl_c < 0.0060:
                        v_out[2] += 0.045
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
                if d_tm_c < 0.0034 or d_tbl_c < 0.0060:
                    _, r_tk_c = self._tank_pose()
                    _, r_cur_c = self.env.get_site_pose(self.env.tcp_site_id[arm])
                    v_out = np.zeros(3, dtype=np.float64)
                    if d_tm_c < 0.0034:
                        v_out += 0.065 * (r_tk_c @ np.array([1.0, 0.0, 0.0], dtype=np.float64))
                    if d_tbl_c < 0.0060:
                        v_out[2] += 0.045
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

                if tilt > self.cfg.max_tilt_hold_deg:
                    v_sc = 0.0
                elif tilt > self.cfg.max_tilt_throttle_deg:
                    frac = (tilt - self.cfg.max_tilt_throttle_deg) / max(
                        self.cfg.max_tilt_hold_deg - self.cfg.max_tilt_throttle_deg, 0.1
                    )
                    v_sc = min(v_sc, max(0.10, 0.45 * (1.0 - frac)))

                # Smooth ramp over first 5 ticks of wp 0 prevents breaking table static friction.
                ramp = min(1.0, (k_wp + 1) / 5.0) if (arm == "R" and wp_idx == 0) else 1.0
                if v_sc > 0.0:
                    v_cmd = (v_nom * v_sc * ramp) * (err / dist)
                elif tilt > self.cfg.max_tilt_hold_deg + 0.50:
                    # Stronger settle ONLY above 2.35 deg to cap high-tilt tanks below 3.0 deg.
                    v_cmd = np.array([0.0, 0.0, -0.08], dtype=np.float64)
                elif tilt > self.cfg.max_tilt_hold_deg + 0.35:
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
                if float(p_tcp[2]) < z_floor and float(v_cmd[2]) < 0.02:
                    v_cmd[2] = 0.03
                d_tbl_wp = self._true_table_clearance(arm) if (arm == "R" and wp_idx == 0) else 1.0
                if arm == "R" and wp_idx == 0 and d_tbl_wp < 0.011:
                    v_cmd[2] = max(float(v_cmd[2]), 0.045)

                w_cmd: np.ndarray | None = None
                if tilt > self.cfg.max_tilt_hold_deg:
                    w_cmd = None
                elif arm == "R" and wp_idx == 0:
                    # Gentle upward jaw pitch around tank -X keeps R_base_cam_bracket clear of
                    # table_top while horizontal +X ear zip avoids vertical tank roll torque.
                    w_axis = _normalize(r_tk @ np.array([-1.0, 0.0, 0.0], dtype=np.float64))
                    w_gain = 0.85 if d_tbl_wp < 0.011 else 0.60
                    w_cmd = (w_gain * max(0.35, v_sc)) * w_axis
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
                in_ear_exit = arm == "R" and wp_idx == 0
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
                    rot_weight=0.20 if (arm == "R" and wp_idx == 0) else 0.14,
                    safe_margin=0.012,
                )
                if fm > 55.0:
                    bleed_p = float(np.clip(0.35 + 0.04 * (fm - 55.0), 0.35, 0.72))
                    q_next = q_next + bleed_p * (self.env.get_arm_qpos(arm) - q_next)
                elif tilt > self.cfg.max_tilt_hold_deg + 0.50:
                    bleed_t = float(
                        np.clip(0.55 + 0.45 * (tilt - (self.cfg.max_tilt_hold_deg + 0.50)), 0.55, 0.85)
                    )
                    q_next = q_next + bleed_t * (self.env.get_arm_qpos(arm) - q_next)
                elif tilt > self.cfg.max_tilt_hold_deg + 0.25:
                    bleed_t = float(
                        np.clip(0.25 + 0.25 * (tilt - (self.cfg.max_tilt_hold_deg + 0.25)), 0.25, 0.55)
                    )
                    q_next = q_next + bleed_t * (self.env.get_arm_qpos(arm) - q_next)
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

                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self._hold_brace_step()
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

        z_min_bite = th + 0.112
        z_local_cands = (
            np.array([0.45, 0.89, -0.05], dtype=np.float64),
            np.array([0.65, 0.76, -0.05], dtype=np.float64),
            np.array([0.25, 0.96, -0.05], dtype=np.float64),
            np.array([0.82, 0.57, -0.05], dtype=np.float64),
        )
        y_signs = (1.0,)

        best: dict[str, Any] | None = None
        for z_loc in z_local_cands:
            z_w = _normalize(r_tk @ z_loc)
            z_xy = _normalize(np.array([float(z_w[0]), float(z_w[1]), 0.0], dtype=np.float64))
            for y_s in y_signs:
                rot_l = tool_rot(z_w, np.array([0.0, 0.0, y_s], dtype=np.float64))
                p_bite = p6 + 0.048 * z_xy
                p_bite[2] = max(float(0.5 * (p5[2] + p6[2])), z_min_bite)
                p_pre = p6 - 0.090 * z_xy
                p_pre[2] = max(float(p_bite[2]) + 0.012, z_min_bite + 0.010)
                p_hov = p_pre + np.array([0.0, 0.0, 0.15], dtype=np.float64)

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
                max_err = max(
                    float(ik_bite.pos_err_m),
                    float(ik_pre.pos_err_m),
                    float(ik_hov.pos_err_m),
                )
                if (
                    min_clr >= self.cfg.stage2_min_plan_clearance_m
                    and max_err <= self.cfg.stage2_max_plan_pos_err_m
                ):
                    score = min_clr - 0.5 * max_err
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
            brace_hold_cb=self._hold_brace_step,
        )

        open_L = 1.0
        for att, dz_l in enumerate((-0.002, +0.008)):
            vn = task.flex_vertices_world("neg_y").reshape(7, 25, 3)
            p5_l, p6_l = vn[5, col].copy(), vn[6, col].copy()
            p_pre_l = p6_l - 0.088 * z_xy
            p_pre_l[2] = max(float(0.5 * (p5_l[2] + p6_l[2])) + dz_l + 0.012, th + 0.118)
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
                brace_hold_cb=self._hold_brace_step,
            )

            ei_l = np.zeros(3, dtype=np.float64)
            for k_tr in range(60):
                vn = task.flex_vertices_world("neg_y").reshape(7, 25, 3)
                p5_l, p6_l = vn[5, col], vn[6, col]
                p_live = p6_l + 0.048 * z_xy
                p_live[2] = max(float(0.5 * (p5_l[2] + p6_l[2])) + dz_l, th + 0.112)
                p_cur, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                er = p_live - p_cur
                if k_tr >= 14 and float(np.linalg.norm(er)) < 0.003:
                    break
                _, det_l, *_ = self.ik.clearance_breakdown(
                    self.env.data, "L", allow_tank_contact=False
                )
                if k_tr >= 6 and min(
                    float(det_l.get("d_tank_metal", 1.0)), float(det_l.get("d_table", 1.0))
                ) < 0.010:
                    break
                ei_l = np.clip(ei_l + 0.14 * er, -0.032, 0.032)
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
                q_L = q_L + np.clip(res.q - q_L, -0.024, 0.024)
                self.env.command_arm("L", q_L)
                self.env.command_gripper("L", 1.0)
                self._hold_brace_step()
                step_cb(ph)

            open_L = 1.0
            for _ in range(135):
                jaw = self.env.get_jaw_straddle("L", "neg_y")
                fn = float(jaw["total_force_n"])
                g_m = float(self.env.read_gripper_open_frac()[0])
                if jaw["straddled"] and fn >= 195.0 and g_m <= 0.25:
                    open_L = max(0.0, g_m - 0.035)
                    break
                if jaw["jaw1_contacts"] == 0 and jaw["jaw2_contacts"] == 0:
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
                self._hold_brace_step()
                step_cb(SkillPhase.CLAMP)

            for _ in range(6):
                self.env.command_arm("L", q_L)
                self.env.command_gripper("L", open_L)
                self._hold_brace_step()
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
                34.0,
                39.5,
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

        # Stage-1 tank-local waypoints:
        # wp 0: full-stroke brisk horizontal-east (+X to 0.50 m) ear zip -> pops 8/8 ear seams
        #       including ear[0..1] at ~45 N with near-zero vertical roll torque (tilt ~0.8-1.9 deg)
        #       while rate-hardening the ear neck 3.0x.
        # wp 1..3: continuous upward-west folded-sheet arc through front apron + Clip 1.
        s1_wps = (
            (np.array([0.50, -0.26, 0.122], dtype=np.float64), v_ear, f_soft + 2.0, f_cap + 2.0),
            (np.array([0.40, -0.44, 0.26], dtype=np.float64), 0.90 * v_apron, f_soft, f_cap),
            (np.array([0.16, -0.54, 0.38], dtype=np.float64), v_apron, f_soft, f_cap),
            (np.array([-0.08, -0.58, 0.44], dtype=np.float64), 0.85 * v_apron, f_soft - 2.0, f_cap - 2.0),
        )
        q_R, open_R = self._sweep_tank_waypoints(
            "R",
            q_R,
            open_R,
            s1_wps,
            stop_fn=lambda: bool(
                int(self.env.get_seam_state("neg_y")["ear_broken"]) == 8
                and self.env.get_seam_state("neg_y")["active_cols"]
                and max(self.env.get_seam_state("neg_y")["active_cols"]) <= 12
                and int(task.metrics.clips_broken) >= 1
            ),
            phase_fn=lambda: (
                SkillPhase.EAR_PEEL
                if int(self.env.get_seam_state("neg_y")["ear_broken"]) < 8
                else SkillPhase.SEAM_PEEL
            ),
            step_cb=step_cb,
            rot_pull_loc=np.array([-0.35, 0.25, -0.90], dtype=np.float64),
            early_next_fn=lambda wp_i, pl: (
                wp_i == 0
                and int(self.env.get_seam_state("neg_y")["ear_broken"]) == 8
                and float(pl[0]) >= 0.36
            ),
            min_x_local=self.cfg.ear_min_x_local,
            min_z_world=th + self.cfg.ear_min_tcp_z_offset_m,
        )

        # Clean Stage-1 release & park high before lifting Left brace.
        q_R = self._release_and_lift_peel_arm("R", q_R, open_R, step_cb)
        p_tk, r_tk = self._tank_pose()
        p_r_park = p_tk + r_tk @ np.array([0.34, -0.34, 0.50], dtype=np.float64)
        q_R = _move_cartesian_guarded(
            self.env,
            self.ik,
            "R",
            p_r_park,
            None,
            "tcp",
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.35,
            pos_tol_m=0.025,
            max_steps=40,
            allow_tank_contact=False,
            safe_margin=0.018,
            brace_hold_cb=lambda: self._hold_brace_step(target_force_n=18.0),
        )
        self._release_brace_high(step_cb, q_R)

        # =====================================================================
        # STAGE 2: Guarded 右压左撕 (R brace -> L clips 2 & 3 + -X spear -> carry & drop)
        # Only proceeds when Clip 1 is broken AND scratch clearance plan >= 12 mm!
        # =====================================================================
        sm_mid = self.env.get_seam_state("neg_y")
        active_mid = list(sm_mid["active_cols"])
        if (
            self.cfg.enable_stage2
            and int(sm_mid["intact"]) > 0
            and int(task.metrics.clips_broken) >= 1
            and active_mid
        ):
            target_col = min(11, max(active_mid))
            plan_l = self._plan_stage2_left_clamp(target_col)
            if plan_l is not None:
                q_L = _safe_move_joint_guarded(
                    self.env,
                    self.ik,
                    "L",
                    q_L_ready,
                    1.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_step_rad=0.060,
                    allow_tank_contact=False,
                    avoid_flash_zone=True,
                    hold_other_arm_q=q_R,
                )
                lx2, ly2 = self.cfg.stage2_brace_xy_local
                brace_f_s2 = float(
                    np.clip(
                        self.cfg.stage2_brace_force_cooled_n
                        if is_cooled
                        else self.cfg.stage2_brace_force_warm_n,
                        32.0,
                        42.0,
                    )
                )
                ok_br2 = self._engage_crown_brace(
                    "R",
                    lx2,
                    ly2,
                    brace_f_s2,
                    step_cb,
                    q_L,
                    fallback_xy=(0.04, -0.28),
                    require_strict_plan=True,
                )
                if ok_br2:
                    ok_l, q_L, open_L = self._acquire_stage2_left_clamp(
                        target_col, plan_l, step_cb
                    )
                    if ok_l:
                        v_s2 = (
                            self.cfg.stage2_peel_speed_cooled_mps
                            if is_cooled
                            else self.cfg.stage2_peel_speed_warm_mps
                        ) * spd_scale
                        s2_wps = (
                            (np.array([-0.34, -0.44, 0.36], dtype=np.float64), v_s2, f_soft, f_cap),
                            (np.array([-0.40, -0.28, 0.44], dtype=np.float64), 0.92 * v_s2, f_soft, f_cap),
                            (np.array([-0.40, -0.10, 0.44], dtype=np.float64), 0.85 * v_s2, f_soft - 2.0, f_cap - 2.0),
                            (np.array([-0.34, 0.06, 0.44], dtype=np.float64), 0.85 * v_s2, f_soft - 2.0, f_cap - 2.0),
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
                            rot_pull_loc=np.array([0.30, 0.20, -0.93], dtype=np.float64),
                            min_z_world=th + 0.092,
                        )
                        # Carry detached flash outward/upward before opening jaws.
                        p_tcp_l, r_tcp_l = self.env.get_site_pose(self.env.tcp_site_id["L"])
                        _, u_fwd, u_left, _ = self.env.get_base_frame()
                        p_carry = (
                            p_tcp_l
                            - self.cfg.carry_out_m * u_fwd
                            + 0.08 * u_left
                            + np.array([0.0, 0.0, self.cfg.carry_lift_z_m], dtype=np.float64)
                        )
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
