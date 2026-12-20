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

"""Two-stage SE(2) tank-frame equivariant full-strip long-flash (``neg_y``) peeler.

Implements human-style alternating brace-and-peel removal of all 33 seams on the
long HDPE flash (8 ``+X`` fragile ear seams + 25 main skirt seams including all
3 Omega snap-fit clips) using Wave-1 ``CoupledImpedanceBrace``, mirror-symmetric
outward-forward C2b camera grasps, and sensor-gated velocity feedforward:

  Stage 1 (Left brace on right shelf, Right forehand-peel of ``+X`` ear + Clip 1):
    - Left arm engages a closed-jaw ``flat_pad`` brace via ``CoupledImpedanceBrace``
      on the raycasted front-right shelf (``tank_local ≈ (+0.08, -0.28)``).
    - Right arm approaches strictly from ``+X`` in the natural ``j4 > 0`` wrist branch
      with outward-forward C2b orientation (``Y_jaw ≈ -Z``, ``+X_pgc`` outward-right)
      to straddle the ``+X`` ear north tip (``col 7``).
    - Right arm pops ``col 7`` upward-north, unzips all 8 ear seams briskly
      (``>= 0.38 m/s`` for viscoelastic neck hardening), and sweeps through the right
      front apron + Clip 1 (``w17..w14``) with height-gated capstan wrist curl while
      staying East of ``L_wrist_pitch_link``.
    - Right opens and clears East before Left lifts vertically and parks far West.

  Stage 2 (Right brace on left high dome, Left forehand-peel to 33/33):
    - Fully SE(2)-equivariant to live tank pose (no hardcoded world-X gate).
    - Right arm engages ``CoupledImpedanceBrace`` on the flat left-side high dome
      (``tank_local ≈ (-0.12, -0.30)``).
    - Left arm computes its outward-C2b grasp (``Y_jaw ≈ +Z``) directly from live
      flex vertices ``(p5, p6)`` on the intact front-left lip (preferring ``col 10``),
      peels Clips 2 & 3 (``w08/w07``) and the ``-X`` spear (``w06..w00``) along a
      shoulder-height upward-north arc, and executes closed-loop adaptive follow-through
      regrasps if any ``-X`` spear seams remain.
    - Left carries the detached strip out left-high away from ``torso_link`` and drops.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .config import ControlMode, EpisodeSpec, RecoveryKind, SkillPhase
from .env_adapter import CalibratedDeflashEnv
from .ik_solver import (
    UPRIGHT_ERGO_SEED,
    GuardedDiffIK,
    human_forehand_clamp_orientation,
    rotmat_to_rotvec,
    tool_rot,
)
from .primitives import (
    CoupledImpedanceBrace,
    RolloutResult,
    _ext_wrench_world,
    _move_cartesian_guarded,
    _normalize,
    _safe_move_joint_guarded,
    _untuck_arms_to_ready,
)

# Natural j4 > 0 branch seed for Right arm +X ear approach (keeps R clear of plc_cabinet_body).
_Q_SEED_R_EAR = np.array(
    [-0.45, -0.80, 0.85, -1.30, 2.55, 0.25, -0.10], dtype=np.float64
)


@dataclass
class TwoStageLongConfig:
    """Physical and safety parameters for two-stage long-flash (``neg_y``) removal."""

    # Stage-1 Left flat_pad brace on right-center lower shelf: (+0.04, -0.28) on warm (zero
    # non-hand recoil contacts across all poses), (+0.08, -0.28) on cooled (full +277 mm arm).
    stage1_brace_xy_local: tuple[float, float] = (0.04, -0.28)
    stage1_brace_xy_local_cooled: tuple[float, float] = (0.07, -0.28)
    stage1_brace_force_warm_n: float = 36.0
    stage1_brace_force_cooled_n: float = 39.0
    stage1_brace_bleed_thresh_n: float = 40.0
    brace_jaw_lift_rad: float = 0.02
    stage2_brace_jaw_lift_rad: float = 0.02

    # Stage-1 Right outward-C2b +X ear north-tip bite in tank-local frame.
    ear_bite_local: tuple[float, float, float] = (0.264, -0.240, 0.078)
    ear_z_in_local: tuple[float, float, float] = (-0.34, 0.91, -0.24)
    ear_roll_deg: float = -5.0
    ear_pry_deg: float = 35.0
    ear_capstan_curl_deg: float = 25.0
    ear_curl_min_z_above_table_m: float = 0.31

    # Stage-1 speed, force, and tilt envelope.
    ear_flip_speed_mps: float = 0.44
    apron_speed_warm_mps: float = 0.30
    apron_speed_cooled_mps: float = 0.25
    peel_f_soft_ear_warm_n: float = 54.0
    peel_f_cap_ear_warm_n: float = 64.0
    peel_f_soft_warm_n: float = 46.0
    peel_f_cap_warm_n: float = 58.0
    peel_f_soft_cooled_n: float = 63.0
    peel_f_cap_cooled_n: float = 71.0
    max_tilt_throttle_deg: float = 1.05
    max_tilt_hold_deg: float = 1.50
    max_world_x_m: float = 1.48
    min_world_y_from_base_m: float = 0.38

    # Stage-2 Right flat_pad brace on flat left high dome (matches human teleop plateau) + Left peel.
    enable_stage2: bool = True
    stage2_brace_xy_local: tuple[float, float] = (-0.10, -0.26)
    stage2_brace_xy_local_cooled: tuple[float, float] = (-0.12, -0.28)
    stage2_brace_xy_local_cooled_heavy: tuple[float, float] = (-0.13, -0.28)
    stage2_brace_force_warm_n: float = 37.0
    stage2_brace_force_cooled_n: float = 39.0
    stage2_brace_bleed_thresh_n: float = 39.0
    stage2_peel_speed_warm_mps: float = 0.30
    stage2_peel_speed_cooled_mps: float = 0.25
    stage2_post_clip_curl_deg: float = 28.0
    stage2_max_regrasps: int = 2

    # Final carry-out offsets after full detachment.
    carry_lift_z_m: float = 0.07
    carry_out_left_m: float = 0.09


class TwoStageLongFlashPeeler:
    """Two-stage SE(2) tank-frame equivariant solver for full 33/33 long-flash removal."""

    def __init__(
        self,
        env: CalibratedDeflashEnv,
        ik: GuardedDiffIK,
        cfg: TwoStageLongConfig | None = None,
    ) -> None:
        self.env = env
        self.ik = ik
        self.cfg = cfg if cfg is not None else TwoStageLongConfig()
        self.brace = CoupledImpedanceBrace(env, ik)

    # ------------------------------------------------------------------ geometry helpers
    def _tank_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return live tank body world position ``p_tk`` and rotation matrix ``R_tk``."""
        task = self.env.task
        p_tk = self.env.data.xpos[task.tank_body].copy()
        r_tk = task.tank_rotmat().copy()
        return p_tk, r_tk

    def _ear_rot_local(self) -> np.ndarray:
        """Outward-forward C2b orientation for R clamping the ``+X`` ear north tip."""
        z_u = _normalize(np.asarray(self.cfg.ear_z_in_local, dtype=np.float64))
        rad = math.radians(self.cfg.ear_roll_deg)
        y_u = _normalize(
            np.array([math.sin(rad), 0.0, -math.cos(rad)], dtype=np.float64)
        )
        return tool_rot(z_u, y_u)

    def _ear_pitch_local(self, pitch_deg: float) -> np.ndarray:
        """Upward fingertip-pitch orientation in tank-local frame for ear pry or capstan curl."""
        cp = math.radians(pitch_deg)
        z_c = _normalize(
            np.array([-0.25, math.cos(cp), math.sin(cp)], dtype=np.float64)
        )
        y_c = _normalize(np.array([0.0, math.sin(cp), -math.cos(cp)], dtype=np.float64))
        return tool_rot(z_c, y_c)

    def _move_linear_ik_ramp(
        self,
        arm: str,
        p_start: np.ndarray,
        p_end: np.ndarray,
        rot_tgt: np.ndarray,
        q_cur: np.ndarray,
        open_frac: float,
        phase: SkillPhase,
        step_cb: Callable[[SkillPhase], None],
        *,
        n_wps: int = 12,
        ticks_per_wp: int = 2,
        safe_margin: float = 0.004,
        brace_hold_cb: Callable[[], Any] | None = None,
    ) -> np.ndarray:
        """Move TCP along a straight Cartesian line via continuous branch-locked IK."""
        q_cmd = q_cur.copy()
        for i in range(1, n_wps + 1):
            alpha = float(i) / float(n_wps)
            p_i = (1.0 - alpha) * p_start + alpha * p_end
            res = self.ik.solve_arm_ik(
                arm,
                p_i,
                rot_tgt,
                site_kind="tcp",
                q_init=q_cmd,
                q_ref_bias=q_cmd,
                rot_weight=0.25,
                max_iters=24,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=safe_margin,
                allow_reseed=False,
            )
            q_tgt = res.q
            for t in range(1, ticks_per_wp + 1):
                frac = float(t) / float(ticks_per_wp)
                self.env.command_arm(arm, q_cmd + frac * (q_tgt - q_cmd))
                self.env.command_gripper(arm, open_frac)
                if brace_hold_cb is not None:
                    brace_hold_cb()
                step_cb(phase)
            q_cmd = q_tgt.copy()
        return q_cmd

    def _make_brace_hold(
        self,
        arm: str,
        nom_force_n: float,
        bleed_thresh_n: float,
    ) -> Callable[..., float]:
        """Return a coupled-impedance hold callback with soft ceiling bleed and dome-slip floor."""
        task = self.env.task
        th = float(self.env.station_spec.table_height_m)

        def _hold(
            fm: float | None = None,
            fw: np.ndarray | None = None,
            f_ov: float | None = None,
        ) -> float:
            if not self.brace.active:
                self.env.command_arm(arm, self.brace.q_cmd)
                self.env.command_gripper(arm, self.brace.grip_open_frac)
                return 0.0
            tfn_b = float(task._filtered_tank_fn.get(arm, 0.0))
            p_pad_z = float(self.env.get_site_pose(self.env.pad_site_id[arm])[0][2])
            if p_pad_z < th + 0.20 and tfn_b < 2.0:
                self.env.command_arm(arm, self.brace.q_cmd)
                self.env.command_gripper(arm, self.brace.grip_open_frac)
                return tfn_b
            f_tgt = nom_force_n if f_ov is None else float(f_ov)
            if tfn_b > bleed_thresh_n:
                f_tgt = max(14.0, f_tgt - 1.8 * (tfn_b - bleed_thresh_n))
            return self.brace.hold_step(
                target_force_n=f_tgt,
                active_welds=int(self.env.get_seam_state("neg_y")["intact"]),
                peel_force_n=fm,
                peel_force_vec_world=fw,
            )

        return _hold

    def _close_straddle_jaws(
        self,
        arm: str,
        q_arm: np.ndarray,
        brace_hold: Callable[..., float],
        step_cb: Callable[[SkillPhase], None],
        *,
        min_open: float = 0.10,
        target_fn_n: float = 185.0,
        max_ticks: int = 95,
    ) -> tuple[bool, float]:
        """Close jaws cleanly until straddled without over-crushing the flex sheet."""
        arm_idx = 0 if arm == "L" else 1
        open_cmd = 1.0
        for _ in range(max_ticks):
            jaw = self.env.get_jaw_straddle(arm, "neg_y")
            g_m = float(self.env.read_gripper_open_frac()[arm_idx])
            if (
                jaw["straddled"]
                and float(jaw["total_force_n"]) >= target_fn_n
                and g_m <= 0.28
            ):
                open_cmd = max(min_open, g_m - 0.05)
                break
            if jaw["jaw1_contacts"] == 0 and jaw["jaw2_contacts"] == 0:
                d_o = 0.045
            elif not jaw["straddled"]:
                d_o = 0.020
            else:
                d_o = 0.012
            open_cmd = max(min_open, open_cmd - d_o)
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_cmd)
            brace_hold()
            step_cb(SkillPhase.CLAMP)

        for _ in range(5):
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_cmd)
            brace_hold()
            step_cb(SkillPhase.CLAMP)

        jaw_final = self.env.get_jaw_straddle(arm, "neg_y")
        min_fn = 85.0 if arm == "L" else 40.0
        ok = (
            bool(jaw_final["straddled"]) and float(jaw_final["total_force_n"]) >= min_fn
        )
        return ok, open_cmd

    def _open_jaws_smooth(
        self,
        arm: str,
        q_arm: np.ndarray,
        open_cmd: float,
        brace_hold: Callable[..., float],
        step_cb: Callable[[SkillPhase], None],
        *,
        phase: SkillPhase = SkillPhase.RETREAT,
        brace_f_ov: float = 24.0,
        max_ticks: int = 24,
        open_done_frac: float = 0.90,
    ) -> float:
        """Open gripper smoothly while holding arm and gentle brace preload."""
        arm_idx = 0 if arm == "L" else 1
        cur = float(open_cmd)
        for _ in range(max_ticks):
            cur = min(1.0, cur + 0.16)
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, cur)
            brace_hold(f_ov=brace_f_ov)
            step_cb(phase)
            if float(self.env.read_gripper_open_frac()[arm_idx]) >= open_done_frac:
                break
        return cur

    # ------------------------------------------------------------------ Stage 1 helpers
    def _acquire_stage1_ear_clamp(
        self,
        spec: EpisodeSpec,
        brace_hold: Callable[..., float],
        step_cb: Callable[[SkillPhase], None],
    ) -> tuple[bool, np.ndarray, float]:
        """Approach the ``+X`` ear north tip strictly from ``+X`` in ``j4 > 0`` branch and clamp."""
        rot_r0_loc = self._ear_rot_local()
        bl = np.asarray(self.cfg.ear_bite_local, dtype=np.float64).copy()
        # Subtle SE(2)-safe variation from clamp_col_offset (±2 mm along ear seam Y).
        bl[1] += float(np.clip(spec.clamp_col_offset, -1, 1)) * 0.002

        p_tk, r_tk = self._tank_pose()
        rot_r = r_tk @ rot_r0_loc
        p_bite = p_tk + r_tk @ bl
        p_near = p_tk + r_tk @ (bl + np.array([0.024, 0.0, 0.005], dtype=np.float64))
        p_pre = p_tk + r_tk @ (bl + np.array([0.070, 0.0, 0.030], dtype=np.float64))
        p_hov = p_pre + np.array([0.0, 0.0, 0.15], dtype=np.float64)

        # Solve strictly in the natural j4 > 0 branch (allow_reseed=False avoids plc_cabinet_body).
        ik_b = self.ik.solve_arm_ik(
            "R",
            p_bite,
            rot_r,
            site_kind="tcp",
            q_init=_Q_SEED_R_EAR,
            q_ref_bias=_Q_SEED_R_EAR,
            rot_weight=0.28,
            max_iters=36,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.004,
            allow_reseed=False,
        )
        ik_p = self.ik.solve_arm_ik(
            "R",
            p_pre,
            rot_r,
            site_kind="tcp",
            q_init=ik_b.q,
            q_ref_bias=ik_b.q,
            rot_weight=0.28,
            max_iters=28,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.012,
            allow_reseed=False,
        )
        ik_h = self.ik.solve_arm_ik(
            "R",
            p_hov,
            rot_r,
            site_kind="tcp",
            q_init=ik_p.q,
            q_ref_bias=ik_p.q,
            rot_weight=0.28,
            max_iters=28,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.016,
            allow_reseed=False,
        )

        # Two-stage smooth deceleration into ik_h prevents MIT_PHASE4 velocity-FF overshoot
        # across both SW and NE corners (eliminates table_top dips and brace shocks).
        q_r_start = self.env.get_arm_qpos("R").copy()
        q_h_mid = 0.25 * q_r_start + 0.75 * ik_h.q
        _safe_move_joint_guarded(
            self.env,
            self.ik,
            "R",
            q_h_mid,
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            max_step_rad=0.055,
            allow_tank_contact=False,
            avoid_flash_zone=True,
            brace_hold_cb=brace_hold,
        )
        q_r = _safe_move_joint_guarded(
            self.env,
            self.ik,
            "R",
            ik_h.q,
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            max_step_rad=0.028,
            allow_tank_contact=False,
            avoid_flash_zone=True,
            brace_hold_cb=brace_hold,
        )

        # Apply optional bounded APPROACH_OFFSET perturbation at p_pre before correcting to live bite.
        p_pre_cmd = p_pre.copy()
        if spec.recovery_kind == RecoveryKind.APPROACH_OFFSET:
            off = np.asarray(spec.approach_offset_xyz_m, dtype=np.float64)
            p_pre_cmd[0] += float(np.clip(off[0], -0.008, 0.015))
            p_pre_cmd[1] += float(np.clip(off[1], -0.012, 0.012))
            p_pre_cmd[2] += float(np.clip(off[2], 0.0, 0.014))

        q_r = _move_cartesian_guarded(
            self.env,
            self.ik,
            "R",
            p_pre_cmd,
            rot_r,
            "tcp",
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            max_speed_mps=0.24,
            pos_tol_m=0.008,
            rot_tol_rad=0.08,
            max_steps=45,
            allow_tank_contact=False,
            safe_margin=0.012,
            brace_hold_cb=brace_hold,
        )
        p_tk, r_tk = self._tank_pose()
        rot_r = r_tk @ rot_r0_loc
        p_near = p_tk + r_tk @ (bl + np.array([0.024, 0.0, 0.005], dtype=np.float64))
        q_r = _move_cartesian_guarded(
            self.env,
            self.ik,
            "R",
            p_near,
            rot_r,
            "tcp",
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            max_speed_mps=0.14,
            pos_tol_m=0.006,
            rot_tol_rad=0.06,
            max_steps=35,
            allow_tank_contact=False,
            safe_margin=0.008,
            brace_hold_cb=brace_hold,
        )

        # Re-read live tank pose right before final insertion to absorb any brace settle.
        p_tk, r_tk = self._tank_pose()
        rot_r = r_tk @ rot_r0_loc
        p_bite = p_tk + r_tk @ bl
        q_r = _move_cartesian_guarded(
            self.env,
            self.ik,
            "R",
            p_bite,
            rot_r,
            "tcp",
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            max_speed_mps=0.12,
            pos_tol_m=0.003,
            rot_tol_rad=0.06,
            max_steps=50,
            allow_tank_contact=False,
            safe_margin=0.004,
            brace_hold_cb=brace_hold,
        )

        ok_r, open_r = self._close_straddle_jaws(
            "R",
            q_r,
            brace_hold,
            step_cb,
            min_open=0.10,
            target_fn_n=185.0,
            max_ticks=95,
        )
        if not ok_r:
            # Single retry 2 mm lower if the lip sat slightly below nominal Z.
            open_r = self._open_jaws_smooth(
                "R", q_r, open_r, brace_hold, step_cb, max_ticks=18
            )
            p_tk, r_tk = self._tank_pose()
            bl_retry = bl + np.array([0.0, 0.0, -0.002], dtype=np.float64)
            q_r = _move_cartesian_guarded(
                self.env,
                self.ik,
                "R",
                p_tk + r_tk @ bl_retry,
                r_tk @ rot_r0_loc,
                "tcp",
                1.0,
                SkillPhase.APPROACH,
                step_cb,
                max_speed_mps=0.10,
                pos_tol_m=0.003,
                rot_tol_rad=0.06,
                max_steps=30,
                allow_tank_contact=False,
                safe_margin=0.004,
                brace_hold_cb=brace_hold,
            )
            ok_r, open_r = self._close_straddle_jaws(
                "R",
                q_r,
                brace_hold,
                step_cb,
                min_open=0.10,
                target_fn_n=180.0,
                max_ticks=90,
            )
        return ok_r, q_r, open_r

    def _run_stage1_peel(
        self,
        spec: EpisodeSpec,
        q_r: np.ndarray,
        open_r: float,
        brace_hold: Callable[..., float],
        step_cb: Callable[[SkillPhase], None],
    ) -> tuple[np.ndarray, float]:
        """Peel ``+X`` ear (8/8) + right front apron + Clip 1 (``w17..w14``) cleanly."""
        task = self.env.task
        th = float(self.env.station_spec.table_height_m)
        base_pos, _, _, _ = self.env.get_base_frame()
        is_cooled = spec.thermal_state == "cooled"
        is_hard = is_cooled or (spec.adhesion_level == "heavy")
        is_pos = self.env.control_mode == ControlMode.POSITION_FF
        self.brace.snap_shed_n = 0.0 if is_cooled else 12.0
        self.brace.snap_shed_ticks = 0 if is_cooled else 5
        spd_scale = (
            float(np.clip(spec.peel_speed_scale, 0.85, 0.98))
            if is_hard
            else float(np.clip(spec.peel_speed_scale, 0.88, 1.02))
        )

        v_ear = max(0.42, self.cfg.ear_flip_speed_mps * spd_scale)
        v_ap = (0.30 if is_cooled else self.cfg.apron_speed_warm_mps) * spd_scale
        f_soft_ear = (
            self.cfg.peel_f_soft_cooled_n
            if is_hard
            else self.cfg.peel_f_soft_ear_warm_n
        )
        f_cap_ear = (
            self.cfg.peel_f_cap_cooled_n if is_hard else self.cfg.peel_f_cap_ear_warm_n
        )
        is_cooled_heavy = is_cooled and (spec.adhesion_level == "heavy")
        f_soft = (
            69.0
            if is_cooled_heavy
            else (
                65.0
                if is_cooled
                else (50.0 if (is_hard or is_pos) else self.cfg.peel_f_soft_warm_n)
            )
        )
        f_cap = (
            75.0
            if is_cooled_heavy
            else (
                72.0
                if is_cooled
                else (60.0 if (is_hard or is_pos) else self.cfg.peel_f_cap_warm_n)
            )
        )
        tilt_thr = 1.40 if is_cooled else self.cfg.max_tilt_throttle_deg
        tilt_hold = (
            (2.15 if is_cooled_heavy else 1.90)
            if is_cooled
            else self.cfg.max_tilt_hold_deg
        )

        rot_r0_loc = self._ear_rot_local()
        is_pos_hard = is_hard and is_pos
        pry_deg = 25.0 if is_pos else (33.0 if is_cooled else self.cfg.ear_pry_deg)
        rot_pry_loc = self._ear_pitch_local(pry_deg)
        rot_curl_loc = self._ear_pitch_local(self.cfg.ear_capstan_curl_deg)

        # Phase 1a (wp 0): wrist-pry ear north tip col 7 upward with minimal +Y tank drag;
        # Phase 1b (wp 1): briskly unzip ear 8/8; Phase 1c (wp 2..6): South-Up arc with
        # gentle 25 deg capstan curl to pop Clip 1 + unzip to ac_max <= 13 (zipper tip beside col 10).
        w0_target = np.array(
            [0.282, -0.18, 0.205]
            if is_pos_hard
            else (
                [0.285, -0.21, 0.215]
                if is_pos
                else ([0.285, -0.21, 0.200] if is_cooled else [0.285, -0.21, 0.210])
            ),
            dtype=np.float64,
        )
        v_w0 = 0.30 if is_pos_hard else (0.34 if is_pos else v_ear)
        if is_cooled:
            # Cooled Clip 1 (58 N): 45-50 deg South-Up arc aligned with w17 (+0.04) and L brace
            # (+0.08) cuts vertical Fz tipping; q[3] <= -2.52 escape below prevents SW elbow stall.
            ap_wps = (
                [0.24, -0.49, 0.36],
                [0.20, -0.55, 0.43],
                [0.18, -0.58, 0.50],
                [0.17, -0.58, 0.61],
                [0.17, -0.58, 0.72],
            )
            wp_max_steps = (140, 140, 75, 110, 120, 160, 140)
        else:
            # Keep warm apron ribbon East/South of L_wrist_pitch_link without over-pulling East
            # out of R jaws; POS_FF uses slightly wider X=0.295 -> 0.275 to clear w14 on SW.
            if is_pos:
                ap_wps = (
                    [0.295, -0.44, 0.39],
                    [0.295, -0.46, 0.53],
                    [0.28, -0.46, 0.64],
                    [0.28, -0.45, 0.74],
                    [0.29, -0.44, 0.80],
                )
            else:
                ap_wps = (
                    [0.28, -0.45, 0.39],
                    [0.28, -0.48, 0.53],
                    [0.28, -0.49, 0.64],
                    [0.28, -0.48, 0.74],
                    [0.29, -0.47, 0.80],
                )
            wp_max_steps = (180, 180, 180, 180, 180, 180, 120)
        s1_wps = (
            (w0_target, v_w0, f_soft_ear, f_cap_ear, wp_max_steps[0]),
            (
                np.array([0.30, -0.36, 0.26], dtype=np.float64),
                v_ear,
                f_soft_ear,
                f_cap_ear,
                wp_max_steps[1],
            ),
            (
                np.array(ap_wps[0], dtype=np.float64),
                v_ap,
                f_soft,
                f_cap,
                wp_max_steps[2],
            ),
            (
                np.array(ap_wps[1], dtype=np.float64),
                v_ap,
                f_soft,
                f_cap,
                wp_max_steps[3],
            ),
            (
                np.array(ap_wps[2], dtype=np.float64),
                0.90 * v_ap,
                f_soft,
                f_cap,
                wp_max_steps[4],
            ),
            (
                np.array(ap_wps[3], dtype=np.float64),
                0.85 * v_ap,
                f_soft,
                f_cap,
                wp_max_steps[5],
            ),
            (
                np.array(ap_wps[4], dtype=np.float64),
                0.85 * v_ap,
                f_soft,
                f_cap,
                wp_max_steps[6],
            ),
            (
                np.array([0.24, -0.48, 0.80], dtype=np.float64),
                0.80 * v_ap,
                f_soft,
                f_cap,
                120,
            ),
        )
        # Strictly South-East progressive East-Up ramp after Clip 1; cooled stays further East-South
        # so the stiff detached ribbon clears L_wrist_pitch_link even under +10 deg CCW yaw drift.
        post_clip1_wps = (
            {
                2: (0.295, -0.46, 0.56),
                3: (0.275, -0.46, 0.65),
                4: (0.275, -0.45, 0.73),
                5: (0.275, -0.44, 0.78),
                6: (0.29, -0.44, 0.82),
                7: (0.24, -0.44, 0.80),
            }
            if is_pos
            else (
                {
                    2: (0.31, -0.54, 0.54),
                    3: (0.31, -0.54, 0.64),
                    4: (0.31, -0.53, 0.72),
                    5: (0.31, -0.52, 0.78),
                    6: (0.31, -0.52, 0.82),
                    7: (0.29, -0.52, 0.80),
                }
                if is_cooled
                else {
                    2: (0.28, -0.49, 0.56),
                    3: (0.28, -0.49, 0.65),
                    4: (0.28, -0.48, 0.73),
                    5: (0.28, -0.47, 0.78),
                    6: (0.28, -0.47, 0.82),
                    7: (0.24, -0.48, 0.80),
                }
            )
        )
        min_y_off = (
            0.28
            if is_cooled
            else (self.cfg.min_world_y_from_base_m if is_pos else 0.34)
        )
        curl_min_z = 0.28 if is_cooled else self.cfg.ear_curl_min_z_above_table_m
        # Track live tank pose with yaw tracking capped at +/-5 deg from Stage-1 start so normal
        # episodes stay aligned with L_wrist_pitch_link while blocking positive-feedback CCW spin.
        s1_stop_col = 11 if is_cooled else 13
        _, _, yaw0, _ = self.env.get_tank_pose_se2()
        at_clip1_ticks = 0
        prev_tilt_s1 = 0.0

        for wp_i, (wp_l, v_nom, fs, fc, max_st) in enumerate(s1_wps):
            lost_ticks = 0
            for step_i in range(max_st):
                sm = self.env.get_seam_state("neg_y")
                clip1_done = int(task.metrics.clips_broken) >= 1
                if (
                    int(sm["ear_broken"]) == 8
                    and sm["active_cols"]
                    and max(sm["active_cols"]) <= s1_stop_col
                    and clip1_done
                ):
                    break
                if wp_i == 0 and int(sm["ear_broken"]) >= 1:
                    break
                if is_cooled:
                    # Keep L brace solid (snap_shed=0) through w24..w18 on cooled so intermediate
                    # breaks never unload L before Clip 1; arm 8 N snap-unload once Clip 1 is live.
                    if (
                        (not clip1_done)
                        and sm["active_cols"]
                        and max(sm["active_cols"]) <= 17
                    ):
                        at_clip1_ticks += 1
                        if at_clip1_ticks >= 3:
                            self.brace.snap_shed_n = 8.0
                            self.brace.snap_shed_ticks = 3
                    elif clip1_done:
                        self.brace.snap_shed_n = 8.0
                        self.brace.snap_shed_ticks = 3

                p_tcp, r_tcp = self.env.get_site_pose(self.env.tcp_site_id["R"])
                p_tk, r_tk = self._tank_pose()
                _, _, yaw_now, tilt = self.env.get_tank_pose_se2()
                dyaw = math.atan2(math.sin(yaw_now - yaw0), math.cos(yaw_now - yaw0))
                dyaw_clamped = float(
                    np.clip(dyaw, -math.radians(4.5), math.radians(4.5))
                )
                d_excess = dyaw_clamped - dyaw
                if abs(d_excess) > 1e-6:
                    c_e, s_e = math.cos(d_excess), math.sin(d_excess)
                    r_eff = (
                        np.array([[c_e, -s_e, 0.0], [s_e, c_e, 0.0], [0.0, 0.0, 1.0]])
                        @ r_tk
                    )
                else:
                    r_eff = r_tk
                eff_wp = wp_l.copy()
                if wp_i >= 2 and clip1_done:
                    eff_wp = np.array(post_clip1_wps[wp_i], dtype=np.float64)
                if wp_i >= 2:
                    if is_cooled and float(q_r[3]) <= -2.54:
                        # Escape R elbow -2.65 rad hard stop on far-SW cooled poses.
                        eff_wp[0] = max(float(eff_wp[0]), 0.24)
                        eff_wp[1] = max(float(eff_wp[1]), -0.52)
                    elif is_pos and float(q_r[3]) <= -2.42:
                        # Escape R elbow -2.65 rad hard stop on far-SW position-mode poses.
                        eff_wp[0] = max(float(eff_wp[0]), 0.30)
                        eff_wp[1] = max(float(eff_wp[1]), -0.42)
                p_tgt = p_tk + r_eff @ eff_wp
                p_tgt[0] = min(float(p_tgt[0]), self.cfg.max_world_x_m)
                p_tgt[1] = max(float(p_tgt[1]), float(base_pos[1]) + min_y_off)

                err = p_tgt - p_tcp
                dist = float(np.linalg.norm(err))
                if wp_i >= 1 and (
                    dist < 0.024
                    or (is_cooled and wp_i in (2, 3) and step_i >= 45 and dist < 0.055)
                ):
                    break
                if (
                    wp_i == 1
                    and int(sm["ear_broken"]) == 8
                    and float(p_tcp[2] - th) >= 0.24
                ):
                    break

                fw, _ = _ext_wrench_world(self.env, "R")
                fm = float(np.linalg.norm(fw))
                tfn_l = float(task._filtered_tank_fn.get("L", 0.0))
                jaw_now = self.env.get_jaw_straddle("R", "neg_y")

                if wp_i >= 2:
                    if (not jaw_now["straddled"]) and fm < 5.0:
                        lost_ticks += 1
                        if lost_ticks >= 12:
                            break
                    else:
                        lost_ticks = 0

                if fm < fs:
                    v_sc = 1.0
                elif fm < fc:
                    v_sc = max(0.24, 1.0 - (fm - fs) / max(fc - fs, 1.0))
                else:
                    v_sc = -0.12

                if tilt > tilt_hold:
                    v_sc = min(v_sc, 0.0)
                elif tilt > tilt_thr:
                    v_sc = min(v_sc, 0.35 if is_cooled else 0.30)
                if (
                    (not is_cooled)
                    and wp_i >= 2
                    and float(jaw_now["total_force_n"]) < 145.0
                ):
                    v_sc = min(v_sc, 0.35)
                if wp_i >= 2 and tfn_l < 27.0 and fm > 18.0:
                    v_sc = min(v_sc, 0.06)

                if v_sc > 0.0 and dist > 0.01:
                    v_cmd = (v_nom * v_sc) * (err / dist)
                elif fm > fc:
                    v_cmd = -0.06 * (fw / max(fm, 1.0))
                elif (
                    is_cooled
                    and tilt > (2.35 if is_cooled_heavy else 2.05)
                    and fm > 15.0
                ):
                    # Unwind along a blend of -fw and -Z so both horizontal and vertical peel
                    # forces drop quickly without walking R North into the flex sheet.
                    u_uw = _normalize(
                        -0.55 * (fw / max(fm, 1.0))
                        + np.array([0.0, 0.0, -0.45], dtype=np.float64)
                    )
                    v_cmd = (0.075 if is_cooled_heavy else 0.11) * u_uw
                else:
                    v_cmd = np.zeros(3, dtype=np.float64)

                if wp_i == 0:
                    w_cmd = 2.6 * rotmat_to_rotvec((r_eff @ rot_pry_loc) @ r_tcp.T)
                elif wp_i == 1:
                    w_cmd = 1.6 * rotmat_to_rotvec((r_eff @ rot_r0_loc) @ r_tcp.T)
                elif (
                    abs(float(q_r[4])) < 2.72
                    and abs(float(q_r[5])) < (1.56 if is_cooled else 1.35)
                    and float(p_tcp[2] - th) >= curl_min_z
                ):
                    w_cmd = 2.0 * rotmat_to_rotvec((r_eff @ rot_curl_loc) @ r_tcp.T)
                else:
                    w_cmd = None

                q_r = self.ik.step_differential_ik(
                    "R",
                    v_cmd,
                    w_cmd,
                    site_kind="tcp",
                    dt=0.02,
                    max_dq_rad=0.065 if wp_i <= 1 else 0.052,
                    check_clearance=True,
                    allow_tank_contact=True,
                    q_cur=q_r,
                    rot_weight=0.45
                    if wp_i == 0
                    else (0.22 if w_cmd is not None else 0.10),
                    safe_margin=(
                        (0.010 if is_pos else 0.014)
                        if wp_i == 0
                        else (0.010 if wp_i == 1 else 0.015)
                    ),
                )
                if (
                    is_cooled
                    and tilt > 2.30
                    and tilt >= prev_tilt_s1 - 0.005
                    and fm > 15.0
                ):
                    # Emergency rate-gated MIT spring bleed only on true nascent Stage-1 tips.
                    q_r_live = self.env.get_arm_qpos("R")
                    q_r = q_r + 0.24 * (q_r_live - q_r)
                prev_tilt_s1 = tilt

                g_m = float(self.env.read_gripper_open_frac()[1])
                if float(jaw_now["total_force_n"]) < (290.0 if is_cooled else 260.0):
                    open_r = max(
                        0.01 if is_cooled else 0.02,
                        min(open_r - 0.030, g_m - (0.10 if is_cooled else 0.09)),
                    )

                self.env.command_arm("R", q_r)
                self.env.command_gripper("R", open_r)
                f1_thr = 0.85 if is_cooled_heavy else 0.95
                f1_ov = (
                    min(
                        47.0 if is_cooled_heavy else 46.0,
                        self.cfg.stage1_brace_force_cooled_n + 8.0 * (tilt - f1_thr),
                    )
                    if (is_cooled and tilt > f1_thr)
                    else None
                )
                if is_cooled:
                    # Prioritized normal-over-tangential force allocation: smoothly taper anti-yaw
                    # shear FF over 37.5..40.5 N (down to 0.25) so L preserves normal anti-tipping
                    # preload without hitting primitives.py's 40.5 N cliff.
                    f_l_w, _ = _ext_wrench_world(self.env, "L")
                    f_l_mag = float(np.linalg.norm(f_l_w))
                    shear_alpha = float(
                        np.clip(1.0 - (f_l_mag - 37.5) / 3.0, 0.25, 1.0)
                    )
                    brace_hold(
                        fm=(None if tilt > 1.80 else fm),
                        fw=shear_alpha * fw,
                        f_ov=f1_ov,
                    )
                else:
                    brace_hold(fm=fm, fw=fw, f_ov=f1_ov)
                step_cb(
                    SkillPhase.EAR_PEEL
                    if int(sm["ear_broken"]) < 8
                    else SkillPhase.SEAM_PEEL
                )

            sm = self.env.get_seam_state("neg_y")
            if (
                int(sm["ear_broken"]) == 8
                and sm["active_cols"]
                and max(sm["active_cols"]) <= s1_stop_col
                and int(task.metrics.clips_broken) >= 1
            ):
                break

        return q_r, open_r

    # ------------------------------------------------------------------ Handoff & Stage 2
    def _handoff_stage1_to_stage2(
        self,
        q_r: np.ndarray,
        open_r: float,
        brace_hold: Callable[..., float],
        step_cb: Callable[[SkillPhase], None],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Release Stage-1 peel & brace cleanly and reposition both arms in high air."""
        th = float(self.env.station_spec.table_height_m)
        base_pos, _, _, _ = self.env.get_base_frame()

        # On cooled runs, briefly slacken high elastic ribbon tension before opening R so the
        # stiff ribbon never slingshots into L_wrist_pitch_link or yanks the tank CCW in retreat.
        is_cooled_ho = (
            getattr(self.env.task, "episode_thermal_state", "warm") == "cooled"
        )
        if is_cooled_ho:
            p_r_sl0, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
            # Gently slacken downward (-5 cm Z) while holding the ribbon so elastic tension drops
            # before opening R without yanking the tank or col 10 ahead of Stage 2.
            p_r_slack = np.array(
                [
                    min(float(p_r_sl0[0]) + 0.02, self.cfg.max_world_x_m),
                    float(p_r_sl0[1]),
                    max(float(p_r_sl0[2]) - 0.05, th + 0.34),
                ],
                dtype=np.float64,
            )
            q_r = _move_cartesian_guarded(
                self.env,
                self.ik,
                "R",
                p_r_slack,
                None,
                "tcp",
                open_r,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.30,
                pos_tol_m=0.015,
                max_steps=6,
                allow_tank_contact=False,
                safe_margin=0.018,
                brace_hold_cb=lambda: brace_hold(f_ov=34.0),
            )
        # Open R briskly and lift East-Up immediately once jaws clear the sheet (0.65 on cooled)
        # so the uncoiling ribbon never brushes R_elbow_yaw_link during retreat.
        self._open_jaws_smooth(
            "R",
            q_r,
            max(float(open_r), 0.32) if is_cooled_ho else open_r,
            brace_hold,
            step_cb,
            phase=SkillPhase.RETREAT,
            brace_f_ov=34.0 if is_cooled_ho else 26.0,
            max_ticks=18,
            open_done_frac=0.90,
        )
        p_r0, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
        p_r_clr = np.array(
            [
                min(
                    float(p_r0[0]) + (0.03 if is_cooled_ho else 0.0),
                    self.cfg.max_world_x_m,
                ),
                float(p_r0[1]),
                min(float(p_r0[2]) + (0.09 if is_cooled_ho else 0.07), th + 0.65),
            ],
            dtype=np.float64,
        )
        q_r = _move_cartesian_guarded(
            self.env,
            self.ik,
            "R",
            p_r_clr,
            None,
            "tcp",
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.38,
            pos_tol_m=0.025,
            max_steps=16,
            allow_tank_contact=False,
            safe_margin=0.020,
            brace_hold_cb=lambda: brace_hold(f_ov=30.0 if is_cooled_ho else 26.0),
        )
        self.brace.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.brace.release(step_cb, hold_other_arm_q=q_r)

        # Lift L straight up well above the 29 cm tank dome before traversing West in Cartesian space.
        p_l_now, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
        p_l_up = np.array(
            [
                float(p_l_now[0]),
                float(p_l_now[1]),
                max(float(p_l_now[2]) + 0.14, th + 0.62),
            ],
            dtype=np.float64,
        )
        q_l = _move_cartesian_guarded(
            self.env,
            self.ik,
            "L",
            p_l_up,
            None,
            "tcp",
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.36,
            pos_tol_m=0.025,
            max_steps=34,
            allow_tank_contact=False,
            safe_margin=0.020,
            hold_other_arm_q=q_r,
        )

        # Park R high-right while L crosses high above the tank to far West, then align L to ergo seed.
        p_r_now, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
        p_r_out = np.array(
            [
                max(float(p_r_now[0]), float(base_pos[0]) + 0.24),
                max(float(p_r_now[1]), float(base_pos[1]) + 0.42),
                max(float(p_r_now[2]), th + 0.63),
            ],
            dtype=np.float64,
        )
        q_r = _move_cartesian_guarded(
            self.env,
            self.ik,
            "R",
            p_r_out,
            None,
            "tcp",
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.36,
            pos_tol_m=0.030,
            max_steps=34,
            allow_tank_contact=False,
            safe_margin=0.020,
            hold_other_arm_q=q_l,
        )

        p_l_park = np.array(
            [float(base_pos[0]) - 0.44, float(base_pos[1]) + 0.34, th + 0.56],
            dtype=np.float64,
        )
        q_l = _move_cartesian_guarded(
            self.env,
            self.ik,
            "L",
            p_l_park,
            None,
            "tcp",
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.40,
            pos_tol_m=0.025,
            max_steps=90,
            allow_tank_contact=False,
            safe_margin=0.020,
            hold_other_arm_q=q_r,
        )
        # Re-orient L into the UPRIGHT_ERGO_SEED branch high-West-North so it clears both the
        # SW tank and torso_link when entering Stage 2.
        p_l_ergo = np.array(
            [float(base_pos[0]) - 0.44, float(base_pos[1]) + 0.44, th + 0.48],
            dtype=np.float64,
        )
        ik_l_ergo = self.ik.solve_arm_ik(
            "L",
            p_l_ergo,
            None,
            site_kind="tcp",
            q_init=UPRIGHT_ERGO_SEED["L"],
            q_ref_bias=UPRIGHT_ERGO_SEED["L"],
            rot_weight=0.0,
            max_iters=28,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.020,
            allow_reseed=False,
        )
        q_l = _safe_move_joint_guarded(
            self.env,
            self.ik,
            "L",
            ik_l_ergo.q,
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_step_rad=0.065,
            allow_tank_contact=False,
            avoid_flash_zone=True,
            hold_other_arm_q=q_r,
        )
        return q_l, q_r

    def _select_stage2_col(
        self,
        active_cols: list[int],
        exclude: set[int] | None = None,
    ) -> int:
        """Select the highest, flattest exposed intact column for Stage-2 Left outward-C2b clamp."""
        _, u_fwd, u_left, u_up = self.env.get_base_frame()
        th = float(self.env.station_spec.table_height_m)
        vn = self.env.task.flex_vertices_world("neg_y").reshape(7, 25, 3)
        excl = exclude or set()
        avail = [c for c in active_cols if c not in excl] or list(active_cols)

        # Prefer col 10 when it is supported on both sides (col 10 < max_active_col and flat);
        # when w11 already detached (max_active_col == 10), col 10 droops and sits behind the
        # hanging col-11 flap, so prefer flat, high col 9 (still East of Clip 2 w08).
        max_ac = max(active_cols) if active_cols else -1
        if int(self.env.task.metrics.clips_broken) < 3:
            front_avail = [c for c in avail if c >= 8]
            if front_avail:
                avail = front_avail
        col10_droop = float(vn[5, 10, 2] - vn[6, 10, 2])
        is_cooled_sel = (
            getattr(self.env.task, "episode_thermal_state", "warm") == "cooled"
        )
        p6_10_h = float(vn[6, 10, 2] - th)
        # On warm drooping col 10 (<104 mm), check actual static table clearance at the
        # pre-approach pose: skip col 10 for col 9 only when L_side_palm_pad actually sits near
        # table_top (<35 mm, e.g. tank shifted North over table) and keep col 10 when p_pre hangs
        # well clear off the front table edge (e.g. >60 mm).
        col10_low_over_table = False
        if (
            (not is_cooled_sel)
            and 10 in avail
            and 9 in avail
            and col10_droop > 0.015
            and p6_10_h < 0.104
            and float(vn[6, 9, 2] - th) >= 0.110
        ):
            p5_10, p6_10 = vn[5, 10], vn[6, 10]
            inw_10 = _normalize(p5_10 - p6_10, u_fwd)
            inw_10_xy = _normalize(
                np.array([float(inw_10[0]), float(inw_10[1]), 0.0]), u_fwd
            )
            rot_10 = human_forehand_clamp_orientation(
                "L",
                inw_10_xy,
                u_up,
                pitch_into_sheet_rad=-0.06,
                robot_fwd=u_fwd,
                robot_left=u_left,
            )
            p_pre_10 = (
                p6_10
                - 0.088 * inw_10_xy
                + np.array([0.0, 0.0, -0.006], dtype=np.float64)
            )
            p_pre_10[0] = max(float(p_pre_10[0]), 0.47)
            p_pre_10[2] = max(float(p_pre_10[2]), th + 0.095)
            ik_pre_10 = self.ik.solve_arm_ik(
                "L",
                p_pre_10,
                rot_10,
                site_kind="tcp",
                q_init=UPRIGHT_ERGO_SEED["L"],
                q_ref_bias=UPRIGHT_ERGO_SEED["L"],
                rot_weight=0.28,
                max_iters=28,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.010,
                allow_reseed=True,
            )
            _, det_pre_10, *_ = self.ik.clearance_breakdown(
                ik_pre_10.q, "L", allow_tank_contact=False
            )
            col10_low_over_table = (
                float(det_pre_10["d_table"]) < 0.024
                or p6_10_h < 0.097
                or (max_ac == 10 and p6_10_h < 0.106)
            )
        col10_is_drooping_edge = (
            10 in avail
            and 9 in avail
            and (
                (
                    self.env.control_mode != ControlMode.POSITION_FF
                    and is_cooled_sel
                    and max_ac == 10
                    and col10_droop > 0.015
                )
                or col10_low_over_table
            )
            and float(vn[6, 9, 2] - th) >= 0.110
        )
        pref_order = (
            (9, 10, 11, 12, 8, 7, 6, 5, 4, 3, 2, 1, 0)
            if col10_is_drooping_edge
            else (10, 11, 12, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
        )
        ordered = [c for c in pref_order if c in avail]
        for c in sorted(avail, reverse=True):
            if c not in ordered:
                ordered.append(c)

        best_col = ordered[0]
        best_score = -1e9
        for rank, col in enumerate(ordered[:5]):
            p5, p6 = vn[5, col], vn[6, col]
            p5_h = float(p5[2] - th)
            p6_h = float(p6[2] - th)
            if p5_h < 0.082 or p6_h < 0.052:
                continue
            p_bite = 0.72 * p5 + 0.28 * p6
            inw_3 = _normalize(p5 - p6, u_fwd)
            inw_xy = _normalize(
                np.array([float(inw_3[0]), float(inw_3[1]), 0.0]), u_fwd
            )
            blends = (
                (0.25, 0.55, 0.80, 1.40, 2.40)
                if col <= 5
                else ((0.25, 0.55, 0.80) if col <= 9 else (0.0, 0.30, 0.55))
            )
            ik_chk = None
            for b_f in blends:
                cand_inw = _normalize(inw_xy + b_f * u_fwd, u_fwd)
                rot_l = human_forehand_clamp_orientation(
                    "L",
                    cand_inw,
                    u_up,
                    pitch_into_sheet_rad=-0.06,
                    robot_fwd=u_fwd,
                    robot_left=u_left,
                )
                ik_c = self.ik.solve_arm_ik(
                    "L",
                    p_bite,
                    rot_l,
                    site_kind="tcp",
                    q_init=UPRIGHT_ERGO_SEED["L"],
                    q_ref_bias=UPRIGHT_ERGO_SEED["L"],
                    rot_weight=0.28,
                    max_iters=32,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.005,
                    allow_reseed=True,
                )
                if ik_chk is None or ik_c.pos_err_m < ik_chk.pos_err_m:
                    ik_chk = ik_c
                if ik_c.pos_err_m <= 0.010 and ik_c.min_clearance_m >= 0.012:
                    break
            assert ik_chk is not None
            min_p6 = 0.055 if (col >= 10 and not col10_is_drooping_edge) else 0.085
            if (
                ik_chk.pos_err_m <= 0.010
                and ik_chk.min_clearance_m >= 0.012
                and p6_h >= min_p6
            ):
                return col
            score = (
                (4.0 if col >= 10 else 0.0)
                + 10.0 * min(p6_h, 0.13)
                - ik_chk.pos_err_m * 150.0
                + min(ik_chk.min_clearance_m, 0.05) * 25.0
                - 0.4 * rank
            )
            if score > best_score:
                best_score = score
                best_col = col
        return best_col

    def _stage2_clamp_and_peel(
        self,
        col: int,
        wps_l: tuple[tuple[np.ndarray, float, float, float], ...],
        brace_hold: Callable[..., float],
        step_cb: Callable[[SkillPhase], None],
    ) -> tuple[bool, np.ndarray, float]:
        """Clamp live flex column ``col`` on Left arm (outward C2b) and sweep ``wps_l``."""
        task = self.env.task
        th = float(self.env.station_spec.table_height_m)
        _, u_fwd, u_left, u_up = self.env.get_base_frame()
        vn = task.flex_vertices_world("neg_y").reshape(7, 25, 3)
        p4, p5, p6 = vn[4, col].copy(), vn[5, col].copy(), vn[6, col].copy()
        inw_3 = _normalize(p5 - p6, u_fwd)
        inw_xy = _normalize(np.array([float(inw_3[0]), float(inw_3[1]), 0.0]), u_fwd)
        p_raw = 0.80 * p5 + 0.20 * p4
        z_comp = 0.002 if self.env.control_mode == ControlMode.MIT_PHASE4 else 0.0
        p_bite = p_raw + np.array([0.0, 0.0, z_comp], dtype=np.float64)
        is_cooled_s2_pre = getattr(task, "episode_thermal_state", "warm") == "cooled"
        p_bite[2] = max(float(p_bite[2]), th + (0.096 if is_cooled_s2_pre else 0.099))

        blends = (
            (0.25, 0.55, 0.80, 1.40, 2.40)
            if col <= 5
            else ((0.25, 0.55, 0.80) if col <= 9 else (0.0, 0.30, 0.55))
        )
        base_pos_l, _, _, _ = self.env.get_base_frame()
        best_rot: np.ndarray | None = None
        best_ik = None
        best_inw = inw_xy
        for b_f in blends:
            cand_inw = _normalize(inw_xy + b_f * u_fwd, u_fwd)
            rot_c = human_forehand_clamp_orientation(
                "L",
                cand_inw,
                u_up,
                pitch_into_sheet_rad=-0.06,
                robot_fwd=u_fwd,
                robot_left=u_left,
            )
            ik_c = self.ik.solve_arm_ik(
                "L",
                p_bite,
                rot_c,
                site_kind="tcp",
                q_init=UPRIGHT_ERGO_SEED["L"],
                q_ref_bias=UPRIGHT_ERGO_SEED["L"],
                rot_weight=0.28,
                max_iters=36,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.004,
                allow_reseed=True,
            )
            if best_ik is None or ik_c.pos_err_m < best_ik.pos_err_m:
                best_rot, best_ik, best_inw = rot_c, ik_c, cand_inw
            if ik_c.pos_err_m <= 0.008 and ik_c.min_clearance_m >= 0.012:
                break
        if best_ik is None or best_rot is None or best_ik.pos_err_m > 0.018:
            return False, self.env.get_arm_qpos("L").copy(), 1.0

        rot_l, ik_b, inw_xy = best_rot, best_ik, best_inw
        is_mit_pre = self.env.control_mode == ControlMode.MIT_PHASE4
        _, det_b, *_ = self.ik.clearance_breakdown(
            ik_b.q, "L", allow_tank_contact=False
        )
        bite_lifted = (
            is_mit_pre
            and (not is_cooled_s2_pre)
            and col >= 10
            and float(det_b["d_table"]) < 0.020
        )
        if bite_lifted:
            p_bite[2] = float(p_bite[2]) + (0.022 - float(det_b["d_table"]))
            ik_b = self.ik.solve_arm_ik(
                "L",
                p_bite,
                rot_l,
                site_kind="tcp",
                q_init=ik_b.q,
                q_ref_bias=ik_b.q,
                rot_weight=0.28,
                max_iters=28,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.004,
                allow_reseed=False,
            )
        # Start 88 mm outside p6 so open bottom jaw L_jaw1 clears the lip cleanly during descent.
        p_pre = (
            p6
            - 0.088 * inw_xy
            + np.array([0.0, 0.0, -0.008 + z_comp], dtype=np.float64)
        )
        p_pre[0] = max(float(p_pre[0]), 0.47)
        p_pre[2] = max(float(p_pre[2]), th + 0.095)
        # Lift low warm front-lip pre-approaches against MIT downward overshoot without rising
        # above p6 - 2 mm (so open bottom jaw L_jaw1 always clears under drooping lips).
        low_table_pre = (
            is_mit_pre
            and (not is_cooled_s2_pre)
            and col >= 10
            and float(p_pre[2]) < th + 0.115
        )
        if low_table_pre:
            p_pre[2] = max(
                float(p_pre[2]),
                min(th + 0.112, float(p_bite[2]) - 0.014, float(p6[2]) - 0.002),
            )
        ik_p = self.ik.solve_arm_ik(
            "L",
            p_pre,
            rot_l,
            site_kind="tcp",
            q_init=ik_b.q,
            q_ref_bias=ik_b.q,
            rot_weight=0.28,
            max_iters=28,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.010,
            allow_reseed=False,
        )
        _, det_p, *_ = self.ik.clearance_breakdown(
            ik_p.q, "L", allow_tank_contact=False
        )
        # If static palm-pad clearance at p_pre still drops below 24 mm (MIT) or 18 mm (POSITION_FF)
        # on warm front lips, lift p_pre so descent never kisses table_top.
        d_tbl_pre_thr = 0.024 if is_mit_pre else 0.018
        if (
            (not is_cooled_s2_pre)
            and col >= 10
            and float(det_p["d_table"]) < d_tbl_pre_thr
        ):
            p_pre[2] = float(p_pre[2]) + (
                (0.026 if is_mit_pre else 0.020) - float(det_p["d_table"])
            )
            ik_p = self.ik.solve_arm_ik(
                "L",
                p_pre,
                rot_l,
                site_kind="tcp",
                q_init=ik_b.q,
                q_ref_bias=ik_b.q,
                rot_weight=0.28,
                max_iters=28,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.010,
                allow_reseed=False,
            )
        p_hov = p_pre + np.array([0.0, 0.0, 0.16], dtype=np.float64)
        p_hov[0] = max(float(p_hov[0]), 0.48)
        p_hov[1] = max(float(p_hov[1]), float(base_pos_l[1]) + 0.37)
        ik_h = self.ik.solve_arm_ik(
            "L",
            p_hov,
            rot_l,
            site_kind="tcp",
            q_init=ik_p.q,
            q_ref_bias=ik_p.q,
            rot_weight=0.28,
            max_iters=28,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.016,
            allow_reseed=False,
        )

        # Pre-transit high in Cartesian space before reorienting to ik_h so L stays clear of table_front_rail.
        p_hi_pre = np.array(
            [
                max(float(p_hov[0]), 0.52),
                float(p_hov[1]),
                max(float(p_hov[2]) + 0.12, th + 0.40),
            ],
            dtype=np.float64,
        )
        _move_cartesian_guarded(
            self.env,
            self.ik,
            "L",
            p_hi_pre,
            None,
            "tcp",
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            max_speed_mps=0.38,
            pos_tol_m=0.035,
            max_steps=32,
            allow_tank_contact=False,
            safe_margin=0.025,
            brace_hold_cb=brace_hold,
        )
        q_l = _safe_move_joint_guarded(
            self.env,
            self.ik,
            "L",
            ik_h.q,
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            max_step_rad=0.055,
            allow_tank_contact=False,
            avoid_flash_zone=True,
            brace_hold_cb=brace_hold,
        )
        q_l = self._move_linear_ik_ramp(
            "L",
            p_hov,
            p_pre,
            rot_l,
            q_l,
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            n_wps=18 if low_table_pre else 14,
            ticks_per_wp=2,
            safe_margin=0.010,
            brace_hold_cb=brace_hold,
        )

        # Re-read live flex lip right before straight-in linear IK insertion along p6 -> p5/p4.
        vn = task.flex_vertices_world("neg_y").reshape(7, 25, 3)
        p4, p5, p6 = vn[4, col].copy(), vn[5, col].copy(), vn[6, col].copy()
        p_raw = 0.80 * p5 + 0.20 * p4
        p_bite_live = p_raw + np.array([0.0, 0.0, z_comp], dtype=np.float64)
        p_bite_live[2] = max(
            float(p_bite_live[2]),
            float(p_bite[2]) if is_mit_pre else (th + 0.096),
        )
        q_l = self._move_linear_ik_ramp(
            "L",
            p_pre,
            p_bite_live,
            rot_l,
            q_l,
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            n_wps=18,
            ticks_per_wp=2,
            safe_margin=0.004,
            brace_hold_cb=brace_hold,
        )
        for _ in range(6):
            self.env.command_arm("L", q_l)
            self.env.command_gripper("L", 1.0)
            brace_hold()
            step_cb(SkillPhase.APPROACH)

        # Safety invariant: never execute a 95-tick clamp if MIT sag brought L within 8 mm of table.
        if self.env.control_mode == ControlMode.MIT_PHASE4:
            _, det_cl, *_ = self.ik.clearance_breakdown(
                self.env.data, "L", allow_tank_contact=False
            )
            if float(det_cl["d_table"]) < 0.008:
                return False, q_l, 1.0

        ok_l, open_l = self._close_straddle_jaws(
            "L",
            q_l,
            brace_hold,
            step_cb,
            min_open=0.02,
            target_fn_n=185.0,
            max_ticks=95,
        )
        # Closed-loop micro-correction retry on any column before abandoning the grasp.
        if not ok_l:
            jf = self.env.get_jaw_straddle("L", "neg_y")
            open_l = self._open_jaws_smooth(
                "L",
                q_l,
                open_l,
                brace_hold,
                step_cb,
                phase=SkillPhase.APPROACH,
                brace_f_ov=32.0,
                max_ticks=14,
            )
            p_cur_b, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
            q_l = self._move_linear_ik_ramp(
                "L",
                p_cur_b,
                p_pre,
                rot_l,
                q_l,
                1.0,
                SkillPhase.APPROACH,
                step_cb,
                n_wps=10,
                ticks_per_wp=2,
                safe_margin=0.008,
                brace_hold_cb=brace_hold,
            )
            vn = task.flex_vertices_world("neg_y").reshape(7, 25, 3)
            p4, p5, p6 = vn[4, col].copy(), vn[5, col].copy(), vn[6, col].copy()
            dz_adj = (
                -0.008
                if (jf["jaw1_contacts"] > 0 and jf["jaw2_contacts"] == 0)
                else 0.004
            )
            p_retry = (
                0.75 * p5
                + 0.25 * p4
                + 0.010 * inw_xy
                + np.array([0.0, 0.0, z_comp + dz_adj], dtype=np.float64)
            )
            p_retry[2] = max(
                float(p_retry[2]), th + (0.096 if is_cooled_s2_pre else 0.099)
            )
            p_back_adj = p_pre + np.array([0.0, 0.0, dz_adj], dtype=np.float64)
            p_back_adj[2] = max(
                float(p_back_adj[2]), th + (0.095 if is_cooled_s2_pre else 0.099)
            )
            q_l = self._move_linear_ik_ramp(
                "L",
                p_pre,
                p_back_adj,
                rot_l,
                q_l,
                1.0,
                SkillPhase.APPROACH,
                step_cb,
                n_wps=4,
                ticks_per_wp=2,
                safe_margin=0.008,
                brace_hold_cb=brace_hold,
            )
            q_l = self._move_linear_ik_ramp(
                "L",
                p_back_adj,
                p_retry,
                rot_l,
                q_l,
                1.0,
                SkillPhase.APPROACH,
                step_cb,
                n_wps=16,
                ticks_per_wp=2,
                safe_margin=0.004,
                brace_hold_cb=brace_hold,
            )
            for _ in range(5):
                self.env.command_arm("L", q_l)
                self.env.command_gripper("L", 1.0)
                brace_hold()
                step_cb(SkillPhase.APPROACH)
            ok_l, open_l = self._close_straddle_jaws(
                "L",
                q_l,
                brace_hold,
                step_cb,
                min_open=0.02,
                target_fn_n=185.0,
                max_ticks=95,
            )
        if not ok_l:
            return False, q_l, open_l

        # Filter out early waypoints behind the clamped column to avoid wrong-side clip lock,
        # while always preserving the high shoulder-side -X spear finish tail (wp_i >= 3).
        p_tk0, r_tk0 = self._tank_pose()
        _, _, yaw0_s2, _ = self.env.get_tank_pose_se2()
        col_loc_y = float((r_tk0.T @ (p_raw - p_tk0))[1])
        base_pos_s2, _, _, _ = self.env.get_base_frame()
        is_cooled_ep = getattr(task, "episode_thermal_state", "warm") == "cooled"
        # On warm West-corner clamps (col <= 9, right beside tank_body_hull_2), pull West-South-Up
        # (y=-0.44 stays >= col_loc_y - 0.04 so it is never dropped by the wrong-side filter) so
        # L_base_cam_bracket_col moves outward clear of hull_2 without disturbing col 10.
        wps_src = list(wps_l)
        if (not is_cooled_ep) and col <= 9 and len(wps_src) >= 3:
            wps_src[0] = (
                np.array([-0.326, -0.44, 0.35], dtype=np.float64),
                wps_src[0][1],
                wps_src[0][2],
                wps_src[0][3],
            )
            wps_src[1] = (
                np.array([-0.315, -0.37, 0.48], dtype=np.float64),
                wps_src[1][1],
                wps_src[1][2],
                wps_src[1][3],
            )
            wps_src[2] = (
                np.array([-0.32, -0.26, 0.57], dtype=np.float64),
                wps_src[2][1],
                wps_src[2][2],
                wps_src[2][3],
            )
        eff_wps = [
            w
            for idx, w in enumerate(wps_src)
            if idx >= 3 or float(w[0][1]) >= col_loc_y - 0.04
        ] or wps_src
        curl_deg_s2 = 30.0 if is_cooled_ep else self.cfg.stage2_post_clip_curl_deg
        rot_l_curl = human_forehand_clamp_orientation(
            "L",
            inw_xy,
            u_up,
            pitch_into_sheet_rad=-math.radians(curl_deg_s2),
            robot_fwd=u_fwd,
            robot_left=u_left,
        )

        pin_ticks = 0
        r_repositioned = False
        q_r_unpinned: np.ndarray | None = None
        prev_tilt_s2 = 0.0
        prev_intact_s2 = int(self.env.get_seam_state("neg_y")["intact"])
        snag_ticks = 0
        unhook_phase = 0  # 0=off, 1=slacken-out South-Down, 2=lift-over West-Up
        unhook_rem = 0
        unhook_total = 0
        unhook_cooldown = 0
        for wp_i, (wp_l, v_nom, fs, fc) in enumerate(eff_wps):
            lost_ticks = 0
            wp_budget = 240 if (is_cooled_ep and wp_i <= 2) else 180
            for _ in range(wp_budget):
                sm = self.env.get_seam_state("neg_y")
                if int(sm["intact"]) == 0:
                    break
                p_tcp, r_tcp = self.env.get_site_pose(self.env.tcp_site_id["L"])
                p_tk_live, r_tk_live = self._tank_pose()
                _, _, yaw_s2, tilt = self.env.get_tank_pose_se2()
                dyaw_s2 = math.atan2(
                    math.sin(yaw_s2 - yaw0_s2), math.cos(yaw_s2 - yaw0_s2)
                )
                dyaw_s2_c = float(
                    np.clip(dyaw_s2, -math.radians(6.0), math.radians(6.0))
                )
                d_ex2 = dyaw_s2_c - dyaw_s2
                if abs(d_ex2) > 1e-6:
                    c2, s2 = math.cos(d_ex2), math.sin(d_ex2)
                    r_eff_s2 = (
                        np.array([[c2, -s2, 0.0], [s2, c2, 0.0], [0.0, 0.0, 1.0]])
                        @ r_tk_live
                    )
                else:
                    r_eff_s2 = r_tk_live
                clips_done = int(task.metrics.clips_broken) >= 3
                is_cooled_s2 = (
                    getattr(task, "episode_thermal_state", "warm") == "cooled"
                )
                p_tgt = p_tk_live + r_eff_s2 @ wp_l
                p_tgt[0] = max(float(p_tgt[0]), float(base_pos_s2[0]) - 0.64)
                p_tgt[1] = max(
                    float(p_tgt[1]),
                    float(base_pos_s2[1])
                    + ((0.45 if is_cooled_s2 else 0.41) if clips_done else 0.32),
                )
                err = p_tgt - p_tcp
                dist = float(np.linalg.norm(err))
                if dist < 0.025:
                    break

                fw, _ = _ext_wrench_world(self.env, "L")
                fm = float(np.linalg.norm(fw))
                tfn_r = float(task._filtered_tank_fn.get("R", 0.0))
                jaw_now = self.env.get_jaw_straddle("L", "neg_y")
                if wp_i >= 1 and (not jaw_now["straddled"]) and fm < 4.0:
                    lost_ticks += 1
                    if lost_ticks >= 18:
                        break
                else:
                    lost_ticks = 0

                # On cooled episodes, detect post-clip ribbon pinning under R_pad (flex sheet
                # trapped between R_pad and dome blocks direct tank contact while clamping the
                # ribbon with >12 N) and reposition R onto the cleared center-right dome so L
                # snaps w03..w00 without dragging an unbraced tank.
                if (
                    is_cooled_s2
                    and clips_done
                    and self.brace.active
                    and (not r_repositioned)
                    and int(sm["intact"]) <= 4
                    and tfn_r < 3.0
                    and tilt < 1.5
                ):
                    fr_w, _ = _ext_wrench_world(self.env, "R")
                    if float(np.linalg.norm(fr_w)) > 12.0:
                        pin_ticks += 1
                    else:
                        pin_ticks = 0
                else:
                    pin_ticks = 0
                if pin_ticks >= 8 and self.brace.active and (not r_repositioned):
                    r_repositioned = True
                    pin_ticks = 0
                    # Slacken L tension below 10 N while R still holds the tank flat so releasing
                    # R never lets L's stored upward spring flip the unbraced tank.
                    for _ in range(18):
                        fw_sl, _ = _ext_wrench_world(self.env, "L")
                        fm_sl = float(np.linalg.norm(fw_sl))
                        if fm_sl < 10.0:
                            break
                        v_sl = -0.14 * (fw_sl / max(fm_sl, 1.0))
                        q_l = self.ik.step_differential_ik(
                            "L",
                            v_sl,
                            None,
                            site_kind="tcp",
                            dt=0.02,
                            max_dq_rad=0.045,
                            check_clearance=True,
                            allow_tank_contact=True,
                            q_cur=q_l,
                            rot_weight=0.10,
                            safe_margin=0.015,
                        )
                        self.env.command_arm("L", q_l)
                        self.env.command_gripper("L", open_l)
                        brace_hold(fm=None, fw=None, f_ov=24.0)
                        step_cb(SkillPhase.SEAM_PEEL)
                    self.brace.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    self.brace.release(step_cb, hold_other_arm_q=q_l)
                    self.brace.snap_shed_n = 2.0
                    self.brace.snap_shed_ticks = 1
                    self.brace.engage(
                        "R",
                        "neg_y",
                        self.env.data.xpos[task.tank_body].copy(),
                        26.0,
                        step_cb,
                        hold_other_arm_q=q_l,
                        target_local_xy=(0.04, -0.26),
                        press_mode="flat_pad",
                        jaw_lift_rad=0.0
                        if is_cooled_s2
                        else self.cfg.stage2_brace_jaw_lift_rad,
                        forward_hint=_normalize(0.94 * u_fwd + 0.30 * u_left),
                    )
                    if not self.brace.active:
                        q_r_unpinned = self.env.get_arm_qpos("R").copy()
                        self.brace.q_cmd = q_r_unpinned.copy()
                        self.brace.grip_open_frac = 0.0
                # After all 3 clips break, cap L pull gently (40/48 warm; on cooled, keep 55/66 N
                # when R_pad is solidly on the dome so stiff -X spear welds w03..w00 snap cleanly,
                # and drop to 48/58 N if tfn_r < 8 N indicates ribbon pinning under R_pad).
                if clips_done:
                    if is_cooled_s2:
                        fs_eff = 55.0 if tfn_r >= 8.0 else 48.0
                        fc_eff = 66.0 if tfn_r >= 8.0 else 58.0
                    else:
                        fs_eff = 44.0
                        fc_eff = 52.0
                else:
                    fs_eff = fs
                    fc_eff = fc
                if fm < fs_eff:
                    v_sc = 1.0
                elif fm < fc_eff:
                    v_sc = max(0.24, 1.0 - (fm - fs_eff) / max(fc_eff - fs_eff, 1.0))
                else:
                    v_sc = -0.12

                if clips_done:
                    s2_t_hold = 1.55 if is_cooled_s2 else 1.35
                    s2_t_thr = 1.05 if is_cooled_s2 else 0.95
                    s2_t_yield = 1.85 if is_cooled_s2 else 1.60
                else:
                    s2_t_hold = 1.85 if is_cooled_s2 else 1.40
                    s2_t_thr = 1.15 if is_cooled_s2 else 0.95
                    s2_t_yield = 2.12 if is_cooled_s2 else 1.65
                if tilt > s2_t_hold or tfn_r > 44.0:
                    v_sc = min(v_sc, 0.0)
                elif tilt > s2_t_thr or tfn_r > 40.0:
                    v_sc = min(v_sc, 0.35 if is_cooled_s2 else 0.30)
                # Pause L briefly if R brace preload sags deeply (<25 N) while tank tilt is
                # elevated (>1.35 deg cooled to avoid flat-run deadlocks; >0.75 deg warm so R_pad
                # rebuilds full contact after intermediate seam breaks).
                sag_tilt_thr = 1.35 if is_cooled_s2 else 0.75
                if (
                    (not clips_done)
                    and tfn_r < 25.0
                    and tilt > sag_tilt_thr
                    and fm > 18.0
                ):
                    v_sc = min(v_sc, 0.0)

                # Detect post-clip detached tail hooked under the front table lip: pulling North
                # (+u_fwd) against an under-table snag stalls seam progress with sustained positive
                # f_fwd at high total force. Phase 1 slackens South-Down to drop under-table normal
                # friction and pull the tail clear past the front edge; phase 2 lifts West-Up over
                # the table top before resuming the -X spear peel.
                intact_cur = int(sm["intact"])
                if intact_cur < prev_intact_s2:
                    snag_ticks = 0
                prev_intact_s2 = intact_cur
                f_fwd = float(np.dot(fw, u_fwd))
                if clips_done and intact_cur > 0:
                    if unhook_phase == 1:
                        unhook_rem -= 1
                        if (f_fwd < 2.0 and fm < 18.0) or unhook_rem <= 0:
                            unhook_phase = 2
                            unhook_rem = 24
                            unhook_total += 24
                    elif unhook_phase == 2:
                        unhook_rem -= 1
                        if f_fwd > 12.0 and fm > 36.0 and unhook_total < 110:
                            unhook_phase = 1
                            unhook_rem = 14
                            unhook_total += 14
                        elif unhook_rem <= 0:
                            unhook_phase = 0
                            unhook_cooldown = 20
                    elif unhook_cooldown > 0:
                        unhook_cooldown -= 1
                    elif f_fwd > 10.0 and fm > 36.0 and unhook_total < 120:
                        snag_ticks += 1
                        if snag_ticks >= 8:
                            unhook_phase = 1
                            unhook_rem = 18
                            unhook_total += 18
                            snag_ticks = 0
                    else:
                        snag_ticks = max(0, snag_ticks - 1)
                else:
                    snag_ticks = 0
                    unhook_phase = 0
                    unhook_rem = 0

                if unhook_phase == 1:
                    fwd_clear = float(np.dot(p_tcp - base_pos_s2, u_fwd))
                    south_w = -0.82 if fwd_clear > 0.41 else 0.0
                    down_w = -0.50 if float(p_tcp[2] - th) > 0.24 else 0.0
                    left_w = (
                        0.28 if float(p_tcp[0]) > float(base_pos_s2[0]) - 0.58 else 0.0
                    )
                    u_uh = _normalize(
                        south_w * u_fwd + left_w * u_left + down_w * u_up, -u_fwd
                    )
                    v_cmd = 0.30 * u_uh
                elif unhook_phase == 2:
                    if fm > fc_eff or tilt > s2_t_hold:
                        v_cmd = -0.08 * (fw / max(fm, 1.0))
                    else:
                        fwd_clear = float(np.dot(p_tcp - base_pos_s2, u_fwd))
                        south_w = -0.22 if fwd_clear > 0.43 else 0.0
                        up_w = 0.87 if float(p_tcp[2] - th) < 0.74 else 0.0
                        left_w = (
                            0.45
                            if float(p_tcp[0]) > float(base_pos_s2[0]) - 0.58
                            else 0.0
                        )
                        u_uh = _normalize(
                            south_w * u_fwd + left_w * u_left + up_w * u_up, u_up
                        )
                        v_uh = 0.16 if (fm > fs_eff or tilt > s2_t_thr) else 0.28
                        v_cmd = v_uh * u_uh
                elif v_sc > 0.0:
                    v_cmd = (v_nom * v_sc) * (err / dist)
                elif fm > fc_eff:
                    v_cmd = -0.06 * (fw / max(fm, 1.0))
                elif tilt > s2_t_yield and fm > 15.0:
                    # Unwind virtual impedance spring briskly so nascent tank tips arrest under 2.5 deg.
                    v_cmd = -0.14 * (fw / max(fm, 1.0))
                else:
                    v_cmd = np.zeros(3, dtype=np.float64)

                # Apply optional post-clip wrist curl only when L wrist-roll (q4) has headroom
                # from its +/-2.93 rad limit so orientation tracking never saturates q4 and swings
                # L_jaw eastward into R_jaw.
                q4_curl_lim = (
                    2.45 if self.env.control_mode == ControlMode.MIT_PHASE4 else 2.75
                )
                if (
                    clips_done
                    and unhook_phase == 0
                    and int(sm["intact"]) > 3
                    and float(p_tcp[2] - th) >= 0.36
                    and abs(float(q_l[4])) < q4_curl_lim
                ):
                    w_cmd_l = 1.8 * rotmat_to_rotvec(rot_l_curl @ r_tcp.T)
                else:
                    w_cmd_l = None
                q_l = self.ik.step_differential_ik(
                    "L",
                    v_cmd,
                    w_cmd_l,
                    site_kind="tcp",
                    dt=0.02,
                    max_dq_rad=0.050,
                    check_clearance=True,
                    allow_tank_contact=True,
                    q_cur=q_l,
                    rot_weight=0.18 if w_cmd_l is not None else 0.10,
                    safe_margin=0.015,
                )
                is_mit_s2 = self.env.control_mode == ControlMode.MIT_PHASE4
                # Cap post-clip MIT virtual spring windup (1.00 rad) so L keeps pulling West-Up
                # on stiff cooled -X spear welds instead of winding over the shoulder and inverting
                # vertical tension into horizontal/downward shear on w00.
                if is_mit_s2 and clips_done:
                    q_l_live_aw = self.env.get_arm_qpos("L")
                    dq_aw = q_l - q_l_live_aw
                    dq_aw_n = float(np.linalg.norm(dq_aw))
                    if dq_aw_n > 1.00:
                        q_l = q_l_live_aw + (1.00 / dq_aw_n) * dq_aw
                # PD predictive MIT spring bleed: preserves full quasistatic break tension on flat
                # or slowly creeping pulls while arresting fast dynamic tips (high upward tilt rate
                # or post-clip R_pad air-gap rebound) before rotational inertia carries past 3 deg.
                bleed_thr_s2 = 2.38 if is_cooled_s2 else 2.30
                tilt_rate_s2 = tilt - prev_tilt_s2
                tilt_pred_s2 = tilt + 3.0 * max(tilt_rate_s2, 0.0)
                tilt_falling_fast = (prev_tilt_s2 - tilt) > 0.08
                if not clips_done:
                    nascent_tip = (tilt > bleed_thr_s2 and tilt_rate_s2 >= -0.005) or (
                        is_cooled_s2
                        and tilt > 1.85
                        and tilt_rate_s2 > 0.08
                        and tilt_pred_s2 > 2.38
                    )
                else:
                    nascent_tip = (tilt > 2.25 and tilt_rate_s2 >= -0.005) or (
                        tilt > 1.70 and tilt_rate_s2 > 0.10 and tilt_pred_s2 > 2.30
                    )
                if is_mit_s2 and nascent_tip and fm > 15.0:
                    q_l_live = self.env.get_arm_qpos("L")
                    bleed_k = 0.28 if (tilt > 2.35 or tilt_pred_s2 > 2.65) else 0.22
                    q_l = q_l + bleed_k * (q_l_live - q_l)
                prev_tilt_s2 = tilt
                g_m = float(self.env.read_gripper_open_frac()[0])
                op_floor = 0.01
                if float(jaw_now["total_force_n"]) < 260.0:
                    open_l = max(op_floor, min(open_l - 0.030, g_m - 0.10))

                self.env.command_arm("L", q_l)
                self.env.command_gripper("L", open_l)
                # Keep R brace rock-solid (zero snap_shed) through all 3 clips on cooled so Clip 2
                # never unloads R before Clip 3; once all 3 clips snap, shed preload gently so
                # loss of upward peel tension never rebounds R_pad.
                if clips_done:
                    intact_now = int(sm["intact"])
                    if (not is_cooled_s2) and is_mit_s2 and intact_now <= 2:
                        # Shed 10 N on final 2 warm welds so detachment settling never spikes R_pad.
                        self.brace.snap_shed_n = 10.0
                        self.brace.snap_shed_ticks = 4
                    else:
                        warm_tail_shed = (
                            (not is_cooled_s2) and is_mit_s2 and intact_now <= 5
                        )
                        self.brace.snap_shed_n = (
                            4.0 if (is_cooled_s2 or warm_tail_shed) else 2.0
                        )
                        self.brace.snap_shed_ticks = (
                            2 if (is_cooled_s2 or warm_tail_shed) else 1
                        )
                elif (not is_cooled_s2) and int(task.metrics.clips_broken) >= 2:
                    self.brace.snap_shed_n = 4.0
                    self.brace.snap_shed_ticks = 2
                else:
                    self.brace.snap_shed_n = 0.0
                    self.brace.snap_shed_ticks = 0
                if clips_done:
                    if is_cooled_s2:
                        f_shed: float | None = 28.0
                    else:
                        f_shed = (
                            15.0 if (is_mit_s2 and int(sm["intact"]) <= 5) else 24.0
                        )
                elif (
                    is_mit_s2
                    and tilt_falling_fast
                    and tilt > 0.50
                    and ((not is_cooled_s2) or fm < 18.0)
                ):
                    # Cushion R_pad softly as a tipped tank returns to the table (>4 deg/s)
                    # after grip slip or warm peel drop so landing inertia never exceeds 52 N.
                    f_shed = 18.0
                elif tilt > 1.05:
                    base_f = (
                        self.cfg.stage2_brace_force_cooled_n
                        if is_cooled_s2
                        else self.cfg.stage2_brace_force_warm_n
                    )
                    if is_mit_s2:
                        f_shed = min(39.5, base_f + 4.0 * (tilt - 1.05))
                    else:
                        f_shed = min(43.0, base_f + 6.0 * (tilt - 1.05))
                else:
                    f_shed = None
                if self.brace.active:
                    # In MIT_PHASE4, prioritize normal over tangential shear FF on cooled pre-clip
                    # pulls over 36.5..39.5 N so combined ||F_R|| avoids primitives.py's 40.5 N cliff.
                    if clips_done:
                        fw_s2: np.ndarray | None = None
                    elif is_cooled_s2 and is_mit_s2:
                        f_r_w, _ = _ext_wrench_world(self.env, "R")
                        f_r_mag = float(np.linalg.norm(f_r_w))
                        s2_shear_alpha = float(
                            np.clip(1.0 - (f_r_mag - 37.5) / 3.0, 0.25, 1.0)
                        )
                        fw_s2 = (0.30 * s2_shear_alpha) * fw
                    else:
                        fw_s2 = (0.30 * fw) if is_mit_s2 else fw
                    brace_hold(fm=None, fw=fw_s2, f_ov=f_shed)
                elif q_r_unpinned is not None:
                    self.env.command_arm("R", q_r_unpinned)
                    self.env.command_gripper("R", 0.0)
                step_cb(SkillPhase.SEAM_PEEL if clips_done else SkillPhase.CLIP_POP)

            if int(self.env.get_seam_state("neg_y")["intact"]) == 0:
                break

        # Conditional -X spear finish extension if 1-3 tail seams remain while jaws still straddle.
        sm_tail = self.env.get_seam_state("neg_y")
        if (
            int(task.metrics.clips_broken) >= 3
            and 0 < int(sm_tail["intact"]) <= 3
            and self.env.get_jaw_straddle("L", "neg_y")["straddled"]
        ):
            is_cooled_tail = getattr(task, "episode_thermal_state", "warm") == "cooled"
            tail_wp = np.array([-0.63, -0.34, 0.66], dtype=np.float64)
            for _ in range(95):
                if int(self.env.get_seam_state("neg_y")["intact"]) == 0:
                    break
                p_tcp, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                p_tk_live, r_tk_live = self._tank_pose()
                _, _, _, tilt = self.env.get_tank_pose_se2()
                p_tgt = p_tk_live + r_tk_live @ tail_wp
                p_tgt[0] = max(float(p_tgt[0]), float(base_pos_s2[0]) - 0.68)
                p_tgt[1] = max(
                    float(p_tgt[1]),
                    float(base_pos_s2[1]) + (0.45 if is_cooled_tail else 0.41),
                )
                err = p_tgt - p_tcp
                dist = float(np.linalg.norm(err))
                if dist < 0.018:
                    break
                fw, _ = _ext_wrench_world(self.env, "L")
                fm = float(np.linalg.norm(fw))
                jaw_now = self.env.get_jaw_straddle("L", "neg_y")
                if (not jaw_now["straddled"]) and fm < 4.0:
                    break
                v_sc = (
                    0.0
                    if (tilt > 1.50 or fm > 54.0)
                    else (0.35 if (tilt > 1.00 or fm > 44.0) else 1.0)
                )
                v_cmd = (
                    (0.28 * v_sc) * (err / dist)
                    if v_sc > 0.0
                    else np.zeros(3, dtype=np.float64)
                )
                q_l = self.ik.step_differential_ik(
                    "L",
                    v_cmd,
                    None,
                    site_kind="tcp",
                    dt=0.02,
                    max_dq_rad=0.048,
                    check_clearance=True,
                    allow_tank_contact=True,
                    q_cur=q_l,
                    rot_weight=0.10,
                    safe_margin=0.015,
                )
                if self.env.control_mode == ControlMode.MIT_PHASE4:
                    q_l_live_t = self.env.get_arm_qpos("L")
                    dq_t = q_l - q_l_live_t
                    dq_t_n = float(np.linalg.norm(dq_t))
                    if dq_t_n > 1.00:
                        q_l = q_l_live_t + (1.00 / dq_t_n) * dq_t
                self.env.command_arm("L", q_l)
                self.env.command_gripper("L", open_l)
                if self.brace.active:
                    brace_hold(
                        fm=None, fw=None, f_ov=(24.0 if is_cooled_tail else 18.0)
                    )
                elif q_r_unpinned is not None:
                    self.env.command_arm("R", q_r_unpinned)
                    self.env.command_gripper("R", 0.0)
                step_cb(SkillPhase.SEAM_PEEL)

        return True, q_l, open_l

    def _run_stage2(
        self,
        spec: EpisodeSpec,
        q_l: np.ndarray,
        q_r: np.ndarray,
        step_cb: Callable[[SkillPhase], None],
    ) -> int:
        """Engage Right brace on left dome, peel remaining left flash to 33/33, carry & drop."""
        task = self.env.task
        th = float(self.env.station_spec.table_height_m)
        base_pos, u_fwd, u_left, _ = self.env.get_base_frame()
        is_hard = (spec.thermal_state == "cooled") or (spec.adhesion_level == "heavy")
        spd_scale = (
            float(np.clip(spec.peel_speed_scale, 0.85, 0.98))
            if is_hard
            else float(np.clip(spec.peel_speed_scale, 0.88, 1.02))
        )

        # Transit R high center-right before engage so R clears both the dome and plc_cabinet_body.
        is_cooled = spec.thermal_state == "cooled"
        p_r_hi = np.array(
            [
                float(base_pos[0]) + 0.12,
                float(base_pos[1]) + 0.44,
                th + 0.58,
            ],
            dtype=np.float64,
        )
        _move_cartesian_guarded(
            self.env,
            self.ik,
            "R",
            p_r_hi,
            None,
            "tcp",
            0.0,
            SkillPhase.APPROACH,
            step_cb,
            max_speed_mps=0.36,
            pos_tol_m=0.030,
            max_steps=34,
            allow_tank_contact=False,
            safe_margin=0.020,
            hold_other_arm_q=q_l,
        )

        is_heavy = spec.adhesion_level == "heavy"
        br2_nom = (
            self.cfg.stage2_brace_force_cooled_n
            if is_cooled
            else self.cfg.stage2_brace_force_warm_n
        )
        s2_xy = (
            self.cfg.stage2_brace_xy_local_cooled_heavy
            if (is_cooled and is_heavy)
            else (
                self.cfg.stage2_brace_xy_local_cooled
                if is_cooled
                else self.cfg.stage2_brace_xy_local
            )
        )
        s2_jaw_lift = 0.0 if is_cooled else self.cfg.stage2_brace_jaw_lift_rad
        self.brace.snap_shed_n = 0.0
        self.brace.snap_shed_ticks = 0
        self.brace.engage(
            "R",
            "neg_y",
            self.env.data.xpos[task.tank_body].copy(),
            br2_nom,
            step_cb,
            hold_other_arm_q=q_l,
            target_local_xy=s2_xy,
            press_mode="flat_pad",
            jaw_lift_rad=s2_jaw_lift,
            forward_hint=_normalize(0.94 * u_fwd + 0.30 * u_left),
        )
        br2_hold = self._make_brace_hold(
            "R", br2_nom, self.cfg.stage2_brace_bleed_thresh_n
        )

        is_pos = self.env.control_mode == ControlMode.POSITION_FF
        v_s2 = (
            0.25
            if is_pos
            else (
                self.cfg.stage2_peel_speed_cooled_mps
                if is_hard
                else self.cfg.stage2_peel_speed_warm_mps
            )
        ) * spd_scale
        fs2 = (
            63.0
            if (is_cooled and is_heavy)
            else (60.0 if is_cooled else (47.0 if is_heavy else 42.0))
        )
        fc2 = (
            71.0
            if (is_cooled and is_heavy)
            else (68.0 if is_cooled else (56.0 if is_heavy else 53.0))
        )

        # Proven Clip 2/3 arc (wp 0..2) into pure West-High -X spear finish (wp 3..8) keeping
        # >55 deg peel angle on w02..w00 while staying >=41-45 cm clear of torso_link.
        if is_cooled:
            # 50-55 deg South-Up (-Y/+Z) clip arc keeps outward peel angle >50 deg (no wrong-side
            # lock) while -F_y at z=+14 cm opposes +F_z tipping torque on cooled 58 N clips.
            s2_wps = (
                (
                    np.array([-0.26, -0.51, 0.30], dtype=np.float64),
                    0.74 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.28, -0.39, 0.46], dtype=np.float64),
                    0.88 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.32, -0.26, 0.57], dtype=np.float64),
                    1.00 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.38, -0.16, 0.65], dtype=np.float64),
                    1.00 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.45, -0.16, 0.70], dtype=np.float64),
                    0.95 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.50, -0.22, 0.75], dtype=np.float64),
                    0.90 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.55, -0.25, 0.78], dtype=np.float64),
                    0.85 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.58, -0.27, 0.74], dtype=np.float64),
                    0.85 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.58, -0.31, 0.72], dtype=np.float64),
                    0.85 * v_s2,
                    fs2,
                    fc2,
                ),
            )
        else:
            s2_wps = (
                (
                    np.array([-0.26, -0.44, 0.36], dtype=np.float64),
                    0.80 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.28, -0.34, 0.50], dtype=np.float64),
                    0.90 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.32, -0.24, 0.58], dtype=np.float64),
                    1.00 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.38, -0.16, 0.65], dtype=np.float64),
                    1.00 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.45, -0.16, 0.70], dtype=np.float64),
                    0.95 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.50, -0.22, 0.75], dtype=np.float64),
                    0.90 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.55, -0.25, 0.78], dtype=np.float64),
                    0.85 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.58, -0.27, 0.77], dtype=np.float64),
                    0.85 * v_s2,
                    fs2,
                    fc2,
                ),
                (
                    np.array([-0.58, -0.31, 0.76], dtype=np.float64),
                    0.85 * v_s2,
                    fs2,
                    fc2,
                ),
            )

        ac_s2 = list(self.env.get_seam_state("neg_y")["active_cols"])
        tried_cols: set[int] = set()
        col_pick = self._select_stage2_col(ac_s2, exclude=tried_cols)
        tried_cols.add(col_pick)
        ok_l, q_l, open_l = self._stage2_clamp_and_peel(
            col_pick, s2_wps, br2_hold, step_cb
        )

        # Closed-loop adaptive follow-through regrasp if any -X spear seams remain intact.
        regrasps = 0
        while (
            regrasps < self.cfg.stage2_max_regrasps
            and int(self.env.get_seam_state("neg_y")["intact"]) > 0
        ):
            ac_rem = list(self.env.get_seam_state("neg_y")["active_cols"])
            if not ac_rem:
                break
            regrasps += 1
            # Slacken residual elastic ribbon tension before opening jaws so serrated ribs never
            # stay wedged on a taut cooled lip during regrasp lift.
            for _ in range(16):
                fw_rg, _ = _ext_wrench_world(self.env, "L")
                fm_rg = float(np.linalg.norm(fw_rg))
                if fm_rg < 10.0:
                    break
                v_rg = -0.14 * (fw_rg / max(fm_rg, 1.0))
                q_l = self.ik.step_differential_ik(
                    "L",
                    v_rg,
                    None,
                    site_kind="tcp",
                    dt=0.02,
                    max_dq_rad=0.045,
                    check_clearance=True,
                    allow_tank_contact=True,
                    q_cur=q_l,
                    rot_weight=0.10,
                    safe_margin=0.015,
                )
                self.env.command_arm("L", q_l)
                self.env.command_gripper("L", open_l)
                br2_hold(f_ov=28.0)
                step_cb(SkillPhase.REGRASP)
            open_l = self._open_jaws_smooth(
                "L",
                q_l,
                open_l,
                br2_hold,
                step_cb,
                phase=SkillPhase.REGRASP,
                brace_f_ov=26.0,
                max_ticks=22,
            )
            # Lift L cleanly above the table before re-approaching a new column.
            p_l_rg, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
            p_l_rg_up = np.array(
                [
                    float(p_l_rg[0]),
                    float(p_l_rg[1]),
                    max(float(p_l_rg[2]) + 0.16, th + 0.44),
                ],
                dtype=np.float64,
            )
            q_l = _move_cartesian_guarded(
                self.env,
                self.ik,
                "L",
                p_l_rg_up,
                None,
                "tcp",
                1.0,
                SkillPhase.REGRASP,
                step_cb,
                max_speed_mps=0.30,
                pos_tol_m=0.025,
                max_steps=30,
                allow_tank_contact=False,
                safe_margin=0.018,
                brace_hold_cb=lambda: br2_hold(f_ov=26.0),
            )
            # Re-seat R brace onto the flat dome plateau if it drifted South/East during prior pull.
            if self.brace.active:
                p_r_chk, _ = self.env.get_site_pose(self.env.pad_site_id["R"])
                p_tk_rg, r_tk_rg = self._tank_pose()
                p_r_loc = r_tk_rg.T @ (p_r_chk - p_tk_rg)
                tfn_rg = float(task._filtered_tank_fn.get("R", 0.0))
                if (
                    float(p_r_loc[1]) < -0.310
                    or float(p_r_loc[0]) > -0.075
                    or tfn_rg < 24.0
                ):
                    self.brace.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    self.brace.release(step_cb, hold_other_arm_q=q_l)
                    self.brace.snap_shed_n = 0.0
                    self.brace.snap_shed_ticks = 0
                    self.brace.engage(
                        "R",
                        "neg_y",
                        self.env.data.xpos[task.tank_body].copy(),
                        br2_nom,
                        step_cb,
                        hold_other_arm_q=q_l,
                        target_local_xy=s2_xy,
                        press_mode="flat_pad",
                        jaw_lift_rad=s2_jaw_lift,
                        forward_hint=_normalize(0.94 * u_fwd + 0.30 * u_left),
                    )
            ac_rem = list(self.env.get_seam_state("neg_y")["active_cols"])
            if not ac_rem:
                break
            rcol = self._select_stage2_col(ac_rem, exclude=tried_cols)
            tried_cols.add(rcol)
            s2_rem_wps = (
                s2_wps
                if int(task.metrics.clips_broken) < 3
                else (
                    (
                        np.array([-0.38, -0.24, 0.56], dtype=np.float64),
                        0.85 * v_s2,
                        fs2,
                        fc2,
                    ),
                    (
                        np.array([-0.48, -0.30, 0.68], dtype=np.float64),
                        0.95 * v_s2,
                        fs2,
                        fc2,
                    ),
                    (
                        np.array([-0.54, -0.34, 0.74], dtype=np.float64),
                        0.90 * v_s2,
                        fs2,
                        fc2,
                    ),
                )
            )
            ok_l, q_l, open_l = self._stage2_clamp_and_peel(
                rcol, s2_rem_wps, br2_hold, step_cb
            )
            if not ok_l and len(tried_cols) >= len(ac_rem):
                break

        # Once fully detached (0 intact welds), lift L gently while R still holds the tank flat
        # so any residual tank-tack adhesion separates cleanly without tipping, then release R.
        fully_detached = int(self.env.get_seam_state("neg_y")["intact"]) == 0
        q_r_hold: np.ndarray | None = None
        if fully_detached:
            if self.brace.active:
                p_l_det, r_l_det = self.env.get_site_pose(self.env.tcp_site_id["L"])
                # Early low detachments (<0.55 m above table) lift decisively straight up while
                # staying South of the tank hull; if a flexible warm skirt detached right beside
                # the tank's -X sidewall (tank-local x > -0.36, y > -0.40), also step outward
                # West-South so the drooping skirt clears tank_body_hull_0_geom before dynamic
                # contact enables (stiff cooled ribbons lift purely West-Up to avoid dragging
                # their horizontal East tail back across the dome).
                low_det = (float(p_l_det[2]) - th) < 0.55
                p_tk_det, r_tk_det = self._tank_pose()
                p_l_det_loc = r_tk_det.T @ (p_l_det - p_tk_det)
                beside_sidewall = (
                    (not is_cooled)
                    and low_det
                    and float(p_l_det_loc[0]) > -0.36
                    and float(p_l_det_loc[1]) > -0.40
                )
                p_l_clr = np.array(
                    [
                        max(
                            float(p_l_det[0]) - (0.10 if beside_sidewall else 0.05),
                            float(base_pos[0]) - 0.62,
                        ),
                        max(
                            float(p_l_det[1]) - (0.06 if beside_sidewall else 0.0),
                            float(base_pos[1]) + (0.41 if low_det else 0.48),
                        ),
                        min(
                            max(float(p_l_det[2]) + 0.22, th + 0.60)
                            if low_det
                            else float(p_l_det[2]) + 0.07,
                            th + 0.74,
                        ),
                    ],
                    dtype=np.float64,
                )
                q_l = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    "L",
                    p_l_clr,
                    None if low_det else r_l_det,
                    "tcp",
                    open_l,
                    SkillPhase.CARRY_DROP,
                    step_cb,
                    max_speed_mps=0.42 if low_det else 0.22,
                    pos_tol_m=0.020,
                    max_steps=32 if low_det else 14,
                    allow_tank_contact=False,
                    safe_margin=0.018,
                    brace_hold_cb=lambda: br2_hold(f_ov=10.0 if low_det else 8.0),
                )
                for _ in range(3):
                    self.env.command_arm("L", q_l)
                    self.env.command_gripper("L", open_l)
                    br2_hold(f_ov=10.0 if low_det else 8.0)
                    step_cb(SkillPhase.CARRY_DROP)
                self.brace.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                self.brace.release(step_cb, hold_other_arm_q=q_l)
            p_r_rel, r_r_rel = self.env.get_site_pose(self.env.tcp_site_id["R"])
            p_r_park = np.array(
                [
                    float(p_r_rel[0]),
                    float(p_r_rel[1]),
                    max(float(p_r_rel[2]) + 0.14, th + 0.62),
                ],
                dtype=np.float64,
            )
            q_r_hold = _move_cartesian_guarded(
                self.env,
                self.ik,
                "R",
                p_r_park,
                r_r_rel,
                "tcp",
                0.0,
                SkillPhase.CARRY_DROP,
                step_cb,
                max_speed_mps=0.38,
                pos_tol_m=0.025,
                max_steps=18,
                allow_tank_contact=False,
                safe_margin=0.020,
                hold_other_arm_q=q_l,
            )

        p_cur_l, r_cur_l = self.env.get_site_pose(self.env.tcp_site_id["L"])
        already_west_hi = (
            float(p_cur_l[0]) <= float(base_pos[0]) - 0.38
            and float(p_cur_l[2]) >= th + 0.60
        )
        out_left = 0.04 if already_west_hi else self.cfg.carry_out_left_m
        lift_z = 0.02 if already_west_hi else self.cfg.carry_lift_z_m
        p_carry = (
            p_cur_l + out_left * u_left + np.array([0.0, 0.0, lift_z], dtype=np.float64)
        )
        p_carry[0] = max(float(p_carry[0]), float(base_pos[0]) - 0.62)
        p_carry[1] = max(float(p_carry[1]), float(base_pos[1]) + 0.48)
        p_carry[2] = min(float(p_carry[2]), th + 0.72)
        f_carry = 24.0 if is_pos else 20.0
        q_l = _move_cartesian_guarded(
            self.env,
            self.ik,
            "L",
            p_carry,
            r_cur_l,
            "tcp",
            open_l,
            SkillPhase.CARRY_DROP,
            step_cb,
            max_speed_mps=0.22,
            pos_tol_m=0.025,
            max_steps=26,
            allow_tank_contact=False,
            safe_margin=0.016,
            hold_other_arm_q=q_r_hold,
            brace_hold_cb=(
                None if fully_detached else (lambda: br2_hold(f_ov=f_carry))
            ),
        )
        if fully_detached:
            cur_op = float(open_l)
            for _ in range(24):
                cur_op = min(1.0, cur_op + 0.16)
                self.env.command_arm("L", q_l)
                self.env.command_gripper("L", cur_op)
                if q_r_hold is not None:
                    self.env.command_arm("R", q_r_hold)
                step_cb(SkillPhase.CARRY_DROP)
                if float(self.env.read_gripper_open_frac()[0]) >= 0.90:
                    break
        else:
            if self.brace.active:
                self._open_jaws_smooth(
                    "L",
                    q_l,
                    open_l,
                    br2_hold,
                    step_cb,
                    phase=SkillPhase.CARRY_DROP,
                    brace_f_ov=f_carry,
                    max_ticks=24,
                )
                self.brace.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                self.brace.release(step_cb, hold_other_arm_q=q_l)
            else:
                q_r_cur = self.env.get_arm_qpos("R").copy()
                cur_op = float(open_l)
                for _ in range(24):
                    cur_op = min(1.0, cur_op + 0.16)
                    self.env.command_arm("L", q_l)
                    self.env.command_gripper("L", cur_op)
                    self.env.command_arm("R", q_r_cur)
                    step_cb(SkillPhase.CARRY_DROP)
                    if float(self.env.read_gripper_open_frac()[0]) >= 0.90:
                        break
        return regrasps

    def _quantize_commands_f32(self) -> None:
        """Snap queued arm/gripper commands to CompactPhysicsTape float32 precision."""
        for side in ("L", "R"):
            q_f32 = np.asarray(self.env._q_cmd[side], dtype=np.float32).astype(
                np.float64
            )
            self.env.command_arm(side, q_f32)
            self.env.command_gripper(
                side, float(np.float32(self.env._grip_cmd_frac[side]))
            )

    def _wrap_f32_step_cb(
        self,
        step_cb: Callable[[SkillPhase], None],
    ) -> Callable[[SkillPhase], None]:
        """Wrap ``step_cb`` so every rollout tick executes exact float32 VLA tape commands."""

        def _wrapped(phase: SkillPhase) -> None:
            self._quantize_commands_f32()
            step_cb(phase)

        return _wrapped

    # ------------------------------------------------------------------ public entry points
    def run_episode(
        self,
        spec: EpisodeSpec,
        capture_branch_snapshot: bool = False,
    ) -> RolloutResult:
        """Reset environment to ``spec`` and run the two-stage long-flash episode."""
        prev_vel_ff = bool(getattr(self.env, "use_vel_ff", False))
        if hasattr(self.env, "set_use_vel_ff"):
            self.env.set_use_vel_ff(True)
        try:
            self.env.reset_episode(spec)
            init_qpos = self.env.data.qpos.copy()
            init_qvel = self.env.data.qvel.copy()
            init_eq_active = self.env.data.eq_active.astype(np.uint8).copy()
            steps: list[dict[str, Any]] = []

            def step_cb(phase: SkillPhase) -> None:
                self._quantize_commands_f32()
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
        finally:
            if hasattr(self.env, "set_use_vel_ff"):
                self.env.set_use_vel_ff(prev_vel_ff)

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
        step_cb = self._wrap_f32_step_cb(step_cb)
        # Preserve consistent use_vel_ff across the whole tape when continuing a non-empty prefix.
        toggle_vel_ff = (len(steps) == 0) and hasattr(self.env, "set_use_vel_ff")
        prev_vel_ff = bool(getattr(self.env, "use_vel_ff", False))
        if toggle_vel_ff:
            self.env.set_use_vel_ff(True)
        try:
            self.brace = CoupledImpedanceBrace(self.env, self.ik)
            branch_snapshot: dict[str, Any] | None = None

            if untuck_first:
                _untuck_arms_to_ready(self.env, self.ik, step_cb)

            _, u_fwd, u_left, _ = self.env.get_base_frame()
            is_hard = (spec.thermal_state == "cooled") or (
                spec.adhesion_level == "heavy"
            )
            br1_nom = float(
                np.clip(
                    max(
                        spec.brace_force_target_n,
                        self.cfg.stage1_brace_force_cooled_n
                        if is_hard
                        else self.cfg.stage1_brace_force_warm_n,
                    ),
                    34.0,
                    42.0,
                )
            )
            if self.env.control_mode == ControlMode.POSITION_FF:
                br1_nom = min(br1_nom, 38.0)

            s1_xy = (
                self.cfg.stage1_brace_xy_local_cooled
                if spec.thermal_state == "cooled"
                else self.cfg.stage1_brace_xy_local
            )
            s1_fwd = (
                _normalize(0.78 * u_fwd - 0.62 * u_left)
                if spec.thermal_state == "cooled"
                else _normalize(0.83 * u_fwd - 0.56 * u_left)
            )
            self.brace.engage(
                "L",
                "neg_y",
                self.env.data.xpos[self.env.task.tank_body].copy(),
                br1_nom,
                step_cb,
                hold_other_arm_q=self.env.get_arm_qpos("R").copy(),
                target_local_xy=s1_xy,
                press_mode="flat_pad",
                jaw_lift_rad=self.cfg.brace_jaw_lift_rad,
                forward_hint=s1_fwd,
            )
            br1_hold = self._make_brace_hold(
                "L", br1_nom, self.cfg.stage1_brace_bleed_thresh_n
            )

            ok_r, q_r, open_r = self._acquire_stage1_ear_clamp(spec, br1_hold, step_cb)
            if not ok_r:
                self._open_jaws_smooth(
                    "R", q_r, open_r, br1_hold, step_cb, max_ticks=18
                )
                self.brace.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                self.brace.release(step_cb, hold_other_arm_q=q_r)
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
                    "use_vel_ff": bool(getattr(self.env, "use_vel_ff", True)),
                    "peel_arm": "R",
                    "brace_arm": "L",
                    "flash_side": "neg_y",
                    "from_end": "pos_x",
                    "q_peel": q_r.copy(),
                    "open_frac": float(open_r),
                    "br1_nom": float(br1_nom),
                    "brace_state": self.brace.snapshot_controller_state(),
                    "prefix_steps": list(steps),
                    "init_qpos": init_qpos.copy(),
                    "init_qvel": init_qvel.copy(),
                    "init_eq_active": init_eq_active.copy(),
                }

            return self._run_post_stage1_clamp(
                spec=spec,
                q_r=q_r,
                open_r=open_r,
                br1_nom=br1_nom,
                steps=steps,
                step_cb=step_cb,
                init_qpos=init_qpos,
                init_qvel=init_qvel,
                init_eq_active=init_eq_active,
                branch_snapshot=branch_snapshot,
            )
        finally:
            if toggle_vel_ff:
                self.env.set_use_vel_ff(prev_vel_ff)

    def run_from_snapshot(
        self,
        spec: EpisodeSpec,
        snap: dict[str, Any],
    ) -> RolloutResult:
        """Restore a post-Stage-1-clamp snapshot and execute a branched continuation."""
        meta = snap.get("_ctrl_meta") or {}
        prev_vel_ff = bool(getattr(self.env, "use_vel_ff", False))
        target_vel_ff = bool(meta.get("use_vel_ff", True))
        if hasattr(self.env, "set_use_vel_ff"):
            self.env.set_use_vel_ff(target_vel_ff)
        try:
            self.env.restore_state(snap)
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
            q_r = np.asarray(
                meta.get("q_peel", self.env.get_arm_qpos("R")), dtype=np.float64
            ).copy()
            open_r = float(meta.get("open_frac", 0.18))
            br1_nom = float(meta.get("br1_nom", self.cfg.stage1_brace_force_warm_n))
            if "brace_state" in meta:
                self.brace.restore_controller_state(meta["brace_state"])

            def step_cb(phase: SkillPhase) -> None:
                self._quantize_commands_f32()
                steps.append(self.env.step_control(n_substeps=10, phase=phase))

            return self._run_post_stage1_clamp(
                spec=spec,
                q_r=q_r,
                open_r=open_r,
                br1_nom=br1_nom,
                steps=steps,
                step_cb=step_cb,
                init_qpos=init_qpos,
                init_qvel=init_qvel,
                init_eq_active=init_eq_active,
                branch_snapshot=None,
            )
        finally:
            if hasattr(self.env, "set_use_vel_ff"):
                self.env.set_use_vel_ff(prev_vel_ff)

    def _run_post_stage1_clamp(
        self,
        *,
        spec: EpisodeSpec,
        q_r: np.ndarray,
        open_r: float,
        br1_nom: float,
        steps: list[dict[str, Any]],
        step_cb: Callable[[SkillPhase], None],
        init_qpos: np.ndarray,
        init_qvel: np.ndarray,
        init_eq_active: np.ndarray,
        branch_snapshot: dict[str, Any] | None,
    ) -> RolloutResult:
        """Execute Stage-1 peel, clean handoff, and unconditional SE(2)-equivariant Stage 2."""
        br1_hold = self._make_brace_hold(
            "L", br1_nom, self.cfg.stage1_brace_bleed_thresh_n
        )
        q_r, open_r = self._run_stage1_peel(spec, q_r, open_r, br1_hold, step_cb)
        q_l, q_r = self._handoff_stage1_to_stage2(q_r, open_r, br1_hold, step_cb)

        regrasps = 0
        sm_mid = self.env.get_seam_state("neg_y")
        if (
            self.cfg.enable_stage2
            and int(sm_mid["intact"]) > 0
            and sm_mid["active_cols"]
        ):
            regrasps = self._run_stage2(spec, q_l, q_r, step_cb)

        sm_final = self.env.get_seam_state("neg_y")
        failure_reason = ""
        if int(sm_final["broken"]) < 6:
            failure_reason = (
                f"insufficient_long_peel:{sm_final['broken']}/{sm_final['total']}"
            )
        return self._finish(
            spec,
            steps,
            init_qpos,
            init_qvel,
            init_eq_active,
            branch_snapshot,
            regrasps,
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
        metrics["use_vel_ff"] = bool(getattr(self.env, "use_vel_ff", True))
        return RolloutResult(
            spec=spec,
            success=bool(
                (not failure_reason) and metrics.get("safety_envelope_ok", True)
            ),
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
