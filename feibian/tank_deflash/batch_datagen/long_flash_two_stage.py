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

from .config import (
    ControlMode,
    EpisodeSpec,
    RecoveryKind,
    SkillPhase,
    is_point_in_tank_hard_zone,
)
from .env_adapter import CalibratedDeflashEnv
from .ik_solver import (
    SILICONE_BEVEL_OFFSET_IN_TCP,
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
    _format_safety_envelope_failure,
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

    # Unified Stage-1 Left closed-jaw bevel brace inside long_X_B (x=[+0.076,+0.138],
    # y=[-0.406,-0.342]) keeping L clear of torso/head while centering away from y=-0.342.
    stage1_brace_xy_local: tuple[float, float] = (0.118, -0.368)
    stage1_brace_force_n: float = 34.0
    stage1_brace_bleed_thresh_n: float = 35.0
    brace_press_mode: str = "bevel_closed"
    brace_jaw_lift_rad: float = 0.02
    stage2_brace_jaw_lift_rad: float = 0.04

    # Stage-1 Right outward-C2b +X ear north-tip bite in tank-local frame (+3 mm deeper along
    # ear_z_in_local to keep full serrated jaw engagement on cooled ears with -4.9 mm recessed teeth).
    ear_bite_local: tuple[float, float, float] = (0.262, -0.237, 0.078)
    ear_z_in_local: tuple[float, float, float] = (-0.34, 0.91, -0.24)
    ear_roll_deg: float = -5.0
    ear_pry_deg: float = 34.0
    ear_capstan_curl_deg: float = 25.0
    ear_curl_min_z_above_table_m: float = 0.29

    # Stage-1 speed, base-vs-adaptive resistance force ceiling, and tilt envelope.
    ear_flip_speed_mps: float = 0.44
    apron_speed_mps: float = 0.30
    peel_f_soft_ear_base_n: float = 55.0
    peel_f_cap_ear_base_n: float = 65.0
    peel_f_soft_ear_stiff_n: float = 63.0
    peel_f_cap_ear_stiff_n: float = 71.0
    peel_f_soft_base_n: float = 47.0
    peel_f_cap_base_n: float = 58.0
    peel_f_soft_stiff_n: float = 69.0
    peel_f_cap_stiff_n: float = 74.0
    max_tilt_throttle_deg: float = 1.10
    max_tilt_hold_deg: float = 1.55
    max_world_x_m: float = 1.48
    min_world_y_from_base_m: float = 0.38

    # Unified Stage-2 Right closed-jaw bevel brace centered inside left hard boss
    # long_X_A (x=[-0.176,-0.112], y=[-0.306,-0.234]) at -51.0 deg pitch.
    enable_stage2: bool = True
    stage2_brace_xy_local: tuple[float, float] = (-0.139, -0.272)
    stage2_brace_force_n: float = 29.0
    stage2_brace_bleed_thresh_n: float = 36.0
    stage2_peel_speed_mps: float = 0.27
    stage2_peel_speed_stiff_mps: float = 0.25
    stage2_f_soft_base_n: float = 44.0
    stage2_f_cap_base_n: float = 54.0
    stage2_f_soft_stiff_n: float = 61.0
    stage2_f_cap_stiff_n: float = 70.0
    stage2_post_clip_curl_deg: float = 29.0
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
        br1_nom: float,
        brace_hold: Callable[..., float],
        step_cb: Callable[[SkillPhase], None],
    ) -> tuple[np.ndarray, float, float]:
        """Peel ``+X`` ear (8/8) + right front apron + Clip 1 via live F/T feedback.

        Returns ``(q_r, open_r, obs_stiff)`` where ``obs_stiff in [0, 1]`` is the
        post-contact stiffness observed strictly from live Stage-1 wrist F/T force.
        """
        task = self.env.task
        th = float(self.env.station_spec.table_height_m)
        base_pos, _, _, _ = self.env.get_base_frame()
        is_pos = self.env.control_mode == ControlMode.POSITION_FF
        self.brace.snap_shed_n = 8.0
        self.brace.snap_shed_ticks = 3
        spd_scale = float(np.clip(spec.peel_speed_scale, 0.85, 1.00))

        v_ear = max(0.42, self.cfg.ear_flip_speed_mps * spd_scale)
        v_ap = self.cfg.apron_speed_mps * spd_scale
        f_soft_ear_base = self.cfg.peel_f_soft_ear_base_n
        f_cap_ear_base = self.cfg.peel_f_cap_ear_base_n
        f_soft_base = self.cfg.peel_f_soft_base_n
        f_cap_base = self.cfg.peel_f_cap_base_n

        rot_r0_loc = self._ear_rot_local()
        rot_pry_loc = self._ear_pitch_local(self.cfg.ear_pry_deg)
        rot_curl_loc = self._ear_pitch_local(self.cfg.ear_capstan_curl_deg)
        rot_post_clip1_loc = self._ear_pitch_local(6.0)

        # Phase 1a (wp 0): wrist-pry ear north tip col 7 upward with minimal +Y tank drag;
        # Phase 1b (wp 1): briskly unzip ear 8/8; Phase 1c (wp 2..7): South-Up arc with
        # gentle 25 deg capstan curl to pop Clip 1 + unzip past Clip 1.
        w0_target = np.array([0.285, -0.21, 0.205], dtype=np.float64)
        v_w0 = v_ear
        ap_wps = (
            [0.235, -0.46, 0.38],
            [0.235, -0.49, 0.52],
            [0.245, -0.50, 0.63],
            [0.255, -0.49, 0.73],
            [0.275, -0.48, 0.79],
        )
        # Under sustained post-contact clip resistance (live F/T > 40 N without breaking),
        # blend toward a lower 45-50 deg South-Up arc to reduce vertical Fz tipping torque.
        ap_wps_stiff: dict[int, np.ndarray] = {
            2: np.array([0.24, -0.49, 0.36], dtype=np.float64),
            3: np.array([0.20, -0.55, 0.43], dtype=np.float64),
            4: np.array([0.18, -0.58, 0.50], dtype=np.float64),
            5: np.array([0.17, -0.58, 0.61], dtype=np.float64),
            6: np.array([0.17, -0.58, 0.72], dtype=np.float64),
            7: np.array([0.24, -0.52, 0.78], dtype=np.float64),
        }
        wp_max_steps = (160, 160, 140, 150, 150, 160, 140)
        s1_wps = (
            (w0_target, v_w0, True, wp_max_steps[0]),
            (
                np.array([0.30, -0.36, 0.26], dtype=np.float64),
                v_ear,
                True,
                wp_max_steps[1],
            ),
            (np.array(ap_wps[0], dtype=np.float64), v_ap, False, wp_max_steps[2]),
            (np.array(ap_wps[1], dtype=np.float64), v_ap, False, wp_max_steps[3]),
            (
                np.array(ap_wps[2], dtype=np.float64),
                0.90 * v_ap,
                False,
                wp_max_steps[4],
            ),
            (
                np.array(ap_wps[3], dtype=np.float64),
                0.85 * v_ap,
                False,
                wp_max_steps[5],
            ),
            (
                np.array(ap_wps[4], dtype=np.float64),
                0.85 * v_ap,
                False,
                wp_max_steps[6],
            ),
            (np.array([0.24, -0.48, 0.80], dtype=np.float64), 0.80 * v_ap, False, 120),
        )
        # Strictly South-East progressive East-Up ramp after Clip 1 so detached ribbon clears
        # L_wrist_pitch_link across all poses.
        post_clip1_wps = {
            2: (0.295, -0.51, 0.55),
            3: (0.295, -0.51, 0.64),
            4: (0.295, -0.50, 0.72),
            5: (0.295, -0.49, 0.78),
            6: (0.295, -0.49, 0.82),
            7: (0.265, -0.50, 0.80),
        }
        # Track live tank pose with yaw tracking capped at +/-4.5 deg from Stage-1 start.
        _, _, yaw0, _ = self.env.get_tank_pose_se2()
        prev_tilt_s1 = 0.0
        prev_intact_s1 = int(self.env.get_seam_state("neg_y")["intact"])
        stall_ticks_s1 = 0
        resist_s1 = 0.0
        peak_fm_s1 = 0.0
        s1_apron_fms: list[float] = []
        s1_clip1_fms: list[float] = []

        def _s1_obs_stiff() -> float:
            samples = s1_clip1_fms if len(s1_clip1_fms) >= 12 else s1_apron_fms
            if not samples:
                return 0.0
            p90 = float(np.percentile(samples, 90))
            return float(np.clip((p90 - 38.5) / 4.0, 0.0, 1.0))

        for wp_i, (wp_l, v_nom, is_ear_wp, max_st) in enumerate(s1_wps):
            lost_ticks = 0
            for step_i in range(max_st):
                sm = self.env.get_seam_state("neg_y")
                intact_now = int(sm["intact"])
                clip1_done = int(task.metrics.clips_broken) >= 1
                s1_stiff_live = _s1_obs_stiff()
                s1_stop_col = 12
                if (
                    int(sm["ear_broken"]) == 8
                    and sm["active_cols"]
                    and max(sm["active_cols"]) <= s1_stop_col
                    and clip1_done
                ):
                    break
                if wp_i == 0 and int(sm["ear_broken"]) >= 1:
                    break

                fw, _ = _ext_wrench_world(self.env, "R")
                fm = float(np.linalg.norm(fw))
                if wp_i >= 2 and fm > peak_fm_s1:
                    peak_fm_s1 = fm
                if int(sm["ear_broken"]) == 8 and (not clip1_done):
                    s1_apron_fms.append(fm)
                    if sm["active_cols"] and max(sm["active_cols"]) <= 17:
                        s1_clip1_fms.append(fm)

                # Post-contact observable resistance estimator (live F/T force vs seam progress).
                if intact_now < prev_intact_s1:
                    stall_ticks_s1 = 0
                    if fm < 34.0:
                        resist_s1 = max(0.0, resist_s1 - 0.12)
                else:
                    resist_thr = 46.0 if is_ear_wp else 38.0
                    resist_wait = 2
                    if fm >= resist_thr:
                        stall_ticks_s1 += 1
                        if stall_ticks_s1 >= resist_wait:
                            resist_s1 = min(1.0, resist_s1 + 0.14)
                    elif fm < 28.0:
                        stall_ticks_s1 = 0
                        resist_s1 = max(0.0, resist_s1 - 0.04)
                prev_intact_s1 = intact_now

                p_tcp, r_tcp = self.env.get_site_pose(self.env.tcp_site_id["R"])
                p_tk, r_tk = self._tank_pose()
                _, _, yaw_now, tilt = self.env.get_tank_pose_se2()
                tfn_l = float(task._filtered_tank_fn.get("L", 0.0))

                # Keep L brace solid on long_X_B during Stage-1 ear & Clip-1 peel so rapid ear
                # fractures never trigger repeated snap-shed drops (<20 N) that let the tank yaw
                # and drag L off long_X_B; only apply light shed (4 N / 2 ticks) post-Clip-1.
                if (not clip1_done) or int(sm["ear_broken"]) < 8:
                    self.brace.snap_shed_n = 0.0
                    self.brace.snap_shed_ticks = 0
                else:
                    self.brace.snap_shed_n = 4.0
                    self.brace.snap_shed_ticks = 2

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
                    if (not is_pos) and s1_stiff_live >= 0.5:
                        eff_wp[0] = max(float(eff_wp[0]), 0.31)
                        eff_wp[1] = min(float(eff_wp[1]), -0.52)
                elif wp_i >= 2 and (not is_pos) and resist_s1 > 0.0:
                    eff_wp = (1.0 - resist_s1) * eff_wp + resist_s1 * ap_wps_stiff[wp_i]
                if wp_i >= 2:
                    if is_pos and float(q_r[3]) <= -2.42:
                        # Escape R elbow -2.65 rad hard stop on far-SW position-mode poses.
                        eff_wp[0] = max(float(eff_wp[0]), 0.30)
                        eff_wp[1] = max(float(eff_wp[1]), -0.42)
                    elif (not is_pos) and float(q_r[3]) <= -2.54:
                        # Escape R elbow -2.65 rad hard stop on far-SW poses.
                        eff_wp[0] = max(float(eff_wp[0]), 0.24)
                        eff_wp[1] = max(float(eff_wp[1]), -0.52)
                min_y_off = 0.34 - 0.06 * resist_s1
                p_tgt = p_tk + r_eff @ eff_wp
                p_tgt[0] = min(float(p_tgt[0]), self.cfg.max_world_x_m)
                p_tgt[1] = max(float(p_tgt[1]), float(base_pos[1]) + min_y_off)

                err = p_tgt - p_tcp
                dist = float(np.linalg.norm(err))
                if wp_i >= 1 and (
                    dist < 0.024
                    or (
                        resist_s1 > 0.4
                        and wp_i in (2, 3)
                        and step_i >= 45
                        and dist < 0.055
                    )
                ):
                    break
                if (
                    wp_i == 1
                    and int(sm["ear_broken"]) == 8
                    and float(p_tcp[2] - th) >= 0.24
                ):
                    break

                jaw_now = self.env.get_jaw_straddle("R", "neg_y")
                if wp_i >= 2:
                    if (not jaw_now["straddled"]) and fm < 5.0:
                        lost_ticks += 1
                        if lost_ticks >= 12:
                            break
                    else:
                        lost_ticks = 0

                if is_ear_wp:
                    fs = (
                        f_soft_ear_base
                        + (self.cfg.peel_f_soft_ear_stiff_n - f_soft_ear_base)
                        * resist_s1
                    )
                    fc = (
                        f_cap_ear_base
                        + (self.cfg.peel_f_cap_ear_stiff_n - f_cap_ear_base) * resist_s1
                    )
                else:
                    fs = (
                        f_soft_base
                        + (self.cfg.peel_f_soft_stiff_n - f_soft_base) * resist_s1
                    )
                    fc = min(
                        self.cfg.peel_f_cap_stiff_n,
                        f_cap_base
                        + (self.cfg.peel_f_cap_stiff_n - f_cap_base) * resist_s1,
                    )

                tilt_thr = self.cfg.max_tilt_throttle_deg + 0.30 * resist_s1
                tilt_hold = self.cfg.max_tilt_hold_deg + 0.55 * resist_s1

                if fm < fs:
                    v_sc = 1.0
                elif fm < fc:
                    v_sc = max(0.24, 1.0 - (fm - fs) / max(fc - fs, 1.0))
                else:
                    v_sc = -0.12

                if tilt > tilt_hold:
                    v_sc = min(v_sc, 0.0)
                elif tilt > tilt_thr:
                    v_sc = min(v_sc, 0.30 + 0.05 * resist_s1)
                if wp_i >= 2 and fm < 45.0 and float(jaw_now["total_force_n"]) < 140.0:
                    v_sc = min(v_sc, 0.35)
                if wp_i >= 2 and tfn_l < 27.0 and fm > 18.0:
                    v_sc = min(v_sc, 0.06)

                if is_pos and tilt > 1.80 and tilt >= prev_tilt_s1 and fm > 15.0:
                    # Predictive Cartesian unwind in stiff POSITION_FF before Stage-1 tips > 3 deg.
                    v_cmd = -0.18 * (fw / max(fm, 1.0))
                elif v_sc > 0.0 and dist > 0.01:
                    v_cmd = (v_nom * v_sc) * (err / dist)
                elif fm > fc:
                    v_cmd = -0.06 * (fw / max(fm, 1.0))
                elif tilt > (tilt_hold + 0.20) and fm > 15.0:
                    # Unwind along a blend of -fw and -Z so both horizontal and vertical peel
                    # forces drop quickly without walking R North into the flex sheet.
                    u_uw = _normalize(
                        -0.55 * (fw / max(fm, 1.0))
                        + np.array([0.0, 0.0, -0.45], dtype=np.float64)
                    )
                    v_cmd = (0.16 if is_pos else 0.095) * u_uw
                else:
                    v_cmd = np.zeros(3, dtype=np.float64)

                if wp_i == 0:
                    w_cmd = 2.6 * rotmat_to_rotvec((r_eff @ rot_pry_loc) @ r_tcp.T)
                elif wp_i == 1:
                    w_cmd = 1.6 * rotmat_to_rotvec((r_eff @ rot_r0_loc) @ r_tcp.T)
                elif (
                    (not clip1_done)
                    and abs(float(q_r[4])) < 2.72
                    and abs(float(q_r[5])) < 1.54
                    and float(p_tcp[2] - th) >= self.cfg.ear_curl_min_z_above_table_m
                ):
                    w_cmd = 2.0 * rotmat_to_rotvec((r_eff @ rot_curl_loc) @ r_tcp.T)
                elif (
                    clip1_done
                    and wp_i >= 2
                    and float(q_r[3]) > (-2.10 if (is_pos and wp_i >= 3) else -2.02)
                ):
                    # Half-uncurl toward +6 deg when elbow is open (q3 > -2.02 rad)
                    # so R_elbow_yaw_link lifts clear of the swinging ribbon without folding
                    # wrist toward shoulder.
                    w_cmd = 1.5 * rotmat_to_rotvec(
                        (r_eff @ rot_post_clip1_loc) @ r_tcp.T
                    )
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
                        else ((0.010 if is_pos else 0.016) if wp_i == 1 else 0.015)
                    ),
                )
                if tilt > 2.30 and tilt >= prev_tilt_s1 - 0.005 and fm > 15.0:
                    # Emergency rate-gated MIT spring bleed on nascent Stage-1 tips.
                    q_r_live = self.env.get_arm_qpos("R")
                    q_r = q_r + 0.24 * (q_r_live - q_r)
                prev_tilt_s1 = tilt

                g_m = float(self.env.read_gripper_open_frac()[1])
                if float(jaw_now["total_force_n"]) < 280.0:
                    open_r = max(0.015, min(open_r - 0.030, g_m - 0.10))

                self.env.command_arm("R", q_r)
                self.env.command_gripper("R", open_r)
                f1_thr = 0.90
                f1_ov = (
                    min(46.5, br1_nom + 8.0 * (tilt - f1_thr))
                    if tilt > f1_thr
                    else None
                )
                # Prioritized normal-over-tangential force allocation: smoothly taper anti-yaw
                # shear FF over 37.5..40.5 N (down to 0.25) so L preserves normal anti-tipping
                # preload without hitting primitives.py's 40.5 N cliff.
                f_l_w, _ = _ext_wrench_world(self.env, "L")
                f_l_mag = float(np.linalg.norm(f_l_w))
                shear_alpha = float(np.clip(1.0 - (f_l_mag - 37.5) / 3.0, 0.25, 1.0))
                brace_hold(
                    fm=(None if tilt > 1.80 else fm),
                    fw=(0.28 * shear_alpha) * fw,
                    f_ov=f1_ov,
                )
                step_cb(
                    SkillPhase.EAR_PEEL
                    if int(sm["ear_broken"]) < 8
                    else SkillPhase.SEAM_PEEL
                )
                if is_pos and wp_i >= 2:
                    sm_chk = self.env.get_seam_state("neg_y")
                    if (
                        int(sm_chk["ear_broken"]) == 8
                        and sm_chk["active_cols"]
                        and max(sm_chk["active_cols"]) <= 13
                        and int(task.metrics.clips_broken) >= 1
                    ):
                        break

            sm = self.env.get_seam_state("neg_y")
            s1_stop_col = 13 if is_pos else 12
            if (
                int(sm["ear_broken"]) == 8
                and sm["active_cols"]
                and max(sm["active_cols"]) <= s1_stop_col
                and int(task.metrics.clips_broken) >= 1
            ):
                break

        return q_r, open_r, _s1_obs_stiff()

    # ------------------------------------------------------------------ Handoff & Stage 2
    def _handoff_stage1_to_stage2(
        self,
        q_r: np.ndarray,
        open_r: float,
        obs_stiff: float,
        brace_hold: Callable[..., float],
        step_cb: Callable[[SkillPhase], None],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Release Stage-1 peel & brace cleanly and reposition both arms in high air."""
        th = float(self.env.station_spec.table_height_m)
        base_pos, _, _, _ = self.env.get_base_frame()

        # When live F/T shows stored elastic ribbon tension (>10 N) or stiff Stage-1 peel,
        # briefly slacken downward before opening R so a taut ribbon never slingshots into L.
        fw_ho, _ = _ext_wrench_world(self.env, "R")
        taut_ribbon = (obs_stiff >= 0.5) or float(np.linalg.norm(fw_ho)) > 10.0
        if taut_ribbon:
            p_r_sl0, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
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
        self._open_jaws_smooth(
            "R",
            q_r,
            max(float(open_r), 0.30) if taut_ribbon else open_r,
            brace_hold,
            step_cb,
            phase=SkillPhase.RETREAT,
            brace_f_ov=32.0 if taut_ribbon else 26.0,
            max_ticks=18,
            open_done_frac=0.90,
        )
        p_r0, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
        p_r_clr = np.array(
            [
                min(float(p_r0[0]) + 0.02, self.cfg.max_world_x_m),
                float(p_r0[1]),
                min(float(p_r0[2]) + 0.08, th + 0.65),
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
            brace_hold_cb=lambda: brace_hold(f_ov=28.0),
        )
        self.brace.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.brace.release(step_cb, hold_other_arm_q=q_r)

        # Lift L cleanly above the 29 cm tank dome (forward & below head_pitch_link) before traversing West.
        p_l_now, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
        p_l_up = np.array(
            [
                float(p_l_now[0]) - 0.06,
                float(p_l_now[1]) + 0.06,
                min(max(float(p_l_now[2]) + 0.10, th + 0.44), th + 0.49),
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
                max(float(p_r_now[2]), th + 0.66),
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
        obs_stiff: float = 0.0,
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
        p6_10_h = float(vn[6, 10, 2] - th)
        # Purely geometric drooping-lip table-clearance check (no hidden simulator labels):
        # skip col 10 for col 9 when col 10 is an unsupported drooping edge or L_side_palm_pad
        # sits too close to table_top (<24 mm) at the pre-approach pose.
        col10_low_over_table = False
        if (
            10 in avail
            and 9 in avail
            and col10_droop > 0.015
            and p6_10_h < 0.106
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
                (float(det_pre_10["d_table"]) < 0.010 or p6_10_h < 0.105)
                if obs_stiff >= 0.5
                else (
                    float(det_pre_10["d_table"]) < 0.016
                    or p6_10_h < 0.099
                    or (max_ac == 10 and p6_10_h < 0.106)
                )
            )
        col10_is_drooping_edge = (
            10 in avail
            and 9 in avail
            and (
                (
                    obs_stiff < 0.5
                    and self.env.control_mode != ControlMode.POSITION_FF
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
            else (10, 9, 11, 12, 8, 7, 6, 5, 4, 3, 2, 1, 0)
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
        obs_stiff: float,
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
        p_bite[2] = max(float(p_bite[2]), th + 0.098)

        blends = (
            (-0.35, 0.0, 0.25, 0.55, 0.80, 1.40, 2.40)
            if col <= 3
            else (
                (0.25, 0.55, 0.80, 1.40, 2.40)
                if col <= 5
                else ((0.25, 0.55, 0.80) if col <= 9 else (0.0, 0.30, 0.55))
            )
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
        max_bite_err = 0.025 if col <= 2 else 0.018
        if best_ik is None or best_rot is None or best_ik.pos_err_m > max_bite_err:
            return False, self.env.get_arm_qpos("L").copy(), 1.0

        rot_l, ik_b, inw_xy = best_rot, best_ik, best_inw
        is_mit_pre = self.env.control_mode == ControlMode.MIT_PHASE4
        _, det_b, *_ = self.ik.clearance_breakdown(
            ik_b.q, "L", allow_tank_contact=False
        )
        bite_lifted = col >= 10 and float(det_b["d_table"]) < 0.020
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
        # Lift low front-lip pre-approaches against MIT downward overshoot without rising
        # above p6 - 2 mm (so open bottom jaw L_jaw1 always clears under drooping lips).
        low_table_pre = is_mit_pre and col >= 10 and float(p_pre[2]) < th + 0.115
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
        # on front lips, lift p_pre without rising above p6 - 2 mm so bottom jaw stays under lip.
        d_tbl_pre_thr = 0.024 if is_mit_pre else 0.018
        if col >= 10 and float(det_p["d_table"]) < d_tbl_pre_thr:
            p_pre[2] = min(
                float(p_pre[2])
                + ((0.026 if is_mit_pre else 0.020) - float(det_p["d_table"])),
                float(p6[2]) - 0.002,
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
            min_open=0.00,
            target_fn_n=210.0,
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
            p_retry[2] = max(float(p_retry[2]), th + 0.098)
            p_back_adj = p_pre + np.array([0.0, 0.0, dz_adj], dtype=np.float64)
            p_back_adj[2] = max(float(p_back_adj[2]), th + 0.097)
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
                min_open=0.00,
                target_fn_n=210.0,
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
        wps_src = list(wps_l)
        ac_cur_s2 = list(self.env.get_seam_state("neg_y")["active_cols"])
        skip_warm_wp0 = (
            obs_stiff < 0.5 and col <= 9 and bool(ac_cur_s2) and max(ac_cur_s2) <= 10
        )
        stiff_c9_starter = obs_stiff >= 0.5 and col == 9 and len(wps_src) > 1
        if stiff_c9_starter:
            # High South-East-Up starter pull for stiff col=9 (stretches sticky East
            # crack tips without self/tank contact; exits early as soon as a seam breaks).
            wps_src[0] = (
                np.array([-0.14, -0.58, 0.46], dtype=np.float64),
                0.28,
                56.0,
                68.0,
            )
        eff_wps = (
            wps_src[1:]
            if skip_warm_wp0 and len(wps_src) > 1
            else (
                wps_src
                if col >= 8
                else (
                    [
                        w
                        for idx, w in enumerate(wps_src)
                        if idx >= 3 or float(w[0][1]) >= col_loc_y - 0.04
                    ]
                    or wps_src
                )
            )
        )
        rot_l_pre_curl = human_forehand_clamp_orientation(
            "L",
            inw_xy,
            u_up,
            pitch_into_sheet_rad=-math.radians(14.0),
            robot_fwd=u_fwd,
            robot_left=u_left,
        )
        rot_l_curl = human_forehand_clamp_orientation(
            "L",
            inw_xy,
            u_up,
            pitch_into_sheet_rad=-math.radians(self.cfg.stage2_post_clip_curl_deg),
            robot_fwd=u_fwd,
            robot_left=u_left,
        )

        pin_ticks = 0
        r_repositioned = False
        q_r_unpinned: np.ndarray | None = None
        prev_tilt_s2 = 0.0
        prev_fm_s2 = 0.0
        prev_intact_s2 = int(self.env.get_seam_state("neg_y")["intact"])
        intact_at_clamp = prev_intact_s2
        zero_break_ticks_s2 = 0
        prev_clips_s2 = int(task.metrics.clips_broken)
        snag_ticks = 0
        unhook_phase = 0  # 0=off, 1=slacken-out South-Down, 2=lift-over West-Up
        unhook_rem = 0
        unhook_total = 0
        unhook_cooldown = 0
        stall_ticks_s2 = 0
        tilt_stall_ticks_s2 = 0
        resist_s2 = float(np.clip(obs_stiff, 0.0, 1.0))
        peak_fm_s2 = 0.0
        slip_cushion_rem = 0
        clip_cushion_rem = 0
        tilt_deadlock_ticks = 0
        for wp_i, (wp_l, v_nom, fs, fc) in enumerate(eff_wps):
            lost_ticks = 0
            wp_budget = 240 if (obs_stiff >= 0.5 and wp_i <= 2) else 180
            for _ in range(wp_budget):
                sm = self.env.get_seam_state("neg_y")
                intact_cur = int(sm["intact"])
                if intact_cur == 0:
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

                fw, _ = _ext_wrench_world(self.env, "L")
                fm = float(np.linalg.norm(fw))
                if fm > peak_fm_s2:
                    peak_fm_s2 = fm
                tfn_r = float(task._filtered_tank_fn.get("R", 0.0))

                # Post-contact observable resistance estimator: ramps up when seams resist
                # above 43 N (pre-clip) / 41 N (post-clip) for >=4-5 ticks, or remain deadlocked
                # at tilt >= 1.35 deg & fm >= 30 N for >=25 ticks (0.50 s) without breaking.
                seam_just_broke = intact_cur < prev_intact_s2
                if seam_just_broke:
                    if not (
                        clips_done and float(fw[2]) > 0.72 * max(fm, 1.0) and fm > 52.0
                    ):
                        snag_ticks = 0
                    stall_ticks_s2 = 0
                    tilt_stall_ticks_s2 = 0
                    if fm < 32.0:
                        resist_s2 = max(obs_stiff, resist_s2 - 0.08)
                else:
                    r_thr = 41.0 if clips_done else 43.0
                    r_wait = 4 if clips_done else 5
                    r_step = (
                        0.16
                        if (clips_done and peak_fm_s2 >= 50.0)
                        else (0.12 if clips_done else 0.11)
                    )
                    if fm >= r_thr:
                        stall_ticks_s2 += 1
                        if stall_ticks_s2 >= r_wait:
                            resist_s2 = min(1.0, resist_s2 + r_step)
                    elif fm < 26.0:
                        stall_ticks_s2 = 0
                        resist_s2 = max(obs_stiff, resist_s2 - 0.03)
                    if (not clips_done) and fm >= 30.0 and tilt >= 1.35:
                        tilt_stall_ticks_s2 += 1
                        if tilt_stall_ticks_s2 >= 25:
                            resist_s2 = min(1.0, resist_s2 + 0.08)
                    elif fm < 26.0 or clips_done:
                        tilt_stall_ticks_s2 = 0
                prev_intact_s2 = intact_cur

                if stiff_c9_starter and wp_i == 0 and intact_cur < intact_at_clamp:
                    # As soon as the stiff col-9 East starter opens a seam, advance
                    # immediately to the West-South-Up Clip-2/3 peel arc.
                    break

                if skip_warm_wp0 and (not clips_done) and intact_cur == intact_at_clamp:
                    zero_break_ticks_s2 += 1
                else:
                    zero_break_ticks_s2 = 0

                wp_eff = wp_l.copy()
                warm_zero_break = obs_stiff < 0.5 and zero_break_ticks_s2 >= 120
                if warm_zero_break:
                    # Causal zero-break stall escape: when skipping the East starter pull
                    # leaves zero seams broken (sticky weld east of col 9), pull East-South-Up
                    # until the crack opens.
                    wp_eff = np.array([-0.18, -0.52, 0.30], dtype=np.float64)
                elif (
                    int(task.metrics.clips_broken) < 2
                    and obs_stiff < 0.5
                    and wp_i <= 1
                    and resist_s2 > 0.15
                ):
                    # Additional South-Down lean when compliant-prior flash meets a sticky
                    # Clip 2 before it snaps.
                    p_nom_y = float((p_tk_live + r_eff_s2 @ wp_l)[1])
                    if p_nom_y > float(base_pos_s2[1]) + 0.35:
                        lean = (resist_s2 - 0.15) / 0.85
                        wp_eff[1] -= 0.06 * lean
                        wp_eff[2] -= 0.05 * lean
                p_tgt = p_tk_live + r_eff_s2 @ wp_eff
                p_tgt[0] = max(float(p_tgt[0]), float(base_pos_s2[0]) - 0.64)
                p_tgt[1] = max(
                    float(p_tgt[1]),
                    float(base_pos_s2[1])
                    + ((0.41 + 0.04 * resist_s2) if clips_done else 0.32),
                )
                err = p_tgt - p_tcp
                dist = float(np.linalg.norm(err))
                if dist < 0.025:
                    break

                jaw_now = self.env.get_jaw_straddle("L", "neg_y")
                if wp_i >= 1 and (not jaw_now["straddled"]) and fm < 4.0:
                    lost_ticks += 1
                    if lost_ticks >= 18:
                        break
                else:
                    lost_ticks = 0

                # Detect genuine post-clip stiff-ribbon pinning under R_pad (flex sheet trapped
                # between R_pad and dome blocks direct tank contact while clamping >16 N during a
                # stalled high-force pull with >=2 seams left) and reposition R safely via high air.
                fr_w_chk, _ = _ext_wrench_world(self.env, "R")
                f_r_mag_now = float(np.linalg.norm(fr_w_chk))
                if (
                    clips_done
                    and self.brace.active
                    and (not r_repositioned)
                    and 2 <= intact_cur <= 7
                    and tfn_r < 2.5
                    and tilt < 1.2
                    and fm > 34.0
                    and (resist_s2 > 0.40 or peak_fm_s2 >= 52.0)
                    and f_r_mag_now > 16.0
                ):
                    pin_ticks += 1
                else:
                    pin_ticks = 0
                if pin_ticks >= 14 and self.brace.active and (not r_repositioned):
                    r_repositioned = True
                    pin_ticks = 0
                    # Drop MIT pull windup and slacken L tension while holding R frozen (no
                    # downward push through the receding ribbon, preventing dome recontact slam)
                    # and keeping L jaws tightly closed so the ribbon stays straddled.
                    q_l = self.env.get_arm_qpos("L").copy()
                    q_r_freeze = self.env.get_arm_qpos("R").copy()
                    open_l = 0.0
                    self.brace._contact_q = q_r_freeze.copy()
                    self.brace._force_cmd_n = min(self.brace._force_cmd_n, 10.0)
                    for _ in range(36):
                        fw_sl, _ = _ext_wrench_world(self.env, "L")
                        fm_sl = float(np.linalg.norm(fw_sl))
                        jaw_sl = self.env.get_jaw_straddle("L", "neg_y")
                        if fm_sl < 10.0 or float(jaw_sl["total_force_n"]) < 145.0:
                            break
                        u_sl = _normalize(
                            -0.75 * (fw_sl / max(fm_sl, 1.0))
                            + np.array([0.0, 0.0, -0.25], dtype=np.float64),
                            -fw_sl / max(fm_sl, 1.0),
                        )
                        v_sl = 0.28 * u_sl
                        q_l = self.ik.step_differential_ik(
                            "L",
                            v_sl,
                            None,
                            site_kind="tcp",
                            dt=0.02,
                            max_dq_rad=0.070,
                            check_clearance=True,
                            allow_tank_contact=True,
                            q_cur=q_l,
                            rot_weight=0.05,
                            safe_margin=0.004,
                        )
                        self.env.command_arm("L", q_l)
                        self.env.command_gripper("L", open_l)
                        self.env.command_arm("R", q_r_freeze)
                        self.env.command_gripper("R", 0.0)
                        step_cb(SkillPhase.SEAM_PEEL)
                    fw_rel_chk, _ = _ext_wrench_world(self.env, "L")
                    if float(np.linalg.norm(fw_rel_chk)) < 16.0:
                        q_l = self.env.get_arm_qpos("L").copy()
                        # Lift R straight up 3 cm (unconstrained wrist) before release() so
                        # re-enforcing rot_target never pitches the pad heel into the dome.
                        q_r_rel = self.env.get_arm_qpos("R").copy()
                        for _ in range(4):
                            q_r_rel = self.ik.step_differential_ik(
                                "R",
                                np.array([0.0, 0.0, 0.35], dtype=np.float64),
                                None,
                                site_kind="pad",
                                dt=0.02,
                                max_dq_rad=0.055,
                                check_clearance=True,
                                allow_tank_contact=True,
                                q_cur=q_r_rel,
                                rot_weight=0.0,
                                safe_margin=0.004,
                            )
                            self.env.command_arm("R", q_r_rel)
                            self.env.command_gripper("R", 0.0)
                            self.env.command_arm("L", q_l)
                            self.env.command_gripper("L", open_l)
                            step_cb(SkillPhase.RETREAT)
                        self.brace.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                        self.brace.release(step_cb, hold_other_arm_q=q_l)
                        # Lift R high above the draped ribbon before re-engaging on long_X_A hard zone.
                        fwd_re = _normalize(0.81 * u_fwd + 0.58 * u_left)
                        re_xy = self.cfg.stage2_brace_xy_local
                        re_mode = str(self.cfg.brace_press_mode)
                        re_is_bevel = re_mode in ("bevel_closed", "bevel_open")
                        re_site_kind = "tcp" if re_is_bevel else "pad"
                        re_grip = 1.0 if re_mode == "bevel_open" else 0.0
                        hit_re = self.env.raycast_tank_surface_local(
                            re_xy[0], re_xy[1], normal_out=True
                        )
                        if hit_re is not None:
                            p_surf_re, n_surf_re = hit_re
                            if re_is_bevel:
                                rot_re = self.ik.bevel_brace_orientation(
                                    n_surf_re, "R", forward_hint=fwd_re
                                )
                                p_tgt_re = (
                                    p_surf_re - rot_re @ SILICONE_BEVEL_OFFSET_IN_TCP
                                )
                                p_r_rel_now, _ = self.env.get_site_pose(
                                    self.env.tcp_site_id["R"]
                                )
                            else:
                                rot_re = self.ik.pad_brace_orientation(
                                    n_surf_re,
                                    "R",
                                    forward_hint=fwd_re,
                                    jaw_lift_rad=0.0,
                                )
                                p_tgt_re = p_surf_re
                                p_r_rel_now, _ = self.env.get_site_pose(
                                    self.env.pad_site_id["R"]
                                )
                            z_clr_re = max(float(p_tgt_re[2]) + 0.24, th + 0.56)
                            p_r_up_re = np.array(
                                [
                                    float(p_r_rel_now[0]),
                                    float(p_r_rel_now[1]),
                                    max(float(p_r_rel_now[2]) + 0.14, z_clr_re),
                                ],
                                dtype=np.float64,
                            )
                            _move_cartesian_guarded(
                                self.env,
                                self.ik,
                                "R",
                                p_r_up_re,
                                rot_re,
                                re_site_kind,
                                re_grip,
                                SkillPhase.RETREAT,
                                step_cb,
                                max_speed_mps=0.38,
                                pos_tol_m=0.020,
                                rot_tol_rad=0.18,
                                max_steps=18,
                                allow_tank_contact=False,
                                safe_margin=0.016,
                                hold_other_arm_q=q_l,
                            )
                            p_hov_re = np.array(
                                [
                                    float(p_tgt_re[0]),
                                    float(p_tgt_re[1]),
                                    z_clr_re,
                                ],
                                dtype=np.float64,
                            )
                            _move_cartesian_guarded(
                                self.env,
                                self.ik,
                                "R",
                                p_hov_re,
                                rot_re,
                                re_site_kind,
                                re_grip,
                                SkillPhase.APPROACH,
                                step_cb,
                                max_speed_mps=0.38,
                                pos_tol_m=0.015,
                                rot_tol_rad=0.12,
                                max_steps=24,
                                allow_tank_contact=False,
                                safe_margin=0.016,
                                hold_other_arm_q=q_l,
                            )
                        self.brace.snap_shed_n = 2.0
                        self.brace.snap_shed_ticks = 1
                        self.brace.engage(
                            "R",
                            "neg_y",
                            self.env.data.xpos[task.tank_body].copy(),
                            15.0,
                            step_cb,
                            hold_other_arm_q=q_l,
                            target_local_xy=re_xy,
                            press_mode=re_mode,
                            jaw_lift_rad=0.0,
                            forward_hint=fwd_re,
                        )
                        if not self.brace.active:
                            q_r_unpinned = self.env.get_arm_qpos("R").copy()
                            self.brace.q_cmd = q_r_unpinned.copy()
                            self.brace.grip_open_frac = 0.0
                # Smoothly adapt pull force ceiling to observed resistance (gentle 44/52-54 N
                # on compliant seams, ramping up to 63/71 N pre-clip or 58/69 N post-clip when
                # stiff welds resist without breaking; capped to 48/58 N if R_pad sees pinning).
                if clips_done:
                    if tfn_r >= 8.0:
                        fs_eff = 44.0 + 14.0 * resist_s2
                        fc_eff = 52.0 + 17.0 * resist_s2
                    else:
                        fs_eff = 44.0 + 4.0 * resist_s2
                        fc_eff = 52.0 + 6.0 * resist_s2
                    if (
                        intact_cur > 1
                        and float(fw[2]) > 0.68 * max(fm, 1.0)
                        and float(p_tcp[2] - th) < 0.38
                    ):
                        fs_eff = min(fs_eff, 54.0)
                        fc_eff = min(fc_eff, 64.0)
                else:
                    fs_eff = fs + (self.cfg.stage2_f_soft_stiff_n - fs) * resist_s2
                    fc_eff = fc + (self.cfg.stage2_f_cap_stiff_n - fc) * resist_s2
                if fm < fs_eff:
                    v_sc = 1.0
                elif fm < fc_eff:
                    v_sc = max(0.24, 1.0 - (fm - fs_eff) / max(fc_eff - fs_eff, 1.0))
                else:
                    v_sc = -0.12

                if clips_done:
                    s2_t_hold = 1.35 + 0.20 * resist_s2
                    s2_t_thr = 0.95 + 0.10 * resist_s2
                    s2_t_yield = 1.60 + 0.25 * resist_s2
                else:
                    s2_t_hold = 1.40 + 0.45 * resist_s2
                    s2_t_thr = 0.95 + 0.20 * resist_s2
                    s2_t_yield = 1.65 + 0.47 * resist_s2
                if tilt > s2_t_hold or tfn_r > 44.0:
                    v_sc = min(v_sc, 0.0)
                elif tilt > s2_t_thr or tfn_r > 40.0:
                    v_sc = min(v_sc, 0.30 + 0.05 * resist_s2)
                # Pause L briefly if R brace preload sags deeply (<25 N) while tank tilt is
                # elevated, scaling threshold with observed resistance to avoid flat deadlocks.
                sag_tilt_thr = 0.75 + 0.60 * resist_s2
                if (
                    (not clips_done)
                    and tfn_r < 25.0
                    and tilt > sag_tilt_thr
                    and fm > 18.0
                ):
                    v_sc = min(v_sc, 0.0)

                # Detect post-clip detached tail hooked under the front table lip / apron:
                # either sustained Northward snag (f_fwd > 35% of fm) or high vertical pull
                # (>52 N, fz > 68% of fm) on a flat, well-braced tank without breaking a seam.
                f_fwd = float(np.dot(fw, u_fwd))
                snagged_now = (
                    float(p_tcp[2] - th) < 0.44
                    and tfn_r >= 8.0
                    and tilt < 1.30
                    and (
                        (f_fwd > 12.0 and f_fwd > 0.35 * max(fm, 1.0) and fm > 36.0)
                        or (float(fw[2]) > 0.68 * max(fm, 1.0) and fm > 52.0)
                    )
                )
                if clips_done and intact_cur > 0:
                    fwd_clear_chk = float(np.dot(p_tcp - base_pos_s2, u_fwd))
                    if unhook_phase == 1:
                        unhook_rem -= 1
                        if (fwd_clear_chk <= 0.32 and fm < 12.0) or unhook_rem <= 0:
                            unhook_phase = 2
                            unhook_rem = 36
                            unhook_total += 36
                    elif unhook_phase == 2:
                        unhook_rem -= 1
                        if snagged_now and unhook_total < 160:
                            unhook_phase = 1
                            unhook_rem = 24
                            unhook_total += 24
                        elif unhook_rem <= 0 or float(p_tcp[2] - th) >= 0.58:
                            unhook_phase = 0
                            unhook_cooldown = 16
                    elif unhook_cooldown > 0:
                        unhook_cooldown -= 1
                    elif snagged_now and unhook_total < 180:
                        snag_ticks += 1
                        if snag_ticks >= 8:
                            unhook_phase = 1
                            unhook_rem = 28
                            unhook_total += 28
                            snag_ticks = 0
                    else:
                        snag_ticks = max(0, snag_ticks - 1)
                else:
                    snag_ticks = 0
                    unhook_phase = 0
                    unhook_rem = 0

                if (
                    (not clips_done)
                    and tilt > s2_t_hold
                    and fm < fc_eff - 3.0
                    and (not seam_just_broke)
                ):
                    tilt_deadlock_ticks += 1
                elif seam_just_broke or clips_done or tilt <= s2_t_thr:
                    tilt_deadlock_ticks = 0

                is_mit_s2 = self.env.control_mode == ControlMode.MIT_PHASE4
                bleed_thr_s2 = (
                    2.02 if warm_zero_break else (2.24 if obs_stiff >= 0.5 else 2.34)
                )
                tilt_rate_s2 = tilt - prev_tilt_s2
                tilt_pred_s2 = tilt + 3.0 * max(tilt_rate_s2, 0.0)
                if not clips_done:
                    nascent_tip = (tilt > bleed_thr_s2 and tilt_rate_s2 >= -0.005) or (
                        tilt > 1.85 and tilt_rate_s2 > 0.08 and tilt_pred_s2 > 2.38
                    )
                else:
                    nascent_tip = (tilt > 2.25 and tilt_rate_s2 >= -0.005) or (
                        tilt > 1.70 and tilt_rate_s2 > 0.10 and tilt_pred_s2 > 2.30
                    )
                pos_tip_arrest = (
                    (not is_mit_s2)
                    and fm > 15.0
                    and (
                        (tilt > 1.80 and tilt_rate_s2 >= 0.0)
                        or (tilt > 1.55 and tilt_rate_s2 > 0.05 and tilt_pred_s2 > 2.05)
                    )
                )

                if unhook_phase == 1:
                    fwd_clear = float(np.dot(p_tcp - base_pos_s2, u_fwd))
                    if fm > fc_eff:
                        v_cmd = -0.12 * (fw / max(fm, 1.0)) - (
                            0.10 * u_fwd if fwd_clear > 0.29 else np.zeros(3)
                        )
                        if float(p_tcp[2] - th) <= 0.24 and float(v_cmd[2]) < 0.0:
                            v_cmd[2] = 0.0
                    else:
                        south_w = -0.92 if fwd_clear > 0.29 else 0.0
                        down_w = -0.35 if float(p_tcp[2] - th) > 0.26 else 0.0
                        left_w = (
                            0.25
                            if float(p_tcp[0]) > float(base_pos_s2[0]) - 0.58
                            else 0.0
                        )
                        u_uh = _normalize(
                            south_w * u_fwd + left_w * u_left + down_w * u_up, -u_fwd
                        )
                        v_cmd = (0.18 if fm > fs_eff else 0.30) * u_uh
                elif unhook_phase == 2:
                    fwd_clear = float(np.dot(p_tcp - base_pos_s2, u_fwd))
                    if fm > fc_eff or tilt > s2_t_hold:
                        v_cmd = -0.08 * (fw / max(fm, 1.0))
                        if float(p_tcp[2] - th) <= 0.24 and float(v_cmd[2]) < 0.0:
                            v_cmd[2] = 0.0
                    else:
                        south_w = -0.38 if fwd_clear > 0.34 else 0.0
                        up_w = 0.88 if float(p_tcp[2] - th) < 0.72 else 0.0
                        left_w = (
                            0.40
                            if float(p_tcp[0]) > float(base_pos_s2[0]) - 0.58
                            else 0.0
                        )
                        u_uh = _normalize(
                            south_w * u_fwd + left_w * u_left + up_w * u_up, u_up
                        )
                        v_uh = 0.16 if (fm > fs_eff or tilt > s2_t_thr) else 0.28
                        v_cmd = v_uh * u_uh
                elif pos_tip_arrest:
                    # Brisk Cartesian unwind in stiff POSITION_FF to arrest fast dynamic tips.
                    v_cmd = -0.20 * (fw / max(fm, 1.0))
                elif v_sc > 0.0:
                    v_cmd = (v_nom * v_sc) * (err / dist)
                elif fm > fc_eff:
                    v_cmd = -0.06 * (fw / max(fm, 1.0))
                elif tilt > s2_t_yield and fm > 15.0:
                    # Unwind virtual impedance spring briskly so nascent tank tips arrest under 2.5 deg.
                    v_cmd = -0.14 * (fw / max(fm, 1.0))
                elif (
                    (not clips_done)
                    and tilt_deadlock_ticks >= 25
                    and fm < fc_eff - 3.0
                    and float(np.dot(p_tcp - base_pos_s2, u_fwd)) > 0.30
                ):
                    # Static tilt-equilibrium escape: when vertical +Z pull pins tilt at s2_t_hold
                    # below break force, peel purely South-Out (zero +Z) to cut tipping torque while
                    # raising outward seam tension.
                    dz_esc = -0.18 if float(p_tcp[2] - th) > 0.19 else 0.0
                    u_esc = _normalize(-u_fwd + dz_esc * u_up, -u_fwd)
                    v_cmd = (0.18 if fm < fs_eff else 0.10) * u_esc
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
                    and intact_cur > 3
                    and float(p_tcp[2] - th) >= 0.36
                    and abs(float(q_l[4])) < q4_curl_lim
                ):
                    w_cmd_l = 1.8 * rotmat_to_rotvec(rot_l_curl @ r_tcp.T)
                elif (
                    (not clips_done)
                    and obs_stiff >= 0.5
                    and float(p_tcp[2] - th) >= 0.25
                    and abs(float(q_l[4])) < q4_curl_lim
                ):
                    # Gentle 14 deg capstan wrist curl on high-force stiff clips once TCP clears
                    # the lower hull so 60 N pulls lock over the jaw lip without axial slip-out.
                    w_cmd_l = 1.4 * rotmat_to_rotvec(rot_l_pre_curl @ r_tcp.T)
                else:
                    w_cmd_l = None
                q_l = self.ik.step_differential_ik(
                    "L",
                    v_cmd,
                    w_cmd_l,
                    site_kind="tcp",
                    dt=0.02,
                    max_dq_rad=0.070 if pos_tip_arrest else 0.050,
                    check_clearance=True,
                    allow_tank_contact=True,
                    q_cur=q_l,
                    rot_weight=0.18 if w_cmd_l is not None else 0.10,
                    safe_margin=0.015,
                )
                # Cap post-clip MIT virtual spring windup (1.00 rad) so L keeps pulling West-Up
                # on stiff -X spear welds instead of winding over the shoulder and inverting
                # vertical tension into horizontal/downward shear on w00.
                if is_mit_s2 and clips_done:
                    q_l_live_aw = self.env.get_arm_qpos("L")
                    dq_aw = q_l - q_l_live_aw
                    dq_aw_n = float(np.linalg.norm(dq_aw))
                    if dq_aw_n > 1.00:
                        q_l = q_l_live_aw + (1.00 / dq_aw_n) * dq_aw
                # Cushion R_pad on true tension loss (grip slip or post-clip landing) without
                # dropping brace preload mid-pull when Clip 2 breaks under active Clip-3 load.
                tilt_falling_fast = (prev_tilt_s2 - tilt) > 0.08
                clips_now = int(task.metrics.clips_broken)
                clip_just_broke = clips_now > prev_clips_s2
                prev_clips_s2 = clips_now
                grip_slip_drop = (prev_fm_s2 - fm) > 12.0 and fm < 12.0 and tilt > 0.40
                if grip_slip_drop:
                    slip_cushion_rem = 8
                elif slip_cushion_rem > 0:
                    slip_cushion_rem -= 1
                    if fm >= 18.0:
                        slip_cushion_rem = 0
                if clip_just_broke and (
                    (clips_now >= 3 and (tilt > 0.85 or fm < 26.0))
                    or (clips_now == 2 and fm < 24.0 and tilt_rate_s2 <= 0.0)
                ):
                    clip_cushion_rem = 5
                elif clip_cushion_rem > 0:
                    clip_cushion_rem -= 1
                tilted_clip_snap = (
                    seam_just_broke
                    and clips_now >= 2
                    and tilt > 1.00
                    and fm < 24.0
                    and (clips_now >= 3 or tilt_rate_s2 < 0.0)
                )
                post_clip_landing = (
                    is_mit_s2
                    and tilt_falling_fast
                    and tilt > 0.35
                    and (
                        fm < 18.0
                        or (clips_now >= 3 and fm < 32.0)
                        or (
                            clips_now == 2
                            and tilt < 1.18
                            and (prev_tilt_s2 - tilt) > 0.14
                        )
                        or (
                            tilt < 0.90
                            and (prev_tilt_s2 - tilt) > 0.20
                            and f_r_mag_now > 32.0
                            and fm < 34.0
                        )
                    )
                )
                if is_mit_s2 and nascent_tip and fm > 15.0:
                    q_l_live = self.env.get_arm_qpos("L")
                    bleed_k = 0.28 if (tilt > 2.35 or tilt_pred_s2 > 2.65) else 0.22
                    q_l = q_l + bleed_k * (q_l_live - q_l)
                prev_tilt_s2 = tilt
                prev_fm_s2 = fm
                g_m = float(self.env.read_gripper_open_frac()[0])
                op_floor = 0.00
                if float(jaw_now["total_force_n"]) < 310.0:
                    open_l = max(op_floor, min(open_l - 0.035, g_m - 0.12))

                self.env.command_arm("L", q_l)
                self.env.command_gripper("L", open_l)
                # Cushion R brace immediately on true grip slip or tilted clip snap so tank
                # landing inertia never rebounds R_pad above 52 N, while keeping R rock-solid
                # during active pre-clip pulls (no pogo-stick unloading).
                ribbon_under_r = clips_done and (
                    (tfn_r < 3.0 and f_r_mag_now > 5.0)
                    or (tfn_r < 12.0 and f_r_mag_now > tfn_r + 5.0)
                )
                if (ribbon_under_r or slip_cushion_rem > 0) and self.brace.active:
                    # Zero stored downward spring windup during ribbon-under-pad or grip-slip
                    # landing so R_pad settles softly (prevents >52 N air-gap / landing slam).
                    self.brace._contact_q = self.env.get_arm_qpos("R").copy()
                    self.brace._force_cmd_n = min(self.brace._force_cmd_n, 14.0)
                elif (
                    (
                        clip_cushion_rem > 0
                        or post_clip_landing
                        or (clips_done and fm < 8.0 and tfn_r > 32.0)
                    )
                    and is_mit_s2
                    and self.brace.active
                ):
                    # Softly bleed stored R downward spring windup on Clip-2/3 snap landing or
                    # unloaded post-clip settling so tank drop inertia never rebounds R_pad > 52 N.
                    q_r_cur = self.env.get_arm_qpos("R")
                    self.brace._contact_q = self.brace._contact_q + 0.50 * (
                        q_r_cur - self.brace._contact_q
                    )
                    self.brace._force_cmd_n = min(self.brace._force_cmd_n, 18.0)
                if (
                    grip_slip_drop
                    or slip_cushion_rem > 0
                    or clip_cushion_rem > 0
                    or tilted_clip_snap
                ):
                    self.brace.snap_shed_n = 8.0
                    self.brace.snap_shed_ticks = 3
                elif clips_done:
                    # Smooth post-clip rebound cushion without unloading below static friction.
                    self.brace.snap_shed_n = 5.5 if obs_stiff >= 0.5 else 4.0
                    self.brace.snap_shed_ticks = 3 if obs_stiff >= 0.5 else 2
                elif obs_stiff < 0.5 and clips_now >= 2 and fm < 28.0 and tilt < 1.2:
                    self.brace.snap_shed_n = 5.5
                    self.brace.snap_shed_ticks = 3
                else:
                    # Keep clip-snap cushion active in MIT_PHASE4 so rigid clip breakage
                    # never slams R_pad above the 52 N peak brace gate.
                    self.brace.snap_shed_n = 8.0 if is_mit_s2 else 0.0
                    self.brace.snap_shed_ticks = 3 if is_mit_s2 else 0
                if grip_slip_drop or slip_cushion_rem > 0:
                    f_shed: float | None = 18.0
                elif ribbon_under_r:
                    f_shed = 16.0
                elif clip_cushion_rem > 0 or post_clip_landing:
                    f_shed = 20.0
                elif clips_done:
                    if r_repositioned:
                        f_shed = 24.0 if is_mit_s2 else 26.0
                    elif resist_s2 >= 0.35 or fm > 42.0:
                        f_shed = 26.0 if is_mit_s2 else 28.0
                    else:
                        f_shed = (
                            21.0
                            if (is_mit_s2 and intact_cur <= 5)
                            else (24.0 if is_mit_s2 else 25.0)
                        )
                elif tilt > 1.05:
                    if is_mit_s2:
                        base_f = (
                            32.0 if obs_stiff >= 0.5 else self.cfg.stage2_brace_force_n
                        )
                        cap_f = 32.5 if obs_stiff >= 0.5 else 31.0
                        f_shed = min(cap_f, base_f + 3.0 * (tilt - 1.05))
                    else:
                        base_f = 39.0 if obs_stiff >= 0.5 else 34.0
                        f_shed = min(43.0, base_f + 6.0 * (tilt - 1.05))
                elif obs_stiff >= 0.5 and fm > 15.0:
                    # Post-contact preload boost bounded for >=20 N dynamic rebound headroom.
                    f_shed = 31.0 if is_mit_s2 else 39.0
                else:
                    f_shed = 29.0 if is_mit_s2 else None
                if self.brace.active:
                    # Suppress weld-drop snap impulse during unloaded post-clip air-gap
                    # feather-touch (fm < 22 N) so hold_step() never jumps 5 N -> 12 N on
                    # recontact while still allowing firm re-contact under active stiff pulls.
                    if clips_done and f_r_mag_now < 3.5 and fm < 22.0:
                        self.brace._prev_active_welds = int(
                            np.sum(self.env.data.eq_active > 0.5)
                        )
                        self.brace._prev_caller_welds = intact_cur
                    # In MIT_PHASE4, taper tangential shear FF smoothly over 35.5..39.0 N so
                    # combined ||F_R|| never hits primitives.py's 40.5 N bleed cliff.
                    if (
                        clips_done
                        or grip_slip_drop
                        or slip_cushion_rem > 0
                        or clip_cushion_rem > 0
                    ):
                        fw_s2: np.ndarray | None = None
                    elif is_mit_s2:
                        f_r_w, _ = _ext_wrench_world(self.env, "R")
                        f_r_mag = float(np.linalg.norm(f_r_w))
                        s2_shear_alpha = float(
                            np.clip(1.0 - (f_r_mag - 35.5) / 3.5, 0.15, 1.0)
                        )
                        fw_s2 = (0.28 * s2_shear_alpha) * fw
                    else:
                        fw_s2 = fw
                    brace_hold(
                        fm=(fm if (grip_slip_drop or slip_cushion_rem > 0) else None),
                        fw=fw_s2,
                        f_ov=f_shed,
                    )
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
            tail_wp = np.array([-0.63, -0.32, 0.70], dtype=np.float64)
            tail_prev_intact = int(sm_tail["intact"])
            tail_stall = 0
            for _ in range(95):
                intact_t = int(self.env.get_seam_state("neg_y")["intact"])
                if intact_t == 0:
                    break
                p_tcp, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                p_tk_live, r_tk_live = self._tank_pose()
                _, _, _, tilt = self.env.get_tank_pose_se2()
                p_tgt = p_tk_live + r_tk_live @ tail_wp
                p_tgt[0] = max(float(p_tgt[0]), float(base_pos_s2[0]) - 0.68)
                p_tgt[1] = max(
                    float(p_tgt[1]),
                    float(base_pos_s2[1]) + (0.41 + 0.04 * resist_s2),
                )
                err = p_tgt - p_tcp
                dist = float(np.linalg.norm(err))
                if dist < 0.018:
                    break
                fw, _ = _ext_wrench_world(self.env, "L")
                fm = float(np.linalg.norm(fw))
                if intact_t < tail_prev_intact:
                    tail_stall = 0
                elif fm >= 42.0:
                    tail_stall += 1
                    if tail_stall >= 4:
                        resist_s2 = min(1.0, resist_s2 + 0.14)
                tail_prev_intact = intact_t
                jaw_now = self.env.get_jaw_straddle("L", "neg_y")
                if (not jaw_now["straddled"]) and fm < 4.0:
                    break
                fs_tail = 44.0 + 14.0 * resist_s2
                fc_tail = 54.0 + 17.5 * resist_s2
                v_sc = (
                    0.0
                    if (tilt > 1.55 or fm > fc_tail)
                    else (0.35 if (tilt > 1.00 or fm > fs_tail) else 1.0)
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
                    brace_hold(fm=None, fw=None, f_ov=(24.0 if fm > 36.0 else 18.0))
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
        obs_stiff: float,
        step_cb: Callable[[SkillPhase], None],
    ) -> int:
        """Engage Right brace on left dome, peel remaining left flash to 33/33, carry & drop."""
        task = self.env.task
        th = float(self.env.station_spec.table_height_m)
        base_pos, u_fwd, u_left, _ = self.env.get_base_frame()
        spd_scale = float(np.clip(spec.peel_speed_scale, 0.85, 1.00))

        # Transit R high center-right before engage so R clears both the dome and plc_cabinet_body.
        p_r_hi = np.array(
            [
                float(base_pos[0]) + 0.12,
                float(base_pos[1]) + 0.44,
                th + 0.65,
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

        # Unimodal pre-contact Stage-2 R brace geometry and preload with gentle snap-unload FF
        # (5 N / 2 ticks preserves static friction on long_X_A while damping clip-pop rebound).
        is_pos_s2 = self.env.control_mode == ControlMode.POSITION_FF
        br2_nom = 34.0 if is_pos_s2 else self.cfg.stage2_brace_force_n
        s2_xy = (-0.144, -0.254) if is_pos_s2 else self.cfg.stage2_brace_xy_local
        s2_jaw_lift = self.cfg.stage2_brace_jaw_lift_rad
        self.brace.snap_shed_n = 5.0
        self.brace.snap_shed_ticks = 2
        self.brace.engage(
            "R",
            "neg_y",
            self.env.data.xpos[task.tank_body].copy(),
            br2_nom,
            step_cb,
            hold_other_arm_q=q_l,
            target_local_xy=s2_xy,
            press_mode=str(self.cfg.brace_press_mode),
            jaw_lift_rad=s2_jaw_lift,
            bevel_pitch_rad=-math.radians(48.5 if is_pos_s2 else 51.0),
            forward_hint=_normalize(0.81 * u_fwd + 0.58 * u_left),
        )
        br2_hold = self._make_brace_hold(
            "R", br2_nom, self.cfg.stage2_brace_bleed_thresh_n
        )

        is_pos = self.env.control_mode == ControlMode.POSITION_FF
        v_base_s2 = (
            self.cfg.stage2_peel_speed_mps * (1.0 - obs_stiff)
            + self.cfg.stage2_peel_speed_stiff_mps * obs_stiff
        )
        v_s2 = (0.25 if is_pos else v_base_s2) * spd_scale
        fs2 = self.cfg.stage2_f_soft_base_n
        fc2 = self.cfg.stage2_f_cap_base_n

        # Post-contact peel arc smoothly interpolated from live Stage-1 F/T stiffness
        # (compliant arc -> 50-55 deg South-Out stiff clip arc, followed by West-High -X spear).
        wp0 = (1.0 - obs_stiff) * np.array([-0.26, -0.44, 0.36]) + obs_stiff * np.array(
            [-0.26, -0.465, 0.345]
        )
        wp1 = (1.0 - obs_stiff) * np.array([-0.28, -0.34, 0.50]) + obs_stiff * np.array(
            [-0.28, -0.36, 0.485]
        )
        wp2 = (1.0 - obs_stiff) * np.array([-0.32, -0.24, 0.58]) + obs_stiff * np.array(
            [-0.32, -0.26, 0.57]
        )
        wp3 = (1.0 - obs_stiff) * np.array([-0.40, -0.21, 0.66]) + obs_stiff * np.array(
            [-0.38, -0.18, 0.65]
        )
        wp4 = (1.0 - obs_stiff) * np.array([-0.47, -0.21, 0.71]) + obs_stiff * np.array(
            [-0.45, -0.18, 0.70]
        )
        s2_wps = (
            (wp0, (0.80 - 0.06 * obs_stiff) * v_s2, fs2, fc2),
            (wp1, (0.90 - 0.02 * obs_stiff) * v_s2, fs2, fc2),
            (wp2, 1.00 * v_s2, fs2, fc2),
            (wp3, 1.00 * v_s2, fs2, fc2),
            (wp4, 0.95 * v_s2, fs2, fc2),
            (np.array([-0.50, -0.22, 0.75], dtype=np.float64), 0.90 * v_s2, fs2, fc2),
            (np.array([-0.55, -0.25, 0.78], dtype=np.float64), 0.85 * v_s2, fs2, fc2),
            (np.array([-0.58, -0.27, 0.75], dtype=np.float64), 0.85 * v_s2, fs2, fc2),
            (np.array([-0.58, -0.31, 0.74], dtype=np.float64), 0.85 * v_s2, fs2, fc2),
        )

        ac_s2 = list(self.env.get_seam_state("neg_y")["active_cols"])
        tried_cols: set[int] = set()
        col_pick = self._select_stage2_col(
            ac_s2, exclude=tried_cols, obs_stiff=obs_stiff
        )
        tried_cols.add(col_pick)
        ok_l, q_l, open_l = self._stage2_clamp_and_peel(
            col_pick, s2_wps, obs_stiff, br2_hold, step_cb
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
            # Lift L cleanly South-West and above the table before re-approaching a new column
            # while keeping R brace firm so residual ribbon snag cannot tip the tank.
            p_l_rg, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
            p_l_rg_up = p_l_rg - 0.04 * u_fwd + 0.03 * u_left
            p_l_rg_up[2] = max(float(p_l_rg[2]) + 0.16, th + 0.44)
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
                brace_hold_cb=lambda: br2_hold(f_ov=32.0),
            )
            # Re-seat R brace onto the flat dome plateau if it drifted South/East during prior pull
            # and L carries no residual ribbon tension.
            if self.brace.active:
                fw_rg_chk, _ = _ext_wrench_world(self.env, "L")
                rg_is_bevel = self.brace.press_mode in ("bevel_closed", "bevel_open")
                if rg_is_bevel:
                    p_rt_chk, r_rt_chk = self.env.get_site_pose(
                        self.env.tcp_site_id["R"]
                    )
                    p_r_chk = p_rt_chk + r_rt_chk @ SILICONE_BEVEL_OFFSET_IN_TCP
                else:
                    p_r_chk, _ = self.env.get_site_pose(self.env.pad_site_id["R"])
                p_tk_rg, r_tk_rg = self._tank_pose()
                p_r_loc = r_tk_rg.T @ (p_r_chk - p_tk_rg)
                tfn_rg = float(task._filtered_tank_fn.get("R", 0.0))
                if float(np.linalg.norm(fw_rg_chk)) < 12.0 and (
                    (
                        not is_point_in_tank_hard_zone(
                            float(p_r_loc[0]), float(p_r_loc[1])
                        )
                    )
                    or tfn_rg < 22.0
                ):
                    self.brace.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    self.brace.release(step_cb, hold_other_arm_q=q_l)
                    # Transit R cleanly through high center-right air before re-engaging so
                    # approach never swings R_elbow into head_pitch_link/PLC.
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
                    self.brace.snap_shed_n = 5.0
                    self.brace.snap_shed_ticks = 2
                    self.brace.engage(
                        "R",
                        "neg_y",
                        self.env.data.xpos[task.tank_body].copy(),
                        br2_nom,
                        step_cb,
                        hold_other_arm_q=q_l,
                        target_local_xy=s2_xy,
                        press_mode=str(self.cfg.brace_press_mode),
                        jaw_lift_rad=s2_jaw_lift,
                        forward_hint=_normalize(0.81 * u_fwd + 0.58 * u_left),
                    )
            ac_rem = list(self.env.get_seam_state("neg_y")["active_cols"])
            if not ac_rem:
                break
            rcol = self._select_stage2_col(
                ac_rem, exclude=tried_cols, obs_stiff=obs_stiff
            )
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
                    (
                        np.array([-0.62, -0.34, 0.74], dtype=np.float64),
                        0.85 * v_s2,
                        fs2,
                        fc2,
                    ),
                )
            )
            ok_l, q_l, open_l = self._stage2_clamp_and_peel(
                rcol, s2_rem_wps, obs_stiff, br2_hold, step_cb
            )
            if not ok_l and all(c in tried_cols for c in ac_rem):
                break

        # Once fully detached (0 intact welds), lift L gently while R still holds the tank flat
        # so any residual tank-tack adhesion separates cleanly without tipping, then release R.
        fully_detached = int(self.env.get_seam_state("neg_y")["intact"]) == 0
        q_r_hold: np.ndarray | None = None
        if fully_detached:
            # Drop residual MIT pull windup immediately upon detachment so a snagged or
            # pad-pinned ribbon never transmits upward tipping tension into the tank.
            q_l = self.env.get_arm_qpos("L").copy()
            if self.brace.active:
                # Reset deep peel-phase R spring windup before carry-drop hold so unloaded
                # downward preload never bottoms R_base_cam_bracket_col out on the dome.
                self.brace._contact_q = self.env.get_arm_qpos("R").copy()
                self.brace._force_cmd_n = min(self.brace._force_cmd_n, 16.0)
                q_r_cd_freeze = self.env.get_arm_qpos("R").copy()

                def _cd_brace_hold(f_nom: float) -> None:
                    p_rp, _ = self.env.get_site_pose(self.env.pad_site_id["R"])
                    p_tk_r, r_tk_r = self._tank_pose()
                    p_rp_loc = r_tk_r.T @ (p_rp - p_tk_r)
                    # If R_pad already drifted off the curved -X dome edge, hold live qpos
                    # instead of pushing downward into tank_body_hull_2.
                    if float(p_rp_loc[0]) < -0.21 or float(p_rp_loc[2]) < 0.265:
                        self.env.command_arm("R", q_r_cd_freeze)
                        self.env.command_gripper("R", self.brace.grip_open_frac)
                    else:
                        br2_hold(f_ov=f_nom)

                p_l_det, r_l_det = self.env.get_site_pose(self.env.tcp_site_id["L"])
                low_det = (float(p_l_det[2]) - th) < 0.55
                p_tk_det, r_tk_det = self._tank_pose()
                p_l_det_loc = r_tk_det.T @ (p_l_det - p_tk_det)
                beside_sidewall = (
                    low_det
                    and float(p_l_det_loc[0]) > -0.36
                    and float(p_l_det_loc[1]) > -0.40
                )
                p_l_clr = np.array(
                    [
                        max(
                            float(p_l_det[0]) - (0.12 if beside_sidewall else 0.08),
                            float(base_pos[0]) - 0.62,
                        ),
                        max(
                            float(p_l_det[1]) - (0.06 if beside_sidewall else 0.0),
                            float(base_pos[1]) + (0.41 if low_det else 0.48),
                        ),
                        min(
                            max(float(p_l_det[2]) + 0.28, th + 0.72)
                            if low_det
                            else float(p_l_det[2]) + 0.07,
                            th + 0.75,
                        ),
                    ],
                    dtype=np.float64,
                )
                # Force-guarded post-detachment lift: moves L cleanly to p_l_clr when free,
                # but yields along -fw if the detached ribbon snags under R_pad or on the hull.
                lift_steps = 40 if low_det else 16
                lift_spd = 0.40 if low_det else 0.22
                for _ in range(lift_steps):
                    p_cur_c, r_cur_c = self.env.get_site_pose(self.env.tcp_site_id["L"])
                    err_c = p_l_clr - p_cur_c
                    dist_c = float(np.linalg.norm(err_c))
                    if dist_c < 0.020:
                        break
                    fw_c, _ = _ext_wrench_world(self.env, "L")
                    fm_c = float(np.linalg.norm(fw_c))
                    _, _, _, t_c = self.env.get_tank_pose_se2()
                    if fm_c > 14.0 or t_c > 1.30:
                        v_c = (
                            -0.14 * (fw_c / max(fm_c, 1.0))
                            if fm_c > 6.0
                            else np.zeros(3)
                        )
                        if float(p_cur_c[2]) <= th + 0.38 and v_c[2] < 0.0:
                            v_c[2] = 0.0
                        w_c = None
                    else:
                        v_c = (lift_spd if fm_c < 9.0 else 0.12) * (err_c / dist_c)
                        w_c = (
                            None
                            if low_det
                            else (1.5 * rotmat_to_rotvec(r_l_det @ r_cur_c.T))
                        )
                    q_l = self.ik.step_differential_ik(
                        "L",
                        v_c,
                        w_c,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.050,
                        check_clearance=True,
                        allow_tank_contact=False,
                        q_cur=q_l,
                        rot_weight=0.15 if w_c is not None else 0.08,
                        safe_margin=0.018,
                    )
                    self.env.command_arm("L", q_l)
                    self.env.command_gripper("L", open_l)
                    _cd_brace_hold(26.0 if t_c > 1.0 else 16.0)
                    step_cb(SkillPhase.CARRY_DROP)
                # Hold adaptive R brace until post-detachment flex-tank collision has enabled
                # (~1.30 s post-detach) and tank tilt settles, while bleeding any residual
                # snagged-ribbon tension on L so L cannot tip the tank when R releases.
                for _ in range(80):
                    fw_w, _ = _ext_wrench_world(self.env, "L")
                    fm_w = float(np.linalg.norm(fw_w))
                    _, _, _, t_w = self.env.get_tank_pose_se2()
                    if fm_w > 12.0:
                        p_w_c, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                        v_w = -0.12 * (fw_w / max(fm_w, 1.0))
                        if float(p_w_c[2]) <= th + 0.38 and v_w[2] < 0.0:
                            v_w[2] = 0.0
                        q_l = self.ik.step_differential_ik(
                            "L",
                            v_w,
                            None,
                            site_kind="tcp",
                            dt=0.02,
                            max_dq_rad=0.040,
                            check_clearance=True,
                            allow_tank_contact=False,
                            q_cur=q_l,
                            rot_weight=0.08,
                            safe_margin=0.018,
                        )
                    self.env.command_arm("L", q_l)
                    self.env.command_gripper("L", open_l)
                    _cd_brace_hold(26.0 if t_w > 1.0 else 15.0)
                    step_cb(SkillPhase.CARRY_DROP)
                    if bool(task._flex_tank_col_enabled.get("neg_y", False)):
                        break
                for k_set in range(28):
                    fw_s, _ = _ext_wrench_world(self.env, "L")
                    fm_s = float(np.linalg.norm(fw_s))
                    _, _, _, t_set = self.env.get_tank_pose_se2()
                    if fm_s > 9.0:
                        p_s_c, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                        v_s = -0.14 * (fw_s / max(fm_s, 1.0))
                        if float(p_s_c[2]) <= th + 0.38 and v_s[2] < 0.0:
                            v_s[2] = 0.0
                        q_l = self.ik.step_differential_ik(
                            "L",
                            v_s,
                            None,
                            site_kind="tcp",
                            dt=0.02,
                            max_dq_rad=0.040,
                            check_clearance=True,
                            allow_tank_contact=False,
                            q_cur=q_l,
                            rot_weight=0.08,
                            safe_margin=0.018,
                        )
                    self.env.command_arm("L", q_l)
                    self.env.command_gripper("L", open_l)
                    _cd_brace_hold(24.0 if t_set > 1.0 else 14.0)
                    step_cb(SkillPhase.CARRY_DROP)
                    if k_set >= 12 and t_set < 1.0 and fm_s < 8.0:
                        break
                # Sync L to live qpos before releasing R so zero virtual spring torque remains.
                q_l = self.env.get_arm_qpos("L").copy()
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
        """Snap queued arm/gripper commands to CompactPhysicsTape float32 precision.

        Preserves ``_vel_ff_hold_arms`` and explicit ``_qd_explicit`` / ``_qd_cmd`` in
        both ``MIT_PHASE4`` and ``POSITION_FF`` so open-loop replay matches rollout.
        """
        for side in ("L", "R"):
            q_f32 = np.asarray(self.env._q_cmd[side], dtype=np.float32).astype(
                np.float64
            )
            qd_explicit = bool(self.env._qd_explicit.get(side, False))
            qd_saved = self.env._qd_cmd[side].copy() if qd_explicit else None
            hold_saved = side in self.env._vel_ff_hold_arms
            self.env.command_arm(
                side,
                q_f32,
                qd_des=qd_saved,
                hold_contact=hold_saved,
            )
            self.env.command_gripper(
                side, float(np.float32(self.env._grip_cmd_frac[side]))
            )

    def _wrap_f32_step_cb(
        self,
        step_cb: Callable[[SkillPhase], None],
    ) -> Callable[[SkillPhase], None]:
        """Wrap ``step_cb`` so every rollout tick executes exact float32 VLA tape commands."""
        if getattr(step_cb, "_f32_quantized", False) or getattr(
            step_cb, "_f32_wrapped", False
        ):
            return step_cb

        def _wrapped(phase: SkillPhase) -> None:
            self._quantize_commands_f32()
            step_cb(phase)

        _wrapped._f32_quantized = True  # type: ignore[attr-defined]
        _wrapped._f32_wrapped = True  # type: ignore[attr-defined]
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

            step_cb._f32_quantized = True  # type: ignore[attr-defined]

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
            is_pos_s1 = self.env.control_mode == ControlMode.POSITION_FF
            br1_nom = float(
                np.clip(
                    max(spec.brace_force_target_n, 36.0)
                    if is_pos_s1
                    else min(
                        spec.brace_force_target_n, self.cfg.stage1_brace_force_n + 1.5
                    ),
                    34.0 if is_pos_s1 else 32.0,
                    38.0 if is_pos_s1 else 35.5,
                )
            )

            s1_xy = (0.122, -0.364) if is_pos_s1 else self.cfg.stage1_brace_xy_local
            s1_fwd = _normalize(0.94 * u_fwd - 0.34 * u_left)
            self.brace.engage(
                "L",
                "neg_y",
                self.env.data.xpos[self.env.task.tank_body].copy(),
                br1_nom,
                step_cb,
                hold_other_arm_q=self.env.get_arm_qpos("R").copy(),
                target_local_xy=s1_xy,
                press_mode=str(self.cfg.brace_press_mode),
                jaw_lift_rad=self.cfg.brace_jaw_lift_rad,
                bevel_pitch_rad=-math.radians(49.5),
                forward_hint=s1_fwd,
            )
            br1_hold = self._make_brace_hold(
                "L",
                br1_nom,
                38.0 if is_pos_s1 else self.cfg.stage1_brace_bleed_thresh_n,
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
            br1_nom = float(meta.get("br1_nom", self.cfg.stage1_brace_force_n))
            if "brace_state" in meta:
                self.brace.restore_controller_state(meta["brace_state"])

            def step_cb(phase: SkillPhase) -> None:
                self._quantize_commands_f32()
                steps.append(self.env.step_control(n_substeps=10, phase=phase))

            step_cb._f32_quantized = True  # type: ignore[attr-defined]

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
            "L",
            br1_nom,
            38.0
            if self.env.control_mode == ControlMode.POSITION_FF
            else self.cfg.stage1_brace_bleed_thresh_n,
        )
        q_r, open_r, obs_stiff = self._run_stage1_peel(
            spec, q_r, open_r, br1_nom, br1_hold, step_cb
        )
        q_l, q_r = self._handoff_stage1_to_stage2(
            q_r, open_r, obs_stiff, br1_hold, step_cb
        )

        regrasps = 0
        sm_mid = self.env.get_seam_state("neg_y")
        if (
            self.cfg.enable_stage2
            and int(sm_mid["intact"]) > 0
            and sm_mid["active_cols"]
        ):
            regrasps = self._run_stage2(spec, q_l, q_r, obs_stiff, step_cb)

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
        safety_ok = bool(metrics.get("safety_envelope_ok", True))
        if (not failure_reason) and (not safety_ok):
            failure_reason = _format_safety_envelope_failure(metrics)
        return RolloutResult(
            spec=spec,
            success=bool((not failure_reason) and safety_ok),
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
