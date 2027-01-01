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

import mujoco
import numpy as np

from .config import (
    ControlMode,
    EpisodeSpec,
    RecoveryKind,
    SkillPhase,
    StationKind,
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
        self._s1_ear_rot_loc: np.ndarray | None = None
        self._brace_recentering: bool = False
        self._l_steer_ticks: int = 0
        self._peel_start_time_s: float = 0.0
        self._s1_far_north: bool = False
        self._cforce_buf = np.zeros(6, dtype=np.float64)
        self._jacp_buf = np.zeros((3, env.model.nv), dtype=np.float64)
        self._jacr_buf = np.zeros((3, env.model.nv), dtype=np.float64)

    # ------------------------------------------------------------------ geometry helpers
    def _tank_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return live tank body world position ``p_tk`` and rotation matrix ``R_tk``."""
        task = self.env.task
        p_tk = self.env.data.xpos[task.tank_body].copy()
        r_tk = task.tank_rotmat().copy()
        return p_tk, r_tk

    def _ear_rot_local(self, roll_deg: float | None = None) -> np.ndarray:
        """Outward-forward C2b orientation for R clamping the ``+X`` ear north tip."""
        z_u = _normalize(np.asarray(self.cfg.ear_z_in_local, dtype=np.float64))
        rad = math.radians(self.cfg.ear_roll_deg if roll_deg is None else roll_deg)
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
        stop_on_tank_contact: bool = False,
        stop_on_non_hand_tank: bool = False,
    ) -> np.ndarray:
        """Move TCP along a straight Cartesian line via continuous branch-locked IK."""
        q_cmd = q_cur.copy()
        th_r = float(self.env.station_spec.table_height_m)
        descending_r = float(p_end[2]) <= float(p_start[2]) + 0.01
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
            if stop_on_tank_contact or stop_on_non_hand_tank:
                _, det_r, *_ = self.ik.clearance_breakdown(
                    res.q, arm, allow_tank_contact=False
                )
                nh_thr = (
                    min(0.005, max(0.002, safe_margin - 0.001))
                    if stop_on_non_hand_tank
                    else 0.002
                )
                if float(det_r.get("d_tank_non_hand", 1.0)) < nh_thr:
                    break
                if (
                    stop_on_tank_contact
                    and float(det_r.get("d_tank_metal", 1.0)) < 0.004
                ):
                    break
                if (
                    stop_on_tank_contact
                    and float(p_end[2]) < float(p_start[2]) - 0.03
                    and float(det_r.get("d_tank_hand", 1.0)) < 0.003
                ):
                    break
                if (
                    stop_on_tank_contact
                    and descending_r
                    and float(p_i[2]) < th_r + 0.11
                    and float(det_r.get("d_table", 1.0)) < 0.008
                ):
                    break
            q_tgt = res.q
            for t in range(1, ticks_per_wp + 1):
                frac = float(t) / float(ticks_per_wp)
                self.env.command_arm(arm, q_cmd + frac * (q_tgt - q_cmd))
                self.env.command_gripper(arm, open_frac)
                if brace_hold_cb is not None:
                    brace_hold_cb()
                step_cb(phase)
                if stop_on_tank_contact:
                    tfn_live_r = float(self.env.task._filtered_tank_fn.get(arm, 0.0))
                    if tfn_live_r > (
                        8.0 if (descending_r and float(p_i[2]) > th_r + 0.14) else 12.0
                    ):
                        return self.env.get_arm_qpos(arm).copy()
                    if tfn_live_r > 0.5:
                        f_live_r = float(
                            np.linalg.norm(_ext_wrench_world(self.env, arm)[0])
                        )
                        if (tfn_live_r > 2.0 and f_live_r > 26.0) or f_live_r > (
                            30.0
                            if (descending_r and float(p_i[2]) > th_r + 0.14)
                            else 42.0
                        ):
                            return self.env.get_arm_qpos(arm).copy()
                    if int(self.env.get_seam_state("neg_y")["intact"]) == 0:
                        return self.env.get_arm_qpos(arm).copy()
                    p_live_z = float(
                        self.env.get_site_pose(self.env.tcp_site_id[arm])[0][2]
                    )
                    if p_live_z < th_r + 0.036:
                        return self.env.get_arm_qpos(arm).copy()
                    if descending_r and float(p_i[2]) < th_r + 0.11:
                        _, det_live_r, *_ = self.ik.clearance_breakdown(
                            self.env.data, arm, allow_tank_contact=False
                        )
                        if float(det_live_r.get("d_table", 1.0)) < 0.008:
                            return self.env.get_arm_qpos(arm).copy()
            q_cmd = q_tgt.copy()
        return q_cmd

    def _soft_zone_contact_state(
        self, arm: str, inset_m: float = 0.0
    ) -> tuple[bool, bool, bool, bool, float, float]:
        """Classify active tank-top contacts outside (inset) hard zones for ``arm``.

        Returns ``(has_soft, north_soft, south_soft, west_soft, soft_fn, hard_fn)``
        in tank-local frame.
        """
        if not (self.brace.active and self.brace.arm == arm):
            return False, False, False, False, 0.0, 0.0
        d = self.env.data
        ncon = int(d.ncon)
        if ncon <= 0:
            return False, False, False, False, 0.0, 0.0
        m = self.env.model
        ee_geoms = self.env._ee_subtree_geoms[arm]
        tank_gids = self.env.task.tank_geom_ids
        p_tk = d.xpos[self.env.task.tank_body]
        r_tk = self.env.task.tank_rotmat()
        z_tk_w = r_tk[:, 2]
        con_arr = d.contact
        g1_arr = con_arr.geom1
        g2_arr = con_arr.geom2
        fl_arr = con_arr.flex
        pos_arr = con_arr.pos
        frame_arr = con_arr.frame
        cf = self._cforce_buf
        has_soft = False
        north_soft = False
        south_soft = False
        west_soft = False
        soft_fn = 0.0
        hard_fn = 0.0
        for ci in range(ncon):
            if int(fl_arr[ci, 0]) >= 0 or int(fl_arr[ci, 1]) >= 0:
                continue
            g1 = int(g1_arr[ci])
            g2 = int(g2_arr[ci])
            if not (
                (g1 in ee_geoms and g2 in tank_gids)
                or (g2 in ee_geoms and g1 in tank_gids)
            ):
                continue
            fr = frame_arr[ci]
            n_loc_z = abs(
                float(z_tk_w[0] * fr[0] + z_tk_w[1] * fr[1] + z_tk_w[2] * fr[2])
            )
            if n_loc_z <= 0.5:
                continue
            p_loc = r_tk.T @ (pos_arr[ci] - p_tk)
            if float(p_loc[2]) <= 0.14:
                continue
            mujoco.mj_contactForce(m, d, ci, cf)
            fn_ci = abs(float(cf[0]))
            if fn_ci <= 0.5:
                continue
            px, py = float(p_loc[0]), float(p_loc[1])
            if not is_point_in_tank_hard_zone(px, py, margin_m=-float(inset_m)):
                has_soft = True
                soft_fn += fn_ci
                if arm == "R":
                    if py > -0.236 or px > -0.114:
                        north_soft = True
                    if py < -0.304:
                        south_soft = True
                    if px < -0.174:
                        west_soft = True
                else:
                    if px < 0.078:
                        west_soft = True
                    if py < -0.404:
                        south_soft = True
            else:
                hard_fn += fn_ci
        return has_soft, north_soft, south_soft, west_soft, soft_fn, hard_fn

    def _make_brace_hold(
        self,
        arm: str,
        nom_force_n: float,
        bleed_thresh_n: float,
        *,
        steer_fwd_hint: np.ndarray | None = None,
        steer_base_pitch_deg: float = -54.5,
    ) -> Callable[..., float]:
        """Return a coupled-impedance hold callback with soft-zone protection and 42 N ceiling relief."""
        task = self.env.task
        th = float(self.env.station_spec.table_height_m)
        is_90cm_mit = (
            self.env.station_spec.kind == StationKind.FRONT_90CM
            and self.env.control_mode == ControlMode.MIT_PHASE4
        )
        # Stage-1 L smooth orientation-only pitch/roll steering state (never unloads L preload).
        # [pitch_deg, roll_deg, last_ik_pitch, last_ik_roll]
        l_steer = [
            float(steer_base_pitch_deg),
            0.0,
            float(steer_base_pitch_deg),
            0.0,
        ]

        def _hold(
            fm: float | None = None,
            fw: np.ndarray | None = None,
            f_ov: float | None = None,
        ) -> float:
            if not self.brace.active:
                self._brace_recentering = False
                self.env.command_arm(arm, self.brace.q_cmd)
                self.env.command_gripper(arm, self.brace.grip_open_frac)
                return 0.0
            tfn_b = float(task._filtered_tank_fn.get(arm, 0.0))
            p_pad_z = float(self.env.get_site_pose(self.env.pad_site_id[arm])[0][2])
            if p_pad_z < th + 0.20 and tfn_b < 2.0:
                self._brace_recentering = False
                self.env.command_arm(arm, self.brace.q_cmd)
                self.env.command_gripper(arm, self.brace.grip_open_frac)
                return tfn_b
            f_tgt = nom_force_n if f_ov is None else float(f_ov)
            fw_use = fw
            f_mag_b = 0.0
            if is_90cm_mit:
                f_bw, _ = _ext_wrench_world(self.env, arm)
                f_mag_b = float(np.linalg.norm(f_bw))
                if arm == "L" and steer_fwd_hint is not None:
                    # Stage-1 L: smooth orientation-only pitch/roll lift for L_jaw1_silicone_back_col
                    # (preserves 100% of Stage-1 normal preload on L_jaw2 inside long_X_B).
                    has_soft_l, _, s_soft_l, w_soft_l, _, _ = (
                        self._soft_zone_contact_state("L")
                    )
                    if has_soft_l and (w_soft_l or s_soft_l):
                        self._l_steer_ticks += 1
                        l_steer[0] = max(-59.5, l_steer[0] - 1.6)
                        l_steer[1] = min(4.5, l_steer[1] + 0.8)
                    if (
                        abs(l_steer[0] - l_steer[2]) >= 0.4
                        or abs(l_steer[1] - l_steer[3]) >= 0.4
                    ):
                        l_steer[2] = l_steer[0]
                        l_steer[3] = l_steer[1]
                        c_r = math.cos(math.radians(l_steer[1]))
                        s_r = math.sin(math.radians(l_steer[1]))
                        rot_new_l = self.ik.bevel_brace_orientation(
                            self.brace.normal,
                            "L",
                            pitch_rad=math.radians(l_steer[0]),
                            forward_hint=steer_fwd_hint,
                        ) @ np.array(
                            [[c_r, -s_r, 0.0], [s_r, c_r, 0.0], [0.0, 0.0, 1.0]],
                            dtype=np.float64,
                        )
                        self.brace.rot_target = rot_new_l
                        p_cur_l, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                        q_cur_l = self.env.get_arm_qpos("L")
                        ik_l = self.ik.solve_arm_ik(
                            "L",
                            p_cur_l,
                            rot_new_l,
                            site_kind="tcp",
                            q_init=q_cur_l,
                            q_ref_bias=None,
                            rot_weight=0.9,
                            max_iters=18,
                            check_clearance=False,
                            allow_tank_contact=True,
                            allow_reseed=False,
                        )
                        if self.brace._wrist_lock_q is not None:
                            dw_l = np.clip(
                                ik_l.q[4:7] - self.brace._wrist_lock_q,
                                -0.06,
                                0.06,
                            )
                            self.brace._wrist_lock_q = self.brace._wrist_lock_q + dw_l
                        else:
                            self.brace._wrist_lock_q = ik_l.q[4:7].copy()
                if arm == "R":
                    has_soft_r, _, _, _, soft_fn_r, _ = self._soft_zone_contact_state(
                        "R"
                    )
                    if has_soft_r:
                        fw_use = None
                        _, _, _, tilt_r_s = self.env.get_tank_pose_se2()
                        if (
                            self._s1_far_north
                            and int(self.env.task.metrics.clips_broken) >= 3
                            and tilt_r_s < 0.25
                            and soft_fn_r > 2.0
                        ):
                            q_r_sb = self.env.get_arm_qpos("R").copy()
                            self.brace._contact_q = q_r_sb
                            self.brace._force_cmd_n = 0.0
                            f_tgt = 0.0
                    if int(self.env.get_seam_state("neg_y")["intact"]) == 0:
                        q_b_done = self.env.get_arm_qpos("R").copy()
                        self.brace._contact_q = q_b_done.copy()
                        self.brace._force_cmd_n = 0.0
                        f_tgt = 0.0
                        fw_use = None
            if tfn_b > bleed_thresh_n:
                f_tgt = max(14.0, f_tgt - 1.8 * (tfn_b - bleed_thresh_n))
            fn_out = self.brace.hold_step(
                target_force_n=f_tgt,
                active_welds=int(self.env.get_seam_state("neg_y")["intact"]),
                peel_force_n=fm,
                peel_force_vec_world=fw_use,
            )
            if is_90cm_mit and arm == "R" and max(f_mag_b, tfn_b, float(fn_out)) > 41.5:
                # Full spring bleed absorbs 1-tick landing/snap spikes without creating
                # an air-gap bounce-slam. Only apply small damped lift on sustained tfn_b.
                q_b_live = self.env.get_arm_qpos("R").copy()
                if tfn_b > 43.0:
                    over_n = tfn_b - 43.0
                    lift_vel = min(0.09, 0.035 + 0.008 * over_n) * self.brace.normal
                    q_rel = self.ik.step_differential_ik(
                        "R",
                        lift_vel,
                        np.zeros(3, dtype=np.float64),
                        site_kind=self.brace.site_kind,
                        dt=0.02,
                        max_dq_rad=0.012,
                        check_clearance=False,
                        allow_tank_contact=True,
                        q_cur=q_b_live,
                        rot_weight=0.0,
                    )
                else:
                    q_rel = q_b_live.copy()
                self.brace._contact_q = q_rel.copy()
                self.brace.q_cmd = q_rel.copy()
                self.brace._force_cmd_n = min(float(self.brace._force_cmd_n), 10.0)
                self.env.command_arm("R", q_rel, hold_contact=True)
            elif (
                is_90cm_mit and arm == "L" and max(f_mag_b, tfn_b, float(fn_out)) > 43.0
            ):
                q_b_live = self.env.get_arm_qpos("L").copy()
                if tfn_b > 45.5:
                    over_n = tfn_b - 45.5
                    lift_vel = min(0.08, 0.03 + 0.006 * over_n) * self.brace.normal
                    q_rel = self.ik.step_differential_ik(
                        "L",
                        lift_vel,
                        np.zeros(3, dtype=np.float64),
                        site_kind=self.brace.site_kind,
                        dt=0.02,
                        max_dq_rad=0.010,
                        check_clearance=False,
                        allow_tank_contact=True,
                        q_cur=q_b_live,
                        rot_weight=0.0,
                    )
                else:
                    q_rel = q_b_live.copy()
                self.brace._contact_q = q_rel.copy()
                self.brace.q_cmd = q_rel.copy()
                self.brace._force_cmd_n = min(float(self.brace._force_cmd_n), 16.0)
                self.env.command_arm("L", q_rel, hold_contact=True)
                self.env.command_gripper("L", self.brace.grip_open_frac)
            return fn_out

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
        is_90cm_cj = self.env.station_spec.kind == StationKind.FRONT_90CM
        sole_tail_clamp = (
            is_90cm_cj
            and self._s1_far_north
            and arm == "L"
            and int(self.env.task.metrics.clips_broken) >= 3
            and int(self.env.get_seam_state("neg_y")["intact"]) <= 2
        )
        if sole_tail_clamp:
            min_open = 0.0
            target_fn_n = min(target_fn_n, 42.0)
        open_cmd = 1.0
        for _ in range(max_ticks):
            if is_90cm_cj and int(self.env.get_seam_state("neg_y")["intact"]) == 0:
                break
            jaw = self.env.get_jaw_straddle(arm, "neg_y")
            g_m = float(self.env.read_gripper_open_frac()[arm_idx])
            if (
                jaw["straddled"]
                and float(jaw["total_force_n"]) >= target_fn_n
                and g_m <= 0.28
            ):
                open_cmd = 0.0 if sole_tail_clamp else max(min_open, g_m - 0.05)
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
        if (
            is_90cm_cj
            and arm == "L"
            and int(self.env.task.metrics.clips_broken) >= 3
            and int(self.env.get_seam_state("neg_y")["intact"]) <= 4
        ):
            if (
                sole_tail_clamp
                and int(jaw_final["jaw1_contacts"]) >= 2
                and int(jaw_final["jaw2_contacts"]) >= 2
            ):
                min_fn = 2.0
            else:
                min_fn = 12.0 if sole_tail_clamp else 35.0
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
        is_90cm_cl = self.env.station_spec.kind == StationKind.FRONT_90CM
        rot_r0_loc = (
            self._s1_ear_rot_loc.copy()
            if self._s1_ear_rot_loc is not None
            else self._ear_rot_local(roll_deg=0.0 if is_90cm_cl else None)
        )
        bl = np.asarray(
            (0.258, -0.236, 0.077) if is_90cm_cl else self.cfg.ear_bite_local,
            dtype=np.float64,
        ).copy()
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
            allow_tank_contact=is_90cm_cl,
            safe_margin=0.004,
            allow_reseed=False,
        )
        if is_90cm_cl and float(ik_b.q[3]) > -0.62:
            # On outstretched far-NE ear poses, roll +5 deg so R_jaw2 metal bracket clears
            # the tank sidewall for a full deep bite that holds through Clip 1 (w17).
            rot_r0_loc = self._ear_rot_local(roll_deg=5.0)
            rot_r = r_tk @ rot_r0_loc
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
                allow_tank_contact=True,
                safe_margin=0.004,
                allow_reseed=False,
            )
        self._s1_ear_rot_loc = rot_r0_loc.copy()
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
            max_steps=65 if is_90cm_cl else 50,
            allow_tank_contact=is_90cm_cl,
            safe_margin=0.004,
            brace_hold_cb=brace_hold,
        )

        def _trim_ear_live_tcp(q_cur_r: np.ndarray, tgt_x_max: float) -> np.ndarray:
            """Close-loop trim MIT gravity sag on outstretched R arm using live TCP pose."""
            q_trim = q_cur_r.copy()
            for _ in range(30):
                p_live_r, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
                p_tk_t, r_tk_t = self._tank_pose()
                p_loc_t = r_tk_t.T @ (p_live_r - p_tk_t)
                if float(p_loc_t[0]) <= tgt_x_max and float(p_loc_t[2]) >= 0.0745:
                    break
                tfn_r_t = float(self.env.task._filtered_tank_fn.get("R", 0.0))
                if tfn_r_t > 2.0:
                    break
                _, det_t, *_ = self.ik.clearance_breakdown(
                    self.env.data, "R", allow_tank_contact=True
                )
                min_phys_clr = min(
                    float(det_t.get("d_tank_metal", 1.0)),
                    float(det_t.get("d_tank_non_hand", 1.0)),
                    float(det_t.get("d_table", 1.0)),
                    float(det_t.get("d_self", 1.0)),
                )
                if min_phys_clr < 0.005:
                    break
                vx_loc = -0.14 if float(p_loc_t[0]) > tgt_x_max else 0.0
                vy_loc = float(np.clip(4.0 * (bl[1] - float(p_loc_t[1])), -0.05, 0.05))
                vz_loc = float(np.clip(5.0 * (0.0765 - float(p_loc_t[2])), -0.03, 0.09))
                v_w_trim = r_tk_t @ np.array([vx_loc, vy_loc, vz_loc], dtype=np.float64)
                q_trim = self.ik.step_differential_ik(
                    "R",
                    v_w_trim,
                    None,
                    site_kind="tcp",
                    dt=0.02,
                    max_dq_rad=0.030,
                    check_clearance=False,
                    allow_tank_contact=True,
                    q_cur=q_trim,
                    rot_weight=0.05,
                )
                self.env.command_arm("R", q_trim)
                self.env.command_gripper("R", 1.0)
                brace_hold()
                step_cb(SkillPhase.APPROACH)
            return q_trim

        if is_90cm_cl:
            p_chk_r, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
            p_tk_chk, r_tk_chk = self._tank_pose()
            x_loc_chk = float((r_tk_chk.T @ (p_chk_r - p_tk_chk))[0])
            if x_loc_chk > 0.264:
                q_r = _trim_ear_live_tcp(q_r, tgt_x_max=0.259)
            if float(self.env.task._filtered_tank_fn.get("R", 0.0)) > 2.0:
                q_r = self.env.get_arm_qpos("R").copy()

        s1_min_open = 0.04 if is_90cm_cl else 0.10
        s1_tgt_fn = 205.0 if is_90cm_cl else 185.0
        s1_retry_fn = 200.0 if is_90cm_cl else 180.0
        ok_r, open_r = self._close_straddle_jaws(
            "R",
            q_r,
            brace_hold,
            step_cb,
            min_open=s1_min_open,
            target_fn_n=s1_tgt_fn,
            max_ticks=95,
        )
        if not ok_r:
            # Single retry lower (and 5 mm deeper inward on 90 cm) if lip sat outside jaws.
            open_r = self._open_jaws_smooth(
                "R", q_r, open_r, brace_hold, step_cb, max_ticks=18
            )
            p_tk, r_tk = self._tank_pose()
            bl_retry = bl + np.array(
                [-0.005 if is_90cm_cl else 0.0, 0.0, -0.002], dtype=np.float64
            )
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
                max_steps=40 if is_90cm_cl else 30,
                allow_tank_contact=is_90cm_cl,
                safe_margin=0.003 if is_90cm_cl else 0.004,
                brace_hold_cb=brace_hold,
            )
            if is_90cm_cl:
                q_r = _trim_ear_live_tcp(q_r, tgt_x_max=0.261)
                if float(self.env.task._filtered_tank_fn.get("R", 0.0)) > 2.0:
                    q_r = self.env.get_arm_qpos("R").copy()
            ok_r, open_r = self._close_straddle_jaws(
                "R",
                q_r,
                brace_hold,
                step_cb,
                min_open=s1_min_open,
                target_fn_n=s1_retry_fn,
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

        is_90cm = self.env.station_spec.kind == StationKind.FRONT_90CM
        v_ear = max(0.42, self.cfg.ear_flip_speed_mps * spd_scale)
        v_ap = self.cfg.apron_speed_mps * spd_scale
        f_soft_ear_base = self.cfg.peel_f_soft_ear_base_n
        f_cap_ear_base = self.cfg.peel_f_cap_ear_base_n
        f_soft_base = self.cfg.peel_f_soft_base_n
        f_cap_base = self.cfg.peel_f_cap_base_n

        rot_r0_loc = (
            self._s1_ear_rot_loc.copy()
            if self._s1_ear_rot_loc is not None
            else self._ear_rot_local(roll_deg=0.0 if is_90cm else None)
        )
        rot_pry_loc = self._ear_pitch_local(self.cfg.ear_pry_deg)
        rot_curl_loc = self._ear_pitch_local(self.cfg.ear_capstan_curl_deg)
        rot_curl_stiff_loc = self._ear_pitch_local(24.3)
        rot_post_clip1_loc = self._ear_pitch_local(6.0)

        # Phase 1a (wp 0): wrist-pry ear north tip col 7 upward with minimal +Y tank drag;
        # Phase 1b (wp 1): briskly unzip ear 8/8; Phase 1c (wp 2..7): South-Up arc with
        # gentle 25 deg capstan curl to pop Clip 1 + unzip past Clip 1.
        w0_target = np.array(
            [0.292, -0.205, 0.200] if is_90cm else [0.285, -0.21, 0.205],
            dtype=np.float64,
        )
        v_w0 = v_ear
        ap_wps = (
            (
                [0.248, -0.48, 0.38],
                [0.248, -0.51, 0.52],
                [0.250, -0.52, 0.63],
                [0.255, -0.51, 0.73],
                [0.262, -0.50, 0.79],
            )
            if is_90cm
            else (
                [0.235, -0.46, 0.38],
                [0.235, -0.49, 0.52],
                [0.245, -0.50, 0.63],
                [0.255, -0.49, 0.73],
                [0.275, -0.48, 0.79],
            )
        )
        # Under sustained post-contact clip resistance (live F/T > 40 N without breaking),
        # blend toward a lower 45-50 deg South-Up arc to reduce vertical Fz tipping torque
        # while staying clear of L_wrist_pitch_link (y >= -0.56) to keep nh == 0.
        ap_wps_stiff: dict[int, np.ndarray] = (
            {
                2: np.array([0.268, -0.50, 0.36], dtype=np.float64),
                3: np.array([0.268, -0.535, 0.43], dtype=np.float64),
                4: np.array([0.268, -0.535, 0.50], dtype=np.float64),
                5: np.array([0.268, -0.530, 0.61], dtype=np.float64),
                6: np.array([0.270, -0.530, 0.72], dtype=np.float64),
                7: np.array([0.270, -0.50, 0.78], dtype=np.float64),
            }
            if is_90cm
            else {
                2: np.array([0.24, -0.49, 0.36], dtype=np.float64),
                3: np.array([0.20, -0.55, 0.43], dtype=np.float64),
                4: np.array([0.18, -0.58, 0.50], dtype=np.float64),
                5: np.array([0.17, -0.58, 0.61], dtype=np.float64),
                6: np.array([0.17, -0.58, 0.72], dtype=np.float64),
                7: np.array([0.24, -0.52, 0.78], dtype=np.float64),
            }
        )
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
            (
                np.array(
                    [0.255, -0.48, 0.80] if is_90cm else [0.24, -0.48, 0.80],
                    dtype=np.float64,
                ),
                0.80 * v_ap,
                False,
                120,
            ),
        )
        # Strictly South-East progressive East-Up ramp after Clip 1 so detached ribbon clears
        # L_wrist_pitch_link across all poses without over-torqueing CCW yaw on 90 cm.
        post_clip1_wps = (
            {
                2: (0.266, -0.52, 0.55),
                3: (0.266, -0.52, 0.64),
                4: (0.268, -0.51, 0.72),
                5: (0.268, -0.50, 0.78),
                6: (0.270, -0.50, 0.82),
                7: (0.260, -0.51, 0.80),
            }
            if is_90cm
            else {
                2: (0.295, -0.51, 0.55),
                3: (0.295, -0.51, 0.64),
                4: (0.295, -0.50, 0.72),
                5: (0.295, -0.49, 0.78),
                6: (0.295, -0.49, 0.82),
                7: (0.265, -0.50, 0.80),
            }
        )
        # Track live tank pose with yaw tracking capped at +/-4.5 deg from Stage-1 start.
        p_tk0_s1, _ = self._tank_pose()
        _, _, yaw0, _ = self.env.get_tank_pose_se2()
        far_ne_ear_start = is_90cm and float(q_r[3]) > -0.58
        if far_ne_ear_start:
            # Drop any residual -X approach spring windup before ear pry starts.
            q_r = self.env.get_arm_qpos("R").copy()
        s1_anchor_base = (
            self.brace._anchor_local_3.copy()
            if (
                is_90cm and self.brace.active and self.brace._anchor_local_3 is not None
            )
            else None
        )
        prev_tilt_s1 = 0.0
        prev_intact_s1 = int(self.env.get_seam_state("neg_y")["intact"])
        stall_ticks_s1 = 0
        s1_stalled_c1 = False
        s1_soft_streak = 0
        s1_col13_stall_ticks = 0
        s1_col13_bev_hist: list[float] = []
        s1_col13_slip_latched = False
        resist_s1 = 0.0
        peak_fm_s1 = 0.0
        s1_ear_fms: list[float] = []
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
            lost_grip_abort = False
            s1_early_done = False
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
                if is_90cm and wp_i >= 2 and self.brace.active:
                    has_soft_ed, _, _, _, _, _ = self._soft_zone_contact_state("L")
                    s1_soft_streak = (s1_soft_streak + 1) if has_soft_ed else 0
                else:
                    has_soft_ed = False
                    s1_soft_streak = 0
                if (
                    is_90cm
                    and s1_stalled_c1
                    and clip1_done
                    and int(sm["ear_broken"]) == 8
                    and sm["active_cols"]
                    and has_soft_ed
                    and (
                        (max(sm["active_cols"]) <= 13 and s1_soft_streak >= 8)
                        or (max(sm["active_cols"]) <= 14 and s1_soft_streak >= 20)
                    )
                ):
                    s1_early_done = True
                    break
                if wp_i == 0 and int(sm["ear_broken"]) >= 1:
                    break

                fw, _ = _ext_wrench_world(self.env, "R")
                fm = float(np.linalg.norm(fw))
                if wp_i >= 2 and fm > peak_fm_s1:
                    peak_fm_s1 = fm
                if int(sm["ear_broken"]) >= 1 and len(s1_ear_fms) < 15:
                    s1_ear_fms.append(fm)
                if int(sm["ear_broken"]) == 8 and (not clip1_done):
                    s1_apron_fms.append(fm)
                    if sm["active_cols"] and max(sm["active_cols"]) <= 17:
                        s1_clip1_fms.append(fm)
                ear_stiff_90 = (
                    is_90cm
                    and len(s1_ear_fms) >= 15
                    and (float(np.mean(s1_ear_fms)) >= 28.5)
                )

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

                # Keep L brace solid on long_X_B during Stage-1 ear fractures; enable light
                # Clip-1 snap cushion on 90 cm once ear is done so stiff Clip-1 snaps never
                # rebound L brace above 52 N.
                if int(sm["ear_broken"]) < 8:
                    self.brace.snap_shed_n = 0.0
                    self.brace.snap_shed_ticks = 0
                elif not clip1_done:
                    self.brace.snap_shed_n = 6.5 if is_90cm else 0.0
                    self.brace.snap_shed_ticks = 3 if is_90cm else 0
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
                        eff_wp[0] = max(float(eff_wp[0]), 0.32 if is_90cm else 0.31)
                        eff_wp[1] = min(float(eff_wp[1]), -0.51 if is_90cm else -0.52)
                elif wp_i >= 2 and (not is_pos) and resist_s1 > 0.0:
                    eff_wp = (1.0 - resist_s1) * eff_wp + resist_s1 * ap_wps_stiff[wp_i]
                if far_ne_ear_start and wp_i == 1:
                    eff_wp = np.array([0.265, -0.36, 0.26], dtype=np.float64)
                if is_90cm and wp_i >= 2 and (not is_pos):
                    # Retract Eastward pull inward proportionally to live East dx and CCW yaw,
                    # staying >= 0.260 so R_base_cam_bracket_col clears the cooled Clip-1 ribbon.
                    dx_east = max(0.0, float(p_tk[0]) - float(base_pos[0]) - 0.012)
                    dyaw_ccw = max(0.0, float(dyaw) - math.radians(2.5))
                    x_retract = min(0.065, 1.10 * dx_east + 0.22 * dyaw_ccw)
                    y_south_boost = min(0.040, 0.40 * dx_east + 0.10 * dyaw_ccw)
                    if x_retract > 1e-4:
                        if self._s1_far_north:
                            x_floor = 0.242 if (not clip1_done) else 0.260
                            eff_wp[0] = min(
                                float(eff_wp[0]),
                                max(x_floor, float(eff_wp[0]) - x_retract),
                            )
                        else:
                            eff_wp[0] = max(0.260, float(eff_wp[0]) - x_retract)
                        eff_wp[1] = float(eff_wp[1]) - y_south_boost
                    if (
                        (not clip1_done)
                        and wp_i in (2, 3)
                        and int(sm["ear_broken"]) == 8
                        and (
                            stall_ticks_s1 >= 36
                            or (
                                resist_s1 >= 0.45
                                and (
                                    dyaw > math.radians(6.5)
                                    or float(p_tk[0] - p_tk0_s1[0]) > 0.028
                                )
                            )
                        )
                    ):
                        s1_stalled_c1 = True
                    if (
                        s1_stalled_c1
                        and (not clip1_done)
                        and wp_i in (2, 3)
                        and tilt < 1.15
                    ):
                        # Stiff Clip 1 stalled flat or dragging tank CCW: pull South-Up
                        # (CW stabilizing torque) rather than East so L stays inside
                        # long_X_B while Clip 1 pops cleanly.
                        eff_wp[0] = min(float(eff_wp[0]), 0.255)
                        eff_wp[1] = min(float(eff_wp[1]), -0.58)
                        eff_wp[2] = max(float(eff_wp[2]), 0.62 if wp_i == 2 else 0.72)
                if (
                    is_90cm
                    and clip1_done
                    and wp_i >= 2
                    and int(sm["ear_broken"]) == 8
                    and sm["active_cols"]
                    and max(sm["active_cols"]) >= 13
                ):
                    if max(sm["active_cols"]) == 13:
                        s1_col13_stall_ticks += 1
                        p_l_s1_w, r_l_s1_w = self.env.get_site_pose(
                            self.env.tcp_site_id["L"]
                        )
                        bev_x_s1 = float(
                            (
                                r_tk.T
                                @ (
                                    p_l_s1_w
                                    + r_l_s1_w @ SILICONE_BEVEL_OFFSET_IN_TCP
                                    - p_tk
                                )
                            )[0]
                        )
                        s1_col13_bev_hist.append(bev_x_s1)
                        if (
                            s1_col13_stall_ticks >= 20
                            and len(s1_col13_bev_hist) > 10
                            and (
                                (s1_col13_bev_hist[-11] - bev_x_s1) >= 0.0020
                                or tfn_l < 20.0
                            )
                        ):
                            s1_col13_slip_latched = True
                    else:
                        s1_col13_stall_ticks = 0
                        s1_col13_bev_hist.clear()
                        s1_col13_slip_latched = False
                else:
                    s1_col13_stall_ticks = 0
                    s1_col13_bev_hist.clear()
                    s1_col13_slip_latched = False
                if (
                    self._s1_far_north
                    and s1_stiff_live >= 0.5
                    and s1_col13_slip_latched
                ):
                    # When col 13 stalls after Clip 1 pops while the L bevel is
                    # actively sliding West off long_X_B (or brace preload drops
                    # below 20 N), pull South-Outward so col 13 snaps before CCW spin.
                    eff_wp[0] = min(float(eff_wp[0]), 0.21)
                    eff_wp[1] = min(float(eff_wp[1]), -0.60)
                    eff_wp[2] = max(float(eff_wp[2]), 0.68)
                if far_ne_ear_start and wp_i in (2, 3) and (not clip1_done):
                    eff_wp[0] = min(float(eff_wp[0]), 0.235)
                if wp_i >= 2:
                    if is_pos and float(q_r[3]) <= -2.42:
                        # Escape R elbow -2.65 rad hard stop on far-SW position-mode poses.
                        eff_wp[0] = max(float(eff_wp[0]), 0.30)
                        eff_wp[1] = max(float(eff_wp[1]), -0.42)
                    elif (not is_pos) and float(q_r[3]) <= -2.54:
                        # Escape R elbow -2.65 rad hard stop on far-SW poses.
                        eff_wp[0] = max(float(eff_wp[0]), 0.27 if is_90cm else 0.24)
                        eff_wp[1] = max(float(eff_wp[1]), -0.50 if is_90cm else -0.52)
                min_y_off = 0.34 - 0.06 * resist_s1
                p_tgt = p_tk + r_eff @ eff_wp
                if is_90cm and s1_stalled_c1 and clip1_done and wp_i >= 2:
                    p_l_s1_p, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                    p_tgt[0] = max(float(p_tgt[0]), float(p_l_s1_p[0]) + 0.145)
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
                            if is_90cm and clip1_done:
                                lost_grip_abort = True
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

                if is_90cm:
                    tilt_thr = 0.95 + 0.15 * resist_s1
                    tilt_hold = 1.35 + 0.25 * resist_s1
                else:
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
                tfn_l_min_s1 = (
                    20.0
                    if (
                        is_90cm
                        and self._s1_far_north
                        and clip1_done
                        and s1_stiff_live >= 0.5
                        and s1_col13_slip_latched
                        and tilt < 0.30
                        and int(sm["ear_broken"]) == 8
                        and sm["active_cols"]
                        and max(sm["active_cols"]) == 13
                    )
                    else 27.0
                )
                if wp_i >= 2 and tfn_l < tfn_l_min_s1 and fm > 18.0:
                    v_sc = min(v_sc, 0.06)
                if is_90cm:
                    if tfn_l > 44.0:
                        v_sc = min(v_sc, 0.0)
                    elif tfn_l > 41.0:
                        v_sc = min(v_sc, 0.25)
                    if wp_i == 1 and tfn_l < 18.0 and fm > 20.0:
                        v_sc = min(v_sc, 0.10)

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
                    v_cmd = (0.16 if is_pos else (0.12 if is_90cm else 0.095)) * u_uw
                else:
                    v_cmd = np.zeros(3, dtype=np.float64)

                if is_90cm and wp_i == 0:
                    tfn_r_ear = float(task._filtered_tank_fn.get("R", 0.0))
                    if tfn_r_ear > 14.0:
                        # Bias pull outward (+X tank) if R jaw presses the +X sidewall
                        # during ear pry so R never shoves the tank West or spikes brace > 52 N.
                        v_cmd = (
                            v_cmd
                            + min(0.32, 0.022 * (tfn_r_ear - 14.0)) * (r_eff[:, 0])
                        )
                s1_block_uncurl = False
                if is_90cm and clip1_done and wp_i >= 2:
                    p_l_oa_v, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                    dx_rl_s1 = float(p_tcp[0]) - float(p_l_oa_v[0])
                    x_sep_req = 0.145 if s1_stalled_c1 else 0.04
                    if dx_rl_s1 < x_sep_req:
                        # Keep R East of L's elbow/wrist (g222/g224) post-Clip-1 on stalled
                        # pulls or emergency close passes without perturbing normal arcs.
                        v_cmd = np.asarray(v_cmd, dtype=np.float64).copy()
                        v_cmd[0] = max(float(v_cmd[0]), 0.30 if s1_stalled_c1 else 0.24)
                        v_cmd[2] = max(float(v_cmd[2]), 0.14 if s1_stalled_c1 else 0.10)
                        if s1_stalled_c1 and dx_rl_s1 < 0.07:
                            s1_block_uncurl = True

                if wp_i == 0:
                    w_cmd = 2.6 * rotmat_to_rotvec((r_eff @ rot_pry_loc) @ r_tcp.T)
                elif wp_i == 1:
                    w_cmd = 1.6 * rotmat_to_rotvec((r_eff @ rot_r0_loc) @ r_tcp.T)
                elif (
                    (not clip1_done)
                    and abs(float(q_r[4])) < (2.95 if is_90cm else 2.72)
                    and abs(float(q_r[5])) < 1.54
                    and float(p_tcp[2] - th) >= self.cfg.ear_curl_min_z_above_table_m
                ):
                    use_stiff_curl = ear_stiff_90
                    rot_curl_eff = (
                        rot_curl_stiff_loc if use_stiff_curl else rot_curl_loc
                    )
                    w_cmd = 2.0 * rotmat_to_rotvec((r_eff @ rot_curl_eff) @ r_tcp.T)
                elif (
                    clip1_done
                    and (not s1_block_uncurl)
                    and wp_i >= 2
                    and float(q_r[3]) > (-2.10 if (is_pos and wp_i >= 3) else -2.02)
                ):
                    # Half-uncurl toward +6 deg when elbow is open (q3 > -2.02 rad)
                    # so R_elbow_yaw_link lifts clear of the swinging ribbon without folding
                    # wrist toward shoulder.
                    brisk_uncurl = ear_stiff_90
                    w_cmd = (2.8 if brisk_uncurl else 1.5) * rotmat_to_rotvec(
                        (r_eff @ rot_post_clip1_loc) @ r_tcp.T
                    )
                else:
                    w_cmd = None

                s1_wrist_uncurl = False
                if is_90cm and wp_i >= 2:
                    d_fl_s1, _ = self.ik._flex_non_hand_pairs(
                        self.env.data, "R", ("neg_y",), 0.04
                    )
                    if d_fl_s1 < -0.015:
                        # Pure orientation uncurl lifts R_wrist_pitch_link off taut Clip-1 ribbon.
                        s1_wrist_uncurl = True
                        w_cmd = 2.8 * rotmat_to_rotvec(
                            (r_eff @ self._ear_pitch_local(0.0)) @ r_tcp.T
                        )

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
                    if (wp_i == 0 or s1_wrist_uncurl)
                    else (
                        0.36
                        if (ear_stiff_90 and clip1_done and w_cmd is not None)
                        else (0.22 if w_cmd is not None else 0.10)
                    ),
                    safe_margin=(
                        (0.010 if is_pos else 0.014)
                        if wp_i == 0
                        else ((0.010 if is_pos else 0.016) if wp_i == 1 else 0.015)
                    ),
                )
                if is_90cm and wp_i == 0:
                    q_r_live_w0 = self.env.get_arm_qpos("R")
                    dq_w0 = q_r - q_r_live_w0
                    dq_w0_n = float(np.linalg.norm(dq_w0))
                    if dq_w0_n > 0.55:
                        q_r = q_r_live_w0 + (0.55 / dq_w0_n) * dq_w0
                bleed_tilt_thr = 1.75 if is_90cm else 2.30
                if tilt > bleed_tilt_thr and tilt >= prev_tilt_s1 - 0.005 and fm > 15.0:
                    # Emergency rate-gated MIT spring bleed on nascent Stage-1 tips.
                    q_r_live = self.env.get_arm_qpos("R")
                    q_r = q_r + 0.24 * (q_r_live - q_r)
                s1_tilt_drop = (prev_tilt_s1 - tilt) > 0.08 and max(
                    tilt, prev_tilt_s1
                ) > 0.25
                prev_tilt_s1 = tilt

                g_m = float(self.env.read_gripper_open_frac()[1])
                s1_tight_grip = (far_ne_ear_start or s1_stalled_c1) and wp_i >= 2
                s1_grip_thr = 310.0 if s1_tight_grip else 280.0
                s1_op_floor = 0.00 if s1_tight_grip else 0.015
                if float(jaw_now["total_force_n"]) < s1_grip_thr:
                    open_r = max(s1_op_floor, min(open_r - 0.030, g_m - 0.10))

                self.env.command_arm("R", q_r)
                self.env.command_gripper("R", open_r)
                f1_thr = 0.90
                f1_ov = (
                    min(
                        42.0 if is_90cm else 46.5,
                        br1_nom + (5.5 if is_90cm else 8.0) * (tilt - f1_thr),
                    )
                    if tilt > f1_thr
                    else None
                )
                # Prioritized normal-over-tangential force allocation: smoothly taper anti-yaw
                # shear FF over 35..38.5 N (90 cm) / 37.5..40.5 N (95 cm) so L preserves normal
                # anti-tipping preload without hitting primitives.py's 40.5 N cliff.
                f_l_w, _ = _ext_wrench_world(self.env, "L")
                f_l_mag = float(np.linalg.norm(f_l_w))
                s1_rlf_tfn = 42.5 if int(sm["ear_broken"]) < 8 else 39.5
                s1_rlf_mag = 44.5 if int(sm["ear_broken"]) < 8 else 41.5
                s1_rlf_cap = 29.0 if int(sm["ear_broken"]) < 8 else 26.0
                if is_90cm and self.brace.active and s1_tilt_drop:
                    # Cushion L brace when tank lands flat after a Stage-1 tilt/Clip-1 snap.
                    q_l_cur = self.env.get_arm_qpos("L")
                    self.brace._contact_q = self.brace._contact_q + 0.65 * (
                        q_l_cur - self.brace._contact_q
                    )
                    self.brace._force_cmd_n = min(self.brace._force_cmd_n, 16.0)
                    f1_ov = min(16.0 if f1_ov is None else float(f1_ov), 16.0)
                elif (
                    is_90cm
                    and self.brace.active
                    and (tfn_l > s1_rlf_tfn or f_l_mag > s1_rlf_mag)
                ):
                    q_l_cur = self.env.get_arm_qpos("L")
                    self.brace._contact_q = self.brace._contact_q + 0.45 * (
                        q_l_cur - self.brace._contact_q
                    )
                    self.brace._force_cmd_n = min(self.brace._force_cmd_n, s1_rlf_cap)
                    f1_ov = min(
                        s1_rlf_cap if f1_ov is None else float(f1_ov), s1_rlf_cap
                    )
                shear_alpha = (
                    float(np.clip(1.0 - (f_l_mag - 35.0) / 3.5, 0.15, 1.0))
                    if is_90cm
                    else float(np.clip(1.0 - (f_l_mag - 37.5) / 3.0, 0.25, 1.0))
                )
                s1_fw_gain = 0.42 if (is_90cm and wp_i >= 2) else 0.28
                if (
                    s1_anchor_base is not None
                    and wp_i >= 2
                    and self.brace.active
                    and self.brace._anchor_local_3 is not None
                ):
                    p_l_tcp_w, r_l_tcp_w = self.env.get_site_pose(
                        self.env.tcp_site_id["L"]
                    )
                    p_l_bev_w = p_l_tcp_w + r_l_tcp_w @ SILICONE_BEVEL_OFFSET_IN_TCP
                    p_l_bev_loc = r_tk.T @ (p_l_bev_w - p_tk)
                    dx_bias = 0.0
                    x_lo_b = 0.118 if s1_stalled_c1 else 0.110
                    if float(p_l_bev_loc[0]) < x_lo_b:
                        dx_max = (
                            0.013
                            if s1_stalled_c1
                            else (
                                (
                                    0.007
                                    if (clip1_done and dyaw > math.radians(13.0))
                                    else 0.004
                                )
                                if ear_stiff_90
                                else 0.003
                            )
                        )
                        dx_bias = min(dx_max, 1.0 * (x_lo_b - float(p_l_bev_loc[0])))
                    elif float(p_l_bev_loc[0]) > 0.132:
                        dx_bias = -min(0.006, 1.0 * (float(p_l_bev_loc[0]) - 0.132))
                    self.brace._anchor_local_3 = s1_anchor_base + np.array(
                        [dx_bias, 0.0, 0.0], dtype=np.float64
                    )

                brace_hold(
                    fm=(None if tilt > 1.80 else fm),
                    fw=(s1_fw_gain * shear_alpha) * fw,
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

            if lost_grip_abort or s1_early_done:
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

        if (
            s1_anchor_base is not None
            and self.brace.active
            and self.brace._anchor_local_3 is not None
        ):
            self.brace._anchor_local_3 = s1_anchor_base.copy()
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
        is_90cm_ho = self.env.station_spec.kind == StationKind.FRONT_90CM

        _orig_brace_hold = brace_hold
        _l_ho_lifted = [False]
        _l_ho_lift_ticks = [0]
        _q_l_ho_hold: list[np.ndarray | None] = [None]

        def _ho_brace_hold(
            fm: float | None = None,
            fw: np.ndarray | None = None,
            f_ov: float | None = None,
        ) -> float:
            if (
                is_90cm_ho
                and self._s1_far_north
                and self.brace.active
                and self.brace.arm == "L"
            ):
                has_sl, _, _, _, soft_fn_sl, _ = self._soft_zone_contact_state("L")
                if not _l_ho_lifted[0] and has_sl and soft_fn_sl > 1.5:
                    fw_r_ho, _ = _ext_wrench_world(self.env, "R")
                    _, _, _, tilt_ho = self.env.get_tank_pose_se2()
                    if float(np.linalg.norm(fw_r_ho)) < 12.0 and tilt_ho < 0.35:
                        _l_ho_lifted[0] = True
                        _q_l_ho_hold[0] = self.env.get_arm_qpos("L").copy()
                if _l_ho_lifted[0]:
                    q_l_ho = (
                        _q_l_ho_hold[0]
                        if _q_l_ho_hold[0] is not None
                        else self.env.get_arm_qpos("L").copy()
                    )
                    if _l_ho_lift_ticks[0] < 16 and (has_sl or _l_ho_lift_ticks[0] < 8):
                        q_l_ho = self.ik.step_differential_ik(
                            "L",
                            0.07 * self.brace.normal,
                            np.zeros(3, dtype=np.float64),
                            site_kind=self.brace.site_kind,
                            dt=0.02,
                            max_dq_rad=0.012,
                            check_clearance=False,
                            allow_tank_contact=True,
                            q_cur=q_l_ho,
                            rot_weight=0.0,
                        )
                        _l_ho_lift_ticks[0] += 1
                    _q_l_ho_hold[0] = q_l_ho.copy()
                    self.brace._contact_q = q_l_ho.copy()
                    self.brace.q_cmd = q_l_ho.copy()
                    self.brace._force_cmd_n = 0.0
                    self.env.command_arm("L", q_l_ho, hold_contact=False)
                    self.env.command_gripper("L", self.brace.grip_open_frac)
                    return 0.0
            return _orig_brace_hold(fm=fm, fw=fw, f_ov=f_ov)

        brace_hold = _ho_brace_hold
        if (
            is_90cm_ho
            and int(getattr(self, "_l_steer_ticks", 0)) >= 16
            and self.brace.active
            and self.brace.arm == "L"
        ):
            # Neutralize Stage-1 wrist steering bias before R releases so L never
            # twists the tank during handoff.
            _, r_l_ho = self.env.get_site_pose(self.env.tcp_site_id["L"])
            self.brace.rot_target = r_l_ho.copy()
            self.brace._wrist_lock_q = self.env.get_arm_qpos("L")[4:7].copy()
        fw_ho, _ = _ext_wrench_world(self.env, "R")
        fm_ho = float(np.linalg.norm(fw_ho))
        taut_ribbon = (obs_stiff >= 0.5) or fm_ho > (6.0 if is_90cm_ho else 10.0)
        if taut_ribbon:
            p_r_sl0, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
            p_r_slack = np.array(
                [
                    min(float(p_r_sl0[0]) + 0.02, self.cfg.max_world_x_m),
                    float(p_r_sl0[1]),
                    max(
                        float(p_r_sl0[2]) - (0.09 if is_90cm_ho else 0.05),
                        th + (0.30 if is_90cm_ho else 0.34),
                    ),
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
                max_steps=14 if is_90cm_ho else 6,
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
            max_ticks=24 if is_90cm_ho else 18,
            open_done_frac=0.96 if is_90cm_ho else 0.90,
        )
        if is_90cm_ho:
            # Only if the peeled ribbon is actively resting on R's open jaw (> 3.5 N),
            # slide R's open jaws back out along the open-mouth exit axis (-z_tcp)
            # while L brace holds until the ribbon drops off (< 2.2 N).
            fw_ex0, _ = _ext_wrench_world(self.env, "R")
            if float(np.linalg.norm(fw_ex0)) > 3.5:
                p_r_ex0, r_r_ex0 = self.env.get_site_pose(self.env.tcp_site_id["R"])
                z_jaw_w = r_r_ex0[:, 2]
                u_exit = _normalize(
                    np.array(
                        [
                            max(0.25, float(-z_jaw_w[0])),
                            min(-0.65, float(-z_jaw_w[1])),
                            min(-0.18, float(-z_jaw_w[2])),
                        ],
                        dtype=np.float64,
                    ),
                    np.array([0.35, -0.90, -0.25], dtype=np.float64),
                )
                free_streak = 0
                for _ in range(30):
                    p_r_ex, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
                    fw_ex, _ = _ext_wrench_world(self.env, "R")
                    fm_ex = float(np.linalg.norm(fw_ex))
                    d_ex = float(np.linalg.norm(p_r_ex - p_r_ex0))
                    if fm_ex < 2.2:
                        free_streak += 1
                        if free_streak >= 2:
                            break
                    else:
                        free_streak = 0
                    if d_ex >= 0.14 and fm_ex < 3.0:
                        break
                    v_ex = 0.28 * u_exit
                    p_l_ex, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                    if float(p_r_ex[0]) < float(p_l_ex[0]) + 0.06:
                        # Clear vertically above L_elbow_yaw_link (g222) before sliding East.
                        v_ex = np.array([0.0, 0.0, 0.25], dtype=np.float64)
                    if (
                        float(p_r_ex[0]) >= self.cfg.max_world_x_m - 0.02
                        and v_ex[0] > 0.0
                    ):
                        v_ex[0] = 0.0
                    if float(p_r_ex[1]) <= float(base_pos[1]) + 0.34 and v_ex[1] < 0.0:
                        v_ex[1] = 0.0
                    if float(p_r_ex[2]) <= th + 0.24 and v_ex[2] < 0.0:
                        v_ex[2] = 0.0
                    if float(np.linalg.norm(v_ex)) < 0.02:
                        break
                    q_r = self.ik.step_differential_ik(
                        "R",
                        v_ex,
                        None,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.045,
                        check_clearance=True,
                        allow_tank_contact=False,
                        q_cur=q_r,
                        rot_weight=0.08,
                        safe_margin=0.016,
                    )
                    self.env.command_arm("R", q_r)
                    self.env.command_gripper("R", 1.0)
                    brace_hold(f_ov=30.0)
                    step_cb(SkillPhase.RETREAT)
        p_r0, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
        if is_90cm_ho:
            p_l0_ho, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
            if float(p_r0[0]) < float(p_l0_ho[0]) + 0.04:
                # If R ended Stage 1 West of L_elbow_yaw_link (g222), lift vertically
                # first so clearing East to p_r_clr never brushes L's forearm.
                p_r_up = p_r0 + np.array([0.0, 0.0, 0.12], dtype=np.float64)
                q_r = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    "R",
                    p_r_up,
                    None,
                    "tcp",
                    1.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_speed_mps=0.35,
                    pos_tol_m=0.025,
                    max_steps=16,
                    allow_tank_contact=False,
                    safe_margin=0.022,
                    brace_hold_cb=lambda: brace_hold(f_ov=30.0),
                )
                p_r0, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
        p_r_clr = np.array(
            [
                min(
                    max(
                        float(p_r0[0]) + (0.08 if is_90cm_ho else 0.02),
                        float(base_pos[0]) + 0.24 if is_90cm_ho else -9.0,
                    ),
                    self.cfg.max_world_x_m,
                ),
                max(
                    float(p_r0[1]),
                    float(base_pos[1]) + 0.42 if is_90cm_ho else -9.0,
                ),
                max(
                    min(
                        float(p_r0[2]) + (0.12 if is_90cm_ho else 0.08),
                        th + 0.66,
                    ),
                    th + 0.66 if is_90cm_ho else -9.0,
                ),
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
            max_steps=34 if is_90cm_ho else 16,
            allow_tank_contact=False,
            safe_margin=0.020,
            brace_hold_cb=lambda: brace_hold(f_ov=30.0 if is_90cm_ho else 28.0),
        )
        if is_90cm_ho:
            # If the peeled ribbon is still hooked on R's open jaw at far-East p_r_clr
            # (||fR|| > 2.5 N), pitch R's open jaws nose-down while L brace still holds
            # so gravity drops the ribbon cleanly East of the tank before L releases.
            fw_clr, _ = _ext_wrench_world(self.env, "R")
            if float(np.linalg.norm(fw_clr)) > 2.5:
                rot_dump = tool_rot(
                    np.array([0.25, -0.35, -0.90], dtype=np.float64),
                    np.array([0.0, 1.0, 0.0], dtype=np.float64),
                )
                free_clr = 0
                for _ in range(36):
                    fw_d, _ = _ext_wrench_world(self.env, "R")
                    if float(np.linalg.norm(fw_d)) < 1.5:
                        free_clr += 1
                        if free_clr >= 2:
                            break
                    else:
                        free_clr = 0
                    p_rd, r_rd = self.env.get_site_pose(self.env.tcp_site_id["R"])
                    x_dump_tgt = min(
                        max(float(p_r_clr[0]), float(base_pos[0]) + 0.34),
                        self.cfg.max_world_x_m - 0.02,
                    )
                    y_dump_tgt = max(float(p_r_clr[1]), float(base_pos[1]) + 0.44)
                    z_dump_tgt = th + 0.72
                    v_d = np.array(
                        [
                            float(
                                np.clip(
                                    3.5 * (x_dump_tgt - float(p_rd[0])), -0.02, 0.16
                                )
                            ),
                            float(
                                np.clip(
                                    3.5 * (y_dump_tgt - float(p_rd[1])), -0.04, 0.16
                                )
                            ),
                            float(
                                np.clip(
                                    3.0 * (z_dump_tgt - float(p_rd[2])), -0.02, 0.12
                                )
                            ),
                        ],
                        dtype=np.float64,
                    )
                    w_d = np.clip(3.0 * rotmat_to_rotvec(rot_dump @ r_rd.T), -2.2, 2.2)
                    q_r = self.ik.step_differential_ik(
                        "R",
                        v_d,
                        w_d,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.055,
                        check_clearance=True,
                        allow_tank_contact=False,
                        q_cur=q_r,
                        rot_weight=0.25,
                        safe_margin=0.028,
                    )
                    self.env.command_arm("R", q_r)
                    self.env.command_gripper("R", 1.0)
                    brace_hold(f_ov=30.0)
                    step_cb(SkillPhase.RETREAT)
        self.brace.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.brace.release(step_cb, hold_other_arm_q=q_r)

        # Lift L cleanly above the 29 cm tank dome (forward & below head_pitch_link) before traversing West.
        # Keep L jaws closed during 90 cm retreat so open fingers never hook the hanging ribbon.
        p_l_now, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
        ho_l_grip = 0.0 if is_90cm_ho else 1.0
        l_near_head = is_90cm_ho and float(p_l_now[1]) < float(base_pos[1]) + 0.62
        p_l_up = np.array(
            [
                float(p_l_now[0]) - (0.08 if l_near_head else 0.06),
                float(p_l_now[1]) + (0.09 if l_near_head else 0.06),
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
            ho_l_grip,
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
            [
                float(base_pos[0]) - 0.44,
                float(base_pos[1]) + (0.42 if is_90cm_ho else 0.34),
                th + (0.54 if is_90cm_ho else 0.56),
            ],
            dtype=np.float64,
        )
        q_l = _move_cartesian_guarded(
            self.env,
            self.ik,
            "L",
            p_l_park,
            None,
            "tcp",
            ho_l_grip,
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
            if (
                self._s1_far_north
                and (not front_avail)
                and int(self.env.task.metrics.clips_broken) < 2
            ):
                front_avail = [c for c in active_cols if c >= 8]
            if front_avail:
                avail = front_avail
        else:
            spear_avail = [c for c in avail if c <= 7]
            if spear_avail:
                avail = spear_avail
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
                    self.env.station_spec.kind != StationKind.FRONT_90CM
                    and obs_stiff < 0.5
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

    def _recenter_r_brace_mid_peel(
        self,
        q_l: np.ndarray,
        open_l: float,
        brace_hold: Callable[..., float],
        step_cb: Callable[[SkillPhase], None],
        *,
        phase: SkillPhase,
        force_park: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, bool]:
        """Pause L gently, lift R cleanly off tank, recenter on long_X_A, and feather-touch down.

        Keeps L jaws closed throughout so the flash grip is never lost; bleeds L tension below
        11 N before R lifts so the tank stays stationary with zero recontact slams.
        """
        task = self.env.task
        th = float(self.env.station_spec.table_height_m)
        _, u_fwd, u_left, _ = self.env.get_base_frame()
        fwd_rc = _normalize(0.81 * u_fwd + 0.58 * u_left)

        # 0. Helper to find a collision-free reland target on live long_X_A.
        clips_done_rc = int(task.metrics.clips_broken) >= 3
        n_lift = self.brace.normal.copy()
        base_p_rc, _, _, _ = self.env.get_base_frame()

        def _find_reland_target(
            q_seed: np.ndarray, check_flex: bool
        ) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
            p_tk_rc_y = float(self.env.data.xpos[task.tank_body][1])
            _, _, yaw_rc_now, _ = self.env.get_tank_pose_se2()
            south_shifted_rc = (
                self._s1_far_north and p_tk_rc_y < float(base_p_rc[1]) + 0.88
            )
            if south_shifted_rc:
                cand_xys = (
                    (-0.142, -0.252),
                    (-0.145, -0.252),
                    (-0.140, -0.250),
                    (-0.142, -0.268),
                    (-0.140, -0.266),
                    (-0.145, -0.271),
                    (-0.140, -0.280),
                    (-0.135, -0.275),
                )
            elif self._s1_far_north:
                cand_xys = (
                    (-0.142, -0.268),
                    (-0.140, -0.266),
                    (-0.145, -0.271),
                    (-0.140, -0.280),
                    (-0.135, -0.275),
                    (-0.142, -0.252),
                    (-0.145, -0.252),
                )
            else:
                cand_xys = (
                    (-0.142, -0.268),
                    (-0.140, -0.266),
                    (-0.145, -0.271),
                    (-0.140, -0.280),
                    (-0.135, -0.275),
                )
            cand_fwds_list: list[np.ndarray] = [
                fwd_rc,
                _normalize(0.84 * u_fwd + 0.54 * u_left),
            ]
            if self._s1_far_north and abs(float(yaw_rc_now)) > math.radians(8.0):
                yc_rc = float(
                    np.clip(yaw_rc_now, -math.radians(14.0), math.radians(14.0))
                )
                c_rc, s_rc = math.cos(yc_rc), math.sin(yc_rc)
                rz_rc = np.array(
                    [[c_rc, -s_rc, 0.0], [s_rc, c_rc, 0.0], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                cand_fwds_list.append(_normalize(rz_rc @ fwd_rc, fwd_rc))
            cand_fwds = tuple(cand_fwds_list)

            def _is_valid_reland(pos_err_m: float, det_chk: dict[str, float]) -> bool:
                return (
                    pos_err_m <= 0.018
                    and det_chk["d_torso"] >= 0.022
                    and det_chk["d_self"] >= 0.010
                    and det_chk["d_other_arm"] >= 0.012
                    and det_chk["d_tank_non_hand"] >= 0.008
                    and det_chk["d_tank_metal"] >= 0.001
                    and det_chk["d_conveyor"] >= 0.010
                    and det_chk["d_table"] >= 0.010
                    and ((not check_flex) or det_chk.get("d_flex", 1.0) >= 0.006)
                )

            # Pass 1: preserve local branch from q_seed (zero branch jump when torso-safe).
            hits_rc: list[tuple[np.ndarray, np.ndarray]] = []
            for c_xy in cand_xys:
                hit_c = self.env.raycast_tank_surface_local(
                    c_xy[0], c_xy[1], normal_out=True
                )
                if hit_c is None:
                    continue
                p_s, n_s = hit_c
                hits_rc.append((p_s, n_s))
                for c_fwd in cand_fwds:
                    rot_c = self.ik.bevel_brace_orientation(
                        n_s,
                        "R",
                        pitch_rad=-math.radians(54.5),
                        forward_hint=c_fwd,
                    )
                    p_t = p_s - rot_c @ SILICONE_BEVEL_OFFSET_IN_TCP
                    ik_c = self.ik.solve_arm_ik(
                        "R",
                        p_t,
                        rot_c,
                        site_kind="tcp",
                        q_init=q_seed,
                        q_ref_bias=q_seed,
                        rot_weight=0.5,
                        max_iters=40,
                        check_clearance=False,
                        allow_tank_contact=True,
                        allow_reseed=False,
                    )
                    if self._s1_far_north and float(ik_c.pos_err_m) > 0.018:
                        ik_c2 = self.ik.solve_arm_ik(
                            "R",
                            p_t,
                            rot_c,
                            site_kind="tcp",
                            q_init=q_seed,
                            q_ref_bias=None,
                            rot_weight=0.5,
                            max_iters=40,
                            check_clearance=False,
                            allow_tank_contact=True,
                            allow_reseed=True,
                        )
                        if float(ik_c2.pos_err_m) < float(ik_c.pos_err_m):
                            ik_c = ik_c2
                    _, det_c, *_ = self.ik.clearance_breakdown(
                        ik_c.q,
                        "R",
                        allow_tank_contact=True,
                        avoid_flex_sides=("neg_y",) if check_flex else (),
                    )
                    if _is_valid_reland(float(ik_c.pos_err_m), det_c):
                        return True, p_t, n_s, rot_c, ik_c.q.copy(), False

            # Pass 2 fallback: when local branch is torso-pinched, search CCW elbow-out
            # hints (50..100 deg) with upright reseed and pick maximum torso clearance.
            cand_fwds_ccw = [
                _normalize(
                    math.cos(math.radians(a)) * u_fwd
                    + math.sin(math.radians(a)) * u_left,
                    fwd_rc,
                )
                for a in (50.0, 62.0, 74.0, 86.0, 100.0)
            ]
            best_fb: (
                tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
            ) = None
            for p_s, n_s in hits_rc:
                for c_fwd in cand_fwds_ccw:
                    rot_c = self.ik.bevel_brace_orientation(
                        n_s,
                        "R",
                        pitch_rad=-math.radians(54.5),
                        forward_hint=c_fwd,
                    )
                    p_t = p_s - rot_c @ SILICONE_BEVEL_OFFSET_IN_TCP
                    ik_c2 = self.ik.solve_arm_ik(
                        "R",
                        p_t,
                        rot_c,
                        site_kind="tcp",
                        q_init=UPRIGHT_ERGO_SEED["R"],
                        q_ref_bias=None,
                        rot_weight=0.45,
                        max_iters=45,
                        check_clearance=False,
                        allow_tank_contact=True,
                        allow_reseed=True,
                    )
                    _, det_c2, *_ = self.ik.clearance_breakdown(
                        ik_c2.q,
                        "R",
                        allow_tank_contact=True,
                        avoid_flex_sides=("neg_y",) if check_flex else (),
                    )
                    if (
                        _is_valid_reland(float(ik_c2.pos_err_m), det_c2)
                        and float(det_c2["d_other_arm"]) >= 0.045
                    ):
                        clr_c = min(
                            float(det_c2["d_torso"]), float(det_c2["d_other_arm"])
                        )
                        if clr_c >= 0.045:
                            return True, p_t, n_s, rot_c, ik_c2.q.copy(), True
                        if best_fb is None or clr_c > best_fb[0]:
                            best_fb = (clr_c, p_t, n_s, rot_c, ik_c2.q.copy())
            if best_fb is not None:
                return True, best_fb[1], best_fb[2], best_fb[3], best_fb[4], True
            return (
                False,
                np.zeros(3, dtype=np.float64),
                n_lift,
                self.brace.rot_target.copy(),
                q_seed.copy(),
                False,
            )

        # Pre-check BEFORE lifting R so we never abandon R during CLIP_POP.
        p_t0 = np.zeros(3, dtype=np.float64)
        n_s0 = n_lift
        rot_c0 = self.brace.rot_target.copy()
        used_pass2_0 = False
        if not force_park:
            can_reland0, p_t0, n_s0, rot_c0, q_ik0, used_pass2_0 = _find_reland_target(
                self.env.get_arm_qpos("R").copy(), check_flex=clips_done_rc
            )
            if (not can_reland0) and (not clips_done_rc):
                return q_l, None, True
        else:
            q_ik0 = self.env.get_arm_qpos("R").copy()

        # 1. Bleed L elastic spring below 6 N and tilt below 0.25 deg while R keeps
        # firm hold (28 N while fm > 10 N or tilt > 0.8 deg) without spiking > 52 N.
        if self.brace.active:
            tfn_r_b0 = float(task._filtered_tank_fn.get("R", 0.0))
            _, _, _, tilt_b0 = self.env.get_tank_pose_se2()
            if tfn_r_b0 > 36.0 and tilt_b0 < 0.9:
                q_r_b0 = self.env.get_arm_qpos("R")
                self.brace._contact_q = self.brace._contact_q + 0.40 * (
                    q_r_b0 - self.brace._contact_q
                )
                self.brace._force_cmd_n = min(self.brace._force_cmd_n, 24.0)
        _, _, _, prev_tilt_u = self.env.get_tank_pose_se2()
        skip_step1_park = bool(force_park and prev_tilt_u <= 1.2)
        if skip_step1_park:
            # Smoothly relax L MIT spring windup in place over 4 ticks before lifting R
            # so L neither drifts East into R_jaw1_silicone_back_col nor spikes ext force.
            for _ in range(4):
                q_l_live_fp = self.env.get_arm_qpos("L")
                dq_fp = np.clip(q_l_live_fp - q_l, -0.10, 0.10)
                q_l = q_l + dq_fp
                self.env.command_arm("L", q_l)
                self.env.command_gripper("L", open_l)
                brace_hold(f_ov=18.0)
                step_cb(phase)
        for _ in range(0 if skip_step1_park else 20):
            fw_u, _ = _ext_wrench_world(self.env, "L")
            fm_u = float(np.linalg.norm(fw_u))
            _, _, _, tilt_u = self.env.get_tank_pose_se2()
            tilt_falling_u = (prev_tilt_u - tilt_u) > 0.06
            prev_tilt_u = tilt_u
            if fm_u <= 6.0 and tilt_u <= 0.25:
                break
            p_l_u, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
            v_u = -0.20 * (fw_u / max(fm_u, 1.0)) if fm_u > 3.0 else np.zeros(3)
            if float(p_l_u[2]) <= th + 0.24 and float(v_u[2]) < 0.0:
                v_u[2] = 0.0
            if tilt_u > 1.2 and fm_u > 12.0:
                q_l_live_u = self.env.get_arm_qpos("L")
                q_l = q_l + 0.30 * (q_l_live_u - q_l)
            _, det_u, *_ = self.ik.clearance_breakdown(
                self.env.data, "L", allow_tank_contact=True
            )
            if force_park or float(det_u.get("d_other_arm", 1.0)) < 0.045:
                v_u = np.zeros(3, dtype=np.float64)
                q_l_live_u = self.env.get_arm_qpos("L")
                q_l = q_l + 0.35 * (q_l_live_u - q_l)
            elif float(det_u.get("d_tank_metal", 1.0)) < 0.025 and float(v_u[1]) > 0.0:
                # Never drive L_base_cam_bracket_col Northward into the tank hull while
                # bleeding South peel tension; bleed via joint spring relaxation instead.
                v_u[1] = 0.0
                q_l_live_u = self.env.get_arm_qpos("L")
                q_l = q_l + 0.35 * (q_l_live_u - q_l)
            q_l = self.ik.step_differential_ik(
                "L",
                v_u,
                None,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.045,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_l,
                rot_weight=0.08,
                safe_margin=0.014,
            )
            self.env.command_arm("L", q_l)
            self.env.command_gripper("L", open_l)
            if self.brace.active and tilt_falling_u:
                self.brace._force_cmd_n = min(self.brace._force_cmd_n, 16.0)
            brace_hold(
                f_ov=14.0
                if (tilt_falling_u or (fm_u <= 10.0 and tilt_u <= 0.8))
                else 28.0
            )
            step_cb(phase)
        if not skip_step1_park:
            q_l = self.env.get_arm_qpos("L").copy()

        # 2. Bleed R preload to live qpos and lift straight up +42 mm along surface normal.
        q_r = self.env.get_arm_qpos("R").copy()
        for _ in range(2):
            self.env.command_arm("R", q_r, hold_contact=True)
            self.env.command_gripper("R", 0.0)
            self.env.command_arm("L", q_l)
            self.env.command_gripper("L", open_l)
            step_cb(phase)
        for _ in range(12):
            q_r = self.ik.step_differential_ik(
                "R",
                0.18 * n_lift,
                np.zeros(3, dtype=np.float64),
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.030,
                check_clearance=True,
                allow_tank_contact=True,
                q_cur=q_r,
                rot_weight=0.0,
                safe_margin=0.012,
            )
            self.env.command_arm("R", q_r, hold_contact=True)
            self.env.command_gripper("R", 0.0)
            self.env.command_arm("L", q_l)
            self.env.command_gripper("L", open_l)
            step_cb(phase)

        def _park_r_high_east() -> np.ndarray:
            p_r_pk0, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
            base_p, _, _, _ = self.env.get_base_frame()
            p_r_pk = np.array(
                [
                    min(
                        max(float(p_r_pk0[0]) + 0.18, float(base_p[0]) + 0.28),
                        self.cfg.max_world_x_m,
                    ),
                    max(float(p_r_pk0[1]) + 0.04, float(base_p[1]) + 0.52),
                    max(float(p_r_pk0[2]) + 0.18, th + 0.62),
                ],
                dtype=np.float64,
            )
            q_pk = _move_cartesian_guarded(
                self.env,
                self.ik,
                "R",
                p_r_pk,
                None,
                "tcp",
                0.0,
                phase,
                step_cb,
                max_speed_mps=0.38,
                pos_tol_m=0.025,
                max_steps=42,
                allow_tank_contact=False,
                safe_margin=0.016,
                hold_other_arm_q=q_l,
            )
            self.brace.active = False
            self.brace.q_cmd = q_pk.copy()
            return q_pk

        if force_park:
            q_r_park = _park_r_high_east()
            return q_l, q_r_park, False

        # Re-raycast live settled tank AFTER Step 1/2 using q_ik0 seed so IK converges cleanly.
        can_reland, p_tcp_tgt, n_surf, rot_tgt, q_ik_reland, used_pass2 = (
            _find_reland_target(q_ik0, check_flex=clips_done_rc)
        )
        if not can_reland:
            if not clips_done_rc:
                # Fall back to Step-0 verified target during CLIP_POP rather than parking R.
                can_reland = True
                p_tcp_tgt, n_surf, rot_tgt, q_ik_reland, used_pass2 = (
                    p_t0,
                    n_s0,
                    rot_c0,
                    q_ik0,
                    used_pass2_0,
                )
            else:
                q_r_park = _park_r_high_east()
                return q_l, q_r_park, False

        # 3. Glide in free air to +34 mm above live p_tcp_tgt (clear of draped ribbon).
        p_hov_rc = p_tcp_tgt + 0.034 * n_surf
        if used_pass2 or used_pass2_0:
            self._r_used_pass2 = True
        if (used_pass2 or used_pass2_0) and float(
            np.max(np.abs(q_ik_reland - q_r))
        ) > 0.25:
            p_hov_js = p_tcp_tgt + 0.046 * n_surf
            ik_hov_rc = self.ik.solve_arm_ik(
                "R",
                p_hov_js,
                rot_tgt,
                site_kind="tcp",
                q_init=q_ik_reland,
                q_ref_bias=q_ik_reland,
                rot_weight=0.45,
                max_iters=35,
                check_clearance=False,
                allow_tank_contact=True,
                allow_reseed=False,
            )
            if float(ik_hov_rc.pos_err_m) <= 0.025:
                q_hov_tgt = ik_hov_rc.q.copy()
                mid_close = False
                for a_chk in (0.25, 0.50, 0.75):
                    q_mid_rc = (1.0 - a_chk) * q_r + a_chk * q_hov_tgt
                    _, det_mid_rc, *_ = self.ik.clearance_breakdown(
                        q_mid_rc, "R", allow_tank_contact=False
                    )
                    if (
                        min(
                            float(det_mid_rc.get("d_tank_hand", 1.0)),
                            float(det_mid_rc.get("d_tank_non_hand", 1.0)),
                            float(det_mid_rc.get("d_tank_metal", 1.0)),
                        )
                        < 0.012
                    ):
                        mid_close = True
                        break
                if mid_close:
                    for _ in range(10):
                        q_r = self.ik.step_differential_ik(
                            "R",
                            np.array([0.0, 0.0, 0.20], dtype=np.float64),
                            np.zeros(3, dtype=np.float64),
                            site_kind="tcp",
                            dt=0.02,
                            max_dq_rad=0.035,
                            check_clearance=True,
                            allow_tank_contact=True,
                            q_cur=q_r,
                            rot_weight=0.0,
                            safe_margin=0.010,
                        )
                        self.env.command_arm("R", q_r)
                        self.env.command_gripper("R", 0.0)
                        self.env.command_arm("L", q_l)
                        self.env.command_gripper("L", open_l)
                        step_cb(phase)
                for _ in range(45):
                    dq_js = q_hov_tgt - q_r
                    max_dq_js = float(np.max(np.abs(dq_js)))
                    if max_dq_js < 0.025:
                        break
                    step_js = dq_js * min(1.0, 0.065 / max_dq_js)
                    q_r_cand = q_r + step_js
                    _, det_js, *_ = self.ik.clearance_breakdown(
                        q_r_cand, "R", allow_tank_contact=True
                    )
                    _, det_js_cur, *_ = self.ik.clearance_breakdown(
                        q_r, "R", allow_tank_contact=True
                    )
                    d_tor_js = float(det_js.get("d_torso", 1.0))
                    d_tor_cur = float(det_js_cur.get("d_torso", 1.0))
                    if (
                        (d_tor_js < 0.006 and d_tor_js < d_tor_cur - 0.001)
                        or float(det_js.get("d_self", 1.0)) < 0.008
                        or float(det_js.get("d_other_arm", 1.0)) < 0.006
                        or float(det_js.get("d_tank_non_hand", 1.0)) < 0.006
                        or float(det_js.get("d_table", 1.0)) < 0.006
                    ):
                        break
                    q_r = q_r_cand
                    self.env.command_arm("R", q_r)
                    self.env.command_gripper("R", 0.0)
                    self.env.command_arm("L", q_l)
                    self.env.command_gripper("L", open_l)
                    step_cb(phase)
                for _ in range(4):
                    self.env.command_arm("R", q_r)
                    self.env.command_gripper("R", 0.0)
                    self.env.command_arm("L", q_l)
                    self.env.command_gripper("L", open_l)
                    step_cb(phase)
                q_r = self.env.get_arm_qpos("R").copy()
        for _ in range(18):
            p_cur_r, r_cur_r = self.env.get_site_pose(self.env.tcp_site_id["R"])
            err_h = p_hov_rc - p_cur_r
            dist_h = float(np.linalg.norm(err_h))
            if dist_h < 0.006:
                break
            v_h = min(0.32, 6.0 * dist_h) * (err_h / max(dist_h, 1e-6))
            w_h = np.clip(2.5 * rotmat_to_rotvec(rot_tgt @ r_cur_r.T), -1.0, 1.0)
            q_r = self.ik.step_differential_ik(
                "R",
                v_h,
                w_h,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.030,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_r,
                rot_weight=0.35,
                safe_margin=0.005,
            )
            self.env.command_arm("R", q_r, hold_contact=True)
            self.env.command_gripper("R", 0.0)
            self.env.command_arm("L", q_l)
            self.env.command_gripper("L", open_l)
            step_cb(phase)

        # 4. Gentle feather-touch descent (-0.024 m/s, hold_contact=True) onto settled tank.
        touched = False
        for _ in range(120):
            f_w_r, _ = _ext_wrench_world(self.env, "R")
            tfn_r = float(task._filtered_tank_fn.get("R", 0.0))
            if max(float(np.linalg.norm(f_w_r)), tfn_r) >= 4.5:
                touched = True
                break
            p_cur_r, r_cur_r = self.env.get_site_pose(self.env.tcp_site_id["R"])
            err_tan_r = (p_tcp_tgt - p_cur_r) - float(
                np.dot(p_tcp_tgt - p_cur_r, n_surf)
            ) * n_surf
            v_dn = np.clip(2.4 * err_tan_r, -0.04, 0.04) - 0.024 * n_surf
            w_dn = np.clip(2.0 * rotmat_to_rotvec(rot_tgt @ r_cur_r.T), -0.8, 0.8)
            q_r_cand = self.ik.step_differential_ik(
                "R",
                v_dn,
                w_dn,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.014,
                check_clearance=False,
                allow_tank_contact=True,
                q_cur=q_r,
                rot_weight=0.30,
            )
            _, det_dn, *_ = self.ik.clearance_breakdown(
                q_r_cand, "R", allow_tank_contact=True
            )
            if (
                det_dn["d_torso"] < 0.008
                or det_dn["d_other_arm"] < 0.006
                or det_dn["d_tank_non_hand"] < 0.004
            ):
                break
            q_r = q_r_cand
            self.env.command_arm("R", q_r, hold_contact=True)
            self.env.command_gripper("R", 0.0)
            self.env.command_arm("L", q_l)
            self.env.command_gripper("L", open_l)
            step_cb(phase)

        if not touched:
            f_w_r_end, _ = _ext_wrench_world(self.env, "R")
            tfn_r_end = float(task._filtered_tank_fn.get("R", 0.0))
            if (not clips_done_rc) and max(
                float(np.linalg.norm(f_w_r_end)), tfn_r_end
            ) >= 2.0:
                touched = True
        if not touched:
            q_r_park = _park_r_high_east()
            return q_l, q_r_park, False

        # 6. Settle 3 ticks and re-anchor all CoupledImpedanceBrace state cleanly.
        q_live_r = self.env.get_arm_qpos("R").copy()
        for _ in range(3):
            self.env.command_arm("R", q_live_r, hold_contact=True)
            self.env.command_gripper("R", 0.0)
            self.env.command_arm("L", q_l)
            self.env.command_gripper("L", open_l)
            step_cb(phase)
        q_live_r = self.env.get_arm_qpos("R").copy()
        p_site_live, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
        p_tk2 = self.env.data.xpos[task.tank_body].copy()
        r_tk2 = task.tank_rotmat().copy()
        self.brace.anchor_pos = p_site_live.copy()
        self.brace.normal = n_surf.copy()
        self.brace.rot_target = rot_tgt.copy()
        self.brace._contact_q = q_live_r.copy()
        self.brace._wrist_lock_q = q_live_r[4:7].copy()
        self.brace._anchor_local_3 = r_tk2.T @ (p_site_live - p_tk2)
        self.brace._normal_local_3 = _normalize(
            r_tk2.T @ n_surf, np.array([0.0, 0.0, 1.0], dtype=np.float64)
        )
        self.brace._tank_xy0 = p_tk2[:2].copy()
        self.brace.q_cmd = q_live_r.copy()
        self.brace._force_cmd_n = 12.0
        self.brace._snap_shed_rem = 0
        self.brace._snap_shed_cur_n = 0.0
        self.brace._last_err_pad_tan_norm = 0.0
        for _ in range(10):
            if self._s1_far_north and self._soft_zone_contact_state("R")[0]:
                break
            self.env.command_arm("L", q_l)
            self.env.command_gripper("L", open_l)
            brace_hold(f_ov=24.0)
            step_cb(phase)
        return q_l, None, True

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
        is_90cm_s2_cl = self.env.station_spec.kind == StationKind.FRONT_90CM
        curled_side_lip = (
            is_90cm_s2_cl
            and col <= 9
            and obs_stiff >= 0.5
            and float(np.dot(inw_xy, u_fwd)) < 0.25
        )
        if curled_side_lip:
            # Rotate sideways/curled lip normal Northward so p_pre stays South-clear of p6
            # instead of clamping at x=0.47 on top of the lip.
            inw_xy = _normalize(
                inw_xy + (0.55 - float(np.dot(inw_xy, u_fwd))) * u_fwd, u_fwd
            )
        p_tk_s2_b, _ = self._tank_pose()
        far_ne_s2_bite = (
            is_90cm_s2_cl
            and obs_stiff < 0.5
            and float(p_tk_s2_b[0]) > 0.918
            and float(p_tk_s2_b[1]) > -0.432
        )
        use_deep_s2_bite = (
            is_90cm_s2_cl
            and int(task.metrics.clips_broken) >= 1
            and ((not self._s1_far_north) or col >= 9)
        )
        warm_deep_c10 = (
            use_deep_s2_bite and (not far_ne_s2_bite) and obs_stiff < 0.5 and col == 10
        )
        spear_outer_bite = (
            is_90cm_s2_cl
            and self._s1_far_north
            and col <= 3
            and int(task.metrics.clips_broken) >= 3
        )
        p_raw = (
            (0.94 * p5 + 0.06 * p4)
            if spear_outer_bite
            else (
                (
                    (0.74 * p5 + 0.26 * p4 + 0.002 * inw_xy)
                    if far_ne_s2_bite
                    else (
                        (0.62 * p5 + 0.38 * p4 + 0.009 * inw_xy)
                        if warm_deep_c10
                        else (0.68 * p5 + 0.32 * p4 + 0.007 * inw_xy)
                    )
                )
                if use_deep_s2_bite
                else (0.80 * p5 + 0.20 * p4)
            )
        )
        z_comp = 0.002 if self.env.control_mode == ControlMode.MIT_PHASE4 else 0.0
        p_bite = p_raw + np.array([0.0, 0.0, z_comp], dtype=np.float64)
        p_bite[2] = max(float(p_bite[2]), th + 0.098)

        blends = (
            (-0.35, 0.0, 0.25, 0.55, 0.80, 1.40, 2.40)
            if col <= 3
            else (
                (0.25, 0.55, 0.80, 1.40, 2.40)
                if col <= 5
                else (
                    (
                        (
                            (0.25, 0.55, 0.80, 1.40)
                            if curled_side_lip
                            else (-0.35, 0.0, 0.25, 0.55, 0.80)
                        )
                        if is_90cm_s2_cl
                        else (0.25, 0.55, 0.80)
                    )
                    if col <= 9
                    else (0.0, 0.30, 0.55)
                )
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
        max_bite_err = (
            (0.048 if col <= 2 else 0.028)
            if is_90cm_s2_cl
            else (0.025 if col <= 2 else 0.018)
        )
        used_outer_bite = False
        if (
            is_90cm_s2_cl
            and col <= 3
            and (
                best_ik is None or best_rot is None or best_ik.pos_err_m > max_bite_err
            )
        ):
            # Fall back to outer-lip bite (matching _select_stage2_col) when deep inner bite
            # is blocked by the tank sidewall on far-West spear columns.
            p_bite_outer = 0.72 * p5 + 0.28 * p6 + np.array([0.0, 0.0, z_comp])
            p_bite_outer[2] = max(float(p_bite_outer[2]), th + 0.098)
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
                    p_bite_outer,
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
                    p_bite = p_bite_outer.copy()
                    used_outer_bite = True
                if ik_c.pos_err_m <= 0.008 and ik_c.min_clearance_m >= 0.012:
                    break
        if (
            is_90cm_s2_cl
            and col <= 3
            and (
                best_ik is None or best_rot is None or best_ik.pos_err_m > max_bite_err
            )
        ):
            # Final fallback to hanging outer tip (p6) on strongly CW-rotated -X spears.
            p_bite_tip = 0.25 * p5 + 0.75 * p6 + np.array([0.0, 0.0, z_comp])
            p_bite_tip[2] = max(float(p_bite_tip[2]), th + 0.100)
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
                    p_bite_tip,
                    rot_c,
                    site_kind="tcp",
                    q_init=UPRIGHT_ERGO_SEED["L"],
                    q_ref_bias=UPRIGHT_ERGO_SEED["L"],
                    rot_weight=0.22,
                    max_iters=36,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.004,
                    allow_reseed=True,
                )
                if best_ik is None or ik_c.pos_err_m < best_ik.pos_err_m:
                    best_rot, best_ik, best_inw = rot_c, ik_c, cand_inw
                    p_bite = p_bite_tip.copy()
                    used_outer_bite = True
                if ik_c.pos_err_m <= 0.012 and ik_c.min_clearance_m >= 0.010:
                    break
            if used_outer_bite:
                max_bite_err = max(max_bite_err, 0.055)
        if best_ik is None or best_rot is None or best_ik.pos_err_m > max_bite_err:
            return False, self.env.get_arm_qpos("L").copy(), 1.0

        rot_l, ik_b, inw_xy = best_rot, best_ik, best_inw
        is_mit_pre = self.env.control_mode == ControlMode.MIT_PHASE4
        _, det_b, *_ = self.ik.clearance_breakdown(
            ik_b.q, "L", allow_tank_contact=False
        )
        bite_lifted = (col >= 10 and float(det_b["d_table"]) < 0.020) or (
            is_90cm_s2_cl and col <= 2 and float(det_b["d_table"]) < 0.024
        )
        if bite_lifted:
            tgt_dtbl_b = 0.026 if (is_90cm_s2_cl and col <= 2) else 0.022
            p_bite[2] = float(p_bite[2]) + (tgt_dtbl_b - float(det_b["d_table"]))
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
        p_pre[0] = max(float(p_pre[0]), 0.38 if (is_90cm_s2_cl and col <= 5) else 0.47)
        if is_90cm_s2_cl:
            y_pre_min = (
                0.37
                if (
                    col == 10
                    and (
                        obs_stiff >= 0.5
                        or (
                            float(p_tk_s2_b[0]) > 0.922 and float(p_tk_s2_b[1]) > -0.415
                        )
                    )
                )
                else 0.355
            )
            p_pre[1] = max(float(p_pre[1]), float(base_pos_l[1]) + y_pre_min)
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
        if is_90cm_s2_cl and float(det_p.get("d_self", 1.0)) < 0.022:
            p_pre[1] = max(float(p_pre[1]), float(base_pos_l[1]) + 0.375)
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
        if (
            is_90cm_s2_cl
            and col <= 5
            and min(
                float(det_p.get("d_tank_hand", 1.0)),
                float(det_p.get("d_tank_non_hand", 1.0)),
            )
            < 0.012
        ):
            p_pre_out = p_pre - 0.035 * inw_xy
            p_pre_out[0] = max(float(p_pre_out[0]), 0.38)
            p_pre_out[1] = max(float(p_pre_out[1]), float(base_pos_l[1]) + 0.35)
            ik_p_out = self.ik.solve_arm_ik(
                "L",
                p_pre_out,
                rot_l,
                site_kind="tcp",
                q_init=ik_b.q,
                q_ref_bias=ik_b.q,
                rot_weight=0.28,
                max_iters=28,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.014,
                allow_reseed=False,
            )
            if float(ik_p_out.min_clearance_m) > float(ik_p.min_clearance_m):
                p_pre, ik_p = p_pre_out, ik_p_out
                _, det_p, *_ = self.ik.clearance_breakdown(
                    ik_p.q, "L", allow_tank_contact=False
                )
        # If static palm-pad clearance at p_pre still drops below 24 mm (MIT) or 18 mm (POSITION_FF)
        # on front lips (or below 15 mm on 90 cm spear approaches), lift p_pre without rising
        # above p6 - 2 mm so bottom jaw stays under lip.
        d_tbl_pre_thr = 0.024 if is_mit_pre else 0.018
        if (col >= 10 and float(det_p["d_table"]) < d_tbl_pre_thr) or (
            is_90cm_s2_cl
            and col < 10
            and float(det_p["d_table"]) < (0.022 if col <= 2 else 0.015)
        ):
            p_pre_lift_tgt = (
                (0.026 if is_mit_pre else 0.020)
                if col >= 10
                else (0.026 if col <= 2 else 0.019)
            )
            p_pre_lifted = float(p_pre[2]) + (p_pre_lift_tgt - float(det_p["d_table"]))
            p_pre[2] = (
                p_pre_lifted
                if (is_90cm_s2_cl and col <= 2)
                else max(float(p_pre[2]), min(p_pre_lifted, float(p6[2]) - 0.002))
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
        p_hov[0] = max(float(p_hov[0]), 0.38 if (is_90cm_s2_cl and col <= 5) else 0.48)
        p_hov[1] = max(
            float(p_hov[1]),
            float(base_pos_l[1])
            + (0.41 if self.env.station_spec.kind == StationKind.FRONT_90CM else 0.37),
        )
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
        if is_90cm_s2_cl:
            _, det_h, *_ = self.ik.clearance_breakdown(
                ik_h.q, "L", allow_tank_contact=False
            )
            if (
                col <= 5
                and min(
                    float(det_h.get("d_tank_hand", 1.0)),
                    float(det_h.get("d_tank_non_hand", 1.0)),
                )
                < 0.018
            ):
                p_hov[1] = max(float(p_pre[1]), float(base_pos_l[1]) + 0.355)
                p_hov[2] = max(float(p_hov[2]), th + 0.34)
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
                    safe_margin=0.020,
                    allow_reseed=True,
                )
                _, det_h, *_ = self.ik.clearance_breakdown(
                    ik_h.q, "L", allow_tank_contact=False
                )
            if float(det_h.get("d_self", 1.0)) < 0.024:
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
                    safe_margin=0.025,
                    allow_reseed=False,
                )

        # Pre-transit high in Cartesian space before reorienting to ik_h so L stays clear of
        # table_front_rail without clipping the hanging col-10 lip.
        p_hi_pre = np.array(
            [
                max(float(p_hov[0]), 0.40 if (is_90cm_s2_cl and col <= 5) else 0.52),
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
        if is_90cm_s2_cl and int(self.env.get_seam_state("neg_y")["intact"]) == 0:
            return True, self.env.get_arm_qpos("L").copy(), 1.0
        used_cart_hov = False
        if is_90cm_s2_cl:
            # Guard against joint-space interpolation dipping through the tank on
            # regrasp transitions from high-West to p_hov (e.g., rotated -X spear).
            q_l_now_h = self.env.get_arm_qpos("L").copy()
            joint_dips_tank = False
            for alpha_h in (0.15, 0.27, 0.39, 0.50, 0.62, 0.74, 0.85):
                q_mid_h = (1.0 - alpha_h) * q_l_now_h + alpha_h * ik_h.q
                _, det_mid_h, *_ = self.ik.clearance_breakdown(
                    q_mid_h, "L", allow_tank_contact=False
                )
                d_tk_mid = min(
                    float(det_mid_h.get("d_tank_hand", 1.0)),
                    float(det_mid_h.get("d_tank_non_hand", 1.0)),
                    float(det_mid_h.get("d_tank_metal", 1.0)),
                )
                d_sf_mid = min(
                    float(det_mid_h.get("d_self", 1.0)),
                    float(det_mid_h.get("d_torso", 1.0)),
                )
                if d_tk_mid < 0.028 or (col <= 5 and d_sf_mid < 0.022):
                    joint_dips_tank = True
                    break
            if joint_dips_tank:
                q_l = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    "L",
                    p_hov,
                    rot_l,
                    "tcp",
                    1.0,
                    SkillPhase.APPROACH,
                    step_cb,
                    max_speed_mps=0.28,
                    pos_tol_m=0.025,
                    max_steps=52,
                    allow_tank_contact=False,
                    safe_margin=0.040,
                    brace_hold_cb=brace_hold,
                )
                used_cart_hov = True
        if not used_cart_hov:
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
        if is_90cm_s2_cl and int(self.env.get_seam_state("neg_y")["intact"]) == 0:
            return True, q_l, 1.0
        q_l = self._move_linear_ik_ramp(
            "L",
            p_hov,
            p_pre,
            rot_l,
            q_l,
            1.0,
            SkillPhase.APPROACH,
            step_cb,
            n_wps=22
            if (is_90cm_s2_cl and col <= 5 and (obs_stiff >= 0.5 or col >= 1))
            else (18 if low_table_pre else 14),
            ticks_per_wp=2,
            safe_margin=0.010,
            brace_hold_cb=brace_hold,
            stop_on_tank_contact=is_90cm_s2_cl,
            stop_on_non_hand_tank=is_90cm_s2_cl,
        )
        if is_90cm_s2_cl and int(self.env.get_seam_state("neg_y")["intact"]) == 0:
            return True, q_l, 1.0

        # Re-read live flex lip right before straight-in linear IK insertion along p6 -> p5/p4.
        vn = task.flex_vertices_world("neg_y").reshape(7, 25, 3)
        p4, p5, p6 = vn[4, col].copy(), vn[5, col].copy(), vn[6, col].copy()
        p_raw = (
            (0.72 * p5 + 0.28 * p6)
            if used_outer_bite
            else (
                (0.94 * p5 + 0.06 * p4)
                if spear_outer_bite
                else (
                    (
                        (0.74 * p5 + 0.26 * p4 + 0.002 * inw_xy)
                        if far_ne_s2_bite
                        else (
                            (0.62 * p5 + 0.38 * p4 + 0.009 * inw_xy)
                            if warm_deep_c10
                            else (0.68 * p5 + 0.32 * p4 + 0.007 * inw_xy)
                        )
                    )
                    if use_deep_s2_bite
                    else (0.80 * p5 + 0.20 * p4)
                )
            )
        )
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
            stop_on_tank_contact=(is_90cm_s2_cl and col <= 5),
            stop_on_non_hand_tank=False,
        )
        if is_90cm_s2_cl and int(self.env.get_seam_state("neg_y")["intact"]) == 0:
            return True, q_l, 1.0
        for _ in range(6):
            self.env.command_arm("L", q_l)
            self.env.command_gripper("L", 1.0)
            brace_hold()
            step_cb(SkillPhase.APPROACH)

        if (
            is_90cm_s2_cl
            and ((col <= 8 and obs_stiff >= 0.5) or col <= 5)
            and self.env.control_mode == ControlMode.MIT_PHASE4
        ):
            p_l_pre_cl, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
            droop_z_cl = float(p_bite_live[2]) - float(p_l_pre_cl[2])
            droop_thr_cl = 0.010 if obs_stiff >= 0.5 else 0.025
            if droop_z_cl > droop_thr_cl:
                # Compensate outstretched MIT gravity sag before table-clearance check and
                # jaw close so both jaws straddle the horizontal lip instead of undershooting.
                p_bite_comp = p_bite_live + np.array(
                    [0.0, 0.0, min(0.028, droop_z_cl + 0.002)], dtype=np.float64
                )
                q_l = self._move_linear_ik_ramp(
                    "L",
                    p_bite_live,
                    p_bite_comp,
                    rot_l,
                    q_l,
                    1.0,
                    SkillPhase.APPROACH,
                    step_cb,
                    n_wps=6,
                    ticks_per_wp=2,
                    safe_margin=0.004,
                    brace_hold_cb=brace_hold,
                )
                for _ in range(4):
                    self.env.command_arm("L", q_l)
                    self.env.command_gripper("L", 1.0)
                    brace_hold()
                    step_cb(SkillPhase.APPROACH)

        # Safety invariant: never execute a 95-tick clamp if MIT sag brought L too close to table.
        if self.env.control_mode == ControlMode.MIT_PHASE4:
            _, det_cl, *_ = self.ik.clearance_breakdown(
                self.env.data, "L", allow_tank_contact=False
            )
            d_tbl_min = 0.015 if (is_90cm_s2_cl and col <= 5) else 0.008
            if float(det_cl["d_table"]) < d_tbl_min:
                if is_90cm_s2_cl and col <= 8:
                    p_l_low, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                    dz_fix = min(0.035, d_tbl_min + 0.006 - float(det_cl["d_table"]))
                    q_l = self._move_linear_ik_ramp(
                        "L",
                        p_l_low,
                        p_l_low + np.array([0.0, 0.0, dz_fix], dtype=np.float64),
                        rot_l,
                        q_l,
                        1.0,
                        SkillPhase.APPROACH,
                        step_cb,
                        n_wps=5,
                        ticks_per_wp=2,
                        safe_margin=0.004,
                        brace_hold_cb=brace_hold,
                    )
                    _, det_cl, *_ = self.ik.clearance_breakdown(
                        self.env.data, "L", allow_tank_contact=False
                    )
                if float(det_cl["d_table"]) < d_tbl_min:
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
        if is_90cm_s2_cl and int(self.env.get_seam_state("neg_y")["intact"]) == 0:
            return True, q_l, open_l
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
            high_corner_retry = (
                is_90cm_s2_cl and col <= 2 and float(p_cur_b[2]) > th + 0.22
            )
            p_retract_start = p_cur_b.copy()
            rot_retry_use = rot_l
            if high_corner_retry:
                # Attempt 1 stopped high over the tank SW corner. Target the outer
                # (Westmost) edge vn[0, c] of the hanging detached ribbon outside the
                # West wall so L descends cleanly South-West and slides straight North
                # along the outside of the wall without crossing into the hull.
                p_out_hi = np.array(
                    [
                        max(0.32, min(float(p_cur_b[0]) - 0.06, float(p6[0]) - 0.11)),
                        max(
                            float(base_pos_l[1]) + 0.36,
                            min(float(p_cur_b[1]) - 0.07, float(p6[1]) - 0.18),
                        ),
                        float(p_cur_b[2]),
                    ],
                    dtype=np.float64,
                )
                q_l = self._move_linear_ik_ramp(
                    "L",
                    p_cur_b,
                    p_out_hi,
                    rot_l,
                    q_l,
                    1.0,
                    SkillPhase.APPROACH,
                    step_cb,
                    n_wps=8,
                    ticks_per_wp=2,
                    safe_margin=0.008,
                    brace_hold_cb=brace_hold,
                )
                p_retract_start = p_out_hi.copy()
            else:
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
                    stop_on_tank_contact=(is_90cm_s2_cl and col <= 5),
                )
            vn = task.flex_vertices_world("neg_y").reshape(7, 25, 3)
            p4, p5, p6 = vn[4, col].copy(), vn[5, col].copy(), vn[6, col].copy()
            inw_r = inw_xy
            p_pre_retry = p_pre
            if self.env.station_spec.kind == StationKind.FRONT_90CM:
                inw_3_r = _normalize(p5 - p6, u_fwd)
                inw_r = _normalize(
                    np.array([float(inw_3_r[0]), float(inw_3_r[1]), 0.0]), u_fwd
                )
                p_pre_retry = (
                    p6
                    - (0.118 if (col <= 2 and float(p_cur_b[2]) > th + 0.22) else 0.088)
                    * inw_r
                    + np.array([0.0, 0.0, -0.008 + z_comp], dtype=np.float64)
                )
                p_pre_retry[0] = max(float(p_pre_retry[0]), 0.38 if col <= 5 else 0.47)
                p_pre_retry[1] = max(float(p_pre_retry[1]), float(base_pos_l[1]) + 0.37)
                p_pre_retry[2] = max(float(p_pre_retry[2]), th + 0.095)
            droop_z_r = float(p5[2]) - float(p_cur_b[2])
            if high_corner_retry:
                dz_adj = 0.026
            elif (
                self._s1_far_north
                and jf["jaw1_contacts"] > 0
                and jf["jaw2_contacts"] == 0
            ):
                dz_adj = -0.008
            elif (
                is_90cm_s2_cl
                and ((not self._s1_far_north) or jf["jaw1_contacts"] == 0)
                and jf["jaw2_contacts"] == 0
                and droop_z_r > 0.008
            ):
                # Compensate outstretched MIT gravity droop when jaws closed below
                # the horizontal lip.
                dz_adj = min(0.030, droop_z_r + 0.005)
            else:
                dz_adj = (
                    -0.008
                    if (jf["jaw1_contacts"] > 0 and jf["jaw2_contacts"] == 0)
                    else 0.004
                )
            if (
                is_90cm_s2_cl
                and col <= 5
                and not (
                    self._s1_far_north
                    and jf["jaw1_contacts"] > 0
                    and jf["jaw2_contacts"] == 0
                )
            ):
                dz_adj = max(0.0, dz_adj)
            sole_retry_deep = (
                spear_outer_bite
                and (not high_corner_retry)
                and int(self.env.get_seam_state("neg_y")["intact"]) <= 2
            )
            p_retry = (
                (
                    (
                        (0.68 * p5 + 0.32 * p4 + 0.012 * inw_r)
                        if sole_retry_deep
                        else (0.94 * p5 + 0.06 * p4)
                        if (spear_outer_bite and not high_corner_retry)
                        else (
                            0.74 * p5
                            + 0.26 * p4
                            + (0.022 if high_corner_retry else 0.004) * inw_r
                        )
                    )
                    if col <= 2
                    else (0.62 * p5 + 0.38 * p4 + 0.014 * inw_r)
                )
                if is_90cm_s2_cl
                else (0.75 * p5 + 0.25 * p4 + 0.010 * inw_r)
            ) + np.array([0.0, 0.0, z_comp + dz_adj], dtype=np.float64)
            p_retry[2] = max(float(p_retry[2]), th + 0.098)
            p_back_adj = p_pre_retry + np.array([0.0, 0.0, dz_adj], dtype=np.float64)
            p_back_adj[2] = max(float(p_back_adj[2]), th + 0.097)
            if high_corner_retry:
                # Pick the outer edge vn[0, c] of the hanging ribbon South-West of col
                # (safely above the table), descend outside the West wall, then slide
                # North-East just outside the wall so the open horizontal jaws straddle
                # the hanging edge without penetrating the tank hull.
                p_tail = vn[0, col].copy()
                for c_off in (3, 2, 1):
                    c_try = col + c_off
                    if c_try < vn.shape[1]:
                        p_cand = vn[0, c_try]
                        if (
                            float(p_cand[1]) < float(p5[1]) - 0.045
                            and float(p_cand[2]) >= th + 0.055
                        ):
                            p_tail = p_cand.copy()
                            break
                z_tail = max(float(p_tail[2]) - 0.016, th + 0.048)
                p_back_adj[0] = min(float(p_retract_start[0]), float(p_tail[0]) - 0.045)
                p_back_adj[1] = float(p_retract_start[1])
                p_back_adj[2] = z_tail
                p_retry = np.array(
                    [
                        float(p_tail[0]) - 0.022,
                        float(p_tail[1]) + 0.025,
                        z_tail,
                    ],
                    dtype=np.float64,
                )
            q_l = self._move_linear_ik_ramp(
                "L",
                p_retract_start if high_corner_retry else p_pre,
                p_back_adj,
                rot_l,
                q_l,
                1.0,
                SkillPhase.APPROACH,
                step_cb,
                n_wps=16
                if high_corner_retry
                else (8 if self.env.station_spec.kind == StationKind.FRONT_90CM else 4),
                ticks_per_wp=2,
                safe_margin=0.008,
                brace_hold_cb=brace_hold,
                stop_on_tank_contact=(is_90cm_s2_cl and col <= 5),
            )
            q_l = self._move_linear_ik_ramp(
                "L",
                p_back_adj,
                p_retry,
                rot_retry_use,
                q_l,
                1.0,
                SkillPhase.APPROACH,
                step_cb,
                n_wps=18 if high_corner_retry else 16,
                ticks_per_wp=2,
                safe_margin=(
                    0.001
                    if sole_retry_deep
                    else (0.002 if high_corner_retry else 0.004)
                ),
                brace_hold_cb=brace_hold,
                stop_on_tank_contact=(
                    is_90cm_s2_cl and col <= 5 and (not sole_retry_deep)
                ),
                stop_on_non_hand_tank=(is_90cm_s2_cl and (not high_corner_retry)),
            )
            if is_90cm_s2_cl and int(self.env.get_seam_state("neg_y")["intact"]) == 0:
                return True, q_l, 1.0
            for _ in range(5):
                self.env.command_arm("L", q_l)
                self.env.command_gripper("L", 1.0)
                brace_hold()
                step_cb(SkillPhase.APPROACH)
            if self.env.control_mode == ControlMode.MIT_PHASE4:
                _, det_cl_r, *_ = self.ik.clearance_breakdown(
                    self.env.data, "L", allow_tank_contact=False
                )
                d_tbl_min_r = 0.015 if (is_90cm_s2_cl and col <= 5) else 0.008
                if float(det_cl_r["d_table"]) < d_tbl_min_r:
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
        if not ok_l:
            return False, q_l, open_l

        # Filter out early waypoints behind the clamped column to avoid wrong-side clip lock,
        # while always preserving the high shoulder-side -X spear finish tail (wp_i >= 3).
        p_tk0, r_tk0 = self._tank_pose()
        tank_xy_s2_start = p_tk0[:2].copy()
        _, _, yaw0_s2, _ = self.env.get_tank_pose_se2()
        col_loc_y = float((r_tk0.T @ (p_raw - p_tk0))[1])
        base_pos_s2, _, _, _ = self.env.get_base_frame()
        wps_src = list(wps_l)
        ac_cur_s2 = list(self.env.get_seam_state("neg_y")["active_cols"])
        skip_warm_wp0 = (
            self.env.station_spec.kind != StationKind.FRONT_90CM
            and obs_stiff < 0.5
            and col <= 9
            and bool(ac_cur_s2)
            and max(ac_cur_s2) <= 10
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
        if (
            is_90cm_s2_cl
            and self._s1_far_north
            and int(task.metrics.clips_broken) >= 3
            and col <= 2
            and len(ac_cur_s2) <= 2
        ):
            # Lift sole West-end tail seams vertically perpendicular to the horizontal jaws
            # before sweeping South-West so a narrow 1-2 column flap cannot slide off the tips.
            p_tcp_s0, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
            p_tcp_loc0 = r_tk0.T @ (p_tcp_s0 - p_tk0)
            wp_up_tail = np.array(
                [
                    float(p_tcp_loc0[0]) - 0.03,
                    float(p_tcp_loc0[1]),
                    max(float(p_tcp_loc0[2]) + 0.28, 0.44),
                ],
                dtype=np.float64,
            )
            eff_wps = [(wp_up_tail, 0.26, 44.0, 54.0)] + list(eff_wps)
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
        s2_anchor_base = (
            self.brace._anchor_local_3.copy()
            if (
                self.env.station_spec.kind == StationKind.FRONT_90CM
                and self.brace.active
                and self.brace._anchor_local_3 is not None
            )
            else None
        )
        dy_s2_smooth = 0.0
        r_soft_streak = 0
        r_soft_fn_accum = 0.0
        r_soft_recenter_count = 0
        r_pin_cam_streak = 0
        r_float_oa_streak = 0
        r_air_gap_ticks = 0
        s2_stiff_zb_ticks = 0
        s2_stiff_zb_bail = False
        self._s2_last_zb_bail = False
        is_90cm_mit_s2 = (
            self.env.station_spec.kind == StationKind.FRONT_90CM
            and self.env.control_mode == ControlMode.MIT_PHASE4
        )
        for wp_i, (wp_l, v_nom, fs, fc) in enumerate(eff_wps):
            if s2_stiff_zb_bail:
                break
            lost_ticks = 0
            wp_budget = 240 if (obs_stiff >= 0.5 and wp_i <= 2) else 180
            for _ in range(wp_budget):
                sm = self.env.get_seam_state("neg_y")
                intact_cur = int(sm["intact"])
                if intact_cur == 0:
                    break
                d_torso_r_live = 1.0
                if is_90cm_mit_s2 and self.brace.active:
                    clips_now_rc = int(task.metrics.clips_broken) >= 3
                    need_cam_park = False
                    if clips_now_rc and intact_cur <= 2:
                        d_flex_r, _ = self.ik._flex_non_hand_pairs(
                            self.env.data, "R", ("neg_y",), 0.04
                        )
                        if d_flex_r < 0.022:
                            need_cam_park = True
                    elif (
                        clips_now_rc
                        and intact_cur <= 4
                        and float(task._filtered_tank_fn.get("R", 0.0)) < 2.0
                    ):
                        d_flex_r, _ = self.ik._flex_non_hand_pairs(
                            self.env.data, "R", ("neg_y",), 0.04
                        )
                        if d_flex_r < 0.0:
                            r_pin_cam_streak += 1
                            if r_pin_cam_streak >= 4:
                                need_cam_park = True
                        else:
                            r_pin_cam_streak = 0
                    else:
                        r_pin_cam_streak = 0
                    if (
                        (not need_cam_park)
                        and clips_now_rc
                        and (
                            (obs_stiff >= 0.5 and intact_cur <= 4)
                            or getattr(self, "_r_used_pass2", False)
                        )
                    ):
                        _, det_r_oa_c, *_ = self.ik.clearance_breakdown(
                            self.env.data, "L", allow_tank_contact=True
                        )
                        d_oa_c = float(det_r_oa_c.get("d_other_arm", 1.0))
                        if d_oa_c < (
                            0.018 if (obs_stiff >= 0.5 and intact_cur <= 4) else 0.012
                        ):
                            need_cam_park = True
                    if (
                        (not need_cam_park)
                        and clips_now_rc
                        and float(task._filtered_tank_fn.get("R", 0.0)) < 2.0
                        and float(np.linalg.norm(_ext_wrench_world(self.env, "R")[0]))
                        < 2.0
                    ):
                        _, det_r_oa, *_ = self.ik.clearance_breakdown(
                            self.env.data, "L", allow_tank_contact=True
                        )
                        if float(det_r_oa.get("d_other_arm", 1.0)) < 0.028:
                            r_float_oa_streak += 1
                            if r_float_oa_streak >= 3:
                                need_cam_park = True
                        else:
                            r_float_oa_streak = 0
                    else:
                        r_float_oa_streak = 0
                    p_r_hd_chk, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
                    if (
                        float(p_r_hd_chk[1]) < float(base_pos_s2[1]) + 0.56
                        or float(self.env.data.xpos[task.tank_body][1])
                        < float(base_pos_s2[1]) + 0.80
                    ):
                        _, det_r_hd, *_ = self.ik.clearance_breakdown(
                            self.env.get_arm_qpos("R"), "R", allow_tank_contact=True
                        )
                        d_torso_r_live = float(det_r_hd.get("d_torso", 1.0))
                        if (
                            (not need_cam_park)
                            and clips_now_rc
                            and d_torso_r_live < 0.016
                        ):
                            need_cam_park = True
                    if need_cam_park:
                        q_l, q_r_rc_park, _ = self._recenter_r_brace_mid_peel(
                            q_l,
                            open_l,
                            brace_hold,
                            step_cb,
                            phase=SkillPhase.SEAM_PEEL,
                            force_park=True,
                        )
                        q_r_unpinned = q_r_rc_park
                        if int(self.env.get_seam_state("neg_y")["intact"]) == 0:
                            break
                    elif r_soft_recenter_count < 4:
                        has_sr, _, _, _, soft_fn_sr, _ = self._soft_zone_contact_state(
                            "R"
                        )
                        if has_sr and soft_fn_sr > 7.5:
                            r_soft_streak += 1
                            r_soft_fn_accum += soft_fn_sr
                        else:
                            r_soft_streak = 0
                        if r_soft_streak >= 3 and r_soft_fn_accum >= 45.0:
                            r_soft_streak = 0
                            r_soft_fn_accum = 0.0
                            r_soft_recenter_count += 1
                            q_l, q_r_rc_park, ok_rc = self._recenter_r_brace_mid_peel(
                                q_l,
                                open_l,
                                brace_hold,
                                step_cb,
                                phase=(
                                    SkillPhase.SEAM_PEEL
                                    if clips_now_rc
                                    else SkillPhase.CLIP_POP
                                ),
                            )
                            if not ok_rc:
                                q_r_unpinned = q_r_rc_park
                            elif self.brace._anchor_local_3 is not None:
                                s2_anchor_base = self.brace._anchor_local_3.copy()
                                dy_s2_smooth = 0.0
                            if int(self.env.get_seam_state("neg_y")["intact"]) == 0:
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
                if (
                    is_90cm_mit_s2
                    and (not clips_done)
                    and obs_stiff >= 0.5
                    and col >= 10
                    and intact_cur == intact_at_clamp
                    and fm >= 36.0
                ):
                    s2_stiff_zb_ticks += 1
                    if s2_stiff_zb_ticks >= 160:
                        # Zero-break stiff CLIP_POP bailout: unwind L before the
                        # tank drags out of reach so _run_stage2 regrasps the East tip.
                        for _ in range(24):
                            fw_zb, _ = _ext_wrench_world(self.env, "L")
                            fm_zb = float(np.linalg.norm(fw_zb))
                            if fm_zb <= 8.0:
                                break
                            q_l = q_l + 0.35 * (self.env.get_arm_qpos("L") - q_l)
                            self.env.command_arm("L", q_l)
                            self.env.command_gripper("L", open_l)
                            if (
                                self.brace.active
                                and float(self.env.get_tank_pose_se2()[3]) > 0.30
                            ):
                                self.brace._contact_q = self.env.get_arm_qpos(
                                    "R"
                                ).copy()
                                self.brace._force_cmd_n = min(
                                    self.brace._force_cmd_n, 16.0
                                )
                            brace_hold(f_ov=16.0)
                            step_cb(SkillPhase.CLIP_POP)
                        s2_stiff_zb_bail = True
                        self._s2_last_zb_bail = True
                        self._s2_any_zb_bail = True
                        break
                elif intact_cur < intact_at_clamp or clips_done:
                    s2_stiff_zb_ticks = 0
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

                south_slide = max(0.0, float(tank_xy_s2_start[1]) - float(p_tk_live[1]))
                south_excess = max(0.0, -0.48 - float(p_tk_live[1]))
                south_arrest = (
                    float(
                        np.clip(
                            max((south_slide - 0.045) / 0.065, south_excess / 0.075),
                            0.0,
                            1.0,
                        )
                    )
                    if self.env.station_spec.kind == StationKind.FRONT_90CM
                    else 0.0
                )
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
                    and south_arrest < 0.15
                ):
                    # Additional South-Down lean when compliant-prior flash meets a sticky
                    # Clip 2 before it snaps (disabled once tank begins sliding South).
                    p_nom_y = float((p_tk_live + r_eff_s2 @ wp_l)[1])
                    if p_nom_y > float(base_pos_s2[1]) + 0.35:
                        lean = (resist_s2 - 0.15) / 0.85
                        wp_eff[1] -= 0.06 * lean
                        wp_eff[2] -= 0.05 * lean
                if self.env.station_spec.kind == StationKind.FRONT_90CM and (
                    not clips_done
                ):
                    if int(task.metrics.clips_broken) == 0 and south_arrest < 0.25:
                        wp_eff[1] = min(float(wp_eff[1]), -0.435)
                    elif (
                        self._s1_far_north
                        and yaw_s2 < -math.radians(8.0)
                        and south_arrest < 0.25
                    ):
                        # Prevent pre-clip Northward waypoints from amplifying CW tank spin.
                        wp_eff[1] = min(float(wp_eff[1]), -0.38)
                    if (
                        col <= 9
                        and obs_stiff < 0.5
                        and wp_i == 0
                        and south_arrest < 0.25
                    ):
                        wp_eff = np.array([-0.30, -0.50, 0.34], dtype=np.float64)
                    # Gentle live-drift guard: only if tank slides >8.5 cm without popping
                    # clips, add modest +Z peel lift without pulling North off the lip.
                    s2_drift_xy = float(
                        np.linalg.norm(p_tk_live[:2] - tank_xy_s2_start)
                    )
                    if s2_drift_xy > 0.085:
                        wp_eff[2] = float(wp_eff[2]) + min(
                            0.08, 0.8 * (s2_drift_xy - 0.085)
                        )
                p_tgt = p_tk_live + r_eff_s2 @ wp_eff
                x_west_lim = (
                    0.68
                    if (
                        self.env.station_spec.kind == StationKind.FRONT_90CM
                        and clips_done
                    )
                    else 0.64
                )
                p_tgt[0] = max(float(p_tgt[0]), float(base_pos_s2[0]) - x_west_lim)
                p_tgt[1] = max(
                    float(p_tgt[1]),
                    float(base_pos_s2[1])
                    + ((0.41 + 0.04 * resist_s2) if clips_done else 0.32),
                )
                if (not clips_done) and (south_arrest > 0.0 or d_torso_r_live < 0.020):
                    # Continuous South-edge drift arrest guard during CLIP_POP: break
                    # tank-relative carrot-on-a-stick South drag by clamping p_tgt[1]
                    # Northward and steering L steeply upward (+Z) over the Clip-2/3
                    # Omega lock so the tank never slides toward table_y_min=-0.82 or
                    # folds R_elbow into head_pitch_link.
                    sa_eff = max(
                        south_arrest,
                        float(np.clip((0.020 - d_torso_r_live) / 0.012, 0.0, 1.0)),
                    )
                    y_floor_arr = float(base_pos_s2[1]) + (0.36 + 0.18 * sa_eff)
                    p_tgt[1] = max(float(p_tgt[1]), y_floor_arr)
                    if sa_eff >= 0.40:
                        p_tgt[1] = max(
                            float(p_tgt[1]), float(p_tcp[1]) + 0.025 * sa_eff
                        )
                        p_tgt[2] = min(
                            max(
                                float(p_tgt[2]) + 0.18 * sa_eff,
                                th + 0.36 + 0.24 * sa_eff,
                            ),
                            th + 0.76,
                        )
                        if (
                            wp_i == 0
                            and float(p_tk_live[1]) < -0.58
                            and float(p_tcp[2] - th) >= 0.18
                        ):
                            break
                elif (
                    self.env.station_spec.kind == StationKind.FRONT_90CM
                    and clips_done
                    and float(p_tk_live[1]) < -0.56
                ):
                    # South table-edge / lifter-column guard: stop pulling South once
                    # tank approaches -0.56 and keep clear of lifter_pitch_3_link < -0.66.
                    y_floor_pc = float(base_pos_s2[1]) + 0.50
                    if float(p_tk_live[1]) < -0.66:
                        y_floor_pc = max(
                            y_floor_pc,
                            float(base_pos_s2[1]) + 0.54,
                            float(p_tk_live[1]) - 0.18,
                        )
                    p_tgt[1] = max(float(p_tgt[1]), y_floor_pc)
                    p_tgt[2] = min(float(p_tgt[2]) + 0.06, th + 0.78)
                if (
                    self.env.station_spec.kind == StationKind.FRONT_90CM
                    and clips_done
                    and float(p_tk_live[0]) < 0.70
                ):
                    # West table-edge falloff guard: stop dragging the tank further West
                    # once tank_x < 0.70 m and peel steeply upward (+Z) instead.
                    p_tgt[0] = max(float(p_tgt[0]), float(p_tcp[0]) - 0.02)
                    p_tgt[2] = min(max(float(p_tgt[2]) + 0.10, th + 0.68), th + 0.78)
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
                re_min_intact = (
                    (2 if obs_stiff >= 0.5 else 4)
                    if self.env.station_spec.kind == StationKind.FRONT_90CM
                    else 2
                )
                re_table_safe = (
                    self.env.station_spec.kind != StationKind.FRONT_90CM
                    or float(p_tk_live[1])
                    > (float(base_pos_s2[1]) + 0.87 if self._s1_far_north else -0.50)
                )
                re_arm_sep_safe = True
                if (
                    self.env.station_spec.kind == StationKind.FRONT_90CM
                    and pin_ticks >= 13
                ):
                    _, det_re_sep, *_ = self.ik.clearance_breakdown(
                        self.env.data, "L", allow_tank_contact=True
                    )
                    re_arm_sep_safe = float(det_re_sep.get("d_other_arm", 1.0)) > 0.025
                if (
                    clips_done
                    and self.brace.active
                    and (not r_repositioned)
                    and (not self._brace_recentering)
                    and re_table_safe
                    and re_arm_sep_safe
                    and re_min_intact <= intact_cur <= 7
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
                        is_90cm_re = (
                            self.env.station_spec.kind == StationKind.FRONT_90CM
                            and self.env.control_mode == ControlMode.MIT_PHASE4
                        )
                        fwd_re = _normalize(0.81 * u_fwd + 0.58 * u_left)
                        re_xy = self.cfg.stage2_brace_xy_local
                        re_mode = str(self.cfg.brace_press_mode)
                        re_jl = 0.0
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
                                    jaw_lift_rad=re_jl,
                                )
                                p_tgt_re = p_surf_re
                                p_r_rel_now, _ = self.env.get_site_pose(
                                    self.env.pad_site_id["R"]
                                )
                            z_clr_re = max(float(p_tgt_re[2]) + 0.24, th + 0.56)
                            p_r_up_re = np.array(
                                [
                                    min(
                                        float(p_r_rel_now[0]),
                                        self.cfg.max_world_x_m,
                                    ),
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
                                    min(float(p_tgt_re[0]), self.cfg.max_world_x_m),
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
                        l_blocks_re = False
                        if is_90cm_re and hit_re is not None:
                            p_l_blk, _ = self.env.get_site_pose(
                                self.env.tcp_site_id["L"]
                            )
                            if (
                                float(np.linalg.norm(p_l_blk[:2] - p_surf_re[:2]))
                                < 0.22
                                or float(p_tk_live[1]) < float(base_pos_s2[1]) + 0.85
                            ):
                                l_blocks_re = True
                        if not l_blocks_re:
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
                                jaw_lift_rad=re_jl,
                                bevel_pitch_rad=-math.radians(51.0),
                                forward_hint=fwd_re,
                            )
                        if not self.brace.active:
                            q_r_unpinned = self.env.get_arm_qpos("R").copy()
                            self.brace.q_cmd = q_r_unpinned.copy()
                            self.brace.grip_open_frac = 0.0
                        elif (
                            self.env.station_spec.kind == StationKind.FRONT_90CM
                            and re_is_bevel
                            and self.brace._anchor_local_3 is not None
                        ):
                            rot_re_steep = self.ik.bevel_brace_orientation(
                                self.brace.normal,
                                "R",
                                pitch_rad=-math.radians(54.5),
                                forward_hint=fwd_re,
                            )
                            self.brace.rot_target = rot_re_steep
                            p_r_cur_re2, _ = self.env.get_site_pose(
                                self.env.tcp_site_id["R"]
                            )
                            q_r_cur_re2 = self.env.get_arm_qpos("R")
                            ik_wr_re2 = self.ik.solve_arm_ik(
                                "R",
                                p_r_cur_re2,
                                rot_re_steep,
                                site_kind="tcp",
                                q_init=q_r_cur_re2,
                                q_ref_bias=q_r_cur_re2,
                                rot_weight=0.5,
                                max_iters=12,
                                check_clearance=False,
                                allow_tank_contact=True,
                                allow_reseed=False,
                            )
                            self.brace._wrist_lock_q = ik_wr_re2.q[4:7].copy()
                            s2_anchor_base = self.brace._anchor_local_3.copy()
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
                    if self.env.station_spec.kind == StationKind.FRONT_90CM:
                        fs_eff = min(fs_eff, 56.0)
                        fc_eff = min(fc_eff, 66.0)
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
                    if (
                        self.env.station_spec.kind == StationKind.FRONT_90CM
                        and obs_stiff >= 0.5
                        and (not self.brace.active)
                        and fm > 28.0
                    ):
                        s2_t_hold = min(s2_t_hold, 1.25)
                        s2_t_yield = min(s2_t_yield, 1.50)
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
                    nascent_tip = (
                        (tilt > bleed_thr_s2 and tilt_rate_s2 >= -0.005)
                        or (tilt > 1.85 and tilt_rate_s2 > 0.08 and tilt_pred_s2 > 2.38)
                        or (
                            self.env.station_spec.kind == StationKind.FRONT_90CM
                            and obs_stiff < 0.5
                            and tilt > 1.45
                            and tilt_rate_s2 > 0.20
                            and tilt_pred_s2 > 2.30
                        )
                    )
                else:
                    is_90cm_post_tip = (
                        self.env.station_spec.kind == StationKind.FRONT_90CM
                    )
                    nascent_tip = (
                        (
                            tilt > (1.98 if is_90cm_post_tip else 2.25)
                            and tilt_rate_s2 >= -0.005
                        )
                        or (
                            tilt > 1.70
                            and tilt_rate_s2 > 0.10
                            and tilt_pred_s2 > (2.18 if is_90cm_post_tip else 2.30)
                        )
                        or (
                            is_90cm_post_tip and (not self.brace.active) and tilt > 1.25
                        )
                        or (
                            is_90cm_post_tip
                            and tfn_r < 10.0
                            and tilt > 1.15
                            and tilt_rate_s2 > 0.15
                        )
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
                elif (
                    self.env.station_spec.kind == StationKind.FRONT_90CM
                    and clips_done
                    and (not self.brace.active)
                    and tilt > 1.20
                    and fm > 10.0
                ):
                    v_cmd = -0.14 * (fw / max(fm, 1.0))
                    if float(p_tcp[2] - th) <= 0.30 and float(v_cmd[2]) < 0.0:
                        v_cmd[2] = 0.0
                elif v_sc > 0.0:
                    v_cmd = (v_nom * v_sc) * (err / dist)
                elif fm > fc_eff:
                    v_cmd = -0.06 * (fw / max(fm, 1.0))
                    if (
                        self.env.station_spec.kind == StationKind.FRONT_90CM
                        and clips_done
                    ):
                        if float(p_tcp[2] - th) <= 0.34 and float(v_cmd[2]) < 0.0:
                            v_cmd[2] = 0.0
                        if (
                            float(p_tcp[1]) >= float(p_tk_live[1]) - 0.14
                            and float(v_cmd[1]) > 0.0
                        ):
                            v_cmd[1] = 0.0
                elif tilt > s2_t_yield and fm > 15.0:
                    # Unwind virtual impedance spring briskly so nascent tank tips arrest under 2.5 deg.
                    v_cmd = -0.14 * (fw / max(fm, 1.0))
                elif (
                    (not clips_done)
                    and tilt_deadlock_ticks >= 25
                    and fm < fc_eff - 3.0
                    and float(np.dot(p_tcp - base_pos_s2, u_fwd)) > 0.30
                ):
                    if (south_arrest > 0.20 and float(p_tk_live[1]) < -0.56) or (
                        d_torso_r_live < 0.020
                    ):
                        # Under deep South-drift arrest or R-elbow/head proximity, escape
                        # tilt deadlock West-Up instead of pulling further South.
                        u_esc = (
                            u_up
                            if float(p_tk_live[0]) < 0.78
                            else _normalize(u_left + 0.35 * u_up, u_left)
                        )
                        v_cmd = (0.16 if fm < fs_eff else 0.10) * u_esc
                    else:
                        # Static tilt-equilibrium escape: when vertical +Z pull pins tilt at
                        # s2_t_hold below break force, peel purely South-Out (zero +Z) to cut
                        # tipping torque while raising outward seam tension.
                        dz_esc = -0.18 if float(p_tcp[2] - th) > 0.19 else 0.0
                        u_esc = _normalize(-u_fwd + dz_esc * u_up, -u_fwd)
                        v_cmd = (0.18 if fm < fs_eff else 0.10) * u_esc
                else:
                    v_cmd = np.zeros(3, dtype=np.float64)

                # Apply optional post-clip wrist curl only when L wrist-roll (q4) has headroom
                # from its +/-2.93 rad limit so orientation tracking never saturates q4 and swings
                # L_jaw eastward into R_jaw.
                is_90cm_s2_curl = self.env.station_spec.kind == StationKind.FRONT_90CM
                q4_curl_lim = (
                    (2.78 if is_90cm_s2_curl else 2.45)
                    if self.env.control_mode == ControlMode.MIT_PHASE4
                    else 2.75
                )
                if (
                    clips_done
                    and unhook_phase == 0
                    and intact_cur > (0 if is_90cm_s2_curl else 3)
                    and float(p_tcp[2] - th) >= 0.36
                    and abs(float(q_l[4])) < q4_curl_lim
                ):
                    w_cmd_l = 1.8 * rotmat_to_rotvec(rot_l_curl @ r_tcp.T)
                elif (
                    (not clips_done)
                    and (not is_90cm_s2_curl)
                    and obs_stiff >= 0.5
                    and float(p_tcp[2] - th) >= 0.25
                    and abs(float(q_l[4])) < q4_curl_lim
                ):
                    # Gentle 14 deg capstan wrist curl on high-force stiff clips once TCP clears
                    # the lower hull so 60 N pulls lock over the jaw lip without axial slip-out.
                    w_cmd_l = 1.4 * rotmat_to_rotvec(rot_l_pre_curl @ r_tcp.T)
                else:
                    w_cmd_l = None
                if self.env.station_spec.kind == StationKind.FRONT_90CM:
                    if (not clips_done) and (
                        d_torso_r_live < 0.020 or float(p_tk_live[1]) < -0.61
                    ):
                        v_cmd = np.asarray(v_cmd, dtype=np.float64).copy()
                        v_cmd[1] = max(
                            0.08 if d_torso_r_live < 0.020 else 0.0,
                            float(v_cmd[1]),
                        )
                        if tilt < 1.35:
                            v_cmd[2] = max(float(v_cmd[2]), 0.16)
                        if d_torso_r_live < 0.014 and (
                            (not self._s1_far_north) or float(fw[1]) < -12.0
                        ):
                            q_l_lb = self.env.get_arm_qpos("L")
                            q_l = q_l + 0.22 * (q_l_lb - q_l)
                    p_l_g, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                    p_r_g, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
                    dx_rl_g = float(p_r_g[0]) - float(p_l_g[0])
                    if clips_done and float(p_l_g[2] - th) < 0.15:
                        # Prevent low post-clip peels from curling L_base_cam_bracket_col
                        # onto table_top under outstretched North sag.
                        w_cmd_l = None
                        _, det_lt_g, *_ = self.ik.clearance_breakdown(
                            self.env.data, "L", allow_tank_contact=True
                        )
                        if (
                            float(det_lt_g.get("d_table", 1.0)) < 0.025
                            or float(p_l_g[2] - th) < 0.12
                        ):
                            v_cmd = np.asarray(v_cmd, dtype=np.float64).copy()
                            v_cmd[1] = min(float(v_cmd[1]), -0.06)
                            v_cmd[2] = max(float(v_cmd[2]), 0.30)
                    if (
                        dx_rl_g < 0.18
                        or float(v_cmd[0]) > 0.01
                        or float(v_cmd[1]) > 0.01
                        or float(p_l_g[2] - th) < 0.32
                    ):
                        _, det_l_g, *_ = self.ik.clearance_breakdown(
                            self.env.data, "L", allow_tank_contact=True
                        )
                        d_oa_g = float(det_l_g.get("d_other_arm", 1.0))
                        d_tm_g = float(det_l_g.get("d_tank_metal", 1.0))
                        d_nh_g = float(det_l_g.get("d_tank_non_hand", 1.0))
                        if d_tm_g < 0.008 and float(p_l_g[2] - th) < 0.32:
                            # Keep L_base_cam_bracket_col cleanly off tank lower corners when
                            # the tank shifts/rotates during low CLIP_POP starts.
                            v_cmd = np.asarray(v_cmd, dtype=np.float64).copy()
                            v_cmd[1] = min(float(v_cmd[1]), -0.06)
                            v_cmd[2] = max(float(v_cmd[2]), 0.12)
                        if d_nh_g < 0.009:
                            # Keep L wrist/forearm off tank corners during rotated final peels.
                            v_cmd = np.asarray(v_cmd, dtype=np.float64).copy()
                            v_cmd[1] = min(float(v_cmd[1]), -0.06)
                            v_cmd[2] = max(float(v_cmd[2]), 0.14)
                        if (obs_stiff < 0.5 and d_oa_g < 0.024) or (
                            clips_done and d_oa_g < 0.023
                        ):
                            v_cmd = np.asarray(v_cmd, dtype=np.float64).copy()
                            v_cmd[0] = min(float(v_cmd[0]), -0.08)
                            v_cmd[1] = min(0.0, float(v_cmd[1]))
                        elif (
                            (not clips_done)
                            and float(v_cmd[0]) > 0.01
                            and (d_oa_g < 0.055 or dx_rl_g < 0.16)
                        ):
                            v_cmd = np.asarray(v_cmd, dtype=np.float64).copy()
                            v_cmd[0] = min(0.0, float(v_cmd[0]))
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
                    dq_aw_lim = (
                        0.88
                        if self.env.station_spec.kind == StationKind.FRONT_90CM
                        else 1.00
                    )
                    if dq_aw_n > dq_aw_lim:
                        q_l = q_l_live_aw + (dq_aw_lim / dq_aw_n) * dq_aw
                    if (
                        self.env.station_spec.kind == StationKind.FRONT_90CM
                        and fm > 68.5
                    ):
                        q_l = q_l + 0.22 * (q_l_live_aw - q_l)
                # Cushion R_pad on true tension loss (grip slip or post-clip landing) without
                # dropping brace preload mid-pull when Clip 2 breaks under active Clip-3 load.
                tilt_falling_fast = (prev_tilt_s2 - tilt) > 0.08
                clips_now = int(task.metrics.clips_broken)
                clip_just_broke = clips_now > prev_clips_s2
                prev_clips_s2 = clips_now
                grip_slip_drop = (
                    (prev_fm_s2 - fm) > 12.0
                    and fm < 12.0
                    and (
                        max(tilt, prev_tilt_s2) > 0.35
                        if is_90cm_mit_s2
                        else tilt > 0.40
                    )
                )
                if grip_slip_drop:
                    slip_cushion_rem = 8
                elif slip_cushion_rem > 0:
                    slip_cushion_rem -= 1
                    if fm >= 18.0:
                        slip_cushion_rem = 0
                if clip_just_broke and (
                    (
                        clips_now >= 3
                        and (
                            max(tilt, prev_tilt_s2) > (0.65 if is_90cm_mit_s2 else 0.85)
                            or fm < (38.0 if is_90cm_mit_s2 else 26.0)
                        )
                    )
                    or (clips_now == 2 and fm < 24.0 and tilt_rate_s2 <= 0.0)
                ):
                    clip_cushion_rem = (
                        12
                        if (
                            is_90cm_mit_s2
                            and clips_now >= 3
                            and max(tilt, prev_tilt_s2) > 0.80
                        )
                        else 5
                    )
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
                    and (
                        max(tilt, prev_tilt_s2) > 0.35
                        if is_90cm_mit_s2
                        else tilt > 0.35
                    )
                    and (
                        (
                            is_90cm_mit_s2
                            and self._s1_far_north
                            and (prev_tilt_s2 - tilt) > 0.11
                        )
                        or fm < 18.0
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
                if (
                    is_mit_s2
                    and nascent_tip
                    and (
                        fm > 15.0
                        or (
                            self.env.station_spec.kind == StationKind.FRONT_90CM
                            and clips_done
                            and (not self.brace.active)
                            and tilt > 2.35
                            and fm > 6.0
                        )
                    )
                ):
                    q_l_live = self.env.get_arm_qpos("L")
                    if (
                        self.env.station_spec.kind == StationKind.FRONT_90CM
                        and clips_done
                        and tfn_r < 10.0
                    ):
                        bleed_k = (
                            0.65
                            if (
                                (not self.brace.active)
                                and (tilt > 2.10 or (tilt > 1.50 and fm > 22.0))
                            )
                            else 0.35
                        )
                    else:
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
                air_gap_r_90 = (
                    self.env.station_spec.kind == StationKind.FRONT_90CM
                    and clips_done
                    and f_r_mag_now < 2.0
                    and (
                        (
                            (tilt > 0.20 or tilt_falling_fast or intact_cur <= 4)
                            and (tfn_r < 2.0 or tilt > 0.35 or tilt_falling_fast)
                        )
                        if self._s1_far_north
                        else (tfn_r < 2.0)
                    )
                    and is_mit_s2
                    and self.brace.active
                )
                if air_gap_r_90:
                    r_air_gap_ticks += 1
                else:
                    r_air_gap_ticks = 0
                hold_r_air_90 = air_gap_r_90 and (
                    tilt > 0.25
                    or tilt_falling_fast
                    or (intact_cur <= 1 and r_air_gap_ticks >= 1)
                    or (intact_cur <= 4 and r_air_gap_ticks >= 6)
                )
                if (ribbon_under_r or slip_cushion_rem > 0) and self.brace.active:
                    # Zero stored downward spring windup during ribbon-under-pad or grip-slip
                    # landing so R_pad settles softly (prevents >52 N air-gap / landing slam).
                    self.brace._contact_q = self.env.get_arm_qpos("R").copy()
                    self.brace._force_cmd_n = min(self.brace._force_cmd_n, 14.0)
                elif air_gap_r_90:
                    # Zero downward spring windup across post-clip air gaps so R_pad
                    # never slams > 52 N when the tank settles back down.
                    q_r_air0 = self.env.get_arm_qpos("R").copy()
                    self.brace._contact_q = q_r_air0
                    self.brace.q_cmd = q_r_air0
                    self.brace._force_cmd_n = (
                        0.0 if hold_r_air_90 else min(self.brace._force_cmd_n, 8.0)
                    )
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
                    soft_c3_land = (
                        is_90cm_mit_s2
                        and clip_cushion_rem > 0
                        and clips_now >= 3
                        and (tilt > 0.40 or tilt_falling_fast)
                    )
                    bleed_r = (
                        1.0 if soft_c3_land else (0.65 if is_90cm_mit_s2 else 0.50)
                    )
                    self.brace._contact_q = self.brace._contact_q + bleed_r * (
                        q_r_cur - self.brace._contact_q
                    )
                    self.brace._force_cmd_n = min(
                        self.brace._force_cmd_n,
                        10.0 if soft_c3_land else (16.0 if is_90cm_mit_s2 else 18.0),
                    )
                is_90cm_s2 = self.env.station_spec.kind == StationKind.FRONT_90CM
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
                    if is_90cm_s2 and intact_cur <= 5:
                        self.brace.snap_shed_n = 7.5
                        self.brace.snap_shed_ticks = 3
                    else:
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
                elif air_gap_r_90:
                    f_shed = 10.0
                elif ribbon_under_r:
                    f_shed = 16.0
                elif clip_cushion_rem > 0 or post_clip_landing:
                    f_shed = (
                        12.0
                        if (
                            is_90cm_mit_s2
                            and clip_cushion_rem > 0
                            and clips_now >= 3
                            and (tilt > 0.40 or tilt_falling_fast)
                        )
                        else 20.0
                    )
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
                    if is_90cm_s2 and intact_cur <= 5 and f_shed is not None:
                        f_shed = min(float(f_shed), 17.5)
                elif tilt > 1.05:
                    if is_mit_s2:
                        base_f = (
                            33.5
                            if is_90cm_s2
                            else (
                                32.0
                                if obs_stiff >= 0.5
                                else self.cfg.stage2_brace_force_n
                            )
                        )
                        cap_f = (
                            35.5 if is_90cm_s2 else (32.5 if obs_stiff >= 0.5 else 31.0)
                        )
                        f_shed = min(cap_f, base_f + 3.0 * (tilt - 1.05))
                    else:
                        base_f = 39.0 if obs_stiff >= 0.5 else 34.0
                        f_shed = min(43.0, base_f + 6.0 * (tilt - 1.05))
                elif obs_stiff >= 0.5 and fm > 15.0:
                    # Post-contact preload boost bounded for >=18 N dynamic rebound headroom.
                    f_shed = (33.5 if is_90cm_s2 else 31.0) if is_mit_s2 else 39.0
                else:
                    f_shed = (32.5 if is_90cm_s2 else 29.0) if is_mit_s2 else None
                s2_rlf_tfn = 42.0 if clips_done else 42.5
                s2_rlf_mag = 44.0 if clips_done else 44.5
                s2_rlf_cap = 26.0
                if (
                    is_90cm_s2
                    and self.brace.active
                    and (tfn_r > s2_rlf_tfn or f_r_mag_now > s2_rlf_mag)
                ):
                    # Active brace ceiling relief keeps peak_brace strictly below 52 N.
                    q_r_cur_rlf = self.env.get_arm_qpos("R")
                    self.brace._contact_q = self.brace._contact_q + 0.45 * (
                        q_r_cur_rlf - self.brace._contact_q
                    )
                    self.brace._force_cmd_n = min(self.brace._force_cmd_n, s2_rlf_cap)
                    f_shed = min(
                        s2_rlf_cap if f_shed is None else float(f_shed), s2_rlf_cap
                    )
                if self.brace.active:
                    # Suppress weld-drop snap impulse during unloaded post-clip air-gap
                    # feather-touch (fm < 22 N) so hold_step() never jumps 5 N -> 12 N on
                    # recontact while still allowing firm re-contact under active stiff pulls.
                    if clips_done and f_r_mag_now < 3.5 and fm < 22.0:
                        self.brace._prev_active_welds = int(
                            np.sum(self.env.data.eq_active > 0.5)
                        )
                        self.brace._prev_caller_welds = intact_cur
                    # In MIT_PHASE4, taper tangential shear FF smoothly below primitives.py's
                    # 40.5 N bleed cliff; use stronger anti-drag FF on 90 cm to curb sliding.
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
                        if is_90cm_s2:
                            s2_shear_alpha = float(
                                np.clip(1.0 - (f_r_mag - 35.0) / 4.5, 0.15, 1.0)
                            )
                            s2_fw_gain = 0.28 + 0.22 * south_arrest
                            fw_s2 = (s2_fw_gain * s2_shear_alpha) * fw
                        else:
                            s2_shear_alpha = float(
                                np.clip(1.0 - (f_r_mag - 35.5) / 3.5, 0.15, 1.0)
                            )
                            fw_s2 = (0.28 * s2_shear_alpha) * fw
                    else:
                        fw_s2 = fw
                    if (
                        is_90cm_s2
                        and clips_done
                        and intact_cur <= 5
                        and float(getattr(self.brace, "_last_err_pad_tan_norm", 0.0))
                        > 0.010
                    ):
                        if f_shed is not None and float(f_shed) < 22.0:
                            f_shed = 22.0
                        if self.brace.snap_shed_n > 4.5:
                            self.brace.snap_shed_n = 4.5
                            self.brace.snap_shed_ticks = 2
                    if (
                        is_90cm_s2
                        and s2_anchor_base is not None
                        and self.brace.active
                        and self.brace._anchor_local_3 is not None
                    ):
                        p_r_tcp_w, r_r_tcp_w = self.env.get_site_pose(
                            self.env.tcp_site_id["R"]
                        )
                        p_r_loc = r_tk_live.T @ (p_r_tcp_w - p_tk_live)
                        p_r_bev_loc = r_tk_live.T @ (
                            p_r_tcp_w
                            + r_r_tcp_w @ SILICONE_BEVEL_OFFSET_IN_TCP
                            - p_tk_live
                        )
                        dx_s2 = 0.0
                        dy_s2_tgt = 0.0
                        if float(p_r_loc[0]) < -0.152:
                            dx_s2 = min(0.005, 1.5 * (-0.152 - float(p_r_loc[0])))
                        elif float(p_r_loc[0]) > -0.132:
                            dx_s2 = -min(0.005, 1.5 * (float(p_r_loc[0]) - (-0.132)))
                        dy_max_n = 0.0025 if clips_done else 0.005
                        if float(p_r_loc[1]) < -0.270:
                            dy_s2_tgt = min(
                                dy_max_n, 1.5 * (-0.270 - float(p_r_loc[1]))
                            )
                        elif float(p_r_loc[1]) > -0.254:
                            dy_s2_tgt = -min(
                                0.006, 1.5 * (float(p_r_loc[1]) - (-0.254))
                            )
                        if not clips_done:
                            dy_s2_smooth = dy_s2_tgt
                        else:
                            dy_s2_smooth = 0.88 * dy_s2_smooth + 0.12 * dy_s2_tgt
                        self.brace._anchor_local_3 = s2_anchor_base + np.array(
                            [dx_s2, dy_s2_smooth, 0.0], dtype=np.float64
                        )
                        if (
                            clips_done
                            and tilt < 1.25
                            and float(p_tk_live[1]) < -0.45
                            and float(p_r_bev_loc[1]) > -0.254
                        ):
                            f_shed = min(
                                14.0 if f_shed is None else float(f_shed), 14.0
                            )
                    if hold_r_air_90:
                        self.env.command_arm("R", self.brace.q_cmd)
                        self.env.command_gripper("R", self.brace.grip_open_frac)
                    else:
                        brace_hold(
                            fm=(
                                fm if (grip_slip_drop or slip_cushion_rem > 0) else None
                            ),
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
        is_90cm_tail_chk = self.env.station_spec.kind == StationKind.FRONT_90CM
        min_tail_clips = 2 if is_90cm_tail_chk else 3
        if (
            int(task.metrics.clips_broken) >= min_tail_clips
            and 0 < int(sm_tail["intact"]) <= (4 if is_90cm_tail_chk else 3)
            and self.env.get_jaw_straddle("L", "neg_y")["straddled"]
        ):
            is_90cm_tail = is_90cm_tail_chk
            tail_wp = np.array(
                [-0.72, -0.35, 0.72] if is_90cm_tail else [-0.63, -0.32, 0.70],
                dtype=np.float64,
            )
            tail_prev_intact = int(sm_tail["intact"])
            tail_stall = 0
            tail_soft_streak = 0
            for _ in range(120 if is_90cm_tail else 95):
                intact_t = int(self.env.get_seam_state("neg_y")["intact"])
                if intact_t == 0:
                    break
                if is_90cm_mit_s2 and self.brace.active:
                    has_st, _, _, _, soft_fn_st, _ = self._soft_zone_contact_state("R")
                    d_flex_rt, _ = self.ik._flex_non_hand_pairs(
                        self.env.data, "R", ("neg_y",), 0.04
                    )
                    if has_st and soft_fn_st > 1.5:
                        tail_soft_streak += 1
                    else:
                        tail_soft_streak = 0
                    if tail_soft_streak >= 2 or d_flex_rt < 0.022:
                        tail_soft_streak = 0
                        q_l, q_r_rc_park, ok_rc_t = self._recenter_r_brace_mid_peel(
                            q_l,
                            open_l,
                            brace_hold,
                            step_cb,
                            phase=SkillPhase.SEAM_PEEL,
                            force_park=(d_flex_rt < 0.022),
                        )
                        if not ok_rc_t:
                            q_r_unpinned = q_r_rc_park
                        elif self.brace._anchor_local_3 is not None:
                            s2_anchor_base = self.brace._anchor_local_3.copy()
                            dy_s2_smooth = 0.0
                        if int(self.env.get_seam_state("neg_y")["intact"]) == 0:
                            break
                p_tcp, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                p_tk_live, r_tk_live = self._tank_pose()
                _, _, _, tilt = self.env.get_tank_pose_se2()
                p_tgt = p_tk_live + r_tk_live @ tail_wp
                p_tgt[0] = max(
                    float(p_tgt[0]),
                    float(base_pos_s2[0]) - (0.73 if is_90cm_tail else 0.68),
                )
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
                is_90cm_tail = self.env.station_spec.kind == StationKind.FRONT_90CM
                fs_tail = 44.0 + 14.0 * resist_s2
                fc_tail = 54.0 + 17.5 * resist_s2
                if is_90cm_tail:
                    fs_tail = min(fs_tail, 54.0)
                    fc_tail = min(fc_tail, 64.0)
                if (
                    is_90cm_tail
                    and (not self.brace.active)
                    and tilt > 1.20
                    and fm > 8.0
                ):
                    v_cmd = -0.14 * (fw / max(fm, 1.0))
                    if float(p_tcp[2] - th) <= 0.30 and float(v_cmd[2]) < 0.0:
                        v_cmd[2] = 0.0
                    elif float(p_tcp[2] - th) > 0.30:
                        v_cmd[2] = min(float(v_cmd[2]), 0.0)
                else:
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
                if is_90cm_tail and float(p_tcp[2] - th) < 0.14:
                    v_cmd = np.asarray(v_cmd, dtype=np.float64).copy()
                    v_cmd[2] = max(float(v_cmd[2]), 0.28)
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
                    dq_t_lim = 0.78 if is_90cm_tail else 1.00
                    if dq_t_n > dq_t_lim:
                        q_l = q_l_live_t + (dq_t_lim / dq_t_n) * dq_t
                    if (
                        is_90cm_tail
                        and (not self.brace.active)
                        and tilt > 1.20
                        and fm > 8.0
                    ):
                        # Immediately unwind MIT virtual spring on unbraced tail-sweep tips
                        # so final 1-3 seams never lever the unbraced tank past 3.0 deg.
                        bleed_t = 0.65 if tilt > 1.75 else 0.40
                        q_l = q_l + bleed_t * (q_l_live_t - q_l)
                self.env.command_arm("L", q_l)
                self.env.command_gripper("L", open_l)
                if self.brace.active:
                    f_ov_tail = 24.0 if fm > 36.0 else 18.0
                    hold_r_tail_air = False
                    if is_90cm_tail:
                        tfn_r_t = float(task._filtered_tank_fn.get("R", 0.0))
                        f_r_mag_t = float(
                            np.linalg.norm(_ext_wrench_world(self.env, "R")[0])
                        )
                        if tfn_r_t < 2.0 and f_r_mag_t < 2.0:
                            q_r_ta = self.env.get_arm_qpos("R").copy()
                            self.brace._contact_q = q_r_ta
                            self.brace.q_cmd = q_r_ta
                            if tilt > 0.25:
                                self.brace._force_cmd_n = 0.0
                                hold_r_tail_air = True
                            else:
                                self.brace._force_cmd_n = min(
                                    self.brace._force_cmd_n, 8.0
                                )
                                f_ov_tail = 8.0
                        elif tfn_r_t > 42.0 or f_r_mag_t > 44.0:
                            q_r_t = self.env.get_arm_qpos("R")
                            self.brace._contact_q = self.brace._contact_q + 0.45 * (
                                q_r_t - self.brace._contact_q
                            )
                            self.brace._force_cmd_n = min(self.brace._force_cmd_n, 24.0)
                            f_ov_tail = 24.0
                    if hold_r_tail_air:
                        self.env.command_arm("R", self.brace.q_cmd)
                        self.env.command_gripper("R", self.brace.grip_open_frac)
                    else:
                        brace_hold(fm=None, fw=None, f_ov=f_ov_tail)
                elif q_r_unpinned is not None:
                    self.env.command_arm("R", q_r_unpinned)
                    self.env.command_gripper("R", 0.0)
                step_cb(SkillPhase.SEAM_PEEL)

        if (
            s2_anchor_base is not None
            and self.brace.active
            and self.brace._anchor_local_3 is not None
        ):
            self.brace._anchor_local_3 = s2_anchor_base.copy()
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
        is_90cm_r2 = self.env.station_spec.kind == StationKind.FRONT_90CM
        p_r_hi = np.array(
            [
                float(base_pos[0]) + (0.24 if is_90cm_r2 else 0.12),
                float(base_pos[1]) + (0.54 if is_90cm_r2 else 0.44),
                th + (0.62 if is_90cm_r2 else 0.65),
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
        br2_nom = (
            34.0
            if is_pos_s2
            else (32.0 if is_90cm_r2 else self.cfg.stage2_brace_force_n)
        )
        s2_press_mode = str(self.cfg.brace_press_mode)
        s2_xy = (-0.144, -0.254) if is_pos_s2 else self.cfg.stage2_brace_xy_local
        if is_90cm_r2 and (not is_pos_s2) and self._s1_far_north and obs_stiff >= 0.5:
            _, _, yaw_s2_0, _ = self.env.get_tank_pose_se2()
            if yaw_s2_0 <= math.radians(4.0):
                # Shift stiff non-CCW Stage-2 brace 7 mm West inside long_X_A for extra
                # East soft-zone margin and anti-tipping torque during 60 N Clip-2 pulls.
                s2_xy = (-0.146, -0.272)
        s2_jaw_lift = self.cfg.stage2_brace_jaw_lift_rad
        s2_fwd_hint = _normalize(0.81 * u_fwd + 0.58 * u_left)
        self.brace.snap_shed_n = 5.0
        self.brace.snap_shed_ticks = 2
        self._brace_recentering = False
        self.brace.engage(
            "R",
            "neg_y",
            self.env.data.xpos[task.tank_body].copy(),
            br2_nom,
            step_cb,
            hold_other_arm_q=q_l,
            target_local_xy=s2_xy,
            press_mode=s2_press_mode,
            jaw_lift_rad=s2_jaw_lift,
            bevel_pitch_rad=-math.radians(48.5 if is_pos_s2 else 51.0),
            forward_hint=s2_fwd_hint,
        )
        if is_90cm_r2 and (not is_pos_s2) and self.brace.active:
            # Post-engage +3.5 deg steeper target pitch with IK-updated wrist lock lifts
            # R_jaw1_silicone_back_col strictly inside y >= -0.306 while preserving baseline
            # yaw=35.6 deg head clearance on long_X_A.
            rot_s2_steep = self.ik.bevel_brace_orientation(
                self.brace.normal,
                "R",
                pitch_rad=-math.radians(54.5),
                forward_hint=s2_fwd_hint,
            )
            self.brace.rot_target = rot_s2_steep
            p_r_cur_b, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
            q_r_cur_b = self.env.get_arm_qpos("R")
            ik_wr = self.ik.solve_arm_ik(
                "R",
                p_r_cur_b,
                rot_s2_steep,
                site_kind="tcp",
                q_init=q_r_cur_b,
                q_ref_bias=q_r_cur_b,
                rot_weight=0.5,
                max_iters=12,
                check_clearance=False,
                allow_tank_contact=True,
                allow_reseed=False,
            )
            self.brace._wrist_lock_q = ik_wr.q[4:7].copy()
        br2_hold = self._make_brace_hold(
            "R",
            br2_nom,
            35.0
            if (is_90cm_r2 and not is_pos_s2)
            else self.cfg.stage2_brace_bleed_thresh_n,
            steer_fwd_hint=s2_fwd_hint if (is_90cm_r2 and not is_pos_s2) else None,
            steer_base_pitch_deg=-54.5,
        )

        def _release_r_brace_head_safe(hold_q_l: np.ndarray) -> None:
            """Release R brace cleanly without folding R_elbow into head_pitch_link."""
            if not self.brace.active:
                return
            p_r_now, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
            near_head = is_90cm_r2 and float(p_r_now[1]) < float(base_pos[1]) + 0.78
            if near_head:
                # Bleed downward preload to live qpos and use full self-clearance-guarded
                # Cartesian retreat (unlike unguarded brace.release()) so R_elbow never
                # clips head_pitch_link even when the tank sits close to the robot chest.
                q_r_bleed = self.env.get_arm_qpos("R").copy()
                for _ in range(4):
                    self.env.command_arm("R", q_r_bleed)
                    self.env.command_gripper("R", self.brace.grip_open_frac)
                    self.env.command_arm("L", hold_q_l)
                    step_cb(SkillPhase.RETREAT)
                self.brace.active = False
                p_r_after, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
                p_r_lift = (
                    np.array(
                        [
                            float(p_r_after[0]),
                            float(p_r_after[1]),
                            max(float(p_r_after[2]) + 0.14, th + 0.50),
                        ],
                        dtype=np.float64,
                    )
                    if self._s1_far_north
                    else np.array(
                        [
                            float(p_r_after[0]) + 0.04,
                            float(p_r_after[1]) + 0.04,
                            float(p_r_after[2]) + 0.06,
                        ],
                        dtype=np.float64,
                    )
                )
                _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    "R",
                    p_r_lift,
                    None,
                    "tcp",
                    0.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_speed_mps=0.28,
                    pos_tol_m=0.020,
                    max_steps=20 if self._s1_far_north else 16,
                    allow_tank_contact=True,
                    safe_margin=0.024,
                    hold_other_arm_q=hold_q_l,
                )
                p_r_clear = np.array(
                    [
                        max(float(p_r_after[0]) + 0.26, float(base_pos[0]) + 0.28),
                        max(float(p_r_after[1]) + 0.08, float(base_pos[1]) + 0.56),
                        max(float(p_r_after[2]) + 0.14, th + 0.54)
                        if self._s1_far_north
                        else min(max(float(p_r_after[2]) + 0.06, th + 0.38), th + 0.44),
                    ],
                    dtype=np.float64,
                )
                _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    "R",
                    p_r_clear,
                    None,
                    "tcp",
                    0.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_speed_mps=0.34,
                    pos_tol_m=0.025,
                    max_steps=32,
                    allow_tank_contact=False,
                    safe_margin=0.025,
                    hold_other_arm_q=hold_q_l,
                )
            else:
                self.brace.normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                self.brace.release(step_cb, hold_other_arm_q=hold_q_l)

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
            (
                np.array(
                    [-0.56, -0.26, 0.76] if is_90cm_r2 else [-0.55, -0.25, 0.78],
                    dtype=np.float64,
                ),
                0.85 * v_s2,
                fs2,
                fc2,
            ),
            (
                np.array(
                    [-0.60, -0.28, 0.74] if is_90cm_r2 else [-0.58, -0.27, 0.75],
                    dtype=np.float64,
                ),
                0.85 * v_s2,
                fs2,
                fc2,
            ),
            (
                np.array(
                    [-0.67, -0.32, 0.71] if is_90cm_r2 else [-0.58, -0.31, 0.74],
                    dtype=np.float64,
                ),
                0.85 * v_s2,
                fs2,
                fc2,
            ),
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
            regrasps
            < (
                3
                if (
                    is_90cm_r2
                    and (not is_pos_s2)
                    and float(self.env.data.time) < 92.0
                    and (float(self.env.data.time) - self._peel_start_time_s)
                    < (
                        66.0
                        if int(self.env.get_seam_state("neg_y")["intact"]) <= 4
                        else (72.0 if getattr(self, "_s2_any_zb_bail", False) else 56.0)
                    )
                )
                else self.cfg.stage2_max_regrasps
            )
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

            def _rg_brace_hold() -> float:
                if (
                    is_90cm_r2
                    and self.brace.active
                    and float(self.env.data.xpos[task.tank_body][1]) < -0.58
                    and int(task.metrics.clips_broken) >= 3
                    and float(task._filtered_tank_fn.get("R", 0.0)) < 4.0
                ):
                    q_r_fl = self.env.get_arm_qpos("R").copy()
                    self.brace._contact_q = q_r_fl
                    self.brace.q_cmd = q_r_fl
                    self.brace._force_cmd_n = 0.0
                    self.env.command_arm("R", q_r_fl)
                    self.env.command_gripper("R", self.brace.grip_open_frac)
                    return 0.0
                return br2_hold(f_ov=32.0)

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
                brace_hold_cb=_rg_brace_hold,
            )
            # Re-seat R brace onto the flat dome plateau if it drifted off long_X_A, unloaded,
            # or was parked during the previous pass, while L is safely open and high.
            fw_rg_chk, _ = _ext_wrench_world(self.env, "L")
            p_tk_rg, r_tk_rg = self._tank_pose()
            re_head_safe = (not is_90cm_r2) or float(p_tk_rg[1]) >= float(
                base_pos[1]
            ) + 0.85
            need_r_reseat = False
            if self.brace.active:
                rg_is_bevel = self.brace.press_mode in ("bevel_closed", "bevel_open")
                if rg_is_bevel:
                    p_rt_chk, r_rt_chk = self.env.get_site_pose(
                        self.env.tcp_site_id["R"]
                    )
                    p_r_chk = p_rt_chk + r_rt_chk @ SILICONE_BEVEL_OFFSET_IN_TCP
                else:
                    p_r_chk, _ = self.env.get_site_pose(self.env.pad_site_id["R"])
                p_r_loc = r_tk_rg.T @ (p_r_chk - p_tk_rg)
                tfn_rg = float(task._filtered_tank_fn.get("R", 0.0))
                need_r_reseat = (
                    not is_point_in_tank_hard_zone(float(p_r_loc[0]), float(p_r_loc[1]))
                ) or tfn_rg < 22.0
            elif is_90cm_r2 and (not is_pos_s2):
                if int(task.metrics.clips_broken) < 3:
                    need_r_reseat = True
                else:
                    _, _, yaw_rg_now, _ = self.env.get_tank_pose_se2()
                    intact_rg_now = int(self.env.get_seam_state("neg_y")["intact"])
                    if (
                        intact_rg_now >= 3
                        and abs(float(yaw_rg_now)) <= math.radians(18.0)
                        and float(p_tk_rg[1]) >= float(base_pos[1]) + 0.84
                    ):
                        hit_rg = self.env.raycast_tank_surface_local(
                            s2_xy[0], s2_xy[1], normal_out=True
                        )
                        if hit_rg is not None:
                            p_s_rg, n_s_rg = hit_rg
                            rot_rg_chk = self.ik.bevel_brace_orientation(
                                n_s_rg,
                                "R",
                                pitch_rad=-math.radians(51.0),
                                forward_hint=s2_fwd_hint,
                            )
                            p_t_rg = p_s_rg - rot_rg_chk @ SILICONE_BEVEL_OFFSET_IN_TCP
                            q_r_seed_rg = self.env.get_arm_qpos("R").copy()
                            ik_rg_chk = self.ik.solve_arm_ik(
                                "R",
                                p_t_rg,
                                rot_rg_chk,
                                site_kind="tcp",
                                q_init=q_r_seed_rg,
                                q_ref_bias=q_r_seed_rg,
                                rot_weight=0.5,
                                max_iters=36,
                                check_clearance=False,
                                allow_tank_contact=True,
                                allow_reseed=False,
                            )
                            _, det_rg_chk, *_ = self.ik.clearance_breakdown(
                                ik_rg_chk.q, "R", allow_tank_contact=True
                            )
                            if (
                                float(ik_rg_chk.pos_err_m) <= 0.018
                                and float(det_rg_chk.get("d_torso", 0.0)) >= 0.024
                                and float(det_rg_chk.get("d_self", 0.0)) >= 0.015
                                and float(det_rg_chk.get("d_other_arm", 0.0)) >= 0.020
                                and float(det_rg_chk.get("d_tank_non_hand", 0.0))
                                >= 0.010
                                and float(det_rg_chk.get("d_tank_metal", 0.0)) >= 0.004
                            ):
                                need_r_reseat = True
            if (
                re_head_safe
                and float(np.linalg.norm(fw_rg_chk)) < 12.0
                and need_r_reseat
            ):
                if self.brace.active:
                    _release_r_brace_head_safe(q_l)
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
                    22.0 if (is_90cm_r2 and not is_pos_s2) else br2_nom,
                    step_cb,
                    hold_other_arm_q=q_l,
                    target_local_xy=s2_xy,
                    press_mode=s2_press_mode,
                    jaw_lift_rad=s2_jaw_lift,
                    bevel_pitch_rad=-math.radians(48.5 if is_pos_s2 else 51.0),
                    forward_hint=s2_fwd_hint,
                )
                if is_90cm_r2 and (not is_pos_s2) and self.brace.active:
                    rot_s2_re = self.ik.bevel_brace_orientation(
                        self.brace.normal,
                        "R",
                        pitch_rad=-math.radians(54.5),
                        forward_hint=s2_fwd_hint,
                    )
                    self.brace.rot_target = rot_s2_re
                    p_r_cur_re, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
                    q_r_cur_re = self.env.get_arm_qpos("R")
                    ik_wr_re = self.ik.solve_arm_ik(
                        "R",
                        p_r_cur_re,
                        rot_s2_re,
                        site_kind="tcp",
                        q_init=q_r_cur_re,
                        q_ref_bias=q_r_cur_re,
                        rot_weight=0.5,
                        max_iters=12,
                        check_clearance=False,
                        allow_tank_contact=True,
                        allow_reseed=False,
                    )
                    self.brace._wrist_lock_q = ik_wr_re.q[4:7].copy()
                    has_sr_re, _, _, _, soft_fn_re, _ = self._soft_zone_contact_state(
                        "R"
                    )
                    if (
                        self._s1_far_north
                        and has_sr_re
                        and soft_fn_re > 4.0
                        and int(task.metrics.clips_broken) >= 3
                    ):
                        _release_r_brace_head_safe(q_l)
            elif (
                is_90cm_r2
                and self.brace.active
                and (
                    (
                        float(p_tk_rg[1]) < -0.58
                        and int(task.metrics.clips_broken) >= 3
                        and float(task._filtered_tank_fn.get("R", 0.0)) < 4.0
                    )
                    or (
                        self._s1_far_north
                        and (not re_head_safe)
                        and int(task.metrics.clips_broken) >= 3
                        and self._soft_zone_contact_state("R")[0]
                    )
                )
            ):
                # Park floating or soft-zone-stranded R brace when tank drifted far South
                # so R neither presses soft dome nor blocks APPROACH.
                _release_r_brace_head_safe(q_l)
            ac_rem = list(self.env.get_seam_state("neg_y")["active_cols"])
            if not ac_rem:
                break
            if (
                getattr(self, "_s2_last_zb_bail", False)
                and max(ac_rem) >= 12
                and max(ac_rem) not in tried_cols
            ):
                rcol = max(ac_rem)
            else:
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
            if (
                not ok_l
                and all(c in tried_cols for c in ac_rem)
                and ((not self._s1_far_north) or len(ac_rem) > 2 or regrasps >= 2)
            ):
                break

        # Once fully detached (0 intact welds), lift L gently while R still holds the tank flat
        # so any residual tank-tack adhesion separates cleanly without tipping, then release R.
        fully_detached = int(self.env.get_seam_state("neg_y")["intact"]) == 0
        q_r_hold: np.ndarray | None = None
        if fully_detached:
            # Drop residual MIT pull windup immediately upon detachment so a snagged or
            # pad-pinned ribbon never transmits upward tipping tension into the tank.
            # When detached very low beside the table (< th + 0.22), lift L cleanly first
            # so releasing gravity windup cannot sag L_base_cam_bracket_col onto table_top.
            lifted_low_det = False
            if is_90cm_r2:
                p_l_det_z = float(
                    self.env.get_site_pose(self.env.tcp_site_id["L"])[0][2]
                )
                if p_l_det_z < th + 0.16:
                    lifted_low_det = True
                    q_l = self.env.get_arm_qpos("L").copy()
                    for _ in range(30):
                        p_lz_cur, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                        if float(p_lz_cur[2]) >= th + 0.27:
                            break
                        clr_ld = float(p_lz_cur[2]) >= th + 0.08
                        v_ld = (
                            np.array([-0.16, -0.20, 0.42], dtype=np.float64)
                            if clr_ld
                            else np.array([0.0, 0.0, 0.45], dtype=np.float64)
                        )
                        q_l = self.ik.step_differential_ik(
                            "L",
                            v_ld,
                            None,
                            site_kind="tcp",
                            dt=0.02,
                            max_dq_rad=0.080,
                            check_clearance=clr_ld,
                            allow_tank_contact=not clr_ld,
                            q_cur=q_l,
                            rot_weight=0.0,
                            safe_margin=0.012,
                        )
                        self.env.command_arm("L", q_l)
                        self.env.command_gripper("L", open_l)
                        if self.brace.active:
                            br2_hold(f_ov=12.0)
                        step_cb(SkillPhase.CARRY_DROP)
            if not lifted_low_det:
                q_l = self.env.get_arm_qpos("L").copy()
            if is_90cm_r2 and self.brace.active:
                # If detachment occurred low beside the tank sidewall (e.g., during a low
                # regrasp clamp on col 1), open L jaws while R still gently holds the tank
                # so enabling flex-tank collision cannot trap the flash between L and hull.
                p_l_det_90, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                low_det_thr_90 = th + (0.35 if self._s1_far_north else 0.30)
                if float(p_l_det_90[2]) < low_det_thr_90:
                    open_l = self._open_jaws_smooth(
                        "L",
                        q_l,
                        open_l,
                        br2_hold,
                        step_cb,
                        phase=SkillPhase.CARRY_DROP,
                        brace_f_ov=18.0,
                        max_ticks=20,
                    )
                    if self._s1_far_north:
                        # Lift L cleanly West-Up after opening low jaws so L_base_d405_cam_col
                        # clears the detached flash ribbon before flex-tank collision enables.
                        for _ in range(18):
                            p_l_cl_cd, _ = self.env.get_site_pose(
                                self.env.tcp_site_id["L"]
                            )
                            if float(p_l_cl_cd[2]) >= th + 0.42:
                                break
                            q_l = self.ik.step_differential_ik(
                                "L",
                                np.array([-0.14, -0.06, 0.32], dtype=np.float64),
                                None,
                                site_kind="tcp",
                                dt=0.02,
                                max_dq_rad=0.045,
                                check_clearance=True,
                                allow_tank_contact=False,
                                q_cur=q_l,
                                rot_weight=0.05,
                                safe_margin=0.015,
                            )
                            self.env.command_arm("L", q_l)
                            self.env.command_gripper("L", open_l)
                            br2_hold(f_ov=16.0)
                            step_cb(SkillPhase.CARRY_DROP)
                    for _ in range(55):
                        if bool(task._flex_tank_col_enabled.get("neg_y", False)):
                            break
                        self.env.command_arm("L", q_l)
                        self.env.command_gripper("L", open_l)
                        br2_hold(f_ov=16.0)
                        step_cb(SkillPhase.CARRY_DROP)
                # On FRONT_90CM, settle tilt gently then release R brace BEFORE lifting L so
                # R never pins the detached ribbon or spikes brace/non-hand contacts on drop.
                self.brace._contact_q = self.env.get_arm_qpos("R").copy()
                self.brace._force_cmd_n = min(self.brace._force_cmd_n, 14.0)
                r_floating_cd = (
                    float(task._filtered_tank_fn.get("R", 0.0)) < 2.0
                    and float(self.env.get_tank_pose_se2()[3]) < 0.35
                )
                for k_rel in range(0 if r_floating_cd else 18):
                    _, _, _, t_rel = self.env.get_tank_pose_se2()
                    fr_rel, _ = _ext_wrench_world(self.env, "R")
                    self.env.command_arm("L", q_l)
                    self.env.command_gripper("L", open_l)
                    if (
                        float(np.linalg.norm(fr_rel)) > 26.0
                        or float(task._filtered_tank_fn.get("R", 0.0)) < 3.0
                        or t_rel < 0.8
                    ):
                        self.env.command_arm("R", self.env.get_arm_qpos("R").copy())
                        self.env.command_gripper("R", self.brace.grip_open_frac)
                    else:
                        br2_hold(f_ov=12.0)
                    step_cb(SkillPhase.CARRY_DROP)
                    if k_rel >= 4 and t_rel < 0.6:
                        break
                # Actively bleed any residual pad-pinned ribbon tension on L (never
                # downward into the ribbon) before and during R release so lifting R
                # cannot yank L above 75 N while L stays closed (cam == 0 N).
                q_l_yield = [self.env.get_arm_qpos("L").copy()]
                open_l_cd = [open_l]
                q_r_bleed_cd = self.env.get_arm_qpos("R").copy()
                for _ in range(16):
                    fl_cd, _ = _ext_wrench_world(self.env, "L")
                    fml_cd = float(np.linalg.norm(fl_cd))
                    d_fl_cd, _ = self.ik._flex_non_hand_pairs(
                        self.env.data, "L", ("neg_y",), 0.02
                    )
                    if fml_cd <= 12.0 and d_fl_cd >= 0.004:
                        break
                    v_cd = (
                        -0.08 * (fl_cd / max(fml_cd, 1.0))
                        if fml_cd > 12.0
                        else np.zeros(3, dtype=np.float64)
                    )
                    if float(v_cd[2]) < 0.0:
                        v_cd[2] = 0.0
                    if d_fl_cd < 0.004:
                        v_cd[2] = max(float(v_cd[2]), 0.12)
                    q_l_yield[0] = self.ik.step_differential_ik(
                        "L",
                        v_cd,
                        None,
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.025,
                        check_clearance=True,
                        allow_tank_contact=True,
                        q_cur=q_l_yield[0],
                        rot_weight=0.05,
                        safe_margin=0.012,
                    )
                    if r_floating_cd:
                        q_r_bleed_cd = self.ik.step_differential_ik(
                            "R",
                            np.array([0.0, 0.0, 0.25], dtype=np.float64),
                            np.zeros(3, dtype=np.float64),
                            site_kind="tcp",
                            dt=0.02,
                            max_dq_rad=0.035,
                            check_clearance=True,
                            allow_tank_contact=False,
                            q_cur=q_r_bleed_cd,
                            rot_weight=0.0,
                            safe_margin=0.012,
                        )
                    self.env.command_arm("L", q_l_yield[0])
                    self.env.command_gripper("L", open_l_cd[0])
                    self.env.command_arm("R", q_r_bleed_cd)
                    self.env.command_gripper("R", self.brace.grip_open_frac)
                    step_cb(SkillPhase.CARRY_DROP)
                q_l = q_l_yield[0].copy()

                orig_step_cb_ref = step_cb

                def _step_cb_rel_cd(ph_cd: SkillPhase) -> None:
                    fl_y, _ = _ext_wrench_world(self.env, "L")
                    fm_y = float(np.linalg.norm(fl_y))
                    _, _, _, t_cd = self.env.get_tank_pose_se2()
                    d_fl_rel = (
                        self.ik._flex_non_hand_pairs(
                            self.env.data, "L", ("neg_y",), 0.03
                        )[0]
                        if self._s1_far_north
                        else 1.0
                    )
                    if t_cd > 1.20 and fm_y > 16.0:
                        # Snagged detached ribbon tipping unbraced tank: release jaws
                        # immediately so the ribbon drops before tilt reaches 3 deg.
                        open_l_cd[0] = min(1.0, open_l_cd[0] + 0.20)
                    if fm_y > 14.0 or d_fl_rel < 0.018:
                        v_y = (
                            -0.14 * (fl_y / max(fm_y, 1.0))
                            if fm_y > 14.0
                            else np.zeros(3, dtype=np.float64)
                        )
                        p_l_cd_z = float(
                            self.env.get_site_pose(self.env.tcp_site_id["L"])[0][2]
                        )
                        if float(v_y[2]) < 0.0 and not (
                            t_cd > 1.20 and p_l_cd_z > th + 0.25
                        ):
                            v_y[2] = 0.0
                        if d_fl_rel < 0.018:
                            v_y[0] = min(float(v_y[0]), -0.10)
                            v_y[1] = min(float(v_y[1]), -0.06)
                            v_y[2] = max(float(v_y[2]), 0.24)
                        q_cur_y = (
                            self.env.get_arm_qpos("L").copy()
                            if (fm_y > 30.0 or t_cd > 1.20)
                            else q_l_yield[0]
                        )
                        q_l_yield[0] = self.ik.step_differential_ik(
                            "L",
                            v_y,
                            None,
                            site_kind="tcp",
                            dt=0.02,
                            max_dq_rad=0.040,
                            check_clearance=True,
                            allow_tank_contact=True,
                            q_cur=q_cur_y,
                            rot_weight=0.05,
                            safe_margin=0.012,
                        )
                    self.env.command_arm("L", q_l_yield[0])
                    self.env.command_gripper("L", open_l_cd[0])
                    orig_step_cb_ref(ph_cd)

                step_cb = _step_cb_rel_cd
                try:
                    _release_r_brace_head_safe(q_l)
                finally:
                    step_cb = orig_step_cb_ref
                open_l = open_l_cd[0]
                q_l = self.env.get_arm_qpos("L").copy()
            elif self.brace.active:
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
                _release_r_brace_head_safe(q_l)
            p_r_rel, r_r_rel = self.env.get_site_pose(self.env.tcp_site_id["R"])
            is_90cm_cd = self.env.station_spec.kind == StationKind.FRONT_90CM
            p_r_park = np.array(
                [
                    float(p_r_rel[0]) + (0.10 if is_90cm_cd else 0.0),
                    max(
                        float(p_r_rel[1]) - (0.04 if is_90cm_cd else 0.0),
                        float(base_pos[1]) + 0.62 if is_90cm_cd else -9.0,
                    ),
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
            if is_90cm_cd:
                for _ in range(65):
                    if bool(task._flex_tank_col_enabled.get("neg_y", False)):
                        break
                    self.env.command_arm("L", q_l)
                    self.env.command_gripper("L", open_l)
                    self.env.command_arm("R", q_r_hold)
                    self.env.command_gripper("R", 0.0)
                    step_cb(SkillPhase.CARRY_DROP)

        if is_90cm_r2 and fully_detached and q_r_hold is not None:
            # On fixed-base FRONT_90CM (conveyor > 2 m away), open L cleanly in place after
            # R parks and flex-tank collision enables so the detached ribbon drops without
            # grazing L_base_d405_cam_col during lateral carry.
            self._open_jaws_smooth(
                "L",
                q_l,
                open_l,
                lambda f_ov=None: (
                    self.env.command_arm("R", q_r_hold),
                    self.env.command_gripper("R", 0.0),
                )[0],
                step_cb,
                phase=SkillPhase.CARRY_DROP,
                max_ticks=20,
            )
            return regrasps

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
                _release_r_brace_head_safe(q_l)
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
            self._s1_ear_rot_loc = None
            self._peel_start_time_s = float(self.env.data.time)
            branch_snapshot: dict[str, Any] | None = None

            if untuck_first:
                _untuck_arms_to_ready(self.env, self.ik, step_cb)

            base_pos_s1, u_fwd, u_left, _ = self.env.get_base_frame()
            is_pos_s1 = self.env.control_mode == ControlMode.POSITION_FF
            is_90cm_s1 = self.env.station_spec.kind == StationKind.FRONT_90CM
            _, p_tk_s1_y, yaw_s1_0, _ = self.env.get_tank_pose_se2()
            dy_s1 = float(p_tk_s1_y) - float(base_pos_s1[1])
            # Rotate Stage-1 L bevel +6.5 deg CW (~49 deg CW) when either (a) far-North square
            # reach (0.935..0.954 m, -1.8..+1.25 deg) needs extra long_X_B bevel margin without
            # over-rotating on CCW tanks, or (b) mid-North CW-yawed reach (0.926..0.939 m,
            # yaw <= -2.0 deg) compensates CW tank rotation to preserve tank-frame bevel angle.
            self._s1_far_north = (
                is_90cm_s1
                and (not is_pos_s1)
                and (
                    (
                        0.935 <= dy_s1 <= 0.954
                        and math.radians(-1.8) <= float(yaw_s1_0) <= math.radians(1.25)
                    )
                    or (
                        0.926 <= dy_s1 <= 0.939
                        and float(yaw_s1_0) <= -math.radians(2.0)
                    )
                )
            )
            if is_90cm_s1 and (not is_pos_s1):
                br1_nom = float(
                    np.clip(min(spec.brace_force_target_n, 34.0), 31.0, 34.0)
                )
            else:
                br1_nom = float(
                    np.clip(
                        max(spec.brace_force_target_n, 36.0)
                        if is_pos_s1
                        else min(
                            spec.brace_force_target_n,
                            self.cfg.stage1_brace_force_n + 1.5,
                        ),
                        34.0 if is_pos_s1 else 32.0,
                        38.0 if is_pos_s1 else 35.5,
                    )
                )

            s1_xy = (
                (0.122, -0.364)
                if is_pos_s1
                else (
                    ((0.124, -0.380) if self._s1_far_north else (0.120, -0.380))
                    if is_90cm_s1
                    else self.cfg.stage1_brace_xy_local
                )
            )
            # On 90 cm station, use ~49 deg CW hint in far-North square reach and ~42.5 deg
            # CW hint in compact/yawed reach so L bevel stays inside long_X_B (x >= 0.076).
            s1_fwd = (
                (
                    _normalize(0.656 * u_fwd - 0.755 * u_left)
                    if self._s1_far_north
                    else _normalize(0.737 * u_fwd - 0.676 * u_left)
                )
                if is_90cm_s1
                else _normalize(0.94 * u_fwd - 0.34 * u_left)
            )
            self._brace_recentering = False
            self._r_used_pass2 = False
            self._s2_any_zb_bail = False
            self._l_steer_ticks = 0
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
            if is_90cm_s1 and (not is_pos_s1) and self.brace.active:
                # Post-engage +3.5 deg steeper target pitch lifts L_jaw1_silicone_back_col
                # clear of x < 0.076 during Clip-1 load while keeping wrist lock active.
                rot_s1_steep = self.ik.bevel_brace_orientation(
                    self.brace.normal,
                    "L",
                    pitch_rad=-math.radians(53.0),
                    forward_hint=s1_fwd,
                )
                self.brace.rot_target = rot_s1_steep
                p_l_cur, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                q_l_cur = self.env.get_arm_qpos("L")
                ik_w = self.ik.solve_arm_ik(
                    "L",
                    p_l_cur,
                    rot_s1_steep,
                    site_kind="tcp",
                    q_init=q_l_cur,
                    q_ref_bias=q_l_cur,
                    rot_weight=0.5,
                    max_iters=12,
                    check_clearance=False,
                    allow_tank_contact=True,
                    allow_reseed=False,
                )
                self.brace._wrist_lock_q = ik_w.q[4:7].copy()
            br1_hold = self._make_brace_hold(
                "L",
                br1_nom,
                38.0
                if is_pos_s1
                else (34.0 if is_90cm_s1 else self.cfg.stage1_brace_bleed_thresh_n),
                steer_fwd_hint=s1_fwd if (is_90cm_s1 and not is_pos_s1) else None,
                steer_base_pitch_deg=-53.0,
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
                    "s1_ear_rot_loc": (
                        self._s1_ear_rot_loc.copy()
                        if self._s1_ear_rot_loc is not None
                        else None
                    ),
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
            self._s1_ear_rot_loc = (
                np.asarray(meta["s1_ear_rot_loc"], dtype=np.float64).copy()
                if meta.get("s1_ear_rot_loc") is not None
                else None
            )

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
        is_90cm_post = self.env.station_spec.kind == StationKind.FRONT_90CM
        _, u_fwd_p, u_left_p, _ = self.env.get_base_frame()
        s1_fwd_p = (
            _normalize(0.737 * u_fwd_p - 0.676 * u_left_p) if is_90cm_post else None
        )
        br1_hold = self._make_brace_hold(
            "L",
            br1_nom,
            38.0
            if self.env.control_mode == ControlMode.POSITION_FF
            else (34.0 if is_90cm_post else self.cfg.stage1_brace_bleed_thresh_n),
            steer_fwd_hint=(
                s1_fwd_p
                if (is_90cm_post and self.env.control_mode == ControlMode.MIT_PHASE4)
                else None
            ),
            steer_base_pitch_deg=-53.0,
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
        min_broken_req = int(sm_final["total"]) if is_90cm_post else 6
        if int(sm_final["broken"]) < min_broken_req:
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
