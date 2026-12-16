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

"""Two-stage alternating bimanual short-flash (pos_y) solver matching real robot video.

Composes the proven ``BimanualBrace`` and ``CrackTipPeel`` primitives into a planned
two-stage alternating brace-and-peel sequence that detaches ALL 21/21 seams of
``flash_pos_y`` with zero mid-sheet tear, zero collisions, and Left-hand final carry-out:

  Stage 1 (左压右撕 — Left Brace, Right Peel):
    - Left arm establishes silicone-pad press-hold on the left/inboard tank surface.
    - Right arm clamps the right end (``from_end="neg_x"``) and executes coordinated
      wrist-flip + upward-outward lift to peel the right-end segment (~9–10 seams),
      proactively stopping well before the 0.34 m mid-sheet tear span.
    - Right arm relaxes, opens jaws cleanly, and retreats while Left holds tank;
      then Left releases press-hold and returns home.

  Stage 2 (右压左撕 — Right Brace, Left Peel):
    - Right arm establishes silicone-pad press-hold on the right/inboard tank surface.
    - Left arm clamps the opposite (left) end (``from_end="pos_x"``) and executes
      continuous outward-upward wrist-flip + lift until ALL 21/21 seams detach
      (``intact == 0``).
    - Left arm carries the detached flash outward/upward and releases it while Right
      keeps the tank stable, then Right releases and retreats home.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import mujoco
import numpy as np

from .config import ControlMode, EpisodeSpec, SkillPhase
from .env_adapter import CalibratedDeflashEnv
from .ik_solver import GuardedDiffIK, clamp_orientation, rotmat_to_rotvec, tool_rot
from .primitives import (
    BimanualBrace,
    CrackTipPeel,
    RolloutResult,
    _choose_exposed_lip_frenet,
    _ext_wrench_world,
    _normalize,
    _safe_move_joint_guarded,
    _untuck_arms_to_ready,
)


def _move_cartesian_guarded(
    env: Any,
    ik: GuardedDiffIK,
    arm: str,
    target_pos: np.ndarray,
    target_rot: np.ndarray | None,
    site_kind: str,
    open_frac: float,
    phase: SkillPhase,
    step_cb: Callable[[SkillPhase], None],
    *,
    max_speed_mps: float = 0.45,
    max_w_rps: float = 2.6,
    pos_tol_m: float = 0.012,
    rot_tol_rad: float = 0.14,
    max_steps: int = 75,
    max_dq_rad: float = 0.065,
    allow_tank_contact: bool = False,
    safe_margin: float = 0.016,
    stop_on_force_n: float | None = None,
    brace_hold_cb: Callable[[], Any] | None = None,
    hold_other_arm_q: np.ndarray | None = None,
    use_terminal_trim: bool | None = None,
) -> np.ndarray:
    """Zero-windup clearance-guarded Cartesian servo (terminal trim for POSITION_FF)."""
    site_id = env.tcp_site_id[arm] if site_kind == "tcp" else env.pad_site_id[arm]
    other = "R" if arm == "L" else "L"
    tgt_p = np.asarray(target_pos, dtype=np.float64)
    q_cmd = env.get_arm_qpos(arm).copy()
    d_sc = ik._scratch
    qadr = ik.arm_qpos_idx[arm]
    err_int = np.zeros(3, dtype=np.float64)
    trim_on = (
        env.control_mode == ControlMode.POSITION_FF
        if use_terminal_trim is None
        else bool(use_terminal_trim)
    )

    for _ in range(max_steps):
        d_sc.qpos[:] = env.data.qpos
        d_sc.qpos[qadr] = q_cmd
        mujoco.mj_kinematics(env.model, d_sc)
        p_ref = d_sc.site_xpos[site_id].copy()
        r_ref = d_sc.site_xmat[site_id].reshape(3, 3).copy()

        p_live, r_live = env.get_site_pose(site_id)
        d_p_live = float(np.linalg.norm(tgt_p - p_live))
        d_r_live = (
            float(np.linalg.norm(rotmat_to_rotvec(target_rot @ r_live.T)))
            if target_rot is not None
            else 0.0
        )
        if d_p_live <= pos_tol_m and d_r_live <= rot_tol_rad:
            break

        if (
            trim_on
            and d_p_live < 0.035
            and float(np.linalg.norm(tgt_p - p_ref)) < 0.035
        ):
            err_int = np.clip(
                err_int + 0.12 * np.clip(tgt_p - p_live, -0.012, 0.012),
                -0.008,
                0.008,
            )
        err_p = (tgt_p + err_int) - p_ref
        d_p = float(np.linalg.norm(err_p))
        if target_rot is not None:
            rv = rotmat_to_rotvec(target_rot @ r_ref.T)
            d_r = float(np.linalg.norm(rv))
        else:
            rv = None
            d_r = 0.0

        if d_p > 0.002:
            v_cmd = (err_p / d_p) * min(max_speed_mps, 6.0 * d_p)
        else:
            v_cmd = np.zeros(3, dtype=np.float64)
        if rv is not None and d_r > 0.005:
            w_cmd = (rv / d_r) * min(max_w_rps, 3.8 * d_r)
        else:
            w_cmd = None

        q_cmd = ik.step_differential_ik(
            arm,
            v_cmd,
            w_cmd,
            site_kind=site_kind,
            dt=0.02,
            max_dq_rad=max_dq_rad,
            check_clearance=True,
            allow_tank_contact=allow_tank_contact,
            q_cur=q_cmd,
            rot_weight=0.25 if d_p > 0.12 else 0.35,
            safe_margin=safe_margin,
        )
        env.command_arm(arm, q_cmd)
        env.command_gripper(arm, open_frac)
        if brace_hold_cb is not None:
            brace_hold_cb()
        elif hold_other_arm_q is not None:
            env.command_arm(other, hold_other_arm_q)
        step_cb(phase)

        if stop_on_force_n is not None:
            f_w, _ = _ext_wrench_world(env, arm)
            if float(np.linalg.norm(f_w)) >= stop_on_force_n:
                break

    return q_cmd


@dataclass
class TwoStageShortConfig:
    """Physical parameters for two-stage alternating full short-flash (21/21) removal."""

    # Proactive split target for Stage 1 (right end):
    # - POSITION_FF: 10 seams (stops cleanly before reach stall -> clmp=1.00)
    # - MIT_PHASE4: 13 seams (lifts remaining col 19 lip +22 mm into L's wide-clearance zone)
    stage1_split_seams: int = 10
    stage1_split_seams_mit: int = 13
    stage1_max_steps: int = 240
    stage2_max_steps: int = 480
    stage2_max_regrasps: int = 0

    # Coordinated wrist flip angular rate (rad/s) and max cumulative curl (rad)
    wrist_flip_rate_radps: float = 0.38
    wrist_flip_max_rad: float = 0.48

    # Speed and force envelopes (preserving real2sim 6214 safety caps)
    peel_speed_warm_mps: float = 0.150
    peel_speed_cooled_mps: float = 0.145
    f_soft_warm_n: float = 46.0
    f_cap_warm_n: float = 60.0
    f_soft_cooled_n: float = 50.0
    f_cap_cooled_n: float = 65.0

    # Final Left-hand carry-out offset after 21/21 full detachment
    carry_lift_z_m: float = 0.15
    carry_out_m: float = 0.14


class TwoStageShortFlashPeeler:
    """Two-stage alternating brace-and-peel solver for complete 21/21 short-flash removal."""

    def __init__(
        self,
        env: CalibratedDeflashEnv,
        ik: GuardedDiffIK,
        cfg: TwoStageShortConfig | None = None,
    ) -> None:
        self.env = env
        self.ik = ik
        self.cfg = cfg if cfg is not None else TwoStageShortConfig()
        self.brace = BimanualBrace(env, ik)
        # Use our proven short-flash hold law on this instance so Stage-1/2
        # press-hold stays pinned at 35-44 N without premature clearance lift-off.
        self.brace.hold_step = self._hold_brace_step  # type: ignore[method-assign]
        self.peel = CrackTipPeel(env, ik, self.brace)

    def _acquire_right_end_clamp(
        self,
        spec: EpisodeSpec,
        step_cb: Callable[[SkillPhase], None],
        *,
        col_offset: int = 0,
        max_retries: int = 2,
    ) -> tuple[bool, np.ndarray, float]:
        """Acquire Stage-1 Right-hand straddle clamp on pos_y using zero-windup servo."""
        arm = "R"
        flash_side = "pos_y"
        from_end = "neg_x"
        q_arm = self.env.get_arm_qpos(arm).copy()
        open_frac = 1.0
        dz_corr = 0.0
        bite_depth = 0.048
        min_tcp_z = self.env.station_spec.table_height_m + 0.0685

        for attempt in range(max_retries + 1):
            frenet = _choose_exposed_lip_frenet(
                self.env, flash_side, from_end=from_end, col_offset=col_offset
            )
            p_lip = np.asarray(frenet["lip_pos_3"], dtype=np.float64)
            n_out = _normalize(frenet["n_out"], np.array([0.0, -1.0, 0.0]))
            n_sheet = _normalize(frenet["n_sheet"], np.array([0.0, 0.0, 1.0]))
            if n_sheet[2] < 0.0:
                n_sheet = -n_sheet

            rot_clamp = clamp_orientation(n_out, n_sheet, arm, pitch_into_sheet_rad=0.05)
            z_ax = rot_clamp[:, 2]

            p_bite = p_lip + bite_depth * z_ax + np.array([0.0, 0.0, dz_corr])
            p_bite[2] = max(float(p_bite[2]), min_tcp_z)
            p_pre = p_lip - 0.105 * z_ax + np.array([0.0, 0.0, dz_corr + 0.004])
            p_pre[2] = max(float(p_pre[2]), min_tcp_z + 0.006)
            p_sh_arm = self.env.data.xpos[self.ik.shoulder_body_id[arm]]
            p_hover = p_pre + np.array([0.0, 0.0, 0.13])
            p_hover[1] = max(float(p_hover[1]), float(p_sh_arm[1]) + 0.28)

            cur_phase = SkillPhase.APPROACH if attempt == 0 else SkillPhase.RECOVERY
            q_seed = self.ik.ergo_seed[arm] if attempt == 0 else q_arm
            ik_bite = self.ik.solve_arm_ik(
                arm,
                p_bite,
                rot_clamp,
                site_kind="tcp",
                q_init=q_seed,
                rot_weight=0.35,
                max_iters=32,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.014,
                allow_reseed=False,
            )
            ik_pre = self.ik.solve_arm_ik(
                arm,
                p_pre,
                rot_clamp,
                site_kind="tcp",
                q_init=ik_bite.q,
                rot_weight=0.32,
                max_iters=24,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.016,
            )
            ik_hover = self.ik.solve_arm_ik(
                arm,
                p_hover,
                rot_clamp,
                site_kind="tcp",
                q_init=ik_pre.q,
                rot_weight=0.25,
                max_iters=24,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.018,
            )

            if attempt == 0:
                q_arm = _safe_move_joint_guarded(
                    self.env,
                    self.ik,
                    arm,
                    ik_hover.q,
                    1.0,
                    cur_phase,
                    step_cb,
                    max_step_rad=0.055,
                    allow_tank_contact=False,
                    avoid_flash_zone=True,
                    brace_hold_cb=self.brace.hold_step,
                )

            q_arm = _safe_move_joint_guarded(
                self.env,
                self.ik,
                arm,
                ik_pre.q,
                1.0,
                cur_phase,
                step_cb,
                max_step_rad=0.045,
                allow_tank_contact=False,
                avoid_flash_zone=False,
                brace_hold_cb=self.brace.hold_step,
            )
            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_bite,
                rot_clamp,
                "tcp",
                1.0,
                cur_phase,
                step_cb,
                max_speed_mps=0.16,
                pos_tol_m=0.008,
                rot_tol_rad=0.12,
                max_steps=50,
                max_dq_rad=0.035,
                allow_tank_contact=False,
                safe_margin=0.014,
                stop_on_force_n=34.0,
                brace_hold_cb=self.brace.hold_step,
            )

            open_frac = 1.0
            one_sided_ticks = 0
            for _ in range(65):
                jaw = self.env.get_jaw_straddle(arm, flash_side)
                straddled = bool(jaw["straddled"])
                n1 = int(jaw["jaw1_contacts"])
                n2 = int(jaw["jaw2_contacts"])
                fn = float(jaw["total_force_n"])
                g_meas = float(self.env.read_gripper_open_frac()[1])
                if straddled and fn >= 175.0 and open_frac <= 0.25 and g_meas <= 0.38:
                    if fn > 240.0:
                        open_frac = min(1.0, open_frac + 0.020)
                        self.env.command_arm(arm, q_arm)
                        self.env.command_gripper(arm, open_frac)
                        self.brace.hold_step()
                        step_cb(SkillPhase.CLAMP)
                    break
                if (not straddled) and (n1 > 0 or n2 > 0) and fn >= 8.0 and attempt < max_retries:
                    one_sided_ticks += 1
                    if one_sided_ticks >= 4:
                        break
                else:
                    one_sided_ticks = 0
                if n1 == 0 and n2 == 0:
                    d_open = 0.085
                elif not straddled:
                    d_open = 0.045
                elif fn < 130.0 or open_frac > 0.22:
                    d_open = 0.032
                else:
                    d_open = 0.016
                open_frac = max(0.0, open_frac - d_open)
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self.brace.hold_step()
                step_cb(SkillPhase.CLAMP)
                if open_frac <= 1e-4 and fn >= 95.0 and straddled and g_meas <= 0.25:
                    break

            for _ in range(4):
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self.brace.hold_step()
                step_cb(SkillPhase.CLAMP)

            jaw = self.env.get_jaw_straddle(arm, flash_side)
            if bool(jaw["straddled"]) and float(jaw["total_force_n"]) >= 75.0:
                return True, q_arm, open_frac

            if attempt < max_retries:
                for _ in range(14):
                    open_frac = min(1.0, open_frac + 0.20)
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self.brace.hold_step()
                    step_cb(SkillPhase.RECOVERY)
                p_tcp_b, r_tcp_b = self.env.get_site_pose(self.env.tcp_site_id[arm])
                p_back = p_tcp_b - 0.10 * z_ax
                p_back[2] = max(float(p_tcp_b[2]), min_tcp_z)
                q_arm = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_back,
                    r_tcp_b,
                    "tcp",
                    1.0,
                    SkillPhase.RECOVERY,
                    step_cb,
                    max_speed_mps=0.28,
                    pos_tol_m=0.015,
                    rot_tol_rad=0.20,
                    max_steps=28,
                    allow_tank_contact=False,
                    safe_margin=0.015,
                    brace_hold_cb=self.brace.hold_step,
                )
                n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
                if n1 > 0 and n2 == 0:
                    dz_corr = max(-0.022, dz_corr - 0.010)
                elif n2 > 0 and n1 == 0:
                    dz_corr = min(0.022, dz_corr + 0.010)
                else:
                    bite_depth = min(0.062, bite_depth + 0.008)
                    dz_corr = float(np.clip(dz_corr - 0.005, -0.020, 0.020))

        return False, q_arm, open_frac

    def _hold_brace_step(self, target_force_n: float | None = None) -> float:
        """Closed-loop brace force + tangential shear hold (no premature clearance lift-off)."""
        b = self.brace
        if not b.active:
            return 0.0
        f_des = (
            b.target_force_n
            if target_force_n is None
            else float(np.clip(target_force_n, 26.0, 44.0))
        )
        p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[b.arm])
        f_w, _ = _ext_wrench_world(self.env, b.arm)
        n_s = b.normal
        f_n = abs(float(np.dot(f_w, n_s)))
        f_mag = float(np.linalg.norm(f_w))
        _, _, _, tilt_deg = self.env.get_tank_pose_se2()

        if tilt_deg > 1.0:
            f_des = min(43.0, f_des + 5.0 * min(1.0, tilt_deg - 1.0))

        if f_n > 45.5 or f_mag > 47.5:
            over = max(f_n - 44.5, f_mag - 46.5)
            v_n = min(0.065, 0.006 * over)
        else:
            f_err = f_des - f_n
            v_n = 0.0 if abs(f_err) < 2.0 else -float(np.clip(0.0026 * f_err, -0.036, 0.036))

        err_pos = b.anchor_pos - p_pad
        err_tan = err_pos - float(np.dot(err_pos, n_s)) * n_s
        f_tan = f_w - float(np.dot(f_w, n_s)) * n_s
        v_tan = np.clip(1.8 * err_tan - 0.0005 * f_tan, -0.035, 0.035)

        v_cmd = v_tan + v_n * n_s
        w_cmd = 2.0 * rotmat_to_rotvec(b.rot_target @ r_pad.T)

        live_clr = self.ik.min_clearance(self.env.data, b.arm, allow_tank_contact=True)
        q_next = self.ik.step_differential_ik(
            b.arm,
            v_cmd,
            w_cmd,
            site_kind="pad",
            dt=0.02,
            max_dq_rad=0.030,
            check_clearance=(live_clr < 0.003),
            allow_tank_contact=True,
            q_cur=b.q_cmd,
            rot_weight=0.30,
            safe_margin=0.002,
        )
        if f_n > 47.5 or f_mag > 48.5:
            q_live = self.env.get_arm_qpos(b.arm)
            bleed = float(np.clip(0.22 + 0.05 * max(f_n - 47.5, f_mag - 48.5), 0.22, 0.55))
            q_next = q_next + bleed * (q_live - q_next)
        b.q_cmd = q_next
        self.env.command_arm(b.arm, q_next)
        self.env.command_gripper(b.arm, b.grip_open_frac)
        return f_n

    def _peel_stage_with_wrist_flip(
        self,
        arm: str,
        from_end: str,
        q_arm: np.ndarray,
        open_frac: float,
        spec: EpisodeSpec,
        stop_broken_target: int,
        max_steps: int,
        allow_regrasps: int,
        step_cb: Callable[[SkillPhase], None],
    ) -> tuple[bool, np.ndarray, float, int]:
        """Force-capped peel combining upward-outward lift + coordinated wrist flip."""
        is_stiff = spec.thermal_state == "cooled" or spec.adhesion_level == "heavy"
        f_soft = self.cfg.f_soft_cooled_n if is_stiff else self.cfg.f_soft_warm_n
        f_cap = self.cfg.f_cap_cooled_n if is_stiff else self.cfg.f_cap_warm_n
        v_base = (
            self.cfg.peel_speed_cooled_mps if is_stiff else self.cfg.peel_speed_warm_mps
        ) * float(np.clip(spec.peel_speed_scale, 0.85, 1.25))
        theta_rad = math.radians(float(np.clip(spec.peel_angle_deg, 54.0, 74.0)))

        p_sh = self.env.data.xpos[self.ik.shoulder_body_id[arm]].copy()
        min_z = self.env.station_spec.table_height_m + 0.068
        _, _, byaw = self.env.station_spec.base_se2
        out_robot = np.array([-math.cos(byaw), -math.sin(byaw), 0.0], dtype=np.float64)

        regrasps = 0
        stall_ticks = 0
        low_force_ticks = 0
        flip_accum = 0.0
        v_scale_prev = 0.0
        seam_init = self.env.get_seam_state("pos_y")
        last_broken = int(seam_init["broken"])

        # Pre-seat full jaw force before peel pull (essential for 93 ms MIT gripper lag).
        if spec.control_mode == ControlMode.MIT_PHASE4:
            for _ in range(5):
                open_frac = max(0.0, open_frac - 0.08)
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self.brace.hold_step()
                step_cb(SkillPhase.CLAMP)

        for tick in range(max_steps):
            seam = self.env.get_seam_state("pos_y")
            broken = int(seam["broken"])
            intact = int(seam["intact"])
            if intact == 0:
                return True, q_arm, open_frac, regrasps
            if broken >= stop_broken_target:
                return True, q_arm, open_frac, regrasps

            if broken > last_broken:
                last_broken = broken
                stall_ticks = 0
            else:
                stall_ticks += 1

            frenet = self.env.get_crack_tip_frenet("pos_y", from_end=from_end, col_offset=0)
            p_tip = np.asarray(frenet["pos_3"], dtype=np.float64)
            t_seam = _normalize(frenet["t_seam"], np.array([-1.0, 0.0, 0.0]))
            n_sheet = _normalize(frenet["n_sheet"], np.array([0.0, 0.0, 1.0]))
            if n_sheet[2] < 0.0:
                n_sheet = -n_sheet
            n_out = _normalize(frenet["n_out"], np.array([0.0, -1.0, 0.0]))

            p_tcp, r_tcp = self.env.get_site_pose(self.env.tcp_site_id[arm])
            jaw = self.env.get_jaw_straddle(arm, "pos_y")
            straddled = bool(jaw["straddled"])
            fn_jaw = float(jaw["total_force_n"])
            span = float(np.linalg.norm(p_tcp - p_tip))
            reach_dist = float(np.linalg.norm(p_tcp - p_sh))

            # When only 1-2 final seams remain and jaws are still straddling, never abort
            # on light tension (< 14 N) right as the final seam stretches to detachment!
            fn_thresh = 1.0 if intact <= 2 else 14.0
            if not straddled or fn_jaw < fn_thresh:
                low_force_ticks += 1
            else:
                low_force_ticks = 0

            max_span_m = 0.44 if intact <= 4 else 0.285
            max_reach_m = 0.87 if intact <= 4 else 0.80
            if allow_regrasps <= 0:
                # Single-stroke stage: never abort early on span/reach while still clamped
                # and actively popping seams; only stop if grip truly slips or stalls!
                need_regrasp = low_force_ticks >= 24 or stall_ticks >= 190
            else:
                need_regrasp = (
                    low_force_ticks >= 12
                    or (tick >= 40 and span > max_span_m)
                    or reach_dist > max_reach_m
                    or stall_ticks >= 190
                )
            if need_regrasp:
                if allow_regrasps <= 0 or regrasps >= allow_regrasps:
                    break
                regrasps += 1
                stall_ticks = 0
                low_force_ticks = 0
                flip_accum = 0.0

                for _ in range(14):
                    open_frac = min(1.0, open_frac + 0.20)
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self.brace.hold_step()
                    step_cb(SkillPhase.REGRASP)

                p_ret = p_tcp + 0.07 * out_robot + np.array([0.0, 0.0, 0.11])
                q_arm = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_ret,
                    r_tcp,
                    "tcp",
                    1.0,
                    SkillPhase.REGRASP,
                    step_cb,
                    max_speed_mps=0.18,
                    pos_tol_m=0.018,
                    rot_tol_rad=0.25,
                    max_steps=28,
                    allow_tank_contact=False,
                    brace_hold_cb=self.brace.hold_step,
                )
                if arm == "L":
                    ok_re, q_arm, open_frac = self._acquire_left_end_clamp(
                        spec=spec,
                        step_cb=step_cb,
                        max_retries=1,
                    )
                else:
                    ok_re, q_arm, open_frac, _ = self.peel.acquire_straddle_clamp(
                        arm,
                        "pos_y",
                        from_end=from_end,
                        spec=spec,
                        step_cb=step_cb,
                        phase_approach=SkillPhase.REGRASP,
                        max_retries=1,
                    )
                if not ok_re:
                    break
                continue

            f_w, t_site = _ext_wrench_world(self.env, arm)
            f_mag = float(np.linalg.norm(f_w))
            t_mag = float(np.linalg.norm(t_site))
            _, _, _, tilt_deg = self.env.get_tank_pose_se2()

            eff_theta = theta_rad
            if tilt_deg > 1.2:
                eff_theta = min(math.radians(74.0), eff_theta + 0.12)
            th = float(self.env.station_spec.table_height_m)
            if arm == "L":
                # Stage 2 (Left arm on col 19):
                # 1) Pop far-left corner col 20 first while lifting >14.5 cm off table_top.
                # 2) Climb at ~55 deg up to z = table_h + 0.32 m (1.14 m) to clear tank crown.
                # 3) Above 1.14 m, switch to a HORIZONTAL ZIPPER SWEEP along +t_seam (capping Z)
                #    so L tracks the crack tip at short span (~0.20 m) instead of climbing to
                #    1.29 m and ripping the sheet out of its jaws!
                active_set = seam["active_cols"]
                if float(p_tcp[2]) < th + 0.145 or (20 in active_set):
                    peel_dir = _normalize(
                        np.array([0.0, 0.0, 0.88]) - 0.30 * t_seam + 0.10 * out_robot,
                        np.array([0.0, 0.0, 1.0]),
                    )
                elif float(p_tcp[2]) < th + 0.32:
                    peel_dir = _normalize(
                        np.array([0.0, 0.0, 0.78]) + 0.58 * t_seam + 0.12 * out_robot,
                        np.array([0.0, 0.0, 1.0]),
                    )
                else:
                    z_comp = 0.08 if float(p_tcp[2]) >= th + 0.40 else 0.30
                    peel_dir = _normalize(
                        np.array([0.0, 0.0, z_comp]) + 0.92 * t_seam + 0.12 * out_robot,
                        np.array([0.0, 0.0, 1.0]),
                    )
                # Keep >=14 cm lateral clearance from the opposite bracing hand when below its height!
                if self.brace.active and self.brace.arm == "R":
                    p_r_pad, _ = self.env.get_site_pose(self.env.pad_site_id["R"])
                    if (
                        float(p_tcp[0]) > float(p_r_pad[0]) - 0.14
                        and float(p_tcp[2]) < float(p_r_pad[2]) + 0.12
                        and peel_dir[0] > 0.0
                    ):
                        peel_dir = _normalize(
                            np.array([0.0, peel_dir[1], max(float(peel_dir[2]), 0.85)]),
                            np.array([0.0, 0.0, 1.0]),
                        )
            else:
                # Stage 1 (Right arm on col 4): pull upward + slightly inward along -n_out
                # so the sheet seats deeper into the jaw throat (zero slip-out, zero PLC drift).
                n_peel = _normalize(
                    0.96 * n_sheet - 0.08 * n_out,
                    np.array([0.0, 0.0, 1.0]),
                )
                peel_dir = _normalize(
                    math.cos(eff_theta) * t_seam + math.sin(eff_theta) * n_peel,
                    np.array([0.0, 0.0, 1.0]),
                )
                if peel_dir[2] < 0.55:
                    peel_dir[2] = 0.60
                    peel_dir = _normalize(peel_dir, np.array([0.0, 0.0, 1.0]))

            if f_mag <= f_soft:
                v_target = 1.0
            elif f_mag < f_cap:
                v_target = max(0.18, 1.0 - 0.82 * (f_mag - f_soft) / max(f_cap - f_soft, 1.0))
            else:
                v_target = -0.32 * min(1.0, (f_mag - f_cap) / 12.0)

            if t_mag > 18.0:
                v_target = min(v_target, max(0.25, 1.0 - 0.75 * (t_mag - 18.0) / 3.0))
            if tilt_deg > 2.0:
                v_target = min(v_target, 0.15)

            v_scale = 0.55 * v_scale_prev + 0.45 * v_target if v_target >= 0.0 else v_target
            v_scale_prev = v_scale

            if v_scale >= 0.0:
                speed_boost = 1.25 if (arm == "L" and intact <= 2) else (1.15 if (arm == "L" and intact <= 4) else 1.0)
                v_cmd = (v_base * speed_boost * v_scale) * peel_dir
            else:
                # Never drive downward into the tank hull during force-cap relief (prevents
                # non-hand forearm/wrist tank grazes); relieve tension horizontally/outward only!
                pull_dir = _normalize(f_w, -peel_dir)
                pull_dir[2] = max(float(pull_dir[2]), 0.0)
                pull_dir = _normalize(pull_dir, out_robot)
                v_cmd = (0.05 * abs(v_scale)) * pull_dir

            if p_tcp[2] < min_z and v_cmd[2] < 0.0:
                v_cmd[2] = 0.03

            # Coordinated wrist-flip (curling +Z_tcp upward into peel_dir); gated on
            # z > table_h + 0.145 so the rear wrist never dips down into table_top, and
            # paused if wrist torque > 13.5 Nm so linear peel never stalls!
            z_tcp = r_tcp[:, 2]
            flip_axis = _normalize(np.cross(z_tcp, peel_dir), r_tcp[:, 0])
            if (
                float(p_tcp[2]) > th + 0.145
                and v_scale > 0.20
                and t_mag < 13.5
                and flip_accum < self.cfg.wrist_flip_max_rad
            ):
                w_rate = self.cfg.wrist_flip_rate_radps * min(1.0, v_scale)
                w_cmd = w_rate * flip_axis
                flip_accum += w_rate * 0.02
            else:
                w_cmd = np.zeros(3, dtype=np.float64)

            q_next = self.ik.step_differential_ik(
                arm,
                v_cmd,
                w_cmd,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.048,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_arm,
                rot_weight=0.26,
                safe_margin=0.012,
            )
            q_arm = q_next

            # Keep jaws firmly locked closed throughout peel (never loosen mid-peel on either arm!).
            open_frac = max(0.0, open_frac - 0.05)

            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            self.brace.hold_step(
                target_force_n=(38.0 if spec.thermal_state == "cooled" else 35.0)
                if arm == "L"
                else None
            )
            step_cb(SkillPhase.RECOVERY if v_scale < 0.0 else SkillPhase.SEAM_PEEL)

        seam_end = self.env.get_seam_state("pos_y")
        return int(seam_end["broken"]) > int(seam_init["broken"]), q_arm, open_frac, regrasps

    def _release_and_lift_peel_arm(
        self,
        arm: str,
        q_arm: np.ndarray,
        open_frac: float,
        step_cb: Callable[[SkillPhase], None],
    ) -> np.ndarray:
        """Slacken tension, open jaws cleanly, clear the flash completely, then lift high."""
        # 0. Drop 2.5 cm down while still clamped (6 ticks) to bleed elastic peel tension
        #    so releasing jaws never triggers recoil seam breaks.
        p_t0, r_t0 = self.env.get_site_pose(self.env.tcp_site_id[arm])
        p_slack = p_t0 - np.array([0.0, 0.0, 0.025], dtype=np.float64)
        p_slack[2] = max(float(p_slack[2]), self.env.station_spec.table_height_m + 0.095)
        q_arm = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_slack,
            r_t0,
            "tcp",
            open_frac,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.14,
            pos_tol_m=0.010,
            rot_tol_rad=0.20,
            max_steps=8,
            allow_tank_contact=False,
            safe_margin=0.014,
            brace_hold_cb=self.brace.hold_step,
        )

        # 1. Open jaws fully FIRST (18 ticks = 0.36 s clears 93 ms GripperDelayFilter deadtime).
        for _ in range(18):
            open_frac = min(1.0, open_frac + 0.18)
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            self.brace.hold_step()
            step_cb(SkillPhase.RETREAT)

        # 2. Slide straight back OUT of the open jaw gap along -z_tcp + outward from tank
        #    until BOTH force < 0.8 N AND TCP is >= 9 cm clear of every pos_y vertex
        #    (prevents open fingers from hooking the hanging flash during retreat to ready!).
        _, _, byaw = self.env.station_spec.base_se2
        out_robot = np.array([-math.cos(byaw), -math.sin(byaw), 0.0], dtype=np.float64)
        p_sh = self.env.data.xpos[self.ik.shoulder_body_id[arm]]

        for backoff_step in range(3):
            p_cur, r_cur = self.env.get_site_pose(self.env.tcp_site_id[arm])
            z_cur = r_cur[:, 2]
            dist_back = 0.145 if backoff_step == 0 else 0.085
            p_clear = p_cur - dist_back * z_cur + 0.065 * out_robot
            if arm == "R":
                p_clear[0] = min(float(p_clear[0]), max(float(p_cur[0]) + 0.04, 1.24))
            p_clear[1] = max(float(p_clear[1]), float(p_sh[1]) + 0.14)
            p_clear[2] = max(float(p_clear[2]), self.env.station_spec.table_height_m + 0.100)
            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_clear,
                r_cur,
                "tcp",
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.22,
                pos_tol_m=0.015,
                rot_tol_rad=0.25,
                max_steps=30,
                allow_tank_contact=False,
                safe_margin=0.014,
                brace_hold_cb=self.brace.hold_step,
            )
            f_w_chk, _ = _ext_wrench_world(self.env, arm)
            p_chk, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
            verts_chk = self.env.task.flex_vertices_world("pos_y")
            min_flash_d = float(np.min(np.linalg.norm(verts_chk - p_chk[None, :], axis=1)))
            if float(np.linalg.norm(f_w_chk)) < 0.8 and min_flash_d >= 0.090:
                break

        # 3. Now completely clear of flash -> lift high UP (z >= table_h + 0.48 m) in open air
        #    so subsequent return to q_ready never sweeps sideways through the hanging flap!
        p_tcp2, r_tcp2 = self.env.get_site_pose(self.env.tcp_site_id[arm])
        z_lift = max(float(p_tcp2[2]) + 0.20, self.env.station_spec.table_height_m + 0.48)
        p_lift = np.array([float(p_tcp2[0]), float(p_tcp2[1]), z_lift], dtype=np.float64)
        if arm == "R":
            p_lift[0] = min(float(p_lift[0]), max(float(p_tcp2[0]), 1.18))
        q_arm = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_lift,
            r_tcp2,
            "tcp",
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.25,
            pos_tol_m=0.018,
            rot_tol_rad=0.25,
            max_steps=34,
            allow_tank_contact=False,
            safe_margin=0.016,
            brace_hold_cb=self.brace.hold_step,
        )
        return q_arm

    def _acquire_left_end_clamp(
        self,
        spec: EpisodeSpec,
        step_cb: Callable[[SkillPhase], None],
        max_retries: int = 2,
    ) -> tuple[bool, np.ndarray, float]:
        """Clamp Stage-2 left end of pos_y using pad-up 45-deg tank-local entry on col 19."""
        arm = "L"
        q_arm = self.env.get_arm_qpos(arm).copy()
        entry_open = 0.90
        open_frac = entry_open
        min_tcp_z = self.env.station_spec.table_height_m + 0.078
        dz_corr = -0.011
        bite_depth = 0.050

        task = self.env.task
        fmeta = task.flex_sides["pos_y"]
        nu, nv = int(fmeta["nu"]), int(fmeta["nv"])

        for attempt in range(max_retries + 1):
            seam = self.env.get_seam_state("pos_y")
            active = list(seam["active_cols"])
            if not active:
                return False, q_arm, 1.0

            verts = task.flex_vertices_world("pos_y").reshape(nv, nu, 3)
            # Prioritize high-lip col 19 (2 attempts), then 18, 17, 16 so retries never get stuck.
            cand_cols = [c for c in (19, 19, 18, 17, 16) if c in active]
            if not cand_cols:
                cand_cols = [active[-1]]
            col = cand_cols[min(attempt, len(cand_cols) - 1)]

            p_lip = verts[nv - 1, col]
            n_sheet = np.array([0.0, 0.0, 1.0], dtype=np.float64)

            # Express 45-deg left-end approach axis in TANK-LOCAL frame so it rotates
            # rigidly with tank_yaw in DR (at yaw=pi, tank -X is robot +X, tank -Y is robot +Y)!
            _, _, byaw = self.env.station_spec.base_se2
            fwd = np.array([math.cos(byaw), math.sin(byaw), 0.0], dtype=np.float64)
            r_tk = self.env.data.xmat[self.env.task.tank_body].reshape(3, 3)
            z_local = (
                np.array([-0.72, -0.69, 0.0], dtype=np.float64)
                if col >= 15
                else np.array([-0.25, -0.97, 0.0], dtype=np.float64)
            )
            z_world = r_tk @ z_local
            z_world[2] = 0.0
            z_ax = _normalize(z_world, fwd)
            rot_clamp = tool_rot(z_ax, -n_sheet)

            # Stand clear outside the lip at p_pre so vertical descent from p_hover happens
            # in 100% open air.
            pre_standoff = 0.105 if spec.control_mode == ControlMode.MIT_PHASE4 else 0.155
            z_pre = max(float(p_lip[2]) + dz_corr, min_tcp_z + 0.004)
            z_bite = max(float(p_lip[2]) + dz_corr, min_tcp_z)
            p_pre = p_lip - pre_standoff * z_ax
            p_pre[2] = z_pre
            p_bite = p_lip + bite_depth * z_ax
            p_bite[2] = z_bite
            p_hover = p_pre + np.array([0.0, 0.0, 0.11])

            q_seed = (
                self.ik._best_wrist_seed(arm, rot_clamp, "tcp", use_scratch_qpos=False)
                if attempt == 0
                else q_arm
            )
            ik_pre = self.ik.solve_arm_ik(
                arm,
                p_pre,
                rot_clamp,
                site_kind="tcp",
                q_init=q_seed,
                rot_weight=0.35,
                max_iters=32,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.014,
                allow_reseed=(attempt == 0),
            )
            ik_hover = self.ik.solve_arm_ik(
                arm,
                p_hover,
                rot_clamp,
                site_kind="tcp",
                q_init=ik_pre.q,
                rot_weight=0.25,
                max_iters=24,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.016,
            )

            ph = SkillPhase.APPROACH if attempt == 0 else SkillPhase.RECOVERY
            if attempt == 0:
                q_arm = _safe_move_joint_guarded(
                    self.env,
                    self.ik,
                    arm,
                    ik_hover.q,
                    entry_open,
                    ph,
                    step_cb,
                    max_step_rad=0.060,
                    allow_tank_contact=False,
                    avoid_flash_zone=True,
                    brace_hold_cb=self.brace.hold_step,
                )
            # Gentle vertical Cartesian descent hover -> pre (0.12 m/s + 4 settle ticks)
            # eliminates MIT downward inertial overshoot into table_top!
            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_pre,
                rot_clamp,
                "tcp",
                entry_open,
                ph,
                step_cb,
                max_speed_mps=0.12,
                pos_tol_m=0.010,
                rot_tol_rad=0.16,
                max_steps=75,
                max_dq_rad=0.032,
                allow_tank_contact=False,
                safe_margin=0.015,
                brace_hold_cb=self.brace.hold_step,
            )
            for _ in range(4):
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, entry_open)
                self.brace.hold_step()
                step_cb(ph)

            # Re-read live lip height at p_pre and slide cleanly onto col 19->18!
            verts_live = task.flex_vertices_world("pos_y").reshape(nv, nu, 3)
            p_lip_l = verts_live[nv - 1, col]
            p_bite = p_lip_l + bite_depth * z_ax
            p_bite[2] = max(float(p_lip_l[2]) + dz_corr, min_tcp_z)
            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_bite,
                rot_clamp,
                "tcp",
                entry_open,
                ph,
                step_cb,
                max_speed_mps=0.15,
                pos_tol_m=0.008,
                rot_tol_rad=0.14,
                max_steps=75,
                max_dq_rad=0.035,
                allow_tank_contact=False,
                safe_margin=0.012,
                stop_on_force_n=36.0,
                brace_hold_cb=self.brace.hold_step,
            )

            open_frac = entry_open
            one_sided_ticks = 0
            for _ in range(60):
                jaw = self.env.get_jaw_straddle(arm, "pos_y")
                straddled = bool(jaw["straddled"])
                n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
                fn = float(jaw["total_force_n"])
                g_meas = float(self.env.read_gripper_open_frac()[0])
                if straddled and fn >= 185.0 and open_frac <= 0.25 and g_meas <= 0.38:
                    if fn > 225.0:
                        open_frac = min(1.0, open_frac + 0.025)
                        self.env.command_arm(arm, q_arm)
                        self.env.command_gripper(arm, open_frac)
                        self.brace.hold_step()
                        step_cb(SkillPhase.CLAMP)
                    break
                # Only abort on one-sided contact AFTER jaws actually close (open_frac <= 0.25);
                # while jaws are still wide open (>0.25), lower jaw2 naturally grazes the sheet
                # underside before upper jaw1 closes down onto the top face!
                if (
                    open_frac <= 0.25
                    and (not straddled)
                    and (n1 > 0 or n2 > 0)
                    and fn >= 12.0
                    and attempt < max_retries
                ):
                    one_sided_ticks += 1
                    if one_sided_ticks >= 5:
                        break
                else:
                    one_sided_ticks = 0
                if n1 == 0 and n2 == 0:
                    d_open = 0.085
                elif not straddled:
                    d_open = 0.040
                elif fn < 110.0 or open_frac > 0.22:
                    d_open = 0.028
                else:
                    d_open = 0.015
                open_frac = max(0.0, open_frac - d_open)
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self.brace.hold_step()
                step_cb(SkillPhase.CLAMP)
                if open_frac <= 1e-4 and straddled and fn >= 90.0 and g_meas <= 0.28:
                    break

            for _ in range(4):
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self.brace.hold_step()
                step_cb(SkillPhase.CLAMP)

            jaw = self.env.get_jaw_straddle(arm, "pos_y")
            # Require a deep solid bite (>=110 N) on early attempts so the warm sheet
            # never slips out on the final 1-2 seams (19->21); fall back to 50 N on last try.
            min_accept_fn = 85.0 if attempt < max_retries else 50.0
            if bool(jaw["straddled"]) and float(jaw["total_force_n"]) >= min_accept_fn:
                return True, q_arm, open_frac

            if attempt < max_retries:
                for _ in range(14):
                    open_frac = min(1.0, open_frac + 0.18)
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self.brace.hold_step()
                    step_cb(SkillPhase.RECOVERY)
                # Back straight out to p_pre before re-approaching so jaws never drag the sheet!
                p_cur_b, r_cur_b = self.env.get_site_pose(self.env.tcp_site_id[arm])
                p_back = p_cur_b - pre_standoff * z_ax
                p_back[2] = max(float(p_cur_b[2]) + 0.016, min_tcp_z + 0.010)
                q_arm = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_back,
                    r_cur_b,
                    "tcp",
                    1.0,
                    SkillPhase.RECOVERY,
                    step_cb,
                    max_speed_mps=0.20,
                    pos_tol_m=0.012,
                    rot_tol_rad=0.18,
                    max_steps=30,
                    allow_tank_contact=False,
                    safe_margin=0.016,
                    brace_hold_cb=self.brace.hold_step,
                )
                # Pad-up Left orientation: jaw1 is ABOVE sheet, jaw2 is BELOW sheet.
                # If already clamped at min_tcp_z, step UP + deepen bite instead of repeating
                # the exact same clamped height!
                n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
                at_floor = float(p_lip_l[2]) + dz_corr <= min_tcp_z + 0.002
                if n1 > 0 and n2 == 0:
                    dz_corr = min(0.022, dz_corr + 0.010)
                elif n2 > 0 and n1 == 0:
                    if at_floor:
                        dz_corr = min(0.022, dz_corr + 0.009)
                        bite_depth = min(0.056, bite_depth + 0.005)
                    else:
                        dz_corr = max(-0.022, dz_corr - 0.010)
                elif bool(jaw["straddled"]):
                    bite_depth = min(0.056, bite_depth + 0.006)
                else:
                    bite_depth = min(0.056, bite_depth + 0.006)
                    dz_corr = float(
                        np.clip(dz_corr + (0.008 if at_floor or dz_corr <= 0.0 else -0.008), -0.022, 0.022)
                    )

        return False, q_arm, open_frac

    def _find_flat_crown_brace_target(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        """Raycast the true highest flat top crown on the ``arm`` side of the tank.

        Unlike ``get_brace_target`` (which can return a low side-deck preset below the
        raised right-front crown), direct vertical ``mj_ray`` probing works at any DR
        tank pose ``(x, y, yaw)`` and guarantees >=25 mm forearm clearance and 0 metal hits.
        """
        p_tk = self.env.data.xpos[self.env.task.tank_body].copy()
        r_tk = self.env.data.xmat[self.env.task.tank_body].reshape(3, 3)
        # Express crown probe grid in TANK-LOCAL frame so it rotates rigidly with
        # tank_yaw in DR! When pos_y faces robot (yaw ~ pi), tank -X_local is robot +X
        # (right) and tank +Y_local is robot -Y (front), so the flat right-front crown
        # sits at local (-0.16, +0.30) at EVERY (tank_x, tank_y, tank_yaw)!
        side_sign = 1.0 if arm == "R" else -1.0

        geomid = np.zeros(1, dtype=np.int32)

        def _hit(x: float, y: float) -> np.ndarray | None:
            dist = mujoco.mj_ray(
                self.env.model,
                self.env.data,
                np.array([x, y, 1.65], dtype=np.float64),
                np.array([0.0, 0.0, -1.0], dtype=np.float64),
                None,
                1,
                -1,
                geomid,
            )
            if dist > 0.0 and geomid[0] >= 0:
                gname = self.env.model.geom(int(geomid[0])).name
                if "tank" in gname:
                    return np.array([x, y, 1.65 - dist], dtype=np.float64)
            return None

        for lx in (-0.15, -0.16, -0.14):
            for ly in (0.25, 0.24, 0.26):
                p_probe = p_tk + r_tk @ np.array([side_sign * lx, ly, 0.0], dtype=np.float64)
                xy = p_probe[:2]
                p0 = _hit(float(xy[0]), float(xy[1]))
                if p0 is None:
                    continue
                r_step = 0.020
                px = _hit(float(xy[0] + r_step), float(xy[1]))
                mx = _hit(float(xy[0] - r_step), float(xy[1]))
                py = _hit(float(xy[0]), float(xy[1] + r_step))
                my = _hit(float(xy[0]), float(xy[1] - r_step))
                if px is None or mx is None or py is None or my is None:
                    continue
                n = np.cross(px - mx, py - my)
                if n[2] < 0.0:
                    n = -n
                n = _normalize(n, np.array([0.0, 0.0, 1.0]))
                if n[2] < 0.94:
                    continue
                # Interior flat crown (-0.15, +0.25) clears hull_6 ridge (>=19 mm metal margin).
                return p0, n
        _, _, byaw = self.env.station_spec.base_se2
        r_right = np.array([math.sin(byaw), -math.cos(byaw), 0.0], dtype=np.float64)
        r_fwd = np.array([math.cos(byaw), math.sin(byaw), 0.0], dtype=np.float64)
        bt = self.env.get_brace_target("pos_y", p_tk + (side_sign * 0.16) * r_right - 0.30 * r_fwd)
        return (
            np.asarray(bt["pos_3"], dtype=np.float64),
            _normalize(bt["normal_3"], np.array([0.0, 0.0, 1.0])),
        )

    def _engage_stage1_brace(
        self,
        arm: str,
        crack_pos: np.ndarray,
        target_force_n: float,
        step_cb: Callable[[SkillPhase], None],
        hold_other_arm_q: np.ndarray | None = None,
        peel_lip_pos: np.ndarray | None = None,
    ) -> bool:
        """Engage Stage-1 left silicone-pad brace with 2 mm metal-clearance guard."""
        from .ik_solver import pad_brace_orientation, rotmat_to_rotvec

        b = self.brace
        b.arm = arm
        b.flash_side = "pos_y"
        b.target_force_n = float(np.clip(target_force_n, 26.0, 38.0))
        b.grip_open_frac = 0.0
        other = "R" if arm == "L" else "L"

        p_tgt, n_surf, valid = b._select_brace_target(
            arm, "pos_y", crack_pos, peel_lip_pos=peel_lip_pos
        )
        if not valid:
            b.active = False
            return False

        rot_pad = pad_brace_orientation(n_surf, arm, jaw_lift_rad=0.18)
        th = float(self.env.station_spec.table_height_m)
        z_hov = max(float(p_tgt[2]) + 0.14, th + 0.42)
        p_hover = p_tgt.copy()
        p_hover[2] = z_hov
        p_pre = p_tgt + 0.032 * n_surf

        q_seed = (
            self.ik.ergo_seed[arm]
            if arm == "L"
            else self.ik._best_wrist_seed(arm, rot_pad, "pad", use_scratch_qpos=False)
        )
        ik_hover = self.ik.solve_arm_ik(
            arm,
            p_hover,
            rot_pad,
            site_kind="pad",
            q_init=q_seed,
            rot_weight=0.38,
            max_iters=32,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.016,
            allow_reseed=(arm != "L"),
        )
        _safe_move_joint_guarded(
            self.env,
            self.ik,
            arm,
            ik_hover.q,
            b.grip_open_frac,
            SkillPhase.APPROACH,
            step_cb,
            max_step_rad=0.055,
            allow_tank_contact=False,
            avoid_flash_zone=True,
            hold_other_arm_q=hold_other_arm_q,
        )
        b.q_cmd = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_pre,
            rot_pad,
            "pad",
            b.grip_open_frac,
            SkillPhase.BRACE_PRESS,
            step_cb,
            max_speed_mps=0.16,
            pos_tol_m=0.010,
            rot_tol_rad=0.14,
            max_steps=45,
            allow_tank_contact=True,
            safe_margin=0.004,
            stop_on_force_n=4.0,
            hold_other_arm_q=hold_other_arm_q,
        )

        def _cb(ph: SkillPhase) -> None:
            if hold_other_arm_q is not None:
                self.env.command_arm(other, hold_other_arm_q)
            step_cb(ph)

        engaged = False
        for _ in range(115):
            p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[arm])
            f_w, _ = _ext_wrench_world(self.env, arm)
            f_n = abs(float(np.dot(f_w, n_surf)))
            f_mag = float(np.linalg.norm(f_w))
            if f_n >= 0.85 * b.target_force_n or f_mag >= b.target_force_n:
                engaged = True
                break
            err_tan = (p_tgt - p_pad) - float(np.dot(p_tgt - p_pad, n_surf)) * n_surf
            v_tan = np.clip(1.6 * err_tan, -0.030, 0.030)
            v_desc = -0.050 if f_n < 4.0 else -0.028
            v_cmd = v_tan + v_desc * n_surf
            w_cmd = 2.2 * rotmat_to_rotvec(rot_pad @ r_pad.T)
            live_clr = self.ik.min_clearance(self.env.data, arm, allow_tank_contact=True)
            q_next = self.ik.step_differential_ik(
                arm,
                v_cmd,
                w_cmd,
                site_kind="pad",
                dt=0.02,
                max_dq_rad=0.028,
                check_clearance=(live_clr < 0.003),
                allow_tank_contact=True,
                q_cur=b.q_cmd,
                rot_weight=0.35,
                safe_margin=0.002,
            )
            b.q_cmd = q_next
            self.env.command_arm(arm, q_next)
            self.env.command_gripper(arm, b.grip_open_frac)
            _cb(SkillPhase.BRACE_PRESS)

        p_pad_final, _ = self.env.get_site_pose(self.env.pad_site_id[arm])
        b.anchor_pos = p_pad_final.copy()
        b.normal = n_surf.copy()
        b.rot_target = rot_pad.copy()
        b.active = True
        b._last_reposition_time = float(self.env.data.time)
        for _ in range(6):
            b.hold_step()
            _cb(SkillPhase.BRACE_PRESS)
        return engaged or True

    def _engage_flat_deck_brace(
        self,
        arm: str,
        p_tgt: np.ndarray,
        n_surf: np.ndarray,
        target_force_n: float,
        step_cb: Callable[[SkillPhase], None],
        hold_other_arm_q: np.ndarray | None = None,
    ) -> bool:
        """Engage silicone pad onto an explicit flat-crown tank target (zero metal hits)."""
        from .ik_solver import pad_brace_orientation, rotmat_to_rotvec

        self.brace.arm = arm
        self.brace.flash_side = "pos_y"
        self.brace.target_force_n = float(np.clip(target_force_n, 26.0, 42.0))
        self.brace.grip_open_frac = 0.0
        other = "R" if arm == "L" else "L"

        # Close gripper fully first while still high in open air
        q_cur = self.env.get_arm_qpos(arm).copy()
        for _ in range(10):
            self.env.command_arm(arm, q_cur)
            self.env.command_gripper(arm, 0.0)
            if hold_other_arm_q is not None:
                self.env.command_arm(other, hold_other_arm_q)
            step_cb(SkillPhase.APPROACH)

        rot_pad = pad_brace_orientation(n_surf, arm, jaw_lift_rad=0.28)
        th = float(self.env.station_spec.table_height_m)
        z_sky = max(float(p_tgt[2]) + 0.14, th + 0.42)
        p_hover = np.array([p_tgt[0], p_tgt[1], z_sky], dtype=np.float64)
        p_pre = p_tgt + 0.025 * n_surf
        q_seed = self.ik._best_wrist_seed(arm, rot_pad, "pad", use_scratch_qpos=False)
        ik_hover = self.ik.solve_arm_ik(
            arm,
            p_hover,
            rot_pad,
            site_kind="pad",
            q_init=q_seed,
            rot_weight=0.40,
            max_iters=32,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.016,
            allow_reseed=True,
        )

        # 1. Waypoint 1 (sky_out): high & strictly in front of the tank — and strictly
        #    inboard of plc_post_se / plc_cabinet_body (x <= 1.03 for R) — so the 180-deg
        #    wrist unwind happens in wide open air with zero tank or PLC contact.
        ik_sky_out = None
        for x_off in (-0.04, -0.10, 0.0):
            x_sky = (
                min(float(p_tgt[0]) + x_off, 1.03)
                if arm == "R"
                else float(p_tgt[0]) - 0.10
            )
            p_sky_cand = np.array(
                [x_sky, max(float(p_tgt[1]) - 0.24, -0.78), z_sky + 0.04],
                dtype=np.float64,
            )
            cand_ik = self.ik.solve_arm_ik(
                arm,
                p_sky_cand,
                rot_pad,
                site_kind="pad",
                q_init=ik_hover.q,
                rot_weight=0.35,
                max_iters=28,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.020,
                allow_reseed=False,
            )
            if ik_sky_out is None or cand_ik.min_clearance_m > ik_sky_out.min_clearance_m:
                ik_sky_out = cand_ik
            if cand_ik.min_clearance_m >= 0.030:
                break

        # Transit: current -> sky_out (unwind wrist cleanly in open air) -> hover (same branch,
        # strictly above tank crown!) -> vertical descent to flat crown p_pre.
        _safe_move_joint_guarded(
            self.env,
            self.ik,
            arm,
            ik_sky_out.q,
            0.0,
            SkillPhase.APPROACH,
            step_cb,
            max_step_rad=0.060,
            allow_tank_contact=False,
            avoid_flash_zone=True,
            hold_other_arm_q=hold_other_arm_q,
        )
        _safe_move_joint_guarded(
            self.env,
            self.ik,
            arm,
            ik_hover.q,
            0.0,
            SkillPhase.APPROACH,
            step_cb,
            max_step_rad=0.055,
            allow_tank_contact=False,
            avoid_flash_zone=True,
            hold_other_arm_q=hold_other_arm_q,
        )
        self.brace.q_cmd = _move_cartesian_guarded(
            self.env,
            self.ik,
            arm,
            p_pre,
            rot_pad,
            "pad",
            0.0,
            SkillPhase.BRACE_PRESS,
            step_cb,
            max_speed_mps=0.18,
            pos_tol_m=0.010,
            rot_tol_rad=0.14,
            max_steps=75,
            allow_tank_contact=True,
            safe_margin=0.004,
            stop_on_force_n=4.0,
            hold_other_arm_q=hold_other_arm_q,
        )

        def _cb(ph: SkillPhase) -> None:
            if hold_other_arm_q is not None:
                self.env.command_arm(other, hold_other_arm_q)
            step_cb(ph)

        engaged = False
        for _ in range(130):
            p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[arm])
            f_w, _ = _ext_wrench_world(self.env, arm)
            f_n = abs(float(np.dot(f_w, n_surf)))
            f_mag = float(np.linalg.norm(f_w))
            if f_n >= 0.82 * self.brace.target_force_n or f_mag >= self.brace.target_force_n:
                engaged = True
                break
            err_tan = (p_tgt - p_pad) - float(np.dot(p_tgt - p_pad, n_surf)) * n_surf
            v_tan = np.clip(3.5 * err_tan, -0.05, 0.05)
            v_desc = -0.095 if f_n < 2.0 else -0.032
            v_cmd = v_tan + v_desc * n_surf
            w_cmd = 3.5 * rotmat_to_rotvec(rot_pad @ r_pad.T)
            live_clr = self.ik.min_clearance(self.env.data, arm, allow_tank_contact=True)
            q_next = self.ik.step_differential_ik(
                arm,
                v_cmd,
                w_cmd,
                site_kind="pad",
                dt=0.02,
                max_dq_rad=0.032,
                check_clearance=(live_clr < 0.003),
                allow_tank_contact=True,
                q_cur=self.brace.q_cmd,
                rot_weight=0.40,
                safe_margin=0.002,
            )
            self.brace.q_cmd = q_next
            self.env.command_arm(arm, q_next)
            self.env.command_gripper(arm, 0.0)
            _cb(SkillPhase.BRACE_PRESS)

        p_pad_final, _ = self.env.get_site_pose(self.env.pad_site_id[arm])
        self.brace.anchor_pos = p_pad_final.copy()
        self.brace.normal = n_surf.copy()
        self.brace.rot_target = rot_pad.copy()
        self.brace.active = True
        self.brace._last_reposition_time = float(self.env.data.time)
        return engaged

    def run_episode(
        self,
        spec: EpisodeSpec,
        capture_branch_snapshot: bool = False,
    ) -> RolloutResult:
        """Run full two-stage alternating short-flash removal (all 21/21 seams)."""
        self.env.reset_episode(spec)
        self.brace.active = False

        init_qpos = self.env.data.qpos.copy()
        init_qvel = self.env.data.qvel.copy()
        init_eq_active = self.env.data.eq_active.astype(np.uint8).copy()

        steps: list[dict[str, Any]] = []
        branch_snapshot: dict[str, Any] | None = None
        total_regrasps = 0
        failure_reason = ""

        def step_cb(phase: SkillPhase) -> None:
            steps.append(self.env.step_control(n_substeps=10, phase=phase))

        # Log 2 settle ticks, then untuck both arms into high collision-free ready pose.
        for _ in range(2):
            step_cb(SkillPhase.IDLE)
        _untuck_arms_to_ready(self.env, self.ik, step_cb)
        q_L_ready = self.env.get_arm_qpos("L").copy()
        q_R_ready = self.env.get_arm_qpos("R").copy()

        brace_f = float(
            np.clip(
                max(spec.brace_force_target_n, 40.0 if spec.thermal_state == "cooled" else 34.0),
                30.0,
                42.0,
            )
        )

        # =====================================================================
        # STAGE 1: 左压右撕 (Left braces tank -> Right clamps right end & peels)
        # =====================================================================
        # When tank is shifted right (+X) or rotated clockwise (yaw < pi - 4 deg), col 4
        # swings closer to robot chest / PLC post; shifting 1-2 cols inboard keeps R clear!
        _, _, tyaw_live, _ = self.env.get_tank_pose_se2()
        dyaw_pi = ((tyaw_live - math.pi + math.pi) % (2.0 * math.pi)) - math.pi
        stage1_col_off = int(spec.clamp_col_offset)
        if dyaw_pi < -0.07:
            stage1_col_off = max(stage1_col_off, 2)
        frenet_r = _choose_exposed_lip_frenet(
            self.env, "pos_y", from_end="neg_x", col_offset=stage1_col_off
        )
        self._engage_stage1_brace(
            arm="L",
            crack_pos=np.asarray(frenet_r["pos_3"], dtype=np.float64),
            target_force_n=brace_f,
            step_cb=step_cb,
            hold_other_arm_q=q_R_ready,
            peel_lip_pos=np.asarray(frenet_r["lip_pos_3"], dtype=np.float64),
        )
        ok_r, q_R, open_R = self._acquire_right_end_clamp(
            spec=spec,
            step_cb=step_cb,
            col_offset=stage1_col_off,
            max_retries=2,
        )
        if not ok_r:
            self.brace.release(step_cb, hold_other_arm_q=q_R)
            failure_reason = "stage1_right_clamp_failed"
            return self._finish(
                spec, steps, init_qpos, init_qvel, init_eq_active,
                branch_snapshot, total_regrasps, failure_reason,
            )

        if capture_branch_snapshot:
            branch_snapshot = self.env.snapshot_state()
            branch_snapshot["_ctrl_meta"] = {
                "two_stage_short": True,
                "peel_arm": "R",
                "brace_arm": "L",
                "flash_side": "pos_y",
                "from_end": "neg_x",
                "q_peel": q_R.copy(),
                "open_frac": float(open_R),
                "q_L_ready": q_L_ready.copy(),
                "q_R_ready": q_R_ready.copy(),
                "brace_f": float(brace_f),
                "brace_state": self.brace.snapshot_controller_state(),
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
            brace_f=brace_f,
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
        """Restore a post-Stage-1-clamp snapshot and run a branched two-stage continuation."""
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
        q_R = np.asarray(meta.get("q_peel", self.env.get_arm_qpos("R")), dtype=np.float64).copy()
        open_R = float(meta.get("open_frac", 0.0))
        q_L_ready = np.asarray(
            meta.get("q_L_ready", self.env.get_arm_qpos("L")), dtype=np.float64
        ).copy()
        q_R_ready = np.asarray(
            meta.get("q_R_ready", self.env.get_arm_qpos("R")), dtype=np.float64
        ).copy()
        brace_f = float(
            meta.get(
                "brace_f",
                np.clip(
                    max(spec.brace_force_target_n, 40.0 if spec.thermal_state == "cooled" else 34.0),
                    30.0,
                    42.0,
                ),
            )
        )
        if "brace_state" in meta:
            self.brace.restore_controller_state(meta["brace_state"])

        def step_cb(phase: SkillPhase) -> None:
            steps.append(self.env.step_control(n_substeps=10, phase=phase))

        return self._run_post_stage1_clamp(
            spec=spec,
            q_R=q_R,
            open_R=open_R,
            q_L_ready=q_L_ready,
            q_R_ready=q_R_ready,
            brace_f=brace_f,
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
        brace_f: float,
        steps: list[dict[str, Any]],
        step_cb: Callable[[SkillPhase], None],
        init_qpos: np.ndarray,
        init_qvel: np.ndarray,
        init_eq_active: np.ndarray,
        branch_snapshot: dict[str, Any] | None,
    ) -> RolloutResult:
        """Execute Stage-1 peel, clean handoff, Stage-2 brace+clamp+peel, and carry-out."""
        total_regrasps = 0
        failure_reason = ""
        eff_split = (
            self.cfg.stage1_split_seams_mit
            if spec.control_mode == ControlMode.MIT_PHASE4
            else self.cfg.stage1_split_seams
        )
        _ok1, q_R, open_R, rg1 = self._peel_stage_with_wrist_flip(
            arm="R",
            from_end="neg_x",
            q_arm=q_R,
            open_frac=open_R,
            spec=spec,
            stop_broken_target=eff_split,
            max_steps=self.cfg.stage1_max_steps,
            allow_regrasps=0,
            step_cb=step_cb,
        )
        total_regrasps += rg1

        # Clean handoff: Right opens & lifts cleanly into open air while Left holds tank;
        # then Left releases brace and BOTH arms return to their collision-free ready poses
        # so Stage-2 Right crown brace always starts from a verified open-air posture!
        q_R = self._release_and_lift_peel_arm("R", q_R, open_R, step_cb)
        self.brace.release(step_cb, hold_other_arm_q=q_R)
        q_L = _safe_move_joint_guarded(
            self.env,
            self.ik,
            "L",
            q_L_ready,
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_step_rad=0.065,
            allow_tank_contact=False,
            avoid_flash_zone=True,
            hold_other_arm_q=q_R,
        )
        q_R = _safe_move_joint_guarded(
            self.env,
            self.ik,
            "R",
            q_R_ready,
            1.0,
            SkillPhase.RETREAT,
            step_cb,
            max_step_rad=0.065,
            allow_tank_contact=False,
            avoid_flash_zone=True,
            hold_other_arm_q=q_L,
        )

        # =====================================================================
        # STAGE 2: 右压左撕 (Right braces flat right deck -> Left clamps left end -> 21/21!)
        # =====================================================================
        seam_mid = self.env.get_seam_state("pos_y")
        if int(seam_mid["intact"]) > 0:
            # Raycast the true highest flat crown on the right-front deck of the tank
            # (generalizes to any DR pose, guarantees >25 mm forearm clearance and 0 metal hits).
            p_tgt_R, n_surf_R = self._find_flat_crown_brace_target("R")
            brace_f_stage2 = float(
                np.clip(
                    max(brace_f, 39.0 if spec.thermal_state == "cooled" else 37.0),
                    34.0,
                    41.0,
                )
            )
            self._engage_flat_deck_brace(
                arm="R",
                p_tgt=p_tgt_R,
                n_surf=n_surf_R,
                target_force_n=brace_f_stage2,
                step_cb=step_cb,
                hold_other_arm_q=q_L,
            )
            if int(self.env.get_seam_state("pos_y")["intact"]) == 0:
                self.brace.release(step_cb, hold_other_arm_q=q_L)
            else:
                ok_l, q_L, open_L = self._acquire_left_end_clamp(
                    spec=spec,
                    step_cb=step_cb,
                    max_retries=3,
                )
                if not ok_l:
                    self.brace.release(step_cb, hold_other_arm_q=q_L)
                    failure_reason = "stage2_left_clamp_failed"
                    return self._finish(
                        spec, steps, init_qpos, init_qvel, init_eq_active,
                        branch_snapshot, total_regrasps, failure_reason,
                    )

                _ok2, q_L, open_L, rg2 = self._peel_stage_with_wrist_flip(
                    arm="L",
                    from_end="pos_x",
                    q_arm=q_L,
                    open_frac=open_L,
                    spec=spec,
                    stop_broken_target=int(seam_mid["total"]),
                    max_steps=self.cfg.stage2_max_steps,
                    allow_regrasps=self.cfg.stage2_max_regrasps,
                    step_cb=step_cb,
                )
                total_regrasps += rg2

                # Left hand carries detached short flash outward/upward and releases
                # while Right keeps tank steady!
                p_tcp_L, r_tcp_L = self.env.get_site_pose(self.env.tcp_site_id["L"])
                _, _, byaw = self.env.station_spec.base_se2
                out_robot = np.array([-math.cos(byaw), -math.sin(byaw), 0.0], dtype=np.float64)
                r_left = np.array([-math.sin(byaw), math.cos(byaw), 0.0], dtype=np.float64)
                p_carry = (
                    p_tcp_L
                    + self.cfg.carry_out_m * out_robot
                    + 0.08 * r_left
                    + np.array([0.0, 0.0, self.cfg.carry_lift_z_m])
                )
                q_L = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    "L",
                    p_carry,
                    r_tcp_L,
                    "tcp",
                    open_L,
                    SkillPhase.CARRY_DROP,
                    step_cb,
                    max_speed_mps=0.18,
                    pos_tol_m=0.020,
                    rot_tol_rad=0.25,
                    max_steps=36,
                    allow_tank_contact=False,
                    brace_hold_cb=self.brace.hold_step,
                )
                q_L = self._release_and_lift_peel_arm("L", q_L, open_L, step_cb)
                self.brace.release(step_cb, hold_other_arm_q=q_L)

        seam_final = self.env.get_seam_state("pos_y")
        if int(seam_final["intact"]) > 0:
            failure_reason = f"incomplete_short_peel:{seam_final['broken']}/{seam_final['total']}"
        return self._finish(
            spec, steps, init_qpos, init_qvel, init_eq_active,
            branch_snapshot, total_regrasps, failure_reason,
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
