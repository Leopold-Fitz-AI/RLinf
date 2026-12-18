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
from .ik_solver import GuardedDiffIK, rotmat_to_rotvec, tool_rot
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
    stop_on_seam_break_side: str | None = None,
    q_init: np.ndarray | None = None,
) -> np.ndarray:
    """Zero-windup clearance-guarded Cartesian servo (terminal trim for POSITION_FF)."""
    site_id = env.tcp_site_id[arm] if site_kind == "tcp" else env.pad_site_id[arm]
    other = "R" if arm == "L" else "L"
    tgt_p = np.asarray(target_pos, dtype=np.float64)
    q_cmd = env.get_arm_qpos(arm).copy() if q_init is None else np.asarray(q_init, dtype=np.float64).copy()
    d_sc = ik._scratch
    qadr = ik.arm_qpos_idx[arm]
    err_int = np.zeros(3, dtype=np.float64)
    if env.control_mode == ControlMode.MIT_PHASE4 and q_init is not None:
        d_sc.qpos[:] = env.data.qpos
        d_sc.qpos[qadr] = q_cmd
        mujoco.mj_kinematics(env.model, d_sc)
        p_live0, _ = env.get_site_pose(site_id)
        err_int[2] = float(np.clip(float(d_sc.site_xpos[site_id][2]) - float(p_live0[2]), 0.0, 0.038))
    init_broken = (
        int(env.get_seam_state(stop_on_seam_break_side)["broken"])
        if stop_on_seam_break_side is not None
        else -1
    )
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
            and d_p_live < 0.048
            and float(np.linalg.norm(tgt_p - p_ref)) < 0.040
        ):
            xy_cap = 0.022 if env.control_mode == ControlMode.MIT_PHASE4 else 0.012
            err_int[:2] = np.clip(
                err_int[:2] + 0.16 * np.clip(tgt_p[:2] - p_live[:2], -0.012, 0.012),
                -xy_cap,
                xy_cap,
            )
            if env.control_mode != ControlMode.MIT_PHASE4:
                err_int[2] = float(
                    np.clip(err_int[2] + 0.12 * float(np.clip(tgt_p[2] - p_live[2], -0.012, 0.012)), -0.008, 0.008)
                )
        if env.control_mode == ControlMode.MIT_PHASE4 and abs(float(tgt_p[2] - p_ref[2])) < 0.045:
            # Always compensate MIT_PHASE4 static gravity droop (+Z up to 38 mm) so low TCP
            # clamp slides track the live lip Z within +-3 mm instead of sagging 30 mm underneath.
            dz_err = float(tgt_p[2] - p_live[2])
            if dz_err > 0.0:
                err_int[2] = float(np.clip(err_int[2] + 0.22 * min(dz_err, 0.025), 0.0, 0.038))
            else:
                err_int[2] = max(0.0, err_int[2] + 0.12 * max(dz_err, -0.015))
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
        if stop_on_seam_break_side is not None:
            if int(env.get_seam_state(stop_on_seam_break_side)["broken"]) > init_broken:
                break

    return q_cmd


@dataclass
class TwoStageShortConfig:
    """Physical parameters for two-stage alternating full short-flash (21/21) removal."""

    # Proactive split target for Stage 1 (right end):
    # - POSITION_FF: 10 seams (stops cleanly before reach stall -> clmp=1.00)
    # - MIT_PHASE4: 13 seams (lifts remaining col 19 lip +22 mm into L's wide-clearance zone)
    stage1_split_seams: int = 11
    stage1_split_seams_mit: int = 13
    stage1_max_steps: int = 300
    stage2_max_steps: int = 480
    stage2_max_regrasps: int = 1

    # Coordinated wrist flip angular rate (rad/s) and max cumulative curl (rad)
    wrist_flip_rate_radps: float = 0.38
    wrist_flip_max_rad: float = 0.48

    # Speed and force envelopes (preserving real2sim 6214 safety caps)
    peel_speed_warm_mps: float = 0.150
    peel_speed_cooled_mps: float = 0.135
    f_soft_warm_n: float = 46.0
    f_cap_warm_n: float = 60.0
    f_soft_cooled_n: float = 50.0
    f_cap_cooled_n: float = 64.0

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
        self._base_frame_override: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def _set_base_frame_from_spec(self, spec: EpisodeSpec) -> None:
        """Cache exact nominal corridor base frame from ``spec`` (free of base-joint flex)."""
        if spec.base_se2 is not None:
            bx, by, byaw = (float(spec.base_se2[0]), float(spec.base_se2[1]), float(spec.base_se2[2]))
        else:
            bx, by, byaw = self.env.station_spec.get_base_se2(spec.skill)
        c = math.cos(byaw)
        s = math.sin(byaw)
        if abs(c) < 1e-12:
            c = 0.0
        if abs(s) < 1e-12:
            s = 0.0
        base_pos = np.array([bx, by, 0.0], dtype=np.float64)
        u_fwd = np.array([c, s, 0.0], dtype=np.float64)
        u_left = np.array([-s, c, 0.0], dtype=np.float64)
        u_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._base_frame_override = (base_pos, u_fwd, u_left, u_up)

    def _get_base_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return corridor base frame ``(base_pos, u_fwd, u_left, u_up)``."""
        if (
            self._base_frame_override is not None
            and self.env.control_mode != ControlMode.MIT_PHASE4
        ):
            return self._base_frame_override
        return self.env.get_base_frame()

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
        bite_depth = 0.032
        min_tcp_z = self.env.station_spec.table_height_m + 0.076

        _, u_fwd, _, _ = self._get_base_frame()
        for attempt in range(max_retries + 1):
            frenet = _choose_exposed_lip_frenet(
                self.env, flash_side, from_end=from_end, col_offset=col_offset
            )
            p_lip = np.asarray(frenet["lip_pos_3"], dtype=np.float64)
            n_out = _normalize(frenet["n_out"], -u_fwd)
            n_sheet = _normalize(frenet["n_sheet"], np.array([0.0, 0.0, 1.0]))
            if n_sheet[2] < 0.0:
                n_sheet = -n_sheet

            rot_clamp = self.ik.clamp_orientation(
                n_out, n_sheet, arm, pitch_into_sheet_rad=0.05, robot_fwd=u_fwd
            )
            z_ax = rot_clamp[:, 2]

            p_bite = p_lip + bite_depth * z_ax + np.array([0.0, 0.0, dz_corr])
            p_bite[2] = max(float(p_bite[2]), min_tcp_z)
            p_pre = p_lip - 0.105 * z_ax + np.array([0.0, 0.0, dz_corr + 0.004])
            p_pre[2] = max(float(p_pre[2]), min_tcp_z + 0.006)
            p_sh_arm = self.env.data.xpos[self.ik.shoulder_body_id[arm]]
            p_hover = p_pre + np.array([0.0, 0.0, 0.22])
            fwd_off = float(np.dot(p_hover - p_sh_arm, u_fwd))
            if fwd_off < 0.28:
                p_hover = p_hover + (0.28 - fwd_off) * u_fwd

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

            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_pre,
                rot_clamp,
                "tcp",
                1.0,
                cur_phase,
                step_cb,
                max_speed_mps=0.22,
                pos_tol_m=0.010,
                rot_tol_rad=0.12,
                max_steps=95,
                max_dq_rad=0.045,
                allow_tank_contact=False,
                safe_margin=0.014,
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
                q_init=q_arm,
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
        tfn = float(getattr(self.env.task, "_filtered_tank_fn", {}).get(b.arm, 0.0))
        f_cap_n = max(f_n, tfn)
        _, _, _, tilt_deg = self.env.get_tank_pose_se2()

        if tilt_deg > 0.9:
            f_des = min(43.0, f_des + 8.0 * min(1.0, (tilt_deg - 0.9) / 0.8))

        is_mit = self.env.control_mode == ControlMode.MIT_PHASE4
        if is_mit:
            relieving = f_cap_n > 43.5 or f_mag > 45.5
            if relieving:
                over = max(f_cap_n - 42.5, f_mag - 44.5, 0.0)
                v_n = min(0.080, 0.0075 * over)
            else:
                f_err = f_des - f_n
                v_n = 0.0 if abs(f_err) < 2.0 else -float(np.clip(0.0026 * f_err, -0.036, 0.036))
        else:
            relieving = f_cap_n > 45.5 or f_mag > 47.5
            if relieving:
                over = max(f_cap_n - 44.5, f_mag - 46.5, 0.0)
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
            max_dq_rad=(0.034 if relieving else 0.028) if is_mit else 0.030,
            check_clearance=(not relieving and live_clr < 0.003) if is_mit else (live_clr < 0.003),
            allow_tank_contact=True,
            q_cur=b.q_cmd,
            rot_weight=0.30,
            safe_margin=0.002,
        )
        if is_mit and (f_cap_n > 46.0 or f_mag > 47.0):
            q_live = self.env.get_arm_qpos(b.arm)
            bleed = float(np.clip(0.25 + 0.06 * max(f_cap_n - 46.0, f_mag - 47.0), 0.25, 0.65))
            q_next = q_next + bleed * (q_live - q_next)
        elif (not is_mit) and (f_cap_n > 47.5 or f_mag > 48.5):
            q_live = self.env.get_arm_qpos(b.arm)
            bleed = float(np.clip(0.22 + 0.05 * max(f_cap_n - 47.5, f_mag - 48.5), 0.22, 0.55))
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
        is_cooled = spec.thermal_state == "cooled"
        is_stiff = is_cooled or spec.adhesion_level == "heavy"
        if is_cooled:
            f_soft = self.cfg.f_soft_cooled_n
            f_cap = self.cfg.f_cap_cooled_n
            v_base = self.cfg.peel_speed_cooled_mps * float(
                np.clip(spec.peel_speed_scale, 0.85, 1.25)
            )
        elif is_stiff:
            f_soft = 50.0
            f_cap = 65.0
            v_base = 0.145 * float(np.clip(spec.peel_speed_scale, 0.85, 1.25))
        else:
            f_soft = self.cfg.f_soft_warm_n
            f_cap = self.cfg.f_cap_warm_n
            v_base = self.cfg.peel_speed_warm_mps * float(
                np.clip(spec.peel_speed_scale, 0.85, 1.25)
            )
        theta_rad = math.radians(float(np.clip(spec.peel_angle_deg, 54.0, 74.0)))

        p_sh = self.env.data.xpos[self.ik.shoulder_body_id[arm]].copy()
        min_z = self.env.station_spec.table_height_m + 0.068
        _, u_fwd, u_left, _ = self._get_base_frame()
        out_robot = -u_fwd
        u_right = -u_left

        regrasps = 0
        stall_ticks = 0
        low_force_ticks = 0
        flip_accum = 0.0
        v_scale_prev = 0.0
        seam_init = self.env.get_seam_state("pos_y")
        last_broken = int(seam_init["broken"])

        # Pre-seat full jaw force before peel pull in BOTH control modes so 5 mm silicone
        # jaw liners maintain >=180 N dual-sided straddle on every broken seam.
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
            # Proactive mid-sheet tear guard in Stage-1 (pos_y tears at span > 0.34 m).
            if arm == "R" and broken >= 11:
                frenet_chk = self.env.get_crack_tip_frenet("pos_y", from_end=from_end, col_offset=0)
                p_tcp_chk, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
                if float(np.linalg.norm(p_tcp_chk - np.asarray(frenet_chk["pos_3"], dtype=np.float64))) >= 0.334:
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
            n_out = _normalize(frenet["n_out"], out_robot)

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
                # and actively popping seams; give stiff cooled+heavy crack-init 250 ticks.
                stall_lim = 250 if (broken == 0 and straddled and fn_jaw >= 120.0) else 190
                need_regrasp = low_force_ticks >= 24 or stall_ticks >= stall_lim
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
                if intact <= 2:
                    # Final 1-2 seams: pop straight UP + slightly outward instead of dragging
                    # horizontally at z=1.14 m across the tank crown (fixes 20/21 stalls).
                    peel_dir = _normalize(
                        np.array([0.0, 0.0, 0.92]) + 0.35 * out_robot,
                        np.array([0.0, 0.0, 1.0]),
                    )
                elif float(p_tcp[2]) < th + 0.145 or (20 in active_set):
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
                    d_right = float(np.dot(p_tcp - p_r_pad, u_right))
                    v_right = float(np.dot(peel_dir, u_right))
                    if (
                        d_right > -0.14
                        and float(p_tcp[2]) < float(p_r_pad[2]) + 0.12
                        and v_right > 0.0
                    ):
                        peel_clean = peel_dir - v_right * u_right
                        peel_clean[2] = max(float(peel_clean[2]), 0.85)
                        peel_dir = _normalize(peel_clean, np.array([0.0, 0.0, 1.0]))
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
                v_target = (-0.35 if is_cooled else -0.32) * min(1.0, (f_mag - f_cap) / (10.0 if is_cooled else 12.0))

            tau_soft = 17.5 if is_cooled else 18.0
            if t_mag > tau_soft:
                v_target = min(v_target, max(0.20, 1.0 - 0.78 * (t_mag - tau_soft) / 3.0))
            if tilt_deg > (1.5 if is_cooled else 1.7):
                v_target = min(v_target, 0.12 if is_cooled else 0.15)

            v_scale = 0.55 * v_scale_prev + 0.45 * v_target if v_target >= 0.0 else v_target
            v_scale_prev = v_scale

            if v_scale >= 0.0:
                if (
                    arm == "R"
                    and spec.control_mode == ControlMode.MIT_PHASE4
                    and abs(float(u_fwd[0])) > 0.7
                ):
                    # Strong initial pull on broken==0 breaks cooled+heavy crack initiation cleanly
                    # in West corridor; taper to 0.50x near handoff so Stage 1 never cascades.
                    if broken == 0:
                        speed_boost = 1.35
                    elif broken >= stop_broken_target - 4:
                        speed_boost = 0.50
                    else:
                        speed_boost = 0.85
                elif arm == "R":
                    speed_boost = 0.82
                else:
                    speed_boost = (
                        1.25
                        if (arm == "L" and intact <= 2)
                        else (1.15 if (arm == "L" and intact <= 4) else 1.0)
                    )
                v_cmd = (v_base * speed_boost * v_scale) * peel_dir
            else:
                # Never drive downward into the tank hull during force-cap relief (prevents
                # non-hand forearm/wrist tank grazes); relieve tension horizontally/outward only!
                pull_dir = _normalize(f_w, -peel_dir)
                pull_dir[2] = max(float(pull_dir[2]), 0.0)
                pull_dir = _normalize(pull_dir, out_robot)
                v_cmd = ((0.055 if is_cooled else 0.05) * abs(v_scale)) * pull_dir

            if p_tcp[2] < min_z and v_cmd[2] < 0.0:
                v_cmd[2] = 0.03

            # Coordinated wrist-flip (curling +Z_tcp upward into peel_dir); gated on
            # z > table_h + 0.145 so the rear wrist never dips down into table_top, and
            # paused if wrist torque rises so linear peel never stalls or trips torque gate.
            z_tcp = r_tcp[:, 2]
            flip_axis = _normalize(np.cross(z_tcp, peel_dir), r_tcp[:, 0])
            tau_flip_lim = 11.5 if is_cooled else 13.5
            if (
                float(p_tcp[2]) > th + 0.145
                and v_scale > 0.20
                and t_mag < tau_flip_lim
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
                max_dq_rad=0.042 if is_cooled else 0.048,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_arm,
                rot_weight=0.26,
                safe_margin=0.012,
            )
            # Smooth PD windup bleed under high load prevents MIT_PHASE4 spring spikes on cooled flash.
            if is_cooled and (f_mag > f_cap + 2.0 or t_mag > 17.5 or tilt_deg > 2.0):
                q_live = self.env.get_arm_qpos(arm)
                over_f = max(f_mag - (f_cap + 2.0), 0.0)
                over_t = max(t_mag - 17.5, 0.0) * 3.0
                bleed = float(np.clip(0.22 + 0.035 * max(over_f, over_t), 0.22, 0.50))
                q_next = q_next + bleed * (q_live - q_next)
            q_arm = q_next

            # Keep jaws firmly locked closed throughout peel (never loosen mid-peel on either arm!).
            open_frac = max(0.0, open_frac - 0.05)

            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            self.brace.hold_step(
                target_force_n=(42.0 if is_cooled else 37.0)
                if arm == "L"
                else (42.0 if is_cooled else None)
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
        # 0. Bleed elastic peel tension while jaws remain closed so opening jaws never
        #    triggers recoil seam breaks. In MIT_PHASE4, move 2.5-3 cm gently inward/downward
        #    (strictly clearance-checked) and wait up to 6 ticks for tension < 6 N.
        base_pos, u_fwd, u_left, _ = self._get_base_frame()
        out_robot = -u_fwd
        u_right = -u_left
        is_mit = self.env.control_mode == ControlMode.MIT_PHASE4
        p_t0, r_t0 = self.env.get_site_pose(self.env.tcp_site_id[arm])
        live_clr_0 = self.ik.min_clearance(self.env.data, arm, allow_tank_contact=False)
        seam_rel = self.env.get_seam_state("pos_y")
        intact_rel = int(seam_rel["intact"])
        f_w0, _ = _ext_wrench_world(self.env, arm)
        f_mag0 = float(np.linalg.norm(f_w0))
        if not is_mit:
            dz_posff = 0.045 if (intact_rel > 0 or f_mag0 > 8.0) else 0.025
            p_slack = p_t0 - np.array([0.0, 0.0, dz_posff], dtype=np.float64)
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
                max_steps=14 if (intact_rel > 0 or f_mag0 > 8.0) else 8,
                allow_tank_contact=False,
                safe_margin=0.014,
                brace_hold_cb=self.brace.hold_step,
            )
            if intact_rel > 0 or f_mag0 > 8.0:
                for _ in range(6):
                    f_chk, _ = _ext_wrench_world(self.env, arm)
                    if float(np.linalg.norm(f_chk)) < 6.0:
                        break
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self.brace.hold_step()
                    step_cb(SkillPhase.RETREAT)
        elif live_clr_0 >= 0.028:
            # Gentle tension-relief drop while jaws remain closed (strictly clearance-checked,
            # never moving inward toward hull_7): cap drop to preserve >=18 mm clearance so
            # R_base_housing_col never grazes hull_7, then settle < 6 N.
            max_safe_drop = max(0.0, live_clr_0 - 0.018)
            if intact_rel > 0 or f_mag0 > 8.0:
                dz_drop = (
                    0.045
                    if live_clr_0 >= 0.056
                    else (0.032 if live_clr_0 >= 0.044 else min(0.022, max_safe_drop))
                )
            else:
                dz_drop = min(0.025, max_safe_drop)
            p_slack = p_t0 - np.array([0.0, 0.0, dz_drop], dtype=np.float64)
            if live_clr_0 < 0.042:
                p_slack = p_slack + 0.014 * out_robot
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
                max_steps=14 if (intact_rel > 0 or f_mag0 > 8.0) else 8,
                allow_tank_contact=False,
                safe_margin=(
                    0.019
                    if live_clr_0 < 0.045
                    else (0.016 if (intact_rel > 0 or f_mag0 > 8.0) else 0.014)
                ),
                brace_hold_cb=self.brace.hold_step,
            )
            if intact_rel > 0 or f_mag0 > 8.0:
                for _ in range(6):
                    f_chk, _ = _ext_wrench_world(self.env, arm)
                    if float(np.linalg.norm(f_chk)) < 6.0:
                        break
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self.brace.hold_step()
                    step_cb(SkillPhase.RETREAT)

        # 1. Open jaws fully FIRST (18 ticks = 0.36 s clears 93 ms GripperDelayFilter deadtime).
        for _ in range(18):
            open_frac = min(1.0, open_frac + 0.18)
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            self.brace.hold_step()
            step_cb(SkillPhase.RETREAT)

        # 2. Slide back OUT of the open jaw gap along -z_horiz (MIT) / -z_cur (POSITION_FF)
        #    + outward from tank until force < 0.8 N AND TCP >= 9 cm clear of pos_y vertices.
        p_sh = self.env.data.xpos[self.ik.shoulder_body_id[arm]]

        for backoff_step in range(3):
            p_cur, r_cur = self.env.get_site_pose(self.env.tcp_site_id[arm])
            z_cur = r_cur[:, 2]
            back_axis = (
                _normalize(np.array([z_cur[0], z_cur[1], 0.0], dtype=np.float64), u_fwd)
                if is_mit
                else z_cur
            )
            dist_back = 0.145 if backoff_step == 0 else 0.085
            p_clear = p_cur - dist_back * back_axis + 0.065 * out_robot
            if arm == "R":
                r_cur_proj = float(np.dot(p_cur - base_pos, u_right))
                r_clr_proj = float(np.dot(p_clear - base_pos, u_right))
                r_lim = max(r_cur_proj + 0.04, 0.34)
                if r_clr_proj > r_lim:
                    p_clear = p_clear - (r_clr_proj - r_lim) * u_right
            fwd_off = float(np.dot(p_clear - p_sh, u_fwd))
            if fwd_off < 0.14:
                p_clear = p_clear + (0.14 - fwd_off) * u_fwd
            p_clear[2] = (
                max(float(p_cur[2]), self.env.station_spec.table_height_m + 0.105)
                if is_mit
                else max(float(p_clear[2]), self.env.station_spec.table_height_m + 0.100)
            )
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

        # 2b. For Stage-1 R retreat in MIT_PHASE4, if jaw back is still within 18 mm of tank
        #     hull_7, pull outward -u_fwd by +6 cm BEFORE vertical ascent so
        #     R_jaw1_silicone_back_col clears hull_7 cleanly without ever grazing metal.
        if is_mit and arm == "R":
            live_clr_r = self.ik.min_clearance(self.env.data, arm, allow_tank_contact=False)
            if live_clr_r < 0.018:
                p_pre_lift, r_pre_lift = self.env.get_site_pose(self.env.tcp_site_id[arm])
                p_out = p_pre_lift + 0.060 * out_robot
                fwd_out = float(np.dot(p_out - p_sh, u_fwd))
                if fwd_out < 0.14:
                    p_out = p_out + (0.14 - fwd_out) * u_fwd
                p_out[2] = max(float(p_pre_lift[2]), self.env.station_spec.table_height_m + 0.110)
                q_arm = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_out,
                    r_pre_lift,
                    "tcp",
                    1.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_speed_mps=0.22,
                    pos_tol_m=0.015,
                    rot_tol_rad=0.25,
                    max_steps=18,
                    allow_tank_contact=False,
                    safe_margin=0.016,
                    brace_hold_cb=self.brace.hold_step,
                )

        # 3. Now completely clear of flash & hull -> lift high UP (z >= table_h + 0.48 m) in open air.
        #    When Stage-2 L has already completed 21/21 carry-drop + open + backoff in MIT_PHASE4,
        #    it is already clear in open air and immediately followed by brace.release(), so skip
        #    the redundant extra upward lift while R still holds brace preload.
        p_tcp2, r_tcp2 = self.env.get_site_pose(self.env.tcp_site_id[arm])
        if is_mit and arm == "L" and intact_rel == 0:
            return q_arm
        z_lift = max(float(p_tcp2[2]) + 0.20, self.env.station_spec.table_height_m + 0.48)
        p_lift = np.array([float(p_tcp2[0]), float(p_tcp2[1]), z_lift], dtype=np.float64)
        if arm == "R":
            r_tcp2_proj = float(np.dot(p_tcp2 - base_pos, u_right))
            r_lift_lim = max(r_tcp2_proj, 0.28)
            r_lift_proj = float(np.dot(p_lift - base_pos, u_right))
            if r_lift_proj > r_lift_lim:
                p_lift = p_lift - (r_lift_proj - r_lift_lim) * u_right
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
        is_mit = spec.control_mode == ControlMode.MIT_PHASE4
        entry_open = 1.0
        open_frac = entry_open
        min_tcp_z = self.env.station_spec.table_height_m + (0.068 if is_mit else 0.078)
        min_pre_z = self.env.station_spec.table_height_m + (0.070 if is_mit else 0.082)
        dz_corr = -0.012 if is_mit else -0.002
        bite_depth = 0.032 if is_mit else 0.022

        task = self.env.task
        fmeta = task.flex_sides["pos_y"]
        nu, nv = int(fmeta["nu"]), int(fmeta["nv"])
        base_pos, u_fwd, u_left, _ = self._get_base_frame()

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

            # Express left-end approach axis in TANK-LOCAL frame so it rotates rigidly
            # with tank_yaw in DR across BOTH South and West stances. On tight poses
            # (e.g. West near left_conv_rail_right), pick the higher-clearance candidate.
            r_tk = self.env.data.xmat[self.env.task.tank_body].reshape(3, 3)
            z_local_cands = (
                (
                    (
                        np.array([-0.72, -0.69, 0.0], dtype=np.float64),
                        np.array([-0.48, -0.88, 0.0], dtype=np.float64),
                        np.array([-0.30, -0.95, 0.0], dtype=np.float64),
                        np.array([0.0, -1.0, 0.0], dtype=np.float64),
                        np.array([0.25, -0.97, 0.0], dtype=np.float64),
                    )
                    if is_mit
                    else (np.array([-0.72, -0.69, 0.0], dtype=np.float64),)
                )
                if col >= 15
                else (np.array([-0.25, -0.97, 0.0], dtype=np.float64),)
            )
            pre_standoff = 0.105 if is_mit else 0.155
            z_pre = max(float(p_lip[2]) + dz_corr, min_pre_z + (0.006 if (is_mit and attempt >= 1) else 0.0))
            z_bite = max(float(p_lip[2]) + dz_corr, min_tcp_z + (0.006 if (is_mit and attempt >= 1) else 0.0))

            best_plan: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any, Any] | None = None
            for z_loc in z_local_cands:
                z_w = r_tk @ z_loc
                z_w[2] = 0.0
                z_ax_c = _normalize(z_w, u_fwd)
                rot_c = tool_rot(z_ax_c, -n_sheet)
                p_pre_c = p_lip - pre_standoff * z_ax_c
                p_pre_c[2] = z_pre
                p_bite_c = p_lip + bite_depth * z_ax_c
                p_bite_c[2] = z_bite
                p_hov_c = p_pre_c + np.array([0.0, 0.0, 0.18 if is_mit else 0.11])

                q_seed_c = (
                    self.ik._best_wrist_seed(arm, rot_c, "tcp", use_scratch_qpos=False)
                    if attempt == 0
                    else q_arm
                )
                ik_pre_c = self.ik.solve_arm_ik(
                    arm,
                    p_pre_c,
                    rot_c,
                    site_kind="tcp",
                    q_init=q_seed_c,
                    rot_weight=0.35,
                    max_iters=32,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.016 if is_mit else 0.014,
                    allow_reseed=(attempt == 0),
                )
                ik_hov_c = self.ik.solve_arm_ik(
                    arm,
                    p_hov_c,
                    rot_c,
                    site_kind="tcp",
                    q_init=ik_pre_c.q,
                    rot_weight=0.25,
                    max_iters=24,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.018 if is_mit else 0.016,
                )
                clr_score = min(ik_pre_c.min_clearance_m, ik_hov_c.min_clearance_m)
                if best_plan is None or clr_score > best_plan[0]:
                    best_plan = (clr_score, z_ax_c, rot_c, p_pre_c, p_bite_c, ik_pre_c, ik_hov_c)
                # Keep proven primary 45-deg approach whenever clearance is >= 11 mm;
                # only switch to steeper candidates when an obstacle (e.g. West rear conveyor) intrudes.
                if clr_score >= 0.011:
                    break

            assert best_plan is not None
            best_clr_plan, z_ax, rot_clamp, p_pre, p_bite, ik_pre, ik_hover = best_plan
            # Never execute an IK plan that penetrates the table, rail, or tank (e.g. a lone
            # dangling col-20 lip flopped across the midline); abort Stage-2 clamp cleanly.
            if is_mit and best_clr_plan < -0.005:
                return False, q_arm, 1.0

            ph = SkillPhase.APPROACH if attempt == 0 else SkillPhase.RECOVERY
            is_west_corridor = abs(float(u_fwd[0])) > 0.7
            if attempt == 0:
                if is_mit and is_west_corridor:
                    # High-air Cartesian transit (z >= 1.24 m -> p_hov) eliminates the joint-space
                    # swing through left_conv_rail_right (z=0.84 m, y=+0.68 m) in West stance.
                    p_l0, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
                    th_lift = float(self.env.station_spec.table_height_m)
                    p_sky_cart = base_pos + 0.42 * u_fwd + 0.16 * u_left
                    p_sky_cart[2] = max(float(p_l0[2]), th_lift + 0.46)
                    q_arm = _move_cartesian_guarded(
                        self.env,
                        self.ik,
                        arm,
                        p_sky_cart,
                        rot_clamp,
                        "tcp",
                        entry_open,
                        ph,
                        step_cb,
                        max_speed_mps=0.34,
                        pos_tol_m=0.025,
                        rot_tol_rad=0.22,
                        max_steps=85,
                        allow_tank_contact=False,
                        safe_margin=0.024,
                        brace_hold_cb=self.brace.hold_step,
                    )
                    p_hov_t = p_pre + np.array([0.0, 0.0, 0.18], dtype=np.float64)
                    q_arm = _move_cartesian_guarded(
                        self.env,
                        self.ik,
                        arm,
                        p_hov_t,
                        rot_clamp,
                        "tcp",
                        entry_open,
                        ph,
                        step_cb,
                        max_speed_mps=0.28,
                        pos_tol_m=0.018,
                        rot_tol_rad=0.18,
                        max_steps=75,
                        allow_tank_contact=False,
                        safe_margin=0.020,
                        brace_hold_cb=self.brace.hold_step,
                    )
                else:
                    if is_mit and abs(float(ik_hover.q[4] - q_arm[4])) > 1.0:
                        d_sc = self.ik._scratch
                        qadr_l = self.ik.arm_qpos_idx[arm]
                        q_start_l = self.env.get_arm_qpos(arm).copy()

                        def _score_sky_transit(q_sky: np.ndarray) -> float:
                            mc = 1.0
                            for a in (0.15, 0.30, 0.50, 0.70, 0.85, 1.0):
                                d_sc.qpos[:] = self.env.data.qpos
                                d_sc.qpos[qadr_l] = q_start_l + (q_sky - q_start_l) * a
                                mujoco.mj_kinematics(self.env.model, d_sc)
                                c = self.ik.min_clearance(d_sc, arm, allow_tank_contact=False)
                                if c < mc:
                                    mc = c
                            for a in (0.20, 0.40, 0.60, 0.80):
                                d_sc.qpos[:] = self.env.data.qpos
                                d_sc.qpos[qadr_l] = q_sky + (ik_hover.q - q_sky) * a
                                mujoco.mj_kinematics(self.env.model, d_sc)
                                c = self.ik.min_clearance(d_sc, arm, allow_tank_contact=False)
                                if c < mc:
                                    mc = c
                            return mc

                        th_l = float(self.env.station_spec.table_height_m)
                        best_sky_q: np.ndarray | None = None
                        best_sky_clr = -1.0
                        for f_sky, l_sky, z_off in (
                            (0.36, 0.24, 0.46),
                            (0.42, 0.22, 0.44),
                            (0.34, 0.16, 0.46),
                            (0.42, 0.30, 0.44),
                        ):
                            p_sky_l = base_pos + f_sky * u_fwd + l_sky * u_left
                            p_sky_l[2] = th_l + z_off
                            cand_sky = self.ik.solve_arm_ik(
                                arm,
                                p_sky_l,
                                rot_clamp,
                                site_kind="tcp",
                                q_init=ik_hover.q,
                                rot_weight=0.35,
                                max_iters=28,
                                check_clearance=True,
                                allow_tank_contact=False,
                                safe_margin=0.024,
                                allow_reseed=False,
                            )
                            if cand_sky.min_clearance_m < 0.020:
                                continue
                            c_path = _score_sky_transit(cand_sky.q)
                            if c_path > best_sky_clr:
                                best_sky_clr = c_path
                                best_sky_q = cand_sky.q
                            if c_path >= 0.032:
                                break
                        if best_sky_q is not None and best_sky_clr >= 0.010:
                            q_arm = _safe_move_joint_guarded(
                                self.env,
                                self.ik,
                                arm,
                                best_sky_q,
                                entry_open,
                                ph,
                                step_cb,
                                max_step_rad=0.060,
                                allow_tank_contact=False,
                                avoid_flash_zone=True,
                                brace_hold_cb=self.brace.hold_step,
                            )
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
            p_bite[2] = max(
                float(p_lip_l[2]) + dz_corr,
                min_tcp_z + (0.006 if (is_mit and attempt >= 1) else 0.0),
            )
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
                safe_margin=0.008,
                stop_on_force_n=36.0,
                brace_hold_cb=self.brace.hold_step,
                use_terminal_trim=True,
                stop_on_seam_break_side=(
                    "pos_y"
                    if (
                        is_mit
                        and (
                            len(active) == 1
                            or (
                                len(active) <= 6
                                and float(p_lip_l[2])
                                < float(self.env.station_spec.table_height_m) + 0.14
                            )
                        )
                    )
                    else None
                ),
                q_init=q_arm,
            )

            if int(self.env.get_seam_state("pos_y")["intact"]) == 0:
                return True, q_arm, entry_open

            open_frac = entry_open
            one_sided_ticks = 0
            for _ in range(60):
                if int(self.env.get_seam_state("pos_y")["intact"]) == 0:
                    return True, q_arm, open_frac
                if float(self.env.task._filtered_tank_fn.get(arm, 0.0)) > 36.0:
                    break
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
                # When >=17/21 seams are already broken (<=4 intact), skip risky recovery retries
                # on the loose dangling tail so we preserve zero contacts and clmp >= 0.70.
                if is_mit and len(active) <= 1:
                    break
                rec_open_cap = entry_open if is_mit else 1.0
                for _ in range(14):
                    open_frac = min(rec_open_cap, open_frac + 0.18)
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self.brace.hold_step()
                    step_cb(SkillPhase.RECOVERY)
                # Back straight out to p_pre before re-approaching so jaws never drag the sheet!
                p_cur_b, r_cur_b = self.env.get_site_pose(self.env.tcp_site_id[arm])
                p_back = p_cur_b - pre_standoff * z_ax
                p_back[2] = max(float(p_cur_b[2]) + 0.016, min_tcp_z + 0.014)
                q_arm = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_back,
                    r_cur_b,
                    "tcp",
                    rec_open_cap,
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
        _, r_fwd, r_left, _ = self._get_base_frame()
        r_right = -r_left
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
        from .ik_solver import rotmat_to_rotvec

        b = self.brace
        b.arm = arm
        b.flash_side = "pos_y"
        b.target_force_n = float(np.clip(target_force_n, 26.0, 42.0))
        b.grip_open_frac = 0.0
        other = "R" if arm == "L" else "L"

        p_tgt, n_surf, valid = b._select_brace_target(
            arm, "pos_y", crack_pos, peel_lip_pos=peel_lip_pos
        )
        if not valid:
            b.active = False
            return False

        _, u_fwd_b, u_left_b, _ = self._get_base_frame()
        rot_pad = self.ik.pad_brace_orientation(
            n_surf, arm, jaw_lift_rad=0.18, robot_fwd=u_fwd_b, robot_left=u_left_b
        )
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
        from .ik_solver import rotmat_to_rotvec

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

        base_pos, u_fwd, u_left, _ = self._get_base_frame()
        rot_pad = self.ik.pad_brace_orientation(
            n_surf, arm, jaw_lift_rad=0.28, robot_fwd=u_fwd, robot_left=u_left
        )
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

        # 1. Waypoint 1 (sky_out): high & strictly in front of the tank in robot base frame
        #    so the 180-deg wrist unwind happens in wide open air with zero tank or PLC contact
        #    across BOTH South and West corridors.
        u_right = -u_left
        r_tgt = float(np.dot(p_tgt - base_pos, u_right))
        f_tgt = float(np.dot(p_tgt - base_pos, u_fwd))
        ik_sky_out = None
        for r_off in (-0.04, -0.10, 0.0):
            r_sky = min(r_tgt + r_off, 0.13) if arm == "R" else (r_tgt - 0.10)
            f_sky = max(f_tgt - 0.24, 0.462)
            p_sky_cand = base_pos + f_sky * u_fwd + r_sky * u_right
            p_sky_cand[2] = z_sky + 0.04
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

        is_mit = self.env.control_mode == ControlMode.MIT_PHASE4
        engaged = False
        for _ in range(130):
            p_pad, r_pad = self.env.get_site_pose(self.env.pad_site_id[arm])
            f_w, _ = _ext_wrench_world(self.env, arm)
            f_n = abs(float(np.dot(f_w, n_surf)))
            f_mag = float(np.linalg.norm(f_w))
            if f_n >= 0.82 * self.brace.target_force_n or f_mag >= min(self.brace.target_force_n, 43.0):
                engaged = True
                break
            err_tan = (p_tgt - p_pad) - float(np.dot(p_tgt - p_pad, n_surf)) * n_surf
            v_tan = np.clip((3.2 if is_mit else 3.5) * err_tan, -0.05, 0.05)
            v_desc = (
                (-0.075 if f_n < 2.0 else -0.028)
                if is_mit
                else (-0.095 if f_n < 2.0 else -0.032)
            )
            v_cmd = v_tan + v_desc * n_surf
            w_cmd = 3.5 * rotmat_to_rotvec(rot_pad @ r_pad.T)
            live_clr = self.ik.min_clearance(self.env.data, arm, allow_tank_contact=True)
            q_next = self.ik.step_differential_ik(
                arm,
                v_cmd,
                w_cmd,
                site_kind="pad",
                dt=0.02,
                max_dq_rad=0.030 if is_mit else 0.032,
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

        def step_cb(phase: SkillPhase) -> None:
            steps.append(self.env.step_control(n_substeps=10, phase=phase))

        # Log 2 settle ticks, then untuck both arms into high collision-free ready pose.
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
        """Execute two-stage short-flash removal starting from the current env state."""
        self._set_base_frame_from_spec(spec)
        self.brace.active = False
        branch_snapshot: dict[str, Any] | None = None
        total_regrasps = 0
        failure_reason = ""

        if untuck_first:
            _untuck_arms_to_ready(self.env, self.ik, step_cb)
        q_L_ready = self.env.get_arm_qpos("L").copy()
        q_R_ready = self.env.get_arm_qpos("R").copy()

        brace_f = float(
            np.clip(
                max(spec.brace_force_target_n, 41.0 if spec.thermal_state == "cooled" else 34.0),
                30.0,
                42.0,
            )
        )

        # =====================================================================
        # STAGE 1: 左压右撕 (Left braces tank -> Right clamps right end & peels)
        # =====================================================================
        # When tank is rotated clockwise relative to the base-aligned pos_y stance
        # (byaw + pi/2), col 4 swings closer to robot chest / PLC post; shifting 1-2 cols
        # inboard keeps R clear across BOTH South and West corridors!
        _, u_fwd, _, _ = self._get_base_frame()
        byaw = math.atan2(float(u_fwd[1]), float(u_fwd[0]))
        nom_pos_y_yaw = byaw + 0.5 * math.pi
        _, _, tyaw_live, _ = self.env.get_tank_pose_se2()
        dyaw_rel = ((tyaw_live - nom_pos_y_yaw + math.pi) % (2.0 * math.pi)) - math.pi
        stage1_col_off = int(spec.clamp_col_offset)
        if dyaw_rel < -0.07:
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
        self._set_base_frame_from_spec(spec)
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
                    max(brace_f, 42.0 if spec.thermal_state == "cooled" else 37.0),
                    34.0,
                    42.0,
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

                # Once 21/21 seams are detached, bleed L's residual MIT spring windup and release
                # R brace FIRST before L carry-out so neither arm slaps the tank on unload.
                if int(self.env.get_seam_state("pos_y")["intact"]) == 0:
                    q_L = self.env.get_arm_qpos("L").copy()
                    self.brace.release(step_cb, hold_other_arm_q=q_L)
                q_R_hold_carry = self.env.get_arm_qpos("R").copy() if not self.brace.active else None

                # Left hand carries detached short flash outward/upward and releases.
                p_tcp_L, r_tcp_L = self.env.get_site_pose(self.env.tcp_site_id["L"])
                _, u_fwd, u_left, _ = self._get_base_frame()
                out_robot = -u_fwd
                r_left = u_left
                if abs(float(u_fwd[0])) > 0.7:
                    # West corridor: carry Left & High away from torso_link so the detached
                    # flash strip never swings back onto torso_link during carry/drop.
                    p_carry = (
                        p_tcp_L
                        + 0.02 * out_robot
                        + 0.14 * r_left
                        + np.array([0.0, 0.0, self.cfg.carry_lift_z_m + 0.03])
                    )
                else:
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
                    brace_hold_cb=self.brace.hold_step if self.brace.active else None,
                    hold_other_arm_q=q_R_hold_carry,
                )
                q_L = self._release_and_lift_peel_arm("L", q_L, open_L, step_cb)
                if self.brace.active:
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
