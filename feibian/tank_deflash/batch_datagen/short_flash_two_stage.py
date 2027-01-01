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

"""Two-stage alternating bimanual short-flash (pos_y) solver matching human teleop.

Executes a mirror-symmetric, SE(2)-equivariant two-stage alternating brace-and-peel
sequence (matching real video ``短飞边-左右均按压.mp4``) across both ``peel_short_west``
and ``peel_short_fixed`` in both ``MIT_PHASE4`` (with velocity feedforward) and
``POSITION_FF`` control modes:

  Stage 1 (左压右撕 — Left Brace, Right Peel):
    - Left arm engages unified ``CoupledImpedanceBrace`` on the raycasted flat tank
      crown ``(+0.05, +0.20)`` with flat silicone pad (``jaw_lift_rad=0.02``).
    - Right arm acquires a mirror-symmetric outward-C2b forehand straddle clamp on
      the right end (``cols 4..5``) and peels the right half (~9 seams, stopping
      before the sticky ``col 10`` firebreak and well below the 0.34 m tear span).
    - Right arm actively zeroes elastic flash tension before opening jaws, backs out
      cleanly, and lifts high; Left releases brace and returns to upright ready pose.

  Stage 2 (右压左撕 — Right Brace, Left Peel -> 21/21):
    - Right arm transits high above the peeled Stage-1 flap via Cartesian waypoints
      and engages ``CoupledImpedanceBrace`` on the inboard flat crown
      ``(-0.14, +0.18)`` (near the ``+Y`` support polygon edge, capped ``<= 36 N``).
    - Left arm transits high in open air (strictly clearing ``left_conv_rail_right``
      in BOTH ``MIT_PHASE4`` and ``POSITION_FF``), adaptively selects the best live
      exposed left-side lip column with outward-C2b orientation, and peels all
      remaining seams at ``>= 35 deg`` peel angle until ``21/21`` seams detach.
    - Right releases brace, then Left carries the detached strip LEFT-HIGH away from
      ``torso_link`` and conveyor rails before opening jaws cleanly.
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
    SkillPhase,
    StationKind,
    is_point_in_tank_hard_zone,
)
from .env_adapter import CalibratedDeflashEnv
from .ik_solver import (
    SILICONE_BEVEL_OFFSET_IN_TCP,
    GuardedDiffIK,
    pad_brace_orientation,
    rotmat_to_rotvec,
)
from .primitives import (
    _SILICONE_BACK_OFFSET_IN_TCP,
    CoupledImpedanceBrace,
    RolloutResult,
    _ext_wrench_world,
    _format_safety_envelope_failure,
    _normalize,
    _safe_move_joint_guarded,
)


def _overload_unload_velocity(
    f_w: np.ndarray,
    peel_dir: np.ndarray,
    out_robot: np.ndarray,
    v_scale: float,
    p_tcp_z: float,
    min_z: float,
) -> np.ndarray:
    """Compute Cartesian overload backoff velocity strictly along ``-f_w``.

    ``f_w = R_ft @ ft_canonical[:3]`` is ``F_tool_on_env`` (force exerted by the gripper on the
    environment). Unloading therefore moves along ``-f_w`` (``F_env_on_tool``), clamping downward
    motion only when near the table floor ``min_z``.
    """
    unload_dir = _normalize(
        -np.asarray(f_w, dtype=np.float64), -np.asarray(peel_dir, dtype=np.float64)
    )
    if float(p_tcp_z) < float(min_z) + 0.015 and float(unload_dir[2]) < 0.0:
        unload_dir[2] = 0.0
        unload_dir = _normalize(unload_dir, out_robot)
    return (0.05 * abs(float(v_scale))) * unload_dir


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
    max_speed_mps: float = 0.42,
    max_w_rps: float = 2.6,
    pos_tol_m: float = 0.010,
    rot_tol_rad: float = 0.14,
    max_steps: int = 80,
    max_dq_rad: float = 0.060,
    allow_tank_contact: bool = False,
    safe_margin: float = 0.016,
    stop_on_force_n: float | None = None,
    stop_on_tilt_deg: float | None = None,
    brace_hold_cb: Callable[[], Any] | None = None,
    hold_other_arm_q: np.ndarray | None = None,
    use_terminal_trim: bool = True,
    stop_on_seam_break_side: str | None = None,
    q_init: np.ndarray | None = None,
    avoid_flex_sides: tuple[str, ...] = (),
    min_table_clr_m: float | None = None,
    min_metal_clr_m: float | None = None,
) -> np.ndarray:
    """Zero-windup clearance-guarded Cartesian servo (relies on automatic vel_ff)."""
    site_id = env.tcp_site_id[arm] if site_kind == "tcp" else env.pad_site_id[arm]
    other = "R" if arm == "L" else "L"
    tgt_p = np.asarray(target_pos, dtype=np.float64)
    q_cmd = (
        env.get_arm_qpos(arm).copy()
        if q_init is None
        else np.asarray(q_init, dtype=np.float64).copy()
    )
    d_sc = ik._scratch
    qadr = ik.arm_qpos_idx[arm]
    err_int = np.zeros(3, dtype=np.float64)
    init_broken = (
        int(env.get_seam_state(stop_on_seam_break_side)["broken"])
        if stop_on_seam_break_side is not None
        else -1
    )

    for _ in range(max_steps):
        d_sc.qpos[:] = env.data.qpos
        d_sc.qpos[qadr] = q_cmd
        mujoco.mj_kinematics(env.model, d_sc)
        p_ref = d_sc.site_xpos[site_id].copy()
        r_ref = d_sc.site_xmat[site_id].reshape(3, 3).copy()
        d_tbl_prev = 1.0
        d_met_prev = 1.0
        if min_table_clr_m is not None or min_metal_clr_m is not None:
            _, det_prev, *_ = ik.clearance_breakdown(d_sc, arm, allow_tank_contact=True)
            d_tbl_prev = float(det_prev["d_table"])
            d_met_prev = float(det_prev["d_tank_metal"])
            if min_metal_clr_m is not None:
                _, det_live_m, *_ = ik.clearance_breakdown(
                    env.data, arm, allow_tank_contact=True
                )
                if float(det_live_m["d_tank_metal"]) < min_metal_clr_m * 0.70:
                    break

        p_live, r_live = env.get_site_pose(site_id)
        d_p_live = float(np.linalg.norm(tgt_p - p_live))
        d_r_live = (
            float(np.linalg.norm(rotmat_to_rotvec(target_rot @ r_live.T)))
            if target_rot is not None
            else 0.0
        )
        if d_p_live <= pos_tol_m and d_r_live <= rot_tol_rad:
            break

        # Mild bounded terminal trim (<= 8 mm) removes residual static gravity droop
        # without ever causing windup or overshoot.
        if (
            use_terminal_trim
            and d_p_live < 0.042
            and float(np.linalg.norm(tgt_p - p_ref)) < 0.036
        ):
            step_trim = np.clip(tgt_p - p_live, -0.008, 0.008)
            if min_table_clr_m is not None and step_trim[2] < 0.0:
                step_trim[2] = 0.0
            err_int = np.clip(err_int + 0.16 * step_trim, -0.010, 0.010)
            if min_table_clr_m is not None and err_int[2] < 0.0:
                err_int[2] = 0.0

        err_p = (tgt_p + err_int) - p_ref
        d_p = float(np.linalg.norm(err_p))
        if target_rot is not None:
            rv = rotmat_to_rotvec(target_rot @ r_ref.T)
            d_r = float(np.linalg.norm(rv))
        else:
            rv = None
            d_r = 0.0

        if d_p > 0.0015:
            v_cmd = (err_p / d_p) * min(max_speed_mps, 6.0 * d_p)
        else:
            v_cmd = np.zeros(3, dtype=np.float64)
        if min_table_clr_m is not None:
            _, det_live_t, *_ = ik.clearance_breakdown(
                env.data, arm, allow_tank_contact=True
            )
            d_tbl_live = float(det_live_t["d_table"])
            if d_tbl_live < min_table_clr_m:
                v_cmd[2] = max(float(v_cmd[2]), 0.14)
            elif d_tbl_live < min_table_clr_m + 0.008 and float(v_cmd[2]) < 0.0:
                v_cmd[2] = 0.04
        if rv is not None and d_r > 0.005:
            w_cmd = (rv / d_r) * min(max_w_rps, 3.8 * d_r)
        else:
            w_cmd = None

        q_next = ik.step_differential_ik(
            arm,
            v_cmd,
            w_cmd,
            site_kind=site_kind,
            dt=0.02,
            max_dq_rad=max_dq_rad,
            check_clearance=True,
            allow_tank_contact=allow_tank_contact,
            q_cur=q_cmd,
            rot_weight=0.28 if d_p > 0.12 else 0.38,
            safe_margin=safe_margin,
            avoid_flex_sides=avoid_flex_sides,
        )
        # Hard table floor & bare-metal tank guard: clearance repulsion must never shove
        # palm into table_top or slide camera bracket into tank hull.
        if min_table_clr_m is not None or min_metal_clr_m is not None:
            d_sc.qpos[:] = env.data.qpos
            d_sc.qpos[qadr] = q_next
            mujoco.mj_kinematics(env.model, d_sc)
            _, det_nxt, *_ = ik.clearance_breakdown(d_sc, arm, allow_tank_contact=True)
            d_tbl_nxt = float(det_nxt["d_table"])
            d_met_nxt = float(det_nxt["d_tank_metal"])
            if (
                min_metal_clr_m is not None
                and d_met_nxt < min_metal_clr_m
                and d_met_nxt < d_met_prev
            ):
                q_next = q_cmd
            elif (
                min_table_clr_m is not None
                and d_tbl_nxt < min_table_clr_m
                and d_tbl_nxt < d_tbl_prev
            ):
                # Re-solve with upward lift bias and stop if table floor would still shrink.
                v_up = v_cmd.copy()
                v_up[2] = max(float(v_up[2]), 0.08)
                q_try = ik.step_differential_ik(
                    arm,
                    v_up,
                    w_cmd,
                    site_kind=site_kind,
                    dt=0.02,
                    max_dq_rad=max_dq_rad,
                    check_clearance=True,
                    allow_tank_contact=allow_tank_contact,
                    q_cur=q_cmd,
                    rot_weight=0.28,
                    safe_margin=safe_margin,
                    avoid_flex_sides=avoid_flex_sides,
                )
                d_sc.qpos[:] = env.data.qpos
                d_sc.qpos[qadr] = q_try
                mujoco.mj_kinematics(env.model, d_sc)
                _, det_try, *_ = ik.clearance_breakdown(
                    d_sc, arm, allow_tank_contact=True
                )
                if float(det_try["d_table"]) >= min(d_tbl_prev, min_table_clr_m) and (
                    min_metal_clr_m is None
                    or float(det_try["d_tank_metal"])
                    >= min(d_met_prev, min_metal_clr_m)
                ):
                    q_next = q_try
                else:
                    q_next = q_cmd
        q_cmd = q_next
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
        if stop_on_tilt_deg is not None:
            _, _, _, tilt_now = env.get_tank_pose_se2()
            if float(tilt_now) >= stop_on_tilt_deg:
                break
        if stop_on_seam_break_side is not None:
            if int(env.get_seam_state(stop_on_seam_break_side)["broken"]) > init_broken:
                break

    return q_cmd


@dataclass
class TwoStageShortConfig:
    """Physical parameters for two-stage alternating full short-flash (21/21) removal."""

    # Stop Stage 1 cleanly at a single unified 8-seam split (right before the 1.6x reinforced
    # col 10 firebreak so zero recoil cascade occurs during Stage-1 release, while Stage-2 L
    # pops the remaining seams cleanly with zero hidden-label pre-contact branching).
    stage1_split_seams: int = 8
    stage1_split_seams_90cm: int = 10
    stage1_max_steps: int = 320
    stage2_max_steps: int = 580
    stage2_max_regrasps: int = 3
    max_episode_regrasps_90cm: int = 2

    # CAD-registered same-side hard boss zones:
    # Stage 1 (R peels right -X): L braces right hard boss short_X_B (y in [0.386, 0.446]).
    # Stage 2 (L peels left +X):  R braces left hard boss short_X_A (x in [0.068, 0.123], y in [0.231, 0.289]).
    stage1_brace_cands_xy: tuple[tuple[float, float], ...] = (
        (-0.164, 0.416),
        (-0.166, 0.414),
        (-0.162, 0.418),
        (-0.164, 0.412),
    )
    stage2_brace_cands_xy: tuple[tuple[float, float], ...] = (
        (0.104, 0.260),
        (0.106, 0.258),
        (0.102, 0.262),
        (0.108, 0.256),
    )
    brace_press_mode: str = "bevel_closed"
    brace_jaw_lift_rad: float = 0.02
    # Stage-1 presses cantilevered short_X_B (y=+0.402 m -> static tipping limit ~35.4 N on
    # 6.2 kg tank), so idle/clamp preload stays 25-26 N while active upward R peel dynamically
    # offsets the cantilever torque (unlocking up to 34 N in _hold_brace_live).
    brace_force_s1_default_n: float = 25.5
    brace_force_s2_default_n: float = 34.0
    brace_force_s1_max_n: float = 27.0
    brace_force_s2_max_n: float = 36.0

    # Coordinated upward wrist curl matching human forehand peel (~47-59 deg)
    wrist_flip_rate_radps: float = 0.42
    wrist_flip_max_rad: float = 0.56

    # Unified speed and post-contact force-adaptive envelopes (preserving real2sim 6214 safety caps)
    peel_speed_mps: float = 0.148
    f_soft_base_n: float = 48.0
    f_cap_base_n: float = 62.0
    f_soft_stiff_n: float = 53.0
    f_cap_stiff_n: float = 66.0

    # Final Left-hand carry-out offset after 21/21 full detachment (LEFT-HIGH away from chest)
    carry_lift_z_m: float = 0.16
    carry_left_m: float = 0.16
    carry_fwd_m: float = 0.04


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
        self.brace = CoupledImpedanceBrace(env, ik)
        self._base_frame_override: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
        ) = None
        self._self_pairs: dict[str, list[tuple[int, int]]] = {}
        self._head_pairs: dict[str, list[tuple[int, int]]] = {}
        self._self_fromto = np.zeros(6, dtype=np.float64)
        self._last_s2_used_fallback = False
        self._last_s2_used_corner_fb = False
        self._neg_y_absent = False
        self._build_self_collision_pairs()

    def _build_self_collision_pairs(self) -> None:
        """Precompute colliding non-adjacent distal-vs-proximal robot geom pairs per arm."""
        m = self.env.model
        rob = sorted(self.env.task.robot_all_geom_ids.keys())
        for arm in ("L", "R"):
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
                    mujoco.mj_id2name(
                        m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gi])
                    )
                    or ""
                )
                if any(k in gn or k in bn for k in distal_keys):
                    distal.append(gi)
                else:
                    other.append(gi)
            pairs: list[tuple[int, int]] = []
            head_pairs: list[tuple[int, int]] = []
            for g1 in distal:
                b1 = int(m.geom_bodyid[g1])
                p1 = int(m.body_parentid[b1])
                ct1 = int(m.geom_contype[g1])
                ca1 = int(m.geom_conaffinity[g1])
                for g2 in other:
                    b2 = int(m.geom_bodyid[g2])
                    if b1 == b2 or b2 == p1 or int(m.body_parentid[b2]) == b1:
                        continue
                    if (ct1 & int(m.geom_conaffinity[g2])) == 0 and (
                        int(m.geom_contype[g2]) & ca1
                    ) == 0:
                        continue
                    pairs.append((g1, g2))
                    bn2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2) or ""
                    if "head" in bn2:
                        head_pairs.append((g1, g2))
            self._self_pairs[arm] = pairs
            self._head_pairs[arm] = head_pairs

    def _head_min_clearance(
        self, d: mujoco.MjData, arm: str, cutoff: float = 0.12
    ) -> float:
        """Return exact minimum distance from ``arm`` distal geoms to robot head links."""
        m = self.env.model
        xpos = d.geom_xpos
        rb = m.geom_rbound
        best = cutoff
        ft = self._self_fromto
        for g1, g2 in self._head_pairs.get(arm, ()):
            p1 = xpos[g1]
            p2 = xpos[g2]
            dx = float(p1[0] - p2[0])
            dy = float(p1[1] - p2[1])
            dz = float(p1[2] - p2[2])
            bound = float(rb[g1] + rb[g2]) + best
            if dx * dx + dy * dy + dz * dz >= bound * bound:
                continue
            dist = float(mujoco.mj_geomDistance(m, d, g1, g2, best, ft))
            if dist < best:
                best = dist
        return best

    def _self_min_clearance(
        self, d: mujoco.MjData, arm: str, cutoff: float = 0.08
    ) -> float:
        """Return exact minimum MuJoCo self-collision distance for ``arm`` (< 30 us)."""
        m = self.env.model
        xpos = d.geom_xpos
        rb = m.geom_rbound
        best = cutoff
        ft = self._self_fromto
        for g1, g2 in self._self_pairs.get(arm, ()):
            p1 = xpos[g1]
            p2 = xpos[g2]
            dx = float(p1[0] - p2[0])
            dy = float(p1[1] - p2[1])
            dz = float(p1[2] - p2[2])
            bound = float(rb[g1] + rb[g2]) + best
            if dx * dx + dy * dy + dz * dz >= bound * bound:
                continue
            dist = float(mujoco.mj_geomDistance(m, d, g1, g2, best, ft))
            if dist < best:
                best = dist
        return best

    def _set_base_frame_from_spec(self, spec: EpisodeSpec) -> None:
        """Cache exact nominal corridor base frame from ``spec``."""
        if spec.base_se2 is not None:
            bx, by, byaw = (
                float(spec.base_se2[0]),
                float(spec.base_se2[1]),
                float(spec.base_se2[2]),
            )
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

    def _release_brace_safe(
        self,
        step_cb: Callable[[SkillPhase], None],
        *,
        hold_other_arm_q: np.ndarray | None = None,
    ) -> None:
        """Release active brace while guarding against elbow-to-head grazing on close tanks."""
        if not self.brace.active:
            return
        arm_b = self.brace.arm
        q_cur_b = self.env.get_arm_qpos(arm_b).copy()
        p_site, _ = self.env.get_site_pose(self.brace._active_site_id())
        lift_m = (
            0.065 if self.brace.press_mode in ("bevel_closed", "bevel_open") else 0.12
        )
        ik_up = self.ik.solve_arm_ik(
            arm_b,
            p_site + lift_m * self.brace.normal,
            self.brace.rot_target,
            site_kind=self.brace.site_kind,
            q_init=q_cur_b,
            max_iters=20,
            check_clearance=True,
            allow_tank_contact=True,
            safe_margin=0.024,
        )
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx[arm_b]
        min_d_torso = float("inf")
        for alpha in (0.25, 0.50, 0.75, 1.0):
            d_sc.qpos[:] = self.env.data.qpos
            d_sc.qpos[qadr] = (1.0 - alpha) * q_cur_b + alpha * ik_up.q
            mujoco.mj_kinematics(self.env.model, d_sc)
            _, det_b, *_ = self.ik.clearance_breakdown(
                d_sc, arm_b, allow_tank_contact=True
            )
            min_d_torso = min(min_d_torso, float(det_b["d_torso"]))
        if min_d_torso >= 0.018:
            self.brace.release(step_cb, hold_other_arm_q=hold_other_arm_q)
            return
        _, _, u_left, _ = self._get_base_frame()
        side_out = -u_left if arm_b == "R" else u_left
        open_b = float(self.env.read_gripper_open_frac()[0 if arm_b == "L" else 1])
        p_out = p_site + 0.055 * self.brace.normal + 0.08 * side_out
        _move_cartesian_guarded(
            self.env,
            self.ik,
            arm_b,
            p_out,
            None,
            self.brace.site_kind,
            open_b,
            SkillPhase.RETREAT,
            step_cb,
            max_speed_mps=0.22,
            pos_tol_m=0.018,
            rot_tol_rad=0.35,
            max_steps=18,
            allow_tank_contact=True,
            safe_margin=0.028,
            hold_other_arm_q=hold_other_arm_q,
            q_init=q_cur_b,
        )
        self.brace.active = False
        self.brace._contact_q = None
        self.brace._wrist_lock_q = None
        self.brace._anchor_local_3 = None
        self.brace._tank_xy0 = None
        self.brace._snap_shed_rem = 0
        self.brace._snap_shed_cur_n = 0.0
        if hasattr(self.env, "set_active_front_press"):
            self.env.set_active_front_press(None)

    def _max_pos_y_flap_z(self) -> float:
        """Return live maximum world Z height of ``pos_y`` deformable flash vertices."""
        verts = self.env.task.flex_vertices_world("pos_y")
        if verts.size == 0:
            return float(self.env.station_spec.table_height_m) + 0.18
        return float(np.max(verts[:, 2]))

    def _hold_brace_live(
        self,
        *,
        peel_arm: str | None = None,
        target_force_n: float | None = None,
    ) -> float:
        """Step unified ``CoupledImpedanceBrace`` with live weld count & peel force FF."""
        if not self.brace.active:
            return 0.0
        # Relax world-frame tank drift anchor once pad slip exceeds threshold so normal
        # clamp/peel loads keep full anti-slip stiffness while large low-friction shifts
        # never drag the bevel pad outside short_X_B / short_X_A hard boss zones.
        relax_thr = (
            0.010 if self.env.station_spec.kind == StationKind.FRONT_90CM else 0.014
        )
        if (
            self.brace._tank_xy0 is not None
            and float(getattr(self.brace, "_last_err_pad_tan_norm", 0.0)) > relax_thr
        ):
            p_tk_live = self.env.data.xpos[self.env.task.tank_body]
            self.brace._tank_xy0 = self.brace._tank_xy0 + 0.30 * (
                p_tk_live[:2] - self.brace._tank_xy0
            )

        seam = self.env.get_seam_state("pos_y")
        active_welds = int(seam["intact"])
        eff_target = target_force_n
        neg_y_absent = bool(self._neg_y_absent)
        if active_welds == 0:
            # All 21/21 seams detached: hold gentle crown contact (18 N) during carry-out
            # and release so strip drop/rebound never spikes peak_brace_force > 52 N.
            eff_target = 18.0 if eff_target is None else min(float(eff_target), 18.0)

        f_peel_w: np.ndarray | None = None
        f_peel_mag = 0.0
        if peel_arm is not None:
            f_peel_w, _ = _ext_wrench_world(self.env, peel_arm)
            f_peel_mag = float(np.linalg.norm(f_peel_w))
            if self.brace.arm == "L" and peel_arm == "R" and active_welds > 0:
                # Upward (+Z) R peel load on the +Y overhang directly cancels L's cantilever
                # tipping torque on short_X_B, safely unlocking extra anti-slip normal preload.
                # Keep snap_shed disabled on flat Stage-1 L when neg_y counterweight is present;
                # without neg_y, cap idle force at 13.5 N and decay immediately when f_up_r drops.
                self.brace.snap_shed_n = 0.0
                self.brace.snap_shed_ticks = 0
                f_up_r = max(0.0, float(f_peel_w[2]))
                base_f = (
                    float(eff_target)
                    if eff_target is not None
                    else float(self.brace.target_force_n)
                )
                if neg_y_absent:
                    if self.env.station_spec.kind == StationKind.FRONT_90CM and (
                        active_welds < 21 or f_up_r >= 12.0
                    ):
                        self.brace.snap_shed_n = 7.0
                        self.brace.snap_shed_ticks = 4
                    base_f = min(base_f, 15.8)
                    max_s1_f = (
                        27.5
                        if self.env.station_spec.kind == StationKind.FRONT_90CM
                        else 30.0
                    )
                    eff_target = (
                        min(max_s1_f, base_f + 0.55 * f_up_r) if f_up_r > 2.0 else 15.8
                    )
                    cmd_cap = float(eff_target) + 1.0
                    if float(self.brace._force_cmd_n) > cmd_cap:
                        self.brace._force_cmd_n = cmd_cap
                else:
                    eff_target = min(34.0, base_f + 0.60 * f_up_r)
            elif (
                neg_y_absent
                and self.brace.arm == "R"
                and peel_arm == "L"
                and active_welds > 0
            ):
                self.brace.snap_shed_n = 12.0
                self.brace.snap_shed_ticks = 5
                f_up_l = max(0.0, float(f_peel_w[2]))
                base_f = min(
                    float(eff_target)
                    if eff_target is not None
                    else float(self.brace.target_force_n),
                    27.0,
                )
                max_s2_f = (
                    28.0
                    if (
                        self.env.station_spec.kind == StationKind.FRONT_90CM
                        and active_welds <= 2
                    )
                    else 35.0
                )
                eff_target = min(max_s2_f, base_f + 0.50 * f_up_l)
            else:
                self.brace.snap_shed_n = 12.0
                self.brace.snap_shed_ticks = 5
        elif neg_y_absent and self.brace.arm == "L":
            # Idle Stage-1 L on cantilevered short_X_B without neg_y counterweight: hold
            # 15.8 N (well below ~18.5 N tipping limit, 0.01 deg static tilt) so R clamp
            # never shoves the tank forward, decaying immediately after upward R peel ends.
            eff_target = 15.8
            if float(self.brace._force_cmd_n) > 15.8:
                self.brace._force_cmd_n = 15.8

        # Live tilt-shedding guard on lighter tank (neg_y_removed): block hold_step()'s
        # destabilizing +4.5 N tilt boost and shed brace force proportionally above 0.55 deg.
        # On Stage-2 inboard short_X_A (target > 18 N), keep R stabilizing the tank whenever
        # L is actively pulling upward (>= 12 N) so shedding R never lets L tip the tank.
        if neg_y_absent:
            _, _, _, tilt_now = self.env.get_tank_pose_se2()
            r_holding_up_peel = (
                self.brace.arm == "R"
                and float(self.brace.target_force_n) > 18.0
                and active_welds >= 4
                and peel_arm == "L"
                and f_peel_w is not None
                and float(f_peel_w[2]) >= 12.0
            )
            if float(tilt_now) > 0.55 and not r_holding_up_peel:
                self.brace._snap_shed_rem = max(int(self.brace._snap_shed_rem), 2)
                if self.brace.arm == "L":
                    shed_cap = max(10.0, 15.0 - 6.0 * (float(tilt_now) - 0.55))
                else:
                    shed_cap = max(16.0, 27.0 - 10.0 * (float(tilt_now) - 0.55))
                ref_f = (
                    float(eff_target)
                    if eff_target is not None
                    else float(self.brace.target_force_n)
                )
                self.brace._snap_shed_cur_n = max(
                    float(self.brace._snap_shed_cur_n), max(0.0, ref_f - shed_cap)
                )
                self.brace._force_cmd_n = min(float(self.brace._force_cmd_n), shed_cap)
                if float(tilt_now) > 0.90:
                    self.brace._contact_q = self.env.get_arm_qpos(self.brace.arm).copy()

        is_90cm_b = self.env.station_spec.kind == StationKind.FRONT_90CM
        f_brace_live_mag = 0.0
        tfn_brace_live = 0.0
        r_in_soft_zone = False
        if is_90cm_b:
            f_bw, _ = _ext_wrench_world(self.env, self.brace.arm)
            f_brace_live_mag = float(np.linalg.norm(f_bw))
            tfn_brace_live = float(
                getattr(self.env.task, "_filtered_tank_fn", {}).get(self.brace.arm, 0.0)
            )
            r_in_soft_zone = bool(
                self.brace.arm == "R" and self._r_brace_in_soft_zone()
            )
            if r_in_soft_zone:
                # Never drive R back downward into the soft shell (prevents soft-zone
                # pogo-sticking that drags hz_ratio below 0.95); lift to ~0 N and hold.
                q_b_live = self.env.get_arm_qpos(self.brace.arm).copy()
                if max(f_brace_live_mag, tfn_brace_live) > 0.5:
                    q_rel = self.ik.step_differential_ik(
                        self.brace.arm,
                        0.08 * self.brace.normal,
                        np.zeros(3, dtype=np.float64),
                        site_kind=self.brace.site_kind,
                        dt=0.02,
                        max_dq_rad=0.018,
                        check_clearance=False,
                        allow_tank_contact=True,
                        q_cur=q_b_live,
                        rot_weight=0.0,
                    )
                else:
                    q_rel = q_b_live
                self.brace._contact_q = q_rel.copy()
                self.brace.q_cmd = q_rel.copy()
                self.brace._force_cmd_n = 0.0
                self.env.command_arm(self.brace.arm, q_rel, hold_contact=True)
                self.env.command_gripper(self.brace.arm, self.brace.grip_open_frac)
                return tfn_brace_live
            if (
                tfn_brace_live < 2.5
                and (
                    (self.brace.arm == "R" and peel_arm == "L" and active_welds <= 3)
                    or f_brace_live_mag >= 3.0
                )
            ) or (
                tfn_brace_live < 0.5
                and self.brace.arm == "R"
                and peel_arm is None
                and active_welds <= 3
            ):
                # Hold in place on final 1-2 seam air gaps, or feather-touch gently
                # with hold_contact=True (no vel_ff) on 3-seam / regrasp / flash-masked
                # air gaps so recontact resumes bracing without > 52 N slams.
                q_b_live = self.env.get_arm_qpos(self.brace.arm).copy()
                if self.brace.arm == "R" and peel_arm == "L" and active_welds <= 2:
                    q_ft = q_b_live
                    f_cap_ft = 0.0
                else:
                    dof_b = self.env.arm_dof_idx[self.brace.arm]
                    kp_b = (
                        self.env.get_arm_effective_kp(self.brace.arm)
                        if hasattr(self.env, "get_arm_effective_kp")
                        else self.env.get_arm_mit_kp(self.brace.arm)
                    )
                    site_b = self.brace._active_site_id(self.brace.arm)
                    mujoco.mj_jacSite(
                        self.env.model,
                        self.env.data,
                        self.brace._jacp_buf,
                        self.brace._jacr_buf,
                        site_b,
                    )
                    Jp_b = self.brace._jacp_buf[:, dof_b]
                    dq_ft = np.clip(
                        (Jp_b.T @ (-5.0 * self.brace.normal)) / kp_b, -0.02, 0.02
                    )
                    q_ft = q_b_live + dq_ft
                    f_cap_ft = 5.0
                self.brace._contact_q = q_b_live.copy()
                self.brace.q_cmd = q_ft.copy()
                self.brace._force_cmd_n = min(float(self.brace._force_cmd_n), f_cap_ft)
                self.env.command_arm(self.brace.arm, q_ft, hold_contact=True)
                self.env.command_gripper(self.brace.arm, self.brace.grip_open_frac)
                return tfn_brace_live
            if max(f_brace_live_mag, tfn_brace_live) > 35.5:
                eff_target = 10.0
                self.brace._force_cmd_n = min(float(self.brace._force_cmd_n), 10.0)
                self.brace._contact_q = self.env.get_arm_qpos(self.brace.arm).copy()
                self.brace._snap_shed_rem = max(int(self.brace._snap_shed_rem), 3)

        if f_peel_w is not None:
            f_peel_ff = f_peel_w
            # On FRONT_90CM, suppress the tangential FF component that pushes the bracing
            # bevel further away from its hard-boss anchor (short_X_B / short_X_A) once slip > 8 mm.
            if (
                is_90cm_b
                and self.brace._anchor_local_3 is not None
                and self.brace._normal_local_3 is not None
            ):
                p_tk_f = self.env.data.xpos[self.env.task.tank_body]
                R_tk_f = self.env.task.tank_rotmat()
                n_live_f = _normalize(
                    R_tk_f @ self.brace._normal_local_3, self.brace.normal
                )
                p_anc_f = p_tk_f + R_tk_f @ self.brace._anchor_local_3
                site_f = self.brace._active_site_id(self.brace.arm)
                p_site_f, _ = self.env.get_site_pose(site_f)
                err_f = p_anc_f - p_site_f
                err_tan_f = err_f - float(np.dot(err_f, n_live_f)) * n_live_f
                err_n_f = float(np.linalg.norm(err_tan_f))
                if err_n_f > 0.008:
                    fp_tan_f = f_peel_w - float(np.dot(f_peel_w, n_live_f)) * n_live_f
                    op_tan_f = -fp_tan_f
                    dot_op_f = float(np.dot(err_tan_f, op_tan_f))
                    if dot_op_f < 0.0:
                        u_err_f = err_tan_f / err_n_f
                        sup_a = float(np.clip((err_n_f - 0.008) / 0.006, 0.0, 1.0))
                        fp_bad = float(np.dot(fp_tan_f, u_err_f)) * u_err_f
                        f_peel_ff = f_peel_w - sup_a * fp_bad
            fn_out = self.brace.hold_step(
                target_force_n=eff_target,
                active_welds=active_welds,
                peel_force_n=f_peel_mag,
                oppose_dir_xy=-f_peel_ff[:2],
                peel_force_vec_world=f_peel_ff,
            )
        else:
            fn_out = self.brace.hold_step(
                target_force_n=eff_target,
                active_welds=active_welds,
            )
        if is_90cm_b and max(f_brace_live_mag, tfn_brace_live, float(fn_out)) > 37.5:
            # Active upward admittance relief well below the 52 N peak brace ceiling
            # so tank rebound or low-friction slip shocks never breach peak_brace_force.
            q_b_live = self.env.get_arm_qpos(self.brace.arm).copy()
            over_n = max(f_brace_live_mag, tfn_brace_live, float(fn_out)) - 37.5
            lift_vel = min(0.34, 0.14 + 0.018 * over_n) * self.brace.normal
            q_rel = self.ik.step_differential_ik(
                self.brace.arm,
                lift_vel,
                np.zeros(3, dtype=np.float64),
                site_kind=self.brace.site_kind,
                dt=0.02,
                max_dq_rad=0.032,
                check_clearance=False,
                allow_tank_contact=True,
                q_cur=q_b_live,
                rot_weight=0.0,
            )
            self.brace._contact_q = q_rel.copy()
            self.brace.q_cmd = q_rel.copy()
            self.brace._force_cmd_n = min(float(self.brace._force_cmd_n), 10.0)
            self.env.command_arm(self.brace.arm, q_rel, hold_contact=True)
            self.env.command_gripper(self.brace.arm, self.brace.grip_open_frac)
        elif (
            r_in_soft_zone
            and max(f_brace_live_mag, tfn_brace_live, float(fn_out)) > 4.0
        ):
            # Relieve soft-zone normal load immediately if CW tank yaw drags R off short_X_A.
            q_b_live = self.env.get_arm_qpos(self.brace.arm).copy()
            q_rel = self.ik.step_differential_ik(
                self.brace.arm,
                0.08 * self.brace.normal,
                np.zeros(3, dtype=np.float64),
                site_kind=self.brace.site_kind,
                dt=0.02,
                max_dq_rad=0.018,
                check_clearance=False,
                allow_tank_contact=True,
                q_cur=q_b_live,
                rot_weight=0.0,
            )
            self.brace._contact_q = q_rel.copy()
            self.brace.q_cmd = q_rel.copy()
            self.brace._force_cmd_n = min(float(self.brace._force_cmd_n), 1.0)
            self.env.command_arm(self.brace.arm, q_rel, hold_contact=True)
            self.env.command_gripper(self.brace.arm, self.brace.grip_open_frac)
        return fn_out

    def _hand_flex_clearance(
        self, d: mujoco.MjData, arm: str, verts: np.ndarray
    ) -> float:
        """Minimum distance from ANY geom on ``arm`` (incl. open jaws) to ``pos_y`` flex vertices."""
        if verts.size == 0:
            return 1.0
        geoms_a = self.ik.arm_all_geoms[arm]
        r_a = self.ik._r_arm_all[arm]
        pos_a = d.geom_xpos[geoms_a]
        diff = pos_a[:, None, :] - verts[None, :, :]
        cdist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        return float(np.min(np.min(cdist, axis=1) - (r_a + 0.006)))

    def _transit_arm_high_air(
        self,
        arm: str,
        p_hover: np.ndarray,
        rot_hover: np.ndarray,
        site_kind: str,
        open_frac: float,
        phase: SkillPhase,
        step_cb: Callable[[SkillPhase], None],
        *,
        brace_hold_cb: Callable[[], Any] | None = None,
        hold_other_arm_q: np.ndarray | None = None,
        q_hover_target: np.ndarray | None = None,
        enforce_high_z: bool = True,
    ) -> np.ndarray:
        """Move ``arm`` via IK-solved collision-verified waypoints clearing tank, flap, conveyor, and self.

        Scores full interpolated joint paths against environment, ALL arm-vs-flex vertices
        (including open jaws so transit never plows the flash!), conveyor rails, and intra-arm
        self-collision in BOTH ``MIT_PHASE4`` and ``POSITION_FF``.
        """
        base_pos, u_fwd, u_left, _ = self._get_base_frame()
        th = float(self.env.station_spec.table_height_m)
        flap_z = self._max_pos_y_flap_z()
        verts_fl = np.asarray(
            self.env.task.flex_vertices_world("pos_y"), dtype=np.float64
        )[::2]
        q_start = self.env.get_arm_qpos(arm).copy()

        p_hov_safe = np.asarray(p_hover, dtype=np.float64).copy()
        if enforce_high_z:
            p_hov_safe[2] = max(float(p_hov_safe[2]), flap_z + 0.14, th + 0.42)

        if q_hover_target is not None:
            q_hov = np.asarray(q_hover_target, dtype=np.float64).copy()
        else:
            q_seed = self.ik._best_wrist_seed(
                arm, rot_hover, site_kind, use_scratch_qpos=False
            )
            ik_hov = self.ik.solve_arm_ik(
                arm,
                p_hov_safe,
                rot_hover,
                site_kind=site_kind,
                q_init=q_seed,
                rot_weight=0.38,
                max_iters=36,
                pos_tol_m=0.006,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.018,
                allow_reseed=True,
                avoid_flex_sides=("pos_y",),
            )
            q_hov = ik_hov.q.copy()

        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx[arm]

        # Hard destination clearance guard: never launch a fast joint-space transit into a
        # deep rigid-obstacle penetration (e.g. unreachable far-right regrasp behind hull).
        d_sc.qpos[:] = self.env.data.qpos
        d_sc.qpos[qadr] = q_hov
        mujoco.mj_kinematics(self.env.model, d_sc)
        c_hov_env = float(self.ik.min_clearance(d_sc, arm, allow_tank_contact=False))
        if c_hov_env < -0.005:
            return q_start.copy()

        def _score_waypoints(wps: list[np.ndarray]) -> float:
            mc = 1.0
            prev = q_start
            for wp in wps:
                for a in np.linspace(0.08, 1.0, 16):
                    d_sc.qpos[:] = self.env.data.qpos
                    d_sc.qpos[qadr] = prev + (wp - prev) * float(a)
                    mujoco.mj_kinematics(self.env.model, d_sc)
                    c_env, det_e, *_ = self.ik.clearance_breakdown(
                        d_sc,
                        arm,
                        allow_tank_contact=False,
                        avoid_flex_sides=("pos_y",),
                    )
                    # Penalize dipping near table_top during fast joint-space transits so
                    # MIT dynamic lag/overshoot never grazes table_top!
                    c_tbl_eff = float(det_e["d_table"]) - 0.022
                    c_self = self._self_min_clearance(d_sc, arm) - (
                        0.010
                        if self.env.station_spec.kind == StationKind.FRONT_90CM
                        else 0.0
                    )
                    c_flex = self._hand_flex_clearance(d_sc, arm, verts_fl)
                    c_head_eff = self._head_min_clearance(d_sc, arm) - 0.035
                    if enforce_high_z:
                        c_met_eff = float(det_e["d_tank_metal"]) - 0.012
                        c = min(
                            float(c_env),
                            c_tbl_eff,
                            c_met_eff,
                            c_self,
                            c_head_eff,
                            c_flex,
                        )
                    else:
                        c = min(float(c_env), c_tbl_eff, c_self, c_head_eff, c_flex)
                    if c < mc:
                        mc = c
                prev = wp
            return mc

        best_wps: list[np.ndarray] = [q_hov]
        best_clr = _score_waypoints(best_wps)
        c_direct = best_clr

        if best_clr < 0.040 or abs(float(q_hov[4] - q_start[4])) > 0.85:
            side_sign = 1.0 if arm == "L" else -1.0
            if enforce_high_z:
                # Evaluate routing via high-wide open-air ready posture (avoids head/torso
                # branch-flip sweeps such as corner_01/sobol_05 <-> head_pitch_link).
                q_ready_hub = np.array(
                    [
                        2.15 * side_sign,
                        -1.40,
                        0.54 * side_sign,
                        -1.05,
                        -2.60 * side_sign,
                        -0.42 * side_sign,
                        -1.05,
                    ],
                    dtype=np.float64,
                )
                q_fold_out = q_start.copy()
                q_fold_out[0] = 2.15 * side_sign
                q_fold_out[1] = -1.40
                q_fold_out[2] = 0.54 * side_sign
                for cand_rdy in (
                    [q_ready_hub, q_hov],
                    [q_fold_out, q_ready_hub, q_hov],
                ):
                    c_rdy = _score_waypoints(cand_rdy)
                    if c_rdy > best_clr:
                        best_clr = c_rdy
                        best_wps = cand_rdy
            z_sky = max(float(p_hov_safe[2]) + 0.06, flap_z + 0.16, th + 0.46)
            if enforce_high_z:
                hub_cands = (
                    (0.42, 0.24 * side_sign, z_sky),
                    (0.46, 0.28 * side_sign, z_sky),
                    (0.48, 0.36 * side_sign, z_sky + 0.04),
                    (0.36, 0.38 * side_sign, z_sky + 0.04),
                    (0.36, 0.20 * side_sign, z_sky + 0.03),
                    (0.38, 0.34 * side_sign, th + 0.42),
                )
            else:
                # For clamp side-entry, route around the outside-front of the tank & flash
                # (well clear of hull_5, flex vertices, table, and conveyor) before p_pre_high!
                hub_cands = (
                    (0.36, 0.42 * side_sign, th + 0.28),
                    (0.32, 0.40 * side_sign, th + 0.30),
                    (0.38, 0.38 * side_sign, th + 0.32),
                    (0.34, 0.34 * side_sign, th + 0.36),
                    (0.42, 0.24 * side_sign, z_sky),
                )
            for f_off, l_off, z_h in hub_cands:
                p_hub = base_pos + f_off * u_fwd + l_off * u_left
                p_hub[2] = z_h
                ik_hub = self.ik.solve_arm_ik(
                    arm,
                    p_hub,
                    rot_hover,
                    site_kind=site_kind,
                    q_init=q_hov,
                    rot_weight=0.28,
                    max_iters=28,
                    pos_tol_m=0.015,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.020,
                    allow_reseed=True,
                    avoid_flex_sides=("pos_y",),
                )
                if ik_hub.min_clearance_m < 0.012:
                    continue
                c_path = _score_waypoints([ik_hub.q, q_hov])
                if c_path > best_clr:
                    best_clr = c_path
                    best_wps = [ik_hub.q, q_hov]
                if best_clr >= 0.030:
                    break
            if enforce_high_z and best_clr < 0.014:
                # 2-stage outward-high wrist-branch unwrap (36-42 cm outward from head_pitch_link,
                # z >= th + 0.50 m above tank): lift in q_start branch, unwrap wrist in open air,
                # then glide to q_hov — avoids both tank sweeps and head_pitch_link clips!
                for f_u, l_u, z_u in (
                    (0.42, 0.38 * side_sign, max(z_sky + 0.04, th + 0.50)),
                    (0.46, 0.40 * side_sign, max(z_sky + 0.02, th + 0.48)),
                    (0.38, 0.34 * side_sign, max(z_sky + 0.06, th + 0.52)),
                ):
                    p_u = base_pos + f_u * u_fwd + l_u * u_left
                    p_u[2] = z_u
                    q_u_pos = self.ik.solve_arm_ik(
                        arm,
                        p_u,
                        None,
                        site_kind="tcp",
                        q_init=q_start,
                        max_iters=20,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.020,
                    ).q
                    qa = q_u_pos.copy()
                    qa[4:] = q_start[4:]
                    qb = q_u_pos.copy()
                    qb[4:] = q_hov[4:]
                    for cand_u in ([qa, qb, q_hov], [qb, q_hov]):
                        c_u = _score_waypoints(cand_u)
                        if c_u > best_clr:
                            best_clr = c_u
                            best_wps = cand_u
                    if best_clr >= 0.014:
                        break

        q_arm = q_start.copy()
        other = "R" if arm == "L" else "L"
        if enforce_high_z and arm == "R" and c_direct < 0.020 and best_clr >= 0.006:
            # Execute our exact 16-sample self+env+flex-verified quintic spline directly
            # so _safe_move_joint_guarded's internal detour never overrides it into head_pitch_link.
            for wp in best_wps:
                qs = q_arm.copy()
                delta = wp - qs
                n_st = max(
                    12,
                    int(math.ceil(float(np.max(np.abs(delta))) / (0.055 * 0.85))),
                )
                for k in range(1, n_st + 1):
                    t = k / float(n_st)
                    q5 = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
                    qk = qs + delta * q5
                    self.env.command_arm(arm, qk)
                    self.env.command_gripper(arm, open_frac)
                    if brace_hold_cb is not None:
                        brace_hold_cb()
                    elif hold_other_arm_q is not None:
                        self.env.command_arm(other, hold_other_arm_q)
                    step_cb(phase)
                    q_arm = qk
            q_tgt = best_wps[-1]
            for k_set in range(16):
                self.env.command_arm(arm, q_tgt)
                self.env.command_gripper(arm, open_frac)
                if brace_hold_cb is not None:
                    brace_hold_cb()
                elif hold_other_arm_q is not None:
                    self.env.command_arm(other, hold_other_arm_q)
                step_cb(phase)
                if (
                    k_set >= 4
                    and float(np.max(np.abs(self.env.get_arm_qpos(arm) - q_tgt)))
                    < 0.020
                ):
                    break
            return q_tgt
        for wp in best_wps:
            q_arm = _safe_move_joint_guarded(
                self.env,
                self.ik,
                arm,
                wp,
                open_frac,
                phase,
                step_cb,
                max_step_rad=0.055,
                allow_tank_contact=False,
                avoid_flash_zone=enforce_high_z,
                brace_hold_cb=brace_hold_cb,
                hold_other_arm_q=hold_other_arm_q,
            )
        return q_arm

    def _untuck_short_flash_ready(
        self,
        step_cb: Callable[[SkillPhase], None],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Unfold both arms to a high, wide, flash-free ready pose (z >= th + 0.34 m).

        Avoids lowering ``R`` into ``UPRIGHT_ERGO_SEED["R"]`` where ``R_jaw1`` can
        clip ``pos_y`` ``cols 0..3`` on rightward/rotated tank poses.
        """
        verts_fl = self.env.task.flex_vertices_world("pos_y")[::2]
        d_sc = self.ik._scratch
        q_cur = {s: self.env.get_arm_qpos(s).copy() for s in ("L", "R")}
        # High-wide ready joint target matching DATA_COLLECT_POSE_LEFT wrist branch
        # (only ~0.10 rad from spawn -> zero branch jump, > 160 mm clear of pos_y flash!).
        q_hi_target = {
            "L": np.array(
                [2.15, -1.40, 0.54, -1.05, -2.60, -0.42, -1.05], dtype=np.float64
            ),
            "R": np.array(
                [-2.15, -1.40, -0.54, -1.05, 2.60, 0.42, -1.05], dtype=np.float64
            ),
        }
        q_tgt: dict[str, np.ndarray] = {}
        th = float(self.env.station_spec.table_height_m)
        flap_z = self._max_pos_y_flap_z()

        def _linear_seg_ok(arm_s: str, q_from: np.ndarray, q_to: np.ndarray) -> bool:
            for a in (0.25, 0.50, 0.75, 1.0):
                d_sc.qpos[:] = self.env.data.qpos
                d_sc.qpos[self.ik.arm_qpos_idx[arm_s]] = q_from + (q_to - q_from) * a
                mujoco.mj_kinematics(self.env.model, d_sc)
                c_env = float(
                    self.ik.min_clearance(d_sc, arm_s, allow_tank_contact=False)
                )
                c_fl = self._hand_flex_clearance(d_sc, arm_s, verts_fl)
                c_sf = self._self_min_clearance(d_sc, arm_s)
                if min(c_env, c_fl, c_sf) < 0.035:
                    return False
            return True

        for s in ("L", "R"):
            lo, hi = self.ik.arm_limits[s]
            cand = np.clip(q_hi_target[s], lo, hi)
            if _linear_seg_ok(s, q_cur[s], cand):
                q_tgt[s] = cand
                continue
            # Fallback: lift vertically into high open air before sweeping to ready pose
            # so a low post-alignment arm posture is never silently left near the flash.
            other_s = "R" if s == "L" else "L"
            p_now, r_now = self.env.get_site_pose(self.env.tcp_site_id[s])
            z_safe = max(float(p_now[2]) + 0.22, flap_z + 0.16, th + 0.44)
            p_up = np.array(
                [float(p_now[0]), float(p_now[1]), z_safe], dtype=np.float64
            )
            q_lifted = _move_cartesian_guarded(
                self.env,
                self.ik,
                s,
                p_up,
                r_now,
                "tcp",
                1.0,
                SkillPhase.APPROACH,
                step_cb,
                max_speed_mps=0.22,
                pos_tol_m=0.020,
                rot_tol_rad=0.35,
                max_steps=45,
                allow_tank_contact=False,
                safe_margin=0.018,
                hold_other_arm_q=self.env.get_arm_qpos(other_s).copy(),
                q_init=q_cur[s],
                avoid_flex_sides=("pos_y",),
            )
            q_cur[s] = q_lifted.copy()
            q_tgt[s] = cand if _linear_seg_ok(s, q_cur[s], cand) else q_cur[s].copy()

        max_diff = max(
            float(np.max(np.abs(q_tgt["L"] - q_cur["L"]))),
            float(np.max(np.abs(q_tgt["R"] - q_cur["R"]))),
        )
        n_steps = max(4, int(math.ceil(max_diff / 0.040)))
        for k in range(1, n_steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * k / n_steps))
            for s in ("L", "R"):
                self.env.command_arm(s, q_cur[s] + (q_tgt[s] - q_cur[s]) * alpha)
                self.env.command_gripper(s, 1.0)
            step_cb(SkillPhase.APPROACH)
        for _ in range(3):
            for s in ("L", "R"):
                self.env.command_arm(s, q_tgt[s])
                self.env.command_gripper(s, 1.0)
            step_cb(SkillPhase.APPROACH)
        return q_tgt["L"].copy(), q_tgt["R"].copy()

    def _cam_up_forehand_rot(
        self,
        arm: str,
        toe_deg: float,
        pitch_deg: float,
        cam_up_deg: float,
    ) -> np.ndarray:
        """Mirror-symmetric outward-C2b tangential forehand pinch with D405 camera tilted skyward.

        Tilting ``+X_tcp`` (D405 camera) ``+20..+35 deg`` upward into open air swings
        ``side_palm_pad_col`` sideways well above ``table_top`` and angles the upper jaw
        away from the tank belly while keeping ``camera_flash_peak_n == 0.0 N``.
        """
        _, u_fwd, u_left, _ = self._get_base_frame()
        u_right = -u_left
        n_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        t_r = math.radians(toe_deg)
        p_r = math.radians(pitch_deg)
        c_r = math.radians(cam_up_deg)
        if arm == "L":
            # L toes inward toward +u_right, camera outward-left tilted UP
            h_dir = math.cos(t_r) * u_fwd + math.sin(t_r) * u_right
            z_dir = math.cos(p_r) * h_dir - math.sin(p_r) * n_up
            z_ax = _normalize(z_dir, u_fwd)
            x_lat = math.cos(t_r) * u_left + math.sin(t_r) * u_fwd
            x_hint = math.cos(c_r) * x_lat + math.sin(c_r) * n_up
            x_ax = _normalize(x_hint - float(np.dot(x_hint, z_ax)) * z_ax, u_left)
            y_ax = _normalize(np.cross(z_ax, x_ax), n_up)
        else:
            # R mirror: toes inward toward +u_left, camera outward-right tilted UP
            h_dir = math.cos(t_r) * u_fwd + math.sin(t_r) * u_left
            z_dir = math.cos(p_r) * h_dir - math.sin(p_r) * n_up
            z_ax = _normalize(z_dir, u_fwd)
            x_lat = math.cos(t_r) * u_right + math.sin(t_r) * u_fwd
            x_hint = math.cos(c_r) * x_lat + math.sin(c_r) * n_up
            x_ax = _normalize(x_hint - float(np.dot(x_hint, z_ax)) * z_ax, u_right)
            y_ax = _normalize(np.cross(z_ax, x_ax), -n_up)
        x_ax = _normalize(np.cross(y_ax, z_ax), x_ax)
        return np.column_stack([x_ax, y_ax, z_ax])

    def _stage2_brace_xy_cands(self) -> tuple[tuple[float, float], ...]:
        """Return Stage-2 R-brace local XY candidates inside ``short_X_A``."""
        if self.env.station_spec.kind == StationKind.FRONT_90CM:
            return (
                (0.102, 0.260),
                (0.106, 0.260),
                (0.098, 0.260),
                (0.110, 0.260),
                (0.104, 0.264),
                (0.108, 0.256),
                (0.112, 0.268),
            )
        return self.cfg.stage2_brace_cands_xy

    def _r_brace_in_soft_zone(self, inset_m: float = 0.0) -> bool:
        """Return True if active Stage-2 R brace touches tank outside (inset) hard zones."""
        if not (self.brace.active and self.brace.arm == "R"):
            return False
        p_r_tcp, r_r_tcp = self.env.get_site_pose(self.env.tcp_site_id["R"])
        p_bev_w = p_r_tcp + r_r_tcp @ SILICONE_BEVEL_OFFSET_IN_TCP
        p_tk = self.env.data.xpos[self.env.task.tank_body].copy()
        R_tk = self.env.task.tank_rotmat().copy()
        p_bev_loc = R_tk.T @ (p_bev_w - p_tk)
        if not is_point_in_tank_hard_zone(
            float(p_bev_loc[0]), float(p_bev_loc[1]), margin_m=-float(inset_m)
        ):
            return True
        m_rc, d_rc = self.env.model, self.env.data
        for ci in range(d_rc.ncon):
            c = d_rc.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 < 0 or g2 < 0:
                continue
            n1 = m_rc.geom(g1).name or ""
            n2 = m_rc.geom(g2).name or ""
            if ("R_" in n1 and "tank" in n2) or ("R_" in n2 and "tank" in n1):
                pl = R_tk.T @ (c.pos - p_tk)
                if float(pl[2]) > 0.14 and not is_point_in_tank_hard_zone(
                    float(pl[0]), float(pl[1]), margin_m=0.0
                ):
                    return True
        return False

    def _recenter_stage2_r_brace(
        self,
        q_l_hold: np.ndarray,
        brace_target_n: float,
        step_cb: Callable[[SkillPhase], None],
        *,
        already_lifted: bool = False,
        inset_m: float = 0.0,
    ) -> None:
        """Gently hop-and-recenter Stage-2 R bevel onto a live hard boss during regrasp.

        Called only while ``L`` is safely parked high in open air and the tank is unloaded,
        eliminating prolonged soft-zone drift after CW tank yaw without full engage slams.
        """
        if not (self.brace.active and self.brace.arm == "R"):
            return
        if (not already_lifted) and (not self._r_brace_in_soft_zone(inset_m=inset_m)):
            return
        p_r_tcp, r_r_tcp = self.env.get_site_pose(self.env.tcp_site_id["R"])
        R_tk = self.env.task.tank_rotmat().copy()

        _, u_fwd, u_left, _ = self._get_base_frame()
        tk_fwd = _normalize(
            np.array([-float(R_tk[0, 1]), -float(R_tk[1, 1]), 0.0], dtype=np.float64),
            u_fwd,
        )
        tk_left = _normalize(
            np.array([float(R_tk[0, 0]), float(R_tk[1, 0]), 0.0], dtype=np.float64),
            u_left,
        )
        fwd_cands = (
            _normalize(0.88 * tk_fwd + 0.47 * tk_left),
            _normalize(0.82 * tk_fwd + 0.57 * tk_left),
            _normalize(0.76 * tk_fwd + 0.65 * tk_left),
            _normalize(0.92 * tk_fwd + 0.39 * tk_left),
            _normalize(0.88 * u_fwd + 0.47 * u_left),
            _normalize(0.82 * u_fwd + 0.57 * u_left),
            _normalize(0.76 * u_fwd + 0.65 * u_left),
        )
        d_sc = self.ik._scratch
        qadr_r = self.ik.arm_qpos_idx["R"]
        g_back_r = mujoco.mj_name2id(
            self.env.model, mujoco.mjtObj.mjOBJ_GEOM, "R_jaw2_silicone_back_col"
        )
        g_ridge_r = mujoco.mj_name2id(
            self.env.model, mujoco.mjtObj.mjOBJ_GEOM, "tank_body_hull_hf_15_geom"
        )
        q_cur_r = self.env.get_arm_qpos("R").copy()

        def _search_zone(
            xy_list: tuple[tuple[float, float], ...],
            f_hints: tuple[np.ndarray, ...],
            check_ridge: bool,
            max_pos_err_m: float = 0.014,
        ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray] | None:
            cand_best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
            for xy in xy_list:
                hit = self.env.raycast_tank_surface_local(xy[0], xy[1], normal_out=True)
                if hit is None:
                    continue
                p_s, n_s = hit
                if float(n_s[2]) < 0.88:
                    continue
                for fwd_h in f_hints:
                    rot_b = self.ik.bevel_brace_orientation(
                        n_s,
                        "R",
                        forward_hint=fwd_h,
                        robot_fwd=u_fwd,
                        robot_left=u_left,
                    )
                    p_site_b = p_s - rot_b @ SILICONE_BEVEL_OFFSET_IN_TCP
                    q_sd = self.ik._best_wrist_seed(
                        "R",
                        rot_b,
                        "tcp",
                        use_scratch_qpos=False,
                        prefer_current_q=True,
                    )
                    ik_b = self.ik.solve_arm_ik(
                        "R",
                        p_site_b + 0.005 * n_s,
                        rot_b,
                        site_kind="tcp",
                        q_init=q_sd,
                        rot_weight=0.35,
                        max_iters=32,
                        pos_tol_m=0.006,
                        check_clearance=True,
                        allow_tank_contact=True,
                        safe_margin=0.010,
                        allow_reseed=True,
                    )
                    d_sc.qpos[:] = self.env.data.qpos
                    d_sc.qpos[qadr_r] = ik_b.q
                    mujoco.mj_kinematics(self.env.model, d_sc)
                    _, det_b, *_ = self.ik.clearance_breakdown(
                        d_sc, "R", allow_tank_contact=True
                    )
                    self_clr = self._self_min_clearance(d_sc, "R")
                    ridge_clr = 1.0
                    if check_ridge and g_back_r >= 0 and g_ridge_r >= 0:
                        ridge_clr = float(
                            mujoco.mj_geomDistance(
                                self.env.model,
                                d_sc,
                                g_back_r,
                                g_ridge_r,
                                0.05,
                                self._self_fromto,
                            )
                        )
                    if (
                        ik_b.pos_err_m <= max_pos_err_m
                        and ridge_clr >= -0.002
                        and self_clr >= 0.022
                        and float(det_b["d_torso"]) >= 0.022
                        and float(det_b["d_tank_non_hand"]) >= 0.008
                        and float(det_b["d_other_arm"]) >= 0.025
                    ):
                        sc = (
                            min(float(ik_b.min_clearance_m), self_clr)
                            + min(ridge_clr, 0.012)
                            - 2.0 * float(ik_b.pos_err_m)
                        )
                        if cand_best is None or sc > cand_best[0]:
                            cand_best = (sc, p_site_b, n_s, rot_b)
            return cand_best

        xy_a = self._stage2_brace_xy_cands() + (
            (0.095, 0.255),
            (0.088, 0.252),
        )
        used_short_b = False
        best = _search_zone(xy_a, fwd_cands, check_ridge=True)
        if best is None:
            # When CW tank yaw rotates short_X_A beyond R's reach, hop onto the
            # proximal hard boss short_X_B (x in [-0.196,-0.132], y in [0.386,0.446])
            # with cantilever-safe 15.8 N preload; keep natural inward wrist hints so
            # R_wrist never twists backward into R_shoulder_roll.
            xy_b = (
                (-0.168, 0.424),
                (-0.164, 0.428),
                (-0.174, 0.420),
                (-0.162, 0.418),
                (-0.166, 0.416),
                (-0.172, 0.414),
            )
            fwd_b = (
                _normalize(0.88 * u_fwd + 0.47 * u_left),
                _normalize(0.82 * u_fwd + 0.57 * u_left),
                _normalize(0.94 * u_fwd + 0.34 * u_left),
                _normalize(0.98 * u_fwd + 0.20 * u_left),
                _normalize(0.88 * tk_fwd + 0.47 * tk_left),
                _normalize(0.94 * tk_fwd + 0.34 * tk_left),
                _normalize(0.76 * tk_fwd + 0.65 * tk_left),
            )
            best = _search_zone(xy_b, fwd_b, check_ridge=False, max_pos_err_m=0.014)
            used_short_b = best is not None
        if best is None:
            if already_lifted:
                # Never drop R back down onto a soft shell if no hard boss is reachable;
                # release cleanly in high air so soft-zone force stays 0 N.
                self.brace.release(step_cb, hold_other_arm_q=q_l_hold)
            return

        _, p_site_tgt, n_tgt, rot_tgt = best
        eff_target_n = (
            min(float(brace_target_n), 15.8) if used_short_b else float(brace_target_n)
        )
        # 1. Gentle vertical hop (+75 mm) off the tank crown to clear curved ridges.
        p_up = p_r_tcp.copy()
        p_up[2] = max(float(p_r_tcp[2]) + 0.075, float(p_site_tgt[2]) + 0.075)
        q_r = _move_cartesian_guarded(
            self.env,
            self.ik,
            "R",
            p_up,
            r_r_tcp,
            "tcp",
            0.0,
            SkillPhase.REGRASP,
            step_cb,
            max_speed_mps=0.18,
            pos_tol_m=0.010,
            rot_tol_rad=0.20,
            max_steps=35,
            allow_tank_contact=True,
            safe_margin=0.012,
            hold_other_arm_q=q_l_hold,
            q_init=q_cur_r,
        )
        # 2. Fly horizontally 75 mm above the live hard-boss target (enough budget
        # for the 27 cm transit from short_X_A to short_X_B on large CW tank yaw).
        p_hov = p_site_tgt + 0.075 * n_tgt
        q_r = _move_cartesian_guarded(
            self.env,
            self.ik,
            "R",
            p_hov,
            rot_tgt,
            "tcp",
            0.0,
            SkillPhase.REGRASP,
            step_cb,
            max_speed_mps=0.26,
            pos_tol_m=0.008,
            rot_tol_rad=0.14,
            max_steps=115,
            allow_tank_contact=False,
            safe_margin=0.012,
            hold_other_arm_q=q_l_hold,
            q_init=q_r,
        )
        # 3. Feather-touch descent straight down onto p_site_tgt with hold_contact=True
        # and tangential centering so touchdown lands dead-center with zero slam!
        q_r = self.env.get_arm_qpos("R").copy()
        for _ in range(160):
            f_w_r, _ = _ext_wrench_world(self.env, "R")
            tfn_r = float(getattr(self.env.task, "_filtered_tank_fn", {}).get("R", 0.0))
            if max(float(np.linalg.norm(f_w_r)), tfn_r) >= 9.0:
                break
            p_cur_r, r_cur_r = self.env.get_site_pose(self.env.tcp_site_id["R"])
            err_tan_r = (p_site_tgt - p_cur_r) - float(
                np.dot(p_site_tgt - p_cur_r, n_tgt)
            ) * n_tgt
            v_tan_r = np.clip(2.4 * err_tan_r, -0.04, 0.04)
            err_rot_r = rotmat_to_rotvec(rot_tgt @ r_cur_r.T)
            v_dn = v_tan_r - 0.028 * n_tgt
            w_dn = np.clip(2.0 * err_rot_r, -0.8, 0.8)
            q_r = self.ik.step_differential_ik(
                "R",
                v_dn,
                w_dn,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.020,
                check_clearance=False,
                allow_tank_contact=True,
                q_cur=q_r,
                rot_weight=0.30,
            )
            self.env.command_arm("R", q_r, hold_contact=True)
            self.env.command_gripper("R", 0.0)
            self.env.command_arm("L", q_l_hold)
            self.env.command_gripper("L", 1.0)
            step_cb(SkillPhase.REGRASP)
        # 4. Settle briefly with hold_contact=True, then re-anchor ALL BimanualBrace state
        # (including q_cmd and anchor_pos so hold_step never slews back toward old short_X_A!).
        q_live_r = self.env.get_arm_qpos("R").copy()
        for _ in range(4):
            self.env.command_arm("R", q_live_r, hold_contact=True)
            self.env.command_gripper("R", 0.0)
            self.env.command_arm("L", q_l_hold)
            self.env.command_gripper("L", 1.0)
            step_cb(SkillPhase.REGRASP)
        q_live_r = self.env.get_arm_qpos("R").copy()
        p_site_live, r_site_live = self.env.get_site_pose(
            self.brace._active_site_id("R")
        )
        p_tk2 = self.env.data.xpos[self.env.task.tank_body].copy()
        R_tk2 = self.env.task.tank_rotmat().copy()
        self.brace.anchor_pos = p_site_live.copy()
        self.brace.normal = n_tgt.copy()
        self.brace.rot_target = r_site_live.copy()
        self.brace._contact_q = q_live_r.copy()
        self.brace._wrist_lock_q = q_live_r[4:7].copy()
        self.brace._anchor_local_3 = R_tk2.T @ (p_site_live - p_tk2)
        self.brace._normal_local_3 = _normalize(
            R_tk2.T @ n_tgt, np.array([0.0, 0.0, 1.0], dtype=np.float64)
        )
        self.brace._tank_xy0 = p_tk2[:2].copy()
        self.brace.q_cmd = q_live_r.copy()
        self.brace.target_force_n = eff_target_n
        self.brace._force_cmd_n = min(10.0, eff_target_n)
        self.brace._snap_shed_rem = 0
        self.brace._snap_shed_cur_n = 0.0
        self.brace._last_err_pad_tan_norm = 0.0
        for _ in range(6):
            self.env.command_arm("L", q_l_hold)
            self.env.command_gripper("L", 1.0)
            self._hold_brace_live(target_force_n=eff_target_n)
            step_cb(SkillPhase.REGRASP)
        if self._r_brace_in_soft_zone():
            # Touchdown drifted outside the hard boss (e.g., curved ridge or yawed tank):
            # lift cleanly instead of pressing the soft shell for the rest of Stage 2.
            self.brace.release(step_cb, hold_other_arm_q=q_l_hold)
            return

    def _engage_crown_brace(
        self,
        arm: str,
        xy_cands: tuple[tuple[float, float], ...],
        target_force_n: float,
        step_cb: Callable[[SkillPhase], None],
        *,
        hold_other_arm_q: np.ndarray | None = None,
        crack_pos: np.ndarray | None = None,
        peel_lip_pos: np.ndarray | None = None,
        high_air_pre_transit: bool = True,
    ) -> bool:
        """Select best raycasted collision-hull crown zone, transit high, and engage unified brace."""
        _, u_fwd, u_left, _ = self._get_base_frame()
        th = float(self.env.station_spec.table_height_m)
        other = "R" if arm == "L" else "L"
        # Use extra wrist lift (0.07 rad) on Stage-2 R inboard crown so R_wrist_pitch_link (g280)
        # stays >= 18 mm above the tank crown even on the farthest (+dx, +dy, +dyaw) corner!
        jl = (
            max(float(self.cfg.brace_jaw_lift_rad), 0.07)
            if arm == "R"
            else float(self.cfg.brace_jaw_lift_rad)
        )
        mode = str(self.cfg.brace_press_mode)
        is_bevel = mode in ("bevel_closed", "bevel_open")
        grip_tgt = 1.0 if mode in ("silicone_back", "bevel_open") else 0.0
        site_kind = "tcp" if (is_bevel or mode == "silicone_back") else "pad"
        site_offset = (
            SILICONE_BEVEL_OFFSET_IN_TCP
            if is_bevel
            else (
                _SILICONE_BACK_OFFSET_IN_TCP
                if mode == "silicone_back"
                else np.zeros(3, dtype=np.float64)
            )
        )
        # Natural cross-body forward hints so L reaching right (short_X_B) and R reaching left
        # (short_X_A) clear torso_link and the peeling arm cleanly across pose perturbations.
        if arm == "L":
            fwd_cands: tuple[np.ndarray | None, ...] = (
                _normalize(0.90 * u_fwd - 0.44 * u_left),
                _normalize(0.80 * u_fwd - 0.60 * u_left),
                _normalize(0.97 * u_fwd - 0.24 * u_left),
            )
        else:
            # Keep R_jaw2_back_col +10..14 mm clear of the x=0.045 ridge and keep R wrist
            # clear of L's Stage-2 clamp corridor while preserving <=1.1 mm reach up to tx=1.02 m.
            if self.env.station_spec.kind == StationKind.FRONT_90CM:
                fwd_cands = (
                    _normalize(0.88 * u_fwd + 0.47 * u_left),
                    _normalize(0.82 * u_fwd + 0.57 * u_left),
                    _normalize(0.92 * u_fwd + 0.39 * u_left),
                    _normalize(0.76 * u_fwd + 0.65 * u_left),
                )
            else:
                fwd_cands = (
                    _normalize(0.88 * u_fwd + 0.47 * u_left),
                    _normalize(0.82 * u_fwd + 0.57 * u_left),
                    _normalize(0.92 * u_fwd + 0.39 * u_left),
                )

        # Rank candidate tank-local crown points by live raycast + collision-free IK score.
        d_sc = self.ik._scratch
        qadr_b = self.ik.arm_qpos_idx[arm]
        ranked: list[
            tuple[
                float,
                tuple[float, float],
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray | None,
            ]
        ] = []
        for xy_idx, xy in enumerate(xy_cands):
            hit = self.env.raycast_tank_surface_local(xy[0], xy[1], normal_out=True)
            if hit is None:
                continue
            p_s, n_s = hit
            if float(n_s[2]) < 0.88:
                continue
            for fwd_idx, fwd_h in enumerate(fwd_cands):
                if is_bevel:
                    rot_b = self.ik.bevel_brace_orientation(
                        n_s,
                        arm,
                        forward_hint=fwd_h,
                        robot_fwd=u_fwd,
                        robot_left=u_left,
                    )
                elif mode == "silicone_back":
                    rot_b = self.ik.silicone_back_brace_orientation(
                        n_s,
                        arm,
                        forward_hint=fwd_h,
                        pitch_rad=-0.10,
                        robot_fwd=u_fwd,
                        robot_left=u_left,
                    )
                else:
                    rot_b = pad_brace_orientation(
                        n_s,
                        arm,
                        forward_hint=fwd_h,
                        jaw_lift_rad=jl,
                        robot_fwd=u_fwd,
                        robot_left=u_left,
                    )
                p_site_b = p_s - rot_b @ site_offset
                q_seed = self.ik._best_wrist_seed(
                    arm,
                    rot_b,
                    site_kind,
                    use_scratch_qpos=False,
                    prefer_current_q=(is_bevel or mode == "silicone_back"),
                )
                ik_b = self.ik.solve_arm_ik(
                    arm,
                    p_site_b + 0.006 * n_s,
                    rot_b,
                    site_kind=site_kind,
                    q_init=q_seed,
                    rot_weight=0.35,
                    max_iters=28,
                    pos_tol_m=0.006,
                    check_clearance=True,
                    allow_tank_contact=True,
                    safe_margin=0.010,
                    allow_reseed=True,
                )
                d_sc.qpos[:] = self.env.data.qpos
                d_sc.qpos[qadr_b] = ik_b.q
                mujoco.mj_kinematics(self.env.model, d_sc)
                _, det_b, *_ = self.ik.clearance_breakdown(
                    d_sc, arm, allow_tank_contact=True
                )
                nh_clr = float(det_b["d_tank_non_hand"])
                torso_clr = float(det_b["d_torso"])
                ridge_clr = 1.0
                if (
                    arm == "R"
                    and self.env.station_spec.kind == StationKind.FRONT_90CM
                    and is_bevel
                ):
                    g_back_r = mujoco.mj_name2id(
                        self.env.model,
                        mujoco.mjtObj.mjOBJ_GEOM,
                        "R_jaw2_silicone_back_col",
                    )
                    g_ridge_r = mujoco.mj_name2id(
                        self.env.model,
                        mujoco.mjtObj.mjOBJ_GEOM,
                        "tank_body_hull_hf_15_geom",
                    )
                    if g_back_r >= 0 and g_ridge_r >= 0:
                        ridge_clr = float(
                            mujoco.mj_geomDistance(
                                self.env.model,
                                d_sc,
                                g_back_r,
                                g_ridge_r,
                                0.05,
                                self._self_fromto,
                            )
                        )
                score = min(
                    float(ik_b.min_clearance_m), nh_clr, torso_clr
                ) - 2.0 * float(ik_b.pos_err_m)
                if ridge_clr < -0.002:
                    score -= 0.8
                if (
                    arm == "R"
                    and self.env.station_spec.kind == StationKind.FRONT_90CM
                    and xy_idx < 5
                    and fwd_idx < 3
                    and ik_b.pos_err_m <= 0.012
                    and ridge_clr >= -0.002
                ):
                    score += 0.50
                if (
                    ik_b.pos_err_m <= 0.012
                    and ik_b.min_clearance_m >= 0.008
                    and nh_clr >= 0.010
                    and torso_clr >= 0.018
                    and ridge_clr >= -0.002
                ):
                    score += 1.0
                ranked.append((score, xy, p_s, n_s, rot_b, fwd_h))
        ranked.sort(key=lambda item: item[0], reverse=True)

        if not ranked:
            return False

        # Close (or open) gripper cleanly in high open air before transit.
        arm_idx = 0 if arm == "L" else 1
        q_cur = self.env.get_arm_qpos(arm).copy()
        for _ in range(12):
            if abs(float(self.env.read_gripper_open_frac()[arm_idx]) - grip_tgt) < 0.08:
                break
            self.env.command_arm(arm, q_cur)
            self.env.command_gripper(arm, grip_tgt)
            if hold_other_arm_q is not None:
                self.env.command_arm(other, hold_other_arm_q)
            step_cb(SkillPhase.APPROACH)

        p_crack = (
            np.asarray(crack_pos, dtype=np.float64)
            if crack_pos is not None
            else ranked[0][2].copy()
        )
        for _score, xy, p_s, _n_s, rot_b, fwd_h in ranked[:2]:
            if high_air_pre_transit and not is_bevel:
                # Match BimanualBrace.engage()'s exact hover pose & wrist branch for legacy modes.
                p_hov = p_s - rot_b @ site_offset
                p_hov[2] = max(float(p_hov[2]) + 0.15, th + 0.44)
                if mode == "silicone_back":
                    ik_hov = self.brace._solve_nearest_j4_brace_ik(
                        arm, p_hov, rot_b, site_kind
                    )
                else:
                    q_seed_hov = self.ik._best_wrist_seed(
                        arm, rot_b, site_kind, use_scratch_qpos=False
                    )
                    ik_hov = self.ik.solve_arm_ik(
                        arm,
                        p_hov,
                        rot_b,
                        site_kind=site_kind,
                        q_init=q_seed_hov,
                        rot_weight=0.38,
                        max_iters=32,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.016,
                        allow_reseed=True,
                    )
                self._transit_arm_high_air(
                    arm,
                    p_hov,
                    rot_b,
                    site_kind,
                    grip_tgt,
                    SkillPhase.APPROACH,
                    step_cb,
                    hold_other_arm_q=hold_other_arm_q,
                    q_hover_target=ik_hov.q,
                    enforce_high_z=True,
                )

            ok = self.brace.engage(
                arm=arm,
                flash_side="pos_y",
                crack_pos=p_crack,
                target_force_n=target_force_n,
                step_cb=step_cb,
                hold_other_arm_q=hold_other_arm_q,
                peel_lip_pos=peel_lip_pos,
                target_local_xy=xy,
                press_mode=mode,
                jaw_lift_rad=jl,
                forward_hint=fwd_h,
            )
            # Verify live physical contact force after engage (never silently accept air hover).
            f_w, _ = _ext_wrench_world(self.env, arm)
            tfn = float(getattr(self.env.task, "_filtered_tank_fn", {}).get(arm, 0.0))
            if ok and max(float(np.linalg.norm(f_w)), tfn) >= 10.0:
                if (
                    self.env.station_spec.kind == StationKind.FRONT_90CM
                    and arm == "R"
                    and self._r_brace_in_soft_zone(inset_m=0.004)
                ):
                    self._recenter_stage2_r_brace(
                        hold_other_arm_q
                        if hold_other_arm_q is not None
                        else self.env.get_arm_qpos("L").copy(),
                        target_force_n,
                        step_cb,
                    )
                    if not self.brace.active:
                        continue
                if self._neg_y_absent and float(target_force_n) < float(
                    self.brace.target_force_n
                ):
                    self.brace.target_force_n = float(target_force_n)
                    self.brace._force_cmd_n = min(
                        float(self.brace._force_cmd_n), float(target_force_n)
                    )
                return True
            if self.brace.active:
                self.brace.release(step_cb, hold_other_arm_q=hold_other_arm_q)

        return False

    def _acquire_right_end_clamp(
        self,
        spec: EpisodeSpec,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_retries: int = 2,
        first_approach: bool = True,
    ) -> tuple[bool, np.ndarray, float]:
        """Acquire Stage-1 Right-hand outward-C2b forehand straddle clamp on pos_y."""
        arm = "R"
        flash_side = "pos_y"
        q_arm = self.env.get_arm_qpos(arm).copy()
        is_mit = self.env.control_mode == ControlMode.MIT_PHASE4
        approach_open = 0.85
        open_frac = approach_open
        dz_corr = 0.0
        extra_bite = 0.038
        pre_standoff = 0.086
        th = float(self.env.station_spec.table_height_m)
        is_90cm_r = self.env.station_spec.kind == StationKind.FRONT_90CM
        min_tcp_z = th + (0.082 if (is_90cm_r and not first_approach) else 0.092)
        min_pre_z = th + (0.090 if (is_90cm_r and not first_approach) else 0.102)

        task = self.env.task
        fmeta = task.flex_sides[flash_side]
        nu, nv = int(fmeta["nu"]), int(fmeta["nv"])
        _, u_fwd, u_left, _ = self._get_base_frame()
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx[arm]

        # Mirror-symmetric camera-up tangential pinch on col 5 (fallback col 4):
        # pitch 6-8 deg slides parallel to col 5's lip for a wide deep straddle patch!
        seam_r0 = self.env.get_seam_state(flash_side)
        active_r0 = list(seam_r0["active_cols"])
        if active_r0 and active_r0[0] >= 4:
            c0 = min(active_r0[0] + 1, nu - 3)
            col_order = (c0, min(c0 + 1, nu - 3))
        elif (not first_approach) and (0 in active_r0) and (4 not in active_r0):
            # Right-end corner col 0 remained intact after cols 2..5 popped; grasp the
            # intact corner (or still-supported col 1) rather than limp broken cols 3..4.
            col_order = (1, 0) if (1 in active_r0) else (0, 1)
        elif (not first_approach) and (0 in active_r0) and (4 in active_r0):
            col_order = (4, 5)
        else:
            col_order = (3, 4)
        angle_cands = (
            (32.0, 6.0, 20.0),
            (36.0, 8.0, 26.0),
            (28.0, 8.0, 22.0),
            (24.0, 10.0, 14.0),
        )

        for attempt in range(max_retries + 1):
            verts = task.flex_vertices_world(flash_side).reshape(nv, nu, 3)
            verts_sub = verts.reshape(-1, 3)[::2]
            if (
                (not first_approach)
                and (0 in active_r0)
                and (4 in active_r0)
                and attempt == 0
            ):
                cand_cols = (col_order[0],)
            else:
                cand_cols = (
                    (col_order[0], col_order[1])
                    if attempt == 0
                    else (col_order[min(attempt, 1)],)
                )

            best_plan: (
                tuple[
                    float,
                    int,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                ]
                | None
            ) = None
            cur_angle_cands = (
                (
                    (58.0, 6.0, 84.0),
                    (50.0, 8.0, 82.0),
                    (64.0, 6.0, 86.0),
                    *angle_cands,
                )
                if (is_90cm_r and (not first_approach) and attempt >= 1)
                else angle_cands
            )
            for c_idx, col_c in enumerate(cand_cols):
                p_lip_c = verts[nv - 1, col_c].copy()
                p_r5_c = verts[nv - 2, col_c].copy()
                for a_idx, (toe_d, pitch_d, cam_u) in enumerate(cur_angle_cands):
                    rot_c = self._cam_up_forehand_rot("R", toe_d, pitch_d, cam_u)
                    z_ax_c = rot_c[:, 2]
                    p_bite_c = 0.35 * p_lip_c + 0.65 * p_r5_c + extra_bite * z_ax_c
                    p_bite_c[2] = max(float(p_bite_c[2]) + dz_corr, min_tcp_z)
                    p_pre_c = p_lip_c - pre_standoff * z_ax_c
                    p_pre_c[2] = max(float(p_pre_c[2]) + dz_corr + 0.006, min_pre_z)

                    q_seed_c = self.ik.ergo_seed[arm] if attempt == 0 else q_arm
                    ik_bite_c = self.ik.solve_arm_ik(
                        arm,
                        p_bite_c,
                        rot_c,
                        site_kind="tcp",
                        q_init=q_seed_c,
                        rot_weight=0.38,
                        max_iters=36,
                        pos_tol_m=0.005,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.010,
                        allow_reseed=True,
                    )
                    ik_pre_c = self.ik.solve_arm_ik(
                        arm,
                        p_pre_c,
                        rot_c,
                        site_kind="tcp",
                        q_init=ik_bite_c.q,
                        rot_weight=0.38,
                        max_iters=32,
                        pos_tol_m=0.006,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.012,
                        allow_reseed=False,
                    )
                    d_sc.qpos[:] = self.env.data.qpos
                    d_sc.qpos[qadr] = ik_bite_c.q
                    mujoco.mj_kinematics(self.env.model, d_sc)
                    s_bite = self._self_min_clearance(d_sc, arm)
                    _, det_b, *_ = self.ik.clearance_breakdown(
                        d_sc, arm, allow_tank_contact=False
                    )
                    d_sc.qpos[qadr] = ik_pre_c.q
                    mujoco.mj_kinematics(self.env.model, d_sc)
                    s_pre = self._self_min_clearance(d_sc, arm)
                    f_pre = self._hand_flex_clearance(d_sc, arm, verts_sub)
                    _, det_p, *_ = self.ik.clearance_breakdown(
                        d_sc, arm, allow_tank_contact=False
                    )

                    min_tbl = min(float(det_b["d_table"]), float(det_p["d_table"]))
                    min_clr = min(
                        ik_bite_c.min_clearance_m,
                        ik_pre_c.min_clearance_m,
                        s_bite,
                        s_pre,
                        min_tbl,
                    )
                    max_err = max(ik_bite_c.pos_err_m, ik_pre_c.pos_err_m)
                    pref_bonus = 0.015 if (c_idx == 0 and a_idx == 0) else 0.0
                    score = (
                        min_clr + 0.4 * min(f_pre, 0.025) - 3.0 * max_err + pref_bonus
                    )
                    if min(s_bite, s_pre) < 0.015:
                        score -= 2.0
                    if max_err <= 0.008 and min_clr >= 0.008 and f_pre >= 0.006:
                        score += 1.0
                    if best_plan is None or score > best_plan[0]:
                        best_plan = (
                            score,
                            col_c,
                            z_ax_c,
                            rot_c,
                            p_pre_c,
                            p_bite_c,
                            ik_pre_c.q.copy(),
                        )
                    if max_err <= 0.006 and min_clr >= 0.012 and f_pre >= 0.010:
                        break
                if best_plan is not None and best_plan[0] >= 1.015:
                    break

            assert best_plan is not None
            _, col, z_ax, rot_clamp, p_pre, _, q_pre_plan = best_plan

            cur_phase = SkillPhase.APPROACH if attempt == 0 else SkillPhase.RECOVERY
            if attempt == 0:
                # Arrive 45 mm HIGH above p_pre with final wrist orientation aligned so
                # joint-space transit clears both the pos_y flash and table_top cleanly.
                p_pre_hi = p_pre.copy()
                p_pre_hi[2] = max(float(p_pre[2]) + 0.045, th + 0.170)
                ik_pre_hi = self.ik.solve_arm_ik(
                    arm,
                    p_pre_hi,
                    rot_clamp,
                    site_kind="tcp",
                    q_init=q_pre_plan,
                    rot_weight=0.38,
                    max_iters=32,
                    pos_tol_m=0.008,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.014,
                    allow_reseed=False,
                )
                q_arm = self._transit_arm_high_air(
                    arm,
                    p_pre_hi,
                    rot_clamp,
                    "tcp",
                    approach_open,
                    cur_phase,
                    step_cb,
                    brace_hold_cb=self._hold_brace_live,
                    q_hover_target=ik_pre_hi.q,
                    enforce_high_z=False,
                )

            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_pre,
                rot_clamp,
                "tcp",
                approach_open,
                cur_phase,
                step_cb,
                max_speed_mps=0.20,
                pos_tol_m=0.005,
                rot_tol_rad=0.12,
                max_steps=45,
                max_dq_rad=0.046,
                allow_tank_contact=False,
                safe_margin=0.012,
                brace_hold_cb=self._hold_brace_live,
                q_init=q_arm,
                min_table_clr_m=0.012,
            )
            for _ in range(3):
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, approach_open)
                self._hold_brace_live()
                step_cb(cur_phase)

            # Re-read live lip & row 5 at p_pre and slide cleanly into deep straddle bite.
            verts_live = task.flex_vertices_world(flash_side).reshape(nv, nu, 3)
            p_lip_l = verts_live[nv - 1, col]
            p_r5_l = verts_live[nv - 2, col]
            p_bite = 0.35 * p_lip_l + 0.65 * p_r5_l + extra_bite * z_ax
            p_bite[2] = max(float(p_bite[2]) + dz_corr, min_tcp_z)
            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_bite,
                rot_clamp,
                "tcp",
                approach_open,
                cur_phase,
                step_cb,
                max_speed_mps=0.16,
                pos_tol_m=0.006,
                rot_tol_rad=0.12,
                max_steps=75,
                max_dq_rad=0.048,
                allow_tank_contact=False,
                safe_margin=0.009,
                stop_on_force_n=(
                    (30.0 if self._neg_y_absent else 32.5) if is_mit else 18.0
                ),
                brace_hold_cb=lambda: self._hold_brace_live(peel_arm=arm),
                use_terminal_trim=True,
                stop_on_seam_break_side=flash_side,
                q_init=q_arm,
                min_table_clr_m=0.012,
                min_metal_clr_m=0.010,
            )

            open_frac = approach_open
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
                        self._hold_brace_live()
                        step_cb(SkillPhase.CLAMP)
                    break
                if (
                    open_frac <= 0.25
                    and (not straddled)
                    and (n1 > 0 or n2 > 0)
                    and fn >= 10.0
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
                    d_open = 0.042
                elif fn < 130.0 or open_frac > 0.22:
                    d_open = 0.032
                else:
                    d_open = 0.016
                open_frac = max(0.0, open_frac - d_open)
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self._hold_brace_live()
                step_cb(SkillPhase.CLAMP)
                if open_frac <= 1e-4 and fn >= 95.0 and straddled and g_meas <= 0.28:
                    break

            for _ in range(4):
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self._hold_brace_live()
                step_cb(SkillPhase.CLAMP)

            jaw = self.env.get_jaw_straddle(arm, flash_side)
            n1_f, n2_f = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
            min_accept_fn = 165.0 if attempt < max_retries else 65.0
            min_contacts = 12 if attempt < max_retries else 4
            if (
                bool(jaw["straddled"])
                and float(jaw["total_force_n"]) >= min_accept_fn
                and (n1_f + n2_f) >= min_contacts
            ):
                return True, q_arm, open_frac

            if attempt < max_retries:
                for _ in range(14):
                    open_frac = min(1.0, open_frac + 0.20)
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self._hold_brace_live()
                    step_cb(SkillPhase.RECOVERY)
                p_tcp_b, r_tcp_b = self.env.get_site_pose(self.env.tcp_site_id[arm])
                p_back = p_tcp_b - 0.105 * z_ax
                p_back[2] = max(float(p_tcp_b[2]) + 0.012, min_pre_z)
                ik_pb = self.ik.solve_arm_ik(
                    arm,
                    p_back,
                    r_tcp_b,
                    site_kind="tcp",
                    q_init=q_arm,
                    rot_weight=0.20,
                    max_iters=16,
                    check_clearance=True,
                    allow_tank_contact=False,
                    allow_reseed=False,
                )
                d_sc.qpos[:] = self.env.data.qpos
                d_sc.qpos[qadr] = ik_pb.q
                mujoco.mj_kinematics(self.env.model, d_sc)
                if self._self_min_clearance(d_sc, arm) < 0.020:
                    p_back = (
                        p_back
                        - 0.06 * u_left
                        + np.array([0.0, 0.0, 0.04], dtype=np.float64)
                    )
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
                    max_speed_mps=0.25,
                    pos_tol_m=0.014,
                    rot_tol_rad=0.20,
                    max_steps=30,
                    allow_tank_contact=False,
                    safe_margin=0.015,
                    brace_hold_cb=self._hold_brace_live,
                    q_init=q_arm,
                    min_table_clr_m=0.012,
                )
                # Outward-C2b R orientation (Y_tcp = -Z): jaw1 (-Y_tcp) is ABOVE sheet,
                # jaw2 (+Y_tcp) is BELOW sheet!
                # If only upper jaw1 touches -> sheet is ABOVE jaw gap -> TCP too LOW -> RAISE!
                # If only lower jaw2 touches -> sheet is BELOW jaw gap -> TCP too HIGH -> LOWER!
                n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
                if n1 > 0 and n2 == 0:
                    dz_corr = min(0.020, dz_corr + 0.009)
                    extra_bite = min(0.038, extra_bite + 0.004)
                elif n2 > 0 and n1 == 0:
                    dz_corr = max(-0.008, dz_corr - 0.008)
                    extra_bite = min(0.038, extra_bite + 0.004)
                else:
                    extra_bite = min(0.038, extra_bite + 0.007)
                    dz_corr = float(np.clip(dz_corr - 0.004, -0.008, 0.020))

        return False, q_arm, open_frac

    def _rank_stage2_left_columns(
        self,
        active: list[int],
        verts: np.ndarray,
    ) -> list[int]:
        """Rank live graspable left-side columns adaptively by table-clearance height & flap width.

        After Stage 1 peels cols 0..8, cols 15..18 drape down to 7-49 mm above ``table_top``
        (impossible to straddle with 50 mm vertical jaws without table contact), whereas
        ``col 19`` stays high at 90-95 mm above table with a 101 mm wide lip across warm,
        cooled, and heavy adhesion. Prioritizing ``z_above_tbl >= 72 mm`` and ``flap_w >= 75 mm``
        picks ``col 19`` on initial Stage-2 entry and automatically selects newly lifted cols
        (18, 17, ...) during follow-through regrasps.
        """
        nv, nu, _ = verts.shape
        th = float(self.env.station_spec.table_height_m)
        left_tip = int(active[-1])
        p_tip_seam = verts[0, left_tip]

        cands: list[int] = []
        for c in range(min(nu - 1, left_tip + 2), max(-1, left_tip - 6), -1):
            if 0 <= c < nu and c not in cands:
                cands.append(c)
        for c in reversed(active):
            if c not in cands:
                cands.append(c)
        if left_tip <= 5:
            # Fallback detached columns closer to L workspace when only far-right seams remain.
            for c in range(left_tip + 3, min(nu, left_tip + 10)):
                if c not in cands:
                    cands.append(c)

        scored: list[tuple[float, int]] = []
        for c in cands:
            p_l = verts[nv - 1, c]
            p_s = verts[0, c]
            flap_w = float(np.linalg.norm(p_l - p_s))
            span = float(np.linalg.norm(p_l - p_tip_seam))
            z_above_tbl = float(p_l[2]) - th

            s = 0.0
            if c in active:
                s += 1.20
            else:
                # Strongly avoid already-detached flapping columns unless no active col is lifted.
                s -= 1.80
            # Smooth height preference above 55 mm (avoids a sharp cliff at 75 mm when
            # overhanging lips droop slightly on 90 cm tables) and penalize far-right
            # Stage-1 columns (> 6 cols away from left_tip).
            if z_above_tbl >= 0.055:
                s += (
                    0.40
                    + 1.60 * min(1.0, (z_above_tbl - 0.055) / 0.020)
                    + 2.0 * max(0.0, min(z_above_tbl - 0.075, 0.08))
                )
            else:
                s += -2.00 + 2.40 * max(0.0, (z_above_tbl - 0.025) / 0.030)
            if left_tip - c >= 7:
                s -= 2.50
            if 0.085 <= flap_w <= 0.25:
                s += 0.80
            elif flap_w >= 0.065:
                s += 0.20
            else:
                # Avoid ultra-narrow terminal col 20 (44 mm) unless nothing wider is lifted.
                s -= 1.20
            if span <= 0.18:
                s += 0.50
            elif span <= 0.30:
                s += 0.50 - 0.35 * ((span - 0.18) / 0.12)
            else:
                s -= 1.5 * (span - 0.30)
            scored.append((s, c))

        scored.sort(key=lambda item: item[0], reverse=True)
        ranked = [c for _, c in scored]
        if (
            self.env.station_spec.kind == StationKind.FRONT_90CM
            and active
            and left_tip >= 15
        ):
            left_only = [c for c in ranked if (left_tip - c) < 7]
            if left_only:
                return left_only
        return ranked

    def _acquire_left_end_clamp(
        self,
        spec: EpisodeSpec,
        step_cb: Callable[[SkillPhase], None],
        *,
        max_retries: int = 3,
        first_approach: bool = True,
    ) -> tuple[bool, np.ndarray, float]:
        """Acquire Stage-2 Left-hand outward-C2b forehand straddle clamp adaptively."""
        arm = "L"
        flash_side = "pos_y"
        q_arm = self.env.get_arm_qpos(arm).copy()
        is_mit = self.env.control_mode == ControlMode.MIT_PHASE4
        approach_open = 1.0
        open_frac = approach_open
        th = float(self.env.station_spec.table_height_m)
        min_pre_z = th + 0.108
        dz_corr = 0.0
        prev_attempt_col: int | None = None
        extra_bite = 0.026 if is_mit else 0.022
        pre_standoff = 0.086

        task = self.env.task
        fmeta = task.flex_sides[flash_side]
        nu, nv = int(fmeta["nu"]), int(fmeta["nv"])
        base_pos, u_fwd, u_left, _ = self._get_base_frame()
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx[arm]

        def _sheet_point_at_z(col_verts: np.ndarray, z_tgt: float) -> np.ndarray:
            """Interpolate ``(x, y, z)`` up the draped ribbon column to match ``z_tgt``."""
            # col_verts[nv - 1] is outer lip, col_verts[0] is seam attachment.
            for v_idx in range(nv - 1, 1, -1):
                p_lo = col_verts[v_idx]
                p_hi = col_verts[v_idx - 1]
                z_lo, z_hi = float(p_lo[2]), float(p_hi[2])
                if z_hi > z_lo + 1e-4 and z_lo <= z_tgt <= z_hi:
                    t_v = (z_tgt - z_lo) / (z_hi - z_lo)
                    return (1.0 - t_v) * p_lo + t_v * p_hi
            # Fallback to highest ribbon vertex below seam (row 1) if entire lip hangs low.
            return (
                col_verts[1].copy()
                if float(col_verts[1, 2]) > float(col_verts[nv - 2, 2])
                else col_verts[nv - 2].copy()
            )

        if self.env.station_spec.kind == StationKind.FRONT_90CM and not first_approach:
            # Wait briefly in open air for a just-released flash flap to finish falling
            # so column ranking and p_bite target the settled lip rather than a moving flap.
            q_wait_l = q_arm.copy()
            verts_prev = task.flex_vertices_world(flash_side).reshape(nv, nu, 3)[nv - 1]
            still_checks = 0
            for k_w in range(110):
                self.env.command_arm(arm, q_wait_l)
                self.env.command_gripper(arm, 1.0)
                self._hold_brace_live()
                step_cb(SkillPhase.REGRASP)
                if (k_w + 1) % 5 == 0:
                    verts_all_w = task.flex_vertices_world(flash_side).reshape(
                        nv, nu, 3
                    )
                    verts_now = verts_all_w[nv - 1]
                    max_disp = float(
                        np.max(np.linalg.norm(verts_now - verts_prev, axis=1))
                    )
                    verts_prev = verts_now
                    disp_thr = 0.0012
                    if max_disp < disp_thr:
                        still_checks += 1
                        if still_checks >= 2:
                            break
                    else:
                        still_checks = 0

        for attempt in range(max_retries + 1):
            seam = self.env.get_seam_state(flash_side)
            active = list(seam["active_cols"])
            if not active:
                return True, q_arm, 1.0

            verts = task.flex_vertices_world(flash_side).reshape(nv, nu, 3)
            verts_sub = verts.reshape(-1, 3)[::2]
            ranked_cols = self._rank_stage2_left_columns(active, verts)
            # Prioritize the highest-lifted left col (col 19 at +90 mm) on attempts 0 & 1;
            # step to alternate ranked cols only on later retries, or if the primary column
            # has no collision-free IK solution (e.g. far-right col 0 tucked behind tank hull).
            is_90cm = self.env.station_spec.kind == StationKind.FRONT_90CM
            if is_90cm:
                col0_h = float(verts[nv - 1, ranked_cols[0], 2]) - th
                if (not first_approach) and ranked_cols[0] <= 15:
                    sticky_limit = (
                        1 if (col0_h >= 0.060 and ranked_cols[0] in active) else 0
                    )
                else:
                    sticky_limit = (
                        2 if (col0_h >= 0.060 and ranked_cols[0] in active) else 1
                    )
                primary_col = (
                    ranked_cols[0]
                    if attempt <= sticky_limit
                    else ranked_cols[min(attempt - sticky_limit, len(ranked_cols) - 1)]
                )
                if prev_attempt_col is not None and primary_col != prev_attempt_col:
                    dz_corr = 0.0
                col_try_order = [primary_col] + [
                    c for c in ranked_cols if c != primary_col
                ][:3]
            else:
                primary_col = (
                    ranked_cols[0]
                    if attempt <= 1
                    else ranked_cols[min(attempt - 1, len(ranked_cols) - 1)]
                )
                col_try_order = [primary_col] + [
                    c for c in ranked_cols if c != primary_col
                ][:4]

            # Proven camera-up tangential pinch candidates: (toe_deg, pitch_deg, cam_up_deg).
            # Primary (50, 10, 35) & (55, 10, 35) deliver 210-250 N wide straddle patches
            # while min_metal_clr_m=0.008 + d_other_arm guard prevent hull_5 / R_brace hits!
            tx_l, _, tyaw_l, _ = self.env.get_tank_pose_se2()
            if is_90cm and first_approach and float(tx_l) < 0.832:
                base_angle_cands = (
                    (50.0, 4.0, 35.0),
                    (50.0, 4.0, 50.0),
                    (55.0, 4.0, 35.0),
                    (52.0, 4.0, 45.0),
                    (48.0, 4.0, 35.0),
                    (46.0, 4.0, 32.0),
                    (50.0, 10.0, 35.0),
                    (50.0, 10.0, 50.0),
                    (55.0, 10.0, 35.0),
                    (52.0, 10.0, 45.0),
                    (48.0, 10.0, 35.0),
                    (46.0, 10.0, 32.0),
                    (56.0, 12.0, 45.0),
                )
            else:
                base_angle_cands = (
                    (50.0, 10.0, 35.0),
                    (50.0, 10.0, 50.0),
                    (55.0, 10.0, 35.0),
                    (52.0, 10.0, 45.0),
                    (48.0, 10.0, 35.0),
                    (46.0, 10.0, 32.0),
                    (56.0, 12.0, 45.0),
                )
            if is_90cm:
                dyaw_deg = math.degrees(
                    (tyaw_l - math.pi / 2.0 + math.pi) % (2.0 * math.pi) - math.pi
                )
                toe_nom = float(np.clip(40.0 - 0.85 * dyaw_deg, 26.0, 46.0))
                c2_flat_angles = (
                    (toe_nom, 6.0, 36.0),
                    (toe_nom - 4.0, 6.0, 36.0),
                    (toe_nom + 4.0, 6.0, 36.0),
                    (toe_nom, 8.0, 36.0),
                    (toe_nom - 6.0, 12.0, 30.0),
                    (toe_nom, 10.0, 32.0),
                    (toe_nom + 4.0, 12.0, 42.0),
                )
                base_roll_cands = (
                    (50.0, 6.0, 48.0),
                    (48.0, 6.0, 45.0),
                    (46.0, 6.0, 45.0),
                    (46.0, 8.0, 45.0),
                    (44.0, 6.0, 42.0),
                    (44.0, 8.0, 42.0),
                    (42.0, 6.0, 42.0),
                    (42.0, 8.0, 40.0),
                    (40.0, 8.0, 40.0),
                    (50.0, 10.0, 48.0),
                    (46.0, 10.0, 26.0),
                    (46.0, 10.0, 18.0),
                    (43.0, 10.0, 18.0),
                    (43.0, 12.0, 18.0),
                    (46.0, 14.0, 18.0),
                    (43.0, 14.0, 18.0),
                    (43.0, 14.0, 26.0),
                    (40.0, 12.0, 18.0),
                    (40.0, 14.0, 26.0),
                )
                c2_angles = (
                    (toe_nom, 15.0, 32.0),
                    (toe_nom - 4.0, 15.0, 30.0),
                    (toe_nom + 4.0, 15.0, 34.0),
                    (toe_nom, 18.0, 30.0),
                    (toe_nom - 6.0, 12.0, 30.0),
                    (toe_nom, 10.0, 32.0),
                    (toe_nom + 4.0, 12.0, 42.0),
                )
                search_tiers: tuple[
                    tuple[tuple[tuple[float, float, float], ...], float, float, bool],
                    ...,
                ] = (
                    (base_angle_cands, 0.40, 0.60, False),
                    (c2_angles, 0.52, 0.48, True),
                )
                corner_retry_tiers: tuple[
                    tuple[tuple[tuple[float, float, float], ...], float, float, bool],
                    ...,
                ] = (
                    (base_angle_cands, 0.40, 0.60, False),
                    (base_roll_cands, 0.40, 0.60, False),
                    (c2_angles, 0.52, 0.48, True),
                )
                interior_search_tiers: tuple[
                    tuple[tuple[tuple[float, float, float], ...], float, float, bool],
                    ...,
                ] = (
                    (base_angle_cands, 0.40, 0.60, False),
                    (c2_flat_angles, 0.52, 0.48, True),
                    (c2_angles, 0.52, 0.48, True),
                )
            else:
                dyaw_deg = 0.0
                search_tiers = ((base_angle_cands, 0.40, 0.60, False),)
                corner_retry_tiers = search_tiers
                interior_search_tiers = search_tiers
            # Keep primary deep bite on high-flared lips (95 cm); step down smoothly
            # only when a table-edge-draped lip hugs the curved hull (90 cm).
            # On close FRONT_90CM poses (< 0.832 m), allow +5 mm deeper initial seat
            # (still guarded by min_metal/min_table) to absorb late-stroke creep on col 10.
            eb_cands = (
                (0.033, extra_bite, 0.018, 0.013, 0.008)
                if (is_90cm and first_approach and float(tx_l) < 0.832)
                else (extra_bite, 0.018, 0.013, 0.008)
            )

            best_plan: (
                tuple[
                    float,
                    float,
                    int,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                    float,
                    float,
                    float,
                    float,
                    bool,
                    bool,
                ]
                | None
            ) = None
            far_x_inboard_blend = (
                is_90cm and first_approach and float(tx_l) >= 0.908 and nu >= 20
            )
            for col_c in col_try_order:
                if far_x_inboard_blend and col_c == 19:
                    # At extreme far-X reach (>= 0.90 m), blend slightly inboard toward
                    # col 18 so the asymmetric serrated pad stays inside L's workspace
                    # and keeps col 19 away from the -17 mm right jaw edge.
                    p_lip_c = (
                        0.55 * verts[nv - 1, col_c] + 0.45 * verts[nv - 1, col_c - 1]
                    )
                    p_r5_c = (
                        0.55 * verts[nv - 2, col_c] + 0.45 * verts[nv - 2, col_c - 1]
                    )
                else:
                    p_lip_c = verts[nv - 1, col_c].copy()
                    p_r5_c = verts[nv - 2, col_c].copy()
                p_seam_c = verts[0, col_c].copy()
                lip_h_c = float(p_lip_c[2]) - th
                if is_90cm and first_approach:
                    # Keep L_jaw1 cleanly below the hanging col-19 lip instead of
                    # snowplowing it +20..30 mm forward, while preventing low col-19
                    # lips (< 80 mm) from plunging into draped col 18 below 87 mm.
                    col_min_tcp_z = th + max(0.080, min(0.087, lip_h_c + 0.010))
                    col_min_pre_z = col_min_tcp_z + 0.007
                else:
                    col_min_tcp_z = th + max(0.080, min(0.095, lip_h_c + 0.014))
                    col_min_pre_z = col_min_tcp_z + 0.013

                # On FRONT_90CM Stage-2 regrasps of draped middle columns (cols <= 15),
                # the flash slopes upward (+25..40 deg) from the hanging lip toward the seam.
                # Prepend a coaxial sheet-aligned approach tier so open jaws slide straight up
                # the draped ribbon instead of stabbing downward across it.
                u_sh_raw = p_r5_c - p_lip_c
                if float(np.linalg.norm(u_sh_raw)) < 0.015:
                    u_sh_raw = p_seam_c - p_lip_c
                u_sh = _normalize(u_sh_raw, u_fwd)
                fwd_lip_c = float(np.dot(p_lip_c - base_pos, u_fwd))
                use_corner_roll = (
                    is_90cm
                    and (20 in active)
                    and col_c >= 18
                    and (
                        ((not first_approach) and float(tx_l) < 0.895)
                        or float(tx_l) < 0.875
                        or dyaw_deg < -1.2
                    )
                )
                use_draped_coax = (
                    is_90cm
                    and (not first_approach or max(active) <= 15)
                    and col_c <= 15
                    and float(u_sh[2]) >= 0.14
                )
                use_curtain_straddle = use_draped_coax and (
                    attempt >= 3
                    or (len(active) == 1 and lip_h_c < 0.045 and attempt >= 2)
                )
                use_upward_coax = (
                    use_draped_coax
                    and (not use_curtain_straddle)
                    and (lip_h_c < 0.065 or attempt in (1, 2) or col_c <= 9)
                )
                sh_right_pre = float(np.dot(u_sh, -u_left))
                eff_pre_standoff_c = (
                    (
                        0.055
                        if (sh_right_pre < 0.0 and fwd_lip_c < 0.44)
                        else (0.062 if use_curtain_straddle else 0.068)
                    )
                    if use_draped_coax
                    else (0.056 if (is_90cm and fwd_lip_c < 0.48) else pre_standoff)
                )
                if use_draped_coax:
                    col_min_tcp_z = th + (0.074 if use_upward_coax else 0.080)
                    col_min_pre_z = th + (0.072 if use_upward_coax else 0.084)
                    sh_fwd = max(0.08, float(np.dot(u_sh, u_fwd)))
                    sh_right = float(np.dot(u_sh, -u_left))
                    # On draped middle columns (cols <= 15):
                    # - attempt 0 on elevated lips (>= 65 mm): level (26, 0, 40) first,
                    #   stepping to upward coaxial (-12..-14 deg) if low toe fails IK;
                    # - low lips (< 65 mm) or attempt 1..2 (or col <= 9): upward coaxial
                    #   scoop (-12..-14 deg) starting slightly below the hanging lip;
                    # - attempt 3: horizontal-jaw curtain straddle fallback.
                    if use_curtain_straddle:
                        draped_angles = (
                            (58.0, 2.0, 84.0),
                            (64.0, 2.0, 86.0),
                            (52.0, 2.0, 82.0),
                            (68.0, 2.0, 86.0),
                            (58.0, 6.0, 84.0),
                            (48.0, 6.0, 78.0),
                            (44.0, 4.0, 82.0),
                            (40.0, 4.0, 80.0),
                        )
                        col_search_tiers = (
                            (draped_angles, 0.20, 0.80, False),
                            *search_tiers,
                        )
                    elif use_upward_coax:
                        sh_toe = float(
                            np.clip(
                                math.degrees(math.atan2(sh_right, sh_fwd)), 8.0, 44.0
                            )
                        )
                        sh_horiz = max(0.05, math.hypot(sh_fwd, sh_right))
                        sh_pitch = -float(
                            np.clip(
                                math.degrees(math.atan2(float(u_sh[2]), sh_horiz)),
                                10.0,
                                22.0,
                            )
                        )
                        if col_c <= 9:
                            draped_angles = (
                                (sh_toe, sh_pitch, 42.0),
                                (min(sh_toe + 8.0, 46.0), sh_pitch, 44.0),
                                (max(sh_toe - 6.0, 6.0), sh_pitch, 40.0),
                                (max(sh_toe, 32.0), max(sh_pitch, -14.0), 42.0),
                                (max(sh_toe, 26.0), -12.0, 42.0),
                                (42.0, -10.0, 44.0),
                            )
                        else:
                            draped_angles = (
                                (max(sh_toe, 32.0), max(sh_pitch, -14.0), 42.0),
                                (max(sh_toe, 26.0), max(sh_pitch, -14.0), 42.0),
                                (max(sh_toe, 36.0), max(sh_pitch, -14.0), 42.0),
                                (max(sh_toe, 32.0), -12.0, 42.0),
                                (max(sh_toe, 26.0), -12.0, 42.0),
                                (max(sh_toe, 36.0), -12.0, 42.0),
                            )
                        col_search_tiers = (
                            (draped_angles, 0.55, 0.45, False),
                            *search_tiers,
                        )
                    else:
                        sh_toe_min = 12.0 if sh_right < 0.0 else 16.0
                        sh_toe = float(
                            np.clip(
                                math.degrees(math.atan2(sh_right, sh_fwd)),
                                sh_toe_min,
                                48.0,
                            )
                        )
                        level_primary = ((max(sh_toe, 26.0), 0.0, 40.0),)
                        draped_fallback = (
                            (max(sh_toe, 32.0), -12.0, 42.0),
                            (max(sh_toe, 36.0), -14.0, 42.0),
                            (max(sh_toe, 32.0), 0.0, 40.0),
                            (max(sh_toe, 36.0), 0.0, 40.0),
                            (44.0, 2.0, 38.0),
                        )
                        col_search_tiers = (
                            (level_primary, 0.35, 0.65, False),
                            (draped_fallback, 0.35, 0.65, False),
                            *search_tiers,
                        )
                else:
                    col_search_tiers = (
                        interior_search_tiers
                        if (
                            is_90cm
                            and (not first_approach)
                            and (20 not in active)
                            and col_c <= 17
                        )
                        else (corner_retry_tiers if use_corner_roll else search_tiers)
                    )

                col_best: (
                    tuple[
                        float,
                        float,
                        int,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        float,
                        float,
                        float,
                        float,
                        bool,
                        bool,
                    ]
                    | None
                ) = None
                for tier_idx, (tier_angles, lip_w, r5_w, is_fallback) in enumerate(
                    col_search_tiers
                ):
                    if col_best is not None and col_best[0] >= 0.9:
                        break
                    if (
                        is_90cm
                        and (not first_approach)
                        and (20 not in active)
                        and col_c <= 17
                        and is_fallback
                        and tier_idx == len(col_search_tiers) - 1
                        and col_best is not None
                        and col_best[1] >= 0.006
                        and col_best[0] >= -0.05
                    ):
                        break
                    if use_draped_coax and (
                        tier_idx == 0
                        or (
                            not is_fallback
                            and not use_upward_coax
                            and not use_curtain_straddle
                        )
                    ):
                        if use_upward_coax:
                            tier_eb_cands = (
                                0.044,
                                0.038,
                                0.030,
                                0.022,
                                0.016,
                            )
                        elif use_curtain_straddle:
                            tier_eb_cands = (
                                min(0.052, extra_bite + 0.022),
                                min(0.044, extra_bite + 0.014),
                                0.034,
                                0.024,
                                0.016,
                                0.010,
                            )
                        else:
                            tier_eb_cands = (
                                min(0.044, extra_bite + 0.012),
                                extra_bite,
                                0.022,
                                0.016,
                            )
                    elif (
                        use_corner_roll
                        and (not use_draped_coax)
                        and tier_idx == 1
                        and (not is_fallback)
                    ):
                        tier_eb_cands = (*eb_cands, 0.004)
                    else:
                        tier_eb_cands = eb_cands
                    for eb_idx, eb_c in enumerate(tier_eb_cands):
                        for idx_a, (toe_d, pitch_d, cam_u) in enumerate(tier_angles):
                            rot_c = self._cam_up_forehand_rot(
                                "L", toe_d, pitch_d, cam_u
                            )
                            z_ax_c = rot_c[:, 2]
                            is_up_cand = bool(
                                is_90cm
                                and use_draped_coax
                                and (not is_fallback)
                                and (use_upward_coax or pitch_d < 0.0)
                            )
                            tcp_z_floor = th + (
                                0.068
                                if (is_90cm and first_approach)
                                else (0.074 if is_up_cand else 0.078)
                            )
                            eff_min_tcp_z = max(tcp_z_floor, col_min_tcp_z + dz_corr)
                            eff_min_pre_z = max(
                                th
                                + (
                                    0.072
                                    if is_up_cand
                                    else (
                                        0.092
                                        if (
                                            is_90cm
                                            and use_curtain_straddle
                                            and tier_idx == 0
                                            and col_c >= 10
                                        )
                                        else (
                                            0.074
                                            if (is_90cm and first_approach)
                                            else 0.082
                                        )
                                    )
                                ),
                                col_min_pre_z + dz_corr,
                            )
                            eff_lw = (
                                0.55 if (is_up_cand and not use_upward_coax) else lip_w
                            )
                            eff_r5w = 1.0 - eff_lw
                            p_bite_c = (
                                eff_lw * p_lip_c + eff_r5w * p_r5_c + eb_c * z_ax_c
                            )
                            raw_bite_z = float(p_bite_c[2]) + dz_corr
                            sheet_ref_c = p_lip_c
                            if (
                                is_90cm
                                and (not first_approach)
                                and col_c <= 15
                                and (
                                    raw_bite_z < eff_min_tcp_z - 0.008
                                    or use_curtain_straddle
                                )
                            ):
                                # When a draped lip hangs below table-safe TCP height, aim
                                # at the physical sheet slice at slice_z rather than
                                # floating above the outer lip in empty air.
                                slice_z_c = (
                                    max(eff_min_tcp_z, th + 0.096)
                                    if use_curtain_straddle
                                    else eff_min_tcp_z
                                )
                                sheet_ref_c = _sheet_point_at_z(
                                    verts[:, col_c], slice_z_c
                                )
                                p_bite_c = sheet_ref_c + eb_c * z_ax_c
                                raw_bite_z = float(p_bite_c[2]) + dz_corr
                            p_bite_c[2] = max(raw_bite_z, eff_min_tcp_z)
                            z_gap = max(0.0, float(p_bite_c[2]) - raw_bite_z)
                            p_pre_c = sheet_ref_c - eff_pre_standoff_c * z_ax_c
                            p_pre_z_raw = (
                                float(sheet_ref_c[2]) - 0.010 + dz_corr
                                if is_up_cand
                                else float(p_pre_c[2]) + dz_corr
                            )
                            p_pre_c[2] = max(p_pre_z_raw, eff_min_pre_z)

                            q_seed_c = (
                                self.ik.ergo_seed[arm]
                                if (attempt == 0 and first_approach)
                                else q_arm
                            )
                            ik_bite_c = self.ik.solve_arm_ik(
                                arm,
                                p_bite_c,
                                rot_c,
                                site_kind="tcp",
                                q_init=q_seed_c,
                                rot_weight=0.38,
                                max_iters=36,
                                pos_tol_m=0.005,
                                check_clearance=True,
                                allow_tank_contact=False,
                                safe_margin=0.010,
                                allow_reseed=True,
                            )
                            ik_pre_c = self.ik.solve_arm_ik(
                                arm,
                                p_pre_c,
                                rot_c,
                                site_kind="tcp",
                                q_init=ik_bite_c.q,
                                rot_weight=0.38,
                                max_iters=32,
                                pos_tol_m=0.006,
                                check_clearance=True,
                                allow_tank_contact=False,
                                safe_margin=0.012,
                                allow_reseed=False,
                            )
                            d_sc.qpos[:] = self.env.data.qpos
                            d_sc.qpos[qadr] = ik_bite_c.q
                            mujoco.mj_kinematics(self.env.model, d_sc)
                            s_bite = self._self_min_clearance(d_sc, arm)
                            _, det_b, *_ = self.ik.clearance_breakdown(
                                d_sc, arm, allow_tank_contact=False
                            )
                            d_sc.qpos[qadr] = ik_pre_c.q
                            mujoco.mj_kinematics(self.env.model, d_sc)
                            s_pre = self._self_min_clearance(d_sc, arm)
                            f_pre = self._hand_flex_clearance(d_sc, arm, verts_sub)
                            _, det_p, *_ = self.ik.clearance_breakdown(
                                d_sc, arm, allow_tank_contact=False
                            )

                            min_tbl = min(
                                float(det_b["d_table"]), float(det_p["d_table"])
                            )
                            min_met = min(
                                float(det_b["d_tank_metal"]),
                                float(det_p["d_tank_metal"]),
                            )
                            min_other = min(
                                float(det_b["d_other_arm"]),
                                float(det_p["d_other_arm"]),
                            )
                            min_clr = min(
                                ik_bite_c.min_clearance_m,
                                ik_pre_c.min_clearance_m,
                                s_bite,
                                s_pre,
                                min_tbl,
                                min_met,
                                min_other,
                            )
                            max_err = max(ik_bite_c.pos_err_m, ik_pre_c.pos_err_m)
                            pref_bonus = (0.015 if idx_a == 0 else 0.0) + max(
                                0.0, 0.024 - 0.008 * eb_idx
                            )
                            score = (
                                min_clr
                                + 0.4 * min(f_pre, 0.025)
                                - 3.0 * max_err
                                + pref_bonus
                            )
                            min_self_req = (
                                0.020
                                if use_draped_coax
                                else (
                                    0.024 if (is_90cm and fwd_lip_c < 0.48) else 0.015
                                )
                            )
                            min_other_req = 0.010 if use_draped_coax else 0.008
                            if (
                                min(s_bite, s_pre) < min_self_req
                                or min_met < 0.008
                                or min_other < min_other_req
                            ):
                                score -= 2.5
                            if is_90cm and z_gap > 0.025:
                                score -= 1.2
                            if (
                                max_err <= 0.008
                                and min_clr >= (0.006 if eb_idx == 0 else 0.002)
                                and min_tbl >= (0.016 if eb_idx == 0 else 0.014)
                                and min_met >= (0.010 if eb_idx == 0 else 0.008)
                                and (use_draped_coax or f_pre >= 0.005)
                                and ((not is_90cm) or z_gap <= 0.025)
                            ):
                                score += 1.0
                            if (
                                use_curtain_straddle
                                and tier_idx == 0
                                and max_err <= 0.010
                                and min_clr >= 0.004
                                and min_tbl >= 0.014
                                and min_met >= 0.008
                            ):
                                score += 0.25
                            pre_env_clr = min(float(ik_pre_c.min_clearance_m), min_met)
                            if col_best is None or score > col_best[0]:
                                col_best = (
                                    score,
                                    pre_env_clr,
                                    col_c,
                                    z_ax_c,
                                    rot_c,
                                    p_pre_c,
                                    p_bite_c,
                                    ik_pre_c.q.copy(),
                                    eb_c,
                                    col_min_tcp_z,
                                    eff_lw,
                                    eff_r5w,
                                    is_fallback,
                                    bool(use_corner_roll and tier_idx >= 1),
                                )
                            if (
                                max_err <= 0.006
                                and min_clr >= (0.008 if eb_idx == 0 else 0.005)
                                and min_tbl >= (0.020 if eb_idx == 0 else 0.016)
                                and min_met >= 0.010
                                and f_pre >= 0.008
                                and ((not is_90cm) or z_gap <= 0.020)
                            ):
                                break
                        if col_best is not None and col_best[0] >= 0.9:
                            break
                if col_best is not None and (
                    best_plan is None or col_best[0] > best_plan[0]
                ):
                    best_plan = col_best
                # Accept the primary ranked column immediately only when camera/metal and pre-grasp
                # standoff clear tank/table/conveyor cleanly (>= +4 mm).
                if col_best is not None and col_best[1] >= 0.004 and col_best[0] >= 0.5:
                    best_plan = col_best
                    break

            assert best_plan is not None
            (
                _,
                best_pre_clr,
                col,
                z_ax,
                rot_clamp,
                p_pre,
                _,
                q_pre_plan,
                eb_use,
                min_tcp_z_use,
                lip_w_use,
                r5_w_use,
                used_fallback,
                used_corner_fb,
            ) = best_plan
            self._last_s2_used_fallback = bool(used_fallback)
            self._last_s2_used_corner_fb = bool(used_corner_fb)
            prev_attempt_col = int(col)
            if best_pre_clr < -0.005:
                if attempt < max_retries:
                    continue
                return False, q_arm, open_frac

            ph = (
                SkillPhase.APPROACH
                if (attempt == 0 and first_approach)
                else SkillPhase.RECOVERY
            )
            if attempt == 0:
                # Universal IK-verified side-entry transit in BOTH MIT_PHASE4 & POSITION_FF:
                # arrive 55 mm HIGH above p_pre with final wrist orientation already aligned,
                # so joint-space wrist rotation NEVER dips L_jaw1 near table_top!
                p_pre_high = p_pre.copy()
                p_pre_high[2] = max(float(p_pre[2]) + 0.055, th + 0.178)
                ik_pre_hi = self.ik.solve_arm_ik(
                    arm,
                    p_pre_high,
                    rot_clamp,
                    site_kind="tcp",
                    q_init=q_pre_plan,
                    rot_weight=0.38,
                    max_iters=32,
                    pos_tol_m=0.008,
                    check_clearance=True,
                    allow_tank_contact=False,
                    safe_margin=0.014,
                    allow_reseed=False,
                )
                if ik_pre_hi.min_clearance_m < -0.005:
                    p_pre_high[2] += 0.08
                    ik_pre_hi = self.ik.solve_arm_ik(
                        arm,
                        p_pre_high,
                        rot_clamp,
                        site_kind="tcp",
                        q_init=q_pre_plan,
                        rot_weight=0.38,
                        max_iters=32,
                        pos_tol_m=0.010,
                        check_clearance=True,
                        allow_tank_contact=False,
                        safe_margin=0.014,
                        allow_reseed=True,
                    )
                    if ik_pre_hi.min_clearance_m < -0.005:
                        return False, q_arm, open_frac
                if is_90cm:
                    d_sc.qpos[:] = self.env.data.qpos
                    d_sc.qpos[qadr] = ik_pre_hi.q
                    mujoco.mj_kinematics(self.env.model, d_sc)
                    if self._self_min_clearance(d_sc, arm) < 0.022:
                        p_pre_high = p_pre_high + 0.05 * u_left + 0.03 * u_fwd
                        ik_pre_hi = self.ik.solve_arm_ik(
                            arm,
                            p_pre_high,
                            rot_clamp,
                            site_kind="tcp",
                            q_init=q_pre_plan,
                            rot_weight=0.32,
                            max_iters=32,
                            pos_tol_m=0.012,
                            check_clearance=True,
                            allow_tank_contact=False,
                            safe_margin=0.014,
                            allow_reseed=True,
                        )
                q_arm = self._transit_arm_high_air(
                    arm,
                    p_pre_high,
                    rot_clamp,
                    "tcp",
                    approach_open,
                    ph,
                    step_cb,
                    brace_hold_cb=self._hold_brace_live,
                    q_hover_target=ik_pre_hi.q,
                    enforce_high_z=False,
                )

            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_pre,
                rot_clamp,
                "tcp",
                approach_open,
                ph,
                step_cb,
                max_speed_mps=0.20,
                pos_tol_m=0.005,
                rot_tol_rad=0.12,
                max_steps=45,
                max_dq_rad=0.048,
                allow_tank_contact=False,
                safe_margin=0.012,
                brace_hold_cb=self._hold_brace_live,
                q_init=q_arm,
                min_table_clr_m=0.012,
            )
            for _ in range(3):
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, approach_open)
                self._hold_brace_live()
                step_cb(ph)

            # Re-read live outer lip & row 5 at p_pre and slide cleanly into deep straddle bite.
            verts_live = task.flex_vertices_world(flash_side).reshape(nv, nu, 3)
            if far_x_inboard_blend and col == 19:
                p_lip_l = (
                    0.55 * verts_live[nv - 1, col] + 0.45 * verts_live[nv - 1, col - 1]
                )
                p_r5_l = (
                    0.55 * verts_live[nv - 2, col] + 0.45 * verts_live[nv - 2, col - 1]
                )
            else:
                p_lip_l = verts_live[nv - 1, col]
                p_r5_l = verts_live[nv - 2, col]
            eff_min_tcp_z = max(
                th
                + (
                    0.068
                    if (is_90cm and first_approach)
                    else (
                        0.074
                        if (is_90cm and float(z_ax[2]) > 0.05 and col <= 15)
                        else 0.078
                    )
                ),
                min_tcp_z_use + dz_corr,
            )
            p_bite = lip_w_use * p_lip_l + r5_w_use * p_r5_l + eb_use * z_ax
            if (
                is_90cm
                and (not first_approach)
                and col <= 15
                and (
                    float(p_bite[2]) + dz_corr < eff_min_tcp_z - 0.008
                    or use_curtain_straddle
                )
            ):
                slice_z_l = (
                    max(eff_min_tcp_z, th + 0.096)
                    if use_curtain_straddle
                    else eff_min_tcp_z
                )
                p_sheet_l = _sheet_point_at_z(verts_live[:, col], slice_z_l)
                p_bite = p_sheet_l + eb_use * z_ax
            p_bite[2] = max(float(p_bite[2]) + dz_corr, eff_min_tcp_z)
            if is_90cm and (not first_approach) and float(p_pre[2] - p_bite[2]) > 0.045:
                # If an inverted/falling flap dropped >45 mm during transit to p_pre,
                # descend to a fresh pre-grasp at the live lip height before biting
                # instead of diving steeply downward onto the top of the sheet.
                p_pre_re = p_lip_l - pre_standoff * z_ax
                p_pre_re[2] = max(float(p_bite[2]) + 0.008, min_pre_z)
                q_arm = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_pre_re,
                    rot_clamp,
                    "tcp",
                    approach_open,
                    ph,
                    step_cb,
                    max_speed_mps=0.20,
                    pos_tol_m=0.008,
                    rot_tol_rad=0.14,
                    max_steps=65,
                    max_dq_rad=0.048,
                    allow_tank_contact=False,
                    safe_margin=0.012,
                    brace_hold_cb=self._hold_brace_live,
                    q_init=q_arm,
                    min_table_clr_m=0.012,
                )
                verts_live = task.flex_vertices_world(flash_side).reshape(nv, nu, 3)
                p_lip_l = verts_live[nv - 1, col]
                p_r5_l = verts_live[nv - 2, col]
                p_bite = lip_w_use * p_lip_l + r5_w_use * p_r5_l + eb_use * z_ax
                if col <= 15 and (
                    float(p_bite[2]) + dz_corr < eff_min_tcp_z - 0.008
                    or use_curtain_straddle
                ):
                    slice_z_l = (
                        max(eff_min_tcp_z, th + 0.096)
                        if use_curtain_straddle
                        else eff_min_tcp_z
                    )
                    p_sheet_l = _sheet_point_at_z(verts_live[:, col], slice_z_l)
                    p_bite = p_sheet_l + eb_use * z_ax
                p_bite[2] = max(float(p_bite[2]) + dz_corr, eff_min_tcp_z)
            broken_before_bite = int(self.env.get_seam_state(flash_side)["broken"])
            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_bite,
                rot_clamp,
                "tcp",
                approach_open,
                ph,
                step_cb,
                max_speed_mps=0.10,
                pos_tol_m=0.006,
                rot_tol_rad=0.14,
                max_steps=140,
                max_dq_rad=0.048,
                allow_tank_contact=False,
                safe_margin=(0.008 if eb_use >= extra_bite - 1e-4 else 0.006),
                stop_on_force_n=(26.0 if (is_90cm and not first_approach) else 30.0),
                brace_hold_cb=self._hold_brace_live,
                use_terminal_trim=True,
                stop_on_seam_break_side=flash_side,
                q_init=q_arm,
                min_table_clr_m=0.012,
                min_metal_clr_m=0.008,
            )

            seam_post_bite = self.env.get_seam_state(flash_side)
            if int(seam_post_bite["intact"]) == 0:
                return True, q_arm, approach_open
            bite_broke_seam = (
                is_90cm
                and (not first_approach)
                and int(seam_post_bite["broken"]) > broken_before_bite
                and bool(self.env.get_jaw_straddle(arm, flash_side)["straddled"])
            )
            if bite_broke_seam:
                # Bleed MIT spring windup when a seam snaps while already straddling
                # so closing jaws seat cleanly instead of lurching past adjacent seams.
                q_live_b = self.env.get_arm_qpos(arm).copy()
                q_arm = q_live_b + 0.45 * (q_arm - q_live_b)

            # Closed-loop MIT gravity-droop / flash-drag trim on FRONT_90CM draped
            # regrasps: when static compliance leaves live TCP >24 mm behind/below the
            # already-verified p_bite target, gently drive p_live onto p_bite under
            # strict per-tick clearance & force guards so jaws seat deeply on r5.
            if (
                is_90cm
                and is_mit
                and (not first_approach)
                and (not bite_broke_seam)
                and (col <= 15 or col0_h >= 0.105)
            ):
                p_live_t, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
                if float(np.linalg.norm(p_bite - p_live_t)) > 0.020:
                    trim_init_broken = int(
                        self.env.get_seam_state(flash_side)["broken"]
                    )
                    for _ in range(45):
                        seam_t = self.env.get_seam_state(flash_side)
                        if int(seam_t["intact"]) == 0:
                            return True, q_arm, approach_open
                        if int(seam_t["broken"]) > trim_init_broken:
                            break
                        p_live_t, r_live_t = self.env.get_site_pose(
                            self.env.tcp_site_id[arm]
                        )
                        err_t = p_bite - p_live_t
                        dist_t = float(np.linalg.norm(err_t))
                        if dist_t <= 0.012:
                            break
                        jaw_t = self.env.get_jaw_straddle(arm, flash_side)
                        if (
                            bool(jaw_t["straddled"])
                            and int(jaw_t["jaw1_contacts"]) >= 6
                            and int(jaw_t["jaw2_contacts"]) >= 6
                            and (
                                dist_t <= 0.014
                                or (int(seam_t["intact"]) <= 2 and dist_t <= 0.022)
                            )
                        ):
                            break
                        _, det_t, *_ = self.ik.clearance_breakdown(
                            self.env.data, arm, allow_tank_contact=False
                        )
                        if (
                            float(det_t["d_tank_metal"]) < 0.016
                            or float(det_t["d_table"]) < 0.014
                            or float(det_t["d_other_arm"]) < 0.038
                            or self._self_min_clearance(self.env.data, arm) < 0.024
                        ):
                            break
                        f_t, _ = _ext_wrench_world(self.env, arm)
                        tank_fn_t = float(self.env.task._filtered_tank_fn.get(arm, 0.0))
                        f_trim_cap = (
                            36.0
                            if (
                                float(det_t["d_tank_metal"]) >= 0.040
                                and tank_fn_t <= 2.0
                            )
                            else 22.0
                        )
                        if float(np.linalg.norm(f_t)) >= f_trim_cap or tank_fn_t > 10.0:
                            break
                        v_t = (min(0.105, 3.0 * dist_t) / max(dist_t, 1e-6)) * err_t
                        err_rt = rotmat_to_rotvec(rot_clamp @ r_live_t.T)
                        w_t = np.clip(2.0 * err_rt, -0.8, 0.8)
                        q_try_t = self.ik.step_differential_ik(
                            arm,
                            v_t,
                            w_t,
                            site_kind="tcp",
                            dt=0.02,
                            max_dq_rad=0.036,
                            check_clearance=True,
                            allow_tank_contact=False,
                            q_cur=q_arm,
                            rot_weight=0.28,
                            safe_margin=0.012,
                        )
                        d_sc.qpos[:] = self.env.data.qpos
                        d_sc.qpos[qadr] = q_try_t
                        mujoco.mj_kinematics(self.env.model, d_sc)
                        p_cmd_try = d_sc.site_xpos[self.env.tcp_site_id[arm]]
                        if (
                            float(np.linalg.norm(p_cmd_try - p_live_t)) > 0.082
                            or float(p_cmd_try[2] - p_live_t[2]) > 0.062
                        ):
                            break
                        _, det_try, *_ = self.ik.clearance_breakdown(
                            d_sc, arm, allow_tank_contact=False
                        )
                        if (
                            self._self_min_clearance(d_sc, arm) < 0.022
                            or float(det_try["d_other_arm"]) < 0.038
                            or float(det_try["d_tank_metal"]) < 0.014
                            or float(det_try["d_table"]) < 0.014
                        ):
                            break
                        q_arm = q_try_t
                        self.env.command_arm(arm, q_arm)
                        self.env.command_gripper(arm, approach_open)
                        self._hold_brace_live()
                        step_cb(ph)
                    # Bleed excessive PD spring windup when already straddling a loose
                    # 1-2 seam ribbon so closing jaws does not catapult the arm upward
                    # off the hanging lip once approach drag vanishes.
                    jaw_post_t = self.env.get_jaw_straddle(arm, flash_side)
                    if int(self.env.get_seam_state(flash_side)["intact"]) <= 2 and bool(
                        jaw_post_t["straddled"]
                    ):
                        q_live_pt = self.env.get_arm_qpos(arm).copy()
                        q_arm = q_live_pt + 0.55 * (q_arm - q_live_pt)

            open_frac = approach_open
            one_sided_ticks = 0
            closed_hold_ticks = 0
            for _ in range(70 if is_90cm else 65):
                intact_now = int(self.env.get_seam_state(flash_side)["intact"])
                if intact_now == 0:
                    return True, q_arm, open_frac
                if float(self.env.task._filtered_tank_fn.get(arm, 0.0)) > 36.0:
                    break
                jaw = self.env.get_jaw_straddle(arm, flash_side)
                straddled = bool(jaw["straddled"])
                n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
                fn = float(jaw["total_force_n"])
                g_meas = float(self.env.read_gripper_open_frac()[0])
                if straddled and fn >= 180.0 and open_frac <= 0.25 and g_meas <= 0.38:
                    if fn > 235.0:
                        open_frac = min(1.0, open_frac + 0.025)
                        self.env.command_arm(arm, q_arm)
                        self.env.command_gripper(arm, open_frac)
                        self._hold_brace_live()
                        step_cb(SkillPhase.CLAMP)
                    break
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
                    d_open = 0.042
                elif fn < 115.0 or open_frac > 0.22:
                    d_open = 0.030
                else:
                    d_open = 0.016
                open_frac = max(0.0, open_frac - d_open)
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self._hold_brace_live()
                step_cb(SkillPhase.CLAMP)
                if open_frac <= 1e-4:
                    closed_hold_ticks += 1
                    if is_90cm:
                        fn_hold_min = (
                            12.0
                            if (
                                intact_now == 1
                                and (attempt == max_retries or use_curtain_straddle)
                            )
                            else 35.0
                        )
                        if (
                            intact_now <= 2
                            and (attempt == max_retries or use_curtain_straddle)
                            and closed_hold_ticks >= 12
                            and g_meas <= 0.24
                            and straddled
                            and fn >= fn_hold_min
                            and (n1 + n2) >= 6
                        ):
                            break
                        if straddled and (
                            (fn >= 170.0 and g_meas <= 0.28)
                            or (
                                closed_hold_ticks >= 10
                                and fn >= 115.0
                                and g_meas <= 0.28
                            )
                            or (
                                intact_now <= 2
                                and closed_hold_ticks >= 14
                                and g_meas <= 0.24
                                and fn >= 40.0
                                and (n1 + n2) >= 10
                            )
                        ):
                            break
                    elif straddled and fn >= 90.0 and g_meas <= 0.28:
                        break

            intact_post = int(self.env.get_seam_state(flash_side)["intact"])
            if intact_post == 0:
                return True, q_arm, open_frac
            n_settle = 2 if (is_90cm and intact_post <= 2) else (6 if is_90cm else 4)
            for _ in range(n_settle):
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self._hold_brace_live()
                step_cb(SkillPhase.CLAMP)

            jaw = self.env.get_jaw_straddle(arm, flash_side)
            n1_f, n2_f = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
            intact_acc = int(self.env.get_seam_state(flash_side)["intact"])
            if intact_acc == 0:
                return True, q_arm, open_frac
            if is_90cm and intact_acc <= 2:
                if intact_acc == 1 and (attempt == max_retries or use_curtain_straddle):
                    min_accept_fn = 12.0
                    min_contacts = 6
                else:
                    min_accept_fn = 40.0 if attempt < max_retries else 35.0
                    min_contacts = 10 if attempt < max_retries else 6
            else:
                min_accept_fn = 105.0 if attempt < max_retries else 50.0
                min_contacts = 10 if attempt == 0 else 4
            g_meas_acc = float(self.env.read_gripper_open_frac()[0])
            if (
                is_90cm
                and intact_acc > 2
                and attempt == 0
                and float(jaw["total_force_n"]) >= 150.0
                and g_meas_acc >= 0.22
                and n1_f >= 3
                and n2_f >= 3
            ):
                min_contacts = 8
            flat_mid_full_straddle = bool(
                is_90cm
                and (not first_approach)
                and col <= 15
                and bool(jaw["straddled"])
                and n1_f >= 12
                and n2_f >= 12
                and float(jaw["total_force_n"]) >= 145.0
            )
            shallow_tip_pinch = bool(
                is_90cm
                and intact_acc > 2
                and attempt < max_retries
                and g_meas_acc < 0.18
                and not flat_mid_full_straddle
            )
            if (
                bool(jaw["straddled"])
                and float(jaw["total_force_n"]) >= min_accept_fn
                and (n1_f + n2_f) >= min_contacts
                and not shallow_tip_pinch
            ):
                return True, q_arm, open_frac

            if attempt < max_retries:
                for _ in range(14):
                    open_frac = min(1.0, open_frac + 0.20)
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self._hold_brace_live()
                    step_cb(SkillPhase.RECOVERY)
                p_cur_b, r_cur_b = self.env.get_site_pose(self.env.tcp_site_id[arm])
                p_sh_l = self.env.data.xpos[self.ik.shoulder_body_id[arm]]
                p_back = p_cur_b - pre_standoff * z_ax
                fwd_b = float(np.dot(p_back - p_sh_l, u_fwd))
                if fwd_b < 0.28:
                    p_back = p_back + (0.28 - fwd_b) * u_fwd
                p_back[2] = max(float(p_cur_b[2]) + 0.018, min_pre_z + 0.012)
                ik_pb = self.ik.solve_arm_ik(
                    arm,
                    p_back,
                    r_cur_b,
                    site_kind="tcp",
                    q_init=q_arm,
                    rot_weight=0.20,
                    max_iters=16,
                    check_clearance=True,
                    allow_tank_contact=False,
                    allow_reseed=False,
                )
                d_sc.qpos[:] = self.env.data.qpos
                d_sc.qpos[qadr] = ik_pb.q
                mujoco.mj_kinematics(self.env.model, d_sc)
                if self._self_min_clearance(d_sc, arm) < 0.020:
                    p_back = (
                        p_back
                        + 0.06 * u_left
                        + np.array([0.0, 0.0, 0.04], dtype=np.float64)
                    )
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
                    max_speed_mps=0.22,
                    pos_tol_m=0.014,
                    rot_tol_rad=0.18,
                    max_steps=30,
                    allow_tank_contact=False,
                    safe_margin=0.016,
                    brace_hold_cb=self._hold_brace_live,
                    q_init=q_arm,
                )
                # Outward-C2b L orientation (Y_tcp = +Z): jaw2 (+Y_tcp) is ABOVE sheet,
                # jaw1 (-Y_tcp) is BELOW sheet!
                # If only lower jaw1 touches -> sheet is BELOW jaw gap -> TCP too HIGH -> LOWER!
                # If only upper jaw2 touches -> sheet is ABOVE jaw gap -> TCP too LOW -> RAISE!
                n1, n2 = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
                at_floor = float(p_bite[2]) <= th + 0.080
                max_eb = 0.044 if (is_90cm and not first_approach) else 0.036
                if n1 > 0 and n2 == 0:
                    if at_floor:
                        extra_bite = min(max_eb, extra_bite + 0.008)
                    else:
                        dz_corr = max(-0.018, dz_corr - 0.009)
                        extra_bite = min(max_eb, extra_bite + 0.005)
                elif n2 > 0 and n1 == 0:
                    dz_corr = min(0.020, dz_corr + 0.008)
                    extra_bite = min(max_eb, extra_bite + 0.005)
                else:
                    extra_bite = min(max_eb, extra_bite + 0.008)
                    dz_corr = float(
                        np.clip(
                            dz_corr + (0.005 if at_floor else -0.005), -0.018, 0.020
                        )
                    )

        return False, q_arm, open_frac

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
        brace_target_n: float,
    ) -> tuple[bool, np.ndarray, float, int]:
        """Force-capped human forehand peel (>=35 deg angle, wrist curl, live brace FF)."""
        v_base = self.cfg.peel_speed_mps * float(
            np.clip(spec.peel_speed_scale, 0.85, 1.20)
        )
        theta_rad = math.radians(float(np.clip(spec.peel_angle_deg, 56.0, 74.0)))

        p_sh = self.env.data.xpos[self.ik.shoulder_body_id[arm]].copy()
        th = float(self.env.station_spec.table_height_m)
        min_z = th + 0.078
        base_pos, u_fwd, u_left, _ = self._get_base_frame()
        out_robot = -u_fwd
        u_right = -u_left

        regrasps = 0
        stall_ticks = 0
        low_force_ticks = 0
        high_resist_ticks = 0
        peak_peel_f_n = 0.0
        flip_accum = 0.0
        v_scale_prev = 0.0
        prev_tear_dmg = 0.0
        tear_seen_this_peel = False
        seam_init = self.env.get_seam_state("pos_y")
        last_broken = int(seam_init["broken"])

        # Pre-seat full jaw force before peel pull so silicone liners hold >=180 N straddle.
        final_hold_seen = False
        final_low_fn_ticks = 0
        for _ in range(5):
            open_frac = max(0.0, open_frac - 0.08)
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            self._hold_brace_live(peel_arm=arm, target_force_n=brace_target_n)
            step_cb(SkillPhase.CLAMP)

        for tick in range(max_steps):
            seam = self.env.get_seam_state("pos_y")
            broken = int(seam["broken"])
            intact = int(seam["intact"])
            if intact == 0:
                return True, q_arm, open_frac, regrasps
            # In Stage 1 (R), stop cleanly at a single unified split (8 seams, before the
            # reinforced col 10 firebreak) so Stage-1 handoff never cascades into cols 10..20
            # and has zero pre-contact hidden-label branching.
            if arm == "R":
                s1_lim = int(stop_broken_target)
                col0_intact = (
                    (0 in seam["active_cols"])
                    and (9 in seam["active_cols"])
                    and (peak_peel_f_n < 52.0)
                )
                if (broken >= s1_lim and not col0_intact) or broken >= s1_lim + 1:
                    return True, q_arm, open_frac, regrasps
                if (
                    self.env.station_spec.kind == StationKind.FRONT_90CM
                    and broken >= 9
                    and (0 not in seam["active_cols"])
                    and stall_ticks >= 45
                ):
                    return True, q_arm, open_frac, regrasps
                if broken >= 6 and (
                    10 not in seam["active_cols"] or 20 not in seam["active_cols"]
                ):
                    return True, q_arm, open_frac, regrasps
            elif broken >= stop_broken_target:
                return True, q_arm, open_frac, regrasps

            # Proactive mid-sheet tear guard in Stage 1 (pos_y tears at span > 0.34 m).
            if arm == "R" and broken >= 7:
                frenet_chk = self.env.get_crack_tip_frenet(
                    "pos_y", from_end=from_end, col_offset=0
                )
                p_tcp_chk, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
                tear_dmg_s1 = float(
                    getattr(self.env.task, "_pos_y_sheet_tear_damage", 0.0)
                )
                if (
                    float(
                        np.linalg.norm(
                            p_tcp_chk
                            - np.asarray(frenet_chk["pos_3"], dtype=np.float64)
                        )
                    )
                    >= 0.325
                    or tear_dmg_s1 >= 0.14
                ):
                    return True, q_arm, open_frac, regrasps

            if broken > last_broken:
                last_broken = broken
                stall_ticks = 0
            else:
                stall_ticks += 1

            frenet = self.env.get_crack_tip_frenet(
                "pos_y", from_end=from_end, col_offset=0
            )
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

            fn_thresh = 1.0 if intact <= 2 else 14.0
            if not straddled or fn_jaw < fn_thresh:
                low_force_ticks += 1
            else:
                low_force_ticks = 0

            tear_dmg = float(getattr(self.env.task, "_pos_y_sheet_tear_damage", 0.0))
            tear_growing = tear_dmg > prev_tear_dmg + 1e-4
            prev_tear_dmg = tear_dmg
            if tear_dmg >= 0.015:
                tear_seen_this_peel = True
            is_90cm_l = (
                arm == "L" and self.env.station_spec.kind == StationKind.FRONT_90CM
            )
            if is_90cm_l and intact <= 1:
                if straddled and fn_jaw >= 30.0:
                    final_hold_seen = True
                    final_low_fn_ticks = 0
                else:
                    final_low_fn_ticks += 1
                final_seam_hold = (straddled and fn_jaw >= 30.0) or (
                    final_hold_seen and final_low_fn_ticks < 5
                )
            else:
                final_hold_seen = False
                final_low_fn_ticks = 0
                final_seam_hold = False
            max_reach_m = 0.94 if final_seam_hold else (0.88 if intact <= 4 else 0.82)
            f_w_chk0, _ = _ext_wrench_world(self.env, arm)
            f_mag_chk0 = float(np.linalg.norm(f_w_chk0))
            if f_mag_chk0 > peak_peel_f_n:
                peak_peel_f_n = f_mag_chk0
            if f_mag_chk0 >= 42.0 and stall_ticks >= 4:
                high_resist_ticks += 1
            stiff_alpha = float(np.clip(high_resist_ticks / 12.0, 0.0, 1.0))
            f_soft = (
                self.cfg.f_soft_base_n
                + (self.cfg.f_soft_stiff_n - self.cfg.f_soft_base_n) * stiff_alpha
            )
            f_cap = (
                self.cfg.f_cap_base_n
                + (self.cfg.f_cap_stiff_n - self.cfg.f_cap_base_n) * stiff_alpha
            )
            if tear_dmg > 0.01 or (is_90cm_l and tear_seen_this_peel):
                f_tear_safe = 20.5 if is_90cm_l else 21.0
            else:
                stall_ramp = float(np.clip(stall_ticks / 22.0, 0.0, 1.0))
                f_tear_max = 34.0 if intact <= 2 else 28.5
                if is_90cm_l and span > 0.325:
                    # Near the 0.34 m tear span, cap f_tear_safe strictly below the
                    # warm-sheet tear cliff (26.0 N for regraspable cols >= 4) so
                    # rapid_tear_unload fires before a 1-tick damage spike tears it.
                    regraspable_cols = (
                        bool(seam["active_cols"])
                        and max(int(c) for c in seam["active_cols"]) >= 4
                    )
                    f_tear_hi = 25.5 if regraspable_cols else f_tear_max
                    f_tear_safe = 21.5 + (f_tear_hi - 21.5) * stall_ramp
                else:
                    f_tear_safe = 22.0 + (f_tear_max - 22.0) * max(
                        stiff_alpha, stall_ramp
                    )
            unstraddled_loaded = (
                arm == "R"
                and broken == 0
                and (not straddled)
                and low_force_ticks >= 8
                and f_mag_chk0 >= 15.0
            )
            if allow_regrasps <= 0:
                stall_lim = (
                    240 if (broken == 0 and straddled and fn_jaw >= 110.0) else 185
                )
                need_regrasp = (
                    low_force_ticks >= 24
                    or unstraddled_loaded
                    or stall_ticks >= stall_lim
                )
            else:
                # Never voluntarily drop a strong live straddle clamp on a post-pop healing
                # tear_dmg transient (f_mag < f_tear_safe) or on the final far-right cols 0..2
                # (tucked behind the right hull where L cannot regrasp safely); regulate
                # tension below the tear threshold instead.
                last_far_right_col = (
                    arm == "L"
                    and intact <= 2
                    and bool(seam["active_cols"])
                    and max(int(c) for c in seam["active_cols"]) <= 2
                    and straddled
                    and fn_jaw >= 80.0
                )
                tear_need_regrasp = (
                    (not last_far_right_col)
                    and (
                        not final_seam_hold
                        or (
                            bool(seam["active_cols"])
                            and max(int(c) for c in seam["active_cols"]) >= 4
                        )
                    )
                    and (
                        (
                            tear_dmg >= 0.16
                            and (tear_growing or f_mag_chk0 >= f_tear_safe)
                        )
                        or tear_dmg >= 0.26
                    )
                )
                need_regrasp = (
                    low_force_ticks >= 18
                    or unstraddled_loaded
                    or tear_need_regrasp
                    or reach_dist > max_reach_m
                    or stall_ticks >= 195
                )
            if need_regrasp:
                # In Stage 1, once >= 4 seams have already detached cleanly, hand off directly
                # to Stage 2 L (which holds ~220 N on col 19) instead of regrasping a loose flap!
                if arm == "R" and broken >= 4 and (0 not in seam["active_cols"]):
                    return True, q_arm, open_frac, regrasps
                if allow_regrasps <= 0 or regrasps >= allow_regrasps:
                    break
                stall_ticks = 0
                low_force_ticks = 0
                flip_accum = 0.0
                final_hold_seen = False
                final_low_fn_ticks = 0

                # Slacken briefly before opening so regrasp never triggers unclamped breaks.
                eff_bt_rg = (
                    min(float(brace_target_n), float(self.brace.target_force_n))
                    if self.brace.active
                    else float(brace_target_n)
                )
                # Check soft-zone drift first (read-only), then lift L clearly away from R
                # BEFORE lifting R +55 mm upward so R_wrist_pitch_link never collides with
                # L_jaw2 when L is sitting right above R at regrasp entry!
                r_needs_soft_lift = bool(
                    is_90cm_l
                    and self.brace.active
                    and self.brace.arm == "R"
                    and self._r_brace_in_soft_zone(inset_m=0.004)
                )
                # Never lift L +14 cm upward while jaws still clamp/pull intact seams
                # (would pick up the tank when R brace is unloaded); slacken & open first.
                l_still_loaded = bool(
                    (straddled and open_frac < 0.70) or f_mag_chk0 >= 6.0
                )
                if is_90cm_l and tear_dmg < 0.08 and not l_still_loaded:
                    _, det_rg, *_ = self.ik.clearance_breakdown(
                        self.env.data, arm, allow_tank_contact=False
                    )
                    if float(det_rg["d_other_arm"]) < 0.095:
                        p_sep0, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
                        p_r_sep, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
                        lat_sep = (
                            0.13
                            if float(np.dot(p_sep0 - p_r_sep, u_left)) >= 0.0
                            else 0.0
                        )
                        p_sep = (
                            p_sep0
                            + lat_sep * u_left
                            + np.array([0.0, 0.0, 0.14 if lat_sep == 0.0 else 0.12])
                        )
                        q_r_still_sep = self.env.get_arm_qpos("R").copy()
                        if r_needs_soft_lift:
                            q_arm = _move_cartesian_guarded(
                                self.env,
                                self.ik,
                                arm,
                                p_sep,
                                None,
                                "tcp",
                                open_frac,
                                SkillPhase.REGRASP,
                                step_cb,
                                max_speed_mps=0.22,
                                pos_tol_m=0.015,
                                rot_tol_rad=0.35,
                                max_steps=26,
                                allow_tank_contact=False,
                                safe_margin=0.016 if lat_sep == 0.0 else 0.004,
                                brace_hold_cb=None,
                                hold_other_arm_q=q_r_still_sep,
                                q_init=q_arm,
                                min_table_clr_m=0.012,
                            )
                        else:
                            d_sc_s = self.ik._scratch
                            qadr_s = self.ik.arm_qpos_idx[arm]
                            sm_sep = 0.016 if lat_sep == 0.0 else 0.004
                            d_oth_start_s = float(det_rg["d_other_arm"])
                            err_int_s = np.zeros(3, dtype=np.float64)
                            site_s = self.env.tcp_site_id[arm]
                            for _ in range(26):
                                d_sc_s.qpos[:] = self.env.data.qpos
                                d_sc_s.qpos[qadr_s] = q_arm
                                mujoco.mj_kinematics(self.env.model, d_sc_s)
                                p_ref_s = d_sc_s.site_xpos[site_s].copy()
                                _, det_prv_s, *_ = self.ik.clearance_breakdown(
                                    d_sc_s, arm, allow_tank_contact=True
                                )
                                d_tbl_prv_s = float(det_prv_s["d_table"])
                                p_live_s, _ = self.env.get_site_pose(site_s)
                                d_p_lv_s = float(np.linalg.norm(p_sep - p_live_s))
                                if d_p_lv_s <= 0.015:
                                    break
                                _, det_lv_s, *_ = self.ik.clearance_breakdown(
                                    self.env.data, arm, allow_tank_contact=True
                                )
                                d_tbl_lv_s = float(det_lv_s["d_table"])
                                d_oth_lv_s = float(det_lv_s["d_other_arm"])
                                # Stop early if vertical separation is actually driving L
                                # toward R's overhead elbow (e.g. R_elbow_yaw_link).
                                if (
                                    d_oth_lv_s < 0.008
                                    and d_oth_lv_s < d_oth_start_s - 0.015
                                ):
                                    break
                                if (
                                    d_p_lv_s < 0.042
                                    and float(np.linalg.norm(p_sep - p_ref_s)) < 0.036
                                ):
                                    st_tr = np.clip(p_sep - p_live_s, -0.008, 0.008)
                                    if st_tr[2] < 0.0:
                                        st_tr[2] = 0.0
                                    err_int_s = np.clip(
                                        err_int_s + 0.16 * st_tr, -0.010, 0.010
                                    )
                                    if err_int_s[2] < 0.0:
                                        err_int_s[2] = 0.0
                                err_s = (p_sep + err_int_s) - p_ref_s
                                d_s = float(np.linalg.norm(err_s))
                                v_s = (
                                    (err_s / d_s) * min(0.22, 6.0 * d_s)
                                    if d_s > 0.0015
                                    else np.zeros(3, dtype=np.float64)
                                )
                                if d_tbl_lv_s < 0.012:
                                    v_s[2] = max(float(v_s[2]), 0.14)
                                elif d_tbl_lv_s < 0.020 and float(v_s[2]) < 0.0:
                                    v_s[2] = 0.04
                                q_nxt_s = self.ik.step_differential_ik(
                                    arm,
                                    v_s,
                                    None,
                                    site_kind="tcp",
                                    dt=0.02,
                                    max_dq_rad=0.060,
                                    check_clearance=True,
                                    allow_tank_contact=False,
                                    q_cur=q_arm,
                                    rot_weight=0.28 if d_s > 0.12 else 0.38,
                                    safe_margin=sm_sep,
                                )
                                d_sc_s.qpos[:] = self.env.data.qpos
                                d_sc_s.qpos[qadr_s] = q_nxt_s
                                mujoco.mj_kinematics(self.env.model, d_sc_s)
                                _, det_nxt_s, *_ = self.ik.clearance_breakdown(
                                    d_sc_s, arm, allow_tank_contact=True
                                )
                                d_tbl_nxt_s = float(det_nxt_s["d_table"])
                                if d_tbl_nxt_s < 0.012 and d_tbl_nxt_s < d_tbl_prv_s:
                                    q_nxt_s = q_arm
                                q_arm = q_nxt_s
                                self.env.command_arm(arm, q_arm)
                                self.env.command_gripper(arm, open_frac)
                                self._hold_brace_live(target_force_n=eff_bt_rg)
                                step_cb(SkillPhase.REGRASP)

                r_lifted_for_recenter = False
                q_r_hover_hold: np.ndarray | None = None
                if r_needs_soft_lift and not l_still_loaded:
                    q_l_still = self.env.get_arm_qpos("L").copy()
                    p_r0, r_r0 = self.env.get_site_pose(self.env.tcp_site_id["R"])
                    p_r_up = p_r0 + np.array([0.0, 0.0, 0.055], dtype=np.float64)
                    q_r_hover_hold = _move_cartesian_guarded(
                        self.env,
                        self.ik,
                        "R",
                        p_r_up,
                        r_r0,
                        "tcp",
                        0.0,
                        SkillPhase.REGRASP,
                        step_cb,
                        max_speed_mps=0.22,
                        pos_tol_m=0.012,
                        rot_tol_rad=0.22,
                        max_steps=20,
                        allow_tank_contact=True,
                        safe_margin=0.012,
                        hold_other_arm_q=q_l_still,
                        q_init=self.env.get_arm_qpos("R").copy(),
                    )
                    r_lifted_for_recenter = True

                def _rg_hold_r() -> None:
                    if r_lifted_for_recenter and q_r_hover_hold is not None:
                        self.env.command_arm("R", q_r_hover_hold)
                        self.env.command_gripper("R", 0.0)
                    else:
                        self._hold_brace_live(target_force_n=eff_bt_rg)

                if (not r_lifted_for_recenter) and float(
                    np.linalg.norm(_ext_wrench_world(self.env, arm)[0])
                ) >= 4.0:
                    q_arm = self._slacken_peel_tension(
                        arm, q_arm, open_frac, step_cb, eff_bt_rg
                    )
                else:
                    q_arm = self.env.get_arm_qpos(arm).copy()

                def _step_away_from_other_arm(
                    q_cur_in: np.ndarray, d_oth_cur: float
                ) -> tuple[np.ndarray, float]:
                    """Pick the 3D escape velocity that strictly maximizes d_other_arm."""
                    z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    esc_dirs = (
                        0.16 * u_left,
                        -0.16 * u_left,
                        0.16 * u_fwd,
                        -0.16 * u_fwd,
                        0.16 * z_up,
                        -0.12 * z_up,
                        0.12 * u_left + 0.12 * z_up,
                        -0.12 * u_left + 0.12 * z_up,
                        0.12 * u_fwd + 0.12 * z_up,
                        -0.12 * u_fwd + 0.12 * z_up,
                        0.12 * u_left - 0.10 * u_fwd,
                        -0.12 * u_left - 0.10 * u_fwd,
                    )
                    d_sc_e = self.ik._scratch
                    qadr_e = self.ik.arm_qpos_idx[arm]
                    best_q = q_cur_in
                    best_d = d_oth_cur
                    q_live_e = self.env.get_arm_qpos(arm).copy()
                    for v_esc_e in esc_dirs:
                        q_try_e = self.ik.step_differential_ik(
                            arm,
                            v_esc_e,
                            None,
                            site_kind="tcp",
                            dt=0.02,
                            max_dq_rad=0.048,
                            check_clearance=False,
                            allow_tank_contact=False,
                            q_cur=q_live_e,
                            rot_weight=0.0,
                        )
                        d_sc_e.qpos[:] = self.env.data.qpos
                        d_sc_e.qpos[qadr_e] = q_try_e
                        mujoco.mj_kinematics(self.env.model, d_sc_e)
                        _, det_e, *_ = self.ik.clearance_breakdown(
                            d_sc_e, arm, allow_tank_contact=False
                        )
                        d_oe = float(det_e["d_other_arm"])
                        if (
                            d_oe > best_d + 1e-4
                            and float(det_e["d_torso"]) >= 0.015
                            and float(det_e["d_table"]) >= 0.014
                            and float(det_e["d_tank_metal"]) >= 0.005
                            and float(det_e["d_tank_non_hand"]) >= 0.005
                            and self._self_min_clearance(d_sc_e, arm) >= 0.014
                        ):
                            best_d = d_oe
                            best_q = q_try_e
                    return best_q, best_d

                if is_90cm_l:
                    for _ in range(30):
                        _, det_pre_op, *_ = self.ik.clearance_breakdown(
                            self.env.data, arm, allow_tank_contact=False
                        )
                        d_oth_pre = float(det_pre_op["d_other_arm"])
                        if d_oth_pre >= 0.105:
                            break
                        q_next_e, d_next_e = _step_away_from_other_arm(q_arm, d_oth_pre)
                        if d_next_e <= d_oth_pre + 1e-4:
                            break
                        q_arm = q_next_e
                        self.env.command_arm(arm, q_arm)
                        self.env.command_gripper(arm, open_frac)
                        _rg_hold_r()
                        step_cb(SkillPhase.REGRASP)

                open_ticks_done = 0
                for _ in range(32):
                    if open_ticks_done >= 16 and open_frac >= 0.99:
                        break
                    allow_open_step = True
                    open_inc = 0.18
                    if is_90cm_l:
                        _, det_j, *_ = self.ik.clearance_breakdown(
                            self.env.data, arm, allow_tank_contact=False
                        )
                        d_oth_j = float(det_j["d_other_arm"])
                        if d_oth_j < 0.048:
                            q_next_j, d_next_j = _step_away_from_other_arm(
                                q_arm, d_oth_j
                            )
                            if d_next_j > d_oth_j + 1e-4:
                                q_arm = q_next_j
                            open_inc = 0.10
                            if d_oth_j < 0.036:
                                allow_open_step = False
                        elif d_oth_j >= 0.080 and (
                            float(det_j["d_torso"]) < 0.018
                            or self._self_min_clearance(self.env.data, arm) < 0.018
                        ):
                            q_arm = self.ik.step_differential_ik(
                                arm,
                                0.08 * u_fwd
                                + 0.06 * u_left
                                + np.array([0.0, 0.0, 0.05], dtype=np.float64),
                                None,
                                site_kind="tcp",
                                dt=0.02,
                                max_dq_rad=0.036,
                                check_clearance=True,
                                allow_tank_contact=False,
                                q_cur=q_arm,
                                rot_weight=0.0,
                                safe_margin=0.020,
                            )
                    if allow_open_step:
                        open_frac = min(1.0, open_frac + open_inc)
                        open_ticks_done += 1
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    _rg_hold_r()
                    step_cb(SkillPhase.REGRASP)

                p_cur_r, r_cur_r = self.env.get_site_pose(self.env.tcp_site_id[arm])
                side_out = u_left if arm == "L" else u_right
                side_ret_m = 0.08 if is_90cm_l else 0.05
                p_ret = p_cur_r + side_ret_m * side_out + np.array([0.0, 0.0, 0.14])
                fwd_ret = float(np.dot(p_ret - p_sh, u_fwd))
                if fwd_ret < 0.36:
                    p_ret = p_ret + (0.36 - fwd_ret) * u_fwd
                q_arm = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_ret,
                    r_cur_r,
                    "tcp",
                    1.0,
                    SkillPhase.REGRASP,
                    step_cb,
                    max_speed_mps=0.22,
                    pos_tol_m=0.018,
                    rot_tol_rad=0.25,
                    max_steps=30,
                    allow_tank_contact=False,
                    safe_margin=0.032 if is_90cm_l else 0.020,
                    brace_hold_cb=_rg_hold_r,
                    q_init=q_arm,
                    min_table_clr_m=0.012,
                )
                if is_90cm_l:
                    self._recenter_stage2_r_brace(
                        q_arm,
                        brace_target_n,
                        step_cb,
                        already_lifted=r_lifted_for_recenter,
                        inset_m=0.004,
                    )
                    if self.brace.active and float(self.brace.target_force_n) < float(
                        brace_target_n
                    ):
                        brace_target_n = float(self.brace.target_force_n)
                if int(self.env.get_seam_state("pos_y")["intact"]) == 0:
                    return True, q_arm, open_frac, regrasps
                intact_before_re = int(self.env.get_seam_state("pos_y")["intact"])
                regrasps += 1
                if arm == "L":
                    ok_re, q_arm, open_frac = self._acquire_left_end_clamp(
                        spec=spec,
                        step_cb=step_cb,
                        max_retries=3 if is_90cm_l else 2,
                        first_approach=False,
                    )
                    if (
                        (not ok_re)
                        and is_90cm_l
                        and regrasps < allow_regrasps
                        and 0
                        < int(self.env.get_seam_state("pos_y")["intact"])
                        < intact_before_re
                    ):
                        # Seams broke during regrasp approach, shifting the active tip;
                        # open cleanly, retract, recenter R, and spend the remaining
                        # regrasp budget on the newly exposed tip.
                        for _ in range(12):
                            open_frac = min(1.0, open_frac + 0.18)
                            self.env.command_arm(arm, q_arm)
                            self.env.command_gripper(arm, open_frac)
                            self._hold_brace_live(target_force_n=brace_target_n)
                            step_cb(SkillPhase.REGRASP)
                        p_r2, r_r2 = self.env.get_site_pose(self.env.tcp_site_id[arm])
                        p_ret2 = (
                            p_r2
                            + np.array([0.0, 0.0, 0.08], dtype=np.float64)
                            - 0.06 * u_fwd
                        )
                        q_arm = _move_cartesian_guarded(
                            self.env,
                            self.ik,
                            arm,
                            p_ret2,
                            r_r2,
                            "tcp",
                            1.0,
                            SkillPhase.REGRASP,
                            step_cb,
                            max_speed_mps=0.22,
                            pos_tol_m=0.018,
                            rot_tol_rad=0.25,
                            max_steps=25,
                            allow_tank_contact=False,
                            safe_margin=0.030,
                            brace_hold_cb=self._hold_brace_live,
                            q_init=q_arm,
                            min_table_clr_m=0.012,
                        )
                        self._recenter_stage2_r_brace(
                            q_arm,
                            brace_target_n,
                            step_cb,
                            already_lifted=False,
                            inset_m=0.004,
                        )
                        regrasps += 1
                        ok_re, q_arm, open_frac = self._acquire_left_end_clamp(
                            spec=spec,
                            step_cb=step_cb,
                            max_retries=3,
                            first_approach=False,
                        )
                else:
                    ok_re, q_arm, open_frac = self._acquire_right_end_clamp(
                        spec=spec,
                        step_cb=step_cb,
                        max_retries=(
                            2
                            if (
                                self.env.station_spec.kind == StationKind.FRONT_90CM
                                and 0 in seam["active_cols"]
                            )
                            else 1
                        ),
                        first_approach=False,
                    )
                if not ok_re:
                    break
                flip_accum = 0.0
                continue

            f_w, t_site = _ext_wrench_world(self.env, arm)
            f_mag = float(np.linalg.norm(f_w))
            t_mag = float(np.linalg.norm(t_site))
            _, _, _, tilt_deg = self.env.get_tank_pose_se2()

            eff_theta = theta_rad
            if tilt_deg > 1.2:
                eff_theta = min(math.radians(74.0), eff_theta + 0.12)

            if arm == "L":
                # Stage 2 (Left arm): ALWAYS keep peel angle >= 40 deg (z_comp >= 0.65)
                # so cols 12..20 NEVER trigger the 1.65x pos_y_corner_inplane_lock_mult,
                # pop corner col 20 first (-t_seam), then sweep cleanly above tank crown!
                active_set = seam["active_cols"]
                # After a middle-column regrasp (col 10..12), remaining seams often lie
                # to the left (-t_seam = +u_fwd, +u_left) of L's TCP; sweeping along
                # -t_seam seats the sheet into L's jaw throat and unzips across the
                # remaining seams instead of backing out of the jaws.
                t_peel = t_seam
                rev_peel = False
                mid_rg_xy: np.ndarray | None = None
                if (
                    is_90cm_l
                    and regrasps >= 1
                    and (20 not in active_set)
                    and (0 not in active_set)
                    and active_set
                ):
                    fmeta_p = self.env.task.flex_sides["pos_y"]
                    v_seam_p = self.env.task.flex_vertices_world("pos_y").reshape(
                        int(fmeta_p["nv"]), int(fmeta_p["nu"]), 3
                    )[0]
                    p_act_mid = np.mean(v_seam_p[list(active_set)], axis=0)
                    if float(np.dot(p_act_mid - p_tcp, -t_seam)) > 0.02:
                        t_peel = -t_seam
                        rev_peel = True
                    d_mid_xy = np.array(
                        [p_act_mid[0] - p_tcp[0], p_act_mid[1] - p_tcp[1], 0.0],
                        dtype=np.float64,
                    )
                    if (
                        (float(r_tcp[2, 2]) > 0.02 or flip_accum > 0.0)
                        and float(np.linalg.norm(d_mid_xy)) > 0.025
                        and float(np.dot(d_mid_xy, u_fwd)) > 0.02
                    ):
                        _, det_mid, *_ = self.ik.clearance_breakdown(
                            self.env.data, arm, allow_tank_contact=False
                        )
                        if float(det_mid["d_other_arm"]) >= 0.085:
                            mid_rg_xy = _normalize(d_mid_xy, t_peel)
                if 20 in active_set:
                    if is_90cm_l and self._last_s2_used_fallback:
                        if stall_ticks >= 25 or regrasps >= 1:
                            peel_dir = _normalize(
                                np.array([0.0, 0.0, 0.88])
                                - 0.18 * t_seam
                                + 0.10 * out_robot,
                                np.array([0.0, 0.0, 1.0]),
                            )
                        else:
                            peel_dir = _normalize(
                                np.array([0.0, 0.0, 0.96])
                                - 0.06 * t_seam
                                + 0.08 * u_fwd,
                                np.array([0.0, 0.0, 1.0]),
                            )
                    elif is_90cm_l and regrasps >= 1:
                        # Retry corner zip-start after a shallow far-reach col-19 slip:
                        # pull UP + LEFT (-t_seam toward col 20, away from R) + gentle
                        # +u_fwd into the jaw throat (zero out_robot -X jaw exit!).
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.94]) - 0.22 * t_seam + 0.12 * u_fwd,
                            np.array([0.0, 0.0, 1.0]),
                        )
                    elif is_90cm_l:
                        # On FRONT_90CM keep zero out_robot (-u_fwd) during corner zip-start
                        # so L never backs out of the col-19 jaw throat before col 20 breaks.
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.94]) - 0.16 * t_seam,
                            np.array([0.0, 0.0, 1.0]),
                        )
                    else:
                        # Corner zip-start: pull UP + slightly LEFT (-t_seam) + mild outward
                        # so col 20 unpeels first even under heavy adhesion without lifting tank!
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.88])
                            - 0.20 * t_seam
                            + 0.16 * out_robot,
                            np.array([0.0, 0.0, 1.0]),
                        )
                elif intact <= 2:
                    # Final 1-2 seams: steep UP + LEFT seats sheet deeper into serrated jaw
                    # throat while popping final seam cleanly without slip-out. When far-right
                    # col 0 is still intact, swing higher + further left (+u_left) so the
                    # cross-tank strip clears R_elbow_yaw_link with ample vertical & lateral margin.
                    if 0 in active_set:
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.90])
                            + 0.44 * u_left
                            + 0.16 * out_robot,
                            np.array([0.0, 0.0, 1.0]),
                        )
                    elif is_90cm_l and (
                        span > 0.320 or (span > 0.305 and tear_dmg >= 0.04)
                    ):
                        d_tip_xy = np.array(
                            [p_tip[0] - p_tcp[0], p_tip[1] - p_tcp[1], 0.0],
                            dtype=np.float64,
                        )
                        u_to_tip = _normalize(d_tip_xy, t_seam)
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.78]) + 0.56 * u_to_tip,
                            np.array([0.0, 0.0, 1.0]),
                        )
                    else:
                        if is_90cm_l and mid_rg_xy is not None:
                            peel_dir = _normalize(
                                np.array([0.0, 0.0, 0.82]) + 0.55 * mid_rg_xy,
                                np.array([0.0, 0.0, 1.0]),
                            )
                        elif is_90cm_l:
                            # Pull steep UP + gentle +t_seam with ZERO out_robot (-X) so L
                            # never slides backward along -Z_tcp out of its own open jaw mouth!
                            # After a draped regrasp, add gentle +u_fwd ONLY when clearly
                            # separated from R, and bias +u_left if close to R_base_housing.
                            fwd_seat = 0.0
                            left_sep = 0.0
                            if regrasps >= 1:
                                _, det_o, *_ = self.ik.clearance_breakdown(
                                    self.env.data, arm, allow_tank_contact=False
                                )
                                d_oth_live = float(det_o["d_other_arm"])
                                if d_oth_live >= 0.085:
                                    fwd_seat = (
                                        0.15
                                        if (intact == 2 and float(p_tcp[2]) < th + 0.20)
                                        else (0.06 if intact == 1 else 0.14)
                                    )
                                elif d_oth_live < 0.055:
                                    left_sep = 0.30
                            peel_raw = (
                                np.array([0.0, 0.0, 0.94])
                                + (0.0 if left_sep > 0.0 else 0.24) * t_peel
                                + fwd_seat * u_fwd
                                + left_sep * u_left
                            )
                            min_fwd_rg = (
                                max(fwd_seat, 0.06)
                                if (regrasps >= 1 and left_sep == 0.0)
                                else fwd_seat
                            )
                            if min_fwd_rg > 0.0 and intact <= 2:
                                # On final 1-2 seams after regrasp (when clear of R),
                                # t_seam has a -u_fwd component that backs L's jaws off
                                # the sheet; keep forward projection >= min_fwd_rg.
                                fwd_p1 = float(np.dot(peel_raw, u_fwd))
                                if fwd_p1 < min_fwd_rg:
                                    peel_raw = peel_raw + (min_fwd_rg - fwd_p1) * u_fwd
                            peel_dir = _normalize(
                                peel_raw,
                                np.array([0.0, 0.0, 1.0]),
                            )
                        else:
                            peel_dir = _normalize(
                                np.array([0.0, 0.0, 0.90])
                                - 0.18 * t_seam
                                + 0.16 * out_robot,
                                np.array([0.0, 0.0, 1.0]),
                            )
                elif float(p_tcp[2]) < th + 0.22:
                    if is_90cm_l and mid_rg_xy is not None:
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.82]) + 0.55 * mid_rg_xy,
                            np.array([0.0, 0.0, 1.0]),
                        )
                    elif is_90cm_l and (
                        self._last_s2_used_fallback or self._last_s2_used_corner_fb
                    ):
                        fwd_cfb = (
                            0.08
                            if (
                                self._last_s2_used_corner_fb
                                and float(r_tcp[2, 1]) >= 0.86
                            )
                            else 0.04
                        )
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.92])
                            + 0.24 * t_peel
                            + fwd_cfb * u_fwd,
                            np.array([0.0, 0.0, 1.0]),
                        )
                    elif rev_peel:
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.90]) + 0.26 * t_peel + 0.06 * u_fwd,
                            np.array([0.0, 0.0, 1.0]),
                        )
                    else:
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.88])
                            + 0.24 * t_peel
                            + (0.04 if is_90cm_l else 0.16) * out_robot,
                            np.array([0.0, 0.0, 1.0]),
                        )
                elif float(p_tcp[2]) < th + 0.44:
                    # Climb cleanly above tank crown & R brace while sweeping along +t_seam.
                    # On FRONT_90CM keep outward (-u_fwd) pull at 0.0 so L never yanks
                    # backward along -Z_tcp and slips the flash out the open jaw mouth!
                    if is_90cm_l and mid_rg_xy is not None:
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.84]) + 0.50 * mid_rg_xy,
                            np.array([0.0, 0.0, 1.0]),
                        )
                    elif is_90cm_l:
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.95]) + 0.26 * t_peel,
                            np.array([0.0, 0.0, 1.0]),
                        )
                    else:
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.82])
                            + 0.38 * t_seam
                            + 0.26 * out_robot,
                            np.array([0.0, 0.0, 1.0]),
                        )
                else:
                    # High crown sweep: >= 48 deg peel angle + clear outward offset so
                    # peeling flash tail never drags across R_wrist_pitch / R_elbow_yaw!
                    if is_90cm_l:
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.95]) + 0.28 * t_peel,
                            np.array([0.0, 0.0, 1.0]),
                        )
                    else:
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.78])
                            + 0.40 * t_seam
                            + 0.30 * out_robot,
                            np.array([0.0, 0.0, 1.0]),
                        )
                # Keep >= 22 cm lateral clearance from opposite bracing hand R (and lift high
                # + outward when close so peeling flash tail passes cleanly in front of R elbow!).
                if self.brace.active and self.brace.arm == "R":
                    p_r_pad, _ = self.env.get_site_pose(self.env.pad_site_id["R"])
                    d_right = float(np.dot(p_tcp - p_r_pad, u_right))
                    v_right = float(np.dot(peel_dir, u_right))
                    if is_90cm_l:
                        # On FRONT_90CM, R's housing/wrist extends ~16 cm behind R_pad, so
                        # keep >= 22 cm lateral margin with purely vertical +Z lift (zero
                        # -X out_robot pull), backed by the dedicated d_other_arm guard below.
                        if (
                            d_right > -0.22
                            and float(p_tcp[2]) < float(p_r_pad[2]) + 0.30
                            and v_right > 0.0
                        ):
                            peel_clean = peel_dir - v_right * u_right
                            peel_clean[2] = max(float(peel_clean[2]), 0.98)
                            peel_dir = _normalize(
                                peel_clean,
                                np.array([0.0, 0.0, 1.0]),
                            )
                    elif (
                        d_right > -0.22
                        and float(p_tcp[2]) < float(p_r_pad[2]) + 0.28
                        and v_right > 0.0
                    ):
                        peel_clean = peel_dir - v_right * u_right
                        peel_clean[2] = max(float(peel_clean[2]), 0.84)
                        peel_dir = _normalize(
                            peel_clean + 0.28 * out_robot, np.array([0.0, 0.0, 1.0])
                        )
                # Prevent L from pulling backward (-u_fwd) into L_shoulder_roll_link on ultra-close poses.
                fwd_sh_l = float(np.dot(p_tcp - p_sh, u_fwd))
                if fwd_sh_l < 0.30:
                    fwd_p = float(np.dot(peel_dir, u_fwd))
                    if fwd_p < 0.06:
                        peel_dir = _normalize(
                            peel_dir + (0.06 - fwd_p) * u_fwd + 0.14 * u_left,
                            np.array([0.0, 0.0, 1.0]),
                        )
            else:
                # Stage 1 (Right arm on front-right nose col 5/4):
                # While right hook cols 0..4 are still intact, t_seam points backward (-u_fwd)
                # off the jaw lip; pull UP + LEFT + slightly INWARD (+u_fwd) so the sheet stays
                # locked deep inside the serrated throat as cols 0..4 pop, then sweep UP + LEFT!
                if broken >= 4 and (0 in seam["active_cols"]):
                    # Right corner col 0 remained intact after cols 2..5 popped: pull UP +
                    # gently RIGHT (-u_left) to unzip col 0 cleanly before Stage-2 handoff.
                    peel_dir = _normalize(
                        np.array([0.0, 0.0, 0.90]) - 0.28 * u_left,
                        np.array([0.0, 0.0, 1.0]),
                    )
                elif broken < 5:
                    # Pull UP + LEFT + gentle -u_fwd (toward robot) so stiff Stage-1 pulls
                    # never shove the tank +50 mm away (+u_fwd) out of Stage-2 R's reach.
                    peel_dir = _normalize(
                        np.array([0.0, 0.0, 0.87]) + 0.46 * u_left - 0.16 * u_fwd,
                        np.array([0.0, 0.0, 1.0]),
                    )
                else:
                    n_peel = _normalize(
                        0.95 * n_sheet - 0.06 * n_out,
                        np.array([0.0, 0.0, 1.0]),
                    )
                    peel_dir = _normalize(
                        math.cos(eff_theta) * t_seam + math.sin(eff_theta) * n_peel,
                        np.array([0.0, 0.0, 1.0]),
                    )
                    # Cap forward push (+u_fwd <= 0.0) so cols 5..8 never push the tank away
                    # from Stage-2 R while preventing excessive -u_fwd pull into torso.
                    fwd_comp = float(np.dot(peel_dir, u_fwd))
                    min_fwd_c = (
                        0.02 if float(np.dot(p_tcp - p_sh, u_fwd)) < 0.36 else -0.10
                    )
                    if fwd_comp < min_fwd_c:
                        peel_dir = peel_dir + (min_fwd_c - fwd_comp) * u_fwd
                    elif fwd_comp > 0.0:
                        peel_dir = peel_dir - fwd_comp * u_fwd
                    if peel_dir[2] < 0.65:
                        peel_dir[2] = 0.68
                    peel_dir = _normalize(peel_dir, np.array([0.0, 0.0, 1.0]))

            if f_mag <= f_soft:
                v_target = 1.0
            elif f_mag < f_cap:
                v_target = max(
                    0.18, 1.0 - 0.82 * (f_mag - f_soft) / max(f_cap - f_soft, 1.0)
                )
            else:
                v_target = -0.32 * min(1.0, (f_mag - f_cap) / 10.0)

            tau_soft = 17.5
            if t_mag > tau_soft:
                v_target = min(
                    v_target, max(0.20, 1.0 - 0.78 * (t_mag - tau_soft) / 3.0)
                )
            if tilt_deg > 1.7:
                v_target = min(v_target, 0.15)
            # Keep Stage-2 sheet tension below tear threshold when span > 0.31 m.
            rapid_tear_unload = False
            if arm == "L" and span > 0.31:
                if (tear_dmg >= 0.08 and tear_growing) or (
                    is_90cm_l and span > 0.335 and f_mag > f_tear_safe + 3.0
                ):
                    v_target = min(v_target, -1.0)
                    rapid_tear_unload = True
                elif tear_dmg >= (
                    0.04 if is_90cm_l else 0.10
                ) or f_mag > f_tear_safe + (1.0 if is_90cm_l else 2.0):
                    v_target = min(v_target, 0.0)
                elif f_mag > f_tear_safe:
                    v_target = min(v_target, 0.25)
            # Never keep pulling hard with an unstraddled single jaw before first seam
            # break in Stage 1 (prevents hooking & ripping seams unclamped before regrasp).
            if arm == "R" and broken == 0 and (not straddled) and low_force_ticks >= 3:
                v_target = min(v_target, 0.0)

            v_scale = (
                0.55 * v_scale_prev + 0.45 * v_target if v_target >= 0.0 else v_target
            )
            v_scale_prev = v_scale

            if rapid_tear_unload:
                d_rel = np.array(
                    [
                        p_tip[0] - p_tcp[0],
                        p_tip[1] - p_tcp[1],
                        min(0.0, p_tip[2] - p_tcp[2]),
                    ],
                    dtype=np.float64,
                )
                u_rel = _normalize(
                    0.65 * _normalize(-f_w, d_rel)
                    + 0.35 * _normalize(d_rel, -peel_dir),
                    -peel_dir,
                )
                if float(p_tcp[2]) < min_z + 0.015 and float(u_rel[2]) < 0.0:
                    u_rel[2] = 0.0
                    u_rel = _normalize(u_rel, d_rel)
                v_cmd = (0.18 if tear_dmg >= 0.08 else 0.11) * u_rel
            elif v_scale >= 0.0:
                if arm == "R":
                    if broken == 0:
                        speed_boost = 1.15
                    elif (
                        broken >= 8
                        and self.env.station_spec.kind == StationKind.FRONT_90CM
                    ):
                        speed_boost = 0.40
                    elif broken >= 6:
                        speed_boost = 0.48
                    else:
                        speed_boost = 0.80
                else:
                    speed_boost = (
                        1.20 if intact <= 2 else (1.10 if intact <= 4 else 1.0)
                    )
                    if is_90cm_l and span > 0.325 and f_mag > 16.0:
                        speed_boost = min(speed_boost, 0.55)
                v_cmd = (v_base * speed_boost * v_scale) * peel_dir
            else:
                v_cmd = _overload_unload_velocity(
                    f_w, peel_dir, out_robot, v_scale, float(p_tcp[2]), min_z
                )

            if p_tcp[2] < min_z and v_cmd[2] < 0.0:
                v_cmd[2] = 0.03

            # Coordinated upward wrist curl for Stage-1 R (keeps col 5 seated during
            # initial right-half peel); on Stage-2 L middle-column regrasps (regrasps >= 1,
            # col 20 already peeled), apply downward capstan wrist-wrap (-X_tcp) so upward-
            # coaxially clamped draped sheets wrap over the serrated upper jaw instead of
            # sliding straight out the jaw gap.
            if (
                arm == "R"
                and float(p_tcp[2]) > th + 0.15
                and v_scale > 0.20
                and t_mag < 13.0
                and flip_accum < min(self.cfg.wrist_flip_max_rad, 0.55)
            ):
                z_tcp = r_tcp[:, 2]
                flip_axis = _normalize(np.cross(z_tcp, peel_dir), r_tcp[:, 0])
                w_rate = self.cfg.wrist_flip_rate_radps * min(1.0, v_scale)
                w_cmd = w_rate * flip_axis
                flip_accum += w_rate * 0.02
            elif (
                is_90cm_l
                and (20 in active_set)
                and self._last_s2_used_corner_fb
                and v_scale > 0.20
                and t_mag < 13.0
                and float(r_tcp[2, 1]) > 0.35
                and float(r_tcp[2, 2]) < 0.25
            ):
                # Counteract MIT downward wrist droop during Stage-2 L corner zip-start
                # on non-Tier-1 corner fallback clamps by curling +Z_tcp upward (-X_tcp).
                w_rate_c = 0.95 * min(1.0, v_scale)
                w_cmd = -w_rate_c * r_tcp[:, 0]
            elif (
                is_90cm_l
                and regrasps >= 1
                and (20 not in active_set)
                and (0 not in active_set)
                and v_scale > 0.20
                and t_mag < 13.0
                and float(r_tcp[2, 1]) > 0.35
                and (
                    (intact <= 2 and stall_ticks >= 15 and float(r_tcp[2, 2]) < 0.15)
                    or (
                        (
                            (
                                float(r_tcp[2, 2]) > 0.02
                                and (
                                    stall_ticks >= 22
                                    or (stall_ticks >= 6 and f_mag >= 17.5)
                                )
                            )
                            or (flip_accum > 0.0 and float(r_tcp[2, 2]) < 0.36)
                        )
                        and float(r_tcp[2, 2]) < 0.36
                        and flip_accum < 1.45
                    )
                )
            ):
                w_rate_l = (
                    0.95 if (intact <= 2 and float(r_tcp[2, 2]) < 0.15) else 1.25
                ) * min(1.0, v_scale)
                w_cmd = -w_rate_l * r_tcp[:, 0]
                flip_accum += w_rate_l * 0.02
            else:
                w_cmd = np.zeros(3, dtype=np.float64)

            # Drop PD spring windup onto live physical posture immediately on rapid tear
            # unload so elastic tension falls below the 24 N warm tear threshold in 1 tick
            # instead of waiting 5-10 ticks for accumulated spring lag to unwind.
            q_ik_base = (
                self.env.get_arm_qpos(arm).copy() if rapid_tear_unload else q_arm
            )
            q_next = self.ik.step_differential_ik(
                arm,
                v_cmd,
                w_cmd,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.044 if f_mag > 42.0 else 0.050,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_ik_base,
                rot_weight=0.26,
                safe_margin=0.018 if arm == "L" else 0.014,
            )
            # Intra-arm self-collision guard (< 30 us): deflect away from shoulder/torso
            # before a close-in peel pulls the wrist into L/R_shoulder_roll_link.
            d_sc_p = self.ik._scratch
            qadr_p = self.ik.arm_qpos_idx[arm]
            d_sc_p.qpos[:] = self.env.data.qpos
            d_sc_p.qpos[qadr_p] = q_next
            mujoco.mj_kinematics(self.env.model, d_sc_p)
            c_self_nxt = self._self_min_clearance(d_sc_p, arm)
            c_self_live = self._self_min_clearance(self.env.data, arm)
            if is_90cm_l:
                _, det_oth_nxt, *_ = self.ik.clearance_breakdown(
                    d_sc_p, arm, allow_tank_contact=False
                )
                _, det_oth_lv, *_ = self.ik.clearance_breakdown(
                    self.env.data, arm, allow_tank_contact=False
                )
                d_oth_nxt = float(det_oth_nxt["d_other_arm"])
                d_oth_lv = float(det_oth_lv["d_other_arm"])
                if min(d_oth_nxt, d_oth_lv) < 0.028:
                    best_q_o = q_arm.copy()
                    best_d_o = -1.0
                    for v_away in (
                        np.array([0.0, 0.0, 0.14], dtype=np.float64) + 0.12 * u_left,
                        np.array([0.0, 0.0, 0.12], dtype=np.float64)
                        + 0.14 * u_left
                        - 0.08 * u_fwd,
                    ):
                        q_try_o = self.ik.step_differential_ik(
                            arm,
                            v_away,
                            np.zeros(3, dtype=np.float64),
                            site_kind="tcp",
                            dt=0.02,
                            max_dq_rad=0.048,
                            check_clearance=True,
                            allow_tank_contact=False,
                            q_cur=q_arm,
                            rot_weight=0.08,
                            safe_margin=0.022,
                        )
                        d_sc_p.qpos[qadr_p] = q_try_o
                        mujoco.mj_kinematics(self.env.model, d_sc_p)
                        _, det_oth_try, *_ = self.ik.clearance_breakdown(
                            d_sc_p, arm, allow_tank_contact=False
                        )
                        d_try = float(det_oth_try["d_other_arm"])
                        if d_try > best_d_o:
                            best_d_o = d_try
                            best_q_o = q_try_o
                    if best_d_o >= d_oth_nxt or d_oth_lv < 0.022:
                        q_next = best_q_o
                    else:
                        q_next = q_arm.copy()
                    d_sc_p.qpos[qadr_p] = q_next
                    mujoco.mj_kinematics(self.env.model, d_sc_p)
                    c_self_nxt = self._self_min_clearance(d_sc_p, arm)
            if c_self_nxt < 0.012 and c_self_live < 0.024:
                d_sc_p.qpos[qadr_p] = q_arm
                mujoco.mj_kinematics(self.env.model, d_sc_p)
                c_self_prv = self._self_min_clearance(d_sc_p, arm)
                if c_self_nxt < c_self_prv:
                    v_safe = v_cmd.copy()
                    fwd_v = float(np.dot(v_safe, u_fwd))
                    if fwd_v < 0.04:
                        v_safe = v_safe + (0.04 - fwd_v) * u_fwd
                    side_esc = u_left if arm == "L" else u_right
                    v_safe = v_safe + 0.04 * side_esc
                    q_try_s = self.ik.step_differential_ik(
                        arm,
                        v_safe,
                        np.zeros(3, dtype=np.float64),
                        site_kind="tcp",
                        dt=0.02,
                        max_dq_rad=0.040,
                        check_clearance=True,
                        allow_tank_contact=False,
                        q_cur=q_arm,
                        rot_weight=0.0 if (is_90cm_l and regrasps >= 1) else 0.15,
                        safe_margin=0.018 if arm == "L" else 0.014,
                    )
                    d_sc_p.qpos[qadr_p] = q_try_s
                    mujoco.mj_kinematics(self.env.model, d_sc_p)
                    if self._self_min_clearance(d_sc_p, arm) >= c_self_prv:
                        q_next = q_try_s
                    elif is_90cm_l and regrasps >= 1:
                        # Unfold wrist upward+outward with zero rot_weight so a close-in
                        # col-10 pull never stalls dead against L_shoulder_roll_link
                        # (keep zero +u_fwd when close to R_sixforce_link!).
                        _, det_u, *_ = self.ik.clearance_breakdown(
                            self.env.data, arm, allow_tank_contact=False
                        )
                        fwd_u = 0.04 if float(det_u["d_other_arm"]) >= 0.095 else 0.0
                        v_unfold = (
                            np.array([0.0, 0.0, 0.09], dtype=np.float64)
                            + fwd_u * u_fwd
                            + 0.08 * side_esc
                        )
                        q_try_u = self.ik.step_differential_ik(
                            arm,
                            v_unfold,
                            None,
                            site_kind="tcp",
                            dt=0.02,
                            max_dq_rad=0.044,
                            check_clearance=True,
                            allow_tank_contact=False,
                            q_cur=q_arm,
                            rot_weight=0.0,
                            safe_margin=0.018,
                        )
                        d_sc_p.qpos[qadr_p] = q_try_u
                        mujoco.mj_kinematics(self.env.model, d_sc_p)
                        if self._self_min_clearance(d_sc_p, arm) >= c_self_prv:
                            q_next = q_try_u
                        else:
                            q_next = q_arm.copy()
                    else:
                        q_next = q_arm.copy()
            if f_mag > f_cap + 2.0 or t_mag > 17.5 or tilt_deg > 2.0:
                q_live = self.env.get_arm_qpos(arm)
                over_f = max(f_mag - (f_cap + 2.0), 0.0)
                over_t = max(t_mag - 17.5, 0.0) * 3.0
                bleed = float(np.clip(0.22 + 0.035 * max(over_f, over_t), 0.22, 0.50))
                q_next = q_next + bleed * (q_live - q_next)
            q_arm = q_next

            # Keep jaws firmly closed throughout peel.
            open_frac = max(0.0, open_frac - 0.05)

            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            self._hold_brace_live(peel_arm=arm, target_force_n=brace_target_n)
            step_cb(SkillPhase.RECOVERY if v_scale < 0.0 else SkillPhase.SEAM_PEEL)

        seam_end = self.env.get_seam_state("pos_y")
        return (
            int(seam_end["broken"]) > int(seam_init["broken"]),
            q_arm,
            open_frac,
            regrasps,
        )

    def _slacken_peel_tension(
        self,
        arm: str,
        q_arm: np.ndarray,
        open_frac: float,
        step_cb: Callable[[SkillPhase], None],
        brace_target_n: float | None = None,
    ) -> np.ndarray:
        """Actively zero elastic flash tension to ~0 N while jaws remain closed (Fix D1).

        Eliminates unclamped recoil seam cascades when opening jaws at Stage-1 handoff.
        """
        th = float(self.env.station_spec.table_height_m)
        min_slack_z = th + 0.120
        # Drop PD spring windup onto live physical posture immediately, then relax purely
        # downward by at most ~16 mm (never pulling away or shoving horizontally into tank!)
        # so elastic sheet tension decays cleanly without breaking extra seams.
        q_arm = self.env.get_arm_qpos(arm).copy()
        p_start, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
        drop_max = (
            0.028
            if (self.env.station_spec.kind == StationKind.FRONT_90CM and arm == "R")
            else 0.018
        )
        z_floor = max(float(p_start[2]) - drop_max, min_slack_z)
        calm_ticks = 0

        for tick_s in range(18):
            f_w, _ = _ext_wrench_world(self.env, arm)
            f_mag = float(np.linalg.norm(f_w))
            p_tcp, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
            if f_mag < 3.0 or tick_s >= 12 or float(p_tcp[2]) <= z_floor:
                calm_ticks += 1
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self._hold_brace_live(peel_arm=arm, target_force_n=brace_target_n)
                step_cb(SkillPhase.RETREAT)
                if calm_ticks >= 4:
                    break
                continue

            calm_ticks = 0
            # Pure gentle downward unload (-Z only): relieves upward peel tension without
            # pushing the closed jaws forward into the tank or ripping adjacent welds!
            v_cmd = np.array([0.0, 0.0, -min(0.06, 0.004 * f_mag)], dtype=np.float64)
            q_arm = self.ik.step_differential_ik(
                arm,
                v_cmd,
                None,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.018,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_arm,
                safe_margin=0.018,
            )
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            self._hold_brace_live(peel_arm=arm, target_force_n=brace_target_n)
            step_cb(SkillPhase.RETREAT)

        return q_arm

    def _release_and_lift_peel_arm(
        self,
        arm: str,
        q_arm: np.ndarray,
        open_frac: float,
        step_cb: Callable[[SkillPhase], None],
        *,
        brace_target_n: float | None = None,
        lift_high: bool = True,
    ) -> np.ndarray:
        """Zero elastic tension, open jaws cleanly, clear flash, and optionally lift high."""
        base_pos, u_fwd, u_left, _ = self._get_base_frame()
        out_robot = -u_fwd
        u_right = -u_left
        th = float(self.env.station_spec.table_height_m)

        seam_rel = self.env.get_seam_state("pos_y")
        intact_rel = int(seam_rel["intact"])
        other_arm = "R" if arm == "L" else "L"
        q_other_hold = (
            self.env.get_arm_qpos(other_arm).copy() if not self.brace.active else None
        )
        if intact_rel > 0:
            q_arm = self._slacken_peel_tension(
                arm, q_arm, open_frac, step_cb, brace_target_n
            )
            # When col 9 is still intact (early stall handoff), never yank closed jaws
            # +7 cm right / +6 cm up (that rips col 9 and drags the tank CCW); only nudge
            # sideways if d_other_arm < 30 mm. Once col 9 is detached, keep full 75 mm separation.
            if self.env.station_spec.kind == StationKind.FRONT_90CM:
                _, det_rel0, *_ = self.ik.clearance_breakdown(
                    self.env.data, arm, allow_tank_contact=False
                )
                col9_intact = 9 in seam_rel["active_cols"]
                sep_thr = 0.030 if col9_intact else 0.075
                if float(det_rel0["d_other_arm"]) < sep_thr:
                    p_sep_r0, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
                    side_sep = u_right if arm == "R" else u_left
                    p_sep_r = (
                        p_sep_r0 + 0.035 * side_sep
                        if col9_intact
                        else (
                            p_sep_r0
                            + 0.07 * side_sep
                            + np.array([0.0, 0.0, 0.06], dtype=np.float64)
                        )
                    )
                    q_arm = _move_cartesian_guarded(
                        self.env,
                        self.ik,
                        arm,
                        p_sep_r,
                        None,
                        "tcp",
                        open_frac,
                        SkillPhase.RETREAT,
                        step_cb,
                        max_speed_mps=0.14 if col9_intact else 0.18,
                        pos_tol_m=0.012 if col9_intact else 0.015,
                        max_steps=12 if col9_intact else 16,
                        allow_tank_contact=False,
                        safe_margin=0.012,
                        brace_hold_cb=(
                            (
                                lambda: self._hold_brace_live(
                                    target_force_n=brace_target_n
                                )
                            )
                            if self.brace.active
                            else None
                        ),
                        hold_other_arm_q=q_other_hold,
                        q_init=q_arm,
                    )
        else:
            # All 21/21 seams detached: hold live qpos stationary (zero snap) before opening jaws.
            q_arm = self.env.get_arm_qpos(arm).copy()

        # 1. Open jaws fully FIRST (immediate command 1.0 + up to 26 ticks = 0.52 s clears
        # worst-case GripperDelayFilter deadtime <= 0.125 s + full 50 mm stroke / 0.140 m/s).
        # After full detachment (intact_rel == 0), once jaws are wide open (>= 0.78) and free
        # of external load (< 1.5 N), proceed promptly so the opposite bracing arm lifts clear
        # before the falling strip reaches its wrist.
        open_frac = 1.0
        arm_grip_idx = 0 if arm == "L" else 1
        for k_open in range(26):
            self.env.command_arm(arm, q_arm)
            self.env.command_gripper(arm, open_frac)
            if self.brace.active:
                self._hold_brace_live(target_force_n=brace_target_n)
            elif q_other_hold is not None:
                self.env.command_arm(other_arm, q_other_hold)
            step_cb(SkillPhase.RETREAT)
            if intact_rel == 0 and k_open >= 12:
                g_open_now = float(self.env.read_gripper_open_frac()[arm_grip_idx])
                f_open_now = float(np.linalg.norm(_ext_wrench_world(self.env, arm)[0]))
                if g_open_now >= 0.78 and f_open_now < 1.5:
                    break

        if intact_rel == 0 and not lift_high:
            # Final drop: strip has just cleared the open jaws; release the opposite brace
            # FIRST (before L's final lift) so the bracing wrist lifts clear of the falling strip
            # while tank tilt stayed anchored throughout jaw opening!
            if self.brace.active:
                self.brace.release(step_cb, hold_other_arm_q=q_arm)
                q_other_hold = self.env.get_arm_qpos(other_arm).copy()
            # Lift gently UP (+45 mm) rather than sweeping the elbow back across the falling strip.
            p_cur_d, r_cur_d = self.env.get_site_pose(self.env.tcp_site_id[arm])
            p_up_d = p_cur_d + np.array([0.0, 0.0, 0.045], dtype=np.float64)
            return _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_up_d,
                r_cur_d,
                "tcp",
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.14,
                pos_tol_m=0.015,
                rot_tol_rad=0.25,
                max_steps=16,
                allow_tank_contact=False,
                safe_margin=0.018,
                stop_on_force_n=12.0,
                brace_hold_cb=self._hold_brace_live if self.brace.active else None,
                hold_other_arm_q=q_other_hold,
                q_init=q_arm,
            )

        # 2. Slide cleanly out of the open jaw gap along -z_horiz + outward-sideways so the
        # open jaw hooks NEVER snag the peeled sheet (and never push +u_fwd back into it!).
        p_sh = self.env.data.xpos[self.ik.shoulder_body_id[arm]]
        side_out = u_right if arm == "R" else u_left
        is_90_s1_r = (
            self.env.station_spec.kind == StationKind.FRONT_90CM
            and arm == "R"
            and intact_rel > 0
        )
        brace_cb_rel = (
            (lambda: self._hold_brace_live(target_force_n=brace_target_n))
            if self.brace.active
            else None
        )
        if is_90_s1_r:
            # On FRONT_90CM Stage-1 R release (lighter neg_y_removed tank), the peeled flap
            # rests on top of lower jaw R_jaw2's serrated ribs. Roll -64 deg about +Z_tcp
            # (tilting D405 camera skyward and turning R_jaw2 edge-on) + drop 26 mm + gentle
            # 25 mm backoff so the flap slides off cleanly without breaking extra seams.
            p_r0, r_r0 = self.env.get_site_pose(self.env.tcp_site_id[arm])
            z_r0 = _normalize(
                np.array([float(r_r0[0, 2]), float(r_r0[1, 2]), 0.0], dtype=np.float64),
                u_fwd,
            )
            ang_u = math.radians(-64.0)
            c_u, s_u = math.cos(ang_u), math.sin(ang_u)
            r_roll = r_r0 @ np.array(
                [[c_u, -s_u, 0.0], [s_u, c_u, 0.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            p_unseat = (
                p_r0 - 0.025 * z_r0 + np.array([0.0, 0.0, -0.026], dtype=np.float64)
            )
            p_unseat[2] = max(float(p_unseat[2]), th + 0.130)
            q_arm = _move_cartesian_guarded(
                self.env,
                self.ik,
                arm,
                p_unseat,
                r_roll,
                "tcp",
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.14,
                max_w_rps=2.8,
                pos_tol_m=0.012,
                rot_tol_rad=0.14,
                max_steps=28,
                allow_tank_contact=False,
                safe_margin=0.018,
                brace_hold_cb=brace_cb_rel,
                hold_other_arm_q=q_other_hold,
                q_init=q_arm,
                min_table_clr_m=0.014,
            )
        for backoff_step in range(3):
            p_cur, r_cur = self.env.get_site_pose(self.env.tcp_site_id[arm])
            z_cur = r_cur[:, 2]
            back_axis = _normalize(
                np.array([float(z_cur[0]), float(z_cur[1]), 0.0], dtype=np.float64),
                u_fwd,
            )
            dist_back = 0.105 if backoff_step == 0 else 0.075
            p_clear = (
                p_cur - dist_back * back_axis + 0.055 * side_out + 0.015 * out_robot
            )
            if arm == "R":
                r_cur_proj = float(np.dot(p_cur - base_pos, u_right))
                r_clr_proj = float(np.dot(p_clear - base_pos, u_right))
                r_lim = max(r_cur_proj + 0.14, 0.42)
                if r_clr_proj > r_lim:
                    p_clear = p_clear - (r_clr_proj - r_lim) * u_right
            else:
                l_clr_proj = float(np.dot(p_clear - base_pos, u_left))
                if l_clr_proj > 0.42:
                    p_clear = p_clear - (l_clr_proj - 0.42) * u_left
            # Keep clear of shoulder without pushing back forward into the sheet:
            # if fwd_off < 0.31, deflect sideways (+side_out) rather than +u_fwd.
            fwd_off = float(np.dot(p_clear - p_sh, u_fwd))
            if fwd_off < 0.31:
                if (
                    backoff_step >= 1
                    and float(np.linalg.norm(_ext_wrench_world(self.env, arm)[0])) < 3.0
                ):
                    break
                deficit = 0.31 - fwd_off
                p_clear = p_clear + 0.55 * deficit * u_fwd + 0.85 * deficit * side_out
            p_clear[2] = max(
                float(p_cur[2])
                + (0.0 if (is_90_s1_r and backoff_step == 0) else 0.010),
                th + 0.130,
            )
            # Verify intra-arm self-clearance (prevents R_wrist_roll <-> R_shoulder_roll on close corners).
            ik_clr_chk = self.ik.solve_arm_ik(
                arm,
                p_clear,
                r_cur,
                site_kind="tcp",
                q_init=q_arm,
                rot_weight=0.20,
                max_iters=16,
                check_clearance=True,
                allow_tank_contact=False,
                allow_reseed=False,
            )
            d_sc_r = self.ik._scratch
            d_sc_r.qpos[:] = self.env.data.qpos
            d_sc_r.qpos[self.ik.arm_qpos_idx[arm]] = ik_clr_chk.q
            mujoco.mj_kinematics(self.env.model, d_sc_r)
            if self._self_min_clearance(d_sc_r, arm) < 0.025:
                p_clear = (
                    p_clear
                    + 0.06 * side_out
                    + np.array([0.0, 0.0, 0.04], dtype=np.float64)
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
                max_speed_mps=0.12 if intact_rel == 0 else 0.14,
                pos_tol_m=0.016,
                rot_tol_rad=0.25,
                max_steps=44,
                allow_tank_contact=False,
                safe_margin=0.018,
                stop_on_force_n=12.0 if intact_rel == 0 else None,
                brace_hold_cb=brace_cb_rel,
                hold_other_arm_q=q_other_hold,
                q_init=q_arm,
            )
            f_w_chk, _ = _ext_wrench_world(self.env, arm)
            p_chk, _ = self.env.get_site_pose(self.env.tcp_site_id[arm])
            verts_chk = self.env.task.flex_vertices_world("pos_y")
            min_flash_d = float(
                np.min(np.linalg.norm(verts_chk - p_chk[None, :], axis=1))
            )
            if float(np.linalg.norm(f_w_chk)) < 0.8 and min_flash_d >= 0.095:
                break

        if not lift_high:
            return q_arm

        # On FRONT_90CM Stage-1 R release, if open jaws still snag the peeled flap
        # (f_w > 3.0 N), drop slightly and slide outward-right BEFORE lifting straight up
        # so open jaws never drag the tank or rip adjacent seams unclamped.
        if is_90_s1_r:
            for _ in range(2):
                f_snag, _ = _ext_wrench_world(self.env, arm)
                jfn_snag = float(
                    self.env.get_jaw_straddle(arm, "pos_y")["total_force_n"]
                )
                if max(float(np.linalg.norm(f_snag)), jfn_snag) <= 3.0:
                    break
                p_sn, r_sn = self.env.get_site_pose(self.env.tcp_site_id[arm])
                z_sn = _normalize(
                    np.array(
                        [float(r_sn[0, 2]), float(r_sn[1, 2]), 0.0], dtype=np.float64
                    ),
                    u_fwd,
                )
                p_free = (
                    p_sn
                    - 0.055 * z_sn
                    + 0.055 * u_right
                    + np.array([0.0, 0.0, -0.022], dtype=np.float64)
                )
                p_free[2] = max(float(p_free[2]), th + 0.125)
                q_arm = _move_cartesian_guarded(
                    self.env,
                    self.ik,
                    arm,
                    p_free,
                    r_sn,
                    "tcp",
                    1.0,
                    SkillPhase.RETREAT,
                    step_cb,
                    max_speed_mps=0.14,
                    pos_tol_m=0.014,
                    rot_tol_rad=0.25,
                    max_steps=26,
                    allow_tank_contact=False,
                    safe_margin=0.018,
                    brace_hold_cb=brace_cb_rel,
                    hold_other_arm_q=q_other_hold,
                    q_init=q_arm,
                    min_table_clr_m=0.012,
                )

        # 3. Lift straight up into high open air (z >= th + 0.48 m).
        p_tcp2, r_tcp2 = self.env.get_site_pose(self.env.tcp_site_id[arm])
        z_lift = max(
            float(p_tcp2[2]) + 0.20, self._max_pos_y_flap_z() + 0.18, th + 0.48
        )
        p_lift = np.array(
            [float(p_tcp2[0]), float(p_tcp2[1]), z_lift], dtype=np.float64
        )
        if arm == "R":
            r_tcp2_proj = float(np.dot(p_tcp2 - base_pos, u_right))
            r_lift_lim = max(r_tcp2_proj, 0.32)
            r_lift_proj = float(np.dot(p_lift - base_pos, u_right))
            if r_lift_proj < 0.30:
                p_lift = p_lift + (0.30 - r_lift_proj) * u_right
            elif r_lift_proj > r_lift_lim:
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
            max_speed_mps=0.28,
            pos_tol_m=0.018,
            rot_tol_rad=0.25,
            max_steps=38,
            allow_tank_contact=False,
            safe_margin=0.018,
            stop_on_force_n=6.0 if is_90_s1_r else None,
            brace_hold_cb=(
                (lambda: self._hold_brace_live(target_force_n=brace_target_n))
                if self.brace.active
                else None
            ),
            q_init=q_arm,
            avoid_flex_sides=("pos_y",),
        )
        return q_arm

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
        """Wrap ``step_cb`` so every command is float32-quantized before stepping."""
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

    def run_episode(
        self,
        spec: EpisodeSpec,
        capture_branch_snapshot: bool = False,
    ) -> RolloutResult:
        """Run full two-stage alternating short-flash removal (all 21/21 seams)."""
        prev_vel_ff = bool(getattr(self.env, "use_vel_ff", False))
        if hasattr(self.env, "set_use_vel_ff"):
            self.env.set_use_vel_ff(True)
        try:
            self.env.reset_episode(spec)
            self.brace.active = False

            init_qpos = self.env.data.qpos.copy()
            init_qvel = self.env.data.qvel.copy()
            init_eq_active = self.env.data.eq_active.astype(np.uint8).copy()

            steps: list[dict[str, Any]] = []

            def _raw_step_cb(phase: SkillPhase) -> None:
                steps.append(self.env.step_control(n_substeps=10, phase=phase))

            step_cb = self._wrap_f32_step_cb(_raw_step_cb)

            # Log 2 settle ticks, then unfold smoothly to high flash-free ready pose.
            for _ in range(2):
                step_cb(SkillPhase.IDLE)
            self._untuck_short_flash_ready(step_cb)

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
        """Execute two-stage short-flash removal starting from the current env state."""
        # Preserve consistent use_vel_ff across the whole tape when continuing a non-empty prefix.
        toggle_vel_ff = (len(steps) == 0) and hasattr(self.env, "set_use_vel_ff")
        prev_vel_ff = bool(getattr(self.env, "use_vel_ff", False))
        if toggle_vel_ff:
            self.env.set_use_vel_ff(True)
        try:
            step_cb = self._wrap_f32_step_cb(step_cb)
            if len(steps) > 0:
                self._base_frame_override = self.env.get_base_frame()
            else:
                self._set_base_frame_from_spec(spec)
            self.brace.active = False
            branch_snapshot: dict[str, Any] | None = None
            total_regrasps = 0
            failure_reason = ""

            if untuck_first:
                self._untuck_short_flash_ready(step_cb)
            q_L_ready = self.env.get_arm_qpos("L").copy()
            q_R_ready = self.env.get_arm_qpos("R").copy()

            # Without the 1.84 kg neg_y counterweight, cantilevered short_X_B tips above ~18.5 N
            # and short_X_A tips above ~34 N. Check observable live seam state (no hidden labels)
            # and keep idle preloads strictly below static tipping limits while _hold_brace_live
            # ramps dynamically during upward peel.
            neg_y_absent = int(self.env.get_seam_state("neg_y")["intact"]) == 0
            self._neg_y_absent = neg_y_absent
            if neg_y_absent:
                brace_f_s1 = 15.8
                brace_f_s2 = 27.0
            else:
                brace_f_s1 = float(
                    np.clip(
                        min(
                            spec.brace_force_target_n, self.cfg.brace_force_s1_default_n
                        ),
                        20.0,
                        self.cfg.brace_force_s1_max_n,
                    )
                )
                brace_f_s2 = float(
                    np.clip(
                        max(
                            spec.brace_force_target_n, self.cfg.brace_force_s2_default_n
                        ),
                        30.0,
                        self.cfg.brace_force_s2_max_n,
                    )
                )

            # =====================================================================
            # STAGE 1: 左压右撕 (Left braces flat crown -> Right forehand-peels right half)
            # =====================================================================
            frenet_r = self.env.get_crack_tip_frenet("pos_y", from_end="neg_x")
            engaged_s1 = self._engage_crown_brace(
                arm="L",
                xy_cands=self.cfg.stage1_brace_cands_xy,
                target_force_n=brace_f_s1,
                step_cb=step_cb,
                hold_other_arm_q=q_R_ready,
                crack_pos=np.asarray(frenet_r["pos_3"], dtype=np.float64),
                peel_lip_pos=np.asarray(frenet_r["lip_pos_3"], dtype=np.float64),
                high_air_pre_transit=True,
            )
            if not engaged_s1:
                failure_reason = "stage1_left_brace_failed"
                return self._finish(
                    spec,
                    steps,
                    init_qpos,
                    init_qvel,
                    init_eq_active,
                    branch_snapshot,
                    total_regrasps,
                    failure_reason,
                )

            ok_r, q_R, open_R = self._acquire_right_end_clamp(
                spec=spec,
                step_cb=step_cb,
                max_retries=2,
            )
            if not ok_r:
                self.brace.release(step_cb, hold_other_arm_q=q_R)
                failure_reason = "stage1_right_clamp_failed"
                return self._finish(
                    spec,
                    steps,
                    init_qpos,
                    init_qvel,
                    init_eq_active,
                    branch_snapshot,
                    total_regrasps,
                    failure_reason,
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
                    "brace_f_s1": float(brace_f_s1),
                    "brace_f_s2": float(brace_f_s2),
                    "brace_state": self.brace.snapshot_controller_state(),
                    "use_vel_ff": bool(getattr(self.env, "use_vel_ff", True)),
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
                brace_f_s1=brace_f_s1,
                brace_f_s2=brace_f_s2,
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
        """Restore a post-Stage-1-clamp snapshot and run a branched two-stage continuation."""
        meta = snap.get("_ctrl_meta") or {}
        prev_vel_ff = bool(getattr(self.env, "use_vel_ff", False))
        target_vel_ff = bool(meta.get("use_vel_ff", True))
        if hasattr(self.env, "set_use_vel_ff"):
            self.env.set_use_vel_ff(target_vel_ff)
        try:
            self._set_base_frame_from_spec(spec)
            self.env.restore_state(snap)
            self._neg_y_absent = int(self.env.get_seam_state("neg_y")["intact"]) == 0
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
            brace_f_s1 = float(
                meta.get(
                    "brace_f_s1",
                    meta.get(
                        "brace_f",
                        np.clip(
                            min(
                                spec.brace_force_target_n,
                                self.cfg.brace_force_s1_default_n,
                            ),
                            20.0,
                            self.cfg.brace_force_s1_max_n,
                        ),
                    ),
                )
            )
            brace_f_s2 = float(
                meta.get(
                    "brace_f_s2",
                    np.clip(
                        spec.brace_force_target_n, 30.0, self.cfg.brace_force_s2_max_n
                    ),
                )
            )
            if "brace_state" in meta:
                self.brace.restore_controller_state(meta["brace_state"])

            def _raw_step_cb(phase: SkillPhase) -> None:
                steps.append(self.env.step_control(n_substeps=10, phase=phase))

            step_cb = self._wrap_f32_step_cb(_raw_step_cb)

            return self._run_post_stage1_clamp(
                spec=spec,
                q_R=q_R,
                open_R=open_R,
                q_L_ready=q_L_ready,
                q_R_ready=q_R_ready,
                brace_f_s1=brace_f_s1,
                brace_f_s2=brace_f_s2,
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
        q_R: np.ndarray,
        open_R: float,
        q_L_ready: np.ndarray,
        q_R_ready: np.ndarray,
        brace_f_s1: float,
        brace_f_s2: float,
        steps: list[dict[str, Any]],
        step_cb: Callable[[SkillPhase], None],
        init_qpos: np.ndarray,
        init_qvel: np.ndarray,
        init_eq_active: np.ndarray,
        branch_snapshot: dict[str, Any] | None,
    ) -> RolloutResult:
        """Execute Stage-1 peel, zero-tension handoff, Stage-2 brace+clamp+peel, and carry-out."""
        total_regrasps = 0
        failure_reason = ""
        is_90cm = self.env.station_spec.kind == StationKind.FRONT_90CM
        s1_target = (
            int(self.cfg.stage1_split_seams_90cm)
            if is_90cm
            else int(self.cfg.stage1_split_seams)
        )
        s1_allow_rg = min(1, int(self.cfg.max_episode_regrasps_90cm)) if is_90cm else 1
        _ok1, q_R, open_R, rg1 = self._peel_stage_with_wrist_flip(
            arm="R",
            from_end="neg_x",
            q_arm=q_R,
            open_frac=open_R,
            spec=spec,
            stop_broken_target=s1_target,
            max_steps=self.cfg.stage1_max_steps,
            allow_regrasps=s1_allow_rg,
            step_cb=step_cb,
            brace_target_n=brace_f_s1,
        )
        total_regrasps += rg1

        # Clean zero-tension handoff: R zeroes elastic load, opens jaws, backs out & lifts high
        # while L holds gentle 18 N on cantilevered short_X_B; then L releases brace cleanly.
        q_R = self._release_and_lift_peel_arm(
            "R",
            q_R,
            open_R,
            step_cb,
            brace_target_n=min(brace_f_s1, 18.0),
            lift_high=True,
        )
        self.brace.release(step_cb, hold_other_arm_q=q_R)
        # Retrace the elbow-down pre-cross joint waypoint (d_torso >= +130 mm) before returning
        # to q_L_ready so L_elbow_yaw_link never swings up near head_pitch_link on retreat.
        q_pre_ret = getattr(self.brace, "_pre_cross_q", None)
        if q_pre_ret is not None:
            _safe_move_joint_guarded(
                self.env,
                self.ik,
                "L",
                q_pre_ret,
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_step_rad=0.055,
                allow_tank_contact=False,
                avoid_flash_zone=True,
                hold_other_arm_q=q_R,
            )
        else:
            base_pos_r1, u_fwd_r1, u_left_r1, _ = self._get_base_frame()
            th_r1 = float(self.env.station_spec.table_height_m)
            p_l_clr = base_pos_r1 + 0.60 * u_fwd_r1 + 0.30 * u_left_r1
            p_l_clr[2] = th_r1 + 0.39
            _move_cartesian_guarded(
                self.env,
                self.ik,
                "L",
                p_l_clr,
                None,
                "tcp",
                1.0,
                SkillPhase.RETREAT,
                step_cb,
                max_speed_mps=0.36,
                pos_tol_m=0.030,
                max_steps=48,
                max_dq_rad=0.055,
                allow_tank_contact=False,
                safe_margin=0.032,
                hold_other_arm_q=q_R,
            )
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

        # =====================================================================
        # STAGE 2: 右压左撕 (Right braces inboard crown -> Left peels remaining -> 21/21!)
        # =====================================================================
        seam_mid = self.env.get_seam_state("pos_y")
        if int(seam_mid["intact"]) > 0:
            frenet_l = self.env.get_crack_tip_frenet("pos_y", from_end="pos_x")
            s2_xy_cands = self._stage2_brace_xy_cands()
            engaged_s2 = self._engage_crown_brace(
                arm="R",
                xy_cands=s2_xy_cands,
                target_force_n=brace_f_s2,
                step_cb=step_cb,
                hold_other_arm_q=q_L,
                crack_pos=np.asarray(frenet_l["pos_3"], dtype=np.float64),
                peel_lip_pos=np.asarray(frenet_l["lip_pos_3"], dtype=np.float64),
                high_air_pre_transit=True,
            )
            if not engaged_s2:
                failure_reason = "stage2_right_brace_failed"
                return self._finish(
                    spec,
                    steps,
                    init_qpos,
                    init_qvel,
                    init_eq_active,
                    branch_snapshot,
                    total_regrasps,
                    failure_reason,
                )

            if int(self.env.get_seam_state("pos_y")["intact"]) == 0:
                self.brace.release(step_cb, hold_other_arm_q=q_L)
            else:
                ok_l, q_L, open_L = self._acquire_left_end_clamp(
                    spec=spec,
                    step_cb=step_cb,
                    max_retries=3,
                    first_approach=True,
                )
                if not ok_l:
                    self.brace.release(step_cb, hold_other_arm_q=q_L)
                    failure_reason = "stage2_left_clamp_failed"
                    return self._finish(
                        spec,
                        steps,
                        init_qpos,
                        init_qvel,
                        init_eq_active,
                        branch_snapshot,
                        total_regrasps,
                        failure_reason,
                    )

                s2_allow_rg = (
                    max(0, int(self.cfg.max_episode_regrasps_90cm) - total_regrasps)
                    if is_90cm
                    else int(self.cfg.stage2_max_regrasps)
                )
                _ok2, q_L, open_L, rg2 = self._peel_stage_with_wrist_flip(
                    arm="L",
                    from_end="pos_x",
                    q_arm=q_L,
                    open_frac=open_L,
                    spec=spec,
                    stop_broken_target=int(seam_mid["total"]),
                    max_steps=(
                        max(self.cfg.stage2_max_steps, 740)
                        if is_90cm
                        else self.cfg.stage2_max_steps
                    ),
                    allow_regrasps=s2_allow_rg,
                    step_cb=step_cb,
                    brace_target_n=brace_f_s2,
                )
                total_regrasps += rg2

                # Safe human-order carry-out: keep R bracing tank through BOTH L carry-out
                # (force-capped <= 22 N so a pinned tail never tugs R, while heavy residual
                # adhesion peels cleanly without ever tilting an unbraced tank) AND L jaw
                # open/backoff, then lift R off the tank last.
                base_pos, u_fwd, u_left, _ = self._get_base_frame()
                th = float(self.env.station_spec.table_height_m)
                p_tcp_L, r_tcp_L = self.env.get_site_pose(self.env.tcp_site_id["L"])
                f_w_carry0, _ = _ext_wrench_world(self.env, "L")
                heavy_adhesion_drag = float(np.linalg.norm(f_w_carry0)) >= 6.0
                fwd_now = float(np.dot(p_tcp_L - base_pos, u_fwd))
                # If peel ended close to L_shoulder_roll_link under residual tension/snap,
                # drop peel PD windup briefly and advance forward (+u_fwd toward drop zone,
                # slacking any adhering tail) before opening jaws so the detached strip never
                # swings back onto L_shoulder_roll_link.
                need_fwd_shoulder_clear = heavy_adhesion_drag and fwd_now < 0.50
                if (
                    self.env.station_spec.kind == StationKind.FRONT_90CM
                    and int(self.env.get_seam_state("pos_y")["intact"]) == 0
                ):
                    # On FRONT_90CM, once all 21/21 seams have detached, hold L stationary
                    # while releasing R brace and parking R clear to q_R_ready FIRST so the
                    # detached 40 cm strip cannot brush R_base_cam_bracket_col during carry
                    # or drop; then carry L clear of L_shoulder_roll and drop cleanly.
                    q_L = self.env.get_arm_qpos("L").copy()
                    _, det_cd, *_ = self.ik.clearance_breakdown(
                        self.env.data, "L", allow_tank_contact=False
                    )
                    if float(det_cd["d_other_arm"]) < 0.15:
                        p_l_up0, r_l_up0 = self.env.get_site_pose(
                            self.env.tcp_site_id["L"]
                        )
                        p_l_up = (
                            p_l_up0
                            + 0.12 * u_left
                            + np.array([0.0, 0.0, 0.14], dtype=np.float64)
                        )
                        q_r_still_cd = self.env.get_arm_qpos("R").copy()
                        q_L = _move_cartesian_guarded(
                            self.env,
                            self.ik,
                            "L",
                            p_l_up,
                            r_l_up0,
                            "tcp",
                            open_L,
                            SkillPhase.CARRY_DROP,
                            step_cb,
                            max_speed_mps=0.18,
                            pos_tol_m=0.018,
                            rot_tol_rad=0.25,
                            max_steps=24,
                            allow_tank_contact=False,
                            safe_margin=0.022,
                            stop_on_force_n=22.0,
                            hold_other_arm_q=q_r_still_cd,
                            q_init=q_L,
                        )
                    if self.brace.active:
                        self._release_brace_safe(step_cb, hold_other_arm_q=q_L)
                    p_r_rel, _ = self.env.get_site_pose(self.env.tcp_site_id["R"])
                    p_r_park = (
                        p_r_rel
                        - 0.18 * u_left
                        + np.array([0.0, 0.0, 0.04], dtype=np.float64)
                    )
                    q_R_park = _move_cartesian_guarded(
                        self.env,
                        self.ik,
                        "R",
                        p_r_park,
                        None,
                        "tcp",
                        1.0,
                        SkillPhase.RETREAT,
                        step_cb,
                        max_speed_mps=0.26,
                        pos_tol_m=0.022,
                        rot_tol_rad=0.35,
                        max_steps=28,
                        allow_tank_contact=False,
                        safe_margin=0.028,
                        hold_other_arm_q=q_L,
                        q_init=self.env.get_arm_qpos("R").copy(),
                    )
                    p_tcp_L, r_tcp_L = self.env.get_site_pose(self.env.tcp_site_id["L"])
                    fwd_now = float(np.dot(p_tcp_L - base_pos, u_fwd))
                    left_now = float(np.dot(p_tcp_L - base_pos, u_left))
                    p_carry = (
                        p_tcp_L
                        + max(0.03, 0.48 - fwd_now) * u_fwd
                        + max(0.10, 0.34 - left_now) * u_left
                        + np.array([0.0, 0.0, 0.12], dtype=np.float64)
                    )
                    left_c = float(np.dot(p_carry - base_pos, u_left))
                    if left_c > 0.44:
                        p_carry = p_carry - (left_c - 0.44) * u_left
                    p_carry[2] = max(float(p_carry[2]), th + 0.54)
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
                        max_speed_mps=0.20,
                        pos_tol_m=0.022,
                        rot_tol_rad=0.25,
                        max_steps=30,
                        allow_tank_contact=False,
                        safe_margin=0.018,
                        stop_on_force_n=22.0,
                        hold_other_arm_q=q_R_park,
                        q_init=q_L,
                    )
                    q_L = self._release_and_lift_peel_arm(
                        "L",
                        q_L,
                        open_L,
                        step_cb,
                        brace_target_n=None,
                        lift_high=False,
                    )
                elif self.env.station_spec.kind == StationKind.FRONT_90CM:
                    # Incomplete abort on FRONT_90CM: open L jaws and lift clear of R
                    # before releasing R brace (no detached strip to carry-drop).
                    q_L = self.env.get_arm_qpos("L").copy()
                    for _ in range(8):
                        open_L = min(1.0, open_L + 0.25)
                        self.env.command_arm("L", q_L)
                        self.env.command_gripper("L", open_L)
                        if self.brace.active:
                            self._hold_brace_live(target_force_n=brace_f_s2)
                        step_cb(SkillPhase.RETREAT)
                    p_l_ab, _ = self.env.get_site_pose(self.env.tcp_site_id["L"])
                    p_l_clear = (
                        p_l_ab
                        + 0.10 * u_left
                        + np.array([0.0, 0.0, 0.12], dtype=np.float64)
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
                        max_speed_mps=0.20,
                        pos_tol_m=0.020,
                        max_steps=20,
                        allow_tank_contact=False,
                        safe_margin=0.024,
                        brace_hold_cb=(
                            self._hold_brace_live if self.brace.active else None
                        ),
                        q_init=q_L,
                    )
                    if self.brace.active:
                        self._release_brace_safe(step_cb, hold_other_arm_q=q_L)
                else:
                    if need_fwd_shoulder_clear:
                        q_L = self.env.get_arm_qpos("L").copy()
                        for _ in range(3):
                            if (
                                float(
                                    np.linalg.norm(_ext_wrench_world(self.env, "L")[0])
                                )
                                < 14.0
                            ):
                                break
                            self.env.command_arm("L", q_L)
                            self.env.command_gripper("L", open_L)
                            if self.brace.active:
                                self._hold_brace_live(target_force_n=brace_f_s2)
                            step_cb(SkillPhase.CARRY_DROP)
                        p_tcp_L, r_tcp_L = self.env.get_site_pose(
                            self.env.tcp_site_id["L"]
                        )
                        f_w_carry0, _ = _ext_wrench_world(self.env, "L")
                        heavy_adhesion_drag = float(np.linalg.norm(f_w_carry0)) >= 6.0
                        fwd_now = float(np.dot(p_tcp_L - base_pos, u_fwd))
                        need_fwd_shoulder_clear = heavy_adhesion_drag and fwd_now < 0.50

                    if need_fwd_shoulder_clear:
                        left_now = float(np.dot(p_tcp_L - base_pos, u_left))
                        p_carry = (
                            p_tcp_L
                            + max(0.05, 0.50 - fwd_now) * u_fwd
                            + min(0.04, max(0.0, 0.36 - left_now)) * u_left
                            + np.array([0.0, 0.0, 0.02], dtype=np.float64)
                        )
                        p_carry[2] = max(float(p_carry[2]), th + 0.48)
                        carry_speed = 0.14
                        carry_steps = 18
                        carry_stop_f = 18.0
                    else:
                        p_carry = (
                            p_tcp_L
                            + self.cfg.carry_fwd_m * u_fwd
                            + self.cfg.carry_left_m * u_left
                            + np.array(
                                [0.0, 0.0, self.cfg.carry_lift_z_m], dtype=np.float64
                            )
                        )
                        # Stay clear of torso/L_shoulder_roll and left_conv_rail_right; when the
                        # detached strip is already airborne (not heavy_adhesion_drag), push further
                        # forward/left (fwd>=0.48, left>=0.22) so the dropped strip falls outside
                        # L_shoulder_roll_link without yanking heavy-adhesion strips sideways.
                        min_fwd_c = 0.42 if heavy_adhesion_drag else 0.48
                        fwd_c = float(np.dot(p_carry - base_pos, u_fwd))
                        if fwd_c < min_fwd_c:
                            p_carry = p_carry + (min_fwd_c - fwd_c) * u_fwd
                        left_c = float(np.dot(p_carry - base_pos, u_left))
                        if (not heavy_adhesion_drag) and left_c < 0.22:
                            p_carry = p_carry + (0.22 - left_c) * u_left
                        elif left_c > 0.40:
                            p_carry = p_carry - (left_c - 0.40) * u_left
                        p_carry[2] = max(float(p_carry[2]), th + 0.48)
                        carry_speed = 0.10 if heavy_adhesion_drag else 0.18
                        carry_steps = 12 if heavy_adhesion_drag else 42
                        carry_stop_f = 13.0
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
                        max_speed_mps=carry_speed,
                        pos_tol_m=0.022,
                        rot_tol_rad=0.25,
                        max_steps=carry_steps,
                        allow_tank_contact=False,
                        safe_margin=0.018,
                        stop_on_force_n=carry_stop_f,
                        stop_on_tilt_deg=0.85,
                        brace_hold_cb=self._hold_brace_live
                        if self.brace.active
                        else None,
                        q_init=q_L,
                    )
                    q_L = self._release_and_lift_peel_arm(
                        "L",
                        q_L,
                        open_L,
                        step_cb,
                        brace_target_n=brace_f_s2,
                        lift_high=(int(self.env.get_seam_state("pos_y")["intact"]) > 0),
                    )
                    if self.brace.active:
                        self._release_brace_safe(step_cb, hold_other_arm_q=q_L)

        seam_final = self.env.get_seam_state("pos_y")
        if int(seam_final["intact"]) > 0:
            failure_reason = (
                f"incomplete_short_peel:{seam_final['broken']}/{seam_final['total']}"
            )
        return self._finish(
            spec,
            steps,
            init_qpos,
            init_qvel,
            init_eq_active,
            branch_snapshot,
            total_regrasps,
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
        metrics["use_vel_ff"] = bool(getattr(self.env, "use_vel_ff", False))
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
