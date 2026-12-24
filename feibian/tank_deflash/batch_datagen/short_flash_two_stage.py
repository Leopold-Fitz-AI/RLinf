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

from .config import ControlMode, EpisodeSpec, SkillPhase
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
    stage1_max_steps: int = 320
    stage2_max_steps: int = 580
    stage2_max_regrasps: int = 3

    # CAD-registered same-side hard boss zones:
    # Stage 1 (R peels right -X): L braces right hard boss short_X_B.
    # Stage 2 (L peels left +X):  R braces left hard boss short_X_A.
    stage1_brace_cands_xy: tuple[tuple[float, float], ...] = (
        (-0.164, 0.402),
        (-0.168, 0.404),
        (-0.160, 0.408),
        (-0.164, 0.416),
    )
    stage2_brace_cands_xy: tuple[tuple[float, float], ...] = (
        (0.104, 0.262),
        (0.102, 0.264),
        (0.098, 0.266),
        (0.106, 0.260),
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
        seam = self.env.get_seam_state("pos_y")
        active_welds = int(seam["intact"])
        eff_target = target_force_n
        if active_welds == 0:
            # All 21/21 seams detached: hold gentle crown contact (18 N) during carry-out
            # and release so strip drop/rebound never spikes peak_brace_force > 52 N.
            eff_target = 18.0 if eff_target is None else min(float(eff_target), 18.0)
        if peel_arm is not None:
            f_peel_w, _ = _ext_wrench_world(self.env, peel_arm)
            f_peel_mag = float(np.linalg.norm(f_peel_w))
            if self.brace.arm == "L" and peel_arm == "R" and active_welds > 0:
                # Upward (+Z) R peel load on the +Y overhang directly cancels L's cantilever
                # tipping torque on short_X_B, safely unlocking extra anti-slip normal preload.
                # Keep snap_shed disabled on flat Stage-1 L so seam pops never collapse L brace
                # below static friction and launch the tank out of Stage-2 R's reach.
                self.brace.snap_shed_n = 0.0
                self.brace.snap_shed_ticks = 0
                f_up_r = max(0.0, float(f_peel_w[2]))
                base_f = (
                    float(eff_target)
                    if eff_target is not None
                    else float(self.brace.target_force_n)
                )
                eff_target = min(34.0, base_f + 0.60 * f_up_r)
            else:
                self.brace.snap_shed_n = 12.0
                self.brace.snap_shed_ticks = 5
            return self.brace.hold_step(
                target_force_n=eff_target,
                active_welds=active_welds,
                peel_force_n=f_peel_mag,
                oppose_dir_xy=-f_peel_w[:2],
                peel_force_vec_world=f_peel_w,
            )
        return self.brace.hold_step(
            target_force_n=eff_target,
            active_welds=active_welds,
        )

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
                    c_self = self._self_min_clearance(d_sc, arm)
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
        for s in ("L", "R"):
            lo, hi = self.ik.arm_limits[s]
            cand = np.clip(q_hi_target[s], lo, hi)
            ok_seg = True
            for a in (0.25, 0.50, 0.75, 1.0):
                d_sc.qpos[:] = self.env.data.qpos
                d_sc.qpos[self.ik.arm_qpos_idx[s]] = q_cur[s] + (cand - q_cur[s]) * a
                mujoco.mj_kinematics(self.env.model, d_sc)
                c_env = float(self.ik.min_clearance(d_sc, s, allow_tank_contact=False))
                c_fl = self._hand_flex_clearance(d_sc, s, verts_fl)
                c_sf = self._self_min_clearance(d_sc, s)
                if min(c_env, c_fl, c_sf) < 0.035:
                    ok_seg = False
                    break
            q_tgt[s] = cand if ok_seg else q_cur[s].copy()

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
        for xy in xy_cands:
            hit = self.env.raycast_tank_surface_local(xy[0], xy[1], normal_out=True)
            if hit is None:
                continue
            p_s, n_s = hit
            if float(n_s[2]) < 0.88:
                continue
            for fwd_h in fwd_cands:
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
                score = min(
                    float(ik_b.min_clearance_m), nh_clr, torso_clr
                ) - 2.0 * float(ik_b.pos_err_m)
                if (
                    ik_b.pos_err_m <= 0.012
                    and ik_b.min_clearance_m >= 0.008
                    and nh_clr >= 0.010
                    and torso_clr >= 0.018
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
        min_tcp_z = th + 0.092
        min_pre_z = th + 0.102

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
            for c_idx, col_c in enumerate(cand_cols):
                p_lip_c = verts[nv - 1, col_c].copy()
                p_r5_c = verts[nv - 2, col_c].copy()
                for a_idx, (toe_d, pitch_d, cam_u) in enumerate(angle_cands):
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
                stop_on_force_n=32.5 if is_mit else 18.0,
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
            # Hard physical dominance: straddling without hitting table_top requires lip >= 72 mm high!
            if z_above_tbl >= 0.075:
                s += 2.00 + 2.0 * min(z_above_tbl - 0.075, 0.08)
            elif z_above_tbl >= 0.055:
                s += 0.40
            else:
                s -= 2.00
            if 0.085 <= flap_w <= 0.25:
                s += 0.80
            elif flap_w >= 0.065:
                s += 0.20
            else:
                # Avoid ultra-narrow terminal col 20 (44 mm) unless nothing wider is lifted.
                s -= 1.20
            if span <= 0.24:
                s += 0.50
            elif span <= 0.30:
                s += 0.15
            else:
                s -= 1.5 * (span - 0.30)
            scored.append((s, c))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [c for _, c in scored]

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
        min_tcp_z = th + 0.095
        min_pre_z = th + 0.108
        dz_corr = 0.0
        extra_bite = 0.026 if is_mit else 0.022
        pre_standoff = 0.086

        task = self.env.task
        fmeta = task.flex_sides[flash_side]
        nu, nv = int(fmeta["nu"]), int(fmeta["nv"])
        _, u_fwd, u_left, _ = self._get_base_frame()
        d_sc = self.ik._scratch
        qadr = self.ik.arm_qpos_idx[arm]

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
            angle_cands = (
                (50.0, 10.0, 35.0),
                (55.0, 10.0, 35.0),
                (48.0, 10.0, 35.0),
                (52.0, 10.0, 35.0),
                (46.0, 10.0, 32.0),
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
                ]
                | None
            ) = None
            for col_c in col_try_order:
                p_lip_c = verts[nv - 1, col_c].copy()
                p_r5_c = verts[nv - 2, col_c].copy()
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
                    ]
                    | None
                ) = None
                for idx_a, (toe_d, pitch_d, cam_u) in enumerate(angle_cands):
                    rot_c = self._cam_up_forehand_rot("L", toe_d, pitch_d, cam_u)
                    z_ax_c = rot_c[:, 2]
                    eff_min_tcp_z = max(th + 0.078, min_tcp_z + dz_corr)
                    eff_min_pre_z = max(th + 0.090, min_pre_z + dz_corr)
                    p_bite_c = 0.4 * p_lip_c + 0.6 * p_r5_c + extra_bite * z_ax_c
                    p_bite_c[2] = max(float(p_bite_c[2]) + dz_corr, eff_min_tcp_z)
                    p_pre_c = p_lip_c - pre_standoff * z_ax_c
                    p_pre_c[2] = max(float(p_pre_c[2]) + dz_corr, eff_min_pre_z)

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

                    min_tbl = min(float(det_b["d_table"]), float(det_p["d_table"]))
                    min_met = min(
                        float(det_b["d_tank_metal"]), float(det_p["d_tank_metal"])
                    )
                    min_other = min(
                        float(det_b["d_other_arm"]), float(det_p["d_other_arm"])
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
                    pref_bonus = 0.015 if idx_a == 0 else 0.0
                    score = (
                        min_clr + 0.4 * min(f_pre, 0.025) - 3.0 * max_err + pref_bonus
                    )
                    if min(s_bite, s_pre) < 0.015 or min_met < 0.008:
                        score -= 2.5
                    if (
                        max_err <= 0.008
                        and min_clr >= 0.006
                        and min_tbl >= 0.016
                        and min_met >= 0.010
                        and f_pre >= 0.005
                    ):
                        score += 1.0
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
                        )
                    if (
                        max_err <= 0.006
                        and min_clr >= 0.008
                        and min_tbl >= 0.020
                        and f_pre >= 0.008
                    ):
                        break
                if col_best is not None and (
                    best_plan is None or col_best[0] > best_plan[0]
                ):
                    best_plan = col_best
                # Accept the primary ranked column immediately only when camera/metal and pre-grasp
                # standoff clear tank/table/conveyor cleanly (>= +4 mm).
                if col_best is not None and col_best[1] >= 0.004:
                    best_plan = col_best
                    break

            assert best_plan is not None
            _, best_pre_clr, col, z_ax, rot_clamp, p_pre, _, q_pre_plan = best_plan
            if best_pre_clr < -0.005:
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
            p_lip_l = verts_live[nv - 1, col]
            p_r5_l = verts_live[nv - 2, col]
            eff_min_tcp_z = max(th + 0.078, min_tcp_z + dz_corr)
            p_bite = 0.4 * p_lip_l + 0.6 * p_r5_l + extra_bite * z_ax
            p_bite[2] = max(float(p_bite[2]) + dz_corr, eff_min_tcp_z)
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
                safe_margin=0.008,
                stop_on_force_n=30.0,
                brace_hold_cb=self._hold_brace_live,
                use_terminal_trim=True,
                stop_on_seam_break_side=flash_side,
                q_init=q_arm,
                min_table_clr_m=0.012,
                min_metal_clr_m=0.008,
            )

            if int(self.env.get_seam_state(flash_side)["intact"]) == 0:
                return True, q_arm, approach_open

            open_frac = approach_open
            one_sided_ticks = 0
            for _ in range(65):
                if int(self.env.get_seam_state(flash_side)["intact"]) == 0:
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
                if open_frac <= 1e-4 and straddled and fn >= 90.0 and g_meas <= 0.28:
                    break

            for _ in range(4):
                self.env.command_arm(arm, q_arm)
                self.env.command_gripper(arm, open_frac)
                self._hold_brace_live()
                step_cb(SkillPhase.CLAMP)

            jaw = self.env.get_jaw_straddle(arm, flash_side)
            n1_f, n2_f = int(jaw["jaw1_contacts"]), int(jaw["jaw2_contacts"])
            min_accept_fn = 105.0 if attempt < max_retries else 50.0
            min_contacts = 10 if attempt == 0 else 4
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
                if n1 > 0 and n2 == 0:
                    if at_floor:
                        extra_bite = min(0.036, extra_bite + 0.006)
                    else:
                        dz_corr = max(-0.018, dz_corr - 0.009)
                        extra_bite = min(0.036, extra_bite + 0.004)
                elif n2 > 0 and n1 == 0:
                    dz_corr = min(0.020, dz_corr + 0.008)
                    extra_bite = min(0.036, extra_bite + 0.004)
                else:
                    extra_bite = min(0.036, extra_bite + 0.007)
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
        _, u_fwd, u_left, _ = self._get_base_frame()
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
        seam_init = self.env.get_seam_state("pos_y")
        last_broken = int(seam_init["broken"])

        # Pre-seat full jaw force before peel pull so silicone liners hold >=180 N straddle.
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
                s1_lim = min(stop_broken_target, int(self.cfg.stage1_split_seams))
                col0_intact = (
                    (0 in seam["active_cols"])
                    and (9 in seam["active_cols"])
                    and (peak_peel_f_n < 52.0)
                )
                if (broken >= s1_lim and not col0_intact) or broken >= s1_lim + 1:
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
            max_reach_m = 0.88 if intact <= 4 else 0.82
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
            if tear_dmg > 0.02:
                f_tear_safe = 21.0
            else:
                stall_ramp = float(np.clip(stall_ticks / 22.0, 0.0, 1.0))
                f_tear_max = 34.0 if intact <= 2 else 28.5
                f_tear_safe = 22.0 + (f_tear_max - 22.0) * max(stiff_alpha, stall_ramp)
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
                tear_need_regrasp = (not last_far_right_col) and (
                    (tear_dmg >= 0.16 and (tear_growing or f_mag_chk0 >= f_tear_safe))
                    or tear_dmg >= 0.26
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
                if arm == "R" and broken >= 4:
                    return True, q_arm, open_frac, regrasps
                if allow_regrasps <= 0 or regrasps >= allow_regrasps:
                    break
                regrasps += 1
                stall_ticks = 0
                low_force_ticks = 0
                flip_accum = 0.0

                # Slacken briefly before opening so regrasp never triggers unclamped breaks.
                q_arm = self._slacken_peel_tension(
                    arm, q_arm, open_frac, step_cb, brace_target_n
                )
                for _ in range(16):
                    open_frac = min(1.0, open_frac + 0.18)
                    self.env.command_arm(arm, q_arm)
                    self.env.command_gripper(arm, open_frac)
                    self._hold_brace_live(target_force_n=brace_target_n)
                    step_cb(SkillPhase.REGRASP)

                p_cur_r, r_cur_r = self.env.get_site_pose(self.env.tcp_site_id[arm])
                side_out = u_left if arm == "L" else u_right
                p_ret = p_cur_r + 0.05 * side_out + np.array([0.0, 0.0, 0.14])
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
                    safe_margin=0.020,
                    brace_hold_cb=self._hold_brace_live,
                    q_init=q_arm,
                    min_table_clr_m=0.012,
                )
                if arm == "L":
                    ok_re, q_arm, open_frac = self._acquire_left_end_clamp(
                        spec=spec,
                        step_cb=step_cb,
                        max_retries=2,
                        first_approach=False,
                    )
                else:
                    ok_re, q_arm, open_frac = self._acquire_right_end_clamp(
                        spec=spec,
                        step_cb=step_cb,
                        max_retries=1,
                        first_approach=False,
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

            if arm == "L":
                # Stage 2 (Left arm): ALWAYS keep peel angle >= 40 deg (z_comp >= 0.65)
                # so cols 12..20 NEVER trigger the 1.65x pos_y_corner_inplane_lock_mult,
                # pop corner col 20 first (-t_seam), then sweep cleanly above tank crown!
                active_set = seam["active_cols"]
                if 20 in active_set:
                    # Corner zip-start: pull UP + slightly LEFT (-t_seam) + mild outward
                    # so col 20 unpeels first even under heavy adhesion without lifting tank!
                    peel_dir = _normalize(
                        np.array([0.0, 0.0, 0.88]) - 0.20 * t_seam + 0.16 * out_robot,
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
                    else:
                        peel_dir = _normalize(
                            np.array([0.0, 0.0, 0.90])
                            - 0.18 * t_seam
                            + 0.16 * out_robot,
                            np.array([0.0, 0.0, 1.0]),
                        )
                elif float(p_tcp[2]) < th + 0.22:
                    peel_dir = _normalize(
                        np.array([0.0, 0.0, 0.88]) + 0.24 * t_seam + 0.16 * out_robot,
                        np.array([0.0, 0.0, 1.0]),
                    )
                elif float(p_tcp[2]) < th + 0.44:
                    # Climb cleanly above tank crown & R brace while sweeping along +t_seam.
                    peel_dir = _normalize(
                        np.array([0.0, 0.0, 0.82]) + 0.38 * t_seam + 0.26 * out_robot,
                        np.array([0.0, 0.0, 1.0]),
                    )
                else:
                    # High crown sweep: >= 48 deg peel angle + clear outward offset so
                    # peeling flash tail never drags across R_wrist_pitch / R_elbow_yaw!
                    peel_dir = _normalize(
                        np.array([0.0, 0.0, 0.78]) + 0.40 * t_seam + 0.30 * out_robot,
                        np.array([0.0, 0.0, 1.0]),
                    )
                # Keep >= 22 cm lateral clearance from opposite bracing hand R (and lift high
                # + outward when close so peeling flash tail passes cleanly in front of R elbow!).
                if self.brace.active and self.brace.arm == "R":
                    p_r_pad, _ = self.env.get_site_pose(self.env.pad_site_id["R"])
                    d_right = float(np.dot(p_tcp - p_r_pad, u_right))
                    v_right = float(np.dot(peel_dir, u_right))
                    if (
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
                if broken < 5:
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
            if arm == "L" and span > 0.31:
                if tear_dmg >= 0.18 and tear_growing:
                    v_target = min(v_target, -0.15)
                elif tear_dmg >= 0.10 or f_mag > f_tear_safe + 2.0:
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

            if v_scale >= 0.0:
                if arm == "R":
                    if broken == 0:
                        speed_boost = 1.15
                    elif broken >= 6:
                        speed_boost = 0.48
                    else:
                        speed_boost = 0.80
                else:
                    speed_boost = (
                        1.20 if intact <= 2 else (1.10 if intact <= 4 else 1.0)
                    )
                v_cmd = (v_base * speed_boost * v_scale) * peel_dir
            else:
                v_cmd = _overload_unload_velocity(
                    f_w, peel_dir, out_robot, v_scale, float(p_tcp[2]), min_z
                )

            if p_tcp[2] < min_z and v_cmd[2] < 0.0:
                v_cmd[2] = 0.03

            # Coordinated upward wrist curl for Stage-1 R only (keeps col 5 seated during
            # initial right-half peel); Stage-2 L preserves its clamp angle (w_cmd=0) so the
            # sheet never slips out the open jaw mouth during cols 20..10 detachment.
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
            else:
                w_cmd = np.zeros(3, dtype=np.float64)

            q_next = self.ik.step_differential_ik(
                arm,
                v_cmd,
                w_cmd,
                site_kind="tcp",
                dt=0.02,
                max_dq_rad=0.044 if f_mag > 42.0 else 0.050,
                check_clearance=True,
                allow_tank_contact=False,
                q_cur=q_arm,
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
                        rot_weight=0.15,
                        safe_margin=0.018 if arm == "L" else 0.014,
                    )
                    d_sc_p.qpos[qadr_p] = q_try_s
                    mujoco.mj_kinematics(self.env.model, d_sc_p)
                    if self._self_min_clearance(d_sc_p, arm) >= c_self_prv:
                        q_next = q_try_s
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
        z_floor = max(float(p_start[2]) - 0.018, min_slack_z)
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
            p_clear[2] = max(float(p_cur[2]) + 0.010, th + 0.130)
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
                brace_hold_cb=self._hold_brace_live if self.brace.active else None,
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
            brace_hold_cb=self._hold_brace_live if self.brace.active else None,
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
            self._set_base_frame_from_spec(spec)
            self.brace.active = False
            branch_snapshot: dict[str, Any] | None = None
            total_regrasps = 0
            failure_reason = ""

            if untuck_first:
                self._untuck_short_flash_ready(step_cb)
            q_L_ready = self.env.get_arm_qpos("L").copy()
            q_R_ready = self.env.get_arm_qpos("R").copy()

            brace_f_s1 = float(
                np.clip(
                    min(spec.brace_force_target_n, self.cfg.brace_force_s1_default_n),
                    20.0,
                    self.cfg.brace_force_s1_max_n,
                )
            )
            brace_f_s2 = float(
                np.clip(
                    max(spec.brace_force_target_n, self.cfg.brace_force_s2_default_n),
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
        _ok1, q_R, open_R, rg1 = self._peel_stage_with_wrist_flip(
            arm="R",
            from_end="neg_x",
            q_arm=q_R,
            open_frac=open_R,
            spec=spec,
            stop_broken_target=int(self.cfg.stage1_split_seams),
            max_steps=self.cfg.stage1_max_steps,
            allow_regrasps=1,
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
            engaged_s2 = self._engage_crown_brace(
                arm="R",
                xy_cands=self.cfg.stage2_brace_cands_xy,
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
                if need_fwd_shoulder_clear:
                    q_L = self.env.get_arm_qpos("L").copy()
                    for _ in range(3):
                        if (
                            float(np.linalg.norm(_ext_wrench_world(self.env, "L")[0]))
                            < 14.0
                        ):
                            break
                        self.env.command_arm("L", q_L)
                        self.env.command_gripper("L", open_L)
                        if self.brace.active:
                            self._hold_brace_live(target_force_n=brace_f_s2)
                        step_cb(SkillPhase.CARRY_DROP)
                    p_tcp_L, r_tcp_L = self.env.get_site_pose(self.env.tcp_site_id["L"])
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
                    brace_hold_cb=self._hold_brace_live if self.brace.active else None,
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
                    self.brace.release(step_cb, hold_other_arm_q=q_L)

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
