# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-base front-facing bimanual silicone pullback and alignment controller.

Operates on the 95 cm front-facing Real2Sim2Real workstation where Cruzr S2 stands on the
``-Y`` side facing ``+Y`` (``base_yaw = +90 deg``) directly toward the overhead chute.
The mobile base stays strictly locked at its initial pose throughout execution while both arms
use their soft silicone side pads (or closed-jaw 5 mm silicone outer flanks for extended reach)
to pull, center, and yaw-align randomly dropped fuel tanks into a peel-ready target box.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

from feibian.tank_deflash.pose_solver import TankPoseSE2, wrap_angle_deg
from feibian.tank_deflash.safe_motion import (
    CLEARANCE_APPROACH,
    CLEARANCE_PEEL_FLOOR,
    SafeMotionController,
)
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, tool_rot


@dataclass(frozen=True)
class FrontTargetBox:
    """Peel-ready target SE(2) box directly in front of the ``-Y`` robot."""

    x_center: float = 0.90
    x_half_width: float = 0.08
    y_min: float = -0.36
    y_max: float = -0.20
    y_target: float = -0.28
    yaw_target_deg: float = 0.0
    yaw_tol_deg: float = 12.0

    def contains(self, pose: TankPoseSE2) -> bool:
        """Return True when ``pose`` satisfies all X, Y, and yaw alignment tolerances."""
        eyaw = abs(wrap_angle_deg(pose.yaw_deg - self.yaw_target_deg))
        return (
            abs(pose.x - self.x_center) <= self.x_half_width
            and self.y_min <= pose.y <= self.y_max
            and eyaw <= self.yaw_tol_deg
        )

    def errors(self, pose: TankPoseSE2) -> tuple[float, float, float]:
        """Signed errors ``(ex_m, ey_m, eyaw_deg)`` toward the box target center."""
        return (
            float(self.x_center - pose.x),
            float(self.y_target - pose.y),
            float(wrap_angle_deg(self.yaw_target_deg - pose.yaw_deg)),
        )


@dataclass(frozen=True)
class FrontPullConfig:
    """Parameters and safety thresholds for fixed-base corrective pullback."""

    max_strokes: int = 5
    max_steps_per_stroke: int = 280
    substeps_per_tick: int = 10
    pinch_force_target_n: float = 19.0
    max_total_brace_force_n: float = 46.0
    max_single_arm_force_n: float = 75.0
    max_tank_tilt_deg: float = 3.0
    allow_jaw_flank_reach: bool = True
    allow_long_flash_pull: bool = True
    allow_single_arm_pre_align: bool = True
    record_every: int = 0


@dataclass
class FrontPullResult:
    """Structured outcome and safety metrics for one corrective pullback trial."""

    success: bool
    failure_reason: str
    base_se2: tuple[float, float, float]
    initial_pose: tuple[float, float, float]
    final_pose: tuple[float, float, float]
    final_errors: tuple[float, float, float]
    strokes: int
    duration_s: float
    modes_used: list[str]
    peak_single_arm_force_n: float
    max_tank_tilt_deg: float
    broken_seams: int
    non_hand_tank_contacts: int
    non_pad_metal_tank_contacts: int
    robot_table_contacts: int
    tank_dent_safe: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _side_palm_rot(
    arm: str,
    n_in_xy: np.ndarray,
    fwd_xy: np.ndarray,
    *,
    d_tilt: float = -0.14,
    z_pitch: float = 0.08,
) -> np.ndarray:
    """Orient ``lpg300_latest`` side sponge pad (``-Y_pgc`` on L, ``+Y_pgc`` on R) into ``n_in_xy``."""
    n = np.asarray(n_in_xy[:2], dtype=np.float64)
    n /= max(float(np.linalg.norm(n)), 1e-6)
    f = np.asarray(fwd_xy[:2], dtype=np.float64)
    f = f - float(np.dot(f, n)) * n
    if float(np.linalg.norm(f)) < 1e-6:
        f = np.array([-n[1], n[0]], dtype=np.float64)
    f /= float(np.linalg.norm(f))
    z_w = (
        float(f[0]) * np.array([1.0, 0.0, 0.0])
        + float(f[1]) * np.array([0.0, 1.0, 0.0])
        + float(z_pitch) * np.array([0.0, 0.0, 1.0])
        + float(d_tilt) * np.array([float(n[0]), float(n[1]), 0.0])
    )
    z_w /= max(float(np.linalg.norm(z_w)), 1e-6)
    y_sign = -1.0 if arm == "L" else 1.0
    return tool_rot(z_w, (y_sign * float(n[0]), y_sign * float(n[1]), 0.0))


def _jaw_flank_rot(
    arm: str,
    n_in_xy: np.ndarray,
    fwd_xy: np.ndarray,
    *,
    d_tilt: float = 0.24,
    z_pitch: float = -0.04,
) -> np.ndarray:
    """Orient open-jaw 5 mm silicone outer flank (``+Y_pgc`` on L, ``-Y_pgc`` on R) into ``n_in_xy`` with camera up.

    A positive ``d_tilt`` toes the silicone-wrapped jaw tips inward so the 5 mm silicone flank contacts
    the rigid tank sidewall while keeping ``base_housing`` and the top-mounted D405 camera clear.
    """
    n = np.asarray(n_in_xy[:2], dtype=np.float64)
    n /= max(float(np.linalg.norm(n)), 1e-6)
    f = np.asarray(fwd_xy[:2], dtype=np.float64)
    f = f - float(np.dot(f, n)) * n
    if float(np.linalg.norm(f)) < 1e-6:
        f = np.array([-n[1], n[0]], dtype=np.float64)
    f /= float(np.linalg.norm(f))
    z_w = (
        float(f[0]) * np.array([1.0, 0.0, 0.0])
        + float(f[1]) * np.array([0.0, 1.0, 0.0])
        + float(z_pitch) * np.array([0.0, 0.0, 1.0])
        + float(d_tilt) * np.array([float(n[0]), float(n[1]), 0.0])
    )
    z_w /= max(float(np.linalg.norm(z_w)), 1e-6)
    y_sign = 1.0 if arm == "L" else -1.0
    return tool_rot(z_w, (y_sign * float(n[0]), y_sign * float(n[1]), 0.0))


def _flash_straddle_rot(bite_dir_w: np.ndarray, *, up_sign: float) -> np.ndarray:
    """Orient ``lpg300_latest`` serrated jaws vertically around a horizontal flash lip."""
    z_ax = np.asarray(bite_dir_w, dtype=np.float64)
    z_ax /= max(float(np.linalg.norm(z_ax)), 1e-9)
    return tool_rot(z_ax, (0.0, 0.0, float(up_sign)))


class FrontPullController:
    """Closed-loop fixed-base corrective pullback and alignment controller."""

    def __init__(
        self,
        task: TankDeflashTask,
        *,
        cfg: FrontPullConfig | None = None,
        on_frame: Callable[[], None] | None = None,
    ) -> None:
        self.task = task
        self.cfg = cfg or FrontPullConfig()
        self.safe = SafeMotionController(task)
        self._on_frame = on_frame
        self._tick_counter = 0
        self._broken_baseline = 0
        self._use_flash_ready = False

    def _lock_base(self, base_se2: tuple[float, float, float]) -> None:
        bx, by, bw = base_se2
        if self.task.has_base_yaw:
            self.task.set_base_se2(bx, by, bw)
        else:
            self.task.set_base(bx, by)
        self.task.set_torso(self.task.torso_work_q, 0.0)

    def _step(
        self,
        base_se2: tuple[float, float, float],
        q_l: np.ndarray,
        q_r: np.ndarray,
        *,
        substeps: int | None = None,
    ) -> None:
        self._lock_base(base_se2)
        self.task.set_arm("L", q_l)
        self.task.set_arm("R", q_r)
        self.task.step(int(substeps or self.cfg.substeps_per_tick))
        self._tick_counter += 1
        if (
            self._on_frame is not None
            and self.cfg.record_every > 0
            and (self._tick_counter % self.cfg.record_every == 0)
        ):
            self._on_frame()

    def _safety_violation(self) -> str:
        m = self.task.metrics
        if m.first_failures_s or self.task.safety_failures():
            return ",".join(dict.fromkeys((*m.first_failures_s, *self.task.safety_failures())))
        if float(m.peak_single_arm_force_n) > self.cfg.max_single_arm_force_n:
            return f"force_exceeded({m.peak_single_arm_force_n:.1f}N)"
        if float(m.max_tank_tilt_deg) > self.cfg.max_tank_tilt_deg:
            return f"tank_tilt({m.max_tank_tilt_deg:.2f}deg)"
        if int(m.non_hand_tank_contacts) > 0:
            return f"non_hand_tank_contact({m.non_hand_tank_contacts})"
        if int(m.non_pad_metal_tank_contacts) > 0:
            return f"metal_tank_contact({m.non_pad_metal_tank_contacts})"
        if int(m.robot_table_contacts) > 0:
            return f"robot_table_contact({m.robot_table_contacts})"
        if int(m.broken) > self._broken_baseline:
            return f"flash_broken({int(m.broken) - self._broken_baseline})"
        return ""

    def _is_joint_path_safe(
        self,
        arm: str,
        q0: np.ndarray,
        q1: np.ndarray,
        *,
        n_samples: int = 6,
        min_margin: float = -0.002,
    ) -> bool:
        """Check intermediate joint interpolation points against table, torso, and tank."""
        for k in range(1, n_samples):
            alpha = k / float(n_samples)
            qk = q0 + (q1 - q0) * alpha
            wm, *_ = self.safe.worst_clearance_margin(
                arm, qk, profile=CLEARANCE_PEEL_FLOOR, check_tank_all=True
            )
            if wm < min_margin:
                return False
        return True

    def _smooth_move_dual(
        self,
        base_se2: tuple[float, float, float],
        q_l_tgt: np.ndarray,
        q_r_tgt: np.ndarray,
        *,
        max_dq: float = 0.034,
        min_steps: int = 8,
    ) -> str:
        t = self.task
        q_l0 = t.data.qpos[t.arm_qadr["L"]].copy()
        q_r0 = t.data.qpos[t.arm_qadr["R"]].copy()
        dmax = max(
            float(np.max(np.abs(q_l_tgt - q_l0))),
            float(np.max(np.abs(q_r_tgt - q_r0))),
        )
        # Quintic peak slope is 1.875x average; scale step count so peak per-tick dq stays <= max_dq.
        ns = max(min_steps, min(140, int(math.ceil(1.875 * dmax / max(max_dq, 1e-3)))))
        for k in range(1, ns + 1):
            u = k / float(ns)
            s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
            self._step(base_se2, q_l0 + (q_l_tgt - q_l0) * s, q_r0 + (q_r_tgt - q_r0) * s)
            viol = self._safety_violation()
            if viol:
                return viol
        return ""

    def _ramp_grippers(
        self,
        base_se2: tuple[float, float, float],
        g_l_tgt: float,
        g_r_tgt: float,
        *,
        steps: int = 8,
    ) -> str:
        """Ramp both grippers smoothly so high-kp jaws never trigger inertial F/T spikes."""
        t = self.task
        gl0 = float(t.data.qpos[t.finger_qadr["L"][0]])
        gr0 = float(t.data.qpos[t.finger_qadr["R"][0]])
        ql = t.data.qpos[t.arm_qadr["L"]].copy()
        qr = t.data.qpos[t.arm_qadr["R"]].copy()
        if abs(g_l_tgt - gl0) < 1e-4 and abs(g_r_tgt - gr0) < 1e-4:
            return ""
        for k in range(1, steps + 1):
            a = k / float(steps)
            t.set_gripper("L", gl0 + (g_l_tgt - gl0) * a, slam_guard=False)
            t.set_gripper("R", gr0 + (g_r_tgt - gr0) * a, slam_guard=False)
            self._step(base_se2, ql, qr, substeps=6)
            viol = self._safety_violation()
            if viol:
                return viol
        return ""

    def _lift_to_safe_home(self, base_se2: tuple[float, float, float]) -> str:
        """Retract both hands cleanly upward to the symmetric wide-ready posture."""
        t = self.task
        tz = float(t.layout["table_height"])
        hi_z = tz + 0.39
        q_cur = {s: t.data.qpos[t.arm_qadr[s]].copy() for s in ("L", "R")}
        q_hi: dict[str, np.ndarray] = {}
        for side in ("L", "R"):
            p_now = t.data.site_xpos[t.tcp_site[side]].copy()
            if float(p_now[2]) < hi_z - 0.03:
                p_up = np.array([float(p_now[0]), float(p_now[1]), hi_z], dtype=np.float64)
                q_up, _, _, _ = self.safe.solve_guarded_ik(
                    side,
                    p_up,
                    None,
                    q_cur[side],
                    site_id=t.tcp_site[side],
                    rot_weight=0.0,
                    iters=50,
                    profile=CLEARANCE_APPROACH,
                )
                q_hi[side] = q_up
            else:
                q_hi[side] = q_cur[side]
        dq_lim = 0.028 if self._use_flash_ready else 0.042
        ms_lim = 12 if self._use_flash_ready else 8
        viol = self._smooth_move_dual(base_se2, q_hi["L"], q_hi["R"], max_dq=dq_lim, min_steps=ms_lim)
        if viol:
            return viol
        q_rdy = self._ready_q(base_se2)
        return self._smooth_move_dual(base_se2, q_rdy["L"], q_rdy["R"], max_dq=dq_lim, min_steps=ms_lim)

    def _candidate_wall_points(
        self,
        tz: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return live tank contour points, inward normals, and safe contact height ``wz``.

        On the ``-X`` front-left sidewall where the ``neg_y`` flash skirt wraps up to
        ``z_rel <= 0.161 m``, elevates ``wz`` to ``tz + 0.205 m`` (below ``soft_top = 0.230 m``)
        whenever 3D clearance to the flash is ``>= 0.042 m`` so the rigid upper sidewall stays
        usable without disturbing the flash.
        """
        t = self.task
        pts, n_in = self.safe.env.contour_with_inward_normals_world()
        fneg = t.flex_vertices_world("neg_y")
        fear = t.ear_vertices_world()
        if len(fear) > 0:
            fneg = np.vstack([fneg, fear])
        fpos = t.flex_vertices_world("pos_y")

        d2_neg = np.linalg.norm(pts[:, None, :] - fneg[None, :, :2], axis=2).min(axis=1)
        d2_pos = np.linalg.norm(pts[:, None, :] - fpos[None, :, :2], axis=2).min(axis=1)

        out_pts: list[np.ndarray] = []
        out_n: list[np.ndarray] = []
        out_z: list[float] = []

        for i in range(len(pts)):
            if float(d2_pos[i]) < 0.055:
                continue
            # Prefer mid-height vertical sidewall (z_rel = 0.158 m) whenever 3D clearance to all
            # neg_y + ear flash vertices is >= 0.045 m; elevate to 0.194 m only directly above the
            # -X wrapped flash skirt so +X contacts never ride up onto the sloped upper bevel.
            z_mid = tz + 0.162
            p3_mid = np.array([float(pts[i, 0]), float(pts[i, 1]), z_mid], dtype=np.float64)
            d3_mid = float(np.linalg.norm(fneg - p3_mid[None, :], axis=1).min())
            if float(d2_neg[i]) >= 0.095 or d3_mid >= 0.060:
                out_pts.append(pts[i])
                out_n.append(n_in[i])
                out_z.append(z_mid)
            else:
                z_hi = tz + 0.198
                p3_hi = np.array([float(pts[i, 0]), float(pts[i, 1]), z_hi], dtype=np.float64)
                d3_hi = float(np.linalg.norm(fneg - p3_hi[None, :], axis=1).min())
                if d3_hi >= 0.044:
                    out_pts.append(pts[i])
                    out_n.append(n_in[i])
                    out_z.append(z_hi)

        if not out_pts:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0,))
        return np.asarray(out_pts), np.asarray(out_n), np.asarray(out_z)

    def _ready_q(self, base_se2: tuple[float, float, float]) -> dict[str, np.ndarray]:
        """Return active ready posture: PLC-clear posture for deep flash-pull episodes, wide-high for close sidewall."""
        return self._flash_ready_q(base_se2) if self._use_flash_ready else self._high_ready_q(base_se2)

    def _high_ready_q(self, base_se2: tuple[float, float, float]) -> dict[str, np.ndarray]:
        """Return deterministic symmetric wide-high ready posture (z~1.37 m, +/-0.76 m wide)."""
        del base_se2
        return {
            "L": np.array([+1.40, -1.40, -0.30, -1.00, -1.10, 0.0, 0.0], dtype=np.float64),
            "R": np.array([-1.40, -1.40, +0.30, -1.00, +1.10, 0.0, 0.0], dtype=np.float64),
        }

    def _flash_ready_q(self, base_se2: tuple[float, float, float]) -> dict[str, np.ndarray]:
        """Return symmetric PLC-clear ready posture (z~1.24 m, >30 cm clear of +X PLC cabinet) for flash strokes."""
        del base_se2
        return {
            "L": np.array([+1.35, -1.10, -0.25, -1.25, -1.10, 0.0, 0.0], dtype=np.float64),
            "R": np.array([-1.35, -1.10, +0.25, -1.25, +1.10, 0.0, 0.0], dtype=np.float64),
        }

    def _ik_seeds(self, arm: str, mode: str, q_base: np.ndarray | None = None) -> list[np.ndarray]:
        """Return symmetric mid-range joint initializations away from wrist limits."""
        t = self.task
        q_nat = (
            np.array([+0.75, -0.75, -0.75, -1.05, -1.10, 0.0, 0.0], dtype=np.float64)
            if arm == "L"
            else np.array([-0.75, -0.75, +0.75, -1.05, +1.10, 0.0, 0.0], dtype=np.float64)
        )
        if mode == "jaw_flank":
            return [q_base.copy(), q_nat] if q_base is not None else [q_nat]
        return [q_base.copy(), t.home_q[arm].copy()] if q_base is not None else [t.home_q[arm].copy()]

    def _eval_arm_contact(
        self,
        arm: str,
        pt_xy: np.ndarray,
        n_in_xy: np.ndarray,
        wz: float,
        mode: str,
        fwd_xy: np.ndarray,
        tz: float,
        q_ready_hi: np.ndarray,
    ) -> dict[str, Any] | None:
        """Solve continuous IK chain ``q_ready_hi -> q_hi -> q_pre -> touch``."""
        t = self.task
        if mode == "side_palm":
            rot = _side_palm_rot(arm, n_in_xy, fwd_xy)
            site_id = t.palm_site[arm]
            pre_off = 0.068
            touch_off = 0.012
        else:
            rot = _jaw_flank_rot(arm, n_in_xy, fwd_xy)
            site_id = t.tcp_site[arm]
            pre_off = 0.095
            touch_off = 0.052

        p_pre = np.array(
            [float(pt_xy[0]) - float(n_in_xy[0]) * pre_off, float(pt_xy[1]) - float(n_in_xy[1]) * pre_off, wz],
            dtype=np.float64,
        )
        p_hi = np.array([p_pre[0], p_pre[1], tz + 0.39], dtype=np.float64)

        # Solve q_pre first, then solve q_hi from q_pre so descent and transit stay on ONE branch.
        best: tuple[np.ndarray, np.ndarray, float, float, str] | None = None
        for seed in self._ik_seeds(arm, mode, q_base=q_ready_hi):
            q_pre_c, err_c, wm_c, grp_c = self.safe.solve_guarded_ik(
                arm, p_pre, rot, seed, site_id=site_id, rot_weight=0.35, iters=70,
                profile=CLEARANCE_APPROACH, check_tank_all=True,
            )
            if err_c > 0.022 or wm_c < -0.002:
                continue
            q_hi_c, err_hi_c, wm_hi_c, _ = self.safe.solve_guarded_ik(
                arm, p_hi, rot, q_pre_c, site_id=site_id, rot_weight=0.26, iters=60,
                profile=CLEARANCE_APPROACH, check_tank_all=True,
            )
            if err_hi_c > 0.032 or wm_hi_c < -0.002:
                continue
            if not self._is_joint_path_safe(arm, q_hi_c, q_pre_c, n_samples=6, min_margin=-0.002):
                continue
            if not self._is_joint_path_safe(arm, q_ready_hi, q_hi_c, n_samples=6, min_margin=-0.002):
                continue
            if best is None or err_c < best[2]:
                best = (q_hi_c, q_pre_c, float(err_c), float(wm_c), grp_c)
            if err_c <= 0.006:
                break
        if best is None:
            return None
        q_hi, q_pre, err, wm, grp = best

        # Verify wall-touch point is kinematically reachable without non-hand tank or table contact.
        p_touch = np.array(
            [float(pt_xy[0]) - float(n_in_xy[0]) * touch_off, float(pt_xy[1]) - float(n_in_xy[1]) * touch_off, wz],
            dtype=np.float64,
        )
        _, err_t, wm_t, _ = self.safe.solve_guarded_ik(
            arm,
            p_touch,
            rot,
            q_pre,
            site_id=site_id,
            rot_weight=0.32,
            iters=45,
            profile=CLEARANCE_PEEL_FLOOR,
            check_tank_all=False,
            check_tank_nh=True,
        )
        if err_t > 0.028 or wm_t < -0.003:
            return None

        return {
            "arm": arm,
            "mode": mode,
            "site_id": site_id,
            "pt_xy": pt_xy.copy(),
            "n_in_xy": n_in_xy.copy(),
            "wz": float(wz),
            "rot": rot,
            "p_pre": p_pre,
            "p_hi": p_hi,
            "q_ready_hi": q_ready_hi.copy(),
            "q_pre": q_pre,
            "q_hi": q_hi,
            "err": float(err),
            "err_t": float(err_t),
            "wm": float(wm),
            "grp": grp,
        }

    def _select_bimanual_grasp(self, base_se2: tuple[float, float, float]) -> dict[str, Any] | None:
        """Select a reachable, collision-free opposing L/R sidewall pinch pair."""
        t = self.task
        tz = float(t.layout["table_height"])
        tk = TankPoseSE2.from_task(t)
        bx, by, bw = base_se2
        fwd_xy = np.array([math.cos(bw), math.sin(bw)], dtype=np.float64)
        left_xy = np.array([-fwd_xy[1], fwd_xy[0]], dtype=np.float64)

        pts, n_in, wzs = self._candidate_wall_points(tz)
        if len(pts) < 4:
            return None

        in_r = -(n_in @ left_xy)  # +1 means inward normal points right (+X when facing +Y)
        in_fwd = n_in @ fwd_xy    # >0 means pinching pushes the tank AWAY (+Y); avoid front chamfers!
        rel_pts = pts - np.array([bx, by], dtype=np.float64)
        dist_base = np.linalg.norm(rel_pts, axis=1)

        strict_dist = 1.35 if self._use_flash_ready else 1.25
        strict_l = np.where((in_r >= 0.72) & (in_fwd <= 0.20) & (dist_base <= strict_dist))[0]
        strict_r = np.where((in_r <= -0.72) & (in_fwd <= 0.20) & (dist_base <= strict_dist))[0]
        mid_l = np.where((in_r >= 0.35) & (in_fwd <= 0.75) & (dist_base <= 1.25))[0]
        mid_r = np.where((in_r <= -0.35) & (in_fwd <= 0.75) & (dist_base <= 1.25))[0]
        relax_l = np.where((in_r >= 0.25) & (in_fwd <= 0.80) & (dist_base <= 1.40))[0]
        relax_r = np.where((in_r <= -0.25) & (in_fwd <= 0.80) & (dist_base <= 1.40))[0]
        if len(relax_l) == 0 or len(relax_r) == 0:
            return None

        def _pick_subset(idxs: np.ndarray, limit: int = 8, *, front_only: bool = False) -> list[int]:
            order = idxs[np.argsort(pts[idxs, 1])]
            if len(order) <= limit:
                return [int(i) for i in order]
            span = min(len(order), limit + 4) if front_only else len(order)
            picks = np.linspace(0, span - 1, limit, dtype=int)
            return [int(order[p]) for p in picks]

        q_ready = self._ready_q(base_se2)
        modes = ("jaw_flank", "side_palm") if self.cfg.allow_jaw_flank_reach else ("side_palm",)

        passes: list[tuple[np.ndarray, np.ndarray, float, float, bool]] = []
        if self._use_flash_ready:
            if len(strict_l) > 0 and len(strict_r) > 0:
                passes.append((strict_l, strict_r, 0.65, 0.45, True))
            passes.append((relax_l, relax_r, 0.58, 0.54, True))
        else:
            if len(strict_l) > 0 and len(strict_r) > 0:
                passes.append((strict_l, strict_r, 0.65, 0.45, False))
            if len(mid_l) > 0 and len(mid_r) > 0:
                passes.append((mid_l, mid_r, 0.65, 0.45, False))
            passes.append((relax_l, relax_r, 0.58, 0.54, True))

        for l_idx, r_idx, min_opp, max_net_fwd, front_only in passes:
            l_sub = _pick_subset(l_idx, limit=10 if front_only else 8, front_only=front_only)
            r_sub = _pick_subset(r_idx, limit=10 if front_only else 8, front_only=front_only)
            l_cands: list[dict[str, Any]] = []
            r_cands: list[dict[str, Any]] = []
            for mode in modes:
                for ii in l_sub:
                    c = self._eval_arm_contact("L", pts[ii], n_in[ii], float(wzs[ii]), mode, fwd_xy, tz, q_ready["L"])
                    if c is not None:
                        l_cands.append(c)
                for jj in r_sub:
                    c = self._eval_arm_contact("R", pts[jj], n_in[jj], float(wzs[jj]), mode, fwd_xy, tz, q_ready["R"])
                    if c is not None:
                        r_cands.append(c)
                if mode == "jaw_flank" and l_cands and r_cands:
                    break
            if not l_cands or not r_cands:
                continue

            best_pair: dict[str, Any] | None = None
            best_score = -1e9
            for cl in l_cands:
                for cr in r_cands:
                    opp = -float(np.dot(cl["n_in_xy"], cr["n_in_xy"]))
                    if opp < min_opp:
                        continue
                    sep = float(np.linalg.norm(cl["pt_xy"] - cr["pt_xy"]))
                    if sep < 0.28:
                        continue
                    net_fwd = float(np.dot(cl["n_in_xy"] + cr["n_in_xy"], fwd_xy))
                    if net_fwd > max_net_fwd:
                        continue
                    dy_lr = abs(float(cl["pt_xy"][1] - cr["pt_xy"][1]))
                    y_mid = 0.5 * (float(cl["pt_xy"][1]) + float(cr["pt_xy"][1]))
                    mode_bonus = (0.45 if cl["mode"] == "jaw_flank" else 0.0) + (
                        0.45 if cr["mode"] == "jaw_flank" else 0.0
                    )
                    same_mode_bonus = 0.20 if cl["mode"] == cr["mode"] else 0.0
                    sc = (
                        mode_bonus
                        + same_mode_bonus
                        + 2.2 * opp
                        - 1.8 * max(0.0, net_fwd)
                        - 2.0 * dy_lr
                        - 1.6 * abs(y_mid - tk.y)
                        - 16.0 * (cl["err"] + cr["err"] + cl["err_t"] + cr["err_t"])
                        + 4.0 * min(cl["wm"], cr["wm"], 0.04)
                    )
                    if sc > best_score:
                        best_score = sc
                        mode_label = cl["mode"] if cl["mode"] == cr["mode"] else f"{cl['mode']}+{cr['mode']}"
                        best_pair = {"mode": mode_label, "L": cl, "R": cr, "score": sc}
            if best_pair is not None:
                return best_pair

        return None

    def _select_single_arm_pre_align(
        self,
        base_se2: tuple[float, float, float],
        target_box: FrontTargetBox,
    ) -> dict[str, Any] | None:
        """Pick a single-arm silicone push/yaw-correction stroke when bimanual pinch is initially out of reach."""
        t = self.task
        tz = float(t.layout["table_height"])
        tk = TankPoseSE2.from_task(t)
        bx, by, bw = base_se2
        fwd_xy = np.array([math.cos(bw), math.sin(bw)], dtype=np.float64)
        ex, ey, eyaw = target_box.errors(tk)
        des_xy = np.array([ex, ey], dtype=np.float64)
        dn = float(np.linalg.norm(des_xy))
        des_dir = des_xy / dn if dn > 1e-3 else np.array([0.0, -1.0], dtype=np.float64)

        pts, n_in, wzs = self._candidate_wall_points(tz)
        if len(pts) == 0:
            return None
        dist_base = np.linalg.norm(pts - np.array([bx, by], dtype=np.float64), axis=1)
        cand_idxs = np.where(dist_base <= 1.15)[0]
        if len(cand_idxs) == 0:
            return None

        scored: list[tuple[float, int, str]] = []
        for ii in cand_idxs:
            p = pts[ii]
            ni = n_in[ii]
            # Never push the tank strictly away (+Y) if it is already too far back.
            if ey < -0.05 and float(ni[1]) > 0.45:
                continue
            r_vec = p - tk.xy
            tau_z = float(r_vec[0] * ni[1] - r_vec[1] * ni[0])
            trans_align = float(np.dot(ni, des_dir))
            yaw_align = float(np.sign(eyaw) * tau_z) if abs(eyaw) > 10.0 else 0.0
            arm = "L" if float(p[0]) <= tk.x else "R"
            sc = 1.4 * trans_align + 2.4 * yaw_align - 0.5 * float(dist_base[ii])
            scored.append((sc, int(ii), arm))
        scored.sort(key=lambda item: item[0], reverse=True)

        q_ready = self._ready_q(base_se2)
        modes = ("jaw_flank", "side_palm") if self.cfg.allow_jaw_flank_reach else ("side_palm",)
        for _, ii, arm in scored[:12]:
            for mode in modes:
                c = self._eval_arm_contact(arm, pts[ii], n_in[ii], float(wzs[ii]), mode, fwd_xy, tz, q_ready[arm])
                if c is not None:
                    return {**c, "des_dir": des_dir, "eyaw": eyaw}
        return None

    def _move_to_ready(
        self,
        base_se2: tuple[float, float, float],
        q_ready_l: np.ndarray,
        q_ready_r: np.ndarray,
    ) -> str:
        """Raise arms wide and high above table/tank before unwinding wrist joint 5 into ``q_ready_hi``."""
        t = self.task
        q_cur = {s: t.data.qpos[t.arm_qadr[s]].copy() for s in ("L", "R")}
        need_unwind = max(abs(float(q_cur["L"][4] - q_ready_l[4])), abs(float(q_cur["R"][4] - q_ready_r[4]))) > 1.2
        if need_unwind:
            q_s1: dict[str, np.ndarray] = {}
            q_s2: dict[str, np.ndarray] = {}
            for side in ("L", "R"):
                s = 1.0 if side == "L" else -1.0
                # Lift straight up while keeping q1=-1.75 wide outside the entire tank/table envelope.
                q_s1[side] = np.array(
                    [s * 1.35, -1.75, 0.0, -1.55, float(q_cur[side][4]), 0.0, 0.0], dtype=np.float64
                )
                q_s2[side] = np.array(
                    [s * 1.40, -1.40, -s * 0.30, -1.00, -s * 1.10, 0.0, 0.0], dtype=np.float64
                )
            viol = self._smooth_move_dual(base_se2, q_s1["L"], q_s1["R"], max_dq=0.036, min_steps=8)
            if viol:
                return viol
            viol = self._smooth_move_dual(base_se2, q_s2["L"], q_s2["R"], max_dq=0.036, min_steps=8)
            if viol:
                return viol
        return self._smooth_move_dual(base_se2, q_ready_l, q_ready_r, max_dq=0.036, min_steps=8)

    def _run_bimanual_stroke(
        self,
        base_se2: tuple[float, float, float],
        grasp: dict[str, Any],
        target_box: FrontTargetBox,
    ) -> tuple[str, bool]:
        """Execute one closed-loop bimanual silicone pinch-pull & yaw-alignment stroke."""
        t = self.task
        cl, cr = grasp["L"], grasp["R"]
        site_l, site_r = int(cl["site_id"]), int(cr["site_id"])
        rot_l, rot_r = cl["rot"].copy(), cr["rot"].copy()
        n_l0, n_r0 = cl["n_in_xy"].copy(), cr["n_in_xy"].copy()
        bw = base_se2[2]
        fwd_xy = np.array([math.cos(bw), math.sin(bw)], dtype=np.float64)

        gl_cmd = float(t.finger_open) if cl["mode"] == "jaw_flank" else float(t.idle_spin_opening)
        gr_cmd = float(t.finger_open) if cr["mode"] == "jaw_flank" else float(t.idle_spin_opening)
        viol = self._ramp_grippers(base_se2, gl_cmd, gr_cmd)
        if viol:
            return viol, False

        # 1. Lift above table before unwinding wrists into q_ready_hi, then follow continuous IK branch q_hi -> q_pre.
        viol = self._move_to_ready(base_se2, cl["q_ready_hi"], cr["q_ready_hi"])
        if viol:
            return viol, False
        viol = self._smooth_move_dual(base_se2, cl["q_hi"], cr["q_hi"], max_dq=0.036, min_steps=8)
        if viol:
            return viol, False
        viol = self._smooth_move_dual(base_se2, cl["q_pre"], cr["q_pre"], max_dq=0.034, min_steps=8)
        if viol:
            return viol, False

        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        pl_cmd = t.data.site_xpos[site_l].copy()
        pr_cmd = t.data.site_xpos[site_r].copy()
        # Leave room for the upper jaw and the measured tracking lag below the roof.
        contact_height = t.z_above_table(0.157)
        pl_cmd[2] = pr_cmd[2] = contact_height

        both_touched = False
        fn_l_ema, fn_r_ema = 0.0, 0.0
        n_l_loc = n_l0.copy()
        n_r_loc = n_r0.copy()
        ik_stall_ticks = 0
        no_touch_ticks = 0
        no_progress_ticks = 0
        tk_prev = TankPoseSE2.from_task(t)
        reached = False
        reason = "max_steps"

        for _ in range(self.cfg.max_steps_per_stroke):
            viol = self._safety_violation()
            if viol:
                reason = viol
                break

            tk = TankPoseSE2.from_task(t)
            if target_box.contains(tk):
                reached = True
                reason = "reached_target"
                break

            wb_n, *_ = t.whole_body_tank_contacts()
            fn_l, fn_r = self.safe._per_arm_tank_fn()
            fn_l_ema = 0.50 * fn_l_ema + 0.50 * min(float(fn_l), 50.0)
            fn_r_ema = 0.50 * fn_r_ema + 0.50 * min(float(fn_r), 50.0)
            fa_l = float(np.linalg.norm(t._filtered_wrench["L"][:3]))
            fa_r = float(np.linalg.norm(t._filtered_wrench["R"][:3]))
            pl_lv = t.data.site_xpos[site_l].copy()
            pr_lv = t.data.site_xpos[site_r].copy()

            if not both_touched:
                no_touch_ticks += 1
                if no_touch_ticks > 85:
                    reason = "touch_timeout"
                    break
                for p_cmd_v, p_lv_v, n_v, fn_v, arm_n in (
                    (pl_cmd, pl_lv, n_l0, fn_l, "L"),
                    (pr_cmd, pr_lv, n_r0, fn_r, "R"),
                ):
                    if fn_v < 15.0:
                        dh_v = self.safe.min_hand_tank_distance(arm_n)
                        vn = 0.0028 if dh_v > 0.020 else 0.0016
                        lead = p_cmd_v[:2] - p_lv_v[:2]
                        ln = float(np.linalg.norm(lead))
                        if ln > 0.095:
                            p_cmd_v[:2] = p_lv_v[:2] + lead * (0.095 / ln)
                        p_cmd_v[:2] += n_v * vn
                if fn_l_ema >= 12.0 and fn_r_ema >= 12.0:
                    both_touched = True
                    R_tk = t.tank_rotmat()[:2, :2]
                    n_l_loc = R_tk.T @ n_l0
                    n_r_loc = R_tk.T @ n_r0
                    tk_prev = tk
            else:
                R_tk = t.tank_rotmat()[:2, :2]
                n_l_live = R_tk @ n_l_loc
                n_r_live = R_tk @ n_r_loc
                n_l_live /= max(float(np.linalg.norm(n_l_live)), 1e-6)
                n_r_live /= max(float(np.linalg.norm(n_r_live)), 1e-6)
                rot_l = (
                    _jaw_flank_rot("L", n_l_live, fwd_xy)
                    if cl["mode"] == "jaw_flank"
                    else _side_palm_rot("L", n_l_live, fwd_xy)
                )
                rot_r = (
                    _jaw_flank_rot("R", n_r_live, fwd_xy)
                    if cr["mode"] == "jaw_flank"
                    else _side_palm_rot("R", n_r_live, fwd_xy)
                )
                pl_cmd[2] = pr_cmd[2] = contact_height

                # Maintain symmetric normal pinch, biasing L/R targets (+/-5 N) to
                # center tank X smoothly without fighting the pinch force loop.
                ex, ey, eyaw_deg = target_box.errors(tk)
                f_base = float(self.cfg.pinch_force_target_n)
                f_x_bias = float(np.clip(ex * 55.0, -5.5, 5.5)) if abs(ex) > 0.025 else 0.0
                f_tgt_l = f_base + f_x_bias
                f_tgt_r = f_base - f_x_bias
                for p_cmd_v, n_v, fn_v, fa_v, f_tgt_a in (
                    (pl_cmd, n_l_live, fn_l, fa_l, f_tgt_l),
                    (pr_cmd, n_r_live, fn_r, fa_r, f_tgt_r),
                ):
                    if fn_v > f_tgt_a + 7.0 or wb_n > self.cfg.max_total_brace_force_n or fa_v > 64.0:
                        p_cmd_v[:2] -= n_v * 0.0018
                    elif fn_v < f_tgt_a and wb_n < self.cfg.max_total_brace_force_n - 4.0 and fa_v < 60.0:
                        p_cmd_v[:2] += n_v * 0.0026

                # Advance pure-couple SE(2) pull along each wall's live tangent (forward +Y_tank)
                # so rotated tanks never jam one side into the wall or peel the other off.
                if fn_l_ema >= 14.0 and fn_r_ema >= 14.0:
                    t_l_fwd = np.array([-n_l_live[1], n_l_live[0]], dtype=np.float64)
                    t_r_fwd = np.array([n_r_live[1], -n_r_live[0]], dtype=np.float64)
                    if float(np.dot(t_l_fwd, fwd_xy)) < 0.0:
                        t_l_fwd = -t_l_fwd
                    if float(np.dot(t_r_fwd, fwd_xy)) < 0.0:
                        t_r_fwd = -t_r_fwd

                    yaw_scale = 0.25 if abs(eyaw_deg) > 10.0 else 1.0
                    # Project desired world translation [ex, ey] along the mean wall tangent for pulling,
                    # and use f_x_bias + tiny normal-aligned lateral shift for X centering.
                    t_mid = t_l_fwd + t_r_fwd
                    tn = float(np.linalg.norm(t_mid))
                    t_mid = t_mid / tn if tn > 1e-6 else fwd_xy
                    e_tang = float(np.dot(np.array([ex, ey], dtype=np.float64), t_mid))
                    dt_step = (
                        float(np.clip(e_tang * 0.055, -0.0022, 0.0022)) * yaw_scale
                        if abs(e_tang) > 0.015
                        else 0.0
                    )
                    diff_t = (
                        float(np.clip(math.radians(eyaw_deg) * 0.09, -0.0020, 0.0020))
                        if abs(eyaw_deg) > 2.5
                        else 0.0
                    )
                    vt_l = float(np.clip(dt_step - diff_t, -0.0024, 0.0020))
                    vt_r = float(np.clip(dt_step + diff_t, -0.0024, 0.0020))
                    pl_cmd[:2] += t_l_fwd * vt_l
                    pr_cmd[:2] += t_r_fwd * vt_r
                    if abs(ex) > 0.025:
                        dx_step = float(np.clip(ex * 0.03, -0.0016, 0.0016))
                        pl_cmd[0] += dx_step
                        pr_cmd[0] += dx_step

                for p_cmd_v, p_lv_v in ((pl_cmd, pl_lv), (pr_cmd, pr_lv)):
                    lv = p_cmd_v[:2] - p_lv_v[:2]
                    ln = float(np.linalg.norm(lv))
                    if ln > 0.115:
                        p_cmd_v[:2] = p_lv_v[:2] + lv * (0.115 / ln)

                # Early re-grasp only after sustained stall (55 ticks) so initial ramp-up never aborts.
                dp_tk = float(np.linalg.norm(tk.xy - tk_prev.xy))
                dyaw_tk = abs(wrap_angle_deg(tk.yaw_deg - tk_prev.yaw_deg))
                if dp_tk < 0.0003 and dyaw_tk < 0.06:
                    no_progress_ticks += 1
                    if no_progress_ticks >= 55:
                        reason = "stroke_stalled"
                        break
                else:
                    no_progress_ticks = 0
                tk_prev = tk

            q_l_new, err_l = self.safe.solve_ik_current_se2(
                "L", pl_cmd, rot_l, q_l, site_id=site_l, rot_weight=0.35, iters=30,
            )
            q_r_new, err_r = self.safe.solve_ik_current_se2(
                "R", pr_cmd, rot_r, q_r, site_id=site_r, rot_weight=0.35, iters=30,
            )
            q_l_cand = q_l + np.clip(q_l_new - q_l, -0.045, 0.045)
            q_r_cand = q_r + np.clip(q_r_new - q_r, -0.045, 0.045)
            # Table clearance checks q_cand (never command arm into table); non-hand tank clearance
            # checks live contacts because q_cand intentionally carries virtual PD pinch lead.
            _, dtbl_l, _ = self.safe.min_env_clearance(
                "L", q_l_cand, check_table=True, check_conveyor=False, check_tank_non_hand=False
            )
            _, dtbl_r, _ = self.safe.min_env_clearance(
                "R", q_r_cand, check_table=True, check_conveyor=False, check_tank_non_hand=False
            )
            if dtbl_l < 0.014:
                q_l_cand = q_l
            if dtbl_r < 0.014:
                q_r_cand = q_r

            if max(err_l, err_r) > 0.055 or min(dtbl_l, dtbl_r) < 0.012:
                ik_stall_ticks += 1
                if ik_stall_ticks >= 14:
                    reason = "ik_boundary"
                    break
            else:
                ik_stall_ticks = 0

            q_l = q_l_cand
            q_r = q_r_cand
            self._step(base_se2, q_l, q_r)

        # Unload smoothly outward along contact normals before lifting.
        for _ in range(10):
            pl_cmd[:2] -= n_l0 * 0.008
            pr_cmd[:2] -= n_r0 * 0.008
            q_l_u, _, _, _ = self.safe.solve_guarded_ik(
                "L", pl_cmd, rot_l, q_l, site_id=site_l, rot_weight=0.20, iters=25, profile=CLEARANCE_PEEL_FLOOR
            )
            q_r_u, _, _, _ = self.safe.solve_guarded_ik(
                "R", pr_cmd, rot_r, q_r, site_id=site_r, rot_weight=0.20, iters=25, profile=CLEARANCE_PEEL_FLOOR
            )
            q_l = q_l + np.clip(q_l_u - q_l, -0.055, 0.055)
            q_r = q_r + np.clip(q_r_u - q_r, -0.055, 0.055)
            self._step(base_se2, q_l, q_r)
        self._lift_to_safe_home(base_se2)
        return reason, reached

    def _run_single_arm_stroke(
        self,
        base_se2: tuple[float, float, float],
        plan: dict[str, Any],
        target_box: FrontTargetBox,
    ) -> tuple[str, bool]:
        """Execute one single-arm silicone push/yaw-correction stroke."""
        t = self.task
        arm = str(plan["arm"])
        other = "R" if arm == "L" else "L"
        site_a = int(plan["site_id"])
        rot_a = plan["rot"]
        n_a0 = plan["n_in_xy"].copy()

        g_cmd = float(t.finger_open) if plan["mode"] == "jaw_flank" else float(t.idle_spin_opening)
        gl_cur = float(t.data.qpos[t.finger_qadr["L"][0]])
        gr_cur = float(t.data.qpos[t.finger_qadr["R"][0]])
        viol = self._ramp_grippers(
            base_se2,
            g_cmd if arm == "L" else gl_cur,
            g_cmd if arm == "R" else gr_cur,
        )
        if viol:
            return viol, False

        q_ready_all = self._ready_q(base_se2)
        q_other = q_ready_all[other]
        viol = self._move_to_ready(base_se2, q_ready_all["L"], q_ready_all["R"])
        if viol:
            return viol, False
        for q_tgt in (plan["q_hi"], plan["q_pre"]):
            viol = (
                self._smooth_move_dual(base_se2, q_tgt, q_other, max_dq=0.034, min_steps=8)
                if arm == "L"
                else self._smooth_move_dual(base_se2, q_other, q_tgt, max_dq=0.034, min_steps=8)
            )
            if viol:
                return viol, False

        q_a = t.data.qpos[t.arm_qadr[arm]].copy()
        p_cmd = t.data.site_xpos[site_a].copy()
        p_cmd[2] = float(plan["wz"]) + 0.008
        tk0 = TankPoseSE2.from_task(t)
        reached = False
        reason = "pre_align_done"

        for _ in range(110):
            viol = self._safety_violation()
            if viol:
                reason = viol
                break
            tk = TankPoseSE2.from_task(t)
            if target_box.contains(tk):
                reached = True
                reason = "reached_target"
                break
            if (
                float(np.linalg.norm(tk.xy - tk0.xy)) >= 0.09
                or abs(wrap_angle_deg(tk.yaw_deg - tk0.yaw_deg)) >= 18.0
            ):
                reason = "pre_align_progress"
                break

            wb_n, *_ = t.whole_body_tank_contacts()
            fn_l, fn_r = self.safe._per_arm_tank_fn()
            fn_a = fn_l if arm == "L" else fn_r
            fa_a = float(np.linalg.norm(t._filtered_wrench[arm][:3]))
            p_lv = t.data.site_xpos[site_a].copy()

            if wb_n > 36.0 or fn_a > 28.0 or fa_a > 52.0:
                step_m = -0.0025
            elif fn_a < 4.0:
                step_m = 0.0042
            else:
                step_m = 0.0030
            lead = p_cmd[:2] - p_lv[:2]
            ln = float(np.linalg.norm(lead))
            if ln > 0.022:
                p_cmd[:2] = p_lv[:2] + lead * (0.022 / ln)
            p_cmd[:2] += n_a0 * step_m

            q_new, err = self.safe.solve_ik_current_se2(
                arm, p_cmd, rot_a, q_a, site_id=site_a, rot_weight=0.35, iters=30,
            )
            q_cand = q_a + np.clip(q_new - q_a, -0.042, 0.042)
            _, dtbl_a, _ = self.safe.min_env_clearance(
                arm, q_cand, check_table=True, check_conveyor=False, check_tank_non_hand=False
            )
            if err > 0.052 or dtbl_a < 0.014:
                reason = "pre_align_ik_boundary"
                break
            q_a = q_cand
            if arm == "L":
                self._step(base_se2, q_a, q_other)
            else:
                self._step(base_se2, q_other, q_a)

        for _ in range(8):
            p_cmd[:2] -= n_a0 * 0.008
            q_u, _, _, _ = self.safe.solve_guarded_ik(
                arm, p_cmd, rot_a, q_a, site_id=site_a, rot_weight=0.20, iters=25, profile=CLEARANCE_PEEL_FLOOR
            )
            q_a = q_a + np.clip(q_u - q_a, -0.055, 0.055)
            if arm == "L":
                self._step(base_se2, q_a, q_other)
            else:
                self._step(base_se2, q_other, q_a)
        self._lift_to_safe_home(base_se2)
        return reason, reached

    def _select_long_flash_pull(
        self,
        base_se2: tuple[float, float, float],
        target_box: FrontTargetBox,
        *,
        exclude_arm_cols: set[tuple[str, int]] | None = None,
    ) -> dict[str, Any] | None:
        """Select a collision-free straddle clamp on an elevated ``neg_y`` long-flash lip column."""
        t = self.task
        if "neg_y" not in t.flex_sides:
            return None
        tz = float(t.layout["table_height"])
        tk = TankPoseSE2.from_task(t)
        nu = int(t.flex_sides["neg_y"]["nu"])
        nv = int(t.flex_sides["neg_y"]["nv"])
        pts = t.flex_vertices_world("neg_y").reshape(nv, nu, 3).copy()
        q_ready = self._flash_ready_q(base_se2)
        eyaw_deg = float(wrap_angle_deg(target_box.yaw_target_deg - tk.yaw_deg))
        excluded = exclude_arm_cols or set()

        cands: list[dict[str, Any]] = []
        # Target the high-clearance elevated long-flash corners (z6 >= 88 mm -> zero table contacts).
        # A deep incoming tank needs opposing pulls to cancel the induced yaw.
        columns = (
            ((10,) if tk.y > 0.03 else (22, 23))
            if self._use_flash_ready
            else (10, 22, 23)
        )
        for col in columns:
            if col >= nu - 1:
                continue
            p6 = pts[nv - 1, col]
            p5 = pts[nv - 2, col]
            z6 = float(p6[2] - tz)
            if z6 < 0.074:
                continue
            d3 = p5 - p6
            dxy = float(np.linalg.norm(d3[:2]))
            if dxy < 1e-4:
                continue
            v_xy = d3[:2] / dxy
            # Require the outer lip to face roughly toward the robot (-Y) or outward laterally.
            if float(v_xy[1]) < 0.05 and abs(float(v_xy[0])) < 0.25:
                continue

            bite_dir = np.array([float(v_xy[0]) * 0.998, float(v_xy[1]) * 0.998, -0.04], dtype=np.float64)
            bite_dir /= max(float(np.linalg.norm(bite_dir)), 1e-9)
            p_lb_nom = p6 + bite_dir * 0.028 + np.array([0.0, 0.0, 0.004], dtype=np.float64)
            # +24 mm static PD gravity-sag pre-compensation for the 1.87 kg gripper.
            p_lb_cmd = p_lb_nom + np.array([0.0, 0.0, 0.024], dtype=np.float64)
            p_lp_cmd = p6 - bite_dir * 0.075 + np.array([0.0, 0.0, 0.028], dtype=np.float64)
            p_lh_cmd = np.array(
                [float(p_lp_cmd[0]), float(p_lp_cmd[1]), max(float(p_lp_cmd[2]) + 0.24, tz + 0.38)],
                dtype=np.float64,
            )

            arms_for_col: tuple[str, ...] = ("L",) if col <= 15 else ("R",)
            for arm in arms_for_col:
                if (arm, int(col)) in excluded:
                    continue
                s_sgn = 1.0 if arm == "L" else -1.0
                up_sign = -1.0 if arm == "L" else 1.0
                rot = _flash_straddle_rot(bite_dir, up_sign=up_sign)
                seeds = (
                    np.array([s_sgn * 0.85, -1.15, -s_sgn * 0.60, -1.10, -s_sgn * 1.45, 0.0, 0.0], dtype=np.float64),
                    np.array([s_sgn * 0.50, -0.50, -s_sgn * 1.10, -1.20, -s_sgn * 1.57, 0.0, 0.0], dtype=np.float64),
                    q_ready[arm].copy(),
                )
                best_arm: dict[str, Any] | None = None
                for sd in seeds:
                    qb, eb = self.safe.solve_ik_current_se2(
                        arm, p_lb_cmd, rot, sd, site_id=t.tcp_site[arm], rot_weight=0.40, iters=90
                    )
                    if eb > 0.018:
                        continue
                    qp, ep = self.safe.solve_ik_current_se2(
                        arm, p_lp_cmd, rot, qb, site_id=t.tcp_site[arm], rot_weight=0.38, iters=80
                    )
                    if ep > 0.018:
                        continue
                    qh, eh = self.safe.solve_ik_current_se2(
                        arm, p_lh_cmd, rot, qp, site_id=t.tcp_site[arm], rot_weight=0.22, iters=80
                    )
                    if eh > 0.035:
                        continue
                    _, db, _ = self.safe.min_env_clearance(
                        arm, qb, check_table=True, check_conveyor=False, check_tank_non_hand=True
                    )
                    _, dp, _ = self.safe.min_env_clearance(
                        arm, qp, check_table=True, check_conveyor=False, check_tank_non_hand=True
                    )
                    if min(db, dp) < 0.034:
                        continue
                    if not self._is_joint_path_safe(arm, q_ready[arm], qh, n_samples=6, min_margin=-0.002):
                        continue
                    if not self._is_joint_path_safe(arm, qh, qp, n_samples=6, min_margin=-0.002):
                        continue
                    if best_arm is None or eb < best_arm["eb"]:
                        best_arm = {
                            "arm": arm,
                            "col": int(col),
                            "rot": rot,
                            "bite_dir": bite_dir,
                            "p_lp_cmd": p_lp_cmd,
                            "qb": qb,
                            "qp": qp,
                            "qh": qh,
                            "eb": float(eb),
                            "db": float(db),
                            "x": float(p6[0]),
                            "y": float(p6[1]),
                            "z6": z6,
                        }
                    if eb < 0.005:
                        break
                if best_arm is not None:
                    cands.append(best_arm)

        if not cands:
            return None

        def _score(c: dict[str, Any]) -> float:
            # Pulling left (-X) side along -Y creates +yaw (CCW); pulling right (+X) creates -yaw (CW).
            yaw_help = 0.0
            if eyaw_deg > 8.0 and c["arm"] == "L":
                yaw_help = +0.42
            elif eyaw_deg < -8.0 and c["arm"] == "R":
                yaw_help = +0.42
            elif abs(eyaw_deg) > 15.0:
                yaw_help = -0.18
            # Flat, high-clearance corners (10, 11, 23) straddle-clamp most reliably on first attempt.
            flat_bonus = 0.14 if c["col"] in (10, 11, 23) else 0.0
            return (
                1.6 * c["z6"]
                + yaw_help
                + flat_bonus
                - 0.55 * c["y"]
                - 4.0 * c["eb"]
                + 0.40 * min(c["db"], 0.06)
            )

        return max(cands, key=_score)

    def _run_long_flash_pull_stroke(
        self,
        base_se2: tuple[float, float, float],
        plan: dict[str, Any],
        target_box: FrontTargetBox,
    ) -> tuple[str, bool]:
        """Clamp an elevated ``neg_y`` long-flash lip and drag the tank horizontally in-plane."""
        t = self.task
        tz = float(t.layout["table_height"])
        arm = str(plan["arm"])
        other = "R" if arm == "L" else "L"
        col = int(plan["col"])
        rot = plan["rot"]
        nu = int(t.flex_sides["neg_y"]["nu"])
        nv = int(t.flex_sides["neg_y"]["nv"])
        # Stay 0.8 mm inside the hard mechanical open stop so high-kp jaws never slam and spike wrist F/T.
        g_open = float(t.finger_open) + 0.0008

        viol = self._ramp_grippers(base_se2, g_open, g_open, steps=12)
        if viol:
            return viol, False
        q_rdy = self._flash_ready_q(base_se2)
        qo = q_rdy[other].copy()
        viol = self._move_to_ready(base_se2, q_rdy["L"], q_rdy["R"])
        if viol:
            return viol, False

        for qt in (plan["qh"], plan["qp"]):
            viol = self._smooth_move_dual(
                base_se2,
                qt if arm == "L" else qo,
                qt if arm == "R" else qo,
                max_dq=0.035,
                min_steps=10,
            )
            if viol:
                return viol, False

        def _hold_other() -> None:
            self._lock_base(base_se2)
            t.set_arm(other, qo)

        # Measure live gravity sag once at qp (exact across arm extensions without over-shooting L11).
        tcp_pre = t.data.site_xpos[t.tcp_site[arm]].copy()
        dz_sag = float(np.clip(float(plan["p_lp_cmd"][2]) - float(tcp_pre[2]), 0.0, 0.040))
        dz_adj = 0.0
        clamped = False
        fn = 0.0
        n1 = n2 = 0
        z_floor_bite = tz + 0.080
        g_rel = max(g_open, -0.0135)  # 27 mm release opening keeps lower jaw clear of tabletop during back-out.
        for _attempt in range(2):
            vn_s = t.flex_vertices_world("neg_y").reshape(nv, nu, 3).copy()
            p6s, p5s = vn_s[nv - 1, col], vn_s[nv - 2, col]
            p_mid_s = 0.55 * p6s + 0.45 * p5s
            p_b = np.array(
                [float(p_mid_s[0]), float(p_mid_s[1]), max(float(p_mid_s[2]) + dz_sag + dz_adj, z_floor_bite)],
                dtype=np.float64,
            )
            qa_now = t.data.qpos[t.arm_qadr[arm]].copy()
            qb_a, eb_a = self.safe.solve_ik_current_se2(
                arm, p_b, rot, qa_now, site_id=t.tcp_site[arm], rot_weight=0.38, iters=70
            )
            _, db_a, _ = self.safe.min_env_clearance(
                arm, qb_a, check_table=True, check_conveyor=False, check_tank_non_hand=False
            )
            if eb_a > 0.026 or db_a < 0.022:
                break
            viol = self._smooth_move_dual(
                base_se2,
                qb_a if arm == "L" else qo,
                qb_a if arm == "R" else qo,
                max_dq=0.030,
                min_steps=12,
            )
            if viol:
                self._ramp_grippers(base_se2, g_rel, g_rel, steps=8)
                self._lift_to_safe_home(base_se2)
                return viol, False
            qa_c = t.data.qpos[t.arm_qadr[arm]].copy()
            # Measure arm gravity-wrench magnitude right before closing so pull force guard adapts to arm extension.
            fa_idle = float(np.linalg.norm(t._filtered_wrench[arm][:3]))
            # Tilt-guarded smooth jaw close (do not trigger on arm gravity wrench ~50 N at full extension).
            g_lim = float(t.finger_closed) + 0.0025
            qg_cur = g_open
            clamped = False
            fn = 0.0
            n1 = n2 = 0
            # Wait for measured jaw travel on MIT, including the transport delay.
            for _ in range(100 if t.mit else 65):
                qg_cur = min(g_lim, qg_cur + 0.00045)
                t.set_gripper(arm, qg_cur, slam_guard=False)
                self._step(
                    base_se2,
                    qa_c if arm == "L" else qo,
                    qa_c if arm == "R" else qo,
                    substeps=6,
                )
                both_ok, fn, n1, n2 = t.flash_clamp_detail(arm, "neg_y")
                if (
                    (both_ok and fn >= 155.0)
                    or (not both_ok and fn >= 115.0)
                    or t.metrics.first_failures_s
                    or float(t.metrics.max_tank_tilt_deg) >= 1.9
                ):
                    clamped = bool(both_ok and fn >= 18.0)
                    break
                if qg_cur >= g_lim - 1e-6 and (
                    not t.mit or np.mean(t.gripper_qpos(arm)) >= t.finger_closed - 0.001
                ):
                    clamped = bool(both_ok and fn >= 18.0)
                    break
            viol = self._safety_violation()
            if viol:
                self._ramp_grippers(base_se2, g_rel, g_rel, steps=8)
                self._lift_to_safe_home(base_se2)
                return viol, False
            if clamped:
                break
            n_low, n_hi = (n2, n1) if arm == "L" else (n1, n2)
            if n_low > 0 and n_hi == 0:
                dz_adj -= 0.006 if float(plan["z6"]) < 0.080 else 0.012
            elif n_hi > 0 and n_low == 0:
                dz_adj += 0.012
            else:
                dz_adj -= 0.006 if float(plan["z6"]) < 0.080 else 0.010
            self._ramp_grippers(base_se2, g_rel, g_rel, steps=8)
            self._smooth_move_dual(
                base_se2,
                plan["qp"] if arm == "L" else qo,
                plan["qp"] if arm == "R" else qo,
                max_dq=0.028,
                min_steps=10,
            )
            self._ramp_grippers(base_se2, g_open, g_open, steps=12)

        if not (clamped and fn >= 15.0):
            self._ramp_grippers(base_se2, g_rel, g_rel, steps=10)
            self._lift_to_safe_home(base_se2)
            self._ramp_grippers(base_se2, g_open, g_open, steps=12)
            return "flash_clamp_miss", False

        qa = t.data.qpos[t.arm_qadr[arm]].copy()
        tk0 = TankPoseSE2.from_task(t)
        tcp_start = t.data.site_xpos[t.tcp_site[arm]].copy()
        # Keep a low, nearly horizontal line of pull with clearance for the lower jaw.
        z_hold = max(float(tcp_start[2]) - 0.008, tz + 0.056)
        p_pull = tcp_start.copy()
        reached = False
        reason = "flash_pull_done"
        y_pull_goal = max(target_box.y_target, -0.10 if tk0.y > 0.03 else -0.225)
        tk_prev = tk0
        stall_ticks = 0
        fa_advance_lim = min(54.0, max(48.0, fa_idle + 16.0))

        for sp in range(320):
            viol = self._safety_violation()
            if viol:
                reason = viol
                break
            tk = TankPoseSE2.from_task(t)
            if target_box.contains(tk):
                reached = True
                reason = "reached_target"
                break
            if tk.y <= y_pull_goal or (tk.y - tk0.y) <= -0.36:
                reason = "flash_pull_progress"
                break

            fa = float(np.linalg.norm(t._filtered_wrench[arm][:3]))
            tilt_now = float(t.metrics.max_tank_tilt_deg)
            if tilt_now > 2.2:
                reason = "flash_pull_tilt_guard"
                break
            if fa > 58.0:
                p_pull[1] += 0.0006
            elif fa < fa_advance_lim:
                spd = min(0.0017, 0.0009 + 0.00003 * sp)
                p_pull[1] -= spd
                # Align lateral pull with the tank CoM line to prevent unwanted yaw growth:
                # L (-X corner) pulling -Y induces +yaw (cancel with -X); R (+X corner) induces -yaw (cancel with +X).
                eyaw_now = float(wrap_angle_deg(target_box.yaw_target_deg - tk.yaw_deg))
                ex = float(target_box.x_center - tk.x)
                dx_center = float(np.clip(ex * 0.016, -0.0011, 0.0011))
                dx_yaw_comp = 0.0
                if arm == "R" and eyaw_now > 10.0:
                    dx_yaw_comp = +0.00095
                elif arm == "L" and eyaw_now < -10.0:
                    dx_yaw_comp = -0.00095
                p_pull[0] += float(np.clip(dx_center + dx_yaw_comp, -0.0014, 0.0014))
            p_pull[2] = max(z_hold, tz + 0.076)

            qan, ea = self.safe.solve_ik_current_se2(
                arm, p_pull, rot, qa, site_id=t.tcp_site[arm], rot_weight=0.22, iters=25
            )
            qac = qa + np.clip(qan - qa, -0.024, 0.024)
            _, da, _ = self.safe.min_env_clearance(
                arm,
                qac,
                check_table=True,
                check_conveyor=False,
                check_tank_non_hand=False,
            )
            if ea > 0.048 or da < 0.016:
                reason = "flash_pull_ik_boundary"
                break
            qa = qac
            both, fn, *_ = t.flash_clamp_detail(arm, "neg_y")
            if not both or fn < 25:
                reason = "flash_clamp_miss"
                break
            qg_cur = self.safe.reg_gripper_force_v2(arm, "neg_y", qg_cur, peel_cap=True)
            t.set_gripper(arm, qg_cur, slam_guard=False)
            self._step(base_se2, qa if arm == "L" else qo, qa if arm == "R" else qo)

            if sp >= 25:
                if float(np.linalg.norm(tk.xy - tk_prev.xy)) < 0.0003:
                    stall_ticks += 1
                    if stall_ticks >= 45:
                        reason = "flash_pull_stalled"
                        break
                else:
                    stall_ticks = 0
                tk_prev = tk

        # Back out along each corner's feed direction before lifting the lower jaw.
        self._ramp_grippers(base_se2, g_rel, g_rel, steps=14)
        p_back = p_pull.copy()
        travel = (-0.0025,-0.0035) if arm=="L" else (0.004,-0.0012)
        for _ in range(40):
            p_back[:2] += travel
            p_back[2] = max(float(p_back[2]), tz + (0.086 if arm=="L" else 0.115))
            q_bk, e_bk = self.safe.solve_ik_current_se2(
                arm, p_back, rot, qa, site_id=t.tcp_site[arm], rot_weight=0.22, iters=25
            )
            q_bk_c = qa + np.clip(q_bk - qa, -0.022, 0.022)
            _, d_bk, _ = self.safe.min_env_clearance(
                arm, q_bk_c, check_table=True, check_conveyor=False, check_tank_non_hand=False
            )
            if e_bk > 0.055 or d_bk < 0.018:
                break
            qa = q_bk_c
            self._step(base_se2, qa if arm == "L" else qo, qa if arm == "R" else qo, substeps=10)
        self._lift_to_safe_home(base_se2)
        self._ramp_grippers(base_se2, g_open, g_open, steps=12)
        return reason, reached

    def run(
        self,
        *,
        target_box: FrontTargetBox | None = None,
    ) -> FrontPullResult:
        """Execute fixed-base corrective pullback and alignment from the current ``task`` state."""
        t = self.task
        base_se2 = t.locked_base or (
            float(t.data.qpos[t.base_qadr[0]]),
            float(t.data.qpos[t.base_qadr[1]]),
            float(t.base_yaw()),
        )
        tbox = target_box or FrontTargetBox(x_center=base_se2[0])
        tk_init = TankPoseSE2.from_task(t)
        t0 = float(t.data.time)
        self._broken_baseline = int(t.metrics.broken)
        self._use_flash_ready = bool(self.cfg.allow_long_flash_pull and tk_init.y > 0.03)
        modes_used: list[str] = []
        strokes = 0
        last_reason = ""
        success = False

        if self._on_frame is not None and self.cfg.record_every > 0:
            self._on_frame()

        if tbox.contains(tk_init):
            success = True
            last_reason = "already_in_target"
        else:
            init_viol = ""
            if self.cfg.allow_jaw_flank_reach:
                # Open jaws and stage arms high-wide before planning so tank and clearance match live state.
                init_viol = self._ramp_grippers(base_se2, float(t.finger_open), float(t.finger_open))
            if not init_viol:
                q_rdy = self._ready_q(base_se2)
                init_viol = self._move_to_ready(base_se2, q_rdy["L"], q_rdy["R"])
            if init_viol:
                last_reason = init_viol
            prev_bimanual_stalled = False
            failed_flash_cols: set[tuple[str, int]] = set()
            for _ in range(0 if init_viol else self.cfg.max_strokes):
                viol = self._safety_violation()
                if viol:
                    last_reason = viol
                    break
                tk_now = TankPoseSE2.from_task(t)
                if tbox.contains(tk_now):
                    success = True
                    last_reason = "reached_target"
                    break

                reach = -0.20 if self._use_flash_ready else -0.02
                can_flash = self.cfg.allow_long_flash_pull and tk_now.y > reach
                prefer_flash = can_flash and (self._use_flash_ready or prev_bimanual_stalled)
                grasp = None if prefer_flash else self._select_bimanual_grasp(base_se2)
                if grasp is not None:
                    strokes += 1
                    modes_used.append(f"bimanual_{grasp['mode']}")
                    last_reason, reached = self._run_bimanual_stroke(base_se2, grasp, tbox)
                    prev_bimanual_stalled = last_reason in ("stroke_stalled", "ik_boundary")
                    if reached:
                        success = True
                        break
                    if last_reason.startswith(
                        ("force_exceeded", "tank_tilt", "non_hand", "metal_tank", "robot_table", "flash_broken")
                    ):
                        break
                    continue

                flash_plan = (
                    self._select_long_flash_pull(base_se2, tbox, exclude_arm_cols=failed_flash_cols)
                    if can_flash
                    else None
                )
                if flash_plan is not None:
                    strokes += 1
                    modes_used.append(f"flash_pull_{flash_plan['arm']}{flash_plan['col']}")
                    tk_before_f = TankPoseSE2.from_task(t)
                    last_reason, reached = self._run_long_flash_pull_stroke(base_se2, flash_plan, tbox)
                    tk_after_f = TankPoseSE2.from_task(t)
                    prev_bimanual_stalled = False
                    if last_reason == "flash_clamp_miss" or (
                        last_reason == "flash_pull_stalled" and (tk_after_f.y - tk_before_f.y) > -0.035
                    ):
                        failed_flash_cols.add((str(flash_plan["arm"]), int(flash_plan["col"])))
                    if reached:
                        success = True
                        break
                    if last_reason.startswith(
                        ("force_exceeded", "tank_tilt", "non_hand", "metal_tank", "robot_table", "flash_broken")
                    ):
                        break
                    continue

                if prefer_flash:
                    grasp = self._select_bimanual_grasp(base_se2)
                    if grasp is not None:
                        strokes += 1
                        modes_used.append(f"bimanual_{grasp['mode']}")
                        last_reason, reached = self._run_bimanual_stroke(base_se2, grasp, tbox)
                        prev_bimanual_stalled = last_reason in ("stroke_stalled", "ik_boundary")
                        if reached:
                            success = True
                            break
                        if last_reason.startswith(
                            ("force_exceeded", "tank_tilt", "non_hand", "metal_tank", "robot_table", "flash_broken")
                        ):
                            break
                        continue

                if self.cfg.allow_single_arm_pre_align:
                    plan = self._select_single_arm_pre_align(base_se2, tbox)
                    if plan is None:
                        last_reason = "ik_unreachable"
                        break
                    strokes += 1
                    modes_used.append(f"single_{plan['arm']}_{plan['mode']}")
                    last_reason, reached = self._run_single_arm_stroke(base_se2, plan, tbox)
                    prev_bimanual_stalled = False
                    if reached:
                        success = True
                        break
                    if last_reason.startswith(
                        ("force_exceeded", "tank_tilt", "non_hand", "metal_tank", "robot_table", "flash_broken")
                    ):
                        break
                else:
                    last_reason = "ik_unreachable"
                    break

        # Hold current safe joint posture while tank settles (never snap discontinuously to home_q).
        q_l_hold = t.data.qpos[t.arm_qadr["L"]].copy()
        q_r_hold = t.data.qpos[t.arm_qadr["R"]].copy()
        for _ in range(15):
            self._step(base_se2, q_l_hold, q_r_hold, substeps=10)

        tk_final = TankPoseSE2.from_task(t)
        viol_final = self._safety_violation()
        if viol_final:
            success = False
            last_reason = viol_final
        elif tbox.contains(tk_final):
            success = True
            last_reason = ""
        else:
            success = False
            if not last_reason or last_reason in ("reached_target", "pre_align_progress", "pre_align_done"):
                last_reason = "outside_target_box"

        m = t.metrics
        return FrontPullResult(
            success=bool(success),
            failure_reason="" if success else last_reason,
            base_se2=(round(base_se2[0], 4), round(base_se2[1], 4), round(math.degrees(base_se2[2]), 2)),
            initial_pose=(round(tk_init.x, 4), round(tk_init.y, 4), round(tk_init.yaw_deg, 2)),
            final_pose=(round(tk_final.x, 4), round(tk_final.y, 4), round(tk_final.yaw_deg, 2)),
            final_errors=tuple(round(v, 4) for v in tbox.errors(tk_final)),
            strokes=int(strokes),
            duration_s=round(float(t.data.time) - t0, 3),
            modes_used=modes_used,
            peak_single_arm_force_n=round(float(m.peak_single_arm_force_n), 2),
            max_tank_tilt_deg=round(float(m.max_tank_tilt_deg), 2),
            broken_seams=max(0, int(m.broken) - self._broken_baseline),
            non_hand_tank_contacts=int(m.non_hand_tank_contacts),
            non_pad_metal_tank_contacts=int(m.non_pad_metal_tank_contacts),
            robot_table_contacts=int(m.robot_table_contacts),
            tank_dent_safe=bool(m.tank_dent_safe),
        )
