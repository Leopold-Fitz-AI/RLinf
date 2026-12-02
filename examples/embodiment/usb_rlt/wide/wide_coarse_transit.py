# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Collision-free, inter-arm-safe, strictly robot-only Jacobian/IK coarse transit controller.

Zero privileged object/socket/holder pose is ever read:
  - Uses a private scratch ``MjData(task.rm)`` with ``mj_kinematics`` + ``mj_comPos`` ONLY
    (never ``mj_forward`` or unfiltered ``contact`` queries, because ``task.rm`` retains
    ``usb_holder`` and ``socket`` bodies).
  - Enforces inter-arm clearance (>= 0.020 m PolicyExecutor guard, planned >= 0.028 m,
    per-step gate >= 0.023 m), robot-only self-collision clearance, joint limits, and
    constant analytical table-box clearance across all tabletop placements.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

try:
    from .wide_relative_switcher import clamp_gripper_command
    from .wide_types import (
        TABLE_BOX_HALF_EXTENTS,
        TABLE_BOX_POS,
        TABLE_ROT,
        TABLE_X_MIN,
        Z_CLEAR_ABOVE_PLUG,
        Z_HOLDER_INSPECT,
        Z_SOCKET_INSPECT,
        Z_SOCKET_TRANSIT,
        Z_STAGING_HIGH,
        TargetEstimate2D,
        TransitPlan,
        TransitStatus,
        resolve_table_normal,
        table_z_at,
        target_rotation_from_yaw,
        tool_axial_axis,
    )
except ImportError:
    from wide_relative_switcher import clamp_gripper_command
    from wide_types import (
        TABLE_BOX_HALF_EXTENTS,
        TABLE_BOX_POS,
        TABLE_ROT,
        TABLE_X_MIN,
        Z_CLEAR_ABOVE_PLUG,
        Z_HOLDER_INSPECT,
        Z_SOCKET_INSPECT,
        Z_SOCKET_TRANSIT,
        Z_STAGING_HIGH,
        TargetEstimate2D,
        TransitPlan,
        TransitStatus,
        resolve_table_normal,
        table_z_at,
        target_rotation_from_yaw,
        tool_axial_axis,
    )

# Strict whitelist of robot body prefixes (excludes world, usb_holder, socket, plug).
_ROBOT_BODY_PREFIXES = (
    "pelvis",
    "torso",
    "waist",
    "head",
    "logo",
    "imu",
    "d435",
    "mid360",
    "left_",
    "right_",
)
_FORBIDDEN_TOKENS = ("holder", "socket", "plug", "dock", "table", "workbench")
_ARM_BODY_TOKENS = ("shoulder", "elbow", "wrist", "dex1")

# Curated multi-seed bank covering tabletop right-arm elbow/wrist basins for vertical downward tool,
# including low-table (-60 mm), near-left-arm (Y -> -0.02 m), and extreme yaw (+-75 deg) branches.
_DEFAULT_IK_SEEDS: tuple[np.ndarray, ...] = (
    np.array([-1.304, -0.848, 1.296, 0.777, 0.059, 0.212, 1.459], dtype=np.float64),
    np.array([-1.440, -0.400, 1.420, 0.960, 0.150, 0.490, 1.400], dtype=np.float64),
    np.array([-1.350, -0.550, 0.700, 1.050, -0.350, 0.300, 0.800], dtype=np.float64),
    np.array([-1.380, -0.220, 0.450, 1.250, -0.700, 0.550, 1.150], dtype=np.float64),
    np.array([-1.320, -0.300, 0.850, 1.200, -0.400, -0.450, 1.250], dtype=np.float64),
    np.array([-1.150, -0.750, 1.000, 0.850, 0.100, 0.150, 0.950], dtype=np.float64),
    np.array([-0.950, -0.650, 1.100, 0.850, 0.150, 0.250, 1.250], dtype=np.float64),
    np.array([-1.050, -0.300, 0.200, 0.850, -0.450, 0.350, 0.900], dtype=np.float64),
    np.array([-1.350, -0.850, 1.550, 0.650, 0.450, -0.250, 1.450], dtype=np.float64),
    np.array([-1.200, -0.200, -1.250, 0.750, -0.600, 0.300, -1.350], dtype=np.float64),
    np.array([-1.420, -0.150, 0.550, 1.050, -0.850, 0.500, 1.200], dtype=np.float64),
)

# Verified G1 high-side staging joint postures that abduct cleanly around the table front edge
# (x_table_min = 0.3158 m) with >= 95 mm table clearance and >= 100 mm inter-arm clearance.
_Q_SIDE_LIFT = np.array([0.12, -1.40, -0.30, 0.05, 0.30, 0.65, 0.95], dtype=np.float64)
_Q_HIGH_STAGING = np.array([0.00, -1.95, -0.45, -0.45, 0.55, 0.95, 1.35], dtype=np.float64)
_Q_TABLE_ENTRY = np.array([-0.55, -1.45, 0.25, 0.10, 0.35, 0.65, 1.35], dtype=np.float64)


def _est_xyz(est: TargetEstimate2D, z_m: float) -> np.ndarray:
    """Duck-typed 3D target extraction compatible with any TargetEstimate2D exposing ``xy_m``."""
    return np.array([float(est.xy_m[0]), float(est.xy_m[1]), float(z_m)], dtype=np.float64)


def _is_robot_body(name: str) -> bool:
    low = name.lower()
    if any(tok in low for tok in _FORBIDDEN_TOKENS):
        return False
    return low.startswith(_ROBOT_BODY_PREFIXES)


def _arm_geoms_robot_only(model: mujoco.MjModel, side: str) -> np.ndarray:
    """Match ``observer_clearance.arm_geoms`` strictly on robot arm bodies (incl. camera hulls)."""
    geoms = []
    for gid in range(model.ngeom):
        bname = model.body(int(model.geom_bodyid[gid])).name
        gname = model.geom(gid).name
        if not bname.startswith(side + "_"):
            continue
        if not any(tok in bname for tok in _ARM_BODY_TOKENS):
            continue
        if model.geom_contype[gid] != 0 or "camera_" in gname:
            geoms.append(gid)
    return np.array(geoms, dtype=int)


def _point_to_aabb_distance(p: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> float:
    """Signed distance from 3D point ``p`` to axis-aligned box ``[bmin, bmax]`` (negative inside)."""
    clamped = np.clip(p, bmin, bmax)
    outside = np.linalg.norm(p - clamped)
    if outside > 0.0:
        return float(outside)
    # Inside box: negative distance to nearest face
    d_faces = np.minimum(p - bmin, bmax - p)
    return -float(np.min(d_faces))


class RobotOnlyKinematics:
    """Strictly whitelisted robot-only FK, Jacobian, inter-arm, self, and table-box kinematics.

    Guarantees by construction that ``usb_holder``, ``socket``, and ``plug`` are never queried.
    """

    def __init__(self, task) -> None:
        self._rm: mujoco.MjModel = task.rm
        self._kd: mujoco.MjData = mujoco.MjData(self._rm)
        self._rtool: int = int(task.rtool)
        self._aq: np.ndarray = np.asarray(task.aq, dtype=int).copy()
        self._ad: np.ndarray = np.asarray(task.ad, dtype=int).copy()
        self._lo: np.ndarray = np.asarray(task.lo, dtype=np.float64).copy()
        self._hi: np.ndarray = np.asarray(task.hi, dtype=np.float64).copy()
        self._q_mid: np.ndarray = 0.5 * (self._lo + self._hi)
        self._q_half: np.ndarray = 0.5 * (self._hi - self._lo)
        # Natural human-like elbow branch upper bound: q[3] = 1.40 rad is full straight extension;
        # capping tabletop IK at 1.48 rad eliminates backwards-hyperextended elbow branch flips.
        self._ik_lo: np.ndarray = self._lo + 0.010
        self._ik_hi: np.ndarray = self._hi - 0.010
        self._ik_hi[3] = min(float(self._ik_hi[3]), 1.48)
        # Exact tilted table-local solid volume extending down to floor (z_local <= +half_z).
        self._table_loc_min = np.array(
            [-TABLE_BOX_HALF_EXTENTS[0], -TABLE_BOX_HALF_EXTENTS[1], -1.0], dtype=np.float64
        )
        self._table_loc_max = np.array(
            [TABLE_BOX_HALF_EXTENTS[0], TABLE_BOX_HALF_EXTENTS[1], TABLE_BOX_HALF_EXTENTS[2]], dtype=np.float64
        )
        self._table_z_offset_m: float = 0.0

        # Build explicit robot-only body whitelist and assert zero scene-object contamination.
        self._robot_body_ids: set[int] = {
            bid for bid in range(self._rm.nbody) if _is_robot_body(self._rm.body(bid).name)
        }
        for bid in self._robot_body_ids:
            bname = self._rm.body(bid).name.lower()
            assert not any(tok in bname for tok in _FORBIDDEN_TOKENS), f"Forbidden body in whitelist: {bname}"

        # Inter-arm geom pairs (exact left_* vs right_* arm pairs incl. camera housings).
        left_arm = _arm_geoms_robot_only(self._rm, "left")
        right_arm = _arm_geoms_robot_only(self._rm, "right")
        ia, ib = np.meshgrid(left_arm, right_arm, indexing="ij")
        self._interarm_a = ia.ravel()
        self._interarm_b = ib.ravel()
        self._interarm_radii = self._rm.geom_rbound[self._interarm_a] + self._rm.geom_rbound[self._interarm_b]

        # Robot self-collision pairs: distal right arm vs torso/head/pelvis/waist/legs.
        distal_right = np.array(
            [
                g
                for g in right_arm
                if any(tok in self._rm.body(int(self._rm.geom_bodyid[g])).name for tok in ("elbow", "wrist", "dex1"))
            ],
            dtype=int,
        )
        body_core = np.array(
            [
                gid
                for gid in range(self._rm.ngeom)
                if int(self._rm.geom_bodyid[gid]) in self._robot_body_ids
                and not self._rm.body(int(self._rm.geom_bodyid[gid])).name.startswith("right_")
                and not self._rm.body(int(self._rm.geom_bodyid[gid])).name.startswith("left_")
                and self._rm.geom_contype[gid] != 0
            ],
            dtype=int,
        )
        sa, sb = np.meshgrid(distal_right, body_core, indexing="ij")
        self._self_a = sa.ravel()
        self._self_b = sb.ravel()
        self._self_radii = self._rm.geom_rbound[self._self_a] + self._rm.geom_rbound[self._self_b]

        # Right-arm body IDs checked analytically against static table AABB.
        self._table_check_bodies: list[tuple[int, float]] = []
        for bname, rad in (
            ("right_elbow_link", 0.042),
            ("right_wrist_roll_link", 0.036),
            ("right_wrist_pitch_link", 0.036),
            ("right_wrist_yaw_link", 0.036),
            ("right_dex1_base_link", 0.040),
        ):
            bid = self._rm.body(bname).id
            assert bid in self._robot_body_ids
            self._table_check_bodies.append((int(bid), float(rad)))

        # Final invariant check: ZERO checked geoms belong to usb_holder, socket, or plug.
        all_checked = np.unique(np.concatenate([self._interarm_a, self._interarm_b, self._self_a, self._self_b]))
        for gid in all_checked:
            bid = int(self._rm.geom_bodyid[int(gid)])
            assert bid in self._robot_body_ids, f"Non-robot geom {gid} (body {self._rm.body(bid).name}) in check set!"

        self.sync_base_qpos(task)

    @property
    def lo(self) -> np.ndarray:
        return self._lo

    @property
    def hi(self) -> np.ndarray:
        return self._hi

    @property
    def aq(self) -> np.ndarray:
        return self._aq

    @property
    def table_z_offset_m(self) -> float:
        return self._table_z_offset_m

    def set_table_z_offset(self, dz_m: float) -> None:
        """Shift analytical table-AABB clearance plane along world +Z by ``dz_m`` [m]."""
        self._table_z_offset_m = float(dz_m) if np.isfinite(dz_m) else 0.0

    def set_table_z_ref(
        self,
        xy_m: tuple[float, float] | np.ndarray,
        z_table_m: float | None,
        *,
        safety_pad_m: float = 0.0,
    ) -> float:
        """Align analytical table AABB height to RGB-estimated ``z_table_m`` at ``xy_m``."""
        if z_table_m is None or not np.isfinite(z_table_m):
            dz = float(safety_pad_m)
        else:
            dz = float(z_table_m) - float(table_z_at(float(xy_m[0]), float(xy_m[1]))) + float(safety_pad_m)
        self.set_table_z_offset(dz)
        return self._table_z_offset_m

    def sync_base_qpos(self, task) -> None:
        """Copy robot-only joint encoders ``qpos[:rm.nq]`` into private scratch ``MjData``."""
        self._kd.qpos[:] = task.d.qpos[: self._rm.nq]
        self._kd.qvel[:] = 0.0
        mujoco.mj_kinematics(self._rm, self._kd)

    def _set_q(self, q7: np.ndarray) -> None:
        self._kd.qpos[self._aq] = np.asarray(q7, dtype=np.float64)
        mujoco.mj_kinematics(self._rm, self._kd)

    def fk(self, q7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute right-arm TCP ``(pos3, R3x3)`` from robot-only URDF kinematics."""
        self._set_q(q7)
        return (
            self._kd.site_xpos[self._rtool].copy(),
            self._kd.site_xmat[self._rtool].reshape(3, 3).copy(),
        )

    def gravity_torque(self, q7: np.ndarray) -> np.ndarray:
        """Compute robot-only URDF static gravity torque ``tau_g(q7)`` via ``mj_rne``."""
        self._set_q(q7)
        self._kd.qvel[:] = 0.0
        self._kd.qacc[:] = 0.0
        mujoco.mj_comPos(self._rm, self._kd)
        mujoco.mj_crb(self._rm, self._kd)
        tau = np.zeros(self._rm.nv, dtype=np.float64)
        mujoco.mj_rne(self._rm, self._kd, 0, tau)
        return tau[self._ad].copy()

    def jacobian(self, q7: np.ndarray) -> np.ndarray:
        """Compute exact 6x7 right-arm TCP Jacobian from robot-only URDF model."""
        self._set_q(q7)
        mujoco.mj_comPos(self._rm, self._kd)
        jacp = np.zeros((3, self._rm.nv), dtype=np.float64)
        jacr = np.zeros((3, self._rm.nv), dtype=np.float64)
        mujoco.mj_jacSite(self._rm, self._kd, jacp, jacr, self._rtool)
        return np.vstack([jacp[:, self._ad], jacr[:, self._ad]])

    def min_singular_value(self, q7: np.ndarray) -> float:
        """Return smallest singular value ``sigma_min(J(q7))`` from robot-only URDF Jacobian."""
        J = self.jacobian(q7)
        return float(np.linalg.svd(J, compute_uv=False)[-1])

    def _min_pair_dist(
        self,
        ga: np.ndarray,
        gb: np.ndarray,
        radii: np.ndarray,
        limit: float,
    ) -> float:
        if len(ga) == 0:
            return float(limit)
        lower = np.linalg.norm(self._kd.geom_xpos[ga] - self._kd.geom_xpos[gb], axis=1) - radii
        closest = float(limit)
        for idx in np.where(lower < limit)[0]:
            d = float(mujoco.mj_geomDistance(self._rm, self._kd, int(ga[idx]), int(gb[idx]), closest, None))
            if d < closest:
                closest = d
        return closest

    def min_interarm_distance(self, q7: np.ndarray, limit: float = 0.06) -> float:
        """Minimum distance [m] between left and right robot arms (incl. camera hulls)."""
        self._set_q(q7)
        return self._min_pair_dist(self._interarm_a, self._interarm_b, self._interarm_radii, limit)

    def min_self_distance(self, q7: np.ndarray, limit: float = 0.03) -> float:
        """Minimum distance [m] between distal right arm and robot torso/head/pelvis."""
        self._set_q(q7)
        return self._min_pair_dist(self._self_a, self._self_b, self._self_radii, limit)

    def min_table_clearance(self, q7: np.ndarray) -> float:
        """Analytical minimum clearance [m] of right-arm links & fingers to dynamic table plane."""
        self._set_q(q7)
        table_pos = TABLE_BOX_POS + np.array([0.0, 0.0, self._table_z_offset_m], dtype=np.float64)
        min_d = float("inf")
        for bid, rad in self._table_check_bodies:
            p_loc = TABLE_ROT.T @ (self._kd.xpos[bid] - table_pos)
            d = _point_to_aabb_distance(p_loc, self._table_loc_min, self._table_loc_max) - rad
            if d < min_d:
                min_d = d
        # Finger collision mesh bottom sits at tcp + R_tool @ [±0.015, 0, -0.0277] (tool +Z points down)
        p_tcp = self._kd.site_xpos[self._rtool]
        R_tcp = self._kd.site_xmat[self._rtool].reshape(3, 3)
        for sx in (-0.015, 0.015):
            p_fing = p_tcp + R_tcp @ np.array([sx, 0.0, -0.0277], dtype=np.float64)
            p_loc = TABLE_ROT.T @ (p_fing - table_pos)
            d_f = _point_to_aabb_distance(p_loc, self._table_loc_min, self._table_loc_max) - 0.006
            if d_f < min_d:
                min_d = d_f
        return float(min_d)

    def check_config_safety(
        self,
        q7: np.ndarray,
        *,
        min_interarm_m: float = 0.026,
        min_self_m: float = 0.003,
        min_table_m: float = 0.005,
        joint_margin_rad: float = 0.003,
    ) -> tuple[bool, dict[str, float]]:
        """Evaluate all robot-only safety clearances at configuration ``q7``."""
        q = np.asarray(q7, dtype=np.float64)
        j_margin = float(np.min(np.minimum(q - self._lo, self._hi - q)))
        self._set_q(q)
        d_inter = self._min_pair_dist(self._interarm_a, self._interarm_b, self._interarm_radii, 0.08)
        d_self = self._min_pair_dist(self._self_a, self._self_b, self._self_radii, 0.04)
        d_table = self.min_table_clearance(q)
        ok = (
            j_margin >= joint_margin_rad
            and d_inter >= min_interarm_m
            and d_self >= min_self_m
            and d_table >= min_table_m
        )
        return ok, dict(
            joint_margin_rad=j_margin,
            interarm_m=d_inter,
            self_m=d_self,
            table_m=d_table,
        )

    def _damped_gn_ik(
        self,
        p_tgt: np.ndarray,
        R_tgt: np.ndarray,
        q_init: np.ndarray,
        *,
        max_iters: int = 45,
        damping: float = 0.015,
        nullspace_gain: float = 0.03,
        joint_pad: float = 0.010,
    ) -> tuple[np.ndarray, float, float]:
        """Fast analytic-Jacobian damped Gauss-Newton IK with box projection and nullspace bias."""
        lo = np.maximum(self._lo + joint_pad, self._ik_lo)
        hi = np.minimum(self._hi - joint_pad, self._ik_hi)
        q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), lo, hi)
        p_goal = np.asarray(p_tgt, dtype=np.float64)
        R_goal = np.asarray(R_tgt, dtype=np.float64)

        ep = float("inf")
        er = float("inf")
        for _ in range(max_iters):
            p_cur, R_cur = self.fk(q)
            dp = p_goal - p_cur
            dr = Rotation.from_matrix(R_goal @ R_cur.T).as_rotvec()
            ep = float(np.linalg.norm(dp))
            er = float(np.linalg.norm(dr))
            if ep < 1e-4 and er < 5e-4:
                break

            # Cap per-iteration Cartesian step for stable convergence from distant seeds
            if ep > 0.08:
                dp = dp * (0.08 / ep)
            if er > 0.35:
                dr = dr * (0.35 / er)
            err6 = np.concatenate([dp, dr])

            J = self.jacobian(q)
            JJt = J @ J.T + (damping ** 2) * np.eye(6)
            J_pinv = J.T @ np.linalg.inv(JJt)
            dq = J_pinv @ err6

            if nullspace_gain > 0.0:
                N = np.eye(7) - J_pinv @ J
                # Pull away from joint limits smoothly in the 1-DoF kinematic nullspace
                push = (self._q_mid - q) / self._q_half
                dq = dq + nullspace_gain * (N @ push)

            dq = np.clip(dq, -0.25, 0.25)
            q_new = np.clip(q + dq, lo, hi)
            if float(np.max(np.abs(q_new - q))) < 1e-6:
                q = q_new
                break
            q = q_new

        p_cur, R_cur = self.fk(q)
        ep = float(np.linalg.norm(p_goal - p_cur))
        er = float(np.linalg.norm(Rotation.from_matrix(R_goal @ R_cur.T).as_rotvec()))
        return q, ep, er

    def solve_ik(
        self,
        p_tgt: np.ndarray,
        R_tgt: np.ndarray,
        q_init: np.ndarray,
        *,
        min_interarm_m: float = 0.028,
        min_self_m: float = 0.004,
        min_table_m: float = 0.005,
        prefer_continuity: bool = True,
        max_pos_err_m: float = 0.0015,
        max_rot_err_rad: float = np.deg2rad(1.2),
        allow_pos_priority: bool = False,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Solve continuous multi-seed robot-only 7-DoF IK respecting all safety clearances."""
        q0 = np.asarray(q_init, dtype=np.float64)

        # Fast path: warm-start from current posture preserves branch continuity during arcs.
        q_warm, ep_w, er_w = self._damped_gn_ik(p_tgt, R_tgt, q0)
        ok_w, clr_w = self.check_config_safety(
            q_warm,
            min_interarm_m=min_interarm_m,
            min_self_m=min_self_m,
            min_table_m=min_table_m,
        )
        if prefer_continuity and ok_w and ep_w <= max_pos_err_m and er_w <= max_rot_err_rad and clr_w["joint_margin_rad"] >= 0.04:
            return q_warm, dict(pos_err_m=ep_w, rot_err_rad=er_w, safe=1.0, **clr_w)

        candidates: list[tuple[float, np.ndarray, dict[str, float]]] = []
        seeds = [q0, *_DEFAULT_IK_SEEDS]
        for idx, seed in enumerate(seeds):
            q_s, ep, er = (q_warm, ep_w, er_w) if idx == 0 else self._damped_gn_ik(p_tgt, R_tgt, seed)
            ok, clr = self.check_config_safety(
                q_s,
                min_interarm_m=min_interarm_m,
                min_self_m=min_self_m,
                min_table_m=min_table_m,
            )
            dist_q0 = float(np.linalg.norm(q_s - q0))
            cost = (
                ep * 1000.0
                + np.degrees(er) * 2.0
                + (0.0 if ok else 500.0)
                + (0.35 * dist_q0 if prefer_continuity else 0.05 * dist_q0)
                - 1.5 * min(clr["joint_margin_rad"], 0.25)
                - 40.0 * min(clr["interarm_m"], 0.06)
            )
            candidates.append((cost, q_s, dict(pos_err_m=ep, rot_err_rad=er, safe=1.0 if ok else 0.0, **clr)))

        candidates.sort(key=lambda item: item[0])
        _, best_q, best_info = candidates[0]

        # Active-set bounded TRF polish when a joint hits its box bound (e.g. wrist_yaw near +1.60):
        # exact box-constrained TRF redistributes the residual across the remaining free DoFs.
        if best_info["pos_err_m"] > 0.0005 or best_info["rot_err_rad"] > np.deg2rad(0.4):
            lo_b = self._ik_lo.copy()
            hi_b = self._ik_hi.copy()
            p_goal = np.asarray(p_tgt, dtype=np.float64)
            R_goal = np.asarray(R_tgt, dtype=np.float64)

            def _trf_res(q_vec: np.ndarray) -> np.ndarray:
                pc, Rc = self.fk(q_vec)
                dp = (pc - p_goal) * 1000.0
                dr = Rotation.from_matrix(R_goal @ Rc.T).as_rotvec() * 200.0
                return np.concatenate([dp, dr])

            for seed_trf in (best_q, _DEFAULT_IK_SEEDS[2], _DEFAULT_IK_SEEDS[3]):
                x0 = np.clip(seed_trf, lo_b + 1e-4, hi_b - 1e-4)
                fit = least_squares(_trf_res, x0, bounds=(lo_b, hi_b), max_nfev=80, ftol=1e-8, xtol=1e-8)
                q_t = fit.x
                pc, Rc = self.fk(q_t)
                ep_t = float(np.linalg.norm(pc - p_goal))
                er_t = float(np.linalg.norm(Rotation.from_matrix(R_goal @ Rc.T).as_rotvec()))
                ok_t, clr_t = self.check_config_safety(
                    q_t,
                    min_interarm_m=min_interarm_m,
                    min_self_m=min_self_m,
                    min_table_m=min_table_m,
                )
                if ok_t and (ep_t + er_t * 0.1) < (best_info["pos_err_m"] + best_info["rot_err_rad"] * 0.1):
                    best_q = q_t
                    best_info = dict(pos_err_m=ep_t, rot_err_rad=er_t, safe=1.0, **clr_t)
                    if ep_t <= 0.0003 and er_t <= np.deg2rad(0.2):
                        break

        # Reach-boundary position-priority TRF polish (opt-in for P1 grasp descent): when standard
        # rot-weighted IK still exceeds max_pos_err_m near full elbow extension (q[3] ~ 1.44 rad),
        # trade up to 2.2 deg of wrist orientation for sub-millimeter finger centering.
        if allow_pos_priority and best_info["pos_err_m"] > max_pos_err_m:
            lo_b = self._ik_lo.copy()
            hi_b = self._ik_hi.copy()
            p_goal = np.asarray(p_tgt, dtype=np.float64)
            R_goal = np.asarray(R_tgt, dtype=np.float64)

            def _trf_pos_res(q_vec: np.ndarray) -> np.ndarray:
                pc, Rc = self.fk(q_vec)
                dp = (pc - p_goal) * 1000.0
                dr = Rotation.from_matrix(R_goal @ Rc.T).as_rotvec() * 35.0
                return np.concatenate([dp, dr])

            x0 = np.clip(best_q, lo_b + 1e-4, hi_b - 1e-4)
            fit_p = least_squares(_trf_pos_res, x0, bounds=(lo_b, hi_b), max_nfev=80, ftol=1e-8, xtol=1e-8)
            q_p = fit_p.x
            pc, Rc = self.fk(q_p)
            ep_p = float(np.linalg.norm(pc - p_goal))
            er_p = float(np.linalg.norm(Rotation.from_matrix(R_goal @ Rc.T).as_rotvec()))
            ok_p, clr_p = self.check_config_safety(
                q_p,
                min_interarm_m=min_interarm_m,
                min_self_m=min_self_m,
                min_table_m=min_table_m,
            )
            if ok_p and ep_p < best_info["pos_err_m"] and er_p <= np.deg2rad(2.2):
                best_q = q_p
                best_info = dict(pos_err_m=ep_p, rot_err_rad=er_p, safe=1.0, **clr_p)

        return best_q, best_info


class WideCoarseTransit:
    """Collision-free, inter-arm-safe arc planner and executor for tabletop random placement."""

    def __init__(
        self,
        kin: RobotOnlyKinematics,
        *,
        plan_interarm_m: float = 0.028,
        step_interarm_m: float = 0.023,
        plan_self_m: float = 0.004,
        step_self_m: float = 0.002,
        default_max_dq: float = 0.026,
    ) -> None:
        self.kin = kin
        self.plan_interarm_m = float(plan_interarm_m)
        self.step_interarm_m = float(step_interarm_m)
        self.plan_self_m = float(plan_self_m)
        self.step_self_m = float(step_self_m)
        self.default_max_dq = float(default_max_dq)

    def verify_edge(
        self,
        q_a: np.ndarray,
        q_b: np.ndarray,
        *,
        step_rad: float = 0.025,
        min_interarm_m: float | None = None,
        min_self_m: float | None = None,
        min_table_m: float = 0.005,
        min_tcp_z_over_table: float | None = None,
    ) -> tuple[bool, float, float]:
        """Check robot-only safety along linear joint segment ``q_a -> q_b``."""
        inter_thr = self.plan_interarm_m if min_interarm_m is None else float(min_interarm_m)
        self_thr = self.plan_self_m if min_self_m is None else float(min_self_m)
        qa = np.asarray(q_a, dtype=np.float64)
        qb = np.asarray(q_b, dtype=np.float64)
        max_diff = float(np.max(np.abs(qb - qa)))
        n = max(1, int(np.ceil(max_diff / max(step_rad, 1e-3))))
        min_inter = float("inf")
        min_self = float("inf")
        for i in range(n + 1):
            alpha = i / n
            q = (1.0 - alpha) * qa + alpha * qb
            ok, clr = self.kin.check_config_safety(
                q,
                min_interarm_m=inter_thr,
                min_self_m=self_thr,
                min_table_m=min_table_m,
            )
            min_inter = min(min_inter, clr["interarm_m"])
            min_self = min(min_self, clr["self_m"])
            if not ok:
                return False, min_inter, min_self
            if min_tcp_z_over_table is not None:
                p_tcp, _ = self.kin.fk(q)
                if p_tcp[0] >= TABLE_X_MIN - 0.05 and p_tcp[2] < min_tcp_z_over_table:
                    return False, min_inter, min_self
        return True, min_inter, min_self

    def _build_cartesian_segment(
        self,
        q_start: np.ndarray,
        p_end: np.ndarray,
        R_end: np.ndarray,
        *,
        step_m: float = 0.015,
        step_rad: float = 0.08,
        min_table_m: float = 0.005,
        min_tcp_z_over_table: float | None = None,
    ) -> tuple[list[np.ndarray], float, float]:
        """Generate smooth Cartesian + Slerp joint waypoints from ``q_start`` to ``(p_end, R_end)``."""
        p0, R0 = self.kin.fk(q_start)
        p1 = np.asarray(p_end, dtype=np.float64)
        R1 = np.asarray(R_end, dtype=np.float64)
        dp_norm = float(np.linalg.norm(p1 - p0))
        dr_norm = float(np.linalg.norm(Rotation.from_matrix(R1 @ R0.T).as_rotvec()))
        n = max(2, int(np.ceil(max(dp_norm / step_m, dr_norm / step_rad))))
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, R1], axis=0)))

        wps: list[np.ndarray] = []
        q_prev = np.asarray(q_start, dtype=np.float64).copy()
        min_inter = float("inf")
        min_self = float("inf")
        for i in range(1, n + 1):
            s = i / n
            p_i = (1.0 - s) * p0 + s * p1
            R_i = slerp(s).as_matrix()
            q_i, info = self.kin.solve_ik(
                p_i,
                R_i,
                q_prev,
                min_interarm_m=self.plan_interarm_m,
                min_self_m=self.plan_self_m,
                min_table_m=min_table_m,
                prefer_continuity=True,
            )
            ok_e, d_inter, d_self = self.verify_edge(
                q_prev,
                q_i,
                min_table_m=min_table_m,
                min_tcp_z_over_table=min_tcp_z_over_table,
            )
            if not ok_e and info["safe"] < 0.5:
                # Retry with relaxed continuity so redundant arm can re-route around left arm
                q_i, info = self.kin.solve_ik(
                    p_i,
                    R_i,
                    q_prev,
                    min_interarm_m=self.plan_interarm_m,
                    min_self_m=self.plan_self_m,
                    min_table_m=min_table_m,
                    prefer_continuity=False,
                )
                _, d_inter, d_self = self.verify_edge(
                    q_prev,
                    q_i,
                    min_table_m=min_table_m,
                    min_tcp_z_over_table=min_tcp_z_over_table,
                )
            min_inter = min(min_inter, d_inter, info["interarm_m"])
            min_self = min(min_self, d_self, info["self_m"])
            wps.append(q_i)
            q_prev = q_i
        return wps, min_inter, min_self

    def _connect_joints(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        *,
        min_table_m: float = 0.008,
        min_tcp_z_over_table: float | None = None,
        max_rrt_iters: int = 220,
    ) -> tuple[list[np.ndarray], float, float]:
        """Connect two robot-only configs with a verified collision-free joint-space path.

        Uses a direct linear edge when safe, falling back to a lightweight bidirectional
        robot-only RRT-Connect (strictly using ``RobotOnlyKinematics``) with shortcutting.
        """
        qa = np.asarray(q_start, dtype=np.float64)
        qb = np.asarray(q_goal, dtype=np.float64)
        ok, di, ds = self.verify_edge(
            qa, qb, min_table_m=min_table_m, min_tcp_z_over_table=min_tcp_z_over_table
        )
        if ok:
            return [qb.copy()], di, ds

        rng = np.random.default_rng(7317)
        lo = self.kin.lo + 0.015
        hi = self.kin.hi - 0.015
        tree_a: list[tuple[np.ndarray, int]] = [(qa.copy(), -1)]
        tree_b: list[tuple[np.ndarray, int]] = [(qb.copy(), -1)]

        def _chain(tree: list[tuple[np.ndarray, int]], idx: int) -> list[np.ndarray]:
            out: list[np.ndarray] = []
            while idx >= 0:
                q_node, idx = tree[idx]
                out.append(q_node)
            out.reverse()
            return out

        def _extend(tree: list[tuple[np.ndarray, int]], q_rand: np.ndarray) -> int:
            dists = [float(np.linalg.norm(node[0] - q_rand)) for node in tree]
            near_i = int(np.argmin(dists))
            q_near = tree[near_i][0]
            diff = q_rand - q_near
            norm = float(np.linalg.norm(diff))
            step = 0.35
            q_new = q_rand if norm <= step else q_near + diff * (step / norm)
            ok_e, _, _ = self.verify_edge(
                q_near, q_new, min_table_m=min_table_m, min_tcp_z_over_table=min_tcp_z_over_table
            )
            if not ok_e:
                return -1
            tree.append((q_new.copy(), near_i))
            return len(tree) - 1

        raw_path: list[np.ndarray] | None = None
        for it in range(max_rrt_iters):
            if it % 4 == 0:
                q_sample = tree_b[rng.integers(0, len(tree_b))][0]
            else:
                # Sample around the corridor between qa and qb with wide exploration
                alpha = rng.uniform(0.0, 1.0)
                q_sample = np.clip((1.0 - alpha) * qa + alpha * qb + rng.normal(0.0, 0.55, size=7), lo, hi)
            idx_a = _extend(tree_a, q_sample)
            if idx_a >= 0:
                q_a_new = tree_a[idx_a][0]
                # Try direct connect to nearest node in tree_b
                dists_b = [float(np.linalg.norm(node[0] - q_a_new)) for node in tree_b]
                near_b = int(np.argmin(dists_b))
                ok_c, _, _ = self.verify_edge(
                    q_a_new, tree_b[near_b][0], min_table_m=min_table_m, min_tcp_z_over_table=min_tcp_z_over_table
                )
                if ok_c:
                    path_a = _chain(tree_a, idx_a)
                    path_b = _chain(tree_b, near_b)
                    path_b.reverse()
                    raw_path = path_a + path_b
                    break
                _extend(tree_b, q_a_new)
            tree_a, tree_b = tree_b, tree_a

        if raw_path is None:
            return [qb.copy()], di, ds

        # Ensure orientation qa -> qb
        if float(np.linalg.norm(raw_path[0] - qb)) < float(np.linalg.norm(raw_path[0] - qa)):
            raw_path.reverse()

        # Greedy shortcutting for smooth short arcs
        short = [raw_path[0]]
        cur = 0
        while cur < len(raw_path) - 1:
            nxt = len(raw_path) - 1
            while nxt > cur + 1:
                ok_s, _, _ = self.verify_edge(
                    raw_path[cur], raw_path[nxt], min_table_m=min_table_m, min_tcp_z_over_table=min_tcp_z_over_table
                )
                if ok_s:
                    break
                nxt -= 1
            short.append(raw_path[nxt])
            cur = nxt

        min_i = float("inf")
        min_s = float("inf")
        for a, b in zip(short[:-1], short[1:]):
            _, di_e, ds_e = self.verify_edge(
                a, b, min_table_m=min_table_m, min_tcp_z_over_table=min_tcp_z_over_table
            )
            min_i = min(min_i, di_e)
            min_s = min(min_s, ds_e)
        return short[1:], min_i, min_s

    def plan_home_to_holder_inspect(
        self,
        q_cur: np.ndarray,
        holder_est: TargetEstimate2D,
        *,
        z_high: float = Z_STAGING_HIGH,
        z_inspect: float = Z_HOLDER_INSPECT,
        max_dq_rad: float | None = None,
    ) -> TransitPlan:
        """P0 Part 1: Collision-free arc Home -> side-abduct staging -> holder inspect (z >= 0.875 m).

        Abducts out to the right side clear of the table front edge (x_table_min = 0.3158 m),
        rises high above the table, sweeps horizontally above the upright plug (0.8801 m), and
        stops at ``z_inspect`` (finger bottoms >= 0.9027 m) for Stage B wrist refinement.
        """
        n_tbl = resolve_table_normal(holder_est)
        R_tgt = target_rotation_from_yaw(holder_est.yaw_rad, table_normal=n_tbl)
        q0 = np.asarray(q_cur, dtype=np.float64).copy()

        # Stage 1: Verified side-abduction lift from Home to high staging above the table
        wps: list[np.ndarray] = []
        min_inter = float("inf")
        min_self = float("inf")
        q_prev = q0
        for q_stage in (_Q_SIDE_LIFT, _Q_HIGH_STAGING, _Q_TABLE_ENTRY):
            seg_q, di, ds = self._connect_joints(q_prev, q_stage, min_table_m=0.012)
            wps.extend(seg_q)
            min_inter = min(min_inter, di)
            min_self = min(min_self, ds)
            q_prev = wps[-1]

        # Stage 2: Solve target at z_inspect first, then warm-start z_high from q_insp so
        # high-to-inspect vertical descent stays strictly on the same natural elbow branch.
        # Keep p_high below the far-+X high-Z IK knee (~0.915 m) and adapt smoothly on low tables.
        z_high_eff = (
            min(0.914, max(float(z_high), float(z_inspect) + 0.010))
            if float(z_inspect) >= 0.875
            else min(0.910, max(float(z_inspect) + 0.030, min(float(z_high), float(z_inspect) + 0.050)))
        )
        p_high = _est_xyz(holder_est, z_high_eff)
        p_insp = _est_xyz(holder_est, z_inspect)
        q_insp, info_i = self.kin.solve_ik(
            p_insp,
            R_tgt,
            q_prev,
            min_interarm_m=self.plan_interarm_m,
            min_self_m=self.plan_self_m,
            min_table_m=0.010,
            prefer_continuity=True,
        )
        q_high, info_h = self.kin.solve_ik(
            p_high,
            R_tgt,
            q_insp,
            min_interarm_m=self.plan_interarm_m,
            min_self_m=self.plan_self_m,
            min_table_m=0.012,
            prefer_continuity=True,
        )
        if info_h["pos_err_m"] > 0.003 or info_h["safe"] < 0.5:
            q_high, info_h = q_insp, info_i
        seg_h, dih, dsh = self._connect_joints(
            q_prev, q_high, min_table_m=0.012, min_tcp_z_over_table=z_inspect - 0.005
        )
        wps.extend(seg_h)
        min_inter = min(min_inter, dih, info_h["interarm_m"], info_i["interarm_m"])
        min_self = min(min_self, dsh, info_h["self_m"], info_i["self_m"])

        seg_d, did, dsd = self._build_cartesian_segment(
            wps[-1], p_insp, R_tgt, step_m=0.015, min_table_m=0.010, min_tcp_z_over_table=z_inspect - 0.005
        )
        wps.extend(seg_d)
        min_inter = min(min_inter, did)
        min_self = min(min_self, dsd)

        return TransitPlan(
            waypoints_q=wps,
            description="p0_home_to_holder_inspect",
            max_dq_rad=0.044 if max_dq_rad is None else float(max_dq_rad),
            hold_usb=False,
            target_pos_m=p_insp,
            target_R=R_tgt,
            target_q=wps[-1].copy(),
            min_planned_interarm_m=min_inter,
            min_planned_self_m=min_self,
            wp_advance_tol_rad=0.080,
            metadata=dict(z_inspect=z_inspect, stage="p0_inspect"),
        )

    def plan_vertical_align_and_descend(
        self,
        q_cur: np.ndarray,
        target_est: TargetEstimate2D,
        z_target: float,
        *,
        hold_usb: bool = False,
        description: str = "align_and_descend",
        max_dq_rad: float = 0.018,
        arrive_pos_tol_m: float = 0.0008,
        arrive_rot_tol_rad: float = float(np.deg2rad(0.8)),
    ) -> TransitPlan:
        """Horizontally align ``(xy, yaw)`` at current safe height, then descend along tool axis."""
        q0 = np.asarray(q_cur, dtype=np.float64).copy()
        p_cur, R_cur = self.kin.fk(q0)
        n_tbl = resolve_table_normal(target_est)
        R_tgt = target_rotation_from_yaw(target_est.yaw_rad, table_normal=n_tbl)
        z_safe = max(float(p_cur[2]), float(z_target))
        p_final = _est_xyz(target_est, z_target)
        axis_up = tool_axial_axis(table_normal=n_tbl)
        dz_up = max(0.0, z_safe - float(z_target))
        p_align = p_final + (dz_up / max(float(axis_up[2]), 1e-6)) * axis_up
        rot_err = float(np.linalg.norm(Rotation.from_matrix(R_tgt @ R_cur.T).as_rotvec()))

        wps: list[np.ndarray] = []
        di1 = ds1 = float("inf")
        if (
            float(np.linalg.norm(p_align[:2] - p_cur[:2])) > 0.0006
            or float(np.linalg.norm(p_align - p_cur)) > 0.0008
            or rot_err > np.deg2rad(0.35)
        ):
            seg1, di1, ds1 = self._build_cartesian_segment(q0, p_align, R_tgt, step_m=0.010, min_table_m=0.005)
            wps.extend(seg1)
        q_from = wps[-1] if wps else q0
        seg2, di2, ds2 = self._build_cartesian_segment(q_from, p_final, R_tgt, step_m=0.010, min_table_m=0.003)
        wps.extend(seg2)

        return TransitPlan(
            waypoints_q=wps,
            description=description,
            max_dq_rad=float(max_dq_rad),
            hold_usb=bool(hold_usb),
            target_pos_m=p_final,
            target_R=R_tgt,
            target_q=wps[-1].copy(),
            min_planned_interarm_m=min(di1, di2),
            min_planned_self_m=min(ds1, ds2),
            arrive_pos_tol_m=float(arrive_pos_tol_m),
            arrive_rot_tol_rad=float(arrive_rot_tol_rad),
            wp_advance_tol_rad=0.030,
        )

    def plan_vertical_lift_waypoints(
        self,
        q_cur: np.ndarray,
        dz_m: float,
        *,
        axis_w: np.ndarray | None = None,
        n_waypoints: int = 8,
        min_table_m: float = -0.008,
    ) -> list[np.ndarray]:
        """Pre-solve bounded-TRF Cartesian-IK vertical waypoints preserving XY/R near wall poses.

        Returns an empty list if any waypoint exceeds pose tolerance or safety clearance so
        callers can seamlessly fall back to singularity-safe Jacobian motion.
        """
        q0 = np.asarray(q_cur, dtype=np.float64).copy()
        p0, R0 = self.kin.fk(q0)
        ax = tool_axial_axis() if axis_w is None else np.asarray(axis_w, dtype=np.float64).reshape(3)
        ax_n = float(np.linalg.norm(ax))
        ax = ax / max(ax_n, 1e-9)
        dist = float(dz_m) / max(abs(float(ax[2])), 1e-6) if abs(float(dz_m)) > 0.0 else 0.0
        n_wp = max(2, int(n_waypoints))
        q_seed = q0
        wps: list[np.ndarray] = []
        for k in range(1, n_wp + 1):
            pk = p0 + (float(k) / float(n_wp)) * dist * ax
            qk, info_k = self.kin.solve_ik(
                pk,
                R0,
                q_seed,
                min_interarm_m=self.step_interarm_m,
                min_self_m=self.step_self_m,
                min_table_m=float(min_table_m),
                prefer_continuity=True,
            )
            if (
                float(info_k["pos_err_m"]) > 0.0015
                or float(info_k["rot_err_rad"]) > np.deg2rad(2.0)
                or float(info_k["interarm_m"]) < self.step_interarm_m
                or float(info_k["self_m"]) < self.step_self_m
            ):
                return []
            ok_e, _, _ = self.verify_edge(
                q_seed,
                qk,
                min_interarm_m=self.step_interarm_m,
                min_self_m=self.step_self_m,
                min_table_m=float(min_table_m),
            )
            if not ok_e:
                return []
            wps.append(qk)
            q_seed = qk
        return wps

    def plan_vertical_retract(
        self,
        q_cur: np.ndarray,
        dz_m: float,
        *,
        hold_usb: bool = True,
        axis_w: np.ndarray | None = None,
        description: str = "vertical_retract",
        max_dq_rad: float = 0.018,
    ) -> TransitPlan:
        """Build a pure axial retract ``TransitPlan`` for budget-gated retry lifts."""
        q0 = np.asarray(q_cur, dtype=np.float64).copy()
        p0, R0 = self.kin.fk(q0)
        ax = tool_axial_axis() if axis_w is None else np.asarray(axis_w, dtype=np.float64).reshape(3)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
        dist = float(dz_m) / max(abs(float(ax[2])), 1e-6)
        p_end = p0 + dist * ax
        wps = self.plan_vertical_lift_waypoints(q0, dz_m, axis_w=ax, n_waypoints=6, min_table_m=-0.008)
        di = ds = float("inf")
        if not wps:
            wps, di, ds = self._build_cartesian_segment(q0, p_end, R0, step_m=0.008, min_table_m=-0.005)
        return TransitPlan(
            waypoints_q=wps,
            description=description,
            max_dq_rad=float(max_dq_rad),
            hold_usb=bool(hold_usb),
            target_pos_m=p_end,
            target_R=R0,
            target_q=wps[-1].copy(),
            min_planned_interarm_m=di,
            min_planned_self_m=ds,
            wp_advance_tol_rad=0.035,
        )

    def plan_holder_to_socket_inspect(
        self,
        q_cur: np.ndarray,
        socket_est: TargetEstimate2D,
        *,
        z_transit: float = Z_SOCKET_TRANSIT,
        z_inspect: float = Z_SOCKET_INSPECT,
        max_dq_rad: float | None = None,
    ) -> TransitPlan:
        """P3 Part 1: Vertical lift to ``z_transit``, then high-clearance arc to ``socket_inspect``."""
        q0 = np.asarray(q_cur, dtype=np.float64).copy()
        p_cur, R_cur = self.kin.fk(q0)
        R_tgt = target_rotation_from_yaw(socket_est.yaw_rad, table_normal=resolve_table_normal(socket_est))
        z_arc = max(float(p_cur[2]), float(z_transit), float(z_inspect))

        wps: list[np.ndarray] = []
        di1 = ds1 = float("inf")
        if z_arc - float(p_cur[2]) > 0.003:
            p_lift = np.array([p_cur[0], p_cur[1], z_arc], dtype=np.float64)
            seg1, di1, ds1 = self._build_cartesian_segment(q0, p_lift, R_cur, step_m=0.012, min_table_m=0.005)
            wps.extend(seg1)

        q_from = wps[-1] if wps else q0
        p_arc_end = _est_xyz(socket_est, z_arc)
        seg2, di2, ds2 = self._build_cartesian_segment(
            q_from, p_arc_end, R_tgt, step_m=0.015, min_table_m=0.010, min_tcp_z_over_table=z_arc - 0.008
        )
        wps.extend(seg2)

        di3 = ds3 = float("inf")
        p_insp = _est_xyz(socket_est, z_inspect)
        if abs(z_arc - float(z_inspect)) > 0.002:
            seg3, di3, ds3 = self._build_cartesian_segment(wps[-1], p_insp, R_tgt, step_m=0.012, min_table_m=0.008)
            wps.extend(seg3)

        return TransitPlan(
            waypoints_q=wps,
            description="p3_holder_to_socket_inspect",
            max_dq_rad=self.default_max_dq if max_dq_rad is None else float(max_dq_rad),
            hold_usb=True,
            target_pos_m=p_insp,
            target_R=R_tgt,
            target_q=wps[-1].copy(),
            min_planned_interarm_m=min(di1, di2, di3),
            min_planned_self_m=min(ds1, ds2, ds3),
        )

    def plan_socket_to_holder_mem(
        self,
        q_cur: np.ndarray,
        q_p2_lift_mem: np.ndarray,
        *,
        z_transit: float = Z_SOCKET_TRANSIT,
        max_dq_rad: float | None = None,
    ) -> TransitPlan:
        """P6: High-clearance arc from socket withdraw back to P2 encoder memory ``q_p2_lift_mem``.

        Lifts vertically to ``z_transit``, sweeps horizontally at constant high Z to the FK
        ``(xy, R)`` of ``q_p2_lift_mem`` (preventing any low swoop over socket/holder walls),
        and then descends straight vertically into ``q_p2_lift_mem``.
        """
        q0 = np.asarray(q_cur, dtype=np.float64).copy()
        q_mem = np.asarray(q_p2_lift_mem, dtype=np.float64).copy()
        p_cur, R_cur = self.kin.fk(q0)
        p_mem, R_mem = self.kin.fk(q_mem)
        z_arc = max(float(p_cur[2]), float(z_transit), float(p_mem[2]) + 0.025)

        wps: list[np.ndarray] = []
        di1 = ds1 = float("inf")
        if z_arc - float(p_cur[2]) > 0.003:
            p_lift = np.array([p_cur[0], p_cur[1], z_arc], dtype=np.float64)
            seg1, di1, ds1 = self._build_cartesian_segment(q0, p_lift, R_cur, step_m=0.012, min_table_m=0.008)
            wps.extend(seg1)

        q_from = wps[-1] if wps else q0
        p_above_mem = np.array([p_mem[0], p_mem[1], z_arc], dtype=np.float64)
        seg2, di2, ds2 = self._build_cartesian_segment(
            q_from, p_above_mem, R_mem, step_m=0.015, min_table_m=0.010, min_tcp_z_over_table=z_arc - 0.008
        )
        wps.extend(seg2)

        # Straight vertical descent above the original slot ending exactly at q_p2_lift_mem
        seg3, di3, ds3 = self._build_cartesian_segment(wps[-1], p_mem, R_mem, step_m=0.012, min_table_m=0.005)
        wps.extend(seg3)
        ok_mem, di4, ds4 = self.verify_edge(wps[-1], q_mem, min_table_m=0.004)
        if ok_mem:
            wps.append(q_mem)

        return TransitPlan(
            waypoints_q=wps,
            description="p6_socket_to_holder_mem",
            max_dq_rad=self.default_max_dq if max_dq_rad is None else float(max_dq_rad),
            hold_usb=True,
            target_pos_m=p_mem,
            target_R=R_mem,
            target_q=wps[-1].copy(),
            min_planned_interarm_m=min(di1, di2, di3, di4),
            min_planned_self_m=min(ds1, ds2, ds3, ds4),
        )

    def plan_clear_to_home(
        self,
        q_cur: np.ndarray,
        p0_q_trace: list[np.ndarray],
        q_home0: np.ndarray,
        *,
        z_clear: float = Z_CLEAR_ABOVE_PLUG,
        z_over_table_floor: float | None = None,
        max_dq_rad: float = 0.044,
    ) -> TransitPlan:
        """P10: Vertical clear above upright plug, then reverse high P0 trace to Home.

        Filters ``p0_q_trace`` strictly to waypoints at or above ``over_table_z_floor``
        (or clear of table edge ``x < TABLE_X_MIN - 0.04``) so reversing the trace can never
        plunge back onto the returned upright USB plug.
        """
        q0 = np.asarray(q_cur, dtype=np.float64).copy()
        qh = np.asarray(q_home0, dtype=np.float64).copy()
        p_cur, R_cur = self.kin.fk(q0)

        wps: list[np.ndarray] = []
        min_inter = float("inf")
        min_self = float("inf")
        if float(p_cur[2]) < float(z_clear) - 0.002:
            p_up = np.array([p_cur[0], p_cur[1], float(z_clear)], dtype=np.float64)
            seg_up, di_u, ds_u = self._build_cartesian_segment(q0, p_up, R_cur, step_m=0.015, min_table_m=0.008)
            wps.extend(seg_up)
            min_inter = min(min_inter, di_u)
            min_self = min(min_self, ds_u)

        # Downsample reversed high-clearance P0 breadcrumbs (enforce chord plug clearance over table!)
        over_table_z_floor = (
            float(z_over_table_floor)
            if (z_over_table_floor is not None and np.isfinite(z_over_table_floor))
            else max(Z_HOLDER_INSPECT - 0.005, float(z_clear) - 0.015)
        )
        last_wp = wps[-1] if wps else q0
        trace_wps: list[np.ndarray] = []
        for q_pt in reversed(p0_q_trace):
            qf = np.asarray(q_pt, dtype=np.float64)
            p_pt, _ = self.kin.fk(qf)
            if p_pt[0] >= TABLE_X_MIN - 0.04 and p_pt[2] < over_table_z_floor:
                continue
            if float(np.max(np.abs(qf - last_wp))) < 0.095:
                continue
            ok_e, di, ds = self.verify_edge(
                last_wp, qf, min_table_m=0.008, min_tcp_z_over_table=over_table_z_floor
            )
            if ok_e:
                trace_wps.append(qf.copy())
                last_wp = qf
                min_inter = min(min_inter, di)
                min_self = min(min_self, ds)

        # Greedy collision-verified shortcutting over high-air trace waypoints for fast smooth return
        if len(trace_wps) > 2:
            anchor = wps[-1] if wps else q0
            chain = [anchor, *trace_wps]
            short: list[np.ndarray] = []
            cur_i = 0
            while cur_i < len(chain) - 1:
                nxt_i = len(chain) - 1
                while nxt_i > cur_i + 1:
                    ok_s, di_s, ds_s = self.verify_edge(
                        chain[cur_i],
                        chain[nxt_i],
                        min_table_m=0.010,
                        min_tcp_z_over_table=over_table_z_floor,
                    )
                    if ok_s:
                        min_inter = min(min_inter, di_s)
                        min_self = min(min_self, ds_s)
                        break
                    nxt_i -= 1
                short.append(chain[nxt_i])
                cur_i = nxt_i
            wps.extend(short)
            last_wp = wps[-1]
        else:
            wps.extend(trace_wps)

        # Ensure safe return via verified high-side staging if p0_q_trace was empty or incomplete
        if not wps or float(np.max(np.abs(last_wp - qh))) > 0.25:
            ok_direct, di_h, ds_h = self.verify_edge(
                last_wp, qh, min_table_m=0.008, min_tcp_z_over_table=over_table_z_floor
            )
            if ok_direct:
                wps.append(qh)
                min_inter = min(min_inter, di_h)
                min_self = min(min_self, ds_h)
            else:
                for q_stage, z_floor in (
                    (_Q_TABLE_ENTRY, over_table_z_floor),
                    (_Q_HIGH_STAGING, over_table_z_floor),
                    (_Q_SIDE_LIFT, None),
                    (qh, None),
                ):
                    seg_q, di_s, ds_s = self._connect_joints(
                        last_wp, q_stage, min_table_m=0.008, min_tcp_z_over_table=z_floor
                    )
                    wps.extend(seg_q)
                    last_wp = wps[-1]
                    min_inter = min(min_inter, di_s)
                    min_self = min(min_self, ds_s)
        else:
            wps.append(qh)

        p_home, R_home = self.kin.fk(qh)
        return TransitPlan(
            waypoints_q=wps,
            description="p10_clear_to_home",
            max_dq_rad=float(max_dq_rad),
            hold_usb=False,
            target_pos_m=p_home,
            target_R=R_home,
            target_q=qh,
            min_planned_interarm_m=min_inter,
            min_planned_self_m=min_self,
            wp_advance_tol_rad=0.085,
        )

    def step_plan(
        self,
        plan: TransitPlan,
        q_cur: np.ndarray,
        fq_margin: np.ndarray,
        fq_slam_guard: bool,
        *,
        arrive_pos_tol_m: float = 0.0022,
        arrive_rot_tol_rad: float = np.deg2rad(1.2),
        arrive_q_tol_rad: float = 0.008,
    ) -> tuple[np.ndarray, TransitStatus]:
        """Advance one control step along ``plan`` with online per-step safety gating."""
        qc = np.asarray(q_cur, dtype=np.float64)
        n_wps = len(plan.waypoints_q)
        if n_wps == 0:
            cmd = np.zeros(8, dtype=np.float32)
            cmd[:7] = qc.astype(np.float32)
            cmd[7] = clamp_gripper_command(0.98 if plan.hold_usb else 0.0, fq_margin, fq_slam_guard)
            return cmd, TransitStatus(active=False, arrived=True, reason="empty_plan")

        wp_tol = float(getattr(plan, "wp_advance_tol_rad", 0.045))
        while plan.wp_idx < n_wps - 1:
            if float(np.max(np.abs(qc - plan.waypoints_q[plan.wp_idx]))) <= wp_tol:
                plan.wp_idx += 1
            else:
                break

        q_goal = plan.waypoints_q[plan.wp_idx]
        dq = q_goal - qc
        max_abs = float(np.max(np.abs(dq)))
        if max_abs > plan.max_dq_rad:
            dq = dq * (plan.max_dq_rad / max_abs)
        q_next = np.clip(qc + dq, self.kin.lo + 0.002, self.kin.hi - 0.002)

        # Online per-step safety gate before emitting command
        ok_step, clr = self.kin.check_config_safety(
            q_next,
            min_interarm_m=self.step_interarm_m,
            min_self_m=self.step_self_m,
            min_table_m=0.001,
            joint_margin_rad=0.0015,
        )
        reason = "tracking"
        if not ok_step:
            # Try halving step; if still unsafe, hold current posture rather than tripping guard
            q_half = np.clip(qc + 0.5 * dq, self.kin.lo + 0.002, self.kin.hi - 0.002)
            ok_half, clr_half = self.kin.check_config_safety(
                q_half,
                min_interarm_m=self.step_interarm_m,
                min_self_m=self.step_self_m,
                min_table_m=0.001,
                joint_margin_rad=0.0015,
            )
            if ok_half:
                q_next = q_half
                clr = clr_half
                reason = "clearance_slowdown"
            else:
                q_next = qc.copy()
                reason = "clearance_hold"

        plan.step_count += 1
        p_cur, R_cur = self.kin.fk(qc)
        pos_err = float(np.linalg.norm(p_cur - plan.target_pos_m)) if plan.target_pos_m is not None else 0.0
        rot_err = (
            float(np.linalg.norm(Rotation.from_matrix(plan.target_R @ R_cur.T).as_rotvec()))
            if plan.target_R is not None
            else 0.0
        )
        q_err = float(np.max(np.abs(qc - plan.target_q))) if plan.target_q is not None else 0.0
        at_final_wp = plan.wp_idx >= n_wps - 1
        eff_pos_tol = float(plan.arrive_pos_tol_m) if plan.arrive_pos_tol_m is not None else float(arrive_pos_tol_m)
        eff_rot_tol = float(plan.arrive_rot_tol_rad) if plan.arrive_rot_tol_rad is not None else float(arrive_rot_tol_rad)
        if plan.target_pos_m is not None and plan.target_R is not None:
            pose_ok = pos_err <= eff_pos_tol and rot_err <= eff_rot_tol
            if plan.arrive_pos_tol_m is not None:
                settled_fallback = (
                    q_err <= 0.0035
                    and pos_err <= max(eff_pos_tol, 0.0014)
                    and rot_err <= max(eff_rot_tol, np.deg2rad(1.2))
                )
                exact_joint_reached = (
                    (q_err <= 0.0025 and pos_err <= 0.0022 and rot_err <= np.deg2rad(2.0))
                    or (plan.step_count >= 160 and q_err <= 0.0055 and pos_err <= 0.0040)
                )
            else:
                settled_fallback = (
                    q_err <= arrive_q_tol_rad
                    and pos_err <= max(eff_pos_tol, 0.0035)
                    and rot_err <= max(eff_rot_tol, np.deg2rad(1.8))
                )
                # If the arm physically reached plan.target_q to < 0.004 rad, never spin forever
                exact_joint_reached = q_err <= 0.004 and pos_err <= 0.010 and rot_err <= np.deg2rad(3.0)
            arrived = at_final_wp and (pose_ok or settled_fallback or exact_joint_reached)
        else:
            arrived = at_final_wp and (q_err <= arrive_q_tol_rad)

        cmd = np.zeros(8, dtype=np.float32)
        cmd[:7] = q_next.astype(np.float32)
        cmd[7] = clamp_gripper_command(0.98 if plan.hold_usb else 0.0, fq_margin, fq_slam_guard)
        status = TransitStatus(
            active=not arrived,
            arrived=arrived,
            pos_err_m=pos_err,
            rot_err_rad=rot_err,
            joint_err_rad=q_err,
            min_interarm_m=clr["interarm_m"],
            waypoint_idx=plan.wp_idx,
            num_waypoints=n_wps,
            reason="arrived" if arrived else reason,
        )
        return cmd, status


def should_record_p0_trace(tcp_xyz: np.ndarray, *, z_floor: float | None = None) -> bool:
    """Return True only when TCP is safely above upright plug height or clear of table edge.

    Prevents ``P10`` reversed breadcrumbs from plunging back down onto the returned upright USB.
    """
    eff_floor = float(z_floor) if (z_floor is not None and np.isfinite(z_floor)) else (Z_HOLDER_INSPECT - 0.002)
    return float(tcp_xyz[0]) < (TABLE_X_MIN - 0.04) or float(tcp_xyz[2]) >= eff_floor


def step_axial_z_jacobian(
    kin: RobotOnlyKinematics,
    q_cur: np.ndarray,
    q_tgt: np.ndarray,
    dz_m: float,
    *,
    grip_cmd: float,
    fq_margin: np.ndarray,
    fq_slam_guard: bool,
    q_clamp_rad: float = 0.020,
    max_dq_rad: float = 0.020,
    damping: float = 0.008,
    axis_w: np.ndarray | None = None,
    fq_min_thr: float = 0.00010,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure SE(2)-invariant axial Jacobian step for P5 withdraw, P9 clear, P4 creep, and rim-unjam.

    Uses singularity-safe damped nullspace projection (``N_damp = I - J_pinv @ J`` ramped to 0
    for ``sigma_min(J) < 0.015``) and strictly robot-only URDF Jacobian.

    Returns:
        Tuple ``(cmd8, new_q_tgt)``.
    """
    qc = np.asarray(q_cur, dtype=np.float64)
    qt = np.asarray(q_tgt, dtype=np.float64)
    J = kin.jacobian(qc)
    sigma_min = float(np.linalg.svd(J, compute_uv=False)[-1])

    if axis_w is None:
        ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        ax = np.asarray(axis_w, dtype=np.float64).reshape(3)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
    dx_w = np.array([float(dz_m) * ax[0], float(dz_m) * ax[1], float(dz_m) * ax[2], 0.0, 0.0, 0.0], dtype=np.float64)

    eff_damp = float(damping)
    if sigma_min < 0.015:
        t_sing = max(0.0, (0.015 - sigma_min) / 0.015)
        eff_damp = max(eff_damp, eff_damp + 0.025 * t_sing)
    J_pinv = J.T @ np.linalg.inv(J @ J.T + (eff_damp ** 2) * np.eye(6))
    dq = J_pinv @ dx_w

    ns_scale = float(np.clip((sigma_min - 0.005) / 0.010, 0.0, 1.0))
    if ns_scale > 0.0:
        push = np.zeros(7, dtype=np.float64)
        for k in range(7):
            if (qc[k] - kin.lo[k]) < 0.12:
                push[k] = 0.12 - (qc[k] - kin.lo[k])
            elif (kin.hi[k] - qc[k]) < 0.12:
                push[k] = -(0.12 - (kin.hi[k] - qc[k]))
        if np.any(push != 0.0):
            N_damp = np.eye(7) - J_pinv @ J
            dq = dq + (0.15 * ns_scale) * (N_damp @ push)

    max_abs = float(np.max(np.abs(dq)))
    if max_abs > float(max_dq_rad):
        dq = dq * (float(max_dq_rad) / max_abs)
    q_cl = float(q_clamp_rad)
    if sigma_min < 0.015:
        q_cl = min(q_cl, 0.010 + 0.010 * (sigma_min / 0.015))
    diff = (qt + dq) - qc
    max_diff = float(np.max(np.abs(diff)))
    if max_diff > q_cl:
        diff = diff * (q_cl / max_diff)
    qt_new = np.clip(qc + diff, kin.lo + 0.002, kin.hi - 0.002)
    cmd = np.zeros(8, dtype=np.float32)
    cmd[:7] = qt_new.astype(np.float32)
    cmd[7] = clamp_gripper_command(grip_cmd, fq_margin, fq_slam_guard, fq_min_thr=fq_min_thr)
    return cmd, qt_new


def step_smooth_release(
    q_hold: np.ndarray,
    phase_step: int,
    *,
    ramp_steps: int = 30,
    start_grip: float = 0.98,
) -> np.ndarray:
    """P8 SE(2)-invariant zero-motion smooth gripper release holding ``q_hold`` stationary."""
    alpha = min(1.0, float(phase_step + 1) / max(float(ramp_steps), 1.0))
    grip = max(0.0, float(start_grip) * (1.0 - alpha))
    cmd = np.zeros(8, dtype=np.float32)
    cmd[:7] = np.asarray(q_hold, dtype=np.float32)
    cmd[7] = np.float32(grip)
    return cmd


def step_home_brake(
    q_cur: np.ndarray,
    q_home0: np.ndarray,
    *,
    max_dq_rad: float = 0.025,
) -> np.ndarray:
    """P11 SE(2)-invariant smooth PD brake directly to exact ``q_home0`` with open gripper."""
    qc = np.asarray(q_cur, dtype=np.float64)
    qh = np.asarray(q_home0, dtype=np.float64)
    dq = np.clip(qh - qc, -max_dq_rad, max_dq_rad)
    cmd = np.zeros(8, dtype=np.float32)
    cmd[:7] = (qc + dq).astype(np.float32)
    cmd[7] = 0.0
    return cmd
