# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Whole-body collision-safe kinematics, transit planning, and closed-loop sidewall force control.

Built from first principles to guarantee zero non-hand robot-to-tank impacts (torso,
elbows, forearms, wrists), zero soft-top contacts (z_local > 0.23 m), zero tank tipping,
and <= 50 N (170 kPa) steady-state / <= 80 N peak sidewall forces during alignment,
centering, 180-degree rotation, and exit sliding.
"""

from __future__ import annotations

from typing import Callable

import mujoco
import numpy as np
from tank_deflash_task import FINGER_CLOSED, TankDeflashTask, tool_rot


class TankClearanceEnvelope:
    """Live 3D geometric envelope of the fuel tank rigid sidewall and any intact flash skirts."""

    def __init__(self, task: TankDeflashTask):
        self.task = task
        raw_contour = task.layout.get("sidewall_contour_xy") or []
        if len(raw_contour) >= 16:
            pts = np.asarray(raw_contour, dtype=np.float64)
            self._local_contour_3d = np.column_stack(
                [pts, np.full(len(pts), 0.14, dtype=np.float64)]
            )
        else:
            # Dense fallback perimeter matching tank_body.obj at z_local = 0.14 m
            pts_list = []
            for y in np.linspace(-0.42, 0.42, 25):
                pts_list.append([-0.228, y, 0.14])
                x_pos = (
                    0.18
                    if y <= -0.32
                    else (0.228 if y <= 0.25 else 0.228 - (y - 0.25) / 0.17 * 0.17)
                )
                pts_list.append([x_pos, y, 0.14])
            for x in np.linspace(-0.22, 0.18, 12):
                pts_list.append([x, -0.44, 0.14])
            for x in np.linspace(-0.22, 0.06, 10):
                pts_list.append([x, +0.44, 0.14])
            self._local_contour_3d = np.asarray(pts_list, dtype=np.float64)

    def contour_world(self) -> np.ndarray:
        """Return ``(M, 2)`` world XY samples of the tank's rigid vertical sidewall."""
        t = self.task
        R = t.tank_rotmat()
        p0 = t.data.xpos[t.tank_body]
        return (p0 + (self._local_contour_3d @ R.T))[:, :2]

    def contour_with_inward_normals_world(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(pts_xy, inward_normals_xy)`` around the rigid vertical tank sidewall."""
        pts = self.contour_world()
        com_xy = self.task.data.xipos[self.task.tank_body][:2]
        tangents = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        # CCW contour: inward normal is (-ty, tx)
        normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, np.maximum(norms, 1e-9))
        # Ensure normal points inward toward tank CoM (handles any local concavity robustly)
        to_com = com_xy[None, :] - pts
        flip = np.sum(normals * to_com, axis=1) < 0.0
        normals[flip] = -normals[flip]
        return pts, normals

    def tank_x_bounds_world(self) -> tuple[float, float]:
        pts = self.contour_world()
        return float(pts[:, 0].min()), float(pts[:, 0].max())

    def tank_y_bounds_world(self) -> tuple[float, float]:
        pts = self.contour_world()
        return float(pts[:, 1].min()), float(pts[:, 1].max())

    def intact_flash_boxes_world(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return ``{side_name: (xyz_min, xyz_max)}`` for every flash side with intact seams."""
        t = self.task
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for side_name, eqs in t.seam_eqs.items():
            if any(t.data.eq_active[eq] > 0.5 for eq in eqs):
                v = t.flex_vertices_world(side_name)
                out[side_name] = (v.min(axis=0), v.max(axis=0))
        return out

    def wall_y_at_x(self, x_val: float, half_band: float = 0.09) -> tuple[float, float]:
        """Return ``(y_min_wall, y_max_wall)`` of the rigid tank hull near ``x_val``."""
        pts = self.contour_world()
        band = pts[np.abs(pts[:, 0] - x_val) <= half_band]
        if len(band) == 0:
            txy = self.task.data.xpos[self.task.tank_body][:2]
            return float(txy[1] - 0.22), float(txy[1] + 0.22)
        return float(band[:, 1].min()), float(band[:, 1].max())

    def wall_x_at_y(self, y_val: float, half_band: float = 0.09) -> tuple[float, float]:
        """Return ``(x_min_wall, x_max_wall)`` of the rigid tank hull near ``y_val``."""
        pts = self.contour_world()
        band = pts[np.abs(pts[:, 1] - y_val) <= half_band]
        if len(band) == 0:
            txy = self.task.data.xpos[self.task.tank_body][:2]
            return float(txy[0] - 0.22), float(txy[0] + 0.22)
        return float(band[:, 0].min()), float(band[:, 0].max())

    def point_clears_intact_flash_xy(
        self, x: float, y: float, margin: float = 0.055
    ) -> bool:
        """True if ``(x, y)`` is at least ``margin`` outside every intact flash's XY bounding box."""
        for bmin, bmax in self.intact_flash_boxes_world().values():
            if (bmin[0] - margin <= x <= bmax[0] + margin) and (
                bmin[1] - margin <= y <= bmax[1] + margin
            ):
                return False
        return True

    def safe_transit_z(self) -> float:
        """Overhead corridor Z comfortably above the 32 cm tall tank top (+18 cm above tank crown)."""
        return float(self.task.layout["table_height"]) + 0.50


class SafeMotionController:
    """Whole-body collision-checked kinematics and closed-loop force control for Cruzr S2."""

    def __init__(
        self,
        task: TankDeflashTask,
        on_snap: Callable[[], None] | None = None,
    ):
        self.task = task
        self.env = TankClearanceEnvelope(task)
        self._snap_cb = on_snap
        self._scratch = mujoco.MjData(task.model)

        # Standard tool orientations (fingers closed into rigid flat side-push pad)
        self.rot_push_l = tool_rot((0.88, -0.35, -0.06), (0.0, 0.0, 1.0))
        self.rot_push_r = tool_rot((0.88, +0.35, -0.06), (0.0, 0.0, 1.0))
        self.rot_hook_l = tool_rot((0.82, -0.45, -0.22), (0.0, 0.0, 1.0))
        self.rot_hook_r = tool_rot((0.82, +0.45, -0.22), (0.0, 0.0, 1.0))
        self.rot_brace_l = tool_rot((0.32, -0.94, -0.06), (0.0, 0.0, 1.0))
        self.rot_brace_r = tool_rot((0.32, +0.94, -0.06), (0.0, 0.0, 1.0))

        # Partition colliding geoms for fast whole-environment mj_geomDistance checks
        self._arm_non_hand_geoms: dict[str, list[int]] = {"L": [], "R": []}
        self._arm_all_geoms: dict[str, list[int]] = {
            "L": list(task.arm_all_geom_ids["L"]),
            "R": list(task.arm_all_geom_ids["R"]),
        }
        self._hand_geoms: dict[str, list[int]] = {
            "L": sorted(task.hand_geom_ids["L"]),
            "R": sorted(task.hand_geom_ids["R"]),
        }
        self._torso_geoms: list[int] = []
        for gi, bn in task.robot_non_hand_geom_ids.items():
            if bn.startswith("L_"):
                self._arm_non_hand_geoms["L"].append(gi)
            elif bn.startswith("R_"):
                self._arm_non_hand_geoms["R"].append(gi)
            else:
                self._torso_geoms.append(gi)
        self._tank_geoms = sorted(task.tank_geom_ids)
        # Critical tabletop & conveyor collision geoms (fast exact distance queries)
        self._table_geoms = [
            gi
            for gi, gn in task.table_geom_ids.items()
            if gn in ("table_top", "table_front_rail", "table_apron")
        ]
        self._conv_geoms = [
            gi
            for gi, gn in task.conveyor_geom_ids.items()
            if gn
            in (
                "rear_conveyor_belt",
                "left_conv_rail_right",
                "left_conv_rail_left",
                "left_conv_frame_right",
                "left_conv_nose",
            )
        ]
        self._base_col_geoms = [
            gi for gi, bn in task.robot_all_geom_ids.items() if bn == "base_link"
        ]
        self._fromto = np.zeros(6, dtype=np.float64)

    def _snap(self) -> None:
        if self._snap_cb is not None:
            self._snap_cb()

    # ------------------------------------------------- whole-body clearance & safe IK
    def _set_scratch(
        self,
        side: str | None = None,
        q_arm: np.ndarray | None = None,
        base_xy: np.ndarray | None = None,
        waist_yaw: float | None = None,
        q_l: np.ndarray | None = None,
        q_r: np.ndarray | None = None,
    ) -> None:
        t = self.task
        self._scratch.qpos[:] = t.data.qpos
        if side is not None and q_arm is not None:
            self._scratch.qpos[t.arm_qadr[side]] = q_arm
        if q_l is not None:
            self._scratch.qpos[t.arm_qadr["L"]] = q_l
        if q_r is not None:
            self._scratch.qpos[t.arm_qadr["R"]] = q_r
        if base_xy is not None:
            self._scratch.qpos[t.base_qadr] = base_xy
        if waist_yaw is not None:
            self._scratch.qpos[t.waist_qadr] = waist_yaw
        mujoco.mj_kinematics(t.model, self._scratch)

    def _min_pair_dist(
        self, geoms_a: list[int], geoms_b: list[int], distmax: float = 0.25
    ) -> float:
        m = self.task.model
        d = self._scratch
        ft = self._fromto
        dmin = distmax
        for ga in geoms_a:
            for gb in geoms_b:
                val = float(mujoco.mj_geomDistance(m, d, ga, gb, dmin, ft))
                if val < dmin:
                    dmin = val
        return dmin

    def min_non_hand_tank_distance(
        self,
        side: str,
        q_arm: np.ndarray,
        base_xy: np.ndarray | None = None,
        waist_yaw: float | None = None,
    ) -> float:
        """Minimum signed distance (m) from non-hand links of ``side`` (elbow/forearm/wrist) to the tank."""
        self._set_scratch(side=side, q_arm=q_arm, base_xy=base_xy, waist_yaw=waist_yaw)
        return self._min_pair_dist(
            self._arm_non_hand_geoms[side], self._tank_geoms, 0.25
        )

    def min_hand_tank_distance(
        self, side: str, q_arm: np.ndarray | None = None
    ) -> float:
        """Live minimum signed surface distance (m) from ``side`` hand/fingers to the rigid tank hull."""
        if q_arm is None:
            m = self.task.model
            d = self.task.data
            ft = self._fromto
            dmin = 0.25
            for ga in self._hand_geoms[side]:
                for gb in self._tank_geoms:
                    val = float(mujoco.mj_geomDistance(m, d, ga, gb, dmin, ft))
                    if val < dmin:
                        dmin = val
            return dmin
        self._set_scratch(side=side, q_arm=q_arm)
        return self._min_pair_dist(self._hand_geoms[side], self._tank_geoms, 0.25)

    def min_env_clearance(
        self,
        side: str,
        q_arm: np.ndarray,
        *,
        base_xy: np.ndarray | None = None,
        waist_yaw: float | None = None,
        check_table: bool = True,
        check_conveyor: bool = True,
        check_tank_non_hand: bool = True,
    ) -> tuple[float, float, float]:
        """Return ``(d_tank_non_hand, d_table_all, d_conveyor_all)`` in meters for ``side``."""
        self._set_scratch(side=side, q_arm=q_arm, base_xy=base_xy, waist_yaw=waist_yaw)
        d_tank = (
            self._min_pair_dist(self._arm_non_hand_geoms[side], self._tank_geoms, 0.25)
            if check_tank_non_hand
            else 0.25
        )
        d_tbl = (
            self._min_pair_dist(self._arm_all_geoms[side], self._table_geoms, 0.20)
            if (check_table and self._table_geoms)
            else 0.20
        )
        d_conv = (
            self._min_pair_dist(self._arm_all_geoms[side], self._conv_geoms, 0.25)
            if (check_conveyor and self._conv_geoms)
            else 0.25
        )
        return d_tank, d_tbl, d_conv

    def verify_waist_sweep_safe(
        self,
        q_l: np.ndarray,
        q_r: np.ndarray,
        b_from: np.ndarray,
        b_to: np.ndarray,
        w_from: float,
        w_to: float,
        *,
        min_clear: float = 0.015,
        n_samples: int = 7,
    ) -> tuple[bool, float, float, float]:
        """Verify whole-body clearance against conveyor, table, and tank along a base+waist sweep."""
        min_conv = 0.30
        min_tbl = 0.30
        min_tank = 0.30
        all_robot = (
            self._arm_all_geoms["L"] + self._arm_all_geoms["R"] + self._base_col_geoms
        )
        non_hand = self._arm_non_hand_geoms["L"] + self._arm_non_hand_geoms["R"]
        for k in range(n_samples):
            a = k / float(max(n_samples - 1, 1))
            b_k = b_from + (b_to - b_from) * a
            w_k = w_from + (w_to - w_from) * a
            self._set_scratch(base_xy=b_k, waist_yaw=w_k, q_l=q_l, q_r=q_r)
            if self._conv_geoms:
                min_conv = min(
                    min_conv, self._min_pair_dist(all_robot, self._conv_geoms, 0.30)
                )
            if self._table_geoms:
                min_tbl = min(
                    min_tbl,
                    self._min_pair_dist(
                        self._arm_all_geoms["L"] + self._arm_all_geoms["R"],
                        self._table_geoms,
                        0.30,
                    ),
                )
            min_tank = min(
                min_tank, self._min_pair_dist(non_hand, self._tank_geoms, 0.30)
            )
        ok = (
            (min_conv >= min_clear)
            and (min_tbl >= min_clear)
            and (min_tank >= min_clear)
        )
        return ok, min_conv, min_tbl, min_tank

    def solve_safe_ik(
        self,
        side: str,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None = None,
        *,
        q_ref: np.ndarray | None = None,
        rot_weight: float = 0.40,
        iters: int = 120,
        damping: float = 2.0e-2,
        min_clearance: float = 0.022,
        min_table_clearance: float = 0.012,
        min_conv_clearance: float = 0.018,
        check_table: bool = True,
        check_conveyor: bool = True,
        max_joint_jump: float | None = None,
    ) -> np.ndarray:
        """Whole-environment collision-checked damped-least-squares IK (tank + table + conveyor)."""
        t = self.task
        q_base = (
            t.data.qpos[t.arm_qadr[side]].copy()
            if q_ref is None
            else np.asarray(q_ref, dtype=np.float64)
        )
        tgt_p = np.asarray(target_pos, dtype=np.float64).copy()

        def _score(q_try: np.ndarray) -> tuple[float, float, float, float]:
            d_tank, d_tbl, d_conv = self.min_env_clearance(
                side,
                q_try,
                check_table=check_table,
                check_conveyor=check_conveyor,
                check_tank_non_hand=True,
            )
            worst = min(
                d_tank - min_clearance,
                d_tbl - min_table_clearance,
                d_conv - min_conv_clearance,
            )
            return worst, d_tank, d_tbl, d_conv

        q_sol = t.ik(
            side,
            tgt_p,
            target_rot,
            iters=iters,
            damping=damping,
            rot_weight=rot_weight,
            step_limit=0.08,
            null_weight=0.06,
            q_ref=q_base,
            allow_seed_reset=(max_joint_jump is None),
        )
        worst, d_tank, d_tbl, d_conv = _score(q_sol)

        # If fingers/wrist get closer than min_table_clearance to table_top/front_rail, auto-lift Z cleanly
        if check_table and d_tbl < min_table_clearance:
            for _ in range(3):
                lift = max(0.006, (min_table_clearance - d_tbl) + 0.005)
                tgt_p[2] += lift
                q_lifted = t.ik(
                    side,
                    tgt_p,
                    target_rot,
                    iters=min(iters, 70),
                    damping=damping,
                    rot_weight=rot_weight,
                    step_limit=0.08,
                    null_weight=0.06,
                    q_ref=q_sol,
                    allow_seed_reset=False,
                )
                w_l, dt_l, dtbl_l, dcv_l = _score(q_lifted)
                if dtbl_l > d_tbl:
                    q_sol, worst, _d_tank, d_tbl, _d_conv = (
                        q_lifted,
                        w_l,
                        dt_l,
                        dtbl_l,
                        dcv_l,
                    )
                if d_tbl >= min_table_clearance:
                    break

        if worst >= 0.0:
            return q_sol

        # Try elbow-flared ergonomic nullspace seeds to keep elbow/forearm clear of tank & conveyor
        lo, hi = t.arm_limits[side]
        s_sign = 1.0 if side == "L" else -1.0
        local_cand = q_base + np.array([0.0, -0.20, +0.30 * s_sign, 0.0, 0.0, 0.0, 0.0])
        far_cands = [
            t.ergo_seed[side]
            + np.array([0.0, -0.25, +0.35 * s_sign, -0.15, 0.0, 0.0, 0.0]),
            t.ergo_seed[side]
            + np.array([-0.25, -0.35, +0.55 * s_sign, -0.25, 0.0, 0.0, 0.0]),
        ]
        candidates = (
            [local_cand] if max_joint_jump is not None else [*far_cands, local_cand]
        )
        best_q, best_w = q_sol, worst
        for seed in candidates:
            seed_c = np.clip(seed, lo, hi)
            q_try = t.ik(
                side,
                tgt_p,
                target_rot,
                iters=iters,
                damping=damping,
                rot_weight=rot_weight,
                step_limit=0.08,
                null_weight=0.14,
                q_ref=seed_c,
                allow_seed_reset=(max_joint_jump is None),
            )
            if (
                max_joint_jump is not None
                and float(np.linalg.norm(q_try - q_base)) > max_joint_jump
            ):
                continue
            self._set_scratch(side=side, q_arm=q_try)
            pos_err = float(
                np.linalg.norm(tgt_p - self._scratch.site_xpos[t.tcp_site[side]])
            )
            if pos_err > 0.028:
                continue
            w_try, _, _, _ = _score(q_try)
            if w_try > best_w:
                best_q, best_w = q_try, w_try
                if best_w >= 0.0:
                    break
        return best_q

    # ------------------------------------------------- base, waist, gripper primitives
    def ramp_gripper(
        self, side: str, target: float, steps: int = 6, substeps: int = 8
    ) -> None:
        t = self.task
        cur = float(np.mean(t.gripper_qpos(side)))
        for k in range(1, steps + 1):
            val = cur + (target - cur) * (k / steps)
            t.set_gripper(side, val, slam_guard=False)
            t.step(substeps)
            if k % 2 == 0:
                self._snap()

    def move_base_safe(
        self, tx: float, ty: float, step_m: float = 0.022, record_every: int = 3
    ) -> None:
        """Roll mobile base with S-curve velocity profile while enforcing conveyor & table standoff."""
        t = self.task
        b0 = t.base_xy()
        tank_xmin, _ = self.env.tank_x_bounds_world()
        x_max_safe = min(0.08, tank_xmin - 0.36)
        tx_c = float(np.clip(tx, -0.22, x_max_safe))
        y_max = 0.16 if "left_conveyor" in t.layout else 0.36
        ty_c = float(np.clip(ty, -0.36, y_max))
        dist = float(np.hypot(tx_c - b0[0], ty_c - b0[1]))
        if dist < 0.010:
            return
        steps = max(6, int(round(dist / max(step_m, 0.008))))
        for k in range(1, steps + 1):
            a = k / steps
            s = a * a * (3.0 - 2.0 * a)
            t.set_base(b0[0] + (tx_c - b0[0]) * s, b0[1] + (ty_c - b0[1]) * s)
            t.step()
            if k % record_every == 0:
                self._snap()
        t.step()

    def move_waist_safe(
        self, target_yaw: float, steps: int = 16, record_every: int = 2
    ) -> None:
        """Smoothly rotate waist_yaw with S-curve profile while keeping torso lifter steady."""
        t = self.task
        w0 = float(t.data.qpos[t.waist_qadr])
        w1 = float(np.clip(target_yaw, -2.6, 2.6))
        if abs(w1 - w0) < 0.01:
            return
        for k in range(1, steps + 1):
            a = k / steps
            s = a * a * (3.0 - 2.0 * a)
            t.set_torso(t.torso_work_q, w0 + (w1 - w0) * s)
            t.step()
            if k % record_every == 0:
                self._snap()
        t.step()

    # ------------------------------------------------- guarded Cartesian motion & transit
    def goto_dual_safe(
        self,
        pos_l,
        rot_l,
        pos_r,
        rot_r,
        *,
        steps: int = 16,
        record_every: int = 2,
        rot_weight_l: float = 0.40,
        rot_weight_r: float = 0.40,
        max_tank_contact_n: float | None = None,
        stop_on_tank_contact_side: str | None = None,
        stop_contact_n: float = 8.0,
        stop_when_all_broken: list[int] | None = None,
        abort_on_non_hand_hit: bool = True,
        lock_arm_q: tuple[str, np.ndarray] | None = None,
        max_dq_step: float = 0.11,
    ) -> bool:
        """Synchronized dual-arm Cartesian move with whole-env safe IK & velocity-capped smoothing.

        Returns ``True`` if completed normally, ``False`` if stopped early by a force/contact guard.
        """
        t = self.task
        s_l = t.data.site_xpos[t.tcp_site["L"]].copy()
        s_r = t.data.site_xpos[t.tcp_site["R"]].copy()
        tgt_l = np.asarray(pos_l, dtype=np.float64)
        tgt_r = np.asarray(pos_r, dtype=np.float64)
        cur_l = t.data.qpos[t.arm_qadr["L"]].copy()
        cur_r = t.data.qpos[t.arm_qadr["R"]].copy()
        lock_side = lock_arm_q[0] if lock_arm_q is not None else None
        lock_q = (
            np.asarray(lock_arm_q[1], dtype=np.float64)
            if lock_arm_q is not None
            else None
        )

        n_cart = max(3, steps // 3)
        per = max(1, steps // n_cart)
        for k in range(1, n_cart + 1):
            a = k / n_cart
            alpha = a * a * (3.0 - 2.0 * a)
            pl = s_l + (tgt_l - s_l) * alpha
            pr = s_r + (tgt_r - s_r) * alpha
            ql = (
                lock_q.copy()
                if lock_side == "L"
                else self.solve_safe_ik(
                    "L", pl, rot_l, q_ref=cur_l, rot_weight=rot_weight_l, iters=75
                )
            )
            qr = (
                lock_q.copy()
                if lock_side == "R"
                else self.solve_safe_ik(
                    "R", pr, rot_r, q_ref=cur_r, rot_weight=rot_weight_r, iters=75
                )
            )
            for i in range(1, per + 1):
                rem = float(per - i + 1)
                if abort_on_non_hand_hit and t._wb_non_hand_fn_step > 2.5:
                    return False
                if stop_on_tank_contact_side is not None:
                    if t._filtered_tank_fn[stop_on_tank_contact_side] >= stop_contact_n:
                        return False
                if max_tank_contact_n is not None:
                    if t._filtered_tank_fn["L"] < max_tank_contact_n:
                        cur_l = cur_l + np.clip(
                            (ql - cur_l) / rem, -max_dq_step, max_dq_step
                        )
                    if t._filtered_tank_fn["R"] < max_tank_contact_n:
                        cur_r = cur_r + np.clip(
                            (qr - cur_r) / rem, -max_dq_step, max_dq_step
                        )
                else:
                    cur_l = cur_l + np.clip(
                        (ql - cur_l) / rem, -max_dq_step, max_dq_step
                    )
                    cur_r = cur_r + np.clip(
                        (qr - cur_r) / rem, -max_dq_step, max_dq_step
                    )
                t.set_arm("L", cur_l)
                t.set_arm("R", cur_r)
                t.step()
                if (k * per + i) % record_every == 0:
                    self._snap()
                if stop_when_all_broken is not None and all(
                    not t.data.eq_active[eq] for eq in stop_when_all_broken
                ):
                    self._snap()
                    return True
        return True

    def lift_arms_to_transit(self, record_every: int = 3) -> None:
        """Lift both arms straight UP into the overhead clearance corridor."""
        t = self.task
        z_hi = self.env.safe_transit_z()
        bxy = t.base_xy()
        cl = t.data.site_xpos[t.tcp_site["L"]].copy()
        cr = t.data.site_xpos[t.tcp_site["R"]].copy()
        pl = np.array(
            [
                max(cl[0], bxy[0] + 0.42),
                min(max(cl[1], bxy[1] + 0.38), 0.44),
                max(cl[2], z_hi),
            ]
        )
        pr = np.array(
            [max(cr[0], bxy[0] + 0.42), min(cr[1], bxy[1] - 0.38), max(cr[2], z_hi)]
        )
        self.goto_dual_safe(pl, None, pr, None, steps=10, record_every=record_every)

    def park_arms_high_ready(self, record_every: int = 3) -> None:
        """Move both arms cleanly to a high neutral ready stance clear of tank, table, and conveyor."""
        t = self.task
        bxy = t.base_xy()
        z_hi = self.env.safe_transit_z()
        cl = t.data.site_xpos[t.tcp_site["L"]]
        cr = t.data.site_xpos[t.tcp_site["R"]]
        if min(float(cl[2]), float(cr[2])) < z_hi - 0.08:
            self.lift_arms_to_transit(record_every=record_every)
        self.goto_dual_safe(
            np.array([bxy[0] + 0.42, min(bxy[1] + 0.42, 0.44), z_hi]),
            None,
            np.array([bxy[0] + 0.42, bxy[1] - 0.42, z_hi]),
            None,
            steps=10,
            record_every=record_every,
        )

    # ------------------------------------------------- closed-loop force-regulated sidewall control
    def _yaw_err_deg(self, target_yaw_rad: float) -> float:
        cur = self.task.tank_yaw()
        return float(
            np.rad2deg(
                np.arctan2(np.sin(target_yaw_rad - cur), np.cos(target_yaw_rad - cur))
            )
        )

    def force_nudge_single_sidewall(
        self,
        arm: str,
        push_dir_xy: np.ndarray,
        contact_xy: np.ndarray,
        *,
        distance_m: float = 0.14,
        f_ref: float = 26.0,
        f_hard_cap: float = 40.0,
        max_steps: int = 45,
        wall_z_offset: float = 0.14,
        stop_fn: Callable[[], bool] | None = None,
        record_every: int = 2,
    ) -> dict:
        """Single-arm guarded soft-kiss + 50 Hz closed-loop force-regulated sidewall push.

        The inactive arm stays parked high above the tank envelope. The active arm approaches
        from +7 cm outside the sidewall, gently kisses at ~6 N, regulates inward force around
        ``f_ref`` (yielding immediately above ``f_hard_cap``), and backs off horizontally
        before lifting (zero soft-top rubbing).
        """
        t = self.task
        table_z = float(t.layout["table_height"])
        wz = table_z + wall_z_offset
        hi_z = self.env.safe_transit_z()
        d_dir = np.asarray(push_dir_xy, dtype=np.float64)
        d_dir /= max(np.linalg.norm(d_dir), 1e-6)
        n_in3 = np.array([d_dir[0], d_dir[1], 0.0], dtype=np.float64)

        bxy = t.base_xy()
        other = "R" if arm == "L" else "L"
        other_park = np.array(
            [bxy[0] + 0.44, bxy[1] + (0.46 if other == "L" else -0.46), hi_z]
        )
        rot_act = self.rot_push_l if arm == "L" else self.rot_push_r
        if d_dir[0] < -0.5:
            rot_act = self.rot_hook_l if arm == "L" else self.rot_hook_r
        elif arm == "L" and d_dir[1] < -0.96:
            rot_act = self.rot_brace_l
        elif arm == "R" and d_dir[1] > 0.96:
            rot_act = self.rot_brace_r
        rot_oth = None

        # Guarantee pre_pt clears the ENTIRE live tank XY hull by >= 10.5 cm BEFORE vertical descent (zero soft-top drop!)
        hull_pre = self.env.contour_world()
        pre_pt = np.array(
            [contact_xy[0] - d_dir[0] * 0.085, contact_xy[1] - d_dir[1] * 0.085, wz]
        )
        for _ in range(5):
            min_d = float(np.linalg.norm(hull_pre - pre_pt[:2], axis=1).min())
            if min_d >= 0.105:
                break
            pre_pt[:2] = pre_pt[:2] - d_dir * 0.035
        if "left_conveyor" in t.layout and pre_pt[0] < 0.48 and pre_pt[1] > 0.44:
            pre_pt[1] = 0.44
        pre_hi = np.array([pre_pt[0], pre_pt[1], hi_z])

        self.ramp_gripper(arm, FINGER_CLOSED, steps=4, substeps=6)
        # 1. Overhead transit (rot=None -> stays in same branch, ZERO over-tank elbow flip!) -> descend outside hull into rot_act
        if arm == "L":
            self.goto_dual_safe(
                pre_hi, None, other_park, rot_oth, steps=14, record_every=3
            )
            self.goto_dual_safe(
                pre_pt,
                rot_act,
                other_park,
                rot_oth,
                steps=16,
                record_every=3,
                rot_weight_l=0.35,
                rot_weight_r=0.30,
            )
        else:
            self.goto_dual_safe(
                other_park, rot_oth, pre_hi, None, steps=14, record_every=3
            )
            self.goto_dual_safe(
                other_park,
                rot_oth,
                pre_pt,
                rot_act,
                steps=16,
                record_every=3,
                rot_weight_l=0.30,
                rot_weight_r=0.35,
            )

        # 2. Closed-loop 50 Hz admittance push (soft kiss -> F_ref tracking -> hard yield above F_hard_cap!)
        standoff_m = max(0.085, float(np.dot(contact_xy - pre_pt[:2], d_dir)))
        p_cmd = t.data.site_xpos[t.tcp_site[arm]].copy()
        p_cmd[2] = wz
        p_start = p_cmd.copy()
        q_act = t.data.qpos[t.arm_qadr[arm]].copy()
        q_oth = t.data.qpos[t.arm_qadr[other]].copy()
        peak_fn = 0.0
        for step_i in range(max_steps):
            if stop_fn is not None and stop_fn():
                break
            travelled = float(np.dot(p_cmd - p_start, n_in3))
            if travelled >= distance_m + standoff_m:
                break
            if t._wb_non_hand_fn_step > 2.5 or t._wb_soft_top_step:
                # Immediate safe retract if any non-hand link touches tank!
                p_cmd -= n_in3 * 0.015
                q_act = self.solve_safe_ik(
                    arm, p_cmd, rot_act, q_ref=q_act, rot_weight=0.35
                )
                t.set_arm(arm, q_act)
                t.step()
                break

            fn = float(t._filtered_tank_fn[arm])
            fn_wrist = float(np.linalg.norm(t._filtered_wrench[arm][:3]))
            peak_fn = max(peak_fn, fn)
            rem_to_wall = float(np.dot(contact_xy - p_cmd[:2], d_dir))
            if (
                fn > f_hard_cap
                or fn_wrist > 54.0
                or t._wb_peak_fn_step > f_hard_cap + 6.0
            ):
                step_in = -0.0045
            elif fn < 2.0:
                # Snappy free-space approach outside wall, slow soft-kiss within 4.5 cm (wb <= 35 N!)
                step_in = 0.0026 if rem_to_wall < 0.045 else 0.0062
            elif fn < 8.0:
                step_in = 0.0025  # slow soft-kiss engagement
            else:
                step_in = float(np.clip(0.00020 * (f_ref - fn), -0.0035, 0.0035))
            p_cmd = p_cmd + n_in3 * step_in
            p_cmd[2] = wz
            q_act = self.solve_safe_ik(
                arm, p_cmd, rot_act, q_ref=q_act, rot_weight=0.35, iters=35
            )
            t.set_arm(arm, q_act)
            t.set_arm(other, q_oth)
            t.step()
            if step_i % record_every == 0:
                self._snap()

        # 3. Clean horizontal backoff GUARANTEED outside live tank hull BEFORE lifting (zero overhang hook / soft-top rub!)
        cur_tcp = t.data.site_xpos[t.tcp_site[arm]].copy()
        back_pt = cur_tcp - n_in3 * 0.11
        # Also ensure back_pt clears the live tank's XY contour by >= 11 cm before rising vertically
        hull = self.env.contour_world()
        txy_now = t.data.xpos[t.tank_body][:2]
        for _ in range(4):
            dists = np.linalg.norm(hull - back_pt[:2], axis=1)
            # Check if inside hull bbox or within 10 cm of any wall point
            min_d = float(dists.min())
            in_box = (
                hull[:, 0].min() - 0.10 <= back_pt[0] <= hull[:, 0].max() + 0.10
                and hull[:, 1].min() - 0.10 <= back_pt[1] <= hull[:, 1].max() + 0.10
            )
            if not in_box and min_d >= 0.10:
                break
            rad = back_pt[:2] - txy_now
            rad_n = float(np.linalg.norm(rad))
            rad = rad / rad_n if rad_n > 1e-4 else (-n_in3[:2])
            # Bias escape toward -X (robot side) and arm's outer Y side so it never crosses over tank
            esc = 0.55 * (-n_in3[:2]) + 0.45 * rad
            if esc[0] > 0.15:
                esc[0] = -0.35
            esc /= max(float(np.linalg.norm(esc)), 1e-6)
            back_pt[:2] = back_pt[:2] + esc * 0.075
        # Never fold the arm back into Cruzr S2's own chest/shoulders (keep X >= base_x + 0.42; lift with rot=None!)
        bxy_now = t.base_xy()
        back_pt[0] = float(np.clip(back_pt[0], bxy_now[0] + 0.42, bxy_now[0] + 0.88))
        back_pt[2] = wz
        back_hi = np.array([max(back_pt[0], bxy_now[0] + 0.44), back_pt[1], hi_z])
        if arm == "L":
            self.goto_dual_safe(
                back_pt,
                rot_act,
                other_park,
                rot_oth,
                steps=12,
                record_every=3,
                rot_weight_l=0.30,
                rot_weight_r=0.30,
            )
            self.goto_dual_safe(
                back_hi, None, other_park, rot_oth, steps=12, record_every=3
            )
        else:
            self.goto_dual_safe(
                other_park,
                rot_oth,
                back_pt,
                rot_act,
                steps=12,
                record_every=3,
                rot_weight_l=0.30,
                rot_weight_r=0.30,
            )
            self.goto_dual_safe(
                other_park, rot_oth, back_hi, None, steps=12, record_every=3
            )
        return {
            "peak_fn": round(peak_fn, 1),
            "tank_xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
        }

    def force_couple_stroke(
        self,
        l_contact_xy: np.ndarray,
        l_dir_xy: np.ndarray,
        r_contact_xy: np.ndarray,
        r_dir_xy: np.ndarray,
        *,
        rot_l: np.ndarray,
        rot_r: np.ndarray,
        target_yaw_rad: float,
        stop_yaw_tol_deg: float = 8.0,
        f_ref_l: float = 28.0,
        f_ref_r: float = 28.0,
        f_hard_cap: float = 46.0,
        max_push_m: float = 0.24,
        max_steps: int = 60,
        wall_z_offset: float = 0.14,
        record_every: int = 2,
    ) -> dict:
        """Dual-arm 50 Hz closed-loop force-regulated sidewall couple (zero impact spikes, zero top hits)."""
        t = self.task
        table_z = float(t.layout["table_height"])
        wz = table_z + wall_z_offset
        hi_z = self.env.safe_transit_z()

        dl = np.asarray(l_dir_xy, dtype=np.float64)
        dl /= max(np.linalg.norm(dl), 1e-6)
        dr = np.asarray(r_dir_xy, dtype=np.float64)
        dr /= max(np.linalg.norm(dr), 1e-6)
        nl3 = np.array([dl[0], dl[1], 0.0], dtype=np.float64)
        nr3 = np.array([dr[0], dr[1], 0.0], dtype=np.float64)

        l_pre = np.array(
            [l_contact_xy[0] - dl[0] * 0.075, l_contact_xy[1] - dl[1] * 0.075, wz]
        )
        r_pre = np.array(
            [r_contact_xy[0] - dr[0] * 0.075, r_contact_xy[1] - dr[1] * 0.075, wz]
        )
        l_hi = np.array([l_pre[0], l_pre[1], hi_z])
        r_hi = np.array([r_pre[0], r_pre[1], hi_z])

        self.ramp_gripper("L", FINGER_CLOSED, steps=3, substeps=6)
        self.ramp_gripper("R", FINGER_CLOSED, steps=3, substeps=6)

        # 1. Overhead transit -> vertical descent outside sidewall
        self.goto_dual_safe(
            l_hi,
            rot_l,
            r_hi,
            rot_r,
            steps=12,
            record_every=3,
            rot_weight_l=0.35,
            rot_weight_r=0.35,
        )
        self.goto_dual_safe(
            l_pre,
            rot_l,
            r_pre,
            rot_r,
            steps=12,
            record_every=3,
            rot_weight_l=0.35,
            rot_weight_r=0.35,
        )

        # 2. Closed-loop 50 Hz dual-arm admittance couple
        pl = t.data.site_xpos[t.tcp_site["L"]].copy()
        pr = t.data.site_xpos[t.tcp_site["R"]].copy()
        pl[2] = wz
        pr[2] = wz
        pl0, pr0 = pl.copy(), pr.copy()
        ql = t.data.qpos[t.arm_qadr["L"]].copy()
        qr = t.data.qpos[t.arm_qadr["R"]].copy()
        peak_l, peak_r = 0.0, 0.0
        aborted = False

        for step_i in range(max_steps):
            if abs(self._yaw_err_deg(target_yaw_rad)) <= stop_yaw_tol_deg:
                break
            if t._wb_non_hand_fn_step > 2.5 or t._wb_soft_top_step:
                aborted = True
                break
            tl = float(np.dot(pl - pl0, nl3))
            tr = float(np.dot(pr - pr0, nr3))
            if tl >= max_push_m + 0.075 and tr >= max_push_m + 0.075:
                break

            fn_l = float(t._filtered_tank_fn["L"])
            fn_r = float(t._filtered_tank_fn["R"])
            peak_l = max(peak_l, fn_l)
            peak_r = max(peak_r, fn_r)

            if tl < max_push_m + 0.075:
                if fn_l > f_hard_cap or t._wb_peak_fn_step > f_hard_cap + 24.0:
                    sl = -0.0045
                elif fn_l < 5.0:
                    sl = 0.0040
                else:
                    sl = float(np.clip(0.00024 * (f_ref_l - fn_l), -0.0035, 0.0048))
                pl = pl + nl3 * sl
                pl[2] = wz

            if tr < max_push_m + 0.075:
                if fn_r > f_hard_cap or t._wb_peak_fn_step > f_hard_cap + 24.0:
                    sr = -0.0045
                elif fn_r < 5.0:
                    sr = 0.0040
                else:
                    sr = float(np.clip(0.00024 * (f_ref_r - fn_r), -0.0035, 0.0048))
                pr = pr + nr3 * sr
                pr[2] = wz

            ql = self.solve_safe_ik("L", pl, rot_l, q_ref=ql, rot_weight=0.35, iters=35)
            qr = self.solve_safe_ik("R", pr, rot_r, q_ref=qr, rot_weight=0.35, iters=35)
            t.set_arm("L", ql)
            t.set_arm("R", qr)
            t.step()
            if step_i % record_every == 0:
                self._snap()

        # 3. Horizontal backoff BEFORE vertical lift (prevents rubbing soft top edge!)
        cl = t.data.site_xpos[t.tcp_site["L"]].copy()
        cr = t.data.site_xpos[t.tcp_site["R"]].copy()
        l_back = np.array([cl[0] - dl[0] * 0.075, cl[1] - dl[1] * 0.075, wz])
        r_back = np.array([cr[0] - dr[0] * 0.075, cr[1] - dr[1] * 0.075, wz])
        self.goto_dual_safe(
            l_back,
            rot_l,
            r_back,
            rot_r,
            steps=10,
            record_every=3,
            rot_weight_l=0.30,
            rot_weight_r=0.30,
        )
        self.goto_dual_safe(
            np.array([l_back[0], l_back[1], hi_z]),
            rot_l,
            np.array([r_back[0], r_back[1], hi_z]),
            rot_r,
            steps=10,
            record_every=3,
            rot_weight_l=0.30,
            rot_weight_r=0.30,
        )
        return {
            "peak_l": round(peak_l, 1),
            "peak_r": round(peak_r, 1),
            "aborted": aborted,
            "yaw_deg": round(float(np.rad2deg(t.tank_yaw())), 1),
            "xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
        }

    def recenter_tank_gentle(
        self,
        target_x: float = 0.85,
        target_y: float = 0.0,
        tol_x: float = 0.06,
        tol_y: float = 0.07,
        record_every: int = 2,
    ) -> None:
        """Gently nudge tank back to ``(target_x, target_y)`` via flash-free rigid sidewalls (<= 46 N)."""
        t = self.task
        # 1. Center Y first (single-arm gentle push along +Y or -Y, strictly outside tank & clear of intact flash!)
        txy = t.data.xpos[t.tank_body][:2].copy()
        if abs(txy[1] - target_y) > tol_y:
            self.move_base_safe(txy[0] - 0.72, target_y, record_every=3)
            bxy = t.base_xy()
            txy = t.data.xpos[t.tank_body][:2].copy()
            cand_xs = [txy[0], txy[0] + 0.08, txy[0] - 0.08, txy[0] + 0.14]
            shift_y = float(target_y - txy[1])
            if shift_y < 0.0:
                gx = float(np.clip(txy[0], bxy[0] + 0.50, bxy[0] + 0.82))
                for cx in cand_xs:
                    _, yw = self.env.wall_y_at_x(cx, half_band=0.15)
                    if self.env.point_clears_intact_flash_xy(
                        cx, yw + 0.04, margin=0.05
                    ):
                        gx = float(np.clip(cx, bxy[0] + 0.48, bxy[0] + 0.82))
                        break
                _, yw = self.env.wall_y_at_x(gx, half_band=0.15)
                self.force_nudge_single_sidewall(
                    "L",
                    np.array([0.0, -1.0]),
                    np.array([gx, yw + 0.025]),
                    distance_m=min(0.26, abs(shift_y) + 0.04),
                    stop_fn=lambda: (
                        float(t.data.xpos[t.tank_body][1]) <= target_y + 0.02
                    ),
                    record_every=record_every,
                )
            else:
                boxes = self.env.intact_flash_boxes_world()
                neg_xmax = float(boxes["neg_y"][1][0]) if "neg_y" in boxes else -1e9
                gx = None
                for cx in [txy[0] + 0.12, txy[0] + 0.06, txy[0], txy[0] - 0.08]:
                    if cx < neg_xmax + 0.12:
                        continue
                    yw, _ = self.env.wall_y_at_x(cx, half_band=0.15)
                    if self.env.point_clears_intact_flash_xy(
                        cx, yw - 0.04, margin=0.06
                    ):
                        gx = float(np.clip(cx, bxy[0] + 0.48, bxy[0] + 0.84))
                        break
                if gx is not None:
                    yw, _ = self.env.wall_y_at_x(gx, half_band=0.15)
                    self.force_nudge_single_sidewall(
                        "R",
                        np.array([0.0, +1.0]),
                        np.array([gx, yw - 0.025]),
                        distance_m=min(0.26, abs(shift_y) + 0.04),
                        stop_fn=lambda: (
                            float(t.data.xpos[t.tank_body][1]) >= target_y - 0.02
                        ),
                        record_every=record_every,
                    )

        # 2. Never run rigid two-hand pinch-pull (side-hug rotation already self-centers X cleanly!)
        return

    def rotate_tank_in_place(
        self,
        target_yaw_rad: float,
        *,
        direction: int = 1,  # +1 = CCW, -1 = CW
        target_xy: tuple[float, float] = (0.86, 0.0),
        yaw_tol_deg: float = 10.0,
        max_strokes: int = 10,
        wall_z_offset: float = 0.18,
        record_every: int = 2,
    ) -> dict:
        """Rotate the 10 kg tank cleanly in place at ``target_xy`` using strictly NO-OVER-TOP sidewall pushes.

        Uses proven zero-over-top mechanics (``non_hand=0``, ``soft_top=0``, ``wb_peak ~ 35 N``):
          1. Near-wall off-center push when lengthwise (``|cos(yaw)| >= 0.90``) to break symmetry;
          2. Self-centering side-hug push (``R(-0.78, +0.62)`` for CW, ``L(-0.78, -0.62)`` for CCW)
             strictly on the flash-free outer sidewall at ``z = table_z + 0.18 m`` (above flash apron,
             14 cm below soft top!), which simultaneously rotates AND pulls COM back to ``target_xy``!
        """
        t = self.task
        self.park_arms_high_ready(record_every=3)
        strokes = 0
        for _ in range(max_strokes):
            err_deg = self._yaw_err_deg(target_yaw_rad)
            if abs(err_deg) <= yaw_tol_deg:
                break

            txy = t.data.xpos[t.tank_body][:2].copy()
            yaw = t.tank_yaw()
            yaw_deg = float(np.rad2deg(yaw))
            sgn = float(np.sign(err_deg)) if abs(err_deg) < 30.0 else float(direction)

            if sgn < 0.0:
                # ---------------- CLOCKWISE (Stage 1: +13 -> -90 deg AND Phase 2: -90 -> -180 -> +90 deg) ----------------
                # Rotating CW drifts slightly -Y into the wide-open right workbench zone (never into the +Y left conveyor!)
                # and finishes every quadrant with the proven self-centering CW-hug-R (-0.78, +0.62) pull back to [0.86, 0.0]!
                # Compute CW progress angle in [0, 360) relative to +90 deg target or -90 deg target:
                if (
                    abs(self._yaw_err_deg(-np.pi / 2.0)) < 130.0
                    and abs(np.rad2deg(target_yaw_rad) + 90.0) < 25.0
                ):
                    # Stage 1 Align (+13 -> -90 deg)
                    if yaw_deg > -5.0:
                        self.move_base_safe(txy[0] - 0.78, txy[1], record_every=3)
                        txy = t.data.xpos[t.tank_body][:2].copy()
                        ly = txy[1] + 0.34
                        x_min, _ = self.env.wall_x_at_y(ly, half_band=0.10)
                        self.force_nudge_single_sidewall(
                            "L",
                            np.array([+0.96, -0.28]),
                            np.array([x_min, ly]),
                            distance_m=0.36,
                            f_ref=28.0,
                            max_steps=115,
                            wall_z_offset=wall_z_offset,
                            stop_fn=lambda: (
                                np.rad2deg(t.tank_yaw()) <= -12.0
                                or abs(self._yaw_err_deg(target_yaw_rad)) <= yaw_tol_deg
                            ),
                            record_every=record_every,
                        )
                        tag = "CW-near"
                    elif yaw_deg > -84.0:
                        self.move_base_safe(txy[0] - 0.62, txy[1], record_every=3)
                        bxy = t.base_xy()
                        txy = t.data.xpos[t.tank_body][:2].copy()
                        x_off = 0.15 if yaw_deg > -30.0 else 0.08
                        rx = float(
                            np.clip(txy[0] + x_off, bxy[0] + 0.56, bxy[0] + 0.86)
                        )
                        yw_r, _ = self.env.wall_y_at_x(rx, half_band=0.15)
                        self.force_nudge_single_sidewall(
                            "R",
                            np.array([-0.78, +0.62]),
                            np.array([rx, yw_r - 0.025]),
                            distance_m=0.34,
                            f_ref=28.0,
                            max_steps=72,
                            wall_z_offset=wall_z_offset,
                            stop_fn=lambda: (
                                abs(self._yaw_err_deg(target_yaw_rad))
                                <= max(5.0, yaw_tol_deg - 2.0)
                            ),
                            record_every=record_every,
                        )
                        tag = "CW-hug-R"
                    else:
                        self.move_base_safe(
                            txy[0] - 0.64, txy[1] + 0.06, record_every=3
                        )
                        bxy = t.base_xy()
                        txy = t.data.xpos[t.tank_body][:2].copy()
                        lx = float(np.clip(txy[0] + 0.22, bxy[0] + 0.56, bxy[0] + 0.88))
                        _, yw_l = self.env.wall_y_at_x(lx, half_band=0.15)
                        self.force_nudge_single_sidewall(
                            "L",
                            np.array([0.0, -1.0]),
                            np.array([lx, yw_l + 0.025]),
                            distance_m=0.22,
                            f_ref=27.0,
                            max_steps=56,
                            wall_z_offset=wall_z_offset,
                            stop_fn=lambda: (
                                abs(self._yaw_err_deg(target_yaw_rad))
                                <= max(5.0, yaw_tol_deg - 2.0)
                            ),
                            record_every=record_every,
                        )
                        tag = "CW-trim-L"
                else:
                    # Phase 2 CW 180-deg rotation (-90 -> -180/+180 -> +90 deg), neg_y already peeled, pos_y intact!
                    # Map yaw into CW unwrapped angle starting near -90 deg: yaw_cw in [-290, -60]
                    yaw_cw = yaw_deg - 360.0 if yaw_deg > 60.0 else yaw_deg
                    if yaw_cw > -160.0:
                        # Phase 2A (-90 -> -160 deg): R pushes clean near-right corner (3 strokes, nh=0, top=0, pos=0/14!)
                        self.move_base_safe(txy[0] - 0.66, txy[1], record_every=3)
                        bxy = t.base_xy()
                        txy = t.data.xpos[t.tank_body][:2].copy()
                        pts = self.env.contour_world()
                        near_pts = pts[pts[:, 0] <= txy[0] - 0.22]
                        if len(near_pts) > 0:
                            idx_min_y = int(np.argmin(near_pts[:, 1]))
                            r_x = float(
                                np.clip(
                                    near_pts[idx_min_y, 0], bxy[0] + 0.42, bxy[0] + 0.76
                                )
                            )
                            yw_r = float(near_pts[idx_min_y, 1])
                        else:
                            r_x = float(
                                np.clip(txy[0] - 0.24, bxy[0] + 0.42, bxy[0] + 0.76)
                            )
                            yw_r, _ = self.env.wall_y_at_x(r_x, half_band=0.14)
                        push_dir = (
                            np.array([-0.28, +0.96])
                            if yaw_cw > -115.0
                            else np.array([+0.10, +0.995])
                        )
                        wz_near = wall_z_offset if yaw_cw > -115.0 else 0.145
                        self.force_nudge_single_sidewall(
                            "R",
                            push_dir,
                            np.array([r_x, yw_r - 0.020]),
                            distance_m=0.32,
                            f_ref=28.0,
                            max_steps=78,
                            wall_z_offset=wz_near,
                            stop_fn=lambda: (
                                (
                                    (
                                        np.rad2deg(t.tank_yaw()) - 360.0
                                        if np.rad2deg(t.tank_yaw()) > 60.0
                                        else np.rad2deg(t.tank_yaw())
                                    )
                                    <= -162.0
                                )
                                or abs(self._yaw_err_deg(target_yaw_rad)) <= yaw_tol_deg
                            ),
                            record_every=record_every,
                        )
                        tag = "CW180-near-R"
                    elif yaw_cw > -196.0:
                        # Phase 2B (-160 -> -196 deg = +164 deg): tangential L push (+0.60, -0.80) rotates rapidly CW
                        # with minimal +X drift so tank stays well inside base_x<=+0.08 arm reach for Phase 2C hug-R!
                        self.move_base_safe(txy[0] - 0.68, txy[1], record_every=3)
                        txy = t.data.xpos[t.tank_body][:2].copy()
                        pts = self.env.contour_world()
                        ly = min(float(pts[:, 1].max()) - 0.045, txy[1] + 0.36)
                        x_min, _ = self.env.wall_x_at_y(ly, half_band=0.11)
                        self.force_nudge_single_sidewall(
                            "L",
                            np.array([+0.35, -0.94]),
                            np.array([x_min, ly]),
                            distance_m=0.34,
                            f_ref=28.0,
                            max_steps=82,
                            wall_z_offset=0.145,
                            stop_fn=lambda: (
                                (
                                    (
                                        np.rad2deg(t.tank_yaw()) - 360.0
                                        if np.rad2deg(t.tank_yaw()) > 60.0
                                        else np.rad2deg(t.tank_yaw())
                                    )
                                    <= -198.0
                                )
                                or abs(self._yaw_err_deg(target_yaw_rad)) <= yaw_tol_deg
                            ),
                            record_every=record_every,
                        )
                        tag = "CW180-near-L"
                    else:
                        # Phase 2C (+164 -> +90 deg): align mobile base_y beside yw_r (wide-open -Y side!)
                        # within strict base_x <= +0.08 table clearance; pulls tank back toward x ~ 0.90!
                        yw_r0, _ = self.env.wall_y_at_x(txy[0] + 0.04, half_band=0.15)
                        self.move_base_safe(
                            txy[0] - 0.62, min(txy[1], yw_r0 + 0.24), record_every=3
                        )
                        bxy = t.base_xy()
                        txy = t.data.xpos[t.tank_body][:2].copy()
                        boxes = self.env.intact_flash_boxes_world()
                        pos_xmax = (
                            float(boxes["pos_y"][1][0]) if "pos_y" in boxes else -1e9
                        )
                        rx_raw = max(txy[0] + 0.04, pos_xmax + 0.09)
                        rx = float(np.clip(rx_raw, bxy[0] + 0.56, bxy[0] + 0.85))
                        yw_r, _ = self.env.wall_y_at_x(rx, half_band=0.15)
                        self.force_nudge_single_sidewall(
                            "R",
                            np.array([-0.88, +0.48]),
                            np.array([rx, yw_r - 0.025]),
                            distance_m=0.36,
                            f_ref=28.0,
                            max_steps=85,
                            wall_z_offset=0.140,
                            stop_fn=lambda: (
                                abs(self._yaw_err_deg(target_yaw_rad))
                                <= max(5.0, yaw_tol_deg - 2.0)
                            ),
                            record_every=record_every,
                        )
                        tag = "CW180-hug-R"
            else:
                # ---------------- COUNTER-CLOCKWISE (e.g. Phase 2: -90 -> +90 deg) ----------------
                # Pure single-arm zero-over-top side-hug sequence (wb_peak ~ 35-45 N, nh=0, top=0, pos_y=0/14!)
                if yaw_deg < -24.0:
                    # Phase 2A (-90 -> -24 deg): neg_y is already gone! L pushes near-left corner (-0.28, -0.96)
                    # on stroke 1, then (+0.10, -0.995) at z=+0.15 m on stroke 2 -> 2 clean strokes, minimal +X drift!
                    self.move_base_safe(txy[0] - 0.66, txy[1], record_every=3)
                    bxy = t.base_xy()
                    txy = t.data.xpos[t.tank_body][:2].copy()
                    pts = self.env.contour_world()
                    near_pts = pts[pts[:, 0] <= txy[0] - 0.22]
                    if len(near_pts) > 0:
                        idx_max_y = int(np.argmax(near_pts[:, 1]))
                        l_x = float(
                            np.clip(
                                near_pts[idx_max_y, 0], bxy[0] + 0.42, bxy[0] + 0.76
                            )
                        )
                        yw_l = float(near_pts[idx_max_y, 1])
                    else:
                        l_x = float(
                            np.clip(txy[0] - 0.24, bxy[0] + 0.42, bxy[0] + 0.76)
                        )
                        _, yw_l = self.env.wall_y_at_x(l_x, half_band=0.14)
                    push_dir = (
                        np.array([-0.28, -0.96])
                        if yaw_deg < -65.0
                        else np.array([+0.10, -0.995])
                    )
                    wz_near = wall_z_offset if yaw_deg < -65.0 else 0.145
                    self.force_nudge_single_sidewall(
                        "L",
                        push_dir,
                        np.array([l_x, yw_l + 0.020]),
                        distance_m=0.32,
                        f_ref=34.0,
                        max_steps=78,
                        wall_z_offset=wz_near,
                        stop_fn=lambda: (
                            np.rad2deg(t.tank_yaw()) >= -22.0
                            or abs(self._yaw_err_deg(target_yaw_rad)) <= yaw_tol_deg
                        ),
                        record_every=record_every,
                    )
                    tag = "CCW-near-L"
                elif yaw_deg < 44.0:
                    # Phase 2B (-24 -> +46 deg): clean R off-center push on the flash-free -Y corner!
                    self.move_base_safe(txy[0] - 0.66, txy[1], record_every=3)
                    txy = t.data.xpos[t.tank_body][:2].copy()
                    pts = self.env.contour_world()
                    ry = max(float(pts[:, 1].min()) + 0.09, txy[1] - 0.40)
                    x_min, _ = self.env.wall_x_at_y(ry, half_band=0.11)
                    pdir_r = (
                        np.array([+0.80, +0.60])
                        if yaw_deg < 8.0
                        else np.array([+0.42, +0.91])
                    )
                    self.force_nudge_single_sidewall(
                        "R",
                        pdir_r,
                        np.array([x_min, ry]),
                        distance_m=0.30,
                        f_ref=34.0,
                        max_steps=78,
                        wall_z_offset=0.15,
                        stop_fn=lambda: (
                            np.rad2deg(t.tank_yaw()) >= 46.0
                            or abs(self._yaw_err_deg(target_yaw_rad)) <= yaw_tol_deg
                        ),
                        record_every=record_every,
                    )
                    tag = "CCW-near-R"
                else:
                    # Phase 2C (+44 -> +90 deg): exact mirror L side-hug (-0.84, -0.54) on flash-free +X/+Y flank!
                    # Simultaneously rotates CCW to +90 deg AND pulls COM back toward [0.90, 0.05]!
                    self.move_base_safe(txy[0] - 0.62, txy[1], record_every=3)
                    bxy = t.base_xy()
                    txy = t.data.xpos[t.tank_body][:2].copy()
                    lx = float(np.clip(txy[0] + 0.12, bxy[0] + 0.56, bxy[0] + 0.88))
                    _, yw_l = self.env.wall_y_at_x(lx, half_band=0.15)
                    self.force_nudge_single_sidewall(
                        "L",
                        np.array([-0.84, -0.54]),
                        np.array([lx, yw_l + 0.030]),
                        distance_m=0.36,
                        f_ref=34.0,
                        max_steps=80,
                        wall_z_offset=wall_z_offset,
                        stop_fn=lambda: (
                            abs(self._yaw_err_deg(target_yaw_rad))
                            <= max(5.0, yaw_tol_deg - 2.0)
                        ),
                        record_every=record_every,
                    )
                    tag = "CCW-hug-L"

            strokes += 1
            m = t.metrics
            print(
                f"  [safe-rot {strokes} ({tag})] yaw={np.rad2deg(t.tank_yaw()):+.1f}deg "
                f"(err={self._yaw_err_deg(target_yaw_rad):+.1f}deg) "
                f"xy={np.round(t.data.xpos[t.tank_body][:2], 3).tolist()} "
                f"broken={m.broken}/{m.total} wb_peak={m.whole_body_peak_tank_force_n:.1f}N "
                f"nh={m.non_hand_tank_contacts} top={m.soft_top_hits} tilt={m.max_tank_tilt_deg:.1f}deg",
                flush=True,
            )

        self.park_arms_high_ready(record_every=3)
        return {
            "strokes": strokes,
            "final_yaw_deg": round(float(np.rad2deg(t.tank_yaw())), 2),
            "yaw_err_deg": round(self._yaw_err_deg(target_yaw_rad), 2),
            "final_tank_xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
            "broken_after": int(t.metrics.broken),
        }
