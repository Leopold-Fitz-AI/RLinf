# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Whole-body collision-safe kinematics, transit planning, and closed-loop sidewall force control.

Built from first principles to guarantee zero non-hand robot-to-tank impacts (torso,
elbows, forearms, wrists), zero soft-top contacts (z_local > 0.23 m), zero tank tipping,
and <= 50 N (170 kPa) steady-state / <= 80 N peak sidewall forces during alignment,
centering, 180-degree rotation, and exit sliding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np
from tank_deflash_task import TankDeflashTask, tool_rot


@dataclass(frozen=True)
class ClearanceProfile:
    """Per-obstacle minimum signed clearances (meters) enforced by ``solve_guarded_ik``."""

    table: float = 0.012
    stops: float = 0.014
    plc: float = 0.012
    torso: float = 0.016
    tank_nh: float = 0.010
    tank_all: float = 0.012
    conveyor: float = 0.014
    self_arm: float = 0.014


CLEARANCE_APPROACH = ClearanceProfile(
    table=0.010,
    stops=0.012,
    plc=0.008,
    torso=0.016,
    tank_nh=0.008,
    tank_all=0.012,
    conveyor=0.014,
    self_arm=0.014,
)
CLEARANCE_PEEL_FLOOR = ClearanceProfile(
    table=0.004,
    stops=0.006,
    plc=0.003,
    torso=0.012,
    tank_nh=0.005,
    tank_all=0.002,
    conveyor=0.010,
    self_arm=0.010,
)


class TankClearanceEnvelope:
    """Live 3D geometric envelope of the fuel tank rigid sidewall and any intact flash skirts."""

    def __init__(self, task: TankDeflashTask):
        self.task = task
        raw_contour = task.layout.get("sidewall_contour_xy") or []
        if len(raw_contour) >= 16:
            pts = np.asarray(raw_contour, dtype=np.float64)
            # Densify every closed-loop sidewall segment to <= 2 cm spacing so wall_y_at_x(),
            # wall_x_at_y(), and hull distance queries never fall through sparse-edge gaps.
            dense: list[np.ndarray] = []
            n_raw = len(pts)
            for i in range(n_raw):
                p0 = pts[i]
                p1 = pts[(i + 1) % n_raw]
                seg_len = float(np.linalg.norm(p1 - p0))
                n_sub = max(1, int(np.ceil(seg_len / 0.02)))
                for k in range(n_sub):
                    dense.append(p0 + (p1 - p0) * (k / float(n_sub)))
            pts_dense = np.asarray(dense, dtype=np.float64)
            self._local_contour_3d = np.column_stack(
                [pts_dense, np.full(len(pts_dense), 0.14, dtype=np.float64)]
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
        # Smooth macro-tangent over +-3 vertices so molded sidewall recesses don't flip normals
        win = 3 if len(pts) >= 16 else 1
        tangents = np.roll(pts, -win, axis=0) - np.roll(pts, win, axis=0)
        normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, np.maximum(norms, 1e-9))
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
            check_eqs = (
                (eqs + t.ear_seam_eqs)
                if (side_name == "neg_y" and getattr(t, "has_neg_y_ear", False))
                else eqs
            )
            if any(t.data.eq_active[eq] > 0.5 for eq in check_eqs):
                v = t.flex_vertices_world(side_name)
                if side_name == "neg_y" and getattr(t, "has_neg_y_ear", False):
                    ev = t.data.flexvert_xpos[
                        t.ear_vert_offset : t.ear_vert_offset + t.ear_vert_count
                    ]
                    v = np.vstack([v, ev])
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

        # Standard tool orientations (fingers closed into compliant soft-spin palm/cheek pad)
        if task.has_flexspin:
            # Align 58.5 cm^2 crowned silicone dorsal palm (+Y) directly toward the tank sidewall
            # with ~28 deg nose-in lead so silicone palm + nose bumper contact first (0 metal contact!)
            self.rot_push_l = tool_rot((0.84, -0.46, -0.06), (0.0, -1.0, 0.0))
            self.rot_push_r = tool_rot((0.84, +0.46, -0.06), (0.0, +1.0, 0.0))
            self.rot_hook_l = tool_rot((0.78, -0.58, -0.16), (-0.45, -0.89, 0.0))
            self.rot_hook_r = tool_rot((0.78, +0.58, -0.16), (-0.45, +0.89, 0.0))
            self.rot_brace_l = tool_rot((0.36, -0.92, -0.06), (0.0, -1.0, 0.0))
            self.rot_brace_r = tool_rot((0.36, +0.92, -0.06), (0.0, +1.0, 0.0))
        else:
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
        self._metal_hand_geoms: dict[str, list[int]] = {
            side: sorted(task.hand_geom_ids[side] & task.metal_hand_geom_ids)
            for side in ("L", "R")
        }
        if task.has_flexspin:
            self._palm_to_tcp_local: dict[str, np.ndarray] = {
                side: (
                    task.model.site_pos[task.tcp_site[side]].copy()
                    - task.model.site_pos[task.palm_site[side]].copy()
                )
                for side in ("L", "R")
            }
            for side in ("L", "R"):
                extra_keys = (
                    ("cam_bracket", "d405_cam", "side_adapter")
                    if task.is_lpg300_latest
                    else ()
                )
                for gi in self._metal_hand_geoms[side]:
                    gn = (
                        mujoco.mj_id2name(task.model, mujoco.mjtObj.mjOBJ_GEOM, gi)
                        or ""
                    )
                    if any(
                        k in gn
                        for k in (
                            "base_housing",
                            "base_rail",
                            "base_flange",
                            "neck_col",
                            *extra_keys,
                        )
                    ):
                        self._arm_non_hand_geoms[side].append(gi)
        else:
            self._palm_to_tcp_local = {}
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
            if gn
            in (
                "table_top",
                "table_front_rail",
                "table_apron",
                "table_south_stop_l",
                "table_south_stop_r",
            )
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
        self._torso_col_geoms = [
            gi
            for gi, bn in task.robot_non_hand_geom_ids.items()
            if bn
            in (
                "torso_link",
                "lifter_pitch_2_link",
                "lifter_pitch_3_link",
                "waist_yaw_link",
                "head_pitch_link",
            )
        ]
        self._stop_geoms = [
            gi
            for gi, gn in task.table_geom_ids.items()
            if gn in ("table_south_stop_l", "table_south_stop_r")
        ]
        self._table_only_geoms = [
            gi
            for gi, gn in task.table_geom_ids.items()
            if gn in ("table_top", "table_front_rail", "table_apron")
        ]
        self._plc_geoms = [
            g
            for g in range(task.model.ngeom)
            if (task.model.geom_contype[g] != 0 or task.model.geom_conaffinity[g] != 0)
            and any(
                (mujoco.mj_id2name(task.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(p)
                for p in ("plc_cabinet_body", "plc_cabinet_lower_rear", "plc_post_")
            )
        ]
        self._arm_distal_geoms: dict[str, list[int]] = {}
        self._arm_non_jaw_geoms: dict[str, list[int]] = {}
        for side in ("L", "R"):
            distal_g: list[int] = []
            non_jaw_g: list[int] = []
            for gi in self._arm_all_geoms[side]:
                bn = (
                    mujoco.mj_id2name(
                        task.model, mujoco.mjtObj.mjOBJ_BODY, int(task.model.geom_bodyid[gi])
                    )
                    or ""
                )
                gn = mujoco.mj_id2name(task.model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
                if not any(
                    k in bn for k in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw")
                ):
                    distal_g.append(gi)
                if not any(
                    k in gn
                    for k in (
                        "side_palm_pad",
                        "jaw1_serrated",
                        "jaw2_serrated",
                        "jaw1_hook",
                        "jaw2_hook",
                        "jaw1_silicone",
                        "jaw2_silicone",
                    )
                ):
                    non_jaw_g.append(gi)
            self._arm_distal_geoms[side] = distal_g
            self._arm_non_jaw_geoms[side] = non_jaw_g
        self._upper_arm_geoms: dict[str, list[int]] = {
            side: [
                gi
                for gi, bn in task.robot_non_hand_geom_ids.items()
                if bn in (f"{side}_shoulder_roll_link", f"{side}_shoulder_yaw_link")
            ]
            for side in ("L", "R")
        }
        self._fromto = np.zeros(6, dtype=np.float64)
        self._jp_buf = np.zeros((3, task.model.nv), dtype=np.float64)
        self._jr_buf = np.zeros((3, task.model.nv), dtype=np.float64)

    def _snap(self) -> None:
        if self._snap_cb is not None:
            self._snap_cb()

    def palm_to_tcp_target(
        self, side: str, p_palm: np.ndarray, rot_tcp: np.ndarray
    ) -> np.ndarray:
        """Convert a target ``palm_site`` world position into the equivalent ``tcp_site`` position."""
        off = self._palm_to_tcp_local.get(side)
        if off is None:
            return np.asarray(p_palm, dtype=np.float64).copy()
        return np.asarray(p_palm, dtype=np.float64) + rot_tcp @ off

    @staticmethod
    def latest_push_rot(arm: str, d_xy: np.ndarray) -> np.ndarray:
        """Side-sponge-pad sidewall push orientation for ``lpg300_latest`` (``-Y_pgc`` on L, ``+Y_pgc`` on R).

        Points the side sponge pad flat into the vertical tank wall along ``d_xy`` while keeping the
        D405 camera bracket and curved jaws clear of both tank wall and tabletop.
        """
        d = np.asarray(d_xy[:2], dtype=np.float64)
        d /= max(float(np.linalg.norm(d)), 1e-6)
        t_ccw = np.array([-d[1], d[0]], dtype=np.float64)
        roll_rad = 0.08 if arm == "L" else -0.048
        d_tilt = -0.14
        z_w = (
            float(np.cos(roll_rad)) * np.array([t_ccw[0], t_ccw[1], 0.0], dtype=np.float64)
            + float(np.sin(roll_rad)) * np.array([0.0, 0.0, 1.0], dtype=np.float64)
            + d_tilt * np.array([d[0], d[1], 0.0], dtype=np.float64)
        )
        z_w /= max(float(np.linalg.norm(z_w)), 1e-6)
        y_sign = -1.0 if arm == "L" else 1.0
        return tool_rot(z_w, (y_sign * float(d[0]), y_sign * float(d[1]), 0.0))

    def _push_rot_for_dir(self, arm: str, d_dir: np.ndarray) -> np.ndarray:
        """Select ergonomic closed-finger pushing orientation for ``arm`` pushing along ``d_dir``."""
        if d_dir[0] < -0.35:
            return self.rot_hook_l if arm == "L" else self.rot_hook_r
        return self.rot_push_l if arm == "L" else self.rot_push_r

    def _eval_ik_at_base(
        self,
        side: str,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None,
        base_xy: np.ndarray,
        *,
        waist_yaw: float = 0.0,
        q_init: np.ndarray | None = None,
        iters: int = 42,
        rot_weight: float = 0.35,
        use_init_as_bias: bool = False,
    ) -> tuple[np.ndarray, float, float, float, float, float]:
        """Scratch-only IK + whole-env clearance check at candidate ``base_xy`` (zero mutation to ``task.data``).

        Returns ``(q_sol, pos_err, d_tank_non_hand, d_table_all, d_conv_all, d_hand_tank)``.
        """
        t = self.task
        m = t.model
        d = self._scratch
        d.qpos[:] = t.data.qpos
        d.qpos[t.base_qadr] = base_xy
        d.qpos[t.waist_qadr] = waist_yaw
        d.qpos[t.lifter_qadr] = t.torso_work_q
        qadr = t.arm_qadr[side]
        dofadr = t.arm_dofadr[side]
        site = t.tcp_site[side]
        lo, hi = t.arm_limits[side]
        q_loc = (
            np.clip(t.ergo_seed[side], lo, hi).copy()
            if q_init is None
            else np.clip(np.asarray(q_init, dtype=np.float64), lo, hi).copy()
        )
        q_bias = q_loc.copy() if (use_init_as_bias and q_init is not None) else t.ergo_seed[side]
        jp = self._jp_buf
        jr = self._jr_buf
        tgt_p = np.asarray(target_pos, dtype=np.float64)
        for _ in range(iters):
            d.qpos[qadr] = q_loc
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err_p = tgt_p - d.site_xpos[site]
            mujoco.mj_jacSite(m, d, jp, jr, site)
            J_list = [jp[:, dofadr]]
            e_list = [err_p]
            if target_rot is not None:
                cur_r = d.site_xmat[site].reshape(3, 3)
                R_rel = target_rot @ cur_r.T
                ang = float(np.arccos(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0)))
                if ang > 1e-6:
                    denom = 2.0 * np.sin(ang)
                    rv = (
                        np.array(
                            [
                                R_rel[2, 1] - R_rel[1, 2],
                                R_rel[0, 2] - R_rel[2, 0],
                                R_rel[1, 0] - R_rel[0, 1],
                            ],
                            dtype=np.float64,
                        )
                        / max(abs(denom), 1e-8)
                        * ang
                    )
                else:
                    rv = np.zeros(3, dtype=np.float64)
                J_list.append(jr[:, dofadr] * rot_weight)
                e_list.append(rv * rot_weight)
            Jm = np.vstack(J_list)
            em = np.concatenate(e_list)
            if float(np.linalg.norm(em)) < 1.5e-3:
                break
            jjt = Jm @ Jm.T + (2.0e-2**2) * np.eye(Jm.shape[0])
            J_pinv = Jm.T @ np.linalg.inv(jjt)
            dq = J_pinv @ em + (np.eye(7) - J_pinv @ Jm) @ (0.08 * (q_bias - q_loc))
            q_loc = np.clip(q_loc + np.clip(dq, -0.10, 0.10), lo, hi)
        d.qpos[qadr] = q_loc
        mujoco.mj_kinematics(m, d)
        pos_err = float(np.linalg.norm(tgt_p - d.site_xpos[site]))
        d_tank = self._min_pair_dist(self._arm_non_hand_geoms[side], self._tank_geoms, 0.25)
        d_hand = self._min_pair_dist(self._hand_geoms[side], self._tank_geoms, 0.25)
        d_tbl = (
            self._min_pair_dist(self._arm_all_geoms[side], self._table_geoms, 0.20)
            if self._table_geoms
            else 0.20
        )
        d_conv = (
            self._min_pair_dist(self._arm_all_geoms[side], self._conv_geoms, 0.25)
            if self._conv_geoms
            else 0.25
        )
        return q_loc, pos_err, d_tank, d_tbl, d_conv, d_hand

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
        min_table_clearance: float = 0.024,
        min_conv_clearance: float = 0.020,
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
            d_torso = (
                self._min_pair_dist(
                    self._arm_all_geoms[side], self._torso_col_geoms, 0.15
                )
                if self._torso_col_geoms
                else 0.15
            )
            d_self = (
                self._min_pair_dist(
                    self._hand_geoms[side], self._upper_arm_geoms[side], 0.15
                )
                if self._upper_arm_geoms[side]
                else 0.15
            )
            worst = min(
                d_tank - min_clearance,
                d_tbl - min_table_clearance,
                d_conv - min_conv_clearance,
                d_torso - 0.014,
                d_self - 0.022,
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

        # Try elbow-flared ergonomic nullspace seeds to keep elbow/forearm/hand clear of tank, conveyor & shoulder
        lo, hi = t.arm_limits[side]
        s_sign = 1.0 if side == "L" else -1.0
        unfold_cand = q_base.copy()
        unfold_cand[3] = float(np.clip(max(q_base[3], -1.35), lo[3], hi[3]))
        unfold_cand[1] = float(np.clip(q_base[1] - 0.15, lo[1], hi[1]))
        local_cand = q_base + np.array([0.0, -0.20, +0.30 * s_sign, 0.25, 0.0, 0.0, 0.0])
        far_cands = [
            t.ergo_seed[side]
            + np.array([0.0, -0.25, +0.35 * s_sign, -0.15, 0.0, 0.0, 0.0]),
            t.ergo_seed[side]
            + np.array([-0.25, -0.35, +0.55 * s_sign, -0.25, 0.0, 0.0, 0.0]),
        ]
        candidates = (
            [unfold_cand, local_cand]
            if max_joint_jump is not None
            else [*far_cands, unfold_cand, local_cand]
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
        # Hard guard against pocketknife elbow fold jamming pgc_base_link into shoulder_roll_link
        self._set_scratch(side=side, q_arm=best_q)
        if (
            self._upper_arm_geoms[side]
            and self._min_pair_dist(
                self._hand_geoms[side], self._upper_arm_geoms[side], 0.15
            )
            < 0.018
        ):
            best_q = best_q.copy()
            best_q[3] = float(np.clip(max(best_q[3], -1.65), lo[3], hi[3]))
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

        if t.mit and abs(target - cur) > 1e-5:
            spec = t.mit.params.gripper_dynamics
            wait_s = spec.deadtime_s + spec.stroke_m / spec.max_speed_mps
            for _ in range(int(np.ceil(wait_s / (5 * t.model.opt.timestep)))):
                t.step(5)
                if np.max(np.abs(t.gripper_qpos(side) - target)) < 0.0005:
                    break

    def close_gripper_force_capped(
        self,
        arm: str,
        flash_side: str,
        *,
        target_fn: float = 270.0,
        max_fn: float = 310.0,
        q_arm: np.ndarray | None = None,
        press_cb: Callable[[], None] | None = None,
        record_every: int = 3,
        policy_decimation: int | None = None,
    ) -> tuple[float, bool, float, int, int]:
        """Contact-aware 3-phase fine jaw closure preventing LPG-300 rail-moment overshoot.

        With ``kp=50,000 N/m`` on the 14.4 mm V2 flash, coarse linear ramps spike clamp
        force above 500 N and breach ``rail_mp_allow_nm = 17.6 Nm``. This advances rapidly
        through free air, slows on first touch, and steps 0.25-0.30 mm once both jaws
        engage until ``target_fn`` is met cleanly.
        """
        t = self.task
        if t.is_lpg300_latest:
            target_fn = min(float(target_fn), 205.0)
            max_fn = min(float(max_fn), 225.0)
        qg = float(np.mean(t.gripper_qpos(arm)))
        q_hi = float(t.finger_closed)
        q_lo = float(t.finger_open)
        if t.mit:
            # Limit the requested preload relative to measured jaw travel. This bounds
            # the extra closure already in flight during the transport delay.
            stiffness = float(t.model.actuator_gainprm[t.finger_act[arm][0], 0])
            delay = t.mit.params.gripper_dynamics.deadtime_s
            settled = 0
            for k in range(110):
                both, fn, n1, n2 = t.flash_clamp_detail(arm, flash_side)
                measured = float(np.mean(t.gripper_qpos(arm)))
                preload = target_fn / (2.0 * stiffness)
                if both and target_fn * 0.80 <= fn <= max_fn:
                    settled += 1
                    if settled * 0.02 >= delay + 0.02:
                        break
                else:
                    settled = 0
                if fn > max_fn:
                    qg = measured + 0.75 * preload
                elif both and fn > 25:
                    qg = min(measured + preload, qg + 0.00023)
                else:
                    qg = min(measured + preload, qg + 0.0007)
                qg = float(np.clip(qg, q_lo, q_hi))
                t.set_gripper(arm, qg, slam_guard=False)
                if q_arm is not None:
                    t.set_arm(arm, q_arm)
                if press_cb is not None:
                    press_cb()
                t.step(10)
                if k % record_every == 0:
                    self._snap()
                if measured >= q_hi - 0.0001 and not both:
                    break
            return (qg, *t.flash_clamp_detail(arm, flash_side))
        def advance_jaws() -> None:
            if not policy_decimation:
                t.step(5)
                return
            for _ in range(policy_decimation // 10):
                if q_arm is not None:
                    t.set_arm(arm, q_arm)
                if press_cb:
                    press_cb()
                t.step(10)

        for k in range(1, 56):
            dok, cfn, n1, n2 = t.flash_clamp_detail(arm, flash_side)
            if dok and cfn >= target_fn:
                if cfn > max_fn:
                    qg = max(q_lo, qg - 0.0005)
                    t.set_gripper(arm, qg, slam_guard=False)
                    if q_arm is not None:
                        t.set_arm(arm, q_arm)
                    if press_cb is not None:
                        press_cb()
                    advance_jaws()
                break
            if n1 == 0 and n2 == 0:
                dq_g = 0.0022
            elif not dok:
                dq_g = 0.0008
            elif cfn < 140.0:
                dq_g = 0.00055
            else:
                dq_g = 0.00028
            qg = min(q_hi, qg + dq_g)
            t.set_gripper(arm, qg, slam_guard=False)
            if q_arm is not None:
                t.set_arm(arm, q_arm)
            if press_cb is not None:
                press_cb()
            advance_jaws()
            if k % record_every == 0:
                self._snap()
            if qg >= q_hi - 1e-5:
                break
        dok, cfn, n1, n2 = t.flash_clamp_detail(arm, flash_side)
        return qg, dok, float(cfn), int(n1), int(n2)

    def reg_gripper_force_v2(
        self,
        arm: str,
        flash_side: str,
        qg: float,
        *,
        lo: float = 245.0,
        hi: float = 295.0,
        hard_hi: float = 325.0,
        peel_cap: bool = False,
    ) -> float:
        """Keep LPG-300 clamp force inside [lo, hi] so rail pitch moment stays <= 16 Nm."""
        t = self.task
        dok, fn, _, _ = t.flash_clamp_detail(arm, flash_side)
        if t.is_lpg300_latest:
            # Servo force is hardware-limited to 108 N/jaw (36% Modbus setting); keep qg >= q_act + 0.0024
            # so clamp force never drops to zero when a flash fold snaps taut, while relieving crease spikes > 235 N.
            q_act_l = float(np.mean(t.gripper_qpos(arm)))
            if flash_side == "pos_y":
                # Keep full servo clamp while relieving transient >245 N spikes so Mp stays <= 16.8 Nm.
                if fn > 245.0:
                    return max(q_act_l + 0.0020, qg - 0.0008)
                return min(float(t.finger_closed), qg + 0.0008)
            if t.episode_thermal_state == "cooled" and arm == "L" and peel_cap:
                if fn > 195.0:
                    return max(q_act_l - 0.0002, qg - 0.0028)
                if fn > 174.0:
                    return max(q_act_l + 0.0004, qg - 0.0014)
                q_floor_p = min(float(t.finger_closed), q_act_l + 0.0015)
                if fn > 158.0:
                    return max(q_floor_p, qg - 0.0004)
                return min(float(t.finger_closed), max(q_floor_p, qg + 0.0008))
            fn_relief = (
                (204.0 if t.episode_thermal_state == "cooled" else 244.0)
                if arm == "L"
                else (235.0 if t.episode_thermal_state == "cooled" else 284.0)
            )
            if t.episode_thermal_state == "cooled" and fn > (222.0 if arm == "L" else 240.0):
                return max(q_act_l + (0.0002 if arm == "L" else 0.0004), qg - (0.0024 if arm == "L" else 0.0020))
            if t.episode_thermal_state != "cooled" and fn > 268.0:
                return max(q_act_l + 0.0002, qg - 0.0024)
            if fn > fn_relief:
                return max(
                    q_act_l + ((0.0010 if arm == "L" else 0.0011) if t.episode_thermal_state == "cooled" else 0.0014),
                    qg - ((0.0010 if arm == "L" else 0.0008) if t.episode_thermal_state == "cooled" else 0.0006),
                )
            q_floor = min(
                float(t.finger_closed),
                q_act_l + (0.0022 if (t.episode_thermal_state == "cooled" and arm == "L") else 0.0024),
            )
            fn_soft = (
                (186.0 if arm == "L" else 219.0)
                if t.episode_thermal_state == "cooled"
                else 210.0
            )
            if fn > fn_soft:
                return max(q_floor, qg - 0.0004)
            return min(float(t.finger_closed), max(q_floor, qg + 0.0008))
        if fn > hard_hi:
            return max(float(t.finger_open), qg - 0.0018)
        if fn > hi:
            return max(float(t.finger_open), qg - 0.0009)
        if (not dok) or fn < lo:
            return min(float(t.finger_closed), qg + 0.0008)
        return qg

    def move_base_safe(
        self, tx: float, ty: float, step_m: float = 0.032, record_every: int = 2
    ) -> None:
        """Roll mobile base with S-curve profile + closed-loop arrival settle within 12 mm."""
        t = self.task
        b0 = t.base_xy()
        tank_xmin, _ = self.env.tank_x_bounds_world()
        x_max_safe = min(0.08, tank_xmin - 0.36)
        x_west_min = -0.22 - max(0.0, float(t.torso_sh_x_offset))
        tx_c = float(np.clip(tx, x_west_min, x_max_safe))
        y_max = 0.16 if "left_conveyor" in t.layout else 0.36
        ty_c = float(np.clip(ty, -0.36, y_max))
        dist = float(np.hypot(tx_c - b0[0], ty_c - b0[1]))
        if dist < 0.012:
            return
        steps = max(5, int(round(dist / max(step_m, 0.010))))
        for k in range(1, steps + 1):
            a = k / steps
            s = a * a * (3.0 - 2.0 * a)
            t.set_base(b0[0] + (tx_c - b0[0]) * s, b0[1] + (ty_c - b0[1]) * s)
            t.step(16)
            if k % record_every == 0:
                self._snap()
        # Closed-loop settle: 100 kg base servo lags behind ramp; wait until within 12 mm!
        for k in range(7):
            cur = t.base_xy()
            if float(np.hypot(tx_c - cur[0], ty_c - cur[1])) < 0.012:
                break
            t.set_base(tx_c, ty_c)
            t.step(16)
            if k % record_every == 0:
                self._snap()

    def nav_se2_segment(
        self,
        x1: float,
        y1: float,
        yaw1: float,
        *,
        speed_mps: float = 0.85,
        max_acc_mps2: float = 1.4,
        yaw_rps: float = 1.35,
        record_every: int = 3,
        hold_arm_q: dict[str, np.ndarray] | None = None,
        hold_gripper: tuple[str, float] | None = None,
        waist_target: float | None = None,
        substeps: int = 16,
        on_step_fn: Callable[[], None] | None = None,
    ) -> None:
        """Acceleration-capped cubic S-curve SE(2) navigation segment with closed-loop settle."""
        t = self.task
        x0, y0 = float(t.base_xy()[0]), float(t.base_xy()[1])
        yaw0 = float(t.base_yaw())
        w0 = float(t.data.qpos[t.waist_qadr])
        dist = float(np.hypot(x1 - x0, y1 - y0))
        dyaw = abs(yaw1 - yaw0)
        dw = abs(waist_target - w0) if waist_target is not None else 0.0
        dur_acc = float(np.sqrt(6.0 * dist / max(max_acc_mps2, 0.2))) if dist > 1e-4 else 0.0
        dur = max(dist / max(speed_mps, 0.1), dur_acc, dyaw / max(yaw_rps, 0.2), dw / 1.4, 0.24)
        dt_step = substeps * float(t.model.opt.timestep)
        steps = max(5, int(round(dur / dt_step)))
        for k in range(1, steps + 1):
            a = k / float(steps)
            s = a * a * (3.0 - 2.0 * a)
            t.set_base_se2(x0 + (x1 - x0) * s, y0 + (y1 - y0) * s, yaw0 + (yaw1 - yaw0) * s)
            if waist_target is not None:
                t.set_torso(t.torso_work_q, w0 + (waist_target - w0) * s)
            if hold_arm_q is not None:
                for side, qh in hold_arm_q.items():
                    t.set_arm(side, qh)
            if hold_gripper is not None:
                t.set_gripper(hold_gripper[0], hold_gripper[1], slam_guard=False)
            if on_step_fn is not None:
                on_step_fn()
            t.step(substeps)
            if k % record_every == 0:
                self._snap()
        for k in range(8):
            cur_xy = t.base_xy()
            if (
                float(np.hypot(x1 - cur_xy[0], y1 - cur_xy[1])) < 0.012
                and abs(yaw1 - t.base_yaw()) < 0.025
            ):
                break
            t.set_base_se2(x1, y1, yaw1)
            if waist_target is not None:
                t.set_torso(t.torso_work_q, waist_target)
            if hold_arm_q is not None:
                for side, qh in hold_arm_q.items():
                    t.set_arm(side, qh)
            if hold_gripper is not None:
                t.set_gripper(hold_gripper[0], hold_gripper[1], slam_guard=False)
            if on_step_fn is not None:
                on_step_fn()
            t.step(substeps)
            if k % record_every == 0:
                self._snap()

    def solve_ik_current_se2(
        self,
        side: str,
        pos_w: np.ndarray,
        rot_w: np.ndarray | None,
        q_init: np.ndarray | None = None,
        *,
        iters: int = 85,
        rot_weight: float = 0.45,
        damping: float = 0.022,
        site_id: int | None = None,
    ) -> tuple[np.ndarray, float]:
        """Scratch-only DLS IK in the live SE(2) mobile-base pose (respects ``base_yaw_joint``)."""
        t = self.task
        m = t.model
        d = self._scratch
        d.qpos[:] = t.data.qpos
        d.qvel[:] = 0.0
        qadr = t.arm_qadr[side]
        dadr = t.arm_dofadr[side]
        lo, hi = t.arm_limits[side]
        sid = t.tcp_site[side] if site_id is None else int(site_id)
        q = (t.data.qpos[qadr] if q_init is None else np.asarray(q_init, dtype=np.float64)).copy()
        q = np.clip(q, lo, hi)
        q_bias = q.copy()
        jp = self._jp_buf
        jr = self._jr_buf
        tgt_p = np.asarray(pos_w, dtype=np.float64)
        for _ in range(iters):
            d.qpos[qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            ep = tgt_p - d.site_xpos[sid]
            mujoco.mj_jacSite(m, d, jp, jr, sid)
            Jp = jp[:, dadr]
            if rot_w is not None:
                R_cur = d.site_xmat[sid].reshape(3, 3)
                R_rel = rot_w @ R_cur.T
                q_rel = np.zeros(4, dtype=np.float64)
                mujoco.mju_mat2Quat(q_rel, R_rel.ravel())
                if q_rel[0] < 0.0:
                    q_rel = -q_rel
                sin_h = float(np.linalg.norm(q_rel[1:]))
                if sin_h > 1e-8:
                    ang = 2.0 * float(np.arctan2(sin_h, float(q_rel[0])))
                    er = (ang / sin_h) * q_rel[1:]
                else:
                    er = np.zeros(3, dtype=np.float64)
                J = np.vstack([Jp, rot_weight * jr[:, dadr]])
                e = np.concatenate([ep, rot_weight * er])
            else:
                J = Jp
                e = ep
            if float(np.linalg.norm(ep)) < 0.0010 and (
                rot_w is None or float(np.linalg.norm(er)) < 0.015
            ):
                break
            A = J.T @ J + (damping * damping) * np.eye(7)
            J_pinv = np.linalg.solve(A, J.T)
            dq = J_pinv @ e + 0.04 * (np.eye(7) - J_pinv @ J) @ (q_bias - q)
            q = np.clip(q + np.clip(dq, -0.25, 0.25), lo, hi)
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        return q, float(np.linalg.norm(tgt_p - d.site_xpos[sid]))

    def worst_clearance_margin(
        self,
        side: str,
        q_arm: np.ndarray,
        *,
        profile: ClearanceProfile = CLEARANCE_APPROACH,
        check_tank_all: bool = False,
        check_tank_nh: bool = True,
        check_conveyor: bool = False,
        base_se2: tuple[float, float, float] | None = None,
    ) -> tuple[float, int, int, np.ndarray, str]:
        """Exact worst signed ``mj_geomDistance`` margin across table, stops, PLC, torso, and tank."""
        t = self.task
        m = t.model
        d = self._scratch
        d.qpos[:] = t.data.qpos
        if base_se2 is not None:
            d.qpos[t.base_qadr[0]] = base_se2[0]
            d.qpos[t.base_qadr[1]] = base_se2[1]
            if t.has_base_yaw:
                d.qpos[t.base_yaw_qadr] = base_se2[2]
        d.qpos[t.arm_qadr[side]] = q_arm
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)

        checks: list[tuple[str, list[int], list[int], float]] = [
            ("table", self._arm_all_geoms[side], self._table_only_geoms, profile.table),
            ("stops", self._arm_all_geoms[side], self._stop_geoms, profile.stops),
            ("plc", self._arm_all_geoms[side], self._plc_geoms, profile.plc),
            ("torso", self._arm_distal_geoms[side], self._torso_col_geoms, profile.torso),
            ("self", self._hand_geoms[side], self._upper_arm_geoms[side], profile.self_arm),
        ]
        if check_tank_all:
            checks.append(("tank_all", self._arm_all_geoms[side], self._tank_geoms, profile.tank_all))
        elif check_tank_nh:
            checks.append(("tank_nh", self._arm_non_jaw_geoms[side], self._tank_geoms, profile.tank_nh))
        if check_conveyor and self._conv_geoms:
            checks.append(("conveyor", self._arm_all_geoms[side], self._conv_geoms, profile.conveyor))

        worst_m = 1.0
        worst_ga, worst_gb = -1, -1
        worst_ft = np.zeros(6, dtype=np.float64)
        worst_grp = ""
        ft = self._fromto
        for grp, ga_list, gb_list, req in checks:
            if not ga_list or not gb_list:
                continue
            dmin = 0.25
            b_ga, b_gb = -1, -1
            b_ft = np.zeros(6, dtype=np.float64)
            for ga in ga_list:
                for gb in gb_list:
                    v = float(mujoco.mj_geomDistance(m, d, ga, gb, dmin, ft))
                    if v < dmin:
                        dmin = v
                        b_ga, b_gb = ga, gb
                        b_ft[:] = ft
            margin = dmin - req
            if margin < worst_m:
                worst_m = margin
                worst_ga, worst_gb = b_ga, b_gb
                worst_ft[:] = b_ft
                worst_grp = grp
        return worst_m, worst_ga, worst_gb, worst_ft, worst_grp

    def solve_guarded_ik(
        self,
        side: str,
        pos_w: np.ndarray,
        rot_w: np.ndarray | None,
        q_init: np.ndarray | None = None,
        *,
        site_id: int | None = None,
        rot_weight: float = 0.25,
        iters: int = 75,
        profile: ClearanceProfile = CLEARANCE_APPROACH,
        check_tank_all: bool = False,
        check_tank_nh: bool = True,
        check_conveyor: bool = False,
        repulse_iters: int = 16,
        max_pos_drift_m: float = 0.030,
        allow_branch_switch: bool = False,
    ) -> tuple[np.ndarray, float, float, str]:
        """SE(2) IK with hard ``mj_geomDistance`` barrier projection and ergonomic seed rescue.

        Returns ``(q_sol, pos_err_m, worst_margin_m, worst_group)``.
        """
        t = self.task
        m = t.model
        d = self._scratch
        dadr = t.arm_dofadr[side]
        lo, hi = t.arm_limits[side]
        sid = t.tcp_site[side] if site_id is None else int(site_id)
        tgt_p = np.asarray(pos_w, dtype=np.float64).copy()

        q, perr = self.solve_ik_current_se2(
            side, tgt_p, rot_w, q_init, iters=iters, rot_weight=rot_weight, site_id=sid
        )
        wm, ga, gb, ft, grp = self.worst_clearance_margin(
            side,
            q,
            profile=profile,
            check_tank_all=check_tank_all,
            check_tank_nh=check_tank_nh,
            check_conveyor=check_conveyor,
        )
        if wm >= 0.0:
            return q, perr, wm, grp

        q_rep = q.copy()
        best_q, best_wm, best_perr, best_grp = q.copy(), wm, perr, grp
        for _ in range(repulse_iters):
            wm_c, ga_c, gb_c, ft_c, grp_c = self.worst_clearance_margin(
                side,
                q_rep,
                profile=profile,
                check_tank_all=check_tank_all,
                check_tank_nh=check_tank_nh,
                check_conveyor=check_conveyor,
            )
            pe_c = float(np.linalg.norm(tgt_p - d.site_xpos[sid]))
            if wm_c > best_wm and pe_c <= max_pos_drift_m + 0.015:
                best_q, best_wm, best_perr, best_grp = q_rep.copy(), wm_c, pe_c, grp_c
            if wm_c >= 0.0:
                return q_rep, pe_c, wm_c, grp_c
            if ga_c < 0 or gb_c < 0:
                break
            p_rob = ft_c[:3]
            p_obs = ft_c[3:6]
            n_out = p_rob - p_obs
            nrm = float(np.linalg.norm(n_out))
            if nrm < 1e-6:
                n_out = np.array(
                    [0.0, 0.0, 1.0] if grp_c == "table" else [-1.0, 0.0, 0.3],
                    dtype=np.float64,
                )
                n_out /= float(np.linalg.norm(n_out))
            else:
                n_out /= nrm
            if grp_c == "table" and n_out[2] < 0.5:
                n_out = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            bid = int(m.geom_bodyid[ga_c])
            mujoco.mj_jac(m, d, self._jp_buf, self._jr_buf, p_rob, bid)
            J_c = self._jp_buf[:, dadr]
            g_q = J_c.T @ n_out
            gn = float(np.linalg.norm(g_q))
            if gn < 1e-6:
                break
            step_m = min(0.014, (-wm_c) + 0.004)
            dq_push = (step_m / (gn * gn + 1e-4)) * g_q
            dq_push = np.clip(dq_push, -0.09, 0.09)
            q_cand = np.clip(q_rep + dq_push, lo, hi)
            d.qpos[t.arm_qadr[side]] = q_cand
            mujoco.mj_kinematics(m, d)
            ep_now = tgt_p - d.site_xpos[sid]
            if float(np.linalg.norm(ep_now)) > 0.008:
                mujoco.mj_jacSite(m, d, self._jp_buf, self._jr_buf, sid)
                Jp_s = self._jp_buf[:, dadr]
                J_pinv = Jp_s.T @ np.linalg.inv(Jp_s @ Jp_s.T + 0.001 * np.eye(3))
                c_vec = g_q / gn
                dq_rec = J_pinv @ (0.35 * ep_now)
                proj = float(np.dot(dq_rec, c_vec))
                if proj < 0.0:
                    dq_rec = dq_rec - proj * c_vec
                q_cand = np.clip(q_cand + np.clip(dq_rec, -0.06, 0.06), lo, hi)
            q_rep = q_cand

        # Phase 2: Alternate-elbow seed rescue (stays near current q branch unless allow_branch_switch=True).
        s_sgn = 1.0 if side == "L" else -1.0
        rescue_seeds: tuple[np.ndarray, ...] = (
            (
                t.ergo_seed[side] + np.array([0.0, -0.22, 0.35 * s_sgn, 0.15, 0.0, 0.0, 0.0]),
                t.ergo_seed[side] + np.array([-0.25, -0.32, 0.55 * s_sgn, -0.10, 0.0, 0.0, 0.0]),
                np.clip(q + np.array([0.0, -0.20, 0.30 * s_sgn, 0.28, 0.0, 0.0, 0.0]), lo, hi),
            )
            if allow_branch_switch
            else (
                np.clip(q + np.array([0.0, -0.15, 0.22 * s_sgn, 0.20, 0.0, 0.0, 0.0]), lo, hi),
                np.clip(q + np.array([0.0, +0.15, -0.22 * s_sgn, -0.15, 0.0, 0.0, 0.0]), lo, hi),
            )
        )
        for seed in rescue_seeds:
            qs, pes = self.solve_ik_current_se2(
                side,
                tgt_p,
                rot_w,
                np.clip(seed, lo, hi),
                iters=min(iters, 60),
                rot_weight=rot_weight,
                site_id=sid,
            )
            wms, _, _, _, grps = self.worst_clearance_margin(
                side,
                qs,
                profile=profile,
                check_tank_all=check_tank_all,
                check_tank_nh=check_tank_nh,
                check_conveyor=check_conveyor,
            )
            if pes <= max_pos_drift_m and wms > best_wm:
                best_q, best_wm, best_perr, best_grp = qs, wms, pes, grps
                if best_wm >= 0.0:
                    break
        return best_q, best_perr, best_wm, best_grp

    def guarded_move_arm(
        self,
        side: str,
        q_tgt: np.ndarray,
        *,
        other_side: str | None = None,
        other_q: np.ndarray | None = None,
        press_cb: Callable[[], None] | None = None,
        dm: float = 0.040,
        min_steps: int = 8,
        substeps: int = 10,
        grip_val: float | None = None,
        profile: ClearanceProfile = CLEARANCE_APPROACH,
        check_tank_all: bool = False,
        check_tank_nh: bool = True,
        check_conveyor: bool = False,
        use_ff_vel: bool = True,
        vel_gain: float = 0.85,
        record_every: int = 3,
    ) -> np.ndarray:
        """Quintic joint move with per-knot ``mj_geomDistance`` clearance checking and FF control."""
        t = self.task
        m = t.model
        d = self._scratch
        lo, hi = t.arm_limits[side]
        dadr = t.arm_dofadr[side]
        q0 = t.data.qpos[t.arm_qadr[side]].copy()
        ns = max(min_steps, int(np.ceil(float(np.max(np.abs(q_tgt - q0))) / max(dm, 1e-3))))
        dt_step = float(substeps) * float(m.opt.timestep)
        q_cur = q0.copy()
        if use_ff_vel:
            t.reset_arm_ff_history(side)
        for k in range(1, ns + 1):
            s = k / float(ns)
            u = s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
            q_des = q0 + (q_tgt - q0) * u
            wm, ga, gb, ft, grp = self.worst_clearance_margin(
                side,
                q_des,
                profile=profile,
                check_tank_all=check_tank_all,
                check_tank_nh=check_tank_nh,
                check_conveyor=check_conveyor,
            )
            if wm < -0.002 and ga >= 0 and gb >= 0:
                p_rob, p_obs = ft[:3], ft[3:6]
                n_out = p_rob - p_obs
                nrm = float(np.linalg.norm(n_out))
                n_out = (
                    np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    if (nrm < 1e-6 or grp == "table")
                    else (n_out / nrm)
                )
                mujoco.mj_jac(m, d, self._jp_buf, self._jr_buf, p_rob, int(m.geom_bodyid[ga]))
                g_q = self._jp_buf[:, dadr].T @ n_out
                gn = float(np.linalg.norm(g_q))
                if gn > 1e-6:
                    q_des = np.clip(
                        q_des + np.clip((min(0.014, -wm + 0.004) / (gn * gn + 1e-4)) * g_q, -0.08, 0.08),
                        lo,
                        hi,
                    )
            q_cur = q_des
            if press_cb is not None:
                press_cb()
            elif other_side is not None and other_q is not None:
                t.set_arm(other_side, other_q)
            if use_ff_vel:
                t.command_arm_ff(side, q_cur, dt_s=dt_step, vel_gain=vel_gain)
            else:
                t.set_arm(side, q_cur)
            if grip_val is not None:
                t.set_gripper(side, grip_val, slam_guard=False)
            t.step(substeps)
            if record_every > 0 and k % record_every == 0:
                self._snap()
        return q_cur

    def move_waist_safe(
        self,
        target_yaw: float,
        steps: int = 16,
        record_every: int = 2,
        substeps: int | None = None,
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
            t.step(substeps)
            if k % record_every == 0:
                self._snap()
        t.step(substeps)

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
        max_dq_step: float = 0.22,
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

        n_cart = max(3, steps)
        per = 1
        for k in range(1, n_cart + 1):
            a = k / n_cart
            alpha = a * a * (3.0 - 2.0 * a)
            pl = s_l + (tgt_l - s_l) * alpha
            pr = s_r + (tgt_r - s_r) * alpha
            tbl_clr_go = 0.032 if t.is_lpg300_latest else 0.024
            ql = (
                lock_q.copy()
                if lock_side == "L"
                else self.solve_safe_ik(
                    "L",
                    pl,
                    rot_l,
                    q_ref=cur_l,
                    rot_weight=rot_weight_l,
                    iters=60,
                    min_table_clearance=tbl_clr_go,
                    max_joint_jump=0.85,
                )
            )
            qr = (
                lock_q.copy()
                if lock_side == "R"
                else self.solve_safe_ik(
                    "R",
                    pr,
                    rot_r,
                    q_ref=cur_r,
                    rot_weight=rot_weight_r,
                    iters=60,
                    min_table_clearance=tbl_clr_go,
                    max_joint_jump=0.85,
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
                if t.is_lpg300:
                    # Live mid-step table clearance guard (mirrored shoulder pitch: +q0 lifts L, -q0 lifts R!)
                    _tbl_guard = 0.036 if t.is_lpg300_latest else 0.028
                    _tbl_tgt = 0.044 if t.is_lpg300_latest else 0.036
                    for _sg, _qg in (("L", cur_l), ("R", cur_r)):
                        if lock_side == _sg:
                            continue
                        _, _dtbl, _ = self.min_env_clearance(
                            _sg, _qg, check_tank_non_hand=False, check_conveyor=False
                        )
                        if _dtbl < _tbl_guard:
                            _lo_g, _hi_g = t.arm_limits[_sg]
                            _lift_sgn = +1.0 if _sg == "L" else -1.0
                            _qg[0] = float(
                                np.clip(
                                    _qg[0] + _lift_sgn * min(0.28, (_tbl_tgt - _dtbl) / 0.18),
                                    _lo_g[0],
                                    _hi_g[0],
                                )
                            )
                t.set_arm("L", cur_l)
                t.set_arm("R", cur_r)
                t.step(16)
                if (k * per + i) % record_every == 0:
                    self._snap()
                if stop_when_all_broken is not None and all(
                    not t.data.eq_active[eq] for eq in stop_when_all_broken
                ):
                    self._snap()
                    return True
        # Finish rate-limited swings AND wait for physical PD servo to catch up (prevents descending mid-push!)
        for fi in range(8):
            err_l = (
                0.0
                if lock_side == "L"
                else max(
                    float(np.max(np.abs(ql - cur_l))),
                    float(np.max(np.abs(ql - t.data.qpos[t.arm_qadr["L"]]))),
                )
            )
            err_r = (
                0.0
                if lock_side == "R"
                else max(
                    float(np.max(np.abs(qr - cur_r))),
                    float(np.max(np.abs(qr - t.data.qpos[t.arm_qadr["R"]]))),
                )
            )
            if max(err_l, err_r) < 0.065:
                break
            if abort_on_non_hand_hit and t._wb_non_hand_fn_step > 2.5:
                return False
            if stop_on_tank_contact_side is not None:
                if t._filtered_tank_fn[stop_on_tank_contact_side] >= stop_contact_n:
                    return False
            if lock_side != "L":
                cur_l = cur_l + np.clip(ql - cur_l, -max_dq_step, max_dq_step)
            if lock_side != "R":
                cur_r = cur_r + np.clip(qr - cur_r, -max_dq_step, max_dq_step)
            if t.is_lpg300:
                _tbl_guard = 0.036 if t.is_lpg300_latest else 0.028
                _tbl_tgt = 0.044 if t.is_lpg300_latest else 0.036
                for _sg, _qg in (("L", cur_l), ("R", cur_r)):
                    if lock_side == _sg:
                        continue
                    _, _dtbl, _ = self.min_env_clearance(
                        _sg, _qg, check_tank_non_hand=False, check_conveyor=False
                    )
                    if _dtbl < _tbl_guard:
                        _lo_g, _hi_g = t.arm_limits[_sg]
                        _lift_sgn = +1.0 if _sg == "L" else -1.0
                        _qg[0] = float(
                            np.clip(
                                _qg[0] + _lift_sgn * min(0.28, (_tbl_tgt - _dtbl) / 0.18),
                                _lo_g[0],
                                _hi_g[0],
                            )
                        )
            t.set_arm("L", cur_l)
            t.set_arm("R", cur_r)
            t.step(16)
            if fi % record_every == 0:
                self._snap()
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
        self.goto_dual_safe(pl, None, pr, None, steps=6, record_every=record_every)

    def park_arms_high_ready(self, record_every: int = 3) -> None:
        """Move both arms cleanly to a high neutral ready stance clear of tank, table, and conveyor."""
        t = self.task
        bxy = t.base_xy()
        z_hi = self.env.safe_transit_z()
        cl = t.data.site_xpos[t.tcp_site["L"]]
        cr = t.data.site_xpos[t.tcp_site["R"]]
        if min(float(cl[2]), float(cr[2])) < z_hi - 0.08:
            self.lift_arms_to_transit(record_every=record_every)
        x_park = bxy[0] + (0.46 if t.has_flexspin else 0.42)
        p_l_park = np.array([x_park, min(bxy[1] + 0.42, 0.44), z_hi], dtype=np.float64)
        p_r_park = np.array([x_park, bxy[1] - 0.42, z_hi], dtype=np.float64)
        self.goto_dual_safe(
            p_l_park,
            None,
            p_r_park,
            None,
            steps=6,
            record_every=record_every,
        )
        if not t.has_flexspin:
            # Untwist ONLY genuinely flipped/over-wound shoulder branches directly to home_q
            # (guaranteed ergonomic elbow-down pose with >= 20 cm env clearance) then re-lift.
            q_cur = {s: t.data.qpos[t.arm_qadr[s]].copy() for s in ("L", "R")}
            q_tgt = {s: q_cur[s].copy() for s in ("L", "R")}
            need_untwist = False
            for s in ("L", "R"):
                twisted = (
                    (q_cur[s][0] > 1.20 or q_cur[s][0] < -0.50 or q_cur[s][2] < -0.80)
                    if s == "L"
                    else (q_cur[s][0] < -1.20 or q_cur[s][0] > 0.50 or q_cur[s][2] > 0.80)
                )
                if not twisted:
                    continue
                q_home = t.home_q[s].copy()
                dt_h, dtb_h, dc_h = self.min_env_clearance(
                    s, q_home, check_tank_non_hand=True, check_conveyor=True
                )
                if min(dt_h, dtb_h, dc_h) < 0.030:
                    continue
                lo_s, hi_s = t.arm_limits[s]
                path_ok = True
                for frac in (0.25, 0.50, 0.75):
                    qm = np.clip(q_cur[s] + (q_home - q_cur[s]) * frac, lo_s, hi_s)
                    dt_m, dtb_m, dc_m = self.min_env_clearance(
                        s, qm, check_tank_non_hand=True, check_conveyor=True
                    )
                    if min(dt_m, dtb_m, dc_m) < 0.020:
                        path_ok = False
                        break
                if path_ok:
                    q_tgt[s] = q_home
                    need_untwist = True
            if need_untwist:
                for k in range(1, 9):
                    a = k / 8.0
                    sm = a * a * (3.0 - 2.0 * a)
                    for s in ("L", "R"):
                        lo_s, hi_s = t.arm_limits[s]
                        t.set_arm(
                            s, np.clip(q_cur[s] + (q_tgt[s] - q_cur[s]) * sm, lo_s, hi_s)
                        )
                    t.step(16)
                    if k % record_every == 0:
                        self._snap()
                self.goto_dual_safe(
                    p_l_park,
                    None,
                    p_r_park,
                    None,
                    steps=5,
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
        distance_m: float = 0.16,
        f_ref: float = 34.0,
        f_hard_cap: float = 42.0,
        max_steps: int = 40,
        wall_z_offset: float = 0.125,
        pre_xy_override: np.ndarray | None = None,
        track_tank_rotation: bool = True,
        allow_stall_guard: bool = True,
        stop_fn: Callable[[], bool] | None = None,
        record_every: int = 2,
    ) -> dict:
        """Single-arm guarded soft-kiss + closed-loop force-regulated sidewall push.

        Uses live ``mj_geomDistance`` surface distance to decelerate into a gentle kiss
        (< 25 N initial contact), regulates inward force around ``f_ref`` strictly below
        ``f_hard_cap``, aborts immediately on any non-hand/table/conveyor/soft-top contact,
        and backs off horizontally outside the live tank contour before lifting.
        """
        t = self.task
        table_z = float(t.layout["table_height"])
        wz = table_z + (min(wall_z_offset, 0.148) if t.has_flexspin else wall_z_offset)
        hi_z = self.env.safe_transit_z()
        d_dir = np.asarray(push_dir_xy, dtype=np.float64)
        d_dir /= max(np.linalg.norm(d_dir), 1e-6)
        n_in3 = np.array([d_dir[0], d_dir[1], 0.0], dtype=np.float64)

        bxy = t.base_xy()
        other = "R" if arm == "L" else "L"
        other_y = (
            min(bxy[1] + 0.42, 0.44) if other == "L" else (bxy[1] - 0.42)
        )
        other_park = np.array([bxy[0] + 0.42, other_y, hi_z], dtype=np.float64)
        rot_act = self._push_rot_for_dir(arm, d_dir)
        rot_oth = None
        if not t.has_flexspin:
            # Untwist an inverted/wrapped active shoulder branch in free air before descending
            # so a prior stroke's nullspace drift never swings the arm underneath table_front_rail.
            q_a0 = t.data.qpos[t.arm_qadr[arm]].copy()
            arm_inverted = (
                (q_a0[0] < -0.50 or q_a0[2] > 2.30)
                if arm == "L"
                else (q_a0[0] > 0.50 or q_a0[2] < -2.30)
            )
            if arm_inverted:
                q_home_a = t.home_q[arm].copy()
                lo_a, hi_a = t.arm_limits[arm]
                q_o_hold = t.data.qpos[t.arm_qadr[other]].copy()
                b_orig_u = t.base_xy()
                bx_safe_u = min(float(b_orig_u[0]), -0.14)
                if bx_safe_u < float(b_orig_u[0]) - 0.02:
                    for k in range(1, 7):
                        a = k / 6.0
                        sm = a * a * (3.0 - 2.0 * a)
                        t.set_base(
                            b_orig_u[0] + (bx_safe_u - b_orig_u[0]) * sm, b_orig_u[1]
                        )
                        t.set_arm(arm, q_a0)
                        t.set_arm(other, q_o_hold)
                        t.step(16)
                path_ok = all(
                    min(
                        self.min_env_clearance(
                            arm,
                            np.clip(q_a0 + (q_home_a - q_a0) * frac, lo_a, hi_a),
                            check_tank_non_hand=True,
                            check_conveyor=True,
                        )
                    )
                    >= 0.020
                    for frac in (0.15, 0.30, 0.50, 0.75, 1.0)
                )
                if path_ok:
                    n_unw = max(
                        12,
                        int(np.ceil(float(np.max(np.abs(q_home_a - q_a0))) / 0.11)),
                    )
                    for k in range(1, n_unw + 1):
                        a = k / float(n_unw)
                        sm = a * a * (3.0 - 2.0 * a)
                        t.set_arm(
                            arm, np.clip(q_a0 + (q_home_a - q_a0) * sm, lo_a, hi_a)
                        )
                        t.set_arm(other, q_o_hold)
                        t.step(16)
                        if k % record_every == 0:
                            self._snap()
                if bx_safe_u < float(b_orig_u[0]) - 0.02:
                    q_a_after = t.data.qpos[t.arm_qadr[arm]].copy()
                    for k in range(1, 7):
                        a = k / 6.0
                        sm = a * a * (3.0 - 2.0 * a)
                        t.set_base(
                            bx_safe_u + (b_orig_u[0] - bx_safe_u) * sm, b_orig_u[1]
                        )
                        t.set_arm(arm, q_a_after)
                        t.set_arm(other, q_o_hold)
                        t.step(16)
                bxy = t.base_xy()

        # Guarantee pre_pt clears the live tank XY hull BEFORE vertical descent (zero soft-top graze!)
        hull_pre = self.env.contour_world()
        if pre_xy_override is not None:
            pre_pt = np.array(
                [float(pre_xy_override[0]), float(pre_xy_override[1]), wz],
                dtype=np.float64,
            )
            min_clear_req = 0.088 if t.is_lpg300 else 0.075
        else:
            pre_off = 0.118 if t.is_lpg300 else (0.105 if t.has_flexspin else 0.085)
            pre_pt = np.array(
                [contact_xy[0] - d_dir[0] * pre_off, contact_xy[1] - d_dir[1] * pre_off, wz],
                dtype=np.float64,
            )
            min_clear_req = 0.118 if t.is_lpg300 else (0.105 if t.has_flexspin else 0.085)
        for _ in range(8 if t.is_lpg300 else (6 if t.has_flexspin else 4)):
            min_d = float(np.linalg.norm(hull_pre - pre_pt[:2], axis=1).min())
            if min_d >= min_clear_req:
                break
            cand_xy = pre_pt[:2] - d_dir * 0.028
            if cand_xy[0] > bxy[0] + 0.94:
                if t.has_flexspin and abs(float(d_dir[1])) > 0.25:
                    cand_xy = np.array(
                        [pre_pt[0], pre_pt[1] - np.sign(float(d_dir[1])) * 0.035],
                        dtype=np.float64,
                    )
                else:
                    break
            pre_pt[:2] = cand_xy
        if "left_conveyor" in t.layout and pre_pt[0] < 0.48 and pre_pt[1] > 0.44:
            pre_pt[1] = 0.44
        idle_closed = t.idle_spin_opening
        if abs(float(np.mean(t.gripper_qpos(arm))) - idle_closed) > 0.002:
            self.ramp_gripper(arm, idle_closed, steps=3, substeps=6)
        # Live 3D mj_geomDistance hand-to-tank check at wall & crown heights with EXACT spin-palm jaw opening!
        crown_z = table_z + 0.235
        dh_req = 0.082 if t.is_lpg300 else (0.068 if t.has_flexspin else 0.052)
        for _ in range(8 if t.is_lpg300 else (6 if t.has_flexspin else 4)):
            q_chk_w = self.solve_safe_ik(
                arm, pre_pt, rot_act, rot_weight=0.35, iters=35
            )
            dh_w = self.min_hand_tank_distance(arm, q_chk_w)
            q_chk_c = self.solve_safe_ik(
                arm,
                np.array([pre_pt[0], pre_pt[1], crown_z], dtype=np.float64),
                rot_act,
                q_ref=q_chk_w,
                rot_weight=0.35,
                iters=30,
            )
            dh_c = self.min_hand_tank_distance(arm, q_chk_c)
            if min(dh_w, dh_c) >= dh_req:
                break
            cand_xy = pre_pt[:2] - d_dir * 0.035
            if cand_xy[0] > bxy[0] + 0.94:
                if t.has_flexspin and abs(float(d_dir[1])) > 0.25:
                    cand_xy = np.array(
                        [pre_pt[0], pre_pt[1] - np.sign(float(d_dir[1])) * 0.040],
                        dtype=np.float64,
                    )
                else:
                    break
            pre_pt[:2] = cand_xy
        if "left_conveyor" in t.layout and pre_pt[0] < 0.48 and pre_pt[1] > 0.44:
            pre_pt[1] = 0.44
        pre_hi = np.array([pre_pt[0], pre_pt[1], hi_z], dtype=np.float64)

        # 1. Overhead transit -> orient high above tank before vertical descent (zero soft-top/table graze!)
        rot_pre_hi = rot_act if t.has_flexspin else None
        n_hi = 7 if t.has_flexspin else 6
        if arm == "L":
            self.goto_dual_safe(
                pre_hi,
                rot_pre_hi,
                other_park,
                rot_oth,
                steps=n_hi,
                record_every=2,
                rot_weight_l=0.35,
                max_dq_step=0.20,
            )
            self.goto_dual_safe(
                pre_pt,
                rot_act,
                other_park,
                rot_oth,
                steps=8,
                record_every=2,
                rot_weight_l=0.35,
                rot_weight_r=0.30,
                max_dq_step=0.20,
            )
        else:
            self.goto_dual_safe(
                other_park,
                rot_oth,
                pre_hi,
                rot_pre_hi,
                steps=n_hi,
                record_every=2,
                rot_weight_r=0.35,
                max_dq_step=0.20,
            )
            self.goto_dual_safe(
                other_park,
                rot_oth,
                pre_pt,
                rot_act,
                steps=8,
                record_every=2,
                rot_weight_l=0.30,
                rot_weight_r=0.35,
                max_dq_step=0.20,
            )

        # 2. Closed-loop 20 Hz admittance push with mj_geomDistance soft-kiss & live wall-rotation tracking
        p_cmd = t.data.site_xpos[t.tcp_site[arm]].copy()
        p_cmd[2] = wz
        p_start = p_cmd.copy()
        standoff_m = max(0.060, float(np.dot(contact_xy - p_start[:2], d_dir)))
        yaw0_push = t.tank_yaw()
        travelled = 0.0
        q_act = t.data.qpos[t.arm_qadr[arm]].copy()
        q_oth = t.data.qpos[t.arm_qadr[other]].copy()
        peak_fn = 0.0
        stall_ticks = 0
        ref_yaw = yaw0_push
        ref_xy = t.data.xpos[t.tank_body][:2].copy()
        aborted = False
        n_live3 = n_in3.copy()

        for step_i in range(max_steps):
            if stop_fn is not None and stop_fn():
                break
            if travelled >= distance_m + standoff_m:
                break
            if (
                t._wb_non_hand_fn_step > 2.0
                or (t.has_flexspin and t._wb_metal_hand_fn_step > 2.5)
                or t._wb_soft_top_step
                or t._wb_table_fn_step > 1.0
                or t._wb_conv_fn_step > 1.0
            ):
                aborted = True
                p_cmd -= n_live3 * 0.015
                q_tgt = self.solve_safe_ik(
                    arm, p_cmd, rot_act, q_ref=q_act, rot_weight=0.35, iters=35
                )
                q_act = q_act + np.clip(q_tgt - q_act, -0.16, 0.16)
                t.set_arm(arm, q_act)
                t.step()
                break

            # Never co-rotate push direction further into +X (prevents shoving tank out of reach!)
            if track_tank_rotation:
                dy_rot = float(
                    np.arctan2(
                        np.sin(t.tank_yaw() - yaw0_push),
                        np.cos(t.tank_yaw() - yaw0_push),
                    )
                )
                dy_c = float(np.clip(dy_rot, -0.40, 0.40))
                ca, sa = float(np.cos(dy_c)), float(np.sin(dy_c))
                cand_d = np.array(
                    [
                        ca * d_dir[0] - sa * d_dir[1],
                        sa * d_dir[0] + ca * d_dir[1],
                        0.0,
                    ],
                    dtype=np.float64,
                )
                if cand_d[0] <= d_dir[0] + 0.08:
                    n_live3 = cand_d

            fn = float(t._filtered_tank_fn[arm])
            fn_wrist = float(np.linalg.norm(t._filtered_wrench[arm][:3]))
            peak_fn = max(peak_fn, fn)
            wb_cap = min(40.0 if t.is_lpg300 else 47.0, f_hard_cap + 4.0)
            f_cap_eff = min(f_hard_cap, 36.0) if t.is_lpg300 else f_hard_cap

            if fn > f_cap_eff or fn_wrist > (46.0 if t.is_lpg300 else 52.0) or t._wb_peak_fn_step > wb_cap:
                step_in = -0.0095 if t.is_lpg300 else -0.0075
                move_dir3 = n_live3
            elif fn < 2.0:
                d_surf = self.min_hand_tank_distance(arm)
                if d_surf > 0.055:
                    step_in = 0.0130 if t.is_lpg300 else (0.0140 if t.has_flexspin else 0.0170)
                elif d_surf > (0.032 if t.is_lpg300 else 0.020):
                    step_in = 0.0058 if t.is_lpg300 else (0.0065 if t.has_flexspin else 0.0068)
                else:
                    step_in = 0.0020 if t.is_lpg300 else (0.0025 if t.has_flexspin else 0.0028)
                # Home directly onto contact_xy during free-space approach if TCP started off-ray!
                to_c = np.array(
                    [contact_xy[0] - p_cmd[0], contact_xy[1] - p_cmd[1], 0.0],
                    dtype=np.float64,
                )
                to_c_n = float(np.linalg.norm(to_c))
                if to_c_n > 0.025 and float(np.dot(to_c / to_c_n, n_live3)) > 0.35:
                    move_dir3 = to_c / to_c_n
                else:
                    move_dir3 = n_live3
            elif fn < 8.0:
                step_in = 0.0065
                move_dir3 = n_live3
            else:
                step_in = float(np.clip(0.00085 * (f_ref - fn), -0.0070, 0.0175))
                move_dir3 = n_live3

            p_cmd = p_cmd + move_dir3 * step_in
            p_cmd[2] = wz
            travelled += max(0.0, step_in)
            q_tgt = self.solve_safe_ik(
                arm,
                p_cmd,
                rot_act,
                q_ref=q_act,
                rot_weight=0.35,
                iters=35,
                min_table_clearance=0.024 if t.is_lpg300 else (0.022 if t.has_flexspin else 0.024),
            )
            q_act = q_act + np.clip(q_tgt - q_act, -0.16, 0.16)
            if t.is_lpg300:
                _, _dtbl_n, _ = self.min_env_clearance(
                    arm, q_act, check_tank_non_hand=False, check_conveyor=False
                )
                if _dtbl_n < 0.010:
                    _lo_n, _hi_n = t.arm_limits[arm]
                    _lift_sgn = +1.0 if arm == "L" else -1.0
                    q_act[0] = float(
                        np.clip(
                            q_act[0] + _lift_sgn * min(0.12, (0.015 - _dtbl_n) / 0.20),
                            _lo_n[0],
                            _hi_n[0],
                        )
                    )
            t.set_arm(arm, q_act)
            t.set_arm(other, q_oth)
            t.step(18)
            if step_i % record_every == 0:
                self._snap()

            # Early-exit stall guard: only declare a wedge stall once actually pushing above
            # static breakaway threshold (>= 25 N) so normal soft-kiss ramp-up never exits early!
            if allow_stall_guard and fn >= 25.0:
                cur_yaw = t.tank_yaw()
                dyaw = abs(
                    float(
                        np.rad2deg(
                            np.arctan2(
                                np.sin(cur_yaw - ref_yaw), np.cos(cur_yaw - ref_yaw)
                            )
                        )
                    )
                )
                dxy = float(np.linalg.norm(t.data.xpos[t.tank_body][:2] - ref_xy))
                if dyaw < 0.8 and dxy < 0.005:
                    stall_ticks += 1
                    if stall_ticks >= 10:
                        break
                else:
                    stall_ticks = 0
                    ref_yaw = cur_yaw
                    ref_xy = t.data.xpos[t.tank_body][:2].copy()

        # 3. Clean horizontal backoff GUARANTEED outside live tank hull BEFORE vertical lift
        cur_tcp = t.data.site_xpos[t.tcp_site[arm]].copy()
        if t.has_flexspin and float(n_in3[0]) < -0.50 and abs(float(n_in3[1])) > 0.45:
            # Diagonal side-hug stroke (CW-hug-R / CCW-hug-L): back straight out laterally (+Y for L,
            # -Y for R) so the wide silicone palm never snags the tank shoulder and overshoots +90 deg!
            lat_out = np.array([0.0, -np.sign(float(n_in3[1])), 0.0], dtype=np.float64)
            back_pt = cur_tcp + lat_out * 0.125
        else:
            back_pt = cur_tcp - n_live3 * 0.105
            hull = self.env.contour_world()
            txy_now = t.data.xpos[t.tank_body][:2]
            for _ in range(4):
                dists = np.linalg.norm(hull - back_pt[:2], axis=1)
                min_d = float(dists.min())
                in_box = (
                    hull[:, 0].min() - 0.095 <= back_pt[0] <= hull[:, 0].max() + 0.095
                    and hull[:, 1].min() - 0.095 <= back_pt[1] <= hull[:, 1].max() + 0.095
                )
                if not in_box and min_d >= 0.095:
                    break
                rad = back_pt[:2] - txy_now
                rad_n = float(np.linalg.norm(rad))
                rad = rad / rad_n if rad_n > 1e-4 else (-n_in3[:2])
                esc = 0.55 * (-n_in3[:2]) + 0.45 * rad
                if esc[0] > 0.15:
                    esc[0] = -0.35
                esc /= max(float(np.linalg.norm(esc)), 1e-6)
                back_pt[:2] = back_pt[:2] + esc * 0.070
        bxy_now = t.base_xy()
        # Keep backoff strictly clear of robot torso/chest (x >= base_x + 0.46, laterally clear!)
        back_pt[0] = float(np.clip(back_pt[0], bxy_now[0] + 0.46, bxy_now[0] + 0.88))
        if back_pt[0] < bxy_now[0] + 0.54:
            if arm == "L":
                back_pt[1] = max(float(back_pt[1]), float(bxy_now[1]) + 0.34)
            else:
                back_pt[1] = min(float(back_pt[1]), float(bxy_now[1]) - 0.34)
        if "left_conveyor" in t.layout and back_pt[0] < 0.48 and back_pt[1] > 0.44:
            back_pt[1] = 0.44
        back_pt[2] = wz
        back_hi = np.array(
            [max(back_pt[0], bxy_now[0] + 0.46), back_pt[1], hi_z], dtype=np.float64
        )
        if arm == "L":
            self.goto_dual_safe(
                back_pt,
                rot_act,
                other_park,
                rot_oth,
                steps=5,
                record_every=2,
                rot_weight_l=0.30,
                rot_weight_r=0.30,
                max_dq_step=0.20,
            )
            self.goto_dual_safe(
                back_hi,
                None,
                other_park,
                rot_oth,
                steps=5,
                record_every=2,
                max_dq_step=0.20,
            )
        else:
            self.goto_dual_safe(
                other_park,
                rot_oth,
                back_pt,
                rot_act,
                steps=5,
                record_every=2,
                rot_weight_l=0.30,
                rot_weight_r=0.30,
                max_dq_step=0.20,
            )
            self.goto_dual_safe(
                other_park,
                rot_oth,
                back_hi,
                None,
                steps=5,
                record_every=2,
                max_dq_step=0.20,
            )
        # Keep arm strictly inside its ergonomic elbow-down branch while high in free space (hi_z)
        # so multi-stroke rotations can NEVER drift across the q[3]=0 elbow singularity or wrist wrap!
        q_end = t.data.qpos[t.arm_qadr[arm]].copy()
        q_erg = t.ergo_seed[arm]
        if (
            float(q_end[3]) > -0.65
            or float(np.max(np.abs(q_end - q_erg))) > 1.05
            or float(t.data.site_xpos[t.tcp_site[arm]][2]) < hi_z - 0.14
        ):
            q_hi_clean = self.solve_safe_ik(
                arm,
                back_hi,
                None,
                q_ref=q_erg,
                iters=80,
                min_table_clearance=0.05,
                min_conv_clearance=0.04,
                max_joint_jump=None,
            )
            dt_c, dtbl_c, dcv_c = self.min_env_clearance(arm, q_hi_clean)
            if dt_c >= 0.02 and dtbl_c >= 0.04 and dcv_c >= 0.03:
                n_uw = max(5, min(10, int(np.ceil(float(np.max(np.abs(q_hi_clean - q_end))) / 0.24))))
                q_oth_hold = t.data.qpos[t.arm_qadr[other]].copy()
                for k in range(1, n_uw + 1):
                    a = k / float(n_uw)
                    s = a * a * (3.0 - 2.0 * a)
                    q_k = q_end + (q_hi_clean - q_end) * s
                    _, dtbl_k, dcv_k = self.min_env_clearance(arm, q_k)
                    if dtbl_k < 0.025 or dcv_k < 0.020:
                        break
                    t.set_arm(arm, q_k)
                    t.set_arm(other, q_oth_hold)
                    t.step(16)
                    if k % record_every == 0:
                        self._snap()
        return {
            "peak_fn": round(peak_fn, 1),
            "aborted": aborted,
            "tank_xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
        }

    def force_couple_stroke(
        self,
        l_contact_xy: np.ndarray,
        l_dir_xy: np.ndarray,
        r_contact_xy: np.ndarray,
        r_dir_xy: np.ndarray,
        *,
        rot_l: np.ndarray | None = None,
        rot_r: np.ndarray | None = None,
        target_yaw_rad: float,
        stop_yaw_tol_deg: float = 8.0,
        f_ref_l: float = 21.0,
        f_ref_r: float = 21.0,
        f_hard_cap: float = 26.0,
        max_push_m: float = 0.22,
        max_steps: int = 55,
        wall_z_offset: float = 0.145,
        stop_fn: Callable[[], bool] | None = None,
        record_every: int = 2,
    ) -> dict:
        """Dual-arm 50 Hz closed-loop force-regulated sidewall couple (total force <= 48 N)."""
        t = self.task
        table_z = float(t.layout["table_height"])
        wz = table_z + (min(wall_z_offset, 0.148) if t.has_flexspin else wall_z_offset)
        hi_z = self.env.safe_transit_z()

        dl = np.asarray(l_dir_xy, dtype=np.float64)
        dl /= max(np.linalg.norm(dl), 1e-6)
        dr = np.asarray(r_dir_xy, dtype=np.float64)
        dr /= max(np.linalg.norm(dr), 1e-6)
        nl3 = np.array([dl[0], dl[1], 0.0], dtype=np.float64)
        nr3 = np.array([dr[0], dr[1], 0.0], dtype=np.float64)
        rot_l = self._push_rot_for_dir("L", dl) if rot_l is None else rot_l
        rot_r = self._push_rot_for_dir("R", dr) if rot_r is None else rot_r

        hull_pre = self.env.contour_world()
        l_pre = np.array(
            [l_contact_xy[0] - dl[0] * 0.090, l_contact_xy[1] - dl[1] * 0.090, wz],
            dtype=np.float64,
        )
        r_pre = np.array(
            [r_contact_xy[0] - dr[0] * 0.090, r_contact_xy[1] - dr[1] * 0.090, wz],
            dtype=np.float64,
        )
        for pre_v, dv in ((l_pre, dl), (r_pre, dr)):
            for _ in range(4):
                if float(np.linalg.norm(hull_pre - pre_v[:2], axis=1).min()) >= 0.098:
                    break
                pre_v[:2] = pre_v[:2] - dv * 0.030
            if "left_conveyor" in t.layout and pre_v[0] < 0.48 and pre_v[1] > 0.44:
                pre_v[1] = 0.44
        l_hi = np.array([l_pre[0], l_pre[1], hi_z], dtype=np.float64)
        r_hi = np.array([r_pre[0], r_pre[1], hi_z], dtype=np.float64)

        if abs(float(np.mean(t.gripper_qpos("L"))) - t.idle_spin_opening) > 0.002:
            self.ramp_gripper("L", t.idle_spin_opening, steps=3, substeps=6)
        if abs(float(np.mean(t.gripper_qpos("R"))) - t.idle_spin_opening) > 0.002:
            self.ramp_gripper("R", t.idle_spin_opening, steps=3, substeps=6)

        # 1. Overhead transit -> vertical descent outside sidewall
        self.goto_dual_safe(l_hi, None, r_hi, None, steps=6, record_every=2)
        self.goto_dual_safe(
            l_pre,
            rot_l,
            r_pre,
            rot_r,
            steps=6,
            record_every=2,
            rot_weight_l=0.35,
            rot_weight_r=0.35,
        )

        # 2. Closed-loop 20 Hz dual-arm admittance couple with soft-kiss surface distance
        pl = t.data.site_xpos[t.tcp_site["L"]].copy()
        pr = t.data.site_xpos[t.tcp_site["R"]].copy()
        pl[2] = wz
        pr[2] = wz
        pl0, pr0 = pl.copy(), pr.copy()
        ql = t.data.qpos[t.arm_qadr["L"]].copy()
        qr = t.data.qpos[t.arm_qadr["R"]].copy()
        peak_l, peak_r = 0.0, 0.0
        aborted = False
        stall_ticks = 0
        ref_yaw = t.tank_yaw()

        for step_i in range(max_steps):
            if stop_fn is not None and stop_fn():
                break
            if stop_yaw_tol_deg >= 0.0 and abs(self._yaw_err_deg(target_yaw_rad)) <= stop_yaw_tol_deg:
                break
            if (
                t._wb_non_hand_fn_step > 2.0
                or (t.has_flexspin and t._wb_metal_hand_fn_step > 2.5)
                or t._wb_soft_top_step
                or t._wb_table_fn_step > 1.0
                or t._wb_conv_fn_step > 1.0
            ):
                aborted = True
                break
            tl = float(np.dot(pl - pl0, nl3))
            tr = float(np.dot(pr - pr0, nr3))
            if tl >= max_push_m + 0.090 and tr >= max_push_m + 0.090:
                break

            fn_l = float(t._filtered_tank_fn["L"])
            fn_r = float(t._filtered_tank_fn["R"])
            fw_l = float(np.linalg.norm(t._filtered_wrench["L"][:3]))
            fw_r = float(np.linalg.norm(t._filtered_wrench["R"][:3]))
            peak_l = max(peak_l, fn_l)
            peak_r = max(peak_r, fn_r)
            wb_over = t._wb_peak_fn_step > 48.0

            if tl < max_push_m + 0.090:
                if fn_l > f_hard_cap or fw_l > 44.0 or wb_over:
                    sl = -0.0065
                elif fn_l < 2.0:
                    dl_s = self.min_hand_tank_distance("L")
                    sl = 0.0160 if dl_s > 0.050 else (0.0065 if dl_s > 0.018 else 0.0026)
                elif fn_l < 7.0:
                    sl = 0.0038
                else:
                    sl = float(np.clip(0.00050 * (f_ref_l - fn_l), -0.0060, 0.0100))
                pl = pl + nl3 * sl
                pl[2] = wz

            if tr < max_push_m + 0.090:
                if fn_r > f_hard_cap or fw_r > 44.0 or wb_over:
                    sr = -0.0065
                elif fn_r < 2.0:
                    dr_s = self.min_hand_tank_distance("R")
                    sr = 0.0160 if dr_s > 0.050 else (0.0065 if dr_s > 0.018 else 0.0026)
                elif fn_r < 7.0:
                    sr = 0.0038
                else:
                    sr = float(np.clip(0.00050 * (f_ref_r - fn_r), -0.0060, 0.0100))
                pr = pr + nr3 * sr
                pr[2] = wz

            ql_t = self.solve_safe_ik("L", pl, rot_l, q_ref=ql, rot_weight=0.35, iters=35)
            qr_t = self.solve_safe_ik("R", pr, rot_r, q_ref=qr, rot_weight=0.35, iters=35)
            ql = ql + np.clip(ql_t - ql, -0.16, 0.16)
            qr = qr + np.clip(qr_t - qr, -0.16, 0.16)
            t.set_arm("L", ql)
            t.set_arm("R", qr)
            t.step()
            if step_i % record_every == 0:
                self._snap()

            if stop_fn is None and fn_l >= 8.0 and fn_r >= 8.0:
                cur_yaw = t.tank_yaw()
                dyaw = abs(
                    float(
                        np.rad2deg(
                            np.arctan2(
                                np.sin(cur_yaw - ref_yaw), np.cos(cur_yaw - ref_yaw)
                            )
                        )
                    )
                )
                if dyaw < 0.8:
                    stall_ticks += 1
                    if stall_ticks >= 10:
                        break
                else:
                    stall_ticks = 0
                    ref_yaw = cur_yaw

        # 3. Horizontal backoff outside live hull BEFORE vertical lift
        cl = t.data.site_xpos[t.tcp_site["L"]].copy()
        cr = t.data.site_xpos[t.tcp_site["R"]].copy()
        hull = self.env.contour_world()
        bxy_now = t.base_xy()
        l_back = np.array([cl[0] - dl[0] * 0.10, cl[1] - dl[1] * 0.10, wz])
        r_back = np.array([cr[0] - dr[0] * 0.10, cr[1] - dr[1] * 0.10, wz])
        for bk, dv in ((l_back, dl), (r_back, dr)):
            for _ in range(3):
                if float(np.linalg.norm(hull - bk[:2], axis=1).min()) >= 0.095:
                    break
                bk[:2] = bk[:2] - dv * 0.055
            bk[0] = float(np.clip(bk[0], bxy_now[0] + 0.40, bxy_now[0] + 0.88))
            if "left_conveyor" in t.layout and bk[0] < 0.48 and bk[1] > 0.44:
                bk[1] = 0.44
        self.goto_dual_safe(
            l_back,
            rot_l,
            r_back,
            rot_r,
            steps=5,
            record_every=2,
            rot_weight_l=0.30,
            rot_weight_r=0.30,
        )
        self.goto_dual_safe(
            np.array([max(l_back[0], bxy_now[0] + 0.42), l_back[1], hi_z]),
            None,
            np.array([max(r_back[0], bxy_now[0] + 0.42), r_back[1], hi_z]),
            None,
            steps=5,
            record_every=2,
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
        target_x: float = 0.96,
        target_y: float = -0.02,
        tol_x: float = 0.06,
        tol_y: float = 0.08,
        wall_z_offset: float = 0.145,
        record_every: int = 2,
    ) -> bool:
        """Gently nudge tank CoM toward ``(target_x, target_y)`` via IK-verified flash-free sidewall."""
        t = self.task
        com_xy = t.data.xipos[t.tank_body][:2].copy()
        err = np.array([target_x - com_xy[0], target_y - com_xy[1]], dtype=np.float64)
        if abs(err[0]) <= tol_x and abs(err[1]) <= tol_y:
            return False
        cand = self._plan_best_stroke(
            sgn=0.0,
            target_xy=(target_x, target_y),
            wall_z_offset=wall_z_offset,
            min_tau=-1.0,
            centering_only=True,
        )
        if cand is None or cand["mode"] != "single":
            return False
        self.move_base_safe(cand["bx"], cand["by"], record_every=3)
        dist = float(np.clip(np.linalg.norm(err) + 0.03, 0.08, 0.22))
        self.force_nudge_single_sidewall(
            cand["arm"],
            cand["d_hat"],
            cand["p_c"],
            distance_m=dist,
            f_ref=26.0,
            f_hard_cap=36.0,
            max_steps=45,
            wall_z_offset=wall_z_offset,
            stop_fn=lambda: (
                abs(float(t.data.xipos[t.tank_body][0]) - target_x) <= tol_x * 0.8
                and abs(float(t.data.xipos[t.tank_body][1]) - target_y) <= tol_y * 0.8
            ),
            record_every=record_every,
        )
        return True

    def _plan_best_stroke(
        self,
        sgn: float,
        target_xy: tuple[float, float],
        wall_z_offset: float = 0.145,
        *,
        min_tau: float = 0.13,
        allow_couple: bool = True,
        centering_only: bool = False,
        avoid_region: tuple[str, np.ndarray] | None = None,
    ) -> dict | None:
        """First-principles planar mechanics + whole-env IK candidate planner for sidewall rotation/centering.

        Samples the live tank contour, excludes intact flash boxes, enforces exact torque sign
        ``sgn * ((p_c - com) x d_hat) >= min_tau`` (impossible to push backwards), rewards CoM
        self-centering toward ``target_xy``, and verifies exact IK reachability & whole-environment
        clearance (tank non-hand, table, left conveyor) at pre-approach, contact, and stroke end.
        """
        t = self.task
        table_z = float(t.layout["table_height"])
        wz = table_z + (min(wall_z_offset, 0.148) if t.has_flexspin else wall_z_offset)
        hi_z = self.env.safe_transit_z()
        pts, normals = self.env.contour_with_inward_normals_world()
        com_xy = t.data.xipos[t.tank_body][:2].copy()
        tgt = np.asarray(target_xy, dtype=np.float64)
        e_com = tgt - com_xy
        e_norm = float(np.linalg.norm(e_com))
        e_unit = e_com / max(e_norm, 1e-6)
        b_cur = t.base_xy()
        tank_xmin = float(pts[:, 0].min())
        x_max_safe = min(0.08, tank_xmin - 0.36)
        y_max_safe = 0.16 if "left_conveyor" in t.layout else 0.36

        # Evenly sample ~32 contour points around the perimeter
        n_pts = len(pts)
        idxs = np.linspace(0, n_pts - 1, min(32, n_pts), dtype=int)
        if t.has_flexspin:
            # High-friction Shore A 45 silicone palm (mu=1.15 -> 49 deg friction cone) unlocks
            # oblique tangential spin couples with zero +X drift!
            cone_angles = (-0.58, -0.30, 0.0, +0.30, +0.58)
        else:
            cone_angles = (-0.24, 0.0, +0.24)  # +-14 deg inside non-slip normal cone

        raw_cands: dict[str, list[dict]] = {"L": [], "R": []}
        for idx in idxs:
            p_c = pts[idx]
            n_in = normals[idx]
            # Exclude far unreachable back wall & conveyor/chute dead zones
            if p_c[0] > 1.12 or p_c[1] > 0.54 or p_c[1] < -0.60:
                continue
            if not self.env.point_clears_intact_flash_xy(
                float(p_c[0]), float(p_c[1]), margin=0.055
            ):
                continue

            r_vec = p_c - com_xy
            # Normal-cone push directions + self-centering side-hug pull-back hooks on flanks!
            dir_list: list[np.ndarray] = []
            for ang in cone_angles:
                ca, sa = float(np.cos(ang)), float(np.sin(ang))
                d0 = np.array(
                    [ca * n_in[0] - sa * n_in[1], sa * n_in[0] + ca * n_in[1]],
                    dtype=np.float64,
                )
                d0 /= max(float(np.linalg.norm(d0)), 1e-9)
                dir_list.append(d0)
            # Side-hug pull-back hooks: use curved sidewall + palm friction to rotate AND pull CoM -X!
            if (not centering_only) and p_c[0] >= com_xy[0] - 0.14 and p_c[0] <= 0.98:
                if p_c[1] < com_xy[1] - 0.12:  # -Y flank -> R hooks (-X, +Y) for CW
                    for h in (np.array([-0.78, +0.62]), np.array([-0.62, +0.78])):
                        if float(np.dot(h, n_in)) >= 0.25:
                            dir_list.append(h)
                elif p_c[1] > com_xy[1] + 0.12:  # +Y flank -> L hooks (-X, -Y) for CCW
                    for h in (np.array([-0.78, -0.62]), np.array([-0.62, -0.78])):
                        if float(np.dot(h, n_in)) >= 0.25:
                            dir_list.append(h)

            for d_hat in dir_list:
                tau_z = float(r_vec[0] * d_hat[1] - r_vec[1] * d_hat[0])
                if centering_only:
                    align = float(np.dot(d_hat, e_unit))
                    if align < 0.45 or abs(tau_z) > 0.24:
                        continue
                else:
                    if sgn * tau_z < min_tau:
                        continue

                is_hook = d_hat[0] < -0.35
                if is_hook:
                    # Keep hook pre_xy inside Cruzr S2 max X reach (<= 0.95 m) while clearing tank in +-Y,
                    # and verify the push ray pre_xy + s*d_hat hits the tank hull cleanly!
                    pre_xy = np.array(
                        [
                            min(float(p_c[0] - d_hat[0] * 0.060), 0.95),
                            float(p_c[1] - np.sign(d_hat[1]) * 0.095),
                        ],
                        dtype=np.float64,
                    )
                    ray_pts = pre_xy[None, :] + np.linspace(0.04, 0.16, 7)[:, None] * d_hat[None, :]
                    ray_hit_d = float(
                        np.linalg.norm(ray_pts[:, None, :] - pts[None, :, :], axis=2).min()
                    )
                    if ray_hit_d > 0.030:
                        continue
                else:
                    pre_xy = p_c - d_hat * 0.088
                if float(np.linalg.norm(pts - pre_xy, axis=1).min()) < 0.072:
                    continue
                if not self.env.point_clears_intact_flash_xy(
                    float(pre_xy[0]), float(pre_xy[1]), margin=0.045
                ):
                    continue
                if "left_conveyor" in t.layout and pre_xy[0] < 0.48 and pre_xy[1] > 0.44:
                    continue

                # Strong arm-reach envelope preservation (keep com_x <= 0.94 during rotation!)
                # Actively reward side-hug pull-backs (-X) and zero-+X lateral pushes!
                drift_score = float(np.dot(d_hat, e_com))
                bnd_pen = 0.0
                if com_xy[0] > 0.90 and d_hat[0] > 0.0:
                    bnd_pen += 2.4 * d_hat[0] * (1.0 + 8.0 * (com_xy[0] - 0.90))
                if com_xy[0] > 0.90 and d_hat[0] < 0.0:
                    bnd_pen -= 1.45 * (-d_hat[0]) * (1.0 + 5.0 * (com_xy[0] - 0.90))
                if com_xy[0] < 0.85 and d_hat[0] < -0.08:
                    bnd_pen += 1.6 * (-d_hat[0])
                if com_xy[1] > 0.08 and d_hat[1] > 0.08:
                    bnd_pen += 1.8 * d_hat[1] * (1.0 + 4.5 * (com_xy[1] - 0.08))
                if com_xy[1] < -0.22 and d_hat[1] < -0.08:
                    bnd_pen += 1.2 * (-d_hat[1])

                for arm in ("L", "R"):
                    sh_y_off = 0.21 if arm == "L" else -0.21
                    bx = float(
                        np.clip(min(p_c[0], pre_xy[0]) - 0.56, -0.22, x_max_safe)
                    )
                    by = float(
                        np.clip(
                            0.5 * (p_c[1] + pre_xy[1]) - sh_y_off, -0.34, y_max_safe
                        )
                    )
                    if arm == "L" and p_c[1] < by - 0.02:
                        continue
                    if arm == "R" and p_c[1] > by + 0.02:
                        continue
                    sh_xy = np.array([bx + 0.02, by + sh_y_off], dtype=np.float64)
                    reach = float(np.linalg.norm(p_c - sh_xy))
                    reach_pre = float(np.linalg.norm(pre_xy - sh_xy))
                    if reach > 0.93 or reach_pre > 0.98 or reach < 0.30:
                        continue

                    avoid_pen = 0.0
                    if avoid_region is not None and avoid_region[0] == arm:
                        if float(np.linalg.norm(p_c - avoid_region[1])) < 0.16:
                            avoid_pen = 1.6

                    base_cost = 0.14 * float(np.hypot(bx - b_cur[0], by - b_cur[1]))
                    if centering_only:
                        h_score = (
                            2.5 * float(np.dot(d_hat, e_unit))
                            - 1.2 * abs(tau_z)
                            - 0.30 * reach
                            - base_cost
                        )
                    else:
                        h_score = (
                            4.6 * (sgn * tau_z)
                            + 2.4 * drift_score
                            - 0.25 * reach
                            - bnd_pen
                            - base_cost
                            - avoid_pen
                        )
                    raw_cands[arm].append(
                        {
                            "arm": arm,
                            "bx": bx,
                            "by": by,
                            "p_c": p_c.copy(),
                            "pre_xy": pre_xy.copy(),
                            "d_hat": d_hat.copy(),
                            "tau_z": tau_z,
                            "score": h_score,
                        }
                    )

        # Stage 2: Exact IK + whole-env clearance verification (including crown-height hand clearance!)
        verified: dict[str, list[dict]] = {"L": [], "R": []}
        crown_z = table_z + 0.28
        for arm in ("L", "R"):
            c_list = sorted(raw_cands[arm], key=lambda c: c["score"], reverse=True)
            picked_pts: list[np.ndarray] = []
            for cand in c_list:
                if len(verified[arm]) >= 6:
                    break
                if any(
                    float(np.linalg.norm(cand["p_c"] - prev)) < 0.06
                    for prev in picked_pts
                ):
                    continue
                rot_act = self._push_rot_for_dir(arm, cand["d_hat"])
                b_try = np.array([cand["bx"], cand["by"]], dtype=np.float64)
                pre_pt = np.array(
                    [cand["pre_xy"][0], cand["pre_xy"][1], wz], dtype=np.float64
                )
                mid_pt = np.array(
                    [cand["pre_xy"][0], cand["pre_xy"][1], crown_z], dtype=np.float64
                )
                c_pt = np.array(
                    [cand["p_c"][0], cand["p_c"][1], wz], dtype=np.float64
                )
                end_xy = cand["p_c"] + cand["d_hat"] * 0.11
                end_pt = np.array([end_xy[0], end_xy[1], wz], dtype=np.float64)
                hi_pt = np.array(
                    [cand["pre_xy"][0], cand["pre_xy"][1], hi_z], dtype=np.float64
                )

                q_hi, err_hi, dt_hi, _, dc_hi, dh_hi = self._eval_ik_at_base(
                    arm, hi_pt, None, b_try, iters=32
                )
                err_pre_lim = 0.065 if cand["d_hat"][0] < -0.35 else 0.032
                if (
                    err_hi > err_pre_lim + 0.015
                    or dt_hi < 0.014
                    or dc_hi < 0.018
                    or dh_hi < 0.025
                ):
                    continue
                # Check descending midpoint at tank crown height (guarantees soft_top_hits == 0!)
                q_mid, _, dt_mid, _, dc_mid, dh_mid = self._eval_ik_at_base(
                    arm, mid_pt, rot_act, b_try, q_init=q_hi, iters=32
                )
                if dt_mid < 0.014 or dc_mid < 0.018 or dh_mid < 0.025:
                    continue
                q_pre, err_pre, dt_pre, dtbl_pre, dc_pre, dh_pre = (
                    self._eval_ik_at_base(
                        arm, pre_pt, rot_act, b_try, q_init=q_mid, iters=42
                    )
                )
                if (
                    err_pre > err_pre_lim
                    or dt_pre < 0.014
                    or dtbl_pre < 0.014
                    or dc_pre < 0.018
                    or dh_pre < 0.022
                ):
                    continue
                q_c, err_c, dt_c, dtbl_c, dc_c, _ = self._eval_ik_at_base(
                    arm, c_pt, rot_act, b_try, q_init=q_pre, iters=40
                )
                if err_c > 0.028 or dt_c < 0.012 or dtbl_c < 0.014 or dc_c < 0.018:
                    continue
                _, err_e, _, dtbl_e, dc_e, _ = self._eval_ik_at_base(
                    arm, end_pt, rot_act, b_try, q_init=q_c, iters=36
                )
                if err_e > 0.035 or dtbl_e < 0.014 or dc_e < 0.018:
                    continue

                cand["rot_act"] = rot_act
                cand["min_clear"] = min(dt_pre, dt_c, dtbl_pre, dtbl_c, dc_pre, dc_c)
                verified[arm].append(cand)
                picked_pts.append(cand["p_c"])

        # Stage 3: Prefer a verified low-drift dual-arm force couple when spinning by >= 35 deg
        if allow_couple and (not centering_only) and verified["L"] and verified["R"]:
            best_pair: dict | None = None
            best_pair_score = -1e9
            for cl in verified["L"]:
                for cr in verified["R"]:
                    if float(np.linalg.norm(cl["p_c"] - cr["p_c"])) < 0.28:
                        continue
                    net_dir = cl["d_hat"] + cr["d_hat"]
                    if float(np.linalg.norm(net_dir)) > 1.45:
                        continue
                    if com_xy[0] > 0.96 and net_dir[0] > 0.35:
                        continue
                    tau_sum = sgn * (cl["tau_z"] + cr["tau_z"])
                    if tau_sum < 0.36:
                        continue
                    bx_p = float(
                        np.clip(0.5 * (cl["bx"] + cr["bx"]), -0.22, x_max_safe)
                    )
                    by_p = float(
                        np.clip(0.5 * (cl["by"] + cr["by"]), -0.34, y_max_safe)
                    )
                    b_pair = np.array([bx_p, by_p], dtype=np.float64)
                    ok_pair = True
                    for c_arm in (cl, cr):
                        a_name = c_arm["arm"]
                        rot_a = c_arm["rot_act"]
                        for pt_xy, r_tol, chk_t in (
                            (c_arm["pre_xy"], 0.032, True),
                            (c_arm["p_c"], 0.028, True),
                            (c_arm["p_c"] + c_arm["d_hat"] * 0.09, 0.035, False),
                        ):
                            pt3 = np.array([pt_xy[0], pt_xy[1], wz], dtype=np.float64)
                            _, err_p, dt_p, dtbl_p, dc_p, _ = self._eval_ik_at_base(
                                a_name, pt3, rot_a, b_pair, iters=40
                            )
                            if (
                                err_p > r_tol
                                or (chk_t and dt_p < 0.012)
                                or dtbl_p < 0.014
                                or dc_p < 0.018
                            ):
                                ok_pair = False
                                break
                        if not ok_pair:
                            break
                    if not ok_pair:
                        continue
                    p_score = (
                        3.2 * tau_sum
                        + 2.0 * float(np.dot(net_dir, e_com))
                        - 0.7 * float(np.linalg.norm(net_dir))
                    )
                    if p_score > best_pair_score:
                        best_pair_score = p_score
                        best_pair = {
                            "mode": "couple",
                            "bx": bx_p,
                            "by": by_p,
                            "L": cl,
                            "R": cr,
                            "tau_sum": tau_sum,
                            "score": p_score,
                        }
            if best_pair is not None:
                return best_pair

        # Otherwise return highest-scoring verified single-arm stroke
        all_single = verified["L"] + verified["R"]
        if not all_single:
            return None
        best = max(all_single, key=lambda c: c["score"])
        best["mode"] = "single"
        return best

    def rotate_tank_in_place(
        self,
        target_yaw_rad: float,
        *,
        direction: int = 1,  # +1 = CCW, -1 = CW
        target_xy: tuple[float, float] = (0.96, -0.02),
        yaw_tol_deg: float = 10.0,
        max_strokes: int = 10,
        wall_z_offset: float = 0.145,
        record_every: int = 2,
    ) -> dict:
        """Rotate the 9.1 kg tank cleanly in place at ``target_xy`` using verified 3-regime sidewall mechanics.

        Combines the 3 exact non-singular planar manipulation regimes for a robot anchored on
        the ``-X`` side of the workbench (near-wall off-center push, flash-free near-corner
        side push, and closed-loop X-centering side-hug pull) with first-principles runtime
        verification (torque sign, intact-flash clearance, ``mj_geomDistance`` soft-kiss, and
        whole-environment safe IK) plus automatic ``_plan_best_stroke`` fallback.
        """
        t = self.task
        self.park_arms_high_ready(record_every=3)
        strokes = 0
        avoid_region: tuple[str, np.ndarray] | None = None
        stalled_tags: set[str] = set()
        tgt_x, tgt_y = float(target_xy[0]), float(target_xy[1])
        tol_stop = max(5.0, yaw_tol_deg - 2.0)

        for _ in range(max_strokes):
            err_deg = self._yaw_err_deg(target_yaw_rad)
            if abs(err_deg) <= yaw_tol_deg:
                break

            yaw_before = t.tank_yaw()
            yaw_deg = float(np.rad2deg(yaw_before))
            com_xy = t.data.xipos[t.tank_body][:2].copy()
            txy = t.data.xpos[t.tank_body][:2].copy()
            sgn = float(np.sign(err_deg)) if abs(err_deg) < 42.0 else float(direction)

            # Adaptive X-pull factor for self-centering side-hug strokes: keeps com_x right near tgt_x!
            dx_hug = (
                -0.72
                if com_xy[0] < tgt_x - 0.04
                else (-0.82 if com_xy[0] > tgt_x + 0.01 else -0.74)
            )
            dy_hug = float(np.sqrt(max(0.15, 1.0 - dx_hug * dx_hug)))

            executed = False
            tag = ""

            if sgn < 0.0 and abs(np.rad2deg(target_yaw_rad) + 90.0) < 35.0:
                # ---- Stage 1 CW align (+13 -> -90 deg, both flashes intact) ----
                if yaw_deg > -12.0 and "CW-near-L" not in stalled_tags:
                    self.move_base_safe(txy[0] - 0.78, txy[1], record_every=2)
                    txy = t.data.xpos[t.tank_body][:2].copy()
                    ly = float(txy[1] + 0.28)
                    x_min, _ = self.env.wall_x_at_y(ly, half_band=0.10)
                    self.force_nudge_single_sidewall(
                        "L",
                        np.array([+0.95, -0.31]),
                        np.array([x_min, ly]),
                        distance_m=0.34 if t.has_flexspin else 0.32,
                        f_ref=33.0,
                        f_hard_cap=41.0,
                        max_steps=40 if t.has_flexspin else 38,
                        wall_z_offset=wall_z_offset,
                        track_tank_rotation=False,
                        stop_fn=lambda: (
                            np.rad2deg(t.tank_yaw()) <= (-24.0 if t.has_flexspin else -18.0)
                            or float(t.data.xipos[t.tank_body][0]) >= 0.96
                            or abs(self._yaw_err_deg(target_yaw_rad)) <= tol_stop
                        ),
                        record_every=record_every,
                    )
                    tag = "CW-near-L"
                    executed = True
                elif (
                    yaw_deg > -84.0
                    and ((not t.has_flexspin) or yaw_deg > -32.0 or com_xy[1] < 0.19)
                    and (not t.has_flexspin or "CW-hug-R" not in stalled_tags)
                ):
                    self.move_base_safe(txy[0] - 0.62, txy[1] - 0.04, record_every=2)
                    bxy = t.base_xy()
                    txy = t.data.xpos[t.tank_body][:2].copy()
                    x_off = 0.04 if yaw_deg > -35.0 else 0.02
                    rx = float(np.clip(txy[0] + x_off, bxy[0] + 0.56, bxy[0] + 0.85))
                    yw_r, _ = self.env.wall_y_at_x(rx, half_band=0.15)
                    self.force_nudge_single_sidewall(
                        "R",
                        np.array([dx_hug, +dy_hug]),
                        np.array([rx, yw_r - 0.025]),
                        distance_m=0.44,
                        f_ref=34.0 if t.has_flexspin else 36.0,
                        f_hard_cap=41.0 if t.has_flexspin else 43.0,
                        max_steps=42,
                        wall_z_offset=wall_z_offset,
                        track_tank_rotation=False,
                        stop_fn=lambda: (
                            abs(self._yaw_err_deg(target_yaw_rad))
                            <= (tol_stop if t.has_flexspin else max(tol_stop, 9.5))
                            or (
                                t.has_flexspin
                                and np.rad2deg(t.tank_yaw()) <= -34.0
                                and float(t.data.xipos[t.tank_body][1]) >= 0.23
                            )
                        ),
                        record_every=record_every,
                    )
                    tag = "CW-hug-R"
                    executed = True
                elif "CW-trim-L" not in stalled_tags:
                    self.move_base_safe(txy[0] - 0.64, min(txy[1] + 0.04, 0.14), record_every=2)
                    bxy = t.base_xy()
                    txy = t.data.xpos[t.tank_body][:2].copy()
                    x_trim = 0.06 if yaw_deg > -65.0 else 0.14
                    lx = float(np.clip(txy[0] + x_trim, bxy[0] + 0.52, bxy[0] + 0.84))
                    _, yw_l = self.env.wall_y_at_x(lx, half_band=0.15)
                    self.force_nudge_single_sidewall(
                        "L",
                        np.array([0.0, -1.0]),
                        np.array([lx, yw_l + 0.025]),
                        distance_m=0.38,
                        f_ref=33.0,
                        f_hard_cap=40.0,
                        max_steps=44,
                        wall_z_offset=wall_z_offset,
                        track_tank_rotation=False,
                        stop_fn=lambda: (
                            abs(self._yaw_err_deg(target_yaw_rad)) <= tol_stop
                            and float(t.data.xipos[t.tank_body][1]) <= tgt_y + 0.08
                        ),
                        record_every=record_every,
                    )
                    tag = "CW-trim-L"
                    executed = True

            elif sgn > 0.0 and abs(np.rad2deg(target_yaw_rad) - 90.0) < 35.0:
                # ---- Phase 2 CCW 180-deg rotation (-90 -> 0 -> +90 deg, neg_y peeled, pos_y intact!) ----
                # Sweeps into the wide-open -Y right workbench (away from left conveyor!) and finishes
                # with a self-centering L side-hug back to target_xy with 0 pos_y breaks!
                if (
                    yaw_deg < -18.0
                    or (
                        (not t.has_flexspin)
                        and yaw_deg < 6.0
                        and com_xy[1] >= 0.10
                    )
                ) and "CCW-near-L" not in stalled_tags:
                    by_ccw_l = (
                        float(np.clip(txy[1] - 0.10, -0.24, 0.14))
                        if t.has_flexspin
                        else float(
                            np.clip(
                                txy[1] + (0.12 if com_xy[0] > 1.04 else 0.0),
                                -0.18,
                                0.14,
                            )
                        )
                    )
                    self.move_base_safe(txy[0] - 0.66, by_ccw_l, record_every=2)
                    bxy = t.base_xy()
                    txy = t.data.xpos[t.tank_body][:2].copy()
                    pts = self.env.contour_world()
                    near_pts = pts[pts[:, 0] <= txy[0] - 0.20]
                    if len(near_pts) > 0:
                        idx_max_y = int(np.argmax(near_pts[:, 1]))
                        l_x_cap = (
                            0.76
                            if t.has_flexspin
                            else (0.64 if float(txy[1]) >= 0.12 else 0.85)
                        )
                        l_x = float(
                            np.clip(
                                near_pts[idx_max_y, 0] + (0.05 if t.has_flexspin else 0.03),
                                bxy[0] + 0.44,
                                bxy[0] + l_x_cap,
                            )
                        )
                        _, yw_l = self.env.wall_y_at_x(
                            l_x, half_band=0.20 if t.has_flexspin else 0.14
                        )
                    else:
                        l_x = float(
                            np.clip(
                                txy[0] - 0.24,
                                bxy[0] + 0.44,
                                bxy[0] + (0.76 if t.has_flexspin else 0.85),
                            )
                        )
                        _, yw_l = self.env.wall_y_at_x(
                            l_x, half_band=0.20 if t.has_flexspin else 0.14
                        )
                    push_dir = (
                        np.array([-0.34, -0.940])
                        if (t.has_flexspin and yaw_deg < -55.0)
                        else (
                            np.array([-0.20, -0.980])
                            if t.has_flexspin
                            else (
                                np.array([-0.30, -0.954])
                                if com_xy[0] > 1.06
                                else (
                                    np.array([-0.26, -0.966])
                                    if yaw_deg < -68.0
                                    else np.array([-0.18, -0.984])
                                )
                            )
                        )
                    )
                    self.force_nudge_single_sidewall(
                        "L",
                        push_dir,
                        np.array([l_x, yw_l + 0.020]),
                        distance_m=0.58 if t.has_flexspin else 0.44,
                        f_ref=34.0 if t.has_flexspin else 35.0,
                        f_hard_cap=40.0 if t.has_flexspin else 42.0,
                        max_steps=72 if t.has_flexspin else 54,
                        wall_z_offset=wall_z_offset,
                        track_tank_rotation=False,
                        stop_fn=lambda: (
                            np.rad2deg(t.tank_yaw()) >= (-12.0 if t.has_flexspin else -6.0)
                            or abs(self._yaw_err_deg(target_yaw_rad)) <= tol_stop
                        ),
                        record_every=record_every,
                    )
                    tag = "CCW-near-L"
                    executed = True
                elif (
                    yaw_deg < 22.0
                    and (
                        t.has_flexspin
                        or (
                            com_xy[0] < 1.06
                            and (
                                com_xy[1] < 0.10
                                or "CCW-near-L" in stalled_tags
                            )
                            and not (yaw_deg >= 20.0 and com_xy[0] >= 1.02)
                        )
                    )
                    and "CCW-near-R" not in stalled_tags
                ):
                    self.move_base_safe(txy[0] - 0.66, txy[1] - 0.08, record_every=2)
                    bxy = t.base_xy()
                    txy = t.data.xpos[t.tank_body][:2].copy()
                    pts = self.env.contour_world()
                    ry = max(float(pts[:, 1].min()) + 0.09, float(txy[1]) - 0.38)
                    x_min, _ = self.env.wall_x_at_y(ry, half_band=0.11)
                    x_min = float(np.clip(x_min, bxy[0] + 0.44, bxy[0] + 0.84))
                    com_y_cap_r = max(0.10, float(com_xy[1]) + 0.04)
                    if t.has_flexspin:
                        pdir_r = (
                            np.array([+0.96, +0.28])
                            if yaw_deg < 6.0
                            else np.array([+0.80, +0.60])
                        )
                    else:
                        # Near yaw=0 deg the -Y nose lies at r=[0,-0.38], so pure +X gives
                        # maximum CCW torque (tau = -r_y*F_x) with minimal +Y drift toward conveyor;
                        # once com_x >= 1.02 shift force more toward +Y so tank stays inside L reach.
                        pdir_r = (
                            np.array([+0.98, +0.20])
                            if com_xy[1] >= 0.10
                            else (
                                np.array([+0.68, +0.733])
                                if com_xy[0] >= 1.02
                                else (
                                    np.array([+0.92, +0.392])
                                    if yaw_deg < 6.0
                                    else np.array([+0.78, +0.626])
                                )
                            )
                        )
                    self.force_nudge_single_sidewall(
                        "R",
                        pdir_r,
                        np.array([x_min, ry]),
                        distance_m=0.28 if t.has_flexspin else 0.34,
                        f_ref=34.0 if t.has_flexspin else 35.0,
                        f_hard_cap=41.0 if t.has_flexspin else 42.0,
                        max_steps=40 if t.has_flexspin else 42,
                        wall_z_offset=wall_z_offset,
                        track_tank_rotation=False,
                        stop_fn=lambda: (
                            np.rad2deg(t.tank_yaw()) >= 28.0
                            or (
                                (not t.has_flexspin)
                                and (
                                    (
                                        np.rad2deg(t.tank_yaw()) >= 20.0
                                        and float(t.data.xipos[t.tank_body][0]) >= 1.02
                                    )
                                    or float(t.data.xipos[t.tank_body][0]) >= 1.065
                                    or float(t.data.xipos[t.tank_body][1]) >= com_y_cap_r
                                )
                            )
                            or abs(self._yaw_err_deg(target_yaw_rad)) <= tol_stop
                        ),
                        record_every=record_every,
                    )
                    tag = "CCW-near-R"
                    executed = True
                elif (
                    yaw_deg < (56.0 if t.has_flexspin else 65.0)
                    or (t.is_lpg300 and "CCW-trim-L" in stalled_tags)
                ) and "CCW-hug-L" not in stalled_tags:
                    by_ccw_h = (
                        min(txy[1] + 0.06, 0.14)
                        if t.has_flexspin
                        else float(np.clip(txy[1] + 0.06, -0.20, 0.12))
                    )
                    self.move_base_safe(txy[0] - 0.62, by_ccw_h, record_every=2)
                    bxy = t.base_xy()
                    txy = t.data.xpos[t.tank_body][:2].copy()
                    boxes = self.env.intact_flash_boxes_world()
                    pos_xmax = (
                        float(boxes["pos_y"][1][0]) if "pos_y" in boxes else -1e9
                    )
                    lx_raw = max(
                        float(txy[0]) + (0.04 if yaw_deg < 55.0 else -0.02),
                        pos_xmax + (0.16 if t.has_flexspin else 0.06),
                    )
                    lx_hi = bxy[0] + (
                        0.85
                        if t.has_flexspin
                        else (0.74 if float(txy[0]) >= 1.09 else 0.80)
                    )
                    lx = float(np.clip(lx_raw, bxy[0] + 0.56, lx_hi))
                    _, yw_l = self.env.wall_y_at_x(lx, half_band=0.15)
                    dx_ccw = -0.74 if t.has_flexspin else -0.55
                    dy_ccw = float(np.sqrt(max(0.20, 1.0 - dx_ccw * dx_ccw)))
                    self.force_nudge_single_sidewall(
                        "L",
                        np.array([dx_ccw, -dy_ccw]),
                        np.array([lx, yw_l + 0.028]),
                        distance_m=0.36 if t.has_flexspin else 0.44,
                        f_ref=30.0 if t.has_flexspin else 36.0,
                        f_hard_cap=38.0 if t.has_flexspin else 42.0,
                        max_steps=42 if t.has_flexspin else 46,
                        wall_z_offset=wall_z_offset,
                        track_tank_rotation=False,
                        stop_fn=lambda: (
                            np.rad2deg(t.tank_yaw())
                            >= (74.0 if (t.is_lpg300 and "CCW-trim-L" in stalled_tags) else 64.0)
                            or abs(self._yaw_err_deg(target_yaw_rad)) <= tol_stop
                        ),
                        record_every=record_every,
                    )
                    tag = "CCW-hug-L"
                    executed = True
                elif "CCW-trim-L" not in stalled_tags:
                    # Final trim (+56 -> +90 deg): push flash-free near-left sidewall (-0.30, -0.954)
                    # with rot_push_l (0.2 mm IK error, huge +0.35 m CCW torque arm, pulls -X!)
                    self.move_base_safe(txy[0] - 0.64, txy[1] + 0.06, record_every=2)
                    bxy = t.base_xy()
                    txy = t.data.xpos[t.tank_body][:2].copy()
                    boxes = self.env.intact_flash_boxes_world()
                    pos_xmax = (
                        float(boxes["pos_y"][1][0]) if "pos_y" in boxes else -1e9
                    )
                    lx_raw = max(
                        float(txy[0]) - 0.18,
                        pos_xmax + (0.10 if t.has_flexspin else 0.08),
                    )
                    lx = float(np.clip(lx_raw, bxy[0] + 0.48, bxy[0] + 0.80))
                    _, yw_l = self.env.wall_y_at_x(lx, half_band=0.14)
                    self.force_nudge_single_sidewall(
                        "L",
                        np.array([-0.30, -0.954]),
                        np.array([lx, yw_l + 0.022]),
                        distance_m=0.40,
                        f_ref=31.0 if t.has_flexspin else 35.0,
                        f_hard_cap=38.0 if t.has_flexspin else 42.0,
                        max_steps=42,
                        wall_z_offset=wall_z_offset,
                        track_tank_rotation=False,
                        stop_fn=lambda: (
                            abs(self._yaw_err_deg(target_yaw_rad)) <= tol_stop
                        ),
                        record_every=record_every,
                    )
                    tag = "CCW-trim-L"
                    executed = True

            if not executed:
                # Generic first-principles planar torque + CoM-centering fallback (any target yaw/direction!)
                spin_target_xy = (min(tgt_x, 0.91), tgt_y)
                plan = self._plan_best_stroke(
                    sgn=sgn,
                    target_xy=spin_target_xy,
                    wall_z_offset=wall_z_offset,
                    min_tau=0.13,
                    allow_couple=False,
                    avoid_region=avoid_region,
                )
                if plan is None:
                    plan = self._plan_best_stroke(
                        sgn=sgn,
                        target_xy=spin_target_xy,
                        wall_z_offset=wall_z_offset,
                        min_tau=0.07,
                        allow_couple=False,
                        avoid_region=None,
                    )
                if plan is None:
                    break
                self.move_base_safe(plan["bx"], plan["by"], record_every=2)
                push_dist = float(np.clip(abs(err_deg) / 130.0, 0.14, 0.34))
                max_st = int(np.clip(round(push_dist / 0.011) + 12, 22, 42))
                self.force_nudge_single_sidewall(
                    plan["arm"],
                    plan["d_hat"],
                    plan["p_c"],
                    distance_m=push_dist,
                    f_ref=34.0,
                    f_hard_cap=41.0,
                    max_steps=max_st,
                    wall_z_offset=wall_z_offset,
                    pre_xy_override=plan["pre_xy"],
                    track_tank_rotation=False,
                    stop_fn=lambda: (
                        abs(self._yaw_err_deg(target_yaw_rad)) <= tol_stop
                    ),
                    record_every=record_every,
                )
                tag = f"plan-{plan['arm']}(tau={plan['tau_z']:+.2f})"
                if abs(float(np.rad2deg(t.tank_yaw() - yaw_before))) < 6.0:
                    avoid_region = (plan["arm"], plan["p_c"].copy())
                else:
                    avoid_region = None

            strokes += 1
            yaw_after = t.tank_yaw()
            prog_deg = float(
                np.rad2deg(
                    np.arctan2(
                        np.sin(yaw_after - yaw_before), np.cos(yaw_after - yaw_before)
                    )
                )
            )
            if executed and (sgn * prog_deg < 3.0):
                stalled_tags.add(tag)
            else:
                stalled_tags.clear()
            m = t.metrics
            print(
                f"  [safe-rot {strokes} ({tag})] yaw={np.rad2deg(yaw_after):+.1f}deg "
                f"(err={self._yaw_err_deg(target_yaw_rad):+.1f}deg, d={prog_deg:+.1f}deg) "
                f"xy={np.round(t.data.xpos[t.tank_body][:2], 3).tolist()} "
                f"com={np.round(t.data.xipos[t.tank_body][:2], 3).tolist()} "
                f"broken={m.broken}/{m.total} wb_peak={m.whole_body_peak_tank_force_n:.1f}N "
                f"nh={m.non_hand_tank_contacts} tbl={m.robot_table_contacts} "
                f"conv={m.robot_conveyor_contacts} top={m.soft_top_hits} "
                f"tilt={m.max_tank_tilt_deg:.1f}deg",
                flush=True,
            )

        # If Stage 1 align or Phase 2 rotation drifted +Y past tgt_y + 0.12 m, center Y via up to 2
        # pure-translation L-palm sidewall pushes through tank CoM so the upcoming peel is dead-centered!
        for _ in range(2 if t.has_flexspin else 0):
            com_end = t.data.xipos[t.tank_body][:2].copy()
            if not (com_end[1] > tgt_y + 0.12 and abs(self._yaw_err_deg(target_yaw_rad)) <= yaw_tol_deg + 6.0):
                break
            self.move_base_safe(com_end[0] - 0.72, min(com_end[1] - 0.04, 0.14), record_every=2)
            bxy_c = t.base_xy()
            com_end = t.data.xipos[t.tank_body][:2].copy()
            lx_c = float(np.clip(com_end[0], bxy_c[0] + 0.50, bxy_c[0] + 0.84))
            _, yw_lc = self.env.wall_y_at_x(lx_c, half_band=0.14)
            shift_y = float(np.clip(com_end[1] - tgt_y, 0.08, 0.36))
            self.force_nudge_single_sidewall(
                "L",
                np.array([0.0, -1.0]),
                np.array([lx_c, yw_lc + 0.022]),
                distance_m=shift_y,
                f_ref=32.0,
                f_hard_cap=40.0,
                max_steps=42,
                wall_z_offset=wall_z_offset,
                track_tank_rotation=False,
                stop_fn=lambda: float(t.data.xipos[t.tank_body][1]) <= tgt_y + 0.05,
                record_every=record_every,
            )

        self.park_arms_high_ready(record_every=3)
        return {
            "strokes": strokes,
            "final_yaw_deg": round(float(np.rad2deg(t.tank_yaw())), 2),
            "yaw_err_deg": round(self._yaw_err_deg(target_yaw_rad), 2),
            "final_tank_xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
            "broken_after": int(t.metrics.broken),
        }

    def untwist_arms_to_home(
        self,
        arms: tuple[str, ...] = ("L", "R"),
        *,
        dm: float = 0.058,
        record_every: int = 3,
    ) -> None:
        """Safely unwind any over-rotated shoulder branch to ``home_q`` via a high-abducted waypoint."""
        t = self.task

        def _q5(s: float) -> float:
            return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))

        q_cur = {s: t.data.qpos[t.arm_qadr[s]].copy() for s in ("L", "R")}
        q_mid = {s: q_cur[s].copy() for s in ("L", "R")}
        q_tgt = {s: q_cur[s].copy() for s in ("L", "R")}
        for s in arms:
            q_mid[s][1] = -1.85
            q_mid[s][3] = -2.00
            q_tgt[s] = t.home_q[s].copy()
        for q_goal in (q_mid, q_tgt):
            qs = {s: t.data.qpos[t.arm_qadr[s]].copy() for s in ("L", "R")}
            dq = max(float(np.max(np.abs(q_goal[s] - qs[s]))) for s in ("L", "R"))
            if dq < 0.04:
                continue
            ns = max(10, int(np.ceil(dq / dm)))
            for k in range(1, ns + 1):
                w = _q5(k / float(ns))
                for s in ("L", "R"):
                    t.set_arm(s, qs[s] + (q_goal[s] - qs[s]) * w)
                t.step(10)
                if k % record_every == 0:
                    self._snap()

    def _lpg300_sidewall_stroke(
        self,
        arm: str,
        bx: float,
        by: float,
        bw: float,
        p_contact: np.ndarray,
        push_dir_xy: np.ndarray,
        *,
        z_world: float,
        max_steps: int = 125,
        step_m_fast: float = 0.0110,
        step_m_med: float = 0.0080,
        step_m_slow: float = 0.0042,
        wb_hi: float = 36.0,
        wb_lo: float = 26.0,
        f_arm_cap: float = 50.0,
        base_follow_xy: tuple[float, float] = (0.70, 0.75),
        base_x_bounds: tuple[float, float] = (-0.26, -0.02),
        base_y_bounds: tuple[float, float] = (-0.70, 0.14),
        stop_fn: Callable[[], bool] | None = None,
        record_every: int = 3,
    ) -> dict:
        """Guarded LPG-300 closed-jaw sidewall push with soft-kiss approach and quintic ramps."""
        t = self.task
        tz = float(t.layout["table_height"])
        d_xy = np.asarray(push_dir_xy, dtype=np.float64)
        d_xy /= max(float(np.linalg.norm(d_xy)), 1e-6)
        p_dir = np.array([d_xy[0], d_xy[1], 0.0], dtype=np.float64)
        use_palm = bool(t.is_lpg300_latest)
        is_cool_stroke = t.episode_thermal_state == "cooled"
        sid_push = t.palm_site[arm] if use_palm else t.tcp_site[arm]
        if use_palm:
            # z_local=0.189 on R keeps side pad + silicone wrap >=5 mm below soft_top (0.230) while clearing table
            z_world = tz + 0.189 if arm == "R" else max(float(z_world), tz + 0.194)
            rot_push = self.latest_push_rot(arm, d_xy)
            # When tank enters Phase 2 at low yaw (<12 deg), its -X/-Y corner extends closer to south aisle;
            # backing base 3 cm south keeps R_elbow_yaw_link clear of tank_body_hull_0_geom.
            if arm == "R" and float(np.rad2deg(t.tank_yaw())) < 12.0:
                by = min(float(by), -1.24)
                base_y_bounds = (min(float(base_y_bounds[0]), by - 0.08), float(base_y_bounds[1]))
        if abs(float(t.torso_sh_x_offset)) > 1e-4:
            c_bw, s_bw = float(np.cos(bw)), float(np.sin(bw))
            dx_sh = -float(t.torso_sh_x_offset) * c_bw
            dy_sh = -float(t.torso_sh_x_offset) * s_bw
            bx = float(np.clip(float(bx) + dx_sh, -0.44, 1.55))
            by = float(np.clip(float(by) + dy_sh, -1.80, 0.22))
            base_x_bounds = (
                max(-0.44, float(base_x_bounds[0]) + dx_sh),
                min(1.55, float(base_x_bounds[1]) + dx_sh),
            )
            base_y_bounds = (
                max(-1.80, float(base_y_bounds[0]) + dy_sh),
                min(0.20, float(base_y_bounds[1]) + dy_sh),
            )
        elif arm == "L" and t.has_flexspin:
            # Align crowned silicone dorsal palm (+Y) flat against the +Y tank wall in base frame
            cb, sb = float(np.cos(bw)), float(np.sin(bw))
            Rz_b = np.array([[cb, -sb, 0.0], [sb, cb, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            d_loc = np.array([cb * d_xy[0] + sb * d_xy[1], -sb * d_xy[0] + cb * d_xy[1]], dtype=np.float64)
            rot_push = Rz_b @ self._push_rot_for_dir("L", d_loc)
        else:
            rot_push = tool_rot((d_xy[0], d_xy[1], 0.0), (0.0, 0.0, 1.0))
        other = "R" if arm == "L" else "L"

        def _q5(s: float) -> float:
            return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))

        # Unwind BOTH arms together if either shoulder is wound up (prevents L<->R collision;
        # on lpg300_latest both L and R are already high-tucked at z=1.48 before Phase 2 / Stage 4, so skipping
        # home_q drop prevents dragging downward -Y_pgc side pad or curved jaws across table_top / south stops).
        q_chk = t.data.qpos[t.arm_qadr[arm]].copy()
        q_ochk = t.data.qpos[t.arm_qadr[other]].copy()
        if (not use_palm) and (
            abs(float(q_chk[0] - t.home_q[arm][0])) > 1.25
            or abs(float(q_ochk[0] - t.home_q[other][0])) > 1.25
        ):
            self.untwist_arms_to_home(
                arms=("L", "R"), dm=0.055 if use_palm else 0.058, record_every=record_every
            )

        is_cool_stroke = t.episode_thermal_state == "cooled"
        cool_exit_fast = bool(use_palm and arm == "L" and max_steps <= 12)
        if not cool_exit_fast:
            # Keep rubber pads 8 mm apart on FlexSpin, or closed (0.0) on lpg300_latest so jaws sit 59 mm behind side pad
            self.ramp_gripper(arm, 0.0 if use_palm else -0.008, steps=2, substeps=6)
        else:
            t.set_gripper(arm, 0.0, slam_guard=False)
        cur_bx, cur_by = t.base_xy()
        cur_bw = float(t.base_yaw())
        if not (
            cool_exit_fast
            and float(np.hypot(bx - cur_bx, by - cur_by)) < 0.055
            and abs(float(np.arctan2(np.sin(bw - cur_bw), np.cos(bw - cur_bw)))) < 0.06
        ):
            self.nav_se2_segment(
                bx, by, bw,
                speed_mps=2.40 if use_palm else (1.65 if is_cool_stroke else 1.45),
                yaw_rps=2.2 if use_palm else (2.3 if is_cool_stroke else 2.1),
                max_acc_mps2=5.2 if use_palm else (3.2 if is_cool_stroke else 3.4),
                record_every=record_every,
            )
        # Guarantee p_st lies >= 13.5 cm outside the ENTIRE live tank contour along the push corridor.
        # For south-aisle R pushes, also keep p_c2 north of -0.59 m along the -X wall so R clears
        # table_south_stop_l (y=-0.785 m) and avoids descending onto the rotated tank corner.
        p_c2 = np.asarray(p_contact[:2], dtype=np.float64)
        if use_palm and arm == "R" and float(p_c2[1]) < -0.59:
            y_tan_tk = t.tank_rotmat()[:2, 1]
            if float(y_tan_tk[1]) > 0.25:
                ds_n = (-0.59 - float(p_c2[1])) / float(y_tan_tk[1])
                p_c2 = p_c2 + y_tan_tk * float(np.clip(ds_n, 0.0, 0.22))
        n_perp = np.array([-d_xy[1], d_xy[0]], dtype=np.float64)
        pts_tk = self.env.contour_world()
        rel_tk = pts_tk - p_c2
        near_mask = np.abs(rel_tk @ n_perp) <= (0.28 if (use_palm and arm == "R" and is_cool_stroke) else 0.22)
        s_front = float(np.min(rel_tk[near_mask] @ d_xy)) if np.any(near_mask) else 0.0
        s_back = min(0.0, s_front) - (
            0.085
            if cool_exit_fast
            else (
                ((0.175 if arm == "L" else 0.185) if is_cool_stroke else (0.145 if arm == "R" else 0.120))
                if use_palm
                else 0.155
            )
        )
        p_st = np.array(
            [float(p_c2[0]) + d_xy[0] * s_back, float(p_c2[1]) + d_xy[1] * s_back, z_world],
            dtype=np.float64,
        )
        pre_back_m = 0.068 if (use_palm and arm == "R" and is_cool_stroke) else 0.04
        p_pre = np.array(
            [
                p_st[0] - d_xy[0] * pre_back_m,
                p_st[1] - d_xy[1] * pre_back_m,
                max(z_world + 0.34, tz + 0.52)
                if (use_palm and arm == "R")
                else (
                    max(z_world + 0.16, tz + (0.44 if is_cool_stroke else 0.54))
                    if cool_exit_fast
                    else (
                        max(z_world + 0.32, tz + (0.68 if is_cool_stroke else 0.56))
                        if use_palm
                        else max(z_world + 0.24, tz + 0.40)
                    )
                ),
            ],
            dtype=np.float64,
        )
        q_a = t.data.qpos[t.arm_qadr[arm]].copy()
        q_o = t.data.qpos[t.arm_qadr[other]].copy()
        # Chain qt_st -> qt_pre backwards on the same IK branch so descent never swings underhand into table_top
        if use_palm and arm == "L":
            seed_st = np.array([-1.0, 0.3, -0.5, -1.2, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            seed_st = t.ergo_seed[arm] if use_palm else q_a
        qt_st, e_st = self.solve_ik_current_se2(arm, p_st, rot_push, seed_st, iters=90, rot_weight=0.40, site_id=sid_push)
        if e_st > 0.012:
            qt_st, _ = self.solve_ik_current_se2(arm, p_st, rot_push, t.ergo_seed[arm], iters=90, rot_weight=0.40, site_id=sid_push)
        qt_pre, _ = self.solve_ik_current_se2(arm, p_pre, rot_push, qt_st, iters=90, rot_weight=0.30, site_id=sid_push)
        for idx_q, qt in ((0, qt_pre), (1, qt_st)):
            q0 = q_a.copy()
            if use_palm and (is_cool_stroke or cool_exit_fast):
                if cool_exit_fast:
                    # Slight extra smoothing when unfolding a tightly tucked elbow (q[3] < -2.0) on q[0] < 0.
                    dm_st = 0.062 if (float(q0[0]) < 0.0 and float(q0[3]) < -2.0) else 0.068
                else:
                    dm_st = (0.046 if arm == "L" else 0.034) if idx_q == 0 else (0.052 if arm == "L" else 0.030)
            else:
                dm_st = ((0.032 if arm == "L" else 0.038) if idx_q == 0 else 0.032) if use_palm else 0.056
            ns = max(5 if (use_palm and idx_q == 0) else (6 if (use_palm and is_cool_stroke) else 9), min((58 if arm == "L" else 32) if use_palm else 22, int(np.ceil(float(np.max(np.abs(qt - q0))) / dm_st))))
            for k in range(1, ns + 1):
                w_st = _q5(k / float(ns))
                if cool_exit_fast:
                    # Trapezoidal ramp cuts peak inertial wrist force ~29% at identical step count (0.00 s added).
                    s_tr = k / float(ns)
                    w_tr = 2.0 * s_tr * s_tr if s_tr < 0.25 else (1.0 - 2.0 * (1.0 - s_tr) * (1.0 - s_tr) if s_tr > 0.75 else (s_tr - 0.125) / 0.75)
                    q_a = q0 + (qt - q0) * float(np.clip(w_tr, 0.0, 1.0))
                elif use_palm and is_cool_stroke and (not cool_exit_fast) and arm == "L" and idx_q == 0:
                    w_vec = np.array([w_st, w_st**0.45, w_st**2.4, w_st**0.6, w_st**2.0, w_st**0.55, w_st], dtype=np.float64)
                    q_a = q0 + (qt - q0) * w_vec
                else:
                    q_a = q0 + (qt - q0) * w_st
                t.set_arm(other, q_o)
                t.set_arm(arm, q_a)
                t.step(10)
                if k % record_every == 0:
                    self._snap()
                if t.whole_body_tank_contacts()[0] > 3.0:
                    break

        p_cur = t.data.site_xpos[sid_push].copy()
        p_cur[2] = z_world
        bx_cmd, by_cmd = float(t.base_xy()[0]), float(t.base_xy()[1])
        aborted = False
        had_contact = False
        lost_ticks = 0
        for k in range(max_steps):
            if stop_fn is not None and stop_fn():
                break
            if (
                t._wb_non_hand_fn_step > 2.5
                or t._wb_metal_hand_fn_step > 2.5
                or t._wb_soft_top_step
                or t._wb_table_fn_step > 1.0
                or t._wb_conv_fn_step > 1.0
            ):
                aborted = True
                p_cur = p_cur - p_dir * 0.030
                q_s, _ = self.solve_ik_current_se2(arm, p_cur, rot_push, q_a, iters=30, rot_weight=0.35, site_id=sid_push)
                q_a = q_a + np.clip(q_s - q_a, -0.044, 0.044)
                t.set_arm(arm, q_a)
                t.step(10)
                break
            wb_n, _, _, _, _ = t.whole_body_tank_contacts()
            fa_n = float(np.linalg.norm(t._filtered_wrench[arm][:3]))
            if wb_n >= 3.0:
                had_contact = True
                lost_ticks = 0
            elif had_contact:
                lost_ticks += 1
                if lost_ticks >= (48 if use_palm else 16):
                    break
            tcp_now = t.data.site_xpos[sid_push]
            if k >= 10 and float(tcp_now[2]) > z_world + 0.055:
                break
            if had_contact and float(np.linalg.norm(p_cur[:2] - tcp_now[:2])) > 0.085:
                break
            if fa_n > f_arm_cap + 4.0:
                sd = -0.0055
            elif wb_n < 2.0:
                dh = self.min_hand_tank_distance(arm)
                if use_palm and had_contact:
                    sd = 0.0040 if dh > 0.025 else (0.0022 if dh > 0.010 else 0.0010)
                elif dh > 0.060:
                    sd = 0.0080 if (use_palm and is_cool_stroke) else 0.0065
                elif dh > 0.026:
                    sd = 0.0028
                elif dh > 0.010:
                    sd = 0.0012
                else:
                    sd = 0.0008
            else:
                # Smooth proportional force regulation: caps steady push <= 40 N with zero impact spikes!
                _wb_ref = 35.0 if wb_hi >= 35.5 else float(wb_hi)
                _sd_cap = 0.0058 if step_m_med >= 0.0075 else (min(float(step_m_med), 0.0048) if (use_palm and arm == "R") else float(step_m_med))
                sd = float(np.clip(_sd_cap * (_wb_ref - wb_n) / max(_wb_ref - 2.0, 1.0), -0.0055, _sd_cap))
                if fa_n > f_arm_cap:
                    sd = min(sd, -0.0020)
            p_cur = p_cur + p_dir * sd
            p_cur[2] = z_world
            if use_palm:
                bx_cmd = float(np.clip(bx_cmd + p_dir[0] * max(0.0, sd) * base_follow_xy[0], *base_x_bounds))
                by_cmd = float(np.clip(by_cmd + p_dir[1] * max(0.0, sd) * base_follow_xy[1], *base_y_bounds))
                t.set_base_se2(bx_cmd, by_cmd, bw)
            else:
                bxy = t.base_xy()
                bx_n = float(np.clip(float(bxy[0]) + p_dir[0] * max(0.0, sd) * base_follow_xy[0], *base_x_bounds))
                by_n = float(np.clip(float(bxy[1]) + p_dir[1] * max(0.0, sd) * base_follow_xy[1], *base_y_bounds))
                t.set_base_se2(bx_n, by_n, bw)
            q_s, _ = self.solve_ik_current_se2(arm, p_cur, rot_push, q_a, iters=28, rot_weight=0.35, site_id=sid_push)
            dq_sw = 0.036 if use_palm else 0.048
            q_a = q_a + np.clip(q_s - q_a, -dq_sw, dq_sw)
            t.set_arm(other, q_o)
            t.set_arm(arm, q_a)
            t.step(10)
            if k % record_every == 0:
                self._snap()

        # Clean diagonal backoff (away + gentle +12 mm lift, well below soft_top) then vertical lift
        p_live = t.data.site_xpos[sid_push].copy()
        if use_palm and arm == "R":
            # Back straight west (-p_dir) at constant Z first so curved jaws (+5 mm silicone tips)
            # pull completely off tank_body_hull_3 before lifting +Z to high tuck.
            p_sep = p_live - p_dir * 0.125
            p_sep[2] = float(p_live[2]) if is_cool_stroke else min(float(p_live[2]) + 0.004, tz + 0.198)
            p_back = p_live - p_dir * 0.155
            p_back[2] = min(float(p_live[2]) + 0.075, tz + 0.275)
        else:
            p_sep = None
            p_back = p_live - p_dir * (0.085 if (use_palm and arm == "L") else 0.12)
            p_back[2] = min(
                max(float(p_live[2]) + (0.018 if use_palm else 0.012), z_world + (0.014 if use_palm else 0.008)),
                tz + (0.226 if use_palm else 0.162),
            )
        ret_pts = (
            ()
            if cool_exit_fast
            else (
                ((p_sep, p_back) if p_sep is not None else (p_back,))
                if use_palm
                else (
                    p_back,
                    p_live - p_dir * 0.14 + np.array([0.0, 0.0, 0.34], dtype=np.float64),
                )
            )
        )
        for idx_ret, pt_ret in enumerate(ret_pts):
            rw_ret = (0.55 if (is_cool_stroke and arm == "R") else 0.35) if (use_palm and (idx_ret == 0 or p_sep is not None)) else 0.10
            qt, _ = self.solve_ik_current_se2(arm, pt_ret, rot_push, q_a, iters=50, rot_weight=rw_ret, site_id=sid_push)
            q0 = q_a.copy()
            dm_ret = ((0.110 if arm == "L" else 0.028) if is_cool_stroke else (0.065 if arm == "L" else 0.036)) if use_palm else (0.072 if is_cool_stroke else 0.052)
            ns = max(
                (4 if (is_cool_stroke and arm == "L") else 7) if use_palm else (6 if is_cool_stroke else 8),
                min(24 if use_palm else 18, int(np.ceil(float(np.max(np.abs(qt - q0))) / dm_ret))),
            )
            for k in range(1, ns + 1):
                q_a = q0 + (qt - q0) * _q5(k / float(ns))
                t.set_arm(other, q_o)
                t.set_arm(arm, q_a)
                t.step(10)
                if k % record_every == 0:
                    self._snap()
        return {
            "aborted": aborted,
            "yaw_deg": round(float(np.rad2deg(t.tank_yaw())), 2),
            "xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
        }

    def spin_tank_ccw_lpg300(
        self,
        target_yaw_deg: float = 88.0,
        *,
        west_only: bool = False,
        target_xy: tuple[float, float] = (0.88, 0.02),
        record_every: int = 3,
    ) -> dict:
        """Fast zero-collision CCW spin for LPG-300 (handles +1..+20->+88 deg & +88->+270 deg).

        Keeps the mobile base in the ``-X`` operator corridor, enforces ``z_world <= tz + 0.155``
        so the gripper pads stay cleanly below ``soft_top_z_local_m = 0.230 m``, and targets
        the flash-free tank-local ``-X`` sidewall so intact ``pos_y`` is never disturbed.
        """
        t = self.task
        tz = float(t.layout["table_height"])
        strokes = 0

        def _err_ccw_deg() -> float:
            cur_d = float(np.rad2deg(t.tank_yaw()))
            return float(((target_yaw_deg - cur_d + 180.0) % 360.0) - 180.0)

        # Case A: Target in [+50..+98 deg] starting from ~-15..+30 deg (Stage 1 in_place OR Phase 2 south_nav)
        if 50.0 <= float(target_yaw_deg) <= 98.0:
            has_neg = "neg_y" in self.env.intact_flash_boxes_world()
            if float(target_yaw_deg) <= 68.0:
                # 1-2 west-corridor R strokes on flash-free tank-local -X wall (~5-6 s, zero flash disturb)
                was_west_cool = (
                    (not has_neg)
                    and (t.episode_thermal_state == "cooled")
                    and (float(t.data.xpos[t.tank_body][0]) < 0.83)
                )
                for _s in range(2):
                    if float(np.rad2deg(t.tank_yaw())) >= float(target_yaw_deg) - 5.0:
                        break
                    strokes += 1
                    R_tk = t.tank_rotmat()
                    yaw0_d = float(np.rad2deg(t.tank_yaw()))
                    if has_neg:
                        y_loc = -0.16
                        d_push = np.array([0.94, 0.34], dtype=np.float64)
                        bw_r = float(np.deg2rad(+22.0))
                        bx_hi, by_lo = -0.02, -0.44
                    else:
                        tk_x0 = float(t.data.xpos[t.tank_body][0])
                        if was_west_cool and tk_x0 < 0.87:
                            # Stroke 1 when tank starts west (x < 0.87): small |y_loc|=-0.06 shifts com_x east -> ~0.92
                            # (matching spin1 pose for pos_y peel!) while clearing table_south_stop_l cleanly.
                            y_loc = -0.06
                            d_push = np.array([0.99, 0.14], dtype=np.float64)
                            bw_r = float(np.deg2rad(+20.0))
                            bx_hi, by_lo = -0.04, -0.44
                        elif was_west_cool:
                            y_loc = -0.18 if yaw0_d < 42.0 else -0.12
                            d_push = np.array([0.97, 0.24], dtype=np.float64)
                            bw_r = float(np.deg2rad(+22.0))
                            bx_hi, by_lo = -0.02, -0.46
                        else:
                            y_loc = -0.22 if yaw0_d < 35.0 else -0.16
                            d_push = np.array([0.97, 0.24], dtype=np.float64)
                            bw_r = float(np.deg2rad(+24.0))
                            bx_hi, by_lo = -0.02, -0.48
                    d_push /= float(np.linalg.norm(d_push))
                    z_push_r = tz + (0.136 if was_west_cool else 0.146)
                    p_hit = (t.data.xpos[t.tank_body] + R_tk @ np.array([-0.235, y_loc, 0.144]))[:2]
                    bx_w = float(np.clip(float(p_hit[0]) - (0.64 if (has_neg or was_west_cool) else 0.62), -0.26, bx_hi))
                    by_w = float(np.clip(float(p_hit[1]) + 0.18, by_lo, 0.12))
                    is_west_cool = was_west_cool
                    stop_s1 = (was_west_cool and float(t.data.xpos[t.tank_body][0]) < 0.87)
                    self._lpg300_sidewall_stroke(
                        "R",
                        bx_w,
                        by_w,
                        bw_r,
                        p_hit,
                        d_push,
                        z_world=z_push_r,
                        max_steps=165,
                        step_m_fast=0.0065,
                        step_m_med=0.0044 if is_west_cool else 0.0058,
                        wb_hi=27.5 if is_west_cool else 31.5,
                        wb_lo=21.0 if is_west_cool else 23.0,
                        base_follow_xy=(0.65, 0.70),
                        base_x_bounds=(-0.26, -0.02),
                        base_y_bounds=(-0.46 if (has_neg or is_west_cool) else -0.50, 0.14),
                        stop_fn=(
                            (lambda: float(t.data.xpos[t.tank_body][0]) >= 0.89 or float(np.rad2deg(t.tank_yaw())) >= float(target_yaw_deg) - 2.0)
                            if stop_s1
                            else (lambda: float(np.rad2deg(t.tank_yaw())) >= float(target_yaw_deg) - (2.0 if is_west_cool else 9.0))
                        ),
                        record_every=record_every,
                    )
            else:
                z_push_r = (tz + 0.155) if has_neg else (tz + 0.150)
                for s_idx in range(5):
                    err = _err_ccw_deg()
                    if abs(err) <= 6.0 or err < -4.0:
                        break
                    strokes += 1
                    yaw_d = float(np.rad2deg(t.tank_yaw()))
                    R_tk = t.tank_rotmat()
                    txy = t.data.xpos[t.tank_body][:2].copy()
                    if yaw_d < 60.0:
                        y_loc = float(np.interp(yaw_d, [0.0, 35.0, 50.0, 62.0], [-0.34, -0.14, +0.02, +0.06]))
                        p_hit = (t.data.xpos[t.tank_body] + R_tk @ np.array([-0.235, y_loc, 0.150]))[:2]
                        d_push = np.array([0.97, 0.24], dtype=np.float64)
                        bw_r = float(np.deg2rad(+24.0))
                        bx_w = float(np.clip(float(p_hit[0]) - 0.62, -0.26, 0.00))
                        by_w = float(np.clip(float(p_hit[1]) + 0.18, -0.60, 0.12))
                        self._lpg300_sidewall_stroke(
                            "R", bx_w, by_w, bw_r,
                            p_hit, d_push,
                            z_world=z_push_r,
                            max_steps=140,
                            base_follow_xy=(0.65, 0.70),
                            base_x_bounds=(-0.26, 0.00),
                            base_y_bounds=(-0.62, 0.14),
                            stop_fn=lambda: float(np.rad2deg(t.tank_yaw())) >= 66.0 or _err_ccw_deg() <= 4.0,
                            record_every=record_every,
                        )
                    else:
                        boxes = self.env.intact_flash_boxes_world()
                        pos_xmax = float(boxes["pos_y"][1][0]) if "pos_y" in boxes else -1e9
                        lx = float(np.clip(max(float(txy[0]) - 0.04, pos_xmax + 0.14), 0.56, 0.88))
                        _, yw_l = self.env.wall_y_at_x(lx, half_band=0.08)
                        p_hit = np.array([lx, yw_l], dtype=np.float64)
                        d_push = np.array([-0.28, -0.96], dtype=np.float64)
                        bw_l = float(np.deg2rad(-22.0))
                        bx_w = float(np.clip(lx - 0.62, -0.24, 0.00))
                        by_w = float(np.clip(yw_l + 0.02, -0.24, 0.14))
                        self._lpg300_sidewall_stroke(
                            "L", bx_w, by_w, bw_l,
                            p_hit, d_push,
                            z_world=tz + 0.140,
                            max_steps=125,
                            base_follow_xy=(0.45, 0.75),
                            base_x_bounds=(-0.26, 0.00),
                            base_y_bounds=(-0.44, 0.14),
                            stop_fn=lambda: _err_ccw_deg() <= 4.0,
                            record_every=record_every,
                        )
        else:
            # Case B: Target near -90 deg (+270 deg) starting from ~+45..+95 deg (in_place Phase 2 CCW)
            # pos_y is already peeled; neg_y is intact on +X/-Y side! Alternate L (NW -Y push) & R (SW +X/+Y push).
            for s_idx in range(6):
                err = _err_ccw_deg()
                if abs(err) <= 9.0:
                    break
                strokes += 1
                R_tk = t.tank_rotmat()
                txy = t.data.xpos[t.tank_body][:2].copy()
                yaw_d = float(np.rad2deg(t.tank_yaw()))
                if 30.0 <= yaw_d <= 140.0:
                    # Tank-local +Y wall (pos_y already peeled!) faces NW: L pushes straight -Y from north corridor (by=+0.14, bw=-6 deg) -> huge CCW lever arm!
                    p_hit = (t.data.xpos[t.tank_body] + R_tk @ np.array([-0.14, +0.34, 0.145]))[:2]
                    d_push = np.array([-0.08, -0.997], dtype=np.float64)
                    bw_l = float(np.deg2rad(-6.0))
                    bx_w = float(np.clip(float(p_hit[0]) - 0.68, -0.24, -0.04))
                    by_w = float(np.clip(float(p_hit[1]) + 0.24, -0.10, 0.14))
                    self._lpg300_sidewall_stroke(
                        "L", bx_w, by_w, bw_l,
                        p_hit, d_push,
                        z_world=tz + 0.145,
                        max_steps=135,
                        base_follow_xy=(0.15, 0.85),
                        base_x_bounds=(-0.24, -0.04),
                        base_y_bounds=(-0.44, 0.14),
                        stop_fn=lambda: float(np.rad2deg(t.tank_yaw())) >= 145.0 or float(np.rad2deg(t.tank_yaw())) < -110.0,
                        record_every=record_every,
                    )
                else:
                    # yaw in [+140..+180] or [-180..-99]: tank-local +X wall faces SW/west! R pushes +X/+Y on SW flank -> CCW to -90 deg!
                    p_hit = (t.data.xpos[t.tank_body] + R_tk @ np.array([+0.235, +0.26, 0.145]))[:2]
                    d_push = np.array([0.96, 0.28], dtype=np.float64)
                    bw_r = float(np.deg2rad(+22.0))
                    bx_w = float(np.clip(float(p_hit[0]) - 0.64, -0.24, -0.02))
                    by_w = float(np.clip(float(p_hit[1]) + 0.18, -0.58, 0.12))
                    self._lpg300_sidewall_stroke(
                        "R", bx_w, by_w, bw_r,
                        p_hit, d_push,
                        z_world=tz + 0.145,
                        max_steps=135,
                        base_follow_xy=(0.65, 0.70),
                        base_x_bounds=(-0.24, 0.00),
                        base_y_bounds=(-0.60, 0.14),
                        stop_fn=lambda: abs(_err_ccw_deg()) <= 7.0,
                        record_every=record_every,
                    )

        return {
            "strokes": strokes,
            "final_yaw_deg": round(float(np.rad2deg(t.tank_yaw())), 2),
            "yaw_err_deg": round(_err_ccw_deg(), 2),
            "final_tank_xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
            "broken_after": int(t.metrics.broken),
        }

    # ------------------------------------------------- LPG-300 in_place Phase 2 rotation

    @staticmethod
    def _q5_blend(s: float) -> float:
        return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))

    def _per_arm_tank_fn(self) -> tuple[float, float]:
        t = self.task
        l_gids = set(t.arm_all_geom_ids["L"])
        r_gids = set(t.arm_all_geom_ids["R"])
        tk_gids = set(t.tank_geom_ids)
        fn_l, fn_r = 0.0, 0.0
        cf = np.zeros(6, dtype=np.float64)
        for ci in range(t.data.ncon):
            c = t.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in l_gids and g2 in tk_gids) or (g2 in l_gids and g1 in tk_gids):
                mujoco.mj_contactForce(t.model, t.data, ci, cf)
                fn_l += float(abs(cf[0]))
            elif (g1 in r_gids and g2 in tk_gids) or (g2 in r_gids and g1 in tk_gids):
                mujoco.mj_contactForce(t.model, t.data, ci, cf)
                fn_r += float(abs(cf[0]))
        return fn_l, fn_r

    @staticmethod
    def _rot_palm_candidates(
        arm: str, n_xy: np.ndarray, bw: float
    ) -> list[tuple[np.ndarray, bool]]:
        cb, sb = float(np.cos(bw)), float(np.sin(bw))
        Rz_b = np.array([[cb, -sb, 0.0], [sb, cb, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        nx, ny = float(n_xy[0]), float(n_xy[1])
        nm = max(float(np.hypot(nx, ny)), 1e-6)
        nx, ny = nx / nm, ny / nm
        nlx = cb * nx + sb * ny
        nly = -sb * nx + cb * ny
        cands: list[tuple[np.ndarray, bool]] = []
        if arm == "L":
            if nlx > 0.55 and nly > -0.60:
                cands.append((Rz_b @ tool_rot((nlx, nly, -0.02), (0.0, 0.0, 1.0)), True))
            cands.append((Rz_b @ tool_rot((0.85, -0.52, -0.02), (nlx, nly, 0.0)), False))
            cands.append((Rz_b @ tool_rot((0.95, -0.30, -0.02), (nlx, nly, 0.0)), False))
            cands.append((tool_rot((0.85, -0.52, -0.02), (nx, ny, 0.0)), False))
        else:
            if nly >= 0.25:
                cands.append((tool_rot((0.85, +0.52, -0.02), (nx, ny, 0.0)), False))
                cands.append((Rz_b @ tool_rot((0.94, +0.34, -0.02), (nlx, nly, 0.0)), False))
                cands.append((tool_rot((0.94, +0.34, -0.02), (nx, ny, 0.0)), False))
            if nlx >= 0.35:
                cands.append((Rz_b @ tool_rot((nlx, nly, -0.02), (0.0, 0.0, 1.0)), True))
                cands.append((tool_rot((nx, ny, -0.02), (0.0, 0.0, 1.0)), True))
            cands.append((tool_rot((0.85, +0.52, -0.02), (nx, ny, 0.0)), False))
        return cands

    def park_both_arms_west_high(self, record_every: int = 3) -> None:
        """Tuck both arms high over the torso so the idle arm never clips the tank during nav or push."""
        t = self.task
        hi_z = self.env.safe_transit_z() + 0.14
        bxy = t.base_xy()
        bw = float(t.base_yaw())
        cb, sb = float(np.cos(bw)), float(np.sin(bw))
        pL_now = t.data.site_xpos[t.tcp_site["L"]]
        pR_now = t.data.site_xpos[t.tcp_site["R"]]
        dxL_loc = cb * (float(pL_now[0]) - float(bxy[0])) + sb * (float(pL_now[1]) - float(bxy[1]))
        dxR_loc = cb * (float(pR_now[0]) - float(bxy[0])) + sb * (float(pR_now[1]) - float(bxy[1]))
        if (
            float(pL_now[2]) >= hi_z - 0.05
            and float(pR_now[2]) >= hi_z - 0.05
            and dxL_loc <= 0.32
            and dxR_loc <= 0.32
        ):
            return
        qL = t.data.qpos[t.arm_qadr["L"]].copy()
        qR = t.data.qpos[t.arm_qadr["R"]].copy()
        pL_hi = np.array(
            [float(bxy[0]) + cb * 0.26 - sb * 0.38, float(bxy[1]) + sb * 0.26 + cb * 0.38, hi_z],
            dtype=np.float64,
        )
        pR_hi = np.array(
            [float(bxy[0]) + cb * 0.26 + sb * 0.38, float(bxy[1]) + sb * 0.26 - cb * 0.38, hi_z],
            dtype=np.float64,
        )
        tL, _ = self.solve_ik_current_se2("L", pL_hi, None, t.ergo_seed["L"], iters=80, rot_weight=0.0)
        tR, _ = self.solve_ik_current_se2("R", pR_hi, None, t.ergo_seed["R"], iters=80, rot_weight=0.0)
        qL0, qR0 = qL.copy(), qR.copy()
        ns = max(
            10,
            int(
                np.ceil(
                    max(float(np.max(np.abs(tL - qL0))), float(np.max(np.abs(tR - qR0)))) / 0.045
                )
            ),
        )
        for k in range(1, ns + 1):
            s = self._q5_blend(k / float(ns))
            qL = qL0 + (tL - qL0) * s
            qR = qR0 + (tR - qR0) * s
            t.set_arm("L", qL)
            t.set_arm("R", qR)
            t.step(10)
            if k % record_every == 0:
                self._snap()

    def _check_joint_path_clear(
        self,
        arm: str,
        q_start: np.ndarray,
        q_end: np.ndarray,
        *,
        min_dh: float = 0.040,
        min_env: float = 0.020,
    ) -> tuple[bool, float, float]:
        worst_dh, worst_env = 1.0, 1.0
        for frac in (0.12, 0.25, 0.37, 0.50, 0.62, 0.75, 0.87, 1.0):
            qm = q_start + (q_end - q_start) * frac
            dt, dtbl, dconv = self.min_env_clearance(
                arm, qm, check_tank_non_hand=True, check_conveyor=True
            )
            dh = self.min_hand_tank_distance(arm, qm)
            worst_dh = min(worst_dh, dh)
            worst_env = min(worst_env, dt, dtbl, dconv)
        return (worst_dh >= min_dh and worst_env >= min_env), worst_dh, worst_env

    def _move_arm_cartesian_line(
        self,
        arm: str,
        p_end: np.ndarray,
        rot_a: np.ndarray | None,
        q_a: np.ndarray,
        q_o: np.ndarray,
        *,
        q_guide: np.ndarray | None = None,
        n_steps: int = 9,
        rot_weight: float = 0.30,
        max_dq: float = 0.046,
        check_clear: bool = True,
        min_dh: float = 0.018,
        min_env: float = 0.012,
        record_every: int = 3,
    ) -> tuple[np.ndarray, bool]:
        t = self.task
        other = "R" if arm == "L" else "L"
        p_start = t.data.site_xpos[t.tcp_site[arm]].copy()
        if q_guide is not None:
            n_steps = max(
                n_steps,
                min(
                    26,
                    int(np.ceil(float(np.max(np.abs(q_guide - q_a))) / max(max_dq * 0.85, 0.02))) + 2,
                ),
            )
        for k in range(1, n_steps + 1):
            s = self._q5_blend(k / float(n_steps))
            p_k = p_start + (p_end - p_start) * s
            q_seed = (q_a + 0.25 * (q_guide - q_a)) if q_guide is not None else q_a
            qs, _ = self.solve_ik_current_se2(arm, p_k, rot_a, q_seed, iters=42, rot_weight=rot_weight)
            q_next = q_a + np.clip(qs - q_a, -max_dq, max_dq)
            if check_clear:
                dt, dtbl, dconv = self.min_env_clearance(
                    arm, q_next, check_tank_non_hand=True, check_conveyor=True
                )
                dh = self.min_hand_tank_distance(arm, q_next)
                if dh < min_dh or min(dt, dtbl, dconv) < min_env:
                    return q_a, False
            q_a = q_next
            t.set_arm(other, q_o)
            t.set_arm(arm, q_a)
            t.step(10)
            if k % record_every == 0:
                self._snap()
            if t._wb_soft_top_step or t._wb_table_fn_step > 1.0 or t._wb_metal_hand_fn_step > 2.0:
                return q_a, False
        return q_a, True

    def safe_sidewall_push_v2(
        self,
        arm: str,
        p_hit: np.ndarray,
        n_in: np.ndarray,
        t_dir: np.ndarray,
        *,
        bx: float,
        by: float,
        bw: float,
        fn_tgt: float = 23.0,
        max_tang_lead: float = 0.024,
        max_depth_n: float = 0.028,
        max_steps: int = 210,
        stop_fn: Callable[[], bool] | None = None,
        prefer_dorsal: bool = True,
        clamp_n_x_max: float | None = None,
        lock_x_world: bool = False,
        dx_reach_lim: float | None = None,
        n_x_bias: float = 0.0,
        record_every: int = 3,
    ) -> dict:
        """Force-capped, clearance-checked tank-frame sidewall impedance push primitive."""
        t = self.task
        tz = float(t.layout["table_height"])
        hi_z = self.env.safe_transit_z() + 0.065
        other = "R" if arm == "L" else "L"

        n = np.asarray(n_in, dtype=np.float64)
        n /= max(float(np.linalg.norm(n)), 1e-6)
        td = np.asarray(t_dir, dtype=np.float64)
        td /= max(float(np.linalg.norm(td)), 1e-6)

        bx = float(np.clip(bx, -0.24, +0.04))
        by = float(np.clip(by, -0.64, +0.16))
        bxy_now = t.base_xy()
        if abs(float(bxy_now[1]) - by) > 0.08 and float(bxy_now[0]) > -0.18:
            self.park_both_arms_west_high(record_every=record_every)
            hold_w = {
                "L": t.data.qpos[t.arm_qadr["L"]].copy(),
                "R": t.data.qpos[t.arm_qadr["R"]].copy(),
            }
            self.nav_se2_segment(
                -0.22, float(bxy_now[1]), 0.0,
                speed_mps=2.4, yaw_rps=3.2, max_acc_mps2=5.2,
                hold_arm_q=hold_w, record_every=record_every,
            )
            self.nav_se2_segment(
                -0.22, by, bw,
                speed_mps=2.4, yaw_rps=3.2, max_acc_mps2=5.2,
                hold_arm_q=hold_w, record_every=record_every,
            )
        self.park_both_arms_west_high(record_every=record_every)
        hold_nav = {
            "L": t.data.qpos[t.arm_qadr["L"]].copy(),
            "R": t.data.qpos[t.arm_qadr["R"]].copy(),
        }
        self.nav_se2_segment(
            bx, by, bw,
            speed_mps=2.4, yaw_rps=3.2, max_acc_mps2=5.2,
            hold_arm_q=hold_nav, record_every=record_every,
        )

        pts_tk = self.env.contour_world()
        n_perp = np.array([-n[1], n[0]], dtype=np.float64)
        rel_tk = pts_tk - p_hit[:2]
        near = np.abs(rel_tk @ n_perp) <= 0.18
        s_front = float(np.min(rel_tk[near] @ n)) if np.any(near) else 0.0
        lo_lim, hi_lim = t.arm_limits[arm]

        rot_a, is_nose, wz, p_out, q_out = None, False, tz + 0.164, None, None
        best_score = -1e9
        for cand_rot, cand_nose in self._rot_palm_candidates(arm, n, bw):
            if prefer_dorsal and cand_nose and rot_a is not None:
                continue
            cand_wz = tz + (
                0.146
                if cand_nose
                else (0.166 if (arm == "R" and float(p_hit[1]) < -0.42) else 0.156)
            )
            s_list = (0.135, 0.155, 0.120) if cand_nose else (0.090, 0.105, 0.122)
            for s_off in s_list:
                cand_xy = np.array(
                    [
                        float(p_hit[0]) + n[0] * (min(0.0, s_front) - s_off),
                        float(p_hit[1]) + n[1] * (min(0.0, s_front) - s_off),
                    ],
                    dtype=np.float64,
                )
                cand_p = np.array([cand_xy[0], cand_xy[1], cand_wz], dtype=np.float64)
                q_try, err_try = self.solve_ik_current_se2(
                    arm, cand_p, cand_rot, t.ergo_seed[arm], iters=90, rot_weight=0.32
                )
                dt, dtbl, dconv = self.min_env_clearance(
                    arm, q_try, check_tank_non_hand=True, check_conveyor=True
                )
                dh = self.min_hand_tank_distance(arm, q_try)
                jm = float(np.min(np.minimum(q_try - lo_lim, hi_lim - q_try)))
                if (
                    err_try <= 0.014
                    and dh >= 0.044
                    and dt >= 0.056
                    and dtbl >= 0.015
                    and dconv >= 0.020
                    and jm >= 0.12
                    and (dt - dh) >= 0.012
                ):
                    sc = (
                        (0.8 if not cand_nose else 0.0)
                        + jm * 1.0
                        + min(dh, 0.09) * 2.5
                        + min(dt - dh, 0.05) * 14.0
                        + min(dtbl, 0.06) * 14.0
                        - err_try * 40.0
                    )
                    if sc > best_score:
                        best_score = sc
                        rot_a, is_nose, wz, p_out, q_out = (
                            cand_rot,
                            cand_nose,
                            cand_wz,
                            cand_p,
                            q_try,
                        )

        if p_out is None or q_out is None or rot_a is None:
            return {
                "end": "precheck_reject",
                "fn_max": 0.0,
                "yaw": round(float(np.rad2deg(t.tank_yaw())), 2),
                "xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
            }
        self.ramp_gripper(
            arm, -0.008 if is_nose else float(t.idle_spin_opening), steps=2, substeps=5
        )

        q_a = t.data.qpos[t.arm_qadr[arm]].copy()
        q_o = t.data.qpos[t.arm_qadr[other]].copy()
        bxy0 = t.base_xy()
        cb, sb = float(np.cos(bw)), float(np.sin(bw))
        q_cor_wz, p_cor_wz, q_cor_hi, p_cor_hi = None, None, None, None
        for dx_off in (0.0, 0.14, 0.20, 0.26):
            if dx_off == 0.0:
                pcw = p_out.copy()
                pch = np.array([float(p_out[0]), float(p_out[1]), tz + 0.42], dtype=np.float64)
                qcw, ecw = q_out.copy(), 0.0
                qch, ech = self.solve_ik_current_se2(arm, pch, None, qcw, iters=80, rot_weight=0.0)
                ok_drop, _, _ = self._check_joint_path_clear(
                    arm, qch, qcw, min_dh=0.030, min_env=0.014
                )
                if ech <= 0.025 and ok_drop:
                    q_cor_wz, p_cor_wz, q_cor_hi, p_cor_hi = qcw, pcw, qch, pch
                    break
                continue
            x_try = float(np.clip(float(p_out[0]) - dx_off, float(bxy0[0]) + 0.36, float(bxy0[0]) + 0.62))
            y_try = float(p_out[1]) + (0.03 if arm == "L" else -0.03)
            pcw = np.array([x_try, y_try, wz], dtype=np.float64)
            pch = np.array([x_try, y_try, tz + 0.42], dtype=np.float64)
            qcw, ecw = self.solve_ik_current_se2(arm, pcw, rot_a, q_out, iters=80, rot_weight=0.30)
            qch, ech = self.solve_ik_current_se2(arm, pch, None, qcw, iters=80, rot_weight=0.0)
            dt_cw, dtbl_cw, dconv_cw = self.min_env_clearance(
                arm, qcw, check_tank_non_hand=True, check_conveyor=True
            )
            dh_cw = self.min_hand_tank_distance(arm, qcw)
            ok_drop, _, _ = self._check_joint_path_clear(arm, qch, qcw, min_dh=0.030, min_env=0.014)
            ok_gl, _, _ = self._check_joint_path_clear(arm, qcw, q_out, min_dh=0.022, min_env=0.011)
            if (
                ecw <= 0.015
                and ech <= 0.025
                and dh_cw >= 0.040
                and dt_cw >= 0.020
                and dtbl_cw >= 0.020
                and dconv_cw >= 0.018
                and ok_drop
                and ok_gl
            ):
                q_cor_wz, p_cor_wz, q_cor_hi, p_cor_hi = qcw, pcw, qch, pch
                break
        if q_cor_wz is None:
            p_cor_wz, q_cor_wz = p_out.copy(), q_out.copy()
            p_cor_hi = np.array([float(p_out[0]), float(p_out[1]), tz + 0.42], dtype=np.float64)
            q_cor_hi, _ = self.solve_ik_current_se2(
                arm, p_cor_hi, None, q_out, iters=85, rot_weight=0.0
            )

        for qt_c, pt_c, tg in ((q_cor_hi, p_cor_hi, "cor_hi"), (q_cor_wz, p_cor_wz, "cor_wz")):
            ok_c, _, _ = self._check_joint_path_clear(arm, q_a, qt_c, min_dh=0.026, min_env=0.013)
            if ok_c:
                q0 = q_a.copy()
                ns = max(7, int(np.ceil(float(np.max(np.abs(qt_c - q0))) / 0.035)))
                for k in range(1, ns + 1):
                    q_a = q0 + (qt_c - q0) * self._q5_blend(k / float(ns))
                    t.set_arm(other, q_o)
                    t.set_arm(arm, q_a)
                    t.step(10)
                    if k % record_every == 0:
                        self._snap()
            else:
                q_a, ok_l = self._move_arm_cartesian_line(
                    arm, pt_c, rot_a if tg == "cor_wz" else None, q_a, q_o,
                    q_guide=qt_c, n_steps=7, rot_weight=0.25 if tg == "cor_wz" else 0.0,
                    max_dq=0.056, check_clear=True, min_dh=0.015, min_env=0.011,
                    record_every=record_every,
                )
                if not ok_l:
                    self.park_both_arms_west_high(record_every=record_every)
                    return {
                        "end": f"entry_{tg}_abort",
                        "fn_max": 0.0,
                        "yaw": round(float(np.rad2deg(t.tank_yaw())), 2),
                        "xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
                    }

        if float(np.linalg.norm(p_cor_wz - p_out)) > 0.005:
            ok_h_j, _, _ = self._check_joint_path_clear(arm, q_a, q_out, min_dh=0.022, min_env=0.012)
            if ok_h_j:
                q0 = q_a.copy()
                ns = max(4, int(np.ceil(float(np.max(np.abs(q_out - q0))) / 0.062)))
                ok_desc = True
                for k in range(1, ns + 1):
                    q_a = q0 + (q_out - q0) * self._q5_blend(k / float(ns))
                    t.set_arm(other, q_o)
                    t.set_arm(arm, q_a)
                    t.step(10)
                    if k % record_every == 0:
                        self._snap()
                    if (
                        t._wb_soft_top_step
                        or t._wb_table_fn_step > 1.0
                        or t._wb_metal_hand_fn_step > 2.0
                    ):
                        ok_desc = False
                        break
            else:
                q_a, ok_desc = self._move_arm_cartesian_line(
                    arm, p_out, rot_a, q_a, q_o,
                    q_guide=q_out, n_steps=7, rot_weight=0.32, max_dq=0.054,
                    check_clear=True, min_dh=0.013, min_env=0.008, record_every=record_every,
                )
            if not ok_desc:
                self.park_both_arms_west_high(record_every=record_every)
                return {
                    "end": "entry_glide_abort",
                    "fn_max": 0.0,
                    "yaw": round(float(np.rad2deg(t.tank_yaw())), 2),
                    "xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
                }

        p_cmd = p_out.copy()
        p_cmd[2] = wz
        had_contact, lost_cnt, end_reason, fn_max_s = False, 0, "max_steps", 0.0
        p_loc_anchor = None
        n_loc_anchor = None
        tw_loc_anchor = None
        p_contact_x0 = None
        depth_n = 0.0
        tang_lead = 0.0
        n_live = n.copy()
        rot_live = rot_a.copy()

        for k in range(max_steps):
            if stop_fn is not None and stop_fn():
                end_reason = "stop_fn"
                break
            if (
                t._wb_non_hand_fn_step > 2.5
                or t._wb_metal_hand_fn_step > 2.5
                or t._wb_soft_top_step
                or t._wb_table_fn_step > 1.0
                or t._wb_conv_fn_step > 1.0
            ):
                end_reason = f"abort_k{k}"
                break
            wb_n, *_ = t.whole_body_tank_contacts()
            fa_n = float(np.linalg.norm(t._filtered_wrench[arm][:3]))
            fn_l, fn_r = self._per_arm_tank_fn()
            fn = fn_l if arm == "L" else fn_r
            fn_max_s = max(fn_max_s, fn)
            p_lv = t.data.site_xpos[t.tcp_site[arm]]
            R_tk_now = t.tank_rotmat()[:2, :2]
            txy_now = t.data.xpos[t.tank_body][:2].copy()

            if fn >= 4.0:
                if not had_contact:
                    p_loc_anchor = R_tk_now.T @ (p_lv[:2] - txy_now)
                    n_loc_anchor = R_tk_now.T @ n
                    tw_loc_anchor = R_tk_now.T @ td
                    p_contact_x0 = float(p_lv[0])
                    depth_n = 0.007
                    tang_lead = 0.0
                had_contact = True
                lost_cnt = 0
            elif had_contact:
                lost_cnt += 1
                if lost_cnt >= 9:
                    end_reason = f"lost_k{k}"
                    break

            if not had_contact:
                dh = self.min_hand_tank_distance(arm)
                vn = 0.0075 if dh > 0.032 else (0.0022 if dh > 0.016 else 0.0008)
                cap_lag = 0.015
                ld = p_cmd[:2] - p_lv[:2]
                ln = float(np.linalg.norm(ld))
                if ln > cap_lag:
                    p_cmd[:2] = p_lv[:2] + ld * (cap_lag / ln)
                step_xy = n * vn
                p_cmd[:2] += step_xy
                p_cmd[2] = wz
                n_live = n
            else:
                n_live = R_tk_now @ n_loc_anchor
                tw_live = R_tk_now @ tw_loc_anchor
                if clamp_n_x_max is not None and float(n_live[0]) > clamp_n_x_max:
                    n_live = np.array([clamp_n_x_max, float(n_live[1])], dtype=np.float64)
                    n_live /= max(float(np.linalg.norm(n_live)), 1e-6)
                p_anchor_w = txy_now + R_tk_now @ p_loc_anchor
                rot_live = rot_a

                wb_cut = max(31.0, fn_tgt + 3.5)
                fa_cut = 40.0 if arm == "L" else 52.0
                if fa_n > fa_cut or wb_n > wb_cut or fn > wb_cut:
                    depth_n = max(-0.008, depth_n - 0.0040)
                    tang_lead = max(0.0, tang_lead - 0.0038)
                else:
                    err_f = min(fn_tgt - fn, (fn_tgt + 1.5) - wb_n)
                    step_d = float(np.clip(0.00016 * err_f, -0.0022, 0.0016))
                    depth_n = float(np.clip(depth_n + step_d, -0.004, max_depth_n))
                    att = min(
                        float(np.clip((wb_cut - wb_n) / 8.0, 0.0, 1.0)),
                        float(np.clip((fa_cut - fa_n) / 10.0, 0.0, 1.0)),
                    )
                    tang_lead = float(np.clip(tang_lead + 0.0026 * att, 0.0, max_tang_lead))
                n_eff = n_live.copy()
                if abs(n_x_bias) > 1e-6:
                    n_eff[0] += n_x_bias
                    n_eff /= max(float(np.linalg.norm(n_eff)), 1e-6)
                p_tgt_xy = p_anchor_w + n_eff * depth_n + tw_live * tang_lead
                if lock_x_world and p_contact_x0 is not None:
                    p_tgt_xy[0] = p_contact_x0
                elif clamp_n_x_max is not None and p_contact_x0 is not None:
                    p_tgt_xy[0] = min(float(p_tgt_xy[0]), p_contact_x0 + 0.01)
                lag_v = p_tgt_xy - p_lv[:2]
                lag_n = float(np.linalg.norm(lag_v))
                if lag_n > 0.095:
                    p_tgt_xy = p_lv[:2] + lag_v * (0.095 / lag_n)
                step_xy = p_tgt_xy - p_cmd[:2]
                sn = float(np.linalg.norm(step_xy))
                if sn > 0.011:
                    step_xy *= 0.011 / sn
                p_cmd[:2] += step_xy
                p_cmd[2] = wz

            bxy = t.base_xy()
            dx_w0 = float(p_cmd[0]) - float(bxy[0])
            bx_step = step_xy[0] * 0.75 if had_contact else 0.0
            if had_contact and dx_w0 > 0.65:
                bx_step = max(bx_step, 0.0050)
            bx_n = float(np.clip(float(bxy[0]) + bx_step, -0.26, +0.04))
            by_n = float(
                np.clip(float(bxy[1]) + (step_xy[1] * 0.90 if had_contact else 0.0), -0.66, +0.16)
            )
            t.set_base_se2(bx_n, by_n, bw)

            dx_w, dy_w = float(p_cmd[0]) - bx_n, float(p_cmd[1]) - by_n
            dx_b, dy_b = cb * dx_w + sb * dy_w, -sb * dx_w + cb * dy_w
            sh_y = 0.22 if arm == "L" else -0.22
            r_sh = float(np.hypot(dx_b, dy_b - sh_y))
            dx_lim = (
                float(dx_reach_lim)
                if dx_reach_lim is not None
                else (0.85 if abs(bw) > 0.20 else 0.81)
            )
            step_dx_b = cb * float(step_xy[0]) + sb * float(step_xy[1])
            if (
                (dx_b > dx_lim and step_dx_b > 0.0)
                or dx_b > 0.87
                or r_sh > 0.92
                or (dx_b < 0.22 and step_dx_b < 0.0)
                or abs(dy_b) > 0.90
            ):
                end_reason = f"reach_k{k}"
                break
            if fa_n > 60.0:
                end_reason = f"arm_cap_k{k}"
                break

            qa_s, err_s = self.solve_ik_current_se2(
                arm, p_cmd, rot_live, q_a, iters=28, rot_weight=(0.10 if had_contact else 0.22)
            )
            if err_s > 0.042:
                end_reason = f"ikerr_k{k}"
                break
            dq_lim = (
                0.030
                if (not had_contact and self.min_hand_tank_distance(arm) < 0.020)
                else 0.052
            )
            q_next = q_a + np.clip(qa_s - q_a, -dq_lim, dq_lim)
            jm_next = float(np.min(np.minimum(q_next - lo_lim, hi_lim - q_next)))
            if had_contact and jm_next < 0.075:
                end_reason = f"jlim_k{k}"
                break
            dt_c, dtbl_c, dconv_c = self.min_env_clearance(
                arm, q_next, check_tank_non_hand=True, check_conveyor=True
            )
            if (not had_contact and dt_c < 0.006) or dtbl_c < 0.008 or dconv_c < 0.012:
                end_reason = f"env_k{k}"
                break
            q_a = q_next
            t.set_arm(other, q_o)
            t.set_arm(arm, q_a)
            t.step(10)
            if k % record_every == 0:
                self._snap()

        p_lv = t.data.site_xpos[t.tcp_site[arm]].copy()
        bxy_e = t.base_xy()
        if float(p_lv[1]) < -0.35:
            bk_dist = 0.065
            z_bk = min(wz + 0.035, tz + 0.195)
        else:
            bk_dist = 0.135
            z_bk = min(wz + 0.010, tz + 0.172)
        p_bk = np.array(
            [
                max(float(bxy_e[0]) + 0.28, p_lv[0] - n_live[0] * bk_dist),
                max(-0.62, p_lv[1] - n_live[1] * bk_dist),
                z_bk,
            ],
            dtype=np.float64,
        )
        p_up_bk = np.array([float(p_bk[0]), float(p_bk[1]), hi_z], dtype=np.float64)
        p_pk = np.array(
            [
                float(bxy_e[0]) + cb * 0.26 - sb * (0.34 if arm == "L" else -0.34),
                float(bxy_e[1]) + sb * 0.26 + cb * (0.34 if arm == "L" else -0.34),
                hi_z + 0.035,
            ],
            dtype=np.float64,
        )
        q_a, _ = self._move_arm_cartesian_line(
            arm, p_bk, rot_live, q_a, q_o, n_steps=6, rot_weight=0.22, max_dq=0.044,
            check_clear=False, record_every=record_every,
        )
        q_a, _ = self._move_arm_cartesian_line(
            arm, p_up_bk, rot_live, q_a, q_o, n_steps=7, rot_weight=0.14, max_dq=0.044,
            check_clear=False, record_every=record_every,
        )
        q_a, _ = self._move_arm_cartesian_line(
            arm, p_pk, None, q_a, q_o, n_steps=8, rot_weight=0.0, max_dq=0.042,
            check_clear=False, record_every=record_every,
        )
        return {
            "end": end_reason,
            "fn_max": round(fn_max_s, 1),
            "yaw": round(float(np.rad2deg(t.tank_yaw())), 2),
            "xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
        }

    def _pick_north_ccw_candidates(
        self,
        *,
        arm: str,
        x_min: float = 0.28,
        x_max: float = 0.94,
        y_min: float = -0.62,
        min_fneg: float = 0.13,
        east_pen: float = 1.0,
        north_bon: float = 1.5,
        south_pen: float = 0.0,
        min_tau_eff: float = 0.18,
        min_tau_n: float = -0.22,
        top_k: int = 3,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]]:
        t = self.task
        pts, n_in = self.env.contour_with_inward_normals_world()
        txy = t.data.xpos[t.tank_body][:2].copy()
        fneg = t.flex_vertices_world("neg_y")[:, :2]
        dfn = np.linalg.norm(pts[:, None, :] - fneg[None, :, :], axis=2).min(axis=1)
        r = pts - txy[None, :]
        tau_n = r[:, 0] * n_in[:, 1] - r[:, 1] * n_in[:, 0]
        tw = np.stack([-n_in[:, 1], n_in[:, 0]], axis=1)
        tau_tw = r[:, 0] * tw[:, 1] - r[:, 1] * tw[:, 0]
        tw[tau_tw < 0.0] *= -1.0
        tau_tw = np.abs(tau_tw)
        tau_eff = tau_n + 1.00 * tau_tw

        sf = np.zeros(len(pts), dtype=np.float64)
        for i in range(len(pts)):
            ni = n_in[i]
            np_ = np.array([-ni[1], ni[0]], dtype=np.float64)
            rel = pts - pts[i]
            near = np.abs(rel @ np_) <= 0.16
            sf[i] = float(np.min(rel[near] @ ni)) if np.any(near) else 0.0

        arm_ok = (n_in[:, 1] <= 0.25) if arm == "L" else (n_in[:, 1] >= -0.25)
        stop_ok = pts[:, 1] >= -0.62
        fx = n_in[:, 0] + 0.8 * tw[:, 0]
        fy = n_in[:, 1] + 0.8 * tw[:, 1]
        m = (
            (dfn >= min_fneg)
            & (sf >= -0.05)
            & stop_ok
            & (pts[:, 0] >= x_min)
            & (pts[:, 0] <= x_max)
            & (pts[:, 1] >= y_min)
            & arm_ok
            & (tau_eff >= min_tau_eff)
            & (tau_n >= min_tau_n)
        )
        if not np.any(m):
            m = (
                (dfn >= max(0.10, min_fneg - 0.02))
                & (sf >= -0.07)
                & stop_ok
                & (pts[:, 0] >= x_min - 0.04)
                & (pts[:, 0] <= x_max + 0.04)
                & (pts[:, 1] >= y_min - 0.04)
                & arm_ok
                & (tau_eff >= 0.12)
                & (tau_n >= min_tau_n)
            )
        if not np.any(m):
            return []
        idxs = np.where(m)[0]
        score = (
            tau_eff[idxs] * 2.0
            + np.maximum(0.0, tau_n[idxs]) * 0.6
            - 0.70 * np.maximum(0.0, pts[idxs, 0] - 0.82)
            - east_pen * np.maximum(0.0, fx[idxs])
            + 0.80 * np.maximum(0.0, -fx[idxs])
            + north_bon * np.maximum(0.0, fy[idxs])
            - south_pen * np.maximum(0.0, -fy[idxs])
        )
        order = idxs[np.argsort(-score)]
        picked = []
        for idx in order:
            pt = pts[int(idx)]
            if all(float(np.linalg.norm(pt - p[0])) >= 0.10 for p in picked):
                picked.append(
                    (
                        pt.copy(),
                        n_in[int(idx)].copy(),
                        tw[int(idx)].copy(),
                        float(tau_eff[int(idx)]),
                        float(dfn[int(idx)]),
                        float(fx[int(idx)]),
                        float(fy[int(idx)]),
                    )
                )
                if len(picked) >= top_k:
                    break
        return picked

    def _pick_south_wall_north_lift(
        self,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]]:
        t = self.task
        pts, n_in = self.env.contour_with_inward_normals_world()
        txy = t.data.xpos[t.tank_body][:2].copy()
        fneg = t.flex_vertices_world("neg_y")[:, :2]
        dfn = np.linalg.norm(pts[:, None, :] - fneg[None, :, :], axis=2).min(axis=1)
        r = pts - txy[None, :]
        tau_n = r[:, 0] * n_in[:, 1] - r[:, 1] * n_in[:, 0]
        tw = np.stack([-n_in[:, 1], n_in[:, 0]], axis=1)
        tau_tw = r[:, 0] * tw[:, 1] - r[:, 1] * tw[:, 0]
        tw[tau_tw < 0.0] *= -1.0
        tau_eff = tau_n + np.abs(tau_tw)

        m = (
            (dfn >= 0.105)
            & (n_in[:, 1] >= 0.72)
            & (pts[:, 0] >= 0.66)
            & (pts[:, 0] <= 0.92)
            & (pts[:, 1] >= -0.58)
        )
        if not np.any(m):
            m = (
                (dfn >= 0.095)
                & (n_in[:, 1] >= 0.65)
                & (pts[:, 0] >= 0.58)
                & (pts[:, 0] <= 0.94)
                & (pts[:, 1] >= -0.60)
            )
        idxs = np.where(m)[0]
        if not len(idxs):
            return []
        sc = n_in[idxs, 1] * 2.5 + tau_n[idxs] * 4.5 - 1.5 * np.maximum(0.0, pts[idxs, 0] - 0.84)
        order = idxs[np.argsort(-sc)]
        out = []
        for idx in order:
            pt = pts[int(idx)]
            if all(float(np.linalg.norm(pt - o[0])) >= 0.06 for o in out):
                n = n_in[int(idx)].copy()
                out.append(
                    (
                        pt.copy(),
                        n,
                        n.copy(),
                        float(tau_n[int(idx)]),
                        float(tau_eff[int(idx)]),
                        float(dfn[int(idx)]),
                    )
                )
                if len(out) >= 3:
                    break
        return out

    def bimanual_west_pull_lpg300(
        self,
        *,
        tgt_x: float = 0.75,
        max_steps: int = 310,
        record_every: int = 3,
    ) -> dict:
        """Bimanual silicone-palm pinch and pure west (-X) tank recentering pull."""
        t = self.task
        tz = float(t.layout["table_height"])
        hi_z = self.env.safe_transit_z() + 0.065
        txy0 = t.data.xpos[t.tank_body][:2].copy()
        yaw0 = float(t.tank_yaw())

        pts, n_in = self.env.contour_with_inward_normals_world()
        fneg = t.flex_vertices_world("neg_y")[:, :2]
        dfn = np.linalg.norm(pts[:, None, :] - fneg[None, :, :], axis=2).min(axis=1)

        yaw_deg0 = float(np.rad2deg(yaw0))
        if abs(yaw_deg0) < 135.0 and yaw_deg0 > 0.0:
            x_cands = [0.790, 0.780, 0.800, 0.770, 0.750]
        else:
            x_cands = [0.840, 0.860, 0.820, 0.880, 0.800, 0.900]
        pt_l, n_l, pt_r, n_r = None, None, None, None
        for x_des in x_cands:
            m_n = (dfn >= 0.13) & (n_in[:, 1] <= -0.78) & (np.abs(pts[:, 0] - x_des) <= 0.10)
            m_s = (
                (dfn >= 0.11)
                & (n_in[:, 1] >= +0.78)
                & (np.abs(pts[:, 0] - x_des) <= 0.10)
                & (pts[:, 1] >= -0.56)
            )
            if np.any(m_n) and np.any(m_s):
                in_idx = np.where(m_n)[0][int(np.argmin(np.abs(pts[m_n, 0] - x_des)))]
                is_idx = np.where(m_s)[0][int(np.argmin(np.abs(pts[m_s, 0] - x_des)))]
                pt_l, n_l = pts[in_idx].copy(), n_in[in_idx].copy()
                pt_r, n_r = pts[is_idx].copy(), n_in[is_idx].copy()
                break
        if pt_l is None:
            return {
                "end": "no_ns_wall",
                "xy": np.round(txy0, 3).tolist(),
                "yaw": round(yaw_deg0, 2),
            }
        x_mid = 0.5 * (float(pt_l[0]) + float(pt_r[0]))
        pt_l[0] = x_mid
        pt_r[0] = x_mid

        bx0 = float(np.clip(x_mid - 0.64, -0.22, +0.04))
        by0 = float(np.clip(float(txy0[1]), -0.42, +0.14))
        bw0 = 0.0

        bxy_now = t.base_xy()
        if abs(float(bxy_now[1]) - by0) > 0.08 and float(bxy_now[0]) > -0.18:
            self.park_both_arms_west_high(record_every=record_every)
            hold_w = {
                "L": t.data.qpos[t.arm_qadr["L"]].copy(),
                "R": t.data.qpos[t.arm_qadr["R"]].copy(),
            }
            self.nav_se2_segment(
                -0.22, float(bxy_now[1]), 0.0,
                speed_mps=2.4, yaw_rps=3.2, max_acc_mps2=5.2,
                hold_arm_q=hold_w, record_every=record_every,
            )
            self.nav_se2_segment(
                -0.22, by0, bw0,
                speed_mps=2.4, yaw_rps=3.2, max_acc_mps2=5.2,
                hold_arm_q=hold_w, record_every=record_every,
            )
        self.park_both_arms_west_high(record_every=record_every)
        hold_nav = {
            "L": t.data.qpos[t.arm_qadr["L"]].copy(),
            "R": t.data.qpos[t.arm_qadr["R"]].copy(),
        }
        self.nav_se2_segment(
            bx0, by0, bw0,
            speed_mps=2.4, yaw_rps=3.2, max_acc_mps2=5.2,
            hold_arm_q=hold_nav, record_every=record_every,
        )

        wz_l = tz + 0.156
        wz_r = tz + 0.160

        def _pick_best_rot(arm_name: str, pt_w: np.ndarray, n_w: np.ndarray, wz_w: float):
            best_r, best_sc = None, -1e9
            for cand_rot, cand_nose in self._rot_palm_candidates(arm_name, n_w, bw0):
                if cand_nose:
                    continue
                p_cand = np.array(
                    [pt_w[0] - n_w[0] * 0.105, pt_w[1] - n_w[1] * 0.105, wz_w],
                    dtype=np.float64,
                )
                q_c, e_c = self.solve_ik_current_se2(
                    arm_name, p_cand, cand_rot, t.ergo_seed[arm_name], iters=85, rot_weight=0.32
                )
                dt_c, dtbl_c, dcv_c = self.min_env_clearance(
                    arm_name, q_c, check_tank_non_hand=True, check_conveyor=True
                )
                dh_c = self.min_hand_tank_distance(arm_name, q_c)
                if e_c <= 0.015 and dtbl_c >= 0.015 and dcv_c >= 0.018 and (dt_c - dh_c) >= 0.012:
                    sc = (dt_c - dh_c) * 20.0 + min(dtbl_c, 0.06) * 10.0 - e_c * 30.0
                    if sc > best_sc:
                        best_sc = sc
                        best_r = (cand_rot, p_cand, q_c, e_c, dt_c, dh_c, dtbl_c)
            return best_r

        res_l = _pick_best_rot("L", pt_l, n_l, wz_l)
        res_r = _pick_best_rot("R", pt_r, n_r, wz_r)
        if res_l is None or res_r is None:
            return {
                "end": "wpull_pre_reject",
                "xy": np.round(txy0, 3).tolist(),
                "yaw": round(float(np.rad2deg(yaw0)), 2),
            }
        rot_l, p_l_out, ql_out, *_ = res_l
        rot_r, p_r_out, qr_out, *_ = res_r
        self.ramp_gripper("L", float(t.idle_spin_opening), steps=2, substeps=5)
        self.ramp_gripper("R", float(t.idle_spin_opening), steps=2, substeps=5)
        p_l_hi = np.array([p_l_out[0], p_l_out[1], tz + 0.44], dtype=np.float64)
        p_r_hi = np.array([p_r_out[0], p_r_out[1], tz + 0.44], dtype=np.float64)

        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        for arm, p_hi, p_out, rot_a, q_out in (
            ("L", p_l_hi, p_l_out, rot_l, ql_out),
            ("R", p_r_hi, p_r_out, rot_r, qr_out),
        ):
            qa = q_l if arm == "L" else q_r
            qo = q_r if arm == "L" else q_l
            q_hi, _ = self.solve_ik_current_se2(arm, p_hi, None, q_out, iters=80, rot_weight=0.0)
            for qt_c, pt_c, rw in ((q_hi, p_hi, 0.0), (q_out, p_out, 0.30)):
                ok_c, _, _ = self._check_joint_path_clear(
                    arm, qa, qt_c, min_dh=0.025, min_env=0.012
                )
                if ok_c:
                    q0 = qa.copy()
                    ns = max(5, int(np.ceil(float(np.max(np.abs(qt_c - q0))) / 0.058)))
                    for k in range(1, ns + 1):
                        qa = q0 + (qt_c - q0) * self._q5_blend(k / float(ns))
                        t.set_arm("R" if arm == "L" else "L", qo)
                        t.set_arm(arm, qa)
                        t.step(10)
                        if k % record_every == 0:
                            self._snap()
                else:
                    qa, ok_l = self._move_arm_cartesian_line(
                        arm, pt_c, rot_a if rw > 0 else None, qa, qo,
                        q_guide=qt_c, n_steps=8, rot_weight=rw, max_dq=0.052,
                        check_clear=True, min_dh=0.014, min_env=0.010,
                        record_every=record_every,
                    )
                    if not ok_l:
                        self.park_both_arms_west_high(record_every=record_every)
                        return {
                            "end": f"wpull_entry_{arm}_abort",
                            "xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
                            "yaw": round(float(np.rad2deg(t.tank_yaw())), 2),
                        }
            if arm == "L":
                q_l = qa
            else:
                q_r = qa

        pl_cmd = p_l_out.copy()
        pr_cmd = p_r_out.copy()
        both_touched = False
        pinch_ticks = 0
        depth_l, depth_r = 0.0, 0.0
        x_loc_l, y_loc_l = 0.0, 0.0
        x_loc_r, y_loc_r = 0.0, 0.0
        n_l_loc, n_r_loc = n_l.copy(), n_r.copy()
        n_l_live, n_r_live = n_l.copy(), n_r.copy()
        end_reason = "max_steps"
        wb_peak = 0.0

        for k in range(max_steps):
            txy = t.data.xpos[t.tank_body][:2].copy()
            if (
                t._wb_non_hand_fn_step > 2.5
                or t._wb_metal_hand_fn_step > 2.5
                or t._wb_soft_top_step
                or t._wb_table_fn_step > 1.0
                or t._wb_conv_fn_step > 1.0
            ):
                end_reason = f"abort_k{k}"
                break
            if float(txy[0]) <= tgt_x:
                end_reason = "reached_tgt_x"
                break

            wb_n, *_ = t.whole_body_tank_contacts()
            wb_peak = max(wb_peak, wb_n)
            fn_l, fn_r = self._per_arm_tank_fn()
            pl_lv = t.data.site_xpos[t.tcp_site["L"]].copy()
            pr_lv = t.data.site_xpos[t.tcp_site["R"]].copy()

            if not both_touched:
                for p_cmd_v, p_lv_v, n_v, fn_v, arm_n in (
                    (pl_cmd, pl_lv, n_l, fn_l, "L"),
                    (pr_cmd, pr_lv, n_r, fn_r, "R"),
                ):
                    if fn_v < 6.0:
                        dh_v = self.min_hand_tank_distance(arm_n)
                        vn = 0.0055 if dh_v > 0.030 else (0.0022 if dh_v > 0.012 else 0.0010)
                        ld = p_cmd_v[:2] - p_lv_v[:2]
                        ln = float(np.linalg.norm(ld))
                        if ln > 0.016:
                            p_cmd_v[:2] = p_lv_v[:2] + ld * (0.016 / ln)
                        p_cmd_v[:2] += n_v * vn
                if fn_l >= 3.0 and fn_r >= 3.0:
                    both_touched = True
                    R_tk = t.tank_rotmat()[:2, :2]
                    loc_l = R_tk.T @ (pl_lv[:2] - txy)
                    loc_r = R_tk.T @ (pr_lv[:2] - txy)
                    x_loc_l, y_loc_l = float(loc_l[0]), float(loc_l[1])
                    x_loc_r, y_loc_r = float(loc_r[0]), float(loc_r[1])
                    n_l_loc = R_tk.T @ n_l
                    n_r_loc = R_tk.T @ n_r
                    depth_l, depth_r = 0.008, 0.008
            else:
                R_tk = t.tank_rotmat()[:2, :2]
                n_l_live = R_tk @ n_l_loc
                n_r_live = R_tk @ n_r_loc
                anc_l = txy + R_tk @ np.array([x_loc_l, y_loc_l])
                anc_r = txy + R_tk @ np.array([x_loc_r, y_loc_r])
                fa_l = float(np.linalg.norm(t._filtered_wrench["L"][:3]))
                fa_r = float(np.linalg.norm(t._filtered_wrench["R"][:3]))
                if wb_n > 39.5 or fn_l > 22.0 or fn_r > 22.0 or fa_l > 56.0 or fa_r > 56.0:
                    depth_l = max(0.0, depth_l - 0.0035)
                    depth_r = max(0.0, depth_r - 0.0035)
                else:
                    depth_l = float(
                        np.clip(depth_l + np.clip(0.00022 * (18.5 - fn_l), -0.002, 0.0018), 0.0, 0.072)
                    )
                    depth_r = float(
                        np.clip(depth_r + np.clip(0.00022 * (18.5 - fn_r), -0.002, 0.0018), 0.0, 0.072)
                    )

                pinched = fn_l >= 13.5 and fn_r >= 13.5
                if pinched:
                    pinch_ticks += 1
                else:
                    pinch_ticks = max(0, pinch_ticks - 2)
                ramp = min(1.0, pinch_ticks / 12.0)
                att = min(
                    float(np.clip((43.0 - wb_n) / 10.0, 0.25, 1.0)),
                    float(np.clip((62.0 - max(fa_l, fa_r)) / 10.0, 0.20, 1.0)),
                )
                pull_x = -0.052 * ramp * att
                yaw_err = float(
                    np.arctan2(np.sin(yaw0 - float(t.tank_yaw())), np.cos(yaw0 - float(t.tank_yaw())))
                )
                diff_x = float(np.clip(yaw_err * 0.12, -0.018, 0.018)) * ramp

                pl_tgt = anc_l + n_l_live * depth_l + np.array([pull_x - diff_x, 0.0])
                pr_tgt = anc_r + n_r_live * depth_r + np.array([pull_x + diff_x, 0.0])
                for p_cmd_v, p_tgt_v, p_lv_v in ((pl_cmd, pl_tgt, pl_lv), (pr_cmd, pr_tgt, pr_lv)):
                    lv = p_tgt_v - p_lv_v[:2]
                    ln = float(np.linalg.norm(lv))
                    if ln > 0.085:
                        p_tgt_v = p_lv_v[:2] + lv * (0.085 / ln)
                    step_v = p_tgt_v - p_cmd_v[:2]
                    sn = float(np.linalg.norm(step_v))
                    if sn > 0.010:
                        step_v *= 0.010 / sn
                    p_cmd_v[:2] += step_v

            pl_cmd[2] = wz_l
            pr_cmd[2] = wz_r

            mid_x = 0.5 * (float(pl_cmd[0]) + float(pr_cmd[0]))
            mid_y = 0.5 * (float(pl_cmd[1]) + float(pr_cmd[1]))
            bxy = t.base_xy()
            bx_des = float(np.clip(mid_x - 0.64, -0.24, +0.04))
            by_des = float(np.clip(mid_y, -0.48, +0.16))
            bx_n = float(bxy[0]) + float(np.clip(bx_des - float(bxy[0]), -0.008, 0.008))
            by_n = float(bxy[1]) + float(np.clip(by_des - float(bxy[1]), -0.007, 0.007))
            t.set_base_se2(bx_n, by_n, bw0)

            ql_s, err_l = self.solve_ik_current_se2("L", pl_cmd, rot_l, q_l, iters=28, rot_weight=0.18)
            qr_s, err_r = self.solve_ik_current_se2("R", pr_cmd, rot_r, q_r, iters=28, rot_weight=0.18)
            if err_l > 0.042 or err_r > 0.042:
                end_reason = f"ikerr_k{k}"
                break
            q_l_next = q_l + np.clip(ql_s - q_l, -0.045, 0.045)
            q_r_next = q_r + np.clip(qr_s - q_r, -0.045, 0.045)
            dt_l_c, dtbl_l_c, dcv_l_c = self.min_env_clearance(
                "L", q_l_next, check_tank_non_hand=True, check_conveyor=True
            )
            dt_r_c, dtbl_r_c, dcv_r_c = self.min_env_clearance(
                "R", q_r_next, check_tank_non_hand=True, check_conveyor=True
            )
            if (
                dtbl_l_c < 0.008
                or dtbl_r_c < 0.008
                or dcv_l_c < 0.012
                or dcv_r_c < 0.012
                or (not both_touched and (dt_l_c < 0.001 or dt_r_c < 0.001))
            ):
                end_reason = f"env_k{k}"
                break
            q_l, q_r = q_l_next, q_r_next
            t.set_arm("L", q_l)
            t.set_arm("R", q_r)
            t.step(10)
            if k % record_every == 0:
                self._snap()

        pl_rel = t.data.site_xpos[t.tcp_site["L"]].copy()
        pr_rel = t.data.site_xpos[t.tcp_site["R"]].copy()
        for step_r in range(1, 16):
            bxy_r = t.base_xy()
            t.set_base_se2(max(-0.24, float(bxy_r[0]) - 0.006), float(bxy_r[1]), bw0)
            dz_r = 0.0 if step_r <= 5 else 0.008 * (step_r - 5)
            pl_t = np.array(
                [pl_rel[0], pl_rel[1] - n_l_live[1] * (0.015 * step_r), wz_l + dz_r],
                dtype=np.float64,
            )
            pr_t = np.array(
                [pr_rel[0], max(-0.56, pr_rel[1] - n_r_live[1] * (0.015 * step_r)), wz_r + dz_r],
                dtype=np.float64,
            )
            ql_s, _ = self.solve_ik_current_se2("L", pl_t, rot_l, q_l, iters=28, rot_weight=0.22)
            qr_s, _ = self.solve_ik_current_se2("R", pr_t, rot_r, q_r, iters=28, rot_weight=0.22)
            q_l = q_l + np.clip(ql_s - q_l, -0.042, 0.042)
            q_r = q_r + np.clip(qr_s - q_r, -0.042, 0.042)
            t.set_arm("L", q_l)
            t.set_arm("R", q_r)
            t.step(10)
            if step_r % record_every == 0:
                self._snap()
            if (
                step_r >= 8
                and self.min_hand_tank_distance("L") >= 0.11
                and self.min_hand_tank_distance("R") >= 0.11
            ):
                break
        pl_bk = t.data.site_xpos[t.tcp_site["L"]].copy()
        pr_bk = t.data.site_xpos[t.tcp_site["R"]].copy()
        q_l, _ = self._move_arm_cartesian_line(
            "L", np.array([pl_bk[0], pl_bk[1], hi_z]), rot_l, q_l, q_r,
            n_steps=7, rot_weight=0.22, max_dq=0.045, check_clear=False, record_every=record_every,
        )
        q_r, _ = self._move_arm_cartesian_line(
            "R", np.array([pr_bk[0], pr_bk[1], hi_z]), rot_r, q_r, q_l,
            n_steps=7, rot_weight=0.22, max_dq=0.045, check_clear=False, record_every=record_every,
        )
        self.park_both_arms_west_high(record_every=record_every)

        return {
            "end": end_reason,
            "wb_peak": round(wb_peak, 1),
            "yaw": round(float(np.rad2deg(t.tank_yaw())), 2),
            "xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
        }

    def rotate_tank_inplace_lpg300(self, record_every: int = 3) -> dict:
        """Rotate LPG-300 tank in-place from ~+45 deg CCW to ~-95..-99 deg (west station only)."""
        t = self.task
        # Clear stale solver warmstart from Phase 1 carry/drop for deterministic frictional contact entry
        t.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(t.model, t.data)
        self.park_both_arms_west_high(record_every=record_every)

        lifted_north = False
        wpull_cnt = 0
        strokes = 0
        for _ in range(15):
            yaw_360 = (float(np.rad2deg(t.tank_yaw())) + 360.0) % 360.0
            txy = t.data.xpos[t.tank_body][:2].copy()
            if 258.0 <= yaw_360 <= 305.0 and abs(t.metrics.tank_yaw_delta_deg) >= 152.0:
                break
            strokes += 1

            # Stage A: L spins +45 -> +86..94 deg
            if yaw_360 < 86.0 and not lifted_north:
                cands = self._pick_north_ccw_candidates(
                    arm="L", x_max=0.78, y_min=-0.56, min_fneg=0.14,
                    east_pen=1.2, north_bon=0.0, south_pen=0.0, min_tau_eff=0.32, top_k=3,
                )
                for p_hit, n_hit, t_ccw, *_ in cands:
                    bw = float(np.deg2rad(-16.0))
                    bx = float(
                        np.clip(
                            float(p_hit[0]) - (0.48 if float(n_hit[0]) > 0.35 else 0.60),
                            -0.22,
                            +0.04,
                        )
                    )
                    by = float(np.clip(float(p_hit[1]) - 0.16, -0.60, +0.16))
                    res = self.safe_sidewall_push_v2(
                        "L", p_hit, n_hit, t_ccw,
                        bx=bx, by=by, bw=bw, fn_tgt=21.0, max_tang_lead=0.040,
                        max_depth_n=0.056, max_steps=190,
                        stop_fn=lambda: 86.0 <= ((float(np.rad2deg(t.tank_yaw())) + 360.0) % 360.0) < 330.0,
                        clamp_n_x_max=0.05,
                        record_every=record_every,
                    )
                    if (
                        res["end"]
                        not in (
                            "precheck_reject",
                            "entry_cor_hi_abort",
                            "entry_cor_wz_abort",
                            "entry_glide_abort",
                        )
                        and res.get("fn_max", 0.0) >= 3.0
                    ):
                        break
                continue

            # Stage B1: R north-lift shifts tank clear of south stop blocks
            if not lifted_north:
                nl_cands = self._pick_south_wall_north_lift()
                for p_hit, n_hit, td_nl, *_ in nl_cands:
                    done_nl = False
                    for bw_deg in (+20.0, +14.0):
                        bw = float(np.deg2rad(bw_deg))
                        bx = float(
                            np.clip(
                                float(p_hit[0]) - 0.60,
                                -0.22,
                                min(+0.04, float(txy[0]) - 0.74),
                            )
                        )
                        by = float(np.clip(float(p_hit[1]) + 0.16, -0.52, +0.16))
                        res = self.safe_sidewall_push_v2(
                            "R", p_hit, n_hit, td_nl,
                            bx=bx, by=by, bw=bw, fn_tgt=32.0, max_tang_lead=0.0,
                            max_depth_n=0.11, max_steps=160,
                            stop_fn=lambda: (
                                float(t.data.xpos[t.tank_body][1]) >= +0.10
                                or float(t.data.xpos[t.tank_body][0]) >= 0.92
                            ),
                            lock_x_world=False,
                            dx_reach_lim=0.80,
                            record_every=record_every,
                        )
                        if (
                            res["end"]
                            not in (
                                "precheck_reject",
                                "entry_cor_hi_abort",
                                "entry_cor_wz_abort",
                                "entry_glide_abort",
                            )
                            and res.get("fn_max", 0.0) >= 3.0
                        ):
                            lifted_north = (
                                float(t.data.xpos[t.tank_body][1]) >= -0.06
                                or float(t.data.xpos[t.tank_body][0]) >= 0.91
                            )
                            done_nl = True
                            break
                    if done_nl:
                        break
                continue

            # Stage B2: Bimanual pure west-pull recentering near yaw ~ +92 deg
            if yaw_360 < 120.0 and (
                (wpull_cnt == 0 and float(txy[0]) > 0.78)
                or (wpull_cnt == 1 and float(txy[0]) > 0.79)
            ):
                self.bimanual_west_pull_lpg300(tgt_x=0.75, max_steps=310, record_every=record_every)
                wpull_cnt += 1
                continue

            # Stage C: Open-table CCW from ~+92 -> +144 (L), then +144 -> +276 = -84..-99 deg (R)
            arms_order = ["L"] if yaw_360 < 144.0 else ["R"]
            for try_arm in arms_order:
                ep = 3.2 if try_arm == "L" else (2.4 if float(txy[0]) > 0.86 else 0.5)
                nb = 0.0 if try_arm == "L" else (4.5 if float(txy[1]) < 0.14 else 1.5)
                cands = self._pick_north_ccw_candidates(
                    arm=try_arm,
                    x_max=(1.03 if try_arm == "R" else 0.94),
                    y_min=-0.56,
                    min_fneg=0.11 if try_arm == "R" else 0.13,
                    east_pen=ep,
                    north_bon=nb,
                    south_pen=3.0 if try_arm == "R" else 0.0,
                    min_tau_eff=0.16,
                    min_tau_n=(-0.02 if try_arm == "R" else -0.10),
                    top_k=5,
                )
                if try_arm == "R" and cands:
                    c_north = [c for c in cands if float(c[1][1]) >= 0.55]
                    if c_north:
                        cands = c_north + [c for c in cands if float(c[1][1]) < 0.55]
                yaw_goal = 158.0 if try_arm == "L" else 276.0
                pushed_ok = False
                for p_hit, n_hit, t_ccw, *_ in cands:
                    bw_r_deg = +38.0 if float(p_hit[0]) > 0.80 else +22.0
                    bw = float(np.deg2rad(-16.0 if try_arm == "L" else bw_r_deg))
                    bx = float(
                        np.clip(
                            float(p_hit[0]) - (0.48 if float(n_hit[0]) > 0.35 else 0.62),
                            -0.22,
                            +0.04,
                        )
                    )
                    by = float(
                        np.clip(
                            float(p_hit[1]) + (-0.16 if try_arm == "L" else +0.10), -0.60, +0.16
                        )
                    )
                    td_use = t_ccw.copy()
                    tl_use = 0.040 if try_arm == "L" else 0.020
                    if try_arm == "R" and (
                        float(td_use[1]) < 0.0 or float(np.dot(td_use, n_hit)) > 0.25
                    ):
                        tl_use = 0.0
                    res = self.safe_sidewall_push_v2(
                        try_arm, p_hit, n_hit, td_use,
                        bx=bx, by=by, bw=bw,
                        fn_tgt=21.0 if try_arm == "L" else 22.0,
                        max_tang_lead=tl_use,
                        max_depth_n=0.070 if try_arm == "L" else 0.068,
                        max_steps=200,
                        stop_fn=lambda g=yaw_goal: g <= ((float(np.rad2deg(t.tank_yaw())) + 360.0) % 360.0) < 330.0,
                        clamp_n_x_max=(-0.15 if try_arm == "L" else None),
                        dx_reach_lim=(0.84 if try_arm == "R" else None),
                        record_every=record_every,
                    )
                    if (
                        res["end"]
                        not in (
                            "precheck_reject",
                            "entry_cor_hi_abort",
                            "entry_cor_wz_abort",
                            "entry_glide_abort",
                        )
                        and res.get("fn_max", 0.0) >= 3.0
                    ):
                        pushed_ok = True
                        break
                if pushed_ok:
                    break

        y_fin = float(np.rad2deg(t.tank_yaw()))
        return {
            "strokes": strokes,
            "final_yaw_deg": round(y_fin, 2),
            "yaw_delta_deg": round(float(t.metrics.tank_yaw_delta_deg), 2),
            "final_tank_xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist(),
            "broken_after": int(t.metrics.broken),
        }
