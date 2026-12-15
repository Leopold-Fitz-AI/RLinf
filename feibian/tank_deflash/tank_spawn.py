# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, collision-free fuel-tank pose sampling for tank deflashing."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

_CHUTE_APRON_DEPTH_M = 3.0
_CHUTE_SIDE_MARGIN_M = 1.0
_WEST_KEEPOUT_DEPTH_M = 2.0
_WEST_KEEPOUT_OFFSET_M = 0.10
_WEST_KEEPOUT_Y_MARGIN_M = 1.0


class TankSpawnMode(str, Enum):
    """Supported fuel-tank spawn strategies."""

    FIXED = "fixed"
    TABLE_JITTER = "table_jitter"
    TABLE_RANDOM = "table_random"
    CHUTE_RANDOM = "chute_random"


def wrap_angle_rad(angle: float) -> float:
    """Wrap an angle in radians to ``(-pi, pi]``."""
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def quat_from_yaw(yaw_rad: float) -> np.ndarray:
    """Unit quaternion ``[w, x, y, z]`` for rotation about ``+Z``."""
    half = 0.5 * float(yaw_rad)
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two ``[w, x, y, z]`` quaternions."""
    aw, ax, ay, az = (float(v) for v in a)
    bw, bx, by, bz = (float(v) for v in b)
    q = np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert a ``[w, x, y, z]`` quaternion to a ``(3, 3)`` rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_to_yaw(q: np.ndarray) -> float:
    """Extract world ``+Z`` yaw angle (radians) from a ``[w, x, y, z]`` quaternion."""
    R = quat_to_rotmat(q)
    return float(math.atan2(R[1, 0], R[0, 0]))


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Compute CCW 2D convex hull vertices via Andrew's monotone chain."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) <= 2:
        return pts.copy()
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    sorted_pts = pts[order]

    def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in sorted_pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)

    upper: list[np.ndarray] = []
    for p in sorted_pts[::-1]:
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=np.float64).reshape(-1, 2)


def _hull_inradius_about_origin(hull: np.ndarray) -> float:
    n = len(hull)
    if n < 3:
        return 0.0
    min_dist = float("inf")
    for i in range(n):
        p0 = hull[i]
        p1 = hull[(i + 1) % n]
        edge = p1 - p0
        elen = float(math.hypot(edge[0], edge[1]))
        if elen < 1e-12:
            continue
        nx, ny = edge[1] / elen, -edge[0] / elen
        d = float(p0[0] * nx + p0[1] * ny)
        if d < min_dist:
            min_dist = d
    return max(0.0, min_dist) if math.isfinite(min_dist) else 0.0


def _transform_points_2d(pts: np.ndarray, x: float, y: float, yaw_rad: float) -> np.ndarray:
    c = math.cos(yaw_rad)
    s = math.sin(yaw_rad)
    out = np.empty_like(pts, dtype=np.float64)
    out[:, 0] = x + c * pts[:, 0] - s * pts[:, 1]
    out[:, 1] = y + s * pts[:, 0] + c * pts[:, 1]
    return out


def _validate_range(name: str, bounds: tuple[float, float]) -> tuple[float, float]:
    if len(bounds) != 2:
        raise ValueError(f"{name} must have length 2, got {len(bounds)}")
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"{name} must be finite, got ({lo}, {hi})")
    if lo > hi:
        raise ValueError(f"{name} requires lo <= hi, got ({lo}, {hi})")
    return (lo, hi)


def _validate_nonneg(name: str, val: float) -> float:
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val}")
    return fval


@dataclass(frozen=True)
class Rect2D:
    """Axis-aligned 2D rectangle ``[x_min, x_max] x [y_min, y_max]``."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(v) for v in (self.x_min, self.x_max, self.y_min, self.y_max)
        ):
            raise ValueError(
                f"Rect2D bounds must be finite, got "
                f"({self.x_min}, {self.x_max}, {self.y_min}, {self.y_max})"
            )
        if self.x_min > self.x_max or self.y_min > self.y_max:
            raise ValueError(
                f"Rect2D requires x_min <= x_max and y_min <= y_max, got "
                f"x=[{self.x_min}, {self.x_max}], y=[{self.y_min}, {self.y_max}]"
            )

    def expanded(self, margin: float) -> Rect2D:
        """Return a rectangle expanded (or shrunk if negative) on all four sides."""
        m = float(margin)
        return Rect2D(
            x_min=self.x_min - m,
            x_max=self.x_max + m,
            y_min=self.y_min - m,
            y_max=self.y_max + m,
        )

    def contains_points(self, pts: np.ndarray) -> bool:
        """Return ``True`` if every ``(x, y)`` point lies inside this rectangle."""
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if len(arr) == 0:
            return True
        return bool(
            np.all(arr[:, 0] >= self.x_min)
            and np.all(arr[:, 0] <= self.x_max)
            and np.all(arr[:, 1] >= self.y_min)
            and np.all(arr[:, 1] <= self.y_max)
        )

    def intersects_polygon(self, poly: np.ndarray) -> bool:
        """Exact convex-polygon vs AABB intersection test using SAT."""
        pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        n = len(pts)
        if n == 0:
            return False
        if (
            float(pts[:, 0].max()) < self.x_min
            or float(pts[:, 0].min()) > self.x_max
            or float(pts[:, 1].max()) < self.y_min
            or float(pts[:, 1].min()) > self.y_max
        ):
            return False
        if n <= 2:
            if n == 1:
                return True
            edges = np.array([pts[1] - pts[0]], dtype=np.float64)
        else:
            edges = np.roll(pts, -1, axis=0) - pts

        normals = np.column_stack((-edges[:, 1], edges[:, 0]))
        rect_corners = np.array(
            [
                [self.x_min, self.y_min],
                [self.x_max, self.y_min],
                [self.x_max, self.y_max],
                [self.x_min, self.y_max],
            ],
            dtype=np.float64,
        )
        poly_proj = normals @ pts.T
        rect_proj = normals @ rect_corners.T
        p_min = poly_proj.min(axis=1)
        p_max = poly_proj.max(axis=1)
        r_min = rect_proj.min(axis=1)
        r_max = rect_proj.max(axis=1)
        if bool(np.any((p_max < r_min) | (r_max < p_min))):
            return False
        return True


@dataclass(frozen=True)
class TankSpawnSpec:
    """Validated specification for fuel-tank pose sampling."""

    mode: TankSpawnMode = TankSpawnMode.TABLE_RANDOM
    x_range: tuple[float, float] | None = None
    y_range: tuple[float, float] | None = None
    yaw_range_deg: tuple[float, float] = (-180.0, 180.0)
    table_margin_m: float = 0.025
    obstacle_clearance_m: float = 0.015
    flash_obstacle_clearance_m: float = 0.010
    chute_dx_range_m: tuple[float, float] = (-0.12, 0.12)
    chute_ds_range_m: tuple[float, float] = (-0.16, 0.08)
    chute_dyaw_range_deg: tuple[float, float] = (-10.0, 10.0)
    max_attempts: int = 512

    def __post_init__(self) -> None:
        if not isinstance(self.mode, TankSpawnMode):
            object.__setattr__(self, "mode", TankSpawnMode(self.mode))
        if self.x_range is not None:
            object.__setattr__(self, "x_range", _validate_range("x_range", self.x_range))
        if self.y_range is not None:
            object.__setattr__(self, "y_range", _validate_range("y_range", self.y_range))
        object.__setattr__(
            self, "yaw_range_deg", _validate_range("yaw_range_deg", self.yaw_range_deg)
        )
        object.__setattr__(
            self, "table_margin_m", _validate_nonneg("table_margin_m", self.table_margin_m)
        )
        object.__setattr__(
            self,
            "obstacle_clearance_m",
            _validate_nonneg("obstacle_clearance_m", self.obstacle_clearance_m),
        )
        object.__setattr__(
            self,
            "flash_obstacle_clearance_m",
            _validate_nonneg(
                "flash_obstacle_clearance_m", self.flash_obstacle_clearance_m
            ),
        )
        object.__setattr__(
            self,
            "chute_dx_range_m",
            _validate_range("chute_dx_range_m", self.chute_dx_range_m),
        )
        object.__setattr__(
            self,
            "chute_ds_range_m",
            _validate_range("chute_ds_range_m", self.chute_ds_range_m),
        )
        object.__setattr__(
            self,
            "chute_dyaw_range_deg",
            _validate_range("chute_dyaw_range_deg", self.chute_dyaw_range_deg),
        )
        if not isinstance(self.max_attempts, int) or isinstance(self.max_attempts, bool):
            raise ValueError(f"max_attempts must be an int >= 1, got {self.max_attempts!r}")
        if self.max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {self.max_attempts}")


@dataclass(frozen=True)
class WorkbenchSpawnGeometry:
    """Scene-derived 2D workbench, tank, flash, obstacle, and chute geometry."""

    table_rect: Rect2D
    table_z: float
    tank_contour_xy: np.ndarray
    flash_points_xy: np.ndarray
    obstacles_tank_xy: tuple[Rect2D, ...]
    obstacles_flash_xy: tuple[Rect2D, ...]
    nominal_table_pos: np.ndarray
    nominal_table_quat: np.ndarray
    chute_pos: np.ndarray | None
    chute_quat: np.ndarray | None
    chute_x_center: float
    chute_inner_width: float

    @classmethod
    def from_model_and_layout(
        cls,
        model: Any,
        layout: dict[str, Any],
        tank_pos0: np.ndarray,
        tank_quat0: np.ndarray,
        *,
        robot_data: Any | None = None,
    ) -> WorkbenchSpawnGeometry:
        """Extract exact workbench bounds and colliding obstacle AABBs from ``MjModel``."""
        import mujoco

        d_world = mujoco.MjData(model)
        mujoco.mj_forward(model, d_world)

        def _geom_aabb(data: Any, gid: int) -> tuple[np.ndarray, np.ndarray] | None:
            gtype = int(model.geom_type[gid])
            if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
                return None
            pos = data.geom_xpos[gid]
            R = data.geom_xmat[gid].reshape(3, 3)
            sz = model.geom_size[gid]
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                ext = np.abs(R) @ sz
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                ext = np.abs(R) @ np.array([sz[0], sz[0], sz[1]], dtype=np.float64)
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                ext = np.abs(R) @ np.array(
                    [sz[0], sz[0], sz[0] + sz[1]], dtype=np.float64
                )
            elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                ext = np.array([sz[0], sz[0], sz[0]], dtype=np.float64)
            elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
                ext = np.abs(R) @ sz
            elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                mid = int(model.geom_dataid[gid])
                if mid >= 0:
                    vadr = int(model.mesh_vertadr[mid])
                    vnum = int(model.mesh_vertnum[mid])
                    verts = model.mesh_vert[vadr : vadr + vnum]
                    world_v = pos + verts @ R.T
                    return world_v.min(axis=0), world_v.max(axis=0)
                r = float(model.geom_rbound[gid])
                ext = np.array([r, r, r], dtype=np.float64)
            else:
                r = float(model.geom_rbound[gid])
                ext = np.array([r, r, r], dtype=np.float64)
            return pos - ext, pos + ext

        table_z = float(layout.get("table_height", float(tank_pos0[2])))
        table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        if table_gid >= 0:
            t_aabb = _geom_aabb(d_world, table_gid)
            assert t_aabb is not None
            table_rect = Rect2D(
                x_min=float(t_aabb[0][0]),
                x_max=float(t_aabb[1][0]),
                y_min=float(t_aabb[0][1]),
                y_max=float(t_aabb[1][1]),
            )
            table_z = float(layout.get("table_height", float(t_aabb[1][2])))
        else:
            tx_min = float(layout["table_front"])
            tx_max = tx_min + float(layout["table_depth"])
            ty_min, ty_max = (float(v) for v in layout["table_y_range"])
            table_rect = Rect2D(x_min=tx_min, x_max=tx_max, y_min=ty_min, y_max=ty_max)

        raw_contour = layout.get("sidewall_contour_xy")
        if raw_contour:
            tank_contour_xy = convex_hull_2d(np.asarray(raw_contour, dtype=np.float64))
        else:
            bb_lo, bb_hi = layout["tank_bbox_local"]
            tank_contour_xy = np.array(
                [
                    [bb_lo[0], bb_lo[1]],
                    [bb_hi[0], bb_lo[1]],
                    [bb_hi[0], bb_hi[1]],
                    [bb_lo[0], bb_hi[1]],
                ],
                dtype=np.float64,
            )

        tank_z_max = (
            float(layout["tank_bbox_local"][1][2])
            if "tank_bbox_local" in layout
            else 0.33
        )

        flash_chunks: list[np.ndarray] = []
        flash_z_chunks: list[np.ndarray] = []
        for fmeta in layout.get("flex_sides", {}).values():
            verts = fmeta.get("vertices_in_tank")
            if verts:
                arr = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
                flash_chunks.append(arr[:, :2])
                flash_z_chunks.append(arr[:, 2])
            ear = fmeta.get("sub_flex_ear")
            if ear and ear.get("vertices_in_tank"):
                ear_arr = np.asarray(ear["vertices_in_tank"], dtype=np.float64).reshape(-1, 3)
                flash_chunks.append(ear_arr[:, :2])
                flash_z_chunks.append(ear_arr[:, 2])
        if flash_chunks:
            flash_points_xy = np.vstack(flash_chunks)
            all_fz = np.concatenate(flash_z_chunks)
            flash_z_min = float(all_fz.min())
            flash_z_max = float(all_fz.max())
        else:
            flash_points_xy = np.zeros((0, 2), dtype=np.float64)
            flash_z_min, flash_z_max = 0.05, 0.25

        ignored_prefixes = ("table_top", "table_apron", "table_leg_", "table_front_rail", "chute_")
        static_z_lo = table_z + 0.005
        static_z_hi = table_z + max(tank_z_max + 0.12, 0.45)

        obs_tank: list[Rect2D] = []
        obs_flash: list[Rect2D] = []
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) != 0 or int(model.geom_contype[gid]) == 0:
                continue
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname.startswith(ignored_prefixes):
                continue
            aabb = _geom_aabb(d_world, gid)
            if aabb is None:
                continue
            lo, hi = aabb
            if float(hi[2]) <= static_z_lo or float(lo[2]) >= static_z_hi:
                continue
            rect = Rect2D(
                x_min=float(lo[0]),
                x_max=float(hi[0]),
                y_min=float(lo[1]),
                y_max=float(hi[1]),
            )
            obs_tank.append(rect)
            obs_flash.append(rect)

        chute_join_rect = Rect2D(
            x_min=table_rect.x_min - _CHUTE_SIDE_MARGIN_M,
            x_max=table_rect.x_max + _CHUTE_SIDE_MARGIN_M,
            y_min=table_rect.y_max,
            y_max=table_rect.y_max + _CHUTE_APRON_DEPTH_M,
        )
        obs_tank.append(chute_join_rect)
        obs_flash.append(chute_join_rect)

        west_keepout = Rect2D(
            x_min=table_rect.x_min - _WEST_KEEPOUT_DEPTH_M,
            x_max=table_rect.x_min - _WEST_KEEPOUT_OFFSET_M,
            y_min=table_rect.y_min - _WEST_KEEPOUT_Y_MARGIN_M,
            y_max=table_rect.y_max + _WEST_KEEPOUT_Y_MARGIN_M,
        )
        obs_flash.append(west_keepout)

        if robot_data is not None:
            tank_z_hi = table_z + tank_z_max + 0.02
            flash_lo = table_z + flash_z_min - 0.02
            flash_hi = table_z + flash_z_max + 0.02
            for gid in range(model.ngeom):
                bid = int(model.geom_bodyid[gid])
                if bid == 0 or int(model.geom_contype[gid]) == 0:
                    continue
                bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                if bname == "tank" or bname.startswith(("flash_", "clip_", "bolster")):
                    continue
                aabb = _geom_aabb(robot_data, gid)
                if aabb is None:
                    continue
                lo, hi = aabb
                if float(hi[0]) < table_rect.x_min - 0.15:
                    continue
                rect = Rect2D(
                    x_min=float(lo[0]),
                    x_max=float(hi[0]),
                    y_min=float(lo[1]),
                    y_max=float(hi[1]),
                )
                if float(hi[2]) > static_z_lo and float(lo[2]) < tank_z_hi:
                    obs_tank.append(rect)
                if float(hi[2]) > flash_lo and float(lo[2]) < flash_hi:
                    obs_flash.append(rect)

        chute_meta = layout.get("chute", {})
        chute_top = layout.get("tank_pose_chute_top")
        chute_pos: np.ndarray | None = None
        chute_quat: np.ndarray | None = None
        if chute_top is not None:
            chute_pos = np.asarray(chute_top["pos"], dtype=np.float64).copy()
            cq = np.asarray(chute_top["quat"], dtype=np.float64).copy()
            cq_norm = float(np.linalg.norm(cq))
            chute_quat = cq / cq_norm if cq_norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])

        nom_q = np.asarray(tank_quat0, dtype=np.float64).copy()
        nom_q_norm = float(np.linalg.norm(nom_q))
        if nom_q_norm > 1e-12:
            nom_q /= nom_q_norm

        return cls(
            table_rect=table_rect,
            table_z=table_z,
            tank_contour_xy=tank_contour_xy,
            flash_points_xy=flash_points_xy,
            obstacles_tank_xy=tuple(obs_tank),
            obstacles_flash_xy=tuple(obs_flash),
            nominal_table_pos=np.asarray(tank_pos0, dtype=np.float64).copy(),
            nominal_table_quat=nom_q,
            chute_pos=chute_pos,
            chute_quat=chute_quat,
            chute_x_center=float(chute_meta.get("x_center", 0.9)),
            chute_inner_width=float(chute_meta.get("inner_width", 1.06)),
        )


@dataclass(frozen=True)
class SpawnedTankPose:
    """Result of sampling a fuel-tank pose."""

    pos: np.ndarray
    quat: np.ndarray
    yaw_rad: float
    mode: TankSpawnMode
    attempts: int


def is_table_pose_valid(
    geom: WorkbenchSpawnGeometry,
    x: float,
    y: float,
    yaw_rad: float,
    spec: TankSpawnSpec,
) -> bool:
    """Check whether ``(x, y, yaw_rad)`` on the workbench is support-safe and collision-free."""
    margin = spec.table_margin_m
    if (
        geom.table_rect.x_min + margin > geom.table_rect.x_max - margin
        or geom.table_rect.y_min + margin > geom.table_rect.y_max - margin
    ):
        return False
    table_inner = geom.table_rect.expanded(-margin)

    tank_world = _transform_points_2d(geom.tank_contour_xy, x, y, yaw_rad)
    if not table_inner.contains_points(tank_world):
        return False

    obs_clr = spec.obstacle_clearance_m
    for obs in geom.obstacles_tank_xy:
        if obs.expanded(obs_clr).intersects_polygon(tank_world):
            return False

    if len(geom.flash_points_xy) > 0:
        flash_world = _transform_points_2d(geom.flash_points_xy, x, y, yaw_rad)
        fx = flash_world[:, 0]
        fy = flash_world[:, 1]
        f_clr = spec.flash_obstacle_clearance_m
        for obs in geom.obstacles_flash_xy:
            ex = obs.expanded(f_clr)
            if bool(
                np.any(
                    (fx >= ex.x_min)
                    & (fx <= ex.x_max)
                    & (fy >= ex.y_min)
                    & (fy <= ex.y_max)
                )
            ):
                return False

    return True


def _extract_explicit_pose(explicit_pose: Any) -> tuple[float, float, float]:
    if hasattr(explicit_pose, "x") and hasattr(explicit_pose, "y") and hasattr(explicit_pose, "yaw"):
        return float(explicit_pose.x), float(explicit_pose.y), float(explicit_pose.yaw)
    if isinstance(explicit_pose, (tuple, list, np.ndarray)) and len(explicit_pose) == 3:
        return float(explicit_pose[0]), float(explicit_pose[1]), float(explicit_pose[2])
    raise ValueError(
        "explicit_pose must be a 3-tuple (x, y, yaw_rad) or object with .x, .y, .yaw attributes"
    )


def sample_tank_pose(
    geom: WorkbenchSpawnGeometry,
    spec: TankSpawnSpec,
    rng: np.random.Generator,
    *,
    legacy_xy_jitter: tuple[float, float] = (0.02, 0.04),
    legacy_yaw_jitter: float = float(np.deg2rad(5.0)),
    explicit_pose: Any | None = None,
    use_chute: bool = False,
) -> SpawnedTankPose:
    """Sample a fuel-tank pose deterministically from ``geom``, ``spec``, and ``rng``."""
    if explicit_pose is not None:
        x, y, yaw_rad = _extract_explicit_pose(explicit_pose)
        pos = np.array([x, y, geom.table_z], dtype=np.float64)
        quat = quat_from_yaw(yaw_rad)
        return SpawnedTankPose(
            pos=pos,
            quat=quat,
            yaw_rad=wrap_angle_rad(yaw_rad),
            mode=TankSpawnMode.FIXED,
            attempts=1,
        )

    if spec.mode == TankSpawnMode.FIXED:
        if use_chute:
            if geom.chute_pos is None or geom.chute_quat is None:
                raise ValueError("Chute spawn requested but scene layout has no chute pose")
            return SpawnedTankPose(
                pos=geom.chute_pos.copy(),
                quat=geom.chute_quat.copy(),
                yaw_rad=wrap_angle_rad(quat_to_yaw(geom.chute_quat)),
                mode=TankSpawnMode.FIXED,
                attempts=1,
            )
        return SpawnedTankPose(
            pos=geom.nominal_table_pos.copy(),
            quat=geom.nominal_table_quat.copy(),
            yaw_rad=wrap_angle_rad(quat_to_yaw(geom.nominal_table_quat)),
            mode=TankSpawnMode.FIXED,
            attempts=1,
        )

    if spec.mode == TankSpawnMode.TABLE_JITTER:
        dx = float(rng.uniform(-1.0, 1.0) * legacy_xy_jitter[0])
        dy = float(rng.uniform(-1.0, 1.0) * legacy_xy_jitter[1])
        dyaw = float(rng.uniform(-1.0, 1.0) * legacy_yaw_jitter)
        pos = geom.nominal_table_pos + np.array([dx, dy, 0.0], dtype=np.float64)
        quat = quat_mul(quat_from_yaw(dyaw), geom.nominal_table_quat)
        return SpawnedTankPose(
            pos=pos,
            quat=quat,
            yaw_rad=wrap_angle_rad(quat_to_yaw(quat)),
            mode=TankSpawnMode.TABLE_JITTER,
            attempts=1,
        )

    if spec.mode == TankSpawnMode.TABLE_RANDOM:
        inset = spec.table_margin_m + _hull_inradius_about_origin(geom.tank_contour_xy)
        x_lo = geom.table_rect.x_min + inset
        x_hi = geom.table_rect.x_max - inset
        y_lo = geom.table_rect.y_min + inset
        y_hi = geom.table_rect.y_max - inset
        if spec.x_range is not None:
            x_lo = max(x_lo, spec.x_range[0])
            x_hi = min(x_hi, spec.x_range[1])
        if spec.y_range is not None:
            y_lo = max(y_lo, spec.y_range[0])
            y_hi = min(y_hi, spec.y_range[1])
        if x_lo > x_hi or y_lo > y_hi:
            raise RuntimeError(
                f"No feasible table spawn box after margins: "
                f"x=[{x_lo:.4f}, {x_hi:.4f}], y=[{y_lo:.4f}, {y_hi:.4f}], "
                f"spec.x_range={spec.x_range}, spec.y_range={spec.y_range}, "
                f"table_margin_m={spec.table_margin_m}"
            )

        yaw_lo_deg, yaw_hi_deg = spec.yaw_range_deg
        for attempt in range(1, spec.max_attempts + 1):
            x = float(rng.uniform(x_lo, x_hi))
            y = float(rng.uniform(y_lo, y_hi))
            yaw_deg = float(rng.uniform(yaw_lo_deg, yaw_hi_deg))
            yaw_rad = math.radians(yaw_deg)
            if is_table_pose_valid(geom, x, y, yaw_rad, spec):
                return SpawnedTankPose(
                    pos=np.array([x, y, geom.table_z], dtype=np.float64),
                    quat=quat_from_yaw(yaw_rad),
                    yaw_rad=wrap_angle_rad(yaw_rad),
                    mode=TankSpawnMode.TABLE_RANDOM,
                    attempts=attempt,
                )
        raise RuntimeError(
            f"Failed to sample a valid table tank pose in {spec.max_attempts} attempts "
            f"(x=[{x_lo:.3f}, {x_hi:.3f}], y=[{y_lo:.3f}, {y_hi:.3f}], "
            f"yaw_deg={spec.yaw_range_deg}, margin={spec.table_margin_m:.3f} m)"
        )

    if spec.mode == TankSpawnMode.CHUTE_RANDOM:
        if geom.chute_pos is None or geom.chute_quat is None:
            raise ValueError("CHUTE_RANDOM requested but scene layout has no chute pose")
        R_chute = quat_to_rotmat(geom.chute_quat)
        t_up = R_chute[:, 1]
        rail_lo = geom.chute_x_center - 0.5 * geom.chute_inner_width
        rail_hi = geom.chute_x_center + 0.5 * geom.chute_inner_width

        min_tank_half_x = _hull_inradius_about_origin(geom.tank_contour_xy)
        dx_min_rail = (rail_lo + spec.obstacle_clearance_m + min_tank_half_x) - float(
            geom.chute_pos[0]
        )
        dx_max_rail = (rail_hi - spec.obstacle_clearance_m - min_tank_half_x) - float(
            geom.chute_pos[0]
        )
        dx_lo = max(spec.chute_dx_range_m[0], dx_min_rail)
        dx_hi = min(spec.chute_dx_range_m[1], dx_max_rail)
        if dx_lo > dx_hi:
            raise RuntimeError(
                f"No feasible chute dx interval: clamped [{dx_lo:.4f}, {dx_hi:.4f}] "
                f"from chute_dx_range_m={spec.chute_dx_range_m} and inner_width={geom.chute_inner_width}"
            )

        for attempt in range(1, spec.max_attempts + 1):
            dx = float(rng.uniform(dx_lo, dx_hi))
            ds = float(rng.uniform(*spec.chute_ds_range_m))
            dyaw_rad = math.radians(float(rng.uniform(*spec.chute_dyaw_range_deg)))
            q_sp = quat_mul(geom.chute_quat, quat_from_yaw(dyaw_rad))
            p_sp = geom.chute_pos + np.array([dx, 0.0, 0.0], dtype=np.float64) + ds * t_up
            R_sp = quat_to_rotmat(q_sp)
            tank_x = (
                p_sp[0]
                + R_sp[0, 0] * geom.tank_contour_xy[:, 0]
                + R_sp[0, 1] * geom.tank_contour_xy[:, 1]
            )
            if (
                float(tank_x.min()) < rail_lo + spec.obstacle_clearance_m
                or float(tank_x.max()) > rail_hi - spec.obstacle_clearance_m
            ):
                continue
            if len(geom.flash_points_xy) > 0:
                flash_x = (
                    p_sp[0]
                    + R_sp[0, 0] * geom.flash_points_xy[:, 0]
                    + R_sp[0, 1] * geom.flash_points_xy[:, 1]
                )
                if (
                    float(flash_x.min()) < rail_lo + spec.flash_obstacle_clearance_m
                    or float(flash_x.max()) > rail_hi - spec.flash_obstacle_clearance_m
                ):
                    continue
            return SpawnedTankPose(
                pos=p_sp,
                quat=q_sp,
                yaw_rad=wrap_angle_rad(dyaw_rad),
                mode=TankSpawnMode.CHUTE_RANDOM,
                attempts=attempt,
            )
        raise RuntimeError(
            f"Failed to sample a valid chute tank pose in {spec.max_attempts} attempts "
            f"(dx={spec.chute_dx_range_m}, ds={spec.chute_ds_range_m}, "
            f"dyaw_deg={spec.chute_dyaw_range_deg})"
        )

    raise ValueError(f"Unsupported TankSpawnMode: {spec.mode!r}")


def _count_tank_obstacle_contacts(task: Any) -> int:
    import mujoco

    m, d = task.model, task.data
    bad = 0
    for i in range(int(d.ncon)):
        c = d.contact[i]
        if float(c.dist) > 1e-4:
            continue
        b1 = int(m.geom_bodyid[c.geom1])
        b2 = int(m.geom_bodyid[c.geom2])
        if b1 != task.tank_body and b2 != task.tank_body:
            continue
        other_g = c.geom2 if b1 == task.tank_body else c.geom1
        other_b = b2 if b1 == task.tank_body else b1
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other_g) or ""
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, other_b) or ""
        if gname in ("table_top", "floor") or gname.startswith("chute_floor"):
            continue
        if bname.startswith(("flash_", "clip_", "bolster")):
            continue
        bad += 1
    return bad


def _tank_tilt_deg(task: Any) -> float:
    R = task.data.xmat[task.tank_body].reshape(3, 3)
    return float(math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))))


def _render_contact_sheet(
    images: list[tuple[str, np.ndarray]], out_path: Path
) -> None:
    from PIL import Image, ImageDraw

    if not images:
        return
    n = len(images)
    cols = min(4, n)
    rows = int(math.ceil(n / cols))
    h, w = images[0][1].shape[:2]
    banner_h = 28
    cell_h = h + banner_h
    canvas = Image.new("RGB", (cols * w, rows * cell_h), color=(20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, rgb) in enumerate(images):
        r, c = divmod(idx, cols)
        x0, y0 = c * w, r * cell_h
        draw.rectangle([x0, y0, x0 + w - 1, y0 + banner_h - 1], fill=(32, 36, 44))
        draw.text((x0 + 8, y0 + 7), label, fill=(235, 240, 248))
        canvas.paste(Image.fromarray(rgb), (x0, y0 + banner_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, TaskConfig

    ap = argparse.ArgumentParser(
        description="Sample and audit random fuel-tank poses on the latest simulation scene."
    )
    ap.add_argument(
        "--mode",
        choices=("table_random", "chute_random", "table_jitter", "fixed"),
        default="table_random",
    )
    ap.add_argument("--gripper", default="lpg300_latest")
    ap.add_argument("--num-samples", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--x-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"))
    ap.add_argument("--y-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX"))
    ap.add_argument(
        "--yaw-range",
        nargs=2,
        type=float,
        default=(-180.0, 180.0),
        metavar=("MIN_DEG", "MAX_DEG"),
    )
    ap.add_argument("--settle-steps", type=int, default=0)
    ap.add_argument("--run-chute-slide", action="store_true")
    ap.add_argument("--backend", choices=("classic", "filament"), default="classic")
    ap.add_argument("--camera", default="overhead")
    ap.add_argument("--render-grid", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    spec = TankSpawnSpec(
        mode=TankSpawnMode(args.mode),
        x_range=tuple(args.x_range) if args.x_range is not None else None,
        y_range=tuple(args.y_range) if args.y_range is not None else None,
        yaw_range_deg=tuple(args.yaw_range),
    )

    records: list[dict[str, Any]] = []
    grid_frames: list[tuple[str, np.ndarray]] = []
    failures = 0

    with TankDeflashTask(TaskConfig(gripper_mode=args.gripper)) as task:
        for i in range(args.num_samples):
            cur_seed = int(args.seed) + i
            task.reset(seed=cur_seed, randomize=False, tank_spawn=spec)
            slide_info = None
            if args.run_chute_slide and spec.mode == TankSpawnMode.CHUTE_RANDOM:
                slide_info = task.wait_for_tank_slide_down()
            for _ in range(max(0, int(args.settle_steps))):
                task.step()

            sp = task.last_spawn_pose
            assert sp is not None
            pos_now = task.data.xpos[task.tank_body].copy()
            yaw_now_deg = float(math.degrees(task.tank_yaw()))
            tilt_deg = _tank_tilt_deg(task)
            bad_con = _count_tank_obstacle_contacts(task)
            broken = int(task.metrics.broken)

            ok = broken == 0 and bad_con == 0 and (
                spec.mode == TankSpawnMode.CHUTE_RANDOM and not args.run_chute_slide
                or tilt_deg < 2.0
            )
            if not ok:
                failures += 1

            rec = {
                "seed": cur_seed,
                "mode": sp.mode.value,
                "attempts": sp.attempts,
                "spawn_xy": [round(float(sp.pos[0]), 4), round(float(sp.pos[1]), 4)],
                "spawn_yaw_deg": round(float(math.degrees(sp.yaw_rad)), 2),
                "settled_xyz": [round(float(v), 4) for v in pos_now],
                "settled_yaw_deg": round(yaw_now_deg, 2),
                "tilt_deg": round(tilt_deg, 3),
                "broken_seams": broken,
                "bad_contacts": bad_con,
                "ok": ok,
            }
            if slide_info is not None:
                rec["slide"] = slide_info
            records.append(rec)
            print(
                f"[{i + 1:02d}/{args.num_samples:02d}] seed={cur_seed:3d} "
                f"xy=({rec['settled_xyz'][0]:+.3f}, {rec['settled_xyz'][1]:+.3f}) "
                f"yaw={rec['settled_yaw_deg']:+6.1f}d att={sp.attempts:2d} "
                f"tilt={tilt_deg:.2f}d broken={broken} bad_con={bad_con}"
            )

            if args.render_grid is not None:
                rgb = task.render(
                    camera=args.camera, width=480, height=360, backend=args.backend
                )
                label = (
                    f"s={cur_seed} xy=({rec['settled_xyz'][0]:.2f},{rec['settled_xyz'][1]:.2f}) "
                    f"yaw={rec['settled_yaw_deg']:+.0f}d tilt={tilt_deg:.1f}d"
                )
                grid_frames.append((label, rgb))

    if args.render_grid is not None:
        _render_contact_sheet(grid_frames, args.render_grid)
        print(f"Saved contact sheet -> {args.render_grid}")

    xs = [r["settled_xyz"][0] for r in records]
    ys = [r["settled_xyz"][1] for r in records]
    yaws = [r["settled_yaw_deg"] for r in records]
    summary = {
        "gripper_mode": args.gripper,
        "mode": spec.mode.value,
        "num_samples": len(records),
        "failures": failures,
        "x_range_observed": [round(min(xs), 4), round(max(xs), 4)] if xs else [],
        "y_range_observed": [round(min(ys), 4), round(max(ys), 4)] if ys else [],
        "yaw_deg_range_observed": [round(min(yaws), 2), round(max(yaws), 2)] if yaws else [],
        "samples": records,
    }
    print(
        f"Summary ({args.gripper}, {spec.mode.value}): "
        f"{len(records) - failures}/{len(records)} ok | "
        f"x=[{min(xs):.3f}, {max(xs):.3f}] (span {max(xs) - min(xs):.3f} m) | "
        f"y=[{min(ys):.3f}, {max(ys):.3f}] (span {max(ys) - min(ys):.3f} m) | "
        f"yaw=[{min(yaws):.1f}, {max(yaws):.1f}] deg (span {max(yaws) - min(yaws):.1f} deg)"
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved JSON summary -> {args.json_out}")
    if failures > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
