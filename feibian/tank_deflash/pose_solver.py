# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""First-principles SE(2) pose solver and canonical pre-image funnel planner.

Maps arbitrary tank poses on the stainless workbench back into the compact
pre-images where the clean ``south_nav`` peeling primitives operate with zero
table/stop collisions, and transforms base stations and peel waypoints in the
live tank frame so motion geometry is SE(2)-invariant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def wrap_angle_rad(ang: float) -> float:
    """Wrap angle in radians to ``[-pi, pi]``."""
    return float((ang + np.pi) % (2.0 * np.pi) - np.pi)


def wrap_angle_deg(ang: float) -> float:
    """Wrap angle in degrees to ``[-180, 180]``."""
    return float((ang + 180.0) % 360.0 - 180.0)


@dataclass(frozen=True)
class TankPoseSE2:
    """Planar SE(2) pose of the fuel tank on the workbench."""

    x: float
    y: float
    yaw: float  # radians

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)

    @property
    def yaw_deg(self) -> float:
        return float(np.rad2deg(self.yaw))

    def rot2(self) -> np.ndarray:
        c, s = float(np.cos(self.yaw)), float(np.sin(self.yaw))
        return np.array([[c, -s], [s, c]], dtype=np.float64)

    def to_world_xy(self, local_xy: np.ndarray | tuple[float, float]) -> np.ndarray:
        return self.xy + self.rot2() @ np.asarray(local_xy, dtype=np.float64)[:2]

    def to_local_xy(self, world_xy: np.ndarray | tuple[float, float]) -> np.ndarray:
        return self.rot2().T @ (np.asarray(world_xy, dtype=np.float64)[:2] - self.xy)

    def to_world_dir(self, local_dir: np.ndarray | tuple[float, float]) -> np.ndarray:
        v = self.rot2() @ np.asarray(local_dir, dtype=np.float64)[:2]
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-9 else np.array([1.0, 0.0], dtype=np.float64)

    @classmethod
    def from_task(cls, task: Any) -> TankPoseSE2:
        pos = task.data.xpos[task.tank_body]
        return cls(x=float(pos[0]), y=float(pos[1]), yaw=float(task.tank_yaw()))


@dataclass(frozen=True)
class WorkspaceBounds:
    """Collision-free corridor limits derived directly from scene layout."""

    table_x_min: float = 0.34
    table_x_max: float = 1.60
    table_y_min: float = -0.82
    table_y_max: float = 0.78
    table_z: float = 0.817
    west_base_x: tuple[float, float] = (-0.28, 0.04)
    west_base_y: tuple[float, float] = (-0.75, 0.16)
    south_base_x: tuple[float, float] = (0.36, 1.35)
    south_base_y: tuple[float, float] = (-1.65, -1.14)
    staging_se2: tuple[float, float, float] = (-0.22, -1.30, float(np.pi / 4.0))
    plc_x_wall: float = 1.69

    @classmethod
    def from_layout(cls, layout: dict[str, Any]) -> WorkspaceBounds:
        tx0 = float(layout.get("table_front", 0.34))
        tdepth = float(layout.get("table_depth", 1.26))
        ty_rng = layout.get("table_y_range", [-0.82, 0.78])
        tz = float(layout.get("table_height", 0.817))
        y_conv_safe = float(
            layout.get("left_conveyor", {}).get("safe_base_y_max", 0.16)
        )
        return cls(
            table_x_min=tx0,
            table_x_max=tx0 + tdepth,
            table_y_min=float(ty_rng[0]),
            table_y_max=float(ty_rng[1]),
            table_z=tz,
            west_base_x=(-0.28, min(0.04, tx0 - 0.30)),
            west_base_y=(-0.75, y_conv_safe),
            south_base_x=(tx0 + 0.02, min(1.35, tx0 + tdepth - 0.25)),
            south_base_y=(-1.65, float(ty_rng[0]) - 0.32),
            staging_se2=(-0.22, -1.30, float(np.pi / 4.0)),
            plc_x_wall=1.69,
        )

    def is_over_table(self, xy: np.ndarray | tuple[float, float], margin_m: float = 0.05) -> bool:
        """Return True when ``xy`` lies above ``table_top`` (within ``margin_m``)."""
        x, y = float(xy[0]), float(xy[1])
        return (
            (self.table_x_min - margin_m) <= x <= (self.table_x_max + margin_m)
            and (self.table_y_min - margin_m) <= y <= (self.table_y_max + margin_m)
        )


@dataclass(frozen=True)
class CanonicalBox:
    """Axis-aligned SE(2) pre-image box for a manipulation phase."""

    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    yaw_min_deg: float
    yaw_max_deg: float
    x_target: float
    y_target: float
    yaw_target_deg: float

    def contains(self, pose: TankPoseSE2) -> bool:
        yd = pose.yaw_deg
        return (
            self.x_min <= pose.x <= self.x_max
            and self.y_min <= pose.y <= self.y_max
            and self.yaw_min_deg <= yd <= self.yaw_max_deg
        )

    def error_to_box(self, pose: TankPoseSE2) -> tuple[float, float, float]:
        """Signed offset (ex, ey, eyaw_deg) required to move pose into the box."""
        ex = 0.0
        if pose.x < self.x_min:
            ex = self.x_target - pose.x
        elif pose.x > self.x_max:
            ex = self.x_target - pose.x
        ey = 0.0
        if pose.y < self.y_min:
            ey = self.y_target - pose.y
        elif pose.y > self.y_max:
            ey = self.y_target - pose.y
        yd = pose.yaw_deg
        eyaw = 0.0
        if yd < self.yaw_min_deg or yd > self.yaw_max_deg:
            eyaw = wrap_angle_deg(self.yaw_target_deg - yd)
        return ex, ey, eyaw


# Nominal Phase 1 landing is [0.8957, -0.2818, 19.9 deg]; this pre-image guarantees
# 12-24 cm free-air south overhang of the -Y flash and < 1 mm dual-arm south IK reach.
PHASE1_PREIMAGE = CanonicalBox(
    name="phase1_neg_y",
    x_min=0.80,
    x_max=1.12,
    y_min=-0.36,
    y_max=-0.22,
    yaw_min_deg=10.0,
    yaw_max_deg=27.0,
    x_target=0.92,
    y_target=-0.285,
    yaw_target_deg=19.0,
)

# Nominal Phase 3 start is [0.864, -0.170, 59.3 deg]; this pre-image exposes +Y cleanly
# toward the west corridor with zero table_front_rail or conveyor interference.
PHASE3_PREIMAGE = CanonicalBox(
    name="phase3_pos_y",
    x_min=0.78,
    x_max=0.98,
    y_min=-0.30,
    y_max=-0.04,
    yaw_min_deg=56.0,
    yaw_max_deg=70.0,
    x_target=0.87,
    y_target=-0.16,
    yaw_target_deg=61.0,
)

# Nominal reference tank poses for exact machine-precision backward compatibility
NOMINAL_PHASE1_POSE = TankPoseSE2(x=0.8957, y=-0.2818, yaw=float(np.deg2rad(19.90)))
NOMINAL_PHASE3_POSE = TankPoseSE2(x=0.8640, y=-0.1700, yaw=float(np.deg2rad(59.28)))


@dataclass(frozen=True)
class FunnelStrokePlan:
    """Single closed-loop sidewall stroke planned to funnel tank into a CanonicalBox."""

    mode: str  # "traction_drag" | "normal_push"
    arm: str
    bx: float
    by: float
    bw: float
    p_hit_xy: np.ndarray
    normal_dir_xy: np.ndarray
    push_or_drag_dir_xy: np.ndarray
    y_loc: float
    z_world: float
    z_unload_m: float
    max_steps: int
    base_x_bounds: tuple[float, float]
    base_y_bounds: tuple[float, float]
    stop_axis: str  # "y_south" | "y_north" | "yaw_ccw" | "yaw_cw" | "x_east" | "box"
    stop_value: float
    reason: str


def solve_base_station_se2(
    pose: TankPoseSE2,
    local_offset_xy: tuple[float, float],
    local_yaw_offset_deg: float,
    bounds: WorkspaceBounds,
    corridor: str,
    *,
    yaw_bounds_deg: tuple[float, float] | None = None,
    x_bounds_override: tuple[float, float] | None = None,
    y_bounds_override: tuple[float, float] | None = None,
) -> tuple[float, float, float]:
    """Transform a canonical tank-frame base pose into world SE(2) and project to C_free."""
    p_w = pose.to_world_xy(local_offset_xy)
    bw_deg = wrap_angle_deg(pose.yaw_deg + local_yaw_offset_deg)
    if corridor == "south":
        xb = x_bounds_override or bounds.south_base_x
        yb = y_bounds_override or bounds.south_base_y
        if yaw_bounds_deg is None:
            yaw_bounds_deg = (82.0, 128.0)
    elif corridor == "west":
        xb = x_bounds_override or bounds.west_base_x
        yb = y_bounds_override or bounds.west_base_y
        if yaw_bounds_deg is None:
            yaw_bounds_deg = (-24.0, 32.0)
    else:
        raise ValueError(f"Unknown corridor '{corridor}'; expected 'south' or 'west'")

    bx = float(np.clip(float(p_w[0]), xb[0], xb[1]))
    by = float(np.clip(float(p_w[1]), yb[0], yb[1]))
    bw_deg_c = float(np.clip(bw_deg, yaw_bounds_deg[0], yaw_bounds_deg[1]))
    return bx, by, float(np.deg2rad(bw_deg_c))


def transform_nominal_point_se2(
    live_pose: TankPoseSE2,
    nominal_pose: TankPoseSE2,
    nominal_world_xyz: np.ndarray | tuple[float, float, float],
    *,
    x_bounds: tuple[float, float] = (-0.28, 1.50),
    y_bounds: tuple[float, float] = (-1.50, 0.55),
    z_bounds: tuple[float, float] = (0.55, 1.56),
) -> np.ndarray:
    """SE(2)-invariant map of a nominal world XYZ waypoint to the live tank frame.

    When ``live_pose == nominal_pose``, reproduces ``nominal_world_xyz`` exactly.
    """
    p_nom = np.asarray(nominal_world_xyz, dtype=np.float64)
    p_loc_xy = nominal_pose.to_local_xy(p_nom[:2])
    p_live_xy = live_pose.to_world_xy(p_loc_xy)
    return np.array(
        [
            float(np.clip(float(p_live_xy[0]), x_bounds[0], x_bounds[1])),
            float(np.clip(float(p_live_xy[1]), y_bounds[0], y_bounds[1])),
            float(np.clip(float(p_nom[2]), z_bounds[0], z_bounds[1])),
        ],
        dtype=np.float64,
    )


def transform_nominal_base_se2(
    live_pose: TankPoseSE2,
    nominal_pose: TankPoseSE2,
    nominal_base_se2: tuple[float, float, float],
    bounds: WorkspaceBounds,
    corridor: str,
    *,
    yaw_bounds_deg: tuple[float, float] | None = None,
    x_bounds_override: tuple[float, float] | None = None,
    y_bounds_override: tuple[float, float] | None = None,
) -> tuple[float, float, float]:
    """SE(2)-invariant map of a nominal world base station (x, y, yaw_deg) into C_free."""
    nx, ny, nyaw_deg = nominal_base_se2
    loc_xy = nominal_pose.to_local_xy((nx, ny))
    loc_yaw_deg = wrap_angle_deg(nyaw_deg - nominal_pose.yaw_deg)
    return solve_base_station_se2(
        live_pose,
        (float(loc_xy[0]), float(loc_xy[1])),
        loc_yaw_deg,
        bounds,
        corridor,
        yaw_bounds_deg=yaw_bounds_deg,
        x_bounds_override=x_bounds_override,
        y_bounds_override=y_bounds_override,
    )


def plan_funnel_stroke(
    pose: TankPoseSE2,
    box: CanonicalBox,
    bounds: WorkspaceBounds,
    *,
    thermal_state: str = "warm",
    adhesion_level: str = "nominal",
    stroke_index: int = 0,
) -> FunnelStrokePlan | None:
    """Plan one closed-loop flash-free ``-X`` sidewall stroke toward ``box``.

    Returns ``None`` when ``pose`` is already inside ``box``.
    """
    if box.contains(pose):
        return None

    ex, ey, eyaw = box.error_to_box(pose)
    tz = bounds.table_z
    is_adh = str(adhesion_level).lower() != "off"
    inward_n = pose.to_world_dir((1.0, 0.0))  # points from -X sidewall into tank body

    # Priority 1: Phase 3 closed-loop East recentering (while -X wall faces +X!) + CCW rotation funnel
    if box.name == "phase3_pos_y":
        # If tank drifted far west (x < 0.72, e.g. heavy cooled x=0.67) BEFORE rotating,
        # push pure East first while yaw < 40 deg so the -X wall is perpendicular to +X!
        if pose.x < 0.72 and pose.yaw_deg < 40.0:
            y_loc = 0.02  # near CoM -> pure +X translation without spinning away
            d_push = pose.to_world_dir((1.0, 0.0))
            p_hit = pose.to_world_xy((-0.235, y_loc))
            bx = float(np.clip(float(p_hit[0]) - 0.64, -0.28, -0.02))
            by = float(np.clip(float(p_hit[1]) + 0.16, -0.60, 0.12))
            return FunnelStrokePlan(
                mode="normal_push",
                arm="R",
                bx=bx,
                by=by,
                bw=float(np.deg2rad(+16.0)),
                p_hit_xy=p_hit,
                normal_dir_xy=inward_n,
                push_or_drag_dir_xy=d_push,
                y_loc=y_loc,
                z_world=tz + 0.142,
                z_unload_m=0.0,
                max_steps=165,
                base_x_bounds=(-0.28, -0.02),
                base_y_bounds=(-0.60, 0.14),
                stop_axis="x_east",
                stop_value=0.81,
                reason=f"phase3_pre_east(x={pose.x:.3f},yaw={pose.yaw_deg:.1f})",
            )

        if pose.yaw_deg < box.yaw_min_deg:
            y_loc = -0.22 if pose.yaw_deg < 35.0 else -0.16
            d_push = np.array([0.97, 0.24], dtype=np.float64)
            d_push /= float(np.linalg.norm(d_push))
            p_hit = pose.to_world_xy((-0.235, y_loc))
            bx_off = 0.68 if is_adh else 0.62
            bx = float(np.clip(float(p_hit[0]) - bx_off, -0.28, -0.02))
            by = float(np.clip(float(p_hit[1]) + 0.18, -0.72, 0.12))
            z_w = tz + (0.134 if (is_adh and thermal_state == "warm" and stroke_index == 0) else 0.142)
            # Account for tabletop sliding coast (~4-6 deg) so stroke 0 lands dead-center at ~59-61 deg
            if stroke_index == 0:
                stop_yaw = 55.5 if (is_adh and thermal_state == "warm") else 53.5
            else:
                stop_yaw = 55.5
            return FunnelStrokePlan(
                mode="normal_push",
                arm="R",
                bx=bx,
                by=by,
                bw=float(np.deg2rad(+24.0)),
                p_hit_xy=p_hit,
                normal_dir_xy=inward_n,
                push_or_drag_dir_xy=d_push,
                y_loc=y_loc,
                z_world=z_w,
                z_unload_m=0.0,
                max_steps=165,
                base_x_bounds=(-0.28, -0.02),
                base_y_bounds=(-0.72, 0.14),
                stop_axis="yaw_ccw",
                stop_value=stop_yaw
                + box.yaw_target_deg
                - PHASE3_PREIMAGE.yaw_target_deg,
                reason=f"phase3_ccw(yaw={pose.yaw_deg:.1f},x={pose.x:.3f})",
            )

        # Once yaw >= 56 deg and x >= 0.72, Phase 3 SE(2) station solver handles the rest cleanly
        return None

    # Priority 2: Phase 1 Gate 0 funneling into PHASE1_PREIMAGE
    # 2a) Y out of overhang window (north-stranded high-mu OR south-stop low-mu)
    if pose.y > box.y_max or pose.y < box.y_min:
        go_south = pose.y > box.y_max
        drag_sign = -1.0 if go_south else 1.0
        # Slight moment-arm bias keeps yaw centered inside [10, 27] deg during drag
        if go_south:
            y_loc = 0.05 if pose.yaw_deg > 18.0 else -0.04
        else:
            y_loc = 0.06 if pose.yaw_deg > 21.0 else -0.04
        p_hit = pose.to_world_xy((-0.235, y_loc))
        # Stay close enough to -X wall for effortless reach even if tank sits at x~0.95
        bx = float(np.clip(float(p_hit[0]) - 0.62, -0.26, 0.04))
        by = float(np.clip(float(p_hit[1]) + 0.18, -0.68, 0.15))
        bw_deg = 8.0 if go_south else 14.0
        return FunnelStrokePlan(
            mode="traction_drag",
            arm="R",
            bx=bx,
            by=by,
            bw=float(np.deg2rad(bw_deg)),
            p_hit_xy=p_hit,
            normal_dir_xy=inward_n,
            push_or_drag_dir_xy=np.array([0.0, drag_sign], dtype=np.float64),
            y_loc=y_loc,
            z_world=tz + 0.136,
            z_unload_m=0.008 if go_south else 0.005,
            max_steps=190,
            base_x_bounds=(-0.26, 0.04),
            base_y_bounds=(-0.70, 0.16),
            stop_axis="y_south" if go_south else "y_north",
            stop_value=box.y_target + (0.015 if go_south else -0.015),
            reason=f"phase1_y_drag({'south' if go_south else 'north'},y={pose.y:.3f})",
        )

    # 2b) Yaw out of [10, 27] deg
    if pose.yaw_deg > box.yaw_max_deg or pose.yaw_deg < box.yaw_min_deg:
        go_cw = pose.yaw_deg > box.yaw_max_deg
        y_loc = +0.20 if go_cw else -0.22
        d_push = np.array([0.96, -0.25 if go_cw else +0.25], dtype=np.float64)
        d_push /= float(np.linalg.norm(d_push))
        p_hit = pose.to_world_xy((-0.235, y_loc))
        bx = float(np.clip(float(p_hit[0]) - 0.62, -0.26, 0.04))
        by = float(np.clip(float(p_hit[1]) + 0.18, -0.58, 0.15))
        return FunnelStrokePlan(
            mode="normal_push",
            arm="R",
            bx=bx,
            by=by,
            bw=float(np.deg2rad(12.0 if go_cw else 20.0)),
            p_hit_xy=p_hit,
            normal_dir_xy=inward_n,
            push_or_drag_dir_xy=d_push,
            y_loc=y_loc,
            z_world=tz + 0.140,
            z_unload_m=0.0,
            max_steps=110,
            base_x_bounds=(-0.26, 0.04),
            base_y_bounds=(-0.60, 0.16),
            stop_axis="yaw_cw" if go_cw else "yaw_ccw",
            stop_value=box.yaw_target_deg + (2.0 if go_cw else -2.0),
            reason=f"phase1_yaw({'cw' if go_cw else 'ccw'},yaw={pose.yaw_deg:.1f})",
        )

    # 2c) X too far west
    if pose.x < box.x_min:
        y_loc = 0.0
        d_push = np.array([1.0, 0.0], dtype=np.float64)
        p_hit = pose.to_world_xy((-0.235, y_loc))
        bx = float(np.clip(float(p_hit[0]) - 0.62, -0.26, 0.04))
        by = float(np.clip(float(p_hit[1]) + 0.18, -0.56, 0.15))
        return FunnelStrokePlan(
            mode="normal_push",
            arm="R",
            bx=bx,
            by=by,
            bw=float(np.deg2rad(14.0)),
            p_hit_xy=p_hit,
            normal_dir_xy=inward_n,
            push_or_drag_dir_xy=d_push,
            y_loc=y_loc,
            z_world=tz + 0.140,
            z_unload_m=0.0,
            max_steps=110,
            base_x_bounds=(-0.26, 0.04),
            base_y_bounds=(-0.58, 0.16),
            stop_axis="x_east",
            stop_value=box.x_min + 0.04,
            reason=f"phase1_x_east(x={pose.x:.3f})",
        )

    return None
