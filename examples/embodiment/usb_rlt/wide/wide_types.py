# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Shared robot-only types, workstation constants, and module contracts for wide placement."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
from scipy.spatial.transform import Rotation

# Nominal physical workstation table calibration prior (robot base frame, meters).
# True table height/tilt may deviate from this stale prior; zero object/socket/holder pose.
TABLE_BOX_POS: np.ndarray = np.array(
    [0.61578359973315044, -0.010508039244378133, 0.78921131364973629], dtype=np.float64
)
TABLE_BOX_QUAT_WXYZ: np.ndarray = np.array(
    [0.99981297521467827, -0.00014544175780621012, -0.0083323527242279861, -0.017451800398446606],
    dtype=np.float64,
)
TABLE_BOX_HALF_EXTENTS: np.ndarray = np.array(
    [0.30000002682209, 0.60000002384186, 0.01579087967993], dtype=np.float64
)
TABLE_ROT: np.ndarray = Rotation.from_quat(
    [TABLE_BOX_QUAT_WXYZ[1], TABLE_BOX_QUAT_WXYZ[2], TABLE_BOX_QUAT_WXYZ[3], TABLE_BOX_QUAT_WXYZ[0]]
).as_matrix().astype(np.float64)
TABLE_NORMAL: np.ndarray = TABLE_ROT[:, 2].copy()
TABLE_TOP_CENTER: np.ndarray = TABLE_BOX_POS + TABLE_BOX_HALF_EXTENTS[2] * TABLE_NORMAL

Z_TABLE_TOP: float = float(TABLE_TOP_CENTER[2])
TABLE_X_MIN: float = 0.3158
TABLE_X_MAX: float = 0.9158
TABLE_Y_MIN: float = -0.6105
TABLE_Y_MAX: float = 0.5895


def table_z_at(x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
    """Return static tilted workbench top-surface height Z [m] at world (x, y)."""
    z = TABLE_TOP_CENTER[2] - (
        TABLE_NORMAL[0] * (x - TABLE_TOP_CENTER[0]) + TABLE_NORMAL[1] * (y - TABLE_TOP_CENTER[1])
    ) / TABLE_NORMAL[2]
    return float(z) if np.isscalar(x) and np.isscalar(y) else z

# Physical clearance heights above table for collision-free transit and overhead inspection.
# Note: plug_h81_stub top sits at 0.8801 m, while finger collision bottoms sit at tcp_z + 0.0277 m,
# so z_inspect = 0.875 m gives +22.6 mm finger-bottom clearance above the upright plug.
Z_PLUG_TOP_MAX: float = 0.8801
Z_HOLDER_INSPECT: float = 0.875
Z_HOLDER_HOVER: float = 0.832
Z_SOCKET_TRANSIT: float = 0.865
Z_SOCKET_INSPECT: float = 0.865
Z_SOCKET_MOUTH_HOVER: float = 0.828
Z_CLEAR_ABOVE_PLUG: float = 0.885
Z_STAGING_HIGH: float = 0.920

# Table-relative height offsets and blind-transit safety margins for uncalibrated Z/tilt.
BLIND_TABLE_Z_SAFETY_PAD_M: float = 0.030
Z_HOLDER_INSPECT_BLIND_MIN: float = 0.903
Z_HOLDER_INSPECT_REL_M: float = 0.088
Z_HOLDER_HOVER_REL_M: float = 0.0307
Z_SOCKET_INSPECT_REL_M: float = 0.075
Z_SOCKET_TRANSIT_REL_M: float = 0.078
Z_SOCKET_HOVER_REL_M: float = 0.0267
Z_CLEAR_ABOVE_PLUG_REL_M: float = 0.082
Z_OVER_TABLE_FLOOR_REL_M: float = 0.071

# Canonical downward wide-grasp tool orientation (matches demo rotvec ~ [0.04, pi, 0]):
#   tool +X = -X_world (Dex1-1 finger pinch axis)
#   tool +Y = +Y_world (wrist camera mounted at +62.5 mm along +Y_tool)
#   tool +Z = -Z_world (insertion axis pointing straight downward)
R_TOOL_NOM: np.ndarray = np.diag([-1.0, 1.0, -1.0]).astype(np.float64)


def shortest_arc_z_to_normal(normal: np.ndarray) -> np.ndarray:
    """Return shortest-arc 3x3 rotation mapping world ``+Z`` onto unit ``normal`` (zero Z-yaw)."""
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    n_norm = float(np.linalg.norm(n))
    if not np.isfinite(n_norm) or n_norm < 1e-9:
        return np.eye(3, dtype=np.float64)
    n = n / n_norm
    if n[2] < 0.0:
        n = -n
    axis = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), n)
    sin_a = float(np.linalg.norm(axis))
    if sin_a <= 1e-12:
        return np.eye(3, dtype=np.float64)
    ang = float(np.arctan2(sin_a, float(n[2])))
    return Rotation.from_rotvec((axis / sin_a) * ang).as_matrix().astype(np.float64)


# Shortest-arc tilt rotation mapping world +Z onto nominal TABLE_NORMAL (zero Z-yaw shift).
R_TABLE_TILT: np.ndarray = shortest_arc_z_to_normal(TABLE_NORMAL)

# Align +Z_tool with -table_normal and P1/P2/P5/P9 axial trajectories with ±table_normal.
ALIGN_TOOL_TO_TABLE_NORMAL: bool = True


def resolve_table_normal(
    target_est: TargetEstimate2D | None = None,
    table_normal_override: tuple[float, float, float] | np.ndarray | None = None,
) -> np.ndarray:
    """Resolve unit upward local tabletop normal from explicit override, ``target_est``, or prior."""
    cand = table_normal_override
    if cand is None and target_est is not None:
        cand = getattr(target_est, "table_normal", None)
    if cand is not None:
        arr = np.asarray(cand, dtype=np.float64).reshape(3)
        nrm = float(np.linalg.norm(arr))
        if np.all(np.isfinite(arr)) and nrm > 1e-6:
            arr = arr / nrm
            return (-arr if arr[2] < 0.0 else arr).astype(np.float64)
    return TABLE_NORMAL.copy()


def tool_axial_axis(
    align_table_normal: bool | None = None,
    *,
    table_normal: tuple[float, float, float] | np.ndarray | None = None,
) -> np.ndarray:
    """Return unit upward insertion/withdraw axis (+table_normal when aligned, else +Z_world)."""
    use_tilt = ALIGN_TOOL_TO_TABLE_NORMAL if align_table_normal is None else bool(align_table_normal)
    if not use_tilt:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return resolve_table_normal(table_normal_override=table_normal)


def target_rotation_from_yaw(
    yaw_rad: float,
    base_rotation: np.ndarray | None = None,
    *,
    align_table_normal: bool | None = None,
    table_normal: tuple[float, float, float] | np.ndarray | None = None,
) -> np.ndarray:
    """Build world-frame downward tool rotation matrix for a tabletop target yaw.

    Args:
        yaw_rad: Target yaw rotation about +Z_world in radians relative to canonical pose.
        base_rotation: Optional 3x3 canonical downward tool rotation (defaults to ``R_TOOL_NOM``).
        align_table_normal: If True (defaults to ``ALIGN_TOOL_TO_TABLE_NORMAL``), tilt the
            resulting orientation so ``+Z_tool`` aligns with ``-table_normal`` with zero Z-yaw offset.
        table_normal: Optional estimated unit upward tabletop normal (defaults to ``TABLE_NORMAL``).

    Returns:
        3x3 rotation matrix aligning ``+Z_tool`` downward along ``-table_normal`` (or ``-Z_world``).
    """
    base = R_TOOL_NOM if base_rotation is None else np.asarray(base_rotation, dtype=np.float64)
    rot = Rotation.from_euler("z", float(yaw_rad), degrees=False).as_matrix() @ base
    use_tilt = ALIGN_TOOL_TO_TABLE_NORMAL if align_table_normal is None else bool(align_table_normal)
    if use_tilt:
        r_tilt = (
            R_TABLE_TILT
            if table_normal is None
            else shortest_arc_z_to_normal(resolve_table_normal(table_normal_override=table_normal))
        )
        rot = r_tilt @ rot
    return rot.astype(np.float64)


@dataclass(frozen=True)
class TargetEstimate2D:
    """Zero-privilege tabletop pose estimate from pure RGB perception + robot FK."""

    xy_m: tuple[float, float]
    yaw_rad: float
    confidence: float
    stage: Literal["coarse_front", "fine_wrist"]
    holder_center_xy_m: tuple[float, float] | None = None
    occupied_slot_idx: int | None = None
    reproj_err_px: float = 0.0
    z_table_m: float | None = None
    table_normal: tuple[float, float, float] | None = None

    def as_xyz(self, z_m: float) -> np.ndarray:
        """Return 3D world-frame target point at height ``z_m``."""
        return np.array([float(self.xy_m[0]), float(self.xy_m[1]), float(z_m)], dtype=np.float64)


def resolve_table_z(
    xy_m: tuple[float, float] | np.ndarray,
    target_est: TargetEstimate2D | None = None,
    z_table_override: float | None = None,
) -> float:
    """Resolve local workbench top-surface height Z [m] at ``xy_m``.

    Uses explicit finite ``z_table_override`` if provided, else duck-typed finite
    ``target_est.z_table_m`` from RGB localization, else the nominal ``table_z_at`` prior.
    """
    if z_table_override is not None:
        z_ov = float(z_table_override)
        if np.isfinite(z_ov):
            return z_ov
    if target_est is not None:
        z_est = getattr(target_est, "z_table_m", None)
        if z_est is not None:
            z_f = float(z_est)
            if np.isfinite(z_f):
                return z_f
    return float(table_z_at(float(xy_m[0]), float(xy_m[1])))


@dataclass(frozen=True)
class TransitStatus:
    """Real-time progress and robot-only clearance status of a coarse transit plan."""

    active: bool = False
    arrived: bool = False
    pos_err_m: float = float("inf")
    rot_err_rad: float = float("inf")
    joint_err_rad: float = float("inf")
    min_interarm_m: float = float("inf")
    waypoint_idx: int = 0
    num_waypoints: int = 0
    reason: str = ""


@dataclass
class TransitPlan:
    """Collision-free, inter-arm-safe joint-space waypoint plan for right-arm transit."""

    waypoints_q: list[np.ndarray]
    description: str
    max_dq_rad: float = 0.026
    hold_usb: bool = False
    target_pos_m: np.ndarray | None = None
    target_R: np.ndarray | None = None
    target_q: np.ndarray | None = None
    min_planned_interarm_m: float = float("inf")
    min_planned_self_m: float = float("inf")
    wp_idx: int = 0
    step_count: int = 0
    arrive_pos_tol_m: float | None = None
    arrive_rot_tol_rad: float | None = None
    wp_advance_tol_rad: float = 0.045
    metadata: dict = field(default_factory=dict)


class WideLocalizerProtocol(Protocol):
    """Interface implemented by ``wide_rgb_localizer.py`` (strictly RGB + robot FK)."""

    def localize_coarse_front(
        self,
        task,
        obs: dict,
    ) -> tuple[TargetEstimate2D, TargetEstimate2D]:
        """Stage A: Return ``(holder_plug_est, socket_est)`` from front RGB + robot FK."""
        ...

    def refine_overhead_wrist(
        self,
        task,
        obs: dict,
        target_kind: Literal["holder", "socket"],
        coarse_est: TargetEstimate2D,
    ) -> TargetEstimate2D:
        """Stage B: Refine overhead target estimate from wrist RGB + robot FK."""
        ...


class LocalSkillProtocol(Protocol):
    """Uniform interface for local contact/vision precision phases (P1/P2, P4, P7)."""

    def reset_phase(
        self,
        phase: int,
        obs: dict,
        task,
        target_est: TargetEstimate2D | None = None,
    ) -> None:
        """Reset phase-local buffers when entering a local manipulation phase."""
        ...

    def compute_action(
        self,
        phase: int,
        step: int,
        obs: dict,
        task,
        fq_margin: np.ndarray,
        fq_slam_guard: bool,
        target_est: TargetEstimate2D | None = None,
    ) -> np.ndarray:
        """Return bounded 8D robot action ``[q_right(7), grip(1)]``."""
        ...
