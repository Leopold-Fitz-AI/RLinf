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

"""Robot-only sensor specs, workspace ROI, and zero-privilege pose types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class StereoRGBDIntrinsics:
    """Rectified pinhole intrinsics for 0980 head stereo RGB-D stream.

    Measured directly on live Cruzr S2 #0980 (ROS2 Humble):
      - ``/robot/topic/rdap/stereo_color_sensor_camera``: 960x576 bgr8 (16.7 Hz)
      - ``/robot/topic/rdap/stereo_depth_sensor_camera``: 960x576 16UC1 mm (16.6 Hz, 90.2% valid)
      - Frame: ``stereo_left_rectified_optical_frame``, pixel-aligned.
    """

    width: int = 960
    height: int = 576
    fx: float = 383.61
    fy: float = 383.61
    cx: float = 457.48
    cy: float = 192.91
    # Native 960x768 MuJoCo head_cam (fovy=90.06 deg -> fx=fy=383.60) row offset
    # that yields cy = 768/2 - 191 = 193.0 (matching 192.91 within 0.1 px).
    sim_full_height: int = 768
    sim_row_offset: int = 191
    sim_col_offset: int = 23  # shifts centered 480.0 -> 457.0 (matching 457.48)


DEFAULT_STEREO_INTRINSICS_0980 = StereoRGBDIntrinsics()


@dataclass(frozen=True)
class DepthNoiseDRSpec:
    """Realistic 0980 stereo depth dropout, edge-artifact, and range-noise DR."""

    enabled: bool = True
    hole_dropout_frac: float = 0.08
    patch_dropout_count: int = 12
    patch_radius_px: int = 8
    edge_grad_thresh_m: float = 0.045
    edge_dropout_prob: float = 0.65
    sigma_base_m: float = 0.002
    sigma_quad_m: float = 0.003
    z_min_m: float = 0.35
    z_max_m: float = 3.50


@dataclass(frozen=True)
class StationWorkspaceROI:
    """Robot-base-frame workspace filter for table RANSAC & tank segmentation.

    Expressed strictly in the robot's own mobile-base frame ``(fwd, left, z_world)``
    so the localizer works identically on South and West stances without hardcoding
    any scene-specific tank pose.
    """

    fwd_min_m: float = 0.42
    fwd_max_m: float = 1.65
    lat_abs_max_m: float = 0.85
    table_z_min_m: float = 0.65
    table_z_max_m: float = 0.94
    tank_h_min_m: float = 0.045
    tank_h_max_m: float = 0.365
    # Broad horizontal search bounds for tank body points above table (robot base frame).
    tank_fwd_min_m: float = 0.46
    tank_fwd_max_m: float = 1.55
    tank_lat_abs_max_m: float = 0.72


@dataclass(frozen=True)
class TablePlaneEstimate:
    """Zero-privilege RANSAC tabletop plane estimate in world frame."""

    z_table_m: float
    table_normal: tuple[float, float, float]
    plane_point_w: tuple[float, float, float]
    inlier_count: int
    inlier_rmse_m: float

    def height_above_table(self, pts_w: np.ndarray) -> np.ndarray:
        """Signed height [m] of ``(..., 3)`` world points above the estimated table plane."""
        n = np.asarray(self.table_normal, dtype=np.float64).reshape(3)
        p0 = np.asarray(self.plane_point_w, dtype=np.float64).reshape(3)
        return (np.asarray(pts_w, dtype=np.float64) - p0) @ n

    def z_at_xy(self, x: float, y: float) -> float:
        """Evaluate local table top height Z [m] at world ``(x, y)``."""
        nx, ny, nz = self.table_normal
        px, py, pz = self.plane_point_w
        if abs(nz) < 1e-6:
            return float(self.z_table_m)
        return float(pz - (nx * (float(x) - px) + ny * (float(y) - py)) / nz)


@dataclass(frozen=True)
class TankPoseEstimate:
    """Zero-privilege 4-DoF ``(x, y, z_table_m, yaw)`` tank pose estimate."""

    xy_m: tuple[float, float]
    yaw_rad: float
    z_table_m: float
    table_normal: tuple[float, float, float]
    confidence: float
    stage: Literal["head_rgbd", "wrist_rgb_refined"]
    icp_rmse_m: float = 0.0
    inlier_ratio: float = 0.0
    num_tank_points: int = 0
    table_plane: TablePlaneEstimate | None = None


def wrap_angle_pi(angle_rad: float) -> float:
    """Wrap angle to ``(-pi, pi]``."""
    return float((float(angle_rad) + np.pi) % (2.0 * np.pi) - np.pi)


def shortest_arc_z_to_normal(normal: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix mapping world ``+Z`` onto unit upward ``normal``."""
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(n))
    if not np.isfinite(norm) or norm < 1e-9:
        return np.eye(3, dtype=np.float64)
    n = n / norm
    if n[2] < 0.0:
        n = -n
    axis = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), n)
    sin_a = float(np.linalg.norm(axis))
    if sin_a <= 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = axis / sin_a
    cos_a = float(np.clip(n[2], -1.0, 1.0))
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return (np.eye(3, dtype=np.float64) + sin_a * K + (1.0 - cos_a) * (K @ K)).astype(
        np.float64
    )
