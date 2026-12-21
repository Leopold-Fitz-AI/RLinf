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

"""Zero-privilege Stage A head stereo RGB-D localizer & Stage B 128x128 wrist ROI.

Strict zero-privilege Red Line:
  - Uses ONLY calibrated head stereo RGB-D (960x576, fx=fy=383.61, cx=457.48, cy=192.91),
    robot-only camera extrinsics (``head_cam``), robot base SE(2), and the static rigid
    SX12-2 CAD mesh file (``tank_body.obj``).
  - ZERO reads of any scene tank, flash, clip, or table body/geom pose or ``eq_active``.
  - Works identically on live 0980 ROS2 ``16UC1`` depth frames and simulated MuJoCo depth
    with realistic ~10% hole dropout + edge noise DR.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from .deflash_types import (
    DEFAULT_STEREO_INTRINSICS_0980,
    DepthNoiseDRSpec,
    StationWorkspaceROI,
    StereoRGBDIntrinsics,
    TablePlaneEstimate,
    TankPoseEstimate,
    shortest_arc_z_to_normal,
    wrap_angle_pi,
)

try:
    from rlinf.utils.logging import get_logger as _get_rlinf_logger

    _LOGGER = _get_rlinf_logger()
except Exception:
    _LOGGER = logging.getLogger("se2_small_net.rgbd_localizer")

DEFAULT_TANK_CAD_OBJ = (
    Path(__file__).resolve().parent.parent / "assets/tank/tank_body.obj"
)
ALLOWED_ROBOT_CAMERAS: tuple[str, ...] = ("head_cam", "L_wrist_cam", "R_wrist_cam")
ROBOT_SELF_FILTER_BODIES: tuple[str, ...] = (
    "torso_link",
    "waist_yaw_link",
    "head_yaw_link",
    "head_pitch_link",
    "L_shoulder_pitch_link",
    "L_shoulder_roll_link",
    "L_shoulder_yaw_link",
    "L_elbow_roll_link",
    "L_elbow_yaw_link",
    "L_wrist_pitch_link",
    "L_wrist_roll_link",
    "L_sixforce_link",
    "L_pgc_base_link",
    "L_finger1_link",
    "L_finger2_link",
    "R_shoulder_pitch_link",
    "R_shoulder_roll_link",
    "R_shoulder_yaw_link",
    "R_elbow_roll_link",
    "R_elbow_yaw_link",
    "R_wrist_pitch_link",
    "R_wrist_roll_link",
    "R_sixforce_link",
    "R_pgc_base_link",
    "R_finger1_link",
    "R_finger2_link",
)


def extract_robot_self_filter_centers(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> np.ndarray:
    """Return ``(K, 3)`` world positions of robot-only torso/arm/gripper links for self-filtering.

    Reads STRICTLY robot-owned link names in ``ROBOT_SELF_FILTER_BODIES`` (zero object/table
    reads; on real 0980 hardware, computed identically from ``/joint_states`` + robot URDF FK).
    """
    centers: list[np.ndarray] = []
    for bname in ROBOT_SELF_FILTER_BODIES:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            centers.append(np.asarray(data.xpos[bid], dtype=np.float64).copy())
    if not centers:
        return np.zeros((0, 3), dtype=np.float64)
    return np.stack(centers, axis=0)


def filter_robot_self_points(
    pts_w: np.ndarray,
    robot_link_centers_w: np.ndarray | None,
    *,
    exclusion_radius_m: float = 0.13,
) -> np.ndarray:
    """Remove depth points falling inside robot arm/hand/torso self-filter spheres."""
    if (
        pts_w.size == 0
        or robot_link_centers_w is None
        or len(robot_link_centers_w) == 0
    ):
        return pts_w
    centers = np.asarray(robot_link_centers_w, dtype=np.float64).reshape(-1, 3)
    # Vectorized squared-distance check: (N, 1, 3) - (1, K, 3) -> (N, K)
    r2 = float(exclusion_radius_m) ** 2
    keep = np.ones(len(pts_w), dtype=bool)
    # Process in chunks to keep peak memory tiny
    chunk = 4096
    for start in range(0, len(pts_w), chunk):
        sub = pts_w[start : start + chunk]
        d2 = np.sum((sub[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        keep[start : start + chunk] = np.min(d2, axis=1) > r2
    return pts_w[keep]


def _voxel_downsample(pts: np.ndarray, voxel_size_m: float) -> np.ndarray:
    """Deterministic centroid voxel downsampling of ``(N, 3)`` points."""
    if pts.size == 0 or voxel_size_m <= 0.0:
        return np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    keys = np.floor(pts / float(voxel_size_m)).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    n_vox = int(inv.max()) + 1
    out = np.zeros((n_vox, 3), dtype=np.float64)
    counts = np.bincount(inv, minlength=n_vox).astype(np.float64)
    for dim in range(3):
        out[:, dim] = np.bincount(inv, weights=pts[:, dim], minlength=n_vox) / counts
    return out


def load_sx12_tank_cad_template(
    obj_path: Path | str = DEFAULT_TANK_CAD_OBJ,
    *,
    voxel_size_m: float = 0.016,
    min_z_m: float = 0.045,
) -> np.ndarray:
    """Load static rigid SX12-2 CAD upper-surface point template in canonical tank frame.

    Returns ``(M, 3)`` float64 points with ``z >= min_z_m`` (resting surface ``z = 0``).
    Contains ZERO scene-specific pose information.
    """
    path = Path(obj_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Expected static SX12-2 CAD mesh at {path}, file not found."
        )
    verts: list[tuple[float, float, float]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    arr = np.asarray(verts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
        raise ValueError(f"Loaded empty or malformed OBJ mesh from {path}: {arr.shape}")
    upper = arr[arr[:, 2] >= float(min_z_m)]
    return _voxel_downsample(upper, voxel_size_m=voxel_size_m)


def extract_robot_camera_extrinsics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str = "head_cam",
) -> tuple[np.ndarray, np.ndarray]:
    """Read robot-only camera ``(pos_w, xmat_w)`` for an allowed robot camera."""
    if cam_name not in ALLOWED_ROBOT_CAMERAS:
        raise ValueError(
            f"Camera {cam_name!r} not in allowed robot cameras {ALLOWED_ROBOT_CAMERAS}"
        )
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        raise KeyError(f"Robot camera {cam_name!r} not found in MjModel.")
    pos_w = np.asarray(data.cam_xpos[cid], dtype=np.float64).copy()
    xmat_w = np.asarray(data.cam_xmat[cid], dtype=np.float64).reshape(3, 3).copy()
    return pos_w, xmat_w


def backproject_depth_to_world(
    depth_m: np.ndarray,
    cam_pos_w: np.ndarray,
    cam_xmat_w: np.ndarray,
    intrinsics: StereoRGBDIntrinsics = DEFAULT_STEREO_INTRINSICS_0980,
    *,
    stride: int = 2,
    z_min_m: float = 0.35,
    z_max_m: float = 3.50,
) -> np.ndarray:
    """Back-project rectified stereo depth ``(H, W)`` meters into 3D world coordinates.

    ``cam_xmat_w`` follows MuJoCo/OpenGL camera convention where columns are
    ``(+right, +up, +back)`` in world frame; optical frame is ``(+right, +down, +forward)``.
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    h, w = depth.shape
    s = max(1, int(stride))
    d_sub = depth[::s, ::s]
    valid = np.isfinite(d_sub) & (d_sub >= float(z_min_m)) & (d_sub <= float(z_max_m))
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float64)

    vs, us = np.nonzero(valid)
    u_px = (us * s).astype(np.float64)
    v_px = (vs * s).astype(np.float64)
    z = d_sub[vs, us]

    x_opt = (u_px - float(intrinsics.cx)) * z / float(intrinsics.fx)
    y_opt = (v_px - float(intrinsics.cy)) * z / float(intrinsics.fy)
    pts_opt = np.stack([x_opt, y_opt, z], axis=-1)

    # OpenGL camera columns are (+X_right, +Y_up, -Z_forward); flip Y and Z to optical frame.
    r_w_opt = np.asarray(cam_xmat_w, dtype=np.float64).reshape(3, 3) @ np.diag(
        [1.0, -1.0, -1.0]
    )
    pos = np.asarray(cam_pos_w, dtype=np.float64).reshape(3)
    return pts_opt @ r_w_opt.T + pos


def apply_stereo_depth_dr(
    depth_m: np.ndarray,
    noise_spec: DepthNoiseDRSpec,
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject realistic 0980 stereo depth holes, edge dropout, and range noise."""
    out = np.asarray(depth_m, dtype=np.float32).copy()
    valid = (
        np.isfinite(out)
        & (out >= float(noise_spec.z_min_m))
        & (out <= float(noise_spec.z_max_m))
    )
    out[~valid] = 0.0
    if not noise_spec.enabled or not np.any(valid):
        return out

    h, w = out.shape
    # 1. Depth-discontinuity flying-pixel dropout at object edges
    if noise_spec.edge_grad_thresh_m > 0.0 and noise_spec.edge_dropout_prob > 0.0:
        gx = np.abs(np.diff(out, axis=1, prepend=out[:, :1]))
        gy = np.abs(np.diff(out, axis=0, prepend=out[:1, :]))
        edge_mask = (gx > noise_spec.edge_grad_thresh_m) | (
            gy > noise_spec.edge_grad_thresh_m
        )
        drop_edge = edge_mask & (rng.random((h, w)) < noise_spec.edge_dropout_prob)
        out[drop_edge] = 0.0

    # 2. Correlated specular/textureless stereo patch dropouts (~2-4% area)
    for _ in range(max(0, int(noise_spec.patch_dropout_count))):
        cy = int(rng.integers(0, h))
        cx = int(rng.integers(0, w))
        rad = int(rng.integers(3, max(4, int(noise_spec.patch_radius_px) + 1)))
        y0, y1 = max(0, cy - rad), min(h, cy + rad)
        x0, x1 = max(0, cx - rad), min(w, cx + rad)
        out[y0:y1, x0:x1] = 0.0

    # 3. Random pixel hole dropout (~8-10% total invalid, matching live 90.2% valid rate)
    if noise_spec.hole_dropout_frac > 0.0:
        out[rng.random((h, w)) < float(noise_spec.hole_dropout_frac)] = 0.0

    # 4. Stereo disparity range noise sigma(z) = sigma_base + sigma_quad * z^2
    still_valid = out > 0.0
    if np.any(still_valid):
        z_v = out[still_valid]
        sigma = float(noise_spec.sigma_base_m) + float(noise_spec.sigma_quad_m) * (
            z_v * z_v
        )
        noisy = z_v + rng.normal(0.0, 1.0, size=z_v.shape).astype(np.float32) * sigma
        noisy = np.where(
            (noisy >= float(noise_spec.z_min_m)) & (noisy <= float(noise_spec.z_max_m)),
            noisy,
            0.0,
        )
        out[still_valid] = noisy
    return out


class SimHeadRGBDStream:
    """Simulated 0980 960x576 stereo RGB-D stream rendered from MuJoCo ``head_cam``.

    Renders native ``960x768`` (``fovy=90.06 deg`` -> ``fx=fy=383.60``) and crops to
    ``960x576`` matching live 0980 ``fx=fy=383.61, cx=457.48, cy=192.91``.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        intrinsics: StereoRGBDIntrinsics = DEFAULT_STEREO_INTRINSICS_0980,
        noise_spec: DepthNoiseDRSpec | None = None,
    ) -> None:
        self.model = model
        self.intrinsics = intrinsics
        self.noise_spec = noise_spec if noise_spec is not None else DepthNoiseDRSpec()
        # Ensure offscreen framebuffer is large enough for 960x768 stereo depth render.
        render_w = int(intrinsics.width) + abs(int(intrinsics.sim_col_offset)) * 2
        render_h = int(intrinsics.sim_full_height)
        self._render_w = render_w
        self._render_h = render_h
        if int(model.vis.global_.offwidth) < render_w:
            model.vis.global_.offwidth = render_w
        if int(model.vis.global_.offheight) < render_h:
            model.vis.global_.offheight = render_h

        self._opt = mujoco.MjvOption()
        self._opt.geomgroup[3] = 0
        self._renderer = mujoco.Renderer(model, height=render_h, width=render_w)

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None

    def capture(
        self,
        data: mujoco.MjData,
        *,
        rng: np.random.Generator | None = None,
        with_rgb: bool = False,
    ) -> dict[str, Any]:
        """Render one 960x576 metric depth frame (plus optional RGB) & robot camera pose."""
        cam_pos_w, cam_xmat_w = extract_robot_camera_extrinsics(
            self.model, data, "head_cam"
        )
        r0 = int(self.intrinsics.sim_row_offset)
        r1 = r0 + int(self.intrinsics.height)
        # Centered full width has cx_raw = _render_w / 2 = width/2 + |sim_col_offset|.
        # Cropping starting at c0 = 2 * sim_col_offset shifts cx_crop to width/2 - sim_col_offset.
        c0 = max(0, 2 * int(self.intrinsics.sim_col_offset))
        c1 = c0 + int(self.intrinsics.width)

        self._renderer.enable_depth_rendering()
        self._renderer.update_scene(data, camera="head_cam", scene_option=self._opt)
        raw_depth = np.asarray(self._renderer.render(), dtype=np.float32)
        depth_crop = np.ascontiguousarray(raw_depth[r0:r1, c0:c1])
        self._renderer.disable_depth_rendering()

        rgb_crop: np.ndarray | None = None
        if with_rgb:
            self._renderer.update_scene(data, camera="head_cam", scene_option=self._opt)
            raw_rgb = np.asarray(self._renderer.render(), dtype=np.uint8)
            rgb_crop = np.ascontiguousarray(raw_rgb[r0:r1, c0:c1, :])

        if rng is None:
            rng = np.random.default_rng(0)
        depth_noisy = apply_stereo_depth_dr(depth_crop, self.noise_spec, rng)

        return {
            "depth_m": depth_noisy,
            "depth_clean_m": depth_crop,
            "rgb": rgb_crop,
            "cam_pos_w": cam_pos_w,
            "cam_xmat_w": cam_xmat_w,
            "robot_link_centers_w": extract_robot_self_filter_centers(self.model, data),
            "intrinsics": self.intrinsics,
        }


def render_wrist_roi_128(
    rgb_640x480: np.ndarray,
    *,
    roi_size: int = 128,
    crop_span_px: int = 256,
    center_uv_frac: tuple[float, float] = (0.50, 0.58),
) -> np.ndarray:
    """Extract centered eye-in-hand ``(3, 128, 128)`` uint8 CHW ROI from 640x480 D405 RGB.

    Preserves pixel-level crispness around the jaw/flash contact zone without squashing
    the full frame into a coarse 224x224 global image.
    """
    from PIL import Image

    img = np.asarray(rgb_640x480, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got shape {img.shape}")
    h, w, _ = img.shape
    span = min(int(crop_span_px), h, w)
    half = span // 2
    cu = int(round(w * float(center_uv_frac[0])))
    cv = int(round(h * float(center_uv_frac[1])))
    x0 = max(0, min(w - span, cu - half))
    y0 = max(0, min(h - span, cv - half))
    crop = img[y0 : y0 + span, x0 : x0 + span, :]
    if span != roi_size:
        resample = getattr(Image, "Resampling", Image).BILINEAR
        crop = np.asarray(
            Image.fromarray(crop, mode="RGB").resize(
                (int(roi_size), int(roi_size)), resample=resample
            ),
            dtype=np.uint8,
        )
    return np.ascontiguousarray(crop.transpose(2, 0, 1))


def _world_to_base_fwd_lat(
    pts_w: np.ndarray, base_se2: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Project ``(N, 3)`` world points into robot-base ``(fwd, left)`` coordinates."""
    bx, by, byaw = float(base_se2[0]), float(base_se2[1]), float(base_se2[2])
    c, s = math.cos(byaw), math.sin(byaw)
    dx = pts_w[:, 0] - bx
    dy = pts_w[:, 1] - by
    fwd = c * dx + s * dy
    lat = -s * dx + c * dy
    return fwd, lat


def _largest_2d_cluster(pts_w: np.ndarray, cell_m: float = 0.030) -> np.ndarray:
    """Keep the largest 8-connected 2D spatial cluster to reject background/PLC clutter."""
    if len(pts_w) <= 32:
        return pts_w
    xy = pts_w[:, :2]
    origin = xy.min(axis=0)
    gx = np.floor((xy[:, 0] - origin[0]) / float(cell_m)).astype(np.int64)
    gy = np.floor((xy[:, 1] - origin[1]) / float(cell_m)).astype(np.int64)

    cell_to_indices: dict[tuple[int, int], list[int]] = {}
    for idx, (ix, iy) in enumerate(zip(gx.tolist(), gy.tolist())):
        cell_to_indices.setdefault((ix, iy), []).append(idx)

    visited: set[tuple[int, int]] = set()
    best_indices: list[int] = []
    for cell in cell_to_indices:
        if cell in visited:
            continue
        stack = [cell]
        visited.add(cell)
        comp_idx: list[int] = []
        while stack:
            cx, cy = stack.pop()
            comp_idx.extend(cell_to_indices[(cx, cy)])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nb = (cx + dx, cy + dy)
                    if nb in cell_to_indices and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        if len(comp_idx) > len(best_indices):
            best_indices = comp_idx
    return pts_w[np.asarray(best_indices, dtype=np.int64)]


class HeadRGBDTankLocalizer:
    """Zero-privilege Stage A table-plane RANSAC + SX12-2 3D SE(2) ICP tank localizer."""

    def __init__(
        self,
        tank_cad_obj: Path | str = DEFAULT_TANK_CAD_OBJ,
        *,
        intrinsics: StereoRGBDIntrinsics = DEFAULT_STEREO_INTRINSICS_0980,
        roi: StationWorkspaceROI | None = None,
        template_voxel_m: float = 0.015,
        crown_h_min_m: float = 0.165,
    ) -> None:
        self.intrinsics = intrinsics
        self.roi = roi if roi is not None else StationWorkspaceROI()
        self.crown_h_min_m = float(crown_h_min_m)
        # Register against the rigid upper tank crown (z >= 0.155 m), cleanly above the
        # deformable HDPE flash skirt (0.05..0.14 m) while preserving the strong -12 cm
        # crown asymmetry that disambiguates full 360-deg yaw.
        self.template_pts = load_sx12_tank_cad_template(
            tank_cad_obj,
            voxel_size_m=template_voxel_m,
            min_z_m=self.crown_h_min_m,
        )
        self._template_tree = cKDTree(self.template_pts)
        # Precompute top-crown high-point centroid (z >= 0.24 m) in tank local frame
        # for fast yaw disambiguation and partial-view translation centering.
        hi_mask = self.template_pts[:, 2] >= 0.24
        self._cad_high_xy = (
            self.template_pts[hi_mask, :2].mean(axis=0)
            if np.any(hi_mask)
            else np.zeros(2, dtype=np.float64)
        )

    def estimate_table_plane(
        self,
        pts_w: np.ndarray,
        base_se2: tuple[float, float, float],
        *,
        inlier_tol_m: float = 0.007,
        num_iters: int = 120,
        seed: int = 0,
    ) -> TablePlaneEstimate:
        """Fit workbench top plane ``(z_table_m, table_normal)`` via deterministic RANSAC."""
        fwd, lat = _world_to_base_fwd_lat(pts_w, base_se2)
        mask = (
            (fwd >= self.roi.fwd_min_m)
            & (fwd <= self.roi.fwd_max_m)
            & (np.abs(lat) <= self.roi.lat_abs_max_m)
            & (pts_w[:, 2] >= self.roi.table_z_min_m)
            & (pts_w[:, 2] <= self.roi.table_z_max_m)
        )
        cand = pts_w[mask]
        if len(cand) < 40:
            raise RuntimeError(
                f"Insufficient table-band depth points ({len(cand)} < 40) for plane RANSAC."
            )

        # Keep lower 45% of table-band points so tank body does not dominate plane proposals.
        z_cut = float(np.percentile(cand[:, 2], 45.0))
        low_cand = cand[cand[:, 2] <= z_cut + 0.025]
        if len(low_cand) < 30:
            low_cand = cand
        if len(low_cand) > 4000:
            step = max(1, len(low_cand) // 4000)
            low_cand = low_cand[::step]

        rng = np.random.default_rng(int(seed))
        n_pts = len(low_cand)
        best_inliers: np.ndarray | None = None
        best_count = -1

        for _ in range(int(num_iters)):
            idx = rng.choice(n_pts, size=3, replace=False)
            p0, p1, p2 = low_cand[idx[0]], low_cand[idx[1]], low_cand[idx[2]]
            normal = np.cross(p1 - p0, p2 - p0)
            n_norm = float(np.linalg.norm(normal))
            if n_norm < 1e-6:
                continue
            normal = normal / n_norm
            if normal[2] < 0.0:
                normal = -normal
            if normal[2] < 0.96:  # Reject non-horizontal planes (> ~16 deg tilt)
                continue
            dist = np.abs((low_cand - p0) @ normal)
            inliers = dist <= float(inlier_tol_m)
            cnt = int(np.count_nonzero(inliers))
            if cnt > best_count:
                best_count = cnt
                best_inliers = inliers

        if best_inliers is None or best_count < 15:
            z_med = float(np.median(low_cand[:, 2]))
            p_med = np.array(
                [
                    float(np.median(low_cand[:, 0])),
                    float(np.median(low_cand[:, 1])),
                    z_med,
                ],
                dtype=np.float64,
            )
            return TablePlaneEstimate(
                z_table_m=z_med,
                table_normal=(0.0, 0.0, 1.0),
                plane_point_w=(float(p_med[0]), float(p_med[1]), float(p_med[2])),
                inlier_count=int(len(low_cand)),
                inlier_rmse_m=float(np.std(low_cand[:, 2])),
            )

        # SVD least-squares refit on all inliers from full table-band cloud
        in_pts = low_cand[best_inliers]
        centroid = in_pts.mean(axis=0)
        _, _, vt = np.linalg.svd(in_pts - centroid, full_matrices=False)
        normal = vt[-1]
        if normal[2] < 0.0:
            normal = -normal
        normal = normal / max(float(np.linalg.norm(normal)), 1e-12)

        all_dist = np.abs((cand - centroid) @ normal)
        final_in = cand[all_dist <= float(inlier_tol_m)]
        if len(final_in) >= 20:
            centroid = final_in.mean(axis=0)
            _, _, vt = np.linalg.svd(final_in - centroid, full_matrices=False)
            normal = vt[-1]
            if normal[2] < 0.0:
                normal = -normal
            normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
            resid = (final_in - centroid) @ normal
            rmse = float(np.sqrt(np.mean(resid * resid)))
            in_cnt = int(len(final_in))
        else:
            resid = (in_pts - centroid) @ normal
            rmse = float(np.sqrt(np.mean(resid * resid)))
            in_cnt = int(len(in_pts))

        return TablePlaneEstimate(
            z_table_m=float(centroid[2]),
            table_normal=(float(normal[0]), float(normal[1]), float(normal[2])),
            plane_point_w=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
            inlier_count=in_cnt,
            inlier_rmse_m=rmse,
        )

    def segment_tank_points(
        self,
        pts_w: np.ndarray,
        plane: TablePlaneEstimate,
        base_se2: tuple[float, float, float],
        *,
        obs_voxel_m: float = 0.016,
        robot_link_centers_w: np.ndarray | None = None,
    ) -> np.ndarray:
        """Extract rigid upper-crown tank points (above deformable flash skirt & self-filtered)."""
        fwd, lat = _world_to_base_fwd_lat(pts_w, base_se2)
        h = plane.height_above_table(pts_w)
        mask = (
            (fwd >= self.roi.tank_fwd_min_m)
            & (fwd <= self.roi.tank_fwd_max_m)
            & (np.abs(lat) <= self.roi.tank_lat_abs_max_m)
            & (h >= self.crown_h_min_m)
            & (h <= self.roi.tank_h_max_m)
        )
        raw_tank = pts_w[mask]
        if robot_link_centers_w is not None and len(raw_tank) > 0:
            raw_tank = filter_robot_self_points(
                raw_tank, robot_link_centers_w, exclusion_radius_m=0.13
            )
        if len(raw_tank) < 40:
            raise RuntimeError(
                f"Insufficient segmented upper-crown tank points ({len(raw_tank)} < 40)."
            )
        down = _voxel_downsample(raw_tank, voxel_size_m=obs_voxel_m)
        return _largest_2d_cluster(down, cell_m=0.045)

    def _eval_se2_hypothesis(
        self,
        obs_tbl: np.ndarray,
        tx: float,
        ty: float,
        yaw: float,
        trim_frac: float = 0.85,
    ) -> float:
        """Trimmed mean squared 3D distance from observed tank points to static CAD template."""
        c, s = math.cos(yaw), math.sin(yaw)
        dx = obs_tbl[:, 0] - tx
        dy = obs_tbl[:, 1] - ty
        # Transform observed points into candidate tank local frame
        qx = c * dx + s * dy
        qy = -s * dx + c * dy
        q = np.stack([qx, qy, obs_tbl[:, 2]], axis=-1)
        dists, _ = self._template_tree.query(q, k=1)
        k_keep = max(16, int(round(len(dists) * float(trim_frac))))
        if k_keep < len(dists):
            kept = np.partition(dists, k_keep - 1)[:k_keep]
        else:
            kept = dists
        return float(np.mean(kept * kept))

    def _refine_se2_icp(
        self,
        obs_tbl: np.ndarray,
        tx: float,
        ty: float,
        yaw: float,
        *,
        max_iters: int = 20,
        trim_frac: float = 0.85,
        inlier_max_m: float = 0.045,
    ) -> tuple[float, float, float, float, float]:
        """Trimmed 3D-to-3D SE(2) ICP solving exact planar ``(tx, ty, yaw)`` on the table plane."""
        cx_t, cy_t, th = float(tx), float(ty), float(yaw)
        n_obs = len(obs_tbl)
        k_keep = max(20, int(round(n_obs * float(trim_frac))))
        last_rmse = float("inf")
        last_inlier_ratio = 0.0

        for _ in range(int(max_iters)):
            c, s = math.cos(th), math.sin(th)
            dx = obs_tbl[:, 0] - cx_t
            dy = obs_tbl[:, 1] - cy_t
            qx = c * dx + s * dy
            qy = -s * dx + c * dy
            q = np.stack([qx, qy, obs_tbl[:, 2]], axis=-1)

            dists, nn_idx = self._template_tree.query(q, k=1)
            if k_keep < n_obs:
                thresh = float(np.partition(dists, k_keep - 1)[k_keep - 1])
                thresh = min(thresh, float(inlier_max_m))
            else:
                thresh = float(inlier_max_m)
            in_mask = dists <= max(thresh, 0.015)
            if int(np.count_nonzero(in_mask)) < 16:
                order = np.argsort(dists)[: max(16, min(n_obs, k_keep))]
                in_mask = np.zeros(n_obs, dtype=bool)
                in_mask[order] = True

            # Closed-form 2D Kabsch solving R(yaw) @ p_cad_xy + t_xy ≈ p_obs_xy
            p_cad = self.template_pts[nn_idx[in_mask], :2]
            p_obs = obs_tbl[in_mask, :2]
            mu_cad = p_cad.mean(axis=0)
            mu_obs = p_obs.mean(axis=0)
            xc = p_cad - mu_cad
            xo = p_obs - mu_obs

            # Optimal 2D rotation angle minimizing sum ||R(yaw) xc_i - xo_i||^2
            cos_num = float(np.sum(xc[:, 0] * xo[:, 0] + xc[:, 1] * xo[:, 1]))
            sin_num = float(np.sum(xc[:, 0] * xo[:, 1] - xc[:, 1] * xo[:, 0]))
            new_th = math.atan2(sin_num, cos_num)
            cn, sn = math.cos(new_th), math.sin(new_th)
            rot_mu = np.array(
                [cn * mu_cad[0] - sn * mu_cad[1], sn * mu_cad[0] + cn * mu_cad[1]],
                dtype=np.float64,
            )
            new_t = mu_obs - rot_mu

            step_xy = math.hypot(float(new_t[0]) - cx_t, float(new_t[1]) - cy_t)
            step_yaw = abs(wrap_angle_pi(new_th - th))
            cx_t, cy_t, th = float(new_t[0]), float(new_t[1]), float(new_th)

            in_dists = dists[in_mask]
            last_rmse = float(np.sqrt(np.mean(in_dists * in_dists)))
            last_inlier_ratio = float(np.mean(dists <= 0.020))
            if step_xy < 1e-4 and step_yaw < 1e-4:
                break

        return cx_t, cy_t, wrap_angle_pi(th), last_rmse, last_inlier_ratio

    def localize(
        self,
        depth_m: np.ndarray,
        cam_pos_w: np.ndarray,
        cam_xmat_w: np.ndarray,
        base_se2: tuple[float, float, float],
        *,
        intrinsics: StereoRGBDIntrinsics | None = None,
        robot_link_centers_w: np.ndarray | None = None,
        stride: int = 2,
        ransac_seed: int = 0,
    ) -> TankPoseEstimate:
        """Estimate full 4-DoF tank pose ``(x, y, z_table_m, yaw)`` strictly from depth + robot FK."""
        intr = intrinsics if intrinsics is not None else self.intrinsics
        pts_w = backproject_depth_to_world(
            depth_m,
            cam_pos_w,
            cam_xmat_w,
            intr,
            stride=stride,
        )
        if len(pts_w) < 100:
            raise RuntimeError(
                f"Too few valid depth points ({len(pts_w)}) from head stereo camera."
            )

        plane = self.estimate_table_plane(pts_w, base_se2, seed=ransac_seed)
        tank_pts_w = self.segment_tank_points(
            pts_w,
            plane,
            base_se2,
            robot_link_centers_w=robot_link_centers_w,
        )

        # Express tank cloud in table-leveled coordinates: origin at plane_point_w, +Z along table_normal
        r_tilt = shortest_arc_z_to_normal(np.asarray(plane.table_normal))
        p0 = np.asarray(plane.plane_point_w, dtype=np.float64)
        obs_tbl = (
            tank_pts_w - p0
        ) @ r_tilt  # inverse of r_tilt maps table_normal -> +Z

        # Coarse heading via 2D PCA principal axis (long axis of SX12-2 is +Y in tank frame)
        xy = obs_tbl[:, :2]
        xy_mean = xy.mean(axis=0)
        cov = np.cov((xy - xy_mean).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        long_axis = eigvecs[:, int(np.argmax(eigvals))]  # unit vector along tank +/-Y
        # Tank +Y rotated by yaw gives (-sin(yaw), cos(yaw)) => yaw = atan2(-v_x, v_y)
        yaw_pca = math.atan2(-float(long_axis[0]), float(long_axis[1]))

        # Observed high-crown anchor (z >= 0.24 m) is visible from head_cam even under partial
        # near-side occlusion; aligning it to CAD's asymmetric crown (-0.12 m X) eliminates
        # the ~15 cm partial-view centroid bias immediately.
        hi_obs = obs_tbl[obs_tbl[:, 2] >= 0.24, :2]
        hi_anchor = hi_obs.mean(axis=0) if len(hi_obs) >= 12 else xy_mean

        # Robot forward unit vector in table-leveled XY to sweep possible occlusion shifts
        byaw = float(base_se2[2])
        u_fwd_xy = np.array([math.cos(byaw), math.sin(byaw)], dtype=np.float64)
        u_left_xy = np.array([-math.sin(byaw), math.cos(byaw)], dtype=np.float64)

        # Stage 1: Fast vectorized coarse grid over both 180-deg-opposite headings + crown-anchored
        # and forward-shifted translations (handles single-side occlusion cleanly).
        coarse_cands: list[tuple[float, float, float, float]] = []
        sub_obs = obs_tbl[:: max(1, len(obs_tbl) // 250)]
        for base_y in (yaw_pca, wrap_angle_pi(yaw_pca + math.pi)):
            for d_deg in (-20.0, -10.0, 0.0, 10.0, 20.0):
                cyaw = wrap_angle_pi(base_y + math.radians(d_deg))
                c, s = math.cos(cyaw), math.sin(cyaw)
                rot_cad_hi = np.array(
                    [
                        c * self._cad_high_xy[0] - s * self._cad_high_xy[1],
                        s * self._cad_high_xy[0] + c * self._cad_high_xy[1],
                    ],
                    dtype=np.float64,
                )
                # Center proposals: crown-anchored AND occlusion-compensated centroid shifts
                t_crown = hi_anchor - rot_cad_hi
                proposals = [
                    t_crown,
                    t_crown + 0.06 * u_fwd_xy,
                    t_crown - 0.06 * u_fwd_xy,
                ]
                for df in (0.04, 0.14, 0.22):
                    for dl in (-0.06, 0.0, 0.06):
                        proposals.append(xy_mean + df * u_fwd_xy + dl * u_left_xy)
                for t_prop in proposals:
                    sc = self._eval_se2_hypothesis(
                        sub_obs,
                        float(t_prop[0]),
                        float(t_prop[1]),
                        cyaw,
                        trim_frac=0.88,
                    )
                    coarse_cands.append((sc, float(t_prop[0]), float(t_prop[1]), cyaw))

        coarse_cands.sort(key=lambda item: item[0])

        # Stage 2: Refine top 4 distinct coarse seeds with two-stage trimmed ICP (coarse -> tight polish)
        refined: list[tuple[float, float, float, float, float, float]] = []
        used_seeds: list[tuple[float, float, float]] = []
        for _, tx0, ty0, y0 in coarse_cands:
            if any(
                math.hypot(tx0 - ux, ty0 - uy) < 0.04
                and abs(wrap_angle_pi(y0 - uyaw)) < 0.18
                for ux, uy, uyaw in used_seeds
            ):
                continue
            used_seeds.append((tx0, ty0, y0))
            tx_c, ty_c, y_c, _, _ = self._refine_se2_icp(
                obs_tbl,
                tx0,
                ty0,
                y0,
                max_iters=16,
                trim_frac=0.85,
                inlier_max_m=0.045,
            )
            tx_r, ty_r, y_r, rmse_r, inl_r = self._refine_se2_icp(
                obs_tbl,
                tx_c,
                ty_c,
                y_c,
                max_iters=18,
                trim_frac=0.78,
                inlier_max_m=0.022,
            )
            score_r = self._eval_se2_hypothesis(
                obs_tbl, tx_r, ty_r, y_r, trim_frac=0.80
            )
            refined.append((score_r, tx_r, ty_r, y_r, rmse_r, inl_r))
            if len(used_seeds) >= 4:
                break

        refined.sort(key=lambda item: item[0])
        _, tx_f, ty_f, yaw_f, rmse_f, inlier_ratio = refined[0]

        # Map refined table-frame tank origin back to world coordinates
        tank_origin_w = p0 + r_tilt @ np.array([tx_f, ty_f, 0.0], dtype=np.float64)
        z_local = plane.z_at_xy(float(tank_origin_w[0]), float(tank_origin_w[1]))

        # Confidence combines low ICP RMSE and high inlier fraction
        conf_rmse = float(np.clip(1.0 - rmse_f / 0.025, 0.0, 1.0))
        confidence = float(np.clip(0.5 * conf_rmse + 0.5 * inlier_ratio, 0.0, 1.0))

        return TankPoseEstimate(
            xy_m=(float(tank_origin_w[0]), float(tank_origin_w[1])),
            yaw_rad=wrap_angle_pi(yaw_f),
            z_table_m=float(z_local),
            table_normal=plane.table_normal,
            confidence=confidence,
            stage="head_rgbd",
            icp_rmse_m=float(rmse_f),
            inlier_ratio=float(inlier_ratio),
            num_tank_points=int(len(tank_pts_w)),
            table_plane=plane,
        )
