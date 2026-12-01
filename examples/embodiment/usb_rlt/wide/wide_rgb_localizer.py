# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Strictly zero-privileged-pose, RGB-only coarse-to-fine tabletop localizer.

All perception runs purely from calibrated RGB images (`front`, `wrist`) and robot-only
camera extrinsics (`task.rm`, `task.rd`) on the known static workbench plane. ZERO object,
socket, holder, or plug pose/state is ever read, and ZERO depth/segmentation channel is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import mujoco
import numpy as np

# Static workbench collision box geometry (constant across all scenes; robot's fixed table).
TABLE_BOX_POS = np.array(
    [0.61578359973315044, -0.010508039244378133, 0.78921131364973629], dtype=np.float64
)
TABLE_BOX_QUAT_WXYZ = np.array(
    [0.99981297521467827, -0.00014544175780621012, -0.0083323527242279861, -0.017451800398446606],
    dtype=np.float64,
)
TABLE_BOX_HALF_EXTENTS = np.array(
    [0.30000002682209, 0.60000002384186, 0.01579087967993], dtype=np.float64
)

# Known rigid CAD dimensions of the physical objects on the bench (never scene-specific poses).
HOLDER_WIDTH_M = 0.0546
HOLDER_DEPTH_M = 0.0488
HOLDER_HEIGHT_M = 0.0180
HOLDER_EDGE_HALF_W_M = 0.02700  # outer top-chamfer midpoint (flat top +-26.70 mm to wall +-27.30 mm)
HOLDER_EDGE_HALF_D_M = 0.02410  # outer top-chamfer midpoint (flat top +-23.80 mm to wall +-24.40 mm)
HOLDER_SLOT_RIM_Z_M = 0.01765  # bottom of 0.35 mm 45-deg slot top chamfer
HOLDER_SLOT_CHAMFER_M = 0.00035  # 45-deg slot top chamfer width (2.75 - 2.40 mm)
HOLDER_SLOT_FLOOR_Z_M = 0.00200  # recessed slot inner floor height above holder base
HOLDER_SLOT_WALL_Z_MARGIN_M = 0.00140  # symmetric depth inset from slot floor and top rim
HOLDER_PLUG_TIP_Z_M = 0.00540  # seated USB-A plug tip height above holder base (18.0 - 12.6 mm)
HOLDER_COL_X_M = np.array([-0.018, -0.006, 0.006, 0.018], dtype=np.float64)
HOLDER_ROW_Y_M = np.array([-0.011, 0.011], dtype=np.float64)
HOLDER_SLOT_XY_M = np.array(
    [(cx, ry) for ry in HOLDER_ROW_Y_M for cx in HOLDER_COL_X_M], dtype=np.float64
)  # (8, 2)
HOLDER_SLOT_W_M = 0.0048
HOLDER_SLOT_L_M = 0.0124

SOCKET_OUTER_RADIUS_M = 0.0298
SOCKET_TOP_HEIGHT_M = 0.02034
SOCKET_PORT_RECESS_HEIGHT_M = 0.01920  # effective optical plane of the recessed dark USB-A port opening
# Constant CAD offset between the dark visual USB-A cavity silhouette (biased toward -X_obj by the
# recessed bezel/tongue cavity) and the mechanical receptacle centerline in socket-local +X_obj.
SOCKET_WRIST_VIS_TO_PORT_X_M = 0.00060
SOCKET_PORT_W_M = 0.0048  # along socket short axis (+X_obj = S[:, 1])
SOCKET_PORT_L_M = 0.0122  # along socket long axis (+Y_obj = S[:, 0])

ALLOWED_CAMERAS = ("front", "wrist", "left_wrist")
HIRES_SIZE = 640


@dataclass(frozen=True)
class CameraParams:
    """Calibrated OpenGL pinhole camera extrinsics and vertical FOV."""

    pos: np.ndarray  # (3,) world position [m]
    xmat: np.ndarray  # (3, 3) columns = (right, up, back) in world frame
    fovy_deg: float


@dataclass(frozen=True)
class TargetEstimate2D:
    """SE(2) tabletop target estimate using canonical R_nom = diag(-1, 1, -1) yaw convention."""

    xy_m: tuple[float, float]  # world (x, y) [m] (occupied plug slot center or socket port center)
    yaw_rad: float  # yaw about +Z_world relative to R_nom = diag(-1, 1, -1), in (-pi/2, pi/2]
    confidence: float  # [0, 1]; < 0.5 signals low-confidence hold/retry
    stage: str  # "coarse_front" | "fine_wrist"
    holder_center_xy_m: tuple[float, float] | None = None
    occupied_slot_idx: int | None = None


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


TABLE_ROT = _quat_wxyz_to_rotmat(TABLE_BOX_QUAT_WXYZ)
TABLE_NORMAL = TABLE_ROT[:, 2].copy()
TABLE_TOP_CENTER = TABLE_BOX_POS + TABLE_BOX_HALF_EXTENTS[2] * TABLE_NORMAL


def table_z_at(x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
    """Return static workbench top-surface height Z [m] at world (x, y)."""
    z = TABLE_TOP_CENTER[2] - (
        TABLE_NORMAL[0] * (x - TABLE_TOP_CENTER[0]) + TABLE_NORMAL[1] * (y - TABLE_TOP_CENTER[1])
    ) / TABLE_NORMAL[2]
    return float(z) if np.isscalar(x) and np.isscalar(y) else z


def on_table_mask(x: np.ndarray, y: np.ndarray, margin_m: float = 0.0) -> np.ndarray:
    """Boolean mask of world (x, y) coordinates lying inside the static tabletop bounds."""
    z = table_z_at(x, y)
    pts = np.stack([x - TABLE_BOX_POS[0], y - TABLE_BOX_POS[1], z - TABLE_BOX_POS[2]], axis=-1)
    loc = pts @ TABLE_ROT
    return (np.abs(loc[..., 0]) <= (TABLE_BOX_HALF_EXTENTS[0] - margin_m)) & (
        np.abs(loc[..., 1]) <= (TABLE_BOX_HALF_EXTENTS[1] - margin_m)
    )


def wrap_half_pi(angle_rad: float) -> float:
    """Fold angle into (-pi/2, pi/2]."""
    return float((float(angle_rad) + 0.5 * np.pi) % np.pi - 0.5 * np.pi)


def project_world_points(
    pts_w: np.ndarray, cam: CameraParams, width: int, height: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (..., 3) world points into OpenGL pinhole camera pixels (u, v, depth)."""
    f = 0.5 * float(height) / np.tan(np.deg2rad(cam.fovy_deg) * 0.5)
    p_c = (pts_w - cam.pos) @ cam.xmat
    depth = -p_c[..., 2]
    safe_d = np.where(depth > 1e-6, depth, 1e-6)
    u = float(width) * 0.5 + f * (p_c[..., 0] / safe_d)
    v = float(height) * 0.5 - f * (p_c[..., 1] / safe_d)
    return u, v, depth


def extract_robot_camera_params(task, cam_name: str) -> CameraParams:
    """Read camera extrinsics/FOV strictly from robot-only model (task.rm, task.rd)."""
    if cam_name not in ALLOWED_CAMERAS:
        raise ValueError(f"Camera {cam_name!r} not in allowed robot cameras {ALLOWED_CAMERAS}")
    task.robot_forward()
    cid = task.rm.camera(cam_name).id
    return CameraParams(
        pos=np.asarray(task.rd.cam_xpos[cid], dtype=np.float64).copy(),
        xmat=np.asarray(task.rd.cam_xmat[cid], dtype=np.float64).reshape(3, 3).copy(),
        fovy_deg=float(task.rm.cam_fovy[cid]),
    )


def render_camera_rgb_hires(task, cam_name: str, size: int = HIRES_SIZE) -> np.ndarray:
    """Render brightness-faithful pure RGB image (size x size x 3 uint8, geomgroup[3]=0)."""
    if cam_name not in ALLOWED_CAMERAS:
        raise ValueError(f"Camera {cam_name!r} not in allowed robot cameras {ALLOWED_CAMERAS}")
    attr_r = f"_wide_rgb_renderer_{size}"
    attr_o = f"_wide_rgb_opt_{size}"
    rend = getattr(task, attr_r, None)
    if rend is None:
        rend = mujoco.Renderer(task.m, size, size)
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = 0
        setattr(task, attr_r, rend)
        setattr(task, attr_o, opt)
    opt = getattr(task, attr_o)
    rend.update_scene(task.d, camera=cam_name, scene_option=opt)
    raw = rend.render()
    br = float(getattr(task, "brightness", 1.0))
    if br != 1.0:
        return np.clip(raw.astype(np.float32) * br, 0.0, 255.0).astype(np.uint8)
    return np.asarray(raw, dtype=np.uint8).copy()


def close_wide_rgb_renderers(task) -> None:
    """Release any cached MuJoCo RGB renderers attached to task."""
    for attr in list(vars(task).keys()):
        if attr.startswith("_wide_rgb_renderer_"):
            rend = getattr(task, attr, None)
            if rend is not None:
                try:
                    rend.close()
                except Exception:
                    pass
                setattr(task, attr, None)


def _rectify_plane_patch(
    rgb: np.ndarray,
    cam: CameraParams,
    center_xy: tuple[float, float],
    yaw_rad: float,
    half_span_x_m: float,
    half_span_y_m: float,
    height_above_table_m: float,
    mm_per_px: float,
    *,
    mask_wrist_gripper: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Warp calibrated RGB onto an oriented metric orthophoto on z = table_z + height_above_table_m."""
    h_in, w_in = rgb.shape[:2]
    step_m = mm_per_px * 1e-3
    w_out = int(round(2.0 * half_span_x_m / step_m)) + 1
    h_out = int(round(2.0 * half_span_y_m / step_m)) + 1
    cx, cy = float(center_xy[0]), float(center_xy[1])
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    ex = np.array([c, s], dtype=np.float64)
    ey = np.array([-s, c], dtype=np.float64)

    corners_loc = np.array(
        [
            [-half_span_x_m, -half_span_y_m],
            [+half_span_x_m, -half_span_y_m],
            [+half_span_x_m, +half_span_y_m],
            [-half_span_x_m, +half_span_y_m],
        ],
        dtype=np.float64,
    )
    corners_xy = np.array([cx, cy]) + corners_loc[:, 0:1] * ex + corners_loc[:, 1:2] * ey
    corners_z = table_z_at(corners_xy[:, 0], corners_xy[:, 1]) + float(height_above_table_m)
    corners_w = np.column_stack([corners_xy, corners_z])
    u4, v4, d4 = project_world_points(corners_w, cam, w_in, h_in)
    if np.any(d4 <= 0.01):
        zeros_rgb = np.zeros((h_out, w_out, 3), dtype=np.uint8)
        zeros_m = np.zeros((h_out, w_out), dtype=bool)
        xs = np.zeros((h_out, w_out), dtype=np.float64)
        return zeros_rgb, zeros_m, xs, xs

    src_4 = np.column_stack([u4, v4]).astype(np.float32)
    dst_4 = np.array(
        [[0.0, 0.0], [w_out - 1.0, 0.0], [w_out - 1.0, h_out - 1.0], [0.0, h_out - 1.0]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src_4, dst_4)
    ortho = cv2.warpPerspective(
        rgb, H, (w_out, h_out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )

    src_valid = np.full((h_in, w_in), 255, dtype=np.uint8)
    src_valid[:3, :] = 0
    src_valid[-3:, :] = 0
    src_valid[:, :3] = 0
    src_valid[:, -3:] = 0
    if mask_wrist_gripper:
        lum_in = (
            0.299 * rgb[:, :, 0].astype(np.float32)
            + 0.587 * rgb[:, :, 1].astype(np.float32)
            + 0.114 * rgb[:, :, 2].astype(np.float32)
        )
        v_cut_hard = int(round(0.76 * h_in))
        v_cut_dark = int(round(0.67 * h_in))
        src_valid[v_cut_hard:, :] = 0
        med_in = float(np.median(lum_in[:v_cut_dark, :]))
        grip_dark = (lum_in < 0.30 * max(med_in, 20.0)) & (np.arange(h_in)[:, None] >= v_cut_dark)
        src_valid[grip_dark] = 0

    warped_valid = cv2.warpPerspective(
        src_valid, H, (w_out, h_out), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )

    lx = np.linspace(-half_span_x_m, half_span_x_m, w_out, dtype=np.float64)
    ly = np.linspace(-half_span_y_m, half_span_y_m, h_out, dtype=np.float64)
    gx, gy = np.meshgrid(lx, ly)
    wx = cx + gx * ex[0] + gy * ey[0]
    wy = cy + gx * ex[1] + gy * ey[1]
    tbl_ok = on_table_mask(wx, wy, margin_m=-0.002)
    valid = (warped_valid > 127) & tbl_ok
    return ortho, valid, wx, wy


def _estimate_wood_luminance_from_raw(rgb: np.ndarray) -> float:
    """Estimate warm wooden tabletop median luminance from full raw RGB (immune to white/gripper crop fill)."""
    rf = rgb[:, :, 0].astype(np.float32)
    gf = rgb[:, :, 1].astype(np.float32)
    bf = rgb[:, :, 2].astype(np.float32)
    lum = 0.299 * rf + 0.587 * gf + 0.114 * bf
    warmth = (rf - bf) / (lum + 10.0)
    # Warm wood planks always have positive R-B warmth and moderate-to-high luminance
    wood = (warmth > 0.085) & (warmth < 0.40) & (lum > 40.0) & (lum < 252.0)
    if int(np.count_nonzero(wood)) >= 200:
        return max(float(np.median(lum[wood])), 15.0)
    valid = (lum > 40.0) & (lum < 250.0)
    if np.any(valid):
        return max(float(np.percentile(lum[valid], 45)), 15.0)
    return 145.0


def _compute_white_plastic_maps(
    ortho_rgb: np.ndarray, valid_mask: np.ndarray, *, y_wood_ref: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute brightness-invariant white-plastic maps rejecting pale wood across brightness [0.75, 1.25].

    Wood grain reaches lum_norm ~ 1.20 with positive warmth; white PLA/ABS top faces reach
    lum_norm ~ 1.34-1.50 (or clip near 255 at brightness=1.25) with near-zero warmth and saturation.
    """
    rf = ortho_rgb[:, :, 0].astype(np.float32)
    gf = ortho_rgb[:, :, 1].astype(np.float32)
    bf = ortho_rgb[:, :, 2].astype(np.float32)
    lum = 0.299 * rf + 0.587 * gf + 0.114 * bf
    if not np.any(valid_mask):
        z = np.zeros_like(lum)
        return lum, z, z, np.zeros(valid_mask.shape, dtype=bool), 100.0
    if y_wood_ref is not None and y_wood_ref > 15.0:
        y_wood = float(y_wood_ref)
    else:
        y_wood = max(float(np.percentile(lum[valid_mask], 40)), 15.0)
    lum_norm = lum / y_wood
    warmth = (rf - bf) / (lum + 10.0)
    cmax = np.maximum(np.maximum(rf, gf), bf)
    cmin = np.minimum(np.minimum(rf, gf), bf)
    sat = (cmax - cmin) / (cmax + 10.0)

    # At brightness=1.25 white plastic clips to 255 while wood brightens; clipped neutral-white
    # pixels (lum >= 235, near-zero warmth & saturation) are unambiguously white plastic.
    s_lum_rel = np.clip((lum_norm - 1.18) / 0.20, 0.0, 1.0)
    s_lum_clip = np.clip((lum - 230.0) / 18.0, 0.0, 1.0)
    s_lum = np.maximum(s_lum_rel, s_lum_clip)
    s_warm = np.clip((0.078 - warmth) / 0.058, 0.0, 1.0)
    s_sat = np.clip((0.140 - sat) / 0.080, 0.0, 1.0)
    white_score = s_lum * np.minimum(s_warm, s_sat)
    white_score[~valid_mask] = 0.0
    white_mask = (
        valid_mask
        & ((lum_norm > 1.23) | (lum >= 236.0))
        & (warmth < 0.068)
        & (sat < 0.130)
    )
    return lum, lum_norm, white_score, white_mask, y_wood


def _make_holder_templates(
    mm_per_px: float, yaw_deg: float
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Build rotated holder outer-white mask, outside ring, and 8 individual slot masks."""
    step = mm_per_px * 1e-3
    half_px = int(np.ceil(0.041 / step))
    sz = 2 * half_px + 1
    coords = (np.arange(sz, dtype=np.float64) - half_px) * step
    gx, gy = np.meshgrid(coords, coords)
    rad = np.deg2rad(yaw_deg)
    c, s = np.cos(rad), np.sin(rad)
    lx = c * gx + s * gy
    ly = -s * gx + c * gy

    hw, hd = 0.5 * HOLDER_WIDTH_M, 0.5 * HOLDER_DEPTH_M
    inside = (np.abs(lx) <= hw) & (np.abs(ly) <= hd)
    outside_ring = (
        (np.abs(lx) <= hw + 0.006) & (np.abs(ly) <= hd + 0.006)
    ) & (~((np.abs(lx) <= hw + 0.0015) & (np.abs(ly) <= hd + 0.0015)))

    slots = []
    shw, shl = 0.5 * HOLDER_SLOT_W_M, 0.5 * HOLDER_SLOT_L_M
    for sx, sy in HOLDER_SLOT_XY_M:
        m = (np.abs(lx - sx) <= shw) & (np.abs(ly - sy) <= shl)
        slots.append(m.astype(np.float32))
    return inside.astype(np.float32), outside_ring.astype(np.float32), slots


def _score_holder_pose_coarse(
    white_score: np.ndarray,
    dark_map: np.ndarray,
    mm_per_px: float,
    yaw_degs: np.ndarray,
    search_radius_px: int,
) -> tuple[float, float, float, float]:
    """Coarse/medium 2D correlation search for holder (dx_px, dy_px, yaw_deg)."""
    h, w = white_score.shape
    cy0, cx0 = h // 2, w // 2
    best = (-1e9, 0.0, 0.0, 0.0)

    for yd in yaw_degs:
        inside, out_ring, slot_masks = _make_holder_templates(mm_per_px, float(yd))
        th, tw = inside.shape
        r = th // 2
        y0 = max(0, cy0 - search_radius_px - r)
        y1 = min(h, cy0 + search_radius_px + r + 1)
        x0 = max(0, cx0 - search_radius_px - r)
        x1 = min(w, cx0 + search_radius_px + r + 1)
        if (y1 - y0) < th or (x1 - x0) < tw:
            continue
        w_sub = white_score[y0:y1, x0:x1]
        d_sub = dark_map[y0:y1, x0:x1]

        all_slots = np.clip(np.sum(slot_masks, axis=0), 0.0, 1.0)
        white_face_mask = np.clip(inside - all_slots, 0.0, 1.0)
        n_face = max(float(white_face_mask.sum()), 1.0)
        n_ring = max(float(out_ring.sum()), 1.0)
        face_tmpl = (white_face_mask / n_face) - 0.90 * (out_ring / n_ring)
        resp_body = cv2.matchTemplate(w_sub, face_tmpl.astype(np.float32), cv2.TM_CCORR)

        slot_resps = []
        for sm in slot_masks:
            ns = max(float(sm.sum()), 1.0)
            slot_resps.append(cv2.matchTemplate(d_sub, (sm / ns).astype(np.float32), cv2.TM_CCORR))
        stack = np.stack(slot_resps, axis=0)
        top7_dark = (np.sum(stack, axis=0) - np.min(stack, axis=0)) / 7.0
        score_map = 1.0 * resp_body + 2.0 * top7_dark

        rh, rw = score_map.shape
        oy = np.arange(rh) + y0 + r - cy0
        ox = np.arange(rw) + x0 + r - cx0
        score_map = np.where(oy[:, None] ** 2 + ox[None, :] ** 2 <= search_radius_px ** 2, score_map, -1e9)

        idx = int(np.argmax(score_map))
        iy, ix = divmod(idx, rw)
        sc = float(score_map[iy, ix])
        if sc > best[0]:
            dx_sub = dy_sub = 0.0
            if 0 < ix < rw - 1:
                l, m, rr = float(score_map[iy, ix - 1]), sc, float(score_map[iy, ix + 1])
                den = l - 2.0 * m + rr
                if den < -1e-7 and l > -1e8 and rr > -1e8:
                    dx_sub = float(np.clip(0.5 * (l - rr) / den, -0.5, 0.5))
            if 0 < iy < rh - 1:
                u, m, dd = float(score_map[iy - 1, ix]), sc, float(score_map[iy + 1, ix])
                den = u - 2.0 * m + dd
                if den < -1e-7 and u > -1e8 and dd > -1e8:
                    dy_sub = float(np.clip(0.5 * (u - dd) / den, -0.5, 0.5))
            best = (sc, float(ox[ix]) + dx_sub, float(oy[iy]) + dy_sub, float(yd))

    return best[1], best[2], best[3], best[0]


# Precomputed sparse sample points in holder local frame [m] for ultra-fast sub-pixel refinement
def _build_holder_sparse_samples() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # 1) 8 slots: 5x9 interior sample grid per slot -> (8, 45, 2)
    su, sv = np.meshgrid(np.linspace(-0.0019, 0.0019, 5), np.linspace(-0.0054, 0.0054, 9))
    slot_pts = []
    for sx, sy in HOLDER_SLOT_XY_M:
        slot_pts.append(np.column_stack([su.ravel() + sx, sv.ravel() + sy]))
    slot_pts_arr = np.stack(slot_pts, axis=0)  # (8, 45, 2)

    # 2) Outer boundary inner/outer ring pairs around the 54.6 x 48.8 mm rectangle
    hw, hd = 0.5 * HOLDER_WIDTH_M, 0.5 * HOLDER_DEPTH_M
    in_pts, out_pts = [], []
    for xs in np.linspace(-hw + 0.003, hw - 0.003, 18):
        for sgn in (-1.0, 1.0):
            in_pts.append((xs, sgn * (hd - 0.0018)))
            out_pts.append((xs, sgn * (hd + 0.0028)))
    for ys in np.linspace(-hd + 0.003, hd - 0.003, 16):
        for sgn in (-1.0, 1.0):
            in_pts.append((sgn * (hw - 0.0018), ys))
            out_pts.append((sgn * (hw + 0.0028), ys))
    return slot_pts_arr, np.array(in_pts, dtype=np.float64), np.array(out_pts, dtype=np.float64)


_H_SLOT_PTS, _H_IN_PTS, _H_OUT_PTS = _build_holder_sparse_samples()


def _bilinear_sample(img: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    h, w = img.shape
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    fx = px - x0
    fy = py - y0
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    v00 = img[y0, x0]
    v10 = img[y0, x1]
    v01 = img[y1, x0]
    v11 = img[y1, x1]
    return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11)


def _refine_holder_sparse(
    white_score: np.ndarray,
    dark_map: np.ndarray,
    mm_per_px: float,
    dx_init_m: float,
    dy_init_m: float,
    yaw_init_deg: float,
) -> tuple[float, float, float, float]:
    """Vectorized 2-stage sub-pixel refinement (0.5mm/0.5deg -> 0.12mm/0.15deg) in < 5 ms."""
    h, w = white_score.shape
    cx0, cy0 = 0.5 * (w - 1), 0.5 * (h - 1)
    inv_step = 1.0 / (mm_per_px * 1e-3)

    best_dx, best_dy, best_yd, best_sc = dx_init_m, dy_init_m, yaw_init_deg, -1e9
    for dxy_span, dxy_step, y_span, y_step in [
        (0.0025, 0.0005, 2.5, 0.5),
        (0.0006, 0.00015, 0.6, 0.15),
    ]:
        dxs = np.arange(best_dx - dxy_span, best_dx + dxy_span + 1e-9, dxy_step)
        dys = np.arange(best_dy - dxy_span, best_dy + dxy_span + 1e-9, dxy_step)
        yds = np.arange(best_yd - y_span, best_yd + y_span + 1e-9, y_step)
        gdx, gdy = np.meshgrid(dxs, dys)
        cand_dx = gdx.ravel()[:, None]  # (P, 1)
        cand_dy = gdy.ravel()[:, None]  # (P, 1)
        n_p = len(cand_dx)

        slot_flat = _H_SLOT_PTS.reshape(-1, 2)  # (360, 2)
        for yd in yds:
            rad = np.deg2rad(float(yd))
            c, s = np.cos(rad), np.sin(rad)
            # Rotate local points by +yaw into patch frame
            sx_r = c * slot_flat[:, 0] - s * slot_flat[:, 1]
            sy_r = s * slot_flat[:, 0] + c * slot_flat[:, 1]
            px_s = cx0 + (cand_dx + sx_r[None, :]) * inv_step
            py_s = cy0 + (cand_dy + sy_r[None, :]) * inv_step
            d_vals = _bilinear_sample(dark_map, px_s, py_s).reshape(n_p, 8, -1).mean(axis=2)  # (P, 8)
            top7 = (d_vals.sum(axis=1) - d_vals.min(axis=1)) / 7.0

            ix_r = c * _H_IN_PTS[:, 0] - s * _H_IN_PTS[:, 1]
            iy_r = s * _H_IN_PTS[:, 0] + c * _H_IN_PTS[:, 1]
            ox_r = c * _H_OUT_PTS[:, 0] - s * _H_OUT_PTS[:, 1]
            oy_r = s * _H_OUT_PTS[:, 0] + c * _H_OUT_PTS[:, 1]
            w_in = _bilinear_sample(white_score, cx0 + (cand_dx + ix_r[None, :]) * inv_step, cy0 + (cand_dy + iy_r[None, :]) * inv_step).mean(axis=1)
            w_out = _bilinear_sample(white_score, cx0 + (cand_dx + ox_r[None, :]) * inv_step, cy0 + (cand_dy + oy_r[None, :]) * inv_step).mean(axis=1)

            sc_all = 1.0 * (w_in - 0.90 * w_out) + 2.2 * top7
            bi = int(np.argmax(sc_all))
            if float(sc_all[bi]) > best_sc:
                best_sc = float(sc_all[bi])
                best_dx = float(cand_dx[bi, 0])
                best_dy = float(cand_dy[bi, 0])
                best_yd = float(yd)

    return best_dx, best_dy, best_yd, best_sc


def _holder_frame_from_yaw(yaw_rad: float) -> np.ndarray:
    """Return 3x3 world rotation of a holder sitting flush on the static tilted workbench."""
    ez = TABLE_NORMAL
    ex0 = np.array([np.cos(yaw_rad), np.sin(yaw_rad), 0.0], dtype=np.float64)
    ex = ex0 - float(np.dot(ex0, ez)) * ez
    ex = ex / float(np.linalg.norm(ex))
    ey = np.cross(ez, ex)
    return np.column_stack([ex, ey, ez])


def _build_holder_outer_3d_samples(
    in_off_m: float = 0.0012,
    out_off_m: float = 0.0014,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Build 3D inner/outer sample pairs on the holder top face (z = HOLDER_HEIGHT_M)."""
    hw, hd = HOLDER_EDGE_HALF_W_M, HOLDER_EDGE_HALF_D_M
    in_list, out_list, slices = [], [], []
    idx = 0
    xs = np.linspace(-hw + 0.004, hw - 0.004, 12)
    for sgn in (-1.0, 1.0):
        in_list.append(np.column_stack([xs, np.full_like(xs, sgn * (hd - in_off_m)), np.full_like(xs, HOLDER_HEIGHT_M)]))
        out_list.append(np.column_stack([xs, np.full_like(xs, sgn * (hd + out_off_m)), np.full_like(xs, HOLDER_HEIGHT_M)]))
        slices.append((idx, idx + len(xs)))
        idx += len(xs)
    ys = np.linspace(-hd + 0.004, hd - 0.004, 10)
    for sgn in (-1.0, 1.0):
        in_list.append(np.column_stack([np.full_like(ys, sgn * (hw - in_off_m)), ys, np.full_like(ys, HOLDER_HEIGHT_M)]))
        out_list.append(np.column_stack([np.full_like(ys, sgn * (hw + out_off_m)), ys, np.full_like(ys, HOLDER_HEIGHT_M)]))
        slices.append((idx, idx + len(ys)))
        idx += len(ys)
    return np.vstack(in_list).astype(np.float32), np.vstack(out_list).astype(np.float32), slices


_H_OUTER_IN_3D, _H_OUTER_OUT_3D, _H_OUTER_EDGE_SLICES = _build_holder_outer_3d_samples()
_H_OUTER_ALL_3D = np.vstack([_H_OUTER_IN_3D, _H_OUTER_OUT_3D])


def _build_visible_holder_slot_samples(
    cam_h: np.ndarray,
    *,
    margin_z_m: float = HOLDER_SLOT_WALL_Z_MARGIN_M,
    inset_m: float = HOLDER_SLOT_CHAMFER_M,
    rim_off_m: float = 0.0014,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Select visible 3D recessed inner-wall samples and paired top-face rim guards per slot.

    A wall sample is retained only when it faces ``cam_h`` and its viewing ray exits at
    ``HOLDER_SLOT_RIM_Z_M`` at least ``inset_m`` (the top chamfer width) inside all four slot
    edges, avoiding bright chamfer/edge blending while keeping depth sampling symmetric.
    """
    a = 0.5 * HOLDER_SLOT_W_M
    b = 0.5 * HOLDER_SLOT_L_M
    z_rim = HOLDER_SLOT_RIM_Z_M
    z_bot = HOLDER_SLOT_FLOOR_Z_M
    z_top = HOLDER_HEIGHT_M

    zs_w = np.linspace(z_bot + margin_z_m, z_rim - margin_z_m, 4)
    us_y = np.linspace(-a + 0.0006, a - 0.0006, 3)
    vs_x = np.linspace(-b + 0.0010, b - 0.0010, 5)

    per_slot_wall: list[np.ndarray] = []
    per_slot_rim: list[np.ndarray] = []
    for sx, sy in HOLDER_SLOT_XY_M:
        w_list: list[np.ndarray] = []
        r_list: list[np.ndarray] = []
        wall_defs = (
            (
                np.array([[sx + u, sy - b, z] for u in us_y for z in zs_w], dtype=np.float64),
                np.array([0.0, 1.0, 0.0], dtype=np.float64),
                np.array([[sx + u, sy - b - rim_off_m, z_top] for u in us_y], dtype=np.float64),
            ),
            (
                np.array([[sx + u, sy + b, z] for u in us_y for z in zs_w], dtype=np.float64),
                np.array([0.0, -1.0, 0.0], dtype=np.float64),
                np.array([[sx + u, sy + b + rim_off_m, z_top] for u in us_y], dtype=np.float64),
            ),
            (
                np.array([[sx - a, sy + v, z] for v in vs_x for z in zs_w], dtype=np.float64),
                np.array([1.0, 0.0, 0.0], dtype=np.float64),
                np.array([[sx - a - rim_off_m, sy + v, z_top] for v in vs_x], dtype=np.float64),
            ),
            (
                np.array([[sx + a, sy + v, z] for v in vs_x for z in zs_w], dtype=np.float64),
                np.array([-1.0, 0.0, 0.0], dtype=np.float64),
                np.array([[sx + a + rim_off_m, sy + v, z_top] for v in vs_x], dtype=np.float64),
            ),
        )
        for w_pts, n_in, r_pts in wall_defs:
            d_ray = cam_h[None, :] - w_pts
            facing = (d_ray @ n_in) > 1e-6
            t_top = (z_rim - w_pts[:, 2]) / np.where(np.abs(d_ray[:, 2]) > 1e-9, d_ray[:, 2], 1e-9)
            x_exit = w_pts[:, 0] + t_top * d_ray[:, 0] - sx
            y_exit = w_pts[:, 1] + t_top * d_ray[:, 1] - sy
            vis = facing & (t_top > 0.0) & (np.abs(x_exit) <= a - inset_m) & (np.abs(y_exit) <= b - inset_m)
            if int(np.count_nonzero(vis)) >= 3:
                w_list.append(w_pts[vis])
                r_list.append(r_pts)
        per_slot_wall.append(np.vstack(w_list) if w_list else np.zeros((0, 3), dtype=np.float64))
        per_slot_rim.append(np.vstack(r_list) if r_list else np.zeros((0, 3), dtype=np.float64))
    return per_slot_wall, per_slot_rim


def _bilinear_sample_f32(img: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    h, w = img.shape
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    fx = (px - x0).astype(np.float32)
    fy = (py - y0).astype(np.float32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    return (1.0 - fy) * ((1.0 - fx) * img[y0, x0] + fx * img[y0, x1]) + fy * (
        (1.0 - fx) * img[y1, x0] + fx * img[y1, x1]
    )


def _refine_holder_3d_pinhole(
    rgb_raw: np.ndarray,
    cam: CameraParams,
    hx_top_init: float,
    hy_top_init: float,
    yaw_init_rad: float,
    y_face_init: float,
    *,
    mask_wrist_gripper: bool = True,
) -> tuple[float, float, float, float, bool]:
    """Refine holder base (x, y) and yaw via exact 3D-to-2D CAD pinhole projection onto raw RGB.

    Projects outer top-face boundaries at ``HOLDER_HEIGHT_M`` and visible recessed slot walls at
    their true 3D cavity depths ``[HOLDER_SLOT_FLOOR_Z_M + margin, HOLDER_SLOT_RIM_Z_M - margin]``,
    eliminating flat-plane parallax and table-specular wood interference across viewing angles.
    Returns ``(hx_base_m, hy_base_m, yaw_rad, score, ok)``.
    """
    h_in, w_in = rgb_raw.shape[:2]
    hx_b = float(hx_top_init) - HOLDER_HEIGHT_M * float(TABLE_NORMAL[0])
    hy_b = float(hy_top_init) - HOLDER_HEIGHT_M * float(TABLE_NORMAL[1])
    yaw_b = float(yaw_init_rad)

    R0 = _holder_frame_from_yaw(yaw_b)
    p0 = np.array([hx_b, hy_b, table_z_at(hx_b, hy_b)], dtype=np.float64)

    box_corners = np.array(
        [
            [-0.042, -0.038, 0.0],
            [0.042, -0.038, 0.0],
            [0.042, 0.038, 0.0],
            [-0.042, 0.038, 0.0],
            [-0.042, -0.038, 0.020],
            [0.042, -0.038, 0.020],
            [0.042, 0.038, 0.020],
            [-0.042, 0.038, 0.020],
        ],
        dtype=np.float64,
    )
    ub, vb, db = project_world_points(p0 + box_corners @ R0.T, cam, w_in, h_in)
    if np.any(db <= 0.01):
        return hx_b, hy_b, wrap_half_pi(yaw_b), 0.0, False
    u0 = max(0, int(np.floor(ub.min())) - 8)
    u1 = min(w_in, int(np.ceil(ub.max())) + 9)
    v0 = max(0, int(np.floor(vb.min())) - 8)
    v1 = min(h_in, int(np.ceil(vb.max())) + 9)
    if (u1 - u0) < 16 or (v1 - v0) < 16:
        return hx_b, hy_b, wrap_half_pi(yaw_b), 0.0, False

    crop = rgb_raw[v0:v1, u0:u1]
    rf = crop[:, :, 0].astype(np.float32)
    gf = crop[:, :, 1].astype(np.float32)
    bf = crop[:, :, 2].astype(np.float32)
    lum = 0.299 * rf + 0.587 * gf + 0.114 * bf

    roi_valid = np.ones(lum.shape, dtype=bool)
    yy_abs = np.arange(v0, v1)[:, None]
    xx_abs = np.arange(u0, u1)[None, :]
    roi_valid &= (yy_abs >= 3) & (yy_abs < h_in - 3) & (xx_abs >= 3) & (xx_abs < w_in - 3)
    if mask_wrist_gripper:
        v_cut_hard = int(round(0.76 * h_in))
        v_cut_dark = int(round(0.67 * h_in))
        roi_valid &= yy_abs < v_cut_hard
        if v1 > v_cut_dark:
            sub_top = rgb_raw[:v_cut_dark:4, ::4]
            med_in = float(
                np.median(
                    0.299 * sub_top[:, :, 0].astype(np.float32)
                    + 0.587 * sub_top[:, :, 1].astype(np.float32)
                    + 0.114 * sub_top[:, :, 2].astype(np.float32)
                )
            )
            grip_dark = (lum < 0.30 * max(med_in, 20.0)) & (yy_abs >= v_cut_dark)
            roi_valid &= ~grip_dark

    # Refine holder top-face luminance along the unobstructed center spine between slot rows.
    spine = np.column_stack([np.linspace(-0.022, 0.022, 19), np.zeros(19), np.full(19, HOLDER_HEIGHT_M)])
    us, vs, ds_p = project_world_points(p0 + spine @ R0.T, cam, w_in, h_in)
    us_r, vs_r = us - float(u0), vs - float(v0)
    ok_s = (ds_p > 0.02) & (us_r >= 1.0) & (us_r < float(u1 - u0 - 1)) & (vs_r >= 1.0) & (vs_r < float(v1 - v0 - 1))
    y_face = float(y_face_init)
    if int(np.count_nonzero(ok_s)) >= 6:
        yf_sp = float(np.percentile(_bilinear_sample_f32(lum, us_r[ok_s], vs_r[ok_s]), 65))
        if yf_sp > 80.0:
            y_face = yf_sp

    warm = (rf - bf) / (lum + 10.0)
    cmax = np.maximum(np.maximum(rf, gf), bf)
    cmin = np.minimum(np.minimum(rf, gf), bf)
    sat = (cmax - cmin) / (cmax + 10.0)
    # Score top face relative to the holder's own y_face so specular wood and shaded side walls stay low.
    s_l = np.clip((lum / max(y_face, 20.0) - 0.87) / 0.10, 0.0, 1.0)
    s_w = np.clip((0.062 - warm) / 0.038, 0.0, 1.0)
    s_s = np.clip((0.110 - sat) / 0.060, 0.0, 1.0)
    top_map = (s_l * np.minimum(s_w, s_s)).astype(np.float32)
    top_map[~roi_valid] = 0.0
    dark_map = np.clip((0.94 * y_face - lum) / max(0.20 * y_face, 10.0), 0.0, 1.0).astype(np.float32)
    dark_map[~roi_valid] = 0.0

    cam_h0 = R0.T @ (cam.pos - p0)
    slot_walls, slot_rims = _build_visible_holder_slot_samples(cam_h0)
    w_counts = [len(a) for a in slot_walls]
    r_counts = [len(a) for a in slot_rims]
    has_slots = sum(w_counts) > 0 and sum(r_counts) > 0
    all_wall = (
        np.vstack([a for a in slot_walls if len(a) > 0]).astype(np.float32)
        if has_slots
        else np.zeros((0, 3), dtype=np.float32)
    )
    all_rim = (
        np.vstack([a for a in slot_rims if len(a) > 0]).astype(np.float32)
        if has_slots
        else np.zeros((0, 3), dtype=np.float32)
    )
    w_slices, r_slices = [], []
    idx = 0
    for c_n in w_counts:
        w_slices.append((idx, idx + c_n))
        idx += c_n
    idx = 0
    for c_n in r_counts:
        r_slices.append((idx, idx + c_n))
        idx += c_n

    n_out = len(_H_OUTER_IN_3D)
    n_wall = len(all_wall)
    dark_pts_all = np.vstack([all_wall, all_rim]) if has_slots else np.zeros((0, 3), dtype=np.float32)

    f = np.float32(0.5 * float(h_in) / np.tan(np.deg2rad(cam.fovy_deg) * 0.5))
    half_w_r = np.float32(0.5 * float(w_in) - float(u0))
    half_h_r = np.float32(0.5 * float(h_in) - float(v0))

    best_x, best_y, best_yaw, best_sc = hx_b, hy_b, yaw_b, -1e9
    for dxy_span, dxy_step, y_span_deg, y_step_deg in (
        (0.0030, 0.00075, 3.6, 0.9),
        (0.00090, 0.00030, 1.05, 0.35),
        (0.00032, 0.00008, 0.36, 0.12),
    ):
        dxs = np.arange(-dxy_span, dxy_span + 1e-9, dxy_step)
        dys = np.arange(-dxy_span, dxy_span + 1e-9, dxy_step)
        yds = np.arange(-y_span_deg, y_span_deg + 1e-9, y_step_deg)
        gdx, gdy = np.meshgrid(dxs, dys)
        cx_arr = best_x + gdx.ravel()
        cy_arr = best_y + gdy.ravel()
        cz_arr = table_z_at(cx_arr, cy_arr)
        p_cands_c = ((np.column_stack([cx_arr, cy_arr, cz_arr]) - cam.pos[None, :]) @ cam.xmat).astype(np.float32)
        n_p = len(cx_arr)

        for yd in yds:
            yaw_t = best_yaw + np.deg2rad(float(yd))
            R_h = _holder_frame_from_yaw(yaw_t)
            R_hc = (cam.xmat.T @ R_h).astype(np.float32)

            offs_t = _H_OUTER_ALL_3D @ R_hc.T
            pc_t = p_cands_c[:, None, :] + offs_t[None, :, :]
            inv_dep_t = f / np.maximum(-pc_t[:, :, 2], np.float32(1e-6))
            vals_t = _bilinear_sample_f32(
                top_map,
                half_w_r + pc_t[:, :, 0] * inv_dep_t,
                half_h_r - pc_t[:, :, 1] * inv_dep_t,
            )
            diff_e = vals_t[:, :n_out] - np.float32(0.95) * vals_t[:, n_out:]
            sc_outer = np.zeros(n_p, dtype=np.float32)
            for s0, s1 in _H_OUTER_EDGE_SLICES:
                # Trim the 2 lowest pairs per edge so the upright plug cable crossing an edge adds zero bias.
                sub = np.sort(diff_e[:, s0:s1], axis=1)
                sc_outer += sub[:, 2:].mean(axis=1)
            sc_outer *= np.float32(0.25)

            if has_slots:
                offs_d = dark_pts_all @ R_hc.T
                pc_d = p_cands_c[:, None, :] + offs_d[None, :, :]
                inv_dep_d = f / np.maximum(-pc_d[:, :, 2], np.float32(1e-6))
                vals_d = _bilinear_sample_f32(
                    dark_map,
                    half_w_r + pc_d[:, :, 0] * inv_dep_d,
                    half_h_r - pc_d[:, :, 1] * inv_dep_d,
                )
                d_wall = vals_d[:, :n_wall]
                d_rim = vals_d[:, n_wall:]
                slot_sc = np.zeros((n_p, 8), dtype=np.float32)
                valid_k = []
                for k in range(8):
                    ws0, ws1 = w_slices[k]
                    rs0, rs1 = r_slices[k]
                    if ws1 > ws0 and rs1 > rs0:
                        slot_sc[:, k] = d_wall[:, ws0:ws1].mean(axis=1) - np.float32(0.95) * d_rim[:, rs0:rs1].mean(
                            axis=1
                        )
                        valid_k.append(k)
                if len(valid_k) >= 2:
                    s_sorted = np.sort(slot_sc[:, valid_k], axis=1)
                    k_drop = max(1, len(valid_k) - 7)
                    sc_slot = s_sorted[:, k_drop:].mean(axis=1)
                else:
                    sc_slot = np.zeros(n_p, dtype=np.float32)
            else:
                sc_slot = np.zeros(n_p, dtype=np.float32)

            tot = np.float32(0.7) * sc_outer + np.float32(1.6) * sc_slot
            bi = int(np.argmax(tot))
            if float(tot[bi]) > best_sc:
                best_sc = float(tot[bi])
                best_x = float(cx_arr[bi])
                best_y = float(cy_arr[bi])
                best_yaw = float(yaw_t)

    return best_x, best_y, wrap_half_pi(best_yaw), best_sc, True


def _identify_occupied_slot(
    rgb_raw: np.ndarray,
    cam: CameraParams,
    holder_xy: tuple[float, float],
    holder_yaw_rad: float,
    ortho_lum: np.ndarray,
    y_face: float,
    y_wood: float,
    center_xy: tuple[float, float],
    patch_yaw_rad: float,
    half_span_x_m: float,
    half_span_y_m: float,
    mm_per_px: float,
    prefer_xy: tuple[float, float] | None = None,
) -> tuple[int, tuple[float, float], float]:
    """Identify which of the 8 CAD holder slots contains the upright white USB plug.

    Projects the true 3D plug geometry (slot opening at z+18mm, bright housing top at z+30mm,
    cable shaft at z+44..72mm, and cable top cap at z+77mm) into calibrated RGB. Using exact
    3D heights resolves slanted-view parallax where the plug above slot k occludes slot k+1.
    """
    h_in, w_in = rgb_raw.shape[:2]
    step_m = mm_per_px * 1e-3
    hx, hy = holder_xy
    ch, sh = np.cos(holder_yaw_rad), np.sin(holder_yaw_rad)
    cp, sp = np.cos(patch_yaw_rad), np.sin(patch_yaw_rad)
    d_yaw = holder_yaw_rad - patch_yaw_rad
    cd, sd = np.cos(d_yaw), np.sin(d_yaw)

    rf_in = rgb_raw[:, :, 0].astype(np.float32)
    gf_in = rgb_raw[:, :, 1].astype(np.float32)
    bf_in = rgb_raw[:, :, 2].astype(np.float32)
    lum_in = 0.299 * rf_in + 0.587 * gf_in + 0.114 * bf_in
    lum_in_norm = lum_in / max(y_wood, 15.0)
    warm_in = (rf_in - bf_in) / (lum_in + 10.0)
    cmax_in = np.maximum(np.maximum(rf_in, gf_in), bf_in)
    cmin_in = np.minimum(np.minimum(rf_in, gf_in), bf_in)
    sat_in = (cmax_in - cmin_in) / (cmax_in + 10.0)

    # Achromatic plastic/cable score (1.0 on both bright 246 white caps and shaded 177 cable shaft)
    s_lum_a = np.maximum(
        np.clip((lum_in_norm - 1.02) / 0.16, 0.0, 1.0),
        np.clip((lum_in - 230.0) / 18.0, 0.0, 1.0),
    )
    achrom_in = (
        s_lum_a
        * np.clip((0.065 - np.abs(warm_in)) / 0.045, 0.0, 1.0)
        * np.clip((0.100 - sat_in) / 0.070, 0.0, 1.0)
    )
    achrom_in[lum_in_norm < 0.45] = 0.0

    # Extra-bright horizontal cap score (housing top z+30mm = 246, cable top z+77mm = 227 > holder 220)
    cap_in = (
        np.maximum(
            np.clip((lum_in / max(y_face, 20.0) - 0.96) / 0.14, 0.0, 1.0),
            np.clip((lum_in - 242.0) / 12.0, 0.0, 1.0),
        )
        * np.clip((0.055 - np.abs(warm_in)) / 0.040, 0.0, 1.0)
        * np.clip((0.085 - sat_in) / 0.060, 0.0, 1.0)
    )

    zt_h = table_z_at(hx, hy) + HOLDER_HEIGHT_M
    hw_pad = 0.5 * HOLDER_WIDTH_M + 0.0020
    hd_pad = 0.5 * HOLDER_DEPTH_M + 0.0020

    def _ray_hits_holder_top(px_w: float, py_w: float, pz_w: float) -> bool:
        dz_ray = pz_w - cam.pos[2]
        if abs(dz_ray) < 1e-6:
            return False
        t_hit = (zt_h - cam.pos[2]) / dz_ray
        if t_hit <= 0.0:
            return False
        xh = cam.pos[0] + t_hit * (px_w - cam.pos[0]) - hx
        yh = cam.pos[1] + t_hit * (py_w - cam.pos[1]) - hy
        lx_h = ch * xh + sh * yh
        ly_h = -sh * xh + ch * yh
        return (abs(lx_h) <= hw_pad) and (abs(ly_h) <= hd_pad)

    su_g, sv_g = np.meshgrid(np.linspace(-0.0019, 0.0019, 5), np.linspace(-0.0054, 0.0054, 11))
    f_px = 0.5 * float(h_in) / np.tan(np.deg2rad(cam.fovy_deg) * 0.5)

    p10_list = []
    geom3d_list = []
    slot_world_xy = []
    for sx, sy in HOLDER_SLOT_XY_M:
        wx = hx + ch * sx - sh * sy
        wy = hy + sh * sx + ch * sy
        slot_world_xy.append((wx, wy))
        zt = table_z_at(wx, wy)

        # 1) Slot opening p10 luminance (empty slots expose dark walls/floor; occupied slot is filled)
        dxp, dyp = wx - center_xy[0], wy - center_xy[1]
        lx0 = cp * dxp + sp * dyp
        ly0 = -sp * dxp + cp * dyp
        px_g = (lx0 + cd * su_g - sd * sv_g + half_span_x_m) / step_m
        py_g = (ly0 + sd * su_g + cd * sv_g + half_span_y_m) / step_m
        slot_vals = _bilinear_sample(ortho_lum, px_g, py_g) / max(y_face, 20.0)
        s_p10 = float(np.percentile(slot_vals, 10))
        p10_list.append(s_p10)

        # 2) Exact 3D housing top (z+30mm) & cable top cap (z+76mm) — zero parallax shift!
        # Housing top is 246 vs holder 220 (brighter even when projecting onto the holder top!).
        pts_h = np.array([[wx, wy, zt + 0.030], [wx, wy, zt + 0.032]], dtype=np.float64)
        uh, vh, dh = project_world_points(pts_h, cam, w_in, h_in)
        s_htop = 0.0
        for u, v, d in zip(uh, vh, dh):
            ui, vi = int(round(u)), int(round(v))
            if d > 0.02 and 3 <= ui < w_in - 3 and 3 <= vi < h_in - 3:
                s_htop += 0.5 * float(np.max(cap_in[vi - 1 : vi + 2, ui - 1 : ui + 2]))

        # 3) Exact 3D cable shaft (z+42..77mm): evaluate achromatic consistency AND perpendicular
        # thin-cylinder ridge contrast (positive against wood; also distinguishes the 4.4mm cable
        # shaded gray 177 against brighter 220 holder top via |lum_cable - lum_flank|!)
        zs = np.linspace(zt + 0.042, zt + 0.077, 10)
        pts_stem = np.column_stack([np.full_like(zs, wx), np.full_like(zs, wy), zs])
        us, vs, ds = project_world_points(pts_stem, cam, w_in, h_in)
        du = float(us[-1] - us[0])
        dv = float(vs[-1] - vs[0])
        nrm = float(np.hypot(du, dv))
        px_per_mm = f_px / max(float(np.mean(ds)) * 1000.0, 10.0)
        off_px = max(3.0, 4.8 * px_per_mm)

        shaft_hits = []
        ridge_scores = []
        if nrm > 2.5:
            nx, ny = -dv / nrm, du / nrm
            for u, v, d, zv in zip(us, vs, ds, zs):
                ui, vi = int(round(u)), int(round(v))
                if d <= 0.02 or not (7 <= ui < w_in - 7 and 7 <= vi < h_in - 7):
                    continue
                on_h = _ray_hits_holder_top(wx, wy, float(zv))
                c_ach = float(np.max(achrom_in[vi - 1 : vi + 2, ui - 1 : ui + 2]))
                c_lum = float(lum_in[vi, ui])
                u1 = int(np.clip(round(u + off_px * nx), 0, w_in - 1))
                v1 = int(np.clip(round(v + off_px * ny), 0, h_in - 1))
                u2 = int(np.clip(round(u - off_px * nx), 0, w_in - 1))
                v2 = int(np.clip(round(v - off_px * ny), 0, h_in - 1))
                flank_ach = 0.5 * (float(achrom_in[v1, u1]) + float(achrom_in[v2, u2]))
                flank_lum = 0.5 * (float(lum_in[v1, u1]) + float(lum_in[v2, u2]))
                if not on_h:
                    # Cable over wooden background: achromatic center vs warm-wood flanks!
                    ridge_scores.append(max(c_ach - flank_ach, 0.0))
                    shaft_hits.append(c_ach)
                else:
                    # Cable crossing over bright white holder top: shaded gray cable (177) is
                    # achromatic AND noticeably darker than bright 220 holder flanks (except bright tip)
                    is_shaded_cable = c_ach * float(
                        np.clip((flank_lum - c_lum - 0.06 * y_face) / max(0.18 * y_face, 10.0), 0.0, 1.0)
                    )
                    ridge_scores.append(0.8 * is_shaded_cable)
        else:
            # Coaxial overhead view: bright cable top cap directly at (us[-1], vs[-1])
            ui, vi = int(round(us[-1])), int(round(vs[-1]))
            if 5 <= ui < w_in - 5 and 5 <= vi < h_in - 5:
                ridge_scores.append(float(np.max(cap_in[vi - 2 : vi + 3, ui - 2 : ui + 3])))

        # Cable top cap at exact z+76mm
        ui_t, vi_t = int(round(us[-1])), int(round(vs[-1]))
        s_ctop = 0.0
        if ds[-1] > 0.02 and 5 <= ui_t < w_in - 5 and 5 <= vi_t < h_in - 5:
            c_t = float(np.max(achrom_in[vi_t - 2 : vi_t + 3, ui_t - 2 : ui_t + 3]))
            if not _ray_hits_holder_top(wx, wy, zt + 0.077):
                # Must be isolated achromatic dot (not giant white socket!)
                fl = []
                for ang in (0.0, 1.57, 3.14, 4.71):
                    fu = int(np.clip(round(us[-1] + off_px * 1.4 * np.cos(ang)), 0, w_in - 1))
                    fv = int(np.clip(round(vs[-1] + off_px * 1.4 * np.sin(ang)), 0, h_in - 1))
                    fl.append(float(achrom_in[fv, fu]))
                s_ctop = max(c_t - float(np.mean(fl)), 0.0)
            else:
                s_ctop = 0.5 * float(np.max(cap_in[vi_t - 1 : vi_t + 2, ui_t - 1 : ui_t + 2]))

        s_ridge = float(np.mean(ridge_scores)) if ridge_scores else 0.0
        s_shaft = float(np.mean(shaft_hits)) if shaft_hits else 0.0
        geom3d_list.append(1.1 * s_htop + 1.8 * s_ridge + 0.4 * s_shaft + 1.0 * s_ctop)

    # Normalize p10 relative to median of the 8 slots (7 empty slots all share the exact same baseline!)
    p10_arr = np.asarray(p10_list, dtype=np.float64)
    p10_base = float(np.median(p10_arr))
    p10_excess = np.clip((p10_arr - p10_base) / 0.025, -0.5, 1.5)
    g3d_arr = np.asarray(geom3d_list, dtype=np.float64)

    # Gate: an occupied slot ALWAYS has p10_excess > 0.25 (never a deep empty hole!)
    # AND strong 3D plug presence above it (eliminates parallax neighbor slot k+1!).
    scores_arr = 1.2 * p10_excess + 1.0 * g3d_arr
    # Penalize slots that are clearly empty dark holes (p10_excess < 0.15)
    scores_arr = np.where(p10_excess < 0.15, scores_arr - 2.0, scores_arr)
    if prefer_xy is not None:
        for k, (wx, wy) in enumerate(slot_world_xy):
            dist_m = float(np.hypot(wx - prefer_xy[0], wy - prefer_xy[1]))
            scores_arr[k] -= 0.10 * min(dist_m / 0.03, 1.0)

    k_best = int(np.argmax(scores_arr))
    sorted_s = np.sort(scores_arr)
    margin = float(sorted_s[-1] - sorted_s[-2])
    return k_best, slot_world_xy[k_best], margin


def _fit_socket_in_patch(
    ortho_rgb: np.ndarray,
    valid_mask: np.ndarray,
    center_xy: tuple[float, float],
    patch_yaw_rad: float,
    half_span_x_m: float,
    half_span_y_m: float,
    mm_per_px: float,
    *,
    yaw_search_half_deg: float = 65.0,
    disk_search_radius_m: float = 0.020,
    fine_mode: bool = False,
    y_wood_ref: float | None = None,
) -> tuple[tuple[float, float], float, float]:
    """Locate socket port center (x, y) and yaw_rad inside a rectified metric orthophoto."""
    step_m = mm_per_px * 1e-3
    h, w = ortho_rgb.shape[:2]
    cy0, cx0 = h // 2, w // 2
    lum, _, white_score, _, y_wood = _compute_white_plastic_maps(
        ortho_rgb, valid_mask, y_wood_ref=y_wood_ref
    )

    # 1) Disk center via circular white puck template (radius 29.8 mm, dark outside ring)
    # Run disk match at 0.5 mm/px even when input patch is 0.25 mm/px for 4x speed!
    ds = 2 if mm_per_px < 0.4 else 1
    w_disk = cv2.resize(white_score, (w // ds, h // ds), interpolation=cv2.INTER_AREA) if ds > 1 else white_score
    step_d = step_m * ds
    r_out_px = int(round(SOCKET_OUTER_RADIUS_M / step_d))
    pad = int(round(0.007 / step_d))
    r_tot = r_out_px + pad
    coords = (np.arange(2 * r_tot + 1, dtype=np.float32) - r_tot) * step_d
    gx, gy = np.meshgrid(coords, coords)
    rr = np.hypot(gx, gy)
    disk_in = ((rr <= SOCKET_OUTER_RADIUS_M) & (rr >= 0.008)).astype(np.float32)
    disk_out = ((rr > SOCKET_OUTER_RADIUS_M + 0.002) & (rr <= SOCKET_OUTER_RADIUS_M + 0.007)).astype(np.float32)
    disk_tmpl = (disk_in / max(float(disk_in.sum()), 1.0)) - 0.90 * (disk_out / max(float(disk_out.sum()), 1.0))

    hd_s, wd_s = w_disk.shape
    cyd, cxd = hd_s // 2, wd_s // 2
    sr_px = int(round(disk_search_radius_m / step_d))
    y0 = max(0, cyd - sr_px - r_tot)
    y1 = min(hd_s, cyd + sr_px + r_tot + 1)
    x0 = max(0, cxd - sr_px - r_tot)
    x1 = min(wd_s, cxd + sr_px + r_tot + 1)
    if (y1 - y0) < disk_tmpl.shape[0] or (x1 - x0) < disk_tmpl.shape[1]:
        return center_xy, wrap_half_pi(patch_yaw_rad), 0.0

    resp_disk = cv2.matchTemplate(w_disk[y0:y1, x0:x1], disk_tmpl, cv2.TM_CCORR)
    rh, rw = resp_disk.shape
    oy = np.arange(rh) + y0 + r_tot - cyd
    ox = np.arange(rw) + x0 + r_tot - cxd
    resp_disk = np.where(oy[:, None] ** 2 + ox[None, :] ** 2 <= sr_px ** 2, resp_disk, -1e9)
    idx = int(np.argmax(resp_disk))
    iy_d, ix_d = divmod(idx, rw)
    disk_sc = float(resp_disk[iy_d, ix_d])
    dcx_px = cx0 + int(ox[ix_d]) * ds
    dcy_px = cy0 + int(oy[iy_d]) * ds

    # 2) Estimate socket white face luminance from clean inner annulus r in [9, 17] mm around disk center
    yy_all, xx_all = np.ogrid[:h, :w]
    rr_disk = np.hypot((xx_all - dcx_px) * step_m, (yy_all - dcy_px) * step_m)
    annulus = valid_mask & (rr_disk >= 0.009) & (rr_disk <= 0.017)
    y_face = float(np.percentile(lum[annulus], 80)) if np.any(annulus) else max(y_wood * 1.4, 150.0)
    # Soft-saturated port-silhouette map: flattens internal tongue-vs-cavity luminance asymmetry
    # (port interior <= 0.72 * y_face -> 1.0, white surround >= 0.88 * y_face -> 0.0) so the fitted
    # center aligns symmetrically with the physical 4.8x12.2 mm metal USB-A receptacle walls.
    dark_map = np.clip((0.88 * y_face - lum) / max(0.18 * y_face, 10.0), 0.0, 1.0).astype(np.float32)
    dark_map[~valid_mask] = 0.0

    # 3) Sub-pixel dark rectangular USB-A port template matching (4.8mm x 12.2mm dark slot + bright collar)
    def _port_match(yaw_degs: np.ndarray, c_x: float, c_y: float, rad_px: int):
        best_p = (-1e9, c_x, c_y, 0.0)
        half_t = int(np.ceil(0.0110 / step_m))
        ts = 2 * half_t + 1
        tc = (np.arange(ts, dtype=np.float64) - half_t) * step_m
        tgx, tgy = np.meshgrid(tc, tc)
        icx, icy = int(round(c_x)), int(round(c_y))
        py0 = max(0, icy - rad_px - half_t)
        py1 = min(h, icy + rad_px + half_t + 1)
        px0 = max(0, icx - rad_px - half_t)
        px1 = min(w, icx + rad_px + half_t + 1)
        if (py1 - py0) < ts or (px1 - px0) < ts:
            return best_p
        d_sub = dark_map[py0:py1, px0:px1]
        for yd in yaw_degs:
            rad = np.deg2rad(float(yd))
            c, s = np.cos(rad), np.sin(rad)
            lx = c * tgx + s * tgy
            ly = -s * tgx + c * tgy
            port_in = (np.abs(lx) <= 0.5 * SOCKET_PORT_W_M) & (np.abs(ly) <= 0.5 * SOCKET_PORT_L_M)
            collar = (
                (np.abs(lx) <= 0.5 * SOCKET_PORT_W_M + 0.0032)
                & (np.abs(ly) <= 0.5 * SOCKET_PORT_L_M + 0.0032)
                & (~((np.abs(lx) <= 0.5 * SOCKET_PORT_W_M + 0.0008) & (np.abs(ly) <= 0.5 * SOCKET_PORT_L_M + 0.0008)))
            )
            ni = max(float(port_in.sum()), 1.0)
            nc = max(float(collar.sum()), 1.0)
            tmpl = (port_in.astype(np.float32) / ni) - 0.90 * (collar.astype(np.float32) / nc)
            resp = cv2.matchTemplate(d_sub, tmpl, cv2.TM_CCORR)
            rrh, rrw = resp.shape
            roy = np.arange(rrh) + py0 + half_t - icy
            rox = np.arange(rrw) + px0 + half_t - icx
            resp = np.where(roy[:, None] ** 2 + rox[None, :] ** 2 <= rad_px ** 2, resp, -1e9)
            pidx = int(np.argmax(resp))
            piy, pix = divmod(pidx, rrw)
            psc = float(resp[piy, pix])
            if psc > best_p[0]:
                dx_s = dy_s = 0.0
                if 0 < pix < rrw - 1:
                    l, m, rr_v = float(resp[piy, pix - 1]), psc, float(resp[piy, pix + 1])
                    den = l - 2.0 * m + rr_v
                    if den < -1e-7 and l > -1e8 and rr_v > -1e8:
                        dx_s = float(np.clip(0.5 * (l - rr_v) / den, -0.5, 0.5))
                if 0 < piy < rrh - 1:
                    u, m, dd_v = float(resp[piy - 1, pix]), psc, float(resp[piy + 1, pix])
                    den = u - 2.0 * m + dd_v
                    if den < -1e-7 and u > -1e8 and dd_v > -1e8:
                        dy_s = float(np.clip(0.5 * (u - dd_v) / den, -0.5, 0.5))
                best_p = (psc, float(icx + rox[pix]) + dx_s, float(icy + roy[piy]) + dy_s, float(yd))
        return best_p

    coarse_step = 2.0 if not fine_mode else 1.5
    coarse_yaws = np.arange(-yaw_search_half_deg, yaw_search_half_deg + 1e-6, coarse_step)
    rad_coarse = max(3, int(round(0.0055 / step_m)))
    _, px1_f, py1_f, yd1 = _port_match(coarse_yaws, float(dcx_px), float(dcy_px), rad_coarse)

    fine_step = 0.25 if fine_mode else 0.5
    fine_span = 2.5 if fine_mode else 3.0
    fine_yaws = np.arange(yd1 - fine_span, yd1 + fine_span + 1e-6, fine_step)
    rad_fine = max(2, int(round(0.0020 / step_m)))
    sc2, px2_f, py2_f, yd2 = _port_match(fine_yaws, px1_f, py1_f, rad_fine)

    # Sub-pixel bilinear boundary refinement (eliminates discrete pixel staircase on 4.8x12.2mm port
    # and leverages the dark LED dot at (-9.5, 0) mm + UGREEN text at (+9.5, 0) mm for tighter yaw).
    if fine_mode:
        # Build port interior + outer collar edge sample points in socket local frame
        su, sv = np.meshgrid(np.linspace(-0.0020, 0.0020, 5), np.linspace(-0.0056, 0.0056, 13))
        in_pts = np.column_stack([su.ravel(), sv.ravel()])
        # Outer white collar samples just outside the 4.8x12.2mm walls
        col_pts = []
        for yv in np.linspace(-0.0055, 0.0055, 11):
            col_pts.append((-0.0033, yv))
            col_pts.append((+0.0033, yv))
        for xv in np.linspace(-0.0020, 0.0020, 5):
            col_pts.append((xv, -0.0072))
            col_pts.append((xv, +0.0072))
        col_pts_arr = np.array(col_pts, dtype=np.float64)

        best_px, best_py, best_yd, best_bsc = px2_f, py2_f, yd2, -1e9
        inv_s = 1.0 / step_m
        dxy_vals = np.linspace(-0.0008, 0.0008, 9) * inv_s
        gdx, gdy = np.meshgrid(dxy_vals, dxy_vals)
        cand_x = (px2_f + gdx.ravel())[:, None]
        cand_y = (py2_f + gdy.ravel())[:, None]
        for yd_t in np.arange(yd2 - 2.0, yd2 + 2.0 + 1e-9, 0.15):
            rad = np.deg2rad(float(yd_t))
            c, s = np.cos(rad), np.sin(rad)
            ix_r = (c * in_pts[:, 0] - s * in_pts[:, 1]) * inv_s
            iy_r = (s * in_pts[:, 0] + c * in_pts[:, 1]) * inv_s
            ox_r = (c * col_pts_arr[:, 0] - s * col_pts_arr[:, 1]) * inv_s
            oy_r = (s * col_pts_arr[:, 0] + c * col_pts_arr[:, 1]) * inv_s
            v_in = _bilinear_sample(dark_map, cand_x + ix_r[None, :], cand_y + iy_r[None, :]).mean(axis=1)
            v_out = _bilinear_sample(dark_map, cand_x + ox_r[None, :], cand_y + oy_r[None, :]).mean(axis=1)
            # Subtle dark-dot alignment cue at (-9.2mm, 0mm) vs clean white at (-9.2mm, +-2.2mm)
            dot_x = (c * (-0.0092)) * inv_s
            dot_y = (s * (-0.0092)) * inv_s
            fl1_x = (c * (-0.0092) - s * 0.0024) * inv_s
            fl1_y = (s * (-0.0092) + c * 0.0024) * inv_s
            fl2_x = (c * (-0.0092) + s * 0.0024) * inv_s
            fl2_y = (s * (-0.0092) - c * 0.0024) * inv_s
            v_dot = _bilinear_sample(dark_map, cand_x[:, 0] + dot_x, cand_y[:, 0] + dot_y)
            v_dfl = 0.5 * (
                _bilinear_sample(dark_map, cand_x[:, 0] + fl1_x, cand_y[:, 0] + fl1_y)
                + _bilinear_sample(dark_map, cand_x[:, 0] + fl2_x, cand_y[:, 0] + fl2_y)
            )
            tot_sc = (v_in - 0.95 * v_out) + 0.12 * np.clip(v_dot - v_dfl, 0.0, 1.0)
            bi = int(np.argmax(tot_sc))
            if float(tot_sc[bi]) > best_bsc:
                best_bsc = float(tot_sc[bi])
                best_px = float(cand_x[bi, 0])
                best_py = float(cand_y[bi, 0])
                best_yd = float(yd_t)
        px2_f, py2_f, yd2 = best_px, best_py, best_yd

    lx_m = -half_span_x_m + px2_f * step_m
    ly_m = -half_span_y_m + py2_f * step_m
    cp, sp = np.cos(patch_yaw_rad), np.sin(patch_yaw_rad)
    wx = float(center_xy[0] + cp * lx_m - sp * ly_m)
    wy = float(center_xy[1] + sp * lx_m + cp * ly_m)
    yaw_world = wrap_half_pi(patch_yaw_rad + np.deg2rad(yd2))
    if fine_mode and SOCKET_WRIST_VIS_TO_PORT_X_M != 0.0:
        wx += float(np.cos(yaw_world) * SOCKET_WRIST_VIS_TO_PORT_X_M)
        wy += float(np.sin(yaw_world) * SOCKET_WRIST_VIS_TO_PORT_X_M)

    conf = float(np.clip(0.5 * np.clip(disk_sc / 0.55, 0.0, 1.0) + 0.5 * np.clip(sc2 / 0.35, 0.0, 1.0), 0.0, 1.0))
    return (wx, wy), yaw_world, conf


def _fit_holder_in_patch(
    rgb_raw: np.ndarray,
    cam: CameraParams,
    ortho_rgb: np.ndarray,
    valid_mask: np.ndarray,
    center_xy: tuple[float, float],
    patch_yaw_rad: float,
    half_span_x_m: float,
    half_span_y_m: float,
    mm_per_px: float,
    *,
    yaw_search_half_deg: float = 65.0,
    search_radius_m: float = 0.022,
    fine_mode: bool = False,
    prefer_slot_xy: tuple[float, float] | None = None,
    y_wood_ref: float | None = None,
) -> tuple[tuple[float, float], tuple[float, float], float, int, float]:
    """Multi-scale holder pose fit (coarse 1.0 mm/px -> sparse vectorized sub-pixel refinement)."""
    lum, _, white_score, white_mask, y_wood = _compute_white_plastic_maps(
        ortho_rgb, valid_mask, y_wood_ref=y_wood_ref
    )
    w_clean = white_score.copy()
    w_clean[~valid_mask] = 0.0
    if np.any(white_mask):
        y_face = float(np.percentile(lum[white_mask], 80))
    else:
        y_face = max(y_wood * 1.4, 150.0)
    dark_map = np.clip((y_face - lum) / max(y_face, 20.0), 0.0, 1.0).astype(np.float32)
    dark_map[~valid_mask] = 0.0

    # 1) Downsample to 1.0 mm/px for fast coarse search (< 20 ms!)
    h, w = w_clean.shape
    ds = max(1, int(round(1.0 / mm_per_px)))
    if ds > 1:
        wc = cv2.resize(w_clean, (w // ds, h // ds), interpolation=cv2.INTER_AREA)
        dc = cv2.resize(dark_map, (w // ds, h // ds), interpolation=cv2.INTER_AREA)
        mm_c = mm_per_px * ds
    else:
        wc, dc, mm_c = w_clean, dark_map, mm_per_px

    sr_c = int(round(search_radius_m / (mm_c * 1e-3)))
    coarse_step = 3.0 if not fine_mode else 2.0
    coarse_yaws = np.arange(-yaw_search_half_deg, yaw_search_half_deg + 1e-6, coarse_step)
    dx_c, dy_c, yd_c, _ = _score_holder_pose_coarse(wc, dc, mm_c, coarse_yaws, sr_c)

    cp, sp = np.cos(patch_yaw_rad), np.sin(patch_yaw_rad)
    dx_c_m = dx_c * (mm_c * 1e-3)
    dy_c_m = dy_c * (mm_c * 1e-3)

    # 2) Sub-pixel refinement: exact 3D-to-2D CAD pinhole projection in Stage B (eliminates
    # flat-plane slot-recess parallax and table-specular bias); fast ortho refinement in Stage A.
    used_3d = False
    if fine_mode:
        hx_top0 = float(center_xy[0] + cp * dx_c_m - sp * dy_c_m)
        hy_top0 = float(center_xy[1] + sp * dx_c_m + cp * dy_c_m)
        yaw0 = wrap_half_pi(patch_yaw_rad + np.deg2rad(yd_c))
        hx_b, hy_b, yaw_world, sc_best, ok_3d = _refine_holder_3d_pinhole(
            rgb_raw,
            cam,
            hx_top0,
            hy_top0,
            yaw0,
            y_face,
            mask_wrist_gripper=True,
        )
        if ok_3d:
            used_3d = True
            R_h = _holder_frame_from_yaw(yaw_world)
            p_base = np.array([hx_b, hy_b, table_z_at(hx_b, hy_b)], dtype=np.float64)
            p_top = p_base + R_h @ np.array([0.0, 0.0, HOLDER_HEIGHT_M], dtype=np.float64)
            holder_xy_for_slot = (float(p_top[0]), float(p_top[1]))
            holder_ctr_out = (float(hx_b), float(hy_b))

    if not used_3d:
        dx_m, dy_m, yd_best, sc_best = _refine_holder_sparse(
            w_clean, dark_map, mm_per_px, dx_c_m, dy_c_m, yd_c
        )
        hx = float(center_xy[0] + cp * dx_m - sp * dy_m)
        hy = float(center_xy[1] + sp * dx_m + cp * dy_m)
        yaw_world = wrap_half_pi(patch_yaw_rad + np.deg2rad(yd_best))
        holder_xy_for_slot = (hx, hy)
        holder_ctr_out = (hx, hy)

    slot_idx, slot_xy, slot_margin = _identify_occupied_slot(
        rgb_raw=rgb_raw,
        cam=cam,
        holder_xy=holder_xy_for_slot,
        holder_yaw_rad=yaw_world,
        ortho_lum=lum,
        y_face=y_face,
        y_wood=y_wood,
        center_xy=center_xy,
        patch_yaw_rad=patch_yaw_rad,
        half_span_x_m=half_span_x_m,
        half_span_y_m=half_span_y_m,
        mm_per_px=mm_per_px,
        prefer_xy=prefer_slot_xy,
    )
    if used_3d:
        sx, sy = HOLDER_SLOT_XY_M[slot_idx]
        p_slot_tip = p_base + R_h @ np.array([sx, sy, HOLDER_PLUG_TIP_Z_M], dtype=np.float64)
        slot_xy = (float(p_slot_tip[0]), float(p_slot_tip[1]))
        sc_norm = float(np.clip((sc_best - 0.45) / 1.05, 0.0, 1.0))
    else:
        sc_norm = float(np.clip((sc_best - 0.30) / 0.85, 0.0, 1.0))

    conf = float(
        np.clip(
            0.65 * sc_norm + 0.35 * np.clip(slot_margin / 0.25, 0.0, 1.0),
            0.0,
            1.0,
        )
    )
    return slot_xy, holder_ctr_out, yaw_world, slot_idx, conf


def _find_two_object_blobs(
    white_mask: np.ndarray,
    white_score: np.ndarray,
    wx_grid: np.ndarray,
    wy_grid: np.ndarray,
    mm_per_px: float,
) -> list[tuple[float, float]]:
    """Locate compact 50-60 mm white tabletop object centers via matched-filter peak detection.

    Immune to blob merging even when socket and holder sit as close as 80 mm center-to-center.
    """
    del white_mask
    r_pad = int(round(36.0 / mm_per_px))
    coords = np.arange(-r_pad, r_pad + 1, dtype=np.float32) * mm_per_px
    gx, gy = np.meshgrid(coords, coords)
    rr = np.hypot(gx, gy)
    k_in = (rr <= 26.5).astype(np.float32)
    k_out = ((rr >= 30.0) & (rr <= 36.0)).astype(np.float32)
    kern = (k_in / max(float(k_in.sum()), 1.0)) - 0.75 * (k_out / max(float(k_out.sum()), 1.0))

    resp = cv2.matchTemplate(white_score.astype(np.float32), kern, cv2.TM_CCORR)
    resp_full = np.full(white_score.shape, -1e9, dtype=np.float32)
    resp_full[r_pad : r_pad + resp.shape[0], r_pad : r_pad + resp.shape[1]] = resp

    min_sep_px = int(round(68.0 / mm_per_px))
    work = resp_full.copy()
    peaks: list[tuple[float, float]] = []
    for _ in range(3):
        py, px = np.unravel_index(int(np.argmax(work)), work.shape)
        if float(work[py, px]) < 0.22:
            break
        peaks.append((float(wx_grid[py, px]), float(wy_grid[py, px])))
        cv2.circle(work, (int(px), int(py)), min_sep_px, -1e9, -1)
    return peaks


def localize_coarse_front_from_rgb(
    front_rgb: np.ndarray,
    front_cam: CameraParams,
) -> tuple[TargetEstimate2D, TargetEstimate2D]:
    """Pure-array Stage A tabletop localization from calibrated front RGB (zero task access).

    Returns (holder_plug_est, socket_est).
    """
    y_wood_raw = _estimate_wood_luminance_from_raw(front_rgb)
    center_tbl = (0.40, -0.20)
    ortho_all, valid_all, wx_all, wy_all = _rectify_plane_patch(
        front_rgb,
        front_cam,
        center_xy=center_tbl,
        yaw_rad=0.0,
        half_span_x_m=0.14,
        half_span_y_m=0.28,
        height_above_table_m=0.0190,
        mm_per_px=1.0,
        mask_wrist_gripper=False,
    )
    _, _, w_score_all, w_mask_all, y_wood_global = _compute_white_plastic_maps(
        ortho_all, valid_all, y_wood_ref=y_wood_raw
    )
    cands = _find_two_object_blobs(w_mask_all, w_score_all, wx_all, wy_all, mm_per_px=1.0)
    if len(cands) < 2:
        # Fallback: peak-pick directly from blurred white_score map (handles extreme brightness edge cases)
        blur = cv2.GaussianBlur(w_score_all, (31, 31), 0)
        work = blur.copy()
        cands = []
        for _ in range(2):
            py, px = np.unravel_index(int(np.argmax(work)), work.shape)
            cands.append((float(wx_all[py, px]), float(wy_all[py, px])))
            cv2.circle(work, (int(px), int(py)), 60, 0.0, -1)

    sock_evals = []
    hold_evals = []
    for cand_xy in cands[:3]:
        o_s, v_s, _, _ = _rectify_plane_patch(
            front_rgb,
            front_cam,
            center_xy=cand_xy,
            yaw_rad=0.0,
            half_span_x_m=0.060,
            half_span_y_m=0.060,
            height_above_table_m=SOCKET_TOP_HEIGHT_M,
            mm_per_px=0.5,
        )
        s_xy, s_yaw, s_conf = _fit_socket_in_patch(
            o_s,
            v_s,
            cand_xy,
            0.0,
            0.060,
            0.060,
            0.5,
            yaw_search_half_deg=65.0,
            disk_search_radius_m=0.018,
            y_wood_ref=y_wood_global,
        )
        sock_evals.append((s_xy, s_yaw, s_conf))

        o_h, v_h, _, _ = _rectify_plane_patch(
            front_rgb,
            front_cam,
            center_xy=cand_xy,
            yaw_rad=0.0,
            half_span_x_m=0.065,
            half_span_y_m=0.065,
            height_above_table_m=HOLDER_HEIGHT_M,
            mm_per_px=0.5,
        )
        p_xy, h_xy, h_yaw, sl_idx, h_conf = _fit_holder_in_patch(
            front_rgb,
            front_cam,
            o_h,
            v_h,
            cand_xy,
            0.0,
            0.065,
            0.065,
            0.5,
            yaw_search_half_deg=65.0,
            search_radius_m=0.020,
            y_wood_ref=y_wood_global,
        )
        hold_evals.append((p_xy, h_xy, h_yaw, sl_idx, h_conf))

    best_pair = (0, 1, -1e9)
    n_c = len(sock_evals)
    for ih in range(n_c):
        for is_ in range(n_c):
            if ih == is_:
                continue
            tot = hold_evals[ih][4] + sock_evals[is_][2]
            if tot > best_pair[2]:
                best_pair = (ih, is_, tot)
    ih, is_, _ = best_pair

    p_xy, h_xy, h_yaw, sl_idx, h_conf = hold_evals[ih]
    s_xy, s_yaw, s_conf = sock_evals[is_]

    holder_est = TargetEstimate2D(
        xy_m=(float(p_xy[0]), float(p_xy[1])),
        yaw_rad=float(h_yaw),
        confidence=float(h_conf),
        stage="coarse_front",
        holder_center_xy_m=(float(h_xy[0]), float(h_xy[1])),
        occupied_slot_idx=int(sl_idx),
    )
    socket_est = TargetEstimate2D(
        xy_m=(float(s_xy[0]), float(s_xy[1])),
        yaw_rad=float(s_yaw),
        confidence=float(s_conf),
        stage="coarse_front",
    )
    return holder_est, socket_est


def refine_overhead_wrist_from_rgb(
    wrist_rgb: np.ndarray,
    wrist_cam: CameraParams,
    target_kind: Literal["holder", "socket"],
    coarse_est: TargetEstimate2D,
) -> TargetEstimate2D:
    """Pure-array Stage B overhead wrist RGB refinement (0.25 mm/px orthophoto, zero task access)."""
    y_wood_raw = _estimate_wood_luminance_from_raw(wrist_rgb)

    if target_kind == "socket":
        half_span = 0.055
        ortho, valid, _, _ = _rectify_plane_patch(
            wrist_rgb,
            wrist_cam,
            center_xy=coarse_est.xy_m,
            yaw_rad=coarse_est.yaw_rad,
            half_span_x_m=half_span,
            half_span_y_m=half_span,
            height_above_table_m=SOCKET_PORT_RECESS_HEIGHT_M,
            mm_per_px=0.25,
            mask_wrist_gripper=True,
        )
        s_xy, s_yaw, s_conf = _fit_socket_in_patch(
            ortho,
            valid,
            coarse_est.xy_m,
            coarse_est.yaw_rad,
            half_span,
            half_span,
            mm_per_px=0.25,
            yaw_search_half_deg=18.0,
            disk_search_radius_m=0.014,
            fine_mode=True,
            y_wood_ref=y_wood_raw,
        )
        return TargetEstimate2D(
            xy_m=(float(s_xy[0]), float(s_xy[1])),
            yaw_rad=float(s_yaw),
            confidence=float(s_conf),
            stage="fine_wrist",
        )

    if target_kind == "holder":
        holder_ctr_hint = getattr(coarse_est, "holder_center_xy_m", None)
        patch_center = holder_ctr_hint if holder_ctr_hint is not None else coarse_est.xy_m
        half_span = 0.068 if holder_ctr_hint is not None else 0.076
        search_r = 0.016 if holder_ctr_hint is not None else 0.032
        ortho, valid, _, _ = _rectify_plane_patch(
            wrist_rgb,
            wrist_cam,
            center_xy=patch_center,
            yaw_rad=coarse_est.yaw_rad,
            half_span_x_m=half_span,
            half_span_y_m=half_span,
            height_above_table_m=HOLDER_HEIGHT_M,
            mm_per_px=0.25,
            mask_wrist_gripper=True,
        )
        p_xy, h_xy, h_yaw, sl_idx, h_conf = _fit_holder_in_patch(
            wrist_rgb,
            wrist_cam,
            ortho,
            valid,
            patch_center,
            coarse_est.yaw_rad,
            half_span,
            half_span,
            mm_per_px=0.25,
            yaw_search_half_deg=18.0,
            search_radius_m=search_r,
            fine_mode=True,
            prefer_slot_xy=coarse_est.xy_m,
            y_wood_ref=y_wood_raw,
        )
        return TargetEstimate2D(
            xy_m=(float(p_xy[0]), float(p_xy[1])),
            yaw_rad=float(h_yaw),
            confidence=float(h_conf),
            stage="fine_wrist",
            holder_center_xy_m=(float(h_xy[0]), float(h_xy[1])),
            occupied_slot_idx=int(sl_idx),
        )

    raise ValueError(f"Unknown target_kind {target_kind!r}; expected 'holder' or 'socket'")


def localize_coarse_front(
    task, obs: dict | None = None, *, use_hires: bool = True
) -> tuple[TargetEstimate2D, TargetEstimate2D]:
    """Stage A runtime wrapper: reads ONLY front RGB (brightness-faithful) + robot-only front FK."""
    front_cam = extract_robot_camera_params(task, "front")
    if use_hires:
        front_rgb = render_camera_rgb_hires(task, "front", size=HIRES_SIZE)
    else:
        if obs is None or "observation.images.front" not in obs:
            raise ValueError("obs['observation.images.front'] required when use_hires=False")
        front_rgb = np.asarray(obs["observation.images.front"], dtype=np.uint8)
    return localize_coarse_front_from_rgb(front_rgb, front_cam)


def refine_overhead_wrist(
    task,
    obs: dict | None,
    target_kind: Literal["holder", "socket"],
    coarse_est: TargetEstimate2D,
) -> TargetEstimate2D:
    """Stage B runtime wrapper: reads ONLY 640x640 wrist RGB (brightness-faithful) + robot-only wrist FK."""
    del obs  # Renders native 640x640 wrist RGB with task.brightness and geomgroup[3]=0
    wrist_cam = extract_robot_camera_params(task, "wrist")
    wrist_rgb = render_camera_rgb_hires(task, "wrist", size=HIRES_SIZE)
    return refine_overhead_wrist_from_rgb(wrist_rgb, wrist_cam, target_kind, coarse_est)
