# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests and zero-privileged-pose static AST audit for wide_rgb_localizer."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from examples.embodiment.usb_rlt.wide import wide_rgb_localizer as loc

FORBIDDEN_ATTRS = {
    "object_pose",
    "insertion_metrics",
    "port",
    "S",
    "initial_tip",
    "initial_rotation",
    "xpos",
    "xmat",
    "xquat",
    "site_xpos",
    "site_xmat",
    "geom_xpos",
    "geom_xmat",
    "geom_pos",
    "geom_quat",
    "geom_size",
    "body_pos",
    "body_quat",
    "contact",
    "contact_info",
}

FORBIDDEN_LITERALS = {
    "usb_holder",
    "socket_body",
    "usb_free",
    "plug",
    "table",
    "workbench",
}


def test_zero_privileged_pose_static_ast() -> None:
    """Prove wide_rgb_localizer.py contains zero privileged pose, depth, object, or table/workbench queries."""
    src_path = Path(loc.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    # Check attribute accesses on `task` / `task.d` / `task.rd` / `task.m` / `task.rm`
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            # Allow `cam.xmat` on CameraParams dataclass (explicit robot-only camera extrinsics)
            if (
                node.attr == "xmat"
                and isinstance(node.value, ast.Name)
                and node.value.id == "cam"
            ):
                continue
            raise AssertionError(
                f"Forbidden privileged attribute access `.{node.attr}` at line {node.lineno}"
            )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr in ("body", "site", "geom", "joint", "mj_name2id")
                and node.args
            ):
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        val_l = arg.value.lower()
                        if any(
                            tok in val_l
                            for tok in (
                                "holder",
                                "socket",
                                "plug",
                                "port",
                                "tip",
                                "table",
                                "workbench",
                            )
                        ):
                            raise AssertionError(
                                f"Forbidden object/table query `{node.func.attr}({arg.value!r})` at line {node.lineno}"
                            )
        # Ensure depth/segmentation rendering is never enabled on mujoco.Renderer
        if isinstance(node, ast.Attribute) and node.attr in (
            "enable_depth_rendering",
            "enable_segmentation_rendering",
        ):
            raise AssertionError(
                f"Forbidden renderer mode `.{node.attr}` at line {node.lineno}"
            )


def test_table_plane_and_bounds() -> None:
    """Verify static workbench plane height and boundary mask match canonical training_scene_v3."""
    z_h = loc.table_z_at(0.38940, -0.25594)
    z_s = loc.table_z_at(0.39222, -0.15301)
    assert abs(z_h - 0.80138) < 1e-4, f"Expected table_z ~0.80138 at holder, got {z_h}"
    assert abs(z_s - 0.80136) < 1e-4, f"Expected table_z ~0.80136 at socket, got {z_s}"

    xs = np.array([0.25, 0.36, 0.40, 0.95])
    ys = np.array([-0.20, -0.20, -0.20, -0.20])
    m = loc.on_table_mask(xs, ys, margin_m=0.020)
    assert m.tolist() == [False, True, True, False], (
        f"Unexpected tabletop mask: {m.tolist()}"
    )


def test_camera_projection_and_yaw_wrapping() -> None:
    """Verify OpenGL pinhole projection round-trip and (-pi/2, pi/2] yaw folding."""
    cam = loc.CameraParams(
        pos=np.array([0.40, -0.20, 1.00], dtype=np.float64),
        xmat=np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        ),
        fovy_deg=90.0,
    )
    pts = np.array([[0.40, -0.20, 0.80], [0.50, -0.10, 0.80]], dtype=np.float64)
    u, v, d = loc.project_world_points(pts, cam, width=640, height=640)
    assert np.allclose(d, [0.20, 0.20]), f"Unexpected depth: {d}"
    assert np.allclose([u[0], v[0]], [320.0, 320.0]), (
        f"Optical center mismatch: {(u[0], v[0])}"
    )
    assert np.allclose([u[1], v[1]], [480.0, 160.0]), (
        f"Off-axis projection mismatch: {(u[1], v[1])}"
    )

    for deg, expected_deg in [
        (0.0, 0.0),
        (45.0, 45.0),
        (-45.0, -45.0),
        (178.0, -2.0),
        (-182.0, -2.0),
    ]:
        got = np.rad2deg(loc.wrap_half_pi(np.deg2rad(deg)))
        assert abs(got - expected_deg) < 1e-6, (
            f"wrap_half_pi({deg}) expected {expected_deg}, got {got}"
        )


def test_holder_frame_and_visible_slot_wall_visibility() -> None:
    """Verify tilted-workbench holder frame and directional 3D slot-wall visibility."""
    for yaw_deg in (-45.0, -15.0, 0.0, 20.0, 45.0):
        yaw = np.deg2rad(yaw_deg)
        R_h = loc._holder_frame_from_yaw(yaw)
        assert np.allclose(R_h.T @ R_h, np.eye(3), atol=1e-12), (
            f"R_h not orthonormal at yaw={yaw_deg}"
        )
        assert abs(float(np.linalg.det(R_h)) - 1.0) < 1e-12, (
            f"R_h not right-handed at yaw={yaw_deg}"
        )
        assert np.allclose(R_h[:, 2], loc.TABLE_NORMAL, atol=1e-12), (
            "Holder +Z must align with TABLE_NORMAL"
        )
        got_yaw = np.rad2deg(np.arctan2(R_h[1, 0], R_h[0, 0]))
        assert abs(got_yaw - yaw_deg) < 0.05, (
            f"Holder +X yaw mismatch: expected {yaw_deg}, got {got_yaw}"
        )

    # Slanted +Y / -X wrist camera: must see -Y wall (never occluded +Y wall) and +X wall on right columns.
    cam_pos_y = np.array([-0.0145, +0.0515, +0.2315], dtype=np.float64)
    walls_py, rims_py = loc._build_visible_holder_slot_samples(cam_pos_y)
    z_lo = loc.HOLDER_SLOT_FLOOR_Z_M + loc.HOLDER_SLOT_WALL_Z_MARGIN_M
    z_hi = loc.HOLDER_SLOT_RIM_Z_M - loc.HOLDER_SLOT_WALL_Z_MARGIN_M
    a = 0.5 * loc.HOLDER_SLOT_W_M
    b = 0.5 * loc.HOLDER_SLOT_L_M
    for k, (sx, sy) in enumerate(loc.HOLDER_SLOT_XY_M):
        w_pts = walls_py[k]
        assert len(w_pts) > 0 and len(rims_py[k]) > 0, (
            f"Slot {k} expected visible walls from +Y camera"
        )
        # No sample should lie on the occluded +Y wall (y == sy + b).
        assert not np.any(np.isclose(w_pts[:, 1], sy + b, atol=1e-5))
        # -Y wall must be visible on every slot.
        assert np.any(np.isclose(w_pts[:, 1], sy - b, atol=1e-5))
        # All samples must lie within recessed depth bounds and exit clear of the top chamfer.
        assert (
            float(w_pts[:, 2].min()) >= z_lo - 1e-6
            and float(w_pts[:, 2].max()) <= z_hi + 1e-6
        )
        d_ray = cam_pos_y[None, :] - w_pts
        t_top = (loc.HOLDER_SLOT_RIM_Z_M - w_pts[:, 2]) / d_ray[:, 2]
        x_exit = w_pts[:, 0] + t_top * d_ray[:, 0] - sx
        y_exit = w_pts[:, 1] + t_top * d_ray[:, 1] - sy
        assert np.all(np.abs(x_exit) <= a - loc.HOLDER_SLOT_CHAMFER_M + 1e-6)
        assert np.all(np.abs(y_exit) <= b - loc.HOLDER_SLOT_CHAMFER_M + 1e-6)
        if sx >= 0.006:
            assert np.any(np.isclose(w_pts[:, 0], sx + a, atol=1e-5))

    # Opposite -Y camera: must see +Y wall and never occluded -Y wall.
    cam_neg_y = np.array([+0.0145, -0.0515, +0.2315], dtype=np.float64)
    walls_ny, _ = loc._build_visible_holder_slot_samples(cam_neg_y)
    for k, (_, sy) in enumerate(loc.HOLDER_SLOT_XY_M):
        w_pts = walls_ny[k]
        assert np.any(
            np.isclose(w_pts[:, 1], sy + 0.5 * loc.HOLDER_SLOT_L_M, atol=1e-5)
        )
        assert not np.any(
            np.isclose(w_pts[:, 1], sy - 0.5 * loc.HOLDER_SLOT_L_M, atol=1e-5)
        )


def _render_synthetic_holder_rgb(
    h_base_xy: tuple[float, float],
    yaw_rad: float,
    cam: loc.CameraParams,
    occupied_slot: int = 0,
    size: int = 640,
    specular_table: bool = True,
    dz_table_m: float = 0.0,
) -> np.ndarray:
    """Exact pinhole ray-cast of 3D holder (top face, outer walls, recessed slot walls) onto shifted table."""
    h_base = np.array(
        [h_base_xy[0], h_base_xy[1], loc.table_z_at(*h_base_xy) + float(dz_table_m)],
        dtype=np.float64,
    )
    R_h = loc._holder_frame_from_yaw(yaw_rad)
    cam_h = R_h.T @ (cam.pos - h_base)

    # Background: warm wood with optional achromatic specular glare (mimics swapped tabletop reflection).
    img = np.zeros((size, size, 3), dtype=np.uint8)
    if specular_table:
        img[:, :] = (188, 186, 183)
    else:
        img[:, :] = (176, 158, 136)

    # Compute viewing ray direction in holder local coordinates for pixels inside the holder bbox.
    f = 0.5 * float(size) / np.tan(np.deg2rad(cam.fovy_deg) * 0.5)
    box = np.array(
        [
            [sx, sy, sz]
            for sx in (-0.032, 0.032)
            for sy in (-0.029, 0.029)
            for sz in (0.0, loc.HOLDER_HEIGHT_M)
        ],
        dtype=np.float64,
    )
    ub, vb, _ = loc.project_world_points(h_base + box @ R_h.T, cam, size, size)
    u0 = max(0, int(np.floor(ub.min())) - 2)
    u1 = min(size, int(np.ceil(ub.max())) + 3)
    v0 = max(0, int(np.floor(vb.min())) - 2)
    v1 = min(size, int(np.ceil(vb.max())) + 3)

    # 2x2 supersampled ray-cast centered on integer pixel indices (matches project_world_points).
    sub_u = np.arange(u0 * 2, u1 * 2, dtype=np.float64) * 0.5 - 0.25
    sub_v = np.arange(v0 * 2, v1 * 2, dtype=np.float64) * 0.5 - 0.25
    uu, vv = np.meshgrid(sub_u, sub_v)
    dir_c = np.stack(
        [(uu - 0.5 * size) / f, (0.5 * size - vv) / f, -np.ones_like(uu)], axis=-1
    )
    dir_h = dir_c @ (cam.xmat.T @ R_h)  # (2H, 2W, 3)

    hw, hd = loc.HOLDER_EDGE_HALF_W_M, loc.HOLDER_EDGE_HALF_D_M
    z_top = loc.HOLDER_HEIGHT_M
    z_rim = loc.HOLDER_SLOT_RIM_Z_M
    z_bot = loc.HOLDER_SLOT_FLOOR_Z_M
    a, b = 0.5 * loc.HOLDER_SLOT_W_M, 0.5 * loc.HOLDER_SLOT_L_M
    ch = loc.HOLDER_SLOT_CHAMFER_M

    # 1) Outer vertical walls (z in [0, z_top], darker shaded white plastic ~162)
    bg = np.array(
        (188, 186, 183) if specular_table else (176, 158, 136), dtype=np.float32
    )
    patch = np.broadcast_to(bg, uu.shape + (3,)).copy()
    for axis, bound in ((0, -hw), (0, hw), (1, -hd), (1, hd)):
        t = (bound - cam_h[axis]) / np.where(
            np.abs(dir_h[..., axis]) > 1e-9, dir_h[..., axis], 1e-9
        )
        hit = cam_h + t[..., None] * dir_h
        other = 1 - axis
        lim = hd if axis == 0 else hw
        on_wall = (
            (t > 0.0)
            & (hit[..., 2] >= 0.0)
            & (hit[..., 2] <= z_top)
            & (np.abs(hit[..., other]) <= lim)
        )
        patch[on_wall] = (162.0, 162.0, 159.0)

    # 2) Top white face at z = z_top with smooth 0.30 mm outer 45-deg bevel ramp + 8 recessed slots
    t_top = (z_top - cam_h[2]) / np.where(
        np.abs(dir_h[..., 2]) > 1e-9, dir_h[..., 2], 1e-9
    )
    p_top = cam_h + t_top[..., None] * dir_h
    d_edge = np.maximum(np.abs(p_top[..., 0]) - hw, np.abs(p_top[..., 1]) - hd)
    in_bevel = (t_top > 0.0) & (d_edge <= 0.0003)
    if np.any(in_bevel):
        # Smooth bevel transition centered at d_edge = 0: 235 inside (-0.3 mm) -> 162 outside (+0.3 mm).
        alpha = np.clip((0.0003 - d_edge[in_bevel]) / 0.0006, 0.0, 1.0).astype(
            np.float32
        )
        c_val = 162.0 + alpha * (235.0 - 162.0)
        patch[in_bevel] = np.stack(
            [c_val, c_val, c_val - 3.5 * alpha - 3.0 * (1.0 - alpha)], axis=-1
        )

    t_rim = (z_rim - cam_h[2]) / np.where(
        np.abs(dir_h[..., 2]) > 1e-9, dir_h[..., 2], 1e-9
    )
    p_rim = cam_h + t_rim[..., None] * dir_h
    t_bot = (z_bot - cam_h[2]) / np.where(
        np.abs(dir_h[..., 2]) > 1e-9, dir_h[..., 2], 1e-9
    )
    p_bot = cam_h + t_bot[..., None] * dir_h

    for k, (sx, sy) in enumerate(loc.HOLDER_SLOT_XY_M):
        in_chamfer = (np.abs(p_top[..., 0] - sx) <= a + ch) & (
            np.abs(p_top[..., 1] - sy) <= b + ch
        )
        in_open = (np.abs(p_rim[..., 0] - sx) <= a) & (np.abs(p_rim[..., 1] - sy) <= b)
        if k == occupied_slot:
            patch[in_open] = (246.0, 246.0, 244.0)
            continue
        # 45-deg top chamfer band around the slot rim (~205), then dark vertical inner walls (~160).
        patch[in_chamfer & (~in_open)] = (205.0, 205.0, 202.0)
        hits_wall = in_open & (
            (np.abs(p_bot[..., 0] - sx) > a) | (np.abs(p_bot[..., 1] - sy) > b)
        )
        patch[hits_wall] = (160.0, 160.0, 158.0)

    img[v0:v1, u0:u1] = (
        patch.reshape(v1 - v0, 2, u1 - u0, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
    )
    return img


def _render_synthetic_socket_rgb(
    s_port_xy: tuple[float, float],
    yaw_rad: float,
    cam: loc.CameraParams,
    size: int = 640,
    dz_table_m: float = 0.0,
    with_held_plug_occlusion: bool = True,
) -> np.ndarray:
    """Exact 2x2 supersampled ray-cast of two-tier circular socket puck + USB-A port + optional plug occlusion."""
    s_base = np.array(
        [s_port_xy[0], s_port_xy[1], loc.table_z_at(*s_port_xy) + float(dz_table_m)],
        dtype=np.float64,
    )
    R_s = loc._holder_frame_from_yaw(yaw_rad)
    cam_s = R_s.T @ (cam.pos - s_base)

    img = np.full((size, size, 3), (186, 174, 154), dtype=np.uint8)
    f = 0.5 * float(size) / np.tan(np.deg2rad(cam.fovy_deg) * 0.5)
    box = np.array(
        [
            [sx, sy, sz]
            for sx in (-0.036, 0.036)
            for sy in (-0.036, 0.036)
            for sz in (0.0, loc.SOCKET_TOP_HEIGHT_M)
        ],
        dtype=np.float64,
    )
    ub, vb, _ = loc.project_world_points(s_base + box @ R_s.T, cam, size, size)
    u0 = max(0, int(np.floor(ub.min())) - 2)
    u1 = min(size, int(np.ceil(ub.max())) + 3)
    v0 = max(0, int(np.floor(vb.min())) - 2)
    v1 = min(size, int(np.ceil(vb.max())) + 3)

    sub_u = np.arange(u0 * 2, u1 * 2, dtype=np.float64) * 0.5 - 0.25
    sub_v = np.arange(v0 * 2, v1 * 2, dtype=np.float64) * 0.5 - 0.25
    uu, vv = np.meshgrid(sub_u, sub_v)
    dir_c = np.stack(
        [(uu - 0.5 * size) / f, (0.5 * size - vv) / f, -np.ones_like(uu)], axis=-1
    )
    dir_s = dir_c @ (cam.xmat.T @ R_s)

    dx_d, dy_d = loc.SOCKET_DOCK_OFF_X_M, loc.SOCKET_DOCK_OFF_Y_M
    bg = np.array((186.0, 174.0, 154.0), dtype=np.float32)
    patch = np.broadcast_to(bg, uu.shape + (3,)).copy()

    # 1) Outer white shelf at z = SOCKET_RIM_HEIGHT_M with smooth 0.60 mm outer bevel centered at SOCKET_RIM_RADIUS_M
    t_rim = (loc.SOCKET_RIM_HEIGHT_M - cam_s[2]) / np.where(
        np.abs(dir_s[..., 2]) > 1e-9, dir_s[..., 2], 1e-9
    )
    p_rim = cam_s + t_rim[..., None] * dir_s
    r_rim = np.hypot(p_rim[..., 0] - dx_d, p_rim[..., 1] - dy_d)
    in_rim = (t_rim > 0.0) & (r_rim <= loc.SOCKET_RIM_RADIUS_M + 0.0005)
    if np.any(in_rim):
        alpha_r = np.clip(
            (loc.SOCKET_RIM_RADIUS_M + 0.0003 - r_rim[in_rim]) / 0.0006, 0.0, 1.0
        ).astype(np.float32)
        c_r = 176.0 + alpha_r * (224.0 - 176.0)
        patch[in_rim] = np.stack([c_r, c_r, c_r - 2.0], axis=-1)

    # 2) Inner raised-plateau bevel groove at z = SOCKET_STEP_HEIGHT_M (smooth V-dip centered at SOCKET_STEP_RADIUS_M)
    t_st = (loc.SOCKET_STEP_HEIGHT_M - cam_s[2]) / np.where(
        np.abs(dir_s[..., 2]) > 1e-9, dir_s[..., 2], 1e-9
    )
    p_st = cam_s + t_st[..., None] * dir_s
    r_st = np.hypot(p_st[..., 0] - dx_d, p_st[..., 1] - dy_d)
    d_st = np.abs(r_st - loc.SOCKET_STEP_RADIUS_M)
    on_groove = (t_st > 0.0) & (d_st <= 0.0009)
    if np.any(on_groove):
        c_g = (184.0 + (d_st[on_groove] / 0.0009) * (224.0 - 184.0)).astype(np.float32)
        patch[on_groove] = np.stack([c_g, c_g, c_g - 2.0], axis=-1)

    # 3) Flat top circular plateau at z = SOCKET_TOP_HEIGHT_M
    t_top = (loc.SOCKET_TOP_HEIGHT_M - cam_s[2]) / np.where(
        np.abs(dir_s[..., 2]) > 1e-9, dir_s[..., 2], 1e-9
    )
    p_top = cam_s + t_top[..., None] * dir_s
    r_top = np.hypot(p_top[..., 0] - dx_d, p_top[..., 1] - dy_d)
    patch[(t_top > 0.0) & (r_top <= loc.SOCKET_STEP_RADIUS_M - 0.0009)] = (
        226.0,
        226.0,
        224.0,
    )

    # 4) Dark LED dot at (SOCKET_LED_DOT_X_M, 0) on top plateau
    on_dot = (t_top > 0.0) & (
        np.hypot(p_top[..., 0] - loc.SOCKET_LED_DOT_X_M, p_top[..., 1]) <= 0.0011
    )
    patch[on_dot] = (110.0, 110.0, 110.0)

    # 5) Dark recessed USB-A port cavity at z = SOCKET_PORT_RECESS_HEIGHT_M
    t_port = (loc.SOCKET_PORT_RECESS_HEIGHT_M - cam_s[2]) / np.where(
        np.abs(dir_s[..., 2]) > 1e-9, dir_s[..., 2], 1e-9
    )
    p_port = cam_s + t_port[..., None] * dir_s
    in_port = (
        (t_port > 0.0)
        & (
            np.abs(p_port[..., 0] - loc.SOCKET_PORT_CAVITY_VIS_X_M)
            <= 0.5 * loc.SOCKET_PORT_W_M
        )
        & (np.abs(p_port[..., 1]) <= 0.5 * loc.SOCKET_PORT_L_M)
    )
    patch[in_port] = (55.0, 55.0, 55.0)

    img[v0:v1, u0:u1] = (
        patch.reshape(v1 - v0, 2, u1 - u0, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
    )
    if with_held_plug_occlusion:
        # Synthetic held USB plug occluding the lower central strip (matches real P3 wrist occlusion).
        img[447:540, 305:335] = (232, 232, 230)
        img[486:, :] = (25, 25, 25)
    return img


def test_refine_holder_3d_pinhole_parallax_and_specular() -> None:
    """Verify exact 4-DoF 3D pinhole refinement recovers sub-0.4 mm XY and Z under slanted view + glare."""
    for h_xy, yaw_deg, occ_slot in (
        ((0.380, -0.060), +20.0, 0),
        ((0.372, -0.110), -35.0, 5),
    ):
        yaw_rad = np.deg2rad(yaw_deg)
        R_h = loc._holder_frame_from_yaw(yaw_rad)
        h_base = np.array([h_xy[0], h_xy[1], loc.table_z_at(*h_xy)], dtype=np.float64)
        cam_pos = h_base + R_h @ np.array([-0.0145, +0.0515, +0.2315], dtype=np.float64)
        back = cam_pos - (h_base + R_h @ np.array([0.0, 0.0, loc.HOLDER_HEIGHT_M]))
        back /= np.linalg.norm(back)
        right = np.cross(R_h[:, 1], back)
        right /= np.linalg.norm(right)
        up = np.cross(back, right)
        cam = loc.CameraParams(
            pos=cam_pos, xmat=np.column_stack([right, up, back]), fovy_deg=87.0
        )

        rgb = _render_synthetic_holder_rgb(
            h_xy, yaw_rad, cam, occupied_slot=occ_slot, specular_table=True
        )
        h_top = h_base + R_h @ np.array([0.0, 0.0, loc.HOLDER_HEIGHT_M])
        hx_b, hy_b, z_est, yaw_est, sc, ok = loc._refine_holder_3d_pinhole(
            rgb,
            cam,
            float(h_top[0] + 0.0016),
            float(h_top[1] - 0.0018),
            yaw_rad + np.deg2rad(2.3),
            y_face_init=235.0,
            mask_wrist_gripper=False,
        )
        assert ok, "Expected 3D pinhole refiner to succeed on valid synthetic view"
        pos_err_mm = float(np.hypot(hx_b - h_xy[0], hy_b - h_xy[1]) * 1000.0)
        z_err_mm = abs(float((z_est - h_base[2]) * 1000.0))
        yaw_err_deg = abs(float(np.rad2deg(loc.wrap_half_pi(yaw_est - yaw_rad))))
        assert pos_err_mm < 0.40, (
            f"Expected base pos err < 0.40 mm at yaw={yaw_deg}, got {pos_err_mm:.3f} mm"
        )
        assert z_err_mm < 0.75, (
            f"Expected z err < 0.75 mm at yaw={yaw_deg}, got {z_err_mm:.3f} mm"
        )
        assert yaw_err_deg < 0.50, (
            f"Expected yaw err < 0.50 deg at yaw={yaw_deg}, got {yaw_err_deg:.3f} deg"
        )
        assert sc > 1.2, f"Expected strong match score > 1.2, got {sc:.3f}"

        R_est = loc._holder_frame_from_yaw(yaw_est)
        p_base_est = np.array([hx_b, hy_b, z_est], dtype=np.float64)
        sx, sy = loc.HOLDER_SLOT_XY_M[occ_slot]
        tip_gt = h_base + R_h @ np.array(
            [sx, sy, loc.HOLDER_PLUG_TIP_Z_M], dtype=np.float64
        )
        tip_est = p_base_est + R_est @ np.array(
            [sx, sy, loc.HOLDER_PLUG_TIP_Z_M], dtype=np.float64
        )
        tip_err_mm = float(np.linalg.norm(tip_est[:2] - tip_gt[:2]) * 1000.0)
        assert tip_err_mm < 0.40, (
            f"Expected slot tip err < 0.40 mm, got {tip_err_mm:.3f} mm"
        )

        # Flat-plane z=18 mm rectification suffers large parallax + specular pull on the same image.
        ortho, valid, _, _ = loc._rectify_plane_patch(
            rgb,
            cam,
            (float(h_top[0]), float(h_top[1])),
            yaw_rad,
            0.068,
            0.068,
            loc.HOLDER_HEIGHT_M,
            0.25,
        )
        lum, _, w_sc, w_m, _ = loc._compute_white_plastic_maps(
            ortho, valid, y_wood_ref=143.0
        )
        yf = float(np.percentile(lum[w_m], 80))
        dark = np.clip((yf - lum) / max(yf, 20.0), 0.0, 1.0).astype(np.float32)
        dx_f, dy_f, yd_f, _ = loc._refine_holder_sparse(
            w_sc, dark, 0.25, 0.0016, -0.0018, 2.3
        )
        cp, sp = np.cos(yaw_rad), np.sin(yaw_rad)
        hx_f = float(h_top[0]) + cp * dx_f - sp * dy_f
        hy_f = float(h_top[1]) + sp * dx_f + cp * dy_f
        yaw_f = loc.wrap_half_pi(yaw_rad + np.deg2rad(yd_f))
        tip_flat = np.array(
            [
                hx_f + np.cos(yaw_f) * sx - np.sin(yaw_f) * sy,
                hy_f + np.sin(yaw_f) * sx + np.cos(yaw_f) * sy,
            ]
        )
        flat_err_mm = float(np.linalg.norm(tip_flat - tip_gt[:2]) * 1000.0)
        assert tip_err_mm < 0.40 * flat_err_mm, (
            f"3D pinhole ({tip_err_mm:.3f} mm) should strongly beat flat-plane ({flat_err_mm:.3f} mm)"
        )

    blank = np.full((640, 640, 3), (176, 158, 136), dtype=np.uint8)
    _, _, _, _, sc_blank, ok_blank = loc._refine_holder_3d_pinhole(
        blank,
        cam,
        float(h_top[0]),
        float(h_top[1]),
        yaw_rad,
        y_face_init=235.0,
        mask_wrist_gripper=False,
    )
    assert ok_blank and sc_blank < 0.25, (
        f"Expected blank wood score < 0.25, got {sc_blank:.3f}"
    )


def test_4dof_pinhole_table_height_recovery_holder_and_socket() -> None:
    """Verify 4-DoF (x, y, z_table_m, yaw) pinhole recovery across +-20 mm uncalibrated table Z shifts."""
    # TargetEstimate2D backward-compatible default + explicit z_table_m
    est_legacy = loc.TargetEstimate2D(
        xy_m=(0.40, -0.20), yaw_rad=0.0, confidence=0.9, stage="fine_wrist"
    )
    assert est_legacy.z_table_m is None
    est_z = loc.TargetEstimate2D(
        xy_m=(0.40, -0.20),
        yaw_rad=0.1,
        confidence=0.95,
        stage="fine_wrist",
        z_table_m=0.821,
    )
    assert abs(float(est_z.z_table_m) - 0.821) < 1e-9

    # Realistic off-axis wrist camera (+62.5 mm +Y_tool, z_cam = 1.052 m -> ~215-255 mm above table)
    xy_obj = (0.390, -0.180)
    yaw_rad = np.deg2rad(-25.0)
    z_nom = float(loc.table_z_at(*xy_obj))
    cam_pos = np.array([xy_obj[0], xy_obj[1] + 0.0625, 1.052], dtype=np.float64)
    cam = loc.CameraParams(
        pos=cam_pos,
        xmat=np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        ),
        fovy_deg=87.0,
    )

    for dz_mm in (-20.0, 0.0, +20.0):
        dz_m = dz_mm * 1e-3
        z_true = z_nom + dz_m

        # 1) Holder 4-DoF recovery from stale nominal z_table_init=None
        rgb_h = _render_synthetic_holder_rgb(
            xy_obj, yaw_rad, cam, occupied_slot=2, specular_table=False, dz_table_m=dz_m
        )
        # Apparent XY when back-projected onto stale nominal z_nom plane (simulates biased Stage A)
        p_true_top = np.array(
            [xy_obj[0], xy_obj[1], z_true + loc.HOLDER_HEIGHT_M], dtype=np.float64
        )
        t_app = (z_nom + loc.HOLDER_HEIGHT_M - cam.pos[2]) / (
            p_true_top[2] - cam.pos[2]
        )
        p_app = cam.pos + t_app * (p_true_top - cam.pos)
        hx, hy, hz, hyaw, hsc, hok = loc._refine_holder_3d_pinhole(
            rgb_h,
            cam,
            float(p_app[0] + 0.0012),
            float(p_app[1] - 0.0010),
            yaw_rad + np.deg2rad(2.0),
            y_face_init=235.0,
            z_table_init=None,
            mask_wrist_gripper=True,
        )
        assert hok and hsc > 1.2, (
            f"Holder 4-DoF failed at dz={dz_mm:+.0f}mm (sc={hsc:.3f})"
        )
        h_xy_err = float(np.hypot(hx - xy_obj[0], hy - xy_obj[1]) * 1000.0)
        h_z_err = abs(float((hz - z_true) * 1000.0))
        h_yaw_err = abs(float(np.rad2deg(loc.wrap_half_pi(hyaw - yaw_rad))))
        assert h_xy_err < 0.45, (
            f"Holder 4-DoF XY err {h_xy_err:.3f} mm at dz={dz_mm:+.0f}mm"
        )
        assert h_z_err < 0.75, (
            f"Holder 4-DoF Z err {h_z_err:.3f} mm at dz={dz_mm:+.0f}mm"
        )
        assert h_yaw_err < 0.50, (
            f"Holder 4-DoF yaw err {h_yaw_err:.3f} deg at dz={dz_mm:+.0f}mm"
        )

        # 2) Socket 4-DoF recovery WITH synthetic held-plug occlusion from stale nominal z_table_init=None
        rgb_s = _render_synthetic_socket_rgb(
            xy_obj, yaw_rad, cam, dz_table_m=dz_m, with_held_plug_occlusion=True
        )
        p_true_s = np.array(
            [xy_obj[0], xy_obj[1], z_true + loc.SOCKET_TOP_HEIGHT_M], dtype=np.float64
        )
        t_app_s = (z_nom + loc.SOCKET_TOP_HEIGHT_M - cam.pos[2]) / (
            p_true_s[2] - cam.pos[2]
        )
        p_app_s = cam.pos + t_app_s * (p_true_s - cam.pos)
        sx, sy, sz, syaw, ssc, sok = loc._refine_socket_3d_pinhole(
            rgb_s,
            cam,
            float(p_app_s[0] - 0.0012),
            float(p_app_s[1] + 0.0012),
            yaw_rad - np.deg2rad(2.0),
            y_face_init=225.0,
            z_table_init=None,
            mask_wrist_gripper=True,
            apply_vis_offset=False,
        )
        assert sok and ssc > 1.2, (
            f"Socket 4-DoF failed at dz={dz_mm:+.0f}mm (sc={ssc:.3f})"
        )
        s_xy_err = float(np.hypot(sx - xy_obj[0], sy - xy_obj[1]) * 1000.0)
        s_z_err = abs(float((sz - z_true) * 1000.0))
        s_yaw_err = abs(float(np.rad2deg(loc.wrap_half_pi(syaw - yaw_rad))))
        assert s_xy_err < 0.45, (
            f"Socket 4-DoF XY err {s_xy_err:.3f} mm at dz={dz_mm:+.0f}mm"
        )
        assert s_z_err < 0.85, (
            f"Socket 4-DoF Z err {s_z_err:.3f} mm at dz={dz_mm:+.0f}mm"
        )
        assert s_yaw_err < 1.00, (
            f"Socket 4-DoF yaw err {s_yaw_err:.3f} deg at dz={dz_mm:+.0f}mm"
        )

    blank = np.full((640, 640, 3), (186, 174, 154), dtype=np.uint8)
    _, _, _, _, ssc_blank, sok_blank = loc._refine_socket_3d_pinhole(
        blank,
        cam,
        xy_obj[0],
        xy_obj[1],
        yaw_rad,
        y_face_init=225.0,
        mask_wrist_gripper=True,
        apply_vis_offset=False,
    )
    assert sok_blank and ssc_blank < 0.25, (
        f"Expected blank wood socket score < 0.25, got {ssc_blank:.3f}"
    )


if __name__ == "__main__":
    test_zero_privileged_pose_static_ast()
    test_table_plane_and_bounds()
    test_camera_projection_and_yaw_wrapping()
    test_holder_frame_and_visible_slot_wall_visibility()
    test_refine_holder_3d_pinhole_parallax_and_specular()
    test_4dof_pinhole_table_height_recovery_holder_and_socket()
    print("ALL UNIT & AST ZERO-PRIVILEGE TESTS PASSED")
