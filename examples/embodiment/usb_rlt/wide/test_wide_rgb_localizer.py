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
    "contact",
    "contact_info",
}

FORBIDDEN_LITERALS = {"usb_holder", "socket_body", "usb_free", "plug"}


def test_zero_privileged_pose_static_ast() -> None:
    """Prove wide_rgb_localizer.py contains zero privileged pose, depth, or object-body queries."""
    src_path = Path(loc.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    # Check attribute accesses on `task` / `task.d` / `task.rd` / `task.m` / `task.rm`
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            # Allow `cam.xmat` on CameraParams dataclass (explicit robot-only camera extrinsics)
            if node.attr == "xmat" and isinstance(node.value, ast.Name) and node.value.id == "cam":
                continue
            raise AssertionError(
                f"Forbidden privileged attribute access `.{node.attr}` at line {node.lineno}"
            )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("body", "site", "geom", "joint") and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if any(tok in arg0.value for tok in ("holder", "socket", "plug", "port", "tip")):
                        raise AssertionError(
                            f"Forbidden object query `{node.func.attr}({arg0.value!r})` at line {node.lineno}"
                        )
        # Ensure depth/segmentation rendering is never enabled on mujoco.Renderer
        if isinstance(node, ast.Attribute) and node.attr in (
            "enable_depth_rendering",
            "enable_segmentation_rendering",
        ):
            raise AssertionError(f"Forbidden renderer mode `.{node.attr}` at line {node.lineno}")


def test_table_plane_and_bounds() -> None:
    """Verify static workbench plane height and boundary mask match canonical training_scene_v3."""
    z_h = loc.table_z_at(0.38940, -0.25594)
    z_s = loc.table_z_at(0.39222, -0.15301)
    assert abs(z_h - 0.80138) < 1e-4, f"Expected table_z ~0.80138 at holder, got {z_h}"
    assert abs(z_s - 0.80136) < 1e-4, f"Expected table_z ~0.80136 at socket, got {z_s}"

    xs = np.array([0.25, 0.36, 0.40, 0.95])
    ys = np.array([-0.20, -0.20, -0.20, -0.20])
    m = loc.on_table_mask(xs, ys, margin_m=0.020)
    assert m.tolist() == [False, True, True, False], f"Unexpected tabletop mask: {m.tolist()}"


def test_camera_projection_and_yaw_wrapping() -> None:
    """Verify OpenGL pinhole projection round-trip and (-pi/2, pi/2] yaw folding."""
    cam = loc.CameraParams(
        pos=np.array([0.40, -0.20, 1.00], dtype=np.float64),
        xmat=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        fovy_deg=90.0,
    )
    pts = np.array([[0.40, -0.20, 0.80], [0.50, -0.10, 0.80]], dtype=np.float64)
    u, v, d = loc.project_world_points(pts, cam, width=640, height=640)
    assert np.allclose(d, [0.20, 0.20]), f"Unexpected depth: {d}"
    assert np.allclose([u[0], v[0]], [320.0, 320.0]), f"Optical center mismatch: {(u[0], v[0])}"
    assert np.allclose([u[1], v[1]], [480.0, 160.0]), f"Off-axis projection mismatch: {(u[1], v[1])}"

    for deg, expected_deg in [
        (0.0, 0.0),
        (45.0, 45.0),
        (-45.0, -45.0),
        (178.0, -2.0),
        (-182.0, -2.0),
    ]:
        got = np.rad2deg(loc.wrap_half_pi(np.deg2rad(deg)))
        assert abs(got - expected_deg) < 1e-6, f"wrap_half_pi({deg}) expected {expected_deg}, got {got}"


if __name__ == "__main__":
    test_zero_privileged_pose_static_ast()
    test_table_plane_and_bounds()
    test_camera_projection_and_yaw_wrapping()
    print("ALL UNIT & AST ZERO-PRIVILEGE TESTS PASSED")
