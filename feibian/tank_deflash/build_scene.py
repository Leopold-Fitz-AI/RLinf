# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Build the 1:1 real-factory blow-molding tank-deflashing MuJoCo workstation scene.

Reconstructs the real production workstation from ``工人撕飞边1.mp4`` and Kautex G426 specs:
  - UBTECH Cruzr S2 dual-arm humanoid robot (``../robot/cruzr_s2.xml``) standing in the
    exact human operator corridor (``base=(0, 0)``, facing ``+X``, ``waist_yaw ±170 deg``).
  - Curved J-profile polished stainless steel overhead slide chute on the ``+Y`` side with
    piecewise-tangent physical collision segments & guide rails so the 9.1 kg blow-molded
    tank (6.2 kg net + 2.9 kg dual-side 2D deformable Kirchhoff-Love HDPE flash) smoothly
    glides down under real gravity onto the 95 cm stainless steel workbench.
  - 95.0 cm brushed 304 stainless steel workbench with extruded aluminum front rail and
    corner E-stop / green cycle button box.
  - Rear industrial scrap conveyor directly behind Cruzr S2 (``-X`` side, sloped upward
    toward ``+Y``) with real belt collision, side guard rails, rollers, and belt transport.
  - Far-side (``+X``) brushed stainless electrical/PLC cabinet with dual green HMI screens,
    red/green stack signal tower light, weighing scale display head, and CCTV camera.
  - Foreground (``-Y``) label printer & tool console, factory steel gantry columns, and
    matched ``factory_cam`` + 1080p Filament PBR inspection cameras.

Usage::

    .venv-sim/bin/python feibian/tank_deflash/build_scene.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import trimesh


def _quat_z(angle: float) -> tuple[float, float, float, float]:
    return (float(np.cos(angle / 2.0)), 0.0, 0.0, float(np.sin(angle / 2.0)))


def _quat_x(angle: float) -> tuple[float, float, float, float]:
    return (float(np.cos(angle / 2.0)), float(np.sin(angle / 2.0)), 0.0, 0.0)


def _quat_mul(q1, q2) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _look_at_quat(
    pos: np.ndarray, target: np.ndarray
) -> tuple[float, float, float, float]:
    """MuJoCo camera quaternion looking from ``pos`` at ``target`` (-z forward, +y up)."""
    z = pos - target
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross([1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    mat = np.eye(4)
    mat[:3, 0], mat[:3, 1], mat[:3, 2] = x, y, z
    q = trimesh.transformations.quaternion_from_matrix(mat)
    return tuple(float(v) for v in q)


def _tank_to_world(p: np.ndarray, tank_pos: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            c * p[0] - s * p[1] + tank_pos[0],
            s * p[0] + c * p[1] + tank_pos[1],
            p[2] + tank_pos[2],
        ],
        dtype=np.float64,
    )


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _build_chute_geoms(chute_meta: dict, chute_friction: float) -> list[str]:
    """Emit smooth curved stainless chute visual mesh + piecewise-tangent collision segments."""
    lines = [
        "    <!-- Curved J-profile polished stainless steel overhead slide chute (matches 工人撕飞边1.mp4) -->",
        '    <geom name="curved_chute_vis" type="mesh" mesh="curved_chute_mesh" '
        'material="chute_polished_steel_mat" contype="0" conaffinity="0" group="2"/>',
    ]
    for seg in chute_meta["floor_segments"]:
        lines.append(
            f'    <geom name="{seg["name"]}" type="box" pos="{_fmt(seg["pos"])}" quat="{_fmt(seg["quat"])}" '
            f'size="{_fmt(seg["size"])}" contype="2" conaffinity="15" condim="4" priority="1" '
            f'friction="{chute_friction:.3f} 0.012 0.002" solref="0.008 1" group="3" rgba="0.3 0.7 0.9 0.25"/>'
        )
    for seg in chute_meta["rail_l_segments"] + chute_meta["rail_r_segments"]:
        lines.append(
            f'    <geom name="{seg["name"]}" type="box" pos="{_fmt(seg["pos"])}" quat="{_fmt(seg["quat"])}" '
            f'size="{_fmt(seg["size"])}" contype="2" conaffinity="15" condim="4" priority="1" '
            f'friction="0.16 0.008 0.001" solref="0.008 1" group="3" rgba="0.9 0.6 0.2 0.25"/>'
        )
    return lines


def _build_left_conveyor_geoms(floor_z: float) -> tuple[list[str], dict]:
    """Build the left-side (+Y) silver hinged-slat scrap conveyor adjacent to the curved chute.

    Matches 工人撕飞边1.mp4 exactly: positioned immediately to the left (-X edge) of the
    curved stainless steel chute, starting just past the operator/Cruzr S2's left shoulder
    (y = +0.48 m) and running backward along +Y toward the blow-molding regrind crusher.
    """
    conv_x = 0.02  # right (+X) rail at +0.31 m runs flush beside the workbench/chute edge (x = 0.34 m)
    conv_w = 0.54  # belt width along X (x in [-0.25, +0.29])
    conv_y0 = 0.58  # ~20 cm ahead of chute join (y=0.78), leaving 24 cm clearance to Cruzr S2 base (y<=0.34)
    conv_y1 = 3.20
    conv_ym = 0.5 * (conv_y0 + conv_y1)
    conv_len = conv_y1 - conv_y0
    slope_deg = 2.8  # gentle upward incline along +Y toward the granulator (matches 工人撕飞边1/2.mp4)
    slope_rad = math.radians(slope_deg)
    z_start = floor_z + 0.87  # ~8 cm below the 95 cm workbench (matches video!)
    z_mid = z_start + 0.5 * conv_len * math.tan(slope_rad)
    belt_hz = 0.022
    rail_h = 0.068
    rail_t = 0.022

    q_conv = _quat_x(slope_rad)
    t_dir = np.array([0.0, math.cos(slope_rad), math.sin(slope_rad)], dtype=np.float64)
    n_dir = np.array([0.0, -math.sin(slope_rad), math.cos(slope_rad)], dtype=np.float64)

    p_belt_top = np.array([conv_x, conv_ym, z_mid], dtype=np.float64)
    p_belt_center = p_belt_top - n_dir * belt_hz

    lines = [
        "    <!-- Left-side (+Y) silver hinged-slat scrap conveyor right beside the curved chute (matches 工人撕飞边1.mp4) -->",
        f'    <geom name="rear_conveyor_belt" type="box" pos="{_fmt(p_belt_center)}" quat="{_fmt(q_conv)}" '
        f'size="{conv_w / 2.0:.4f} {conv_len / 2.0:.4f} {belt_hz:.4f}" material="conveyor_belt_mat" '
        f'contype="2" conaffinity="15" condim="4" priority="1" friction="0.72 0.025 0.003" solref="0.008 1" group="0"/>',
    ]

    # Raised dark steel side guard rails (real collision so tossed flash stays on the belt)
    for tag, x_off in (
        ("right", +conv_w / 2.0 + rail_t / 2.0),
        ("left", -conv_w / 2.0 - rail_t / 2.0),
    ):
        p_rail = (
            p_belt_top + np.array([x_off, 0.0, 0.0]) + n_dir * (rail_h / 2.0 - 0.015)
        )
        lines.append(
            f'    <geom name="left_conv_rail_{tag}" type="box" pos="{_fmt(p_rail)}" quat="{_fmt(q_conv)}" '
            f'size="{rail_t / 2.0:.4f} {conv_len / 2.0:.4f} {(rail_h + 0.03) / 2.0:.4f}" '
            f'material="steel_frame_mat" contype="2" conaffinity="15" condim="4" '
            f'friction="0.25 0.01 0.001" group="0"/>'
        )
        p_skirt = p_belt_top + np.array([x_off, 0.0, 0.0]) - n_dir * 0.062
        lines.append(
            f'    <geom name="left_conv_frame_{tag}" type="box" pos="{_fmt(p_skirt)}" quat="{_fmt(q_conv)}" '
            f'size="0.016 {conv_len / 2.0:.4f} 0.052" material="aluminum_extrusion_mat" '
            f'contype="2" conaffinity="15" group="0"/>'
        )

    # Front nose end-cap & dark protective end roller guard at y = conv_y0 (facing operator's left side)
    p_nose = np.array([conv_x, conv_y0 - 0.018, z_start - 0.032], dtype=np.float64)
    lines.append(
        f'    <geom name="left_conv_nose" type="box" pos="{_fmt(p_nose)}" '
        f'size="{conv_w / 2.0 + rail_t:.4f} 0.018 0.052" material="steel_frame_mat" contype="2" conaffinity="15" group="0"/>'
    )

    # Subtle transverse slat-seam ribs along the metallic belt for crisp close-up texture depth
    for idx, s_off in enumerate(
        np.linspace(-conv_len / 2.0 + 0.08, conv_len / 2.0 - 0.08, 26)
    ):
        p_cleat = p_belt_top + t_dir * float(s_off) + n_dir * 0.0018
        lines.append(
            f'    <geom name="left_conv_slat_{idx:02d}" type="box" pos="{_fmt(p_cleat)}" quat="{_fmt(q_conv)}" '
            f'size="{conv_w / 2.0 - 0.010:.4f} 0.004 0.0018" material="steel_frame_mat" '
            f'contype="0" conaffinity="0" group="2"/>'
        )

    # 3 pairs of vertical structural support legs + cross-braces
    for l_idx, y_leg in enumerate((0.62, 1.78, 2.96)):
        z_surface = z_start + (y_leg - conv_y0) * math.tan(slope_rad) - 0.10
        leg_h = max(0.20, (z_surface - floor_z) / 2.0)
        leg_z = floor_z + leg_h
        for side_tag, sx in (("l", -1.0), ("r", +1.0)):
            lines.append(
                f'    <geom name="left_conv_leg_{l_idx}_{side_tag}" type="box" '
                f'pos="{conv_x + sx * (conv_w / 2.0 - 0.01):.4f} {y_leg:.4f} {leg_z:.4f}" '
                f'size="0.025 0.025 {leg_h:.4f}" material="steel_frame_mat" contype="2" conaffinity="15" group="0"/>'
            )
        lines.append(
            f'    <geom name="left_conv_brace_{l_idx}" type="box" '
            f'pos="{conv_x:.4f} {y_leg:.4f} {floor_z + 0.22:.4f}" '
            f'size="{conv_w / 2.0:.4f} 0.020 0.020" material="steel_frame_mat" contype="2" conaffinity="15" group="0"/>'
        )

    # Small left-side red signal/control post beside the conveyor (visible at left edge of 工人撕飞边1/2.mp4)
    px, py = conv_x - conv_w / 2.0 - 0.14, 1.35
    lines.extend(
        [
            f'    <geom name="left_conv_post" type="cylinder" pos="{px:.4f} {py:.4f} {floor_z + 0.72:.4f}" '
            f'size="0.018 0.72" material="steel_frame_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="left_conv_ctrl_box" type="box" pos="{px:.4f} {py:.4f} {floor_z + 1.38:.4f}" '
            f'size="0.075 0.055 0.095" material="white_steel_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="left_conv_red_lamp" type="cylinder" pos="{px:.4f} {py:.4f} {floor_z + 1.54:.4f}" '
            f'size="0.024 0.032" material="signal_red_mat" contype="0" conaffinity="0" group="2"/>',
        ]
    )

    conv_meta = {
        "x_center": conv_x,
        "x_range": [round(conv_x - conv_w / 2.0, 4), round(conv_x + conv_w / 2.0, 4)],
        "y_range": [conv_y0, conv_y1],
        "z_start": round(z_start, 4),
        "z_mid": round(z_mid, 4),
        "slope_deg": slope_deg,
        "belt_dir": [round(float(v), 5) for v in t_dir],
        "belt_normal": [round(float(v), 5) for v in n_dir],
        "drop_target": [
            round(conv_x + 0.04, 3),
            round(conv_y0 + 0.38, 3),
            round(z_start + 0.22, 3),
        ],
        "safe_base_y_max": 0.16,
    }
    return lines, conv_meta


def _build_factory_surround_geoms(
    floor_z: float,
    table_top: float,
    table_front: float,
    table_depth: float,
    table_y_min: float,
    table_y_max: float,
    chute_meta: dict,
    include_side_console: bool = True,
) -> list[str]:
    """Build far-side HMI cabinet, signal tower, weighing display, printer console, gantry & workshop walls."""
    lines: list[str] = []
    table_back_x = table_front + table_depth  # 1.46 m

    # 1. Near-front aluminum edge rail + corner E-stop / green cycle button control box (matches video bottom-left)
    lines.append(
        "    <!-- Extruded aluminum operator edge rail & corner E-stop / green cycle button box -->"
    )
    table_ym = 0.5 * (table_y_min + table_y_max)
    table_hy = 0.5 * (table_y_max - table_y_min)
    lines.append(
        f'    <geom name="table_front_rail" type="box" pos="{table_front - 0.012:.4f} {table_ym:.4f} {table_top - 0.022:.4f}" '
        f'size="0.014 {table_hy + 0.01:.4f} 0.020" material="aluminum_extrusion_mat" contype="2" conaffinity="15" group="0"/>'
    )
    bx, by, bz = table_front - 0.045, table_y_min - 0.015, table_top - 0.045
    lines.extend(
        [
            f'    <geom name="estop_box_body" type="box" pos="{bx:.4f} {by:.4f} {bz:.4f}" '
            f'size="0.042 0.078 0.036" material="steel_frame_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="estop_yellow_plate" type="box" pos="{bx:.4f} {by - 0.035:.4f} {bz + 0.037:.4f}" '
            f'size="0.034 0.034 0.004" material="safety_yellow_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="estop_red_btn" type="cylinder" pos="{bx:.4f} {by - 0.035:.4f} {bz + 0.052:.4f}" '
            f'size="0.019 0.013" material="signal_red_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="cycle_green_btn" type="cylinder" pos="{bx:.4f} {by + 0.018:.4f} {bz + 0.044:.4f}" '
            f'size="0.015 0.008" material="signal_green_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="cycle_orange_btn" type="cylinder" pos="{bx:.4f} {by + 0.055:.4f} {bz + 0.044:.4f}" '
            f'size="0.014 0.008" material="signal_amber_mat" contype="0" conaffinity="0" group="2"/>',
        ]
    )

    # 2. Far-side (+X) cantilevered stainless PLC/HMI console (hollow >= 42 cm above tabletop, matches real factory)
    cab_x0 = table_back_x + 0.10
    cab_d = 0.62
    cab_cx = cab_x0 + cab_d / 2.0
    cab_y0, cab_y1 = -1.02, 0.92
    cab_cy = 0.5 * (cab_y0 + cab_y1)
    cab_hy = 0.5 * (cab_y1 - cab_y0)
    cab_upper_z0 = table_top + 0.42
    cab_upper_h = 0.68
    cab_upper_z1 = cab_upper_z0 + cab_upper_h
    cab_upper_cz = cab_upper_z0 + cab_upper_h / 2.0
    lower_x0 = table_back_x + 0.36
    lower_x1 = cab_x0 + cab_d
    lower_d = lower_x1 - lower_x0
    lower_cx = 0.5 * (lower_x0 + lower_x1)
    lower_h = cab_upper_z0 - floor_z
    lower_cz = floor_z + lower_h / 2.0
    post_x = cab_x0 + 0.03
    lines.append(
        "    <!-- Far-side (+X) cantilevered stainless PLC/HMI console with open under-HMI overhang -->"
    )
    lines.append(
        f'    <geom name="plc_cabinet_body" type="box" pos="{cab_cx:.4f} {cab_cy:.4f} {cab_upper_cz:.4f}" '
        f'size="{cab_d / 2.0:.4f} {cab_hy:.4f} {cab_upper_h / 2.0:.4f}" material="cabinet_steel_mat" '
        f'contype="2" conaffinity="15" group="0"/>'
    )
    lines.append(
        f'    <geom name="plc_cabinet_lower_rear" type="box" pos="{lower_cx:.4f} {cab_cy:.4f} {lower_cz:.4f}" '
        f'size="{lower_d / 2.0:.4f} {cab_hy:.4f} {lower_h / 2.0:.4f}" material="cabinet_steel_mat" '
        f'contype="2" conaffinity="15" group="0"/>'
    )
    for post_tag, post_y in (("se", -0.94), ("ne", 0.88)):
        lines.append(
            f'    <geom name="plc_post_{post_tag}" type="box" pos="{post_x:.4f} {post_y:.4f} {lower_cz:.4f}" '
            f'size="0.022 0.022 {lower_h / 2.0:.4f}" material="aluminum_extrusion_mat" '
            f'contype="2" conaffinity="15" group="0"/>'
        )
    # Recessed dark bezel strip + 2 upper status monitors + 1 lower wide bright-green HMI screen
    lines.append(
        f'    <geom name="plc_cabinet_trim" type="box" pos="{cab_x0 - 0.006:.4f} {cab_cy:.4f} {cab_upper_cz:.4f}" '
        f'size="0.008 {cab_hy - 0.04:.4f} {cab_upper_h / 2.0 - 0.02:.4f}" material="steel_frame_mat" '
        f'contype="0" conaffinity="0" group="2"/>'
    )
    q_scr = _quat_mul(_quat_z(-math.pi / 2.0), _quat_x(math.pi / 2.0))
    for m_idx, (my, mz, mh, mw) in enumerate(
        (
            (0.26, cab_upper_z0 + 0.495, 0.115, 0.21),
            (-0.36, cab_upper_z0 + 0.495, 0.115, 0.21),
            (-0.34, cab_upper_z0 + 0.175, 0.145, 0.28),
        )
    ):
        lines.append(
            f'    <geom name="hmi_bezel_{m_idx}" type="box" pos="{cab_x0 - 0.022:.4f} {my:.4f} {mz:.4f}" '
            f'size="0.016 {mw + 0.018:.4f} {mh + 0.018:.4f}" material="dark_panel_mat" contype="0" conaffinity="0" group="2"/>'
        )
        lines.append(
            f'    <geom name="hmi_screen_{m_idx}" type="box" pos="{cab_x0 - 0.039:.4f} {my:.4f} {mz:.4f}" '
            f'quat="{_fmt(q_scr)}" size="{mw:.4f} {mh:.4f} 0.003" material="hmi_screen_mat" '
            f'contype="0" conaffinity="0" group="2"/>'
        )

    # Red/amber/green industrial stack signal tower light on top of cabinet
    tx, ty = cab_x0 + 0.10, -0.20
    t_base_z = cab_upper_z1
    lines.extend(
        [
            f'    <geom name="signal_pole" type="cylinder" pos="{tx:.4f} {ty:.4f} {t_base_z + 0.07:.4f}" '
            f'size="0.012 0.07" material="aluminum_extrusion_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="signal_green" type="cylinder" pos="{tx:.4f} {ty:.4f} {t_base_z + 0.155:.4f}" '
            f'size="0.032 0.024" material="signal_green_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="signal_amber" type="cylinder" pos="{tx:.4f} {ty:.4f} {t_base_z + 0.205:.4f}" '
            f'size="0.032 0.024" material="signal_amber_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="signal_red" type="cylinder" pos="{tx:.4f} {ty:.4f} {t_base_z + 0.258:.4f}" '
            f'size="0.034 0.028" material="signal_red_mat" contype="0" conaffinity="0" group="2"/>',
        ]
    )

    # Digital weighing scale display head mounted on SE aluminum extrusion post (plc_post_se)
    sx, sy, sz = cab_x0 - 0.02, -0.94, table_top + 0.36
    q_scale = _quat_mul(_quat_z(-math.pi / 4.0), _quat_x(math.pi / 2.0))
    lines.extend(
        [
            f'    <geom name="scale_bracket" type="box" pos="{0.5 * (sx + post_x):.4f} {sy:.4f} {sz:.4f}" '
            f'size="{abs(post_x - sx) / 2.0 + 0.01:.4f} 0.018 0.018" material="steel_frame_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="scale_housing" type="box" pos="{sx:.4f} {sy:.4f} {sz:.4f}" quat="{_fmt(_quat_z(-math.pi / 4.0))}" '
            f'size="0.13 0.05 0.075" material="safety_yellow_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="scale_face" type="box" pos="{sx - 0.038:.4f} {sy - 0.038:.4f} {sz:.4f}" quat="{_fmt(q_scale)}" '
            f'size="0.115 0.062 0.004" material="scale_display_mat" contype="0" conaffinity="0" group="2"/>',
        ]
    )

    # Overhead CCTV inspection camera bracket on cabinet corner
    lines.extend(
        [
            f'    <geom name="cctv_arm" type="box" pos="{cab_x0 - 0.02:.4f} {-0.88:.4f} {cab_upper_z1 - 0.04:.4f}" '
            f'size="0.10 0.018 0.018" material="white_steel_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="cctv_body" type="box" pos="{cab_x0 - 0.10:.4f} {-0.88:.4f} {cab_upper_z1 - 0.07:.4f}" '
            f'quat="{_fmt(_quat_z(-0.5))}" size="0.07 0.042 0.038" material="white_steel_mat" contype="0" conaffinity="0" group="2"/>',
        ]
    )

    # 3. Optional foreground (-Y) industrial label printer & tool console (removed when --no-side-console or lpg300_flexspin)
    if include_side_console:
        pr_cx, pr_cy = 0.94, table_y_min - 0.36
        pr_h = 0.96
        pr_top = floor_z + pr_h
        lines.append("    <!-- Foreground (-Y) industrial label printer & tool console -->")
        lines.extend(
            [
                f'    <geom name="printer_pedestal" type="box" pos="{pr_cx:.4f} {pr_cy:.4f} {floor_z + pr_h / 2.0:.4f}" '
                f'size="0.34 0.28 {pr_h / 2.0:.4f}" material="printer_beige_mat" contype="2" conaffinity="15" group="0"/>',
                f'    <geom name="printer_opening" type="box" pos="{pr_cx:.4f} {pr_cy - 0.281:.4f} {pr_top - 0.20:.4f}" '
                f'size="0.22 0.005 0.13" material="dark_panel_mat" contype="0" conaffinity="0" group="2"/>',
                f'    <geom name="printer_top_pad" type="box" pos="{pr_cx:.4f} {pr_cy:.4f} {pr_top + 0.008:.4f}" '
                f'size="0.33 0.26 0.008" material="steel_frame_mat" contype="0" conaffinity="0" group="2"/>',
                # Folded blue-grey work rag & wooden-handle deburring scraper on printer top
                f'    <geom name="tool_rag" type="box" pos="{pr_cx + 0.06:.4f} {pr_cy + 0.03:.4f} {pr_top + 0.024:.4f}" '
                f'quat="{_fmt(_quat_z(0.28))}" size="0.13 0.09 0.012" material="work_rag_mat" contype="0" conaffinity="0" group="2"/>',
                f'    <geom name="scraper_blade" type="box" pos="{pr_cx - 0.05:.4f} {pr_cy - 0.03:.4f} {pr_top + 0.022:.4f}" '
                f'quat="{_fmt(_quat_z(0.12))}" size="0.065 0.035 0.003" material="aluminum_extrusion_mat" contype="0" conaffinity="0" group="2"/>',
                f'    <geom name="scraper_handle" type="box" pos="{pr_cx + 0.05:.4f} {pr_cy - 0.02:.4f} {pr_top + 0.026:.4f}" '
                f'quat="{_fmt(_quat_z(0.12))}" size="0.052 0.015 0.010" material="wood_handle_mat" contype="0" conaffinity="0" group="2"/>',
            ]
        )

    else:
        # When the foreground (-Y) console is removed so the robot can navigate to the -Y edge,
        # mount two low polyurethane-faced shoulder stop blocks flanking a 40 cm center channel:
        # catches the rigid tank shoulders cleanly inside table_top (hull_ymin >= -0.81 m) across
        # chute frictions 0.18..0.28 while letting the neg_y flash drape untouched off y = -0.82 m.
        # 11 cm polyurethane-faced shoulder stop blocks flanking a 66 cm center channel:
        # catches the tank's front bumper (which starts at z = 6..12 cm above table due to bottom bevel)
        # so the tank settles cleanly inside table_top and never tips during south_nav peel.
        lines.append(
            "    <!-- Split -Y shoulder stops with wide center flash channel (catches z=6..11cm tank bumper) -->"
        )
        for tag, sx, hx in (("l", 0.60, 0.14), ("r", 1.48, 0.08)):
            lines.append(
                f'    <geom name="table_south_stop_{tag}" type="box" pos="{sx:.4f} -0.7850 {table_top + 0.055:.4f}" '
                f'size="{hx:.2f} 0.020 0.055" material="dark_panel_mat" contype="2" conaffinity="15" '
                f'friction="0.45 0.010 0.002" solref="0.035 1" group="0"/>'
            )

    # 4. Overhead white steel gantry frame spanning the curved chute mouth + yellow safety warning sign
    ch_xc = float(chute_meta["x_center"])
    ch_top_y, ch_top_z = chute_meta["chute_top_yz"]
    gantry_y = ch_top_y - 0.15
    gantry_h = 3.45
    gantry_top_z = floor_z + gantry_h
    lines.append(
        "    <!-- White industrial steel gantry portal over curved chute + warning placard -->"
    )
    for tag, gx in (("l", ch_xc - 0.72), ("r", ch_xc + 0.72)):
        lines.append(
            f'    <geom name="gantry_col_{tag}" type="box" pos="{gx:.4f} {gantry_y:.4f} {floor_z + gantry_h / 2.0:.4f}" '
            f'size="0.065 0.065 {gantry_h / 2.0:.4f}" material="white_steel_mat" contype="0" conaffinity="0" group="2"/>'
        )
    lines.append(
        f'    <geom name="gantry_beam" type="box" pos="{ch_xc:.4f} {gantry_y:.4f} {gantry_top_z - 0.08:.4f}" '
        f'size="0.82 0.075 0.085" material="white_steel_mat" contype="0" conaffinity="0" group="2"/>'
    )
    # Yellow warning placard hanging under the gantry crossbeam (visible at top of 工人撕飞边1.mp4)
    q_warn = _quat_x(math.pi / 2.0)
    lines.append(
        f'    <geom name="chute_warning_sign" type="box" pos="{ch_xc:.4f} {gantry_y - 0.082:.4f} {gantry_top_z - 0.18:.4f}" '
        f'quat="{_fmt(q_warn)}" size="0.14 0.14 0.004" material="warning_sign_mat" contype="0" conaffinity="0" group="2"/>'
    )

    # 5. Blow-molding press dark industrial backdrop & workshop columns/overhead light fixtures
    lines.append(
        "    <!-- Factory workshop structural backdrop, columns & overhead LED bay light fixtures -->"
    )
    lines.extend(
        [
            # Blow-molding press enclosure behind the chute (+Y)
            f'    <geom name="press_enclosure_l" type="box" pos="{ch_xc - 1.55:.4f} {ch_top_y + 0.85:.4f} {floor_z + 1.85:.4f}" '
            f'size="0.72 0.55 1.85" material="factory_wall_dark_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="press_enclosure_r" type="box" pos="{ch_xc + 1.55:.4f} {ch_top_y + 0.85:.4f} {floor_z + 1.85:.4f}" '
            f'size="0.72 0.55 1.85" material="factory_wall_dark_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="press_backdrop_wall" type="box" pos="{0.35:.4f} {ch_top_y + 1.65:.4f} {floor_z + 2.35:.4f}" '
            f'size="4.20 0.08 2.35" material="factory_wall_mid_mat" contype="0" conaffinity="0" group="2"/>',
            # Rear factory wall far behind the conveyor (-X) & right wall behind PLC cabinet (+X)
            f'    <geom name="factory_wall_left" type="box" pos="{-3.25:.4f} {0.85:.4f} {floor_z + 2.35:.4f}" '
            f'size="0.08 4.40 2.35" material="factory_wall_mid_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="factory_wall_right" type="box" pos="{3.15:.4f} {0.85:.4f} {floor_z + 2.35:.4f}" '
            f'size="0.08 4.40 2.35" material="factory_wall_mid_mat" contype="0" conaffinity="0" group="2"/>',
            # Overhead factory steel roof trusses (high bay ceiling above overhead camera)
            f'    <geom name="roof_beam_1" type="box" pos="{0.0:.4f} {0.60:.4f} {floor_z + 4.55:.4f}" '
            f'size="3.20 0.09 0.11" material="white_steel_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="roof_beam_2" type="box" pos="{0.0:.4f} {2.20:.4f} {floor_z + 4.55:.4f}" '
            f'size="3.20 0.09 0.11" material="white_steel_mat" contype="0" conaffinity="0" group="2"/>',
            # Overhead linear LED high-bay lamp housings
            f'    <geom name="led_bay_chute" type="box" pos="{ch_xc:.4f} {1.20:.4f} {floor_z + 4.42:.4f}" '
            f'size="0.62 0.12 0.025" material="led_panel_mat" contype="0" conaffinity="0" group="2"/>',
            f'    <geom name="led_bay_table" type="box" pos="{0.55:.4f} {-0.10:.4f} {floor_z + 4.42:.4f}" '
            f'size="0.62 0.12 0.025" material="led_panel_mat" contype="0" conaffinity="0" group="2"/>',
        ]
    )
    return lines


def build(args: argparse.Namespace) -> None:
    tank_dir = Path(args.tank)
    factory_dir = Path(args.factory)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((tank_dir / "tank_meta.json").read_text(encoding="utf-8"))
    body_meta = meta["tank_body"]
    flex_sides = meta["flex_sides"]
    thick_zones = body_meta["thick_zones"]
    chute_meta = json.loads(
        (factory_dir / "chute_collision_segments.json").read_text(encoding="utf-8")
    )

    floor_z = -0.133  # exact Cruzr S2 drive-wheel bottom in robot world frame
    table_top = floor_z + float(
        args.table_height
    )  # -0.133 + 0.95 = 0.817 m (true 95 cm above floor!)
    tank_pos = np.array([args.tank_x, args.tank_y, table_top], dtype=np.float64)
    tank_yaw = float(args.tank_yaw)
    tank_quat = _quat_z(tank_yaw)

    mesh_assets: list[str] = [
        f'    <mesh name="tank_body" file="../tank/{body_meta["visual_mesh"]}"/>',
        '    <mesh name="curved_chute_mesh" file="../factory/curved_chute.obj"/>',
    ]
    if meta.get("clip_boss_mesh"):
        mesh_assets.append(
            f'    <mesh name="clip_boss" file="../tank/{meta["clip_boss_mesh"]}"/>'
        )
    for mkey, mfile in meta.get("clip_boss_meshes", {}).items():
        if mkey.endswith("_hull"):
            mesh_assets.append(
                f'    <mesh name="{mkey}" file="../tank/{mfile}" maxhullvert="32"/>'
            )
        else:
            mesh_assets.append(f'    <mesh name="{mkey}" file="../tank/{mfile}"/>')
    tank_hull_geoms: list[str] = []
    for h in body_meta["hulls"]:
        mname = f"tank_body_hull_{h['index']}"
        mesh_assets.append(
            f'    <mesh name="{mname}" file="../tank/{h["hull_mesh"]}" maxhullvert="64"/>'
        )
        tank_hull_geoms.append(
            f'      <geom name="{mname}_geom" type="mesh" mesh="{mname}" '
            f'density="0" contype="4" conaffinity="7" condim="4" '
            f'friction="0.25 0.004 0.001" solref="0.008 1" solimp="0.92 0.98 0.001" '
            f'group="3" rgba="0.85 0.35 0.25 0.35"/>'
        )

    tank_clip_sites: list[str] = []
    flex_xml: list[str] = []
    clip_boss_xml: list[str] = []
    eq_xml: list[str] = []
    layout_flex: dict[str, dict] = {}

    # Allocate total flash mass strictly proportional to CAD solid volumes (meta mass_kg)
    raw_mass_sum = 0.0
    for fmeta in flex_sides.values():
        raw_mass_sum += float(fmeta.get("mass_kg", 1.0))
        if fmeta.get("sub_flex_ear"):
            raw_mass_sum += float(fmeta["sub_flex_ear"].get("mass_kg", 0.18))
    flash_total_mass = float(args.flash_total_mass)
    mass_scale = flash_total_mass / max(raw_mass_sum, 1e-6)

    for side_name, fmeta in flex_sides.items():
        fname = fmeta["name"]
        verts_local = np.asarray(fmeta["vertices_in_tank"], dtype=np.float64)
        verts_world = np.array(
            [_tank_to_world(v, tank_pos, tank_yaw) for v in verts_local],
            dtype=np.float64,
        )
        seam_ids = list(fmeta["seam_vertex_indices"])
        lip_ids = list(fmeta["lip_vertex_indices"])
        side_mass = float(fmeta.get("mass_kg", 1.45)) * mass_scale

        # Real-production shell baseline: inner hinge stays supple while tank_deflash_task
        # stiffens outer corrugated rows (iv>=2) 7.5x into a semi-rigid blow-molded tray;
        # radius=0.0072 m gives realistic ~14.4 mm effective outer clamp bite thickness!
        is_neg = side_name == "neg_y"
        flex_young = "4.6e6" if is_neg else "3.8e6"
        flex_thick = "0.0026" if is_neg else "0.0023"
        flex_mat = "flash_neg_y_mat" if is_neg else "flash_pos_y_mat"

        flex_xml.append(
            f'    <flexcomp name="{fname}" type="mesh" file="../tank/{fmeta["mesh_file"]}"\n'
            f'              pos="{_fmt(tank_pos)}" quat="{_fmt(tank_quat)}"\n'
            f'              radius="0.0072" mass="{side_mass:.4f}" dim="2"\n'
            f'              material="{flex_mat}" rgba="1 1 1 1">\n'
            f'      <contact contype="8" conaffinity="3" selfcollide="none" condim="4"\n'
            f'               friction="1.4 0.03 0.003" solref="0.006 1" solimp="0.94 0.99 0.001"/>\n'
            f'      <elasticity young="{flex_young}" poisson="0.42" thickness="{flex_thick}"\n'
            f'                  elastic2d="both" damping="0.48"/>\n'
            f"    </flexcomp>"
        )

        # Map CAD Omega-keyhole clips to their exact seam vertex so load passes 100% through clip_lock_*
        clips_in = list(fmeta.get("clips", []))
        clip_by_vid = {int(c["seam_vertex_id"]): c for c in clips_in}
        clips_layout: list[dict] = []
        bolsters_layout: list[dict] = []

        seam_eq_names: list[str] = []
        seam_col_indices: list[int] = []
        for idx, vid in enumerate(seam_ids):
            seam_col_indices.append(int(vid))
            c = clip_by_vid.get(int(vid))
            if c is not None:
                cname = str(c["name"])
                ename = f"clip_lock_{cname}"
                seam_eq_names.append(ename)
                eq_xml.append(
                    f'    <connect name="{ename}" body1="{fname}_{vid}" body2="tank" '
                    f'anchor="0 0 0" solref="0.003 1" solimp="0.97 0.995 0.0005"/>'
                )
                # Diagnostic group-4 site directly at CAD Omega-keyhole on tank body
                tank_clip_sites.append(
                    f'      <site name="clip_site_{cname}" type="cylinder" '
                    f'pos="{_fmt(c["pos_in_tank"])}" size="0.008 0.008" '
                    f'group="4" rgba="0.95 0.25 0.25 0.48"/>'
                )
                # Prominent 3D molded lock post + inner snap hook riding with flash via 3-vertex tripod!
                boss_name = f"clip_boss_{cname}"
                boss_mesh = Path(str(c.get("boss_mesh", "clip_boss.obj"))).stem
                boss_hull = Path(str(c.get("boss_hull_mesh", ""))).stem if c.get("boss_hull_mesh") else ""
                boss_w = _tank_to_world(
                    np.asarray(c["boss_pos_in_tank"], dtype=np.float64),
                    tank_pos,
                    tank_yaw,
                )
                hull_line = (
                    f'      <geom name="{boss_name}_col" type="mesh" mesh="{boss_hull}" '
                    f'density="0" contype="8" conaffinity="1" condim="4" friction="0.8 0.02 0.002" '
                    f'group="3" rgba="0.9 0.3 0.2 0.35"/>\n'
                    if boss_hull
                    else ""
                )
                clip_boss_xml.append(
                    f'    <body name="{boss_name}" pos="{_fmt(boss_w)}" quat="{_fmt(tank_quat)}">\n'
                    f'      <freejoint name="{boss_name}_free"/>\n'
                    f'      <inertial pos="0 0 0.010" mass="0.008" diaginertia="5e-6 5e-6 5e-6"/>\n'
                    f'      <geom name="{boss_name}_vis" type="mesh" mesh="{boss_mesh}" '
                    f'material="clip_hdpe_mat" density="0" contype="0" conaffinity="0" group="2"/>\n'
                    f"{hull_line}"
                    f"    </body>"
                )
                for ti, tvid in enumerate(c["tripod_vertex_ids"]):
                    eq_xml.append(
                        f'    <connect name="clip_tripod_{cname}_{ti}" '
                        f'body1="{fname}_{tvid}" body2="{boss_name}" '
                        f'anchor="0 0 0" solref="0.008 1" solimp="0.92 0.98 0.001"/>'
                    )
                c_out = dict(c)
                c_out["eq_name"] = ename
                c_out["boss_body_name"] = boss_name
                c_out["seam_list_idx"] = idx
                clips_layout.append(c_out)
            else:
                ename = f"seam_{side_name}_{idx}"
                seam_eq_names.append(ename)
                eq_xml.append(
                    f'    <connect name="{ename}" body1="{fname}_{vid}" body2="tank" '
                    f'anchor="0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>'
                )

        # Optional 3D molded corrugated side bolster(s) attached via 3-vertex tripod (matches vid1 20.5s!)
        for bol in fmeta.get("bolsters", []):
            bname = str(bol["name"])
            bmesh = Path(str(bol["mesh_file"])).stem
            bw = _tank_to_world(
                np.asarray(bol["pos_in_tank"], dtype=np.float64),
                tank_pos,
                tank_yaw,
            )
            clip_boss_xml.append(
                f'    <body name="{bname}" pos="{_fmt(bw)}" quat="{_fmt(tank_quat)}">\n'
                f'      <freejoint name="{bname}_free"/>\n'
                f'      <inertial pos="0 0 0.004" mass="0.015" diaginertia="4e-5 1.2e-5 4e-5"/>\n'
                f'      <geom name="{bname}_vis" type="mesh" mesh="{bmesh}" '
                f'material="clip_hdpe_mat" density="0" contype="0" conaffinity="0" group="2"/>\n'
                f"    </body>"
            )
            for ti, tvid in enumerate(bol["tripod_vertex_ids"]):
                eq_xml.append(
                    f'    <connect name="bolster_tripod_{bname}_{ti}" '
                    f'body1="{fname}_{tvid}" body2="{bname}" '
                    f'anchor="0 0 0" solref="0.008 1" solimp="0.92 0.98 0.001"/>'
                )
            bolsters_layout.append(
                {
                    "name": bname,
                    "body_name": bname,
                    "pos_in_tank": list(bol["pos_in_tank"]),
                    "tripod_vertex_ids": list(bol["tripod_vertex_ids"]),
                }
            )

        # Optional +X pre-notched fragile ear sub-flex (models 油箱细节1.mp4 premature break-off!)
        ear_layout: dict | None = None
        if fmeta.get("sub_flex_ear"):
            em = fmeta["sub_flex_ear"]
            ename_flex = em["name"]
            ear_mass = float(em.get("mass_kg", 0.17)) * mass_scale
            flex_xml.append(
                f'    <flexcomp name="{ename_flex}" type="mesh" file="../tank/{em["mesh_file"]}"\n'
                f'              pos="{_fmt(tank_pos)}" quat="{_fmt(tank_quat)}"\n'
                f'              radius="0.0058" mass="{ear_mass:.4f}" dim="2"\n'
                f'              material="flash_neg_y_ear_mat" rgba="1 1 1 1">\n'
                f'      <contact contype="8" conaffinity="3" selfcollide="none" condim="4"\n'
                f'               friction="1.4 0.03 0.003" solref="0.006 1" solimp="0.94 0.99 0.001"/>\n'
                f'      <elasticity young="4.2e6" poisson="0.42" thickness="0.0024"\n'
                f'                  elastic2d="both" damping="0.48"/>\n'
                f"    </flexcomp>"
            )
            ear_seam_eqs: list[str] = []
            for eidx, evid in enumerate(em["seam_vertex_indices"]):
                eq_n = f"seam_{ename_flex}_{eidx}"
                ear_seam_eqs.append(eq_n)
                eq_xml.append(
                    f'    <connect name="{eq_n}" body1="{ename_flex}_{evid}" body2="tank" '
                    f'anchor="0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>'
                )
            neck_eqs: list[str] = []
            for bp in em["neck_bridge_pairs"]:
                nq = str(bp["name"])
                neck_eqs.append(nq)
                eq_xml.append(
                    f'    <connect name="{nq}" body1="{ename_flex}_{bp["ear_vertex_id"]}" '
                    f'body2="{fname}_{bp["main_vertex_id"]}" '
                    f'anchor="0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>'
                )
            ear_layout = {
                "name": ename_flex,
                "nu": int(em["nu"]),
                "nv": int(em["nv"]),
                "n_verts": int(em["n_verts"]),
                "mass_kg": round(ear_mass, 4),
                "slit_y_in_tank": float(em["slit_y_in_tank"]),
                "row_zones": list(em.get("row_zones", [])),
                "seam_vertex_indices": list(em["seam_vertex_indices"]),
                "lip_vertex_indices": list(em["lip_vertex_indices"]),
                "seam_eq_names": ear_seam_eqs,
                "neck_eq_names": neck_eqs,
                "neck_bridge_pairs": list(em["neck_bridge_pairs"]),
                "vertices_in_tank": em["vertices_in_tank"],
            }

        out_tank = np.asarray(fmeta["outward_dir_in_tank"], dtype=np.float64)
        c_y, s_y = np.cos(tank_yaw), np.sin(tank_yaw)
        out_world = np.array(
            [
                c_y * out_tank[0] - s_y * out_tank[1],
                s_y * out_tank[0] + c_y * out_tank[1],
                0.0,
            ]
        )

        layout_flex[side_name] = {
            "name": fname,
            "nu": int(fmeta["nu"]),
            "nv": int(fmeta["nv"]),
            "n_verts": int(fmeta["n_verts"]),
            "mass_kg": round(side_mass, 4),
            "row_zones": list(fmeta.get("row_zones", [])),
            "seam_vertex_indices": seam_ids,
            "seam_col_indices": seam_col_indices,
            "seam_pinned_mask": list(fmeta.get("seam_pinned_mask", [True] * int(fmeta["nu"]))),
            "seam_zones": list(fmeta.get("seam_zones", [])),
            "lip_vertex_indices": lip_ids,
            "seam_eq_names": seam_eq_names,
            "clips": clips_layout,
            "bolsters": bolsters_layout,
            "relief_windows": list(fmeta.get("relief_windows", [])),
            "sub_flex_ear": ear_layout,
            "vertices_in_tank": fmeta["vertices_in_tank"],
            "lip_points_world_init": np.round(verts_world[lip_ids], 6).tolist(),
            "seam_points_world_init": np.round(verts_world[seam_ids], 6).tolist(),
            "outward_dir_in_tank": fmeta["outward_dir_in_tank"],
            "outward_world_init": out_world.round(6).tolist(),
        }

    # Workbench dimensions aligned seamlessly with the +Y curved stainless chute
    table_front = float(args.table_front)
    table_depth = float(
        args.table_depth
    )  # 1.12 m (x in [0.34, 1.46], centered at 0.90)
    table_y_min = -0.82
    table_y_max = float(
        chute_meta["table_y_chute_join"]
    )  # +0.78 m seamless tangent join!
    table_center_x = table_front + table_depth / 2.0
    table_center_y = 0.5 * (table_y_min + table_y_max)
    table_half_x = table_depth / 2.0
    table_half_y = 0.5 * (table_y_max - table_y_min)

    leg_h = (table_top - 0.025 - floor_z) / 2.0
    leg_z = floor_z + leg_h
    leg_x_front = table_front + 0.16  # recessed for Cruzr S2 mobile base clearance
    leg_x_back = table_front + table_depth - 0.08
    leg_y_lo = table_y_min + 0.10
    leg_y_hi = table_y_max - 0.08

    # Build factory sub-assemblies
    gripper_mode = getattr(args, "gripper", "pgc")
    include_side_console = (
        not getattr(args, "no_side_console", False)
        if getattr(args, "with_side_console", False) or getattr(args, "no_side_console", False)
        else (gripper_mode != "lpg300_flexspin")
    )
    chute_friction = (
        float(args.chute_friction)
        if args.chute_friction is not None
        else (0.34 if include_side_console else 0.24)
    )
    chute_geoms = _build_chute_geoms(chute_meta, chute_friction=chute_friction)
    conveyor_geoms, conv_meta = _build_left_conveyor_geoms(floor_z)
    surround_geoms = _build_factory_surround_geoms(
        floor_z=floor_z,
        table_top=table_top,
        table_front=table_front,
        table_depth=table_depth,
        table_y_min=table_y_min,
        table_y_max=table_y_max,
        chute_meta=chute_meta,
        include_side_console=include_side_console,
    )

    # Cameras: 1:1 factory video view + crystal-clear 1080p multi-view inspection cameras
    neg_lip_pts = np.asarray(
        layout_flex["neg_y"]["lip_points_world_init"], dtype=np.float64
    )
    lip0 = neg_lip_pts[0]

    # 1. factory_cam: exact 1:1 wide perspective matching 工人撕飞边2.mp4 (robot & left slat conveyor left, curved chute center, full HMI+scale+tower right)
    factory_cam_pos = np.array([0.62, -2.72, 1.58])
    factory_cam_quat = _look_at_quat(factory_cam_pos, np.array([0.74, 0.62, 1.24]))
    # 2. work_hero: wide unobstructed 3/4 view showing Cruzr S2 + left-side scrap conveyor + curved chute + 95cm table + HMI
    work_hero_pos = np.array([-0.75, -2.30, 1.80])
    work_hero_quat = _look_at_quat(work_hero_pos, np.array([0.58, 0.45, 1.04]))
    # 3. front: closer 3/4 operator-right view on Cruzr S2 arms, tank, & near flash
    front_pos = np.array([0.12, -1.62, 1.52])
    front_quat = _look_at_quat(front_pos, np.array([0.74, 0.04, 0.94]))
    # 4. grasp: macro close-up centered on near flexible flash apron, gripper jaws, & peeling seam
    grasp_pos = np.array([0.10, -1.08, 1.30])
    grasp_quat = _look_at_quat(grasp_pos, np.array([0.60, -0.02, 0.89]))
    # 5. hero_iso: wide workstation showcase (robot + table + chute + cabinet)
    hero_pos = np.array([-0.25, -2.05, 1.68])
    hero_quat = _look_at_quat(hero_pos, np.array([0.64, 0.14, 0.96]))
    # 6. overhead: full factory cell bird's-eye view (left-side scrap conveyor + robot + workbench + curved chute)
    over_pos = np.array([0.48, 0.65, 4.10])
    over_quat = _look_at_quat(over_pos, np.array([0.48, 0.65, 0.85]))
    # 7. rear_conveyor_cam: left-side quarter view showing Cruzr S2's left shoulder, left scrap conveyor & curved chute side-by-side
    rear_conv_pos = np.array([-1.45, -1.35, 1.65])
    rear_conv_quat = _look_at_quat(rear_conv_pos, np.array([0.32, 0.78, 0.98]))
    # 8. robot_back: rear-quarter view inspecting Cruzr S2 torso & arm posture
    back_pos = np.array([-0.95, -1.25, 1.48])
    back_quat = _look_at_quat(back_pos, np.array([0.35, 0.0, 1.00]))

    tank_com = body_meta["center_mass"]
    unit_inertia = body_meta.get("unit_diaginertia", [0.0792, 0.0291, 0.0903])
    tank_diaginertia = [
        round(float(v) * float(args.tank_mass), 5) for v in unit_inertia
    ]

    if gripper_mode == "flexspin_pgi140":
        robot_inc = "../robot/cruzr_s2_flexspin.xml"
        xml_name = "tank_deflash_flexspin.xml"
        layout_name = "scene_layout_flexspin.json"
        gmeta_path = tank_dir.parent / "gripper_flexspin" / "gripper_meta.json"
    elif gripper_mode == "flexspin_250":
        robot_inc = "../robot/cruzr_s2_flexspin250.xml"
        xml_name = "tank_deflash_flexspin250.xml"
        layout_name = "scene_layout_flexspin250.json"
        gmeta_path = tank_dir.parent / "gripper_flexspin250" / "gripper_meta.json"
    elif gripper_mode == "lpg300_flexspin":
        robot_inc = "../robot/cruzr_s2_lpg300.xml"
        xml_name = "tank_deflash_lpg300.xml"
        layout_name = "scene_layout_lpg300.json"
        gmeta_path = tank_dir.parent / "gripper_lpg300" / "gripper_meta.json"
    else:
        robot_inc = "../robot/cruzr_s2.xml"
        xml_name = "tank_deflash.xml"
        layout_name = "scene_layout.json"
        gmeta_path = None
    gripper_meta = (
        json.loads(gmeta_path.read_text(encoding="utf-8"))
        if (gmeta_path is not None and gmeta_path.exists())
        else {
            "variant": "pgc",
            "palm_area_full_m2": 0.0003,
            "palm_area_effective_m2": 0.0003,
        }
    )

    layout = {
        "gripper_mode": gripper_mode,
        "gripper_meta": gripper_meta,
        "tank_pose": tank_pos.round(6).tolist(),
        "tank_yaw": tank_yaw,
        "tank_pose_chute_top": chute_meta["tank_pose_chute_top"],
        "chute": {
            "join_y": chute_meta["table_y_chute_join"],
            "x_center": chute_meta["x_center"],
            "inner_width": chute_meta["inner_width"],
            "top_yz": chute_meta["chute_top_yz"],
            "friction": chute_friction,
        },
        "south_nav_enabled": bool(not include_side_console),
        "rear_conveyor": conv_meta,
        "left_conveyor": conv_meta,
        "floor_z": floor_z,
        "table_height_above_floor": float(args.table_height),
        "table_height": table_top,
        "table_front": table_front,
        "table_depth": table_depth,
        "table_width": round(table_y_max - table_y_min, 4),
        "table_y_range": [table_y_min, table_y_max],
        "tank_mass_net_kg": float(args.tank_mass),
        "flash_mass_total_kg": flash_total_mass,
        "tank_mass_gross_kg": round(float(args.tank_mass) + flash_total_mass, 3),
        "tank_diaginertia": tank_diaginertia,
        "tank_footprint_y_range": body_meta.get("footprint_y_range", [-0.414, 0.146]),
        "scrap_bin_center": conv_meta["drop_target"],
        "tank_bbox_local": [body_meta["bbox_min"], body_meta["bbox_max"]],
        "sidewall_contour_xy": body_meta.get("sidewall_contour_xy", []),
        "thick_zones": thick_zones,
        "front_edge_press_zones": body_meta.get("front_edge_press_zones", {}),
        "flex_sides": layout_flex,
        "primary_side": "both",
    }
    (out_dir / layout_name).write_text(
        json.dumps(layout, indent=2), encoding="utf-8"
    )

    xml = f"""<mujoco model="tank_deflash">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="discrete" solver="Newton" iterations="80" cone="elliptic" impratio="12"/>
  <size memory="180M"/>
  <statistic center="0.55 0.25 1.05" extent="2.8"/>

  <!-- Single consolidated visual block (supports both Classic OpenGL and Filament PBR) -->
  <visual>
    <headlight diffuse="0.46 0.48 0.50" ambient="0.30 0.31 0.33" specular="0.28 0.28 0.30"/>
    <rgba haze="0.72 0.76 0.81 1"/>
    <quality shadowsize="4096" offsamples="4"/>
    <global offwidth="1920" offheight="1080"/>
  </visual>

  <include file="{robot_inc}"/>

  <asset>
    <texture name="workshop_sky" type="skybox" builtin="gradient"
             rgb1="0.74 0.77 0.82" rgb2="0.46 0.50 0.55" width="256" height="256"/>
    <texture name="studio_ibl_tex" type="cube" file="../textures/studio_ibl_cubemap.png"
             gridsize="6 1" gridlayout="RLUDFB" colorspace="linear"/>

    <!-- Industrial PBR texture maps -->
    <texture name="tank_hdpe_albedo" type="2d" file="../textures/tank_hdpe_albedo.png" colorspace="sRGB"/>
    <texture name="tank_hdpe_rough" type="2d" file="../textures/tank_hdpe_roughness.png" colorspace="linear"/>
    <texture name="flash_hdpe_albedo" type="2d" file="../textures/flash_hdpe_albedo.png" colorspace="sRGB"/>
    <texture name="flash_hdpe_rough" type="2d" file="../textures/flash_hdpe_roughness.png" colorspace="linear"/>
    <texture name="flash_neg_y_albedo" type="2d" file="../textures/flash_neg_y_albedo.png" colorspace="sRGB"/>
    <texture name="flash_neg_y_normal" type="2d" file="../textures/flash_neg_y_normal.png" colorspace="linear"/>
    <texture name="flash_neg_y_rough" type="2d" file="../textures/flash_neg_y_roughness.png" colorspace="linear"/>
    <texture name="flash_neg_y_ear_albedo" type="2d" file="../textures/flash_neg_y_ear_albedo.png" colorspace="sRGB"/>
    <texture name="flash_neg_y_ear_normal" type="2d" file="../textures/flash_neg_y_ear_normal.png" colorspace="linear"/>
    <texture name="flash_neg_y_ear_rough" type="2d" file="../textures/flash_neg_y_ear_roughness.png" colorspace="linear"/>
    <texture name="flash_pos_y_albedo" type="2d" file="../textures/flash_pos_y_albedo.png" colorspace="sRGB"/>
    <texture name="flash_pos_y_normal" type="2d" file="../textures/flash_pos_y_normal.png" colorspace="linear"/>
    <texture name="flash_pos_y_rough" type="2d" file="../textures/flash_pos_y_roughness.png" colorspace="linear"/>
    <texture name="steel_albedo" type="2d" file="../textures/stainless_steel_albedo.png" colorspace="sRGB"/>
    <texture name="steel_rough" type="2d" file="../textures/stainless_steel_roughness.png" colorspace="linear"/>
    <texture name="chute_steel_albedo" type="2d" file="../textures/chute_polished_steel_albedo.png" colorspace="sRGB"/>
    <texture name="chute_steel_rough" type="2d" file="../textures/chute_polished_steel_roughness.png" colorspace="linear"/>
    <texture name="conv_belt_albedo" type="2d" file="../textures/conveyor_belt_albedo.png" colorspace="sRGB"/>
    <texture name="conv_belt_rough" type="2d" file="../textures/conveyor_belt_roughness.png" colorspace="linear"/>
    <texture name="floor_albedo" type="2d" file="../textures/factory_floor_albedo.png" colorspace="sRGB"/>
    <texture name="floor_rough" type="2d" file="../textures/factory_floor_roughness.png" colorspace="linear"/>
    <texture name="hmi_screen_tex" type="2d" file="../textures/hmi_screen_ui.png" colorspace="sRGB"/>
    <texture name="scale_display_tex" type="2d" file="../textures/scale_display_ui.png" colorspace="sRGB"/>
    <texture name="warning_sign_tex" type="2d" file="../textures/warning_sign.png" colorspace="sRGB"/>

    <!-- Satin charcoal-black blow-molded HDPE fuel tank -->
    <material name="tank_hdpe_mat" rgba="1 1 1 1" specular="0.42" shininess="0.52"
              roughness="1.0" metallic="0.03">
      <layer texture="tank_hdpe_albedo" role="rgb"/>
      <layer texture="tank_hdpe_rough" role="roughness"/>
    </material>

    <!-- Glossy jet-black corrugated blow-molded HDPE flash skirts & prominent molded clip studs/bolster -->
    <material name="flash_hdpe_mat" rgba="1 1 1 1" specular="0.62" shininess="0.70"
              roughness="1.0" metallic="0.04">
      <layer texture="flash_hdpe_albedo" role="rgb"/>
      <layer texture="flash_hdpe_rough" role="roughness"/>
    </material>
    <material name="clip_hdpe_mat" rgba="0.068 0.072 0.080 1" specular="0.72" shininess="0.80"
              roughness="0.28" metallic="0.05"/>
    <material name="flash_neg_y_mat" rgba="1 1 1 1" specular="0.62" shininess="0.70"
              roughness="1.0" metallic="0.04">
      <layer texture="flash_neg_y_albedo" role="rgb"/>
      <layer texture="flash_neg_y_normal" role="normal"/>
      <layer texture="flash_neg_y_rough" role="roughness"/>
    </material>
    <material name="flash_neg_y_ear_mat" rgba="1 1 1 1" specular="0.62" shininess="0.70"
              roughness="1.0" metallic="0.04">
      <layer texture="flash_neg_y_ear_albedo" role="rgb"/>
      <layer texture="flash_neg_y_ear_normal" role="normal"/>
      <layer texture="flash_neg_y_ear_rough" role="roughness"/>
    </material>
    <material name="flash_pos_y_mat" rgba="1 1 1 1" specular="0.62" shininess="0.70"
              roughness="1.0" metallic="0.04">
      <layer texture="flash_pos_y_albedo" role="rgb"/>
      <layer texture="flash_pos_y_normal" role="normal"/>
      <layer texture="flash_pos_y_rough" role="roughness"/>
    </material>

    <!-- Brushed 304 stainless steel industrial workbench -->
    <material name="stainless_steel_mat" rgba="1 1 1 1" texrepeat="2.5 3.5"
              specular="0.38" shininess="0.48" reflectance="0.06"
              roughness="1.0" metallic="0.48">
      <layer texture="steel_albedo" role="rgb"/>
      <layer texture="steel_rough" role="roughness"/>
    </material>

    <!-- Polished cold-rolled stainless steel J-curve slide chute (bright ceiling specular band) -->
    <material name="chute_polished_steel_mat" rgba="1 1 1 1"
              specular="0.82" shininess="0.90" reflectance="0.18"
              roughness="0.72" metallic="0.86">
      <layer texture="chute_steel_albedo" role="rgb"/>
      <layer texture="chute_steel_rough" role="roughness"/>
    </material>

    <!-- Brushed stainless electrical cabinet -->
    <material name="cabinet_steel_mat" rgba="0.86 0.88 0.90 1" texrepeat="2 3"
              specular="0.34" shininess="0.42" roughness="1.0" metallic="0.55">
      <layer texture="steel_albedo" role="rgb"/>
      <layer texture="steel_rough" role="roughness"/>
    </material>

    <!-- Left-side metallic hinged-slat scrap conveyor belt -->
    <material name="conveyor_belt_mat" rgba="1 1 1 1" texrepeat="1 5"
              specular="0.58" shininess="0.68" roughness="1.0" metallic="0.68">
      <layer texture="conv_belt_albedo" role="rgb"/>
      <layer texture="conv_belt_rough" role="roughness"/>
    </material>

    <!-- Industrial extruded aluminum & powder-coated frames -->
    <material name="aluminum_extrusion_mat" rgba="0.76 0.78 0.81 1" specular="0.58" shininess="0.70"
              roughness="0.30" metallic="0.78"/>
    <material name="steel_frame_mat" rgba="0.24 0.26 0.30 1" specular="0.38" shininess="0.45"
              roughness="0.46" metallic="0.55"/>
    <material name="white_steel_mat" rgba="0.84 0.85 0.86 1" specular="0.28" shininess="0.40"
              roughness="0.48" metallic="0.18"/>
    <material name="dark_panel_mat" rgba="0.10 0.11 0.13 1" specular="0.20" shininess="0.35"
              roughness="0.55" metallic="0.10"/>
    <material name="printer_beige_mat" rgba="0.76 0.72 0.65 1" specular="0.22" shininess="0.30"
              roughness="0.56" metallic="0.05"/>
    <material name="work_rag_mat" rgba="0.29 0.34 0.42 1" specular="0.08" shininess="0.10"
              roughness="0.90" metallic="0.0"/>
    <material name="wood_handle_mat" rgba="0.62 0.46 0.31 1" specular="0.16" shininess="0.22"
              roughness="0.72" metallic="0.0"/>
    <material name="industrial_blue_motor_mat" rgba="0.14 0.28 0.46 1" specular="0.36" shininess="0.48"
              roughness="0.42" metallic="0.45"/>

    <!-- Safety & signal tower finishes -->
    <material name="safety_yellow_mat" rgba="0.92 0.76 0.14 1" specular="0.35" shininess="0.50"
              roughness="0.38" metallic="0.05"/>
    <material name="signal_red_mat" rgba="0.88 0.14 0.12 1" emission="0.45" specular="0.60" shininess="0.75"
              roughness="0.22" metallic="0.05"/>
    <material name="signal_green_mat" rgba="0.14 0.78 0.24 1" emission="0.35" specular="0.55" shininess="0.70"
              roughness="0.24" metallic="0.05"/>
    <material name="signal_amber_mat" rgba="0.92 0.56 0.10 1" emission="0.15" specular="0.55" shininess="0.70"
              roughness="0.26" metallic="0.05"/>
    <material name="led_panel_mat" rgba="0.98 0.99 1.0 1" emission="1.0" roughness="0.15" metallic="0.0"/>

    <!-- Textured UI & signage materials -->
    <material name="hmi_screen_mat" texture="hmi_screen_tex" emission="0.38" roughness="0.22" metallic="0.02"/>
    <material name="scale_display_mat" texture="scale_display_tex" emission="0.25" roughness="0.28" metallic="0.02"/>
    <material name="warning_sign_mat" texture="warning_sign_tex" roughness="0.42" metallic="0.02"/>

    <!-- Workshop architectural finishes -->
    <material name="factory_wall_mid_mat" rgba="0.44 0.46 0.49 1" roughness="0.82" metallic="0.06"/>
    <material name="factory_wall_dark_mat" rgba="0.22 0.24 0.27 1" roughness="0.68" metallic="0.22"/>
    <material name="factory_floor_mat" rgba="1 1 1 1" texrepeat="14 14"
              specular="0.18" shininess="0.25" roughness="1.0" metallic="0.02">
      <layer texture="floor_albedo" role="rgb"/>
      <layer texture="floor_rough" role="roughness"/>
    </material>

{chr(10).join(mesh_assets)}
  </asset>

  <worldbody>
    <!-- Neutral cool-white factory IBL for Filament PBR -->
    <light name="studio_ibl_light" type="image" texture="studio_ibl_tex" intensity="38000"/>
    <!-- Overhead factory high-bay lighting: illuminates both curved stainless chute glare & near flash skirt -->
    <light name="overhead_key" pos="0.35 -0.85 2.75" dir="0.20 0.34 -0.92" directional="true"
           diffuse="0.68 0.70 0.74" specular="0.58 0.60 0.64" castshadow="true"/>
    <light name="chute_glare_bay" pos="0.90 1.25 3.10" dir="0.0 -0.18 -0.98" directional="false"
           diffuse="0.52 0.54 0.56" specular="0.85 0.87 0.90" castshadow="false"/>
    <light name="overhead_fill" pos="-0.85 0.95 2.55" dir="0.42 -0.22 -0.88" directional="true"
           diffuse="0.36 0.38 0.42" specular="0.22 0.24 0.26" castshadow="false"/>

    <!-- Standard 1:1 factory & 1080p multi-view inspection cameras -->
    <camera name="factory_cam" pos="{_fmt(factory_cam_pos)}" quat="{_fmt(factory_cam_quat)}" fovy="56"/>
    <camera name="work_hero" pos="{_fmt(work_hero_pos)}" quat="{_fmt(work_hero_quat)}" fovy="46"/>
    <camera name="front" pos="{_fmt(front_pos)}" quat="{_fmt(front_quat)}" fovy="42"/>
    <camera name="grasp" pos="{_fmt(grasp_pos)}" quat="{_fmt(grasp_quat)}" fovy="38"/>
    <camera name="hero_iso" pos="{_fmt(hero_pos)}" quat="{_fmt(hero_quat)}" fovy="44"/>
    <camera name="overhead" pos="{_fmt(over_pos)}" quat="{_fmt(over_quat)}" fovy="52"/>
    <camera name="rear_conveyor_cam" pos="{_fmt(rear_conv_pos)}" quat="{_fmt(rear_conv_quat)}" fovy="46"/>
    <camera name="robot_back" pos="{_fmt(back_pos)}" quat="{_fmt(back_quat)}" fovy="46"/>

    <!-- Industrial workshop epoxy floor -->
    <geom name="floor" type="plane" size="8 8 0.1" pos="0 0 {floor_z:.4f}"
          material="factory_floor_mat" contype="2" conaffinity="15" group="0"/>

    <!-- 95.0 cm brushed 304 stainless steel workbench top (seamless tangent continuation of curved chute) -->
    <geom name="table_top" type="box" pos="{_fmt([table_center_x, table_center_y, table_top - 0.015])}"
          size="{_fmt([table_half_x, table_half_y, 0.015])}" material="stainless_steel_mat"
          contype="2" conaffinity="15" condim="4" priority="1" friction="0.30 0.016 0.002"
          solref="0.008 1" group="0"/>
    <geom name="table_apron" type="box" pos="{_fmt([table_center_x + 0.04, table_center_y, table_top - 0.055])}"
          size="{_fmt([table_half_x - 0.06, table_half_y - 0.04, 0.025])}" material="steel_frame_mat"
          contype="2" conaffinity="15" group="0"/>
    <!-- 4 structural steel legs (real colliders so robot chassis/arms can NEVER clip table frame!) -->
    <geom name="table_leg_fl" type="box" pos="{_fmt([leg_x_front, leg_y_hi, leg_z])}"
          size="0.03 0.03 {leg_h:.4f}" material="steel_frame_mat" contype="2" conaffinity="17" group="0"/>
    <geom name="table_leg_fr" type="box" pos="{_fmt([leg_x_front, leg_y_lo, leg_z])}"
          size="0.03 0.03 {leg_h:.4f}" material="steel_frame_mat" contype="2" conaffinity="17" group="0"/>
    <geom name="table_leg_bl" type="box" pos="{_fmt([leg_x_back, leg_y_hi, leg_z])}"
          size="0.03 0.03 {leg_h:.4f}" material="steel_frame_mat" contype="2" conaffinity="17" group="0"/>
    <geom name="table_leg_br" type="box" pos="{_fmt([leg_x_back, leg_y_lo, leg_z])}"
          size="0.03 0.03 {leg_h:.4f}" material="steel_frame_mat" contype="2" conaffinity="17" group="0"/>
    <!-- Lower frame crossbars -->
    <geom name="table_bar_l" type="box" pos="{_fmt([(leg_x_front + leg_x_back) / 2.0, leg_y_hi, floor_z + 0.16])}"
          size="{(leg_x_back - leg_x_front) / 2.0:.4f} 0.02 0.02" material="steel_frame_mat"
          contype="0" conaffinity="0" group="2"/>
    <geom name="table_bar_r" type="box" pos="{_fmt([(leg_x_front + leg_x_back) / 2.0, leg_y_lo, floor_z + 0.16])}"
          size="{(leg_x_back - leg_x_front) / 2.0:.4f} 0.02 0.02" material="steel_frame_mat"
          contype="0" conaffinity="0" group="2"/>

{chr(10).join(chute_geoms)}

{chr(10).join(conveyor_geoms)}

{chr(10).join(surround_geoms)}

    <!-- Clean blow-molded HDPE fuel tank body (Kautex G426 spec: 6.2 kg net + 2.9 kg flash = 9.1 kg gross) -->
    <body name="tank" pos="{_fmt(tank_pos)}" quat="{_fmt(tank_quat)}">
      <freejoint name="tank_free"/>
      <inertial pos="{_fmt(tank_com)}" mass="{args.tank_mass:.3f}" diaginertia="{_fmt(tank_diaginertia)}"/>
      <geom name="tank_body_vis" type="mesh" mesh="tank_body" material="tank_hdpe_mat"
            density="0" contype="0" conaffinity="0" group="2"/>
{chr(10).join(tank_hull_geoms)}
{chr(10).join(tank_clip_sites)}
    </body>

    <!-- Real CAD deformable 2D Kirchhoff-Love HDPE flash aprons (-Y U-shaped + +X ear, +Y diagonal) -->
{chr(10).join(flex_xml)}

    <!-- Molded blow-molding snap-clip lock studs riding on CAD Omega-keyhole locations -->
{chr(10).join(clip_boss_xml)}
  </worldbody>

  <equality>
{chr(10).join(eq_xml)}
  </equality>

  <contact>
    <exclude body1="L_finger1_link" body2="L_finger2_link"/>
    <exclude body1="R_finger1_link" body2="R_finger2_link"/>
    <exclude body1="L_finger1_link" body2="L_pgc_base_link"/>
    <exclude body1="L_finger2_link" body2="L_pgc_base_link"/>
    <exclude body1="R_finger1_link" body2="R_pgc_base_link"/>
    <exclude body1="R_finger2_link" body2="R_pgc_base_link"/>
  </contact>
</mujoco>
"""
    xml_path = out_dir / xml_name
    xml_path.write_text(xml, encoding="utf-8")
    print(f"[scene] wrote {xml_path}")
    print(
        f"[scene] 95cm table x=[{table_front:.2f},{table_front + table_depth:.2f}] y=[{table_y_min:.2f},{table_y_max:.2f}], "
        f"chute top yz={chute_meta['chute_top_yz']}, rear_conveyor x={conv_meta['x_range']}"
    )
    print(
        f"[scene] tank at {tank_pos.round(3).tolist()} yaw={math.degrees(tank_yaw):.1f} deg (net={args.tank_mass:.1f} kg, "
        f"gross={args.tank_mass + flash_total_mass:.1f} kg), primary peel lip_0 at {lip0.round(3).tolist()}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tank", default="feibian/tank_deflash/assets/tank")
    ap.add_argument("--factory", default="feibian/tank_deflash/assets/factory")
    ap.add_argument("--out", default="feibian/tank_deflash/assets/scene")
    ap.add_argument(
        "--table-height",
        type=float,
        default=0.95,
        help="true workbench height above factory floor (m)",
    )
    ap.add_argument(
        "--table-front",
        type=float,
        default=0.34,
        help="world x of workbench front edge",
    )
    ap.add_argument("--table-depth", type=float, default=1.26)
    ap.add_argument(
        "--chute-friction",
        type=float,
        default=None,
        help="sliding friction on polished curved stainless chute (default 0.34 with console, 0.24 without)",
    )
    ap.add_argument("--tank-x", type=float, default=0.94)
    ap.add_argument("--tank-y", type=float, default=0.0)
    ap.add_argument(
        "--tank-yaw",
        type=float,
        default=-math.pi / 2.0,
        help="default -90 deg faces -Y flash toward robot",
    )
    ap.add_argument(
        "--tank-mass",
        type=float,
        default=6.2,
        help="Kautex G426 blow-molded HDPE fuel tank net mass without flash (kg)",
    )
    ap.add_argument(
        "--flash-total-mass",
        type=float,
        default=2.9,
        help="Kautex G426 total mass of both flash skirts (kg)",
    )
    ap.add_argument(
        "--flash-side",
        choices=("long", "short"),
        default="long",
        help="'long' faces -Y apron toward robot (-90 deg); 'short' faces +Y apron (+90 deg)",
    )
    ap.add_argument(
        "--gripper",
        choices=("pgc", "flexspin_pgi140", "flexspin_250", "lpg300_flexspin"),
        default="pgc",
        help="Robot gripper variant to include in the compiled scene",
    )
    ap.add_argument(
        "--no-side-console",
        action="store_true",
        help="Remove the foreground (-Y) label-printer/tool console box next to the workbench",
    )
    ap.add_argument(
        "--with-side-console",
        action="store_true",
        help="Force-include the foreground (-Y) label-printer/tool console box",
    )
    ns = ap.parse_args()
    if ns.flash_side == "short":
        ns.tank_yaw = math.pi / 2.0
    build(ns)


if __name__ == "__main__":
    main()
