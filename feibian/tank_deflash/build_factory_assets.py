# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Generate 3D meshes and collision metadata for the 1:1 real-factory workstation.

Models the curved J-profile polished stainless steel overhead slide chute from
``工人撕飞边1.mp4`` so the 10.0 kg blow-molded HDPE fuel tank (with both 2D
deformable flash skirts attached) smoothly slides under real gravity from the
blow-molding press overhead onto the 95 cm stainless steel workbench.

Usage::

    .venv-sim/bin/python feibian/tank_deflash/build_factory_assets.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _rotmat_to_quat(R: np.ndarray) -> list[float]:
    """Convert a 3x3 proper rotation matrix into MuJoCo [w, x, y, z] quaternion."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    return [round(float(v), 6) for v in q]


def _chute_curve_point(
    s: float,
    y0: float,
    z0: float,
    radius: float,
    theta_max: float,
) -> tuple[float, float, float]:
    """Evaluate J-curve chute position (y, z) and slope angle theta (rad) at arc-length s >= 0.

    At s = 0, the chute meets the 95 cm horizontal workbench tangentially at (y0, z0) with theta = 0.
    For 0 <= s <= radius * theta_max, it curves upward along a circular arc of radius R.
    For s > radius * theta_max, it rises linearly at angle theta_max toward the blow-molding press.
    """
    s_arc = radius * theta_max
    if s <= s_arc:
        th = s / radius
        y = y0 + radius * math.sin(th)
        z = z0 + radius * (1.0 - math.cos(th))
        return y, z, th
    rem = s - s_arc
    y_arc_end = y0 + radius * math.sin(theta_max)
    z_arc_end = z0 + radius * (1.0 - math.cos(theta_max))
    y = y_arc_end + rem * math.cos(theta_max)
    z = z_arc_end + rem * math.sin(theta_max)
    return y, z, theta_max


def _write_extruded_strip_obj(
    out_path: Path,
    s_samples: np.ndarray,
    profile_yz: list[tuple[float, float, float]],
    x_center: float,
    inner_width: float,
    thickness: float,
    rail_height: float,
    rail_thick: float,
) -> None:
    """Export a clean watertight textured OBJ mesh of the curved stainless chute + side flanges."""
    half_w = inner_width / 2.0
    # Cross-section in (local_x_offset, local_n_offset) around the chute surface (n=0 is top slide face):
    # U-channel with smooth solid underside and raised left/right side guard flanges.
    cross = [
        (-half_w - rail_thick, -thickness),
        (-half_w - rail_thick, rail_height),
        (-half_w, rail_height),
        (-half_w, 0.0),
        (+half_w, 0.0),
        (+half_w, rail_height),
        (+half_w + rail_thick, rail_height),
        (+half_w + rail_thick, -thickness),
    ]
    n_prof = len(cross)
    n_s = len(profile_yz)
    s_max = float(s_samples[-1])

    # Perimeter arc length for clean non-stretched U mapping across cross-section
    perim = [0.0]
    for k in range(1, n_prof + 1):
        x0, n0 = cross[k - 1]
        x1, n1 = cross[k % n_prof]
        perim.append(perim[-1] + math.hypot(x1 - x0, n1 - n0))
    total_perim = perim[-1]

    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = []

    for i, (y, z, th) in enumerate(profile_yz):
        ny = -math.sin(th)
        nz = math.cos(th)
        v_tex = float(s_samples[i]) / max(s_max, 1e-6) * 2.2
        for j, (dx, dn) in enumerate(cross):
            verts.append((x_center + dx, y + dn * ny, z + dn * nz))
            u_tex = perim[j] / max(total_perim, 1e-6) * 1.4
            uvs.append((u_tex, v_tex))

    # Extra UV column at seam closure
    for i in range(n_s):
        v_tex = float(s_samples[i]) / max(s_max, 1e-6) * 2.2
        uvs.append((1.4, v_tex))

    def vid(i: int, j: int) -> int:
        return i * n_prof + (j % n_prof) + 1

    def uv_id(i: int, j: int) -> int:
        if j == n_prof:
            return n_s * n_prof + i + 1
        return i * n_prof + j + 1

    # Side strips (outward-facing winding)
    for i in range(n_s - 1):
        for j in range(n_prof):
            v00 = vid(i, j)
            v01 = vid(i, j + 1)
            v11 = vid(i + 1, j + 1)
            v10 = vid(i + 1, j)
            t00 = uv_id(i, j)
            t01 = uv_id(i, j + 1)
            t11 = uv_id(i + 1, j + 1)
            t10 = uv_id(i + 1, j)
            faces.append(((v00, t00), (v10, t10), (v11, t11)))
            faces.append(((v00, t00), (v11, t11), (v01, t01)))

    # End caps (simple fan / quads for the U-channel cross-section: 3 solid rectangles)
    # Bottom plate: (0, 7, 4, 3); Left flange: (0, 3, 2, 1); Right flange: (4, 7, 6, 5)
    cap_quads = [(0, 7, 4, 3), (0, 3, 2, 1), (4, 7, 6, 5)]
    for q in cap_quads:
        a, b, c, d = q
        # Bottom end (i = 0, normal points -Y)
        faces.append(
            (
                (vid(0, a), uv_id(0, a)),
                (vid(0, b), uv_id(0, b)),
                (vid(0, c), uv_id(0, c)),
            )
        )
        faces.append(
            (
                (vid(0, a), uv_id(0, a)),
                (vid(0, c), uv_id(0, c)),
                (vid(0, d), uv_id(0, d)),
            )
        )
        # Top end (i = n_s - 1, normal points +tangent)
        e = n_s - 1
        faces.append(
            (
                (vid(e, a), uv_id(e, a)),
                (vid(e, c), uv_id(e, c)),
                (vid(e, b), uv_id(e, b)),
            )
        )
        faces.append(
            (
                (vid(e, a), uv_id(e, a)),
                (vid(e, d), uv_id(e, d)),
                (vid(e, c), uv_id(e, c)),
            )
        )

    lines = ["# Curved J-profile polished stainless steel slide chute (SI meters)\n"]
    for vx, vy, vz in verts:
        lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}\n")
    for tu, tv in uvs:
        lines.append(f"vt {tu:.5f} {tv:.5f}\n")
    for (v1, t1), (v2, t2), (v3, t3) in faces:
        lines.append(f"f {v1}/{t1} {v2}/{t2} {v3}/{t3}\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(lines), encoding="utf-8")


def build_factory_assets(
    out_dir: Path,
    table_top_z: float = 0.817,
    table_y_chute_join: float = 0.78,
    x_center: float = 0.90,
    inner_width: float = 1.06,
    radius: float = 1.45,
    theta_max_deg: float = 56.0,
    straight_top_len: float = 1.55,
    spawn_arc_s: float | None = None,
    tank_bottom_offset: float = 0.014,
) -> dict:
    """Build curved J-chute mesh and exact flush collision segments (zero concave step lips)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    theta_max = math.radians(theta_max_deg)
    s_arc = radius * theta_max
    total_s = s_arc + straight_top_len
    if spawn_arc_s is None:
        # Place tank cleanly on the straight upper ramp so leading flash (-0.64 m) clears the bend at t=0
        spawn_arc_s = s_arc + 0.66

    # 1. Smooth visual OBJ mesh (64 longitudinal steps)
    s_vis = np.linspace(0.0, total_s, 64)
    prof_vis = [
        _chute_curve_point(float(s), table_y_chute_join, table_top_z, radius, theta_max)
        for s in s_vis
    ]
    thickness = 0.016
    rail_height = 0.072
    rail_thick = 0.022
    chute_obj = out_dir / "curved_chute.obj"
    _write_extruded_strip_obj(
        chute_obj,
        s_vis,
        prof_vis,
        x_center=x_center,
        inner_width=inner_width,
        thickness=thickness,
        rail_height=rail_height,
        rail_thick=rail_thick,
    )

    # 2. Zero-overhang flush collision geometry:
    #    - 24 exact chord boxes along the circular arc [0, s_arc] (vertex-to-vertex flush, zero protruding step!)
    #    - 1 single seamless box along the entire straight upper ramp [s_arc, total_s]
    floor_segs = []
    rail_l_segs = []
    rail_r_segs = []
    half_w = inner_width / 2.0
    col_half_z = 0.016
    rail_hz = (rail_height + 0.015) / 2.0

    def _emit_seg(idx: int, ym: float, zm: float, th: float, half_len: float) -> None:
        t_up = np.array([0.0, math.cos(th), math.sin(th)], dtype=np.float64)
        n_up = np.array([0.0, -math.sin(th), math.cos(th)], dtype=np.float64)
        R_seg = np.column_stack([np.array([1.0, 0.0, 0.0]), t_up, n_up])
        quat = _rotmat_to_quat(R_seg)
        p_floor = np.array([x_center, ym, zm]) - n_up * col_half_z
        floor_segs.append(
            {
                "name": f"chute_floor_col_{idx:02d}",
                "pos": [round(float(v), 6) for v in p_floor],
                "quat": quat,
                "size": [round(half_w, 5), round(half_len, 5), col_half_z],
            }
        )
        for side_tag, x_rail, lst in (
            ("l", x_center - half_w - rail_thick / 2.0, rail_l_segs),
            ("r", x_center + half_w + rail_thick / 2.0, rail_r_segs),
        ):
            p_rail = np.array([x_rail, ym, zm]) + n_up * (rail_hz - 0.008)
            lst.append(
                {
                    "name": f"chute_rail_{side_tag}_col_{idx:02d}",
                    "pos": [round(float(v), 6) for v in p_rail],
                    "quat": quat,
                    "size": [
                        round(rail_thick / 2.0, 5),
                        round(half_len, 5),
                        round(rail_hz, 5),
                    ],
                }
            )

    n_arc = 24
    th_edges = np.linspace(0.0, theta_max, n_arc + 1)
    for idx in range(n_arc):
        th0, th1 = float(th_edges[idx]), float(th_edges[idx + 1])
        y0_c = table_y_chute_join + radius * math.sin(th0)
        z0_c = table_top_z + radius * (1.0 - math.cos(th0))
        y1_c = table_y_chute_join + radius * math.sin(th1)
        z1_c = table_top_z + radius * (1.0 - math.cos(th1))
        ym = 0.5 * (y0_c + y1_c)
        zm = 0.5 * (z0_c + z1_c)
        thm = 0.5 * (th0 + th1)
        chord_half = 0.5 * math.hypot(y1_c - y0_c, z1_c - z0_c)
        _emit_seg(idx, ym, zm, thm, chord_half)

    # Single seamless straight upper ramp box
    sm_top = s_arc + 0.5 * straight_top_len
    ym_t, zm_t, th_t = _chute_curve_point(
        sm_top, table_y_chute_join, table_top_z, radius, theta_max
    )
    _emit_seg(n_arc, ym_t, zm_t, th_t, 0.5 * straight_top_len)

    # 3. Exact tank release pose high up on the curved chute (lengthwise along chute matching 工人撕飞边1.mp4:
    #    tank local +X (0.46 m narrow width) = world +X; local +Y (0.96 m long axis) = +t_up; local +Z = n_up).
    y_sp, z_sp, th_sp = _chute_curve_point(
        spawn_arc_s, table_y_chute_join, table_top_z, radius, theta_max
    )
    t_sp = np.array([0.0, math.cos(th_sp), math.sin(th_sp)], dtype=np.float64)
    n_sp = np.array([0.0, -math.sin(th_sp), math.cos(th_sp)], dtype=np.float64)
    R_tank_chute = np.column_stack([np.array([1.0, 0.0, 0.0]), t_sp, n_sp])
    p_tank_chute = np.array([x_center + 0.02, y_sp, z_sp]) + n_sp * tank_bottom_offset

    y_top, z_top, _ = _chute_curve_point(
        total_s, table_y_chute_join, table_top_z, radius, theta_max
    )
    meta = {
        "chute_obj": str(chute_obj),
        "table_top_z": table_top_z,
        "table_y_chute_join": table_y_chute_join,
        "x_center": x_center,
        "inner_width": inner_width,
        "radius": radius,
        "theta_max_deg": theta_max_deg,
        "straight_top_len": straight_top_len,
        "total_arc_len": round(total_s, 4),
        "chute_top_yz": [round(y_top, 4), round(z_top, 4)],
        "tank_pose_chute_top": {
            "pos": [round(float(v), 6) for v in p_tank_chute],
            "quat": _rotmat_to_quat(R_tank_chute),
            "spawn_arc_s": spawn_arc_s,
            "slope_deg": round(math.degrees(th_sp), 2),
        },
        "floor_segments": floor_segs,
        "rail_l_segments": rail_l_segs,
        "rail_r_segments": rail_r_segs,
    }
    meta_path = out_dir / "chute_collision_segments.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[factory] wrote {chute_obj} and {meta_path} "
        f"(top yz=[{y_top:.2f}, {z_top:.2f}], {len(floor_segs)} tangent segments)"
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="feibian/tank_deflash/assets/factory")
    ap.add_argument("--table-top-z", type=float, default=0.817)
    ap.add_argument("--join-y", type=float, default=0.78)
    ap.add_argument("--x-center", type=float, default=0.90)
    ap.add_argument("--inner-width", type=float, default=1.06)
    ap.add_argument("--spawn-s", type=float, default=None)
    args = ap.parse_args()

    # Load actual tank bbox_min[2] so tank_bottom_offset clears chute cleanly
    tank_meta_path = Path("feibian/tank_deflash/assets/tank/tank_body_meta.json")
    tank_z_off = 0.012
    if tank_meta_path.exists():
        bm = json.loads(tank_meta_path.read_text(encoding="utf-8"))
        tank_z_off = abs(float(bm["bbox_min"][2])) + 0.010

    build_factory_assets(
        Path(args.out),
        table_top_z=args.table_top_z,
        table_y_chute_join=args.join_y,
        x_center=args.x_center,
        inner_width=args.inner_width,
        spawn_arc_s=args.spawn_s,
        tank_bottom_offset=tank_z_off,
    )


if __name__ == "__main__":
    main()
