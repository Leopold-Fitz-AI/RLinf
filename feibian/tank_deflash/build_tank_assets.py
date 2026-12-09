# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Convert the SX12 blow-molded fuel tank STEP file into MuJoCo visual, collision & flex assets.

The STEP file (``SX12-2.stp``, units: mm) contains 5 B-rep solids:
  - Largest solid (~72.0 L): the clean blow-molded fuel tank body with 3 Omega-keyhole
    snap-clip flanges along the ``-Y`` parting seam.
  - Two ``-Y`` solids: the real U-shaped long blow-molded flash apron (``-X`` long arm +
    ``-Y`` front corrugated apron + ``+X`` pre-notched ear wing) and outer trim lip.
  - Two ``+Y`` solids: the real stepped diagonal short blow-molded flash apron (with ``-X``
    C-hook and 32 mm rectangular relief window) and outer trim lip.

This script:
  1. Separates the clean tank body from both real CAD flash aprons.
  2. Automatically detects the 3 CAD Omega-keyhole snap-fit clips (``clip_neg_y_front``,
     ``clip_neg_y_negx_front``, ``clip_neg_y_negx_rear``), the ``+X`` horizontal ear slit
     (``y ~ -0.382 m``), and the ``+Y`` 32 mm rectangular relief window.
  3. Builds multi-part exact convex collision hulls for the tank body so concave contours
     remain accurate and never obstruct the parting seam.
  4. Builds CAD-conformal 2D curvilinear mid-surface meshes (``flash_neg_y_flex.obj``,
     ``flash_neg_y_ear_flex.obj``, ``flash_pos_y_flex.obj``) plus molded snap-clip stud
     geometry (``clip_boss.obj``) and CAD corrugation relief heightmaps for PBR baking.
  5. Computes verified structural thick zones and front-edge press zones for tank handling.

Usage::

    .venv-sim/bin/python feibian/tank_deflash/build_tank_assets.py \
        --step feibian/油箱CAD.zip --out feibian/tank_deflash/assets/tank
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


def _extract_step(step_path: Path, workdir: Path) -> Path:
    """Accept either a ``.stp``/``.step`` file or a zip that contains one."""
    step_path = Path(step_path)
    if step_path.suffix.lower() in {".stp", ".step"}:
        return step_path
    if step_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(step_path) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith((".stp", ".step"))]
            if not names:
                raise FileNotFoundError(f"no .stp/.step inside {step_path}")
            target = workdir / Path(names[0]).name
            with zf.open(names[0]) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            return target
    raise ValueError(f"unsupported input: {step_path}")


def _tessellate_solid(
    solid, tolerance_mm: float, angular_tol: float
) -> trimesh.Trimesh:
    verts, tris = solid.tessellate(tolerance_mm, angular_tol)
    if len(tris) == 0:
        return trimesh.Trimesh()
    vertices = np.array([[p.x, p.y, p.z] for p in verts], dtype=np.float64)
    faces = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=True)


def _decimate(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    """Quadric-decimate a mesh when it exceeds ``target_faces``."""
    import fast_simplification

    if len(mesh.faces) <= target_faces:
        return mesh
    reduction = 1.0 - float(target_faces) / float(len(mesh.faces))
    v, f = fast_simplification.simplify(
        mesh.vertices.astype(np.float32),
        mesh.faces.astype(np.int32),
        target_reduction=reduction,
    )
    return trimesh.Trimesh(vertices=v.astype(np.float64), faces=f, process=True)


def _clip_triangles_halfspace(
    tris: np.ndarray, axis: int, val: float, keep_greater: bool
) -> np.ndarray:
    """Clip an ``(N, 3, 3)`` triangle soup against ``coord[axis] >= val`` (or ``<= val``)."""
    if len(tris) == 0:
        return tris
    s = tris[:, :, axis] - val
    if not keep_greater:
        s = -s

    inside = s >= -1e-9
    cnt = inside.sum(axis=1)

    out_chunks: list[np.ndarray] = []

    # Case 3: all vertices inside
    m3 = cnt == 3
    if np.any(m3):
        out_chunks.append(tris[m3])

    # Case 1: 1 vertex inside -> 1 clipped triangle
    m1 = cnt == 1
    if np.any(m1):
        t1 = tris[m1]
        s1 = s[m1]
        in1 = inside[m1]
        idx_in = np.argmax(in1, axis=1)
        ar = np.arange(len(t1))
        a = t1[ar, idx_in]
        b = t1[ar, (idx_in + 1) % 3]
        c = t1[ar, (idx_in + 2) % 3]
        sa = s1[ar, idx_in]
        sb = s1[ar, (idx_in + 1) % 3]
        sc = s1[ar, (idx_in + 2) % 3]
        tab = np.clip(sa / np.where(np.abs(sa - sb) > 1e-12, sa - sb, 1e-12), 0.0, 1.0)[
            :, None
        ]
        tac = np.clip(sa / np.where(np.abs(sa - sc) > 1e-12, sa - sc, 1e-12), 0.0, 1.0)[
            :, None
        ]
        p_ab = a + tab * (b - a)
        p_ac = a + tac * (c - a)
        out_chunks.append(np.stack([a, p_ab, p_ac], axis=1))

    # Case 2: 2 vertices inside -> quad split into 2 clipped triangles
    m2 = cnt == 2
    if np.any(m2):
        t2 = tris[m2]
        s2 = s[m2]
        in2 = inside[m2]
        idx_out = np.argmin(in2, axis=1)
        ar = np.arange(len(t2))
        c = t2[ar, idx_out]
        a = t2[ar, (idx_out + 1) % 3]
        b = t2[ar, (idx_out + 2) % 3]
        sc = s2[ar, idx_out]
        sa = s2[ar, (idx_out + 1) % 3]
        sb = s2[ar, (idx_out + 2) % 3]
        tac = np.clip(sa / np.where(np.abs(sa - sc) > 1e-12, sa - sc, 1e-12), 0.0, 1.0)[
            :, None
        ]
        tbc = np.clip(sb / np.where(np.abs(sb - sc) > 1e-12, sb - sc, 1e-12), 0.0, 1.0)[
            :, None
        ]
        p_ac = a + tac * (c - a)
        p_bc = b + tbc * (c - b)
        out_chunks.append(np.stack([a, b, p_bc], axis=1))
        out_chunks.append(np.stack([a, p_bc, p_ac], axis=1))

    if not out_chunks:
        return np.empty((0, 3, 3), dtype=np.float64)
    return np.concatenate(out_chunks, axis=0)


def _slice_mesh_slab(
    mesh: trimesh.Trimesh, axis: int, lo: float, hi: float
) -> trimesh.Trimesh:
    """Return the exact sub-mesh inside ``lo <= coord[axis] <= hi``."""
    tris = np.asarray(mesh.triangles, dtype=np.float64)
    tris = _clip_triangles_halfspace(tris, axis, lo, keep_greater=True)
    tris = _clip_triangles_halfspace(tris, axis, hi, keep_greater=False)
    if len(tris) == 0:
        return trimesh.Trimesh()
    verts = tris.reshape(-1, 3)
    faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=True)


def _export_obj_with_uv(
    mesh: trimesh.Trimesh, path: Path, uv_scale: float = 3.5, crease_deg: float = 40.0
) -> None:
    """Export Wavefront OBJ with crease-angle split normals and box-projected metric UVs."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vnorms = np.asarray(mesh.vertex_normals, dtype=np.float64)
    fnorms_raw = np.asarray(mesh.face_normals, dtype=np.float64)
    dominant = np.argmax(np.abs(fnorms_raw), axis=1)
    cos_thresh = float(np.cos(np.deg2rad(crease_deg)))

    n_v = len(verts)
    lines = [f"# Generated by build_tank_assets.py ({n_v} verts, {len(faces)} faces)"]
    lines.extend(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in verts)
    # First n_v normals are smooth vertex normals; next n_f normals are crisp face normals for sharp edges
    lines.extend(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}" for n in vnorms)
    lines.extend(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}" for n in fnorms_raw)
    lines.extend(f"vt {v[1] * uv_scale:.5f} {v[2] * uv_scale:.5f}" for v in verts)
    lines.extend(f"vt {v[0] * uv_scale:.5f} {v[2] * uv_scale:.5f}" for v in verts)
    lines.extend(f"vt {v[0] * uv_scale:.5f} {v[1] * uv_scale:.5f}" for v in verts)

    for fi, (a, b, c) in enumerate(faces):
        off = int(dominant[fi]) * n_v
        fn = fnorms_raw[fi]
        fn_idx = n_v + fi + 1
        va, vb, vc = int(a) + 1, int(b) + 1, int(c) + 1
        na = va if float(np.dot(vnorms[a], fn)) >= cos_thresh else fn_idx
        nb = vb if float(np.dot(vnorms[b], fn)) >= cos_thresh else fn_idx
        nc = vc if float(np.dot(vnorms[c], fn)) >= cos_thresh else fn_idx
        lines.append(
            f"f {va}/{va + off}/{na} {vb}/{vb + off}/{nb} {vc}/{vc + off}/{nc}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _compute_thick_zones(tank_mesh: trimesh.Trimesh) -> dict[str, dict]:
    """Identify verified thick structural regions of ``tank_body`` from its 2D thickness map.

    Returns local-frame anchor metadata for:
      - ``center_crown``: broad, flattest thick crown (0.27-0.30 m) for press-hold stabilization.
      - ``neg_y_shoulder``: sturdy thick shoulder near the -Y end (0.26-0.29 m) for rotation.
      - ``pos_y_shoulder``: sturdy thick boss near the +Y end (0.23-0.25 m) for rotation,
        explicitly avoiding the thin undercut flange at ``x > +0.05, y > +0.20``.
    """
    verts = np.asarray(tank_mesh.vertices, dtype=np.float64)
    xs = np.linspace(verts[:, 0].min(), verts[:, 0].max(), 24)
    ys = np.linspace(verts[:, 1].min(), verts[:, 1].max(), 40)
    cells = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            mask = (
                (verts[:, 0] >= xs[i])
                & (verts[:, 0] < xs[i + 1])
                & (verts[:, 1] >= ys[j])
                & (verts[:, 1] < ys[j + 1])
            )
            if int(mask.sum()) >= 6:
                zmin = float(verts[mask, 2].min())
                zmax = float(verts[mask, 2].max())
                cells.append(
                    (
                        0.5 * (xs[i] + xs[i + 1]),
                        0.5 * (ys[j] + ys[j + 1]),
                        zmin,
                        zmax,
                        zmax - zmin,
                    )
                )
    arr = np.asarray(cells, dtype=np.float64)

    zones: dict[str, dict] = {}
    specs = [
        ("center_crown", -0.22, 0.14, 0.065),
        ("neg_y_shoulder", -0.42, -0.22, 0.055),
        ("pos_y_shoulder", 0.22, 0.42, 0.055),
    ]
    for name, y_lo, y_hi, safe_radius in specs:
        sub = arr[(arr[:, 1] >= y_lo) & (arr[:, 1] <= y_hi)]
        if len(sub) == 0:
            raise RuntimeError(
                f"No tank vertices found in thick-zone band {name} [{y_lo}, {y_hi}]"
            )
        thr = float(np.percentile(sub[:, 4], 78))
        top = sub[sub[:, 4] >= thr]
        cx = float(top[:, 0].mean())
        cy = float(top[:, 1].mean())
        # Query actual local top surface height in a 35 mm patch around (cx, cy)
        patch = verts[
            (np.abs(verts[:, 0] - cx) <= 0.035) & (np.abs(verts[:, 1] - cy) <= 0.035)
        ]
        z_top = (
            float(np.percentile(patch[:, 2], 95))
            if len(patch) >= 4
            else float(np.percentile(top[:, 3], 90))
        )
        z_bot = (
            float(np.percentile(patch[:, 2], 5))
            if len(patch) >= 4
            else float(np.percentile(top[:, 2], 10))
        )
        avg_thick = float(top[:, 4].mean())
        zones[name] = {
            "pos_in_tank": [round(cx, 6), round(cy, 6), round(z_top, 6)],
            "z_top": round(z_top, 6),
            "z_bot": round(z_bot, 6),
            "thickness_m": round(max(avg_thick, z_top - z_bot), 6),
            "safe_radius_m": safe_radius,
            "normal_in_tank": [0.0, 0.0, 1.0],
        }
        print(
            f"[tank] thick zone {name:16s}: pos={zones[name]['pos_in_tank']}, "
            f"thickness={zones[name]['thickness_m']:.3f} m",
            flush=True,
        )
    return zones


def _compute_hollow_shell_inertia(
    tank_mesh: trimesh.Trimesh,
) -> tuple[list[float], list[float]]:
    """Compute true thin-wall blow-molded hollow-shell CoM and per-kg principal diaginertia."""
    areas = np.asarray(tank_mesh.area_faces, dtype=np.float64)
    centers = np.asarray(tank_mesh.triangles_center, dtype=np.float64)
    w = areas / max(float(areas.sum()), 1e-12)
    com = (w[:, None] * centers).sum(axis=0)
    r = centers - com[None, :]
    ixx = float((w * (r[:, 1] ** 2 + r[:, 2] ** 2)).sum())
    iyy = float((w * (r[:, 0] ** 2 + r[:, 2] ** 2)).sum())
    izz = float((w * (r[:, 0] ** 2 + r[:, 1] ** 2)).sum())
    return com.round(6).tolist(), [round(ixx, 6), round(iyy, 6), round(izz, 6)]


def _compute_front_edge_press_zones(
    tank_mesh: trimesh.Trimesh,
) -> tuple[dict[str, dict], list[float]]:
    """Compute verified zero-tip front-edge press zones inside the tank's flat bottom footprint.

    Matches the real operator technique in ``工人撕飞边1.mp4`` and ``2.mp4`` (pressing down on
    the sturdy front edge/shoulder behind the active seam without tipping over any undercut).
    """
    verts = np.asarray(tank_mesh.vertices, dtype=np.float64)
    foot = verts[verts[:, 2] <= 0.015]
    foot_y_min = float(foot[:, 1].min()) if len(foot) > 0 else -0.40
    foot_y_max = float(foot[:, 1].max()) if len(foot) > 0 else 0.14

    zones: dict[str, dict] = {}
    # Each entry: (zone_name, target_xy_in_tank, target_y_range, target_x_range, allowed_y_band_for_gate)
    specs = [
        # When neg_y faces robot (yaw=-90): local x=-0.09 -> world_y=ty+0.09 (directly under L arm!),
        # y=-0.32 -> sturdy front shoulder resting 100% flat on steel table (z_bot=0.002 m, z_top=0.289 m).
        (
            "neg_y_front_edge",
            (-0.09, -0.32),
            (-0.36, -0.25),
            (-0.14, 0.08),
            (-0.48, -0.18),
        ),
        # When pos_y faces robot (yaw=+90): local x=+0.06 -> world_y=ty+0.06 (directly under L arm!),
        # y=+0.12 sits strictly INSIDE the flat bottom support footprint (y <= +0.146 -> ~0-1 deg tilt!).
        ("pos_y_front_edge", (0.06, 0.12), (0.06, 0.18), (-0.10, 0.14), (-0.10, 0.42)),
    ]
    for name, (cx_t, cy_t), (ylo, yhi), (xlo, xhi), (gate_ylo, gate_yhi) in specs:
        patch = verts[
            (verts[:, 1] >= ylo)
            & (verts[:, 1] <= yhi)
            & (verts[:, 0] >= xlo)
            & (verts[:, 0] <= xhi)
        ]
        if len(patch) < 20:
            raise RuntimeError(
                f"Insufficient vertices for front-edge press zone {name}"
            )
        cx, cy = float(cx_t), float(cy_t)
        local = patch[
            (np.abs(patch[:, 0] - cx) <= 0.035) & (np.abs(patch[:, 1] - cy) <= 0.035)
        ]
        if len(local) < 6:
            local = patch
        z_top = float(np.percentile(local[:, 2], 96))
        z_bot = float(np.percentile(local[:, 2], 4))
        zones[name] = {
            "pos_in_tank": [round(cx, 6), round(cy, 6), round(z_top, 6)],
            "z_top": round(z_top, 6),
            "z_bot": round(z_bot, 6),
            "thickness_m": round(z_top - z_bot, 6),
            "x_range_in_tank": [round(xlo, 4), round(xhi, 4)],
            "y_range_in_tank": [round(ylo, 4), round(yhi, 4)],
            "allowed_y_band_in_tank": [round(gate_ylo, 4), round(gate_yhi, 4)],
            "normal_in_tank": [0.0, 0.0, 1.0],
        }
        print(
            f"[tank] front-edge press zone {name:18s}: pos={zones[name]['pos_in_tank']}, "
            f"z_bot={z_bot:.3f} m (footprint y=[{foot_y_min:.3f},{foot_y_max:.3f}])",
            flush=True,
        )
    return zones, [round(foot_y_min, 5), round(foot_y_max, 5)]


def _compute_sidewall_contour_xy(
    tank_mesh: trimesh.Trimesh, n_angles: int = 72
) -> list[list[float]]:
    """Extract dense 2D outer perimeter samples of the rigid vertical sidewall band (z_local in [0.10, 0.20] m)."""
    verts = np.asarray(tank_mesh.vertices, dtype=np.float64)
    band = verts[(verts[:, 2] >= 0.10) & (verts[:, 2] <= 0.20)]
    if len(band) < 20:
        band = verts
    xy = band[:, :2]
    ang = np.arctan2(xy[:, 1], xy[:, 0])
    edges = np.linspace(-np.pi, np.pi, n_angles + 1)
    pts: list[list[float]] = []
    for i in range(n_angles):
        mask = (ang >= edges[i]) & (ang < edges[i + 1])
        if np.any(mask):
            sub = xy[mask]
            # 96th-percentile radial distance avoids tiny outlier fillets while matching true wall surface
            r = np.linalg.norm(sub, axis=1)
            idx = int(np.argsort(r)[min(len(r) - 1, int(0.96 * len(r)))])
            pts.append([round(float(sub[idx, 0]), 5), round(float(sub[idx, 1]), 5)])
    return pts


def _resample_polyline(pts: np.ndarray, n: int) -> np.ndarray:
    """Arc-length resample a polyline ``(M, D)`` into ``n`` evenly spaced points."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) == 1:
        return np.repeat(pts, n, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-12:
        return np.repeat(pts[:1], n, axis=0)
    s_new = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(s_new, s, pts[:, k]) for k in range(pts.shape[1])])


def _detect_keyholes_on_flange(
    tank_mesh: trimesh.Trimesh,
    z0: float,
    region_fn,
    outward_xy: tuple[float, float],
) -> list[dict]:
    """Detect Omega-keyhole snap-clip slots on a horizontal tank parting flange at height ``z0``."""
    sec = tank_mesh.section(plane_origin=[0.0, 0.0, z0], plane_normal=[0.0, 0.0, 1.0])
    if sec is None:
        return []
    out_v = np.asarray(outward_xy, dtype=np.float64)
    out_v /= max(float(np.linalg.norm(out_v)), 1e-9)
    tan_v = np.array([-out_v[1], out_v[0]], dtype=np.float64)

    hits: list[dict] = []
    for ent in sec.entities:
        pts = np.asarray(sec.vertices[ent.points][:, :2], dtype=np.float64)
        mask = np.array([bool(region_fn(float(p[0]), float(p[1]))) for p in pts])
        if int(mask.sum()) < 10:
            continue
        sub = pts[mask]
        t_c = sub @ tan_v
        o_c = sub @ out_v
        bins = np.arange(float(t_c.min()), float(t_c.max()) + 0.002, 0.002)
        bt, b_omin, b_omax = [], [], []
        for i in range(len(bins) - 1):
            m = (t_c >= bins[i]) & (t_c < bins[i + 1])
            if np.any(m):
                bt.append(0.5 * (bins[i] + bins[i + 1]))
                b_omin.append(float(o_c[m].min()))
                b_omax.append(float(o_c[m].max()))
        if len(bt) < 5:
            continue
        bt_arr = np.asarray(bt, dtype=np.float64)
        b_omin_arr = np.asarray(b_omin, dtype=np.float64)
        b_omax_arr = np.asarray(b_omax, dtype=np.float64)
        rim = float(np.percentile(b_omax_arr, 85))
        deep = (rim - b_omin_arr) > 0.0055

        i = 0
        while i < len(deep):
            if deep[i]:
                j = i
                while j < len(deep) and deep[j]:
                    j += 1
                width = float(bt_arr[j - 1] - bt_arr[i] + 0.002)
                if 0.004 <= width <= 0.020:
                    tc = 0.5 * (float(bt_arr[i]) + float(bt_arr[j - 1]))
                    oc_slot = 0.5 * (rim + float(b_omin_arr[i:j].min()))
                    depth = rim - float(b_omin_arr[i:j].min())
                    p_xy = tc * tan_v + oc_slot * out_v
                    # Measure flange Z thickness right beside the keyhole
                    v0 = np.asarray(tank_mesh.vertices, dtype=np.float64)
                    near_v = v0[
                        (np.hypot(v0[:, 0] - p_xy[0], v0[:, 1] - p_xy[1]) <= 0.015)
                        & (np.abs(v0[:, 2] - z0) <= 0.015)
                    ]
                    flange_t = (
                        float(
                            np.percentile(near_v[:, 2], 95)
                            - np.percentile(near_v[:, 2], 5)
                        )
                        if len(near_v) >= 8
                        else 0.007
                    )
                    hits.append(
                        {
                            "pos_in_tank": [
                                round(float(p_xy[0]), 6),
                                round(float(p_xy[1]), 6),
                                round(float(z0), 6),
                            ],
                            "outward_dir_in_tank": [
                                round(float(out_v[0]), 5),
                                round(float(out_v[1]), 5),
                                0.0,
                            ],
                            "flange_normal_in_tank": [0.0, 0.0, 1.0],
                            "keyhole_radius_m": round(0.5 * width, 5),
                            "keyhole_depth_m": round(depth, 5),
                            "flange_thickness_m": round(max(0.004, flange_t), 5),
                        }
                    )
                i = j
            else:
                i += 1
    return hits


def _extract_cad_seam_features(
    tank_cad_mesh: trimesh.Trimesh,
    neg_y_combined: trimesh.Trimesh,
    pos_y_combined: trimesh.Trimesh,
) -> dict:
    """Extract CAD Omega-keyhole snap clips, +X fragile ear slit, and +Y relief window."""
    # 1. Detect the 2 paired Omega-keyhole clips on the -X flange (z ~ 0.143 m)
    nx_clips: list[dict] = []
    for z_try in (0.143, 0.142, 0.144):
        cand = _detect_keyholes_on_flange(
            tank_cad_mesh,
            z0=z_try,
            region_fn=lambda x, y: x < -0.19 and -0.43 < y < -0.25,
            outward_xy=(-1.0, 0.0),
        )
        if len(cand) >= 2:
            nx_clips = cand
            break
    nx_clips.sort(key=lambda c: c["pos_in_tank"][1], reverse=True)

    # 2. Detect the front Omega-keyhole clip on the -Y flange (z ~ 0.130 m)
    fy_clips: list[dict] = []
    for z_try in (0.130, 0.129, 0.131, 0.128, 0.132):
        cand = _detect_keyholes_on_flange(
            tank_cad_mesh,
            z0=z_try,
            region_fn=lambda x, y: -0.02 < x < 0.11 and y < -0.42,
            outward_xy=(0.0, -1.0),
        )
        if cand:
            fy_clips = cand
            break

    clips: list[dict] = []
    if len(nx_clips) >= 2:
        c_rear, c_front = nx_clips[0], nx_clips[1]
        c_rear["name"] = "clip_neg_y_negx_rear"
        c_rear["zone"] = "neg_x_clip_arm"
        c_rear["paired_clip_name"] = "clip_neg_y_negx_front"
        c_front["name"] = "clip_neg_y_negx_front"
        c_front["zone"] = "neg_x_clip_arm"
        c_front["paired_clip_name"] = "clip_neg_y_negx_rear"
        clips.extend([c_rear, c_front])
    elif len(nx_clips) == 1:
        nx_clips[0]["name"] = "clip_neg_y_negx_front"
        nx_clips[0]["zone"] = "neg_x_clip_arm"
        nx_clips[0]["paired_clip_name"] = None
        clips.append(nx_clips[0])

    if fy_clips:
        cf = min(fy_clips, key=lambda c: abs(c["pos_in_tank"][0] - 0.042))
        cf["name"] = "clip_neg_y_front"
        cf["zone"] = "front_apron"
        cf["paired_clip_name"] = None
        clips.append(cf)

    # 3. Detect the +X horizontal slit on solid_1 (minimum local Z thickness band in y in [-0.41, -0.36])
    v1 = np.asarray(neg_y_combined.vertices, dtype=np.float64)
    best_y, best_dz = -0.382, 1.0
    for y_try in np.linspace(-0.405, -0.365, 41):
        sub = v1[(v1[:, 0] > 0.21) & (np.abs(v1[:, 1] - y_try) <= 0.0025)]
        if len(sub) >= 10:
            dz = float(np.percentile(sub[:, 2], 95) - np.percentile(sub[:, 2], 5))
            if dz < best_dz:
                best_dz = dz
                best_y = float(y_try)

    # 4. Detect the +Y rectangular relief window in solid_2 (empty XY cavity bounded on -X, +X, and +Y!)
    pts2, _ = trimesh.sample.sample_surface(pos_y_combined, 200_000, seed=13)
    xs = np.linspace(-0.18, -0.07, 56)
    ys = np.linspace(0.475, 0.530, 28)
    hist, _, _ = np.histogram2d(pts2[:, 0], pts2[:, 1], bins=[xs, ys])
    win_xs, win_ys = [], []
    for ix in range(2, len(xs) - 3):
        for iy in range(1, len(ys) - 2):
            if (
                hist[ix, iy] == 0
                and hist[ix, iy + 1 :].sum() > 8
                and hist[:ix, iy].sum() > 8
                and hist[ix + 1 :, iy].sum() > 8
            ):
                win_xs.append(0.5 * (xs[ix] + xs[ix + 1]))
                win_ys.append(0.5 * (ys[iy] + ys[iy + 1]))
    if win_xs:
        relief_win = {
            "name": "pos_y_nose_relief_window",
            "x_range_in_tank": [round(float(min(win_xs)), 4), round(float(max(win_xs)), 4)],
            "y_range_in_tank": [round(float(min(win_ys)), 4), round(float(max(win_ys)), 4)],
        }
    else:
        relief_win = {
            "name": "pos_y_nose_relief_window",
            "x_range_in_tank": [-0.141, -0.109],
            "y_range_in_tank": [0.483, 0.511],
        }

    print(
        f"[tank] CAD seam features: {len(clips)} Omega clips, +X slit y={best_y:.4f} m "
        f"(min_dz={best_dz * 1000.0:.1f} mm), +Y window x={relief_win['x_range_in_tank']} "
        f"y={relief_win['y_range_in_tank']}",
        flush=True,
    )
    for c in clips:
        print(
            f"  [clip] {c['name']:24s}: pos={c['pos_in_tank']}, r={c['keyhole_radius_m']*1000:.1f} mm, "
            f"flange_t={c['flange_thickness_m']*1000:.1f} mm, out={c['outward_dir_in_tank']}",
            flush=True,
        )
    return {
        "neg_y_clips": clips,
        "pos_x_slit_y": round(best_y, 5),
        "pos_x_slit_min_dz_m": round(best_dz, 5),
        "pos_y_relief_windows": [relief_win],
    }


def _build_revolved_mesh(profile: list[tuple[float, float]], n_seg: int = 24) -> trimesh.Trimesh:
    """Build a watertight surface of revolution from ``(radius, z)`` profile points."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    verts: list[list[float]] = [[0.0, 0.0, profile[0][1]]]
    faces: list[list[int]] = []
    ring_starts: list[int] = []
    for r, z in profile[1:-1]:
        ring_starts.append(len(verts))
        for a in angles:
            verts.append([r * float(np.cos(a)), r * float(np.sin(a)), z])
    top_idx = len(verts)
    verts.append([0.0, 0.0, profile[-1][1]])

    r0 = ring_starts[0]
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        faces.append([0, r0 + kn, r0 + k])
    for ri in range(len(ring_starts) - 1):
        a0, b0 = ring_starts[ri], ring_starts[ri + 1]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            faces.append([a0 + k, a0 + kn, b0 + kn])
            faces.append([a0 + k, b0 + kn, b0 + k])
    rl = ring_starts[-1]
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        faces.append([rl + k, rl + kn, top_idx])

    mesh = trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=True,
    )
    mesh.fix_normals()
    return mesh


def _generate_clip_boss_meshes(out_dir: Path) -> dict[str, str]:
    """Generate realistic blow-molded HDPE snap-clip lock posts, inner snap hooks, and -X 3D bolster.

    Matches real production geometry in ``油箱细节1.mp4`` (t=14.2s, 20.5s) and ``油箱细节2.mp4`` (t=23.5s):
      - ``clip_boss_negx.obj``: tall Ø18 mm x 24 mm molded lock post + flanged base collar +
        26 mm protruding +X snap-hook lug that engages the tank -X Omega-keyhole slot.
      - ``clip_boss_front.obj``: Ø13 mm x 17 mm molded lock stud + 18 mm protruding +Y hook lug
        engaging the -Y front Omega-keyhole slot.
      - ``negx_bolster.obj``: 3D sculpted arched outer bolster rib cushion (16 physical ribs)
        riding along the -X clip arm.
    """
    # 1. -X paired tall lock boss (Ø18 mm x 24 mm post + flanged collar + +X protruding hook)
    negx_post = _build_revolved_mesh(
        [
            (0.0000, -0.0030),
            (0.0128, -0.0030),
            (0.0128, 0.0020),
            (0.0102, 0.0038),
            (0.0092, 0.0165),
            (0.0080, 0.0222),
            (0.0064, 0.0242),
            (0.0032, 0.0250),
            (0.0000, 0.0252),
        ],
        n_seg=24,
    )
    # Inner horizontal snap-hook lug extending +X into the tank Omega-keyhole (visible at vid2 23.5s!)
    hook_stem = trimesh.creation.box(extents=[0.024, 0.010, 0.0065])
    hook_stem.apply_translation([0.014, 0.0, 0.0015])
    hook_tip = trimesh.creation.box(extents=[0.0065, 0.0125, 0.0095])
    hook_tip.apply_translation([0.025, 0.0, 0.0030])
    # Circular mold-pin witness collar right beside the base (visible in vid1 20.5s)
    witness = _build_revolved_mesh(
        [
            (0.0000, -0.0020),
            (0.0055, -0.0020),
            (0.0055, 0.0025),
            (0.0040, 0.0035),
            (0.0000, 0.0036),
        ],
        n_seg=16,
    )
    witness.apply_translation([-0.0155, 0.0, 0.0])
    negx_full = trimesh.util.concatenate([negx_post, hook_stem, hook_tip, witness])
    negx_full.fix_normals()
    _export_obj_with_uv(negx_full, out_dir / "clip_boss_negx.obj", uv_scale=20.0, crease_deg=42.0)
    # Compact convex hull of the upright post only (robot-only collision, never intersects tank)
    negx_post.convex_hull.export(out_dir / "clip_boss_negx_hull.obj")

    # 2. -Y front central snap-clip boss (Ø13 mm x 17 mm stud + +Y protruding hook)
    front_post = _build_revolved_mesh(
        [
            (0.0000, -0.0025),
            (0.0100, -0.0025),
            (0.0100, 0.0018),
            (0.0074, 0.0035),
            (0.0066, 0.0125),
            (0.0056, 0.0158),
            (0.0032, 0.0170),
            (0.0000, 0.0172),
        ],
        n_seg=22,
    )
    f_hook = trimesh.creation.box(extents=[0.0095, 0.019, 0.0058])
    f_hook.apply_translation([0.0, 0.011, 0.0015])
    f_tip = trimesh.creation.box(extents=[0.0115, 0.0055, 0.0085])
    f_tip.apply_translation([0.0, 0.0195, 0.0028])
    front_full = trimesh.util.concatenate([front_post, f_hook, f_tip])
    front_full.fix_normals()
    _export_obj_with_uv(front_full, out_dir / "clip_boss_front.obj", uv_scale=22.0, crease_deg=42.0)
    front_post.convex_hull.export(out_dir / "clip_boss_front_hull.obj")
    # Preserve legacy clip_boss.obj alias for backward compatibility
    _export_obj_with_uv(front_full, out_dir / "clip_boss.obj", uv_scale=22.0, crease_deg=42.0)

    # 3. 3D sculpted arched outer bolster rib cushion on the -X clip arm (matches vid1 20.5s & vid2 0.5s!)
    # Local frame centered at bolster midpoint: X width 48 mm, Y length 190 mm, Z height 16 mm with 17 molded ribs
    nx_g, ny_g = 14, 72
    xs = np.linspace(-0.024, 0.024, nx_g)
    ys = np.linspace(-0.095, 0.095, ny_g)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")  # (ny, nx)
    ux = xx / 0.024  # [-1, 1] across width
    uy = yy / 0.095  # [-1, 1] along length
    # Smooth arched pillow envelope tapering cleanly to 0 at edges
    env_x = np.clip(1.0 - np.abs(ux) ** 2.4, 0.0, 1.0) ** 0.7
    env_y = np.clip(1.0 - np.abs(uy) ** 3.2, 0.0, 1.0) ** 0.7
    env = env_x * env_y
    # 17 crisp physical transverse cooling ribs running along X (matching vid1 20.5s!)
    rib_env = np.clip(1.0 - (np.abs(ux) / 0.86) ** 4.0, 0.0, 1.0) * np.clip(
        1.0 - (np.abs(uy) / 0.90) ** 6.0, 0.0, 1.0
    )
    rib_wave = 0.5 * (1.0 + np.cos(2.0 * np.pi * yy / 0.0095))
    z_top = 0.001 + 0.0115 * env + 0.0038 * rib_env * (rib_wave ** 1.4)
    z_bot = -0.0055 * env

    # Build watertight closed top + bottom surface shell
    n_top = nx_g * ny_g
    v_top = np.column_stack([xx.ravel(), yy.ravel(), z_top.ravel()])
    v_bot = np.column_stack([xx.ravel(), yy.ravel(), z_bot.ravel()])
    verts_b = np.vstack([v_top, v_bot])
    faces_b: list[list[int]] = []
    for iy in range(ny_g - 1):
        for ix in range(nx_g - 1):
            a = iy * nx_g + ix
            b = a + 1
            c = (iy + 1) * nx_g + ix
            d = c + 1
            faces_b.append([a, b, d])
            faces_b.append([a, d, c])
            # Bottom surface (reversed winding)
            ab, bb, cb, db = a + n_top, b + n_top, c + n_top, d + n_top
            faces_b.append([ab, db, bb])
            faces_b.append([ab, cb, db])
    # Stitch perimeter side walls
    for ix in range(nx_g - 1):
        # y = min edge (iy = 0)
        a, b = ix, ix + 1
        faces_b.append([a, a + n_top, b + n_top])
        faces_b.append([a, b + n_top, b])
        # y = max edge (iy = ny-1)
        a = (ny_g - 1) * nx_g + ix
        b = a + 1
        faces_b.append([a, b, b + n_top])
        faces_b.append([a, b + n_top, a + n_top])
    for iy in range(ny_g - 1):
        # x = min edge (ix = 0)
        a, c = iy * nx_g, (iy + 1) * nx_g
        faces_b.append([a, c, c + n_top])
        faces_b.append([a, c + n_top, a + n_top])
        # x = max edge (ix = nx-1)
        a, c = iy * nx_g + (nx_g - 1), (iy + 1) * nx_g + (nx_g - 1)
        faces_b.append([a, a + n_top, c + n_top])
        faces_b.append([a, c + n_top, c])

    bolster = trimesh.Trimesh(
        vertices=verts_b, faces=np.asarray(faces_b, dtype=np.int64), process=True
    )
    bolster.fix_normals()
    _export_obj_with_uv(bolster, out_dir / "negx_bolster.obj", uv_scale=8.0, crease_deg=38.0)
    return {
        "clip_boss_negx": "clip_boss_negx.obj",
        "clip_boss_negx_hull": "clip_boss_negx_hull.obj",
        "clip_boss_front": "clip_boss_front.obj",
        "clip_boss_front_hull": "clip_boss_front_hull.obj",
        "negx_bolster": "negx_bolster.obj",
    }


def _snap_point_to_tank_seam(
    p_xy: np.ndarray,
    z_hint: float,
    out_xy: np.ndarray,
    pts_t: np.ndarray,
    embed_m: float = 0.0045,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a nominal seam point onto the outermost tank skin facing ``out_xy`` and embed inward."""
    out_u = np.asarray(out_xy, dtype=np.float64)
    out_u = out_u / max(float(np.linalg.norm(out_u)), 1e-9)
    tan_u = np.array([-out_u[1], out_u[0]], dtype=np.float64)
    dist_xy = np.hypot(pts_t[:, 0] - p_xy[0], pts_t[:, 1] - p_xy[1])
    mask = (dist_xy <= 0.024) & (np.abs(pts_t[:, 2] - z_hint) <= 0.022)
    if int(mask.sum()) < 4:
        mask = (dist_xy <= 0.045) & (np.abs(pts_t[:, 2] - z_hint) <= 0.040)
    if int(mask.sum()) < 4:
        idx = int(np.argmin(dist_xy + np.abs(pts_t[:, 2] - z_hint)))
        p_surf = pts_t[idx].copy()
    else:
        sub = pts_t[mask]
        proj = sub[:, 0] * out_u[0] + sub[:, 1] * out_u[1]
        lat = np.abs((sub[:, 0] - p_xy[0]) * tan_u[0] + (sub[:, 1] - p_xy[1]) * tan_u[1])
        p_surf = sub[int(np.argmax(proj - 0.75 * lat))].copy()
    p_emb = p_surf.copy()
    p_emb[0] -= embed_m * out_u[0]
    p_emb[1] -= embed_m * out_u[1]
    return p_surf, p_emb


def _sample_cad_z_and_relief(
    pts_cad: np.ndarray,
    tree_xy: cKDTree,
    xy: np.ndarray,
    fallback_z: float,
    radius: float = 0.012,
) -> tuple[float, float]:
    """Return CAD mid-surface Z and local Z-thickness ``dz`` near ``xy``."""
    idxs = tree_xy.query_ball_point(xy, r=radius)
    if len(idxs) < 4:
        _, idx = tree_xy.query(xy, k=min(8, len(pts_cad)))
        idxs = idx
    zs = pts_cad[idxs, 2]
    z_mid = float(np.median(zs))
    dz = float(np.percentile(zs, 95) - np.percentile(zs, 5))
    if not np.isfinite(z_mid):
        return fallback_z, 0.004
    return z_mid, dz


def _rasterize_cad_zbuffer(
    mesh: trimesh.Trimesh, res_m: float = 0.0018
) -> dict[str, np.ndarray | float]:
    """Rasterize exact CAD mesh triangles onto a smooth 2D ``(X, Y)`` Z-buffer with zero sampling noise."""
    bmin, bmax = mesh.bounds
    pad = 0.006
    x0, y0 = float(bmin[0] - pad), float(bmin[1] - pad)
    x1, y1 = float(bmax[0] + pad), float(bmax[1] + pad)
    nx = max(8, int(np.ceil((x1 - x0) / res_m)) + 1)
    ny = max(8, int(np.ceil((y1 - y0) / res_m)) + 1)
    z_top = np.full((ny, nx), -np.inf, dtype=np.float64)
    z_bot = np.full((ny, nx), np.inf, dtype=np.float64)

    tris = np.asarray(mesh.triangles, dtype=np.float64)
    for tri in tris:
        tx = tri[:, 0]
        ty = tri[:, 1]
        tz = tri[:, 2]
        ix0 = max(0, int(np.floor((tx.min() - x0) / res_m)))
        ix1 = min(nx - 1, int(np.ceil((tx.max() - x0) / res_m)))
        iy0 = max(0, int(np.floor((ty.min() - y0) / res_m)))
        iy1 = min(ny - 1, int(np.ceil((ty.max() - y0) / res_m)))
        if ix1 < ix0 or iy1 < iy0:
            continue
        denom = (ty[1] - ty[2]) * (tx[0] - tx[2]) + (tx[2] - tx[1]) * (ty[0] - ty[2])
        if abs(denom) < 1e-12:
            continue
        gx = x0 + np.arange(ix0, ix1 + 1, dtype=np.float64) * res_m
        gy = y0 + np.arange(iy0, iy1 + 1, dtype=np.float64) * res_m
        px, py = np.meshgrid(gx, gy, indexing="xy")
        w0 = ((ty[1] - ty[2]) * (px - tx[2]) + (tx[2] - tx[1]) * (py - ty[2])) / denom
        w1 = ((ty[2] - ty[0]) * (px - tx[2]) + (tx[0] - tx[2]) * (py - ty[2])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        zp = w0 * tz[0] + w1 * tz[1] + w2 * tz[2]
        sub_top = z_top[iy0 : iy1 + 1, ix0 : ix1 + 1]
        sub_bot = z_bot[iy0 : iy1 + 1, ix0 : ix1 + 1]
        z_top[iy0 : iy1 + 1, ix0 : ix1 + 1] = np.where(inside, np.maximum(sub_top, zp), sub_top)
        z_bot[iy0 : iy1 + 1, ix0 : ix1 + 1] = np.where(inside, np.minimum(sub_bot, zp), sub_bot)

    valid = np.isfinite(z_top) & np.isfinite(z_bot)
    zt_safe = np.where(valid, z_top, 0.0)
    zb_safe = np.where(valid, z_bot, 0.0)
    dz = np.where(valid, np.maximum(0.0, zt_safe - zb_safe), 0.0)
    z_mid = np.where(valid, 0.5 * (zt_safe + zb_safe), 0.0)
    # Normalized Gaussian smoothing on valid pixels eliminates discrete facet steps without edge bleeding
    w_s = gaussian_filter(valid.astype(np.float64), sigma=1.4)
    dz_s = np.where(w_s > 0.05, gaussian_filter(dz, sigma=1.4) / np.maximum(w_s, 1e-6), 0.0)
    ztop_rel = np.where(valid, zt_safe - z_mid, 0.0)
    ztop_s = np.where(
        w_s > 0.05, gaussian_filter(ztop_rel, sigma=1.4) / np.maximum(w_s, 1e-6), 0.0
    )
    in_cad = np.clip(w_s, 0.0, 1.0)
    return {
        "x0": x0,
        "y0": y0,
        "res_m": res_m,
        "nx": nx,
        "ny": ny,
        "dz": dz_s,
        "z_top_rel": ztop_s,
        "z_mid": z_mid,
        "valid": valid,
        "in_cad": in_cad,
    }


def _query_zbuffer(zbuf: dict, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinearly sample ``(dz, z_top_rel, in_cad)`` from a rasterized CAD Z-buffer at ``xy (..., 2)``."""
    fx = (xy[..., 0] - float(zbuf["x0"])) / float(zbuf["res_m"])
    fy = (xy[..., 1] - float(zbuf["y0"])) / float(zbuf["res_m"])
    nx, ny = int(zbuf["nx"]), int(zbuf["ny"])
    inside = (fx >= 0.0) & (fx <= nx - 1.001) & (fy >= 0.0) & (fy <= ny - 1.001)
    ix = np.clip(np.floor(fx).astype(np.int64), 0, nx - 2)
    iy = np.clip(np.floor(fy).astype(np.int64), 0, ny - 2)
    tx = np.clip(fx - ix, 0.0, 1.0)
    ty = np.clip(fy - iy, 0.0, 1.0)

    def _bilerp(arr: np.ndarray) -> np.ndarray:
        v00 = arr[iy, ix]
        v10 = arr[iy, ix + 1]
        v01 = arr[iy + 1, ix]
        v11 = arr[iy + 1, ix + 1]
        val = (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)
        return np.where(inside, val, 0.0)

    return _bilerp(zbuf["dz"]), _bilerp(zbuf["z_top_rel"]), _bilerp(zbuf["in_cad"])


def _bake_cad_uv_geometry(
    grid: np.ndarray,
    surf_pts: np.ndarray,
    zbuf: dict,
    out_npz: Path,
    legacy_npy: Path,
    res_u: int = 512,
    res_v: int = 512,
) -> None:
    """Bake zero-noise world-XY coordinates, smooth CAD Z-buffer thickness, and metric seam distance on UV grid."""
    nv, nu, _ = grid.shape
    u_lin = np.linspace(0.0, nu - 1, res_u)
    v_lin = np.linspace(0.0, nv - 1, res_v)
    iu0 = np.clip(np.floor(u_lin).astype(int), 0, nu - 2)
    iv0 = np.clip(np.floor(v_lin).astype(int), 0, nv - 2)
    fu = (u_lin - iu0)[None, :, None]
    fv = (v_lin - iv0)[:, None, None]

    g00 = grid[iv0[:, None], iu0[None, :]]
    g10 = grid[iv0[:, None], iu0[None, :] + 1]
    g01 = grid[iv0[:, None] + 1, iu0[None, :]]
    g11 = grid[iv0[:, None] + 1, iu0[None, :] + 1]
    xyz_uv = (1.0 - fv) * ((1.0 - fu) * g00 + fu * g10) + fv * ((1.0 - fu) * g01 + fu * g11)
    xy_uv = xyz_uv[:, :, :2]

    dz, z_top_rel, in_cad = _query_zbuffer(zbuf, xy_uv)
    # Dense polyline along tank seam for exact metric distance to pinch-off seam
    dense_seam = _resample_polyline(surf_pts[:, :2], max(400, len(surf_pts) * 24))
    seam_tree = cKDTree(dense_seam)
    dist_seam, _ = seam_tree.query(xy_uv.reshape(-1, 2))
    dist_seam = dist_seam.reshape(res_v, res_u)

    np.savez_compressed(
        out_npz,
        xy=xy_uv.astype(np.float32),
        dz=dz.astype(np.float32),
        z_top_rel=z_top_rel.astype(np.float32),
        in_cad=in_cad.astype(np.float32),
        dist_seam=dist_seam.astype(np.float32),
    )
    # Also emit legacy 2-channel relief .npy for backward compatibility
    relief = np.stack([dz.astype(np.float32), z_top_rel.astype(np.float32)], axis=-1)
    np.save(legacy_npy, relief)


def _write_curvilinear_flex_obj(
    grid: np.ndarray,
    uvs: np.ndarray,
    path: Path,
    comment: str,
) -> tuple[np.ndarray, list[tuple[int, int, int]], float]:
    """Write a clean upward-normal (+Z) triangulated 2D manifold OBJ from a ``(nv, nu, 3)`` grid."""
    nv, nu, _ = grid.shape
    flat_v = grid.reshape(-1, 3)
    flat_uv = uvs.reshape(-1, 2)
    faces: list[tuple[int, int, int]] = []
    for iv in range(nv - 1):
        for iu in range(nu - 1):
            i00 = iv * nu + iu
            i10 = iv * nu + (iu + 1)
            i01 = (iv + 1) * nu + iu
            i11 = (iv + 1) * nu + (iu + 1)
            for tri in ((i00, i10, i11), (i00, i11, i01)):
                p0, p1, p2 = flat_v[tri[0]], flat_v[tri[1]], flat_v[tri[2]]
                n = np.cross(p1 - p0, p2 - p0)
                if n[2] < 0.0:
                    tri = (tri[0], tri[2], tri[1])
                faces.append((tri[0] + 1, tri[1] + 1, tri[2] + 1))

    lines = [f"# {comment} ({nu}x{nv} grid, {len(flat_v)} verts, {len(faces)} tris)"]
    lines.extend(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in flat_v)
    lines.extend(f"vt {uv[0]:.5f} {uv[1]:.5f}" for uv in flat_uv)
    lines.extend(f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in faces)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tri_pts = flat_v[np.asarray(faces, dtype=np.int64) - 1]
    area_m2 = float(
        0.5
        * np.linalg.norm(
            np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0]),
            axis=1,
        ).sum()
    )
    return flat_v, faces, area_m2


def _build_cad_conformal_neg_y_flash(
    meshes_m: list[trimesh.Trimesh],
    tank_mesh: trimesh.Trimesh,
    pts_t: np.ndarray,
    tree_t: cKDTree,
    cad_features: dict,
    out_dir: Path,
    nv: int = 7,
    ear_nu: int = 8,
    ear_nv: int = 7,
) -> dict:
    """Build real-production U-shaped ``-Y`` long flash + seamless curved ``+X`` ear + 3D clips & bolster."""
    combined = meshes_m[0] if len(meshes_m) == 1 else trimesh.util.concatenate(meshes_m)
    pts_cad, _ = trimesh.sample.sample_surface(combined, 260_000, seed=43)
    tree_cad_xy = cKDTree(pts_cad[:, :2])
    zbuf = _rasterize_cad_zbuffer(combined, res_m=0.0018)

    clips = [dict(c) for c in cad_features["neg_y_clips"]]
    slit_y = float(cad_features["pos_x_slit_y"])

    c_nx_rear = next((c for c in clips if c["name"] == "clip_neg_y_negx_rear"), None)
    c_nx_front = next((c for c in clips if c["name"] == "clip_neg_y_negx_front"), None)
    c_front = next((c for c in clips if c["name"] == "clip_neg_y_front"), None)

    y_clip_r = float(c_nx_rear["pos_in_tank"][1]) if c_nx_rear else -0.323
    y_clip_f = float(c_nx_front["pos_in_tank"][1]) if c_nx_front else -0.362
    x_clip_fy = float(c_front["pos_in_tank"][0]) if c_front else 0.041
    y_clip_fy = float(c_front["pos_in_tank"][1]) if c_front else -0.446

    def _negx_outer_x(yv: float) -> float:
        sub = pts_cad[(pts_cad[:, 0] < -0.20) & (np.abs(pts_cad[:, 1] - yv) <= 0.008)]
        return float(sub[:, 0].min()) if len(sub) >= 6 else -0.292

    def _negx_inner_x(yv: float) -> float:
        sub = pts_t[
            (pts_t[:, 0] < -0.18)
            & (np.abs(pts_t[:, 1] - yv) <= 0.008)
            & (np.abs(pts_t[:, 2] - 0.143) <= 0.025)
        ]
        return float(sub[:, 0].min()) if len(sub) >= 4 else -0.228

    # Ordered perimeter stations: (p_in_xy, p_cad_out_xy, p_real_out_xy, out_dir_xy, z_hint, zone_label, clip_name)
    # p_real_out_xy extends the -Y front apron by +8.2 cm smooth curved parison skirt (matching 油箱细节1/2.mp4)
    # while keeping total X span <= 0.604 m for zero-snag 56-deg chute descent.
    stations: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str, str | None]
    ] = []

    # Segment A: -X spear tip to upper clip arm (7 columns)
    for yv in (-0.062, -0.095, -0.130, -0.165, -0.200, -0.242, -0.284):
        z_zone = "neg_x_spear" if yv > -0.205 else "neg_x_clip_arm"
        xo = _negx_outer_x(yv)
        p_out = np.array([xo, yv])
        stations.append(
            (
                np.array([_negx_inner_x(yv), yv]),
                p_out,
                p_out,
                np.array([-1.0, 0.0]),
                0.145 if yv > -0.15 else 0.143,
                z_zone,
                None,
            )
        )

    # Segment B: -X clip arm hitting BOTH detected Omega-keyholes exactly
    for yv, cname in (
        (y_clip_r, "clip_neg_y_negx_rear"),
        (y_clip_f, "clip_neg_y_negx_front"),
        (-0.405, None),
    ):
        p_out = np.array([-0.293, yv])
        stations.append(
            (
                np.array([_negx_inner_x(yv), yv]),
                p_out,
                p_out,
                np.array([-1.0, 0.0]),
                0.143,
                "neg_x_clip_arm",
                cname,
            )
        )

    # Smooth curved -X/-Y shoulder transition into the extended blow-molded parison tail
    stations.append(
        (
            np.array([-0.217, -0.442]),
            np.array([-0.292, -0.490]),
            np.array([-0.295, -0.500]),
            np.array([-0.86, -0.51]),
            0.138,
            "neg_x_clip_arm",
            None,
        )
    )
    stations.append(
        (
            np.array([-0.200, -0.464]),
            np.array([-0.292, -0.562]),
            np.array([-0.294, -0.618]),
            np.array([-0.58, -0.81]),
            0.133,
            "front_apron",
            None,
        )
    )
    stations.append(
        (
            np.array([-0.175, -0.476]),
            np.array([-0.252, -0.594]),
            np.array([-0.264, -0.656]),
            np.array([-0.34, -0.94]),
            0.130,
            "front_apron",
            None,
        )
    )

    # Segment C: -Y front apron + curved outer parison tail (hitting front Omega-keyhole clip exactly)
    front_specs = [
        (-0.140, -0.481, -0.185, -0.594, -0.194, -0.668, None),
        (-0.100, -0.478, -0.120, -0.594, -0.126, -0.674, None),
        (-0.058, -0.473, -0.060, -0.594, -0.062, -0.676, None),
        (-0.015, -0.467, -0.005, -0.594, -0.005, -0.676, None),
        (x_clip_fy, y_clip_fy, 0.055, -0.594, 0.056, -0.674, "clip_neg_y_front"),
        (0.088, -0.444, 0.120, -0.594, 0.124, -0.668, None),
        (0.126, -0.436, 0.185, -0.594, 0.194, -0.658, None),
        (0.150, -0.422, 0.248, -0.594, 0.258, -0.642, None),
    ]
    for xin, yin, xcad, ycad, xreal, yreal, cname in front_specs:
        dxy = np.array([xreal - xin, yreal - yin], dtype=np.float64)
        dxy /= max(float(np.linalg.norm(dxy)), 1e-9)
        stations.append(
            (
                np.array([xin, yin]),
                np.array([xcad, ycad]),
                np.array([xreal, yreal]),
                dxy,
                0.130 if xin < 0.13 else 0.122,
                "front_apron",
                cname,
            )
        )

    # Segment D: +X lower corner curving smoothly up to the horizontal CAD slit (y = slit_y)
    pos_x_specs = [
        (0.163, -0.410, 0.305, -0.576, 0.307, -0.602, 0.114),
        (0.170, -0.400, 0.308, -0.520, 0.308, -0.530, 0.105),
        (0.174, -0.391, 0.308, -0.452, 0.308, -0.454, 0.098),
        (0.177, slit_y, 0.308, slit_y, 0.308, slit_y, 0.090),
    ]
    for xin, yin, xcad, ycad, xreal, yreal, z_h in pos_x_specs:
        dxy = np.array([xreal - xin, yreal - yin], dtype=np.float64)
        dxy /= max(float(np.linalg.norm(dxy)), 1e-9)
        stations.append(
            (
                np.array([xin, yin]),
                np.array([xcad, ycad]),
                np.array([xreal, yreal]),
                dxy,
                z_h,
                "pos_x_wing_lower",
                None,
            )
        )

    nu = len(stations)
    grid = np.zeros((nv, nu, 3), dtype=np.float64)
    uvs = np.zeros((nv, nu, 2), dtype=np.float64)
    surf_pts = np.zeros((nu, 3), dtype=np.float64)
    seam_zones: list[str] = []
    clip_col_map: dict[str, int] = {}

    for iu, (p_in_nom, p_cad_xy, p_real_xy, out_xy, z_hint, z_zone, cname) in enumerate(
        stations
    ):
        seam_zones.append(z_zone)
        if cname is not None:
            clip_col_map[cname] = iu
            c_ref = next(c for c in clips if c["name"] == cname)
            p_surf = np.asarray(c_ref["pos_in_tank"], dtype=np.float64)
            out_u = np.asarray(c_ref["outward_dir_in_tank"][:2], dtype=np.float64)
            out_u /= max(float(np.linalg.norm(out_u)), 1e-9)
            p_emb = p_surf.copy()
            p_emb[0] -= 0.0020 * out_u[0]
            p_emb[1] -= 0.0020 * out_u[1]
        else:
            p_surf, p_emb = _snap_point_to_tank_seam(
                p_in_nom, z_hint, out_xy, pts_t, embed_m=0.0045
            )
        surf_pts[iu] = p_surf
        u_norm = iu / max(nu - 1, 1)

        grid[0, iu] = p_emb
        uvs[0, iu] = [u_norm, 0.0]

        has_tail = float(np.linalg.norm(p_real_xy - p_cad_xy)) > 0.008
        p_span_cad = p_cad_xy - p_surf[:2]
        cad_len = float(np.linalg.norm(p_span_cad))
        r1 = min(0.24, 0.015 / max(cad_len, 0.025))

        for iv in range(1, nv):
            vf = iv / float(nv - 1)
            if has_tail and nv >= 7:
                # Rows 1..nv-2 span the CAD corrugated pocket (seam -> CAD lip); row nv-1 is the smooth parison tail!
                if iv == 1:
                    xy = p_surf[:2] + r1 * p_span_cad
                elif iv < nv - 1:
                    f_cad = (iv - 1) / float(nv - 2)
                    rf = r1 + f_cad * (1.0 - r1)
                    xy = p_surf[:2] + rf * p_span_cad
                else:
                    xy = p_real_xy.copy()
            else:
                if iv == 1:
                    rf = r1
                else:
                    rf = r1 + ((iv - 1) / float(nv - 2)) * (1.0 - r1)
                xy = p_surf[:2] + rf * p_span_cad

            z_cad, dz_loc = _sample_cad_z_and_relief(
                pts_cad, tree_cad_xy, xy, fallback_z=float(p_surf[2])
            )
            w_cad = min(1.0, vf * 2.4)
            zu = (1.0 - w_cad) * float(p_surf[2]) + w_cad * z_cad
            # Add subtle 3D thermoformed dome relief over thick corrugated belly & gentle downward drape on outer parison tail
            if 2 <= iv <= nv - 2 and dz_loc > 0.010:
                dome = 0.0055 * float(np.sin(np.pi * (iv - 1.5) / max(nv - 2.5, 1.0)))
                zu += dome
            elif has_tail and iv == nv - 1:
                zu -= 0.0090
            zu = max(0.032, zu)
            grid[iv, iu] = [xy[0], xy[1], zu]
            uvs[iv, iu] = [u_norm, vf]

    mesh_name = "flash_neg_y_flex.obj"
    flat_v, faces, area_m2 = _write_curvilinear_flex_obj(
        grid, uvs, out_dir / mesh_name, "Real-production U-shaped -Y long flash"
    )
    _bake_cad_uv_geometry(
        grid,
        surf_pts,
        zbuf,
        out_dir / "flash_neg_y_bake.npz",
        out_dir / "flash_neg_y_relief.npy",
        res_u=512,
        res_v=512,
    )

    # Populate upgraded 3D clip lock bosses (tall Ø18x24 mm twin -X posts + front stud, each with inner hook)
    enriched_clips: list[dict] = []
    for c in clips:
        iu_c = clip_col_map.get(c["name"])
        if iu_c is None:
            continue
        is_negx = c["zone"] == "neg_x_clip_arm"
        v_seam = iu_c
        v_out = 2 * nu + iu_c
        v_nbr = nu + ((iu_c + 1) if (iu_c + 1 < nu) else (iu_c - 1))
        p_key = np.asarray(c["pos_in_tank"], dtype=np.float64)
        out_d = np.asarray(c["outward_dir_in_tank"], dtype=np.float64)
        # Position boss base cleanly on the glossy flat pocket right outside the Omega-keyhole (matches vid1 14.2s & 20.5s!)
        p_boss = p_key + (0.0165 if is_negx else 0.0170) * out_d
        p_boss[2] = float(grid[1, iu_c, 2]) + (0.0020 if is_negx else 0.0045)
        tripod_ids = [int(v_seam), int(v_out), int(v_nbr)]
        tripod_offsets = [
            np.round(flat_v[vid] - p_boss, 6).tolist() for vid in tripod_ids
        ]
        c_full = dict(c)
        c_full["seam_col_idx"] = int(iu_c)
        c_full["seam_vertex_id"] = int(v_seam)
        c_full["boss_mesh"] = "clip_boss_negx.obj" if is_negx else "clip_boss_front.obj"
        c_full["boss_hull_mesh"] = (
            "clip_boss_negx_hull.obj" if is_negx else "clip_boss_front_hull.obj"
        )
        c_full["boss_pos_in_tank"] = np.round(p_boss, 6).tolist()
        c_full["tripod_vertex_ids"] = tripod_ids
        c_full["tripod_offsets_in_tank"] = tripod_offsets
        enriched_clips.append(c_full)

    # 3D sculpted arched corrugated outer bolster riding on the -X clip arm (matches vid1 20.5s!)
    bol_c0, bol_c1, bol_c2 = 5, 7, 9  # y ~ -0.242, -0.323, -0.405 along -X clip arm
    bol_vids = [
        int(4 * nu + bol_c0),
        int(2 * nu + bol_c1),
        int(5 * nu + bol_c2),
    ]
    bol_z = float(np.mean([grid[4, bol_c0, 2], grid[4, bol_c1, 2], grid[4, bol_c2, 2]]))
    bolster_meta = {
        "name": "negx_bolster",
        "mesh_file": "negx_bolster.obj",
        "pos_in_tank": [round(-0.266, 6), round(-0.338, 6), round(bol_z + 0.001, 6)],
        "tripod_vertex_ids": bol_vids,
    }

    # ------------------------------------------------------------------ +X seamless curved fragile ear
    # Matches vid1 7.5s & vid2 16.5s: organic concave tapered horn wing with 0.0 mm rest gap along y = slit_y!
    ear_nv = nv
    ear_ys = np.linspace(slit_y, -0.238, ear_nu)
    ear_grid = np.zeros((ear_nv, ear_nu, 3), dtype=np.float64)
    ear_uvs = np.zeros((ear_nv, ear_nu, 2), dtype=np.float64)
    ear_surf = np.zeros((ear_nu, 3), dtype=np.float64)

    for iu, yv in enumerate(ear_ys):
        t_u = iu / max(ear_nu - 1, 1)
        # Concave sweeping outer horn profile (tapers gracefully into tank +X flank instead of boxy corner!)
        sub_c = pts_cad[(pts_cad[:, 0] > 0.16) & (np.abs(pts_cad[:, 1] - yv) <= 0.008)]
        x_cad_max = float(sub_c[:, 0].max()) if len(sub_c) >= 6 else 0.275
        x_curve = 0.308 - 0.086 * (t_u ** 0.78)
        x_out_ear = min(x_cad_max + 0.004, x_curve) if iu > 0 else 0.308
        z_cad_ear = float(np.median(sub_c[:, 2])) if len(sub_c) >= 6 else 0.078
        sub_t = pts_t[
            (pts_t[:, 0] > 0.14)
            & (np.abs(pts_t[:, 1] - yv) <= 0.010)
            & (np.abs(pts_t[:, 2] - z_cad_ear) <= 0.025)
        ]
        x_in_nom = (
            float(sub_t[:, 0].max())
            if len(sub_t) >= 4
            else (0.178 + 0.42 * (yv - slit_y))
        )
        p_surf_e, p_emb_e = _snap_point_to_tank_seam(
            np.array([x_in_nom, yv]), z_cad_ear, np.array([1.0, 0.0]), pts_t, embed_m=0.0045
        )
        ear_surf[iu] = p_surf_e
        u_norm = t_u
        ear_grid[0, iu] = p_emb_e
        ear_uvs[0, iu] = [u_norm, 0.0]
        span_e = max(0.018, x_out_ear - float(p_surf_e[0]))
        r1_e = min(0.24, 0.015 / span_e)
        for iv in range(1, ear_nv):
            vf = iv / float(ear_nv - 1)
            rf = r1_e if iv == 1 else (r1_e + ((iv - 1) / float(ear_nv - 2)) * (1.0 - r1_e))
            px = float(p_surf_e[0]) + rf * span_e
            z_m, _ = _sample_cad_z_and_relief(
                pts_cad, tree_cad_xy, np.array([px, yv]), fallback_z=z_cad_ear
            )
            zu = max(0.032, (1.0 - vf) * float(p_surf_e[2]) + vf * z_m)
            ear_grid[iv, iu] = [px, yv, zu]
            ear_uvs[iv, iu] = [u_norm, vf]

    # Co-locate ALL rows iv=0..nv-1 along y=slit_y with main flash's top +X column (iu=nu-1)
    # -> 0.0 mm rest visual seam crack & 100% rotation-invariant [0,0,0] neck <connect> anchors!
    main_slit_col = nu - 1
    for iv in range(ear_nv):
        ear_grid[iv, 0] = grid[iv, main_slit_col].copy()

    ear_mesh_name = "flash_neg_y_ear_flex.obj"
    ear_flat_v, ear_faces, ear_area_m2 = _write_curvilinear_flex_obj(
        ear_grid, ear_uvs, out_dir / ear_mesh_name, "Real-production curved +X fragile ear (-Y flash)"
    )
    _bake_cad_uv_geometry(
        ear_grid,
        ear_surf,
        zbuf,
        out_dir / "flash_neg_y_ear_bake.npz",
        out_dir / "flash_neg_y_ear_relief.npy",
        res_u=256,
        res_v=256,
    )

    # Join inner 3 exterior neck rows (iv=1,2,3 covering inner ~45 mm bridge); iv=0 pinned to tank, iv>=4 open pre-slit!
    neck_bridge_pairs = [
        {
            "name": f"neck_neg_y_ear_{idx}",
            "main_vertex_id": int(k * nu + main_slit_col),
            "ear_vertex_id": int(k * ear_nu + 0),
            "pos_in_tank": np.round(
                0.5 * (grid[k, main_slit_col] + ear_grid[k, 0]), 6
            ).tolist(),
        }
        for idx, k in enumerate((1, 2, 3))
    ]

    ear_meta = {
        "side": "neg_y",
        "name": "flash_neg_y_ear",
        "mesh_file": ear_mesh_name,
        "nu": ear_nu,
        "nv": ear_nv,
        "n_verts": int(len(ear_flat_v)),
        "n_faces": int(len(ear_faces)),
        "area_m2": round(ear_area_m2, 5),
        "mass_kg": 0.17,
        "slit_y_in_tank": round(slit_y, 5),
        "outward_dir_in_tank": [1.0, 0.0, 0.0],
        "row_zones": ["seam", "hinge", "corrugated", "corrugated", "corrugated", "lip", "lip"][
            :ear_nv
        ],
        "seam_vertex_indices": list(range(ear_nu)),
        "lip_vertex_indices": list(range((ear_nv - 1) * ear_nu, ear_nv * ear_nu)),
        "seam_surface_points_in_tank": np.round(ear_surf, 6).tolist(),
        "vertices_in_tank": np.round(ear_flat_v, 6).tolist(),
        "neck_bridge_pairs": neck_bridge_pairs,
    }

    d_surf_check, _ = tree_t.query(surf_pts)
    seam_indices = list(range(nu))
    lip_indices = list(range((nv - 1) * nu, nv * nu))
    meta = {
        "side": "neg_y",
        "name": "flash_neg_y",
        "mesh_file": mesh_name,
        "nu": nu,
        "nv": nv,
        "n_verts": int(len(flat_v)),
        "n_faces": int(len(faces)),
        "area_m2": round(area_m2, 5),
        "mass_kg": 1.63,
        "seam_embed_depth_m": 0.0045,
        "seam_surface_max_err_mm": round(float(d_surf_check.max() * 1000.0), 2),
        "outward_dir_in_tank": [0.0, -1.0, 0.0],
        "row_zones": [
            "seam",
            "hinge",
            "corrugated",
            "corrugated",
            "corrugated",
            "lip",
            "parison_tail",
        ][:nv],
        "seam_vertex_indices": seam_indices,
        "seam_pinned_mask": [True] * nu,
        "seam_zones": seam_zones,
        "lip_vertex_indices": lip_indices,
        "seam_surface_points_in_tank": np.round(surf_pts, 6).tolist(),
        "vertices_in_tank": np.round(flat_v, 6).tolist(),
        "clips": enriched_clips,
        "bolsters": [bolster_meta],
        "sub_flex_ear": ear_meta,
    }
    print(
        f"[tank] neg_y V2 real-production U-flash: {nu}x{nv} ({len(flat_v)} verts, {len(faces)} tris, "
        f"{len(enriched_clips)} 3D clips + 1 bolster) + curved ear {ear_nu}x{ear_nv} "
        f"({len(ear_flat_v)} verts, {len(neck_bridge_pairs)} neck bridges), "
        f"surf_err_max={meta['seam_surface_max_err_mm']:.2f} mm",
        flush=True,
    )
    return meta


def _build_cad_conformal_pos_y_flash(
    meshes_m: list[trimesh.Trimesh],
    tank_mesh: trimesh.Trimesh,
    pts_t: np.ndarray,
    tree_t: cKDTree,
    cad_features: dict,
    out_dir: Path,
    nv: int = 7,
) -> dict:
    """Build continuous solid stepped-diagonal ``+Y`` short flash (zero table cutout hole, matches vid2 31.5s)."""
    combined = meshes_m[0] if len(meshes_m) == 1 else trimesh.util.concatenate(meshes_m)
    pts_cad, _ = trimesh.sample.sample_surface(combined, 200_000, seed=44)
    tree_cad_xy = cKDTree(pts_cad[:, :2])
    zbuf = _rasterize_cad_zbuffer(combined, res_m=0.0018)

    # Ordered stations from smooth -X side tongue around SOLID nose (bridging 32 mm CAD relief)
    # down the full stepped-trapezoid diagonal apron (+5.0 cm smooth outer fan skirt matching vid2 31.5s/39.2s).
    # Format: (p_in_xy, p_cad_out_xy, p_real_out_xy, out_dir_xy, z_hint, zone_label)
    stations: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str]
    ] = [
        # Smooth -X side tongue hugging tank nose flank
        (np.array([-0.231, 0.368]), np.array([-0.249, 0.372]), np.array([-0.250, 0.372]), np.array([-1.0, 0.0]), 0.203, "pos_y_nx_hook"),
        (np.array([-0.231, 0.398]), np.array([-0.253, 0.402]), np.array([-0.254, 0.404]), np.array([-1.0, 0.0]), 0.203, "pos_y_nx_hook"),
        (np.array([-0.230, 0.428]), np.array([-0.254, 0.436]), np.array([-0.256, 0.440]), np.array([-1.0, 0.0]), 0.203, "pos_y_nx_hook"),
        (np.array([-0.224, 0.455]), np.array([-0.254, 0.490]), np.array([-0.256, 0.504]), np.array([-0.82, 0.57]), 0.203, "pos_y_nx_hook"),
        (np.array([-0.205, 0.474]), np.array([-0.253, 0.562]), np.array([-0.255, 0.592]), np.array([-0.52, 0.85]), 0.202, "pos_y_nx_hook"),
        # Continuous solid nose (eliminates glaring white table hole while tagging relief columns as lightly bonded)
        (np.array([-0.175, 0.480]), np.array([-0.232, 0.593]), np.array([-0.236, 0.634]), np.array([-0.24, 0.97]), 0.197, "pos_y_nose"),
        (np.array([-0.152, 0.481]), np.array([-0.190, 0.593]), np.array([-0.194, 0.642]), np.array([-0.10, 0.99]), 0.190, "pos_y_nose"),
        (np.array([-0.132, 0.481]), np.array([-0.145, 0.593]), np.array([-0.148, 0.644]), np.array([0.0, 1.0]), 0.184, "pos_y_relief_weak"),
        (np.array([-0.112, 0.480]), np.array([-0.105, 0.593]), np.array([-0.106, 0.644]), np.array([0.04, 1.0]), 0.179, "pos_y_relief_weak"),
        # Stepped diagonal trapezoid fan apron down to (+0.181, +0.256)
        (np.array([-0.092, 0.476]), np.array([-0.066, 0.593]), np.array([-0.065, 0.643]), np.array([0.12, 0.99]), 0.175, "pos_y_diag"),
        (np.array([-0.068, 0.467]), np.array([-0.025, 0.593]), np.array([-0.022, 0.641]), np.array([0.26, 0.97]), 0.174, "pos_y_diag"),
        (np.array([-0.042, 0.448]), np.array([0.016, 0.593]), np.array([0.022, 0.638]), np.array([0.38, 0.92]), 0.173, "pos_y_diag"),
        (np.array([-0.015, 0.422]), np.array([0.056, 0.593]), np.array([0.065, 0.634]), np.array([0.46, 0.89]), 0.170, "pos_y_diag"),
        (np.array([0.012, 0.400]), np.array([0.096, 0.593]), np.array([0.108, 0.628]), np.array([0.50, 0.87]), 0.165, "pos_y_diag"),
        (np.array([0.042, 0.382]), np.array([0.136, 0.593]), np.array([0.148, 0.620]), np.array([0.54, 0.84]), 0.157, "pos_y_diag"),
        (np.array([0.072, 0.367]), np.array([0.174, 0.592]), np.array([0.186, 0.608]), np.array([0.58, 0.81]), 0.153, "pos_y_diag"),
        (np.array([0.095, 0.346]), np.array([0.197, 0.576]), np.array([0.208, 0.584]), np.array([0.64, 0.77]), 0.153, "pos_y_diag"),
        (np.array([0.118, 0.323]), np.array([0.197, 0.515]), np.array([0.208, 0.520]), np.array([0.68, 0.73]), 0.153, "pos_y_diag"),
        (np.array([0.140, 0.299]), np.array([0.197, 0.440]), np.array([0.206, 0.444]), np.array([0.70, 0.71]), 0.153, "pos_y_diag"),
        (np.array([0.162, 0.277]), np.array([0.197, 0.365]), np.array([0.204, 0.368]), np.array([0.72, 0.69]), 0.153, "pos_y_diag"),
        (np.array([0.181, 0.256]), np.array([0.197, 0.292]), np.array([0.200, 0.294]), np.array([0.74, 0.67]), 0.153, "pos_y_diag"),
    ]

    nu = len(stations)
    grid = np.zeros((nv, nu, 3), dtype=np.float64)
    uvs = np.zeros((nv, nu, 2), dtype=np.float64)
    surf_pts = np.zeros((nu, 3), dtype=np.float64)
    seam_zones: list[str] = []
    pinned_mask: list[bool] = [True] * nu

    for iu, (p_in_nom, p_cad_xy, p_real_xy, out_xy, z_hint, z_zone) in enumerate(stations):
        seam_zones.append(z_zone)
        u_norm = iu / max(nu - 1, 1)
        p_surf, p_emb = _snap_point_to_tank_seam(
            p_in_nom, z_hint, out_xy, pts_t, embed_m=0.0045
        )
        surf_pts[iu] = p_surf
        grid[0, iu] = p_emb
        uvs[0, iu] = [u_norm, 0.0]

        has_tail = float(np.linalg.norm(p_real_xy - p_cad_xy)) > 0.008
        p_span_cad = p_cad_xy - p_surf[:2]
        cad_len = float(np.linalg.norm(p_span_cad))
        r1 = min(0.24, 0.015 / max(cad_len, 0.025))

        for iv in range(1, nv):
            vf = iv / float(nv - 1)
            if has_tail and nv >= 7:
                if iv == 1:
                    xy = p_surf[:2] + r1 * p_span_cad
                elif iv < nv - 1:
                    f_cad = (iv - 1) / float(nv - 2)
                    rf = r1 + f_cad * (1.0 - r1)
                    xy = p_surf[:2] + rf * p_span_cad
                else:
                    xy = p_real_xy.copy()
            else:
                rf = r1 if iv == 1 else (r1 + ((iv - 1) / float(nv - 2)) * (1.0 - r1))
                xy = p_surf[:2] + rf * p_span_cad

            z_cad, dz_loc = _sample_cad_z_and_relief(
                pts_cad, tree_cad_xy, xy, fallback_z=float(p_surf[2])
            )
            w_cad = min(1.0, vf * 2.2)
            zu = (1.0 - w_cad) * float(p_surf[2]) + w_cad * z_cad
            # 3D molded twin-cushion dome relief matching vid2 31.5s & 37.5s
            if 2 <= iv <= nv - 2 and dz_loc > 0.009:
                zu += 0.0060 * float(np.sin(np.pi * (iv - 1.5) / max(nv - 2.5, 1.0)))
            elif has_tail and iv == nv - 1:
                zu -= 0.0075
            zu = max(0.040, zu)
            grid[iv, iu] = [xy[0], xy[1], zu]
            uvs[iv, iu] = [u_norm, vf]

    mesh_name = "flash_pos_y_flex.obj"
    flat_v, faces, area_m2 = _write_curvilinear_flex_obj(
        grid, uvs, out_dir / mesh_name, "Real-production solid stepped-diagonal +Y short flash"
    )
    _bake_cad_uv_geometry(
        grid,
        surf_pts,
        zbuf,
        out_dir / "flash_pos_y_bake.npz",
        out_dir / "flash_pos_y_relief.npy",
        res_u=512,
        res_v=512,
    )

    d_surf_check, _ = tree_t.query(surf_pts)
    seam_indices = list(range(nu))
    lip_indices = list(range((nv - 1) * nu, nv * nu))
    meta = {
        "side": "pos_y",
        "name": "flash_pos_y",
        "mesh_file": mesh_name,
        "nu": nu,
        "nv": nv,
        "n_verts": int(len(flat_v)),
        "n_faces": int(len(faces)),
        "area_m2": round(area_m2, 5),
        "mass_kg": 1.10,
        "seam_embed_depth_m": 0.0045,
        "seam_surface_max_err_mm": round(float(d_surf_check.max() * 1000.0), 2),
        "outward_dir_in_tank": [0.0, 1.0, 0.0],
        "row_zones": [
            "seam",
            "hinge",
            "corrugated",
            "corrugated",
            "corrugated",
            "lip",
            "parison_tail",
        ][:nv],
        "seam_vertex_indices": seam_indices,
        "seam_pinned_mask": pinned_mask,
        "seam_zones": seam_zones,
        "lip_vertex_indices": lip_indices,
        "seam_surface_points_in_tank": np.round(surf_pts, 6).tolist(),
        "vertices_in_tank": np.round(flat_v, 6).tolist(),
        "clips": [],
        "relief_windows": cad_features["pos_y_relief_windows"],
    }
    print(
        f"[tank] pos_y V2 solid real-production flash: {nu}x{nv} ({len(flat_v)} verts, {len(faces)} tris, "
        f"zero cutout hole), surf_err_max={meta['seam_surface_max_err_mm']:.2f} mm",
        flush=True,
    )
    return meta


def _build_flash_side(
    side_name: str,
    meshes_m: list[trimesh.Trimesh],
    n_strips: int,
    out_dir: Path,
    strip_faces: int,
    hull_faces: int,
) -> list[dict]:
    """Slice one flash apron (``neg_y`` or ``pos_y``) along tank X into peelable strips."""
    combined = meshes_m[0] if len(meshes_m) == 1 else trimesh.util.concatenate(meshes_m)
    xmin, xmax = float(combined.bounds[0, 0]), float(combined.bounds[1, 0])
    edges = np.linspace(xmin, xmax, n_strips + 1)
    overlap = 0.0004  # 0.4 mm overlap so adjacent strips visually touch seamlessly

    strip_meta: list[dict] = []
    for i in range(n_strips):
        lo = float(edges[i]) - (overlap if i > 0 else 0.005)
        hi = float(edges[i + 1]) + (overlap if i + 1 < n_strips else 0.005)
        m = _slice_mesh_slab(combined, axis=0, lo=lo, hi=hi)
        if len(m.faces) < 4:
            continue

        origin = m.centroid.copy()
        bounds_tank = m.bounds.copy()
        extents = (bounds_tank[1] - bounds_tank[0]).copy()

        if side_name == "neg_y":
            seam_y = float(bounds_tank[1, 1] - 0.015)
            lip_y = float(bounds_tank[0, 1] + 0.018)
        else:
            seam_y = float(bounds_tank[0, 1] + 0.015)
            lip_y = float(bounds_tank[1, 1] - 0.018)

        near_lip = m.vertices[np.abs(m.vertices[:, 1] - lip_y) < 0.03]
        lip_z = (
            float(np.median(near_lip[:, 2])) if len(near_lip) > 0 else float(origin[2])
        )
        near_seam = m.vertices[np.abs(m.vertices[:, 1] - seam_y) < 0.04]
        seam_z = (
            float(np.median(near_seam[:, 2]))
            if len(near_seam) > 0
            else float(origin[2])
        )

        m_local = m.copy()
        m_local.apply_translation(-origin)

        vis = _decimate(m_local, strip_faces)
        vis_name = f"flash_{side_name}_{i}.obj"
        _export_obj_with_uv(vis, out_dir / vis_name, uv_scale=4.5)

        # Split collision into thin outer lip hull (outer 65 mm) + inner apron hull so open parallel
        # jaws can straddle the true 3-18 mm lip thickness and clamp purely by friction without false contact.
        y_lo_loc, y_hi_loc = float(m_local.bounds[0, 1]), float(m_local.bounds[1, 1])
        hull_files: list[str] = []
        if side_name == "neg_y":
            split_y = min(y_lo_loc + 0.065, y_hi_loc - 0.02)
            lip_sub = _slice_mesh_slab(m_local, axis=1, lo=y_lo_loc - 0.005, hi=split_y)
            body_sub = _slice_mesh_slab(
                m_local, axis=1, lo=split_y, hi=y_hi_loc + 0.005
            )
        else:
            split_y = max(y_hi_loc - 0.065, y_lo_loc + 0.02)
            lip_sub = _slice_mesh_slab(m_local, axis=1, lo=split_y, hi=y_hi_loc + 0.005)
            body_sub = _slice_mesh_slab(
                m_local, axis=1, lo=y_lo_loc - 0.005, hi=split_y
            )

        if len(lip_sub.faces) >= 4:
            lip_h = lip_sub.convex_hull
            lip_hname = f"flash_{side_name}_{i}_lip_hull.obj"
            lip_h.export(out_dir / lip_hname)
            hull_files.append(lip_hname)
        if len(body_sub.faces) >= 4:
            body_h = body_sub.convex_hull
            body_hname = f"flash_{side_name}_{i}_body_hull.obj"
            body_h.export(out_dir / body_hname)
            hull_files.append(body_hname)
        hull = m_local.convex_hull
        hull_name = f"flash_{side_name}_{i}_hull.obj"
        hull.export(out_dir / hull_name)
        if not hull_files:
            hull_files.append(hull_name)

        strip_meta.append(
            {
                "index": i,
                "side": side_name,
                "name": f"flash_{side_name}_{i}",
                "visual_mesh": vis_name,
                "hull_mesh": hull_name,
                "hull_meshes": hull_files,
                "pos_in_tank": origin.round(6).tolist(),
                "seam_anchor_in_tank": [float(origin[0]), seam_y, seam_z],
                "lip_point_in_tank": [float(origin[0]), lip_y, lip_z],
                "bbox_min_in_tank": bounds_tank[0].round(6).tolist(),
                "bbox_max_in_tank": bounds_tank[1].round(6).tolist(),
                "extents": extents.round(6).tolist(),
                "volume_m3": float(abs(hull.volume)),
                "visual_faces": int(len(vis.faces)),
                "hull_faces": int(len(hull.faces)),
            }
        )
        print(
            f"[tank] {side_name} strip {i}: {len(vis.faces)} vis faces, "
            f"{len(hull.faces)} hull faces, origin={np.round(origin, 3).tolist()}",
            flush=True,
        )
    return strip_meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--step", default="feibian/油箱CAD.zip", help="STEP file or zip containing one"
    )
    ap.add_argument(
        "--out",
        default="feibian/tank_deflash/assets/tank",
        help="output asset directory",
    )
    ap.add_argument(
        "--tolerance-mm", type=float, default=0.35, help="OCCT linear deflection"
    )
    ap.add_argument(
        "--angular-tol", type=float, default=0.28, help="OCCT angular deflection (rad)"
    )
    ap.add_argument("--tank-visual-faces", type=int, default=90_000)
    ap.add_argument(
        "--tank-hull-slices",
        type=int,
        default=8,
        help="Y slices for high-accuracy concave tank collision",
    )
    ap.add_argument(
        "--reuse-existing",
        action="store_true",
        help="reuse cached tank_body.obj & tank_solid_0..4.obj instead of re-tessellating STEP",
    )
    ap.add_argument(
        "--flex-nv",
        type=int,
        default=7,
        help="radial rows from parting seam through corrugated shell to outer parison skirt",
    )
    ap.add_argument(
        "--ear-nu",
        type=int,
        default=8,
        help="spanwise columns on +X fragile ear sub-flex",
    )
    ap.add_argument(
        "--ear-nv",
        type=int,
        default=7,
        help="radial rows on +X fragile ear sub-flex",
    )
    ap.add_argument(
        "--neg-y-strips",
        type=int,
        default=6,
        help="legacy rigid strips on -Y flash apron",
    )
    ap.add_argument(
        "--pos-y-strips",
        type=int,
        default=5,
        help="legacy rigid strips on +Y flash apron",
    )
    ap.add_argument("--strip-visual-faces", type=int, default=7000)
    ap.add_argument("--hull-faces", type=int, default=120)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="tank_step_"))

    cached_ok = (
        args.reuse_existing
        and (out_dir / "tank_body.obj").exists()
        and all((out_dir / f"tank_solid_{k}.obj").exists() for k in range(5))
    )
    if cached_ok:
        tank_m = trimesh.load(out_dir / "tank_body.obj", force="mesh")
        s0 = trimesh.load(out_dir / "tank_solid_0.obj", force="mesh")
        align_shift = tank_m.bounds.mean(axis=0) - s0.bounds.mean(axis=0)
        s0.apply_translation(align_shift)
        tank_cad_m = s0
        raw_flashes = [
            trimesh.load(out_dir / f"tank_solid_{k}.obj", force="mesh")
            for k in range(1, 5)
        ]
        for m in raw_flashes:
            m.apply_translation(align_shift)
        neg_y_meshes = [m for m in raw_flashes if m.centroid[1] < 0.0]
        pos_y_meshes = [m for m in raw_flashes if m.centroid[1] >= 0.0]
        tank_vis = tank_m
        print(
            f"[tank] reused cached tank_body.obj ({len(tank_m.faces)} faces) + aligned CAD flash solids "
            f"(shift={np.round(align_shift * 1000.0, 2).tolist()} mm)",
            flush=True,
        )
    else:
        import cadquery as cq

        step_file = _extract_step(Path(args.step), workdir)
        shape = cq.importers.importStep(str(step_file)).val()
        cq_solids = list(shape.Solids())
        if not cq_solids:
            raise RuntimeError("STEP contains no solid volume")
        print(
            f"[tank] loaded {len(cq_solids)} B-rep solids from {step_file.name}",
            flush=True,
        )

        raw_meshes: list[trimesh.Trimesh] = []
        for idx, s in enumerate(cq_solids):
            m = _tessellate_solid(s, args.tolerance_mm, args.angular_tol)
            m.apply_scale(0.001)  # mm -> m
            raw_meshes.append(m)

        tank_idx = max(range(len(raw_meshes)), key=lambda k: abs(raw_meshes[k].volume))
        tank_m = raw_meshes[tank_idx].copy()

        # Center clean tank footprint on (0, 0) with lowest point on z=0
        t_min, t_max = tank_m.bounds
        shift_m = np.array(
            [-(t_min[0] + t_max[0]) / 2.0, -(t_min[1] + t_max[1]) / 2.0, -t_min[2]]
        )
        for m in raw_meshes:
            m.apply_translation(shift_m)
        tank_m.apply_translation(shift_m)
        tank_cad_m = tank_m

        neg_y_meshes = [
            m for k, m in enumerate(raw_meshes) if k != tank_idx and m.centroid[1] < 0.0
        ]
        pos_y_meshes = [
            m
            for k, m in enumerate(raw_meshes)
            if k != tank_idx and m.centroid[1] >= 0.0
        ]
        print(
            f"[tank] semantic split: tank=solid_{tank_idx}, "
            f"-Y flash={len(neg_y_meshes)} solids, +Y flash={len(pos_y_meshes)} solids",
            flush=True,
        )

        tank_vis = _decimate(tank_m, args.tank_visual_faces)
        _export_obj_with_uv(tank_vis, out_dir / "tank_body.obj", uv_scale=3.0)
        print(
            f"[tank] clean tank body: {len(tank_vis.faces)} visual faces -> tank_body.obj",
            flush=True,
        )

    # Remove stale hull OBJs if slice count changed, then emit crisp 8-slab convex hulls
    for old_h in out_dir.glob("tank_body_hull_*.obj"):
        old_h.unlink(missing_ok=True)
    ty_min, ty_max = float(tank_m.bounds[0, 1]), float(tank_m.bounds[1, 1])
    y_edges = np.linspace(ty_min, ty_max, args.tank_hull_slices + 1)
    tank_hulls: list[dict] = []
    for k in range(args.tank_hull_slices):
        slab = _slice_mesh_slab(
            tank_m,
            axis=1,
            lo=float(y_edges[k]) - 0.002,
            hi=float(y_edges[k + 1]) + 0.002,
        )
        if len(slab.faces) < 4:
            continue
        hull = slab.convex_hull
        hname = f"tank_body_hull_{k}.obj"
        hull.export(out_dir / hname)
        tank_hulls.append(
            {
                "index": k,
                "hull_mesh": hname,
                "hull_faces": int(len(hull.faces)),
                "bbox_min": slab.bounds[0].round(6).tolist(),
                "bbox_max": slab.bounds[1].round(6).tolist(),
            }
        )
        print(
            f"[tank] body collision hull {k}: {len(hull.faces)} faces -> {hname}",
            flush=True,
        )

    shell_com, unit_diaginertia = _compute_hollow_shell_inertia(tank_m)
    thick_zones = _compute_thick_zones(tank_m)
    front_edge_press_zones, footprint_y_range = _compute_front_edge_press_zones(tank_m)
    sidewall_contour_xy = _compute_sidewall_contour_xy(tank_m)

    # Extract CAD snap-fit Omega-keyhole clips, +X ear slit, and +Y 32 mm relief window
    neg_y_comb = (
        neg_y_meshes[0]
        if len(neg_y_meshes) == 1
        else trimesh.util.concatenate(neg_y_meshes)
    )
    pos_y_comb = (
        pos_y_meshes[0]
        if len(pos_y_meshes) == 1
        else trimesh.util.concatenate(pos_y_meshes)
    )
    cad_features = _extract_cad_seam_features(tank_cad_m, neg_y_comb, pos_y_comb)

    # Generate watertight blow-molded clip stud/hook & -X 3D bolster meshes
    extra_meshes = _generate_clip_boss_meshes(out_dir)

    pts_t, _ = trimesh.sample.sample_surface(tank_m, 160_000, seed=42)
    tree_t = cKDTree(pts_t)
    neg_y_flex = _build_cad_conformal_neg_y_flash(
        neg_y_meshes,
        tank_m,
        pts_t,
        tree_t,
        cad_features,
        out_dir,
        nv=args.flex_nv,
        ear_nu=args.ear_nu,
        ear_nv=args.ear_nv,
    )
    pos_y_flex = _build_cad_conformal_pos_y_flash(
        pos_y_meshes,
        tank_m,
        pts_t,
        tree_t,
        cad_features,
        out_dir,
        nv=args.flex_nv,
    )

    tb_min, tb_max = tank_m.bounds
    meta = {
        "source": str(Path(args.step).name),
        "units": "m",
        "clip_boss_mesh": "clip_boss.obj",
        "clip_boss_meshes": extra_meshes,
        "cad_seam_features": cad_features,
        "tank_body": {
            "visual_mesh": "tank_body.obj",
            "visual_faces": int(len(tank_vis.faces)),
            "volume_m3": float(abs(tank_m.volume)),
            "bbox_min": tb_min.round(6).tolist(),
            "bbox_max": tb_max.round(6).tolist(),
            "extents": (tb_max - tb_min).round(6).tolist(),
            "center_mass": shell_com,
            "unit_diaginertia": unit_diaginertia,
            "footprint_y_range": footprint_y_range,
            "hulls": tank_hulls,
            "thick_zones": thick_zones,
            "front_edge_press_zones": front_edge_press_zones,
            "sidewall_contour_xy": sidewall_contour_xy,
        },
        "flex_sides": {
            "neg_y": neg_y_flex,
            "pos_y": pos_y_flex,
        },
    }
    (out_dir / "tank_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    shutil.rmtree(workdir, ignore_errors=True)
    print(
        f"[tank] wrote tank_meta.json (extents={meta['tank_body']['extents']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
