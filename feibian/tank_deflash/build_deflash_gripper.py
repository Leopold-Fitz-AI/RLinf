# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Build the custom FlexSpin-Deflash dual-zone gripper asset in headless Blender + MuJoCo.

Designs and exports a manufacturable, physically calibrated electric parallel gripper
for UBTECH Cruzr S2 blow-molded HDPE fuel-tank deflashing & non-marring tank rotation:

  - Zone 1 (Outer Soft-Spin Palm, Cheeks & Dorsal Housing Bumper): 78 x 75 mm (58.5 cm^2)
    crowned Shore A 45 200 C high-temp silicone dorsal palm pad (+27.2 mm) + lateral
    silicone cheek pads + rounded closed-nose silicone bumper + flush dorsal silicone
    housing bumper (+22.5 mm over the asymmetric -8 mm recessed housing) ensuring ZERO
    exposed metal contacts on the 120 C HDPE tank (<= 30 kPa at 45 N << 170 kPa limit).
  - Zone 2 (Lower Table-Scoop Spatula Jaw, finger1 / -Y): slim 7.5 mm 7075-Al blade with
    flush PEEK/PTFE low-friction bevel nose to glide cleanly under flat draped flash
    aprons without colliding with the 95 cm stainless steel table.
  - Zone 3 (Inner FKM Liner & Wave-Corrugated Capstan-Lock Throat): 68 x 72 mm vulcanized
    Shore A 70 FKM/Viton high-friction liner (mu=1.65) + 3 staggered non-crossover
    R=2.2 mm FKM wave ribs per jaw (2.8 mm crest spacing, zero closed-jaw jam) modeled
    as NON-BRIDGED analytic MuJoCo colliders so 2D <flexcomp> flash vertices physically
    clamp without fake welds.
  - Zone 4 (Wrist-Roll Peel Fulcrum): rounded dorsal crown (R ~ 38 mm) enabling roll-peel
    leverage while keeping single-arm linear pull <= 65 N (< 75 N Cruzr S2 ceiling).

Supports two actuator variants:
  - ``pgi140`` (Route A default): DH-Robotics PGI-140-80 compact electric base (1.00 kg,
    140 N/jaw, 76 mm effective clear opening) + custom dual-zone jaws (0.18 kg/pair).
  - ``flexspin250`` (Route B): Custom compact self-locking trapezoidal-leadscrew base
    (0.72 kg, 240 N/jaw, 76 mm effective clear opening) + custom dual-zone jaws (0.18 kg/pair).

Usage::

    .venv-sim/bin/python feibian/tank_deflash/build_deflash_gripper.py \\
        --variant pgi140 --out feibian/tank_deflash/assets/gripper_flexspin
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"

# Named mechanical parameter table (SI meters & kg) for both actuator variants.
VARIANT_SPECS: dict[str, dict[str, float | str]] = {
    "pgi140": {
        "label": "FlexSpin-Deflash (PGI-140-80 Base + Custom Dual-Zone Jaws)",
        "base_w": 0.096,  # X width (m)
        "base_d": 0.048,  # Y depth (m, compact 48 mm profile matching PGI-140-80 body thickness)
        "base_y_off": -0.008,  # -8 mm eccentric offset toward spatula side -> +Y housing sits at +16 mm, 11.2 mm behind palm!
        "base_z_flange": 0.012,  # ISO 9409-1-50 collar height
        "base_z_body": 0.118,  # top of main housing
        "z_rail": 0.130,  # front face of linear guide carriage
        "base_mass_kg": 1.00,
        "jaw_lower_mass_kg": 0.085,
        "jaw_upper_mass_kg": 0.095,
        "max_force_n": 140.0,
        "stroke_half_open": -0.036,  # -36 mm per jaw -> 76 mm clear gap with 4.6 mm inner clearance
        "stroke_half_closed": 0.0025,  # +2.5 mm preload stop -> full 140 N/jaw flat-FKM + S-wave grip, zero rib crossover
    },
    "flexspin250": {
        "label": "FlexSpin-250 (Custom Self-Locking Leadscrew + Dual-Zone Jaws)",
        "base_w": 0.088,
        "base_d": 0.044,  # Y depth (m, slim 44 mm custom leadscrew actuator)
        "base_y_off": -0.008,  # -8 mm offset -> +Y housing sits at +14 mm, 13.2 mm behind palm!
        "base_z_flange": 0.012,
        "base_z_body": 0.108,
        "z_rail": 0.120,
        "base_mass_kg": 0.72,
        "jaw_lower_mass_kg": 0.085,
        "jaw_upper_mass_kg": 0.095,
        "max_force_n": 240.0,
        "stroke_half_open": -0.036,
        "stroke_half_closed": 0.0025,
    },
}

# Shared dual-zone jaw dimensions (m) relative to z_rail, in pgc_base_link local frame:
#   +Z: distal toward tips, +/-X: 70 mm jaw width, +/-Y: opening axis (-Y lower, +Y upper)
JAW_PARAMS: dict[str, float] = {
    "jaw_width": 0.070,  # 70 mm structural metal width (3.5-6x wider than stock PGC)
    "cheek_thick": 0.0045,  # 4.5 mm lateral silicone cheek pads on +/-X -> 79 mm unified outer soft span
    "rib_width": 0.068,  # 68 mm inner FKM wave rib span
    "rib_radius": 0.0022,  # 2.2 mm rounded wave rib crest (S-wave capstan lock without watermelon-seed crossover!)
    "rib_y_offset": 0.0028,  # rib centers at +/-2.8 mm (flush with FKM liner face, crests at +/-0.6 mm at q=0)
    "inner_plate_y": 0.0046,  # structural metal/PEEK backing at +/-4.6 mm (behind 1.8 mm vulcanized FKM liner!)
    "lower_thick": 0.0075,  # 7.5 mm ultra-slim lower spatula blade (y in [-12.1, -4.6] mm)
    "lower_tip_thick": 0.0035,  # 3.5 mm tapered bevel leading edge
    "upper_metal_thick": 0.0070,  # 7.0 mm rigid 7075-Al backing plate (y in [+4.6, +11.6] mm)
    "palm_thick": 0.0120,  # 12.0 mm dual-layer silicone + sponge cushion (y in [+11.6, +23.6] mm)
    "palm_crown": 0.0036,  # +3.6 mm smooth convex crown -> y_apex = +27.2 mm (+9..13 mm proud of metal housing!)
    "palm_w": 0.078,  # 78 mm seamless wrap-around dorsal silicone palm width
    "palm_len": 0.075,  # 75 mm dorsal silicone palm length (58.5 cm^2 total area)
    "jaw_start_dz": 0.018,  # neck transition starts 18 mm past z_rail
    "lower_tip_dz": 0.108,  # lower bevel tip ends 108 mm past z_rail (238 mm for pgi140)
    "upper_nose_dz": 0.110,  # rounded silicone nose bumper overhangs 2 mm past lower tip when closed
    "tcp_dz": 0.070,  # clamping center at z_rail + 70 mm (200 mm for pgi140)
    # 3 staggered wave ribs per jaw (22 mm pitch, 11 mm phase offset -> diagonal center dist 11.57 mm > 7.0 mm)
    "lower_rib_dz_0": 0.036,
    "lower_rib_dz_1": 0.058,
    "lower_rib_dz_2": 0.080,
    "upper_rib_dz_0": 0.047,
    "upper_rib_dz_1": 0.069,
    "upper_rib_dz_2": 0.091,
}


def _save_rgb(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8), mode="RGB").save(
        path
    )


def _height_to_normal(h: np.ndarray, strength: float = 2.6) -> np.ndarray:
    """Convert a 2D height field [0, 1] into a tangent-space RGB normal map."""
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx, ny = -gx, -gy
    nz = np.ones_like(nx)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack(
        [
            (nx * inv * 0.5 + 0.5) * 255.0,
            (ny * inv * 0.5 + 0.5) * 255.0,
            (nz * inv * 0.5 + 0.5) * 255.0,
        ],
        axis=-1,
    )
    return np.clip(rgb, 0.0, 255.0)


def _generate_pbr_textures(tex_dir: Path, size: int = 512) -> None:
    """Generate calibrated 8-bit PBR texture sets (albedo, normal, ORM) for all gripper materials."""
    tex_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    # 1. Molded 200 C Shore A 45 Silicone Soft-Spin Palm & Cheeks (industrial safety green-teal + diamond knurl)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) / float(size)
    # Diamond anti-slip micro-knurl pattern (40 diamonds per UV tile)
    freq = 36.0
    u_d = (xx + yy) * freq
    v_d = (xx - yy) * freq
    knurl = np.minimum(
        np.abs(u_d - np.floor(u_d) - 0.5), np.abs(v_d - np.floor(v_d) - 0.5)
    )
    knurl_h = np.clip(knurl * 2.2, 0.0, 1.0)
    micro = rng.normal(0.0, 0.03, (size, size))
    sil_h = np.clip(knurl_h + micro, 0.0, 1.0)

    # Rich matte-satin industrial green-teal elastomer (harmonizes with Cruzr S2 silver & factory gloves)
    sil_r = 52.0 + sil_h * 18.0 + micro * 25.0
    sil_g = 148.0 + sil_h * 26.0 + micro * 25.0
    sil_b = 104.0 + sil_h * 18.0 + micro * 25.0
    _save_rgb(tex_dir / "flexspin_silicone_albedo.png", np.stack([sil_r, sil_g, sil_b], -1))
    _save_rgb(tex_dir / "flexspin_silicone_normal.png", _height_to_normal(sil_h, strength=3.4))
    sil_orm = np.stack(
        [
            228.0 + sil_h * 27.0,  # AO slightly darker in knurl valleys
            np.clip(192.0 - sil_h * 18.0, 165.0, 215.0),  # Roughness ~0.70..0.78 (grippy matte elastomer)
            np.zeros((size, size)),  # Non-metallic
        ],
        axis=-1,
    )
    _save_rgb(tex_dir / "flexspin_silicone_orm.png", sil_orm)

    # 2. Satin Titanium-Gunmetal Anodized Actuator Housing (brushed CNC aluminum)
    br_row = rng.normal(0.0, 1.0, (size, 1))
    br_fine = rng.normal(0.0, 1.0, (size, size)) * 0.25
    br_h = np.clip(0.5 + 0.08 * br_row + 0.05 * br_fine, 0.0, 1.0)
    hs_r = 80.0 + br_h * 20.0
    hs_g = 85.0 + br_h * 20.0
    hs_b = 93.0 + br_h * 22.0
    _save_rgb(tex_dir / "flexspin_housing_albedo.png", np.stack([hs_r, hs_g, hs_b], -1))
    _save_rgb(tex_dir / "flexspin_housing_normal.png", _height_to_normal(br_h, strength=1.2))
    hs_orm = np.stack(
        [
            np.full((size, size), 255.0),
            np.broadcast_to(np.clip(92.0 + br_row * 6.0, 74.0, 114.0), (size, size)),  # Satin anodized roughness ~0.36
            np.full((size, size), 166.0),  # Metallic ~0.65
        ],
        axis=-1,
    )
    _save_rgb(tex_dir / "flexspin_housing_orm.png", hs_orm)

    # 3. Bead-Blasted 7075-T6 CNC Jaw Skeleton (crisp machined silver aluminum)
    al_n = rng.normal(0.0, 1.0, (size, size))
    al_h = np.clip(0.5 + 0.06 * al_n + 0.05 * br_row, 0.0, 1.0)
    al_v = 188.0 + al_h * 18.0
    _save_rgb(
        tex_dir / "flexspin_alu7075_albedo.png",
        np.stack([al_v - 3.0, al_v, al_v + 5.0], -1),
    )
    _save_rgb(tex_dir / "flexspin_alu7075_normal.png", _height_to_normal(al_h, strength=0.9))
    al_orm = np.stack(
        [
            np.full((size, size), 255.0),
            np.clip(82.0 + al_n * 5.0, 66.0, 102.0),  # Roughness ~0.32
            np.full((size, size), 184.0),  # Metallic ~0.72
        ],
        axis=-1,
    )
    _save_rgb(tex_dir / "flexspin_alu7075_orm.png", al_orm)

    # 4. Shore A 70 FKM/Viton Wave-Rib Rubber (deep charcoal-graphite micro-textured anti-slip)
    fkm_n = rng.normal(0.0, 1.0, (size, size))
    fkm_ribs = 0.5 + 0.5 * np.sin(xx * 2.0 * np.pi * 64.0)
    fkm_h = np.clip(0.45 + 0.25 * fkm_ribs + 0.08 * fkm_n, 0.0, 1.0)
    fkm_v = 40.0 + fkm_h * 14.0
    _save_rgb(
        tex_dir / "flexspin_fkm_albedo.png",
        np.stack([fkm_v, fkm_v + 1.5, fkm_v + 3.5], -1),
    )
    _save_rgb(tex_dir / "flexspin_fkm_normal.png", _height_to_normal(fkm_h, strength=1.8))
    fkm_orm = np.stack(
        [
            np.full((size, size), 250.0),
            np.clip(176.0 - fkm_h * 14.0, 152.0, 198.0),  # Roughness ~0.68
            np.zeros((size, size)),
        ],
        axis=-1,
    )
    _save_rgb(tex_dir / "flexspin_fkm_orm.png", fkm_orm)

    # 5. Natural PEEK/PTFE Low-Friction Spatula Glide Strip (warm engineered polymer)
    pk_n = rng.normal(0.0, 1.0, (size, size))
    pk_h = np.clip(0.5 + 0.04 * pk_n, 0.0, 1.0)
    _save_rgb(
        tex_dir / "flexspin_peek_albedo.png",
        np.stack([206.0 + pk_n * 3.0, 194.0 + pk_n * 3.0, 170.0 + pk_n * 3.0], -1),
    )
    _save_rgb(tex_dir / "flexspin_peek_normal.png", _height_to_normal(pk_h, strength=0.4))
    pk_orm = np.stack(
        [
            np.full((size, size), 255.0),
            np.full((size, size), 94.0),  # Smooth glide polymer roughness ~0.37
            np.zeros((size, size)),
        ],
        axis=-1,
    )
    _save_rgb(tex_dir / "flexspin_peek_orm.png", pk_orm)


# Embedded Blender Python builder executed inside headless Blender 4.2+
_BLENDER_BUILD_SCRIPT = r'''
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1 :]
cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
mesh_dir = Path(cfg["mesh_dir"])
mesh_dir.mkdir(parents=True, exist_ok=True)
V = cfg["variant"]
J = cfg["jaw"]
z_rail = float(V["z_rail"])


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_obj(name, bm):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def add_beveled_box(bm, center, size, bevel=0.0025, segments=3):
    mat = Matrix.Translation(Vector(center)) @ Matrix.Diagonal(
        (size[0], size[1], size[2], 1.0)
    )
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = ret["verts"]
    edges = list({e for v in verts for e in v.link_edges})
    if bevel > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=edges,
            offset=bevel,
            offset_type="OFFSET",
            segments=segments,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
    return verts


def add_cylinder(bm, center, radius, depth, segs=32, axis="Z"):
    if axis == "X":
        rot = Matrix.Rotation(math.pi / 2.0, 4, "Y")
    elif axis == "Y":
        rot = Matrix.Rotation(math.pi / 2.0, 4, "X")
    else:
        rot = Matrix.Identity(4)
    mat = Matrix.Translation(Vector(center)) @ rot
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segs,
        radius1=radius,
        radius2=radius,
        depth=depth,
        matrix=mat,
    )


def add_capsule_x(bm, center, radius, half_len, segs=24, rings=8):
    """Smooth rounded capsule spanning along X from -half_len to +half_len."""
    cx, cy, cz = center
    # Cylindrical body
    add_cylinder(bm, (cx, cy, cz), radius, 2.0 * half_len, segs=segs, axis="X")
    # Rounded end caps
    for sgn in (-1.0, 1.0):
        mat = Matrix.Translation(Vector((cx + sgn * half_len, cy, cz)))
        bmesh.ops.create_uvsphere(
            bm, u_segments=segs, v_segments=rings, radius=radius, matrix=mat
        )


def add_tapered_wedge(bm, x_half, y_back_lo, y_back_hi, y_tip_lo, y_tip_hi, z0, z1, bevel=0.0012):
    """Create a watertight tapered prism along Z from z0 to z1 with optional edge bevel."""
    pts = [
        (-x_half, y_back_lo, z0),
        (x_half, y_back_lo, z0),
        (x_half, y_back_hi, z0),
        (-x_half, y_back_hi, z0),
        (-x_half * 0.94, y_tip_lo, z1),
        (x_half * 0.94, y_tip_lo, z1),
        (x_half * 0.94, y_tip_hi, z1),
        (-x_half * 0.94, y_tip_hi, z1),
    ]
    vs = [bm.verts.new(p) for p in pts]
    faces_idx = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (2, 3, 7, 6),
        (1, 2, 6, 5),
        (3, 0, 4, 7),
    ]
    for fidx in faces_idx:
        bm.faces.new([vs[i] for i in fidx])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if bevel > 0.0:
        edges = list({e for v in vs for e in v.link_edges})
        bmesh.ops.bevel(
            bm,
            geom=edges,
            offset=bevel,
            offset_type="OFFSET",
            segments=3,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )


def add_crowned_palm_pad(bm, width_x, length_z, z_lo, y_base, thick, crown, nx=14, nz=16):
    """Build a smoothly crowned, rounded-perimeter 54 cm^2 silicone soft-spin palm pad (+Y outer face)."""
    hx = width_x * 0.5
    hz = length_z * 0.5
    zc = z_lo + hz
    # Create a subdivided box then sculpt its +Y face with a smooth dome + perimeter edge fillet
    ret = bmesh.ops.create_cube(bm, size=1.0)
    verts = ret["verts"]
    edges = list({e for v in verts for e in v.link_edges})
    bmesh.ops.subdivide_edges(bm, edges=edges, cuts=max(nx, nz), use_grid_fill=True)
    for v in verts:
        pass
    # Collect all vertices created in this bmesh
    for v in bm.verts:
        u = v.co.x * 2.0  # [-1, 1]
        w = v.co.z * 2.0  # [-1, 1]
        s = v.co.y + 0.5  # [0, 1] from backing face to outer dome
        # Superellipse rounding on corners in XZ plane
        r_sq = min(1.0, (abs(u) ** 3.2 + abs(w) ** 3.2))
        edge_drop = (r_sq ** 1.6) * 0.0045
        dome = (1.0 - 0.55 * (u * u) - 0.45 * (w * w))
        dome = max(0.0, dome)
        px = u * hx * (1.0 - 0.04 * (s ** 2) * r_sq)
        pz = zc + w * hz * (1.0 - 0.04 * (s ** 2) * r_sq)
        if s > 0.05:
            py = y_base + s * max(0.0025, thick + crown * dome - edge_drop)
        else:
            py = y_base
        v.co = Vector((px, py, pz))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    for f in bm.faces:
        f.smooth = True


def assign_box_uvs(obj, scale=6.0):
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            co = loop.vert.co
            if ax >= ay and ax >= az:
                u, v = co.y * scale, co.z * scale
            elif ay >= ax and ay >= az:
                u, v = co.x * scale, co.z * scale
            else:
                u, v = co.x * scale, co.y * scale
            loop[uv_layer].uv = (u, v)
    bm.to_mesh(mesh)
    bm.free()


def export_obj(obj, out_path, crease_deg=34.0):
    assign_box_uvs(obj, scale=6.0)
    # Apply clean split-normal bevel/smooth shading via edge-angle crease marking
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    cos_t = math.cos(math.radians(crease_deg))
    for f in bm.faces:
        f.smooth = True
    for e in bm.edges:
        if len(e.link_faces) == 2:
            if e.link_faces[0].normal.dot(e.link_faces[1].normal) < cos_t:
                e.smooth = False
            else:
                e.smooth = True
    bm.to_mesh(mesh)
    bm.free()

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(
        filepath=str(out_path),
        export_selected_objects=True,
        export_materials=False,
        export_uv=True,
        export_normals=True,
        export_triangulated_mesh=True,
        forward_axis="Y",
        up_axis="Z",
    )


def export_convex_hull(obj, out_path, max_verts=64):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    ret = bmesh.ops.convex_hull(bm, input=bm.verts[:])
    # Keep only exterior hull geometry
    keep_v = set(ret["geom"])
    del_v = [v for v in bm.verts if v not in keep_v]
    if del_v:
        bmesh.ops.delete(bm, geom=del_v, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    h_obj = make_obj(obj.name + "_hull_tmp", bm)
    if len(h_obj.data.vertices) > max_verts:
        mod = h_obj.modifiers.new("Dec", "DECIMATE")
        mod.ratio = max(0.15, float(max_verts) / float(len(h_obj.data.vertices)))
        bpy.context.view_layer.objects.active = h_obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
    export_obj(h_obj, out_path, crease_deg=30.0)
    bpy.data.objects.remove(h_obj, do_unlink=True)


clear_scene()

# =========================================================================
# 1. ACTUATOR BASE BODY (visuals split by material + clean convex hull col)
# =========================================================================
bw = float(V["base_w"])
bd = float(V["base_d"])
by_off = float(V["base_y_off"])
zf = float(V["base_z_flange"])
zb = float(V["base_z_body"])

# 1a. Anodized dark gunmetal housing (eccentrically offset toward -Y so dorsal silicone palm sits strictly proud on +Y!)
bm_house = bmesh.new()
add_cylinder(bm_house, (0.0, 0.0, zf * 0.5), 0.024, zf, segs=36, axis="Z")
# Main low-profile housing body
add_beveled_box(bm_house, (0.0, by_off, (zf + zb) * 0.5), (bw, bd, zb - zf), bevel=0.0055, segments=4)
# Subtle machined side cooling fins
for iz in range(3):
    fz = zf + 0.024 + iz * 0.022
    add_beveled_box(bm_house, (0.0, by_off, fz), (bw + 0.003, bd * 0.72, 0.005), bevel=0.001, segments=2)
obj_house = make_obj("base_housing_vis", bm_house)
export_obj(obj_house, mesh_dir / "base_housing_vis.obj", crease_deg=34.0)

# 1b. Compact precision linear guide carriage block (recessed behind dorsal silicone palm & bumper!)
rail_span_y = bd + 0.004
bm_rail = bmesh.new()
add_beveled_box(
    bm_rail,
    (0.0, by_off, (zb + z_rail) * 0.5),
    (bw * 0.86, rail_span_y, z_rail - zb),
    bevel=0.0025,
    segments=3,
)
# Dual hardened linear guide rods spanning Y inside housing footprint
for sx in (-0.024, 0.024):
    add_beveled_box(
        bm_rail,
        (sx, by_off, z_rail - 0.0025),
        (0.011, rail_span_y - 0.006, 0.007),
        bevel=0.0012,
        segments=2,
    )
obj_rail = make_obj("base_rail_vis", bm_rail)
export_obj(obj_rail, mesh_dir / "base_rail_vis.obj", crease_deg=32.0)

# 1b2. Molded 200 C Shore A 45 silicone dorsal housing bumper (+Y face of housing/rail -> 100% non-marring tank side!)
bumper_y_lo = by_off + bd * 0.5 - 0.0005
bumper_thick = 0.0065
bm_dbump = bmesh.new()
add_beveled_box(
    bm_dbump,
    (0.0, bumper_y_lo + bumper_thick * 0.5, (zf + 0.008 + z_rail) * 0.5),
    (bw * 0.92, bumper_thick, z_rail - (zf + 0.008)),
    bevel=0.0025,
    segments=3,
)
obj_dbump = make_obj("base_dorsal_bumper_vis", bm_dbump)
export_obj(obj_dbump, mesh_dir / "base_dorsal_bumper_vis.obj", crease_deg=36.0)

# 1c. Compact status LED strip on -X face
bm_led = bmesh.new()
add_beveled_box(
    bm_led, (-bw * 0.5 - 0.0015, by_off, zf + 0.045), (0.003, 0.024, 0.006), bevel=0.0008, segments=2
)
obj_led = make_obj("base_led_vis", bm_led)
export_obj(obj_led, mesh_dir / "base_led_vis.obj", crease_deg=30.0)

# 1d. Base convex collision hull (covers flange + housing + T-rail tightly)
bm_bcol = bmesh.new()
add_beveled_box(bm_bcol, (0.0, by_off, zb * 0.5), (bw, bd, zb), bevel=0.005, segments=2)
add_beveled_box(
    bm_bcol, (0.0, by_off, (zb + z_rail) * 0.5), (bw * 0.84, rail_span_y, z_rail - zb), bevel=0.002, segments=2
)
obj_bcol = make_obj("base_col", bm_bcol)
export_convex_hull(obj_bcol, mesh_dir / "base_col.obj", max_verts=48)


# =========================================================================
# 2. LOWER SPATULA WAVE JAW (finger1_link, -Y side)
# =========================================================================
jw = float(J["jaw_width"])
ct = float(J["cheek_thick"])
rw = float(J["rib_width"])
rr = float(J["rib_radius"])
ry = float(J["rib_y_offset"])
y_in = float(J["inner_plate_y"])
lt = float(J["lower_thick"])
l_tip_t = float(J["lower_tip_thick"])
z_start = z_rail + float(J["jaw_start_dz"])
z_l_tip = z_rail + float(J["lower_tip_dz"])
z_l_bevel = z_l_tip - 0.020
y_l_bot = -(y_in + lt)  # -0.0115 m

# 2a. 7075-Al lower jaw structural carriage neck + slim spatula core (flush -12.1 mm underbelly!)
bm_l_alu = bmesh.new()
# Flush low-profile mounting carriage lug connecting rail (z_rail) to spatula blade
add_beveled_box(
    bm_l_alu,
    (0.0, -(y_in + lt * 0.5), z_rail + 0.012),
    (jw * 0.78, lt, 0.024),
    bevel=0.0018,
    segments=3,
)
# Slim structural blade body (y in [-0.0100, -0.0040], leaving 1.5 mm at bottom for PEEK glide strip)
add_beveled_box(
    bm_l_alu,
    (0.0, -(y_in + (lt - 0.0015) * 0.5), (z_start + z_l_bevel) * 0.5),
    (jw, lt - 0.0015, z_l_bevel - z_start),
    bevel=0.0014,
    segments=2,
)
# Tapered structural nose core
add_tapered_wedge(
    bm_l_alu,
    x_half=jw * 0.5,
    y_back_lo=y_l_bot + 0.0015,
    y_back_hi=-y_in,
    y_tip_lo=y_l_bot + 0.0015,
    y_tip_hi=y_l_bot + l_tip_t,
    z0=z_l_bevel,
    z1=z_l_tip - 0.004,
    bevel=0.0008,
)
obj_l_alu = make_obj("jaw_lower_alu_vis", bm_l_alu)
export_obj(obj_l_alu, mesh_dir / "jaw_lower_alu_vis.obj", crease_deg=34.0)

# 2b. PEEK low-friction bottom glide strip + 15 deg tapered beveled nose tip
bm_l_peek = bmesh.new()
add_beveled_box(
    bm_l_peek,
    (0.0, y_l_bot + 0.00085, (z_start + z_l_bevel) * 0.5),
    (jw * 0.96, 0.0017, z_l_bevel - z_start),
    bevel=0.0004,
    segments=2,
)
add_tapered_wedge(
    bm_l_peek,
    x_half=jw * 0.49,
    y_back_lo=y_l_bot,
    y_back_hi=y_l_bot + 0.0020,
    y_tip_lo=y_l_bot + 0.0008,
    y_tip_hi=y_l_bot + l_tip_t + 0.0003,
    z0=z_l_bevel,
    z1=z_l_tip,
    bevel=0.0009,
)
obj_l_peek = make_obj("jaw_lower_peek_vis", bm_l_peek)
export_obj(obj_l_peek, mesh_dir / "jaw_lower_peek_vis.obj", crease_deg=36.0)

# 2c. Inner FKM wave-corrugated capstan liner + 3 rounded transverse ribs
bm_l_fkm = bmesh.new()
# Thin vulcanized FKM base backing along inner jaw face
add_beveled_box(
    bm_l_fkm,
    (0.0, -y_in + 0.0006, z_rail + 0.058),
    (rw, 0.0012, 0.066),
    bevel=0.0004,
    segments=2,
)
for k in range(3):
    rz = z_rail + float(J[f"lower_rib_dz_{k}"])
    add_capsule_x(bm_l_fkm, (0.0, -ry, rz), rr, rw * 0.5 - rr, segs=24, rings=8)
obj_l_fkm = make_obj("jaw_lower_fkm_vis", bm_l_fkm)
export_obj(obj_l_fkm, mesh_dir / "jaw_lower_fkm_vis.obj", crease_deg=45.0)

# 2d. Lateral anti-scratch silicone cheek pads on +/-X flanks of lower jaw
bm_l_cheeks = bmesh.new()
for sgn in (-1.0, 1.0):
    add_beveled_box(
        bm_l_cheeks,
        (sgn * (jw * 0.5 + ct * 0.5 - 0.0004), (y_l_bot - y_in) * 0.5, z_rail + 0.058),
        (ct, lt + 0.001, 0.068),
        bevel=0.0020,
        segments=3,
    )
obj_l_cheeks = make_obj("jaw_lower_silicone_vis", bm_l_cheeks)
export_obj(obj_l_cheeks, mesh_dir / "jaw_lower_silicone_vis.obj", crease_deg=40.0)

# 2e. Lower jaw collision hulls (PEEK outer spatula recessed behind FKM inner liner!)
bm_l_blade_col = bmesh.new()
add_tapered_wedge(
    bm_l_blade_col,
    x_half=jw * 0.5,
    y_back_lo=y_l_bot,
    y_back_hi=-y_in - 0.0006,
    y_tip_lo=y_l_bot + 0.0008,
    y_tip_hi=y_l_bot + l_tip_t,
    z0=z_start,
    z1=z_l_tip,
    bevel=0.0008,
)
obj_l_blade_col = make_obj("jaw_lower_blade_col", bm_l_blade_col)
export_convex_hull(obj_l_blade_col, mesh_dir / "jaw_lower_blade_col.obj", max_verts=48)


# =========================================================================
# 3. UPPER SOFT-SPIN PALM + WAVE JAW (finger2_link, +Y side)
# =========================================================================
umt = float(J["upper_metal_thick"])
pt = float(J["palm_thick"])
pc = float(J["palm_crown"])
pw = float(J["palm_w"])
pl = float(J["palm_len"])
z_u_nose = z_rail + float(J["upper_nose_dz"])
z_palm_lo = z_rail + 0.024
y_u_metal_hi = y_in + umt  # +0.0110 m

# 3a. 7075-Al upper jaw mounting neck + rigid backing plate
bm_u_alu = bmesh.new()
add_beveled_box(
    bm_u_alu,
    (0.0, 0.0110, z_rail + 0.012),
    (jw * 0.74, 0.0125, 0.024),
    bevel=0.002,
    segments=3,
)
add_beveled_box(
    bm_u_alu,
    (0.0, y_in + umt * 0.5, z_rail + 0.060),
    (jw, umt, 0.084),
    bevel=0.0018,
    segments=3,
)
obj_u_alu = make_obj("jaw_upper_alu_vis", bm_u_alu)
export_obj(obj_u_alu, mesh_dir / "jaw_upper_alu_vis.obj", crease_deg=34.0)

# 3b. Inner FKM staggered wave ribs (offset +11 mm along Z from lower jaw)
bm_u_fkm = bmesh.new()
add_beveled_box(
    bm_u_fkm,
    (0.0, y_in - 0.0006, z_rail + 0.069),
    (rw, 0.0012, 0.066),
    bevel=0.0004,
    segments=2,
)
for k in range(3):
    rz = z_rail + float(J[f"upper_rib_dz_{k}"])
    add_capsule_x(bm_u_fkm, (0.0, +ry, rz), rr, rw * 0.5 - rr, segs=24, rings=8)
obj_u_fkm = make_obj("jaw_upper_fkm_vis", bm_u_fkm)
export_obj(obj_u_fkm, mesh_dir / "jaw_upper_fkm_vis.obj", crease_deg=45.0)

# 3c. Dorsal 54 cm^2 crowned Shore A 45 Silicone Soft-Spin Palm + Wrap-Around Nose + Lateral Cheeks
bm_u_palm = bmesh.new()
add_crowned_palm_pad(
    bm_u_palm,
    width_x=pw,
    length_z=pl,
    z_lo=z_palm_lo,
    y_base=y_u_metal_hi - 0.0004,
    thick=pt,
    crown=pc,
    nx=14,
    nz=16,
)
# Export dedicated palm pad convex hull BEFORE merging nose/cheeks so palm collider is ultra-clean!
obj_u_palm_only = make_obj("jaw_upper_palm_only", bm_u_palm)
export_convex_hull(obj_u_palm_only, mesh_dir / "jaw_upper_palm_col.obj", max_verts=64)

# Build complete upper silicone visual assembly (palm + wrap-around rounded front nose + lateral cheeks)
bm_u_sil = bmesh.new()
bm_u_sil.from_mesh(obj_u_palm_only.data)
# Rounded soft nose bumper wrapping front tip (z_rail + 98..110 mm, completely covers aluminum front edge)
add_capsule_x(
    bm_u_sil,
    (0.0, y_in + 0.0055, z_u_nose - 0.0065),
    0.0065,
    pw * 0.5 - 0.0065,
    segs=24,
    rings=8,
)
# Lateral anti-scratch silicone cheek pads on +/-X flanks
for sgn in (-1.0, 1.0):
    add_beveled_box(
        bm_u_sil,
        (sgn * (jw * 0.5 + ct * 0.5 - 0.0004), y_in + (umt + pt * 0.72) * 0.5, z_rail + 0.062),
        (ct, umt + pt * 0.72, 0.072),
        bevel=0.0022,
        segments=3,
    )
obj_u_sil = make_obj("jaw_upper_silicone_vis", bm_u_sil)
export_obj(obj_u_sil, mesh_dir / "jaw_upper_silicone_vis.obj", crease_deg=45.0)
bpy.data.objects.remove(obj_u_palm_only, do_unlink=True)

print("[blender-gripper] exported all visual and collision OBJs to", mesh_dir)
'''


def _write_standalone_model_xml(out_dir: Path, variant: str) -> Path:
    """Write standalone MuJoCo-standards-compliant model.xml for the FlexSpin-Deflash gripper."""
    v = VARIANT_SPECS[variant]
    j = JAW_PARAMS
    z_rail = float(v["z_rail"])
    lo = float(v["stroke_half_open"])
    hi = float(v["stroke_half_closed"])
    fmax = float(v["max_force_n"])

    jw = j["jaw_width"]
    ct = j["cheek_thick"]
    rw = j["rib_width"]
    rr = j["rib_radius"]
    ry = j["rib_y_offset"]
    y_in = j["inner_plate_y"]
    lt = j["lower_thick"]
    umt = j["upper_metal_thick"]
    pt = j["palm_thick"]
    pc = j["palm_crown"]
    y_l_bot = -(y_in + lt)
    half_cap = rw * 0.5 - rr

    lower_rib_lines = []
    for k in range(3):
        rz = z_rail + j[f"lower_rib_dz_{k}"]
        lower_rib_lines.append(
            f'        <geom name="jaw_lower_wave_rib_{k}_col" class="wave_rib" type="capsule"\n'
            f'              fromto="{-half_cap:.5f} {-ry:.5f} {rz:.5f} {half_cap:.5f} {-ry:.5f} {rz:.5f}"\n'
            f'              size="{rr:.5f}" mass="0.008"/>'
        )
    upper_rib_lines = []
    for k in range(3):
        rz = z_rail + j[f"upper_rib_dz_{k}"]
        upper_rib_lines.append(
            f'        <geom name="jaw_upper_wave_rib_{k}_col" class="wave_rib" type="capsule"\n'
            f'              fromto="{-half_cap:.5f} {+ry:.5f} {rz:.5f} {half_cap:.5f} {+ry:.5f} {rz:.5f}"\n'
            f'              size="{rr:.5f}" mass="0.008"/>'
        )

    palm_y_apex = y_in + umt + pt + pc
    palm_z_mid = z_rail + 0.024 + j["palm_len"] * 0.5
    tcp_z = z_rail + j["tcp_dz"]
    nose_z = z_rail + j["upper_nose_dz"] - 0.0065
    nose_half = j["palm_w"] * 0.5 - 0.0065

    xml = f"""<mujoco model="flexspin_deflash_{variant}">
  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>

  <default>
    <default class="flexspin_gripper">
      <joint damping="2.5" armature="0.02" frictionloss="0.05"/>
      <default class="visual">
        <geom group="2" type="mesh" contype="0" conaffinity="0" density="0" mass="0"/>
      </default>
      <default class="base_col">
        <geom group="3" contype="1" conaffinity="13" condim="4"
              friction="0.55 0.012 0.002" solref="0.010 1" solimp="0.92 0.98 0.001"
              rgba="0.25 0.55 0.90 0.45"/>
      </default>
      <default class="spatula_col">
        <geom group="3" contype="1" conaffinity="13" condim="4"
              friction="0.18 0.005 0.001" solref="0.010 1" solimp="0.92 0.98 0.001"
              rgba="0.90 0.80 0.35 0.50"/>
      </default>
      <default class="wave_rib">
        <geom group="3" contype="1" conaffinity="13" condim="4"
              friction="1.65 0.045 0.005" solref="0.008 1" solimp="0.95 0.99 0.001"
              rgba="0.95 0.45 0.15 0.55"/>
      </default>
      <default class="silicone_pad">
        <geom group="3" contype="1" conaffinity="13" condim="4"
              friction="1.15 0.035 0.004" solref="0.022 1" solimp="0.88 0.96 0.002"
              rgba="0.18 0.78 0.45 0.50"/>
      </default>
    </default>
  </default>

  <asset>
    <texture name="flexspin_silicone_rgb" type="2d" file="flexspin_silicone_albedo.png" colorspace="sRGB"/>
    <texture name="flexspin_silicone_nrm" type="2d" file="flexspin_silicone_normal.png" colorspace="linear"/>
    <texture name="flexspin_silicone_orm" type="2d" file="flexspin_silicone_orm.png" colorspace="linear"/>
    <material name="flexspin_silicone_mat" rgba="1 1 1 1" specular="0.18" shininess="0.22" roughness="1.0" metallic="1.0">
      <layer texture="flexspin_silicone_rgb" role="rgb"/>
      <layer texture="flexspin_silicone_nrm" role="normal"/>
      <layer texture="flexspin_silicone_orm" role="orm"/>
    </material>

    <texture name="flexspin_housing_rgb" type="2d" file="flexspin_housing_albedo.png" colorspace="sRGB"/>
    <texture name="flexspin_housing_nrm" type="2d" file="flexspin_housing_normal.png" colorspace="linear"/>
    <texture name="flexspin_housing_orm" type="2d" file="flexspin_housing_orm.png" colorspace="linear"/>
    <material name="flexspin_housing_mat" rgba="1 1 1 1" specular="0.45" shininess="0.55" roughness="1.0" metallic="1.0">
      <layer texture="flexspin_housing_rgb" role="rgb"/>
      <layer texture="flexspin_housing_nrm" role="normal"/>
      <layer texture="flexspin_housing_orm" role="orm"/>
    </material>

    <texture name="flexspin_alu7075_rgb" type="2d" file="flexspin_alu7075_albedo.png" colorspace="sRGB"/>
    <texture name="flexspin_alu7075_nrm" type="2d" file="flexspin_alu7075_normal.png" colorspace="linear"/>
    <texture name="flexspin_alu7075_orm" type="2d" file="flexspin_alu7075_orm.png" colorspace="linear"/>
    <material name="flexspin_alu7075_mat" rgba="1 1 1 1" specular="0.62" shininess="0.68" roughness="1.0" metallic="1.0">
      <layer texture="flexspin_alu7075_rgb" role="rgb"/>
      <layer texture="flexspin_alu7075_nrm" role="normal"/>
      <layer texture="flexspin_alu7075_orm" role="orm"/>
    </material>

    <texture name="flexspin_fkm_rgb" type="2d" file="flexspin_fkm_albedo.png" colorspace="sRGB"/>
    <texture name="flexspin_fkm_nrm" type="2d" file="flexspin_fkm_normal.png" colorspace="linear"/>
    <texture name="flexspin_fkm_orm" type="2d" file="flexspin_fkm_orm.png" colorspace="linear"/>
    <material name="flexspin_fkm_mat" rgba="1 1 1 1" specular="0.14" shininess="0.18" roughness="1.0" metallic="1.0">
      <layer texture="flexspin_fkm_rgb" role="rgb"/>
      <layer texture="flexspin_fkm_nrm" role="normal"/>
      <layer texture="flexspin_fkm_orm" role="orm"/>
    </material>

    <texture name="flexspin_peek_rgb" type="2d" file="flexspin_peek_albedo.png" colorspace="sRGB"/>
    <texture name="flexspin_peek_nrm" type="2d" file="flexspin_peek_normal.png" colorspace="linear"/>
    <texture name="flexspin_peek_orm" type="2d" file="flexspin_peek_orm.png" colorspace="linear"/>
    <material name="flexspin_peek_mat" rgba="1 1 1 1" specular="0.34" shininess="0.44" roughness="1.0" metallic="1.0">
      <layer texture="flexspin_peek_rgb" role="rgb"/>
      <layer texture="flexspin_peek_nrm" role="normal"/>
      <layer texture="flexspin_peek_orm" role="orm"/>
    </material>

    <material name="flexspin_led_mat" rgba="0.15 0.88 0.62 1" emission="0.65" roughness="0.22" metallic="0.0"/>

    <mesh name="base_housing_vis" file="base_housing_vis.obj" inertia="shell"/>
    <mesh name="base_rail_vis" file="base_rail_vis.obj" inertia="shell"/>
    <mesh name="base_dorsal_bumper_vis" file="base_dorsal_bumper_vis.obj" inertia="shell"/>
    <mesh name="base_led_vis" file="base_led_vis.obj" inertia="shell"/>
    <mesh name="jaw_lower_alu_vis" file="jaw_lower_alu_vis.obj" inertia="shell"/>
    <mesh name="jaw_lower_peek_vis" file="jaw_lower_peek_vis.obj" inertia="shell"/>
    <mesh name="jaw_lower_fkm_vis" file="jaw_lower_fkm_vis.obj" inertia="shell"/>
    <mesh name="jaw_lower_silicone_vis" file="jaw_lower_silicone_vis.obj" inertia="shell"/>
    <mesh name="jaw_lower_blade_col" file="jaw_lower_blade_col.obj" maxhullvert="48"/>
    <mesh name="jaw_upper_alu_vis" file="jaw_upper_alu_vis.obj" inertia="shell"/>
    <mesh name="jaw_upper_fkm_vis" file="jaw_upper_fkm_vis.obj" inertia="shell"/>
    <mesh name="jaw_upper_silicone_vis" file="jaw_upper_silicone_vis.obj" inertia="shell"/>
    <mesh name="jaw_upper_palm_col" file="jaw_upper_palm_col.obj" maxhullvert="64"/>
  </asset>

  <worldbody>
    <body name="flexspin_deflash_{variant}" childclass="flexspin_gripper">
      <geom name="base_housing_visual" class="visual" mesh="base_housing_vis" material="flexspin_housing_mat"/>
      <geom name="base_rail_visual" class="visual" mesh="base_rail_vis" material="flexspin_alu7075_mat"/>
      <geom name="base_dorsal_bumper_visual" class="visual" mesh="base_dorsal_bumper_vis" material="flexspin_silicone_mat"/>
      <geom name="base_led_visual" class="visual" mesh="base_led_vis" material="flexspin_led_mat"/>
      <geom name="base_housing_col" class="base_col" type="box"
            pos="0 {float(v['base_y_off']):.5f} {float(v['base_z_body']) * 0.5:.5f}"
            size="{float(v['base_w']) * 0.5:.5f} {float(v['base_d']) * 0.5:.5f} {float(v['base_z_body']) * 0.5:.5f}"
            mass="{float(v['base_mass_kg']) * 0.76:.3f}"/>
      <geom name="base_rail_col" class="base_col" type="box"
            pos="0 {float(v['base_y_off']):.5f} {(float(v['base_z_body']) + z_rail) * 0.5:.5f}"
            size="{float(v['base_w']) * 0.43:.5f} {(float(v['base_d']) + 0.004) * 0.5:.5f} {(z_rail - float(v['base_z_body'])) * 0.5:.5f}"
            mass="{float(v['base_mass_kg']) * 0.21:.3f}"/>
      <geom name="base_dorsal_bumper_col" class="silicone_pad" type="box"
            pos="0 {float(v['base_y_off']) + float(v['base_d']) * 0.5 + 0.0028:.5f} {(float(v['base_z_flange']) + 0.008 + z_rail) * 0.5:.5f}"
            size="{float(v['base_w']) * 0.46:.5f} 0.0033 {(z_rail - float(v['base_z_flange']) - 0.008) * 0.5:.5f}"
            mass="{float(v['base_mass_kg']) * 0.03:.3f}"/>

      <site name="tcp_site" group="4" type="sphere" pos="0 0 {tcp_z:.5f}" size="0.006" rgba="0.95 0.25 0.25 0.45"/>

      <!-- Lower Spatula + Wave Jaw (-Y side; slides +Y to close) -->
      <body name="jaw_lower">
        <joint name="jaw_lower_slide" type="slide" axis="0 1 0" range="{lo:.4f} {hi:.4f}"/>
        <geom name="jaw_lower_alu_visual" class="visual" mesh="jaw_lower_alu_vis" material="flexspin_alu7075_mat"/>
        <geom name="jaw_lower_peek_visual" class="visual" mesh="jaw_lower_peek_vis" material="flexspin_peek_mat"/>
        <geom name="jaw_lower_fkm_visual" class="visual" mesh="jaw_lower_fkm_vis" material="flexspin_fkm_mat"/>
        <geom name="jaw_lower_silicone_visual" class="visual" mesh="jaw_lower_silicone_vis" material="flexspin_silicone_mat"/>

        <geom name="jaw_lower_neck_col" class="base_col" type="box"
              pos="0 {-(y_in + lt * 0.5):.5f} {z_rail + 0.012:.5f}" size="{jw * 0.38:.5f} {lt * 0.48:.5f} 0.0115" mass="0.021"/>
        <geom name="jaw_lower_spatula_col" class="spatula_col" type="mesh" mesh="jaw_lower_blade_col" mass="0.020"/>
        <geom name="jaw_lower_fkm_liner_col" class="wave_rib" type="box"
              pos="0 -0.00380 {z_rail + 0.062:.5f}" size="{rw * 0.5:.5f} 0.00100 0.0360" mass="0.006"/>
{chr(10).join(lower_rib_lines)}
        <geom name="jaw_lower_cheek_pos_x_col" class="silicone_pad" type="box"
              pos="{jw * 0.5 + ct * 0.5 - 0.0004:.5f} {(y_l_bot - y_in) * 0.5:.5f} {z_rail + 0.058:.5f}"
              size="{ct * 0.5:.5f} {(lt + 0.001) * 0.5:.5f} 0.0340" mass="0.007"/>
        <geom name="jaw_lower_cheek_neg_x_col" class="silicone_pad" type="box"
              pos="{-(jw * 0.5 + ct * 0.5 - 0.0004):.5f} {(y_l_bot - y_in) * 0.5:.5f} {z_rail + 0.058:.5f}"
              size="{ct * 0.5:.5f} {(lt + 0.001) * 0.5:.5f} 0.0340" mass="0.007"/>
      </body>

      <!-- Upper Soft-Spin Silicone Palm + Wave Jaw (+Y side; slides -Y to close) -->
      <body name="jaw_upper">
        <joint name="jaw_upper_slide" type="slide" axis="0 -1 0" range="{lo:.4f} {hi:.4f}"/>
        <geom name="jaw_upper_alu_visual" class="visual" mesh="jaw_upper_alu_vis" material="flexspin_alu7075_mat"/>
        <geom name="jaw_upper_fkm_visual" class="visual" mesh="jaw_upper_fkm_vis" material="flexspin_fkm_mat"/>
        <geom name="jaw_upper_silicone_visual" class="visual" mesh="jaw_upper_silicone_vis" material="flexspin_silicone_mat"/>

        <geom name="jaw_upper_neck_col" class="base_col" type="box"
              pos="0 0.0110 {z_rail + 0.012:.5f}" size="{jw * 0.36:.5f} 0.0062 0.0115" mass="0.022"/>
        <geom name="jaw_upper_backing_col" class="base_col" type="box"
              pos="0 {y_in + umt * 0.5:.5f} {z_rail + 0.060:.5f}"
              size="{jw * 0.49:.5f} {umt * 0.48:.5f} 0.0410" mass="0.015"/>
        <geom name="jaw_upper_fkm_liner_col" class="wave_rib" type="box"
              pos="0 +0.00380 {z_rail + 0.062:.5f}" size="{rw * 0.5:.5f} 0.00100 0.0360" mass="0.006"/>
{chr(10).join(upper_rib_lines)}
        <geom name="jaw_upper_palm_pad_col" class="silicone_pad" type="mesh" mesh="jaw_upper_palm_col" mass="0.016"/>
        <geom name="jaw_upper_nose_bumper_col" class="silicone_pad" type="capsule"
              fromto="{-nose_half:.5f} {y_in + 0.0055:.5f} {nose_z:.5f} {nose_half:.5f} {y_in + 0.0055:.5f} {nose_z:.5f}"
              size="0.0065" mass="0.006"/>
        <geom name="jaw_upper_cheek_pos_x_col" class="silicone_pad" type="box"
              pos="{jw * 0.5 + ct * 0.5 - 0.0004:.5f} {y_in + (umt + pt * 0.72) * 0.5:.5f} {z_rail + 0.062:.5f}"
              size="{ct * 0.5:.5f} {(umt + pt * 0.72) * 0.5:.5f} 0.0360" mass="0.003"/>
        <geom name="jaw_upper_cheek_neg_x_col" class="silicone_pad" type="box"
              pos="{-(jw * 0.5 + ct * 0.5 - 0.0004):.5f} {y_in + (umt + pt * 0.72) * 0.5:.5f} {z_rail + 0.062:.5f}"
              size="{ct * 0.5:.5f} {(umt + pt * 0.72) * 0.5:.5f} 0.0360" mass="0.003"/>

        <site name="palm_site" group="4" type="box" pos="0 {palm_y_apex:.5f} {palm_z_mid:.5f}"
              size="0.034 0.002 0.035" rgba="0.15 0.85 0.50 0.40"/>
      </body>
    </body>
  </worldbody>

  <contact>
    <exclude body1="flexspin_deflash_{variant}" body2="jaw_lower"/>
    <exclude body1="flexspin_deflash_{variant}" body2="jaw_upper"/>
    <exclude body1="jaw_lower" body2="jaw_upper"/>
  </contact>

  <actuator>
    <position name="jaw_lower_act" joint="jaw_lower_slide" kp="45000" dampratio="1.2"
              ctrlrange="{lo:.4f} {hi:.4f}" forcerange="{-fmax:.1f} {fmax:.1f}"/>
    <position name="jaw_upper_act" joint="jaw_upper_slide" kp="45000" dampratio="1.2"
              ctrlrange="{lo:.4f} {hi:.4f}" forcerange="{-fmax:.1f} {fmax:.1f}"/>
  </actuator>
</mujoco>
"""
    model_path = out_dir / "model.xml"
    model_path.write_text(xml, encoding="utf-8")

    meta = {
        "variant": variant,
        "spec": v,
        "jaw": j,
        "z_rail": z_rail,
        "tcp_pos": [0.0, 0.0, round(tcp_z, 5)],
        "palm_site_pos": [0.0, round(palm_y_apex, 5), round(palm_z_mid, 5)],
        "palm_area_full_m2": round(j["palm_w"] * j["palm_len"], 6),
        "palm_area_effective_m2": 0.0015,  # conservative 28% curved-wall patch (15 cm^2)
        "cheek_area_full_m2": round(0.070 * 0.031, 6),
        "total_length_m": round(z_rail + j["upper_nose_dz"], 4),
        "total_mass_kg": round(
            float(v["base_mass_kg"])
            + float(v["jaw_lower_mass_kg"])
            + float(v["jaw_upper_mass_kg"]),
            4,
        ),
        "clear_opening_m": round(2.0 * abs(lo) + 2.0 * y_in, 4),
    }
    (out_dir / "gripper_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return model_path


def _render_inspection_sheet(model_xml: Path, out_png: Path, variant: str) -> None:
    """Render a 6-panel inspection sheet (closed/open visual PBR + translucent collision overlay)."""
    import mujoco

    # Wrap pure model.xml in an in-memory studio spec so Filament/Classic shows clean studio lighting
    spec = mujoco.MjSpec.from_file(str(model_xml))
    spec.option.timestep = 0.002
    spec.visual.headlight.diffuse = [0.65, 0.67, 0.70]
    spec.visual.headlight.ambient = [0.35, 0.36, 0.38]
    spec.visual.headlight.specular = [0.40, 0.42, 0.45]
    spec.visual.global_.offwidth = 1600
    spec.visual.global_.offheight = 1200
    sky = spec.add_texture(
        name="insp_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.90, 0.92, 0.95],
        rgb2=[0.74, 0.78, 0.84],
        width=128,
        height=128,
    )
    _ = sky
    model = spec.compile()
    data = mujoco.MjData(model)

    v = VARIANT_SPECS[variant]
    q_open = float(v["stroke_half_open"])
    q_closed = float(v["stroke_half_closed"])

    pw, ph = 520, 440
    rend = mujoco.Renderer(model, ph, pw)

    # 6 panels:
    #   Row 1 (Visual PBR): (1) Closed 3/4 Dorsal Silicone Palm, (2) Open 3/4 Wave Throat + Thin Spatula, (3) Open Side Profile (showing staggered wave ribs)
    #   Row 2 (Collision Group 3 Overlay): same 3 angles with group 3 enabled + group 2 semi-ghosted
    panels_cfg = [
        ("Closed: Dorsal Silicone Palm", q_closed, 42.0, -24.0, 0.42, [0, 0, 0.13], False),
        ("Open 76mm: Wave Throat + Spatula", q_open, -135.0, -22.0, 0.44, [0, 0, 0.14], False),
        ("Open Side: Staggered Wave Profile", q_open, 0.0, -5.0, 0.38, [0, 0, 0.16], False),
        ("Closed Col (Grp 3): Zero Metal Exp.", q_closed, 42.0, -24.0, 0.42, [0, 0, 0.13], True),
        ("Open Col (Grp 3): Non-Bridged Ribs", q_open, -135.0, -22.0, 0.44, [0, 0, 0.14], True),
        ("Side Col (Grp 3): 11mm Stagger Gap", q_open, 0.0, -5.0, 0.34, [0, 0, 0.175], True),
    ]

    imgs = []
    for _title, qval, az, el, dist, lookat, show_col in panels_cfg:
        data.qpos[:] = qval
        mujoco.mj_forward(model, data)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lookat
        cam.distance = dist
        cam.azimuth = az
        cam.elevation = el
        opt = mujoco.MjvOption()
        if show_col:
            opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]
            opt.sitegroup[:] = [0, 0, 0, 0, 1, 0]
            opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 1
        else:
            opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
            opt.sitegroup[:] = [0, 0, 0, 0, 0, 0]
        rend.update_scene(data, camera=cam, scene_option=opt)
        imgs.append(rend.render().copy())

    rend.close()
    row1 = np.hstack(imgs[:3])
    row2 = np.hstack(imgs[3:])
    grid = np.vstack([row1, row2])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_png)
    print(f"[gripper] saved 6-view inspection sheet to {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--variant",
        choices=tuple(VARIANT_SPECS.keys()),
        default="pgi140",
        help="Actuator base variant: pgi140 (Route A) or flexspin250 (Route B)",
    )
    ap.add_argument(
        "--out",
        default="feibian/tank_deflash/assets/gripper_flexspin",
        help="Output self-contained asset directory",
    )
    ap.add_argument(
        "--blender",
        default=DEFAULT_BLENDER,
        help="Path to headless Blender binary",
    )
    ap.add_argument(
        "--inspect-out",
        default="feibian/tank_deflash/out/flexspin_gripper_6view.png",
        help="Output path for 6-view visual+collision inspection PNG",
    )
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    mesh_dir = out_dir / "meshes"
    tex_dir = out_dir / "textures"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)

    _generate_pbr_textures(tex_dir, size=512)

    with tempfile.TemporaryDirectory(prefix="flexspin_bld_") as tmp:
        tmp_p = Path(tmp)
        cfg_json = tmp_p / "cfg.json"
        cfg_json.write_text(
            json.dumps(
                {
                    "mesh_dir": str(mesh_dir),
                    "variant": VARIANT_SPECS[args.variant],
                    "jaw": JAW_PARAMS,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        script_py = tmp_p / "build_meshes.py"
        script_py.write_text(_BLENDER_BUILD_SCRIPT, encoding="utf-8")
        cmd = [
            args.blender,
            "--background",
            "--python",
            str(script_py),
            "--",
            str(cfg_json),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        for line in res.stdout.splitlines():
            if line.startswith("[blender-gripper]"):
                print(line)
        if res.returncode != 0:
            raise RuntimeError(
                f"Blender mesh build failed (exit {res.returncode}):\n{res.stderr}\n{res.stdout}"
            )

    model_xml = _write_standalone_model_xml(out_dir, args.variant)

    # Compile verification + 6-view inspection render
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(model_xml))
    print(
        f"[gripper] compiled {model_xml} ({m.nbody} bodies, {m.njnt} joints, "
        f"{m.ngeom} geoms, total_mass={float(m.body_mass.sum()):.3f} kg)"
    )
    if args.inspect_out:
        _render_inspection_sheet(model_xml, Path(args.inspect_out).resolve(), args.variant)


if __name__ == "__main__":
    main()
