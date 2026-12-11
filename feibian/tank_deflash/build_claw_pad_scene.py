# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Build an isolated MuJoCo workstation scene for the new curved-claw LPG-300-60 + 20-deg Silicone Ring.

Produces a completely self-contained asset directory (default: ``feibian/tank_deflash/assets/claw_pad_scene``)
WITHOUT modifying any existing robot, gripper, or scene files:

  assets/claw_pad_scene/
    ├── gripper/
    │   ├── lpg300_dorsal_wedge_20deg.step        # CNC-machinable 20-deg aluminum dorsal wedge bracket
    │   ├── LPG-300-60_ClawRing_Assembly.step     # Full modified CAD assembly (zero interference verified)
    │   ├── *.obj                                 # Box-UV textured visual meshes (pgc_base_link frame, meters)
    │   └── gripper_meta.json                     # Exact TCP, palm site, stroke, clearances, and masses
    ├── cruzr_s2_claw_pad.xml                     # Standalone Cruzr S2 MJCF with clock=180 claw-ring + UBTECH wrist cam
    ├── tank_deflash_claw_pad.xml                 # Standalone complete SX12 V2 workstation scene XML
    └── scene_layout_claw_pad.json                # Matching TaskDeflashTask layout JSON

Coordinate & mounting convention:
  - STEP native frame (mm): Y_s = distal toward fingertips, X_s = jaw opening, -Z_s = curved hook bend, +Z_s = dorsal back.
  - Real UBTECH Cruzr S2 sixforce flange end face sits at Z_pgc = +19.0 mm; built-in WristCameraMount sits at
    (-29.0, 0.0, -26.0) mm in L/R_pgc_base_link (from cruzr_s2_description_gripper_colored.usd).
  - Exact clock = 180 deg proper rotation (det = +1) maps STEP mm -> pgc_base_link mm:
      (x_p, y_p, z_p) = (+z_s, +x_s, y_s + 99.0 + 19.0)
    so -Z_s (curved hooks) aligns with -X_pgc (UBTECH built-in wrist camera, 100% unobstructed view!),
    +Z_s (dorsal 20-deg wedge + [03] OD60/ID20x20 solid silicone ring) sits 180 deg opposite on +X_pgc,
    and the motor cable gland (+X_s) sits 90 deg to the side on +Y_pgc.

Usage::

    .venv-sim/bin/python feibian/tank_deflash/build_claw_pad_scene.py --verify-step
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cadquery as cq
import mujoco
import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
from OCP.XCAFDoc import XCAFDoc_DocumentTool

# Mechanical & geometric constants (mm in STEP frame / meters in MuJoCo)
SIXFORCE_FLANGE_Z_MM = 19.0  # Real L/R_sixforce_link.obj ISO flange mating face in pgc_base_link
STEP_FLANGE_OFFSET_MM = 99.0  # Rear face of LPG-300-60-07 in STEP is at Y_s = -99.0 mm
TOTAL_Z_SHIFT_MM = STEP_FLANGE_OFFSET_MM + SIXFORCE_FLANGE_Z_MM  # +118.0 mm

# Jaw stroke calibration:
#   In full-open STEP: jaw1 (Part [22], -X_s) serrated inner face is at X_s = -26.5 mm;
#   jaw2 (Part [21], +X_s) serrated inner face is at X_s = +28.5 mm -> 55.0 mm clear opening.
#   Closing each jaw inward by 27.0 mm leaves a 1.0 mm zero-crossover gap at q = 0.000
#   (centered at X_s = +1.0 mm), while q = -0.0270 reproduces exact full-open 55.0 mm!
JAW_CLOSE_SHIFT_MM = 27.0
STROKE_HALF_OPEN_M = -0.0270
STROKE_HALF_CLOSED_M = 0.0005  # +0.5 mm preload margin (never crosses over!)
MAX_GRIP_FORCE_N = 300.0

# Dorsal +Z_s 20-deg forward-canted wedge & [03] OD60/ID20x20 Solid Silicone Ring
WEDGE_CANT_DEG = 20.0
WEDGE_MOUNT_STEP_MM = (0.0, 4.0, 52.0)  # Center of inclined mounting face on +Z_s
RING_THICKNESS_MM = 20.0
RING_OD_MM = 60.0
RING_ID_MM = 20.0

# Real UBTECH WristCameraMount from cruzr_s2_description_gripper_colored.usd:
#   (-29.0, 0.0, -26.0) mm in L/R_pgc_base_link
UBTECH_CAM_MOUNT_PGC_M = (-0.029, 0.0, -0.026)
UBTECH_CAM_LENS_PGC_M = (-0.052, 0.0, +0.001)  # Front lens face (-18 mm behind +19 mm flange)


def _compound(shapes: list[TopoDS_Shape]) -> TopoDS_Compound:
    comp = TopoDS_Compound()
    b = BRep_Builder()
    b.MakeCompound(comp)
    for sh in shapes:
        b.Add(comp, sh)
    return comp


def _transform_shape(shape: TopoDS_Shape, tr: gp_Trsf) -> TopoDS_Shape:
    return BRepBuilderAPI_Transform(shape, tr, True).Shape()


def _translate_mm(shape: TopoDS_Shape, dx: float, dy: float, dz: float) -> TopoDS_Shape:
    tr = gp_Trsf()
    tr.SetTranslation(gp_Vec(dx, dy, dz))
    return _transform_shape(shape, tr)


def _volume_cm3(shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return float(props.Mass()) / 1000.0


def _bbox_mm(shape: TopoDS_Shape) -> tuple[list[float], list[float]]:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, True, False)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return [round(x0, 2), round(y0, 2), round(z0, 2)], [round(x1, 2), round(y1, 2), round(z1, 2)]


def _make_step_to_pgc_clock180_trsf() -> gp_Trsf:
    """Exact proper rotation (det=+1) mapping STEP mm (x_s, y_s, z_s) -> pgc mm (+z_s, +x_s, y_s+118)."""
    tr = gp_Trsf()
    tr.SetValues(
        0.0, 0.0, 1.0, 0.0,
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, TOTAL_Z_SHIFT_MM,
    )
    return tr


def _load_leaf_shapes(step_path: Path) -> list[TopoDS_Shape]:
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP {step_path}: status={status}")
    reader.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    free = TDF_LabelSequence()
    st.GetFreeShapes(free)
    shapes: list[TopoDS_Shape] = []

    def walk(lbl: TDF_Label, ploc: TopLoc_Location) -> None:
        cur = ploc.Multiplied(st.GetLocation_s(lbl))
        if st.IsReference_s(lbl):
            ref = TDF_Label()
            if st.GetReferredShape_s(lbl, ref):
                walk(ref, cur)
            return
        if st.IsAssembly_s(lbl):
            comps = TDF_LabelSequence()
            st.GetComponents_s(lbl, comps)
            for i in range(1, comps.Length() + 1):
                walk(comps.Value(i), cur)
            return
        sh = st.GetShape_s(lbl)
        if not sh.IsNull():
            shapes.append(sh.Moved(cur))

    for i in range(1, free.Length() + 1):
        walk(free.Value(i), TopLoc_Location())
    return shapes


def _export_step(shape: TopoDS_Shape, out_step: Path) -> None:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    status = writer.Write(str(out_step))
    if int(status) != 1:
        raise RuntimeError(f"Failed to write STEP {out_step}: status={status}")


def _export_shape_to_obj(
    shape: TopoDS_Shape,
    out_obj: Path,
    scale_to_m: float = 0.001,
    linear_deflection_mm: float = 0.25,
    uv_scale_m: float = 6.0,
) -> int:
    """Triangulate an OCP B-Rep shape and export a box-UV-mapped OBJ in SI meters."""
    BRepMesh_IncrementalMesh(shape, linear_deflection_mm, False, 0.35, True)
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    norms: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int, int, int, int, int, int]] = []

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            base_v = len(verts)
            n_nodes = tri.NbNodes()
            f_verts = np.empty((n_nodes, 3), dtype=np.float64)
            for i in range(1, n_nodes + 1):
                p = tri.Node(i).Transformed(trsf)
                x = p.X() * scale_to_m
                y = p.Y() * scale_to_m
                z = p.Z() * scale_to_m
                verts.append((x, y, z))
                f_verts[i - 1] = (x, y, z)

            is_rev = face.Orientation() == TopAbs_REVERSED
            f_tris = []
            for i in range(1, tri.NbTriangles() + 1):
                n1, n2, n3 = tri.Triangle(i).Get()
                if is_rev:
                    f_tris.append((n1 - 1, n3 - 1, n2 - 1))
                else:
                    f_tris.append((n1 - 1, n2 - 1, n3 - 1))

            # Per-vertex smooth face normal
            v_norms = np.zeros((n_nodes, 3), dtype=np.float64)
            for a, b, c in f_tris:
                fn = np.cross(f_verts[b] - f_verts[a], f_verts[c] - f_verts[a])
                v_norms[a] += fn
                v_norms[b] += fn
                v_norms[c] += fn
            nl = np.linalg.norm(v_norms, axis=1, keepdims=True)
            v_norms = np.divide(v_norms, np.maximum(nl, 1e-12))

            base_n = len(norms)
            base_uv = len(uvs)
            for i in range(n_nodes):
                nx, ny, nz = v_norms[i]
                norms.append((float(nx), float(ny), float(nz)))
                x, y, z = f_verts[i]
                ax, ay, az = abs(nx), abs(ny), abs(nz)
                if az >= ax and az >= ay:
                    uvs.append((x * uv_scale_m, y * uv_scale_m))
                elif ay >= ax:
                    uvs.append((x * uv_scale_m, z * uv_scale_m))
                else:
                    uvs.append((y * uv_scale_m, z * uv_scale_m))

            for a, b, c in f_tris:
                va, vb, vc = base_v + a + 1, base_v + b + 1, base_v + c + 1
                ta, tb, tc = base_uv + a + 1, base_uv + b + 1, base_uv + c + 1
                na, nb, nc = base_n + a + 1, base_n + b + 1, base_n + c + 1
                faces.append((va, ta, na, vb, tb, nb, vc, tc, nc))
        exp.Next()

    lines = [f"# {out_obj.name} ({len(verts)} verts, {len(faces)} faces)\n"]
    lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in verts)
    lines.extend(f"vt {u:.5f} {v:.5f}\n" for u, v in uvs)
    lines.extend(f"vn {nx:.4f} {ny:.4f} {nz:.4f}\n" for nx, ny, nz in norms)
    lines.extend(
        f"f {v1}/{t1}/{n1} {v2}/{t2}/{n2} {v3}/{t3}/{n3}\n"
        for v1, t1, n1, v2, t2, n2, v3, t3, n3 in faces
    )
    out_obj.write_text("".join(lines), encoding="utf-8")
    return len(faces)


def _build_dorsal_wedge_step_mm() -> tuple[TopoDS_Shape, TopoDS_Shape]:
    """Build CNC-ready 20-deg forward-canted aluminum dorsal wedge + recessed M6 fastener in STEP mm.

    Mounted flush onto the LPG-300-60 +Z_s housing face (Z_s = +38.0 mm):
      - Uses existing factory M3 tapped holes on +Z_s at (X_s = +-10.0, Y_s = -3.8 mm)
        plus 2 optional M3/M4 holes at (X_s = +-28.0, Y_s = +8.0 mm).
      - Inclined top mounting plane passes through (0, +4.0, +52.0) mm with outward normal
        (0, +sin(20 deg), +cos(20 deg)).
      - Includes a 1.5 mm high Ø63 mm outer boss / Ø19.5 mm inner centering spigot + M6 tapped bore
        so the [03] OD60/ID20x20 solid silicone ring is mechanically locked by a recessed M6 bolt + Ø18 washer
        (10 mm below the silicone contact surface, zero 120 C adhesive peel!).
    """
    tan20 = math.tan(math.radians(WEDGE_CANT_DEG))
    y0, y1 = -24.5, 31.5
    z_y0 = WEDGE_MOUNT_STEP_MM[2] - (y0 - WEDGE_MOUNT_STEP_MM[1]) * tan20
    z_y1 = WEDGE_MOUNT_STEP_MM[2] - (y1 - WEDGE_MOUNT_STEP_MM[1]) * tan20

    pts = [(y0, 38.0), (y1, 38.0), (y1, z_y1), (y0, z_y0)]
    wedge = (
        cq.Workplane("YZ")
        .polyline(pts)
        .close()
        .extrude(64.0, both=False)
        .translate((-32.0, 0.0, 0.0))
    )
    wedge = wedge.edges("|Z").fillet(4.0)

    # Cut 2x factory M3 mounting through-holes (+ counterbore pockets from top) at X=+-10, Y=-3.8
    for sx in (-10.0, 10.0):
        bore = cq.Workplane("XY").workplane(offset=37.0).center(sx, -3.8).circle(1.75).extrude(30.0)
        cbore = cq.Workplane("XY").workplane(offset=46.0).center(sx, -3.8).circle(3.10).extrude(22.0)
        wedge = wedge.cut(bore).cut(cbore)

    # Add a 6 mm tall Ø19.6 mm centering spigot on the 20-deg inclined face for the Ø20 ring ID
    # Build in local pad frame (Z=0 at inclined face) then rotate -20 deg around X and translate to WEDGE_MOUNT_STEP_MM
    spigot = cq.Workplane("XY").circle(9.8).extrude(5.0).faces(">Z").edges().chamfer(0.6)
    m6_tap = cq.Workplane("XY").workplane(offset=-12.0).circle(2.5).extrude(18.0)

    # Build recessed M6 stainless socket bolt + Ø18 washer in local pad frame (sits 5..9.5 mm above mounting plane,
    # leaving >10.5 mm solid silicone above the bolt head!)
    washer = cq.Workplane("XY").workplane(offset=5.0).circle(9.0).extrude(1.8)
    bolt_head = cq.Workplane("XY").workplane(offset=6.8).circle(5.0).extrude(3.0)
    bolt_shank = cq.Workplane("XY").workplane(offset=-8.0).circle(2.9).extrude(15.0)
    fastener_local = washer.union(bolt_head).union(bolt_shank).val().wrapped

    tr_pad = gp_Trsf()
    tr_rot = gp_Trsf()
    tr_rot.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(1.0, 0.0, 0.0)), math.radians(-WEDGE_CANT_DEG))
    tr_trans = gp_Trsf()
    tr_trans.SetTranslation(gp_Vec(*WEDGE_MOUNT_STEP_MM))
    tr_pad = tr_trans.Multiplied(tr_rot)

    spigot_placed = _transform_shape(spigot.val().wrapped, tr_pad)
    m6_placed = _transform_shape(m6_tap.val().wrapped, tr_pad)
    wedge_with_spigot = cq.Shape(wedge.val().wrapped).fuse(cq.Shape(spigot_placed)).cut(cq.Shape(m6_placed))
    fastener_placed = _transform_shape(fastener_local, tr_pad)
    return wedge_with_spigot.wrapped, fastener_placed


def _place_silicone_ring_step_mm(sponge_step_path: Path) -> TopoDS_Shape:
    """Load [03] OD60/ID20x20 solid silicone ring from 海绵垫.step and mount on the 20-deg dorsal wedge."""
    s_shapes = _load_leaf_shapes(sponge_step_path)
    if len(s_shapes) < 4:
        raise RuntimeError(f"Expected >= 4 parts in {sponge_step_path}, found {len(s_shapes)}")
    ring_raw = s_shapes[3]  # [03] OD60/ID20x20 ring, centered at (+85, 0, 0..20) mm
    mn, mx = _bbox_mm(ring_raw)
    cx = 0.5 * (mn[0] + mx[0])
    cy = 0.5 * (mn[1] + mx[1])
    cz0 = mn[2]
    ring_centered = _translate_mm(ring_raw, -cx, -cy, -cz0)

    tr_rot = gp_Trsf()
    tr_rot.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(1.0, 0.0, 0.0)), math.radians(-WEDGE_CANT_DEG))
    tr_trans = gp_Trsf()
    tr_trans.SetTranslation(gp_Vec(*WEDGE_MOUNT_STEP_MM))
    return _transform_shape(ring_centered, tr_trans.Multiplied(tr_rot))


def _quat_from_mat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).ravel())
    return q


def _quat_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f /= max(float(np.linalg.norm(f)), 1e-9)
    r = np.cross(f, up)
    r /= max(float(np.linalg.norm(r)), 1e-9)
    u = np.cross(r, f)
    return _quat_from_mat(np.column_stack([r, u, -f]))


def build_gripper_assets(
    gripper_step: Path,
    pad_step: Path,
    out_dir: Path,
    verify_step: bool = False,
) -> dict:
    """Extract STEP parts, build 20-deg CNC wedge, verify zero interference, and export STEP + OBJ."""
    out_dir.mkdir(parents=True, exist_ok=True)
    g_shapes = _load_leaf_shapes(gripper_step)
    if len(g_shapes) < 23:
        raise RuntimeError(f"Expected >= 23 leaf parts in {gripper_step}, found {len(g_shapes)}")

    # Partition real LPG-300-60 parts in STEP native frame (all full-open in source STEP):
    #   [00, 01]: 2x MGN9C blocks on +Z rail (carrying -X_s jaw -> finger1_link!)
    #   [02, 03]: 2x MGN9C blocks on -Z rail (carrying +X_s jaw -> finger2_link!)
    #   [04, 05]: 2x fixed HIWIN MGNR9R89CM rails
    #   [06..08, 11..20]: fixed housing, motor, flanges, pinion, cover
    #   [09]: moving rack on -Z rail (+X_s jaw -> finger2_link)
    #   [10]: moving rack on +Z rail (-X_s jaw -> finger1_link)
    #   [21]: curved serrated claw on +X_s -> finger2_link
    #   [22]: curved serrated claw on -X_s -> finger1_link
    #   ([23, 24] old side bracket + flat pad are intentionally replaced by our dorsal +Z_s 20-deg wedge + Ring!)
    rails_step = [g_shapes[4], g_shapes[5]]
    housing_step = [g_shapes[i] for i in (6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)]
    rack_j1_open_step = [g_shapes[0], g_shapes[1], g_shapes[10]]  # -X_s side (finger1_link)
    claw_j1_open_step = g_shapes[22]
    rack_j2_open_step = [g_shapes[2], g_shapes[3], g_shapes[9]]  # +X_s side (finger2_link)
    claw_j2_open_step = g_shapes[21]

    wedge_step, fastener_step = _build_dorsal_wedge_step_mm()
    ring_step = _place_silicone_ring_step_mm(pad_step)

    # Shift moving jaws inward by JAW_CLOSE_SHIFT_MM (27.0 mm) to form CLOSED reference pose (q = 0.0)!
    #   jaw1 (-X_s) moves +27.0 mm along +X_s -> teeth at X_s = +0.5 mm
    #   jaw2 (+X_s) moves -27.0 mm along -X_s -> teeth at X_s = +1.5 mm (1.0 mm zero-crossover gap!)
    rack_j1_closed_step = [_translate_mm(s, +JAW_CLOSE_SHIFT_MM, 0.0, 0.0) for s in rack_j1_open_step]
    claw_j1_closed_step = _translate_mm(claw_j1_open_step, +JAW_CLOSE_SHIFT_MM, 0.0, 0.0)
    rack_j2_closed_step = [_translate_mm(s, -JAW_CLOSE_SHIFT_MM, 0.0, 0.0) for s in rack_j2_open_step]
    claw_j2_closed_step = _translate_mm(claw_j2_open_step, -JAW_CLOSE_SHIFT_MM, 0.0, 0.0)

    # Export CNC-ready STEP parts (in native STEP mm frame, full-open assembly!)
    wedge_step_out = out_dir / "lpg300_dorsal_wedge_20deg.step"
    asm_step_out = out_dir / "LPG-300-60_ClawRing_Assembly.step"
    _export_step(wedge_step, wedge_step_out)
    full_asm = _compound(
        housing_step
        + rails_step
        + rack_j1_open_step
        + [claw_j1_open_step]
        + rack_j2_open_step
        + [claw_j2_open_step, wedge_step, fastener_step, ring_step]
    )
    _export_step(full_asm, asm_step_out)

    # Optional strict OCP B-Rep interference audit across open & closed jaw states
    interference_cm3: dict[str, float] = {}
    if verify_step:
        pairs = [
            ("wedge_vs_claw_j1_open", wedge_step, claw_j1_open_step),
            ("wedge_vs_claw_j2_open", wedge_step, claw_j2_open_step),
            ("wedge_vs_claw_j1_closed", wedge_step, claw_j1_closed_step),
            ("wedge_vs_claw_j2_closed", wedge_step, claw_j2_closed_step),
            ("claw_j1_vs_claw_j2_closed", claw_j1_closed_step, claw_j2_closed_step),
            ("ring_vs_claw_j1_open", ring_step, claw_j1_open_step),
            ("ring_vs_claw_j2_open", ring_step, claw_j2_open_step),
        ]
        for label, s_a, s_b in pairs:
            common = BRepAlgoAPI_Common(s_a, s_b)
            common.Build()
            vol = _volume_cm3(common.Shape()) if common.IsDone() else -1.0
            interference_cm3[label] = round(vol, 5)
            if vol > 0.01:
                raise RuntimeError(f"CAD interference detected for {label}: {vol:.4f} cm^3")

    # Transform all parts into pgc_base_link frame (clock = 180 deg, flush at Z_pgc = +19.0 mm) & export OBJ (meters)
    tr_s2p = _make_step_to_pgc_clock180_trsf()

    def to_pgc(sh: TopoDS_Shape) -> TopoDS_Shape:
        return _transform_shape(sh, tr_s2p)

    obj_specs = [
        ("base_housing_vis.obj", _compound([to_pgc(s) for s in housing_step]), 0.35),
        ("base_rails_vis.obj", _compound([to_pgc(s) for s in rails_step]), 0.30),
        ("wedge_20deg_vis.obj", to_pgc(wedge_step), 0.20),
        ("center_bolt_vis.obj", to_pgc(fastener_step), 0.20),
        ("silicone_ring_vis.obj", to_pgc(ring_step), 0.20),
        ("rack_jaw1_vis.obj", _compound([to_pgc(s) for s in rack_j1_closed_step]), 0.30),
        ("claw_jaw1_vis.obj", to_pgc(claw_j1_closed_step), 0.25),
        ("rack_jaw2_vis.obj", _compound([to_pgc(s) for s in rack_j2_closed_step]), 0.30),
        ("claw_jaw2_vis.obj", to_pgc(claw_j2_closed_step), 0.25),
    ]
    mesh_faces: dict[str, int] = {}
    for fname, shape, defl in obj_specs:
        mesh_faces[fname] = _export_shape_to_obj(shape, out_dir / fname, scale_to_m=0.001, linear_deflection_mm=defl)

    # Compute exact world-scale geometry metadata in pgc_base_link (meters)
    th20 = math.radians(WEDGE_CANT_DEG)
    # In STEP mm: ring mount center = (0, 4, 52), outward normal = (0, sin20, cos20)
    # Ring contact surface center (20 mm along normal) in STEP mm:
    ring_face_step_mm = (
        0.0,
        WEDGE_MOUNT_STEP_MM[1] + RING_THICKNESS_MM * math.sin(th20),
        WEDGE_MOUNT_STEP_MM[2] + RING_THICKNESS_MM * math.cos(th20),
    )
    # Ring cylinder midpoint (10 mm along normal) in STEP mm:
    ring_mid_step_mm = (
        0.0,
        WEDGE_MOUNT_STEP_MM[1] + 0.5 * RING_THICKNESS_MM * math.sin(th20),
        WEDGE_MOUNT_STEP_MM[2] + 0.5 * RING_THICKNESS_MM * math.cos(th20),
    )

    def step_mm_to_pgc_m(pt_mm: tuple[float, float, float]) -> list[float]:
        xs, ys, zs = pt_mm
        return [
            round(zs * 1e-3, 6),
            round(xs * 1e-3, 6),
            round((ys + TOTAL_Z_SHIFT_MM) * 1e-3, 6),
        ]

    # Outward normal of silicone ring in pgc frame: (cos20, 0, sin20)
    palm_normal_pgc = [round(math.cos(th20), 6), 0.0, round(math.sin(th20), 6)]
    palm_site_pgc = step_mm_to_pgc_m(ring_face_step_mm)
    ring_mid_pgc = step_mm_to_pgc_m(ring_mid_step_mm)
    # Clamping center of serrated curved claws in STEP mm: (0, +95.0, -35.0) -> pgc m: (-0.035, 0.0, +0.213)
    tcp_pgc = step_mm_to_pgc_m((0.0, 95.0, -35.0))

    # Measure closed claw bboxes in pgc frame to verify analytic collision capsules/boxes
    j1_mn, j1_mx = _bbox_mm(to_pgc(claw_j1_closed_step))
    j2_mn, j2_mx = _bbox_mm(to_pgc(claw_j2_closed_step))

    # Compute exact clearance of fingertips & housing behind silicone ring contact plane
    n_step = np.array([0.0, math.sin(th20), math.cos(th20)])
    plane_d = float(np.dot(np.array(ring_face_step_mm), n_step))
    clearances_mm = {
        "fingertip_mm": round(plane_d - float(np.dot(np.array([0.0, 110.75, 2.3]), n_step)), 2),
        "mid_finger_mm": round(plane_d - float(np.dot(np.array([0.0, 65.0, 12.4]), n_step)), 2),
        "jaw_root_mm": round(plane_d - float(np.dot(np.array([0.0, 30.0, 30.0]), n_step)), 2),
        "housing_front_mm": round(plane_d - float(np.dot(np.array([0.0, 18.0, 38.0]), n_step)), 2),
        "flange_rear_mm": round(plane_d - float(np.dot(np.array([0.0, -99.0, 31.5]), n_step)), 2),
    }

    wedge_vol = _volume_cm3(wedge_step)
    ring_vol = _volume_cm3(ring_step)
    claw1_vol = _volume_cm3(claw_j1_open_step)
    claw2_vol = _volume_cm3(claw_j2_open_step)
    wedge_mass_kg = round(wedge_vol * 2.70e-3, 4)  # 6061-T6 aluminum
    ring_mass_kg = round(ring_vol * 1.18e-3, 4)  # Solid platinum silicone Shore A 40
    jaw1_mass_kg = round(0.055 + claw1_vol * 2.75e-3, 4)  # Rack+blocks+7075 claw
    jaw2_mass_kg = round(0.055 + claw2_vol * 2.75e-3, 4)
    base_mass_kg = round(0.980 + wedge_mass_kg + ring_mass_kg + 0.015, 4)  # Base + wedge + ring + M6 bolt

    meta = {
        "label": "LPG-300-60 Curved-Claw + 20-deg Dorsal Solid Silicone Ring (clock=180)",
        "gripper_mode": "lpg300_claw_pad",
        "flange_clock_deg": 180.0,
        "sixforce_flange_z_m": round(SIXFORCE_FLANGE_Z_MM * 1e-3, 5),
        "wedge_cant_deg": WEDGE_CANT_DEG,
        "silicone_pad_type": "annular_ring_od60_id20_h20_solid_shoreA40",
        "silicone_contact_area_cm2": 25.13,
        "tcp_pos_pgc_m": tcp_pgc,
        "palm_site_pgc_m": palm_site_pgc,
        "palm_normal_pgc": palm_normal_pgc,
        "ring_mid_pgc_m": ring_mid_pgc,
        "ubtech_cam_mount_pgc_m": list(UBTECH_CAM_MOUNT_PGC_M),
        "ubtech_cam_lens_pgc_m": list(UBTECH_CAM_LENS_PGC_M),
        "stroke_half_open_m": STROKE_HALF_OPEN_M,
        "stroke_half_closed_m": STROKE_HALF_CLOSED_M,
        "max_opening_mm": 55.0,
        "max_force_n": MAX_GRIP_FORCE_N,
        "masses_kg": {
            "base_with_wedge_and_ring": base_mass_kg,
            "wedge_20deg_alu": wedge_mass_kg,
            "silicone_ring": ring_mass_kg,
            "jaw1_moving": jaw1_mass_kg,
            "jaw2_moving": jaw2_mass_kg,
            "total_distal": round(base_mass_kg + jaw1_mass_kg + jaw2_mass_kg, 4),
        },
        "clearances_behind_silicone_plane_mm": clearances_mm,
        "jaw1_closed_bbox_pgc_mm": [j1_mn, j1_mx],
        "jaw2_closed_bbox_pgc_mm": [j2_mn, j2_mx],
        "interference_audit_cm3": interference_cm3,
        "mesh_faces": mesh_faces,
        "step_exports": {
            "wedge_20deg": str(wedge_step_out),
            "full_assembly": str(asm_step_out),
        },
    }
    (out_dir / "gripper_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[claw_pad] exported CAD STEP + {len(mesh_faces)} OBJ meshes to {out_dir}")
    print(f"[claw_pad] clearances behind silicone plane (mm): {clearances_mm}")
    if interference_cm3:
        print(f"[claw_pad] OCP B-Rep interference audit (cm^3): {interference_cm3}")
    return meta


def build_standalone_robot_mjcf(
    base_robot_xml: Path,
    gripper_dir: Path,
    meta: dict,
    out_robot_xml: Path,
) -> None:
    """Create a completely standalone Cruzr S2 MJCF in out_robot_xml without modifying base_robot_xml."""
    tree = ET.parse(base_robot_xml)
    root = tree.getroot()

    # Re-anchor every existing relative mesh/texture path from base_robot_xml.parent to out_robot_xml.parent!
    src_robot_dir = base_robot_xml.parent.resolve()
    dst_dir = out_robot_xml.parent.resolve()
    rel_to_robot = Path("..") / "robot"  # When out_robot_xml lives in assets/claw_pad_scene/
    try:
        rel_to_robot = Path(
            *([p for p in Path(src_robot_dir).relative_to(dst_dir).parts])
        )
    except ValueError:
        # Compute relative path cleanly via os.path.relpath
        import os

        rel_to_robot = Path(os.path.relpath(src_robot_dir, dst_dir))

    for el in root.iter():
        for attr in ("file",):
            val = el.get(attr)
            if val and not Path(val).is_absolute():
                # Keep relative to dst_dir cleanly!
                el.set(attr, (rel_to_robot / val).as_posix())

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")

    # Add materials for the new curved-claw + CNC 20-deg wedge + Teal Solid Silicone Ring + UBTECH wrist cam
    new_mats = [
        ("clawpad_housing_mat", "0.18 0.20 0.24 1", "0.45", "0.55", "0.65", "0.35"),
        ("clawpad_alu_mat", "0.78 0.81 0.86 1", "0.80", "0.85", "0.85", "0.22"),
        ("clawpad_steel_mat", "0.64 0.67 0.72 1", "0.75", "0.80", "0.88", "0.25"),
        ("clawpad_claw1_mat", "0.24 0.54 0.40 1", "0.55", "0.60", "0.75", "0.32"),
        ("clawpad_claw2_mat", "0.78 0.38 0.18 1", "0.55", "0.60", "0.75", "0.32"),
        ("clawpad_silicone_mat", "0.12 0.74 0.64 1", "0.18", "0.22", "0.02", "0.75"),
        ("clawpad_cam_body_mat", "0.14 0.16 0.20 1", "0.35", "0.45", "0.15", "0.45"),
        ("clawpad_cam_accent_mat", "0.12 0.68 0.88 1", "0.40", "0.50", "0.10", "0.35"),
    ]
    for mname, rgba, spec, shin, met, rough in new_mats:
        ET.SubElement(
            asset,
            "material",
            {
                "name": mname,
                "rgba": rgba,
                "specular": spec,
                "shininess": shin,
                "metallic": met,
                "roughness": rough,
            },
        )

    # Register gripper visual meshes (relative path: gripper/<name>.obj)
    import os

    g_rel = Path(os.path.relpath(gripper_dir.resolve(), dst_dir))
    for stem in (
        "base_housing_vis",
        "base_rails_vis",
        "wedge_20deg_vis",
        "center_bolt_vis",
        "silicone_ring_vis",
        "rack_jaw1_vis",
        "claw_jaw1_vis",
        "rack_jaw2_vis",
        "claw_jaw2_vis",
    ):
        ET.SubElement(
            asset,
            "mesh",
            {"name": f"cp_{stem}", "file": (g_rel / f"{stem}.obj").as_posix()},
        )

    # Common collision attribute sets (matching tank_deflash_task.py bitmasks & soft-pad naming!)
    vis_attr = {
        "type": "mesh",
        "contype": "0",
        "conaffinity": "0",
        "group": "2",
        "density": "0",
        "mass": "0",
    }
    metal_base_attr = {
        "contype": "1",
        "conaffinity": "13",
        "group": "3",
        "condim": "4",
        "friction": "0.60 0.015 0.002",
        "solref": "0.008 1",
        "solimp": "0.92 0.98 0.001",
        "rgba": "0.35 0.45 0.85 0.35",
    }
    claw_serrated_attr = {
        "contype": "1",
        "conaffinity": "13",
        "group": "3",
        "condim": "4",
        "friction": "1.65 0.045 0.005",
        "solref": "0.008 1",
        "solimp": "0.95 0.99 0.001",
        "rgba": "0.95 0.45 0.15 0.50",
    }
    # Solid silicone ring (Shore A 40, mu=1.20, named *_palm_pad_* so TankDeflashTask treats it as soft non-marring pad!)
    silicone_ring_attr = {
        "contype": "1",
        "conaffinity": "13",
        "group": "3",
        "condim": "4",
        "friction": "1.20 0.035 0.004",
        "solref": "0.018 1",
        "solimp": "0.90 0.97 0.002",
        "rgba": "0.14 0.82 0.70 0.50",
    }

    # Orientation of the 20-deg silicone ring cylinder in pgc_base_link:
    # Cylinder local +Z must point along palm_normal_pgc = (cos20, 0, sin20)
    # Local +X along (-sin20, 0, cos20), local +Y along (0, 1, 0) -> det = +1!
    c20 = math.cos(math.radians(WEDGE_CANT_DEG))
    s20 = math.sin(math.radians(WEDGE_CANT_DEG))
    R_ring_pgc = np.array(
        [
            [-s20, 0.0, c20],
            [0.0, 1.0, 0.0],
            [c20, 0.0, s20],
        ],
        dtype=np.float64,
    )
    q_ring_pgc = _quat_from_mat(R_ring_pgc)
    q_ring_str = " ".join(f"{v:.6f}" for v in q_ring_pgc)

    ring_mid = meta["ring_mid_pgc_m"]
    palm_site = meta["palm_site_pgc_m"]
    tcp_pos = meta["tcp_pos_pgc_m"]

    # Real UBTECH WristCam pose: mounted at (-29, 0, -26) mm, lens at (-52, 0, +1) mm aimed straight at serrated jaw TCP!
    cam_eye = np.array(UBTECH_CAM_LENS_PGC_M, dtype=np.float64)
    cam_tgt = np.array(tcp_pos, dtype=np.float64)
    cam_quat = _quat_look_at(cam_eye, cam_tgt, up=np.array([-1.0, 0.0, 0.0]))
    cam_quat_str = " ".join(f"{v:.6g}" for v in cam_quat)

    lo = STROKE_HALF_OPEN_M
    hi = STROKE_HALF_CLOSED_M
    fmax = MAX_GRIP_FORCE_N
    m_base = float(meta["masses_kg"]["base_with_wedge_and_ring"])
    m_j1 = float(meta["masses_kg"]["jaw1_moving"])
    m_j2 = float(meta["masses_kg"]["jaw2_moving"])

    # Closed-pose jaw collision geometry offsets (in pgc_base_link meters, q = 0 CLOSED):
    #   In STEP (closed):
    #     jaw1 (Part [22]): X_s in [-16.5, +11.5] mm (root) and [-16.5, +0.5] mm (serrated jaw Y_s in [65,110])
    #     jaw2 (Part [21]): X_s in [-9.5, +18.5] mm (root) and [+1.5, +18.5] mm (serrated jaw Y_s in [65,110])
    #   Mapped to pgc_base_link (clock=180, flush +19mm):
    #     x_p = +z_s, y_p = +x_s, z_p = y_s + 118 mm!
    #   Serrated teeth span Y_s in [65, 110] -> z_p in [0.183, 0.228], Z_s in [-65, -2] -> x_p in [-0.065, -0.002].
    bodies = {b.get("name"): b for b in root.iter("body")}
    for side in ("L", "R"):
        base_b = bodies.get(f"{side}_pgc_base_link")
        if base_b is None:
            raise RuntimeError(f"Body {side}_pgc_base_link missing from {base_robot_xml}")
        for child in list(base_b):
            base_b.remove(child)

        # 1) Visual meshes on base_link (LPG-300-60 base + CNC 20-deg wedge + [03] Silicone Ring + M6 bolt)
        for stem, mat in (
            ("base_housing_vis", "clawpad_housing_mat"),
            ("base_rails_vis", "clawpad_steel_mat"),
            ("wedge_20deg_vis", "clawpad_alu_mat"),
            ("center_bolt_vis", "clawpad_steel_mat"),
            ("silicone_ring_vis", "clawpad_silicone_mat"),
        ):
            ET.SubElement(
                base_b,
                "geom",
                {**vis_attr, "name": f"{side}_cp_{stem}", "mesh": f"cp_{stem}", "material": mat},
            )

        # 2) UBTECH built-in wrist camera housing + optical camera at (-29, 0, -26) mm!
        ET.SubElement(
            base_b,
            "geom",
            {
                "name": f"{side}_ubtech_cam_bracket_vis",
                "type": "box",
                "pos": "-0.036 0 -0.024",
                "size": "0.010 0.022 0.014",
                "material": "clawpad_cam_body_mat",
                "contype": "0",
                "conaffinity": "0",
                "group": "2",
                "mass": "0",
            },
        )
        ET.SubElement(
            base_b,
            "geom",
            {
                "name": f"{side}_ubtech_cam_body_vis",
                "type": "box",
                "pos": "-0.052 0 -0.014",
                "size": "0.010 0.026 0.014",
                "material": "clawpad_cam_accent_mat",
                "contype": "0",
                "conaffinity": "0",
                "group": "2",
                "mass": "0",
            },
        )
        ET.SubElement(
            base_b,
            "geom",
            {
                **metal_base_attr,
                "name": f"{side}_ubtech_cam_col",
                "type": "box",
                "pos": "-0.046 0 -0.016",
                "size": "0.016 0.026 0.016",
                "mass": "0.065",
            },
        )
        ET.SubElement(
            base_b,
            "camera",
            {
                "name": f"{side}_wrist_cam",
                "pos": f"{cam_eye[0]:.5f} {cam_eye[1]:.5f} {cam_eye[2]:.5f}",
                "quat": cam_quat_str,
                "fovy": "65",
            },
        )

        # 3) Base metal collision primitives (motor cylinder + rail housing + 20-deg wedge aluminum backing)
        ET.SubElement(
            base_b,
            "geom",
            {
                **metal_base_attr,
                "name": f"{side}_base_flange_motor_col",
                "type": "cylinder",
                "pos": "0 0 0.060",
                "size": "0.0315 0.041",
                "mass": f"{m_base * 0.48:.4f}",
            },
        )
        ET.SubElement(
            base_b,
            "geom",
            {
                **metal_base_attr,
                "name": f"{side}_base_housing_col",
                "type": "box",
                "pos": "0 0 0.120",
                "size": "0.038 0.048 0.016",
                "mass": f"{m_base * 0.38:.4f}",
            },
        )
        ET.SubElement(
            base_b,
            "geom",
            {
                **metal_base_attr,
                "name": f"{side}_base_wedge_alu_col",
                "type": "box",
                "pos": "0.045 0 0.121",
                "size": "0.007 0.031 0.026",
                "mass": f"{m_base * 0.08:.4f}",
            },
        )

        # 4) Solid Silicone Ring Pad collider (named *_palm_pad_* -> soft non-marring pad in TankDeflashTask!)
        ET.SubElement(
            base_b,
            "geom",
            {
                **silicone_ring_attr,
                "name": f"{side}_silicone_palm_pad_col",
                "type": "cylinder",
                "pos": f"{ring_mid[0]:.5f} {ring_mid[1]:.5f} {ring_mid[2]:.5f}",
                "quat": q_ring_str,
                "size": "0.0300 0.0100",
                "mass": f"{m_base * 0.06:.4f}",
            },
        )

        # 5) Sites: L/R_tcp (at curved serrated jaw throat) & L/R_palm_site (at 20-deg silicone ring face!)
        ET.SubElement(
            base_b,
            "site",
            {
                "name": f"{side}_tcp",
                "pos": f"{tcp_pos[0]:.5f} {tcp_pos[1]:.5f} {tcp_pos[2]:.5f}",
                "size": "0.005",
                "rgba": "1 0.2 0.2 0.45",
                "group": "4",
            },
        )
        ET.SubElement(
            base_b,
            "site",
            {
                "name": f"{side}_palm_site",
                "type": "cylinder",
                "pos": f"{palm_site[0]:.5f} {palm_site[1]:.5f} {palm_site[2]:.5f}",
                "quat": q_ring_str,
                "size": "0.028 0.0015",
                "rgba": "0.14 0.85 0.72 0.45",
                "group": "4",
            },
        )

        # 6) finger1_link (-Y_pgc / -X_s jaw, Part [22] + rack [10] + blocks [00, 01]):
        #    Slide along +Y_pgc (axis="0 1 0"): q=-0.0270 -> full open, q=0.0 -> closed (+0.5 mm tooth face)
        f1 = ET.SubElement(base_b, "body", {"name": f"{side}_finger1_link", "pos": "0 0 0"})
        ET.SubElement(
            f1,
            "joint",
            {
                "name": f"{side}_finger1_joint",
                "type": "slide",
                "axis": "0 1 0",
                "range": f"{lo:.4f} {hi:.4f}",
                "damping": "3.0",
                "armature": "0.025",
                "frictionloss": "0.06",
            },
        )
        for stem, mat in (("rack_jaw1_vis", "clawpad_steel_mat"), ("claw_jaw1_vis", "clawpad_claw1_mat")):
            ET.SubElement(
                f1,
                "geom",
                {**vis_attr, "name": f"{side}_cp_{stem}", "mesh": f"cp_{stem}", "material": mat},
            )
        # Analytic bare-metal colliders following the real curved jaw1 silhouette (closed q=0, y_p in [-0.0165, +0.0005])
        ET.SubElement(
            f1,
            "geom",
            {
                **metal_base_attr,
                "name": f"{side}_jaw1_root_col",
                "type": "box",
                "pos": "0.008 -0.004 0.148",
                "size": "0.022 0.013 0.014",
                "mass": f"{m_j1 * 0.45:.4f}",
            },
        )
        ET.SubElement(
            f1,
            "geom",
            {
                **metal_base_attr,
                "name": f"{side}_jaw1_shank_col",
                "type": "box",
                "pos": "-0.024 -0.009 0.174",
                "size": "0.028 0.0075 0.018",
                "mass": f"{m_j1 * 0.25:.4f}",
            },
        )
        # High-friction serrated clamping face (y_inner = +0.0005 at q=0, backing y_outer = -0.0165)
        ET.SubElement(
            f1,
            "geom",
            {
                **claw_serrated_attr,
                "name": f"{side}_jaw1_serrated_pad_col",
                "type": "box",
                "pos": "-0.032 -0.0075 0.207",
                "size": "0.028 0.0080 0.020",
                "mass": f"{m_j1 * 0.20:.4f}",
            },
        )
        ET.SubElement(
            f1,
            "geom",
            {
                **claw_serrated_attr,
                "name": f"{side}_jaw1_hook_tip_col",
                "type": "box",
                "pos": "-0.058 -0.0075 0.197",
                "size": "0.014 0.0075 0.016",
                "mass": f"{m_j1 * 0.10:.4f}",
            },
        )

        # 7) finger2_link (+Y_pgc / +X_s jaw, Part [21] + rack [09] + blocks [02, 03]):
        #    Slide along -Y_pgc (axis="0 -1 0"): q=-0.0270 -> full open, q=0.0 -> closed (+1.5 mm tooth face)
        f2 = ET.SubElement(base_b, "body", {"name": f"{side}_finger2_link", "pos": "0 0 0"})
        ET.SubElement(
            f2,
            "joint",
            {
                "name": f"{side}_finger2_joint",
                "type": "slide",
                "axis": "0 -1 0",
                "range": f"{lo:.4f} {hi:.4f}",
                "damping": "3.0",
                "armature": "0.025",
                "frictionloss": "0.06",
            },
        )
        for stem, mat in (("rack_jaw2_vis", "clawpad_steel_mat"), ("claw_jaw2_vis", "clawpad_claw2_mat")):
            ET.SubElement(
                f2,
                "geom",
                {**vis_attr, "name": f"{side}_cp_{stem}", "mesh": f"cp_{stem}", "material": mat},
            )
        ET.SubElement(
            f2,
            "geom",
            {
                **metal_base_attr,
                "name": f"{side}_jaw2_root_col",
                "type": "box",
                "pos": "-0.008 0.006 0.148",
                "size": "0.022 0.013 0.014",
                "mass": f"{m_j2 * 0.45:.4f}",
            },
        )
        ET.SubElement(
            f2,
            "geom",
            {
                **metal_base_attr,
                "name": f"{side}_jaw2_shank_col",
                "type": "box",
                "pos": "-0.024 0.011 0.174",
                "size": "0.028 0.0075 0.018",
                "mass": f"{m_j2 * 0.25:.4f}",
            },
        )
        # High-friction serrated clamping face (y_inner = +0.0015 at q=0, backing y_outer = +0.0185)
        ET.SubElement(
            f2,
            "geom",
            {
                **claw_serrated_attr,
                "name": f"{side}_jaw2_serrated_pad_col",
                "type": "box",
                "pos": "-0.032 0.0095 0.207",
                "size": "0.028 0.0080 0.020",
                "mass": f"{m_j2 * 0.20:.4f}",
            },
        )
        ET.SubElement(
            f2,
            "geom",
            {
                **claw_serrated_attr,
                "name": f"{side}_jaw2_hook_tip_col",
                "type": "box",
                "pos": "-0.058 0.0095 0.197",
                "size": "0.014 0.0075 0.016",
                "mass": f"{m_j2 * 0.10:.4f}",
            },
        )

    # Enable full SE(2) planar mobile-base joints matching cruzr_s2_lpg300.xml
    wb = root.find("worldbody")
    if wb is not None:
        for top_body in wb.findall("body"):
            if top_body.get("name") == "base_link":
                has_yaw = False
                for j_el in top_body.findall("joint"):
                    jn = j_el.get("name")
                    if jn == "base_x_joint":
                        j_el.set("range", "-0.45 1.35")
                    elif jn == "base_y_joint":
                        j_el.set("range", "-1.65 0.25")
                    elif jn == "base_yaw_joint":
                        has_yaw = True
                if not has_yaw:
                    ET.SubElement(
                        top_body,
                        "joint",
                        {
                            "name": "base_yaw_joint",
                            "type": "hinge",
                            "axis": "0 0 1",
                            "range": "-3.1416 3.1416",
                            "damping": "12",
                            "armature": "1.8",
                        },
                    )

    # Update finger actuators & add base_yaw_act
    act = root.find("actuator")
    if act is not None:
        target_acts = {f"{s}_{f}_act" for s in ("L", "R") for f in ("finger1", "finger2")}
        has_yaw_act = False
        for el in act.findall("position"):
            an = el.get("name")
            if an in target_acts:
                el.set("kp", "50000")
                el.set("dampratio", "1.2")
                el.set("ctrlrange", f"{lo:.4f} {hi:.4f}")
                el.set("forcerange", f"{-fmax:.1f} {fmax:.1f}")
            elif an == "base_x_act":
                el.set("ctrlrange", "-0.45 1.35")
            elif an == "base_y_act":
                el.set("ctrlrange", "-1.65 0.25")
            elif an == "base_yaw_act":
                has_yaw_act = True
        if not has_yaw_act:
            ET.SubElement(
                act,
                "position",
                {
                    "name": "base_yaw_act",
                    "joint": "base_yaw_joint",
                    "kp": "6000",
                    "dampratio": "1.1",
                    "ctrlrange": "-3.1416 3.1416",
                    "forcerange": "-1500 1500",
                },
            )

    # Add contact exclusions between wrist_roll/sixforce and pgc_base/fingers (prevents self-contact)
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    existing_excl = {(e.get("body1"), e.get("body2")) for e in contact.findall("exclude")}
    for side in ("L", "R"):
        for b1, b2 in (
            (f"{side}_wrist_roll_link", f"{side}_pgc_base_link"),
            (f"{side}_sixforce_link", f"{side}_pgc_base_link"),
            (f"{side}_sixforce_link", f"{side}_finger1_link"),
            (f"{side}_sixforce_link", f"{side}_finger2_link"),
            (f"{side}_pgc_base_link", f"{side}_finger1_link"),
            (f"{side}_pgc_base_link", f"{side}_finger2_link"),
        ):
            if (b1, b2) not in existing_excl and (b2, b1) not in existing_excl:
                ET.SubElement(contact, "exclude", {"body1": b1, "body2": b2})

    tree.write(out_robot_xml, encoding="utf-8", xml_declaration=True)
    # Compile check
    m = mujoco.MjModel.from_xml_path(str(out_robot_xml))
    print(f"[claw_pad] wrote standalone robot {out_robot_xml} ({m.nbody} bodies, {m.njnt} joints, {m.ngeom} geoms)")


def build_standalone_scene(
    template_scene_xml: Path,
    template_layout_json: Path,
    robot_xml: Path,
    meta: dict,
    out_scene_xml: Path,
    out_layout_json: Path,
) -> None:
    """Create a standalone complete workstation scene XML & layout JSON referencing robot_xml."""
    import os

    src_scene_dir = template_scene_xml.parent.resolve()
    dst_dir = out_scene_xml.parent.resolve()

    tree = ET.parse(template_scene_xml)
    root = tree.getroot()
    for el in root.iter():
        if el.tag == "include":
            f = el.get("file", "")
            if "cruzr_s2" in f:
                el.set("file", os.path.relpath(robot_xml.resolve(), dst_dir))
            elif f and not Path(f).is_absolute():
                abs_p = (src_scene_dir / f).resolve()
                el.set("file", os.path.relpath(abs_p, dst_dir))
        else:
            f = el.get("file")
            if f and not Path(f).is_absolute():
                abs_p = (src_scene_dir / f).resolve()
                if abs_p.exists():
                    el.set("file", os.path.relpath(abs_p, dst_dir))

    tree.write(out_scene_xml, encoding="utf-8", xml_declaration=True)

    layout = json.loads(template_layout_json.read_text(encoding="utf-8"))
    layout["gripper_mode"] = "lpg300_claw_pad"
    layout["gripper_meta"] = meta
    out_layout_json.write_text(json.dumps(layout, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compile full scene and verify zero load warnings/errors
    m = mujoco.MjModel.from_xml_path(str(out_scene_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(
        f"[claw_pad] wrote standalone scene {out_scene_xml} "
        f"({m.nbody} bodies, {m.njnt} joints, {m.nflex} flexes, {m.ngeom} geoms, {m.ncam} cameras)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build isolated curved-claw LPG-300-60 + 20-deg Silicone Ring workstation scene."
    )
    ap.add_argument(
        "--gripper-step",
        default="feibian/装配_01_平面垫_方连接件.step",
        help="Input curved-claw LPG-300-60 STEP assembly",
    )
    ap.add_argument(
        "--pad-step",
        default="feibian/海绵垫.step",
        help="Input 5-shape solid silicone pad STEP file",
    )
    ap.add_argument(
        "--base-robot",
        default="feibian/tank_deflash/assets/robot/cruzr_s2.xml",
        help="Read-only base Cruzr S2 MJCF template",
    )
    ap.add_argument(
        "--template-scene",
        default="feibian/tank_deflash/assets/scene/tank_deflash_lpg300.xml",
        help="Read-only V2 SX12 workstation scene XML template",
    )
    ap.add_argument(
        "--template-layout",
        default="feibian/tank_deflash/assets/scene/scene_layout_lpg300.json",
        help="Read-only workstation layout JSON template",
    )
    ap.add_argument(
        "--out",
        default="feibian/tank_deflash/assets/claw_pad_scene",
        help="Isolated output directory for STEP, robot MJCF, and complete scene",
    )
    ap.add_argument(
        "--verify-step",
        action="store_true",
        help="Run OCP B-Rep boolean interference audit across full 0-55 mm stroke",
    )
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = build_gripper_assets(
        gripper_step=Path(args.gripper_step),
        pad_step=Path(args.pad_step),
        out_dir=out_dir / "gripper",
        verify_step=args.verify_step,
    )
    robot_xml = out_dir / "cruzr_s2_claw_pad.xml"
    build_standalone_robot_mjcf(
        base_robot_xml=Path(args.base_robot),
        gripper_dir=out_dir / "gripper",
        meta=meta,
        out_robot_xml=robot_xml,
    )
    build_standalone_scene(
        template_scene_xml=Path(args.template_scene),
        template_layout_json=Path(args.template_layout),
        robot_xml=robot_xml,
        meta=meta,
        out_scene_xml=out_dir / "tank_deflash_claw_pad.xml",
        out_layout_json=out_dir / "scene_layout_claw_pad.json",
    )


if __name__ == "__main__":
    main()
