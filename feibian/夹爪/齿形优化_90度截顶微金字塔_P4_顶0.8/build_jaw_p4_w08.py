# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Build 4.0 mm pitch, 0.8 mm crest flat, 90-deg truncated micro-pyramid jaws.

Drop-in staggered left/right replacement for ``feibian/夹爪/最新夹爪-指头.stp``:
  - Pitch: 4.0 mm x 4.0 mm
  - Crest flat: 0.8 mm x 0.8 mm (0.64 mm^2 per tooth)
  - Included flank angle: 90.0 deg (45 deg draft, standard 90-deg V-mill)
  - Groove depth: 1.60 mm (tip datum plane locked to baseline 0.000 mm drift)
  - Perimeter transition fillet: R1.7 mm (smooth groove run-out, no sharp edge steps)
  - Left/Right phase stagger: (0.0, 0.0) vs (2.0, 2.0) mm (1.20 mm max interlocking depth)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Section
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
from OCP.ShapeFix import ShapeFix_Shape
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPCAFControl import STEPCAFControl_Reader, STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID, TopAbs_WIRE
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
from OCP.TopTools import TopTools_HSequenceOfShape
from OCP.XCAFDoc import XCAFDoc_ColorGen, XCAFDoc_DocumentTool

REPO_ROOT = Path("/Users/leopoldfitz/Documents/GitHub/RLinf")
FEIBIAN_DIR = REPO_ROOT / "feibian"
PARTS_DIR = FEIBIAN_DIR / "夹爪"
BASE_JAW_STEP = PARTS_DIR / "最新夹爪-指头.stp"
PREV_OPT_STEP = PARTS_DIR / "齿形优化_90度截顶微金字塔" / "最新夹爪-指头_90度截顶微金字塔_左右配对.step"
ASM_STEP = FEIBIAN_DIR / "装配_01_平面垫_方连接件.step"
OUT_DIR = PARTS_DIR / "齿形优化_90度截顶微金字塔_P4_顶0.8"

# Parametric tooth specification (mm)
PITCH_MM = 4.0
CREST_FLAT_MM = 0.8
GROOVE_DEPTH_MM = (PITCH_MM - CREST_FLAT_MM) / 2.0  # 1.60 mm for exact 90-deg V-groove
PERIMETER_FILLET_MM = 1.7
STAGGER_MM = PITCH_MM / 2.0  # 2.0 mm half-pitch stagger

# Symmetric grid origin aligned to the straight section (y in [673.388, 696.388], x_max = 1368.443)
GRID_X0_MM = 1365.9429
GRID_Y0_MM = 685.8882

# Assembly constants matching feibian/夹爪/assembled/build_assembly.py
JAW_SEAT_Y_MM = 19.0
JAW_OPEN_TO_CLOSED_SHIFT_MM = 21.926
AL7075_DENSITY_G_PER_MM3 = 2.81e-3


def _load_solids(path: Path) -> list[TopoDS_Shape]:
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP: {path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    solids: list[TopoDS_Shape] = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        solids.append(TopoDS.Solid_s(exp.Current()))
        exp.Next()
    return solids


def _load_leaf_shapes(path: Path) -> list[TopoDS_Shape]:
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read XCAF STEP: {path}")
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


def _compound(shapes: list[TopoDS_Shape]) -> TopoDS_Compound:
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    for sh in shapes:
        builder.Add(comp, sh)
    return comp


def _xform(shape: TopoDS_Shape, tr: gp_Trsf) -> TopoDS_Shape:
    return BRepBuilderAPI_Transform(shape, tr, True).Shape()


def _translate_mm(shape: TopoDS_Shape, dx: float, dy: float, dz: float) -> TopoDS_Shape:
    tr = gp_Trsf()
    tr.SetTranslation(gp_Vec(dx, dy, dz))
    return _xform(shape, tr)


def _bbox_mm(shape: TopoDS_Shape) -> list[float]:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, True, False)
    return [round(v, 4) for v in box.Get()]


def _volume_mm3(shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return float(props.Mass())


def _face_count(shape: TopoDS_Shape) -> int:
    cnt = 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        cnt += 1
        exp.Next()
    return cnt


def _interference_cm3(a: TopoDS_Shape, b: TopoDS_Shape) -> float:
    common = BRepAlgoAPI_Common(a, b)
    common.Build()
    if not common.IsDone():
        return -1.0
    return round(_volume_mm3(common.Shape()) / 1000.0, 5)


def _extract_pad_face(solid: TopoDS_Shape, z_sec: float) -> TopoDS_Shape:
    """Extract the exact closed planar face of the L-shaped tooth pad boss at z_sec."""
    pln = gp_Pln(gp_Pnt(0.0, 0.0, z_sec), gp_Dir(0.0, 0.0, 1.0))
    sec = BRepAlgoAPI_Section(solid, pln)
    sec.Build()
    if not sec.IsDone():
        raise RuntimeError(f"Section failed at z={z_sec}")

    edges_seq = TopTools_HSequenceOfShape()
    exp = TopExp_Explorer(sec.Shape(), TopAbs_EDGE)
    while exp.More():
        e = TopoDS.Edge_s(exp.Current())
        c = BRepAdaptor_Curve(e)
        p0 = c.Value(c.FirstParameter())
        p1 = c.Value(c.LastParameter())
        if p0.Y() > 635.0 and p1.Y() > 635.0:
            edges_seq.Append(e)
        exp.Next()

    wires_seq = TopTools_HSequenceOfShape()
    ShapeAnalysis_FreeBounds.ConnectEdgesToWires_s(edges_seq, 1e-3, False, wires_seq)
    if wires_seq.Length() != 1:
        raise RuntimeError(f"Expected 1 closed pad wire at z={z_sec}, found {wires_seq.Length()}")
    wire = TopoDS.Wire_s(wires_seq.Value(1))
    face_maker = BRepBuilderAPI_MakeFace(pln, wire, True)
    if not face_maker.IsDone():
        raise RuntimeError("Failed to create planar pad face")
    return face_maker.Face()


def _make_v_groove_prism_x(y_c: float, z_tip: float, sign_out: float, x_min: float, x_max: float) -> TopoDS_Shape:
    """90-deg V-groove cutter running along X, centered at y=y_c (disjoint from neighbors)."""
    # sign_out = -1 for Left jaw (teeth point -Z, body at z > z_tip)
    # sign_out = +1 for Right jaw (teeth point +Z, body at z < z_tip)
    z_root = z_tip - sign_out * GROOVE_DEPTH_MM
    eps = 0.25  # 2 * (1.6 + 0.25) = 3.70 mm < 4.00 mm pitch => mutually disjoint prisms
    z_ext = z_tip + sign_out * eps
    half_ext = GROOVE_DEPTH_MM + eps

    poly = BRepBuilderAPI_MakePolygon()
    poly.Add(gp_Pnt(x_min, y_c, z_root))
    poly.Add(gp_Pnt(x_min, y_c - half_ext, z_ext))
    poly.Add(gp_Pnt(x_min, y_c + half_ext, z_ext))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(x_max - x_min, 0.0, 0.0)).Shape()


def _make_v_groove_prism_y(x_c: float, z_tip: float, sign_out: float, y_min: float, y_max: float) -> TopoDS_Shape:
    """90-deg V-groove cutter running along Y, centered at x=x_c (disjoint from neighbors)."""
    z_root = z_tip - sign_out * GROOVE_DEPTH_MM
    eps = 0.25
    z_ext = z_tip + sign_out * eps
    half_ext = GROOVE_DEPTH_MM + eps

    poly = BRepBuilderAPI_MakePolygon()
    poly.Add(gp_Pnt(x_c, y_min, z_root))
    poly.Add(gp_Pnt(x_c - half_ext, y_min, z_ext))
    poly.Add(gp_Pnt(x_c + half_ext, y_min, z_ext))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0.0, y_max - y_min, 0.0)).Shape()


def _build_staggered_jaw(
    base_solid: TopoDS_Shape,
    z_tip: float,
    z_sec: float,
    sign_out: float,
    phase_x: float,
    phase_y: float,
) -> TopoDS_Shape:
    """Replace old 4mm sharp teeth with 90-deg truncated 4.0mm/0.8mm micro-pyramids."""
    # 1. Trim old teeth in pad region (y > 640) at z_sec, leaving body & mounting holes untouched
    z_cut_ext = z_tip + sign_out * 5.0
    z_lo, z_hi = sorted([z_sec, z_cut_ext])
    trim_box = BRepPrimAPI_MakeBox(
        gp_Pnt(1285.0, 640.0, z_lo),
        gp_Pnt(1375.0, 705.0, z_hi),
    ).Shape()
    cut_old = BRepAlgoAPI_Cut(base_solid, trim_box)
    cut_old.Build()
    if not cut_old.IsDone():
        raise RuntimeError("Failed to trim old teeth")
    trimmed_body = cut_old.Shape()

    # 2. Extrude clean solid pad boss from z_sec (with 0.5 mm overlap into body) to exact z_tip
    pad_face_sec = _extract_pad_face(base_solid, z_sec)
    z_start = z_sec - sign_out * 0.5
    pad_face_start = _translate_mm(pad_face_sec, 0.0, 0.0, z_start - z_sec)
    boss_solid = BRepPrimAPI_MakePrism(pad_face_start, gp_Vec(0.0, 0.0, z_tip - z_start)).Shape()

    # 3. Apply smooth R1.7 perimeter transition fillet on the z_tip boundary loop
    filleter = BRepFilletAPI_MakeFillet(boss_solid)
    exp = TopExp_Explorer(boss_solid, TopAbs_EDGE)
    fillet_edge_count = 0
    while exp.More():
        e = TopoDS.Edge_s(exp.Current())
        c = BRepAdaptor_Curve(e)
        p0 = c.Value(c.FirstParameter())
        p1 = c.Value(c.LastParameter())
        pm = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        if abs(p0.Z() - z_tip) < 1e-3 and abs(p1.Z() - z_tip) < 1e-3 and abs(pm.Z() - z_tip) < 1e-3:
            filleter.Add(PERIMETER_FILLET_MM, e)
            fillet_edge_count += 1
        exp.Next()
    if fillet_edge_count == 0:
        raise RuntimeError("Found 0 perimeter edges on z_tip for filleting")
    filleter.Build()
    if not filleter.IsDone():
        raise RuntimeError("Perimeter fillet failed")
    boss_filleted = filleter.Shape()

    # 4. Cut mutually-disjoint X grooves first, then mutually-disjoint Y grooves
    x_min, x_max = 1286.0, 1375.0
    y_min, y_max = 642.0, 704.0
    groove_x0 = GRID_X0_MM + phase_x + PITCH_MM / 2.0
    groove_y0 = GRID_Y0_MM + phase_y + PITCH_MM / 2.0

    kx_lo = math.floor((x_min - groove_x0) / PITCH_MM) - 1
    kx_hi = math.ceil((x_max - groove_x0) / PITCH_MM) + 1
    ky_lo = math.floor((y_min - groove_y0) / PITCH_MM) - 1
    ky_hi = math.ceil((y_max - groove_y0) / PITCH_MM) + 1

    x_cutters = [
        _make_v_groove_prism_x(groove_y0 + ky * PITCH_MM, z_tip, sign_out, x_min, x_max)
        for ky in range(ky_lo, ky_hi + 1)
    ]
    y_cutters = [
        _make_v_groove_prism_y(groove_x0 + kx * PITCH_MM, z_tip, sign_out, y_min, y_max)
        for kx in range(kx_lo, kx_hi + 1)
    ]

    cut_x = BRepAlgoAPI_Cut(boss_filleted, _compound(x_cutters))
    cut_x.SetFuzzyValue(1e-4)
    cut_x.Build()
    if not cut_x.IsDone():
        raise RuntimeError("X V-groove boolean cut failed")

    cut_y = BRepAlgoAPI_Cut(cut_x.Shape(), _compound(y_cutters))
    cut_y.SetFuzzyValue(1e-4)
    cut_y.Build()
    if not cut_y.IsDone():
        raise RuntimeError("Y V-groove boolean cut failed")
    toothed_boss = cut_y.Shape()

    # 5. Fuse toothed boss onto trimmed body and unify coplanar/co-cylindrical seams
    fuse_op = BRepAlgoAPI_Fuse(trimmed_body, toothed_boss)
    fuse_op.SetFuzzyValue(1e-4)
    fuse_op.Build()
    if not fuse_op.IsDone():
        raise RuntimeError("Failed to fuse toothed boss with jaw body")

    unify = ShapeUpgrade_UnifySameDomain(fuse_op.Shape(), True, True, False)
    unify.Build()
    unified = unify.Shape()

    fixer = ShapeFix_Shape(unified)
    fixer.Perform()
    fixed = fixer.Shape()

    # Extract single solid
    solids: list[TopoDS_Shape] = []
    exp_s = TopExp_Explorer(fixed, TopAbs_SOLID)
    while exp_s.More():
        solids.append(TopoDS.Solid_s(exp_s.Current()))
        exp_s.Next()
    if len(solids) != 1:
        raise RuntimeError(f"Expected 1 solid after fuse, found {len(solids)}")
    if not BRepCheck_Analyzer(solids[0]).IsValid():
        raise RuntimeError("Resulting jaw solid failed BRepCheck_Analyzer")
    return solids[0]


def _write_xcaf_step(
    named_parts: list[tuple[str, TopoDS_Shape, tuple[float, float, float]]],
    out_step: Path,
) -> None:
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    root_lbl = st.NewShape()
    TDataStd_Name.Set_s(root_lbl, TCollection_ExtendedString(out_step.stem))

    for name, shape, (r, g, b) in named_parts:
        part_lbl = st.AddShape(shape, False)
        TDataStd_Name.Set_s(part_lbl, TCollection_ExtendedString(name))
        ct.SetColor(part_lbl, Quantity_Color(r, g, b, Quantity_TOC_RGB), XCAFDoc_ColorGen)
        comp_lbl = st.AddComponent(root_lbl, part_lbl, TopLoc_Location())
        TDataStd_Name.Set_s(comp_lbl, TCollection_ExtendedString(name))

    st.UpdateAssemblies()
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetColorMode(True)
    if not writer.Transfer(doc, STEPControl_AsIs):
        raise RuntimeError(f"STEPCAF transfer failed: {out_step}")
    if writer.Write(str(out_step)) != IFSelect_RetDone:
        raise RuntimeError(f"STEPCAF write failed: {out_step}")


def _audit_crests(solid: TopoDS_Shape, z_tip: float) -> dict[str, object]:
    full_count = 0
    partial_count = 0
    total_area = 0.0
    full_dx = []
    full_dy = []
    exp = TopExp_Explorer(solid, TopAbs_FACE)
    while exp.More():
        f = TopoDS.Face_s(exp.Current())
        surf = BRepAdaptor_Surface(f)
        if surf.GetType() == GeomAbs_Plane:
            ax = surf.Plane().Axis().Direction()
            if abs(ax.Z()) > 0.999:
                bb = _bbox_mm(f)
                if abs(bb[2] - z_tip) < 0.02 and abs(bb[5] - z_tip) < 0.02:
                    props = GProp_GProps()
                    BRepGProp.SurfaceProperties_s(f, props)
                    area = float(props.Mass())
                    total_area += area
                    dx = bb[3] - bb[0]
                    dy = bb[4] - bb[1]
                    if abs(area - CREST_FLAT_MM * CREST_FLAT_MM) < 0.02:
                        full_count += 1
                        full_dx.append(dx)
                        full_dy.append(dy)
                    else:
                        partial_count += 1
        exp.Next()
    return {
        "full_crest_count": full_count,
        "partial_edge_crest_count": partial_count,
        "total_crest_flat_area_mm2": round(total_area, 3),
        "avg_full_crest_dx_mm": round(sum(full_dx) / len(full_dx), 4) if full_dx else 0.0,
        "avg_full_crest_dy_mm": round(sum(full_dy) / len(full_dy), 4) if full_dy else 0.0,
    }


def _extract_m3_hole_centers(solid: TopoDS_Shape) -> list[tuple[float, float, float]]:
    """Extract unique M3 mounting bore centers (r ~ 1.6 mm, axis along Y, y < 620)."""
    centers: list[tuple[float, float, float]] = []
    exp = TopExp_Explorer(solid, TopAbs_FACE)
    while exp.More():
        f = TopoDS.Face_s(exp.Current())
        surf = BRepAdaptor_Surface(f)
        if surf.GetType() == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            r = cyl.Radius()
            ax = cyl.Axis().Direction()
            loc = cyl.Location()
            if 1.5 < r < 1.68 and abs(ax.Y()) > 0.99 and loc.Y() < 620.0:
                pt = (round(loc.X(), 4), round(loc.Z(), 4), round(r, 4))
                if pt not in centers:
                    centers.append(pt)
        exp.Next()
    return sorted(centers)


def _measure_tip_z_from_prev(solid: TopoDS_Shape) -> float:
    zs = []
    exp = TopExp_Explorer(solid, TopAbs_FACE)
    while exp.More():
        f = TopoDS.Face_s(exp.Current())
        surf = BRepAdaptor_Surface(f)
        if surf.GetType() == GeomAbs_Plane and abs(surf.Plane().Axis().Direction().Z()) > 0.999:
            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(f, props)
            if 0.14 < float(props.Mass()) < 0.18:
                zs.append(surf.Plane().Location().Z())
        exp.Next()
    if not zs:
        raise RuntimeError("Could not detect reference tip Z from previous optimized STEP")
    return sum(zs) / len(zs)


def main() -> TopoDS_Shape:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base_solids = _load_solids(BASE_JAW_STEP)
    if len(base_solids) != 2:
        raise RuntimeError(f"Expected 2 solids in {BASE_JAW_STEP}, got {len(base_solids)}")
    base_L, base_R = base_solids[0], base_solids[1]

    # Exact tip datum planes from existing drop-in reference
    prev_solids = _load_solids(PREV_OPT_STEP)
    z_tip_L = _measure_tip_z_from_prev(prev_solids[0])
    z_tip_R = _measure_tip_z_from_prev(prev_solids[1])

    # Build Left (Phase 0, teeth point -Z) and Right (Phase +2.0 mm, teeth point +Z)
    jaw_L = _build_staggered_jaw(
        base_solid=base_L,
        z_tip=z_tip_L,
        z_sec=z_tip_L + 4.4,  # 287.773 mm: cleanly inside solid boss below old teeth
        sign_out=-1.0,
        phase_x=0.0,
        phase_y=0.0,
    )
    jaw_R = _build_staggered_jaw(
        base_solid=base_R,
        z_tip=z_tip_R,
        z_sec=z_tip_R - 4.4,  # 268.825 mm: cleanly inside solid boss below old teeth
        sign_out=+1.0,
        phase_x=STAGGER_MM,
        phase_y=STAGGER_MM,
    )

    paired_step = OUT_DIR / "最新夹爪-指头_90度截顶微金字塔_P4_顶0.8_左右配对.step"
    left_step = OUT_DIR / "最新夹爪-左指_90度截顶微金字塔_P4_顶0.8_相位0.step"
    right_step = OUT_DIR / "最新夹爪-右指_90度截顶微金字塔_P4_顶0.8_错位2.0mm.step"

    color_L = (0.30, 0.56, 0.88)
    color_R = (0.58, 0.36, 0.84)
    _write_xcaf_step(
        [
            ("Jaw_Left_90degTruncPyr_P4_W0p8_Phase0", jaw_L, color_L),
            ("Jaw_Right_90degTruncPyr_P4_W0p8_Phase2p0", jaw_R, color_R),
        ],
        paired_step,
    )
    _write_xcaf_step([("Jaw_Left_90degTruncPyr_P4_W0p8_Phase0", jaw_L, color_L)], left_step)
    _write_xcaf_step([("Jaw_Right_90degTruncPyr_P4_W0p8_Phase2p0", jaw_R, color_R)], right_step)

    # Round-trip reload verification
    rt_solids = _load_solids(paired_step)
    assert len(rt_solids) == 2
    rt_L, rt_R = rt_solids[0], rt_solids[1]
    rt_L_valid = BRepCheck_Analyzer(rt_L).IsValid()
    rt_R_valid = BRepCheck_Analyzer(rt_R).IsValid()

    # Mounting hole drift audit
    base_holes_L = _extract_m3_hole_centers(base_L)
    opt_holes_L = _extract_m3_hole_centers(rt_L)
    base_holes_R = _extract_m3_hole_centers(base_R)
    opt_holes_R = _extract_m3_hole_centers(rt_R)
    max_hole_drift = 0.0
    for bh, oh in zip(base_holes_L + base_holes_R, opt_holes_L + opt_holes_R):
        drift = math.hypot(bh[0] - oh[0], bh[1] - oh[1])
        max_hole_drift = max(max_hole_drift, drift)

    # Transform to LPG-300-60 assembly frame for full interference & interlocking audit
    dy_jaw = JAW_SEAT_Y_MM - 601.388
    tr_L_open = gp_Trsf()
    tr_L_open.SetValues(
        0.0, 0.0, -1.0, 256.373,
        0.0, 1.0, 0.0, dy_jaw,
        1.0, 0.0, 0.0, -1366.143,
    )
    tr_R_open = gp_Trsf()
    tr_R_open.SetValues(
        0.0, 0.0, -1.0, 300.225,
        0.0, 1.0, 0.0, dy_jaw,
        1.0, 0.0, 0.0, -1366.143,
    )

    opt_L_open = _xform(rt_L, tr_L_open)
    opt_R_open = _xform(rt_R, tr_R_open)
    opt_L_closed = _translate_mm(opt_L_open, +JAW_OPEN_TO_CLOSED_SHIFT_MM, 0.0, 0.0)
    opt_R_closed = _translate_mm(opt_R_open, -JAW_OPEN_TO_CLOSED_SHIFT_MM, 0.0, 0.0)

    # Exact tip-to-tip gap in LPG open pose (Left tips at x_s=-27.0, Right tips at x_s=+27.0)
    x_tip_L_open = -z_tip_L + 256.373
    x_tip_R_open = -z_tip_R + 300.225
    tip_gap_open = x_tip_R_open - x_tip_L_open
    shift_touch_0p1 = (tip_gap_open - 0.1) / 2.0
    shift_mesh_0p6 = (tip_gap_open + 0.6) / 2.0
    shift_mesh_1p1 = (tip_gap_open + 1.1) / 2.0

    opt_L_touch = _translate_mm(opt_L_open, +shift_touch_0p1, 0.0, 0.0)
    opt_R_touch = _translate_mm(opt_R_open, -shift_touch_0p1, 0.0, 0.0)
    opt_L_mesh06 = _translate_mm(opt_L_open, +shift_mesh_0p6, 0.0, 0.0)
    opt_R_mesh06 = _translate_mm(opt_R_open, -shift_mesh_0p6, 0.0, 0.0)
    opt_L_mesh11 = _translate_mm(opt_L_open, +shift_mesh_1p1, 0.0, 0.0)
    opt_R_mesh11 = _translate_mm(opt_R_open, -shift_mesh_1p1, 0.0, 0.0)

    g_asm = _load_leaf_shapes(ASM_STEP)
    housing = _compound([g_asm[i] for i in (6, 7, 8, 11, 12, 14, 15, 16, 17, 18, 19, 20)])
    rack_L_open = _compound([g_asm[0], g_asm[1], g_asm[10]])
    rack_R_open = _compound([g_asm[2], g_asm[3], g_asm[9]])

    interference = {
        "opt_L_open_vs_housing_cm3": _interference_cm3(opt_L_open, housing),
        "opt_R_open_vs_housing_cm3": _interference_cm3(opt_R_open, housing),
        "opt_L_open_vs_rack_L_cm3": _interference_cm3(opt_L_open, rack_L_open),
        "opt_R_open_vs_rack_R_cm3": _interference_cm3(opt_R_open, rack_R_open),
        "opt_L_closed_vs_housing_cm3": _interference_cm3(opt_L_closed, housing),
        "opt_R_closed_vs_housing_cm3": _interference_cm3(opt_R_closed, housing),
        "opt_L_closed_vs_opt_R_closed_10mm_gap_cm3": _interference_cm3(opt_L_closed, opt_R_closed),
        "opt_L_touch_vs_opt_R_touch_0p1mm_gap_cm3": _interference_cm3(opt_L_touch, opt_R_touch),
        "opt_L_vs_opt_R_interlock_0p6mm_overlap_cm3": _interference_cm3(opt_L_mesh06, opt_R_mesh06),
        "opt_L_vs_opt_R_interlock_1p1mm_overlap_cm3": _interference_cm3(opt_L_mesh11, opt_R_mesh11),
    }

    vol_base_L = _volume_mm3(base_L)
    vol_opt_L = _volume_mm3(rt_L)
    vol_opt_R = _volume_mm3(rt_R)

    report = {
        "design_name": "LPG-300-60 90-deg Truncated Micro-Pyramid Staggered Jaws (P4.0 / W0.8 / Phase 2.0mm)",
        "source_cad": str(BASE_JAW_STEP.relative_to(REPO_ROOT)),
        "exports": {
            "paired_dropin_step": str(paired_step.relative_to(REPO_ROOT)),
            "left_single_step": str(left_step.relative_to(REPO_ROOT)),
            "right_single_step": str(right_step.relative_to(REPO_ROOT)),
        },
        "tooth_spec_mm": {
            "pattern": "90-degree truncated square micro-pyramids (standard 90-deg V-mill, 45-deg draft)",
            "pitch_mm": [PITCH_MM, PITCH_MM],
            "crest_flat_mm": [CREST_FLAT_MM, CREST_FLAT_MM],
            "depth_h_mm": round(GROOVE_DEPTH_MM, 4),
            "included_flank_angle_deg": 90.0,
            "perimeter_transition_fillet_mm": PERIMETER_FILLET_MM,
            "left_right_stagger_mm": [STAGGER_MM, STAGGER_MM],
            "max_theoretical_interlock_depth_mm": round(STAGGER_MM - CREST_FLAT_MM, 4),
            "tip_datum_z_left_mm": round(z_tip_L, 4),
            "tip_datum_z_right_mm": round(z_tip_R, 4),
            "surface_finish_recommendation": (
                "7075-T6 fine deburr / R0.15 crest-edge break + Type III hard anodize with PTFE impregnation"
            ),
        },
        "geometry_audit": {
            "left_brep_valid": rt_L_valid,
            "right_brep_valid": rt_R_valid,
            "left_faces": _face_count(rt_L),
            "right_faces": _face_count(rt_R),
            "left_bbox_lpg_open_mm": _bbox_mm(opt_L_open),
            "right_bbox_lpg_open_mm": _bbox_mm(opt_R_open),
            "open_tip_gap_mm": round(tip_gap_open, 4),
            "mounting_holes_count_each": len(opt_holes_L),
            "mounting_holes_drift_mm": round(max_hole_drift, 5),
            "left_crests": _audit_crests(rt_L, z_tip_L),
            "right_crests": _audit_crests(rt_R, z_tip_R),
        },
        "mass_7075_t6_g": {
            "baseline_one_jaw_g": round(vol_base_L * AL7075_DENSITY_G_PER_MM3, 2),
            "opt_left_jaw_g": round(vol_opt_L * AL7075_DENSITY_G_PER_MM3, 2),
            "opt_right_jaw_g": round(vol_opt_R * AL7075_DENSITY_G_PER_MM3, 2),
            "opt_pair_g": round((vol_opt_L + vol_opt_R) * AL7075_DENSITY_G_PER_MM3, 2),
        },
        "interference_audit": interference,
    }

    report_path = OUT_DIR / "audit_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return _compound([rt_L, rt_R])


if __name__ == "__main__" or True:
    result = Shape(main())
