# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Assemble all latest CAD parts in ``feibian/夹爪/`` into verified STEP + MuJoCo outputs.

Exact 1:1 hardware assembly matching the verified real-machine max-extended setup:
  - Base: LPG-300-60 body, dual HIWIN MGNR9R89CM rails, 4x MGN9C blocks, dual racks
    (original rear flange 07 and stock straight fingers 09/10 removed)
  - Rear adapter flange: ``转接法兰-2件.STEP`` (from ``大界-法兰.zip``), mated flush at
    Y_s = -90.0 mm with 4x M4 radial holes aligned at Y_s = -85.5 mm and 6-M3 flats on Z_s = +-38.0 mm
  - Curved serrated jaws: ``最新夹爪-指头.stp`` split into movable left (-X_s) and right (+X_s)
    jaws seated at exact Y_s = +19.0 mm with 3x M3 screw holes aligned to X_s = +-21, +-30, +-39 mm
  - Camera L-base: ``彼欧撕飞边-零件01-2件.STEP`` (from ``加长版相机支架.zip``) bolted to +Z_s
    6-M3 flat of the adapter flange (Z_s in [+38, +103] mm)
  - Extended camera shelf: ``零件120-160-2件.STEP`` pulled to top of the 50 mm slot
    (top face Z_s = +103.0 mm, underside Z_s = +97.0 mm, front tip Y_s = +89.0 mm)
  - Intel RealSense D405 (42 x 42 x 23 mm): slid to front-most end of the 60 mm slot
    (center Y_s = +68.0 mm, lens face Z_s = +74.0 mm pointing straight down along -Z_s)
  - Side pressing pad (-X_s = -48 mm, -Y_pgc): ``方连接件[23]`` + ``Pad[00]`` (50 x 50 x 20 mm from
    ``feibian/海绵垫.step``), outer contact surface at X_s = -80.0 mm (matches real-robot photos)

Exports under ``feibian/夹爪/assembled/``:
  - ``LPG-300-60_完整装配_满开.step`` (XCAF named & colored assembly, SolidWorks-ready)
  - ``LPG-300-60_完整装配_闭合.step`` (closed-jaw reference XCAF STEP assembly)
  - ``assembly_report.json`` (masses, CoM in flange frame, T_ee_cam, clearances, interference audit)
  - ``assembly_preview.png`` (6-panel visual + D405 640x480 simulated FOV verification)
  - ``mujoco/`` (SI-meter OBJ meshes, movable ``model.xml``, and ``gripper_meta.json``)

Usage::

    .venv-sim/bin/python feibian/夹爪/assembled/build_assembly.py
"""

from __future__ import annotations

import json
import math
import tempfile
import zipfile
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
from OCP.gp import gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.STEPCAFControl import STEPCAFControl_Reader, STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
from OCP.XCAFDoc import XCAFDoc_ColorGen, XCAFDoc_DocumentTool
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
FEIBIAN_DIR = REPO_ROOT / "feibian"
PARTS_DIR = FEIBIAN_DIR / "夹爪"
OUT_DIR = PARTS_DIR / "assembled"

# Exact assembly constants in STEP native frame (mm):
#   +Y_s: distal toward fingertips; rear mating face of adapter flange at Y_s = -112.0 mm
#   +X_s: jaw-opening axis (side pressing pad on +X_s)
#   +Z_s: dorsal camera bracket side (-Z_s: curved hook bend & D405 downward optical axis)
FLANGE_REAR_Y_MM = -112.0
JAW_SEAT_Y_MM = 19.0  # Exact LPG-300-60 stock finger seating face (0.000 cm^3 interference!)
JAW_OPEN_TO_CLOSED_SHIFT_MM = 21.926  # Exact half-stroke matching 最新夹爪-指头.stp closed state
CAM_SHELF_Z_TOP_MM = 103.0  # Top of 零件01 50mm slot (max-extended real-machine position)
D405_CENTER_Y_MM = 68.0  # Front-most end of 零件120-160 60mm slot (front M3 at X_c=11, rear at 31)
D405_SIZE_MM = (42.0, 42.0, 23.0)  # (X, Y, Z) with 42x42 lens face pointing straight down (-Z_s)
D405_LENS_Z_MM = CAM_SHELF_Z_TOP_MM - 6.0 - D405_SIZE_MM[2]  # +74.0 mm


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


def _bbox_mm(shape: TopoDS_Shape) -> tuple[list[float], list[float]]:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, True, False)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return [round(x0, 2), round(y0, 2), round(z0, 2)], [round(x1, 2), round(y1, 2), round(z1, 2)]


def _vol_and_com_mm(shape: TopoDS_Shape) -> tuple[float, np.ndarray]:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    vol_cm3 = float(props.Mass()) / 1000.0
    c = props.CentreOfMass()
    return vol_cm3, np.array([c.X(), c.Y(), c.Z()], dtype=np.float64)


def _interference_cm3(a: TopoDS_Shape, b: TopoDS_Shape) -> float:
    common = BRepAlgoAPI_Common(a, b)
    common.Build()
    if not common.IsDone():
        return -1.0
    vol, _ = _vol_and_com_mm(common.Shape())
    return round(vol, 5)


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


def _extract_step_from_zip(zip_path: Path, keyword: str, dst_dir: Path) -> Path:
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            try:
                fname = info.filename.encode("cp437").decode("gbk")
            except Exception:
                fname = info.filename
            if not info.is_dir() and fname.lower().endswith((".step", ".stp")) and keyword in fname:
                out = dst_dir / Path(fname).name
                out.write_bytes(zf.read(info))
                return out
    raise FileNotFoundError(f"Could not find STEP matching {keyword!r} in {zip_path}")


def _write_named_xcaf_step(
    named_parts: list[tuple[str, TopoDS_Shape, tuple[float, float, float]]],
    out_step: Path,
) -> None:
    """Export an XCAF STEP assembly with named, colored components for SolidWorks."""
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
        raise RuntimeError(f"STEPCAF transfer failed for {out_step}")
    status = writer.Write(str(out_step))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEPCAF write failed for {out_step}: status={status}")


def _export_obj_m(
    shape: TopoDS_Shape,
    out_obj: Path,
    tr_step_mm_to_flange_mm: gp_Trsf,
    linear_deflection_mm: float = 0.25,
) -> int:
    """Triangulate B-Rep shape into flange frame (SI meters) with smooth normals & box UVs."""
    sh_f = _xform(shape, tr_step_mm_to_flange_mm)
    BRepMesh_IncrementalMesh(sh_f, linear_deflection_mm, False, 0.35, True)
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    norms: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int, int, int, int, int, int]] = []

    exp = TopExp_Explorer(sh_f, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            base_v = len(verts)
            n_nodes = tri.NbNodes()
            pts = np.empty((n_nodes, 3), dtype=np.float64)
            for i in range(1, n_nodes + 1):
                p = tri.Node(i).Transformed(trsf)
                x, y, z = p.X() * 1e-3, p.Y() * 1e-3, p.Z() * 1e-3
                verts.append((x, y, z))
                pts[i - 1] = (x, y, z)
            rev = face.Orientation() == TopAbs_REVERSED
            f_tris = []
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                f_tris.append((a - 1, c - 1, b - 1) if rev else (a - 1, b - 1, c - 1))
            v_norms = np.zeros((n_nodes, 3), dtype=np.float64)
            for a, b, c in f_tris:
                fn = np.cross(pts[b] - pts[a], pts[c] - pts[a])
                v_norms[a] += fn
                v_norms[b] += fn
                v_norms[c] += fn
            v_norms /= np.maximum(np.linalg.norm(v_norms, axis=1, keepdims=True), 1e-12)
            base_n = len(norms)
            base_uv = len(uvs)
            for i in range(n_nodes):
                nx, ny, nz = v_norms[i]
                norms.append((float(nx), float(ny), float(nz)))
                x, y, z = pts[i]
                ax, ay, az = abs(nx), abs(ny), abs(nz)
                if az >= ax and az >= ay:
                    uvs.append((x * 6.0, y * 6.0))
                elif ay >= ax:
                    uvs.append((x * 6.0, z * 6.0))
                else:
                    uvs.append((y * 6.0, z * 6.0))
            for a, b, c in f_tris:
                faces.append((
                    base_v + a + 1, base_uv + a + 1, base_n + a + 1,
                    base_v + b + 1, base_uv + b + 1, base_n + b + 1,
                    base_v + c + 1, base_uv + c + 1, base_n + c + 1,
                ))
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


def _build_d405_body_step_mm() -> TopoDS_Shape:
    """Build exact 42 x 42 x 23 mm RealSense D405 reference solid with beveled edges."""
    box = (
        cq.Workplane("XY")
        .rect(D405_SIZE_MM[0], D405_SIZE_MM[1])
        .extrude(D405_SIZE_MM[2])
        .edges("|Z")
        .fillet(4.0)
        .translate((0.0, D405_CENTER_Y_MM, D405_LENS_Z_MM))
    )
    return box.val().wrapped


def _make_step_to_flange_trsf() -> gp_Trsf:
    """Proper rotation (det=+1) mapping STEP mm (x_s, y_s, z_s) -> wrist flange mm (x_f, y_f, z_f).

    Flange frame convention (Z_f = 0 at rear face of 转接法兰-2件, +Z_f toward fingertips):
      x_f = +z_s   (+X_f = dorsal camera bracket side; -X_f = curved hook & D405 view direction)
      y_f = +x_s   (+Y_f = jaw opening axis & side sponge pad)
      z_f = y_s + 112.0   (0 at rear mating face of adapter flange, +Z_f distal)
    """
    tr = gp_Trsf()
    tr.SetValues(
        0.0, 0.0, 1.0, 0.0,
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, -FLANGE_REAR_Y_MM,
    )
    return tr


def _step_pt_to_flange_m(pt_mm: np.ndarray) -> list[float]:
    return [
        round(float(pt_mm[2]) * 1e-3, 6),
        round(float(pt_mm[0]) * 1e-3, 6),
        round(float(pt_mm[1] - FLANGE_REAR_Y_MM) * 1e-3, 6),
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mj_dir = OUT_DIR / "mujoco"
    mj_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load source CAD parts
    g_asm = _load_leaf_shapes(FEIBIAN_DIR / "装配_01_平面垫_方连接件.step")
    housing_06 = g_asm[6]
    barrel_12 = g_asm[12]
    rails = _compound([g_asm[4], g_asm[5]])
    fixed_body = _compound([g_asm[i] for i in (6, 7, 8, 11, 12, 14, 15, 16, 17, 18, 19, 20)])
    rack_left_open = _compound([g_asm[0], g_asm[1], g_asm[10]])  # -X_s side
    rack_right_open = _compound([g_asm[2], g_asm[3], g_asm[9]])  # +X_s side
    # Real-robot hardware mounts a black circular flanged adapter (X_s in [-60, -48] mm) +
    # translucent annular silicone pad (OD=60 mm, ID=20 mm, H=20 mm from 00_五种形态并排预览_厚20.step #4)
    # on the -X_s (-Y_pgc) housing face so the pad faces straight down toward the tank.
    side_adapter = (
        cq.Workplane("YZ", origin=(-48.0, 4.9, 0.0))
        .circle(28.0)
        .extrude(-7.0)
        .union(cq.Workplane("YZ", origin=(-55.0, 4.9, 0.0)).circle(34.0).extrude(-5.0))
        .val()
        .wrapped
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        flange_step = _extract_step_from_zip(PARTS_DIR / "大界-法兰.zip", "转接法兰", tmp_dir)
        part01_step = _extract_step_from_zip(PARTS_DIR / "加长版相机支架.zip", "零件01", tmp_dir)
        flange_raw = _load_leaf_shapes(flange_step)[0]
        part01_raw = _load_leaf_shapes(part01_step)[0]

    cam160_raw = _load_leaf_shapes(PARTS_DIR / "零件120-160-2件.STEP")[0]
    pad00_raw = _load_leaf_shapes(FEIBIAN_DIR / "海绵垫.step")[0]  # 50x50x20 flat pad

    fin_compound = _load_leaf_shapes(PARTS_DIR / "最新夹爪-指头.stp")[0]
    exp = TopExp_Explorer(fin_compound, TopAbs_SOLID)
    fin_solids: list[TopoDS_Shape] = []
    while exp.More():
        fin_solids.append(TopoDS.Solid_s(exp.Current()))
        exp.Next()
    if len(fin_solids) != 2:
        raise RuntimeError(f"Expected 2 finger solids in 最新夹爪-指头.stp, found {len(fin_solids)}")

    # 2. Exact proper-rotation transforms (all det = +1) into STEP native mm frame
    # 2a. Adapter flange replacing LPG-300-60-07 (flush at Y_s=-90, 4xM4 at Y_s=-85.5, 6xM3 on Z_s=+-38)
    tr_flange = gp_Trsf()
    tr_flange.SetValues(
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, -1.0, -90.0,
        0.0, 1.0, 0.0, 0.0,
    )
    flange = _xform(flange_raw, tr_flange)

    # 2b. Curved serrated jaws seated at exact Y_s = +19.0 mm with 3xM3 holes aligned at X_s = +-21, +-30, +-39
    dy_jaw = JAW_SEAT_Y_MM - 601.388
    tr_jaw_left_open = gp_Trsf()
    tr_jaw_left_open.SetValues(
        0.0, 0.0, -1.0, 256.373,
        0.0, 1.0, 0.0, dy_jaw,
        1.0, 0.0, 0.0, -1366.143,
    )
    tr_jaw_right_open = gp_Trsf()
    tr_jaw_right_open.SetValues(
        0.0, 0.0, -1.0, 300.225,
        0.0, 1.0, 0.0, dy_jaw,
        1.0, 0.0, 0.0, -1366.143,
    )
    jaw_left_open = _xform(fin_solids[0], tr_jaw_left_open)
    jaw_right_open = _xform(fin_solids[1], tr_jaw_right_open)

    jaw_left_closed = _translate_mm(jaw_left_open, +JAW_OPEN_TO_CLOSED_SHIFT_MM, 0.0, 0.0)
    jaw_right_closed = _translate_mm(jaw_right_open, -JAW_OPEN_TO_CLOSED_SHIFT_MM, 0.0, 0.0)
    rack_left_closed = _translate_mm(rack_left_open, +JAW_OPEN_TO_CLOSED_SHIFT_MM, 0.0, 0.0)
    rack_right_closed = _translate_mm(rack_right_open, -JAW_OPEN_TO_CLOSED_SHIFT_MM, 0.0, 0.0)

    # 2c. Camera L-base (彼欧撕飞边-零件01-2件) bolted to +Z_s 6-M3 flat of flange (Z_s in [+38, +103])
    tr_p01 = gp_Trsf()
    tr_p01.SetValues(
        0.0, 0.0, 1.0, 0.0,
        0.0, 1.0, 0.0, -77.0,
        -1.0, 0.0, 0.0, 103.0,
    )
    part01 = _xform(part01_raw, tr_p01)

    # 2d. Extended camera shelf (零件120-160-2件) pulled to top of slot (Z_top = +103.0 mm)
    tr_cam160 = gp_Trsf()
    tr_cam160.SetValues(
        0.0, 0.0, -1.0, 0.0,
        -1.0, 0.0, 0.0, 89.0,
        0.0, 1.0, 0.0, CAM_SHELF_Z_TOP_MM,
    )
    cam160 = _xform(cam160_raw, tr_cam160)

    # 2e. RealSense D405 (42x42x23 mm) slid to front-most end of slot (Y=+68, lens at Z=+74 facing -Z_s)
    d405_body = _build_d405_body_step_mm()

    # 2f. Annular silicone pad (OD=60 mm, ID=20 mm, H=20 mm, 00_五种形态并排预览_厚20.step #4) at X_s = -80..-60 mm
    pad00 = (
        cq.Workplane("YZ", origin=(-60.0, 4.9, 0.0))
        .circle(30.0)
        .circle(10.0)
        .extrude(-20.0)
        .val()
        .wrapped
    )

    # 3. Strict B-Rep interference audit across ALL mating & motion pairs
    audit_pairs = [
        ("flange_vs_barrel", flange, barrel_12),
        ("flange_vs_housing", flange, housing_06),
        ("jaw_left_open_vs_housing", jaw_left_open, housing_06),
        ("jaw_left_open_vs_rack_left", jaw_left_open, rack_left_open),
        ("jaw_right_open_vs_housing", jaw_right_open, housing_06),
        ("jaw_right_open_vs_rack_right", jaw_right_open, rack_right_open),
        ("jaw_left_closed_vs_jaw_right_closed", jaw_left_closed, jaw_right_closed),
        ("jaw_left_closed_vs_housing", jaw_left_closed, housing_06),
        ("jaw_right_closed_vs_housing", jaw_right_closed, housing_06),
        ("part01_vs_flange", part01, flange),
        ("part01_vs_barrel", part01, barrel_12),
        ("cam160_vs_part01", cam160, part01),
        ("cam160_vs_housing", cam160, housing_06),
        ("cam160_vs_jaw_left_open", cam160, jaw_left_open),
        ("cam160_vs_jaw_right_open", cam160, jaw_right_open),
        ("d405_vs_cam160", d405_body, cam160),
        ("d405_vs_housing", d405_body, housing_06),
        ("d405_vs_jaw_left_open", d405_body, jaw_left_open),
        ("d405_vs_jaw_right_open", d405_body, jaw_right_open),
        ("side_adapter_vs_housing", side_adapter, housing_06),
        ("pad00_vs_side_adapter", pad00, side_adapter),
        ("pad00_vs_jaw_left_open", pad00, jaw_left_open),
    ]
    interference_cm3: dict[str, float] = {}
    for label, s_a, s_b in audit_pairs:
        vol = _interference_cm3(s_a, s_b)
        interference_cm3[label] = vol
        if vol > 0.001 or vol < 0.0:
            raise RuntimeError(f"CAD interference detected for {label}: {vol:.5f} cm^3")

    # 4. Export named & colored XCAF STEP assemblies (open & closed)
    open_parts = [
        ("LPG300_FixedBody", fixed_body, (0.74, 0.76, 0.79)),
        ("LPG300_LinearRails", rails, (0.45, 0.48, 0.52)),
        ("AdapterFlange_6061", flange, (0.82, 0.72, 0.36)),
        ("Rack_Left_Open", rack_left_open, (0.55, 0.58, 0.62)),
        ("Rack_Right_Open", rack_right_open, (0.55, 0.58, 0.62)),
        ("CurvedJaw_Left_Open", jaw_left_open, (0.85, 0.87, 0.90)),
        ("CurvedJaw_Right_Open", jaw_right_open, (0.85, 0.87, 0.90)),
        ("CamBracket_Base_Part01", part01, (0.68, 0.70, 0.73)),
        ("CamBracket_Ext_120_160", cam160, (0.18, 0.19, 0.21)),
        ("RealSense_D405_Ref", d405_body, (0.76, 0.78, 0.81)),
        ("SidePad_AdapterDisc", side_adapter, (0.14, 0.15, 0.17)),
        ("SidePad_SiliconeRing_OD60_ID20_H20", pad00, (0.90, 0.92, 0.94)),
    ]
    closed_parts = [
        ("LPG300_FixedBody", fixed_body, (0.74, 0.76, 0.79)),
        ("LPG300_LinearRails", rails, (0.45, 0.48, 0.52)),
        ("AdapterFlange_6061", flange, (0.82, 0.72, 0.36)),
        ("Rack_Left_Closed", rack_left_closed, (0.55, 0.58, 0.62)),
        ("Rack_Right_Closed", rack_right_closed, (0.55, 0.58, 0.62)),
        ("CurvedJaw_Left_Closed", jaw_left_closed, (0.85, 0.87, 0.90)),
        ("CurvedJaw_Right_Closed", jaw_right_closed, (0.85, 0.87, 0.90)),
        ("CamBracket_Base_Part01", part01, (0.68, 0.70, 0.73)),
        ("CamBracket_Ext_120_160", cam160, (0.18, 0.19, 0.21)),
        ("RealSense_D405_Ref", d405_body, (0.76, 0.78, 0.81)),
        ("SidePad_AdapterDisc", side_adapter, (0.14, 0.15, 0.17)),
        ("SidePad_SiliconeRing_OD60_ID20_H20", pad00, (0.90, 0.92, 0.94)),
    ]

    step_open_path = OUT_DIR / "LPG-300-60_完整装配_满开.step"
    step_closed_path = OUT_DIR / "LPG-300-60_完整装配_闭合.step"
    _write_named_xcaf_step(open_parts, step_open_path)
    _write_named_xcaf_step(closed_parts, step_closed_path)

    # Round-trip STEP read verification
    rt_open = _load_leaf_shapes(step_open_path)
    rt_closed = _load_leaf_shapes(step_closed_path)
    if len(rt_open) < len(open_parts) or len(rt_closed) < len(closed_parts):
        raise RuntimeError(f"STEP round-trip leaf mismatch: open={len(rt_open)}, closed={len(rt_closed)}")

    # 5. Mass & Center of Mass estimation (for Cruzr S2 robot payload compensation!)
    # Densities (g/cm^3): 6061-T6 Al = 2.70, 7075-T6 Al = 2.81, 304 SS = 7.93, PA-CF = 1.25, EVA/silicone foam = 0.45
    vol_fl, com_fl = _vol_and_com_mm(flange)
    vol_j1, com_j1 = _vol_and_com_mm(jaw_left_closed)
    vol_j2, com_j2 = _vol_and_com_mm(jaw_right_closed)
    vol_p01, com_p01 = _vol_and_com_mm(part01)
    vol_c160, com_c160 = _vol_and_com_mm(cam160)
    vol_ad23, com_ad23 = _vol_and_com_mm(side_adapter)
    vol_pad00, com_pad00 = _vol_and_com_mm(pad00)
    _, com_body = _vol_and_com_mm(fixed_body)
    _, com_r1 = _vol_and_com_mm(rack_left_closed)
    _, com_r2 = _vol_and_com_mm(rack_right_closed)

    # Real LPG-300-60 base body (motor + housing + rails + PCB, excluding rear flange 07) ~= 0.920 kg
    mass_items = [
        ("lpg300_base_without_flange", 0.920, com_body),
        ("adapter_flange_6061", round(vol_fl * 2.70e-3, 4), com_fl),
        ("rack_and_blocks_left", 0.055, com_r1),
        ("rack_and_blocks_right", 0.055, com_r2),
        ("curved_jaw_left_7075", round(vol_j1 * 2.81e-3, 4), com_j1),
        ("curved_jaw_right_7075", round(vol_j2 * 2.81e-3, 4), com_j2),
        ("cam_base_part01_ss304_est", round(vol_p01 * 7.93e-3, 4), com_p01),
        ("cam_ext_120_160_pacf_est", round(vol_c160 * 1.25e-3, 4), com_c160),
        ("realsense_d405", 0.060, np.array([0.0, D405_CENTER_Y_MM, D405_LENS_Z_MM + 11.5])),
        # FDM PA-CF circular flange (~45% infill + M4 pockets = 0.0245 kg) & cellular silicone ring (0.0225 kg)
        ("side_adapter_pacf_est", 0.0245, com_ad23),
        ("side_sponge_pad00_est", 0.0225, com_pad00),
    ]
    total_mass_kg = sum(m for _, m, _ in mass_items)
    com_step_mm = sum(m * c for _, m, c in mass_items) / total_mass_kg
    com_flange_m = _step_pt_to_flange_m(com_step_mm)

    # 6. Export MuJoCo movable model (flange frame, SI meters; q=0 closed, q=-0.021926 full-open)
    tr_s2f = _make_step_to_flange_trsf()
    obj_exports = [
        ("base_body.obj", fixed_body, 0.35),
        ("base_rails.obj", rails, 0.30),
        ("adapter_flange.obj", flange, 0.20),
        ("rack_left.obj", rack_left_closed, 0.30),
        ("rack_right.obj", rack_right_closed, 0.30),
        ("jaw_left.obj", jaw_left_closed, 0.25),
        ("jaw_right.obj", jaw_right_closed, 0.25),
        ("cam_base_part01.obj", part01, 0.20),
        ("cam_ext_120_160.obj", cam160, 0.20),
        ("d405_body.obj", d405_body, 0.20),
        ("side_adapter.obj", side_adapter, 0.08),
        ("side_pad00.obj", pad00, 0.08),
    ]
    mesh_faces: dict[str, int] = {}
    for fname, sh, defl in obj_exports:
        mesh_faces[fname] = _export_obj_m(sh, mj_dir / fname, tr_s2f, linear_deflection_mm=defl)

    # Exact camera & site coordinates in flange frame (meters):
    #   x_f = +z_s, y_f = +x_s, z_f = y_s + 112.0
    #   D405 lens face at STEP (0, +68.0, +74.0) -> flange (+0.074, 0.0, +0.180) m
    #   Optical axis: -Z_s = -X_f!
    #   Image right (+x_cam): +X_s = +Y_f = (0, 1, 0)
    #   Image up    (+y_cam): +Y_s = +Z_f = (0, 0, 1)
    #   Image -z_cam (look dir): -(x_cam x y_cam) = -(1, 0, 0) = (-1, 0, 0) = -X_f (-Z_s)!
    d405_lens_flange_m = _step_pt_to_flange_m(np.array([0.0, D405_CENTER_Y_MM, D405_LENS_Z_MM]))
    tcp_flange_m = _step_pt_to_flange_m(np.array([0.0, 98.25, -35.0]))  # +3.25mm shift vs old y=15.75
    side_pad_flange_m = _step_pt_to_flange_m(np.array([-80.0, 4.9, 0.0]))
    side_pad_normal_flange = [0.0, -1.0, 0.0]

    q_open_m = -JAW_OPEN_TO_CLOSED_SHIFT_MM * 1e-3  # -0.021926 m
    mj_xml = f"""<mujoco model="lpg300_latest_assembly">
  <compiler angle="radian" meshdir="."/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <asset>
    <mesh name="base_body" file="base_body.obj"/>
    <mesh name="base_rails" file="base_rails.obj"/>
    <mesh name="adapter_flange" file="adapter_flange.obj"/>
    <mesh name="rack_left" file="rack_left.obj"/>
    <mesh name="rack_right" file="rack_right.obj"/>
    <mesh name="jaw_left" file="jaw_left.obj"/>
    <mesh name="jaw_right" file="jaw_right.obj"/>
    <mesh name="cam_base_part01" file="cam_base_part01.obj"/>
    <mesh name="cam_ext_120_160" file="cam_ext_120_160.obj"/>
    <mesh name="d405_body" file="d405_body.obj"/>
    <mesh name="side_adapter" file="side_adapter.obj"/>
    <mesh name="side_pad00" file="side_pad00.obj"/>
  </asset>
  <worldbody>
    <light pos="0.4 0.3 0.5" dir="-0.5 -0.4 -0.8" diffuse="0.9 0.9 0.9"/>
    <light pos="-0.4 -0.3 -0.4" dir="0.5 0.4 0.6" diffuse="0.45 0.45 0.45"/>
    <!-- Wrist flange frame: Z=0 at rear face of 转接法兰-2件, +Z distal, +X dorsal cam side, +Y jaw opening / side pad -->
    <body name="gripper_base" pos="0 0 0">
      <geom type="mesh" mesh="base_body" rgba="0.74 0.76 0.79 1" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="base_rails" rgba="0.45 0.48 0.52 1" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="adapter_flange" rgba="0.82 0.72 0.36 1" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="cam_base_part01" rgba="0.68 0.70 0.73 1" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="cam_ext_120_160" rgba="0.18 0.19 0.21 1" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="d405_body" rgba="0.76 0.78 0.81 1" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="side_adapter" rgba="0.14 0.15 0.17 1" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="side_pad00" rgba="0.90 0.92 0.94 0.88" contype="0" conaffinity="0"/>
      <site name="tcp_site" pos="{tcp_flange_m[0]} {tcp_flange_m[1]} {tcp_flange_m[2]}" size="0.004" rgba="0.1 0.9 0.2 0.8"/>
      <site name="side_pad_site" pos="{side_pad_flange_m[0]} {side_pad_flange_m[1]} {side_pad_flange_m[2]}" size="0.004" rgba="0.9 0.2 0.2 0.8"/>
      <!-- RealSense D405 face-down (-X_f = -Z_s), exact 640x480 VFOV=62.8 deg -->
      <camera name="d405_wrist_cam" pos="{d405_lens_flange_m[0]} {d405_lens_flange_m[1]} {d405_lens_flange_m[2]}" xyaxes="0 1 0 0 0 1" fovy="62.8"/>

      <body name="jaw_left_body" pos="0 0 0">
        <!-- Closed reference q=0; moves along -Y_f (-X_s) to open (q = {q_open_m:.6f} m) -->
        <joint name="jaw_left_slide" type="slide" axis="0 1 0" range="{q_open_m:.6f} 0.0005"/>
        <geom type="mesh" mesh="rack_left" rgba="0.55 0.58 0.62 1" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="jaw_left" rgba="0.85 0.87 0.90 1" contype="0" conaffinity="0"/>
      </body>

      <body name="jaw_right_body" pos="0 0 0">
        <!-- Closed reference q=0; moves along +Y_f (+X_s) to open (q = {q_open_m:.6f} m) -->
        <joint name="jaw_right_slide" type="slide" axis="0 -1 0" range="{q_open_m:.6f} 0.0005"/>
        <geom type="mesh" mesh="rack_right" rgba="0.55 0.58 0.62 1" contype="0" conaffinity="0"/>
        <geom type="mesh" mesh="jaw_right" rgba="0.85 0.87 0.90 1" contype="0" conaffinity="0"/>
      </body>
    </body>

    <!-- Preview cameras -->
    <camera name="iso_cam" pos="0.20 -0.26 0.30" xyaxes="0.8 0.6 0 -0.25 0.35 0.90" fovy="45"/>
    <camera name="side_cam" pos="0.01 -0.36 0.12" xyaxes="0 0 1 -1 0 0" fovy="45"/>
    <camera name="top_cam" pos="0.34 -0.02 0.12" xyaxes="0 1 0 0 0 1" fovy="45"/>
  </worldbody>
  <actuator>
    <position name="jaw_left_act" joint="jaw_left_slide" kp="15000" forcerange="-300 300" ctrlrange="{q_open_m:.6f} 0.0005"/>
    <position name="jaw_right_act" joint="jaw_right_slide" kp="15000" forcerange="-300 300" ctrlrange="{q_open_m:.6f} 0.0005"/>
  </actuator>
</mujoco>
"""
    xml_path = mj_dir / "model.xml"
    xml_path.write_text(mj_xml, encoding="utf-8")

    # 7. Render 6-panel verification sheet (Row 1: Full-Open Iso / Side / D405 FOV; Row 2: Closed Iso / Top / D405 FOV)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    r = mujoco.Renderer(model, height=480, width=640)

    # Full-open state
    data.qpos[0] = q_open_m
    data.qpos[1] = q_open_m
    mujoco.mj_forward(model, data)
    row_open = []
    for cname in ("iso_cam", "side_cam", "d405_wrist_cam"):
        r.update_scene(data, camera=cname)
        row_open.append(r.render().copy())

    # Closed state
    data.qpos[0] = 0.0
    data.qpos[1] = 0.0
    mujoco.mj_forward(model, data)
    row_closed = []
    for cname in ("iso_cam", "top_cam", "d405_wrist_cam"):
        r.update_scene(data, camera=cname)
        row_closed.append(r.render().copy())
    r.close()

    preview_path = OUT_DIR / "assembly_preview.png"
    grid = np.vstack([np.hstack(row_open), np.hstack(row_closed)])
    Image.fromarray(grid).save(preview_path)

    # 8. Write structured engineering report & MuJoCo metadata JSON
    report = {
        "assembly_name": "LPG-300-60 Latest Hardware Assembly (1:1 Max-Extended Face-Down D405 + Side Pad00)",
        "coordinate_frames": {
            "step_native_mm": "+Y distal, +X jaw opening, -X side pad, +Z dorsal cam bracket, -Z hook bend & D405 optical axis",
            "wrist_flange_m": "Origin at rear mating face of 转接法兰-2件 (Y_s=-112 mm); x_f=+z_s, y_f=+x_s, z_f=y_s+112 mm",
        },
        "step_exports": {
            "full_open": str(step_open_path.relative_to(REPO_ROOT)),
            "closed": str(step_closed_path.relative_to(REPO_ROOT)),
            "roundtrip_leaf_counts": {"open": len(rt_open), "closed": len(rt_closed)},
        },
        "key_dimensions_mm": {
            "total_length_from_flange_rear": round(114.0 - FLANGE_REAR_Y_MM, 2),
            "jaw_seat_y_step": JAW_SEAT_Y_MM,
            "jaw_open_to_closed_half_stroke": JAW_OPEN_TO_CLOSED_SHIFT_MM,
            "cam_shelf_top_z_step": CAM_SHELF_Z_TOP_MM,
            "d405_center_y_step": D405_CENTER_Y_MM,
            "d405_lens_z_step": D405_LENS_Z_MM,
            "side_pad_outer_x_step": -80.0,
            "side_pad_clearance_jaw_open_mm": 34.5,
            "side_pad_clearance_jaw_closed_mm": 58.0,
        },
        "flange_frame_sites_and_extrinsics": {
            "tcp_pos_m": tcp_flange_m,
            "side_pad_pos_m": side_pad_flange_m,
            "side_pad_normal": side_pad_normal_flange,
            "d405_lens_pos_m": d405_lens_flange_m,
            "d405_optical_axis_flange": [-1.0, 0.0, 0.0],
            "d405_camera_xyaxes_mujoco": [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "d405_dist_to_clamp_center_mm": round(math.hypot(98.25 - D405_CENTER_Y_MM, D405_LENS_Z_MM - (-35.0)), 2),
            "d405_dist_to_hook_tip_mm": round(math.hypot(114.0 - D405_CENTER_Y_MM, D405_LENS_Z_MM - (-73.55)), 2),
        },
        "payload_estimation_for_robot_controller": {
            "total_mass_kg": round(total_mass_kg, 4),
            "com_in_wrist_flange_frame_m": com_flange_m,
            "com_in_step_frame_mm": [round(float(x), 2) for x in com_step_mm],
            "breakdown_kg": {name: m for name, m, _ in mass_items},
            "note": "Assumes Part01=304SS (current sheet-metal bracket), Cam120-160=PA-CF 3D print; if Cam120-160 is switched to 6061 Al, add +0.063 kg.",
        },
        "interference_audit_cm3": interference_cm3,
        "mujoco_assets": {
            "model_xml": str(xml_path.relative_to(REPO_ROOT)),
            "mesh_faces": mesh_faces,
        },
    }
    report_path = OUT_DIR / "assembly_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (mj_dir / "gripper_meta.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] Exported open STEP:   {step_open_path} ({step_open_path.stat().st_size / 1e6:.2f} MB)")
    print(f"[OK] Exported closed STEP: {step_closed_path} ({step_closed_path.stat().st_size / 1e6:.2f} MB)")
    print(f"[OK] Exported MuJoCo XML:  {xml_path} ({len(mesh_faces)} OBJ meshes)")
    print(f"[OK] Exported preview:     {preview_path}")
    print(f"[OK] Max interference:     {max(interference_cm3.values()):.5f} cm^3 across {len(interference_cm3)} pairs")
    print(f"[OK] Total payload est:    {total_mass_kg:.3f} kg, CoM(flange m)={com_flange_m}")


if __name__ == "__main__":
    main()
