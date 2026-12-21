# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Parametric CAD generator, B-Rep auditor, and exporter for the 24-deg C2b D405 wrist camera brackets.

Designs, validates, and exports two left-right symmetric manufacturing variants of the fixed
24-deg C2b Intel RealSense D405 wrist camera bracket for Cruzr S2 #6214 (``LPG-300-60`` +
curved serrated jaws + side pressing pad):
  - ``C2b_PACF_3DPrint``: PA-CF FDM/SLS variant with solid 4.5 mm twin gusset webs and zip-tie slots
  - ``C2b_Al6061_CNC``: 6061-T6 CNC variant with 3.5 mm twin gusset webs, R3.5 mm triangular
    lightening pockets, and zip-tie slots

All geometry is authored in the exact STEP-native mm coordinate frame of ``build_assembly.py``:
  - ``+X_s``: jaw-opening axis (bracket is strictly symmetric across ``X_s = 0`` so L and R arms share one part)
  - ``+Y_s``: distal toward fingertips (adapter flange rear mating face at ``Y_s = -112.0 mm``)
  - ``+Z_s``: dorsal camera bracket side (flange mounting flat at ``Z_s = +38.0 mm``)

Exports under ``feibian/夹爪/assembled/c2b_bracket/``:
  - ``D405_C2b_24deg_PACF_3DPrint.step`` and ``.stl``
  - ``D405_C2b_24deg_Al6061_CNC.step`` and ``.stl``
  - ``LPG-300-60_C2b_PACF_满开.step`` and ``LPG-300-60_C2b_PACF_闭合.step``
  - ``LPG-300-60_C2b_Al6061_满开.step`` and ``LPG-300-60_C2b_Al6061_闭合.step``
  - ``mujoco/cam_bracket_c2b_pacf.obj``, ``mujoco/cam_bracket_c2b_al6061.obj``, ``mujoco/d405_body_c2b.obj``
  - ``c2b_bracket_report.json``
  - ``c2b_bracket_engineering_preview.png``

Usage::

    .venv-sim/bin/python feibian/夹爪/assembled/build_c2b_camera_brackets.py
"""

from __future__ import annotations

import json
import logging
import math
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import cadquery as cq
import matplotlib
import mujoco
import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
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

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LOGGER = logging.getLogger("build_c2b_camera_brackets")

REPO_ROOT = Path(__file__).resolve().parents[3]
FEIBIAN_DIR = REPO_ROOT / "feibian"
PARTS_DIR = FEIBIAN_DIR / "夹爪"
ASSEMBLED_DIR = PARTS_DIR / "assembled"
OUT_DIR = ASSEMBLED_DIR / "c2b_bracket"

# Verified raw CAD datums in STEP native mm frame (+X_s jaw open, +Y_s distal, +Z_s dorsal)
FLANGE_REAR_Y_MM = -112.0
FLANGE_FRONT_Y_MM = -90.0
FLANGE_TOP_Z_MM = 38.0
FLANGE_M3_XS_MM = (-15.0, 0.0, 15.0)
FLANGE_M3_YS_MM = (-106.0, -96.0)
M3_CLEARANCE_DIA_MM = 3.4
WRENCH_CYL_DIA_MM = 7.0
WRENCH_CYL_LEN_MM = 35.0
JAW_SEAT_Y_MM = 19.0
JAW_OPEN_TO_CLOSED_SHIFT_MM = 21.926
SIXFORCE_FLANGE_Z_OFFSET_M = 0.019

# Baseline camera bracket mass from assembly_report.json (Part01 SS304 204.9 g + Cam120-160 PA-CF 54.1 g)
BASELINE_BRACKET_MASS_G = 259.0
D405_MASS_KG = 0.060
GRAVITY_M_S2 = 9.81

# Target C2b Intel RealSense D405 optical pose (100% left-right symmetric around X_s = 0)
C2B_PITCH_DEG = 24.0
C2B_PITCH_RAD = math.radians(C2B_PITCH_DEG)
D405_SIZE_MM = (42.0, 42.0, 23.0)
D405_CORNER_RADIUS_MM = 6.0
D405_FOV_V_DEG = 62.82
D405_FOV_H_DEG = 78.6
D405_LENS_STEP_MM = np.array([0.0, 44.0, 115.0], dtype=np.float64)
D405_V_OPT_STEP = np.array(
    [0.0, math.sin(C2B_PITCH_RAD), -math.cos(C2B_PITCH_RAD)], dtype=np.float64
)
D405_N_BACK_STEP = -D405_V_OPT_STEP
D405_U_DISTAL_STEP = np.array(
    [0.0, math.cos(C2B_PITCH_RAD), math.sin(C2B_PITCH_RAD)], dtype=np.float64
)
D405_BACK_STEP_MM = D405_LENS_STEP_MM + D405_SIZE_MM[2] * D405_N_BACK_STEP
D405_M3_OFFSETS_U_MM = (-10.0, 10.0)
INNER_CHANNEL_HALF_W_MM = (
    19.0  # Keeps >= 0.5 mm radial margin outside 7 mm wrench cyl at |X|=15 mm
)


@dataclass(frozen=True)
class BracketSpec:
    """Parametric manufacturing specification for a C2b 24-deg D405 wrist camera bracket."""

    name: str
    material: str
    density_g_cm3: float
    youngs_modulus_gpa: float
    base_thickness_mm: float
    saddle_thickness_mm: float
    web_thickness_mm: float
    pocket_fillet_mm: float
    include_cnc_lightening_pockets: bool
    include_ziptie_slots: bool
    step_filename: str
    stl_filename: str
    obj_filename: str


@dataclass(frozen=True)
class BracketAudit:
    """Exact B-Rep geometry, mass, structural, clearance, and STEP roundtrip audit."""

    spec_name: str
    material: str
    volume_cm3: float
    mass_g: float
    com_step_mm: list[float]
    com_flange_m: list[float]
    bbox_step_min_mm: list[float]
    bbox_step_max_mm: list[float]
    x_symmetry_error_mm: float
    delta_mass_vs_baseline_g: float
    wrist_torque_contribution_nm: float
    analytical_deflection_5g_mm: float
    analytical_f1_hz: float
    interference_cm3: dict[str, float]
    wrench_clearance_cm3: dict[str, float]
    fov_frustum_interference_cm3: float
    roundtrip_flange_6xm3_max_err_mm: float
    roundtrip_d405_2xm3_max_err_mm: float
    roundtrip_hole_errors_mm: dict[str, float]


BRACKET_SPECS: tuple[BracketSpec, ...] = (
    BracketSpec(
        name="C2b_PACF_3DPrint",
        material="PA-CF",
        density_g_cm3=1.25,
        youngs_modulus_gpa=6.5,
        base_thickness_mm=5.0,
        saddle_thickness_mm=5.0,
        web_thickness_mm=4.5,
        pocket_fillet_mm=3.0,
        include_cnc_lightening_pockets=False,
        include_ziptie_slots=True,
        step_filename="D405_C2b_24deg_PACF_3DPrint.step",
        stl_filename="D405_C2b_24deg_PACF_3DPrint.stl",
        obj_filename="cam_bracket_c2b_pacf.obj",
    ),
    BracketSpec(
        name="C2b_Al6061_CNC",
        material="6061-T6",
        density_g_cm3=2.70,
        youngs_modulus_gpa=69.0,
        base_thickness_mm=5.0,
        saddle_thickness_mm=4.5,
        web_thickness_mm=3.5,
        pocket_fillet_mm=3.5,
        include_cnc_lightening_pockets=True,
        include_ziptie_slots=True,
        step_filename="D405_C2b_24deg_Al6061_CNC.step",
        stl_filename="D405_C2b_24deg_Al6061_CNC.stl",
        obj_filename="cam_bracket_c2b_al6061.obj",
    ),
)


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


def _fuse_shapes(shapes: list[TopoDS_Shape]) -> TopoDS_Shape:
    if not shapes:
        raise ValueError("Expected at least one shape to fuse, got empty list")
    acc = shapes[0]
    for sh in shapes[1:]:
        op = BRepAlgoAPI_Fuse(acc, sh)
        op.Build()
        if not op.IsDone():
            raise RuntimeError("BRepAlgoAPI_Fuse failed while building bracket")
        acc = op.Shape()
    return acc


def _cut_shapes(base: TopoDS_Shape, cutters: list[TopoDS_Shape]) -> TopoDS_Shape:
    acc = base
    for cutter in cutters:
        op = BRepAlgoAPI_Cut(acc, cutter)
        op.Build()
        if not op.IsDone():
            raise RuntimeError("BRepAlgoAPI_Cut failed while cutting bracket feature")
        acc = op.Shape()
    return acc


def _bbox_mm(shape: TopoDS_Shape) -> tuple[list[float], list[float]]:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, True, False)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return [round(x0, 3), round(y0, 3), round(z0, 3)], [
        round(x1, 3),
        round(y1, 3),
        round(z1, 3),
    ]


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
    return round(vol, 6)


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
            if (
                not info.is_dir()
                and fname.lower().endswith((".step", ".stp"))
                and keyword in fname
            ):
                out = dst_dir / Path(fname).name
                out.write_bytes(zf.read(info))
                return out
    raise FileNotFoundError(f"Could not find STEP matching {keyword!r} in {zip_path}")


def _write_named_xcaf_step(
    named_parts: list[tuple[str, TopoDS_Shape, tuple[float, float, float]]],
    out_step: Path,
) -> None:
    """Export an XCAF STEP assembly (or named single part) with colors for SolidWorks/CNC."""
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    root_lbl = st.NewShape()
    TDataStd_Name.Set_s(root_lbl, TCollection_ExtendedString(out_step.stem))

    for name, shape, (r, g, b) in named_parts:
        part_lbl = st.AddShape(shape, False)
        TDataStd_Name.Set_s(part_lbl, TCollection_ExtendedString(name))
        ct.SetColor(
            part_lbl, Quantity_Color(r, g, b, Quantity_TOC_RGB), XCAFDoc_ColorGen
        )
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


def _make_step_to_flange_trsf() -> gp_Trsf:
    """Proper rotation (det=+1) mapping STEP mm (x_s, y_s, z_s) -> wrist flange mm (x_f, y_f, z_f)."""
    tr = gp_Trsf()
    tr.SetValues(
        0.0,
        0.0,
        1.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        -FLANGE_REAR_Y_MM,
    )
    return tr


def _step_pt_to_flange_m(pt_mm: np.ndarray) -> list[float]:
    return [
        round(float(pt_mm[2]) * 1e-3, 6),
        round(float(pt_mm[0]) * 1e-3, 6),
        round(float(pt_mm[1] - FLANGE_REAR_Y_MM) * 1e-3, 6),
    ]


def _step_vec_to_flange(vec: np.ndarray) -> list[float]:
    return [round(float(vec[2]), 6), round(float(vec[0]), 6), round(float(vec[1]), 6)]


def _export_obj_m(
    shape: TopoDS_Shape,
    out_obj: Path,
    tr_step_mm_to_flange_mm: gp_Trsf,
    linear_deflection_mm: float = 0.20,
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
                faces.append(
                    (
                        base_v + a + 1,
                        base_uv + a + 1,
                        base_n + a + 1,
                        base_v + b + 1,
                        base_uv + b + 1,
                        base_n + b + 1,
                        base_v + c + 1,
                        base_uv + c + 1,
                        base_n + c + 1,
                    )
                )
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


def _make_d405_local_to_step_trsf(origin_step_mm: np.ndarray) -> gp_Trsf:
    """Proper rotation (det=+1) mapping D405 local (x, u_distal, n_back) -> STEP (X_s, Y_s, Z_s)."""
    c = math.cos(C2B_PITCH_RAD)
    s = math.sin(C2B_PITCH_RAD)
    tr = gp_Trsf()
    tr.SetValues(
        1.0,
        0.0,
        0.0,
        float(origin_step_mm[0]),
        0.0,
        c,
        -s,
        float(origin_step_mm[1]),
        0.0,
        s,
        c,
        float(origin_step_mm[2]),
    )
    return tr


def _build_d405_body_c2b_step_mm() -> TopoDS_Shape:
    """Build exact 42 x 42 x 23 mm (R6 corners) RealSense D405 solid at C2b 24-deg pose."""
    local_box = (
        cq.Workplane("XY")
        .rect(D405_SIZE_MM[0], D405_SIZE_MM[1])
        .extrude(D405_SIZE_MM[2])
        .edges("|Z")
        .fillet(D405_CORNER_RADIUS_MM)
        .val()
        .wrapped
    )
    return _xform(local_box, _make_d405_local_to_step_trsf(D405_LENS_STEP_MM))


def _build_d405_fov_frustum_step_mm(
    near_mm: float = 0.5, far_mm: float = 250.0
) -> TopoDS_Shape:
    """Build exact D405 optical FOV frustum (78.6 deg H x 62.82 deg V) forward along v_opt."""
    th_h = math.radians(D405_FOV_H_DEG * 0.5)
    th_v = math.radians(D405_FOV_V_DEG * 0.5)
    w_near, h_near = 2.0 * near_mm * math.tan(th_h), 2.0 * near_mm * math.tan(th_v)
    w_far, h_far = 2.0 * far_mm * math.tan(th_h), 2.0 * far_mm * math.tan(th_v)

    # Local frame has +Z along n_back = -v_opt, so forward along v_opt is negative Z.
    frustum_local = (
        cq.Workplane("XY", origin=(0.0, 0.0, -near_mm))
        .rect(w_near, h_near)
        .workplane(offset=-(far_mm - near_mm))
        .rect(w_far, h_far)
        .loft(ruled=True)
        .val()
        .wrapped
    )
    return _xform(frustum_local, _make_d405_local_to_step_trsf(D405_LENS_STEP_MM))


def _make_cylinder_along_axis(
    origin_mm: np.ndarray,
    axis_dir: np.ndarray,
    radius_mm: float,
    length_mm: float,
) -> TopoDS_Shape:
    """Build a right circular cylinder starting at origin_mm extending length_mm along axis_dir."""
    axis_u = axis_dir / np.linalg.norm(axis_dir)
    z_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cyl_z = cq.Workplane("XY").circle(radius_mm).extrude(length_mm).val().wrapped
    tr = gp_Trsf()
    dot = float(np.clip(np.dot(z_vec, axis_u), -1.0, 1.0))
    if dot < 1.0 - 1e-12:
        if dot < -1.0 + 1e-12:
            tr.SetRotation(
                gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(1.0, 0.0, 0.0)), math.pi
            )
        else:
            rot_ax = np.cross(z_vec, axis_u)
            rot_ax /= np.linalg.norm(rot_ax)
            angle = math.acos(dot)
            tr.SetRotation(
                gp_Ax1(
                    gp_Pnt(0.0, 0.0, 0.0),
                    gp_Dir(float(rot_ax[0]), float(rot_ax[1]), float(rot_ax[2])),
                ),
                angle,
            )
    cyl_rot = _xform(cyl_z, tr)
    return _translate_mm(
        cyl_rot, float(origin_mm[0]), float(origin_mm[1]), float(origin_mm[2])
    )


def _extrude_yz_polygon_x(
    yz_pts: list[tuple[float, float]],
    x_start: float,
    x_end: float,
    corner_fillet_mm: float = 0.0,
) -> TopoDS_Shape:
    """Extrude a closed 2D (Y_s, Z_s) polygon from x_start to x_end along +X_s."""
    # CadQuery Workplane("YZ") uses local X = +Y_s, local Y = +Z_s, normal = +X_s.
    thickness = x_end - x_start
    if thickness <= 0.0:
        raise ValueError(f"Expected x_end > x_start, got {x_start} .. {x_end}")
    wp = (
        cq.Workplane("YZ", origin=(x_start, 0.0, 0.0))
        .polyline(yz_pts)
        .close()
        .extrude(thickness)
    )
    if corner_fillet_mm > 0.0:
        wp = wp.edges("|X").fillet(corner_fillet_mm)
    return wp.val().wrapped


def build_c2b_bracket(spec: BracketSpec) -> TopoDS_Shape:
    """Generate the exact monolithic C2b 24-deg D405 camera bracket solid in STEP mm frame."""
    # Ensure inner channel half-width >= 19.0 mm so all 6 flange M3 wrench cylinders (|X|<=18.5 mm) clear.
    outer_half_w = max(22.5, INNER_CHANNEL_HALF_W_MM + spec.web_thickness_mm)
    inner_half_w = outer_half_w - spec.web_thickness_mm

    # 1. Base pad on adapter flange +Z_s flat: Y in [-112, -90], Z in [38, 38 + base_t]
    base_len_y = FLANGE_FRONT_Y_MM - FLANGE_REAR_Y_MM
    base_pad = (
        cq.Workplane("XY")
        .box(2.0 * outer_half_w, base_len_y, spec.base_thickness_mm)
        .translate(
            (
                0.0,
                0.5 * (FLANGE_REAR_Y_MM + FLANGE_FRONT_Y_MM),
                FLANGE_TOP_Z_MM + 0.5 * spec.base_thickness_mm,
            )
        )
        .val()
        .wrapped
    )

    # 2. Sloped D405 mounting saddle flush behind D405 rear face (n_s in [0, saddle_t], u in [-22, +22])
    saddle_u_min, saddle_u_max = -22.0, 22.0
    saddle_local = (
        cq.Workplane("XY")
        .box(2.0 * outer_half_w, saddle_u_max - saddle_u_min, spec.saddle_thickness_mm)
        .translate(
            (0.0, 0.5 * (saddle_u_min + saddle_u_max), 0.5 * spec.saddle_thickness_mm)
        )
        .val()
        .wrapped
    )
    saddle = _xform(saddle_local, _make_d405_local_to_step_trsf(D405_BACK_STEP_MM))

    # 3. Twin triangular side gusset webs at outer flanks ([-outer_half_w, -inner_half_w] & [+inner_half_w, +outer_half_w])
    def _saddle_yz(u_mm: float, n_mm: float) -> tuple[float, float]:
        p = D405_BACK_STEP_MM + u_mm * D405_U_DISTAL_STEP + n_mm * D405_N_BACK_STEP
        return (float(p[1]), float(p[2]))

    p_sad_prox_bot = _saddle_yz(saddle_u_min, 0.0)
    p_sad_dist_bot = _saddle_yz(saddle_u_max, 0.0)
    p_sad_dist_top = _saddle_yz(saddle_u_max, spec.saddle_thickness_mm)
    # Dorsal side flange stiffens the saddle root without crowding the X=0 D405 M3 wrench zones.
    p_sad_prox_shoulder = _saddle_yz(saddle_u_min, spec.saddle_thickness_mm + 8.5)

    # Lower chord stays >= 4 mm above barrel (Z<=38) for Y > -90 and strictly behind D405 & FOV cone.
    y_knee, z_knee = -36.0, 58.0
    web_yz_pts = [
        (FLANGE_REAR_Y_MM, FLANGE_TOP_Z_MM),
        (FLANGE_FRONT_Y_MM, FLANGE_TOP_Z_MM),
        (FLANGE_FRONT_Y_MM, FLANGE_TOP_Z_MM + 4.0),
        (y_knee, z_knee),
        p_sad_prox_bot,
        p_sad_dist_bot,
        p_sad_dist_top,
        p_sad_prox_shoulder,
        (FLANGE_REAR_Y_MM, FLANGE_TOP_Z_MM + 24.0),
    ]
    web_left = _extrude_yz_polygon_x(web_yz_pts, -outer_half_w, -inner_half_w)
    web_right = _extrude_yz_polygon_x(web_yz_pts, inner_half_w, outer_half_w)

    # 4. Recessed lower cross-bridge tying twin webs in torsion, well below the straight-back USB-C cable line
    # Lower chord runs from (-90, 42) to (-36, 58); bridge spans Y in [-64, -38] (clear of M4 bolts at Y=-85.5).
    bridge_t = 5.0 if spec.material == "PA-CF" else 4.5
    slope_dy = y_knee - FLANGE_FRONT_Y_MM
    slope_dz = z_knee - (FLANGE_TOP_Z_MM + 4.0)
    slope_len = math.hypot(slope_dy, slope_dz)
    # Unit normal pointing dorsally (+Z, -Y) from lower chord
    bn_y = -slope_dz / slope_len
    bn_z = slope_dy / slope_len
    y_b0, y_b1 = -64.0, -38.0
    z_b0 = (FLANGE_TOP_Z_MM + 4.0) + (y_b0 - FLANGE_FRONT_Y_MM) * (slope_dz / slope_dy)
    z_b1 = (FLANGE_TOP_Z_MM + 4.0) + (y_b1 - FLANGE_FRONT_Y_MM) * (slope_dz / slope_dy)
    bridge_yz_pts = [
        (y_b0, z_b0),
        (y_b1, z_b1),
        (y_b1 + bridge_t * bn_y, z_b1 + bridge_t * bn_z),
        (y_b0 + bridge_t * bn_y, z_b0 + bridge_t * bn_z),
    ]
    cross_bridge = _extrude_yz_polygon_x(
        bridge_yz_pts, -inner_half_w - 0.5, inner_half_w + 0.5
    )

    solid = _fuse_shapes([base_pad, saddle, web_left, web_right, cross_bridge])

    # 5. Collect all precision subtractive features (cut cleanly after monolithic fusion)
    cutters: list[TopoDS_Shape] = []

    # 5a. 6x M3 clearance holes (dia 3.4 mm) through base pad
    for x_h in FLANGE_M3_XS_MM:
        for y_h in FLANGE_M3_YS_MM:
            cutters.append(
                _make_cylinder_along_axis(
                    np.array([x_h, y_h, FLANGE_TOP_Z_MM - 2.0]),
                    np.array([0.0, 0.0, 1.0]),
                    0.5 * M3_CLEARANCE_DIA_MM,
                    spec.base_thickness_mm + 4.0,
                )
            )

    # 5b. 2x M3 clearance holes (dia 3.4 mm) through sloped D405 saddle
    for u_off in D405_M3_OFFSETS_U_MM:
        p_h = D405_BACK_STEP_MM + u_off * D405_U_DISTAL_STEP - 2.0 * D405_N_BACK_STEP
        cutters.append(
            _make_cylinder_along_axis(
                p_h,
                D405_N_BACK_STEP,
                0.5 * M3_CLEARANCE_DIA_MM,
                spec.saddle_thickness_mm + 4.0,
            )
        )

    # 5c. Rear USB-C boot clearance U-notch on proximal lip of sloped saddle (u in [-22.5, -16.5], |X| <= 11 mm)
    # Proximal M3 hole is at u = -10.0 mm -> leaves 6.5 mm center-to-edge (3.0 mm solid land outside 7 mm wrench cyl).
    notch_local = (
        cq.Workplane("XY")
        .rect(22.0, 10.0)
        .extrude(spec.saddle_thickness_mm + 4.0)
        .edges("|Z")
        .fillet(3.0)
        .translate((0.0, -21.5, -2.0))
        .val()
        .wrapped
    )
    cutters.append(
        _xform(notch_local, _make_d405_local_to_step_trsf(D405_BACK_STEP_MM))
    )

    # 5d. Zip-tie cable management slots through lower cross-bridge (two 3.0 x 6.5 mm rounded slots at X = +-10.5 mm)
    if spec.include_ziptie_slots:
        y_mid = 0.5 * (y_b0 + y_b1)
        z_mid = 0.5 * (z_b0 + z_b1)
        slot_ang_rad = math.atan2(slope_dz, slope_dy)
        for sx in (-10.5, 10.5):
            slot_raw = (
                cq.Workplane("XY")
                .rect(3.0, 7.0)
                .extrude(bridge_t + 10.0)
                .edges("|Z")
                .fillet(1.0)
                .translate((0.0, 0.0, -5.0))
                .val()
                .wrapped
            )
            tr_slot = gp_Trsf()
            tr_slot.SetRotation(
                gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(1.0, 0.0, 0.0)), slot_ang_rad
            )
            slot_rot = _xform(slot_raw, tr_slot)
            cutters.append(_translate_mm(slot_rot, sx, y_mid, z_mid))

    # 5e. CNC triangular lightening pockets through twin side webs (3-axis along X, internal corner R >= pocket_fillet_mm)
    if spec.include_cnc_lightening_pockets:
        # Rear trapezoidal truss pocket (Y in [-94, -45.5], stays strictly above the cross-bridge with >= 6.5 mm rims)
        pocket_rear_yz = [
            (-94.0, 53.5),
            (-45.5, 68.5),
            (-45.5, 96.5),
            (-94.0, 65.0),
        ]
        # Front triangular truss pocket (Y in [-35.5, -2], keeps >= 7.0 mm diagonal strut & rim walls)
        pocket_front_yz = [
            (-35.5, 72.5),
            (-2.0, 115.5),
            (-2.0, 124.5),
            (-35.5, 102.5),
        ]
        for p_pts in (pocket_rear_yz, pocket_front_yz):
            # Cut only through left and right webs (|X| >= inner_half_w - 0.5) so center cross-bridge stays intact
            cutters.append(
                _extrude_yz_polygon_x(
                    p_pts,
                    -outer_half_w - 2.0,
                    -inner_half_w + 0.5,
                    corner_fillet_mm=spec.pocket_fillet_mm,
                )
            )
            cutters.append(
                _extrude_yz_polygon_x(
                    p_pts,
                    inner_half_w - 0.5,
                    outer_half_w + 2.0,
                    corner_fillet_mm=spec.pocket_fillet_mm,
                )
            )

    return _cut_shapes(solid, cutters)


def _compute_cantilever_mechanics(
    bracket_shape: TopoDS_Shape,
    spec: BracketSpec,
    bracket_mass_kg: float,
) -> tuple[float, float]:
    """Variable-section Euler-Bernoulli 5g cantilever deflection (mm) and f1 (Hz) from real B-Rep slices.

    Slices the actual B-Rep solid at 16 stations perpendicular to the cantilever axis from the
    front flange bolt row (Y=-96, Z=43) to the D405 CoM so CNC pockets and web taper directly
    govern stiffness. Adds 15% conservative Timoshenko shear/joint compliance knockdown.
    """
    p_root = np.array(
        [0.0, -96.0, FLANGE_TOP_Z_MM + spec.base_thickness_mm], dtype=np.float64
    )
    p_tip = D405_LENS_STEP_MM + 0.5 * D405_SIZE_MM[2] * D405_N_BACK_STEP
    axis_vec = p_tip - p_root
    length_mm = float(np.linalg.norm(axis_vec))
    e_s = axis_vec / length_mm
    # In-plane bending normal e_n perpendicular to cantilever axis in YZ plane
    e_n = np.array([0.0, -e_s[2], e_s[1]], dtype=np.float64)
    e_n /= np.linalg.norm(e_n)

    n_stations = 16
    s_start = 6.0
    s_end = length_mm - 18.0
    ds_mm = (s_end - s_start) / n_stations
    slab_t_mm = 1.5
    ang_rad = math.atan2(float(e_s[2]), float(e_s[1]))

    inv_i_integral = 0.0  # integral of (L - s)^2 / I(s) ds in mm^-1
    for i in range(n_stations):
        s_mid = s_start + (i + 0.5) * ds_mm
        p_c = p_root + s_mid * e_s
        # Thin transverse slab box perpendicular to e_s (Y local along e_s, Z local along e_n)
        slab_raw = cq.Workplane("XY").box(60.0, slab_t_mm, 140.0).val().wrapped
        tr = gp_Trsf()
        tr.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(1.0, 0.0, 0.0)), ang_rad)
        slab_rot = _xform(slab_raw, tr)
        slab = _translate_mm(slab_rot, float(p_c[0]), float(p_c[1]), float(p_c[2]))

        common = BRepAlgoAPI_Common(bracket_shape, slab)
        common.Build()
        if not common.IsDone():
            continue
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(common.Shape(), props)
        vol_mm3 = float(props.Mass())
        if vol_mm3 < 1.0:
            continue
        # Principal inertia about X-axis through section CoM: I_x_vol = integral((y^2 + z^2) dV)
        # Since slab thickness along e_s is thin (1.5 mm), I_area = (I_x_vol / slab_t) - A * slab_t^2 / 12.
        mat = props.MatrixOfInertia()
        i_xx_vol = float(mat.Value(1, 1))
        area_mm2 = vol_mm3 / slab_t_mm
        i_bend_mm4 = max(i_xx_vol / slab_t_mm - area_mm2 * (slab_t_mm**2) / 12.0, 200.0)
        lever_mm = length_mm - s_mid
        inv_i_integral += (lever_mm**2 / i_bend_mm4) * ds_mm

    # Add saddle tip compliance contribution for final 18 mm (2*outer_half_w * saddle_t^3 / 12)
    outer_w = 2.0 * max(22.5, INNER_CHANNEL_HALF_W_MM + spec.web_thickness_mm)
    i_saddle_mm4 = outer_w * (spec.saddle_thickness_mm**3) / 12.0
    inv_i_integral += (18.0**3) / (3.0 * i_saddle_mm4)

    # Convert to SI: inv_i_integral is in mm^-1 -> * 1e3 gives m^-1
    # Apply 1.15x compliance factor for Timoshenko shear + bolted-joint flexibility
    e_pa = spec.youngs_modulus_gpa * 1e9
    compliance_m_per_n = 1.15 * (inv_i_integral * 1e3) / e_pa
    k_n_per_m = 1.0 / compliance_m_per_n

    # Effective tip mass (D405 60 g + Rayleigh 0.236 * bracket mass)
    m_eff_kg = D405_MASS_KG + 0.236 * bracket_mass_kg
    f_5g_n = 5.0 * GRAVITY_M_S2 * m_eff_kg
    deflection_5g_mm = (f_5g_n * compliance_m_per_n) * 1e3
    f1_hz = (1.0 / (2.0 * math.pi)) * math.sqrt(k_n_per_m / m_eff_kg)
    return round(deflection_5g_mm, 4), round(f1_hz, 1)


def _audit_step_roundtrip_holes(
    step_path: Path,
) -> tuple[float, float, dict[str, float]]:
    """Reload exported STEP file and verify all 6 flange M3 + 2 D405 M3 cylindrical hole centers."""
    shapes = _load_leaf_shapes(step_path)
    if not shapes:
        raise RuntimeError(f"Roundtrip STEP {step_path} loaded 0 shapes")

    flange_cyls: list[np.ndarray] = []
    d405_cyls: list[np.ndarray] = []
    target_r = 0.5 * M3_CLEARANCE_DIA_MM

    for sh in shapes:
        exp = TopExp_Explorer(sh, TopAbs_FACE)
        while exp.More():
            face = TopoDS.Face_s(exp.Current())
            surf = BRepAdaptor_Surface(face)
            if surf.GetType() == GeomAbs_Cylinder:
                cyl = surf.Cylinder()
                r = float(cyl.Radius())
                if abs(r - target_r) <= 0.05:
                    loc = cyl.Location()
                    ax = cyl.Axis().Direction()
                    p = np.array([loc.X(), loc.Y(), loc.Z()], dtype=np.float64)
                    d = np.array([ax.X(), ax.Y(), ax.Z()], dtype=np.float64)
                    d /= np.linalg.norm(d)
                    if abs(d[2]) > 0.999:
                        # Project onto Z = FLANGE_TOP_Z_MM
                        t = (FLANGE_TOP_Z_MM - p[2]) / d[2]
                        flange_cyls.append(p + t * d)
                    elif abs(float(np.dot(d, D405_N_BACK_STEP))) > 0.999:
                        # Project onto D405 rear plane (X - P_back) . n_back = 0
                        denom = float(np.dot(d, D405_N_BACK_STEP))
                        t = (
                            float(np.dot(D405_BACK_STEP_MM - p, D405_N_BACK_STEP))
                            / denom
                        )
                        d405_cyls.append(p + t * d)
            exp.Next()

    details: dict[str, float] = {}
    flange_errs: list[float] = []
    for x_h in FLANGE_M3_XS_MM:
        for y_h in FLANGE_M3_YS_MM:
            expected = np.array([x_h, y_h, FLANGE_TOP_Z_MM], dtype=np.float64)
            if not flange_cyls:
                raise RuntimeError(
                    f"No flange M3 cylinders found in roundtrip {step_path}"
                )
            err = min(float(np.linalg.norm(c - expected)) for c in flange_cyls)
            flange_errs.append(err)
            details[f"flange_m3_x{x_h:+.0f}_y{y_h:+.0f}"] = round(err, 6)

    d405_errs: list[float] = []
    for u_off in D405_M3_OFFSETS_U_MM:
        expected = D405_BACK_STEP_MM + u_off * D405_U_DISTAL_STEP
        if not d405_cyls:
            raise RuntimeError(f"No D405 M3 cylinders found in roundtrip {step_path}")
        err = min(float(np.linalg.norm(c - expected)) for c in d405_cyls)
        d405_errs.append(err)
        details[f"d405_m3_u{u_off:+.0f}"] = round(err, 6)

    return round(max(flange_errs), 6), round(max(d405_errs), 6), details


def _audit_wrench_clearances(
    bracket_shape: TopoDS_Shape, spec: BracketSpec
) -> dict[str, float]:
    """Verify 7 mm dia x 35 mm hex-wrench cylinders above all 6 flange & 2 D405 M3 holes have 0.000 cm3 overlap."""
    results: dict[str, float] = {}
    r_wrench = 0.5 * WRENCH_CYL_DIA_MM

    # 6 flange M3 holes: vertical along +Z_s starting flush at top of base pad
    for x_h in FLANGE_M3_XS_MM:
        for y_h in FLANGE_M3_YS_MM:
            cyl = _make_cylinder_along_axis(
                np.array([x_h, y_h, FLANGE_TOP_Z_MM + spec.base_thickness_mm]),
                np.array([0.0, 0.0, 1.0]),
                r_wrench,
                WRENCH_CYL_LEN_MM,
            )
            results[f"flange_m3_x{x_h:+.0f}_y{y_h:+.0f}"] = _interference_cm3(
                bracket_shape, cyl
            )

    # 2 D405 M3 holes: normal along +n_back starting flush at back seating face of sloped saddle
    for u_off in D405_M3_OFFSETS_U_MM:
        p_start = (
            D405_BACK_STEP_MM
            + u_off * D405_U_DISTAL_STEP
            + spec.saddle_thickness_mm * D405_N_BACK_STEP
        )
        cyl = _make_cylinder_along_axis(
            p_start, D405_N_BACK_STEP, r_wrench, WRENCH_CYL_LEN_MM
        )
        results[f"d405_m3_u{u_off:+.0f}"] = _interference_cm3(bracket_shape, cyl)

    return results


def _mujoco_lookat_xyaxes(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    up: tuple[float, float, float],
) -> str:
    """Compute exact MuJoCo camera xyaxes looking from eye toward target with screen-up near up."""
    e = np.array(eye, dtype=np.float64)
    t = np.array(target, dtype=np.float64)
    u = np.array(up, dtype=np.float64)
    fwd = t - e
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, u)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    return " ".join(f"{v:.6f}" for v in (*right, *cam_up))


def _render_engineering_preview(
    out_png: Path,
    mj_dir: Path,
    audits: dict[str, BracketAudit],
    d405_lens_flange_m: list[float],
    d405_xyaxes_mj: list[float],
) -> None:
    """Render a 6-panel engineering preview sheet (standalone PA-CF, CNC Al6061, mounted assemblies & D405 FOV)."""
    base_mj = ASSEMBLED_DIR / "mujoco"
    xy_str = " ".join(f"{v:.6f}" for v in d405_xyaxes_mj)
    q_open_m = -JAW_OPEN_TO_CLOSED_SHIFT_MM * 1e-3

    # Flange frame (meters): +X_f = +Z_s (dorsal), +Y_f = +X_s (jaw open), +Z_f = Y_s + 112 (distal)
    # Bracket spans X_f in [0.038, 0.150], Y_f in [-0.024, +0.024], Z_f in [0.0, 0.167]
    b_center = (0.095, 0.0, 0.088)
    iso_eye = (0.24, 0.22, 0.23)
    iso_xy = _mujoco_lookat_xyaxes(iso_eye, b_center, (1.0, 0.0, 0.0))
    side_eye = (0.095, 0.27, 0.088)
    side_xy = _mujoco_lookat_xyaxes(side_eye, b_center, (1.0, 0.0, 0.0))

    # Panel 1, 2, 3: Standalone PA-CF and Al6061 brackets in MuJoCo studio lighting
    def _render_standalone(obj_name: str, rgba: str, cam_name: str) -> np.ndarray:
        xml = f"""<mujoco model="standalone_preview">
  <compiler angle="radian" meshdir="{mj_dir}"/>
  <visual>
    <headlight diffuse="0.58 0.58 0.58" ambient="0.32 0.32 0.32" specular="0.28 0.28 0.28"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.95 0.96 0.98" rgb2="0.80 0.84 0.89" width="256" height="256"/>
    <mesh name="bracket" file="{obj_name}"/>
    <mesh name="d405" file="d405_body_c2b.obj"/>
  </asset>
  <worldbody>
    <light pos="0.40 0.35 0.35" dir="-0.6 -0.5 -0.5" diffuse="0.85 0.85 0.85"/>
    <light pos="-0.20 -0.35 0.10" dir="0.4 0.7 0.1" diffuse="0.45 0.45 0.45"/>
    <geom type="mesh" mesh="bracket" rgba="{rgba}"/>
    <geom type="mesh" mesh="d405" rgba="0.30 0.55 0.85 0.38"/>
    <camera name="iso" pos="{iso_eye[0]} {iso_eye[1]} {iso_eye[2]}" xyaxes="{iso_xy}" fovy="40"/>
    <camera name="side" pos="{side_eye[0]} {side_eye[1]} {side_eye[2]}" xyaxes="{side_xy}" fovy="42"/>
  </worldbody>
</mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        renderer = mujoco.Renderer(model, height=480, width=640)
        renderer.update_scene(data, camera=cam_name)
        img = renderer.render().copy()
        renderer.close()
        return img

    asm_center = (0.04, 0.0, 0.11)
    asm_iso_eye = (0.28, -0.30, 0.31)
    asm_iso_xy = _mujoco_lookat_xyaxes(asm_iso_eye, asm_center, (1.0, 0.0, 0.0))
    asm_side_eye = (0.04, 0.38, 0.11)
    asm_side_xy = _mujoco_lookat_xyaxes(asm_side_eye, asm_center, (1.0, 0.0, 0.0))

    # Panel 4, 5, 6: Full mounted assembly (open jaws) + actual 24-deg C2b D405 FOV simulation
    def _render_assembly(
        obj_name: str, rgba: str, cams: tuple[str, ...]
    ) -> list[np.ndarray]:
        xml = f"""<mujoco model="c2b_mounted_preview">
  <compiler angle="radian"/>
  <visual>
    <headlight diffuse="0.58 0.58 0.58" ambient="0.30 0.30 0.30" specular="0.25 0.25 0.25"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.94 0.95 0.97" rgb2="0.78 0.82 0.88" width="256" height="256"/>
    <mesh name="base_body" file="{base_mj / "base_body.obj"}"/>
    <mesh name="base_rails" file="{base_mj / "base_rails.obj"}"/>
    <mesh name="adapter_flange" file="{base_mj / "adapter_flange.obj"}"/>
    <mesh name="rack_left" file="{base_mj / "rack_left.obj"}"/>
    <mesh name="rack_right" file="{base_mj / "rack_right.obj"}"/>
    <mesh name="jaw_left" file="{base_mj / "jaw_left.obj"}"/>
    <mesh name="jaw_right" file="{base_mj / "jaw_right.obj"}"/>
    <mesh name="side_adapter" file="{base_mj / "side_adapter.obj"}"/>
    <mesh name="side_pad00" file="{base_mj / "side_pad00.obj"}"/>
    <mesh name="bracket" file="{mj_dir / obj_name}"/>
    <mesh name="d405" file="{mj_dir / "d405_body_c2b.obj"}"/>
  </asset>
  <worldbody>
    <light pos="0.45 -0.35 0.45" dir="-0.5 0.4 -0.6" diffuse="0.85 0.85 0.85"/>
    <light pos="-0.35 0.35 -0.25" dir="0.5 -0.4 0.5" diffuse="0.45 0.45 0.45"/>
    <body name="gripper_base" pos="0 0 0">
      <geom type="mesh" mesh="base_body" rgba="0.74 0.76 0.79 1"/>
      <geom type="mesh" mesh="base_rails" rgba="0.45 0.48 0.52 1"/>
      <geom type="mesh" mesh="adapter_flange" rgba="0.82 0.72 0.36 1"/>
      <geom type="mesh" mesh="bracket" rgba="{rgba}"/>
      <geom type="mesh" mesh="d405" rgba="0.25 0.45 0.75 1"/>
      <geom type="mesh" mesh="side_adapter" rgba="0.14 0.15 0.17 1"/>
      <geom type="mesh" mesh="side_pad00" rgba="0.90 0.92 0.94 0.88"/>
      <camera name="d405_c2b_cam" pos="{d405_lens_flange_m[0]} {d405_lens_flange_m[1]} {d405_lens_flange_m[2]}" xyaxes="{xy_str}" fovy="{D405_FOV_V_DEG}"/>
      <body name="jaw_left_body" pos="0 0 0">
        <joint name="jaw_left_slide" type="slide" axis="0 1 0" range="{q_open_m:.6f} 0.0005"/>
        <geom type="mesh" mesh="rack_left" rgba="0.55 0.58 0.62 1"/>
        <geom type="mesh" mesh="jaw_left" rgba="0.85 0.87 0.90 1"/>
      </body>
      <body name="jaw_right_body" pos="0 0 0">
        <joint name="jaw_right_slide" type="slide" axis="0 -1 0" range="{q_open_m:.6f} 0.0005"/>
        <geom type="mesh" mesh="rack_right" rgba="0.55 0.58 0.62 1"/>
        <geom type="mesh" mesh="jaw_right" rgba="0.85 0.87 0.90 1"/>
      </body>
    </body>
    <camera name="iso_cam" pos="{asm_iso_eye[0]} {asm_iso_eye[1]} {asm_iso_eye[2]}" xyaxes="{asm_iso_xy}" fovy="44"/>
    <camera name="side_cam" pos="{asm_side_eye[0]} {asm_side_eye[1]} {asm_side_eye[2]}" xyaxes="{asm_side_xy}" fovy="45"/>
  </worldbody>
</mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        data.qpos[0] = q_open_m
        data.qpos[1] = q_open_m
        mujoco.mj_forward(model, data)
        renderer = mujoco.Renderer(model, height=480, width=640)
        imgs = []
        for cname in cams:
            renderer.update_scene(data, camera=cname)
            imgs.append(renderer.render().copy())
        renderer.close()
        return imgs

    pacf_rgba = "0.16 0.18 0.21 1"
    al_rgba = "0.78 0.82 0.87 1"

    img_pacf_iso = _render_standalone("cam_bracket_c2b_pacf.obj", pacf_rgba, "iso")
    img_al_iso = _render_standalone("cam_bracket_c2b_al6061.obj", al_rgba, "iso")
    img_al_side = _render_standalone("cam_bracket_c2b_al6061.obj", al_rgba, "side")
    img_asm_pacf_iso, img_d405_fov = _render_assembly(
        "cam_bracket_c2b_pacf.obj", pacf_rgba, ("iso_cam", "d405_c2b_cam")
    )
    (img_asm_al_side,) = _render_assembly(
        "cam_bracket_c2b_al6061.obj", al_rgba, ("side_cam",)
    )

    a_pacf = audits["C2b_PACF_3DPrint"]
    a_al = audits["C2b_Al6061_CNC"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 11.2), dpi=130)
    fig.patch.set_facecolor("#F7F8FA")
    panels = [
        (
            img_pacf_iso,
            f"1. PA-CF 3D-Print Standalone (Iso + Translucent D405)\n"
            f"{a_pacf.mass_g:.1f} g ({a_pacf.delta_mass_vs_baseline_g:+.1f} g vs 259 g) | "
            f"f1={a_pacf.analytical_f1_hz:.0f} Hz | 5g={a_pacf.analytical_deflection_5g_mm:.3f} mm",
        ),
        (
            img_al_iso,
            f"2. 6061-T6 CNC Standalone (Iso + R3.5 Truss Pockets)\n"
            f"{a_al.mass_g:.1f} g ({a_al.delta_mass_vs_baseline_g:+.1f} g vs 259 g) | "
            f"f1={a_al.analytical_f1_hz:.0f} Hz | 5g={a_al.analytical_deflection_5g_mm:.4f} mm",
        ),
        (
            img_al_side,
            "3. 6061-T6 CNC Side Elevation (+Z_s Up, +Y_s Right)\n"
            "24 deg Saddle | 38 mm Cable Channel | Recessed Zip-Tie Bridge",
        ),
        (
            img_asm_pacf_iso,
            "4. Full Mounted Assembly (C2b PA-CF, Jaws Full-Open)\n"
            "0.000 cm^3 Interference | 0.000 cm^3 8x M3 Wrench Overlap",
        ),
        (
            img_asm_al_side,
            "5. Full Mounted Assembly Side View (C2b 6061-T6 CNC)\n"
            "D405 Lens=(0, +44, +115) mm STEP | Clear of Barrel & M4s",
        ),
        (
            img_d405_fov,
            "6. Simulated D405 640x480 FOV at C2b 24 deg Pose\n"
            "62.82 deg V x 78.6 deg H | 0.000 cm^3 Bracket Occlusion",
        ),
    ]
    for ax, (img, title) in zip(axes.flat, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8, color="#1A202C")
        ax.axis("off")

    fig.suptitle(
        "Cruzr S2 #6214 LPG-300-60 — Fixed 24 deg C2b D405 Wrist Camera Brackets (L/R Symmetric)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
        color="#111827",
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mj_dir = OUT_DIR / "mujoco"
    mj_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load baseline raw CAD parts using exact build_assembly.py datums & transforms
    g_asm = _load_leaf_shapes(FEIBIAN_DIR / "装配_01_平面垫_方连接件.step")
    housing_06 = g_asm[6]
    barrel_12 = g_asm[12]
    rails = _compound([g_asm[4], g_asm[5]])
    fixed_body = _compound(
        [g_asm[i] for i in (6, 7, 8, 11, 12, 14, 15, 16, 17, 18, 19, 20)]
    )
    rack_left_open = _compound([g_asm[0], g_asm[1], g_asm[10]])
    rack_right_open = _compound([g_asm[2], g_asm[3], g_asm[9]])

    side_adapter = (
        cq.Workplane("YZ", origin=(-48.0, 4.9, 0.0))
        .circle(28.0)
        .extrude(-7.0)
        .union(cq.Workplane("YZ", origin=(-55.0, 4.9, 0.0)).circle(34.0).extrude(-5.0))
        .val()
        .wrapped
    )
    pad00 = (
        cq.Workplane("YZ", origin=(-60.0, 4.9, 0.0))
        .circle(30.0)
        .circle(10.0)
        .extrude(-20.0)
        .val()
        .wrapped
    )

    with tempfile.TemporaryDirectory() as tmp:
        flange_step = _extract_step_from_zip(
            PARTS_DIR / "大界-法兰.zip", "转接法兰", Path(tmp)
        )
        flange_raw = _load_leaf_shapes(flange_step)[0]

    tr_flange = gp_Trsf()
    tr_flange.SetValues(
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        -90.0,
        0.0,
        1.0,
        0.0,
        0.0,
    )
    flange = _xform(flange_raw, tr_flange)

    fin_compound = _load_leaf_shapes(PARTS_DIR / "最新夹爪-指头.stp")[0]
    exp = TopExp_Explorer(fin_compound, TopAbs_SOLID)
    fin_solids: list[TopoDS_Shape] = []
    while exp.More():
        fin_solids.append(TopoDS.Solid_s(exp.Current()))
        exp.Next()
    if len(fin_solids) != 2:
        raise RuntimeError(
            f"Expected 2 finger solids in 最新夹爪-指头.stp, found {len(fin_solids)}"
        )

    dy_jaw = JAW_SEAT_Y_MM - 601.388
    tr_jaw_left_open = gp_Trsf()
    tr_jaw_left_open.SetValues(
        0.0,
        0.0,
        -1.0,
        256.373,
        0.0,
        1.0,
        0.0,
        dy_jaw,
        1.0,
        0.0,
        0.0,
        -1366.143,
    )
    tr_jaw_right_open = gp_Trsf()
    tr_jaw_right_open.SetValues(
        0.0,
        0.0,
        -1.0,
        300.225,
        0.0,
        1.0,
        0.0,
        dy_jaw,
        1.0,
        0.0,
        0.0,
        -1366.143,
    )
    jaw_left_open = _xform(fin_solids[0], tr_jaw_left_open)
    jaw_right_open = _xform(fin_solids[1], tr_jaw_right_open)
    jaw_left_closed = _translate_mm(
        jaw_left_open, +JAW_OPEN_TO_CLOSED_SHIFT_MM, 0.0, 0.0
    )
    jaw_right_closed = _translate_mm(
        jaw_right_open, -JAW_OPEN_TO_CLOSED_SHIFT_MM, 0.0, 0.0
    )
    rack_left_closed = _translate_mm(
        rack_left_open, +JAW_OPEN_TO_CLOSED_SHIFT_MM, 0.0, 0.0
    )
    rack_right_closed = _translate_mm(
        rack_right_open, -JAW_OPEN_TO_CLOSED_SHIFT_MM, 0.0, 0.0
    )

    # 2. Build tilted C2b RealSense D405 reference body & FOV frustum
    d405_body_c2b = _build_d405_body_c2b_step_mm()
    fov_frustum = _build_d405_fov_frustum_step_mm()

    # Audit tilted D405 itself against gripper parts
    d405_env_checks: dict[str, float] = {}
    for label, target in (
        ("d405_vs_flange", flange),
        ("d405_vs_barrel", barrel_12),
        ("d405_vs_housing", housing_06),
        ("d405_vs_jaw_left_open", jaw_left_open),
        ("d405_vs_jaw_right_open", jaw_right_open),
        ("d405_vs_jaw_left_closed", jaw_left_closed),
        ("d405_vs_jaw_right_closed", jaw_right_closed),
        ("d405_vs_side_adapter", side_adapter),
        ("d405_vs_pad00", pad00),
    ):
        vol = _interference_cm3(d405_body_c2b, target)
        d405_env_checks[label] = vol
        if vol != 0.0:
            raise RuntimeError(
                f"C2b D405 interference detected for {label}: {vol:.6f} cm^3"
            )

    # Export C2b D405 body mesh (flange frame, SI meters)
    tr_s2f = _make_step_to_flange_trsf()
    mesh_faces: dict[str, int] = {
        "d405_body_c2b.obj": _export_obj_m(
            d405_body_c2b,
            mj_dir / "d405_body_c2b.obj",
            tr_s2f,
            linear_deflection_mm=0.20,
        )
    }

    # All mating and moving parts against which each bracket variant is strictly audited
    mating_parts: list[tuple[str, TopoDS_Shape]] = [
        ("flange", flange),
        ("barrel", barrel_12),
        ("housing", housing_06),
        ("jaw_left_open", jaw_left_open),
        ("jaw_left_closed", jaw_left_closed),
        ("jaw_right_open", jaw_right_open),
        ("jaw_right_closed", jaw_right_closed),
        ("rack_left_open", rack_left_open),
        ("rack_left_closed", rack_left_closed),
        ("rack_right_open", rack_right_open),
        ("rack_right_closed", rack_right_closed),
        ("side_adapter", side_adapter),
        ("pad00", pad00),
        ("d405_body", d405_body_c2b),
    ]

    # Reference masses for full assembly payload delta computation
    vol_fl, com_fl = _vol_and_com_mm(flange)
    vol_j1, com_j1 = _vol_and_com_mm(jaw_left_closed)
    vol_j2, com_j2 = _vol_and_com_mm(jaw_right_closed)
    _, com_body = _vol_and_com_mm(fixed_body)
    _, com_r1 = _vol_and_com_mm(rack_left_closed)
    _, com_r2 = _vol_and_com_mm(rack_right_closed)
    _, com_ad23 = _vol_and_com_mm(side_adapter)
    _, com_pad00 = _vol_and_com_mm(pad00)
    com_d405_c2b = D405_LENS_STEP_MM + 0.5 * D405_SIZE_MM[2] * D405_N_BACK_STEP

    variant_styles = {
        "C2b_PACF_3DPrint": (
            (0.16, 0.18, 0.21),
            "LPG-300-60_C2b_PACF_满开.step",
            "LPG-300-60_C2b_PACF_闭合.step",
        ),
        "C2b_Al6061_CNC": (
            (0.78, 0.82, 0.87),
            "LPG-300-60_C2b_Al6061_满开.step",
            "LPG-300-60_C2b_Al6061_闭合.step",
        ),
    }

    audits: dict[str, BracketAudit] = {}
    payload_summaries: dict[str, dict[str, object]] = {}
    step_exports_meta: dict[str, dict[str, object]] = {}

    for spec in BRACKET_SPECS:
        LOGGER.info("Building bracket variant %s (%s)...", spec.name, spec.material)
        bracket = build_c2b_bracket(spec)
        color_rgb, asm_open_name, asm_closed_name = variant_styles[spec.name]

        # Export standalone STEP (named XCAF), high-res STL (STEP mm), and MuJoCo OBJ (flange m)
        step_path = OUT_DIR / spec.step_filename
        stl_path = OUT_DIR / spec.stl_filename
        obj_path = mj_dir / spec.obj_filename

        _write_named_xcaf_step([(spec.name, bracket, color_rgb)], step_path)
        cq.exporters.export(
            cq.Shape(bracket),
            str(stl_path),
            exportType="STL",
            tolerance=0.05,
            angularTolerance=0.1,
        )
        mesh_faces[spec.obj_filename] = _export_obj_m(
            bracket, obj_path, tr_s2f, linear_deflection_mm=0.20
        )

        # Export full mounted XCAF STEP assemblies (open & closed)
        open_parts = [
            ("LPG300_FixedBody", fixed_body, (0.74, 0.76, 0.79)),
            ("LPG300_LinearRails", rails, (0.45, 0.48, 0.52)),
            ("AdapterFlange_6061", flange, (0.82, 0.72, 0.36)),
            ("Rack_Left_Open", rack_left_open, (0.55, 0.58, 0.62)),
            ("Rack_Right_Open", rack_right_open, (0.55, 0.58, 0.62)),
            ("CurvedJaw_Left_Open", jaw_left_open, (0.85, 0.87, 0.90)),
            ("CurvedJaw_Right_Open", jaw_right_open, (0.85, 0.87, 0.90)),
            (spec.name, bracket, color_rgb),
            ("RealSense_D405_C2b_24deg", d405_body_c2b, (0.76, 0.78, 0.81)),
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
            (spec.name, bracket, color_rgb),
            ("RealSense_D405_C2b_24deg", d405_body_c2b, (0.76, 0.78, 0.81)),
            ("SidePad_AdapterDisc", side_adapter, (0.14, 0.15, 0.17)),
            ("SidePad_SiliconeRing_OD60_ID20_H20", pad00, (0.90, 0.92, 0.94)),
        ]
        asm_open_path = OUT_DIR / asm_open_name
        asm_closed_path = OUT_DIR / asm_closed_name
        _write_named_xcaf_step(open_parts, asm_open_path)
        _write_named_xcaf_step(closed_parts, asm_closed_path)

        rt_open = _load_leaf_shapes(asm_open_path)
        rt_closed = _load_leaf_shapes(asm_closed_path)
        if len(rt_open) < len(open_parts) or len(rt_closed) < len(closed_parts):
            raise RuntimeError(
                f"Assembly STEP roundtrip leaf mismatch for {spec.name}: "
                f"open={len(rt_open)} (expected >= {len(open_parts)}), "
                f"closed={len(rt_closed)} (expected >= {len(closed_parts)})"
            )

        # Mass, CoM, bbox, symmetry, and Z_s >= 38 mm check
        vol_cm3, com_step_mm = _vol_and_com_mm(bracket)
        mass_g = vol_cm3 * spec.density_g_cm3
        mass_kg = mass_g * 1e-3
        com_flange_m = _step_pt_to_flange_m(com_step_mm)
        bmin, bmax = _bbox_mm(bracket)
        if bmin[2] < FLANGE_TOP_Z_MM - 1e-3:
            raise RuntimeError(
                f"{spec.name} extends below Z_s={FLANGE_TOP_Z_MM} mm: z_min={bmin[2]:.4f} mm"
            )
        x_sym_err = max(abs(float(com_step_mm[0])), abs(bmin[0] + bmax[0]))
        if x_sym_err > 0.05:
            raise RuntimeError(
                f"{spec.name} violates X-symmetry: x_sym_err={x_sym_err:.4f} mm "
                f"(com_x={com_step_mm[0]:.4f}, bbox_x=[{bmin[0]}, {bmax[0]}])"
            )

        # Static gravity torque contribution about wrist flange origin (worst-case horizontal lever)
        lever_m = float(np.linalg.norm(np.array(com_flange_m, dtype=np.float64)))
        torque_nm = mass_kg * GRAVITY_M_S2 * lever_m

        # Analytical 5g deflection & f1 from actual B-Rep cross-section slices
        defl_5g_mm, f1_hz = _compute_cantilever_mechanics(bracket, spec, mass_kg)

        # Strict B-Rep interference audit against ALL mating/moving parts
        interf_map: dict[str, float] = {}
        for pname, pshape in mating_parts:
            vol = _interference_cm3(bracket, pshape)
            interf_map[pname] = vol
            if vol != 0.0:
                raise RuntimeError(
                    f"B-Rep interference detected for {spec.name} vs {pname}: {vol:.6f} cm^3"
                )

        # Exact D405 FOV frustum interference check
        fov_vol = _interference_cm3(bracket, fov_frustum)
        if fov_vol != 0.0:
            raise RuntimeError(
                f"D405 FOV frustum occlusion detected for {spec.name}: {fov_vol:.6f} cm^3"
            )

        # Exact M3 hex-wrench clearance check (8x 7 mm dia x 35 mm cylinders)
        wrench_map = _audit_wrench_clearances(bracket, spec)
        for wname, wvol in wrench_map.items():
            if wvol != 0.0:
                raise RuntimeError(
                    f"M3 hex-wrench clearance violation for {spec.name} at {wname}: {wvol:.6f} cm^3"
                )

        # Roundtrip STEP hole-center verification (<= 0.05 mm)
        flange_err, d405_err, hole_details = _audit_step_roundtrip_holes(step_path)
        if flange_err > 0.05 or d405_err > 0.05:
            raise RuntimeError(
                f"STEP roundtrip hole error exceeds 0.05 mm for {spec.name}: "
                f"flange={flange_err:.6f} mm, d405={d405_err:.6f} mm"
            )

        audit = BracketAudit(
            spec_name=spec.name,
            material=spec.material,
            volume_cm3=round(vol_cm3, 3),
            mass_g=round(mass_g, 2),
            com_step_mm=[round(float(v), 3) for v in com_step_mm],
            com_flange_m=com_flange_m,
            bbox_step_min_mm=bmin,
            bbox_step_max_mm=bmax,
            x_symmetry_error_mm=round(x_sym_err, 5),
            delta_mass_vs_baseline_g=round(mass_g - BASELINE_BRACKET_MASS_G, 2),
            wrist_torque_contribution_nm=round(torque_nm, 4),
            analytical_deflection_5g_mm=defl_5g_mm,
            analytical_f1_hz=f1_hz,
            interference_cm3=interf_map,
            wrench_clearance_cm3=wrench_map,
            fov_frustum_interference_cm3=fov_vol,
            roundtrip_flange_6xm3_max_err_mm=flange_err,
            roundtrip_d405_2xm3_max_err_mm=d405_err,
            roundtrip_hole_errors_mm=hole_details,
        )
        audits[spec.name] = audit

        # Full gripper payload summary with this C2b bracket replacing Part01 + Cam120-160
        mass_items = [
            ("lpg300_base_without_flange", 0.920, com_body),
            ("adapter_flange_6061", round(vol_fl * 2.70e-3, 4), com_fl),
            ("rack_and_blocks_left", 0.055, com_r1),
            ("rack_and_blocks_right", 0.055, com_r2),
            ("curved_jaw_left_7075", round(vol_j1 * 2.81e-3, 4), com_j1),
            ("curved_jaw_right_7075", round(vol_j2 * 2.81e-3, 4), com_j2),
            (spec.name, round(mass_kg, 4), com_step_mm),
            ("realsense_d405_c2b", D405_MASS_KG, com_d405_c2b),
            ("side_adapter_pacf_est", 0.0245, com_ad23),
            ("side_sponge_pad00_est", 0.0225, com_pad00),
        ]
        tot_mass_kg = sum(m for _, m, _ in mass_items)
        tot_com_step = sum(m * c for _, m, c in mass_items) / tot_mass_kg
        payload_summaries[spec.name] = {
            "total_gripper_mass_kg": round(tot_mass_kg, 4),
            "delta_vs_baseline_gripper_kg": round(tot_mass_kg - 1.874, 4),
            "com_in_wrist_flange_frame_m": _step_pt_to_flange_m(tot_com_step),
            "com_in_step_frame_mm": [round(float(v), 2) for v in tot_com_step],
        }
        step_exports_meta[spec.name] = {
            "standalone_step": str(step_path.relative_to(REPO_ROOT)),
            "standalone_stl": str(stl_path.relative_to(REPO_ROOT)),
            "mujoco_obj": str(obj_path.relative_to(REPO_ROOT)),
            "assembly_full_open_step": str(asm_open_path.relative_to(REPO_ROOT)),
            "assembly_closed_step": str(asm_closed_path.relative_to(REPO_ROOT)),
            "roundtrip_leaf_counts": {"open": len(rt_open), "closed": len(rt_closed)},
        }

        LOGGER.info(
            "[PASS] %s: vol=%.2f cm3, mass=%.2f g (%+.1f g vs baseline), "
            "f1=%.1f Hz, 5g_defl=%.4f mm, max_hole_err=%.6f mm, all interferences=0.000 cm3",
            spec.name,
            audit.volume_cm3,
            audit.mass_g,
            audit.delta_mass_vs_baseline_g,
            audit.analytical_f1_hz,
            audit.analytical_deflection_5g_mm,
            max(
                audit.roundtrip_flange_6xm3_max_err_mm,
                audit.roundtrip_d405_2xm3_max_err_mm,
            ),
        )

    # 3. Compute exact MuJoCo / Cruzr S2 extrinsics for C2b 24-deg D405 pose
    d405_lens_flange_m = _step_pt_to_flange_m(D405_LENS_STEP_MM)
    d405_pos_in_pgc_base_m = [
        round(d405_lens_flange_m[0], 6),
        round(d405_lens_flange_m[1], 6),
        round(d405_lens_flange_m[2] + SIXFORCE_FLANGE_Z_OFFSET_M, 6),
    ]
    # Image right (+x_cam) = +X_s -> flange (0, 1, 0)
    # Image up    (+y_cam) = +u_distal = (0, cos24, sin24) STEP -> flange (sin24, 0, cos24)
    # Look dir   (-z_cam) = -(x_cam x y_cam) = (-cos24, 0, sin24) flange = v_opt!
    x_cam_flange = [0.0, 1.0, 0.0]
    y_cam_flange = _step_vec_to_flange(D405_U_DISTAL_STEP)
    d405_camera_xyaxes_mujoco = x_cam_flange + y_cam_flange

    # 4. Render 6-panel engineering preview sheet
    preview_path = OUT_DIR / "c2b_bracket_engineering_preview.png"
    _render_engineering_preview(
        preview_path, mj_dir, audits, d405_lens_flange_m, d405_camera_xyaxes_mujoco
    )

    # 5. Write structured engineering report JSON
    report = {
        "design_name": "Cruzr S2 #6214 LPG-300-60 Fixed 24-deg C2b D405 Wrist Camera Brackets",
        "baseline_bracket_mass_g": BASELINE_BRACKET_MASS_G,
        "symmetry": "100% left-right symmetric across X_s = 0 (L and R arms share identical part)",
        "c2b_optical_extrinsics": {
            "pitch_deg": C2B_PITCH_DEG,
            "fov_deg_h_v": [D405_FOV_H_DEG, D405_FOV_V_DEG],
            "d405_lens_step_mm": [round(float(v), 4) for v in D405_LENS_STEP_MM],
            "d405_back_step_mm": [round(float(v), 4) for v in D405_BACK_STEP_MM],
            "d405_optical_axis_step": [round(float(v), 6) for v in D405_V_OPT_STEP],
            "d405_optical_axis_flange": _step_vec_to_flange(D405_V_OPT_STEP),
            "d405_lens_flange_m": d405_lens_flange_m,
            "d405_pos_in_pgc_base_m": d405_pos_in_pgc_base_m,
            "sixforce_pgc_z_offset_m": SIXFORCE_FLANGE_Z_OFFSET_M,
            "d405_camera_xyaxes_mujoco": d405_camera_xyaxes_mujoco,
        },
        "d405_c2b_interference_audit_cm3": d405_env_checks,
        "specs": {spec.name: asdict(spec) for spec in BRACKET_SPECS},
        "audits": {name: asdict(audit) for name, audit in audits.items()},
        "full_gripper_payload_summaries": payload_summaries,
        "exports": {
            "variants": step_exports_meta,
            "d405_body_c2b_obj": str(
                (mj_dir / "d405_body_c2b.obj").relative_to(REPO_ROOT)
            ),
            "mujoco_mesh_faces": mesh_faces,
            "engineering_preview_png": str(preview_path.relative_to(REPO_ROOT)),
        },
        "fastener_notes": {
            "flange_interface": "6x M3x12 SHCS + DIN 125 washer into adapter flange Z_s=+38.0 mm tapped holes",
            "d405_interface_pacf": "2x M3x10 SHCS through 5.0 mm saddle -> 5.0 mm thread engagement (Intel max 5.5 mm)",
            "d405_interface_al6061": "2x M3x10 SHCS + 0.5 mm DIN 125 washer through 4.5 mm saddle -> 5.0 mm engagement (Intel max 5.5 mm)",
            "cable_management": "38.0 mm unobstructed inner channel for rear USB-C exit + recessed cross-bridge with dual 3x7 mm zip-tie slots",
        },
    }
    report_path = OUT_DIR / "c2b_bracket_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    LOGGER.info("Exported engineering report:  %s", report_path)
    LOGGER.info("Exported engineering preview: %s", preview_path)


if __name__ == "__main__":
    main()
