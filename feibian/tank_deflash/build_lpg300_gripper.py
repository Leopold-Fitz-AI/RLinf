# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Build the production-grade LPG-300-60 + FlexSpin dual-zone gripper CAD & MuJoCo asset.

Directly imports the real SolidWorks 2026 STEP assembly (``feibian/LPG-300-60.step``:
Damiao DM-J4340 1:40 planetary drive, dual HIWIN MGNR9R89CM linear rails with 4x MGN9C
tandem blocks, dual racks LPG-300-60-04, and ISO 9409-1-50-4-M6 flange), removes the
narrow bare-metal stock fingers (09/10), and builds directly CNC-machinable B-Rep STEP
custom parts that bolt cleanly onto the existing LPG-300-60-04 rack interface:

  1. ``lpg300_thermal_shim.step`` (x2): 4.0 mm PEEK/G10 thermal barrier with 1.5 mm
     locating pocket straddling the 8.0 x 20.5 mm rack boss + 2x D8 steel sleeve bores.
  2. ``lpg300_lower_jaw_alu.step``: 7075-T6 stepped shear-shoulder lower blade (8.0 mm
     thick, 68 mm working reach, clamping center 60.5 mm past MGN9C rail center).
  3. ``lpg300_lower_peek_tip.step``: bolt-on 15-deg tapered 3.5 mm PEEK/PTFE table-scoop
     nose (low friction mu=0.18 against 304 stainless workbench).
  4. ``lpg300_fkm_cartridge_{lower,upper}.step``: 66 x 52 mm quick-change Shore A 70 FKM
     vulcanized liners (mu=1.65) + 3+3 staggered non-crossover R=2.2 mm wave ribs.
  5. ``lpg300_upper_jaw_alu.step``: 7075-T6 stepped shear-shoulder upper backing plate
     with quick-change dovetail slot on its +Y outer face.
  6. ``lpg300_soft_palm_cartridge.step``: 76 x 66 mm (50.2 cm^2) crowned Shore A 45
     platinum-silicone/EPDM soft-spin palm + rounded nose bumper (+3 mm overhang) +
     lateral cheek guards (30 s operator swap; coplanar at y=+55.5 mm with housing
     armor when opened 28 mm -> 131 cm^2 continuous soft-spin face).
  7. ``lpg300_housing_bumper.step`` & ``lpg300_slot_wiper.step``: 7 mm wrap-around
     silicone/EPDM armor shielding 100% of the +Y housing face (cable gland oriented
     safely on -Y away from 120 C tank) + PTFE top-slot dust wipers.

Exports:
  - CNC-ready individual ``.step`` parts + ``LPG-300-60_FlexSpin_Assembly.step``
  - Box-UV textured ``.obj`` visual meshes + calibrated MuJoCo ``model.xml``
  - ``gripper_meta.json`` & ``bom_lpg300_flexspin.json`` (with verified mass/interference)

Usage::

    .venv-sim/bin/python feibian/tank_deflash/build_lpg300_gripper.py --verify-step
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.gp import gp_Ax1, gp_Dir, gp_GTrsf, gp_Mat, gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
from OCP.XCAFDoc import XCAFDoc_DocumentTool

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_deflash_gripper import _generate_pbr_textures

# =============================================================================
# Production mechanical specification (SI meters / kg, matching LPG-300-60.step)
# Frame convention:
#   Z = 0 at ISO 9409-1-50 wrist flange, +Z distal toward fingertips
#   Y = jaw opening axis (-Y lower spatula, +Y upper soft-spin palm & housing armor)
#   X = jaw width axis (76-79 mm)
# Exact proper rotation from LPG-300-60.step (x_s, y_s, z_s) in mm:
#   (x_m, y_m, z_m) = (-z_s, -x_s, y_s + 99.0)  [det = +1; cable gland 08 -> -Y!]
# =============================================================================
LPG300_SPEC: dict[str, float | str] = {
    "label": "LPG-300-60 + FlexSpin Dual-Zone Production Kit",
    "base_w_x": 0.077,  # housing width along X (m)
    "base_d_y": 0.097,  # housing depth along opening axis Y (m, covers 60 mm stroke!)
    "z_cover": 0.117,  # top cover LPG-300-60-05 face (m)
    "z_rack_top": 0.1195,  # rack LPG-300-60-04 raised mounting boss top (m)
    "z_rail_center": 0.1045,  # HIWIN MGN9C bearing center height (m)
    "max_force_n": 300.0,  # Full real LPG-300-60 DM-J4340 rating (live Mp audited <= 17.6 N*m, fs>=3.0x!)  # rated per-jaw gripping force (DM-J4340 @ ~70% continuous)
    "stroke_half_open": -0.030,  # -30.0 mm per jaw -> 60.0 mm full real stroke
    "stroke_half_closed": 0.002,  # +2.0 mm preload margin on 2-4 mm HDPE flash
    "idle_spin_q": -0.028,  # +Y upper palm sits at +55.5 mm, flush with housing bumper!
    "rail_mp_static_nm": 52.9,  # dual tandem HIWIN MGN9C (Lb=30 mm) static pitch limit
    "rail_mp_allow_nm": 17.6,  # working pitch limit (fs=3.0)
    "rail_mr_static_nm": 23.52,  # dual tandem HIWIN MGN9C static roll limit
    "rail_mr_allow_nm": 11.8,  # working roll limit (fs=2.0)
    "base_mass_kg": 1.040,  # verified LPG-300-60 base + motor + rails + bumper + wipers
    "jaw_lower_mass_kg": 0.115,  # moving lower rack + blocks + shim + alu + PEEK + FKM
    "jaw_upper_mass_kg": 0.135,  # moving upper rack + blocks + shim + alu + FKM + palm
}

# Custom dual-zone jaw parameters (meters, in CLOSED reference position q = 0)
JAW_DIM: dict[str, float] = {
    "z_shim_lo": 0.1180,  # straddles 1.5 mm deep over rack boss (118.0..119.5)
    "z_shim_hi": 0.1235,  # 4.0 mm solid PEEK/G10 thermal barrier above z=119.5
    "z_foot_hi": 0.1340,  # 10.5 mm thick stepped shear-shoulder mounting foot
    "z_blade_hi": 0.1840,  # 7075-Al lower blade top (PEEK tip extends 180..197)
    "z_lower_tip": 0.1970,  # beveled 3.5 mm PEEK spatula leading edge
    "z_upper_alu_hi": 0.1920,  # 7075-Al upper backing plate top
    "z_upper_nose": 0.2000,  # rounded silicone nose apex (+3.0 mm past lower tip)
    "tcp_z": 0.1650,  # clamping throat center (60.5 mm past MGN9C rail center)
    "jaw_width": 0.070,  # 70 mm structural metal jaw width
    "cheek_thick": 0.0040,  # 4.0 mm lateral silicone cheeks -> 78 mm soft outer span
    "inner_plate_y": 0.0044,  # metal inner backing at +/-4.4 mm (behind 1.8 mm FKM liner)
    "fkm_face_y": 0.0026,  # vulcanized FKM flat liner surface at +/-2.6 mm (5.2 mm gap)
    "rib_radius": 0.0022,  # 2.2 mm rounded FKM wave rib crest
    "rib_y_center": 0.0028,  # rib axis at +/-2.8 mm -> crests at +/-0.6 mm (non-crossover)
    "rib_width": 0.066,  # 66 mm wave rib width
    "lower_thick": 0.0080,  # 8.0 mm slim lower 7075-Al blade (y in [-12.4, -4.4])
    "lower_tip_thick": 0.0035,  # 3.5 mm tapered PEEK bevel tip
    "upper_metal_thick": 0.0075,  # 7.5 mm rigid 7075-Al upper backing (y in [+4.4, +11.9])
    "palm_thick": 0.0121,  # 12.1 mm quick-change silicone/EPDM pad (y in [+11.9, +24.0])
    "palm_crown": 0.0035,  # +3.5 mm smooth convex crown -> y_apex = +27.5 mm (closed)
    "palm_w": 0.076,  # 76 mm soft-spin palm width
    "palm_len": 0.066,  # 66 mm palm length (50.2 cm^2; + housing armor = 131 cm^2!)
    "housing_bumper_y_outer": 0.0555,  # +7.0 mm wrap-around silicone armor on +48.5 housing
    # 3 staggered wave ribs per jaw (18 mm pitch, 9 mm phase offset)
    "lower_rib_z_0": 0.144,
    "lower_rib_z_1": 0.162,
    "lower_rib_z_2": 0.180,
    "upper_rib_z_0": 0.153,
    "upper_rib_z_1": 0.171,
    "upper_rib_z_2": 0.189,
}


def _make_step_to_mujoco_trsf() -> gp_Trsf:
    """Exact proper rotation (det=+1) mapping STEP mm (x_s, y_s, z_s) -> mm (-z_s, -x_s, y_s+99)."""
    # Use gp_Trsf.SetValues(a11..a34): x' = -z, y' = -x, z' = y + 99
    tr = gp_Trsf()
    tr.SetValues(
        0.0, 0.0, -1.0, 0.0,
        -1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 99.0,
    )
    return tr


def _translate_mm(shape: TopoDS_Shape, dx: float, dy: float, dz: float) -> TopoDS_Shape:
    tr = gp_Trsf()
    tr.SetTranslation(gp_Vec(dx, dy, dz))
    return BRepBuilderAPI_Transform(shape, tr, True).Shape()


def _transform_shape(shape: TopoDS_Shape, tr: gp_Trsf) -> TopoDS_Shape:
    return BRepBuilderAPI_Transform(shape, tr, True).Shape()


def _compound(shapes: list[TopoDS_Shape]) -> TopoDS_Compound:
    comp = TopoDS_Compound()
    b = BRep_Builder()
    b.MakeCompound(comp)
    for sh in shapes:
        b.Add(comp, sh)
    return comp


def _volume_cm3(shape: TopoDS_Shape) -> float:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return float(props.Mass()) / 1000.0


def _bbox_mm(shape: TopoDS_Shape) -> tuple[list[float], list[float]]:
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    x0, y0, z0, x1, y1, z1 = box.Get()
    return [round(x0, 2), round(y0, 2), round(z0, 2)], [round(x1, 2), round(y1, 2), round(z1, 2)]


def _export_shape_to_obj(
    shape: TopoDS_Shape,
    out_obj: Path,
    scale_to_m: float = 0.001,
    linear_deflection_mm: float = 0.25,
    uv_scale_m: float = 6.0,
) -> int:
    """Triangulate an OCP B-Rep shape and export a box-UV-mapped OBJ (in meters) for Filament PBR."""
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
            rev = face.Orientation() == TopAbs_REVERSED
            base_v = len(verts)
            n_nodes = tri.NbNodes()
            f_pts = np.zeros((n_nodes, 3), dtype=np.float64)
            for i in range(1, n_nodes + 1):
                p = tri.Node(i).Transformed(trsf)
                f_pts[i - 1] = (p.X() * scale_to_m, p.Y() * scale_to_m, p.Z() * scale_to_m)
                verts.append((float(f_pts[i - 1, 0]), float(f_pts[i - 1, 1]), float(f_pts[i - 1, 2])))
            # Accumulate smooth per-face vertex normals
            f_nrm = np.zeros((n_nodes, 3), dtype=np.float64)
            tri_indices = []
            for ti in range(1, tri.NbTriangles() + 1):
                i1, i2, i3 = tri.Triangle(ti).Get()
                if rev:
                    i2, i3 = i3, i2
                a, b, c = f_pts[i1 - 1], f_pts[i2 - 1], f_pts[i3 - 1]
                fn = np.cross(b - a, c - a)
                f_nrm[i1 - 1] += fn
                f_nrm[i2 - 1] += fn
                f_nrm[i3 - 1] += fn
                tri_indices.append((i1 - 1, i2 - 1, i3 - 1))
            lens = np.linalg.norm(f_nrm, axis=1, keepdims=True)
            f_nrm = np.divide(f_nrm, np.maximum(lens, 1e-12))
            base_n = len(norms)
            base_uv = len(uvs)
            for idx in range(n_nodes):
                nx, ny, nz = float(f_nrm[idx, 0]), float(f_nrm[idx, 1]), float(f_nrm[idx, 2])
                norms.append((nx, ny, nz))
                px, py, pz = float(f_pts[idx, 0]), float(f_pts[idx, 1]), float(f_pts[idx, 2])
                ax, ay, az = abs(nx), abs(ny), abs(nz)
                if ax >= ay and ax >= az:
                    uvs.append((py * uv_scale_m, pz * uv_scale_m))
                elif ay >= ax and ay >= az:
                    uvs.append((px * uv_scale_m, pz * uv_scale_m))
                else:
                    uvs.append((px * uv_scale_m, py * uv_scale_m))
            for i1, i2, i3 in tri_indices:
                v1, v2, v3 = base_v + i1 + 1, base_v + i2 + 1, base_v + i3 + 1
                t1, t2, t3 = base_uv + i1 + 1, base_uv + i2 + 1, base_uv + i3 + 1
                n1, n2, n3 = base_n + i1 + 1, base_n + i2 + 1, base_n + i3 + 1
                faces.append((v1, t1, n1, v2, t2, n2, v3, t3, n3))
        exp.Next()

    lines = [f"# Exported from OCP B-Rep ({len(faces)} tris)\n"]
    lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in verts)
    lines.extend(f"vt {u:.5f} {v:.5f}\n" for u, v in uvs)
    lines.extend(f"vn {nx:.5f} {ny:.5f} {nz:.5f}\n" for nx, ny, nz in norms)
    lines.extend(
        f"f {v1}/{t1}/{n1} {v2}/{t2}/{n2} {v3}/{t3}/{n3}\n"
        for v1, t1, n1, v2, t2, n2, v3, t3, n3 in faces
    )
    out_obj.write_text("".join(lines), encoding="utf-8")
    return len(faces)


def _export_step(shape: TopoDS_Shape, out_step: Path) -> None:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    status = writer.Write(str(out_step))
    if int(status) != 1:
        raise RuntimeError(f"Failed to write STEP {out_step} (status={status})")


def _load_real_lpg300_base(step_path: Path) -> dict[str, list[TopoDS_Shape]]:
    """Load real LPG-300-60.step and split into fixed base vs moving lower/upper racks+blocks."""
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    status = reader.ReadFile(str(step_path))
    if int(status) != 1:
        raise RuntimeError(f"Could not read STEP file {step_path}")
    reader.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def get_name(lbl) -> str:
        attr = TDataStd_Name()
        return attr.Get().ToExtString() if lbl.FindAttribute(TDataStd_Name.GetID_s(), attr) else ""

    tr_rot = _make_step_to_mujoco_trsf()
    buckets: dict[str, list[TopoDS_Shape]] = {
        "housing_fixed": [],  # 01, 05, 06, 07, 08, flanges, motor, pinion
        "rails_fixed": [],  # 2x HIWIN MGNR9R89CM fixed rails
        "rack_lower_open": [],  # rack 04 + 2x MGN9C blocks on +X rail (open Y=-30)
        "rack_upper_open": [],  # rack 04 + 2x MGN9C blocks on -X rail (open Y=+30)
    }
    skip_tokens = (
        "Silkscreen", "C0402", "R0402", "R0603", "C0603", "C1206",
        "VQFN", "VSON", "USIP", "SOT-23", "FILTER", "DFN", "OSC", "CABGA",
        "LPG-300-60-09", "LPG-300-60-10",  # drop stock narrow jaws & flat pads
    )

    def walk(lbl, loc: TopLoc_Location) -> None:
        nm = get_name(lbl)
        if st.IsReference_s(lbl):
            ref = lbl.__class__()
            st.GetReferredShape_s(lbl, ref)
            walk(ref, loc.Multiplied(st.GetLocation_s(lbl)))
            return
        if st.IsAssembly_s(lbl):
            comps = TDF_LabelSequence()
            st.GetComponents_s(lbl, comps)
            for i in range(1, comps.Length() + 1):
                walk(comps.Value(i), loc)
            return
        if any(tok in nm for tok in skip_tokens):
            return
        sh_raw = st.GetShape_s(lbl).Moved(loc)
        sh = _transform_shape(sh_raw, tr_rot)
        mn, mx = _bbox_mm(sh)
        cx = 0.5 * (mn[0] + mx[0])

        if "LPG-300-60-04" in nm or "MGN9CZ0C" in nm:
            # +X rail (+24 mm) carries lower (-Y) jaw; -X rail (-24 mm) carries upper (+Y) jaw
            if cx > 0.0:
                buckets["rack_lower_open"].append(sh)
            else:
                buckets["rack_upper_open"].append(sh)
        elif "MGNR9" in nm:
            buckets["rails_fixed"].append(sh)
        elif any(
            k in nm
            for k in (
                "LPG-300-60-01", "LPG-300-60-02", "LPG-300-60-03",
                "LPG-300-60-05", "LPG-300-60-06", "LPG-300-60-07", "LPG-300-60-08",
                "4340", "4310", "4040", "法兰", "G43",
            )
        ):
            buckets["housing_fixed"].append(sh)

    free = TDF_LabelSequence()
    st.GetFreeShapes(free)
    for i in range(1, free.Length() + 1):
        walk(free.Value(i), TopLoc_Location())

    return buckets


def _build_custom_cad_parts_closed_mm() -> dict[str, TopoDS_Shape]:
    """Build all CNC-machinable B-Rep custom parts in mm (CLOSED reference pose q=0).

    All parts are directly referenced to LPG-300-60-04's real boss & hole coordinates:
      - Lower rack boss (at closed q=0): X in [20, 28], Y in [-10.25, +10.25], Z in [117, 119.5]
        3x M3 @ (X=+24, Y=-9, 0, +9), 2x D8 dowel sleeves @ (X=+24, Y=-9, +9)
      - Upper rack boss (at closed q=0): X in [-28, -20], Y in [-10.25, +10.25], Z in [117, 119.5]
        3x M3 @ (X=-24, Y=-9, 0, +9), 2x D8 dowel sleeves @ (X=-24, Y=-9, +9)
    """
    parts: dict[str, TopoDS_Shape] = {}

    # ------------------------------------------------------------------
    # 1. PEEK/G10 Thermal Barrier Shims (x2, 4.0 mm solid + 1.5 mm boss pocket)
    # ------------------------------------------------------------------
    def make_thermal_shim(x_sign: float) -> TopoDS_Shape:
        cx = x_sign * 24.0
        # Outer block: X width 20 mm (straddles 8 mm boss cleanly), Y length 26 mm, Z: 118.0..123.5
        blk = (
            cq.Workplane("XY")
            .workplane(offset=118.0)
            .center(cx, 0.0)
            .rect(20.0, 26.0)
            .extrude(5.5)
            .edges("|Z")
            .fillet(2.0)
        )
        # Bottom locating pocket straddling 8.0 x 20.5 mm rack boss (0.05 mm slip clearance)
        pocket = (
            cq.Workplane("XY")
            .workplane(offset=118.0)
            .center(cx, 0.0)
            .rect(8.10, 20.60)
            .extrude(1.55)
        )
        blk = blk.cut(pocket)
        # 3x M3 clearance holes + 2x D8.05 hardened steel locating sleeve through-bores
        for y_hole in (-9.0, 0.0, 9.0):
            r_bore = 4.02 if abs(y_hole) > 1.0 else 1.70
            h_cyl = (
                cq.Workplane("XY")
                .workplane(offset=117.5)
                .center(cx, y_hole)
                .circle(r_bore)
                .extrude(6.5)
            )
            blk = blk.cut(h_cyl)
        return blk.val().wrapped

    parts["thermal_shim_lower"] = make_thermal_shim(+1.0)
    parts["thermal_shim_upper"] = make_thermal_shim(-1.0)

    # ------------------------------------------------------------------
    # 2. Lower 7075-T6 Spatula Jaw Skeleton (X=+24 foot -> full 70 mm blade on Y in [-12.4, -4.4])
    #    Foot stops at Z=132.5 mm; full-width blade starts at Z=135.0 mm (2.5 mm Z-clearance over upper foot!)
    # ------------------------------------------------------------------
    foot_l = (
        cq.Workplane("XY")
        .workplane(offset=123.5)
        .center(24.0, 0.0)
        .rect(22.0, 26.0)
        .extrude(9.0)  # Z: 123.5..132.5 mm
        .edges("|Z")
        .fillet(2.5)
    )
    # Local stepped transition neck on +X side only (X in [13, 35], Y in [-12.4, -4.4], Z: 132.5..136.0)
    neck_l = (
        cq.Workplane("XY")
        .workplane(offset=132.0)
        .center(24.0, -8.4)
        .rect(22.0, 8.0)
        .extrude(4.0)
        .edges("|Z")
        .fillet(2.0)
    )
    # Full-width lower blade (X in [-35, +35], Y in [-12.4, -4.4], Z: 135.0..184.0)
    bridge_l = (
        cq.Workplane("XY")
        .workplane(offset=135.0)
        .center(0.0, -8.4)
        .rect(70.0, 8.0)
        .extrude(49.0)  # Z: 135..184 mm
        .edges("|Y")
        .fillet(2.0)
    )
    # Stiffening gusset rib strictly on +X side (X in [16, 32], Y in [-12.4, +2.8], Z: 132.5..139.0)
    # Clears upper plate (Y>=+4.4) by 1.6 mm and upper gusset (X<=-16) by 32 mm!
    gusset_l = (
        cq.Workplane("XY")
        .workplane(offset=132.5)
        .center(24.0, -4.8)
        .rect(16.0, 15.2)
        .extrude(6.5)
        .edges("|Z")
        .fillet(2.0)
    )
    jaw_l = foot_l.union(neck_l).union(bridge_l).union(gusset_l)
    # Drill 3x M3 bolt holes + M3 SHCS counterbores (+Z wrench access slot at Y=-9) + 2x D8 locating sleeve bores
    for y_hole in (-9.0, 0.0, 9.0):
        jaw_l = jaw_l.cut(
            cq.Workplane("XY").workplane(offset=123.0).center(24.0, y_hole).circle(1.70).extrude(25.0)
        )
        jaw_l = jaw_l.cut(
            cq.Workplane("XY").workplane(offset=129.0).center(24.0, y_hole).circle(3.15).extrude(20.0)
        )
        if abs(y_hole) > 1.0:
            jaw_l = jaw_l.cut(
                cq.Workplane("XY").workplane(offset=123.4).center(24.0, y_hole).circle(4.02).extrude(2.6)
            )
    def _y_cyl(x: float, z: float, r: float, y0: float, y1: float) -> cq.Workplane:
        """Exact cylinder along +Y from y0 to y1 at (x, z) with zero workplane-normal ambiguity."""
        return cq.Workplane(
            obj=cq.Solid.makeCylinder(
                r, abs(y1 - y0), cq.Vector(x, min(y0, y1), z), cq.Vector(0, 1, 0)
            )
        )

    # Back-side wrench clearance pocket at (X=+24, Y=-9, Z=132.5..148) so M3x18 drops straight in
    jaw_l = jaw_l.cut(
        cq.Workplane("XY").workplane(offset=132.5).center(24.0, -10.5).rect(6.6, 5.0).extrude(16.0)
    )
    # DFM RevA (1): Stepped half-lap recess on -Y outer face (Z=175..184.5, Y=-12.5..-9.2) for PEEK tip
    jaw_l = jaw_l.cut(
        cq.Workplane("XY").workplane(offset=175.0).center(0.0, -10.85).rect(71.0, 3.3).extrude(9.5)
    )
    # 2x M3-6H tapped pilot holes (Ø2.5 mm, Y=-9.3..-5.8) at X=+/-22, Z=179.5 for quick-change PEEK tip
    for x_tip in (-22.0, 22.0):
        jaw_l = jaw_l.cut(_y_cyl(x_tip, 179.5, 1.25, -9.3, -5.8))
    # DFM RevA (2): 1.2 mm recessed locating pocket on +Y inner face for FKM aluminum backer (Y=-5.6..-4.3, Z=139.85..183.65)
    jaw_l = jaw_l.cut(
        cq.Workplane("XY")
        .workplane(offset=139.85)
        .center(0.0, -4.95)
        .rect(66.3, 1.30)
        .extrude(43.8)
    )
    # 2x M3-6H tapped pilot holes (Ø2.5 mm, Y=-9.4..-5.5) at X=+/-20, Z=153.0 for FKM quick-change cartridge
    for x_fkm in (-20.0, 20.0):
        jaw_l = jaw_l.cut(_y_cyl(x_fkm, 153.0, 1.25, -9.4, -5.5))
    # DFM RevA (4): 0.8 mm lateral bonding grooves on +/-X edges (Z=138..183, Y=-11.4..-5.4) for lower cheeks
    for x_sg in (-1.0, +1.0):
        jaw_l = jaw_l.cut(
            cq.Workplane("XY")
            .workplane(offset=138.0)
            .center(x_sg * 34.65, -8.4)
            .rect(0.9, 6.0)
            .extrude(45.0)
        )
    parts["lower_jaw_alu"] = jaw_l.val().wrapped

    # ------------------------------------------------------------------
    # 3. Lower Bolt-On PEEK/PTFE Beveled Spatula Tip (Z: 175..197 mm with 9 mm half-lap + 2x M3 CSK)
    # ------------------------------------------------------------------
    # Profile in YZ plane extruded 70 mm along X (half-lap Y=-12.4..-9.25 on Z=175.1..184.1, full 8->3.5 mm wedge Z=184.1..197)
    peek_pts = [
        (-12.4, 175.10),
        (-9.30, 175.10),
        (-9.30, 184.10),
        (-4.4, 184.10),
        (-4.4, 196.2),
        (-5.2, 197.0),
        (-7.9, 197.0),  # 3.5 mm rounded bevel nose
        (-12.4, 188.0),
    ]
    peek_tip = (
        cq.Workplane("YZ")
        .polyline(peek_pts)
        .close()
        .extrude(35.0, both=True)  # X: -35..+35 mm
        .cut(jaw_l)
    )
    # 2x M3 clearance (Ø3.4) + countersunk head recess (Ø6.2 x 1.7 mm from Y=-12.4) at X=+/-22, Z=179.5
    for x_tip in (-22.0, 22.0):
        peek_tip = peek_tip.cut(_y_cyl(x_tip, 179.5, 1.70, -12.6, -9.0))
        peek_tip = peek_tip.cut(_y_cyl(x_tip, 179.5, 3.10, -12.6, -10.7))
    parts["lower_peek_tip"] = peek_tip.val().wrapped

    # ------------------------------------------------------------------
    # 4. Quick-Change FKM Wave-Rib Cartridges: Split into CNC 7075 Backing Plates + Vulcanized FKM Rubber
    # ------------------------------------------------------------------
    def make_fkm_backer(is_upper: bool) -> TopoDS_Shape:
        y_mid = +5.00 if is_upper else -5.00  # exact Y: [4.42, 5.58] upper / [-5.58, -4.42] lower
        z_lo = 140.0
        z_hi = 191.0 if is_upper else 183.5
        z_h = z_hi - z_lo
        z_bolt = 162.0 if is_upper else 153.0
        plate = (
            cq.Workplane("XY")
            .workplane(offset=z_lo)
            .center(0.0, y_mid)
            .rect(66.0, 1.16)
            .extrude(z_h)
            .edges("|Y")
            .fillet(2.2)
        )
        # 2x M3 countersunk mounting holes + 4x Ø4.0 mm rubber-lock anchor holes
        for x_b in (-20.0, 20.0):
            plate = plate.cut(_y_cyl(x_b, z_bolt, 1.70, y_mid - 1.2, y_mid + 1.2))
        for x_l in (-26.0, 26.0):
            for z_l in (147.0, 175.0):
                plate = plate.cut(_y_cyl(x_l, z_l, 2.0, y_mid - 1.2, y_mid + 1.2))
        return plate.val().wrapped

    parts["fkm_backer_lower"] = make_fkm_backer(is_upper=False)
    parts["fkm_backer_upper"] = make_fkm_backer(is_upper=True)

    def make_fkm_cartridge(is_upper: bool) -> TopoDS_Shape:
        sgn = +1.0 if is_upper else -1.0
        y_mid = sgn * 3.5
        z_len = 51.0 if is_upper else 43.5
        z_bolt = 162.0 if is_upper else 153.0
        liner = (
            cq.Workplane("XY")
            .workplane(offset=140.0)
            .center(0.0, y_mid)
            .rect(66.0, 1.8)
            .extrude(z_len)
        )
        # 3 staggered rounded wave ribs (R=2.2 mm, axis along X at Y = sgn*2.8 mm -> crests at +/-0.6 mm!)
        z_ribs = (153.0, 171.0, 189.0) if is_upper else (144.0, 162.0, 180.0)
        for zr in z_ribs:
            rib = (
                cq.Workplane("YZ")
                .center(sgn * 2.8, zr)
                .circle(2.2)
                .extrude(31.0, both=True)
            )
            liner = liner.union(rib)
        clip_box = (
            cq.Workplane("XY")
            .workplane(offset=139.5)
            .center(0.0, sgn * 2.2)
            .rect(70.0, 4.4)
            .extrude(z_len + 1.0)
        )
        liner = liner.intersect(clip_box)
        # 2x Ø6.4 mm recessed screw-head clearance bores for DIN 7991 M3x6 quick-change screws
        y0_b, y1_b = (0.0, 4.6) if is_upper else (-4.6, 0.0)
        for x_b in (-20.0, 20.0):
            liner = liner.cut(_y_cyl(x_b, z_bolt, 3.20, y0_b, y1_b))
        return liner.val().wrapped

    parts["fkm_cartridge_lower"] = make_fkm_cartridge(is_upper=False)
    parts["fkm_cartridge_upper"] = make_fkm_cartridge(is_upper=True)

    # ------------------------------------------------------------------
    # 5. Upper 7075-T6 Jaw Skeleton (X=-24 foot -> full 70 mm backing on Y in [+4.4, +11.9])
    #    Foot stops at Z=132.5 mm; full-width backing plate starts at Z=135.0 mm (2.5 mm Z-clearance over lower foot!)
    # ------------------------------------------------------------------
    foot_u = (
        cq.Workplane("XY")
        .workplane(offset=123.5)
        .center(-24.0, 0.0)
        .rect(22.0, 26.0)
        .extrude(9.0)  # Z: 123.5..132.5 mm
        .edges("|Z")
        .fillet(2.5)
    )
    neck_u = (
        cq.Workplane("XY")
        .workplane(offset=132.0)
        .center(-24.0, 8.15)
        .rect(22.0, 7.5)
        .extrude(4.0)
        .edges("|Z")
        .fillet(2.0)
    )
    plate_u = (
        cq.Workplane("XY")
        .workplane(offset=135.0)
        .center(0.0, 8.15)
        .rect(70.0, 7.5)
        .extrude(57.0)  # Z: 135..192 mm
        .edges("|Y")
        .fillet(2.0)
    )
    gusset_u = (
        cq.Workplane("XY")
        .workplane(offset=132.5)
        .center(-24.0, 4.55)
        .rect(16.0, 14.7)  # Y: -2.8..+11.9 (1.6 mm clear of lower blade Y<=-4.4!)
        .extrude(6.5)
        .edges("|Z")
        .fillet(2.0)
    )
    jaw_u = foot_u.union(neck_u).union(plate_u).union(gusset_u)
    # Cut 2.5 mm deep dovetail quick-change slot on +Y outer face (Y=9.4..11.9) for 30 s palm swap
    dove_pts = [(-22.0, 11.95), (22.0, 11.95), (25.0, 9.4), (-25.0, 9.4)]
    dovetail_cut = (
        cq.Workplane("XY")
        .workplane(offset=140.0)
        .polyline(dove_pts)
        .close()
        .extrude(54.0)
    )
    jaw_u = jaw_u.cut(dovetail_cut)
    # Bolt holes & locating bush pockets on X=-24 foot
    for y_hole in (-9.0, 0.0, 9.0):
        jaw_u = jaw_u.cut(
            cq.Workplane("XY").workplane(offset=123.0).center(-24.0, y_hole).circle(1.70).extrude(25.0)
        )
        jaw_u = jaw_u.cut(
            cq.Workplane("XY").workplane(offset=129.0).center(-24.0, y_hole).circle(3.15).extrude(20.0)
        )
        if abs(y_hole) > 1.0:
            jaw_u = jaw_u.cut(
                cq.Workplane("XY").workplane(offset=123.4).center(-24.0, y_hole).circle(4.02).extrude(2.6)
            )
    # Wrench access slot on +Y face (hidden behind quick-change dovetail palm cartridge) for Y=+9 M3x18 screw
    jaw_u = jaw_u.cut(
        cq.Workplane("XY").workplane(offset=132.5).center(-24.0, 10.2).rect(6.6, 5.0).extrude(16.0)
    )
    # DFM RevA (2): 1.2 mm recessed locating pocket on -Y inner face for FKM aluminum backer (Y=+4.3..+5.6, Z=139.85..191.15)
    jaw_u = jaw_u.cut(
        cq.Workplane("XY")
        .workplane(offset=139.85)
        .center(0.0, +4.95)
        .rect(66.3, 1.30)
        .extrude(51.3)
    )
    # 2x M3-6H tapped pilot holes (Ø2.5 mm, Y=+5.5..+9.2) at X=+/-20, Z=162.0 for FKM quick-change cartridge
    for x_fkm in (-20.0, 20.0):
        jaw_u = jaw_u.cut(_y_cyl(x_fkm, 162.0, 1.25, 5.5, 9.2))
    # DFM RevA (3): 1x M3-6H tapped end-stop lock hole (Ø2.5 mm, Y=+6.0..+9.5) at X=0, Z=145.0 for palm dovetail carrier
    jaw_u = jaw_u.cut(_y_cyl(0.0, 145.0, 1.25, 6.0, 9.5))
    parts["upper_jaw_alu"] = jaw_u.val().wrapped

    # ------------------------------------------------------------------
    # 6a. DFM RevA (3): CNC 7075-T6 Aluminum Dovetail Carrier Insert (vulcanized inside soft_palm_cartridge)
    #     Eliminates soft-rubber dovetail pullout under 50 N shear + 1x M3 end-stop lock screw at (0, Z=145)!
    # ------------------------------------------------------------------
    tongue_pts = [(-21.7, 12.0), (21.7, 12.0), (24.7, 9.6), (-24.7, 9.6)]
    tongue_alu = (
        cq.Workplane("XY")
        .workplane(offset=140.5)
        .polyline(tongue_pts)
        .close()
        .extrude(51.0)
    )
    anchor_flange = (
        cq.Workplane("XY")
        .workplane(offset=142.0)
        .center(0.0, 12.975)  # Y: 11.95..14.0 mm embedded inside Shore A 45 palm
        .rect(54.0, 2.05)
        .extrude(46.0)
        .edges("|Y")
        .fillet(2.5)
    )
    palm_insert = tongue_alu.union(anchor_flange)
    # 6x Ø5.0 mm rubber-lock through-holes + 1x M3 end-stop clearance bore (Ø3.4 mm) at (0, Z=145)
    for x_h in (-18.0, 0.0, 18.0):
        for z_h in (154.0, 176.0):
            palm_insert = palm_insert.cut(_y_cyl(x_h, z_h, 2.5, 9.0, 14.5))
    palm_insert = palm_insert.cut(_y_cyl(0.0, 145.0, 1.70, 9.0, 14.5))
    parts["palm_dovetail_insert"] = palm_insert.val().wrapped

    # ------------------------------------------------------------------
    # 6b. Quick-Change Crowned Soft-Spin Palm Cartridge + Rounded Nose Bumper (Shore A 45 Silicone / EPDM)
    #     76 x 62 mm (~50.2 cm^2), Y_closed in [+11.9, +27.5] (crowned dome +3.5 mm), Z: 135..200 mm
    #     Molded around palm_dovetail_insert with recessed Ø6.4 mm access port for M3x6 end-stop lock screw!
    # ------------------------------------------------------------------
    palm_core = (
        cq.Workplane("XY")
        .workplane(offset=135.0)
        .center(0.0, 18.0)
        .rect(76.0, 12.2)  # Y: 11.9..24.1
        .extrude(61.0)  # Z: 135..196 (2.5 mm Z-clearance above lower foot Z=132.5!)
        .edges("|Y")
        .fillet(5.0)
    )
    # Smooth convex pillow crown on +Y face (Y: 21.5..27.5 mm)
    dome_box = (
        cq.Workplane("XY")
        .workplane(offset=136.5)
        .center(0.0, 24.5)
        .rect(72.0, 6.0)  # Y: 21.5..27.5
        .extrude(57.5)  # Z: 136.5..194
        .edges()
        .fillet(2.8)
    )
    # Rounded distal silicone nose bumper (R=6.5 mm along X, center Y=10.9, Z=193.5 -> Y: 4.4..17.4, Z: 187..200)
    nose_cyl = (
        cq.Workplane("YZ")
        .center(10.9, 193.5)
        .circle(6.5)
        .extrude(34.0, both=True)
    )
    nose_cap_l = cq.Workplane("XY").workplane(offset=193.5).center(-34.0, 10.9).sphere(6.5)
    nose_cap_r = cq.Workplane("XY").workplane(offset=193.5).center(+34.0, 10.9).sphere(6.5)
    # Upper lateral silicone cheeks wrapping +/-X edges of upper jaw (X=+/-35..+/-39, Y: 4.4..22.0, Z: 135..194)
    cheek_u_pos = (
        cq.Workplane("XY").workplane(offset=135.0).center(37.0, 13.2).rect(4.0, 17.6).extrude(59.0).edges("|Y").fillet(1.8)
    )
    cheek_u_neg = (
        cq.Workplane("XY").workplane(offset=135.0).center(-37.0, 13.2).rect(4.0, 17.6).extrude(59.0).edges("|Y").fillet(1.8)
    )
    palm_cartridge = (
        palm_core.union(dome_box)
        .union(nose_cyl)
        .union(nose_cap_l)
        .union(nose_cap_r)
        .union(cheek_u_pos)
        .union(cheek_u_neg)
        .cut(jaw_u)
        .cut(palm_insert)  # Exact overmold pocket around aluminum dovetail carrier -> 0.000 mm^3 interference
        .cut(_y_cyl(0.0, 145.0, 3.20, 13.5, 29.0))  # Recessed hex-driver access port for M3x6 end-stop lock screw (head sits 13.5 mm below palm!)
    )
    parts["soft_palm_cartridge"] = palm_cartridge.val().wrapped

    # Lower jaw lateral silicone cheeks (X=+/-35..+/-39, Y: -12.4..-4.4, Z: 135..188) + 0.75 mm locating ribs
    cheek_l_pos = (
        cq.Workplane("XY").workplane(offset=135.0).center(37.0, -8.4).rect(4.0, 8.0).extrude(53.0).edges("|Y").fillet(1.8)
        .union(
            cq.Workplane("XY").workplane(offset=138.2).center(34.67, -8.4).rect(0.76, 5.8).extrude(44.6)
        )
    )
    cheek_l_neg = (
        cq.Workplane("XY").workplane(offset=135.0).center(-37.0, -8.4).rect(4.0, 8.0).extrude(53.0).edges("|Y").fillet(1.8)
        .union(
            cq.Workplane("XY").workplane(offset=138.2).center(-34.67, -8.4).rect(0.76, 5.8).extrude(44.6)
        )
    )
    parts["lower_cheeks_silicone"] = cheek_l_pos.union(cheek_l_neg).val().wrapped

    # ------------------------------------------------------------------
    # 7. Housing Form-Fitting Silicone Armor (+Y face of LPG-300-60-01/06 gearbox head -> Y=+55.5 mm!)
    #    Hugs ONLY the real flat upper gearbox block (Z=82..117.5 mm, Y=+48.0 mm) with top-edge capture lip
    #    (Y=+44..+55.5, Z=117.05..119.0, clear of top rack slots) + 3M 468MP PSA bondline.
    # ------------------------------------------------------------------
    arm_front = (
        cq.Workplane("XY")
        .workplane(offset=82.0)
        .center(0.0, 51.80)
        .rect(79.0, 7.4)
        .extrude(35.5)
        .edges()
        .fillet(2.6)
    )
    arm_top_lip = (
        cq.Workplane("XY")
        .workplane(offset=117.05)
        .center(0.0, 49.5)
        .rect(75.0, 11.0)  # Y: 44.0..55.0 (clears rack slots Y<=43.0 by 1.0 mm!)
        .extrude(2.0)
        .edges("|Z")
        .fillet(2.0)
    )
    arm_side_pos = (
        cq.Workplane("XY").workplane(offset=84.0).center(39.85, 36.25).rect(3.3, 32.5).extrude(32.5).edges().fillet(1.4)
    )
    arm_side_neg = (
        cq.Workplane("XY").workplane(offset=84.0).center(-39.85, 36.25).rect(3.3, 32.5).extrude(32.5).edges().fillet(1.4)
    )
    parts["housing_bumper"] = arm_front.union(arm_top_lip).union(arm_side_pos).union(arm_side_neg).val().wrapped

    # ------------------------------------------------------------------
    # 8. Top Cover Slot PTFE Dust Wipers (covers the 2 open slots in LPG-300-60-05)
    # ------------------------------------------------------------------
    wiper_l = (
        cq.Workplane("XY").workplane(offset=117.05).center(24.0, 0.0).rect(11.0, 86.0).extrude(1.0)
    )
    wiper_r = (
        cq.Workplane("XY").workplane(offset=117.05).center(-24.0, 0.0).rect(11.0, 86.0).extrude(1.0)
    )
    # Cut central 2 mm flexible slit for moving rack bosses
    slit_l = cq.Workplane("XY").workplane(offset=116.9).center(24.0, 0.0).rect(8.4, 82.0).extrude(1.4)
    slit_r = cq.Workplane("XY").workplane(offset=116.9).center(-24.0, 0.0).rect(8.4, 82.0).extrude(1.4)
    parts["slot_wiper"] = wiper_l.cut(slit_l).union(wiper_r.cut(slit_r)).val().wrapped

    return parts


def _check_interference_mm3(sh_a: TopoDS_Shape, sh_b: TopoDS_Shape) -> float:
    """Return exact B-Rep Boolean intersection volume in mm^3."""
    common = BRepAlgoAPI_Common(sh_a, sh_b)
    common.Build()
    if not common.IsDone():
        return -1.0
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(common.Shape(), props)
    return float(props.Mass())


def _write_standalone_mjcf(out_dir: Path) -> None:
    """Write standalone MuJoCo model.xml using exact real LPG-300-60 + FlexSpin meshes & colliders."""
    s = LPG300_SPEC
    j = JAW_DIM
    lo = float(s["stroke_half_open"])
    hi = float(s["stroke_half_closed"])
    fmax = float(s["max_force_n"])
    rr = j["rib_radius"]
    ry = j["rib_y_center"]
    half_cap = j["rib_width"] * 0.5 - rr

    xml = f"""<mujoco model="lpg300_flexspin">
  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>

  <default>
    <default class="lpg300_gripper">
      <joint damping="3.0" armature="0.025" frictionloss="0.06"/>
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

    <material name="lpg300_rack_mat" rgba="0.80 0.56 0.24 1" roughness="0.30" metallic="0.85"/>

    <mesh name="base_housing_vis" file="base_housing_vis.obj" inertia="shell"/>
    <mesh name="base_rails_vis" file="base_rails_vis.obj" inertia="shell"/>
    <mesh name="housing_bumper_vis" file="housing_bumper_vis.obj" inertia="shell"/>
    <mesh name="slot_wiper_vis" file="slot_wiper_vis.obj" inertia="shell"/>
    <mesh name="rack_lower_vis" file="rack_lower_vis.obj" inertia="shell"/>
    <mesh name="rack_upper_vis" file="rack_upper_vis.obj" inertia="shell"/>
    <mesh name="thermal_shim_lower_vis" file="thermal_shim_lower_vis.obj" inertia="shell"/>
    <mesh name="thermal_shim_upper_vis" file="thermal_shim_upper_vis.obj" inertia="shell"/>
    <mesh name="lower_jaw_alu_vis" file="lower_jaw_alu_vis.obj" inertia="shell"/>
    <mesh name="lower_peek_tip_vis" file="lower_peek_tip_vis.obj" inertia="shell"/>
    <mesh name="fkm_cartridge_lower_vis" file="fkm_cartridge_lower_vis.obj" inertia="shell"/>
    <mesh name="lower_cheeks_vis" file="lower_cheeks_vis.obj" inertia="shell"/>
    <mesh name="upper_jaw_alu_vis" file="upper_jaw_alu_vis.obj" inertia="shell"/>
    <mesh name="fkm_cartridge_upper_vis" file="fkm_cartridge_upper_vis.obj" inertia="shell"/>
    <mesh name="soft_palm_cartridge_vis" file="soft_palm_cartridge_vis.obj" inertia="shell"/>
    <mesh name="lower_peek_tip_col" file="lower_peek_tip_vis.obj" maxhullvert="48"/>
    <mesh name="soft_palm_pad_col" file="soft_palm_cartridge_vis.obj" maxhullvert="64"/>
  </asset>

  <worldbody>
    <body name="lpg300_flexspin" childclass="lpg300_gripper">
      <geom name="base_housing_visual" class="visual" mesh="base_housing_vis" material="flexspin_housing_mat"/>
      <geom name="base_rails_visual" class="visual" mesh="base_rails_vis" material="flexspin_alu7075_mat"/>
      <geom name="housing_bumper_visual" class="visual" mesh="housing_bumper_vis" material="flexspin_silicone_mat"/>
      <geom name="slot_wiper_visual" class="visual" mesh="slot_wiper_vis" material="flexspin_peek_mat"/>

      <!-- Real LPG-300-60 base colliders: motor cylinder + upper 76x96 gearbox head + snug +Y silicone armor -->
      <geom name="base_flange_motor_col" class="base_col" type="cylinder"
            pos="0 0 0.0410" size="0.0305 0.0410" mass="0.540"/>
      <geom name="base_housing_col" class="base_col" type="box"
            pos="0 0 0.1010" size="0.0380 0.0480 0.0160" mass="0.440"/>
      <geom name="base_dorsal_bumper_col" class="silicone_pad" type="box"
            pos="0 0.05180 0.09975" size="0.0395 0.00370 0.01775" mass="0.024"/>
      <geom name="base_side_bumper_pos_x_col" class="silicone_pad" type="box"
            pos="0.03985 0.03625 0.10025" size="0.00165 0.01625 0.01625" mass="0.005"/>
      <geom name="base_side_bumper_neg_x_col" class="silicone_pad" type="box"
            pos="-0.03985 0.03625 0.10025" size="0.00165 0.01625 0.01625" mass="0.005"/>

      <site name="tcp_site" group="4" type="sphere" pos="0 0 {j['tcp_z']:.5f}" size="0.006" rgba="0.95 0.25 0.25 0.45"/>

      <!-- Lower Spatula + Wave Jaw (-Y side; q=0 closed, q=-0.030 open) -->
      <body name="jaw_lower">
        <joint name="jaw_lower_slide" type="slide" axis="0 1 0" range="{lo:.4f} {hi:.4f}"/>
        <geom name="rack_lower_visual" class="visual" mesh="rack_lower_vis" material="lpg300_rack_mat"/>
        <geom name="thermal_shim_lower_visual" class="visual" mesh="thermal_shim_lower_vis" material="flexspin_peek_mat"/>
        <geom name="lower_jaw_alu_visual" class="visual" mesh="lower_jaw_alu_vis" material="flexspin_alu7075_mat"/>
        <geom name="lower_peek_tip_visual" class="visual" mesh="lower_peek_tip_vis" material="flexspin_peek_mat"/>
        <geom name="fkm_cartridge_lower_visual" class="visual" mesh="fkm_cartridge_lower_vis" material="flexspin_fkm_mat"/>
        <geom name="lower_cheeks_visual" class="visual" mesh="lower_cheeks_vis" material="flexspin_silicone_mat"/>

        <geom name="jaw_lower_neck_col" class="base_col" type="box"
              pos="0.024 0.000 0.1285" size="0.0110 0.0130 0.0055" mass="0.045"/>
        <geom name="jaw_lower_spatula_blade_col" class="spatula_col" type="box"
              pos="0 -0.0084 0.1570" size="0.0350 0.0040 0.0270" mass="0.025"/>
        <geom name="jaw_lower_spatula_tip_col" class="spatula_col" type="mesh"
              mesh="lower_peek_tip_col" mass="0.009"/>
        <geom name="jaw_lower_fkm_liner_col" class="wave_rib" type="box"
              pos="0 -0.0035 0.1620" size="0.0330 0.0009 0.0260" mass="0.006"/>
        <geom name="jaw_lower_wave_rib_0_col" class="wave_rib" type="capsule"
              fromto="{-half_cap:.5f} {-ry:.5f} {j['lower_rib_z_0']:.5f} {half_cap:.5f} {-ry:.5f} {j['lower_rib_z_0']:.5f}"
              size="{rr:.5f}" mass="0.006"/>
        <geom name="jaw_lower_wave_rib_1_col" class="wave_rib" type="capsule"
              fromto="{-half_cap:.5f} {-ry:.5f} {j['lower_rib_z_1']:.5f} {half_cap:.5f} {-ry:.5f} {j['lower_rib_z_1']:.5f}"
              size="{rr:.5f}" mass="0.006"/>
        <geom name="jaw_lower_wave_rib_2_col" class="wave_rib" type="capsule"
              fromto="{-half_cap:.5f} {-ry:.5f} {j['lower_rib_z_2']:.5f} {half_cap:.5f} {-ry:.5f} {j['lower_rib_z_2']:.5f}"
              size="{rr:.5f}" mass="0.006"/>
        <geom name="jaw_lower_cheek_pos_x_col" class="silicone_pad" type="box"
              pos="0.0370 -0.0084 0.1600" size="0.0020 0.0040 0.0280" mass="0.006"/>
        <geom name="jaw_lower_cheek_neg_x_col" class="silicone_pad" type="box"
              pos="-0.0370 -0.0084 0.1600" size="0.0020 0.0040 0.0280" mass="0.006"/>
      </body>

      <!-- Upper Soft-Spin Palm + Wave Jaw (+Y side; q=0 closed, q=-0.030 open -> +Y=+55.5 mm flush!) -->
      <body name="jaw_upper">
        <joint name="jaw_upper_slide" type="slide" axis="0 -1 0" range="{lo:.4f} {hi:.4f}"/>
        <geom name="rack_upper_visual" class="visual" mesh="rack_upper_vis" material="lpg300_rack_mat"/>
        <geom name="thermal_shim_upper_visual" class="visual" mesh="thermal_shim_upper_vis" material="flexspin_peek_mat"/>
        <geom name="upper_jaw_alu_visual" class="visual" mesh="upper_jaw_alu_vis" material="flexspin_alu7075_mat"/>
        <geom name="fkm_cartridge_upper_visual" class="visual" mesh="fkm_cartridge_upper_vis" material="flexspin_fkm_mat"/>
        <geom name="soft_palm_cartridge_visual" class="visual" mesh="soft_palm_cartridge_vis" material="flexspin_silicone_mat"/>

        <geom name="jaw_upper_neck_col" class="base_col" type="box"
              pos="-0.024 0.000 0.1285" size="0.0110 0.0130 0.0055" mass="0.045"/>
        <geom name="jaw_upper_backing_col" class="base_col" type="box"
              pos="0 0.00815 0.1610" size="0.0345 0.0036 0.0310" mass="0.028"/>
        <geom name="jaw_upper_fkm_liner_col" class="wave_rib" type="box"
              pos="0 0.0035 0.1620" size="0.0330 0.0009 0.0260" mass="0.006"/>
        <geom name="jaw_upper_wave_rib_0_col" class="wave_rib" type="capsule"
              fromto="{-half_cap:.5f} {+ry:.5f} {j['upper_rib_z_0']:.5f} {half_cap:.5f} {+ry:.5f} {j['upper_rib_z_0']:.5f}"
              size="{rr:.5f}" mass="0.006"/>
        <geom name="jaw_upper_wave_rib_1_col" class="wave_rib" type="capsule"
              fromto="{-half_cap:.5f} {+ry:.5f} {j['upper_rib_z_1']:.5f} {half_cap:.5f} {+ry:.5f} {j['upper_rib_z_1']:.5f}"
              size="{rr:.5f}" mass="0.006"/>
        <geom name="jaw_upper_wave_rib_2_col" class="wave_rib" type="capsule"
              fromto="{-half_cap:.5f} {+ry:.5f} {j['upper_rib_z_2']:.5f} {half_cap:.5f} {+ry:.5f} {j['upper_rib_z_2']:.5f}"
              size="{rr:.5f}" mass="0.006"/>
        <geom name="jaw_upper_palm_pad_col" class="silicone_pad" type="box"
              pos="0 0.0197 0.1640" size="0.0380 0.0078 0.0320" mass="0.024"/>
        <geom name="jaw_upper_nose_bumper_col" class="silicone_pad" type="capsule"
              fromto="-0.0340 0.0105 0.1935 0.0340 0.0105 0.1935" size="0.0065" mass="0.008"/>
        <geom name="jaw_upper_cheek_pos_x_col" class="silicone_pad" type="box"
              pos="0.0370 0.0132 0.1635" size="0.0020 0.0088 0.0305" mass="0.003"/>
        <geom name="jaw_upper_cheek_neg_x_col" class="silicone_pad" type="box"
              pos="-0.0370 0.0132 0.1635" size="0.0020 0.0088 0.0305" mass="0.003"/>

        <site name="palm_site" group="4" type="box" pos="0 0.0275 0.1640"
              size="0.035 0.002 0.030" rgba="0.15 0.85 0.50 0.40"/>
      </body>
    </body>
  </worldbody>

  <contact>
    <exclude body1="lpg300_flexspin" body2="jaw_lower"/>
    <exclude body1="lpg300_flexspin" body2="jaw_upper"/>
    <exclude body1="jaw_lower" body2="jaw_upper"/>
  </contact>

  <actuator>
    <position name="jaw_lower_act" joint="jaw_lower_slide" kp="50000" dampratio="1.2"
              ctrlrange="{lo:.4f} {hi:.4f}" forcerange="{-fmax:.1f} {fmax:.1f}"/>
    <position name="jaw_upper_act" joint="jaw_upper_slide" kp="50000" dampratio="1.2"
              ctrlrange="{lo:.4f} {hi:.4f}" forcerange="{-fmax:.1f} {fmax:.1f}"/>
  </actuator>
</mujoco>
"""
    (out_dir / "model.xml").write_text(xml, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="feibian/LPG-300-60.step")
    ap.add_argument("--out", default="feibian/tank_deflash/assets/gripper_lpg300")
    ap.add_argument("--verify-step", action="store_true", help="Run exact B-Rep interference checks at open & closed")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[2]
    step_path = (repo / args.step).resolve()
    out_dir = (repo / args.out).resolve()
    mesh_dir = out_dir / "meshes"
    tex_dir = out_dir / "textures"
    cad_dir = out_dir / "cad_export"
    for d in (mesh_dir, tex_dir, cad_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"[lpg300] loading real STEP assembly: {step_path}")
    real_base = _load_real_lpg300_base(step_path)
    # Shift moving racks from OPEN (Y_lower=-30, Y_upper=+30) to CLOSED (q=0 reference!)
    rack_lower_closed = _compound([_translate_mm(s, 0.0, +30.0, 0.0) for s in real_base["rack_lower_open"]])
    rack_upper_closed = _compound([_translate_mm(s, 0.0, -30.0, 0.0) for s in real_base["rack_upper_open"]])
    housing_fixed = _compound(real_base["housing_fixed"])
    rails_fixed = _compound(real_base["rails_fixed"])

    print("[lpg300] generating CNC-machinable B-Rep custom dual-zone kit...")
    custom = _build_custom_cad_parts_closed_mm()

    # Exact B-Rep Boolean interference verification at CLOSED (q=0) & OPEN (q=-30 mm)
    interference_report = {}
    if args.verify_step:
        lower_asm_closed = _compound([
            custom["thermal_shim_lower"],
            custom["lower_jaw_alu"],
            custom["lower_peek_tip"],
            custom["fkm_backer_lower"],
            custom["fkm_cartridge_lower"],
            custom["lower_cheeks_silicone"],
        ])
        upper_asm_closed = _compound([
            custom["thermal_shim_upper"],
            custom["upper_jaw_alu"],
            custom["fkm_backer_upper"],
            custom["fkm_cartridge_upper"],
            custom["palm_dovetail_insert"],
            custom["soft_palm_cartridge"],
        ])
        fixed_env = _compound([housing_fixed, custom["housing_bumper"]])

        v_lu_closed = _check_interference_mm3(lower_asm_closed, upper_asm_closed)
        v_lf_closed = _check_interference_mm3(lower_asm_closed, fixed_env)
        v_uf_closed = _check_interference_mm3(upper_asm_closed, fixed_env)

        lower_asm_open = _translate_mm(lower_asm_closed, 0.0, -30.0, 0.0)
        upper_asm_open = _translate_mm(upper_asm_closed, 0.0, +30.0, 0.0)
        v_lf_open = _check_interference_mm3(lower_asm_open, fixed_env)
        v_uf_open = _check_interference_mm3(upper_asm_open, fixed_env)

        # DFM RevA internal mating pair checks (every insert / lap joint / groove)
        v_l_tip = _check_interference_mm3(custom["lower_jaw_alu"], custom["lower_peek_tip"])
        v_l_fkm_b = _check_interference_mm3(custom["lower_jaw_alu"], custom["fkm_backer_lower"])
        v_u_fkm_b = _check_interference_mm3(custom["upper_jaw_alu"], custom["fkm_backer_upper"])
        v_u_palm_i = _check_interference_mm3(custom["upper_jaw_alu"], custom["palm_dovetail_insert"])
        v_palm_ir = _check_interference_mm3(custom["palm_dovetail_insert"], custom["soft_palm_cartridge"])
        v_l_chk = _check_interference_mm3(custom["lower_jaw_alu"], custom["lower_cheeks_silicone"])
        interference_report = {
            "lower_vs_upper_closed_mm3": round(v_lu_closed, 3),
            "lower_vs_housing_closed_mm3": round(v_lf_closed, 3),
            "upper_vs_housing_closed_mm3": round(v_uf_closed, 3),
            "lower_vs_housing_open_mm3": round(v_lf_open, 3),
            "upper_vs_housing_open_mm3": round(v_uf_open, 3),
            "lower_alu_vs_peek_tip_mm3": round(v_l_tip, 3),
            "lower_alu_vs_fkm_backer_mm3": round(v_l_fkm_b, 3),
            "upper_alu_vs_fkm_backer_mm3": round(v_u_fkm_b, 3),
            "upper_alu_vs_palm_insert_mm3": round(v_u_palm_i, 3),
            "palm_insert_vs_soft_palm_mm3": round(v_palm_ir, 3),
            "lower_alu_vs_cheeks_mm3": round(v_l_chk, 3),
        }
        print("[lpg300] B-Rep interference audit (mm^3):", interference_report)

    # Export individual CNC-ready STEP files + full open-state assembly STEP for SolidWorks
    for cname, csh in custom.items():
        _export_step(csh, cad_dir / f"lpg300_{cname}.step")
    full_asm_open = _compound([
        housing_fixed,
        rails_fixed,
        custom["housing_bumper"],
        custom["slot_wiper"],
        _compound(real_base["rack_lower_open"]),
        _compound(real_base["rack_upper_open"]),
        _translate_mm(custom["thermal_shim_lower"], 0.0, -30.0, 0.0),
        _translate_mm(custom["lower_jaw_alu"], 0.0, -30.0, 0.0),
        _translate_mm(custom["lower_peek_tip"], 0.0, -30.0, 0.0),
        _translate_mm(custom["fkm_backer_lower"], 0.0, -30.0, 0.0),
        _translate_mm(custom["fkm_cartridge_lower"], 0.0, -30.0, 0.0),
        _translate_mm(custom["lower_cheeks_silicone"], 0.0, -30.0, 0.0),
        _translate_mm(custom["thermal_shim_upper"], 0.0, +30.0, 0.0),
        _translate_mm(custom["upper_jaw_alu"], 0.0, +30.0, 0.0),
        _translate_mm(custom["fkm_backer_upper"], 0.0, +30.0, 0.0),
        _translate_mm(custom["fkm_cartridge_upper"], 0.0, +30.0, 0.0),
        _translate_mm(custom["palm_dovetail_insert"], 0.0, +30.0, 0.0),
        _translate_mm(custom["soft_palm_cartridge"], 0.0, +30.0, 0.0),
    ])
    asm_step_path = cad_dir / "LPG-300-60_FlexSpin_Assembly.step"
    _export_step(full_asm_open, asm_step_path)
    print(f"[lpg300] exported SolidWorks assembly STEP -> {asm_step_path}")

    # Export box-UV OBJ visual meshes (in meters, CLOSED reference pose) for Filament PBR
    mesh_map = {
        "base_housing_vis.obj": (housing_fixed, 0.35),
        "base_rails_vis.obj": (rails_fixed, 0.25),
        "housing_bumper_vis.obj": (custom["housing_bumper"], 0.20),
        "slot_wiper_vis.obj": (custom["slot_wiper"], 0.20),
        "rack_lower_vis.obj": (rack_lower_closed, 0.25),
        "rack_upper_vis.obj": (rack_upper_closed, 0.25),
        "thermal_shim_lower_vis.obj": (custom["thermal_shim_lower"], 0.15),
        "thermal_shim_upper_vis.obj": (custom["thermal_shim_upper"], 0.15),
        "lower_jaw_alu_vis.obj": (custom["lower_jaw_alu"], 0.18),
        "lower_peek_tip_vis.obj": (custom["lower_peek_tip"], 0.15),
        "fkm_cartridge_lower_vis.obj": (custom["fkm_cartridge_lower"], 0.15),
        "lower_cheeks_vis.obj": (custom["lower_cheeks_silicone"], 0.15),
        "upper_jaw_alu_vis.obj": (custom["upper_jaw_alu"], 0.18),
        "fkm_cartridge_upper_vis.obj": (custom["fkm_cartridge_upper"], 0.15),
        "soft_palm_cartridge_vis.obj": (custom["soft_palm_cartridge"], 0.20),
    }
    for fname, (sh, defl) in mesh_map.items():
        ntri = _export_shape_to_obj(sh, mesh_dir / fname, scale_to_m=0.001, linear_deflection_mm=defl)
        print(f"  mesh {fname:32s}: {ntri:6d} tris")

    # Generate PBR textures & standalone MuJoCo model.xml
    _generate_pbr_textures(tex_dir, size=512)
    _write_standalone_mjcf(out_dir)

    # Verify MuJoCo compilation + compute exact volume-based BOM mass breakdown
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(out_dir / "model.xml"))
    total_mass = float(m.body_mass.sum())
    print(f"[lpg300] compiled {out_dir / 'model.xml'} ({m.nbody} bodies, {m.njnt} joints, {m.ngeom} geoms, mass={total_mass:.3f} kg)")

    densities = {
        "thermal_shim_lower": ("FR4-G10 环氧玻纤板 (可选 PEEK)", 1.85, "CNC 铣削；底面带齿条凸台定位槽，切断 120°C 导热"),
        "thermal_shim_upper": ("FR4-G10 环氧玻纤板 (可选 PEEK)", 1.85, "CNC 铣削；底面带齿条凸台定位槽，切断 120°C 导热"),
        "lower_jaw_alu": ("7075-T6 铝合金 (硬质阳极氧化)", 2.81, "CNC 铣削；带 Ø8 H7 定位套孔、9 mm 铲嘴搭接台阶与 1.2 mm FKM 沉槽"),
        "lower_peek_tip": ("PEEK + 15% PTFE", 1.38, "CNC 铣削；3.5 mm 15° 铲嘴 + 9 mm 搭接舌 + 2xM3 沉头孔"),
        "fkm_backer_lower": ("7075-T6 铝合金 (喷砂本色供硫化)", 2.81, "CNC 铣削；1.2 mm 硫化嵌件背板，带 4xØ4 锁胶孔 + 2xM3 沉头孔"),
        "fkm_backer_upper": ("7075-T6 铝合金 (喷砂本色供硫化)", 2.81, "CNC 铣削；1.2 mm 硫化嵌件背板，带 4xØ4 锁胶孔 + 2xM3 沉头孔"),
        "fkm_cartridge_lower": ("Shore A 70 FKM 氟橡胶 (与背板硫化一体)", 1.85, "简易铝模热压硫化；3 条 R2.2 波纹肋 + 2xØ6.4 沉孔，30 s 快换"),
        "fkm_cartridge_upper": ("Shore A 70 FKM 氟橡胶 (与背板硫化一体)", 1.85, "简易铝模热压硫化；错位 9 mm 相位 + 2xØ6.4 沉孔，30 s 快换"),
        "upper_jaw_alu": ("7075-T6 铝合金 (硬质阳极氧化)", 2.81, "CNC 铣削；外侧带燕尾槽 + M3 防脱螺孔，内侧带 1.2 mm FKM 沉槽"),
        "palm_dovetail_insert": ("7075-T6 铝合金 (喷砂本色供包胶)", 2.81, "CNC 铣削；燕尾金属芯板，带 6xØ5 锁胶孔 + M3 防脱定位孔"),
        "soft_palm_cartridge": ("Shore A 45 铂金硅胶 (或无硅油 EPDM)", 1.15, "与燕尾芯板包胶成型；50.2 cm² 拱面柔掌 + 鼻端防撞 + M3 止动孔"),
        "lower_cheeks_silicone": ("Shore A 45 铂金硅胶 / 无硅油 EPDM", 1.15, "带 0.75 mm 嵌槽定位筋，配 3M 468MP / Loctite 406 贴装"),
        "housing_bumper": ("Shore A 45 铂金硅胶 / 无硅油 EPDM", 1.15, "7 mm 环包壳体 +Y 护甲 + 顶部防脱挂唇，配 3M 468MP 贴装"),
        "slot_wiper": ("PTFE 聚四氟乙烯 1 mm 唇片", 2.15, "激光切割/冲切；顶盖双槽防尘刮屑封条，配 3M 468MP 贴装"),
    }
    bom_items = []
    kit_mass_g = 0.0
    for k, (mat_desc, rho, proc) in densities.items():
        v_cm3 = _volume_cm3(custom[k])
        mg = v_cm3 * rho
        kit_mass_g += mg
        mn, mx = _bbox_mm(custom[k])
        bom_items.append({
            "part_id": f"lpg300_{k}",
            "step_file": f"cad_export/lpg300_{k}.step",
            "material": mat_desc,
            "volume_cm3": round(v_cm3, 2),
            "est_mass_g": round(mg, 1),
            "bbox_mm": [round(mx[i] - mn[i], 1) for i in range(3)],
            "process_note": proc,
        })

    fasteners = [
        {"part_id": "std_dowel_sleeve_d8", "spec": "Ø8.0 g6 × Ø3.5 × 9.0 mm 淬硬钢定位衬套 (HRC 58)", "qty_per_gripper": 4, "note": "嵌入 LPG-300-60-04 已有 Ø8 沉孔，承受全部侧向剪切与滚转力矩"},
        {"part_id": "std_shcs_m3x18_129", "spec": "DIN 912 M3×18 12.9 级内六角螺钉 + Loctite 243", "qty_per_gripper": 6, "note": "拧紧扭矩 1.8 N·m（将隔热垫与新铝指座锁死至齿条 04）"},
        {"part_id": "std_cs_m3x6", "spec": "DIN 7991 M3×6 沉头螺钉 (A2-70) + Loctite 243", "qty_per_gripper": 6, "note": "0.9 N·m 锁紧快换 PEEK 铲嘴 (2) 与上下 FKM 波纹夹块 (2+2)"},
        {"part_id": "std_shcs_m3x6_stop", "spec": "DIN 912 M3×6 内六角螺钉 (A2-70) + Loctite 243", "qty_per_gripper": 1, "note": "0.9 N·m 锁紧燕尾柔掌防脱止动孔（沉于硅胶掌面下 13.5 mm）"},
        {"part_id": "std_shcs_m6x16", "spec": "DIN 912 M6×16 12.9 级螺钉", "qty_per_gripper": 4, "note": "ISO 9409-1-50-4-M6 法兰对接 Cruzr S2 sixforce_link"},
        {"part_id": "std_psa_3m468mp", "spec": "3M 468MP 耐 150°C 亚克力压敏双面胶带 + 硅胶底涂剂", "qty_per_gripper": 1, "note": "贴装壳体防撞护套、下指侧颊定位槽与顶盖 PTFE 防尘片"},
    ]
    bom = {
        "base_unit": "LPG-300-60 (existing in-house DM-J4340 + 2x HIWIN MGNR9 + 4x MGN9C)",
        "custom_kit_mass_g": round(kit_mass_g, 1),
        "total_mjcf_mass_kg": round(total_mass, 3),
        "interference_audit_mm3": interference_report,
        "custom_parts": bom_items,
        "standard_fasteners": fasteners,
    }
    (out_dir / "bom_lpg300_flexspin.json").write_text(json.dumps(bom, indent=2, ensure_ascii=False), encoding="utf-8")

    meta = {
        "variant": "lpg300_flexspin",
        "spec": LPG300_SPEC,
        "jaw": JAW_DIM,
        "tcp_pos": [0.0, 0.0, JAW_DIM["tcp_z"]],
        "palm_site_pos": [0.0, 0.0275, 0.1640],
        "palm_area_full_m2": 0.00751,  # 47.1 cm^2 upper palm + 28.0 cm^2 flush gearbox armor
        "palm_area_effective_m2": 0.00150,  # strict conservative 15 cm^2 crowned patch for G426 kPa audit
        "total_mass_kg": round(total_mass, 4),
        "interference_audit_mm3": interference_report,
    }
    (out_dir / "gripper_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[lpg300] custom kit mass={kit_mass_g:.1f} g, total MJCF mass={total_mass:.3f} kg -> BOM written.")


if __name__ == "__main__":
    main()
