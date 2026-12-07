# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Extract high-fidelity per-link visual OBJ meshes from a UBTECH Cruzr S2 USD asset.

Runs under Blender's bundled Python (which ships OpenUSD ``pxr`` and ``numpy``) or any
Python environment with ``pxr`` installed. Supports both USD layouts:
  1. Hierarchical ``/cruzr_s2_v1/Geometry/...`` with ``PhotoMaterials`` and per-face
     ``GeomSubset`` material bindings (e.g. ``cruzr_s2_description_gripper_colored.usd``).
  2. Flat ``/cruzr_s2_v1/<link_name>/...`` CAD assemblies with OmniPBR ``Looks``
     (e.g. ``Collected_cruzr_s2_v1/cruzr_s2_v1.usd``).

For every link, transforms vertices and normals into the exact target MJCF body local
frame (via ``--mjcf-poses``), preserves authored split normals (or computes 32 deg
crease-preserving split normals when source STL normals are 100% flat-faceted), splits
by material/GeomSubset, exports merged ``.obj`` files, and writes ``manifest.json``.

Usage::

    /Applications/Blender.app/Contents/MacOS/Blender --background \
        --python feibian/tank_deflash/extract_usd_robot.py -- \
        --usd feibian/usd/cruzr_s2_description_gripper_colored.usd \
        --out feibian/tank_deflash/assets/robot/usd_meshes \
        --mjcf-poses /tmp/mjcf_poses.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdShade

SKIP_TOP_LEVEL = {
    "joints",
    "Looks",
    "L_hand_link",
    "R_hand_link",
    "L_handcamera_link",
    "R_handcamera_link",
}

OMNI_MATERIAL_MAP = {
    "Steel_Blued": "usd_shell",
    "Iron": "usd_iron",
    "Paint_Matte": "usd_matte_black",
    "Paint_Matte_Finish": "usd_matte_grey",
    "Tinted_Glass_R02": "usd_visor",
    "material_C0C0C0": "usd_neck_silver",
    "Silver": "usd_neck_silver",
    "Steel_Carbon": "usd_iron",
    "Aluminum_Anodized_Black": "usd_matte_black",
}


def _linear_to_srgb(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


def _omni_material_key(prim: Usd.Prim) -> str:
    """Map an OmniPBR-bound USD prim to a canonical MuJoCo material key."""
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not mat:
        return "usd_dark_hardware"
    mat_path = str(mat.GetPath())
    mat_name = mat.GetPrim().GetName()
    if mat_name in OMNI_MATERIAL_MAP:
        return OMNI_MATERIAL_MAP[mat_name]
    if "/torso_link/" in mat_path and mat_name == "Diffuse":
        return "usd_dark_hardware"
    return "usd_dark_hardware"


def _gf_mat4_to_col_np(mat: Gf.Matrix4d) -> np.ndarray:
    """Convert row-vector USD Gf.Matrix4d to column-vector 4x4 numpy matrix."""
    arr = np.array([[mat[i][j] for j in range(4)] for i in range(4)], dtype=np.float64)
    return arr.T


def _box_uv(
    verts: np.ndarray, face_verts: np.ndarray, uv_scale: float = 4.0
) -> np.ndarray:
    """Compute metric box-projected face-varying UVs (shape ``(n_tris * 3, 2)``)."""
    v0 = verts[face_verts[:, 0]]
    v1 = verts[face_verts[:, 1]]
    v2 = verts[face_verts[:, 2]]
    fn = np.abs(np.cross(v1 - v0, v2 - v0))
    dom = np.argmax(fn, axis=1)

    tri_v = verts[face_verts]
    uv = np.empty((len(face_verts), 3, 2), dtype=np.float64)
    m0 = dom == 0
    m1 = dom == 1
    m2 = dom == 2
    if np.any(m0):
        uv[m0, :, 0] = tri_v[m0, :, 1] * uv_scale
        uv[m0, :, 1] = tri_v[m0, :, 2] * uv_scale
    if np.any(m1):
        uv[m1, :, 0] = tri_v[m1, :, 0] * uv_scale
        uv[m1, :, 1] = tri_v[m1, :, 2] * uv_scale
    if np.any(m2):
        uv[m2, :, 0] = tri_v[m2, :, 0] * uv_scale
        uv[m2, :, 1] = tri_v[m2, :, 1] * uv_scale
    return uv.reshape(-1, 2)


def _weld_and_compute_crease_normals(
    verts: np.ndarray,
    tris: np.ndarray,
    crease_deg: float = 32.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weld coincident vertices and compute crease-preserving split normals.

    Returns ``(welded_verts, welded_tris, fv_normals)`` where ``fv_normals`` has shape
    ``(n_tris * 3, 3)``.
    """
    # Weld vertices quantized to 1 micrometer
    vq = np.round(verts, 6)
    _, uniq_idx, inv = np.unique(vq, axis=0, return_index=True, return_inverse=True)
    w_verts = verts[uniq_idx]
    w_tris = inv[tris]

    v0 = w_verts[w_tris[:, 0]]
    v1 = w_verts[w_tris[:, 1]]
    v2 = w_verts[w_tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = np.divide(fn, np.maximum(fn_len, 1e-12))

    # Build vertex -> incident faces adjacency using CSR-style sorted arrays
    n_tris = len(w_tris)
    flat_v = w_tris.reshape(-1)
    flat_f = np.repeat(np.arange(n_tris, dtype=np.int64), 3)
    order = np.argsort(flat_v, kind="mergesort")
    sorted_v = flat_v[order]
    sorted_f = flat_f[order]
    starts = np.searchsorted(sorted_v, np.arange(len(w_verts)), side="left")
    ends = np.searchsorted(sorted_v, np.arange(len(w_verts)), side="right")

    cos_thresh = float(np.cos(np.radians(crease_deg)))
    out = np.repeat(fn[:, None, :], 3, axis=1)

    for vi in range(len(w_verts)):
        s, e = int(starts[vi]), int(ends[vi])
        if e - s <= 1:
            continue
        inc = sorted_f[s:e]
        inc_n = fn[inc]
        # Pairwise dot matrix (k x k) for incident faces around vertex vi
        dots = inc_n @ inc_n.T
        mask = dots >= cos_thresh
        summed = mask.astype(np.float64) @ inc_n
        slen = np.linalg.norm(summed, axis=1, keepdims=True)
        valid = slen[:, 0] > 1e-12
        avg = np.where(valid[:, None], summed / np.maximum(slen, 1e-12), inc_n)
        for idx_k, fi in enumerate(inc):
            t = w_tris[fi]
            if t[0] == vi:
                out[fi, 0] = avg[idx_k]
            if t[1] == vi:
                out[fi, 1] = avg[idx_k]
            if t[2] == vi:
                out[fi, 2] = avg[idx_k]

    return w_verts, w_tris, out.reshape(-1, 3)


def _extract_mesh_triangles(
    prim: Usd.Prim,
    xform_local: np.ndarray,
    smooth_if_flat: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract transformed triangles, normals, UVs, and original face indices.

    Returns ``(verts_local, tri_vert_indices, tri_fv_normals, tri_fv_uvs, tri_orig_face_ids)``.
    """
    mesh = UsdGeom.Mesh(prim)
    pts_attr = mesh.GetPointsAttr().Get()
    fvc_attr = mesh.GetFaceVertexCountsAttr().Get()
    fvi_attr = mesh.GetFaceVertexIndicesAttr().Get()
    if not pts_attr or not fvc_attr or not fvi_attr:
        return None

    pts = np.asarray(pts_attr, dtype=np.float64)
    fvc = np.asarray(fvc_attr, dtype=np.int64)
    fvi = np.asarray(fvi_attr, dtype=np.int64)

    R = xform_local[:3, :3]
    t = xform_local[:3, 3]
    verts = pts @ R.T + t
    det = float(np.linalg.det(R))
    flip_winding = det < 0.0
    nrm_mat = np.linalg.inv(R).T

    if np.all(fvc == 3):
        n_tris = len(fvc)
        fv_slots = np.arange(n_tris * 3, dtype=np.int64).reshape(n_tris, 3)
        tris = fvi.reshape(n_tris, 3)
        tri_face_ids = np.arange(n_tris, dtype=np.int64)
    else:
        tri_list = []
        slot_list = []
        face_list = []
        cursor = 0
        for fi, cnt in enumerate(fvc):
            cnt_i = int(cnt)
            for k in range(1, cnt_i - 1):
                tri_list.append((fvi[cursor], fvi[cursor + k], fvi[cursor + k + 1]))
                slot_list.append((cursor, cursor + k, cursor + k + 1))
                face_list.append(fi)
            cursor += cnt_i
        if not tri_list:
            return None
        tris = np.asarray(tri_list, dtype=np.int64)
        fv_slots = np.asarray(slot_list, dtype=np.int64)
        tri_face_ids = np.asarray(face_list, dtype=np.int64)

    if flip_winding:
        tris = tris[:, [0, 2, 1]]
        fv_slots = fv_slots[:, [0, 2, 1]]

    # Filter out degenerate zero-area triangles
    e1 = verts[tris[:, 1]] - verts[tris[:, 0]]
    e2 = verts[tris[:, 2]] - verts[tris[:, 0]]
    area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    valid = area2 > 1e-14
    if not np.any(valid):
        return None
    tris = tris[valid]
    fv_slots = fv_slots[valid]
    tri_face_ids = tri_face_ids[valid]

    # Extract authored normals
    pvapi = UsdGeom.PrimvarsAPI(prim)
    nrm_fv: np.ndarray | None = None
    pv_n = pvapi.GetPrimvar("normals")
    if pv_n and pv_n.HasValue():
        interp = pv_n.GetInterpolation()
        vals = pv_n.ComputeFlattened()
        if vals is not None and len(vals) > 0:
            n_arr = np.asarray(vals, dtype=np.float64)
            if interp == UsdGeom.Tokens.vertex and len(n_arr) == len(pts):
                nrm_fv = n_arr[tris.reshape(-1)]
            elif interp == UsdGeom.Tokens.faceVarying and len(n_arr) == len(fvi):
                nrm_fv = n_arr[fv_slots.reshape(-1)]
            elif interp == UsdGeom.Tokens.uniform and len(n_arr) == len(fvc):
                nrm_fv = np.repeat(n_arr[tri_face_ids], 3, axis=0)

    if nrm_fv is None:
        n_attr = mesh.GetNormalsAttr().Get()
        if n_attr is not None and len(n_attr) > 0:
            n_arr = np.asarray(n_attr, dtype=np.float64)
            interp = mesh.GetNormalsInterpolation()
            if interp == UsdGeom.Tokens.vertex and len(n_arr) == len(pts):
                nrm_fv = n_arr[tris.reshape(-1)]
            elif interp == UsdGeom.Tokens.faceVarying and len(n_arr) == len(fvi):
                nrm_fv = n_arr[fv_slots.reshape(-1)]
            elif interp == UsdGeom.Tokens.uniform and len(n_arr) == len(fvc):
                nrm_fv = np.repeat(n_arr[tri_face_ids], 3, axis=0)

    # Check if authored normals are 100% flat-faceted STL normals; if so, weld & compute 32 deg crease normals
    is_flat_stl = False
    if nrm_fv is not None and smooth_if_flat and len(tris) > 16:
        n3 = nrm_fv.reshape(-1, 3, 3)
        diff = np.max(np.abs(n3[:, 0] - n3[:, 1]), axis=1) + np.max(
            np.abs(n3[:, 0] - n3[:, 2]), axis=1
        )
        if float(np.mean(diff < 1e-4)) > 0.99:
            is_flat_stl = True

    # Extract authored UVs (primvars:st) before any vertex welding
    uv_fv: np.ndarray | None = None
    pv_st = pvapi.GetPrimvar("st")
    if pv_st and pv_st.HasValue():
        interp = pv_st.GetInterpolation()
        vals = pv_st.ComputeFlattened()
        if vals is not None and len(vals) > 0:
            st_arr = np.asarray(vals, dtype=np.float64)
            if interp == UsdGeom.Tokens.faceVarying and len(st_arr) == len(fvi):
                uv_fv = st_arr[fv_slots.reshape(-1)]
            elif interp == UsdGeom.Tokens.vertex and len(st_arr) == len(pts):
                uv_fv = st_arr[tris.reshape(-1)]

    if nrm_fv is None or is_flat_stl:
        verts, tris, nrm_fv = _weld_and_compute_crease_normals(
            verts, tris, crease_deg=32.0
        )
    else:
        nrm_fv = nrm_fv @ nrm_mat.T
        nlen = np.linalg.norm(nrm_fv, axis=1, keepdims=True)
        bad = (nlen[:, 0] < 1e-9) | ~np.isfinite(nlen[:, 0])
        nrm_fv = np.divide(nrm_fv, np.maximum(nlen, 1e-12))
        if np.any(bad):
            tri_fn = np.cross(
                verts[tris[:, 1]] - verts[tris[:, 0]],
                verts[tris[:, 2]] - verts[tris[:, 0]],
            )
            tri_fn /= np.maximum(np.linalg.norm(tri_fn, axis=1, keepdims=True), 1e-12)
            nrm_fv[bad] = np.repeat(tri_fn, 3, axis=0)[bad]

    if uv_fv is None or not np.all(np.isfinite(uv_fv)):
        uv_fv = _box_uv(verts, tris, uv_scale=4.0)

    return verts, tris, nrm_fv, uv_fv, tri_face_ids


def _slice_extracted(
    verts: np.ndarray,
    tris: np.ndarray,
    nrm_fv: np.ndarray,
    uv_fv: np.ndarray,
    tri_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Compact vertices/normals/UVs for a boolean triangle subset mask."""
    idx = np.nonzero(tri_mask)[0]
    if len(idx) == 0:
        return None
    sub_tris = tris[idx]
    uniq_v, inv_v = np.unique(sub_tris, return_inverse=True)
    sub_verts = verts[uniq_v]
    remapped_tris = inv_v.reshape(-1, 3)
    sub_nrm = nrm_fv.reshape(-1, 3, 3)[idx].reshape(-1, 3)
    sub_uv = uv_fv.reshape(-1, 3, 2)[idx].reshape(-1, 2)
    return sub_verts, remapped_tris, sub_nrm, sub_uv


def _write_merged_obj(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path,
) -> tuple[int, int]:
    """Write merged mesh parts with deduplicated normals/UVs to Wavefront OBJ."""
    all_v: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    all_nrm: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []

    v_off = 0
    for verts, tris, nrm_fv, uv_fv in parts:
        all_v.append(verts)
        all_tris.append(tris + v_off)
        all_nrm.append(nrm_fv)
        all_uv.append(uv_fv)
        v_off += len(verts)

    verts_cat = np.vstack(all_v)
    tris_cat = np.vstack(all_tris)
    nrm_cat = np.vstack(all_nrm)
    uv_cat = np.vstack(all_uv)

    nrm_q = np.round(nrm_cat, 4)
    uniq_n, n_inv = np.unique(nrm_q, axis=0, return_inverse=True)
    uv_q = np.round(uv_cat, 4)
    uniq_uv, uv_inv = np.unique(uv_q, axis=0, return_inverse=True)

    n_tri = len(tris_cat)
    n_idx = n_inv.reshape(n_tri, 3) + 1
    uv_idx = uv_inv.reshape(n_tri, 3) + 1
    v_idx = tris_cat + 1

    lines = [
        f"# {out_path.name} ({len(verts_cat)} verts, {n_tri} tris, "
        f"{len(uniq_n)} normals, {len(uniq_uv)} uvs)"
    ]
    lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts_cat)
    lines.extend(f"vt {u:.4f} {v:.4f}" for u, v in uniq_uv)
    lines.extend(f"vn {x:.4f} {y:.4f} {z:.4f}" for x, y, z in uniq_n)
    lines.extend(
        f"f {va}/{ta}/{na} {vb}/{tb}/{nb} {vc}/{tc}/{nc}"
        for (va, vb, vc), (ta, tb, tc), (na, nb, nc) in zip(v_idx, uv_idx, n_idx)
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(verts_cat), n_tri


def _extract_photo_materials(
    stage: Usd.Stage, root: Usd.Prim
) -> dict[str, dict[str, object]]:
    """Read UsdPreviewSurface PBR parameters from ``PhotoMaterials``."""
    out: dict[str, dict[str, object]] = {}
    pm_scope = root.GetPrimAtPath("PhotoMaterials")
    if not pm_scope:
        return out
    for mat_prim in pm_scope.GetChildren():
        if mat_prim.GetTypeName() != "Material":
            continue
        mname = f"photo_{mat_prim.GetName()}"
        rgb_lin = (0.5, 0.5, 0.5)
        metallic = 0.0
        roughness = 0.5
        for sh in mat_prim.GetChildren():
            if sh.GetTypeName() != "Shader":
                continue
            dc = sh.GetAttribute("inputs:diffuseColor")
            if dc and dc.Get() is not None:
                v = dc.Get()
                rgb_lin = (float(v[0]), float(v[1]), float(v[2]))
            mt = sh.GetAttribute("inputs:metallic")
            if mt and mt.Get() is not None:
                metallic = float(mt.Get())
            rg = sh.GetAttribute("inputs:roughness")
            if rg and rg.Get() is not None:
                roughness = float(rg.Get())
        srgb = [_linear_to_srgb(c) for c in rgb_lin]
        out[mname] = {
            "srgb": [round(c, 4) for c in srgb],
            "linear": [round(c, 5) for c in rgb_lin],
            "metallic": round(metallic, 4),
            "roughness": round(roughness, 4),
        }
    return out


def _extract_geometry_subset_layout(
    stage: Usd.Stage,
    root: Usd.Prim,
    mjcf_poses: dict[str, np.ndarray],
    out_dir: Path,
) -> dict[str, object]:
    """Extract hierarchical ``/cruzr_s2_v1/Geometry`` USD with ``GeomSubset`` material splits."""
    xc = UsdGeom.XformCache()
    photo_mats = _extract_photo_materials(stage, root)
    geom_root = root.GetPrimAtPath("Geometry")

    # Group extracted mesh slices by (mjcf_body_name, material_name)
    link_groups: dict[
        str, dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]
    ] = defaultdict(lambda: defaultdict(list))

    for p in Usd.PrimRange(geom_root, Usd.TraverseInstanceProxies()):
        if p.GetTypeName() != "Mesh":
            continue
        if UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.inherited:
            continue
        if UsdGeom.Imageable(p).ComputePurpose() == UsdGeom.Tokens.guide:
            continue

        # Find closest ancestor whose name matches a target MJCF body
        owner_prim = None
        anc = p.GetParent()
        while anc and anc != geom_root:
            if mjcf_poses and anc.GetName() in mjcf_poses:
                owner_prim = anc
                break
            if not mjcf_poses and anc.GetName().endswith("_link"):
                owner_prim = anc
                break
            anc = anc.GetParent()
        if owner_prim is None:
            continue

        lname = owner_prim.GetName()
        if lname in mjcf_poses:
            T_target_inv = np.linalg.inv(mjcf_poses[lname])
        else:
            T_target_inv = np.linalg.inv(
                _gf_mat4_to_col_np(xc.GetLocalToWorldTransform(owner_prim))
            )

        T_mesh = _gf_mat4_to_col_np(xc.GetLocalToWorldTransform(p))
        M_local = T_target_inv @ T_mesh
        extracted = _extract_mesh_triangles(p, M_local, smooth_if_flat=True)
        if extracted is None:
            continue
        verts, tris, nrm_fv, uv_fv, tri_face_ids = extracted

        # Split triangles by GeomSubset material bindings if present
        subsets = UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(p))
        if subsets:
            assigned = np.zeros(len(tris), dtype=bool)
            for s in subsets:
                sm, _ = UsdShade.MaterialBindingAPI(s.GetPrim()).ComputeBoundMaterial()
                mkey = (
                    f"photo_{sm.GetPrim().GetName()}"
                    if sm
                    else f"photo_{s.GetPrim().GetName()}"
                )
                f_idx = np.asarray(s.GetIndicesAttr().Get() or [], dtype=np.int64)
                if len(f_idx) == 0:
                    continue
                mask = np.isin(tri_face_ids, f_idx) & ~assigned
                sliced = _slice_extracted(verts, tris, nrm_fv, uv_fv, mask)
                if sliced is not None:
                    link_groups[lname][mkey].append(sliced)
                    assigned |= mask
            # Any unassigned faces fall back to the parent mesh material
            if not np.all(assigned):
                pm, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
                mkey = f"photo_{pm.GetPrim().GetName()}" if pm else "photo_silver_shell"
                sliced = _slice_extracted(verts, tris, nrm_fv, uv_fv, ~assigned)
                if sliced is not None:
                    link_groups[lname][mkey].append(sliced)
        else:
            pm, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
            mkey = f"photo_{pm.GetPrim().GetName()}" if pm else "photo_silver_shell"
            link_groups[lname][mkey].append((verts, tris, nrm_fv, uv_fv))

    links_manifest: dict[str, list[dict[str, str]]] = {}
    total_meshes = 0
    total_tris = 0
    for lname in sorted(link_groups.keys()):
        entries: list[dict[str, str]] = []
        for mkey in sorted(link_groups[lname].keys()):
            stem = f"{lname}__{mkey}"
            obj_path = out_dir / f"{stem}.obj"
            _, n_tri = _write_merged_obj(link_groups[lname][mkey], obj_path)
            entries.append(
                {"mesh": stem, "file": f"usd_meshes/{stem}.obj", "material": mkey}
            )
            total_meshes += 1
            total_tris += n_tri
        links_manifest[lname] = entries

    print(
        f"[usd-extract] exported {total_meshes} PhotoMaterials OBJ meshes "
        f"({total_tris:,} tris) for {len(links_manifest)} links -> {out_dir}"
    )
    return {"mode": "photo_materials", "materials": photo_mats, "links": links_manifest}


def _extract_omni_cad_layout(
    stage: Usd.Stage,
    root: Usd.Prim,
    mjcf_poses: dict[str, np.ndarray],
    out_dir: Path,
) -> dict[str, object]:
    """Extract flat ``/cruzr_s2_v1/<link>`` CAD assembly USD with OmniPBR materials."""
    xc = UsdGeom.XformCache()
    links_manifest: dict[str, list[dict[str, str]]] = {}
    total_meshes = 0
    total_tris = 0

    for link in root.GetChildren():
        lname = link.GetName()
        if lname in SKIP_TOP_LEVEL:
            continue

        cad_meshes: list[Usd.Prim] = []
        vis_stl_meshes: list[Usd.Prim] = []
        for p in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
            if p.GetTypeName() != "Mesh":
                continue
            p_str = str(p.GetPath())
            if (
                "/collisions" in p_str
                or "/collisions_new" in p_str
                or "RPLidar_mesh" in p_str
            ):
                continue
            if UsdGeom.Imageable(p).ComputeVisibility() != UsdGeom.Tokens.inherited:
                continue
            if UsdGeom.Imageable(p).ComputePurpose() == UsdGeom.Tokens.guide:
                continue
            if "/visuals" in p_str:
                vis_stl_meshes.append(p)
            else:
                cad_meshes.append(p)

        chosen = cad_meshes if cad_meshes else vis_stl_meshes
        if not chosen:
            links_manifest[lname] = []
            continue

        if lname in mjcf_poses:
            T_target_inv = np.linalg.inv(mjcf_poses[lname])
        else:
            T_target_inv = np.linalg.inv(
                _gf_mat4_to_col_np(xc.GetLocalToWorldTransform(link))
            )

        grouped: dict[
            str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        ] = defaultdict(list)
        for mp in chosen:
            T_mesh = _gf_mat4_to_col_np(xc.GetLocalToWorldTransform(mp))
            M_local = T_target_inv @ T_mesh
            extracted = _extract_mesh_triangles(mp, M_local, smooth_if_flat=True)
            if extracted is None:
                continue
            verts, tris, nrm_fv, uv_fv, _ = extracted
            grouped[_omni_material_key(mp)].append((verts, tris, nrm_fv, uv_fv))

        # Torso honeycomb vent backing fix: reassign white usd_shell faces lying behind/coplanar
        # with the perforated usd_matte_black side grilles to usd_dark_hardware to eliminate
        # white-through-grille salt-and-pepper moire aliasing.
        if (
            lname == "torso_link"
            and "usd_shell" in grouped
            and "usd_matte_black" in grouped
        ):
            blk_centers = np.vstack(
                [v[t].mean(axis=1) for v, t, _, _ in grouped["usd_matte_black"]]
            )
            cell = 0.004  # 4 mm (x, z) spatial grid per Y-side
            # Map (side_sign, ix, iz) -> max |y| of matte_black grille
            max_abs_y: dict[tuple[int, int, int], float] = {}
            for cx, cy, cz in blk_centers:
                sgn = 1 if cy >= 0.0 else -1
                ix = int(np.floor(cx / cell))
                iz = int(np.floor(cz / cell))
                ay = abs(float(cy))
                for dx in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        key = (sgn, ix + dx, iz + dz)
                        if ay > max_abs_y.get(key, -1.0):
                            max_abs_y[key] = ay

            new_shell: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            dark_backing: list[
                tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            ] = []
            reassigned_tris = 0
            for verts, tris, nrm_fv, uv_fv in grouped["usd_shell"]:
                tri_c = verts[tris].mean(axis=1)
                behind_mask = np.zeros(len(tris), dtype=bool)
                for ti, (cx, cy, cz) in enumerate(tri_c):
                    ay = abs(float(cy))
                    if ay < 0.075:
                        continue
                    sgn = 1 if cy >= 0.0 else -1
                    key = (sgn, int(np.floor(cx / cell)), int(np.floor(cz / cell)))
                    blk_y = max_abs_y.get(key, -1.0)
                    if blk_y >= ay - 0.0015:
                        behind_mask[ti] = True
                if np.any(behind_mask):
                    reassigned_tris += int(np.sum(behind_mask))
                    kept = _slice_extracted(verts, tris, nrm_fv, uv_fv, ~behind_mask)
                    dark = _slice_extracted(verts, tris, nrm_fv, uv_fv, behind_mask)
                    if kept is not None:
                        new_shell.append(kept)
                    if dark is not None:
                        dark_backing.append(dark)
                else:
                    new_shell.append((verts, tris, nrm_fv, uv_fv))
            if reassigned_tris > 0:
                grouped["usd_shell"] = new_shell
                grouped["usd_dark_hardware"].extend(dark_backing)
                print(
                    f"[usd-extract] torso_link: darkened {reassigned_tris:,} inner vent-backing tris"
                )

        entries: list[dict[str, str]] = []
        for mkey in sorted(grouped.keys()):
            stem = f"{lname}__{mkey}"
            obj_path = out_dir / f"{stem}.obj"
            _, n_tri = _write_merged_obj(grouped[mkey], obj_path)
            entries.append(
                {"mesh": stem, "file": f"usd_meshes/{stem}.obj", "material": mkey}
            )
            total_meshes += 1
            total_tris += n_tri
        links_manifest[lname] = entries

    print(
        f"[usd-extract] exported {total_meshes} OmniPBR OBJ meshes "
        f"({total_tris:,} tris) for {len(links_manifest)} links -> {out_dir}"
    )
    return {"mode": "omni_pbr", "materials": {}, "links": links_manifest}


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd", required=True, help="Path to .usd file")
    ap.add_argument(
        "--out", required=True, help="Output directory for extracted USD OBJ meshes"
    )
    ap.add_argument(
        "--mjcf-poses",
        default="",
        help="Optional JSON mapping body_name -> 4x4 world matrix",
    )
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.obj"):
        old.unlink()

    mjcf_poses: dict[str, np.ndarray] = {}
    if args.mjcf_poses and Path(args.mjcf_poses).exists():
        raw_poses = json.loads(Path(args.mjcf_poses).read_text(encoding="utf-8"))
        mjcf_poses = {k: np.asarray(v, dtype=np.float64) for k, v in raw_poses.items()}

    stage = Usd.Stage.Open(str(args.usd))
    root = stage.GetDefaultPrim()
    if not root:
        root = stage.GetPrimAtPath("/cruzr_s2_v1")
    if not root:
        raise RuntimeError(f"Default prim /cruzr_s2_v1 not found in {args.usd}")

    if root.GetPrimAtPath("Geometry").IsValid():
        manifest = _extract_geometry_subset_layout(stage, root, mjcf_poses, out_dir)
    else:
        manifest = _extract_omni_cad_layout(stage, root, mjcf_poses, out_dir)

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    main(argv)
