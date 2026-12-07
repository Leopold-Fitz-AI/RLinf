# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Build a high-fidelity MuJoCo MJCF model for the UBTECH Cruzr S2 + PGC gripper.

Combines:
  1. Exact kinematic tree, inertias, collision hulls, and serrated PGC parallel
     grippers from ``feibian/urdf/cruzr_s2_description_gripper.zip``.
  2. Official multi-part CAD visual assemblies, authored split normals
     (``primvars:normals``), UVs (``primvars:st``), and PBR texture maps from
     ``feibian/usd/Collected_cruzr_s2_v1.zip`` (``cruzr_s2_v1.usd``) via
     ``extract_usd_robot.py``.
  3. Crease-preserving angle-split normals (32 deg) for the URDF PGC gripper
     and serrated aluminum jaws so flat machined faces stay crisp in both
     Classic OpenGL and MuJoCo 4.1 Filament PBR.
  4. Wide-opening (56 mm) high-friction serrated parallel jaws, ``head_cam``,
     symmetrical ``L/R_wrist_cam``, and 6-axis ``<force>``/``<torque>`` sensors.

Usage::

    .venv-sim/bin/python feibian/tank_deflash/build_robot_mjcf.py \
        --urdf feibian/urdf/cruzr_s2_description_gripper.zip \
        --usd feibian/usd/Collected_cruzr_s2_v1.zip \
        --out feibian/tank_deflash/assets/robot
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

PKG = "cruzr_s2_description_gripper"
DEFAULT_BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"

COLLISION_LINKS = {
    "lifter_base_link",
    "lifter_pitch_1_link",
    "lifter_pitch_2_link",
    "lifter_pitch_3_link",
    "waist_yaw_link",
    "torso_link",
    "head_yaw_link",
    "head_pitch_link",
    "R_shoulder_pitch_link",
    "R_shoulder_roll_link",
    "R_shoulder_yaw_link",
    "R_elbow_roll_link",
    "R_elbow_yaw_link",
    "R_wrist_pitch_link",
    "R_wrist_roll_link",
    "R_sixforce_link",
    "R_pgc_base_link",
    "R_finger1_link",
    "R_finger2_link",
    "L_shoulder_pitch_link",
    "L_shoulder_roll_link",
    "L_shoulder_yaw_link",
    "L_elbow_roll_link",
    "L_elbow_yaw_link",
    "L_wrist_pitch_link",
    "L_wrist_roll_link",
    "L_sixforce_link",
    "L_pgc_base_link",
    "L_finger1_link",
    "L_finger2_link",
}

FROZEN_JOINTS = {
    "driven_wheel_left_front_yaw_joint",
    "driven_wheel_left_front_roll_left_joint",
    "driven_wheel_left_front_roll_right_joint",
    "driven_wheel_left_rear_yaw_joint",
    "driven_wheel_left_rear_roll_left_joint",
    "driven_wheel_left_rear_roll_right_joint",
    "driven_wheel_right_front_yaw_joint",
    "driven_wheel_right_front_roll_left_joint",
    "driven_wheel_right_front_roll_right_joint",
    "driven_wheel_right_rear_yaw_joint",
    "driven_wheel_right_rear_roll_left_joint",
    "driven_wheel_right_rear_roll_right_joint",
    "driving_wheel_left_joint",
    "driving_wheel_right_joint",
    "protection_left_front_joint",
    "protection_left_rear_joint",
    "protection_right_front_joint",
    "protection_right_rear_joint",
}

ARM_JOINTS = [
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_roll_joint",
    "elbow_yaw_joint",
    "wrist_pitch_joint",
    "wrist_roll_joint",
]
LIFTER_JOINTS = ["lifter_pitch_1_joint", "lifter_pitch_2_joint", "lifter_pitch_3_joint"]

# Exact official Cruzr S2 URDF joint limits & torque limits (matches 75 N single-arm max load!)
ARM_LIMITS = {
    "shoulder_pitch_joint": ((-2.8623, 2.8623), 80.0),
    "shoulder_roll_joint": ((-1.885, 0.1222), 80.0),
    "shoulder_yaw_joint": ((-2.9322, 2.9322), 45.0),
    "elbow_roll_joint": ((-2.6529, 0.0349), 45.0),
    "elbow_yaw_joint": ((-2.9322, 2.9322), 20.0),
    "wrist_pitch_joint": ((-1.658, 1.658), 20.0),
    "wrist_roll_joint": ((-2.0245, 2.0245), 20.0),
}


def _fallback_material_for_link(link_name: str) -> str:
    """Material for links whose visual geometry comes from URDF (PGC grippers)."""
    if link_name in {
        "L_pgc_base_link",
        "R_pgc_base_link",
        "L_finger1_link",
        "L_finger2_link",
        "R_finger1_link",
        "R_finger2_link",
    }:
        return "usd_cnc_gripper"
    return "usd_iron"


def _load_binary_stl(path: Path) -> trimesh.Trimesh:
    """Read a binary STL regardless of its non-ASCII 80-byte header."""
    raw = np.fromfile(path, dtype=np.uint8)
    n = int(np.frombuffer(raw[80:84].tobytes(), dtype=np.uint32)[0])
    if 84 + n * 50 != raw.size:
        raise ValueError(
            f"{path} is not a plain binary STL ({raw.size} vs {84 + n * 50} bytes)"
        )
    rec = np.frombuffer(
        raw[84:].tobytes(),
        dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]),
    )
    tri = rec["v"].astype(np.float64)
    return trimesh.Trimesh(
        vertices=tri.reshape(-1, 3), faces=np.arange(n * 3).reshape(-1, 3), process=True
    )


def _export_obj_with_crease_normals(
    mesh: trimesh.Trimesh,
    path: Path,
    uv_scale: float = 4.0,
    crease_deg: float = 32.0,
) -> None:
    """Export Wavefront OBJ with crease-preserving split normals and metric box UVs."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    fnorms = np.asarray(mesh.face_normals, dtype=np.float64)
    dominant = np.argmax(np.abs(fnorms), axis=1)

    cos_thresh = float(np.cos(np.radians(crease_deg)))
    vert_faces: dict[int, list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces):
        vert_faces[int(a)].append(fi)
        vert_faces[int(b)].append(fi)
        vert_faces[int(c)].append(fi)

    corner_n = np.repeat(fnorms[:, None, :], 3, axis=1)
    for fi, (a, b, c) in enumerate(faces):
        fni = fnorms[fi]
        for ci, vi in enumerate((int(a), int(b), int(c))):
            inc = vert_faces[vi]
            if len(inc) <= 1:
                continue
            inc_n = fnorms[inc]
            keep = (inc_n @ fni) >= cos_thresh
            if np.any(keep):
                avg = inc_n[keep].sum(axis=0)
                norm = float(np.linalg.norm(avg))
                if norm > 1e-12:
                    corner_n[fi, ci] = avg / norm

    n_q = np.round(corner_n.reshape(-1, 3), 4)
    uniq_n, n_inv = np.unique(n_q, axis=0, return_inverse=True)
    n_idx = n_inv.reshape(len(faces), 3) + 1

    n_v = len(verts)
    lines = [
        f"# {path.name} ({n_v} verts, {len(faces)} faces, {len(uniq_n)} split normals)"
    ]
    lines.extend(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in verts)
    lines.extend(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}" for n in uniq_n)
    lines.extend(f"vt {v[1] * uv_scale:.5f} {v[2] * uv_scale:.5f}" for v in verts)
    lines.extend(f"vt {v[0] * uv_scale:.5f} {v[2] * uv_scale:.5f}" for v in verts)
    lines.extend(f"vt {v[0] * uv_scale:.5f} {v[1] * uv_scale:.5f}" for v in verts)
    for fi, ((a, b, c), (na, nb, nc)) in enumerate(zip(faces, n_idx)):
        off = int(dominant[fi]) * n_v
        va, vb, vc = int(a) + 1, int(b) + 1, int(c) + 1
        lines.append(
            f"f {va}/{va + off}/{na} {vb}/{vb + off}/{nb} {vc}/{vc + off}/{nc}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _extract_urdf_pkg(pkg: Path, workdir: Path) -> Path:
    pkg = Path(pkg)
    if pkg.is_dir():
        return pkg
    with zipfile.ZipFile(pkg) as zf:
        zf.extractall(workdir)
    roots = list(workdir.glob(f"{PKG}*"))
    if not roots:
        raise FileNotFoundError(f"{pkg} does not contain {PKG}")
    return roots[0]


def _resolve_usd_file(usd_arg: Path, workdir: Path) -> Path:
    """Resolve the target ``.usd`` file from a file, directory, or zip archive."""
    usd_arg = Path(usd_arg)
    if usd_arg.is_file() and usd_arg.suffix.lower() in {".usd", ".usda", ".usdc"}:
        return usd_arg
    if usd_arg.is_dir():
        if (usd_arg / "cruzr_s2_v1.usd").exists():
            return usd_arg / "cruzr_s2_v1.usd"
        found = sorted(p for p in usd_arg.rglob("*.usd") if not p.name.startswith("._"))
        if found:
            return found[0]
        raise FileNotFoundError(f"No .usd file found under {usd_arg}")
    if usd_arg.is_file() and usd_arg.suffix.lower() == ".zip":
        extracted = (
            usd_arg.parent / "_extracted" / "Collected_cruzr_s2_v1" / "cruzr_s2_v1.usd"
        )
        if extracted.exists():
            return extracted
        with zipfile.ZipFile(usd_arg) as zf:
            zf.extractall(workdir)
        found = sorted(p for p in workdir.rglob("*.usd") if not p.name.startswith("._"))
        if not found:
            raise FileNotFoundError(f"No .usd file found inside {usd_arg}")
        return found[0]
    raise FileNotFoundError(f"USD source not found: {usd_arg}")


def _resize_rgb(path: Path, size: int = 1024) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if im.size != (size, size):
        im = im.resize((size, size), resample=Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.float64)


def _save_rgb(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8), mode="RGB").save(
        path
    )


def _damp_normal(nrm_rgb: np.ndarray, strength: float) -> np.ndarray:
    """Scale tangent-space normal map perturbation while keeping unit-length normal."""
    xy = (nrm_rgb[..., :2] / 255.0 * 2.0 - 1.0) * strength
    z = np.sqrt(np.clip(1.0 - xy[..., 0] ** 2 - xy[..., 1] ** 2, 0.01, 1.0))
    out = np.empty_like(nrm_rgb)
    out[..., 0] = (xy[..., 0] * 0.5 + 0.5) * 255.0
    out[..., 1] = (xy[..., 1] * 0.5 + 0.5) * 255.0
    out[..., 2] = (z * 0.5 + 0.5) * 255.0
    return out


def _bake_usd_textures(usd_root: Path, tex_out: Path, size: int = 1024) -> None:
    """Bake calibrated 1024px RGB PBR maps from the USD package's SubUSDs/textures."""
    src = usd_root / "SubUSDs" / "textures"
    tex_out.mkdir(parents=True, exist_ok=True)

    # 1. usd_shell (Steel_Blued in USD, diffuse_color_constant=0.919, roughness=0.52):
    #    Sleek satin pearl-silver/titanium-white composite shell with subtle Steel_Blued normal micro-grain.
    sb_col = _resize_rgb(src / "Steel_Blued_BaseColor.png", size)
    sb_var = sb_col.mean(axis=-1, keepdims=True)
    sb_var = (sb_var - sb_var.mean()) * 0.35
    shell_rgb = np.stack(
        [
            222.0 + sb_var[..., 0],
            226.0 + sb_var[..., 0],
            231.0 + sb_var[..., 0],
        ],
        axis=-1,
    )
    _save_rgb(tex_out / "usd_shell_albedo.png", shell_rgb)
    sb_n = _damp_normal(_resize_rgb(src / "Steel_Blued_N.png", size), strength=0.30)
    _save_rgb(tex_out / "usd_shell_normal.png", sb_n)
    sb_orm = _resize_rgb(src / "Steel_Blued_ORM.png", size)
    r_var = (sb_orm[..., 1] - sb_orm[..., 1].mean()) * 0.25
    shell_orm = np.stack(
        [
            np.full((size, size), 255.0),  # Occlusion = 1.0
            np.clip(
                98.0 + r_var, 80.0, 122.0
            ),  # Satin metallic composite roughness ~0.38
            np.full(
                (size, size), 82.0
            ),  # Crisp satin metallic sheen ~0.32 under neutral studio IBL
        ],
        axis=-1,
    )
    _save_rgb(tex_out / "usd_shell_orm.png", shell_orm)

    # 2. usd_iron (Iron in USD, metallic_constant=0.49): dark gunmetal structural alloy.
    iron_col = _resize_rgb(src / "Iron_BaseColor.png", size)
    iron_rgb = np.clip(iron_col * 1.18, 42.0, 110.0)
    _save_rgb(tex_out / "usd_iron_albedo.png", iron_rgb)
    iron_n = _damp_normal(_resize_rgb(src / "Iron_N.png", size), strength=0.45)
    _save_rgb(tex_out / "usd_iron_normal.png", iron_n)
    iron_orm = _resize_rgb(src / "Iron_ORM.png", size)
    iron_r = np.clip(
        112.0 + (iron_orm[..., 1] - iron_orm[..., 1].mean()) * 0.40, 88.0, 148.0
    )
    iron_out_orm = np.stack(
        [
            iron_orm[..., 0],  # USD AO
            iron_r,  # Satin-brushed iron roughness ~0.44
            np.full((size, size), 125.0),  # USD metallic_constant = 0.49
        ],
        axis=-1,
    )
    _save_rgb(tex_out / "usd_iron_orm.png", iron_out_orm)

    # 3. usd_matte_black (Paint_Matte in USD, diffuse_tint=0.022): deep matte charcoal panels & vents.
    pm_col = _resize_rgb(src / "Paint_Matte_Finish_BaseColor_1.png", size)
    pm_var = (pm_col.mean(axis=-1) - pm_col.mean()) * 0.15
    matte_blk = np.stack(
        [32.0 + pm_var, 34.0 + pm_var, 38.0 + pm_var],
        axis=-1,
    )
    _save_rgb(tex_out / "usd_matte_black_albedo.png", matte_blk)
    pm_n = _damp_normal(
        _resize_rgb(src / "Paint_Matte_Finish_N_1.png", size), strength=0.15
    )
    _save_rgb(tex_out / "usd_matte_black_normal.png", pm_n)
    matte_blk_orm = np.stack(
        [
            np.full((size, size), 255.0),
            np.full(
                (size, size), 218.0
            ),  # Deep matte roughness ~0.85 (prevents honeycomb glare speckles)
            np.full((size, size), 0.0),  # Non-metallic = 0.0
        ],
        axis=-1,
    )
    _save_rgb(tex_out / "usd_matte_black_orm.png", matte_blk_orm)

    # 4. usd_matte_grey (Paint_Matte_Finish in USD, diffuse_tint=0.112): head temple accents.
    pg_col = _resize_rgb(src / "Paint_Matte_Finish_BaseColor.png", size)
    pg_var = (pg_col.mean(axis=-1) - pg_col.mean()) * 0.25
    matte_grey = np.stack(
        [92.0 + pg_var, 96.0 + pg_var, 102.0 + pg_var],
        axis=-1,
    )
    _save_rgb(tex_out / "usd_matte_grey_albedo.png", matte_grey)
    pg_n = _damp_normal(
        _resize_rgb(src / "Paint_Matte_Finish_N.png", size), strength=0.30
    )
    _save_rgb(tex_out / "usd_matte_grey_normal.png", pg_n)
    matte_grey_orm = np.stack(
        [
            np.full((size, size), 255.0),
            np.full((size, size), 198.0),  # Matte roughness ~0.78
            np.full((size, size), 6.0),  # Non-metallic ~0.02
        ],
        axis=-1,
    )
    _save_rgb(tex_out / "usd_matte_grey_orm.png", matte_grey_orm)

    # 5. usd_cnc_gripper: crisp brushed CNC silver aluminum for PGC gripper & serrated fingers.
    sil_col = _resize_rgb(src / "Silver_BaseColor.png", size)
    sil_var = (sil_col.mean(axis=-1) - sil_col.mean()) * 0.4
    cnc_rgb = np.stack(
        [206.0 + sil_var, 211.0 + sil_var, 217.0 + sil_var],
        axis=-1,
    )
    _save_rgb(tex_out / "usd_cnc_gripper_albedo.png", cnc_rgb)
    cnc_n = _damp_normal(_resize_rgb(src / "Silver_N.png", size), strength=0.30)
    _save_rgb(tex_out / "usd_cnc_gripper_normal.png", cnc_n)
    cnc_orm = np.stack(
        [
            np.full((size, size), 255.0),
            np.full((size, size), 88.0),  # Brushed aluminum roughness ~0.34
            np.full(
                (size, size), 122.0
            ),  # Crisp CNC metallic ~0.48 under neutral studio IBL
        ],
        axis=-1,
    )
    _save_rgb(tex_out / "usd_cnc_gripper_orm.png", cnc_orm)


def _convert_urdf_meshes(src_dir: Path, dst_dir: Path) -> None:
    """Convert URDF STLs into crisp crease-split visual OBJs + exact convex-hull collision OBJs."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for stl in sorted(src_dir.glob("*.STL")):
        if stl.name.startswith("._"):
            continue
        mesh = _load_binary_stl(stl)
        stem = stl.stem
        _export_obj_with_crease_normals(
            mesh, dst_dir / f"{stem}.obj", uv_scale=4.0, crease_deg=32.0
        )
        mesh.convex_hull.export(dst_dir / f"{stem}_hull.obj")


def _mujoco_block(robot: ET.Element) -> None:
    et = robot.find("mujoco")
    if et is None:
        et = ET.SubElement(robot, "mujoco")
    for child in list(et):
        et.remove(child)
    ET.SubElement(
        et,
        "compiler",
        {
            "meshdir": "meshes",
            "balanceinertia": "true",
            "discardvisual": "false",
            "strippath": "true",
            "autolimits": "true",
            "fusestatic": "false",
        },
    )


def _quat_from_look_at(
    pos: np.ndarray, target: np.ndarray, up=(0.0, 1.0, 0.0)
) -> tuple[float, float, float, float]:
    """Camera quaternion (MuJoCo convention: -z forward, +y up) in a local frame."""
    z = pos - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    mat = np.eye(4)
    mat[:3, 0], mat[:3, 1], mat[:3, 2] = x, y, z
    q = trimesh.transformations.quaternion_from_matrix(mat)
    return tuple(float(v) for v in q)


def _export_mjcf_poses(model, out_json: Path) -> None:
    """Write every MJCF body's zero-qpos 4x4 world matrix for exact USD alignment."""
    import mujoco

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    poses: dict[str, list[list[float]]] = {}
    for bi in range(1, model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bi)
        T = np.eye(4)
        T[:3, :3] = data.xmat[bi].reshape(3, 3)
        T[:3, 3] = data.xpos[bi]
        poses[bname] = T.tolist()
    out_json.write_text(json.dumps(poses, indent=2), encoding="utf-8")


def _run_usd_extractor(
    usd_file: Path,
    usd_meshes_out: Path,
    mjcf_poses_json: Path,
    blender_bin: str,
) -> dict[str, object]:
    """Invoke ``extract_usd_robot.py`` via Blender to produce per-link USD visual OBJs."""
    script = Path(__file__).resolve().parent / "extract_usd_robot.py"
    cmd = [
        blender_bin,
        "--background",
        "--python",
        str(script),
        "--",
        "--usd",
        str(usd_file),
        "--out",
        str(usd_meshes_out),
        "--mjcf-poses",
        str(mjcf_poses_json),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    for line in res.stdout.splitlines():
        if line.startswith("[usd-extract]"):
            print(line)
    if res.returncode != 0:
        raise RuntimeError(
            f"USD extraction failed (exit {res.returncode}):\n{res.stderr}\n{res.stdout}"
        )
    return json.loads((usd_meshes_out / "manifest.json").read_text(encoding="utf-8"))


def _add_photo_materials(
    asset: ET.Element, photo_mats: dict[str, dict[str, object]]
) -> None:
    """Register exact UsdPreviewSurface ``PhotoMaterials`` extracted from the colored USD."""
    for name, spec in sorted(photo_mats.items()):
        r, g, b = spec["srgb"]
        rough = float(spec["roughness"])
        metal = float(spec["metallic"])
        # Derive Classic OpenGL specular/shininess from PBR roughness & metallic
        classic_spec = round(
            max(0.08, min(0.92, (1.0 - rough) * (0.45 + 0.50 * metal))), 3
        )
        classic_shin = round(max(0.10, min(0.95, 1.0 - rough * 0.85)), 3)
        ET.SubElement(
            asset,
            "material",
            {
                "name": name,
                "rgba": f"{r:.4f} {g:.4f} {b:.4f} 1",
                "specular": f"{classic_spec}",
                "shininess": f"{classic_shin}",
                "roughness": f"{rough:.4f}",
                "metallic": f"{metal:.4f}",
            },
        )


def _add_pbr_materials(asset: ET.Element) -> None:
    """Register USD-calibrated multi-layer PBR textures and materials (Filament + Classic)."""
    pbr_specs = [
        ("usd_shell", "0.94 0.96 0.98 1", "0.42", "0.52"),
        ("usd_iron", "0.96 0.96 0.98 1", "0.38", "0.45"),
        ("usd_matte_black", "0.95 0.95 0.96 1", "0.08", "0.14"),
        ("usd_matte_grey", "0.96 0.96 0.98 1", "0.16", "0.22"),
        ("usd_cnc_gripper", "0.96 0.97 0.99 1", "0.50", "0.58"),
    ]
    for name, rgba, spec, shin in pbr_specs:
        ET.SubElement(
            asset,
            "texture",
            {
                "name": f"{name}_rgb",
                "type": "2d",
                "file": f"textures/{name}_albedo.png",
                "colorspace": "sRGB",
            },
        )
        ET.SubElement(
            asset,
            "texture",
            {
                "name": f"{name}_nrm",
                "type": "2d",
                "file": f"textures/{name}_normal.png",
                "colorspace": "linear",
            },
        )
        ET.SubElement(
            asset,
            "texture",
            {
                "name": f"{name}_orm",
                "type": "2d",
                "file": f"textures/{name}_orm.png",
                "colorspace": "linear",
            },
        )
        # roughness="1.0" metallic="1.0" because Filament multiplies scalar by ORM texture pixels
        mat_el = ET.SubElement(
            asset,
            "material",
            {
                "name": name,
                "rgba": rgba,
                "specular": spec,
                "shininess": shin,
                "roughness": "1.0",
                "metallic": "1.0",
            },
        )
        ET.SubElement(mat_el, "layer", {"texture": f"{name}_rgb", "role": "rgb"})
        ET.SubElement(mat_el, "layer", {"texture": f"{name}_nrm", "role": "normal"})
        ET.SubElement(mat_el, "layer", {"texture": f"{name}_orm", "role": "orm"})

    scalar_mats = [
        # Tinted_Glass_R02: sleek dark smoked glass front head visor
        {
            "name": "usd_visor",
            "rgba": "0.04 0.05 0.06 1",
            "specular": "0.92",
            "shininess": "0.94",
            "roughness": "0.08",
            "metallic": "0.14",
        },
        # Torso vents / ports / rear fastener hardware
        {
            "name": "usd_dark_hardware",
            "rgba": "0.17 0.18 0.20 1",
            "specular": "0.32",
            "shininess": "0.40",
            "roughness": "0.48",
            "metallic": "0.40",
        },
        # Neck machined silver joint (head_yaw_link)
        {
            "name": "usd_neck_silver",
            "rgba": "0.72 0.74 0.77 1",
            "specular": "0.46",
            "shininess": "0.52",
            "roughness": "0.38",
            "metallic": "0.36",
        },
    ]
    for mat in scalar_mats:
        ET.SubElement(asset, "material", mat)


def _append_mjcf_sections(path: Path, usd_manifest: dict[str, object]) -> None:
    """Wire USD multi-part visual meshes, PBR materials, actuators, cameras & 6D F/T sensors."""
    mode = str(usd_manifest.get("mode", "omni_pbr"))
    links_map: dict[str, list[dict[str, str]]] = usd_manifest["links"]  # type: ignore[assignment]
    photo_mats: dict[str, dict[str, object]] = usd_manifest.get("materials", {})  # type: ignore[assignment]

    tree = ET.parse(path)
    root = tree.getroot()
    root.set("model", "cruzr_s2_gripper")

    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    compiler.set("meshdir", ".")
    compiler.set("texturedir", ".")

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")

    # Collect which URDF visual meshes will be superseded by USD meshes so we drop unused <mesh> entries
    replaced_links = set(links_map.keys())
    used_urdf_meshes: set[str] = set()
    for body in root.iter("body"):
        bname = body.get("name", "")
        for geom in body.findall("geom"):
            is_visual = geom.get("contype") == "0" and geom.get("conaffinity") == "0"
            mname = geom.get("mesh")
            if not mname:
                continue
            if not is_visual or bname not in replaced_links:
                used_urdf_meshes.add(mname)

    for mesh in list(asset.findall("mesh")):
        mname = mesh.get("name", "")
        fname = Path(mesh.get("file", "")).name
        if mname not in used_urdf_meshes:
            asset.remove(mesh)
            continue
        mesh.set("file", f"meshes/{fname}")
        mesh.attrib.pop("content_type", None)
        if fname.endswith("_hull.obj"):
            mesh.set("maxhullvert", "64")
        else:
            mesh.set("inertia", "shell")

    # Register all USD multi-part visual meshes (inertia="shell" for zero-mass CAD shells)
    for lname in sorted(links_map.keys()):
        for entry in links_map[lname]:
            ET.SubElement(
                asset,
                "mesh",
                {"name": entry["mesh"], "file": entry["file"], "inertia": "shell"},
            )

    if mode == "photo_materials":
        _add_photo_materials(asset, photo_mats)
    else:
        _add_pbr_materials(asset)

    # Exact zero-interpenetration PGC parallel jaws: -0.014 opens tips to 60.5 mm, +0.016 closes tips to 0.5 mm (no crossover!)
    finger_joints = {f"{s}_finger{i}_joint" for s in ("L", "R") for i in (1, 2)}
    for joint in root.iter("joint"):
        if joint.get("name") in finger_joints:
            joint.set("range", "-0.014 0.016")

    # Swap body visual geoms for USD CAD assemblies; keep all collision hulls and physics unchanged
    for body in root.iter("body"):
        bname = body.get("name", "")
        is_finger = "finger" in bname
        existing_visuals = [
            g
            for g in body.findall("geom")
            if g.get("contype") == "0" and g.get("conaffinity") == "0"
        ]
        existing_cols = [
            g
            for g in body.findall("geom")
            if not (g.get("contype") == "0" and g.get("conaffinity") == "0")
        ]

        if bname in replaced_links:
            for g in existing_visuals:
                body.remove(g)
            for entry in links_map[bname]:
                ET.SubElement(
                    body,
                    "geom",
                    {
                        "name": f"{entry['mesh']}_vis",
                        "type": "mesh",
                        "mesh": entry["mesh"],
                        "material": entry["material"],
                        "contype": "0",
                        "conaffinity": "0",
                        "group": "2",
                        "density": "0",
                        "mass": "0",
                    },
                )
        else:
            mat_name = _fallback_material_for_link(bname)
            for geom in existing_visuals:
                geom.set("group", "2")
                geom.set("density", "0")
                geom.set("mass", "0")
                geom.set("material", mat_name)
                geom.attrib.pop("rgba", None)

        for geom in existing_cols:
            geom.set("contype", "1")
            geom.set("conaffinity", "13")
            geom.set("group", "3")
            geom.set("condim", "4")
            if is_finger:
                # Calibrated serrated aluminum teeth biting into 120 C HDPE flash (realistic mu_eff ~ 1.4)
                geom.set("friction", "1.4 0.03 0.003")
                geom.set("solref", "0.012 1")
                geom.set("solimp", "0.94 0.99 0.001")
            else:
                geom.set("friction", "0.8 0.015 0.002")
                geom.set("solref", "0.010 1")
                geom.set("solimp", "0.92 0.98 0.001")
            geom.set("rgba", "0.25 0.65 0.95 0.35")

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(
        {
            "timestep": "0.002",
            "integrator": "discrete",
            "solver": "Newton",
            "iterations": "80",
            "cone": "elliptic",
            "impratio": "12",
        }
    )

    default = root.find("default")
    if default is None:
        default = ET.SubElement(root, "default")
    # Scope robot joint defaults to class="cruzr_robot" so they never leak into tank_free or <flexcomp> vertices
    for child in list(default):
        if child.tag == "joint":
            default.remove(child)
    robot_def = ET.SubElement(default, "default", {"class": "cruzr_robot"})
    ET.SubElement(
        robot_def,
        "joint",
        {"damping": "0.8", "armature": "0.015", "frictionloss": "0.02"},
    )
    worldbody = root.find("worldbody")
    if worldbody is not None:
        for top_body in worldbody.findall("body"):
            top_body.set("childclass", "cruzr_robot")
            if top_body.get("name") == "base_link":
                # Wheeled mobile base planar motion along the workbench front:
                # base_x <= +0.08 guarantees >= +32.5 mm air gap between lifter_pitch_2_link (bx+0.2015) & table_front_rail (0.314)!
                ET.SubElement(
                    top_body,
                    "joint",
                    {
                        "name": "base_x_joint",
                        "type": "slide",
                        "axis": "1 0 0",
                        "range": "-0.22 0.08",
                        "damping": "10",
                        "armature": "2.0",
                    },
                )
                ET.SubElement(
                    top_body,
                    "joint",
                    {
                        "name": "base_y_joint",
                        "type": "slide",
                        "axis": "0 1 0",
                        "range": "-0.38 0.18",
                        "damping": "10",
                        "armature": "2.0",
                    },
                )
                # Real cylindrical chassis collision hull (r=0.342 m, z in [-0.10, +0.68] m: clears floor at -0.133 & table at 0.787, blocks conveyor nose/legs)
                ET.SubElement(
                    top_body,
                    "geom",
                    {
                        "name": "base_chassis_col",
                        "type": "cylinder",
                        "pos": "0 0 0.29",
                        "size": "0.342 0.39",
                        "contype": "16",
                        "conaffinity": "2",
                        "group": "3",
                        "rgba": "0.2 0.6 0.9 0.25",
                    },
                )

    actuator = ET.SubElement(root, "actuator")
    for side in ("L", "R"):
        for name in ARM_JOINTS:
            (lo, hi), effort = ARM_LIMITS[name]
            ET.SubElement(
                actuator,
                "position",
                {
                    "name": f"{side}_{name}_act",
                    "joint": f"{side}_{name}",
                    "kp": f"{min(260.0, effort * 4.0):.1f}",
                    "dampratio": "1.2",
                    "ctrlrange": f"{lo} {hi}",
                    "forcerange": f"{-effort} {effort}",
                },
            )
        for finger in ("finger1", "finger2"):
            ET.SubElement(
                actuator,
                "position",
                {
                    "name": f"{side}_{finger}_act",
                    "joint": f"{side}_{finger}_joint",
                    "kp": "9000",
                    "dampratio": "1.1",
                    "ctrlrange": "-0.014 0.016",
                    "forcerange": "-140 140",
                },
            )
    for name in LIFTER_JOINTS:
        ET.SubElement(
            actuator,
            "position",
            {
                "name": f"{name}_act",
                "joint": name,
                "kp": "6000",
                "dampratio": "1.2",
                "forcerange": "-2000 2000",
            },
        )
    ET.SubElement(
        actuator,
        "position",
        {
            "name": "waist_yaw_act",
            "joint": "waist_yaw_joint",
            "kp": "400",
            "dampratio": "1.2",
            "forcerange": "-300 300",
        },
    )
    ET.SubElement(
        actuator,
        "position",
        {
            "name": "base_x_act",
            "joint": "base_x_joint",
            "kp": "12000",
            "dampratio": "0.95",
            "ctrlrange": "-0.22 0.08",
            "forcerange": "-2500 2500",
        },
    )
    ET.SubElement(
        actuator,
        "position",
        {
            "name": "base_y_act",
            "joint": "base_y_joint",
            "kp": "12000",
            "dampratio": "0.95",
            "ctrlrange": "-0.38 0.18",
            "forcerange": "-2500 2500",
        },
    )
    for name in ("head_yaw_joint", "head_pitch_joint"):
        ET.SubElement(
            actuator,
            "position",
            {
                "name": f"{name}_act",
                "joint": name,
                "kp": "30",
                "dampratio": "1.0",
                "forcerange": "-8 8",
            },
        )

    bodies = {b.get("name"): b for b in root.iter("body")}
    head_body = bodies.get("head_pitch_link")
    if head_body is not None:
        # Local frame: +x forward, +y up, +z right (sits just in front of the curved visor)
        hcam_pos = np.array([0.125, 0.085, 0.0])
        hcam_tgt = np.array([0.85, -0.56, 0.0])
        hcam_quat = _quat_from_look_at(hcam_pos, hcam_tgt, up=(0.0, 1.0, 0.0))
        ET.SubElement(
            head_body,
            "camera",
            {
                "name": "head_cam",
                "pos": " ".join(f"{v:.6g}" for v in hcam_pos),
                "quat": " ".join(f"{v:.6g}" for v in hcam_quat),
                "fovy": "56",
            },
        )

    contact_el = ET.SubElement(root, "contact")
    # Spine / lifter / waist / torso / head self-collision exclusions between adjacent chain links
    spine_chain = [
        "base_link",
        "lifter_base_link",
        "lifter_pitch_1_link",
        "lifter_pitch_2_link",
        "lifter_pitch_3_link",
        "waist_yaw_link",
        "torso_link",
        "head_yaw_link",
        "head_pitch_link",
    ]
    for i in range(len(spine_chain)):
        for j in range(i + 1, min(i + 4, len(spine_chain))):
            ET.SubElement(
                contact_el,
                "exclude",
                {"body1": spine_chain[i], "body2": spine_chain[j]},
            )
    arm_chain_suffixes = [
        "shoulder_pitch_link",
        "shoulder_roll_link",
        "shoulder_yaw_link",
        "elbow_roll_link",
        "elbow_yaw_link",
        "wrist_pitch_link",
        "wrist_roll_link",
        "sixforce_link",
        "pgc_base_link",
    ]
    for side in ("L", "R"):
        chain = [f"{side}_{s}" for s in arm_chain_suffixes]
        for i in range(len(chain)):
            for j in range(i + 1, min(i + 5, len(chain))):
                ET.SubElement(
                    contact_el, "exclude", {"body1": chain[i], "body2": chain[j]}
                )
        for f in (f"{side}_finger1_link", f"{side}_finger2_link"):
            for anc in (
                f"{side}_wrist_pitch_link",
                f"{side}_wrist_roll_link",
                f"{side}_sixforce_link",
                f"{side}_pgc_base_link",
            ):
                ET.SubElement(contact_el, "exclude", {"body1": f, "body2": anc})
        ET.SubElement(
            contact_el,
            "exclude",
            {"body1": f"{side}_finger1_link", "body2": f"{side}_finger2_link"},
        )
        for s_lnk in ("shoulder_pitch_link", "shoulder_roll_link", "shoulder_yaw_link"):
            ET.SubElement(
                contact_el,
                "exclude",
                {"body1": "torso_link", "body2": f"{side}_{s_lnk}"},
            )
            ET.SubElement(
                contact_el,
                "exclude",
                {"body1": "waist_yaw_link", "body2": f"{side}_{s_lnk}"},
            )
        ET.SubElement(
            contact_el,
            "exclude",
            {"body1": "head_yaw_link", "body2": f"{side}_shoulder_pitch_link"},
        )
        ET.SubElement(
            contact_el,
            "exclude",
            {"body1": "head_pitch_link", "body2": f"{side}_shoulder_pitch_link"},
        )

    sensor = ET.SubElement(root, "sensor")
    for side in ("L", "R"):
        body = bodies.get(f"{side}_pgc_base_link")
        if body is None:
            raise RuntimeError(f"body {side}_pgc_base_link missing from compiled MJCF")
        ET.SubElement(
            body,
            "site",
            {
                "name": f"{side}_tcp",
                "pos": "0 0.0 0.220",
                "size": "0.005",
                "rgba": "1 0.2 0.2 0.45",
                "group": "4",
            },
        )
        cam_pos = np.array([0.052, 0.0, 0.135])
        cam_tgt = np.array([0.0, 0.0, 0.255])
        cam_quat = _quat_from_look_at(cam_pos, cam_tgt, up=(1.0, 0.0, 0.0))
        ET.SubElement(
            body,
            "camera",
            {
                "name": f"{side}_wrist_cam",
                "pos": " ".join(f"{v:.6g}" for v in cam_pos),
                "quat": " ".join(f"{v:.6g}" for v in cam_quat),
                "fovy": "58",
            },
        )
        ft_body = bodies.get(f"{side}_sixforce_link")
        if ft_body is None:
            ft_body = body
        ET.SubElement(
            ft_body,
            "site",
            {
                "name": f"{side}_ft_site",
                "pos": "0 0 0",
                "size": "0.005",
                "rgba": "0.2 0.8 0.3 0.4",
                "group": "4",
            },
        )
        ET.SubElement(
            sensor, "force", {"name": f"{side}_wrist_force", "site": f"{side}_ft_site"}
        )
        ET.SubElement(
            sensor,
            "torque",
            {"name": f"{side}_wrist_torque", "site": f"{side}_ft_site"},
        )

    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframe, "key", {"name": "home"})
    tree.write(path, encoding="utf-8", xml_declaration=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--urdf",
        default="feibian/urdf/cruzr_s2_description_gripper.zip",
        help="URDF zip or directory",
    )
    ap.add_argument(
        "--usd",
        default="feibian/usd/Collected_cruzr_s2_v1.zip",
        help="USD file, directory, or zip archive",
    )
    ap.add_argument(
        "--blender",
        default=DEFAULT_BLENDER,
        help="Path to Blender binary with OpenUSD pxr",
    )
    ap.add_argument("--out", default="feibian/tank_deflash/assets/robot")
    args = ap.parse_args()

    out = Path(args.out)
    meshes_out = out / "meshes"
    usd_meshes_out = out / "usd_meshes"
    textures_out = out / "textures"
    out.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="cruzr_build_"))

    try:
        pkg_dir = _extract_urdf_pkg(Path(args.urdf), workdir / "urdf")
        src_meshes = pkg_dir / "meshes" / "cruzr_s2_v1"
        urdf_files = [
            p for p in (pkg_dir / "urdf").rglob("*.urdf") if not p.name.startswith("._")
        ]
        if not urdf_files:
            raise FileNotFoundError("no .urdf in package")
        urdf_file = urdf_files[0]

        _convert_urdf_meshes(src_meshes, meshes_out)

        tree = ET.parse(urdf_file)
        root = tree.getroot()
        for link in root.findall("link"):
            name = link.get("name")
            for vis in link.findall("visual"):
                for mesh in vis.iter("mesh"):
                    stem = Path(mesh.get("filename")).stem
                    mesh.set("filename", f"meshes/{stem}.obj")
            if name not in COLLISION_LINKS:
                for coll in list(link.findall("collision")):
                    link.remove(coll)
            else:
                for coll in link.findall("collision"):
                    for mesh in coll.iter("mesh"):
                        stem = Path(mesh.get("filename")).stem
                        mesh.set("filename", f"meshes/{stem}_hull.obj")
        for joint in root.findall("joint"):
            if joint.get("name") in FROZEN_JOINTS:
                joint.set("type", "fixed")
                for child in list(joint):
                    if child.tag in {"axis", "limit", "dynamics", "mimic"}:
                        joint.remove(child)
        for side in ("L", "R"):
            for finger in ("finger1", "finger2"):
                joint = next(
                    j
                    for j in root.findall("joint")
                    if j.get("name") == f"{side}_{finger}_joint"
                )
                limit = joint.find("limit")
                if limit is not None:
                    limit.set("lower", "-0.015")
                    limit.set("upper", "0.05")
        _mujoco_block(root)
        urdf_out = out / "cruzr_s2_gripper.urdf"
        tree.write(urdf_out, encoding="utf-8", xml_declaration=True)

        import mujoco

        model = mujoco.MjModel.from_xml_path(str(urdf_out))
        mjcf_path = out / "cruzr_s2.xml"
        mujoco.mj_saveLastXML(str(mjcf_path), model)

        poses_json = workdir / "mjcf_poses.json"
        _export_mjcf_poses(model, poses_json)

        usd_file = _resolve_usd_file(Path(args.usd), workdir / "usd")
        if (usd_file.parent / "SubUSDs" / "textures").is_dir():
            _bake_usd_textures(usd_file.parent, textures_out, size=1024)
        usd_manifest = _run_usd_extractor(
            usd_file,
            usd_meshes_out,
            poses_json,
            args.blender,
        )

        _append_mjcf_sections(mjcf_path, usd_manifest)

        # Verify compiled final MJCF loads cleanly
        final_model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        print(
            f"[robot] wrote {mjcf_path} ({final_model.nbody} bodies, {final_model.njnt} joints, "
            f"{final_model.nmesh} meshes, {final_model.nmat} materials)"
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
