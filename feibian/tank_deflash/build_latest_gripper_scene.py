# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Build an isolated MuJoCo workstation scene integrating ``feibian/夹爪/assembled/`` onto Cruzr S2.

Creates a self-contained scene directory ``feibian/tank_deflash/assets/latest_gripper_scene/``
without altering any existing robot or scene files:

  assets/latest_gripper_scene/
    ├── gripper/                       # Copied SI-meter OBJ meshes + gripper_meta.json
    ├── cruzr_s2_latest_gripper.xml    # Cruzr S2 with latest LPG-300-60 + curved jaws + D405 + side pad
    ├── tank_deflash_latest_gripper.xml# Complete V2 SX12 workstation scene XML
    └── scene_layout_latest_gripper.json

Frame convention inside ``L/R_pgc_base_link``:
  - Real Cruzr S2 sixforce ISO flange mating face sits at ``Z_pgc = +0.019 m``.
  - Our assembled gripper meshes have origin at the rear face of ``转接法兰-2件.STEP``,
    so seating them at ``pos="0 0 0.019"`` aligns the adapter flange flush against sixforce_link:
      +X_pgc = dorsal extended camera bracket (``零件01`` + ``零件120-160`` + face-down D405)
      -X_pgc = curved hook bend & D405 downward optical axis
      +Y_pgc = jaw opening axis (``R`` side sponge pad outward normal -> faces down with camera outward)
      -Y_pgc = ``L`` side sponge pad outward normal (faces down with camera outward; exact L/R mirror symmetry)
      +Z_pgc = distal toward fingertips

Usage::

    .venv-sim/bin/python feibian/tank_deflash/build_latest_gripper_scene.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

REPO_ROOT = Path(__file__).resolve().parents[2]
SIXFORCE_FLANGE_Z_M = 0.019
# 36.0% Modbus servo force limit (108 N/jaw = 216 N total) protects HIWIN MGN9C rail with 92.75 mm curved-jaw lever arm
MAX_GRIP_FORCE_N = 108.0
RATED_GRIP_FORCE_N = 300.0
STROKE_HALF_CLOSED_M = 0.0022
SOUTH_STOP_GEOM_NAMES = ("table_south_stop_l", "table_south_stop_r")
TABLE_WIDTH_X_M = 1.00
TABLE_LENGTH_Y_M = 1.80
TABLE_X_CENTER_M = 0.90
TABLE_Y_BACK_EDGE_M = 0.78
ESTOP_GEOM_NAMES = (
    "estop_box_body",
    "estop_yellow_plate",
    "estop_red_btn",
    "cycle_green_btn",
    "cycle_orange_btn",
)


def _fmt_vec(vals: list[float]) -> str:
    return " ".join(f"{v:.4f}" for v in vals)


def copy_gripper_assets(src_mj_dir: Path, dst_gripper_dir: Path) -> dict:
    """Copy verified OBJ meshes and metadata from ``feibian/夹爪/assembled/mujoco``."""
    dst_gripper_dir.mkdir(parents=True, exist_ok=True)
    meta_src = src_mj_dir / "gripper_meta.json"
    if not meta_src.exists():
        raise FileNotFoundError(
            f"Missing {meta_src}. Run feibian/夹爪/assembled/build_assembly.py first."
        )
    meta = json.loads(meta_src.read_text(encoding="utf-8"))
    for obj_file in sorted(src_mj_dir.glob("*.obj")):
        shutil.copy2(obj_file, dst_gripper_dir / obj_file.name)
    shutil.copy2(meta_src, dst_gripper_dir / "gripper_meta.json")
    return meta


def build_robot_mjcf(
    base_robot_xml: Path,
    gripper_dir: Path,
    meta: dict,
    out_robot_xml: Path,
) -> None:
    """Build standalone Cruzr S2 MJCF with the latest assembled LPG-300-60 grippers."""
    tree = ET.parse(base_robot_xml)
    root = tree.getroot()

    src_robot_dir = base_robot_xml.parent.resolve()
    dst_dir = out_robot_xml.parent.resolve()
    rel_to_robot = Path(os.path.relpath(src_robot_dir, dst_dir))

    for el in root.iter():
        val = el.get("file")
        if val and not Path(val).is_absolute():
            el.set("file", (rel_to_robot / val).as_posix())

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")

    # PBR materials matching real hardware appearance (brushed alu, gold/silver flange, black PA-CF, red sponge)
    mats = [
        ("lg_housing_mat", "0.74 0.76 0.79 1", "0.65", "0.75", "0.80", "0.28"),
        ("lg_steel_mat", "0.52 0.55 0.60 1", "0.75", "0.80", "0.88", "0.25"),
        ("lg_flange_mat", "0.80 0.82 0.85 1", "0.75", "0.85", "0.85", "0.22"),
        ("lg_jaw_mat", "0.84 0.86 0.89 1", "0.70", "0.80", "0.85", "0.24"),
        ("lg_ss304_mat", "0.68 0.71 0.75 1", "0.80", "0.85", "0.90", "0.20"),
        ("lg_pacf_mat", "0.14 0.15 0.17 1", "0.22", "0.30", "0.08", "0.65"),
        ("lg_d405_mat", "0.78 0.80 0.83 1", "0.55", "0.65", "0.72", "0.30"),
        ("lg_sponge_mat", "0.90 0.92 0.94 0.88", "0.40", "0.45", "0.00", "0.38"),
    ]
    for mname, rgba, spec, shin, met, rough in mats:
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

    g_rel = Path(os.path.relpath(gripper_dir.resolve(), dst_dir))
    mesh_stems = (
        "base_body",
        "base_rails",
        "adapter_flange",
        "rack_left",
        "rack_right",
        "jaw_left",
        "jaw_right",
        "cam_base_part01",
        "cam_ext_120_160",
        "d405_body",
        "side_adapter",
        "side_pad00",
    )
    for stem in mesh_stems:
        ET.SubElement(
            asset,
            "mesh",
            {"name": f"lg_{stem}", "file": (g_rel / f"{stem}.obj").as_posix()},
        )

    vis_attr = {
        "type": "mesh",
        "contype": "0",
        "conaffinity": "0",
        "group": "2",
        "density": "0",
        "mass": "0",
    }
    metal_col_attr = {
        "contype": "1",
        "conaffinity": "13",
        "group": "3",
        "condim": "4",
        "friction": "0.60 0.015 0.002",
        "solref": "0.008 1",
        "solimp": "0.92 0.98 0.001",
        "rgba": "0.35 0.45 0.85 0.35",
    }
    serrated_col_attr = {
        "contype": "1",
        "conaffinity": "13",
        "group": "3",
        "condim": "4",
        "friction": "1.65 0.045 0.005",
        "solref": "0.008 1",
        "solimp": "0.95 0.99 0.001",
        "rgba": "0.95 0.45 0.15 0.50",
    }
    # Named *_palm_pad_* so TankDeflashTask classifies it as soft non-marring tank-brace contact
    sponge_col_attr = {
        "contype": "1",
        "conaffinity": "13",
        "group": "3",
        "condim": "4",
        "friction": "1.15 0.035 0.004",
        "solref": "0.018 1",
        "solimp": "0.90 0.97 0.002",
        "rgba": "0.90 0.92 0.94 0.50",
    }

    dims = meta["key_dimensions_mm"]
    sites = meta["flange_frame_sites_and_extrinsics"]
    masses = meta["payload_estimation_for_robot_controller"]["breakdown_kg"]

    lo = -float(dims["jaw_open_to_closed_half_stroke"]) * 1e-3  # -0.021926 m
    hi = STROKE_HALF_CLOSED_M

    # Add +0.019 m sixforce flange seating offset in pgc_base_link
    tcp_pos = [sites["tcp_pos_m"][0], sites["tcp_pos_m"][1], sites["tcp_pos_m"][2] + SIXFORCE_FLANGE_Z_M]
    palm_pos = [
        sites["side_pad_pos_m"][0],
        sites["side_pad_pos_m"][1],
        sites["side_pad_pos_m"][2] + SIXFORCE_FLANGE_Z_M,
    ]
    cam_pos = [
        sites["d405_lens_pos_m"][0],
        sites["d405_lens_pos_m"][1],
        sites["d405_lens_pos_m"][2] + SIXFORCE_FLANGE_Z_M,
    ]
    cam_xyaxes = " ".join(f"{v:g}" for v in sites["d405_camera_xyaxes_mujoco"])

    m_base = (
        float(masses["lpg300_base_without_flange"])
        + float(masses["adapter_flange_6061"])
        + float(masses["side_adapter_pacf_est"])
    )
    m_cam_asm = (
        float(masses["cam_base_part01_ss304_est"])
        + float(masses["cam_ext_120_160_pacf_est"])
        + float(masses["realsense_d405"])
    )
    m_sponge = float(masses["side_sponge_pad00_est"])
    m_j1 = float(masses["rack_and_blocks_left"]) + float(masses["curved_jaw_left_7075"])
    m_j2 = float(masses["rack_and_blocks_right"]) + float(masses["curved_jaw_right_7075"])

    z0 = SIXFORCE_FLANGE_Z_M
    bodies = {b.get("name"): b for b in root.iter("body")}
    for side in ("L", "R"):
        # Left hand mounts side sponge pad on -Y_pgc; right hand mirrors it to +Y_pgc so both hands
        # keep D405 camera outward, curved hooks inward, and red sponge pad downward (matching real robot).
        pad_sign = -1.0 if side == "L" else 1.0
        base_b = bodies.get(f"{side}_pgc_base_link")
        if base_b is None:
            raise RuntimeError(f"Body {side}_pgc_base_link missing from {base_robot_xml}")
        for child in list(base_b):
            base_b.remove(child)

        # 1) Visual meshes seated at pos="0 0 0.019" (flush against sixforce_link)
        for stem, mat in (
            ("base_body", "lg_housing_mat"),
            ("base_rails", "lg_steel_mat"),
            ("adapter_flange", "lg_flange_mat"),
            ("cam_base_part01", "lg_ss304_mat"),
            ("cam_ext_120_160", "lg_pacf_mat"),
            ("d405_body", "lg_d405_mat"),
            ("side_adapter", "lg_pacf_mat"),
            ("side_pad00", "lg_sponge_mat"),
        ):
            g_attr = {
                **vis_attr,
                "name": f"{side}_lg_{stem}_vis",
                "mesh": f"lg_{stem}",
                "pos": f"0 0 {z0:.5f}",
                "material": mat,
            }
            if side == "R" and stem in ("side_adapter", "side_pad00"):
                # Both meshes are X-symmetric; 180 deg Z rotation mirrors them cleanly from -Y_pgc to +Y_pgc.
                g_attr["quat"] = "0 0 0 1"
            ET.SubElement(base_b, "geom", g_attr)

        # 2) RealSense D405 face-down wrist camera (exact 640x480 VFOV=62.8 deg, looking along -X_pgc)
        ET.SubElement(
            base_b,
            "camera",
            {
                "name": f"{side}_wrist_cam",
                "pos": f"{cam_pos[0]:.5f} {cam_pos[1]:.5f} {cam_pos[2]:.5f}",
                "xyaxes": cam_xyaxes,
                "fovy": "62.8",
            },
        )

        # 3) Base metal & bracket collision primitives (shifted by +z0 along Z_pgc)
        ET.SubElement(
            base_b,
            "geom",
            {
                **metal_col_attr,
                "name": f"{side}_base_flange_motor_col",
                "type": "cylinder",
                "pos": f"0 0 {0.052 + z0:.5f}",
                "size": "0.042 0.050",
                "mass": f"{m_base * 0.56:.4f}",
            },
        )
        ET.SubElement(
            base_b,
            "geom",
            {
                **metal_col_attr,
                "name": f"{side}_base_housing_col",
                "type": "box",
                "pos": f"0 0 {0.1155 + z0:.5f}",
                "size": "0.038 0.048 0.015",
                "mass": f"{m_base * 0.41:.4f}",
            },
        )
        ET.SubElement(
            base_b,
            "geom",
            {
                **metal_col_attr,
                "name": f"{side}_base_side_adapter_col",
                "type": "box",
                "pos": f"0 {0.054 * pad_sign:.5f} {0.1169 + z0:.5f}",
                "size": "0.028 0.006 0.025",
                "mass": f"{m_base * 0.03:.4f}",
            },
        )
        # Extended camera bracket + D405 body collision envelope (on +X_pgc)
        ET.SubElement(
            base_b,
            "geom",
            {
                **metal_col_attr,
                "name": f"{side}_base_cam_bracket_col",
                "type": "box",
                "pos": f"0.088 0 {0.105 + z0:.5f}",
                "size": "0.015 0.0225 0.096",
                "mass": f"{m_cam_asm * 0.80:.4f}",
            },
        )
        ET.SubElement(
            base_b,
            "geom",
            {
                **metal_col_attr,
                "name": f"{side}_base_d405_cam_col",
                "type": "box",
                "pos": f"0.0855 0 {0.180 + z0:.5f}",
                "size": "0.0115 0.021 0.021",
                "mass": f"{m_cam_asm * 0.20:.4f}",
            },
        )

        # 4) Annular silicone pad collider (L: -Y_pgc, R: +Y_pgc, 25.0 cm^2 planar-patch box matching
        # the 25.13 cm^2 OD60/ID20/H20 ring; avoids single-point GJK cylinder-mesh tilt on tank hulls).
        ET.SubElement(
            base_b,
            "geom",
            {
                **sponge_col_attr,
                "name": f"{side}_side_palm_pad_col",
                "type": "box",
                "pos": f"0 {0.07000 * pad_sign:.5f} {0.1169 + z0:.5f}",
                "size": "0.025 0.010 0.025",
                "mass": f"{m_sponge:.4f}",
            },
        )

        # 5) Sites: L/R_tcp (curved serrated jaw clamping center) & L/R_palm_site (L: -Y, R: +Y silicone ring face)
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
                "type": "box",
                "pos": f"{palm_pos[0]:.5f} {abs(palm_pos[1]) * pad_sign:.5f} {palm_pos[2]:.5f}",
                "size": "0.026 0.0015 0.026",
                "rgba": "0.90 0.92 0.94 0.45",
                "group": "4",
            },
        )

        # 6) finger1_link (-Y_pgc / -X_s jaw, seated at pos="0 0 0.019", slides along +Y_pgc)
        f1 = ET.SubElement(base_b, "body", {"name": f"{side}_finger1_link", "pos": f"0 0 {z0:.5f}"})
        ET.SubElement(
            f1,
            "joint",
            {
                "name": f"{side}_finger1_joint",
                "type": "slide",
                "axis": "0 1 0",
                "range": f"{lo:.6f} {hi:.4f}",
                "damping": "3.0",
                "armature": "0.025",
                "frictionloss": "0.06",
            },
        )
        for stem, mat in (("rack_left", "lg_steel_mat"), ("jaw_left", "lg_jaw_mat")):
            ET.SubElement(
                f1,
                "geom",
                {**vis_attr, "name": f"{side}_lg_{stem}_vis", "mesh": f"lg_{stem}", "material": mat},
            )
        # Analytic colliders in flange frame (closed q=0, jaw_left Y_f in [-0.0221, +0.0059], Z_f in [0.131, 0.226])
        ET.SubElement(
            f1,
            "geom",
            {
                **metal_col_attr,
                "name": f"{side}_jaw1_root_col",
                "type": "box",
                "pos": "0.008 -0.008 0.145",
                "size": "0.022 0.013 0.014",
                "mass": f"{m_j1 * 0.45:.4f}",
            },
        )
        ET.SubElement(
            f1,
            "geom",
            {
                **metal_col_attr,
                "name": f"{side}_jaw1_shank_col",
                "type": "box",
                "pos": "-0.024 -0.011 0.174",
                "size": "0.028 0.0075 0.018",
                "mass": f"{m_j1 * 0.25:.4f}",
            },
        )
        ET.SubElement(
            f1,
            "geom",
            {
                **serrated_col_attr,
                "name": f"{side}_jaw1_serrated_pad_col",
                "type": "box",
                "pos": "-0.032 -0.0105 0.2070",
                "size": "0.028 0.0080 0.0210",
                "mass": f"{m_j1 * 0.14:.4f}",
            },
        )
        # 3 machined sawtooth serration ribs matching 最新夹爪-指头.stp (staggered 7 mm vs jaw2; named serrated_rib -> stays METAL)
        for rk, rz in enumerate((0.190, 0.204, 0.218)):
            ET.SubElement(
                f1,
                "geom",
                {
                    **serrated_col_attr,
                    "name": f"{side}_jaw1_serrated_rib_{rk}_col",
                    "type": "capsule",
                    "fromto": f"-0.056 -0.0022 {rz:.3f} -0.006 -0.0022 {rz:.3f}",
                    "size": "0.0022",
                    "mass": f"{m_j1 * 0.02:.4f}",
                },
            )
        ET.SubElement(
            f1,
            "geom",
            {
                **serrated_col_attr,
                "name": f"{side}_jaw1_hook_tip_col",
                "type": "box",
                "pos": "-0.058 -0.0085 0.196",
                "size": "0.014 0.0075 0.016",
                "mass": f"{m_j1 * 0.10:.4f}",
            },
        )

        # 7) finger2_link (+Y_pgc / +X_s jaw, seated at pos="0 0 0.019", slides along -Y_pgc)
        f2 = ET.SubElement(base_b, "body", {"name": f"{side}_finger2_link", "pos": f"0 0 {z0:.5f}"})
        ET.SubElement(
            f2,
            "joint",
            {
                "name": f"{side}_finger2_joint",
                "type": "slide",
                "axis": "0 -1 0",
                "range": f"{lo:.6f} {hi:.4f}",
                "damping": "3.0",
                "armature": "0.025",
                "frictionloss": "0.06",
            },
        )
        for stem, mat in (("rack_right", "lg_steel_mat"), ("jaw_right", "lg_jaw_mat")):
            ET.SubElement(
                f2,
                "geom",
                {**vis_attr, "name": f"{side}_lg_{stem}_vis", "mesh": f"lg_{stem}", "material": mat},
            )
        ET.SubElement(
            f2,
            "geom",
            {
                **metal_col_attr,
                "name": f"{side}_jaw2_root_col",
                "type": "box",
                "pos": "-0.008 0.008 0.145",
                "size": "0.022 0.013 0.014",
                "mass": f"{m_j2 * 0.45:.4f}",
            },
        )
        ET.SubElement(
            f2,
            "geom",
            {
                **metal_col_attr,
                "name": f"{side}_jaw2_shank_col",
                "type": "box",
                "pos": "-0.024 0.011 0.174",
                "size": "0.028 0.0075 0.018",
                "mass": f"{m_j2 * 0.25:.4f}",
            },
        )
        ET.SubElement(
            f2,
            "geom",
            {
                **serrated_col_attr,
                "name": f"{side}_jaw2_serrated_pad_col",
                "type": "box",
                "pos": "-0.032 0.0105 0.2070",
                "size": "0.028 0.0080 0.0210",
                "mass": f"{m_j2 * 0.14:.4f}",
            },
        )
        for rk, rz in enumerate((0.197, 0.211, 0.225)):
            ET.SubElement(
                f2,
                "geom",
                {
                    **serrated_col_attr,
                    "name": f"{side}_jaw2_serrated_rib_{rk}_col",
                    "type": "capsule",
                    "fromto": f"-0.056 0.0022 {rz:.3f} -0.006 0.0022 {rz:.3f}",
                    "size": "0.0022",
                    "mass": f"{m_j2 * 0.02:.4f}",
                },
            )
        ET.SubElement(
            f2,
            "geom",
            {
                **serrated_col_attr,
                "name": f"{side}_jaw2_hook_tip_col",
                "type": "box",
                "pos": "-0.058 0.0085 0.196",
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
                el.set("ctrlrange", f"{lo:.6f} {hi:.4f}")
                el.set("forcerange", f"{-MAX_GRIP_FORCE_N:.1f} {MAX_GRIP_FORCE_N:.1f}")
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

    # Contact exclusions between wrist/sixforce and gripper bodies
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
    m = mujoco.MjModel.from_xml_path(str(out_robot_xml))
    print(f"[latest_gripper] compiled robot {out_robot_xml} ({m.nbody} bodies, {m.njnt} joints, {m.ngeom} geoms)")


def build_scene(
    template_scene_xml: Path,
    template_layout_json: Path,
    robot_xml: Path,
    meta: dict,
    out_scene_xml: Path,
    out_layout_json: Path,
    *,
    include_south_stops: bool = False,
    table_width_x: float = TABLE_WIDTH_X_M,
    table_length_y: float = TABLE_LENGTH_Y_M,
    table_x_center: float = TABLE_X_CENTER_M,
    table_y_back: float = TABLE_Y_BACK_EDGE_M,
) -> None:
    """Create complete V2 SX12 workstation scene XML & layout JSON referencing robot_xml."""
    src_scene_dir = template_scene_xml.parent.resolve()
    dst_dir = out_scene_xml.parent.resolve()

    tree = ET.parse(template_scene_xml)
    root = tree.getroot()
    wb = root.find("worldbody")
    hx = 0.5 * float(table_width_x)
    hy = 0.5 * float(table_length_y)
    tx_c = float(table_x_center)
    ty_back = float(table_y_back)
    ty_front = ty_back - float(table_length_y)
    ty_c = 0.5 * (ty_front + ty_back)
    chute_half_w = min(0.53, hx - 0.01)
    estop_dx = (tx_c - hx) - 0.34
    estop_dy = ty_front - (-0.82)

    table_overrides: dict[str, tuple[list[float], list[float]]] = {
        "table_top": ([tx_c, ty_c, 0.802], [hx, hy, 0.015]),
        "table_apron": ([tx_c, ty_c, 0.762], [hx - 0.04, hy - 0.04, 0.025]),
        "table_leg_fl": ([tx_c - hx + 0.06, ty_back - 0.08, 0.3295], [0.03, 0.03, 0.4625]),
        "table_leg_fr": ([tx_c - hx + 0.06, ty_front + 0.08, 0.3295], [0.03, 0.03, 0.4625]),
        "table_leg_bl": ([tx_c + hx - 0.06, ty_back - 0.08, 0.3295], [0.03, 0.03, 0.4625]),
        "table_leg_br": ([tx_c + hx - 0.06, ty_front + 0.08, 0.3295], [0.03, 0.03, 0.4625]),
        "table_bar_l": ([tx_c, ty_back - 0.08, 0.027], [hx - 0.06, 0.02, 0.02]),
        "table_bar_r": ([tx_c, ty_front + 0.08, 0.027], [hx - 0.06, 0.02, 0.02]),
        "table_front_rail": ([tx_c - hx - 0.012, ty_c, 0.795], [0.014, hy + 0.01, 0.020]),
    }

    if wb is not None:
        for geom in list(wb.findall("geom")):
            gn = geom.get("name", "")
            if (not include_south_stops) and gn in SOUTH_STOP_GEOM_NAMES:
                wb.remove(geom)
                continue
            if gn in table_overrides:
                pos_v, size_v = table_overrides[gn]
                geom.set("pos", _fmt_vec(pos_v))
                geom.set("size", _fmt_vec(size_v))
            elif gn in ESTOP_GEOM_NAMES:
                p = [float(v) for v in geom.get("pos", "0 0 0").split()]
                p[0] += estop_dx
                p[1] += estop_dy
                geom.set("pos", _fmt_vec(p))
            elif gn.startswith("chute_floor_col_"):
                p = [float(v) for v in geom.get("pos", "0 0 0").split()]
                s = [float(v) for v in geom.get("size", "0.53 0.03 0.016").split()]
                p[0] = tx_c
                s[0] = chute_half_w
                geom.set("pos", _fmt_vec(p))
                geom.set("size", _fmt_vec(s))
            elif gn.startswith("chute_rail_l_col_"):
                p = [float(v) for v in geom.get("pos", "0 0 0").split()]
                p[0] = tx_c - chute_half_w - 0.011
                geom.set("pos", _fmt_vec(p))
            elif gn.startswith("chute_rail_r_col_"):
                p = [float(v) for v in geom.get("pos", "0 0 0").split()]
                p[0] = tx_c + chute_half_w + 0.011
                geom.set("pos", _fmt_vec(p))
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

    # Enrich layout JSON with exact rail lever arm, 25 cm^2 effective pad area, and updated table dimensions
    layout = json.loads(template_layout_json.read_text(encoding="utf-8"))
    layout["table_front"] = round(tx_c - hx, 4)
    layout["table_depth"] = round(float(table_width_x), 4)
    layout["table_width"] = round(float(table_length_y), 4)
    layout["table_y_range"] = [round(ty_front, 4), round(ty_back, 4)]
    if isinstance(layout.get("chute"), dict):
        layout["chute"] = {
            **layout["chute"],
            "x_center": round(tx_c, 4),
            "inner_width": round(2.0 * chute_half_w, 4),
        }
    layout["gripper_mode"] = "lpg300_latest"
    layout["gripper_meta"] = {
        **meta,
        "palm_area_effective_m2": 25.0e-4,  # 50x50 mm Pad[00] flat sponge pad = 25 cm^2
        "spec": {
            "z_rail_center": 0.1175 + SIXFORCE_FLANGE_Z_M,  # MGN9C rail center Y_s=+5.5 -> Z_f=117.5mm + 19mm
            "max_force_n": RATED_GRIP_FORCE_N,
            "rail_mp_allow_nm": 17.6,
            "rail_mr_allow_nm": 11.8,
        },
        "jaw": {
            "tcp_z": float(meta["flange_frame_sites_and_extrinsics"]["tcp_pos_m"][2]) + SIXFORCE_FLANGE_Z_M,
        },
    }
    out_layout_json.write_text(json.dumps(layout, indent=2, ensure_ascii=False), encoding="utf-8")

    m = mujoco.MjModel.from_xml_path(str(out_scene_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    print(
        f"[latest_gripper] compiled workstation scene {out_scene_xml} "
        f"({m.nbody} bodies, {m.njnt} joints, {m.nflex} flexes, {m.ngeom} geoms, {m.ncam} cameras)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Integrate feibian/夹爪/assembled/ into tank_deflash MuJoCo scene.")
    ap.add_argument(
        "--assembled-mj-dir",
        default="feibian/夹爪/assembled/mujoco",
        help="Source MuJoCo directory exported by build_assembly.py",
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
        default="feibian/tank_deflash/assets/latest_gripper_scene",
        help="Isolated output directory for robot MJCF and complete workstation scene",
    )
    ap.add_argument(
        "--scene-only",
        action="store_true",
        help="Rebuild only the scene XML and layout JSON, keeping existing gripper assets and robot XML intact",
    )
    ap.add_argument(
        "--with-south-stops",
        action="store_true",
        help="Keep template -Y workbench shoulder stops (table_south_stop_l/r) instead of stripping them",
    )
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    robot_xml = out_dir / "cruzr_s2_latest_gripper.xml"
    if args.scene_only:
        meta_path = out_dir / "gripper" / "gripper_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Expected existing {meta_path} when running with --scene-only"
            )
        if not robot_xml.exists():
            raise FileNotFoundError(
                f"Expected existing {robot_xml} when running with --scene-only"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = copy_gripper_assets(Path(args.assembled_mj_dir), out_dir / "gripper")
        build_robot_mjcf(
            base_robot_xml=Path(args.base_robot),
            gripper_dir=out_dir / "gripper",
            meta=meta,
            out_robot_xml=robot_xml,
        )
    build_scene(
        template_scene_xml=Path(args.template_scene),
        template_layout_json=Path(args.template_layout),
        robot_xml=robot_xml,
        meta=meta,
        out_scene_xml=out_dir / "tank_deflash_latest_gripper.xml",
        out_layout_json=out_dir / "scene_layout_latest_gripper.json",
        include_south_stops=bool(args.with_south_stops),
    )


if __name__ == "__main__":
    main()
