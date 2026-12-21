# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Build an isolated 77 cm front-facing Real2Sim2Real MuJoCo workstation scene.

Derives ``feibian/tank_deflash/assets/scene_77cm_front/`` from ``assets/latest_gripper_scene/``
and ``real2sim/calib/real2sim_6214_calibrated.json`` without altering existing scenes:

  - Sets the workbench surface height to 6214 Probe-4 calibrated ``table_z = 0.6365 m``
    (``76.95 cm`` above ``floor_z = -0.133 m``, ``-18.05 cm`` below the 95 cm production table)
    with ``-Y`` stop blocks (``table_south_stop_l/r``) omitted.
  - Shifts workbench, curved chute, scrap conveyor, and tank/flash elements by ``dz = -0.1805 m``
    while shortening table and conveyor legs flush to ``floor_z = -0.133 m``.
  - Applies Real2Sim 6214 calibrated physics (Probe 2 dry stainless friction ``mu = 0.1393``,
    Probe 3 silicone pad friction ``mu = 0.4706`` & compliance ``solref = [0.018, 1.0]``,
    Probe 4 head/wrist camera extrinsics & FOV, and optional ``arm_mass_scale``).
  - Sets default collision-free crouched ``torso_work_q = (-1.2915, 1.4835, -0.1920) rad``
    so shoulder-to-table height (``+0.4295 m``) matches the 95 cm upright stance within ``0.1 mm``,
    and pulls initial ``base_y`` back by ``d_sh_x = 0.094 m`` (``-1.294 m``) so world shoulder XY
    matches the 95 cm station.

Usage::

    .venv-sim/bin/python feibian/tank_deflash/build_77cm_front_scene.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from feibian.tank_deflash.build_95cm_front_scene import (
    DEFAULT_CALIB_JSON,
    DEFAULT_SRC_LAYOUT,
    DEFAULT_SRC_ROBOT,
    DEFAULT_SRC_SCENE,
    SOUTH_STOP_GEOM_NAMES,
    _fmt,
    _load_real2sim_overrides,
    _look_at_quat,
    _transform_tank_elements,
    build_front_robot_xml,
)

DEFAULT_OUT_DIR = Path("feibian/tank_deflash/assets/scene_77cm_front")
DEFAULT_TABLE_Z_M = 0.6365
DEFAULT_TORSO_WORK_Q = (-1.2915, 1.4835, -0.1920)
DEFAULT_BASE_SE2 = (0.90, -1.294, math.pi / 2.0)

_TABLE_SHIFT_GEOMS = {
    "table_top",
    "table_apron",
    "table_front_rail",
    "estop_box_body",
    "estop_yellow_plate",
    "estop_red_btn",
    "cycle_green_btn",
    "cycle_orange_btn",
    "rear_conveyor_belt",
    "left_conv_rail_right",
    "left_conv_frame_right",
    "left_conv_rail_left",
    "left_conv_frame_left",
    "left_conv_nose",
}


def _shift_geom_pos_z(el: ET.Element, dz: float) -> None:
    """Shift a MuJoCo geom element's ``pos`` Z coordinate by ``dz`` (defaulting absent pos to 0)."""
    raw = el.get("pos")
    vals = [float(v) for v in raw.split()] if raw else [0.0, 0.0, 0.0]
    vals[2] += float(dz)
    el.set("pos", _fmt(vals))


def _shorten_leg_to_floor(el: ET.Element, dz: float, floor_z: float) -> None:
    """Shorten a vertical box leg geom so its top moves by ``dz`` while its base stays on ``floor_z``."""
    pos = [float(v) for v in el.get("pos", "0 0 0").split()]
    size = [float(v) for v in el.get("size", "0.02 0.02 0.1").split()]
    new_top = pos[2] + size[2] + float(dz)
    half_h = max(0.05, 0.5 * (new_top - float(floor_z)))
    pos[2] = float(floor_z) + half_h
    size[2] = half_h
    el.set("pos", _fmt(pos))
    el.set("size", _fmt(size))


def build_77cm_front_scene(
    src_scene_xml: Path,
    src_layout_json: Path,
    robot_xml: Path,
    out_scene_xml: Path,
    out_layout_json: Path,
    overrides: dict[str, Any],
    *,
    table_z_m: float = DEFAULT_TABLE_Z_M,
    base_se2: tuple[float, float, float] = DEFAULT_BASE_SE2,
    tank_xy_yaw: tuple[float, float, float] = (0.90, -0.24, 0.0),
    torso_work_q: tuple[float, float, float] = DEFAULT_TORSO_WORK_Q,
) -> dict[str, Any]:
    """Create 77 cm front-facing workstation XML, home keyframe, and layout JSON."""
    tree = ET.parse(src_scene_xml)
    root = tree.getroot()
    src_dir = src_scene_xml.parent.resolve()
    dst_dir = out_scene_xml.parent.resolve()

    for el in root.iter():
        if el.tag == "include":
            f = el.get("file", "")
            if "cruzr_s2" in f:
                el.set("file", os.path.relpath(robot_xml.resolve(), dst_dir))
            elif f and not Path(f).is_absolute():
                el.set("file", os.path.relpath((src_dir / f).resolve(), dst_dir))
        else:
            f = el.get("file")
            if f and not Path(f).is_absolute():
                abs_p = (src_dir / f).resolve()
                if abs_p.exists():
                    el.set("file", os.path.relpath(abs_p, dst_dir))

    layout = json.loads(src_layout_json.read_text(encoding="utf-8"))
    ref_table_z = float(layout["table_height"])
    floor_z = float(layout["floor_z"])
    dz_tbl = float(table_z_m) - ref_table_z

    wb = root.find("worldbody")
    if wb is None:
        raise RuntimeError(f"Missing <worldbody> in {src_scene_xml}")

    tbl_mu = float(overrides.get("table_friction_mu", 0.1393))
    for g in list(wb.findall("geom")):
        gn = g.get("name", "")
        if gn in SOUTH_STOP_GEOM_NAMES:
            wb.remove(g)
            continue
        if gn == "table_top":
            g.set("friction", f"{tbl_mu:.4f} 0.008 0.001")
        if (
            gn in _TABLE_SHIFT_GEOMS
            or gn.startswith(("chute_floor_col_", "chute_rail_", "left_conv_slat_"))
            or gn == "curved_chute_vis"
        ):
            _shift_geom_pos_z(g, dz_tbl)
        elif gn.startswith(("table_leg_", "left_conv_leg_")):
            _shorten_leg_to_floor(g, dz_tbl, floor_z)

    cam_pos = np.array(
        [base_se2[0] + 0.55, base_se2[1] - 1.15, float(table_z_m) + 1.05],
        dtype=np.float64,
    )
    cam_tgt = np.array([0.92, -0.10, float(table_z_m) + 0.16], dtype=np.float64)
    cam_q = _look_at_quat(cam_pos, cam_tgt)
    existing_cams = {c.get("name") for c in wb.findall("camera")}
    if "front_station_cam" not in existing_cams:
        ET.SubElement(
            wb,
            "camera",
            {
                "name": "front_station_cam",
                "pos": _fmt(cam_pos),
                "quat": _fmt(cam_q),
                "fovy": "50",
            },
        )

    old_tank_pos = np.asarray(layout["tank_pose"], dtype=np.float64)
    old_tank_yaw = float(layout["tank_yaw"])
    new_tank_pos = np.array(
        [tank_xy_yaw[0], tank_xy_yaw[1], float(table_z_m)], dtype=np.float64
    )
    new_tank_yaw = float(tank_xy_yaw[2])
    _transform_tank_elements(wb, old_tank_pos, old_tank_yaw, new_tank_pos, new_tank_yaw)

    for kf in list(root.findall("keyframe")):
        root.remove(kf)
    out_scene_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_scene_xml, encoding="utf-8", xml_declaration=True)

    m_tmp = mujoco.MjModel.from_xml_path(str(out_scene_xml))
    d_tmp = mujoco.MjData(m_tmp)
    mujoco.mj_resetData(m_tmp, d_tmp)

    def _set_joint_and_act(jname: str, aname: str, val: float) -> None:
        jid = mujoco.mj_name2id(m_tmp, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(m_tmp, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        if jid >= 0:
            d_tmp.qpos[m_tmp.jnt_qposadr[jid]] = float(val)
        if aid >= 0:
            d_tmp.ctrl[aid] = float(val)

    _set_joint_and_act("base_x_joint", "base_x_act", base_se2[0])
    _set_joint_and_act("base_y_joint", "base_y_act", base_se2[1])
    _set_joint_and_act("base_yaw_joint", "base_yaw_act", base_se2[2])
    for idx, qv in enumerate(torso_work_q, start=1):
        _set_joint_and_act(
            f"lifter_pitch_{idx}_joint", f"lifter_pitch_{idx}_joint_act", qv
        )

    for side in ("L", "R"):
        f1_jid = mujoco.mj_name2id(
            m_tmp, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_finger1_joint"
        )
        if f1_jid >= 0:
            f_open = float(m_tmp.jnt_range[f1_jid][0])
            _set_joint_and_act(f"{side}_finger1_joint", f"{side}_finger1_act", f_open)
            _set_joint_and_act(f"{side}_finger2_joint", f"{side}_finger2_act", f_open)

    mujoco.mj_forward(m_tmp, d_tmp)
    kf_el = ET.SubElement(root, "keyframe")
    ET.SubElement(
        kf_el,
        "key",
        {
            "name": "home",
            "qpos": _fmt(d_tmp.qpos),
            "ctrl": _fmt(d_tmp.ctrl),
        },
    )
    tree.write(out_scene_xml, encoding="utf-8", xml_declaration=True)

    layout["scene_variant"] = "77cm_front_real2sim"
    layout["table_height"] = round(float(table_z_m), 6)
    layout["table_height_above_floor"] = round(float(table_z_m) - floor_z, 4)
    layout["torso_work_q"] = [round(float(v), 6) for v in torso_work_q]
    layout["initial_base_se2"] = [round(float(v), 6) for v in base_se2]
    layout["default_table_friction"] = round(tbl_mu, 5)
    layout["tank_pose"] = new_tank_pos.round(6).tolist()
    layout["tank_yaw"] = round(new_tank_yaw, 6)
    if "chute" in layout and "top_yz" in layout["chute"]:
        tyz = list(layout["chute"]["top_yz"])
        tyz[1] = round(float(tyz[1]) + dz_tbl, 6)
        layout["chute"]["top_yz"] = tyz
    if "tank_pose_chute_top" in layout and "pos" in layout["tank_pose_chute_top"]:
        tp = list(layout["tank_pose_chute_top"]["pos"])
        tp[2] = round(float(tp[2]) + dz_tbl, 6)
        layout["tank_pose_chute_top"]["pos"] = tp
    for conv_key in ("left_conveyor", "rear_conveyor"):
        if conv_key in layout:
            for zk in ("z_start", "z_mid"):
                if zk in layout[conv_key]:
                    layout[conv_key][zk] = round(
                        float(layout[conv_key][zk]) + dz_tbl, 6
                    )
    if "scrap_bin_center" in layout:
        sbc = list(layout["scrap_bin_center"])
        sbc[2] = round(float(sbc[2]) + dz_tbl, 6)
        layout["scrap_bin_center"] = sbc
    layout["real2sim_physics"] = {
        "source_calib": overrides.get("source_calib", ""),
        "table_friction_mu": round(tbl_mu, 5),
        "pad_friction_mu": round(float(overrides.get("pad_friction_mu", 0.4706)), 5),
        "pad_solref": overrides.get("pad_solref", [0.018, 1.0]),
        "arm_mass_scale": round(float(overrides.get("arm_mass_scale", 1.0)), 6),
        "table_height_above_floor_m": round(float(table_z_m) - floor_z, 4),
    }

    c_y, s_y = math.cos(new_tank_yaw), math.sin(new_tank_yaw)
    for fmeta in layout.get("flex_sides", {}).values():
        verts_local = np.asarray(fmeta["vertices_in_tank"], dtype=np.float64)
        verts_world = np.column_stack(
            [
                c_y * verts_local[:, 0] - s_y * verts_local[:, 1] + new_tank_pos[0],
                s_y * verts_local[:, 0] + c_y * verts_local[:, 1] + new_tank_pos[1],
                verts_local[:, 2] + new_tank_pos[2],
            ]
        )
        fmeta["lip_points_world_init"] = np.round(
            verts_world[fmeta["lip_vertex_indices"]], 6
        ).tolist()
        fmeta["seam_points_world_init"] = np.round(
            verts_world[fmeta["seam_vertex_indices"]], 6
        ).tolist()
        out_t = np.asarray(fmeta["outward_dir_in_tank"], dtype=np.float64)
        fmeta["outward_world_init"] = np.round(
            [c_y * out_t[0] - s_y * out_t[1], s_y * out_t[0] + c_y * out_t[1], 0.0], 6
        ).tolist()

    out_layout_json.write_text(
        json.dumps(layout, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    m = mujoco.MjModel.from_xml_path(str(out_scene_xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    tbl_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    flr_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    actual_h = float(
        m.geom_pos[tbl_gid, 2] + m.geom_size[tbl_gid, 2] - m.geom_pos[flr_gid, 2]
    )
    sh_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_shoulder_pitch_link")
    sh_z = float(d.xpos[sh_bid, 2])
    print(
        f"[scene_77cm_front] compiled workstation scene {out_scene_xml} "
        f"({m.nbody} bodies, {m.njnt} joints, {m.nflex} flexes, {m.ngeom} geoms, {m.ncam} cameras)"
    )
    print(
        f"[scene_77cm_front] table_z={float(table_z_m):.4f} m (above_floor={actual_h:.4f} m), "
        f"L_sh_z={sh_z:.4f} m (sh-tbl={sh_z - float(table_z_m):+.4f} m), "
        f"table_mu={m.geom_friction[tbl_gid, 0]:.4f}, "
        f"home base_se2=({base_se2[0]:.3f}, {base_se2[1]:.3f}, {math.degrees(base_se2[2]):.1f} deg)"
    )
    return layout


def main() -> None:
    """CLI entry point to build the isolated 77 cm front-facing Real2Sim2Real scene."""
    ap = argparse.ArgumentParser(
        description="Build isolated 77 cm front-facing Real2Sim2Real MuJoCo workstation scene."
    )
    ap.add_argument("--src-robot", type=Path, default=DEFAULT_SRC_ROBOT)
    ap.add_argument("--src-scene", type=Path, default=DEFAULT_SRC_SCENE)
    ap.add_argument("--src-layout", type=Path, default=DEFAULT_SRC_LAYOUT)
    ap.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--table-z", type=float, default=DEFAULT_TABLE_Z_M)
    ap.add_argument("--base-x", type=float, default=DEFAULT_BASE_SE2[0])
    ap.add_argument("--base-y", type=float, default=DEFAULT_BASE_SE2[1])
    ap.add_argument(
        "--base-yaw-deg", type=float, default=math.degrees(DEFAULT_BASE_SE2[2])
    )
    ap.add_argument("--tank-x", type=float, default=0.90)
    ap.add_argument("--tank-y", type=float, default=-0.24)
    ap.add_argument("--tank-yaw-deg", type=float, default=0.0)
    ap.add_argument("--no-arm-mass-scale", action="store_true")
    args = ap.parse_args()

    overrides = _load_real2sim_overrides(args.calib_json)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    robot_xml = out_dir / "cruzr_s2_77cm_front.xml"
    scene_xml = out_dir / "tank_deflash_77cm_front.xml"
    layout_json = out_dir / "scene_layout_77cm_front.json"

    build_front_robot_xml(
        src_robot_xml=args.src_robot,
        out_robot_xml=robot_xml,
        overrides=overrides,
        apply_arm_mass_scale=(not args.no_arm_mass_scale),
    )
    build_77cm_front_scene(
        src_scene_xml=args.src_scene,
        src_layout_json=args.src_layout,
        robot_xml=robot_xml,
        out_scene_xml=scene_xml,
        out_layout_json=layout_json,
        overrides=overrides,
        table_z_m=float(args.table_z),
        base_se2=(
            float(args.base_x),
            float(args.base_y),
            math.radians(float(args.base_yaw_deg)),
        ),
        tank_xy_yaw=(
            float(args.tank_x),
            float(args.tank_y),
            math.radians(float(args.tank_yaw_deg)),
        ),
    )


if __name__ == "__main__":
    main()
