# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Build an isolated 95 cm front-facing Real2Sim2Real MuJoCo workstation scene.

Derives ``feibian/tank_deflash/assets/scene_95cm_front/`` from ``assets/latest_gripper_scene/``
and ``real2sim/calib/real2sim_6214_calibrated.json`` without altering existing scenes:

  - Strictly preserves the 95.0 cm factory workbench height (``z_top = 0.817 m``, ``floor_z = -0.133 m``)
    and no ``-Y`` workbench stop blocks (``table_south_stop_l/r`` omitted).
  - Applies Real2Sim 6214 calibrated physics (Probe 2 dry stainless friction ``mu = 0.1393``,
    Probe 3 silicone pad friction ``mu = 0.4706`` & compliance ``solref = [0.018, 1.0]``,
    Probe 4 head/wrist camera extrinsics & FOV, and optional ``arm_mass_scale``).
  - Places Cruzr S2 initially on the ``-Y`` side facing ``+Y`` directly toward the overhead
    curved chute (default ``base_x = 0.90 m``, ``base_y = -1.20 m``, ``base_yaw = +90 deg``),
    with default tank oriented at ``tank_yaw = 0 deg`` so the ``neg_y`` long flash faces ``-Y``.

Usage::

    .venv-sim/bin/python feibian/tank_deflash/build_95cm_front_scene.py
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

DEFAULT_SRC_ROBOT = Path(
    "feibian/tank_deflash/assets/latest_gripper_scene/cruzr_s2_latest_gripper.xml"
)
DEFAULT_SRC_SCENE = Path(
    "feibian/tank_deflash/assets/latest_gripper_scene/tank_deflash_latest_gripper.xml"
)
DEFAULT_SRC_LAYOUT = Path(
    "feibian/tank_deflash/assets/latest_gripper_scene/scene_layout_latest_gripper.json"
)
DEFAULT_CALIB_JSON = Path(
    "feibian/tank_deflash/real2sim/calib/real2sim_6214_calibrated.json"
)
DEFAULT_OUT_DIR = Path("feibian/tank_deflash/assets/scene_95cm_front")

SOUTH_STOP_GEOM_NAMES = ("table_south_stop_l", "table_south_stop_r")
BASE_X_RANGE = (-0.45, 1.65)
BASE_Y_RANGE = (-2.05, 0.25)

# 95 cm front workstation target table footprint: 1.00 m wide (X) x 1.80 m long (Y).
TABLE_WIDTH_X_M = 1.00
TABLE_LENGTH_Y_M = 1.80
TABLE_X_CENTER_M = 0.90
TABLE_Y_FRONT_EDGE_M = -0.82
ORIG_CHUTE_JOIN_Y_M = 0.78


def _fmt(vals: Any) -> str:
    return " ".join(f"{float(v):.6g}" for v in vals)


def _quat_from_z(angle_rad: float) -> np.ndarray:
    half = 0.5 * float(angle_rad)
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(
        out, np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    )
    return out


def _xyaxes_to_quat(xyaxes: Any) -> np.ndarray:
    """Convert MuJoCo 6-element ``xyaxes`` (camera +X, +Y columns) into unit ``[w, x, y, z]`` quat."""
    arr = np.asarray(xyaxes, dtype=np.float64).reshape(6)
    x = arr[:3]
    x = x / max(float(np.linalg.norm(x)), 1e-12)
    y = arr[3:] - float(np.dot(arr[3:], x)) * x
    y = y / max(float(np.linalg.norm(y)), 1e-12)
    z = np.cross(x, y)
    mat = np.column_stack([x, y, z]).reshape(9)
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, mat)
    return q


def _look_at_quat(pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """MuJoCo camera quaternion looking from ``pos`` at ``target`` (-Z forward, +Y up)."""
    z = np.asarray(pos, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    z /= np.linalg.norm(z)
    x = np.cross(np.array([0.0, 0.0, 1.0]), z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(np.array([1.0, 0.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    mat = np.column_stack([x, y, z]).reshape(9)
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, mat)
    return q


def _rebase_relative_files(root: ET.Element, src_dir: Path, dst_dir: Path) -> None:
    """Rewrite relative ``file`` attributes from ``src_dir`` so they resolve cleanly from ``dst_dir``."""
    for el in root.iter():
        f = el.get("file")
        if f and not Path(f).is_absolute():
            abs_p = (src_dir / f).resolve()
            if abs_p.exists():
                el.set("file", os.path.relpath(abs_p, dst_dir))


def _load_real2sim_overrides(calib_path: Path | None) -> dict[str, Any]:
    """Extract Probe 2/3/4 physics and camera parameters while preserving 95 cm tabletop height."""
    if calib_path is None or not calib_path.exists():
        return {}
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    fp = calib.get("field_probes_6214", {})
    p2 = fp.get("probe2_table_friction", {})
    p3 = fp.get("probe3_silicone_pad", {})
    p4h = fp.get("probe4_head_stereo", {}).get("head_left", {})
    p4w = fp.get("probe4_handeye_and_table", {}).get("wrist_cameras", {})

    cams: dict[str, dict[str, Any]] = {}
    if "pos_m" in p4h and "mj_xyaxes" in p4h:
        cams["head_cam"] = {
            "pos": [float(v) for v in p4h["pos_m"]],
            "xyaxes": [float(v) for v in p4h["mj_xyaxes"]],
            "fovy": 80.08,
        }
    for wname in ("L_wrist_cam", "R_wrist_cam"):
        wc = p4w.get(wname, {})
        if "pos_in_pgc_base_m" in wc and "mj_xyaxes" in wc:
            cams[wname] = {
                "pos": [float(v) for v in wc["pos_in_pgc_base_m"]],
                "xyaxes": [float(v) for v in wc["mj_xyaxes"]],
                "fovy": 62.82,
            }

    return {
        "source_calib": str(calib_path),
        "table_friction_mu": float(p2["mu_kinetic"]) if "mu_kinetic" in p2 else 0.1393,
        "pad_friction_mu": float(p3["mu_pad_tank"]) if "mu_pad_tank" in p3 else 0.4706,
        "pad_solref": [
            float(p3.get("recommended_solref_timeconst", 0.018)),
            float(p3.get("recommended_solref_dampratio", 1.0)),
        ],
        "arm_mass_scale": float(calib.get("arm_mass_scale", 1.0)),
        "cameras": cams,
    }


def build_front_robot_xml(
    src_robot_xml: Path,
    out_robot_xml: Path,
    overrides: dict[str, Any],
    *,
    apply_arm_mass_scale: bool = True,
) -> None:
    """Create standalone Cruzr S2 robot MJCF with calibrated silicone/camera/base limits."""
    tree = ET.parse(src_robot_xml)
    root = tree.getroot()
    _rebase_relative_files(
        root, src_robot_xml.parent.resolve(), out_robot_xml.parent.resolve()
    )

    # Remove empty placeholder keyframe so the enclosing scene XML owns the single 'home' keyframe.
    for kf in list(root.findall("keyframe")):
        root.remove(kf)

    # Expand SE(2) planar base range for full -Y corridor stance sweeps.
    bx_str = f"{BASE_X_RANGE[0]:g} {BASE_X_RANGE[1]:g}"
    by_str = f"{BASE_Y_RANGE[0]:g} {BASE_Y_RANGE[1]:g}"
    for j in root.iter("joint"):
        jn = j.get("name", "")
        if jn == "base_x_joint":
            j.set("range", bx_str)
        elif jn == "base_y_joint":
            j.set("range", by_str)
    for a in root.iter("position"):
        an = a.get("name", "")
        if an == "base_x_act":
            a.set("ctrlrange", bx_str)
        elif an == "base_y_act":
            a.set("ctrlrange", by_str)

    # Apply calibrated silicone pad friction & compliance (keep inner metal jaw teeth crisp at 0.008).
    pad_mu = overrides.get("pad_friction_mu")
    pad_sr = overrides.get("pad_solref")
    _silicone_solref_tokens = (
        "silicone",
        "side_palm_pad",
        "palm_pad",
        "sponge",
        "nose_bumper",
        "dorsal_bumper",
        "side_bumper",
    )
    _metal_jaw_tokens = ("serrated", "hook_tip", "_root_col", "_shank_col")
    for g in root.iter("geom"):
        if g.get("contype", "1") == "0":
            continue
        gn = (g.get("name") or "").lower()
        if pad_sr is not None:
            if any(tok in gn for tok in _silicone_solref_tokens):
                g.set("solref", f"{pad_sr[0]:.4g} {pad_sr[1]:.4g}")
            elif any(tok in gn for tok in _metal_jaw_tokens):
                g.set("solref", "0.008 1")
        if pad_mu is not None and ("side_palm_pad" in gn or "_silicone_" in gn):
            g.set("friction", f"{pad_mu:.4f} 0.015 0.002")

    # Apply calibrated real arm mass scale (automatically gravity-compensated by TankDeflashTask).
    arm_mass_scale = (
        float(overrides.get("arm_mass_scale", 1.0)) if apply_arm_mass_scale else 1.0
    )
    if abs(arm_mass_scale - 1.0) > 1e-6:
        for b in root.iter("body"):
            bname = b.get("name", "")
            if not bname.startswith(("L_", "R_")):
                continue
            inert = b.find("inertial")
            if inert is not None and inert.get("mass"):
                inert.set("mass", f"{float(inert.get('mass')) * arm_mass_scale:.6g}")
                if inert.get("diaginertia"):
                    vals = [
                        float(v) * arm_mass_scale
                        for v in inert.get("diaginertia").split()
                    ]
                    inert.set("diaginertia", _fmt(vals))
                if inert.get("fullinertia"):
                    vals = [
                        float(v) * arm_mass_scale
                        for v in inert.get("fullinertia").split()
                    ]
                    inert.set("fullinertia", _fmt(vals))
            for g in b.findall("geom"):
                if g.get("mass") and float(g.get("mass")) > 0.0:
                    g.set("mass", f"{float(g.get('mass')) * arm_mass_scale:.6g}")

    # Apply calibrated 6214 camera extrinsics & FOV.
    cams = overrides.get("cameras", {})
    for c in root.iter("camera"):
        cname = c.get("name", "")
        if cname not in cams:
            continue
        ce = cams[cname]
        c.set("pos", _fmt(ce["pos"]))
        c.set("fovy", f"{float(ce['fovy']):.2f}")
        if "xyaxes" in ce:
            q = _xyaxes_to_quat(ce["xyaxes"])
            c.attrib.pop("xyaxes", None)
            c.set("quat", _fmt(q))

    out_robot_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_robot_xml, encoding="utf-8", xml_declaration=True)
    m = mujoco.MjModel.from_xml_path(str(out_robot_xml))
    print(
        f"[scene_95cm_front] compiled robot {out_robot_xml} ({m.nbody} bodies, {m.njnt} joints, {m.ngeom} geoms)"
    )


def _transform_tank_elements(
    wb: ET.Element,
    old_tank_pos: np.ndarray,
    old_tank_yaw: float,
    new_tank_pos: np.ndarray,
    new_tank_yaw: float,
) -> None:
    """Rigidly transform tank body, flexcomps, clip bosses, and bolsters to the new default pose."""
    dyaw = float(new_tank_yaw - old_tank_yaw)
    c_d, s_d = math.cos(dyaw), math.sin(dyaw)
    q_delta = _quat_from_z(dyaw)

    def _xform_pos(pos_str: str) -> str:
        p = np.asarray([float(v) for v in pos_str.split()], dtype=np.float64)
        rel = p - old_tank_pos
        rx = c_d * rel[0] - s_d * rel[1]
        ry = s_d * rel[0] + c_d * rel[1]
        return _fmt(
            [new_tank_pos[0] + rx, new_tank_pos[1] + ry, new_tank_pos[2] + rel[2]]
        )

    def _xform_quat(quat_str: str) -> str:
        q0 = np.asarray([float(v) for v in quat_str.split()], dtype=np.float64)
        return _fmt(_quat_mul(q_delta, q0))

    for el in list(wb.findall("body")) + list(wb.findall("flexcomp")):
        name = el.get("name", "")
        if name == "tank" or name.startswith(("flash_", "clip_boss_", "negx_bolster")):
            if el.get("pos"):
                el.set("pos", _xform_pos(el.get("pos")))
            if el.get("quat"):
                el.set("quat", _xform_quat(el.get("quat")))


def build_front_scene(
    src_scene_xml: Path,
    src_layout_json: Path,
    robot_xml: Path,
    out_scene_xml: Path,
    out_layout_json: Path,
    overrides: dict[str, Any],
    *,
    base_se2: tuple[float, float, float],
    tank_xy_yaw: tuple[float, float, float],
) -> dict[str, Any]:
    """Create 95 cm front-facing workstation XML, home keyframe, and layout JSON."""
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
    table_top_z = float(layout["table_height"])
    floor_z = float(layout["floor_z"])
    assert abs((table_top_z - floor_z) - 0.95) < 1e-4, (
        f"Expected 95.0 cm table above floor, got {table_top_z - floor_z:.4f} m"
    )

    wb = root.find("worldbody")
    if wb is None:
        raise RuntimeError(f"Missing <worldbody> in {src_scene_xml}")

    # Guarantee -Y workbench stops are removed, resize table to 1.00 m (X) x 1.80 m (Y)
    # centered on x=0.90 keeping front edge at y=-0.82, shift +Y chute/gantry to match,
    # and apply Probe-2 calibrated table friction.
    tbl_mu = float(overrides.get("table_friction_mu", 0.1393))
    hx = 0.5 * TABLE_WIDTH_X_M
    hy = 0.5 * TABLE_LENGTH_Y_M
    tx_c = TABLE_X_CENTER_M
    ty_front = TABLE_Y_FRONT_EDGE_M
    ty_back = ty_front + TABLE_LENGTH_Y_M
    ty_c = 0.5 * (ty_front + ty_back)
    chute_dy = ty_back - ORIG_CHUTE_JOIN_Y_M  # +0.20 m
    chute_half_w = 0.49  # 0.98 m inner chute width flush with 1.00 m tabletop

    table_overrides: dict[str, tuple[list[float], list[float] | None]] = {
        "table_top": ([tx_c, ty_c, 0.802], [hx, hy, 0.015]),
        "table_apron": ([tx_c, ty_c, 0.762], [hx - 0.04, hy - 0.04, 0.025]),
        "table_leg_fl": (
            [tx_c - hx + 0.06, ty_back - 0.08, 0.3295],
            [0.03, 0.03, 0.4625],
        ),
        "table_leg_fr": (
            [tx_c - hx + 0.06, ty_front + 0.08, 0.3295],
            [0.03, 0.03, 0.4625],
        ),
        "table_leg_bl": (
            [tx_c + hx - 0.06, ty_back - 0.08, 0.3295],
            [0.03, 0.03, 0.4625],
        ),
        "table_leg_br": (
            [tx_c + hx - 0.06, ty_front + 0.08, 0.3295],
            [0.03, 0.03, 0.4625],
        ),
        "table_bar_l": ([tx_c, ty_back - 0.08, 0.027], [hx - 0.06, 0.02, 0.02]),
        "table_bar_r": ([tx_c, ty_front + 0.08, 0.027], [hx - 0.06, 0.02, 0.02]),
        "table_front_rail": (
            [tx_c - hx - 0.012, ty_c, 0.795],
            [0.014, hy + 0.01, 0.020],
        ),
    }
    estop_dx = (tx_c - hx) - 0.34  # +0.06 m to track -X table edge
    estop_names = {
        "estop_box_body",
        "estop_yellow_plate",
        "estop_red_btn",
        "cycle_green_btn",
        "cycle_orange_btn",
    }
    chute_shift_prefixes = (
        "gantry_",
        "chute_warning_sign",
        "press_enclosure_",
    )

    for g in list(wb.findall("geom")):
        gn = g.get("name", "")
        if gn in SOUTH_STOP_GEOM_NAMES:
            wb.remove(g)
            continue
        if gn in table_overrides:
            pos_v, size_v = table_overrides[gn]
            g.set("pos", _fmt(pos_v))
            if size_v is not None:
                g.set("size", _fmt(size_v))
            if gn == "table_top":
                g.set("friction", f"{tbl_mu:.4f} 0.008 0.001")
        elif gn in estop_names:
            p = [float(v) for v in g.get("pos", "0 0 0").split()]
            p[0] += estop_dx
            g.set("pos", _fmt(p))
        elif gn == "curved_chute_vis":
            p = [float(v) for v in g.get("pos", "0 0 0").split()]
            p[1] += chute_dy
            g.set("pos", _fmt(p))
        elif gn.startswith("chute_floor_col_"):
            p = [float(v) for v in g.get("pos", "0 0 0").split()]
            s = [float(v) for v in g.get("size", "0.53 0.03 0.016").split()]
            p[0] = tx_c
            p[1] += chute_dy
            s[0] = chute_half_w
            g.set("pos", _fmt(p))
            g.set("size", _fmt(s))
        elif gn.startswith("chute_rail_l_col_"):
            p = [float(v) for v in g.get("pos", "0 0 0").split()]
            p[0] = tx_c - chute_half_w - 0.011
            p[1] += chute_dy
            g.set("pos", _fmt(p))
        elif gn.startswith("chute_rail_r_col_"):
            p = [float(v) for v in g.get("pos", "0 0 0").split()]
            p[0] = tx_c + chute_half_w + 0.011
            p[1] += chute_dy
            g.set("pos", _fmt(p))
        elif gn.startswith(chute_shift_prefixes):
            p = [float(v) for v in g.get("pos", "0 0 0").split()]
            p[1] += chute_dy
            g.set("pos", _fmt(p))

    for lt in wb.findall("light"):
        if lt.get("name") == "chute_glare_bay":
            p = [float(v) for v in lt.get("pos", "0 0 0").split()]
            p[1] += chute_dy
            lt.set("pos", _fmt(p))

    # Add a clear front-facing inspection camera behind/above the -Y robot looking toward +Y chute.
    cam_pos = np.array(
        [base_se2[0] + 0.55, base_se2[1] - 1.15, table_top_z + 1.05], dtype=np.float64
    )
    cam_tgt = np.array([0.92, -0.10, table_top_z + 0.16], dtype=np.float64)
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

    # Rotate default tank + flexcomps + bosses to face the -Y robot (tank_yaw = 0 deg -> neg_y flash faces -Y).
    old_tank_pos = np.asarray(layout["tank_pose"], dtype=np.float64)
    old_tank_yaw = float(layout["tank_yaw"])
    new_tank_pos = np.array(
        [tank_xy_yaw[0], tank_xy_yaw[1], table_top_z], dtype=np.float64
    )
    new_tank_yaw = float(tank_xy_yaw[2])
    _transform_tank_elements(wb, old_tank_pos, old_tank_yaw, new_tank_pos, new_tank_yaw)

    # First pass write so MuJoCo can compute exact full-model qpos/ctrl sizes for the 'home' keyframe.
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

    # Open grippers cleanly in home keyframe.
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

    # Update layout JSON metadata to reflect 1.00 m x 1.80 m x 0.95 m front-facing Real2Sim2Real configuration.
    layout["scene_variant"] = "95cm_front_real2sim"
    layout["initial_base_se2"] = [round(float(v), 6) for v in base_se2]
    layout["default_table_friction"] = round(tbl_mu, 5)
    layout["table_height_above_floor"] = round(table_top_z - floor_z, 4)
    layout["table_front"] = round(tx_c - hx, 4)
    layout["table_depth"] = round(TABLE_WIDTH_X_M, 4)
    layout["table_width"] = round(TABLE_LENGTH_Y_M, 4)
    layout["table_y_range"] = [round(ty_front, 4), round(ty_back, 4)]
    if "chute" in layout and isinstance(layout["chute"], dict):
        layout["chute"]["join_y"] = round(ty_back, 4)
        layout["chute"]["x_center"] = round(tx_c, 4)
        layout["chute"]["inner_width"] = round(2.0 * chute_half_w, 4)
        if "top_yz" in layout["chute"]:
            layout["chute"]["top_yz"] = [
                round(float(layout["chute"]["top_yz"][0]) + chute_dy, 4),
                float(layout["chute"]["top_yz"][1]),
            ]
    if "tank_pose_chute_top" in layout and isinstance(
        layout["tank_pose_chute_top"], dict
    ):
        cp = [float(v) for v in layout["tank_pose_chute_top"]["pos"]]
        cp[1] = round(cp[1] + chute_dy, 6)
        layout["tank_pose_chute_top"]["pos"] = cp
    layout["tank_pose"] = new_tank_pos.round(6).tolist()
    layout["tank_yaw"] = round(new_tank_yaw, 6)
    layout["real2sim_physics"] = {
        "source_calib": overrides.get("source_calib", ""),
        "table_friction_mu": round(tbl_mu, 5),
        "pad_friction_mu": round(float(overrides.get("pad_friction_mu", 0.4706)), 5),
        "pad_solref": overrides.get("pad_solref", [0.018, 1.0]),
        "arm_mass_scale": round(float(overrides.get("arm_mass_scale", 1.0)), 6),
        "table_height_preserved_m": round(table_top_z - floor_z, 4),
    }

    # Update initial world lip/seam/outward vectors in layout_flex for the rotated default tank pose.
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

    # Final verification compile & home-keyframe check.
    m = mujoco.MjModel.from_xml_path(str(out_scene_xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    tbl_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    flr_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    actual_h = float(
        m.geom_pos[tbl_gid, 2] + m.geom_size[tbl_gid, 2] - m.geom_pos[flr_gid, 2]
    )
    print(
        f"[scene_95cm_front] compiled workstation scene {out_scene_xml} "
        f"({m.nbody} bodies, {m.njnt} joints, {m.nflex} flexes, {m.ngeom} geoms, {m.ncam} cameras)"
    )
    print(
        f"[scene_95cm_front] table_height={actual_h:.4f} m, table_mu={m.geom_friction[tbl_gid, 0]:.4f}, "
        f"home base_se2=({base_se2[0]:.3f}, {base_se2[1]:.3f}, {math.degrees(base_se2[2]):.1f} deg), "
        f"tank_pos={new_tank_pos.round(3).tolist()} yaw={math.degrees(new_tank_yaw):.1f} deg"
    )
    return layout


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build isolated 95 cm front-facing Real2Sim2Real MuJoCo workstation scene."
    )
    ap.add_argument("--src-robot", type=Path, default=DEFAULT_SRC_ROBOT)
    ap.add_argument("--src-scene", type=Path, default=DEFAULT_SRC_SCENE)
    ap.add_argument("--src-layout", type=Path, default=DEFAULT_SRC_LAYOUT)
    ap.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument(
        "--base-x",
        type=float,
        default=0.90,
        help="Initial robot base X (aligned to chute x=0.90)",
    )
    ap.add_argument(
        "--base-y",
        type=float,
        default=-1.242,
        help="Initial robot base Y on -Y side (8 cm safe standoff outside y=-0.82)",
    )
    ap.add_argument(
        "--base-yaw-deg",
        type=float,
        default=90.0,
        help="Initial robot base yaw in deg (+90 faces +Y chute directly)",
    )
    ap.add_argument("--tank-x", type=float, default=0.90)
    ap.add_argument("--tank-y", type=float, default=-0.24)
    ap.add_argument("--tank-yaw-deg", type=float, default=0.0)
    ap.add_argument("--no-arm-mass-scale", action="store_true")
    args = ap.parse_args()

    overrides = _load_real2sim_overrides(args.calib_json)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    robot_xml = out_dir / "cruzr_s2_95cm_front.xml"
    scene_xml = out_dir / "tank_deflash_95cm_front.xml"
    layout_json = out_dir / "scene_layout_95cm_front.json"

    build_front_robot_xml(
        src_robot_xml=args.src_robot,
        out_robot_xml=robot_xml,
        overrides=overrides,
        apply_arm_mass_scale=(not args.no_arm_mass_scale),
    )
    build_front_scene(
        src_scene_xml=args.src_scene,
        src_layout_json=args.src_layout,
        robot_xml=robot_xml,
        out_scene_xml=scene_xml,
        out_layout_json=layout_json,
        overrides=overrides,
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
