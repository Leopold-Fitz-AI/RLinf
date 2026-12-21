# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Post-calibration end-to-end Real2Sim verification on Dec-14 6214 MCAPs (contact force + 3-camera overlay)."""

from __future__ import annotations

import json
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from feibian.tank_deflash.real2sim.mcap_loader import (
    ARM_IDS,
    DEFAULT_STEREO_CALIB_PATH,
    REAL_JOINT_NAMES,
    RealEpisode,
    StereoLeftUndistorter,
    decode_h264_rgb,
    load_real_episode,
)
from feibian.tank_deflash.real2sim.mit_controller import (
    DEFAULT_ROBOT_XML,
    DEFAULT_SCENE_XML,
    PHASE4_ARM_KD,
    PHASE4_ARM_KP,
    PHASE4_ARM_TORQUE_LIMIT,
    GripperDelayFilter,
    SimBindings,
    SysIdParams,
    apply_dynamics_in_place,
    build_real2sim_model,
    load_calibrated_sysid_params,
    map_real_grip_to_finger_q,
)
from feibian.tank_deflash.real2sim.replay_align import (
    ARTIFACT_DIR,
    DEFAULT_MCAP_DIR,
    DEFAULT_OUT_DIR,
)
from feibian.tank_deflash.real2sim.run_compliant_contact_calib import (
    lowpass_1pole_clean,
)
from feibian.tank_deflash.real2sim.run_contact_and_visual_check import (
    build_rigid_tank_scene_xml,
)
from feibian.tank_deflash.real2sim.run_field_probe_ingest import compensate_ft_world

CALIB_DIR = Path(__file__).resolve().parent / "calib"
CALIB_JSON = CALIB_DIR / "real2sim_6214_calibrated.json"
FT_GRAVITY_JSON = CALIB_DIR / "ft_gravity_6214.json"


def build_calibrated_scene_xml(
    src_xml: Path,
    dst_xml: Path,
    *,
    tank_x: float,
    tank_y: float = 0.0,
    tank_yaw_deg: float = 0.0,
    table_z_m: float = 0.6365,
    keep_flexcomp: bool = False,
    fix_tank_body: bool = False,
) -> Path:
    """Create scene XML with tank shifted in XY/yaw while leaving Z at XML default (0.817) for SysIdParams.table_z_m."""
    if not keep_flexcomp:
        build_rigid_tank_scene_xml(src_xml, dst_xml)
    else:
        tree = ET.parse(src_xml)
        root = tree.getroot()
        src_dir = src_xml.parent.resolve()
        for inc in root.findall(".//include"):
            f = inc.attrib.get("file", "")
            if f and not Path(f).is_absolute():
                inc.attrib["file"] = str((src_dir / f).resolve())
        for comp in root.findall(".//compiler"):
            for attr in ("meshdir", "texturedir"):
                if attr in comp.attrib and not Path(comp.attrib[attr]).is_absolute():
                    comp.attrib[attr] = str((src_dir / comp.attrib[attr]).resolve())
        for elem in list(root.findall(".//asset/mesh")) + list(
            root.findall(".//asset/texture")
        ):
            f = elem.attrib.get("file", "")
            if f and not Path(f).is_absolute():
                elem.attrib["file"] = str((src_dir / f).resolve())
        for fc in root.findall(".//flexcomp"):
            f = fc.attrib.get("file", "")
            if f and not Path(f).is_absolute():
                fc.attrib["file"] = str((src_dir / f).resolve())
        dst_xml.parent.mkdir(parents=True, exist_ok=True)
        tree.write(dst_xml, encoding="utf-8")

    tree = ET.parse(dst_xml)
    root = tree.getroot()
    dx = tank_x - 0.94
    dy = tank_y - 0.0
    yaw_rad = math.radians(tank_yaw_deg)
    c_y, s_y = math.cos(yaw_rad), math.sin(yaw_rad)
    # Default tank quat in XML is (0.707107, 0, 0, -0.707107) -> yaw = -90 deg
    q_yaw = np.array(
        [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float64
    )

    def _rot_xy_around_tank(px: float, py: float) -> tuple[float, float]:
        rx, ry = px - 0.94, py - 0.0
        return 0.94 + dx + (c_y * rx - s_y * ry), 0.0 + dy + (s_y * rx + c_y * ry)

    def _mul_quat(q_str: str) -> str:
        q0 = np.asarray([float(v) for v in q_str.split()], dtype=np.float64)
        q_out = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(q_out, q_yaw, q0)
        return " ".join(f"{v:.6f}" for v in q_out)

    wb = root.find("worldbody")
    if wb is not None:
        for b in wb.findall("body"):
            bname = b.attrib.get("name", "")
            if bname == "tank" or bname.startswith(("clip_boss", "negx_bolster")):
                pos = [float(v) for v in b.attrib.get("pos", "0 0 0").split()]
                nx, ny = _rot_xy_around_tank(pos[0], pos[1])
                b.attrib["pos"] = f"{nx:.6f} {ny:.6f} {pos[2]:.6f}"
                if abs(tank_yaw_deg) > 1e-6 and "quat" in b.attrib:
                    b.attrib["quat"] = _mul_quat(b.attrib["quat"])
        for fc in wb.findall("flexcomp"):
            pos = [float(v) for v in fc.attrib.get("pos", "0 0 0").split()]
            nx, ny = _rot_xy_around_tank(pos[0], pos[1])
            fc.attrib["pos"] = f"{nx:.6f} {ny:.6f} {pos[2]:.6f}"
            if abs(tank_yaw_deg) > 1e-6 and "quat" in fc.attrib:
                fc.attrib["quat"] = _mul_quat(fc.attrib["quat"])
        if fix_tank_body:
            for b in wb.findall("body"):
                if b.attrib.get("name") == "tank":
                    for fj in list(b.findall("freejoint")):
                        b.remove(fj)
    tree.write(dst_xml, encoding="utf-8")
    return dst_xml


def compute_real_external_ft_world(
    ep: RealEpisode,
    ft_calib: dict[str, Any],
    kin_model: mujoco.MjModel,
    kin_data: mujoco.MjData,
    kin_qadr: list[int],
    kin_sids: dict[str, int],
) -> dict[str, np.ndarray]:
    """Compute Probe-1 gravity- and affine-compensated 3D external contact force in world frame at state_t."""
    eval_t = ep.state_t
    n = len(eval_t)
    out: dict[str, np.ndarray] = {}
    for side in ("L", "R"):
        ft_raw = np.column_stack(
            [
                np.interp(eval_t, ep.ft_t[side], ep.ft_wrench[side][:, k])
                for k in range(6)
            ]
        )
        f_world = np.zeros((n, 3), dtype=np.float64)
        for i in range(n):
            f_world[i] = compensate_ft_world(
                ep.state_q[i],
                ft_raw[i],
                ft_calib[side],
                kin_model,
                kin_data,
                kin_qadr,
                kin_sids[side],
            )
        # Remove tiny residual constant drift over initial 0.5 s free-space hold if still hovering
        t_rel = eval_t - eval_t[0]
        tare = (t_rel >= 0.10) & (t_rel <= 0.50)
        if int(np.sum(tare)) >= 5:
            med0 = np.median(f_world[tare], axis=0)
            if float(np.linalg.norm(med0)) < 8.0:
                f_world = f_world - med0
        out[side] = f_world
    return out


def sum_gripper_contact_force_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    side_body_ids: dict[str, set[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Sum exact gravity-free MuJoCo contact force acting ON L and R gripper subtrees in world frame."""
    f_l = np.zeros(3, dtype=np.float64)
    f_r = np.zeros(3, dtype=np.float64)
    cf = np.zeros(6, dtype=np.float64)
    for ci in range(data.ncon):
        con = data.contact[ci]
        b1 = int(model.geom_bodyid[con.geom1])
        b2 = int(model.geom_bodyid[con.geom2])
        in_l1, in_l2 = b1 in side_body_ids["L"], b2 in side_body_ids["L"]
        in_r1, in_r2 = b1 in side_body_ids["R"], b2 in side_body_ids["R"]
        if not (in_l1 or in_l2 or in_r1 or in_r2):
            continue
        if (in_l1 and in_l2) or (in_r1 and in_r2):
            continue
        mujoco.mj_contactForce(model, data, ci, cf)
        # cf[:3] is force in contact frame exerted by geom1 ON geom2; frame rows are contact axes in world
        f_world_on_2 = con.frame.reshape(3, 3).T @ cf[:3]
        if in_l2:
            f_l += f_world_on_2
        elif in_l1:
            f_l -= f_world_on_2
        if in_r2:
            f_r += f_world_on_2
        elif in_r1:
            f_r -= f_world_on_2
    return f_l, f_r


def replay_calibrated_episode(
    ep: RealEpisode,
    b: SimBindings,
    params: SysIdParams,
    tau_bias_14: np.ndarray,
    real_f_world: dict[str, np.ndarray],
) -> dict[str, Any]:
    """500 Hz MIT replay comparing Probe-1 gravity-free real F/T against MuJoCo contact force."""
    model, data = b.model, b.data
    apply_dynamics_in_place(b, params)
    mujoco.mj_resetData(model, data)

    q0 = ep.state_q[0]
    data.qpos[b.joint_qadr] = q0
    data.qvel[b.joint_vadr] = 0.0
    for k in range(3):
        data.qpos[b.base_qadr[k]] = params.base_xy_yaw[k]
        data.ctrl[b.base_act[k]] = params.base_xy_yaw[k]
    for jid, aid in b.non_arm_act_id.items():
        data.ctrl[aid] = float(q0[jid])

    dt = float(model.opt.timestep)
    grip_flt = {
        s: GripperDelayFilter(params.gripper_dynamics, dt_s=dt) for s in ("L", "R")
    }
    for side in ("L", "R"):
        g0 = float(ep.grip_state_pos[side][0]) if len(ep.grip_state_pos[side]) else 0.05
        grip_flt[side].reset(g0)
        qf = map_real_grip_to_finger_q(g0, b.finger_open, b.finger_closed)
        data.qpos[b.finger_qadr[side][0]] = qf
        data.qpos[b.finger_qadr[side][1]] = qf
        data.ctrl[b.finger_act[side][0]] = qf
        data.ctrl[b.finger_act[side][1]] = qf
    mujoco.mj_forward(model, data)

    side_body_ids = {
        s: {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_{bn}")
            for bn in ("pgc_base_link", "finger1_link", "finger2_link", "sixforce_link")
        }
        for s in ("L", "R")
    }

    eval_t = ep.state_t
    eval_q_real = ep.state_q[:, list(ARM_IDS)]
    n_eval = len(eval_t)
    kp_14 = ep.cmd_kp if np.all(ep.cmd_kp > 0) else PHASE4_ARM_KP
    kd_14 = ep.cmd_kd if np.all(ep.cmd_kd > 0) else PHASE4_ARM_KD

    sim_q = np.zeros((n_eval, 14), dtype=np.float64)
    sim_f_l = np.zeros((n_eval, 3), dtype=np.float64)
    sim_f_r = np.zeros((n_eval, 3), dtype=np.float64)

    cmd_idx = 0
    n_cmd = len(ep.cmd_t)
    gc_idx = {"L": 0, "R": 0}
    grip_target = {
        s: float(ep.grip_state_pos[s][0]) if len(ep.grip_state_pos[s]) else 0.05
        for s in ("L", "R")
    }
    t_sim = float(eval_t[0])
    arm_qadr, arm_vadr, arm_act = b.arm_qadr, b.arm_vadr, b.arm_act_id

    for i_ev in range(n_eval):
        target_t = float(eval_t[i_ev])
        f_acc_l = np.zeros(3, dtype=np.float64)
        f_acc_r = np.zeros(3, dtype=np.float64)
        n_sub = 0
        while t_sim + 0.5 * dt < target_t:
            while cmd_idx + 1 < n_cmd and ep.cmd_t[cmd_idx + 1] <= t_sim:
                cmd_idx += 1
            for side in ("L", "R"):
                gct = ep.grip_cmd_t[side]
                while gc_idx[side] < len(gct) and gct[gc_idx[side]] <= t_sim:
                    grip_target[side] = float(ep.grip_cmd_pos[side][gc_idx[side]])
                    gc_idx[side] += 1
                g_pos = grip_flt[side].step(grip_target[side], dt)
                qf = map_real_grip_to_finger_q(g_pos, b.finger_open, b.finger_closed)
                data.ctrl[b.finger_act[side][0]] = qf
                data.ctrl[b.finger_act[side][1]] = qf
            mujoco.mj_step1(model, data)
            q = data.qpos[arm_qadr]
            dq = data.qvel[arm_vadr]
            tau = (
                kp_14 * (ep.cmd_q[cmd_idx] - q)
                + kd_14 * (ep.cmd_dq[cmd_idx] - dq)
                + ep.cmd_tau[cmd_idx]
                + tau_bias_14
            )
            data.ctrl[arm_act] = np.clip(
                tau, -PHASE4_ARM_TORQUE_LIMIT, PHASE4_ARM_TORQUE_LIMIT
            )
            mujoco.mj_step2(model, data)
            fl_s, fr_s = sum_gripper_contact_force_world(model, data, side_body_ids)
            f_acc_l += fl_s
            f_acc_r += fr_s
            n_sub += 1
            t_sim += dt

        sim_q[i_ev] = data.qpos[arm_qadr]
        if n_sub > 0:
            sim_f_l[i_ev] = f_acc_l / n_sub
            sim_f_r[i_ev] = f_acc_r / n_sub

    dt_ev = float(np.median(np.diff(eval_t))) if n_eval > 1 else 0.02
    sim_f_l_lp = lowpass_1pole_clean(sim_f_l, dt_ev, cutoff_hz=8.0, skip_n=3)
    sim_f_r_lp = lowpass_1pole_clean(sim_f_r, dt_ev, cutoff_hz=8.0, skip_n=3)

    t_rel = eval_t - eval_t[0]
    eval_mask = t_rel >= 0.15
    real_mag = {s: np.linalg.norm(real_f_world[s], axis=1) for s in ("L", "R")}
    sim_mag = {
        "L": np.linalg.norm(sim_f_l_lp, axis=1),
        "R": np.linalg.norm(sim_f_r_lp, axis=1),
    }

    free_mask = eval_mask & (real_mag["L"] < 5.0) & (real_mag["R"] < 5.0)
    q_err_all = np.abs(sim_q[eval_mask] - eval_q_real[eval_mask])
    q_err_free = (
        np.abs(sim_q[free_mask] - eval_q_real[free_mask])
        if int(np.sum(free_mask)) >= 10
        else q_err_all
    )

    ft_metrics: dict[str, Any] = {}
    for side in ("L", "R"):
        rn = real_mag[side][eval_mask]
        sn = sim_mag[side][eval_mask]
        r_corr = (
            float(np.corrcoef(rn, sn)[0, 1])
            if np.std(rn) > 1e-6 and np.std(sn) > 1e-6
            else 0.0
        )
        r_pk, s_pk = float(np.max(rn)), float(np.max(sn))
        r_p95, s_p95 = float(np.percentile(rn, 95)), float(np.percentile(sn, 95))
        ft_metrics[side] = {
            "real_peak_n": round(r_pk, 1),
            "sim_peak_n": round(s_pk, 1),
            "peak_rel_err_pct": round(100.0 * abs(s_pk - r_pk) / max(1.0, r_pk), 1),
            "real_p95_n": round(r_p95, 1),
            "sim_p95_n": round(s_p95, 1),
            "p95_rel_err_pct": round(100.0 * abs(s_p95 - r_p95) / max(1.0, r_p95), 1),
            "corr_r": round(r_corr, 3),
        }

    return {
        "episode": ep.name,
        "free_q_p50_rad": round(float(np.median(q_err_free)), 4),
        "free_q_p95_rad": round(float(np.percentile(q_err_free, 95)), 4),
        "all_q_p50_rad": round(float(np.median(q_err_all)), 4),
        "all_q_p95_rad": round(float(np.percentile(q_err_all, 95)), 4),
        "ft": ft_metrics,
        "series": {
            "t": eval_t,
            "real_ft_L": real_mag["L"],
            "sim_ft_L": sim_mag["L"],
            "real_ft_R": real_mag["R"],
            "sim_ft_R": sim_mag["R"],
        },
    }


def _edge_map(rgb: np.ndarray, blur_k: int = 9, sigma: float = 2.5) -> np.ndarray:
    import cv2

    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(g, 50, 125)
    return cv2.GaussianBlur(e.astype(np.float32), (blur_k, blur_k), sigma)


def _ncc_shift_px(
    real_rgb: np.ndarray, sim_rgb: np.ndarray, scale_to_native: float = 2.0
) -> dict[str, float]:
    import cv2

    re = _edge_map(real_rgb)
    se = _edge_map(sim_rgb)
    margin = 24
    h, w = re.shape
    tpl = se[margin : h - margin, margin : w - margin]
    res = cv2.matchTemplate(re, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    dx = float(max_loc[0] - margin)
    dy = float(max_loc[1] - margin)
    re_n = re / (float(np.linalg.norm(re)) + 1e-6)
    se_n = se / (float(np.linalg.norm(se)) + 1e-6)
    return {
        "edge_overlap": round(float(np.sum(re_n * se_n)), 4),
        "shift_norm_px": round(float(math.hypot(dx, dy) * scale_to_native), 1),
        "dx_px": round(float(dx * scale_to_native), 1),
        "dy_px": round(float(dy * scale_to_native), 1),
        "resp": round(float(max_val), 3),
    }


def verify_visual_3cam_blind(
    ep_blind: RealEpisode,
    params: SysIdParams,
    scene_xml: Path,
    t_sample_s: float = 12.0,
) -> tuple[dict[str, Any], Path]:
    """Render all 3 calibrated cameras on blind ep001 with ZERO heuristic tweaks and save overlay strip."""
    import cv2

    undist = StereoLeftUndistorter.from_json(
        DEFAULT_STEREO_CALIB_PATH,
        top_crop_frac=0.28,
        side_crop_frac=0.298,
        isotropic=True,
    )
    b = build_real2sim_model(
        SysIdParams(
            controller_mode="xml_default",
            table_z_m=params.table_z_m,
            table_friction=params.table_friction,
            camera_extrinsics=params.camera_extrinsics,
            robot_only=False,
        ),
        scene_xml=scene_xml,
    )
    model, data = b.model, b.data

    s_idx = int(np.argmin(np.abs(ep_blind.state_t - t_sample_s)))
    q20 = ep_blind.state_q[s_idx]
    gl = float(
        ep_blind.grip_state_pos["L"][
            np.argmin(np.abs(ep_blind.grip_state_t["L"] - t_sample_s))
        ]
    )
    gr = float(
        ep_blind.grip_state_pos["R"][
            np.argmin(np.abs(ep_blind.grip_state_t["R"] - t_sample_s))
        ]
    )

    mujoco.mj_resetData(model, data)
    data.qpos[b.joint_qadr] = q20
    for k in range(3):
        data.qpos[b.base_qadr[k]] = 0.0
    for side, gm in (("L", gl), ("R", gr)):
        qf = map_real_grip_to_finger_q(gm, b.finger_open, b.finger_closed)
        data.qpos[b.finger_qadr[side][0]] = qf
        data.qpos[b.finger_qadr[side][1]] = qf
    mujoco.mj_forward(model, data)

    rend_head = mujoco.Renderer(model, height=360, width=640)
    rend_wrist = mujoco.Renderer(model, height=240, width=320)

    metrics: dict[str, Any] = {}
    real_imgs: dict[str, np.ndarray] = {}
    sim_imgs: dict[str, np.ndarray] = {}

    for cam in ("head_cam", "L_wrist_cam", "R_wrist_cam"):
        ci = int(np.argmin(np.abs(ep_blind.cam_t[cam] - t_sample_s)))
        raw = decode_h264_rgb(ep_blind.cam_h264[cam][ci])
        if cam == "head_cam":
            real_crop = undist.undistort_and_crop(raw)
            rend_head.update_scene(data, camera="head_cam")
            sim_full = rend_head.render().copy()
            sim_crop = undist.crop_rendered(sim_full)
            rw, rh = sim_crop.shape[1], sim_crop.shape[0]
            real_eval = cv2.resize(real_crop, (rw, rh), interpolation=cv2.INTER_AREA)
            sim_eval = sim_crop
        else:
            rend_wrist.update_scene(data, camera=cam)
            sim_eval = rend_wrist.render().copy()
            real_eval = cv2.resize(raw, (320, 240), interpolation=cv2.INTER_AREA)

        metrics[cam] = _ncc_shift_px(real_eval, sim_eval, scale_to_native=2.0)
        real_imgs[cam] = real_eval
        sim_imgs[cam] = sim_eval

    rend_head.close()
    rend_wrist.close()

    # Build clean 3-row strip preserving real aspect ratio inside 360x240 tiles
    tw, th, pad, hdr = 360, 240, 12, 32
    canvas = Image.new("RGB", (3 * tw + 4 * pad, 3 * (th + hdr) + pad), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    for row_i, cam in enumerate(("head_cam", "L_wrist_cam", "R_wrist_cam")):
        y0 = row_i * (th + hdr) + pad
        r_tile = cv2.resize(real_imgs[cam], (tw, th), interpolation=cv2.INTER_AREA)
        s_tile = cv2.resize(sim_imgs[cam], (tw, th), interpolation=cv2.INTER_AREA)
        ov = (
            0.55 * r_tile.astype(np.float32) + 0.45 * s_tile.astype(np.float32)
        ).astype(np.uint8)
        e_s = cv2.Canny(cv2.cvtColor(s_tile, cv2.COLOR_RGB2GRAY), 50, 125)
        ov[e_s > 0] = np.array([0, 255, 220], dtype=np.uint8)
        m = metrics[cam]
        titles = [
            f"Real 6214 {cam} (t={t_sample_s:.0f}s, blind ep001)",
            f"Sim {cam} (5-probe exact extrinsics)",
            f"Overlay: shift={m['shift_norm_px']}px, ov={m['edge_overlap']}",
        ]
        for col_i, (arr, title) in enumerate(
            ((r_tile, titles[0]), (s_tile, titles[1]), (ov, titles[2]))
        ):
            x0 = pad + col_i * (tw + pad)
            draw.text((x0 + 4, y0 + 6), title, fill=(235, 240, 245))
            canvas.paste(Image.fromarray(arr), (x0, y0 + hdr))

    out_png = ARTIFACT_DIR / "real2sim_post_calib_visual_3cam.png"
    canvas.save(out_png)
    return metrics, out_png


def main() -> None:
    calib = json.loads(CALIB_JSON.read_text(encoding="utf-8"))
    ft_calib = json.loads(FT_GRAVITY_JSON.read_text(encoding="utf-8"))
    tau_bias = np.asarray(calib["s3_tau_bias_14"], dtype=np.float64)
    params = load_calibrated_sysid_params(CALIB_JSON)

    kin_model = mujoco.MjModel.from_xml_path(str(DEFAULT_ROBOT_XML))
    kin_data = mujoco.MjData(kin_model)
    kin_qadr = [
        int(
            kin_model.jnt_qposadr[
                mujoco.mj_name2id(kin_model, mujoco.mjtObj.mjOBJ_JOINT, n)
            ]
        )
        for n in REAL_JOINT_NAMES
    ]
    kin_sids = {
        s: mujoco.mj_name2id(kin_model, mujoco.mjtObj.mjOBJ_SITE, f"{s}_ft_site")
        for s in ("L", "R")
    }

    mcaps = sorted(DEFAULT_MCAP_DIR.glob("*.mcap"))
    assert len(mcaps) >= 8, (
        f"Expected 8 Dec-14 MCAPs in {DEFAULT_MCAP_DIR}, got {len(mcaps)}"
    )
    ep001 = load_real_episode(mcaps[0], load_video_bytes=True)  # blind 1
    ep002 = load_real_episode(mcaps[1], load_video_bytes=False)  # blind 2
    cal_eps = [
        load_real_episode(mcaps[i], load_video_bytes=False) for i in (2, 3, 6)
    ]  # ep003, ep004, ep007

    real_ft_all: dict[str, dict[str, np.ndarray]] = {}
    for ep in [ep001, ep002, *cal_eps]:
        real_ft_all[ep.name] = compute_real_external_ft_world(
            ep, ft_calib, kin_model, kin_data, kin_qadr, kin_sids
        )

    # 1. Fit tank (yaw, x, y) on calibration episodes at EXACT Probe-4 table_z=0.6365 m & Probe-2/3 physics
    print(
        "[VERIFY] Fitting tank (yaw, x, y) on cal episodes at calibrated table_z=0.6365, mu_tbl=0.139, pad_tc=0.018..."
    )
    tmp_xml = DEFAULT_OUT_DIR / "post_calib_sweep.xml"
    best_score = 1e9
    best_pose: dict[str, Any] = {}
    for tank_yaw in (0.0, 180.0):
        for tank_x in (0.72, 0.76, 0.80, 0.84):
            for tank_y in (-0.02, 0.0, 0.04):
                build_calibrated_scene_xml(
                    DEFAULT_SCENE_XML,
                    tmp_xml,
                    tank_x=tank_x,
                    tank_y=tank_y,
                    tank_yaw_deg=tank_yaw,
                    table_z_m=float(params.table_z_m or 0.6365),
                    keep_flexcomp=False,
                    fix_tank_body=False,
                )
                b = build_real2sim_model(params, scene_xml=tmp_xml)
                rs = [
                    replay_calibrated_episode(
                        ep, b, params, tau_bias, real_ft_all[ep.name]
                    )
                    for ep in cal_eps
                ]
                l_r = float(np.mean([r["ft"]["L"]["corr_r"] for r in rs]))
                r_r = float(np.mean([r["ft"]["R"]["corr_r"] for r in rs]))
                l_pk = float(np.mean([r["ft"]["L"]["peak_rel_err_pct"] for r in rs]))
                r_pk = float(np.mean([r["ft"]["R"]["peak_rel_err_pct"] for r in rs]))
                score = (
                    (1.0 - max(-1.0, l_r)) * 60.0
                    + (1.0 - max(-1.0, r_r)) * 60.0
                    + 0.4 * (l_pk + r_pk)
                )
                if score < best_score:
                    best_score = score
                    best_pose = {
                        "fix_tank": False,
                        "tank_yaw_deg": tank_yaw,
                        "tank_x": tank_x,
                        "tank_y": tank_y,
                        "cal_L_corr": round(l_r, 3),
                        "cal_R_corr": round(r_r, 3),
                        "cal_L_pk_err_pct": round(l_pk, 1),
                        "cal_R_pk_err_pct": round(r_pk, 1),
                        "score": round(score, 2),
                    }
    print(
        "[VERIFY] Best cal tank pose (free tank, mu=0.1393):",
        json.dumps(best_pose, ensure_ascii=False),
    )

    # 2. Evaluate STRICTLY BLIND on ep001 & ep002 (bare rigid tank matching Dec-14 cold tank + full flexcomp)
    results_blind: dict[str, Any] = {}
    for label, keep_flex in (
        ("rigid_free_mu014", False),
        ("full_flexcomp_free_mu014", True),
    ):
        xml_p = DEFAULT_OUT_DIR / f"post_calib_{label}.xml"
        build_calibrated_scene_xml(
            DEFAULT_SCENE_XML,
            xml_p,
            tank_x=float(best_pose["tank_x"]),
            tank_y=float(best_pose["tank_y"]),
            tank_yaw_deg=float(best_pose["tank_yaw_deg"]),
            table_z_m=float(params.table_z_m or 0.6365),
            keep_flexcomp=keep_flex,
            fix_tank_body=False,
        )
        b = build_real2sim_model(params, scene_xml=xml_p)
        t0 = time.perf_counter()
        res1 = replay_calibrated_episode(
            ep001, b, params, tau_bias, real_ft_all[ep001.name]
        )
        res2 = replay_calibrated_episode(
            ep002, b, params, tau_bias, real_ft_all[ep002.name]
        )
        dt_s = time.perf_counter() - t0
        results_blind[label] = {
            "elapsed_s": round(dt_s, 1),
            "ep001": {k: v for k, v in res1.items() if k != "series"},
            "ep002": {k: v for k, v in res2.items() if k != "series"},
            "_series_ep001": res1["series"],
            "_series_ep002": res2["series"],
        }
        print(
            f"[VERIFY] Blind {label} ({dt_s:.1f}s):",
            json.dumps(
                {
                    "ep001": results_blind[label]["ep001"],
                    "ep002": results_blind[label]["ep002"],
                },
                ensure_ascii=False,
            ),
        )

    # 3. Plot blind contact force curves (ep001 & ep002, L & R)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.2), dpi=140)
    for row_i, ep_tag in enumerate(("ep001", "ep002")):
        s_rig = results_blind["rigid_free_mu014"][f"_series_{ep_tag}"]
        s_flx = results_blind["full_flexcomp_free_mu014"][f"_series_{ep_tag}"]
        m_rig = results_blind["rigid_free_mu014"][ep_tag]["ft"]
        m_flx = results_blind["full_flexcomp_free_mu014"][ep_tag]["ft"]
        for col_i, side in enumerate(("L", "R")):
            ax = axes[row_i, col_i]
            t_arr = s_rig["t"]
            ax.plot(
                t_arr,
                s_rig[f"real_ft_{side}"],
                "k-",
                lw=1.8,
                label="Real 6214 F/T (Probe-1 gravity-free)",
            )
            ax.plot(
                t_arr,
                s_rig[f"sim_ft_{side}"],
                "b--",
                lw=1.3,
                label=f"Sim Bare Tank Free (r={m_rig[side]['corr_r']:.2f}, pk_err={m_rig[side]['peak_rel_err_pct']:.0f}%)",
            )
            ax.plot(
                t_arr,
                s_flx[f"sim_ft_{side}"],
                "r-",
                lw=1.1,
                alpha=0.80,
                label=f"Sim Flexcomp Free (r={m_flx[side]['corr_r']:.2f}, pk_err={m_flx[side]['peak_rel_err_pct']:.0f}%)",
            )
            ax.set_title(f"Blind {ep_tag}: {side} Hand External Force |F_ext|")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("|F_ext| (N)")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.25)
    fig.tight_layout()
    contact_png = ARTIFACT_DIR / "real2sim_post_calib_contact_blind.png"
    fig.savefig(contact_png)
    plt.close(fig)
    print(f"[VERIFY] Saved blind contact plot: {contact_png}")

    # 4. Run blind 3-camera visual overlay using exact 5-probe extrinsics
    vis_xml = DEFAULT_OUT_DIR / "post_calib_rigid_free_mu014.xml"
    vis_metrics, vis_png = verify_visual_3cam_blind(
        ep001, params, vis_xml, t_sample_s=12.0
    )
    print(f"[VERIFY] Saved 3-cam blind overlay: {vis_png}")
    print(
        "[VERIFY] Blind ep001 3-cam metrics:",
        json.dumps(vis_metrics, ensure_ascii=False, indent=2),
    )

    # 5. Persist verification summary into calib JSON
    summary_out = {
        "best_cal_tank_pose": best_pose,
        "blind_contact_replay": {
            lbl: {k: v for k, v in d.items() if not k.startswith("_")}
            for lbl, d in results_blind.items()
        },
        "blind_ep001_visual_3cam": vis_metrics,
    }
    calib["post_field_calib_verification"] = summary_out
    calib["best_tank_x_m"] = best_pose["tank_x"]
    calib["best_tank_y_m"] = best_pose["tank_y"]
    calib["wrist_cam_d405_fovy_deg"] = 62.82
    CALIB_JSON.write_text(
        json.dumps(calib, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[VERIFY] Updated {CALIB_JSON}")


if __name__ == "__main__":
    main()
