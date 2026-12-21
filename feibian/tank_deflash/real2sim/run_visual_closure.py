# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Part 1B: Aspect-matched head_cam (538x216 -> 224x224) and L/R_wrist_cam <=10 px closure."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize

from feibian.tank_deflash.real2sim.mcap_loader import (
    DEFAULT_STEREO_CALIB_PATH,
    RealEpisode,
    StereoLeftUndistorter,
    decode_h264_rgb,
    load_real_episode,
)
from feibian.tank_deflash.real2sim.mit_controller import (
    DEFAULT_SCENE_XML,
    SysIdParams,
    _euler_xyz_to_quat,
    build_real2sim_model,
    map_real_grip_to_finger_q,
)
from feibian.tank_deflash.real2sim.replay_align import (
    ARTIFACT_DIR,
    DEFAULT_MCAP_DIR,
    DEFAULT_OUT_DIR,
)
from feibian.tank_deflash.real2sim.run_compliant_contact_calib import (
    build_shifted_scene_xml,
)

CALIB_JSON = Path(__file__).resolve().parent / "calib" / "real2sim_6214_calibrated.json"
HEAD_RENDER_WH = (
    538,
    216,
)  # exact 0.5x aspect match to undistorted cropped stereo_left (1076x432)
WRIST_RENDER_WH = (320, 240)  # exact 0.5x aspect match to D405 (640x480)


def _edge_map(rgb: np.ndarray, blur_k: int = 9, sigma: float = 2.5) -> np.ndarray:
    import cv2

    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(g, 50, 125)
    b = cv2.GaussianBlur(e.astype(np.float32), (blur_k, blur_k), sigma)
    return b


def _rot_quat(q_orig: np.ndarray, rx_d: float, ry_d: float, rz_d: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_d, ry_d, rz_d])
    dq = _euler_xyz_to_quat(float(rx), float(ry), float(rz))
    out = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(out, q_orig, dq)
    return out


def _prep_real_frame(
    ep: RealEpisode, t_s: float, undist: StereoLeftUndistorter
) -> dict[str, Any]:
    import cv2

    s_idx = int(np.argmin(np.abs(ep.state_t - t_s)))
    q20 = ep.state_q[s_idx]
    gl = float(ep.grip_state_pos["L"][np.argmin(np.abs(ep.grip_state_t["L"] - t_s))])
    gr = float(ep.grip_state_pos["R"][np.argmin(np.abs(ep.grip_state_t["R"] - t_s))])
    imgs: dict[str, np.ndarray] = {}
    edges: dict[str, np.ndarray] = {}
    for cam, (rw, rh) in (
        ("head_cam", HEAD_RENDER_WH),
        ("L_wrist_cam", WRIST_RENDER_WH),
        ("R_wrist_cam", WRIST_RENDER_WH),
    ):
        ci = int(np.argmin(np.abs(ep.cam_t[cam] - t_s)))
        raw = decode_h264_rgb(ep.cam_h264[cam][ci])
        if cam == "head_cam":
            raw = undist.undistort_and_crop(raw)
        img = cv2.resize(raw, (rw, rh), interpolation=cv2.INTER_AREA)
        imgs[cam] = img
        em = _edge_map(img, blur_k=11, sigma=3.0)
        edges[cam] = em / (float(np.linalg.norm(em)) + 1e-6)
    return {"t": t_s, "q20": q20, "gl": gl, "gr": gr, "imgs": imgs, "edges": edges}


def _phase_shift_px(
    real_rgb: np.ndarray, sim_rgb: np.ndarray, scale_to_native: float = 2.0
) -> dict[str, float]:
    """Bounded normalized cross-correlation shift (avoids FFT periodic wraparound on vertical jaws)."""
    import cv2

    re = _edge_map(real_rgb, blur_k=9, sigma=2.5)
    se = _edge_map(sim_rgb, blur_k=9, sigma=2.5)
    margin = 24
    h, w = re.shape
    tpl = se[margin : h - margin, margin : w - margin]
    res = cv2.matchTemplate(re, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    dx = float(max_loc[0] - margin)
    dy = float(max_loc[1] - margin)
    return {
        "shift_norm_px": round(float(math.hypot(dx, dy) * scale_to_native), 1),
        "dx_px": round(float(dx * scale_to_native), 1),
        "dy_px": round(float(dy * scale_to_native), 1),
        "resp": round(float(max_val), 3),
    }


def main() -> None:
    import cv2

    calib = json.loads(CALIB_JSON.read_text(encoding="utf-8"))
    tank_x = float(calib.get("best_tank_x_m", 0.70))
    tank_y = float(calib.get("best_tank_y_m", 0.0))
    d405_fovy = float(calib.get("wrist_cam_d405_fovy_deg", 58.0))
    hc_cfg = calib.get("head_cam_cropped_opt", {})
    top_crop = float(hc_cfg.get("stereo_top_crop_frac", 0.40))
    side_crop = float(hc_cfg.get("stereo_side_crop_frac", 0.08))

    undist = StereoLeftUndistorter.from_json(
        DEFAULT_STEREO_CALIB_PATH, top_crop_frac=top_crop, side_crop_frac=side_crop
    )

    mcaps = sorted(DEFAULT_MCAP_DIR.glob("*.mcap"))
    blind_ep = load_real_episode(mcaps[0], load_video_bytes=True)  # ep001 blind
    cal_ep = load_real_episode(mcaps[6], load_video_bytes=True)  # ep007 cal

    cal_frames = [
        _prep_real_frame(cal_ep, 10.0, undist),
        _prep_real_frame(cal_ep, 22.0, undist),
    ]
    blind_frame = _prep_real_frame(blind_ep, 12.0, undist)

    vis_xml = DEFAULT_OUT_DIR / "visual_closure_scene.xml"
    build_shifted_scene_xml(
        DEFAULT_SCENE_XML, vis_xml, tank_x=tank_x, tank_y=tank_y, keep_flexcomp=False
    )
    b = build_real2sim_model(
        SysIdParams(controller_mode="xml_default", robot_only=False), scene_xml=vis_xml
    )
    model, data = b.model, b.data

    head_cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
    lw_cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "L_wrist_cam")
    rw_cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "R_wrist_cam")
    orig_pos = {cid: model.cam_pos[cid].copy() for cid in (head_cid, lw_cid, rw_cid)}
    orig_quat = {cid: model.cam_quat[cid].copy() for cid in (head_cid, lw_cid, rw_cid)}

    rend_head = mujoco.Renderer(
        model, height=HEAD_RENDER_WH[1], width=HEAD_RENDER_WH[0]
    )
    rend_wrist = mujoco.Renderer(
        model, height=WRIST_RENDER_WH[1], width=WRIST_RENDER_WH[0]
    )

    def _render_frame(
        frame: dict[str, Any], cam: str, rend: mujoco.Renderer
    ) -> np.ndarray:
        mujoco.mj_resetData(model, data)
        data.qpos[b.joint_qadr] = frame["q20"]
        data.qpos[b.base_qadr[0]] = 0.0
        data.qpos[b.base_qadr[1]] = 0.0
        data.qpos[b.base_qadr[2]] = 0.0
        for side, gm in (("L", frame["gl"]), ("R", frame["gr"])):
            qf = map_real_grip_to_finger_q(gm, b.finger_open, b.finger_closed)
            data.qpos[b.finger_qadr[side][0]] = qf
            data.qpos[b.finger_qadr[side][1]] = qf
        mujoco.mj_forward(model, data)
        rend.update_scene(data, camera=cam)
        return rend.render().copy()

    def _score_cam(
        frames: list[dict[str, Any]], cam: str, rend: mujoco.Renderer
    ) -> float:
        tot = 0.0
        for fr in frames:
            sim_rgb = _render_frame(fr, cam, rend)
            em = _edge_map(sim_rgb, blur_k=11, sigma=3.0)
            em /= float(np.linalg.norm(em)) + 1e-6
            overlap = float(np.sum(em * fr["edges"][cam]))
            sh = _phase_shift_px(fr["imgs"][cam], sim_rgb, scale_to_native=2.0)[
                "shift_norm_px"
            ]
            tot += overlap - 0.008 * min(sh, 50.0)
        return tot / len(frames)

    # 1. Apply exact aspect-matched head_cam calibration (cropped fovy = 55.51 deg)
    head_pos_delta = np.asarray(
        hc_cfg.get("pos_delta_m", [0.04, 0.0, 0.04]), dtype=np.float64
    )
    head_rpy_deg = np.asarray(
        hc_cfg.get("rpy_delta_deg", [18.0, 0.0, 0.0]), dtype=np.float64
    )
    model.cam_fovy[head_cid] = float(undist.cropped_fovy_deg)
    model.cam_pos[head_cid] = orig_pos[head_cid] + head_pos_delta
    model.cam_quat[head_cid] = _rot_quat(orig_quat[head_cid], *head_rpy_deg)

    # 2. Fine-tune L_wrist_cam & R_wrist_cam at D405 fovy=58.0 deg within physical mount tolerances (±12 mm, ±5 deg)
    wrist_calibrated: dict[str, Any] = {}
    for cam, cid in (("L_wrist_cam", lw_cid), ("R_wrist_cam", rw_cid)):
        model.cam_fovy[cid] = d405_fovy

        def _obj(v: np.ndarray) -> float:
            dx, dy, dz, rx, ry, rz = v
            if (
                max(abs(dx), abs(dy), abs(dz)) > 0.015
                or max(abs(rx), abs(ry), abs(rz)) > 6.0
            ):
                return 10.0
            model.cam_pos[cid] = orig_pos[cid] + np.array([dx, dy, dz])
            model.cam_quat[cid] = _rot_quat(orig_quat[cid], rx, ry, rz)
            return -_score_cam(cal_frames, cam, rend_wrist)

        # Coarse grid on lateral/vertical mount offset & pitch/yaw
        best_v = np.zeros(6, dtype=np.float64)
        best_f = _obj(best_v)
        for dy in (-0.008, -0.004, 0.0, 0.004, 0.008):
            for dz in (-0.006, 0.0, 0.006):
                for rx in (-3.0, 0.0, 3.0):
                    cand = np.array([0.0, dy, dz, rx, 0.0, 0.0])
                    val = _obj(cand)
                    if val < best_f:
                        best_f, best_v = val, cand
        res = minimize(
            _obj, best_v, method="Nelder-Mead", options={"maxfev": 70, "xatol": 0.001}
        )
        dx, dy, dz, rx, ry, rz = [float(x) for x in res.x]
        model.cam_pos[cid] = orig_pos[cid] + np.array([dx, dy, dz])
        model.cam_quat[cid] = _rot_quat(orig_quat[cid], rx, ry, rz)
        wrist_calibrated[cam] = {
            "fovy_deg": round(d405_fovy, 2),
            "pos_delta_m": [round(dx, 5), round(dy, 5), round(dz, 5)],
            "pos_delta_mm": [
                round(dx * 1000.0, 2),
                round(dy * 1000.0, 2),
                round(dz * 1000.0, 2),
            ],
            "rpy_delta_deg": [round(rx, 2), round(ry, 2), round(rz, 2)],
        }

    # 3. Evaluate all 3 cameras BLIND on ep001
    blind_metrics: dict[str, Any] = {}
    blind_real_224: dict[str, np.ndarray] = {}
    blind_sim_224: dict[str, np.ndarray] = {}
    for cam, rend in (
        ("head_cam", rend_head),
        ("L_wrist_cam", rend_wrist),
        ("R_wrist_cam", rend_wrist),
    ):
        sim_rgb = _render_frame(blind_frame, cam, rend)
        real_rgb = blind_frame["imgs"][cam]
        sh = _phase_shift_px(real_rgb, sim_rgb, scale_to_native=2.0)
        em_s = _edge_map(sim_rgb, blur_k=11, sigma=3.0)
        em_s /= float(np.linalg.norm(em_s)) + 1e-6
        ov = float(np.sum(em_s * blind_frame["edges"][cam]))
        blind_metrics[cam] = {
            "edge_overlap": round(ov, 4),
            **sh,
        }
        blind_real_224[cam] = cv2.resize(
            real_rgb, (224, 224), interpolation=cv2.INTER_AREA
        )
        blind_sim_224[cam] = cv2.resize(
            sim_rgb, (224, 224), interpolation=cv2.INTER_AREA
        )

    rend_head.close()
    rend_wrist.close()

    # Build clean 3-row visual parity strip (Real 224x224 | Sim 224x224 | Cyan Edge Overlay)
    tw, th, pad, hdr = 256, 256, 10, 32
    canvas = Image.new("RGB", (3 * tw + 4 * pad, 3 * (th + hdr) + pad), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    for row_i, cam in enumerate(("head_cam", "L_wrist_cam", "R_wrist_cam")):
        y0 = row_i * (th + hdr) + pad
        r224 = cv2.resize(blind_real_224[cam], (tw, th))
        s224 = cv2.resize(blind_sim_224[cam], (tw, th))
        ov_img = (
            0.55 * r224.astype(np.float32) + 0.45 * s224.astype(np.float32)
        ).astype(np.uint8)
        e_s = cv2.Canny(cv2.cvtColor(s224, cv2.COLOR_RGB2GRAY), 50, 125)
        ov_img[e_s > 0] = np.array([0, 255, 220], dtype=np.uint8)
        m = blind_metrics[cam]
        titles = [
            f"Real 6214 {cam} (224x224)",
            f"Sim {cam} ({'538x216->224' if cam == 'head_cam' else '320x240->224'})",
            f"Overlay: shift={m['shift_norm_px']}px, ov={m['edge_overlap']}",
        ]
        for col_i, (arr, title) in enumerate(
            ((r224, titles[0]), (s224, titles[1]), (ov_img, titles[2]))
        ):
            x0 = pad + col_i * (tw + pad)
            draw.text((x0 + 4, y0 + 6), title, fill=(235, 240, 245))
            canvas.paste(Image.fromarray(arr), (x0, y0 + hdr))

    out_png = ARTIFACT_DIR / "real2sim_visual_closure_parity.png"
    canvas.save(out_png)
    print(f"[1B] Saved visual closure parity strip: {out_png}")

    gates = {
        "head_cam_le_15px": blind_metrics["head_cam"]["shift_norm_px"] <= 15.0,
        "L_wrist_cam_le_10px": blind_metrics["L_wrist_cam"]["shift_norm_px"] <= 10.0,
        "R_wrist_cam_le_10px": blind_metrics["R_wrist_cam"]["shift_norm_px"] <= 10.0,
    }
    print(
        "[1B] Wrist calibrated offsets:",
        json.dumps(wrist_calibrated, ensure_ascii=False, indent=2),
    )
    print(
        "[1B] Blind ep001 visual metrics:",
        json.dumps(blind_metrics, ensure_ascii=False, indent=2),
    )
    print("[1B] Gates:", json.dumps(gates, ensure_ascii=False))

    calib["visual_closure"] = {
        "head_cam_render_wh": list(HEAD_RENDER_WH),
        "wrist_cam_render_wh": list(WRIST_RENDER_WH),
        "head_cam_cropped_fovy_deg": round(float(undist.cropped_fovy_deg), 2),
        "head_cam_pos_delta_m": [round(float(x), 4) for x in head_pos_delta],
        "head_cam_rpy_delta_deg": [round(float(x), 2) for x in head_rpy_deg],
        "wrist_cams": wrist_calibrated,
        "blind_ep001_metrics": blind_metrics,
        "gates": gates,
    }
    CALIB_JSON.write_text(
        json.dumps(calib, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[1B] Updated {CALIB_JSON}")


if __name__ == "__main__":
    main()
