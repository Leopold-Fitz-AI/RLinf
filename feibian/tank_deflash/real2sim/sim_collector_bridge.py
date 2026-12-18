# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Part 1C: Calibrated 6214 Real2Sim bridge for se2_skill_collector.py and Stage-2 VLA HDF5 export."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import mujoco
import numpy as np

from feibian.tank_deflash.real2sim.mit_controller import (
    _euler_xyz_to_quat,
    xyaxes_to_quat,
)
from feibian.tank_deflash.real2sim.vla_contract import (
    CONTRACT_VERSION,
    CameraDelayBuffer,
    VlaContractSpec,
)

CALIB_DIR = Path(__file__).resolve().parent / "calib"
DEFAULT_CALIB_JSON = CALIB_DIR / "real2sim_6214_calibrated.json"
DEFAULT_PRIORS_JSON = CALIB_DIR / "line2_factory_priors.json"


def load_real2sim_profile(
    calib_path: Path = DEFAULT_CALIB_JSON,
    priors_path: Path = DEFAULT_PRIORS_JSON,
) -> dict[str, Any]:
    """Load persisted 6214 Real2Sim calibration and optional Line-2 factory photometry/DR priors."""
    calib = json.loads(Path(calib_path).read_text(encoding="utf-8"))
    priors = (
        json.loads(Path(priors_path).read_text(encoding="utf-8"))
        if Path(priors_path).exists()
        else {}
    )
    return {"calib": calib, "priors": priors}


def apply_calibrated_cameras_to_model(
    model: mujoco.MjModel,
    calib: dict[str, Any],
) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
    """Apply calibrated 6214 head_cam and L/R_wrist_cam extrinsics/FOV in-place; returns backup for restore."""
    fp = calib.get("field_probes_6214", {})
    vc = calib.get("visual_closure", {})
    hc_old = calib.get("head_cam_cropped_opt", {})
    d405_fovy = float(calib.get("wrist_cam_d405_fovy_deg", 62.82))
    backup: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

    def _backup(cid: int) -> None:
        if cid not in backup:
            backup[cid] = (
                model.cam_pos[cid].copy(),
                model.cam_quat[cid].copy(),
                float(model.cam_fovy[cid]),
            )

    def _apply_cam_abs(cam_name: str, pos: list[float], xyaxes: list[float], fovy_deg: float) -> bool:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cid < 0:
            return False
        _backup(cid)
        model.cam_pos[cid] = np.asarray(pos, dtype=np.float64)
        model.cam_quat[cid] = xyaxes_to_quat(xyaxes)
        model.cam_fovy[cid] = float(fovy_deg)
        return True

    def _apply_cam_delta(
        cam_name: str,
        fovy_deg: float | None,
        pos_delta_m: list[float] | None,
        rpy_delta_deg: list[float] | None,
    ) -> None:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cid < 0:
            return
        _backup(cid)
        if fovy_deg is not None:
            model.cam_fovy[cid] = float(fovy_deg)
        if pos_delta_m is not None:
            model.cam_pos[cid] = model.cam_pos[cid] + np.asarray(pos_delta_m, dtype=np.float64)
        if rpy_delta_deg is not None and any(abs(v) > 1e-9 for v in rpy_delta_deg):
            rx, ry, rz = np.deg2rad(rpy_delta_deg)
            dq = _euler_xyz_to_quat(float(rx), float(ry), float(rz))
            q_out = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(q_out, model.cam_quat[cid], dq)
            model.cam_quat[cid] = q_out

    p4h = fp.get("probe4_head_stereo", {}).get("head_left", {})
    if "pos_m" in p4h and "mj_xyaxes" in p4h:
        _apply_cam_abs("head_cam", p4h["pos_m"], p4h["mj_xyaxes"], 80.08)
    else:
        _apply_cam_delta(
            "head_cam",
            float(vc.get("head_cam_cropped_fovy_deg", hc_old.get("fovy_deg", 55.51))),
            vc.get("head_cam_pos_delta_m", hc_old.get("pos_delta_m", [0.04, 0.0, 0.04])),
            vc.get("head_cam_rpy_delta_deg", hc_old.get("rpy_delta_deg", [18.0, 0.0, 0.0])),
        )

    p4w = fp.get("probe4_handeye_and_table", {}).get("wrist_cameras", {})
    wrist_map = vc.get("wrist_cams", {})
    for wcam in ("L_wrist_cam", "R_wrist_cam"):
        wc = p4w.get(wcam, {})
        if "pos_in_pgc_base_m" in wc and "mj_xyaxes" in wc:
            _apply_cam_abs(wcam, wc["pos_in_pgc_base_m"], wc["mj_xyaxes"], 62.82)
        else:
            wcfg = wrist_map.get(wcam, {})
            _apply_cam_delta(
                wcam,
                float(wcfg.get("fovy_deg", d405_fovy)),
                wcfg.get("pos_delta_m", [0.0, 0.0, 0.0]),
                wcfg.get("rpy_delta_deg", [0.0, 0.0, 0.0]),
            )
    return backup


def apply_calibrated_physics_to_model(model: mujoco.MjModel, calib: dict[str, Any]) -> None:
    """Apply Probe 2 table friction and Probe 3 silicone pad compliance/friction in-place."""
    fp = calib.get("field_probes_6214", {})
    p2 = fp.get("probe2_table_friction", {})
    p3 = fp.get("probe3_silicone_pad", {})
    tbl_mu = float(p2["mu_kinetic"]) if "mu_kinetic" in p2 else None
    pad_tc = float(p3["recommended_solref_timeconst"]) if "recommended_solref_timeconst" in p3 else None
    pad_dr = float(p3.get("recommended_solref_dampratio", 1.0))
    pad_mu = float(p3["mu_pad_tank"]) if "mu_pad_tank" in p3 else None

    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        low = gname.lower()
        if tbl_mu is not None and gname == "table_top":
            model.geom_friction[gid, 0] = tbl_mu
        if pad_tc is not None and "serrated_rib" not in low and any(tok in low for tok in ("silicone", "palm_pad", "sponge", "jaw")):
            model.geom_solref[gid, 0] = pad_tc
            model.geom_solref[gid, 1] = pad_dr
        if pad_mu is not None and ("side_palm_pad" in low or "silicone" in low):
            model.geom_friction[gid, 0] = pad_mu


def restore_cameras_on_model(
    model: mujoco.MjModel,
    backup: dict[int, tuple[np.ndarray, np.ndarray, float]],
) -> None:
    """Restore original MjModel camera extrinsics/FOV."""
    for cid, (pos, quat, fovy) in backup.items():
        model.cam_pos[cid] = pos
        model.cam_quat[cid] = quat
        model.cam_fovy[cid] = fovy


def get_camera_native_render_wh(cam_name: str, calib: dict[str, Any] | None = None) -> tuple[int, int]:
    """Return aspect-matched pre-resize render size (W, H) matching real 6214 camera geometry."""
    fp = (calib or {}).get("field_probes_6214", {})
    vc = (calib or {}).get("visual_closure", {})
    if cam_name == "head_cam":
        if "probe4_head_stereo" in fp:
            return (640, 360)  # full 16:9 pinhole; ROI crop applied post-render for exact optical center
        wh = vc.get("head_cam_render_wh", [538, 216])
        return (int(wh[0]), int(wh[1]))
    if cam_name in ("L_wrist_cam", "R_wrist_cam"):
        wh = vc.get("wrist_cam_render_wh", [320, 240])
        return (int(wh[0]), int(wh[1]))
    return (320, 240)


def render_calibrated_camera(
    task: Any,
    cam_name: str,
    out_size: tuple[int, int] = (224, 224),
    backend: str = "filament",
    calib: dict[str, Any] | None = None,
) -> np.ndarray:
    """Render camera at exact real pinhole geometry, apply head ROI crop if calibrated, then resize."""
    rw, rh = get_camera_native_render_wh(cam_name, calib)
    try:
        rgb_native = task.render(cam_name, width=rw, height=rh, backend=backend)
    except Exception:
        rgb_native = task.render(cam_name, width=rw, height=rh, backend="classic")
    if cam_name == "head_cam" and "probe4_head_stereo" in ((calib or {}).get("field_probes_6214", {})):
        vla = (calib or {}).get("vla_contract", {})
        top_f = float(vla.get("stereo_top_crop_frac", 0.28))
        side_f = float(vla.get("stereo_side_crop_frac", 0.298))
        h, w = rgb_native.shape[:2]
        x0 = int(round(w * side_f))
        x1 = int(round(w * (1.0 - side_f)))
        y0 = int(round(h * top_f))
        rgb_native = rgb_native[y0:h, x0:x1]
    out_w, out_h = int(out_size[0]), int(out_size[1])
    if rgb_native.shape[1] == out_w and rgb_native.shape[0] == out_h:
        return rgb_native
    import cv2

    return cv2.resize(rgb_native, (out_w, out_h), interpolation=cv2.INTER_AREA)


def apply_rich_visual_dr_to_model(
    model: mujoco.MjModel,
    *,
    seed: int,
    dr_idx: int,
    priors: dict[str, Any] | None = None,
    rich_dr_ratio: float = 0.70,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply InSpatio-style 30% clean / 70% Rich Visual DR in-place; returns (dr_meta, backup)."""
    rng = np.random.default_rng(int(seed) * 1009 + int(dr_idx) * 37 + 17)
    # dr_idx == 0 keeps calibrated clean appearance when rich_dr_ratio < 1.0 and multiple copies exist;
    # for single-copy runs (dr_idx == 0), draw deterministically so ~30% clean / 70% rich_dr holds across seeds.
    if dr_idx == 0:
        is_rich = bool(rng.random() < float(rich_dr_ratio)) if rich_dr_ratio > 0.0 else False
    else:
        is_rich = True

    fdr = ((priors or {}).get("factory_photometry", {}) or {}).get("recommended_filament_dr", {})
    exp_lo, exp_hi = fdr.get("exposure_gain_range", [0.75, 1.35])
    ibl_lo, ibl_hi = fdr.get("ibl_intensity_range", [24000.0, 56000.0])
    tbl_lo, tbl_hi = fdr.get("table_roughness_range", [0.22, 0.55])

    backup: dict[str, Any] = {
        "mat_rgba": model.mat_rgba.copy(),
        "mat_specular": model.mat_specular.copy(),
        "mat_shininess": model.mat_shininess.copy(),
        "mat_reflectance": model.mat_reflectance.copy(),
        "mat_texrepeat": model.mat_texrepeat.copy(),
        "light_diffuse": model.light_diffuse.copy(),
        "light_specular": model.light_specular.copy(),
        "light_pos": model.light_pos.copy(),
        "cam_pos": model.cam_pos.copy(),
        "cam_quat": model.cam_quat.copy(),
        "headlight_diffuse": model.vis.headlight.diffuse.copy(),
        "headlight_ambient": model.vis.headlight.ambient.copy(),
    }

    if not is_rich:
        meta = {
            "visual_mode": "clean",
            "dr_idx": int(dr_idx),
            "exposure_gain": 1.0,
            "ibl_intensity": 38000.0,
            "table_roughness": 0.35,
            "rgb_gain": [1.0, 1.0, 1.0],
            "strong_glare": False,
            "colored_light": False,
            "sensor_noise_std": 0.0,
            "jpeg_quality": 100,
            "motion_blur": False,
        }
        return meta, backup

    # 1. Material DR: stainless steel glare, workshop walls/floor/cabinets, subtle HDPE & silicone variation
    def _mat_id(name: str) -> int:
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, name))

    strong_glare = bool(rng.random() < 0.20)
    colored_light = bool(rng.random() < 0.15)

    for mname in ("stainless_steel_mat", "chute_polished_steel_mat"):
        mid = _mat_id(mname)
        if mid >= 0:
            tint = rng.uniform(0.82, 1.15, size=3)
            model.mat_rgba[mid, :3] = np.clip(backup["mat_rgba"][mid, :3] * tint, 0.2, 1.0)
            model.mat_specular[mid] = float(rng.uniform(0.55, 0.98) if strong_glare else rng.uniform(0.25, 0.78))
            model.mat_shininess[mid] = float(rng.uniform(0.55, 0.95) if strong_glare else rng.uniform(0.30, 0.80))
            model.mat_reflectance[mid] = float(rng.uniform(0.03, 0.24))
            model.mat_texrepeat[mid] = backup["mat_texrepeat"][mid] * rng.uniform(0.7, 1.4, size=2)

    for mname in (
        "factory_wall_mid_mat",
        "factory_wall_dark_mat",
        "factory_floor_mat",
        "cabinet_steel_mat",
        "conveyor_belt_mat",
        "steel_frame_mat",
        "white_steel_mat",
    ):
        mid = _mat_id(mname)
        if mid >= 0:
            shift = rng.uniform(0.55, 1.35, size=3)
            model.mat_rgba[mid, :3] = np.clip(backup["mat_rgba"][mid, :3] * shift, 0.05, 0.98)

    for mname in ("tank_hdpe_mat", "flash_hdpe_mat", "flash_neg_y_mat", "flash_pos_y_mat"):
        mid = _mat_id(mname)
        if mid >= 0:
            hdpe_gain = rng.uniform(0.84, 1.18, size=3)
            model.mat_rgba[mid, :3] = np.clip(backup["mat_rgba"][mid, :3] * hdpe_gain, 0.04, 1.0)
            model.mat_specular[mid] = float(rng.uniform(0.28, 0.78))
            model.mat_shininess[mid] = float(rng.uniform(0.35, 0.82))

    # 2. Lighting DR (InSpatio 15% colored light + 20% strong overhead glare)
    l_scale = float(rng.uniform(1.15, 1.55) if strong_glare else rng.uniform(0.68, 1.28))
    l_tint = rng.uniform(0.65, 1.30, size=3) if colored_light else rng.uniform(0.92, 1.08, size=3)
    model.light_diffuse[:] = np.clip(backup["light_diffuse"] * l_scale * l_tint[None, :], 0.05, 1.5)
    model.light_specular[:] = np.clip(
        backup["light_specular"] * (1.4 if strong_glare else float(rng.uniform(0.7, 1.3))), 0.05, 1.5
    )
    model.light_pos[:] = backup["light_pos"] + rng.uniform(-0.35, 0.35, size=backup["light_pos"].shape)
    model.vis.headlight.diffuse[:] = np.clip(backup["headlight_diffuse"] * l_scale * l_tint, 0.1, 1.2)
    model.vis.headlight.ambient[:] = np.clip(backup["headlight_ambient"] * float(rng.uniform(0.7, 1.3)), 0.08, 0.7)

    # 3. Camera extrinsics calibration-residual jitter (±4 mm, ±1.2 deg)
    cam_jitter: dict[str, list[float]] = {}
    for cname in ("head_cam", "L_wrist_cam", "R_wrist_cam"):
        cid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cname))
        if cid < 0:
            continue
        dp = rng.uniform(-0.004, 0.004, size=3)
        drpy = rng.uniform(-1.2, 1.2, size=3)
        model.cam_pos[cid] = backup["cam_pos"][cid] + dp
        dq = _euler_xyz_to_quat(*np.deg2rad(drpy))
        q_out = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(q_out, backup["cam_quat"][cid], dq)
        model.cam_quat[cid] = q_out
        cam_jitter[cname] = [round(float(x), 4) for x in dp] + [round(float(x), 2) for x in drpy]

    exp = float(rng.uniform(exp_lo, exp_hi))
    ch_jit = rng.uniform(0.91, 1.09, size=3)
    meta = {
        "visual_mode": "rich_dr",
        "dr_idx": int(dr_idx),
        "exposure_gain": round(exp, 3),
        "ibl_intensity": round(float(rng.uniform(ibl_lo, ibl_hi)), 1),
        "table_roughness": round(float(rng.uniform(tbl_lo, tbl_hi)), 3),
        "rgb_gain": [round(float(exp * c), 3) for c in ch_jit],
        "strong_glare": strong_glare,
        "colored_light": colored_light,
        "light_scale": round(l_scale, 3),
        "cam_jitter": cam_jitter,
        "sensor_noise_std": round(float(rng.uniform(0.0, 4.5)), 2),
        "jpeg_quality": int(rng.integers(68, 96)),
        "motion_blur": bool(rng.random() < 0.25),
        "wrist_strap_distractor": bool(rng.random() < 0.25),
    }
    return meta, backup


def restore_rich_visual_dr_on_model(model: mujoco.MjModel, backup: dict[str, Any]) -> None:
    """Restore model materials, lights, and camera extrinsics after a Rich Visual DR episode."""
    model.mat_rgba[:] = backup["mat_rgba"]
    model.mat_specular[:] = backup["mat_specular"]
    model.mat_shininess[:] = backup["mat_shininess"]
    model.mat_reflectance[:] = backup["mat_reflectance"]
    model.mat_texrepeat[:] = backup["mat_texrepeat"]
    model.light_diffuse[:] = backup["light_diffuse"]
    model.light_specular[:] = backup["light_specular"]
    model.light_pos[:] = backup["light_pos"]
    model.cam_pos[:] = backup["cam_pos"]
    model.cam_quat[:] = backup["cam_quat"]
    model.vis.headlight.diffuse[:] = backup["headlight_diffuse"]
    model.vis.headlight.ambient[:] = backup["headlight_ambient"]


def apply_imaging_dr(
    rgb: np.ndarray,
    dr_meta: dict[str, Any],
    *,
    cam_name: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply realistic 6214 camera imaging perturbations (exposure, glare, noise, blur, H.264/JPEG artifacts)."""
    if dr_meta.get("visual_mode", "clean") == "clean":
        return rgb
    out = rgb.astype(np.float32)
    gain = np.asarray(dr_meta.get("rgb_gain", [1.0, 1.0, 1.0]), dtype=np.float32).reshape(1, 1, 3)
    out = out * gain
    if dr_meta.get("strong_glare", False) and cam_name == "head_cam":
        # Add subtle stainless-steel specular glare patch matching 4.5% real factory saturation
        h, w = out.shape[:2]
        cx = int(rng.integers(w // 6, 5 * w // 6))
        cy = int(rng.integers(h // 4, 3 * h // 4))
        yy, xx = np.ogrid[:h, :w]
        rad = float(rng.uniform(0.10, 0.22) * min(h, w))
        bloom = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad)).astype(np.float32)
        out = out + bloom[:, :, None] * float(rng.uniform(45.0, 95.0))
    noise_std = float(dr_meta.get("sensor_noise_std", 0.0))
    if noise_std > 0.05:
        out = out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    img_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)
    if dr_meta.get("motion_blur", False):
        import cv2

        img_u8 = cv2.GaussianBlur(img_u8, (3, 3), 0.7)
    jpeg_q = int(dr_meta.get("jpeg_quality", 100))
    if jpeg_q < 98:
        import cv2

        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                img_u8 = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    return img_u8


def sample_factory_photometric_dr(
    seed: int,
    dr_idx: int,
    priors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Sample deterministic lighting/exposure/roughness DR anchored to Line-2 factory photometry."""
    fdr = ((priors or {}).get("factory_photometry", {}) or {}).get("recommended_filament_dr", {})
    exp_lo, exp_hi = fdr.get("exposure_gain_range", [0.75, 1.35])
    ibl_lo, ibl_hi = fdr.get("ibl_intensity_range", [24000.0, 56000.0])
    tbl_lo, tbl_hi = fdr.get("table_roughness_range", [0.22, 0.55])
    if dr_idx == 0:
        return {
            "exposure_gain": 1.0,
            "ibl_intensity": 38000.0,
            "table_roughness": 0.35,
            "rgb_gain": [1.0, 1.0, 1.0],
        }
    rng = np.random.default_rng(int(seed) * 1009 + int(dr_idx) * 37 + 17)
    exp = float(rng.uniform(exp_lo, exp_hi))
    ch_jit = rng.uniform(0.94, 1.06, size=3)
    return {
        "exposure_gain": round(exp, 3),
        "ibl_intensity": round(float(rng.uniform(ibl_lo, ibl_hi)), 1),
        "table_roughness": round(float(rng.uniform(tbl_lo, tbl_hi)), 3),
        "rgb_gain": [round(float(exp * c), 3) for c in ch_jit],
    }


def export_sim_episode_to_vla_contract_h5(
    *,
    out_h5_path: Path | str,
    sim_time: np.ndarray,
    q_arm_14: np.ndarray,
    dq_arm_14: np.ndarray,
    tau_arm_14: np.ndarray,
    grip_pos_2: np.ndarray,
    ft_net_l_6: np.ndarray,
    ft_net_r_6: np.ndarray,
    q_cmd_14: np.ndarray,
    grip_cmd_2: np.ndarray,
    rgb_by_cam: dict[str, np.ndarray],
    episode_name: str,
    spec: VlaContractSpec = VlaContractSpec(),
    apply_camera_delay: bool = True,
    delay_seed: int = 0,
    extra_attrs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a 25 Hz simulated episode into the exact Stage-2 unified 4-end VLA HDF5 contract."""
    t_arr = np.asarray(sim_time, dtype=np.float64)
    n_steps = int(len(t_arr))
    obs_state = np.concatenate(
        [
            np.asarray(q_arm_14, dtype=np.float32).reshape(n_steps, 14),
            np.asarray(dq_arm_14, dtype=np.float32).reshape(n_steps, 14),
            np.asarray(tau_arm_14, dtype=np.float32).reshape(n_steps, 14),
            np.clip(np.asarray(grip_pos_2, dtype=np.float32).reshape(n_steps, 2), 0.0, 1.0),
            np.asarray(ft_net_l_6, dtype=np.float32).reshape(n_steps, 6),
            np.asarray(ft_net_r_6, dtype=np.float32).reshape(n_steps, 6),
        ],
        axis=1,
    ).astype(np.float32)

    action = np.concatenate(
        [
            np.asarray(q_cmd_14, dtype=np.float32).reshape(n_steps, 14),
            np.clip(np.asarray(grip_cmd_2, dtype=np.float32).reshape(n_steps, 2), 0.0, 1.0),
        ],
        axis=1,
    ).astype(np.float32)

    # Optionally pass camera streams through causal CameraDelayBuffer matching 6214 latency
    out_imgs: dict[str, np.ndarray] = {}
    if apply_camera_delay and n_steps > 0:
        buf = CameraDelayBuffer(spec.latency, rng=np.random.default_rng(delay_seed), randomize=True)
        for cam in spec.cameras:
            raw_seq = rgb_by_cam[cam]
            buf.reset()
            buf.push(cam, float(t_arr[0]) - 0.25, raw_seq[0])
            delayed = np.empty_like(raw_seq)
            for k in range(n_steps):
                buf.push(cam, float(t_arr[k]), raw_seq[k])
                delayed[k] = buf.get_latest(cam, float(t_arr[k]))
            out_imgs[cam] = delayed
    else:
        for cam in spec.cameras:
            out_imgs[cam] = np.asarray(rgb_by_cam[cam], dtype=np.uint8)

    from feibian.tank_deflash.traj_schema import _atomic_h5_write

    if not n_steps or not np.isfinite(obs_state).all() or not np.isfinite(action).all():
        raise ValueError("Expected a non-empty finite observation and action sequence")
    if not np.allclose(np.diff(t_arr), 1 / spec.control_hz, atol=1e-6):
        raise ValueError(
            f"Expected timestamps on the {spec.control_hz} Hz control grid"
        )
    for camera, frames in out_imgs.items():
        if frames.shape != (n_steps, spec.image_size[1], spec.image_size[0], 3):
            raise ValueError(f"Unexpected {camera} image shape {frames.shape}")
    out_p = Path(out_h5_path)

    def write(h5f: h5py.File) -> None:
        h5f.attrs["contract_version"] = CONTRACT_VERSION
        h5f.attrs["source"] = "sim_6214_calibrated"
        h5f.attrs["episode_name"] = episode_name
        h5f.attrs["control_hz"] = spec.control_hz
        h5f.attrs["num_steps"] = n_steps
        h5f.attrs["spec_json"] = json.dumps(spec.to_dict(), sort_keys=True)
        h5f.attrs["complete"] = True
        if extra_attrs:
            for k, v in extra_attrs.items():
                h5f.attrs[str(k)] = json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v

        g_obs = h5f.create_group("obs")
        g_obs.create_dataset("timestamp_s", data=t_arr)
        g_obs.create_dataset("state", data=obs_state, compression="lzf")
        for cam, arr in out_imgs.items():
            g_obs.create_dataset(f"images/{cam}", data=arr, compression="lzf")

        g_act = h5f.create_group("action")
        g_act.create_dataset("mit_cmd", data=action, compression="lzf")
        g_act.create_dataset("mit_kp", data=np.asarray(spec.mit_kp_14, dtype=np.float32))
        g_act.create_dataset("mit_kd", data=np.asarray(spec.mit_kd_14, dtype=np.float32))

    _atomic_h5_write(out_p, write)
    return {
        "out_path": str(out_p),
        "num_steps": n_steps,
        "state_shape": list(obs_state.shape),
        "action_shape": list(action.shape),
        "image_shapes": {k: list(v.shape) for k, v in out_imgs.items()},
        "finite_ok": bool(np.all(np.isfinite(obs_state)) and np.all(np.isfinite(action))),
    }


def pass1_policy_channels(
    tape: Any, actions: Any, task: Any, spec: VlaContractSpec = VlaContractSpec()
) -> dict[str, np.ndarray]:
    """Extract policy inputs and commands from a verified calibrated tape."""
    idx = np.asarray(actions.step_indices, dtype=np.int64)
    l_qadr = np.asarray(task.arm_qadr["L"], dtype=np.int64)
    r_qadr = np.asarray(task.arm_qadr["R"], dtype=np.int64)
    l_vadr = np.asarray(task.arm_dofadr["L"], dtype=np.int64)
    r_vadr = np.asarray(task.arm_dofadr["R"], dtype=np.int64)
    arm_qadr = np.concatenate([l_qadr, r_qadr])
    arm_vadr = np.concatenate([l_vadr, r_vadr])

    q_arm = tape.qpos[idx][:, arm_qadr]
    dq_arm = tape.qvel[idx][:, arm_vadr]
    if tape.substeps is None or not {
        "ft",
        "tau",
        "response_ft",
        "response_tau",
    }.issubset(tape.raw or {}):
        raise ValueError(
            "Missing raw wrist sensors and arm torques, recollect this tape"
        )
    if actions.control_hz != spec.control_hz or spec.control_hz != 25:
        raise ValueError(f"Expected 25 Hz VLA actions, found {actions.control_hz}")
    if not tape.meta.accepted or tape.meta.skill in (
        "station_cycle_v2",
        "full_se2_deflash",
        "funnel_align",
    ):
        raise ValueError("Expected a successful fixed-base manipulation episode")
    if (
        not task.mit
        or not tape.meta.metrics.get("replay_passed")
        or tape.meta.metrics.get("first_failures_s")
    ):
        raise ValueError(
            "VLA export requires calibrated MIT physics and a safe 25 Hz replay"
        )
    raw_idx = np.r_[0, np.cumsum(tape.substeps)][idx]
    tau_arm = tape.raw["tau"][raw_idx]

    # Normalize finger slide qpos into [0 closed .. 1 open]
    f_open = float(
        task.model.jnt_range[
            mujoco.mj_name2id(task.model, mujoco.mjtObj.mjOBJ_JOINT, "L_finger1_joint"),
            0,
        ]
    )
    f_closed = float(
        task.model.jnt_range[
            mujoco.mj_name2id(task.model, mujoco.mjtObj.mjOBJ_JOINT, "L_finger1_joint"),
            1,
        ]
    )
    fl_adr = int(
        task.model.jnt_qposadr[
            mujoco.mj_name2id(task.model, mujoco.mjtObj.mjOBJ_JOINT, "L_finger1_joint")
        ]
    )
    fr_adr = int(
        task.model.jnt_qposadr[
            mujoco.mj_name2id(task.model, mujoco.mjtObj.mjOBJ_JOINT, "R_finger1_joint")
        ]
    )
    gl = (tape.qpos[idx, fl_adr] - f_closed) / (f_open - f_closed)
    gr = (tape.qpos[idx, fr_adr] - f_closed) / (f_open - f_closed)
    grip_pos_2 = np.clip(np.column_stack([gl, gr]), 0.0, 1.0)

    gc_raw = actions.action_gripper
    gc_norm = np.clip((gc_raw - f_closed) / (f_open - f_closed), 0.0, 1.0)
    if actions.normalized_grip is not None:
        gc_norm = actions.normalized_grip
    q_cmd_14 = np.concatenate(
        [actions.action_joint_target_L, actions.action_joint_target_R], axis=1
    )
    ft_l, ft_r = tape.raw["ft"][raw_idx].transpose(1, 0, 2)
    torque = np.abs(tape.raw["response_tau"])
    force = np.linalg.norm(tape.raw["response_ft"][:, :, :3], axis=2)
    count = int(np.sum(tape.substeps))
    if torque.shape != (count, 14) or force.shape != (count, 2):
        raise ValueError(
            f"Expected {count} dual-arm responses, found {torque.shape}, {force.shape}"
        )
    if not (
        np.all(torque[:, [4, 5, 6, 11, 12, 13]] <= spec.safety.max_wrist_torque_nm)
        and np.all(torque <= spec.safety.max_arm_torque_nm)
        and np.all(force <= spec.safety.max_contact_force_n)
    ):
        raise ValueError(
            "Recorded wrist force or joint torque exceeds the policy safety envelope"
        )
    return {
        "sim_time": tape.sim_time[idx],
        "q_arm_14": q_arm,
        "dq_arm_14": dq_arm,
        "tau_arm_14": tau_arm,
        "grip_pos_2": grip_pos_2,
        "ft_net_l_6": ft_l,
        "ft_net_r_6": ft_r,
        "q_cmd_14": q_cmd_14,
        "grip_cmd_2": gc_norm,
    }


def export_pass1_tape_to_vla_contract_h5(
    *,
    tape: Any,
    actions: Any,
    task: Any,
    rgb_by_cam: dict[str, np.ndarray],
    out_h5_path: Path | str,
    spec: VlaContractSpec = VlaContractSpec(),
    delay_seed: int = 0,
    dr_index: int = 0,
    visual_dr_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bridge a se2_skill_collector Pass-1 PhysicsTape + Pass-2 renders to Stage-2 VLA HDF5."""
    channels = pass1_policy_channels(tape, actions, task, spec)
    spec = replace(spec, mit_kp_14=tuple(task.mit.kp), mit_kd_14=tuple(task.mit.kd))
    return export_sim_episode_to_vla_contract_h5(
        out_h5_path=out_h5_path,
        **channels,
        rgb_by_cam=rgb_by_cam,
        episode_name=f"sim_ep_{tape.meta.seed:06d}_dr{dr_index}",
        spec=spec,
        apply_camera_delay=True,
        delay_seed=delay_seed,
        extra_attrs={
            "parent_seed": int(tape.meta.seed),
            "versions": tape.meta.metrics["versions"],
            "replay_passed": True,
            "task_prompt": {
                "align_south_fixed": "Align the tank at the south station for peeling.",
                "peel_long_fixed": "Stabilize the tank, peel the long flash and retain it.",
                "peel_short_fixed": "Stabilize the tank, peel the short flash and retain it.",
            }.get(tape.meta.skill, "Clamp and peel the exposed flash on the tank."),
            "controller_mode": tape.meta.metrics.get("controller_mode", "xml_default"),
            "category": "recovery" if tape.meta.perturbed_recovery else "demo",
            "dr_index": int(dr_index),
            "visual_mode": str((visual_dr_meta or {}).get("visual_mode", "clean")),
            "visual_dr_meta_json": visual_dr_meta or {},
            "thermal_state": str(tape.meta.thermal_state),
            "skill": str(tape.meta.skill),
        },
    )


def run_smoke_test() -> None:
    """Verify camera override, 538x216->224x224 render, factory photometric DR, and Stage-2 HDF5 export."""
    import tempfile

    from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, TaskConfig

    profile = load_real2sim_profile()
    calib = profile["calib"]
    priors = profile["priors"]
    spec = VlaContractSpec()

    with TankDeflashTask(
        TaskConfig(gripper_mode="lpg300_latest", controller_mode="mit_phase4")
    ) as task:
        task.reset()
        backup = apply_calibrated_cameras_to_model(task.model, calib)
        try:
            dr = sample_factory_photometric_dr(seed=0, dr_idx=1, priors=priors)
            rgb_by_cam = {}
            n_steps = 10
            for cam in spec.cameras:
                img = render_calibrated_camera(task, cam, out_size=spec.image_size, backend="classic", calib=calib)
                assert img.shape == (224, 224, 3) and img.dtype == np.uint8, f"Bad shape {img.shape}"
                rgb_by_cam[cam] = np.repeat(img[None, ...], n_steps, axis=0)
        finally:
            restore_cameras_on_model(task.model, backup)

        with tempfile.TemporaryDirectory(prefix="r2s_bridge_") as tmpdir:
            out_h5 = Path(tmpdir) / "smoke_vla25hz.h5"
            t_arr = np.arange(n_steps, dtype=np.float64) / float(spec.control_hz)
            meta = export_sim_episode_to_vla_contract_h5(
                out_h5_path=out_h5,
                sim_time=t_arr,
                q_arm_14=np.zeros((n_steps, 14), dtype=np.float32),
                dq_arm_14=np.zeros((n_steps, 14), dtype=np.float32),
                tau_arm_14=np.zeros((n_steps, 14), dtype=np.float32),
                grip_pos_2=np.ones((n_steps, 2), dtype=np.float32),
                ft_net_l_6=np.zeros((n_steps, 6), dtype=np.float32),
                ft_net_r_6=np.zeros((n_steps, 6), dtype=np.float32),
                q_cmd_14=np.zeros((n_steps, 14), dtype=np.float32),
                grip_cmd_2=np.ones((n_steps, 2), dtype=np.float32),
                rgb_by_cam=rgb_by_cam,
                episode_name="smoke_test",
                spec=spec,
                apply_camera_delay=True,
                delay_seed=42,
            )
            with h5py.File(out_h5, "r") as h5f:
                assert h5f.attrs["contract_version"] == CONTRACT_VERSION
                assert h5f["obs/state"].shape == (n_steps, 56)
                assert h5f["action/mit_cmd"].shape == (n_steps, 16)
                for cam in spec.cameras:
                    assert h5f[f"obs/images/{cam}"].shape == (n_steps, 224, 224, 3)
            print("[1C] Bridge smoke test PASSED:", json.dumps({"dr_sample": dr, "meta": meta}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        run_smoke_test()


if __name__ == "__main__":
    main()
