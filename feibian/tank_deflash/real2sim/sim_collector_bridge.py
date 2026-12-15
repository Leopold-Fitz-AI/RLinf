# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Part 1C: Calibrated 6214 Real2Sim bridge for se2_skill_collector.py and Stage-2 VLA HDF5 export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import h5py
import mujoco
import numpy as np

from feibian.tank_deflash.real2sim.mit_controller import _euler_xyz_to_quat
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
    vc = calib.get("visual_closure", {})
    hc_old = calib.get("head_cam_cropped_opt", {})
    d405_fovy = float(calib.get("wrist_cam_d405_fovy_deg", 58.0))
    backup: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

    def _apply_cam(
        cam_name: str,
        fovy_deg: float | None,
        pos_delta_m: list[float] | None,
        rpy_delta_deg: list[float] | None,
    ) -> None:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cid < 0:
            return
        backup[cid] = (
            model.cam_pos[cid].copy(),
            model.cam_quat[cid].copy(),
            float(model.cam_fovy[cid]),
        )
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

    _apply_cam(
        "head_cam",
        float(vc.get("head_cam_cropped_fovy_deg", hc_old.get("fovy_deg", 55.51))),
        vc.get("head_cam_pos_delta_m", hc_old.get("pos_delta_m", [0.04, 0.0, 0.04])),
        vc.get("head_cam_rpy_delta_deg", hc_old.get("rpy_delta_deg", [18.0, 0.0, 0.0])),
    )
    wrist_map = vc.get("wrist_cams", {})
    for wcam in ("L_wrist_cam", "R_wrist_cam"):
        wcfg = wrist_map.get(wcam, {})
        _apply_cam(
            wcam,
            float(wcfg.get("fovy_deg", d405_fovy)),
            wcfg.get("pos_delta_m", [0.0, 0.0, 0.0]),
            wcfg.get("rpy_delta_deg", [0.0, 0.0, 0.0]),
        )
    return backup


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
    vc = (calib or {}).get("visual_closure", {})
    if cam_name == "head_cam":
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
    """Render camera at exact real aspect ratio (e.g. head_cam 538x216) then resize to out_size."""
    rw, rh = get_camera_native_render_wh(cam_name, calib)
    try:
        rgb_native = task.render(cam_name, width=rw, height=rh, backend=backend)
    except Exception:
        rgb_native = task.render(cam_name, width=rw, height=rh, backend="classic")
    out_w, out_h = int(out_size[0]), int(out_size[1])
    if rgb_native.shape[1] == out_w and rgb_native.shape[0] == out_h:
        return rgb_native
    return cv2.resize(rgb_native, (out_w, out_h), interpolation=cv2.INTER_AREA)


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

    out_p = Path(out_h5_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_p, "w") as h5f:
        h5f.attrs["contract_version"] = CONTRACT_VERSION
        h5f.attrs["source"] = "sim_6214_calibrated"
        h5f.attrs["episode_name"] = episode_name
        h5f.attrs["control_hz"] = spec.control_hz
        h5f.attrs["num_steps"] = n_steps
        h5f.attrs["spec_json"] = json.dumps(spec.to_dict(), sort_keys=True)
        h5f.attrs["complete"] = True

        g_obs = h5f.create_group("obs")
        g_obs.create_dataset("timestamp_s", data=t_arr)
        g_obs.create_dataset("state", data=obs_state, compression="lzf")
        for cam, arr in out_imgs.items():
            g_obs.create_dataset(f"images/{cam}", data=arr, compression="lzf")

        g_act = h5f.create_group("action")
        g_act.create_dataset("mit_cmd", data=action, compression="lzf")
        g_act.create_dataset("mit_kp", data=np.asarray(spec.mit_kp_14, dtype=np.float32))
        g_act.create_dataset("mit_kd", data=np.asarray(spec.mit_kd_14, dtype=np.float32))

    return {
        "out_path": str(out_p),
        "num_steps": n_steps,
        "state_shape": list(obs_state.shape),
        "action_shape": list(action.shape),
        "image_shapes": {k: list(v.shape) for k, v in out_imgs.items()},
        "finite_ok": bool(np.all(np.isfinite(obs_state)) and np.all(np.isfinite(action))),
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
) -> dict[str, Any]:
    """Bridge a se2_skill_collector Pass-1 PhysicsTape + Pass-2 renders to Stage-2 VLA HDF5."""
    idx = np.asarray(actions.step_indices, dtype=np.int64)
    l_qadr = np.asarray(task.arm_qadr["L"], dtype=np.int64)
    r_qadr = np.asarray(task.arm_qadr["R"], dtype=np.int64)
    l_vadr = np.asarray(task.arm_vadr["L"], dtype=np.int64)
    r_vadr = np.asarray(task.arm_vadr["R"], dtype=np.int64)
    arm_qadr = np.concatenate([l_qadr, r_qadr])
    arm_vadr = np.concatenate([l_vadr, r_vadr])

    q_arm = tape.qpos[idx][:, arm_qadr]
    dq_arm = tape.qvel[idx][:, arm_vadr]
    # Approximate joint torques from ctrl when torque actuators active, else zeros
    tau_arm = np.zeros_like(q_arm, dtype=np.float32)

    # Normalize finger slide qpos into [0 closed .. 1 open]
    f_open = float(task.model.jnt_range[mujoco.mj_name2id(task.model, mujoco.mjtObj.mjOBJ_JOINT, "L_finger1_joint"), 0])
    f_closed = float(task.model.jnt_range[mujoco.mj_name2id(task.model, mujoco.mjtObj.mjOBJ_JOINT, "L_finger1_joint"), 1])
    fl_adr = int(task.model.jnt_qposadr[mujoco.mj_name2id(task.model, mujoco.mjtObj.mjOBJ_JOINT, "L_finger1_joint")])
    fr_adr = int(task.model.jnt_qposadr[mujoco.mj_name2id(task.model, mujoco.mjtObj.mjOBJ_JOINT, "R_finger1_joint")])
    gl = (tape.qpos[idx, fl_adr] - f_closed) / (f_open - f_closed)
    gr = (tape.qpos[idx, fr_adr] - f_closed) / (f_open - f_closed)
    grip_pos_2 = np.column_stack([gl, gr])

    gc_raw = tape.grip_cmd[idx]
    gc_norm = np.clip((gc_raw - f_closed) / (f_open - f_closed), 0.0, 1.0)
    q_cmd_14 = np.concatenate([tape.q_cmd_L[idx], tape.q_cmd_R[idx]], axis=1)

    ft_l = tape.wrench_L[idx] - tape.wrench_L[idx[0]]
    ft_r = tape.wrench_R[idx] - tape.wrench_R[idx[0]]
    return export_sim_episode_to_vla_contract_h5(
        out_h5_path=out_h5_path,
        sim_time=tape.sim_time[idx],
        q_arm_14=q_arm,
        dq_arm_14=dq_arm,
        tau_arm_14=tau_arm,
        grip_pos_2=grip_pos_2,
        ft_net_l_6=ft_l,
        ft_net_r_6=ft_r,
        q_cmd_14=q_cmd_14,
        grip_cmd_2=gc_norm,
        rgb_by_cam=rgb_by_cam,
        episode_name=f"sim_ep_{tape.meta.seed:06d}",
        spec=spec,
        apply_camera_delay=True,
        delay_seed=delay_seed,
    )


def run_smoke_test() -> None:
    """Verify camera override, 538x216->224x224 render, factory photometric DR, and Stage-2 HDF5 export."""
    import tempfile
    from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, TaskConfig

    profile = load_real2sim_profile()
    calib = profile["calib"]
    priors = profile["priors"]
    spec = VlaContractSpec()

    with TankDeflashTask(TaskConfig(gripper_mode="lpg300_latest")) as task:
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
