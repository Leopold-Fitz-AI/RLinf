# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Stage-2 Unified 4-End VLA Observation/Action Contract (Real MCAP, MuJoCo Sim, RLinf, 6214 Deploy)."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from feibian.tank_deflash.real2sim.mcap_loader import (
    ARM_IDS,
    DEFAULT_STEREO_CALIB_PATH,
    REAL_JOINT_NAMES,
    StereoLeftUndistorter,
    decode_h264_rgb,
    load_real_episode,
)
from feibian.tank_deflash.real2sim.mit_controller import (
    DEFAULT_ROBOT_XML,
    FT_CALIBRATION,
    PHASE4_ARM_KD,
    PHASE4_ARM_KP,
)

CONTRACT_VERSION = "2.0-real2sim2real"
_FK_MODEL_CACHE: dict[Path, tuple[Any, Any, list[int], dict[str, int]]] = {}


@dataclass(frozen=True)
class CameraLatencySpec:
    """Measured 6214 camera pipeline delay (log_time - header.stamp) for causal sim/deploy parity."""

    head_cam_ms: float = 99.0
    head_cam_jitter_ms: float = 8.0
    l_wrist_cam_ms: float = 15.5
    l_wrist_cam_jitter_ms: float = 4.0
    r_wrist_cam_ms: float = 12.1
    r_wrist_cam_jitter_ms: float = 4.0


@dataclass(frozen=True)
class SafetyEnvelope:
    """Hard safety envelope enforced identically in MuJoCo OOD eval and 6214 deployment."""

    max_joint_step_rad: float = 0.12  # at 25 Hz -> 3.0 rad/s max slewing rate
    max_wrist_torque_nm: float = 18.0  # 90% of 20 Nm wrist URDF limit
    max_contact_force_n: float = 75.0  # single-arm net F/T ceiling
    max_arm_torque_nm: float = 50.0  # uqi_middleware_motion cmd_effort_limit
    min_cmd_dt_s: float = 0.02


@dataclass(frozen=True)
class VlaContractSpec:
    """Isomorphic observation/action specification shared by Real, Sim, RLinf, and 6214 Deploy."""

    control_hz: int = 25  # 20 or 25 Hz (divides 50 Hz state & 250 Hz cmd cleanly)
    image_size: tuple[int, int] = (224, 224)  # (W, H) RGB uint8
    cameras: tuple[str, ...] = ("head_cam", "L_wrist_cam", "R_wrist_cam")
    stereo_top_crop_frac: float = 0.28
    stereo_side_crop_frac: float = 0.298
    ft_tare_window_s: float = 0.50
    causal_camera_alignment: bool = True  # True: sample latest frame arrived by t (matches real deploy!)
    latency: CameraLatencySpec = CameraLatencySpec()
    safety: SafetyEnvelope = SafetyEnvelope()
    # Frozen Phase-4 MIT gains (must be identical in DAQ, Sim, and Real Deploy)
    mit_kp_14: tuple[float, ...] = tuple(float(x) for x in PHASE4_ARM_KP)
    mit_kd_14: tuple[float, ...] = tuple(float(x) for x in PHASE4_ARM_KD)

    @property
    def state_dim(self) -> int:
        # q_arm(14) + dq_arm(14) + tau_arm(14) + grip_pos(2) + ft_L(6) + ft_R(6) = 56
        return 56

    @property
    def action_dim(self) -> int:
        # q_cmd_arm(14) + grip_cmd(2) = 16
        return 16

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": CONTRACT_VERSION,
            "control_hz": self.control_hz,
            "image_size": list(self.image_size),
            "cameras": list(self.cameras),
            "stereo_top_crop_frac": self.stereo_top_crop_frac,
            "stereo_side_crop_frac": self.stereo_side_crop_frac,
            "ft_tare_window_s": self.ft_tare_window_s,
            "causal_camera_alignment": self.causal_camera_alignment,
            "state_dim": self.state_dim,
            "state_layout": [
                "q_arm_14 (rad, L[4..10]+R[11..17])",
                "dq_arm_14 (rad/s)",
                "tau_arm_14 (Nm)",
                "grip_pos_2 ([0 closed..1 open])",
                "ft_net_L_6 (N, Nm, 0.5s tared)",
                "ft_net_R_6 (N, Nm, 0.5s tared)",
            ],
            "action_dim": self.action_dim,
            "action_layout": [
                "q_cmd_arm_14 (MIT target rad, L[4..10]+R[11..17])",
                "grip_cmd_2 ([0 closed..1 open])",
            ],
            "mit_kp_14": list(self.mit_kp_14),
            "mit_kd_14": list(self.mit_kd_14),
            "latency_ms": {
                "head_cam": [self.latency.head_cam_ms, self.latency.head_cam_jitter_ms],
                "L_wrist_cam": [self.latency.l_wrist_cam_ms, self.latency.l_wrist_cam_jitter_ms],
                "R_wrist_cam": [self.latency.r_wrist_cam_ms, self.latency.r_wrist_cam_jitter_ms],
            },
            "safety": {
                "max_joint_step_rad": self.safety.max_joint_step_rad,
                "max_wrist_torque_nm": self.safety.max_wrist_torque_nm,
                "max_contact_force_n": self.safety.max_contact_force_n,
            },
        }


class CameraDelayBuffer:
    """Simulates exact 6214 camera pipeline delays inside MuJoCo rollouts."""

    def __init__(
        self,
        latency: CameraLatencySpec = CameraLatencySpec(),
        rng: np.random.Generator | None = None,
        randomize: bool = False,
    ) -> None:
        self.rng = rng or np.random.default_rng(0)
        self.randomize = randomize
        self.nominal_s = {
            "head_cam": latency.head_cam_ms * 1e-3,
            "L_wrist_cam": latency.l_wrist_cam_ms * 1e-3,
            "R_wrist_cam": latency.r_wrist_cam_ms * 1e-3,
        }
        self.jitter_s = {
            "head_cam": latency.head_cam_jitter_ms * 1e-3,
            "L_wrist_cam": latency.l_wrist_cam_jitter_ms * 1e-3,
            "R_wrist_cam": latency.r_wrist_cam_jitter_ms * 1e-3,
        }
        self._buf: dict[str, deque[tuple[float, np.ndarray]]] = {
            c: deque(maxlen=16) for c in self.nominal_s
        }

    def reset(self) -> None:
        for q in self._buf.values():
            q.clear()

    def push(self, cam: str, capture_time_s: float, rgb: np.ndarray) -> None:
        delay = self.nominal_s[cam]
        if self.randomize:
            delay = max(0.0, delay + float(self.rng.uniform(-self.jitter_s[cam], self.jitter_s[cam])))
        arrive_time_s = capture_time_s + delay
        self._buf[cam].append((arrive_time_s, rgb))

    def get_latest(self, cam: str, query_time_s: float) -> np.ndarray:
        q = self._buf[cam]
        if not q:
            raise RuntimeError(f"CameraDelayBuffer[{cam}] is empty at t={query_time_s:.3f}s")
        chosen = q[0][1]
        for arrive_t, img in q:
            if arrive_t <= query_time_s + 1e-9:
                chosen = img
            else:
                break
        return chosen


def sanitize_and_clip_action(
    raw_action_16: np.ndarray,
    prev_q_cmd_14: np.ndarray,
    safety: SafetyEnvelope = SafetyEnvelope(),
) -> np.ndarray:
    """Enforce identical safety slewing & range limits in both MuJoCo and 6214 deployment."""
    act = np.asarray(raw_action_16, dtype=np.float64).reshape(16).copy()
    if not np.all(np.isfinite(act)):
        raise ValueError("Non-finite policy action detected")
    dq = np.clip(act[:14] - prev_q_cmd_14, -safety.max_joint_step_rad, safety.max_joint_step_rad)
    act[:14] = prev_q_cmd_14 + dq
    act[14:16] = np.clip(act[14:16], 0.0, 1.0)
    return act.astype(np.float32)


def _resample_piecewise_const(t_grid: np.ndarray, src_t: np.ndarray, src_v: np.ndarray, default_val: float) -> np.ndarray:
    out = np.full(len(t_grid), default_val, dtype=np.float64)
    if len(src_t) == 0:
        return out
    idx = np.searchsorted(src_t, t_grid, side="right") - 1
    valid = idx >= 0
    out[valid] = src_v[idx[valid]]
    return out


def _get_fk_context(
    robot_xml: Path | None = None,
) -> tuple[Any, Any, list[int], dict[str, int]] | None:
    """Return cached MuJoCo FK context ``(model, data, joint_qadr, ft_site_id)`` or None if unavailable."""
    xml_path = Path(robot_xml or DEFAULT_ROBOT_XML).resolve()
    if xml_path in _FK_MODEL_CACHE:
        return _FK_MODEL_CACHE[xml_path]
    if not xml_path.is_file():
        return None
    try:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        qadr = [
            int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
            for jn in REAL_JOINT_NAMES
        ]
        ft_sid = {
            s: int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{s}_ft_site"))
            for s in ("L", "R")
        }
        if min(ft_sid.values()) < 0:
            return None
        ctx = (model, data, qadr, ft_sid)
        _FK_MODEL_CACHE[xml_path] = ctx
        return ctx
    except Exception:
        return None


def compensate_real_ft_gravity(
    t_grid: np.ndarray,
    q_all: np.ndarray | None,
    ft_raw_6: np.ndarray,
    side: str,
    ft_calib: dict[str, Any] | None,
    *,
    tare_window_s: float = 0.50,
    apply_residual_tare: bool = True,
    robot_xml: Path | None = None,
    g_mag: float = 9.80665,
) -> tuple[np.ndarray, bool]:
    """Subtract pose-dependent tool gravity & bias from raw 6-axis F/T using FK + Probe-1 calib.

    Falls back to static initial-window tare when calibration or FK is unavailable, and
    returns ``(ft_net_6, gravity_compensated)``.
    """
    ft_raw = np.asarray(ft_raw_6, dtype=np.float64)
    n_steps = len(ft_raw)
    if n_steps == 0:
        return ft_raw.copy(), False
    t_arr = np.asarray(t_grid, dtype=np.float64)
    tare_mask = (t_arr - t_arr[0]) <= tare_window_s
    if int(np.sum(tare_mask)) < 3:
        tare_mask = np.zeros(n_steps, dtype=bool)
        tare_mask[: min(5, n_steps)] = True

    cal = ft_calib.get(side) if isinstance(ft_calib, dict) else None
    has_force_model = isinstance(cal, dict) and (
        "M_grav_kg" in cal or ("m_tool_kg" in cal and "R_sensor_from_mjsite" in cal)
    )
    fk_ctx = (
        _get_fk_context(robot_xml)
        if (has_force_model and q_all is not None and len(q_all) == n_steps)
        else None
    )
    if not has_force_model or fk_ctx is None or q_all is None:
        return ft_raw - np.mean(ft_raw[tare_mask], axis=0), False

    import mujoco

    model, data, qadr, ft_sid = fk_ctx
    sid = ft_sid[side]
    q_arr = np.asarray(q_all, dtype=np.float64)
    g_world = np.array([0.0, 0.0, -float(g_mag)], dtype=np.float64)

    use_affine = "M_grav_kg" in cal
    m_grav = np.asarray(cal["M_grav_kg"], dtype=np.float64) if use_affine else None
    r_s_from_mj = (
        np.asarray(cal["R_sensor_from_mjsite"], dtype=np.float64)
        if "R_sensor_from_mjsite" in cal
        else None
    )
    m_tool = float(cal.get("m_tool_kg", 0.0))
    f_bias = np.asarray(
        cal.get("f_bias_affine_N", cal.get("f_bias_N", np.zeros(3)))
        if use_affine
        else cal.get("f_bias_N", np.zeros(3)),
        dtype=np.float64,
    )
    com_s = (
        np.asarray(cal["com_sensor_m"], dtype=np.float64)
        if "com_sensor_m" in cal
        else None
    )
    t_bias = np.asarray(cal.get("t_bias_Nm", np.zeros(3)), dtype=np.float64)

    n_cols = min(len(qadr), q_arr.shape[1])
    ft_net = np.empty_like(ft_raw, dtype=np.float64)
    for i in range(n_steps):
        data.qpos[:] = 0.0
        for k in range(n_cols):
            data.qpos[qadr[k]] = float(q_arr[i, k])
        mujoco.mj_kinematics(model, data)
        r_ws = data.site_xmat[sid].reshape(3, 3)
        g_site = r_ws.T @ g_world
        if m_grav is not None:
            f_grav = m_grav @ g_site
        else:
            assert r_s_from_mj is not None
            f_grav = m_tool * (r_s_from_mj @ g_site)
        ft_net[i, :3] = ft_raw[i, :3] - f_bias - f_grav

        if com_s is not None and r_s_from_mj is not None and m_tool > 0.0:
            t_grav = np.cross(com_s, m_tool * (r_s_from_mj @ g_site))
        elif com_s is not None:
            t_grav = np.cross(com_s, f_grav)
        else:
            t_grav = np.zeros(3, dtype=np.float64)
        ft_net[i, 3:6] = ft_raw[i, 3:6] - t_bias - t_grav

    if apply_residual_tare and tare_window_s > 0.0:
        ft_net -= np.mean(ft_net[tare_mask], axis=0)
    return ft_net, True


def export_real_mcap_to_vla_h5(
    mcap_path: Path | str,
    out_h5_path: Path | str,
    spec: VlaContractSpec = VlaContractSpec(),
    calib_path: Path = DEFAULT_STEREO_CALIB_PATH,
    decode_images: bool = True,
    ft_gravity_calib_path: Path | str | None = FT_CALIBRATION,
    ft_calib: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert one raw 6214 MCAP episode into the unified 4-end VLA HDF5 contract."""
    ep = load_real_episode(mcap_path, load_video_bytes=decode_images)
    undist = StereoLeftUndistorter.from_json(
        calib_path,
        top_crop_frac=spec.stereo_top_crop_frac,
        side_crop_frac=spec.stereo_side_crop_frac,
    )

    if ft_calib is None and ft_gravity_calib_path is not None:
        ft_path = Path(ft_gravity_calib_path)
        if ft_path.is_file():
            ft_calib = json.loads(ft_path.read_text(encoding="utf-8"))

    # Uniform header.stamp grid over active overlap of state & cmd
    t_start = float(max(ep.state_t[0], ep.cmd_t[0]))
    t_end = float(min(ep.state_t[-1], ep.cmd_t[-1]))
    dt = 1.0 / float(spec.control_hz)
    t_grid = np.arange(t_start, t_end - 1e-6, dt, dtype=np.float64)
    n_steps = len(t_grid)

    # Interpolate proprioception onto header.stamp grid
    q_all = np.column_stack(
        [np.interp(t_grid, ep.state_t, ep.state_q[:, j]) for j in range(ep.state_q.shape[1])]
    )
    arm_cols = list(ARM_IDS)
    q_arm = q_all[:, arm_cols]
    dq_arm = np.column_stack([np.interp(t_grid, ep.state_t, ep.state_dq[:, j]) for j in arm_cols])
    tau_arm = np.column_stack([np.interp(t_grid, ep.state_t, ep.state_tau[:, j]) for j in arm_cols])

    grip_l = np.clip(np.interp(t_grid, ep.grip_state_t["L"], ep.grip_state_pos["L"]) / 0.050, 0.0, 1.0)
    grip_r = np.clip(np.interp(t_grid, ep.grip_state_t["R"], ep.grip_state_pos["R"]) / 0.050, 0.0, 1.0)

    # Dynamic pose-dependent 6-axis F/T gravity compensation via FK + Probe-1 calib (clean fallback if unavailable)
    ft_net: dict[str, np.ndarray] = {}
    ft_comp_flags: list[bool] = []
    for side in ("L", "R"):
        ft_raw = np.column_stack([np.interp(t_grid, ep.ft_t[side], ep.ft_wrench[side][:, k]) for k in range(6)])
        ft_side, did_comp = compensate_real_ft_gravity(
            t_grid,
            q_all,
            ft_raw,
            side,
            ft_calib,
            tare_window_s=spec.ft_tare_window_s,
            apply_residual_tare=True,
        )
        ft_net[side] = ft_side
        ft_comp_flags.append(did_comp)
    ft_gravity_compensated = all(ft_comp_flags)

    obs_state = np.concatenate(
        [q_arm, dq_arm, tau_arm, grip_l[:, None], grip_r[:, None], ft_net["L"], ft_net["R"]],
        axis=1,
    ).astype(np.float32)

    # Actions: MIT target q_cmd_arm(14) + gripper cmd(2)
    # Sample nearest cmd_t >= t_grid (the command active for the step starting at t_grid)
    q_cmd = np.column_stack([np.interp(t_grid, ep.cmd_t, ep.cmd_q[:, k]) for k in range(14)])
    gc_l = np.clip(
        _resample_piecewise_const(t_grid, ep.grip_cmd_t["L"], ep.grip_cmd_pos["L"], float(ep.grip_state_pos["L"][0])) / 0.050,
        0.0,
        1.0,
    )
    gc_r = np.clip(
        _resample_piecewise_const(t_grid, ep.grip_cmd_t["R"], ep.grip_cmd_pos["R"], float(ep.grip_state_pos["R"][0])) / 0.050,
        0.0,
        1.0,
    )
    action = np.concatenate([q_cmd, gc_l[:, None], gc_r[:, None]], axis=1).astype(np.float32)

    # Images: decode unique needed frames (with causal log_time or zero-lag header.stamp alignment)
    out_w, out_h = spec.image_size
    obs_imgs: dict[str, np.ndarray] = {}
    cam_align_lags_ms: dict[str, float] = {}
    if decode_images and ep.cam_h264 is not None:
        for cam in spec.cameras:
            # Causal: use arrival time (cam_log_t); non-causal: use capture time (cam_t)
            ref_t = ep.cam_log_t[cam] if spec.causal_camera_alignment else ep.cam_t[cam]
            idxs = np.clip(np.searchsorted(ref_t, t_grid, side="right") - 1, 0, len(ref_t) - 1)
            cam_align_lags_ms[cam] = float(np.median((t_grid - ep.cam_t[cam][idxs]) * 1e3))
            cache: dict[int, np.ndarray] = {}
            arr_out = np.zeros((n_steps, out_h, out_w, 3), dtype=np.uint8)
            for step_i, fidx in enumerate(idxs):
                fi = int(fidx)
                if fi not in cache:
                    rgb = decode_h264_rgb(ep.cam_h264[cam][fi])
                    if cam == "head_cam":
                        rgb = undist.undistort_and_crop(rgb)
                    import cv2

                    cache[fi] = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
                arr_out[step_i] = cache[fi]
            obs_imgs[cam] = arr_out

    out_p = Path(out_h5_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_p, "w") as h5f:
        h5f.attrs["contract_version"] = CONTRACT_VERSION
        h5f.attrs["source"] = "real_6214_mcap"
        h5f.attrs["episode_name"] = ep.name
        h5f.attrs["control_hz"] = spec.control_hz
        h5f.attrs["num_steps"] = n_steps
        h5f.attrs["spec_json"] = json.dumps(spec.to_dict(), sort_keys=True)
        h5f.attrs["ft_gravity_compensated"] = bool(ft_gravity_compensated)
        h5f.attrs["complete"] = True

        g_obs = h5f.create_group("obs")
        g_obs.create_dataset("timestamp_s", data=t_grid)
        g_obs.create_dataset("state", data=obs_state, compression="lzf")
        for cam, img_arr in obs_imgs.items():
            g_obs.create_dataset(f"images/{cam}", data=img_arr, compression="lzf")

        g_act = h5f.create_group("action")
        g_act.create_dataset("mit_cmd", data=action, compression="lzf")
        g_act.create_dataset("mit_kp", data=np.asarray(spec.mit_kp_14, dtype=np.float32))
        g_act.create_dataset("mit_kd", data=np.asarray(spec.mit_kd_14, dtype=np.float32))

    return {
        "out_path": str(out_p),
        "num_steps": n_steps,
        "duration_s": round(float(t_grid[-1] - t_grid[0]), 2),
        "state_shape": list(obs_state.shape),
        "action_shape": list(action.shape),
        "image_shapes": {k: list(v.shape) for k, v in obs_imgs.items()},
        "effective_cam_age_p50_ms": {k: round(v, 1) for k, v in cam_align_lags_ms.items()},
        "ft_gravity_compensated": bool(ft_gravity_compensated),
        "finite_ok": bool(np.all(np.isfinite(obs_state)) and np.all(np.isfinite(action))),
    }
