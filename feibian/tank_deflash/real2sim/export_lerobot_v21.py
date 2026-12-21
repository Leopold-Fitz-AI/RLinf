# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Unified LeRobot v2.1 + Sidecar exporter for Cruzr S2 #6214 sim HDF5 and real MCAP data."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np

try:
    from rlinf.utils.logging import get_logger as _get_rlinf_logger

    _LOGGER = _get_rlinf_logger()
except Exception:
    _LOGGER = logging.getLogger("real2sim.export_lerobot_v21")

from feibian.tank_deflash.real2sim.mcap_loader import (
    ARM_IDS,
    DEFAULT_STEREO_CALIB_PATH,
    DEFAULT_WRIST_INTRINSICS_PATH,
    D405WristUndistorter,
    StereoLeftUndistorter,
    decode_h264_rgb,
    load_real_episode,
)
from feibian.tank_deflash.real2sim.vla_contract import (
    CONTRACT_VERSION,
    VlaContractSpec,
    _resample_piecewise_const,
    load_wrist_undistorters,
)

DEFAULT_CALIB_JSON = (
    Path(__file__).resolve().parent / "calib" / "real2sim_6214_calibrated.json"
)
DEFAULT_FT_GRAVITY_JSON = (
    Path(__file__).resolve().parent / "calib" / "ft_gravity_6214.json"
)
DEFAULT_TASK_PROMPT = (
    "stabilize the G426 fuel tank with silicone pad and peel off the HDPE flash"
)

CAMERA_KEYS = ("head_cam", "L_wrist_cam", "R_wrist_cam")
OPENPI_CRUZR_CAM_MAP = {
    "head_cam": "cam_high",
    "L_wrist_cam": "wrist_left",
    "R_wrist_cam": "wrist_right",
}
STATE_NAMES_28 = (
    [f"q_L_{i}" for i in range(7)]
    + [f"q_R_{i}" for i in range(7)]
    + ["grip_pos_L", "grip_pos_R"]
    + [f"ft_L_{a}" for a in ("fx", "fy", "fz", "tx", "ty", "tz")]
    + [f"ft_R_{a}" for a in ("fx", "fy", "fz", "tx", "ty", "tz")]
)
STATE_28_INDICES = list(range(0, 14)) + [42, 43] + list(range(44, 56))
STATE_NAMES = (
    [f"q_L_{i}" for i in range(7)]
    + [f"q_R_{i}" for i in range(7)]
    + [f"dq_L_{i}" for i in range(7)]
    + [f"dq_R_{i}" for i in range(7)]
    + [f"tau_L_{i}" for i in range(7)]
    + [f"tau_R_{i}" for i in range(7)]
    + ["grip_pos_L", "grip_pos_R"]
    + [f"ft_L_{a}" for a in ("fx", "fy", "fz", "tx", "ty", "tz")]
    + [f"ft_R_{a}" for a in ("fx", "fy", "fz", "tx", "ty", "tz")]
)
ACTION_NAMES = (
    [f"q_cmd_L_{i}" for i in range(7)]
    + [f"q_cmd_R_{i}" for i in range(7)]
    + ["grip_cmd_L", "grip_cmd_R"]
)


def sha256_file(path: Path | None) -> str | None:
    """Return hex SHA-256 of a file, or None if missing."""
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_mp4_imageio_ffmpeg(frames_rgb: np.ndarray, out_path: Path, fps: int) -> str:
    """Encode ``(T, H, W, 3)`` uint8 RGB frames into genuine H.264 MP4 via imageio_ffmpeg."""
    import imageio_ffmpeg

    t_len, h, w, _ = frames_rgb.shape
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_path = out_path.with_name(
        f".{out_path.name}.tmp.{os.getpid()}.{time.time_ns()}.mp4"
    )
    cmd = [
        ffmpeg_exe,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{int(w)}x{int(h)}",
        "-r",
        f"{int(fps)}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    try:
        assert proc.stdin is not None
        for i in range(t_len):
            proc.stdin.write(
                np.ascontiguousarray(frames_rgb[i], dtype=np.uint8).tobytes()
            )
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        rc = proc.wait()
        if rc != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            err = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"ffmpeg libx264 exited with code {rc} encoding {out_path}: {err}"
            )
        os.replace(tmp_path, out_path)
        return "h264"
    except Exception:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        tmp_path.unlink(missing_ok=True)
        raise


def _write_mp4(frames_rgb: np.ndarray, out_path: Path, fps: int) -> str:
    """Encode ``(T, H, W, 3)`` uint8 RGB frames into MP4 and return the actual codec written.

    Prefers genuine H.264 via PyAV (``libx264``), then ``imageio_ffmpeg`` (``libx264``),
    and only falls back to OpenCV ``mp4v`` (returned honestly as ``"mpeg4"``) if neither
    H.264 encoder is available.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3:
        raise ValueError(f"Expected (T, H, W, 3) RGB array, got {frames_rgb.shape}")
    t_len, h, w, _ = frames_rgb.shape
    if t_len == 0:
        raise ValueError(
            f"Expected non-empty frame sequence for {out_path}, got 0 frames"
        )

    try:
        import av

        with av.open(str(out_path), mode="w") as container:
            stream = container.add_stream("libx264", rate=int(fps))
            codec = stream.codec_context
            codec.width = int(w)
            codec.height = int(h)
            codec.pix_fmt = "yuv420p"
            codec.options = {"crf": "20", "preset": "fast"}
            for i in range(t_len):
                frame = av.VideoFrame.from_ndarray(
                    np.ascontiguousarray(frames_rgb[i], dtype=np.uint8), format="rgb24"
                )
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        return "h264"
    except Exception:
        pass

    try:
        return _write_mp4_imageio_ffmpeg(frames_rgb, out_path, fps=int(fps))
    except Exception as exc:
        _LOGGER.warning(
            "Both PyAV and imageio_ffmpeg H.264 encoding failed (%s); falling back to OpenCV mp4v "
            "(recording actual video.codec='mpeg4').",
            exc,
        )

    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (int(w), int(h)))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {out_path}")
    try:
        for i in range(t_len):
            writer.write(cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    return "mpeg4"


def _probe_mp4_codec(video_path: Path) -> str:
    """Return normalized video codec name (e.g. 'h264', 'mpeg4') by inspecting the container."""
    try:
        import av

        with av.open(str(video_path), mode="r") as container:
            if container.streams.video:
                return str(container.streams.video[0].codec_context.name or "").lower()
    except Exception:
        pass
    try:
        import imageio_ffmpeg

        gen = imageio_ffmpeg.read_frames(str(video_path))
        try:
            meta = next(gen)
        finally:
            gen.close()
        raw_codec = str(meta.get("codec", "")).lower()
        return raw_codec.split()[0] if raw_codec else ""
    except Exception:
        return ""


def _count_mp4_frames(video_path: Path) -> tuple[int, tuple[int, int]]:
    """Return (frame_count, (width, height)) by decoding video packets."""
    try:
        import av

        count = 0
        wh = (0, 0)
        with av.open(str(video_path), mode="r") as container:
            for frame in container.decode(video=0):
                if count == 0:
                    wh = (int(frame.width), int(frame.height))
                count += 1
        return count, wh
    except Exception:
        pass

    try:
        import imageio_ffmpeg

        n_frames, _ = imageio_ffmpeg.count_frames_and_secs(str(video_path))
        gen = imageio_ffmpeg.read_frames(str(video_path))
        try:
            meta = next(gen)
        finally:
            gen.close()
        size = meta.get("size", (0, 0))
        return int(n_frames), (int(size[0]), int(size[1]))
    except Exception:
        pass

    import cv2

    cap = cv2.VideoCapture(str(video_path))
    count = 0
    wh = (0, 0)
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if count == 0:
                wh = (int(bgr.shape[1]), int(bgr.shape[0]))
            count += 1
    finally:
        cap.release()
    return count, wh


def _sim_parent(path: Path, attrs: Any) -> str:
    seed = int(attrs.get("parent_seed", -1))
    if seed >= 0:
        return f"sim:{attrs.get('skill', 'full')}:{seed}"
    return "sim:" + path.stem.split("_dr")[0]


def _load_sim_h5_episode(h5_path: Path, spec: VlaContractSpec) -> dict[str, Any]:
    """Load one sim vla_contract_25hz HDF5 episode."""
    with h5py.File(h5_path, "r") as f:
        if f.attrs.get("controller_mode") == "mit_phase4":
            for key, gains in (("mit_kp", spec.mit_kp_14), ("mit_kd", spec.mit_kd_14)):
                if f"action/{key}" not in f or not np.array_equal(
                    f[f"action/{key}"][:], np.asarray(gains, dtype=np.float32)
                ):
                    raise ValueError(f"MIT gain mismatch in {h5_path} for {key}")
        state = np.asarray(f["obs/state"][:], dtype=np.float32)
        action = np.asarray(f["action/mit_cmd"][:], dtype=np.float32)
        ts = np.asarray(f["obs/timestamp_s"][:], dtype=np.float64)
        imgs = {
            cam: np.asarray(f[f"obs/images/{cam}"][:], dtype=np.uint8)
            for cam in spec.cameras
        }
        attrs = {k: f.attrs[k] for k in f.attrs}

    parent_seed = int(attrs.get("parent_seed", -1))
    dr_index = int(attrs.get("dr_index", 0))
    visual_mode = str(attrs.get("visual_mode", "clean"))
    skill = str(attrs.get("skill", "full"))
    versions = json.loads(attrs.get("versions", "{}"))
    if skill in {
        "peel_long_fixed",
        "peel_short_fixed",
        "align_south_fixed",
        "station_cycle_v2",
    }:
        if (
            not attrs.get("complete")
            or not attrs.get("replay_passed")
            or parent_seed < 0
            or not {"controller", "scene", "calibration", "config", "schema"}.issubset(
                versions
            )
            or attrs.get("control_hz") != 25
            or attrs.get("contract_version") != CONTRACT_VERSION
            or attrs.get("controller_mode") != "mit_phase4"
            or skill == "station_cycle_v2"
        ):
            raise ValueError(f"Unverified station trajectory {h5_path}")
        if (
            state.shape != (len(ts), 56)
            or action.shape != (len(ts), 16)
            or not len(ts)
            or not np.isfinite(state).all()
            or not np.isfinite(action).all()
            or not np.allclose(np.diff(ts), 1 / spec.control_hz, atol=1e-6)
        ):
            raise ValueError(f"Invalid 25 Hz episode {h5_path}")
        if (
            np.any(
                np.linalg.norm(state[:, 44:47], axis=1)
                > spec.safety.max_contact_force_n
            )
            or np.any(
                np.linalg.norm(state[:, 50:53], axis=1)
                > spec.safety.max_contact_force_n
            )
            or np.any(
                np.abs(state[:, [32, 33, 34, 39, 40, 41]])
                > spec.safety.max_wrist_torque_nm
            )
        ):
            raise ValueError(f"Force or wrist torque exceeded in {h5_path}")
        if any(
            img.shape != (len(ts), spec.image_size[1], spec.image_size[0], 3)
            for img in imgs.values()
        ):
            raise ValueError(f"Invalid camera stream in {h5_path}")
    parent_id = _sim_parent(h5_path, attrs)

    return {
        "source": f"sim_{visual_mode}",
        "versions": versions,
        "category": str(attrs.get("category", "demo")),
        "skill": skill,
        "visual_mode": visual_mode,
        "parent_id": parent_id,
        "dr_index": dr_index,
        "raw_source_path": str(h5_path),
        "task_prompt": str(attrs.get("task_prompt", DEFAULT_TASK_PROMPT)),
        "state": state,
        "action": action,
        "timestamp_s": ts - ts[0] if len(ts) else ts,
        "images": imgs,
    }


class _RealGravityCompensator:
    """Lazy Probe-1 kinematic gravity stripper for real 6214 MCAP F/T channels."""

    def __init__(self, ft_gravity_json: Path | None) -> None:
        self.enabled = False
        self.ft_calib: dict[str, Any] = {}
        self._model = None
        self._data = None
        self._bindings = None
        if ft_gravity_json is not None and ft_gravity_json.is_file():
            self.ft_calib = json.loads(ft_gravity_json.read_text(encoding="utf-8"))
            self.enabled = "L" in self.ft_calib and "R" in self.ft_calib

    def _ensure_mj(self) -> None:
        if self._model is not None:
            return

        from feibian.tank_deflash.real2sim.mit_controller import (
            SysIdParams,
            build_real2sim_model,
        )

        self._bindings = build_real2sim_model(
            SysIdParams(controller_mode="mit_phase4", robot_only=True),
        )
        self._model = self._bindings.model
        self._data = self._bindings.data

    def strip_gravity(
        self,
        t_grid: np.ndarray,
        ep: Any,
        ft_tare_window_s: float,
    ) -> dict[str, np.ndarray]:
        """Return gravity-free, tared 6-axis F/T for L and R on t_grid."""
        n_steps = len(t_grid)
        tare_mask = (t_grid - t_grid[0]) <= ft_tare_window_s
        if int(np.sum(tare_mask)) < 3:
            tare_mask[: min(5, n_steps)] = True

        if not self.enabled:
            out: dict[str, np.ndarray] = {}
            for side in ("L", "R"):
                ft_raw = np.column_stack(
                    [
                        np.interp(t_grid, ep.ft_t[side], ep.ft_wrench[side][:, k])
                        for k in range(6)
                    ]
                )
                out[side] = ft_raw - np.mean(ft_raw[tare_mask], axis=0)
            return out

        import mujoco

        self._ensure_mj()
        assert (
            self._model is not None
            and self._data is not None
            and self._bindings is not None
        )
        q_all = np.column_stack(
            [
                np.interp(t_grid, ep.state_t, ep.state_q[:, j])
                for j in range(ep.state_q.shape[1])
            ]
        )
        g_world = np.array([0.0, 0.0, -9.80665], dtype=np.float64)
        site_ids = self._bindings.ft_site_id

        out = {}
        for side in ("L", "R"):
            ft_raw = np.column_stack(
                [
                    np.interp(t_grid, ep.ft_t[side], ep.ft_wrench[side][:, k])
                    for k in range(6)
                ]
            )
            cal = self.ft_calib[side]
            m_grav = np.asarray(cal["M_grav_kg"], dtype=np.float64)
            f_bias = np.asarray(cal["f_bias_affine_N"], dtype=np.float64)
            r_s_from_mj = np.asarray(cal["R_sensor_from_mjsite"], dtype=np.float64)
            com_s = np.asarray(cal["com_sensor_m"], dtype=np.float64)
            t_bias = np.asarray(cal["t_bias_Nm"], dtype=np.float64)
            sid = int(site_ids[side])

            ft_net = np.zeros_like(ft_raw)
            for i in range(n_steps):
                self._data.qpos[:] = 0.0
                for k, adr in enumerate(self._bindings.joint_qadr):
                    if adr >= 0 and k < q_all.shape[1]:
                        self._data.qpos[adr] = q_all[i, k]
                mujoco.mj_kinematics(self._model, self._data)
                r_ws = self._data.site_xmat[sid].reshape(3, 3)
                g_site = r_ws.T @ g_world
                f_grav = m_grav @ g_site
                ft_net[i, :3] = ft_raw[i, :3] - f_bias - f_grav
                g_sensor = r_s_from_mj @ g_site
                t_grav = np.cross(com_s, float(cal["m_tool_kg"]) * g_sensor)
                ft_net[i, 3:6] = ft_raw[i, 3:6] - t_bias - t_grav
            # Small residual tare over initial 0.5 s free-air hold
            ft_net -= np.mean(ft_net[tare_mask], axis=0)
            out[side] = ft_net
        return out


def _resize_rgb(rgb: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Resize an RGB uint8 image via OpenCV if available, else PIL."""
    if rgb.shape[1] == out_w and rgb.shape[0] == out_h:
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    try:
        import cv2

        return cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
    except ImportError:
        from PIL import Image

        return np.asarray(
            Image.fromarray(
                np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB"
            ).resize((out_w, out_h), resample=Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )


def _load_real_mcap_episode(
    mcap_path: Path,
    spec: VlaContractSpec,
    undist: StereoLeftUndistorter,
    grav_comp: _RealGravityCompensator,
    max_steps: int | None = None,
    wrist_undist: dict[str, D405WristUndistorter] | None = None,
) -> dict[str, Any]:
    """Load and resample one raw 6214 MCAP into the unified 25 Hz contract."""
    ep = load_real_episode(
        mcap_path,
        load_video_bytes=True,
        expected_mit_gains=(spec.mit_kp_14, spec.mit_kd_14),
    )
    t_start = float(max(ep.state_t[0], ep.cmd_t[0]))
    t_end = float(min(ep.state_t[-1], ep.cmd_t[-1]))
    dt = 1.0 / float(spec.control_hz)
    t_grid = np.arange(t_start, t_end - 1e-6, dt, dtype=np.float64)
    if max_steps is not None and max_steps > 0:
        t_grid = t_grid[: int(max_steps)]
    n_steps = len(t_grid)
    if n_steps < 2:
        raise ValueError(
            f"Real MCAP {mcap_path} has too few overlapping steps ({n_steps})"
        )

    arm_cols = list(ARM_IDS)
    q_arm = np.column_stack(
        [np.interp(t_grid, ep.state_t, ep.state_q[:, j]) for j in arm_cols]
    )
    dq_arm = np.column_stack(
        [np.interp(t_grid, ep.state_t, ep.state_dq[:, j]) for j in arm_cols]
    )
    tau_arm = np.column_stack(
        [np.interp(t_grid, ep.state_t, ep.state_tau[:, j]) for j in arm_cols]
    )
    grip_l = np.clip(
        np.interp(t_grid, ep.grip_state_t["L"], ep.grip_state_pos["L"]) / 0.050,
        0.0,
        1.0,
    )
    grip_r = np.clip(
        np.interp(t_grid, ep.grip_state_t["R"], ep.grip_state_pos["R"]) / 0.050,
        0.0,
        1.0,
    )
    ft_net = grav_comp.strip_gravity(t_grid, ep, spec.ft_tare_window_s)

    state = np.concatenate(
        [
            q_arm,
            dq_arm,
            tau_arm,
            grip_l[:, None],
            grip_r[:, None],
            ft_net["L"],
            ft_net["R"],
        ],
        axis=1,
    ).astype(np.float32)

    q_cmd = np.column_stack(
        [np.interp(t_grid, ep.cmd_t, ep.cmd_q[:, k]) for k in range(14)]
    )
    gc_l = np.clip(
        _resample_piecewise_const(
            t_grid,
            ep.grip_cmd_t["L"],
            ep.grip_cmd_pos["L"],
            float(ep.grip_state_pos["L"][0]),
        )
        / 0.050,
        0.0,
        1.0,
    )
    gc_r = np.clip(
        _resample_piecewise_const(
            t_grid,
            ep.grip_cmd_t["R"],
            ep.grip_cmd_pos["R"],
            float(ep.grip_state_pos["R"][0]),
        )
        / 0.050,
        0.0,
        1.0,
    )
    action = np.concatenate([q_cmd, gc_l[:, None], gc_r[:, None]], axis=1).astype(
        np.float32
    )

    out_w, out_h = spec.image_size
    imgs: dict[str, np.ndarray] = {}
    assert ep.cam_h264 is not None
    for cam in spec.cameras:
        ref_t = ep.cam_log_t[cam] if spec.causal_camera_alignment else ep.cam_t[cam]
        idxs = np.clip(
            np.searchsorted(ref_t, t_grid, side="right") - 1, 0, len(ref_t) - 1
        )
        cache: dict[int, np.ndarray] = {}
        arr_out = np.zeros((n_steps, out_h, out_w, 3), dtype=np.uint8)
        for step_i, fidx in enumerate(idxs):
            fi = int(fidx)
            if fi not in cache:
                rgb = decode_h264_rgb(ep.cam_h264[cam][fi])
                if cam == "head_cam":
                    rgb = undist.undistort_and_crop(rgb)
                elif wrist_undist and cam in wrist_undist:
                    rgb = wrist_undist[cam].undistort(rgb)
                cache[fi] = _resize_rgb(rgb, out_w, out_h)
            arr_out[step_i] = cache[fi]
        imgs[cam] = arr_out

    return {
        "source": "real_6214",
        "visual_mode": "real",
        "parent_id": f"real:{ep.name}",
        "dr_index": 0,
        "raw_source_path": str(mcap_path),
        "task_prompt": DEFAULT_TASK_PROMPT,
        "state": state,
        "action": action,
        "timestamp_s": t_grid - t_grid[0],
        "images": imgs,
    }


def assign_parent_splits(
    parent_ids: list[str], val_ratio: float, seed: int = 42
) -> dict[str, str]:
    """Assign each unique parent trajectory ID exclusively to train or val (zero DR leakage)."""
    uniq = sorted(set(parent_ids))
    if len(uniq) <= 1 or val_ratio <= 0.0:
        return dict.fromkeys(uniq, "train")
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(uniq))
    n_val = max(1, int(round(len(uniq) * float(val_ratio))))
    if n_val >= len(uniq):
        n_val = len(uniq) - 1
    val_set = set(perm[:n_val])
    return {pid: ("val" if pid in val_set else "train") for pid in uniq}


def _compute_array_stats(arr: np.ndarray) -> dict[str, list[float]]:
    """Compute LeRobot + OpenPI quantile/Gaussian stats with non-zero std floor."""
    arr64 = np.asarray(arr, dtype=np.float64)
    mean = np.mean(arr64, axis=0)
    std = np.maximum(np.std(arr64, axis=0), 1e-4)
    q01 = np.percentile(arr64, 1, axis=0)
    q99 = np.percentile(arr64, 99, axis=0)
    mn = np.min(arr64, axis=0)
    mx = np.max(arr64, axis=0)
    return {
        "min": [round(float(x), 6) for x in mn],
        "max": [round(float(x), 6) for x in mx],
        "mean": [round(float(x), 6) for x in mean],
        "std": [round(float(x), 6) for x in std],
        "q01": [round(float(x), 6) for x in q01],
        "q99": [round(float(x), 6) for x in q99],
        "count": [int(arr64.shape[0])],
    }


def _compute_column_stats(episodes: list[np.ndarray]) -> dict:
    """Compute exact train quantiles using one full column at a time."""
    stats = {}
    for col in range(episodes[0].shape[1]):
        values = np.concatenate([arr[:, col] for arr in episodes])
        for key, result in _compute_array_stats(values[:, None]).items():
            if key == "count":
                stats[key] = result
            else:
                stats.setdefault(key, []).extend(result)
    return stats


def export_lerobot_v21_dataset(
    *,
    sim_dirs: list[Path],
    real_mcap_paths: list[Path],
    out_dir: Path,
    val_ratio: float = 0.15,
    split_seed: int = 42,
    calib_json: Path = DEFAULT_CALIB_JSON,
    ft_gravity_json: Path = DEFAULT_FT_GRAVITY_JSON,
    stereo_calib_json: Path = DEFAULT_STEREO_CALIB_PATH,
    wrist_intrinsics_json: Path | None = DEFAULT_WRIST_INTRINSICS_PATH,
    max_real_steps: int | None = None,
    openpi_cruzr_compat: bool = False,
) -> dict[str, Any]:
    """Export combined sim HDF5 + real 6214 MCAP episodes to LeRobot v2.1 + Sidecar + OpenPI norm_stats."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    spec = VlaContractSpec()
    if calib_json.is_file():
        calib = json.loads(calib_json.read_text(encoding="utf-8"))
        vla = calib.get("vla_contract", {})
        spec = VlaContractSpec(
            control_hz=int(vla.get("control_hz", spec.control_hz)),
            mit_kp_14=tuple(vla.get("mit_kp_14", spec.mit_kp_14)),
            mit_kd_14=tuple(vla.get("mit_kd_14", spec.mit_kd_14)),
            image_size=tuple(int(x) for x in vla.get("image_size", spec.image_size)),
            stereo_top_crop_frac=float(
                vla.get("stereo_top_crop_frac", spec.stereo_top_crop_frac)
            ),
            stereo_bottom_crop_frac=float(
                vla.get("stereo_bottom_crop_frac", spec.stereo_bottom_crop_frac)
            ),
            stereo_side_crop_frac=float(
                vla.get("stereo_side_crop_frac", spec.stereo_side_crop_frac)
            ),
        )

    # Keep only parent metadata in memory until the episode is encoded.
    episodes: list[tuple[str, Path]] = []
    for sdir in sim_dirs:
        if sdir.is_file() and sdir.suffix == ".h5":
            h5_files = [sdir]
        elif sdir.is_dir():
            h5_files = sorted(sdir.glob("*.h5"))
        else:
            continue
        for h5p in h5_files:
            with h5py.File(h5p, "r") as source:
                episodes.append((_sim_parent(h5p, source.attrs), h5p))

    wrist_undist: dict[str, D405WristUndistorter] = {}
    if real_mcap_paths:
        undist = StereoLeftUndistorter.from_json(
            stereo_calib_json,
            top_crop_frac=spec.stereo_top_crop_frac,
            bottom_crop_frac=spec.stereo_bottom_crop_frac,
            side_crop_frac=spec.stereo_side_crop_frac,
        )
        wrist_undist = load_wrist_undistorters(wrist_intrinsics_json)
        grav_comp = _RealGravityCompensator(ft_gravity_json)
        for mp in real_mcap_paths:
            if mp.is_dir():
                for child in sorted(mp.glob("*.mcap")):
                    episodes.append((f"real:{child.stem}", child))
            elif mp.is_file() and mp.suffix == ".mcap":
                episodes.append((f"real:{mp.stem}", mp))

    if not episodes:
        raise ValueError("No sim HDF5 or real MCAP episodes found to export")

    parent_splits = assign_parent_splits(
        [parent for parent, _ in episodes], val_ratio=val_ratio, seed=split_seed
    )
    episodes.sort(key=lambda pair: parent_splits[pair[0]])

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    chunks_size = 1000
    fps = int(spec.control_hz)
    out_w, out_h = spec.image_size

    task_to_idx: dict[str, int] = {}
    episodes_jsonl_rows: list[dict[str, Any]] = []
    episodes_stats_rows: list[dict[str, Any]] = []
    sidecar_episodes: list[dict[str, Any]] = []
    train_states: list[np.ndarray] = []
    train_actions: list[np.ndarray] = []
    codecs_written: set[str] = set()
    global_idx = 0

    cam_export_names = {
        c: (OPENPI_CRUZR_CAM_MAP[c] if openpi_cruzr_compat else c) for c in spec.cameras
    }
    export_state_dim = 28 if openpi_cruzr_compat else spec.state_dim
    export_state_names = STATE_NAMES_28 if openpi_cruzr_compat else STATE_NAMES

    for ep_idx, (parent, path) in enumerate(episodes):
        if path.suffix == ".mcap":
            ep = _load_real_mcap_episode(
                path,
                spec,
                undist,
                grav_comp,
                max_steps=max_real_steps,
                wrist_undist=wrist_undist,
            )
        else:
            ep = _load_sim_h5_episode(path, spec)
        if parent != ep["parent_id"]:
            raise ValueError(f"Parent changed during export for {path}")
        state_56 = np.asarray(ep["state"], dtype=np.float32)
        action = np.asarray(ep["action"], dtype=np.float32)
        n_steps = int(state_56.shape[0])
        if state_56.shape != (n_steps, spec.state_dim):
            raise ValueError(
                f"Episode {ep_idx} state shape {state_56.shape} != ({n_steps}, {spec.state_dim})"
            )
        if action.shape != (n_steps, spec.action_dim):
            raise ValueError(
                f"Episode {ep_idx} action shape {action.shape} != ({n_steps}, {spec.action_dim})"
            )
        state = state_56[:, STATE_28_INDICES] if openpi_cruzr_compat else state_56

        prompt = str(ep["task_prompt"])
        if prompt not in task_to_idx:
            task_to_idx[prompt] = len(task_to_idx)
        task_idx = task_to_idx[prompt]
        split = parent_splits[ep["parent_id"]]

        chunk_idx = ep_idx // chunks_size
        parquet_path = (
            out_dir
            / "data"
            / f"chunk-{chunk_idx:03d}"
            / f"episode_{ep_idx:06d}.parquet"
        )
        parquet_path.parent.mkdir(parents=True, exist_ok=True)

        timestamps = (np.arange(n_steps, dtype=np.float64) / float(fps)).astype(
            np.float32
        )
        frame_indices = np.arange(n_steps, dtype=np.int64)
        ep_indices = np.full(n_steps, ep_idx, dtype=np.int64)
        indices = np.arange(global_idx, global_idx + n_steps, dtype=np.int64)
        task_indices = np.full(n_steps, task_idx, dtype=np.int64)
        next_done = np.zeros(n_steps, dtype=bool)
        next_done[-1] = True
        global_idx += n_steps

        cols: dict[str, Any] = {
            "observation.state": pa.array(
                state.tolist(), type=pa.list_(pa.float32(), export_state_dim)
            ),
            "action": pa.array(
                action.tolist(), type=pa.list_(pa.float32(), spec.action_dim)
            ),
            "timestamp": pa.array(timestamps, type=pa.float32()),
            "frame_index": pa.array(frame_indices, type=pa.int64()),
            "episode_index": pa.array(ep_indices, type=pa.int64()),
            "index": pa.array(indices, type=pa.int64()),
            "task_index": pa.array(task_indices, type=pa.int64()),
            "next.done": pa.array(next_done, type=pa.bool_()),
        }
        if openpi_cruzr_compat:
            cols["observation.state_full56"] = pa.array(
                state_56.tolist(), type=pa.list_(pa.float32(), spec.state_dim)
            )
        table = pa.table(cols)
        pq.write_table(table, parquet_path)

        for cam in spec.cameras:
            vid_cam = cam_export_names[cam]
            vid_path = (
                out_dir
                / "videos"
                / f"chunk-{chunk_idx:03d}"
                / f"observation.images.{vid_cam}"
                / f"episode_{ep_idx:06d}.mp4"
            )
            codecs_written.add(_write_mp4(ep["images"][cam], vid_path, fps=fps))

        ft_l_norm = np.linalg.norm(state_56[:, 44:47], axis=1)
        ft_r_norm = np.linalg.norm(state_56[:, 50:53], axis=1)
        wrist_tau = np.abs(state_56[:, [32, 33, 34, 39, 40, 41]])
        max_ft_l = float(np.max(ft_l_norm))
        max_ft_r = float(np.max(ft_r_norm))
        max_wrist = float(np.max(wrist_tau))
        safety_ok = (
            max_ft_l <= spec.safety.max_contact_force_n
            and max_ft_r <= spec.safety.max_contact_force_n
            and max_wrist <= spec.safety.max_wrist_torque_nm
        )

        episodes_jsonl_rows.append(
            {"episode_index": ep_idx, "tasks": [prompt], "length": n_steps}
        )
        st64 = state.astype(np.float64)
        ac64 = action.astype(np.float64)
        img_stat = {
            "min": [[[0.0]], [[0.0]], [[0.0]]],
            "max": [[[1.0]], [[1.0]], [[1.0]]],
            "mean": [[[0.5]], [[0.5]], [[0.5]]],
            "std": [[[0.25]], [[0.25]], [[0.25]]],
            "count": [int(n_steps)],
        }
        ep_stat_dict: dict[str, Any] = {
            "observation.state": {
                "min": st64.min(0).tolist(),
                "max": st64.max(0).tolist(),
                "mean": st64.mean(0).tolist(),
                "std": st64.std(0).tolist(),
                "count": [int(n_steps)],
            },
            "action": {
                "min": ac64.min(0).tolist(),
                "max": ac64.max(0).tolist(),
                "mean": ac64.mean(0).tolist(),
                "std": ac64.std(0).tolist(),
                "count": [int(n_steps)],
            },
            "timestamp": {
                "min": [float(timestamps.min())],
                "max": [float(timestamps.max())],
                "mean": [float(timestamps.mean())],
                "std": [float(timestamps.std())],
                "count": [int(n_steps)],
            },
            "frame_index": {
                "min": [float(frame_indices.min())],
                "max": [float(frame_indices.max())],
                "mean": [float(frame_indices.mean())],
                "std": [float(frame_indices.std())],
                "count": [int(n_steps)],
            },
            "episode_index": {
                "min": [float(ep_idx)],
                "max": [float(ep_idx)],
                "mean": [float(ep_idx)],
                "std": [0.0],
                "count": [int(n_steps)],
            },
            "index": {
                "min": [float(indices.min())],
                "max": [float(indices.max())],
                "mean": [float(indices.mean())],
                "std": [float(indices.std())],
                "count": [int(n_steps)],
            },
            "task_index": {
                "min": [float(task_idx)],
                "max": [float(task_idx)],
                "mean": [float(task_idx)],
                "std": [0.0],
                "count": [int(n_steps)],
            },
        }
        for cam in spec.cameras:
            ep_stat_dict[f"observation.images.{cam_export_names[cam]}"] = img_stat
        episodes_stats_rows.append({"episode_index": ep_idx, "stats": ep_stat_dict})
        sidecar_episodes.append(
            {
                "episode_index": ep_idx,
                "source": ep["source"],
                "visual_mode": ep["visual_mode"],
                "parent_id": ep["parent_id"],
                "versions": ep.get("versions", {}),
                "skill": ep.get("skill", ""),
                "category": ep.get("category", "demo"),
                "dr_index": int(ep["dr_index"]),
                "split": split,
                "num_steps": n_steps,
                "duration_s": round(float(n_steps / fps), 3),
                "max_ft_l_n": round(max_ft_l, 2),
                "max_ft_r_n": round(max_ft_r, 2),
                "max_wrist_tau_nm": round(max_wrist, 2),
                "safety_envelope_ok": bool(safety_ok),
                "raw_source_path": ep["raw_source_path"],
            }
        )
        if split == "train":
            train_states.append(state)
            train_actions.append(action)

    # Stats: compute OpenPI norm_stats on train split only (prevent val leakage into normalizer)
    state_stats = _compute_column_stats(train_states)
    action_stats = _compute_column_stats(train_actions)

    openpi_norm_stats = {
        "norm_stats": {
            "state": {k: state_stats[k] for k in ("mean", "std", "q01", "q99")},
            "actions": {k: action_stats[k] for k in ("mean", "std", "q01", "q99")},
        }
    }
    (out_dir / "norm_stats.json").write_text(
        json.dumps(openpi_norm_stats, indent=2), encoding="utf-8"
    )

    lerobot_stats = {
        "observation.state": {
            k: state_stats[k] for k in ("min", "max", "mean", "std", "count")
        },
        "action": {k: action_stats[k] for k in ("min", "max", "mean", "std", "count")},
    }
    (meta_dir / "stats.json").write_text(
        json.dumps(lerobot_stats, indent=2), encoding="utf-8"
    )

    with (meta_dir / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for task_text, tidx in sorted(task_to_idx.items(), key=lambda kv: kv[1]):
            f.write(
                json.dumps({"task_index": tidx, "task": task_text}, ensure_ascii=False)
                + "\n"
            )

    with (meta_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for row in episodes_jsonl_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (meta_dir / "episodes_stats.jsonl").open("w", encoding="utf-8") as f:
        for row in episodes_stats_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    features: dict[str, Any] = {
        "observation.state": {
            "dtype": "float32",
            "shape": [export_state_dim],
            "names": export_state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": [spec.action_dim],
            "names": ACTION_NAMES,
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
        "next.done": {"dtype": "bool", "shape": [1], "names": None},
    }
    if openpi_cruzr_compat:
        features["observation.state_full56"] = {
            "dtype": "float32",
            "shape": [spec.state_dim],
            "names": STATE_NAMES,
        }
    actual_video_codec = (
        next(iter(codecs_written))
        if len(codecs_written) == 1
        else ",".join(sorted(codecs_written))
        if codecs_written
        else "h264"
    )
    for cam in spec.cameras:
        vid_cam = cam_export_names[cam]
        features[f"observation.images.{vid_cam}"] = {
            "dtype": "video",
            "shape": [out_h, out_w, 3],
            "names": ["height", "width", "channel"],
            "video_info": {
                "video.fps": float(fps),
                "video.codec": actual_video_codec,
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }

    train_ep_ids = [
        r["episode_index"] for r in sidecar_episodes if r["split"] == "train"
    ]
    val_ep_ids = [r["episode_index"] for r in sidecar_episodes if r["split"] == "val"]
    info = {
        "codebase_version": "v2.1",
        "robot_type": "cruzr_s2_6214",
        "total_episodes": len(episodes),
        "total_frames": global_idx,
        "total_tasks": len(task_to_idx),
        "total_videos": len(episodes) * len(spec.cameras),
        "total_chunks": (len(episodes) + chunks_size - 1) // chunks_size,
        "chunks_size": chunks_size,
        "fps": fps,
        "video_codec": actual_video_codec,
        "splits": {
            "train": f"0:{len(train_ep_ids)}",
            "val": f"{len(train_ep_ids)}:{len(episodes)}",
        },
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    sidecar = {
        "contract_version": CONTRACT_VERSION,
        "control_hz": fps,
        "state_dim": export_state_dim,
        "openpi_cruzr_compat": bool(openpi_cruzr_compat),
        "action_dim": spec.action_dim,
        "cameras": [cam_export_names[c] for c in spec.cameras],
        "image_size": list(spec.image_size),
        "video_codec": actual_video_codec,
        "mit_kp_14": list(spec.mit_kp_14),
        "mit_kd_14": list(spec.mit_kd_14),
        "calib_json": str(calib_json),
        "calib_sha256": sha256_file(calib_json),
        "ft_gravity_sha256": sha256_file(ft_gravity_json),
        "norm_stats_sha256": sha256_file(out_dir / "norm_stats.json"),
        "split_counts": {"train": len(train_ep_ids), "val": len(val_ep_ids)},
        "parent_splits": parent_splits,
        "episodes": sidecar_episodes,
    }
    (meta_dir / "r2s2r_sidecar.json").write_text(
        json.dumps(sidecar, indent=2), encoding="utf-8"
    )

    return {
        "out_dir": str(out_dir),
        "total_episodes": len(episodes),
        "total_frames": global_idx,
        "train_episodes": len(train_ep_ids),
        "val_episodes": len(val_ep_ids),
        "video_codec": actual_video_codec,
        "norm_stats_sha256": sidecar["norm_stats_sha256"],
    }


def verify_lerobot_v21_dataset(out_dir: Path) -> dict[str, Any]:
    """Round-trip verify LeRobot v2.1 schema, MP4 frame counts, norm_stats, and zero parent-ID leakage."""
    import pyarrow.parquet as pq

    info = json.loads((out_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    sidecar = json.loads(
        (out_dir / "meta" / "r2s2r_sidecar.json").read_text(encoding="utf-8")
    )
    norm = json.loads((out_dir / "norm_stats.json").read_text(encoding="utf-8"))[
        "norm_stats"
    ]

    assert "images" not in norm, (
        "Nested 'images' dict inside norm_stats breaks openpi.shared.normalize.load()"
    )
    for nk, nval in norm.items():
        assert isinstance(nval, dict), f"norm_stats[{nk}] must be a dict"
        for stat_k in ("mean", "std", "q01", "q99"):
            assert stat_k in nval, f"norm_stats[{nk}] missing OpenPI key {stat_k!r}"
            vec = np.asarray(nval[stat_k], dtype=np.float64)
            assert vec.ndim == 1 and vec.size > 0 and np.all(np.isfinite(vec)), (
                f"Invalid norm_stats[{nk}][{stat_k}]"
            )
        assert np.all(np.asarray(nval["std"], dtype=np.float64) > 0.0), (
            f"Zero std in norm_stats[{nk}]"
        )

    expected_state_dim = int(sidecar["state_dim"])
    for key, dim in (("state", expected_state_dim), ("actions", 16)):
        for stat_k in ("mean", "std", "q01", "q99"):
            vec = np.asarray(norm[key][stat_k], dtype=np.float64)
            assert vec.shape == (dim,), (
                f"norm_stats[{key}][{stat_k}] shape {vec.shape} != ({dim},)"
            )
            assert np.all(np.isfinite(vec)), f"Non-finite norm_stats[{key}][{stat_k}]"
        assert np.all(np.asarray(norm[key]["std"]) > 0.0), (
            f"Zero std in norm_stats[{key}]"
        )

    train_parents = {
        e["parent_id"] for e in sidecar["episodes"] if e["split"] == "train"
    }
    val_parents = {e["parent_id"] for e in sidecar["episodes"] if e["split"] == "val"}
    leak = train_parents & val_parents
    assert not leak, f"Parent-trajectory split leakage detected: {sorted(leak)}"

    total_frames = 0
    chunks_size = int(info["chunks_size"])
    expected_wh = tuple(int(x) for x in sidecar["image_size"])
    for ep_meta in sidecar["episodes"]:
        ep_idx = int(ep_meta["episode_index"])
        chunk_idx = ep_idx // chunks_size
        pq_path = (
            out_dir
            / "data"
            / f"chunk-{chunk_idx:03d}"
            / f"episode_{ep_idx:06d}.parquet"
        )
        assert pq_path.is_file(), f"Missing parquet {pq_path}"
        tbl = pq.read_table(pq_path)
        n_rows = tbl.num_rows
        assert n_rows == int(ep_meta["num_steps"]), (
            f"Parquet rows {n_rows} != sidecar {ep_meta['num_steps']}"
        )
        ts = tbl["timestamp"].to_numpy()
        assert np.all(np.diff(ts) > 0.0), f"Non-monotonic timestamps in ep {ep_idx}"
        st = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
        ac = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
        assert st.shape == (n_rows, expected_state_dim) and np.all(np.isfinite(st)), (
            f"Invalid state in ep {ep_idx}"
        )
        assert ac.shape == (n_rows, 16) and np.all(np.isfinite(ac)), (
            f"Invalid action in ep {ep_idx}"
        )
        for cam in sidecar["cameras"]:
            vp = (
                out_dir
                / "videos"
                / f"chunk-{chunk_idx:03d}"
                / f"observation.images.{cam}"
                / f"episode_{ep_idx:06d}.mp4"
            )
            assert vp.is_file(), f"Missing video {vp}"
            n_vid, wh = _count_mp4_frames(vp)
            assert n_vid == n_rows, (
                f"Video {vp} frames {n_vid} != parquet rows {n_rows}"
            )
            assert wh == expected_wh, f"Video {vp} resolution {wh} != {expected_wh}"
            declared_codec = str(
                info["features"][f"observation.images.{cam}"]["video_info"][
                    "video.codec"
                ]
            ).lower()
            probed_codec = _probe_mp4_codec(vp)
            if probed_codec:
                assert (
                    declared_codec in probed_codec or probed_codec in declared_codec
                ), (
                    f"Video {vp} declared codec {declared_codec!r} != actual stream codec {probed_codec!r}"
                )
        total_frames += n_rows

    assert total_frames == int(info["total_frames"]), (
        f"Total frames {total_frames} != info {info['total_frames']}"
    )
    return {
        "verified": True,
        "episodes_checked": len(sidecar["episodes"]),
        "total_frames_checked": total_frames,
        "train_parents": len(train_parents),
        "val_parents": len(val_parents),
        "parent_leakage_count": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export sim HDF5 + real 6214 MCAP to LeRobot v2.1 + Sidecar."
    )
    parser.add_argument(
        "--sim-dir",
        type=Path,
        action="append",
        default=[],
        help="Sim vla_contract_25hz dir or .h5",
    )
    parser.add_argument(
        "--real-mcap-dir",
        type=Path,
        action="append",
        default=[],
        help="Real 6214 MCAP dir or .mcap",
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="Output LeRobot v2.1 dataset root"
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Validation parent-trajectory fraction",
    )
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    parser.add_argument("--ft-gravity-json", type=Path, default=DEFAULT_FT_GRAVITY_JSON)
    parser.add_argument(
        "--stereo-calib-json", type=Path, default=DEFAULT_STEREO_CALIB_PATH
    )
    parser.add_argument(
        "--wrist-intrinsics-json", type=Path, default=DEFAULT_WRIST_INTRINSICS_PATH
    )
    parser.add_argument(
        "--max-real-steps",
        type=int,
        default=None,
        help="Optional cap on real MCAP steps (smoke test)",
    )
    parser.add_argument(
        "--openpi-cruzr-compat",
        action="store_true",
        help="Export 28-dim q+grip+12-axis FT state & cam_high/wrist_left/wrist_right keys for yt OpenPI LeRobotCruzrDataConfig",
    )
    parser.add_argument(
        "--verify-roundtrip",
        action="store_true",
        help="Read back & verify exported dataset",
    )
    args = parser.parse_args()

    summary = export_lerobot_v21_dataset(
        sim_dirs=args.sim_dir,
        real_mcap_paths=args.real_mcap_dir,
        out_dir=args.out_dir,
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
        calib_json=args.calib_json,
        ft_gravity_json=args.ft_gravity_json,
        stereo_calib_json=args.stereo_calib_json,
        wrist_intrinsics_json=args.wrist_intrinsics_json,
        max_real_steps=args.max_real_steps,
        openpi_cruzr_compat=args.openpi_cruzr_compat,
    )
    if args.verify_roundtrip:
        summary["roundtrip"] = verify_lerobot_v21_dataset(args.out_dir)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
