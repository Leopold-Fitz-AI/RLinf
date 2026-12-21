# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python loader for Cruzr S2 #6214 raw MCAP recordings and stereo calibration."""

from __future__ import annotations

import io
import json
import logging
import math
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

try:
    from rlinf.utils.logging import get_logger as _get_rlinf_logger

    _LOGGER = _get_rlinf_logger()
except Exception:
    _LOGGER = logging.getLogger("real2sim.mcap_loader")

REAL_JOINT_NAMES: tuple[str, ...] = (
    "lifter_pitch_1_joint",
    "lifter_pitch_2_joint",
    "lifter_pitch_3_joint",
    "waist_yaw_joint",
    "L_shoulder_pitch_joint",
    "L_shoulder_roll_joint",
    "L_shoulder_yaw_joint",
    "L_elbow_roll_joint",
    "L_elbow_yaw_joint",
    "L_wrist_pitch_joint",
    "L_wrist_roll_joint",
    "R_shoulder_pitch_joint",
    "R_shoulder_roll_joint",
    "R_shoulder_yaw_joint",
    "R_elbow_roll_joint",
    "R_elbow_yaw_joint",
    "R_wrist_pitch_joint",
    "R_wrist_roll_joint",
    "head_yaw_joint",
    "head_pitch_joint",
)

LEFT_ARM_IDS: tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10)
RIGHT_ARM_IDS: tuple[int, ...] = (11, 12, 13, 14, 15, 16, 17)
ARM_IDS: tuple[int, ...] = LEFT_ARM_IDS + RIGHT_ARM_IDS

CAM_TOPICS: dict[str, str] = {
    "head_cam": "/robot/topic/rdap/stereo_left_h264",
    "L_wrist_cam": "/robot/topic/rdap/wrist_left_color_h264",
    "R_wrist_cam": "/robot/topic/rdap/wrist_right_color_h264",
}

EXTRA_CAM_TOPICS: dict[str, str] = {
    "stereo_right": "/robot/topic/rdap/stereo_right_h264",
    "waist_cam": "/robot/topic/rdap/waist_color_h264",
}

DEFAULT_STEREO_CALIB_PATH = (
    Path(__file__).resolve().parent / "calib" / "stereo_params.json"
)
DEFAULT_STEREO_0980_CALIB_PATH = (
    Path(__file__).resolve().parent / "calib" / "stereo_params_0980.json"
)
DEFAULT_WRIST_INTRINSICS_PATH = (
    Path(__file__).resolve().parent / "calib" / "wrist_intrinsics_6214.json"
)

_WRIST_CAM_ALIASES: dict[str, str] = {
    "wrist_left": "L_wrist_cam",
    "wrist_right": "R_wrist_cam",
}


def _align_cdr(p: int, a: int) -> int:
    return 4 + (((p - 4) + a - 1) & ~(a - 1))


def _read_str(buf: memoryview | bytes, p: int) -> tuple[str, int]:
    p = _align_cdr(p, 4)
    (n,) = struct.unpack_from("<I", buf, p)
    p += 4
    s = bytes(buf[p : p + n]).rstrip(b"\x00").decode("utf-8", "replace")
    return s, p + n


def decode_joints_control(
    pl: memoryview,
) -> tuple[float, list[tuple[int, float, float, float, float, float]]]:
    p = 4
    sec, nsec = struct.unpack_from("<iI", pl, p)
    p += 8
    _, p = _read_str(pl, p)
    p = _align_cdr(p, 4)
    (cnt,) = struct.unpack_from("<I", pl, p)
    p += 4
    items = []
    for _ in range(cnt):
        jid = pl[p]
        p += 1
        p = _align_cdr(p, 4)
        q, dq, tau, kp, kd = struct.unpack_from("<5f", pl, p)
        p += 20
        items.append((jid, q, dq, tau, kp, kd))
    return sec + nsec * 1e-9, items


def decode_joints_state(
    pl: memoryview,
) -> tuple[float, list[tuple[int, float, float, float, float, float, int]]]:
    p = 4
    sec, nsec = struct.unpack_from("<iI", pl, p)
    p += 8
    _, p = _read_str(pl, p)
    p = _align_cdr(p, 4)
    (cnt,) = struct.unpack_from("<I", pl, p)
    p += 4
    items = []
    for _ in range(cnt):
        jid = pl[p]
        p += 1
        p = _align_cdr(p, 4)
        q, dq, tau, kp, kd = struct.unpack_from("<5f", pl, p)
        p += 20
        err = pl[p]
        p += 1
        items.append((jid, q, dq, tau, kp, kd, err))
    return sec + nsec * 1e-9, items


def decode_wrench(pl: memoryview) -> tuple[float, tuple[float, ...]]:
    p = 4
    sec, nsec = struct.unpack_from("<iI", pl, p)
    p += 8
    _, p = _read_str(pl, p)
    p = _align_cdr(p, 8)
    w = struct.unpack_from("<6d", pl, p)
    return sec + nsec * 1e-9, w


def decode_grip_status(pl: memoryview) -> tuple[float, float, float, float, int]:
    p = 4
    sec, nsec = struct.unpack_from("<iI", pl, p)
    p += 8
    p += 257
    p = _align_cdr(p, 2)
    _, _, err_c, _ = struct.unpack_from("<4H", pl, p)
    p += 8
    p = _align_cdr(p, 8)
    pos, vel, cur = struct.unpack_from("<3d", pl, p)
    return sec + nsec * 1e-9, pos, vel, cur, err_c


def decode_grip_cmd(pl: memoryview) -> tuple[float, float, float, float]:
    p = 4
    sec, nsec = struct.unpack_from("<iI", pl, p)
    p += 8
    p += 257
    p = _align_cdr(p, 2)
    p += 10
    p = _align_cdr(p, 8)
    pos, vel, force, _ = struct.unpack_from("<4d", pl, p)
    return sec + nsec * 1e-9, pos, vel, force


def decode_compressed_video(pl: memoryview) -> tuple[float, bytes]:
    p = 4
    sec, nsec = struct.unpack_from("<iI", pl, p)
    p += 8
    _, p = _read_str(pl, p)
    p = _align_cdr(p, 4)
    (dlen,) = struct.unpack_from("<I", pl, p)
    p += 4
    return sec + nsec * 1e-9, bytes(pl[p : p + dlen])


def decode_h264_rgb(vbytes: bytes) -> np.ndarray:
    import av

    codec = av.CodecContext.create("h264", "r")
    frames = codec.decode(av.Packet(vbytes))
    if not frames:
        frames = codec.decode(None)
    if not frames:
        raise RuntimeError("Failed to decode H.264 IDR frame")
    return frames[0].to_ndarray(format="rgb24")


def _try_import_cv2():
    try:
        import cv2

        return cv2
    except Exception:
        return None


def _pad_dist_coeffs_8(
    raw_dist: list[float] | tuple[float, ...] | np.ndarray,
) -> np.ndarray:
    dist = np.zeros(8, dtype=np.float64)
    arr = np.asarray(raw_dist, dtype=np.float64).ravel()
    n = min(arr.size, 8)
    if n > 0:
        dist[:n] = arr[:n]
    return dist


def _build_numpy_undistort_maps(
    k_raw: np.ndarray,
    dist: np.ndarray,
    k_new: np.ndarray,
    size_wh: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact OpenCV 8-parameter rational-polynomial inverse remap grids in pure NumPy."""
    w, h = int(size_wh[0]), int(size_wh[1])
    u_grid, v_grid = np.meshgrid(
        np.arange(w, dtype=np.float64),
        np.arange(h, dtype=np.float64),
    )
    xn = (u_grid - float(k_new[0, 2])) / float(k_new[0, 0])
    yn = (v_grid - float(k_new[1, 2])) / float(k_new[1, 1])
    r2 = xn * xn + yn * yn
    r4 = r2 * r2
    r6 = r4 * r2
    k1, k2, p1, p2, k3, k4, k5, k6 = (float(v) for v in _pad_dist_coeffs_8(dist))
    num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    radial = num / np.where(np.abs(den) > 1e-12, den, 1.0)
    xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
    map_x = (float(k_raw[0, 0]) * xd + float(k_raw[0, 2])).astype(np.float32)
    map_y = (float(k_raw[1, 1]) * yd + float(k_raw[1, 2])).astype(np.float32)
    return map_x, map_y


def _numpy_bilinear_remap(
    rgb: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
) -> np.ndarray:
    """Bilinear image remap with zero-border padding matching ``cv2.remap(..., INTER_LINEAR)``."""
    h, w = rgb.shape[:2]
    x0 = np.floor(map_x).astype(np.int32)
    y0 = np.floor(map_y).astype(np.int32)
    wx = (map_x - x0).astype(np.float32)[..., None]
    wy = (map_y - y0).astype(np.float32)[..., None]
    x1 = x0 + 1
    y1 = y0 + 1

    valid = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y1, 0, h - 1)

    p00 = rgb[y0c, x0c].astype(np.float32)
    p10 = rgb[y0c, x1c].astype(np.float32)
    p01 = rgb[y1c, x0c].astype(np.float32)
    p11 = rgb[y1c, x1c].astype(np.float32)

    top = p00 * (1.0 - wx) + p10 * wx
    bot = p01 * (1.0 - wx) + p11 * wx
    out = np.where(valid[..., None], top * (1.0 - wy) + bot * wy, 0.0)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def _resolve_stereo_size(
    data: dict,
    cam_dict: dict,
    pub_dict: dict,
) -> tuple[int, int]:
    """Read stereo frame ``(width, height)`` from calibration metadata without hardcoding 1280x720."""
    for src in (cam_dict, data, pub_dict):
        w = src.get("width")
        h = src.get("height")
        if w is not None and h is not None and int(w) > 0 and int(h) > 0:
            return int(w), int(h)
    cx = float(cam_dict.get("cx", pub_dict.get("cx", 640.0)))
    cy = float(cam_dict.get("cy", pub_dict.get("cy", 360.0)))
    if cx > 800.0 or cy > 600.0:
        return (1920, 1536)
    return (1280, 720)


def _resolve_stereo_cam_key(data: dict, cam_key: str | None) -> str:
    """Select calibrated stereo intrinsics block (respecting explicit ``camR`` and 6214 Probe-4 swap)."""
    if cam_key is not None:
        if cam_key not in data:
            raise KeyError(
                f"Stereo camera key {cam_key!r} not found in calibration JSON "
                f"(available: {sorted(data.keys())})"
            )
        return cam_key
    explicit = data.get("left_cam_intrinsics_key")
    if isinstance(explicit, str) and explicit in data:
        return explicit
    if bool(data.get("publish_is_rectified", False)):
        return "camL" if "camL" in data else "camR"
    # Station 6214 factory stereo_params.json (v1.1.16) has camL/camR swapped per Probe 4 BA proof.
    if str(data.get("version", "")) == "1.1.16" and "camR" in data:
        return "camR"
    return "camL" if "camL" in data else "camR"


@dataclass(frozen=True)
class StereoLeftUndistorter:
    """Undistorts raw stereo frames (6214 ``camR`` or 0980 ``camL``/``camR``) or crops rectified streams."""

    k_raw: np.ndarray
    dist: np.ndarray
    k_new: np.ndarray
    map1: np.ndarray | None
    map2: np.ndarray | None
    roi_xyxy: tuple[
        int, int, int, int
    ]  # (x0, y0, x1, y1) on undistorted/rectified frame
    raw_size: tuple[int, int] = (1280, 720)
    cam_key: str = "camR"
    input_is_rectified: bool = False
    np_map_x: np.ndarray | None = None
    np_map_y: np.ndarray | None = None
    top_crop_frac: float = 0.28
    bottom_crop_frac: float = 0.0
    side_crop_frac: float = 0.298
    strict: bool = False

    @classmethod
    def from_json(
        cls,
        calib_path: Path = DEFAULT_STEREO_CALIB_PATH,
        top_crop_frac: float = 0.28,
        side_crop_frac: float = 0.298,
        alpha: float = 0.0,
        cam_key: str | None = None,
        isotropic: bool = True,
        input_is_rectified: bool | None = None,
        use_publish_params_fov: bool = True,
        bottom_crop_frac: float = 0.0,
        strict: bool = False,
    ) -> "StereoLeftUndistorter":
        """Build undistorter/cropper from a station ``stereo_params*.json`` file.

        Distinguishes raw sensor streams (undistorted with ``camR`` or ``camL`` parameters)
        from already-rectified ``publish_params`` streams (such as 0980 where
        ``publish_is_rectified=True``), preventing both double-undistortion and the
        15.89 deg FOV mismatch between ``camL.fy`` (74.17 deg) and ``publish_params.fy`` (90.06 deg).
        """
        calib_p = Path(calib_path)
        if not calib_p.is_file():
            _LOGGER.warning(
                "Stereo calibration JSON missing at %s; cannot undistort stereo frames.",
                calib_p,
            )
            raise FileNotFoundError(f"Stereo calibration JSON not found: {calib_p}")

        data = json.loads(calib_p.read_text(encoding="utf-8"))
        pub = data.get("publish_params") or {}
        resolved_key = _resolve_stereo_cam_key(data, cam_key)
        c = data[resolved_key]
        w, h = _resolve_stereo_size(data, c, pub)

        is_rectified = (
            bool(data.get("publish_is_rectified", pub.get("is_rectified", False)))
            if input_is_rectified is None
            else bool(input_is_rectified)
        )

        top_f = float(top_crop_frac)
        bot_f = float(bottom_crop_frac)
        side_f = float(side_crop_frac)
        x0 = int(round(w * side_f))
        x1 = int(round(w * (1.0 - side_f)))
        y0 = int(round(h * top_f))
        y1 = int(round(h * (1.0 - bot_f)))
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(
                f"Invalid stereo crop fractions (top={top_f}, bottom={bot_f}, side={side_f}) "
                f"for frame {(w, h)}: roi={(x0, y0, x1, y1)}"
            )

        if is_rectified:
            src = pub if (pub.get("fx") and pub.get("fy")) else c
            fx = float(src["fx"])
            fy = float(src["fy"])
            cx = float(src.get("cx", 0.5 * w))
            cy = float(src.get("cy", 0.5 * h))
            k_rect = np.array(
                [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
            )
            return cls(
                k_raw=k_rect,
                dist=np.zeros(8, dtype=np.float64),
                k_new=k_rect.copy(),
                map1=None,
                map2=None,
                roi_xyxy=(x0, y0, x1, y1),
                raw_size=(w, h),
                cam_key=resolved_key,
                input_is_rectified=True,
                np_map_x=None,
                np_map_y=None,
                top_crop_frac=top_f,
                bottom_crop_frac=bot_f,
                side_crop_frac=side_f,
                strict=bool(strict),
            )

        k_raw = np.array(
            [[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist = _pad_dist_coeffs_8(c.get("distortion_coeffs", ()))
        cv2 = _try_import_cv2()

        if isotropic:
            if use_publish_params_fov and float(pub.get("fy", 0.0)) > 1.0:
                f_iso = float(pub["fy"])
            else:
                f_iso = float(c["fy"])
            k_new = np.array(
                [[f_iso, 0.0, 0.5 * w], [0.0, f_iso, 0.5 * h], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        elif cv2 is not None:
            k_new, _ = cv2.getOptimalNewCameraMatrix(k_raw, dist, (w, h), alpha, (w, h))
        else:
            k_new = k_raw.copy()

        if cv2 is not None:
            map1, map2 = cv2.initUndistortRectifyMap(
                k_raw, dist, None, k_new, (w, h), cv2.CV_16SC2
            )
            np_map_x, np_map_y = None, None
        else:
            map1, map2 = None, None
            np_map_x, np_map_y = _build_numpy_undistort_maps(k_raw, dist, k_new, (w, h))

        return cls(
            k_raw=k_raw,
            dist=dist,
            k_new=k_new,
            map1=map1,
            map2=map2,
            roi_xyxy=(x0, y0, x1, y1),
            raw_size=(w, h),
            cam_key=resolved_key,
            input_is_rectified=False,
            np_map_x=np_map_x,
            np_map_y=np_map_y,
            top_crop_frac=top_f,
            bottom_crop_frac=bot_f,
            side_crop_frac=side_f,
            strict=bool(strict),
        )

    @property
    def undistort_active(self) -> bool:
        """True when raw-frame undistortion maps are active (False for rectified pass-through)."""
        if self.input_is_rectified:
            return False
        return (self.map1 is not None and self.map2 is not None) or (
            self.np_map_x is not None and self.np_map_y is not None
        )

    @property
    def cropped_size(self) -> tuple[int, int]:
        x0, y0, x1, y1 = self.roi_xyxy
        return (x1 - x0, y1 - y0)

    @property
    def cropped_fovy_deg(self) -> float:
        """Exact vertical FOV (deg) of the cropped undistorted stereo pinhole camera."""
        _, y0, _, y1 = self.roi_xyxy
        h_crop = float(y1 - y0)
        fy = float(self.k_new[1, 1])
        return math.degrees(2.0 * math.atan(0.5 * h_crop / fy))

    @property
    def full_fovy_deg(self) -> float:
        fy = float(self.k_new[1, 1])
        return math.degrees(2.0 * math.atan(0.5 * self.raw_size[1] / fy))

    def undistort(self, rgb: np.ndarray) -> np.ndarray:
        if self.input_is_rectified:
            return np.ascontiguousarray(rgb)
        if (rgb.shape[1], rgb.shape[0]) != self.raw_size:
            msg = (
                f"Expected stereo image of size {self.raw_size} (W,H), "
                f"got {(rgb.shape[1], rgb.shape[0])}"
            )
            _LOGGER.warning("%s; cannot undistort mismatched raw stereo frame.", msg)
            raise ValueError(msg)
        cv2 = _try_import_cv2()
        if cv2 is not None and self.map1 is not None and self.map2 is not None:
            return cv2.remap(rgb, self.map1, self.map2, interpolation=cv2.INTER_LINEAR)
        if self.np_map_x is not None and self.np_map_y is not None:
            return _numpy_bilinear_remap(rgb, self.np_map_x, self.np_map_y)
        msg = "StereoLeftUndistorter has no undistortion maps with input_is_rectified=False"
        _LOGGER.warning("%s; returning raw un-undistorted frame.", msg)
        if self.strict:
            raise RuntimeError(msg)
        return np.ascontiguousarray(rgb)

    def crop_rendered(self, full_rgb: np.ndarray) -> np.ndarray:
        """Apply the exact same proportional ROI crop to a full-frame rendered image."""
        h, w = full_rgb.shape[:2]
        rw, rh = self.raw_size
        x0, y0, x1, y1 = self.roi_xyxy
        cx0 = int(round(x0 * w / rw))
        cx1 = int(round(x1 * w / rw))
        cy0 = int(round(y0 * h / rh))
        cy1 = int(round(y1 * h / rh))
        return full_rgb[cy0:cy1, cx0:cx1]

    def undistort_and_crop(self, rgb: np.ndarray) -> np.ndarray:
        undist = self.undistort(rgb)
        if (undist.shape[1], undist.shape[0]) == self.raw_size:
            x0, y0, x1, y1 = self.roi_xyxy
            return np.ascontiguousarray(undist[y0:y1, x0:x1])
        return np.ascontiguousarray(self.crop_rendered(undist))


@dataclass(frozen=True)
class D405WristUndistorter:
    """Optional RealSense D405 wrist camera undistorter backed by ``wrist_intrinsics_6214.json``."""

    cam_name: str
    k_raw: np.ndarray
    dist: np.ndarray
    k_new: np.ndarray
    map1: np.ndarray | None
    map2: np.ndarray | None
    raw_size: tuple[int, int] = (640, 480)
    np_map_x: np.ndarray | None = None
    np_map_y: np.ndarray | None = None

    @classmethod
    def from_json(
        cls,
        calib_path: Path = DEFAULT_WRIST_INTRINSICS_PATH,
        cam_name: str = "L_wrist_cam",
        isotropic: bool = True,
    ) -> "D405WristUndistorter":
        """Load D405 ``K``/``D`` distortion parameters for ``L_wrist_cam`` or ``R_wrist_cam``."""
        calib_p = Path(calib_path)
        if not calib_p.is_file():
            _LOGGER.warning("D405 wrist intrinsics JSON missing at %s.", calib_p)
            raise FileNotFoundError(f"D405 wrist intrinsics JSON not found: {calib_p}")
        data = json.loads(calib_p.read_text(encoding="utf-8"))
        resolved_cam = _WRIST_CAM_ALIASES.get(cam_name, cam_name)
        if resolved_cam not in data:
            raise KeyError(
                f"Wrist camera {cam_name!r} not found in {calib_p} (available: {sorted(data.keys())})"
            )
        entry = data[resolved_cam]
        w = int(entry.get("width", 640))
        h = int(entry.get("height", 480))
        k_raw = np.asarray(entry["K"], dtype=np.float64).reshape(3, 3)
        dist = _pad_dist_coeffs_8(entry.get("D", ()))

        if isotropic:
            f_iso = float(k_raw[1, 1])
            k_new = np.array(
                [[f_iso, 0.0, 0.5 * w], [0.0, f_iso, 0.5 * h], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        else:
            k_new = k_raw.copy()

        cv2 = _try_import_cv2()
        if cv2 is not None:
            map1, map2 = cv2.initUndistortRectifyMap(
                k_raw, dist, None, k_new, (w, h), cv2.CV_16SC2
            )
            np_map_x, np_map_y = None, None
        else:
            map1, map2 = None, None
            np_map_x, np_map_y = _build_numpy_undistort_maps(k_raw, dist, k_new, (w, h))

        return cls(
            cam_name=resolved_cam,
            k_raw=k_raw,
            dist=dist,
            k_new=k_new,
            map1=map1,
            map2=map2,
            raw_size=(w, h),
            np_map_x=np_map_x,
            np_map_y=np_map_y,
        )

    @property
    def full_fovy_deg(self) -> float:
        fy = float(self.k_new[1, 1])
        return math.degrees(2.0 * math.atan(0.5 * self.raw_size[1] / fy))

    def undistort(self, rgb: np.ndarray) -> np.ndarray:
        if (rgb.shape[1], rgb.shape[0]) != self.raw_size:
            msg = (
                f"Expected wrist image of size {self.raw_size} (W,H), "
                f"got {(rgb.shape[1], rgb.shape[0])}"
            )
            _LOGGER.warning("%s for %s.", msg, self.cam_name)
            raise ValueError(msg)
        cv2 = _try_import_cv2()
        if cv2 is not None and self.map1 is not None and self.map2 is not None:
            return cv2.remap(rgb, self.map1, self.map2, interpolation=cv2.INTER_LINEAR)
        if self.np_map_x is not None and self.np_map_y is not None:
            return _numpy_bilinear_remap(rgb, self.np_map_x, self.np_map_y)
        _LOGGER.warning(
            "D405WristUndistorter(%s) has no remap tables; returning raw frame.",
            self.cam_name,
        )
        return np.ascontiguousarray(rgb)


@dataclass
class RealEpisode:
    """Decoded time-aligned arrays from a single raw 6214 MCAP file."""

    name: str
    path: Path
    t0: float
    duration_s: float
    state_t: np.ndarray  # (Ns,) relative s (header.stamp - t0)
    state_q: np.ndarray  # (Ns, 20) rad
    state_dq: np.ndarray  # (Ns, 20) rad/s
    state_tau: np.ndarray  # (Ns, 20) Nm
    cmd_t: np.ndarray  # (Nc,) relative s
    cmd_q: np.ndarray  # (Nc, 14) rad for ARM_IDS (4..17)
    cmd_dq: np.ndarray  # (Nc, 14) rad/s
    cmd_tau: np.ndarray  # (Nc, 14) Nm
    cmd_kp: np.ndarray  # (14,)
    cmd_kd: np.ndarray  # (14,)
    ft_t: dict[str, np.ndarray]  # "L"/"R" -> (Nf,)
    ft_wrench: dict[str, np.ndarray]  # "L"/"R" -> (Nf, 6) raw sensor frame
    grip_state_t: dict[str, np.ndarray]  # "L"/"R" -> (Ng,)
    grip_state_pos: dict[str, np.ndarray]  # "L"/"R" -> (Ng,) m [0..0.05]
    grip_cmd_t: dict[str, np.ndarray]  # "L"/"R" -> (Ngc,)
    grip_cmd_pos: dict[str, np.ndarray]  # "L"/"R" -> (Ngc,) m [0..0.05]
    cam_t: dict[str, np.ndarray]  # "head_cam"/"L_wrist_cam"/"R_wrist_cam" -> (Nv,)
    cam_log_t: dict[str, np.ndarray]  # log_time - t0
    cam_h264: dict[str, list[bytes]] | None = None
    grip_state_vel: dict[str, np.ndarray] | None = None
    grip_state_cur: dict[str, np.ndarray] | None = None


def _read_mcap_str(buf: bytes | memoryview, p: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<I", buf, p)
    return bytes(buf[p + 4 : p + 4 + n]).decode("utf-8", "replace"), p + 4 + n


def _iter_uncompressed_mcap_messages(
    raw: bytes | memoryview,
) -> Iterator[tuple[str, int, memoryview]]:
    """Pure-Python reader for uncompressed MCAP files (fallback when ``mcap`` is absent)."""
    mv = memoryview(raw)
    if len(mv) < 16 or bytes(mv[:8]) != b"\x89MCAP0\r\n":
        raise ValueError("Invalid MCAP magic header")
    channels: dict[int, str] = {}
    p = 8
    end = len(mv) - 8
    while p + 9 <= end:
        op, rlen = struct.unpack_from("<BQ", mv, p)
        body = mv[p + 9 : p + 9 + rlen]
        p += 9 + rlen
        if op == 0x0F:  # DataEnd
            break
        if op == 0x04:  # Channel
            cid, _ = struct.unpack_from("<HH", body, 0)
            topic, _ = _read_mcap_str(body, 4)
            channels[cid] = topic
        elif op == 0x06:  # Chunk
            comp, q = _read_mcap_str(body, 28)
            if comp:
                raise RuntimeError(
                    f"Compressed MCAP chunk ({comp!r}) requires the 'mcap' package"
                )
            (rec_len,) = struct.unpack_from("<Q", body, q)
            q += 8
            cend = q + rec_len
            while q + 9 <= cend:
                cop, clen = struct.unpack_from("<BQ", body, q)
                cbody = body[q + 9 : q + 9 + clen]
                q += 9 + clen
                if cop == 0x04:
                    cid, _ = struct.unpack_from("<HH", cbody, 0)
                    topic, _ = _read_mcap_str(cbody, 4)
                    channels[cid] = topic
                elif cop == 0x05:  # Message
                    cid, _, log_time, _ = struct.unpack_from("<HIQQ", cbody, 0)
                    topic = channels.get(cid, "")
                    yield topic, log_time, cbody[22:]


def _iter_mcap_stream(
    stream: io.BufferedIOBase | io.RawIOBase | io.BytesIO,
) -> Iterator[tuple[str, int, memoryview]]:
    """Iterate ``(topic, log_time_ns, payload_mv)`` using ``mcap`` or pure-Python fallback."""
    try:
        from mcap.reader import make_reader

        reader = make_reader(stream)
        for _, channel, message in reader.iter_messages():
            yield channel.topic, int(message.log_time), memoryview(message.data)
    except ImportError:
        raw = stream.read()
        yield from _iter_uncompressed_mcap_messages(raw)


def load_real_episode(
    path: Path | str,
    load_video_bytes: bool = False,
    *,
    expected_mit_gains: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
    zip_member: str | None = None,
    extra_cam_topics: bool = False,
) -> RealEpisode:
    """Load one MCAP episode (from file or ``.zip`` member) with zero ROS 2 dependencies."""
    p = Path(path)
    st_t, st_q, st_dq, st_tau = [], [], [], []
    cm_t, cm_q, cm_dq, cm_tau = [], [], [], []
    kp_vec = np.zeros(14, dtype=np.float64)
    kd_vec = np.zeros(14, dtype=np.float64)
    got_gains = False

    ft_t_l, ft_w_l, ft_t_r, ft_w_r = [], [], [], []
    gs_t_l, gs_p_l, gs_v_l, gs_c_l = [], [], [], []
    gs_t_r, gs_p_r, gs_v_r, gs_c_r = [], [], [], []
    gc_t_l, gc_p_l, gc_t_r, gc_p_r = [], [], [], []
    active_cam_topics = dict(CAM_TOPICS)
    if extra_cam_topics:
        active_cam_topics.update(EXTRA_CAM_TOPICS)
    cam_t: dict[str, list[float]] = {k: [] for k in active_cam_topics}
    cam_lt: dict[str, list[float]] = {k: [] for k in active_cam_topics}
    cam_bytes: dict[str, list[bytes]] | None = (
        {k: [] for k in active_cam_topics} if load_video_bytes else None
    )

    topic_to_cam = {v: k for k, v in active_cam_topics.items()}
    arm_id_to_col = {jid: i for i, jid in enumerate(ARM_IDS)}

    def _consume(msg_iter: Iterator[tuple[str, int, memoryview]]) -> None:
        nonlocal got_gains
        for t, log_time_ns, pl in msg_iter:
            lt = log_time_ns * 1e-9

            if t == "/robot/topic/rdap/mc/whole_body/state":
                ht, items = decode_joints_state(pl)
                q = np.zeros(20, dtype=np.float64)
                dq = np.zeros(20, dtype=np.float64)
                tau = np.zeros(20, dtype=np.float64)
                for jid, qv, dqv, tv, _, _, _ in items:
                    if 0 <= jid < 20:
                        q[jid] = qv
                        dq[jid] = dqv
                        tau[jid] = tv
                st_t.append(ht)
                st_q.append(q)
                st_dq.append(dq)
                st_tau.append(tau)

            elif t == "/robot/topic/rdap/mc/whole_body/cmd":
                ht, items = decode_joints_control(pl)
                if len(items) < 14:
                    continue
                q = np.zeros(14, dtype=np.float64)
                dq = np.zeros(14, dtype=np.float64)
                tau = np.zeros(14, dtype=np.float64)
                seen = 0
                for jid, qv, dqv, tv, kpv, kdv in items:
                    col = arm_id_to_col.get(jid)
                    if col is not None:
                        q[col] = qv
                        dq[col] = dqv
                        tau[col] = tv
                        if expected_mit_gains is not None:
                            expected = (
                                expected_mit_gains[0][col],
                                expected_mit_gains[1][col],
                            )
                            if (kpv, kdv) != expected:
                                raise ValueError(
                                    f"MIT gain mismatch in {p} at {ht:.6f}s, joint {jid}: "
                                    f"expected {expected}, got {(kpv, kdv)}"
                                )
                        if not got_gains:
                            kp_vec[col] = kpv
                            kd_vec[col] = kdv
                        seen += 1
                if seen == 14:
                    got_gains = True
                    cm_t.append(ht)
                    cm_q.append(q)
                    cm_dq.append(dq)
                    cm_tau.append(tau)

            elif t == "/robot/topic/rdap/left_hand_ft":
                ht, w = decode_wrench(pl)
                ft_t_l.append(ht)
                ft_w_l.append(w)

            elif t == "/robot/topic/rdap/right_hand_ft":
                ht, w = decode_wrench(pl)
                ft_t_r.append(ht)
                ft_w_r.append(w)

            elif t == "/ecat/left_grip/state":
                ht, pos, vel, cur, _ = decode_grip_status(pl)
                gs_t_l.append(ht)
                gs_p_l.append(pos)
                gs_v_l.append(vel)
                gs_c_l.append(cur)

            elif t == "/ecat/right_grip/state":
                ht, pos, vel, cur, _ = decode_grip_status(pl)
                gs_t_r.append(ht)
                gs_p_r.append(pos)
                gs_v_r.append(vel)
                gs_c_r.append(cur)

            elif t == "/ecat/left_grip/cmd":
                ht, pos, _, _ = decode_grip_cmd(pl)
                gc_t_l.append(ht)
                gc_p_l.append(pos)

            elif t == "/ecat/right_grip/cmd":
                ht, pos, _, _ = decode_grip_cmd(pl)
                gc_t_r.append(ht)
                gc_p_r.append(pos)

            elif t in topic_to_cam:
                cname = topic_to_cam[t]
                ht, vb = decode_compressed_video(pl)
                cam_t[cname].append(ht)
                cam_lt[cname].append(lt)
                if cam_bytes is not None:
                    cam_bytes[cname].append(vb)

    if zip_member is not None:
        with zipfile.ZipFile(p, "r") as zf:
            with zf.open(zip_member, "r") as zstream:
                _consume(_iter_mcap_stream(zstream))
        ep_name = Path(zip_member).stem
    else:
        with open(p, "rb") as f:
            _consume(_iter_mcap_stream(f))
        ep_name = p.stem

    t0 = float(st_t[0])
    dur = float(st_t[-1] - t0)
    return RealEpisode(
        name=ep_name,
        path=p,
        t0=t0,
        duration_s=dur,
        state_t=np.asarray(st_t, dtype=np.float64) - t0,
        state_q=np.asarray(st_q, dtype=np.float64),
        state_dq=np.asarray(st_dq, dtype=np.float64),
        state_tau=np.asarray(st_tau, dtype=np.float64),
        cmd_t=np.asarray(cm_t, dtype=np.float64) - t0,
        cmd_q=np.asarray(cm_q, dtype=np.float64),
        cmd_dq=np.asarray(cm_dq, dtype=np.float64),
        cmd_tau=np.asarray(cm_tau, dtype=np.float64),
        cmd_kp=kp_vec,
        cmd_kd=kd_vec,
        ft_t={
            "L": np.asarray(ft_t_l, dtype=np.float64) - t0,
            "R": np.asarray(ft_t_r, dtype=np.float64) - t0,
        },
        ft_wrench={
            "L": np.asarray(ft_w_l, dtype=np.float64),
            "R": np.asarray(ft_w_r, dtype=np.float64),
        },
        grip_state_t={
            "L": np.asarray(gs_t_l, dtype=np.float64) - t0,
            "R": np.asarray(gs_t_r, dtype=np.float64) - t0,
        },
        grip_state_pos={
            "L": np.asarray(gs_p_l, dtype=np.float64),
            "R": np.asarray(gs_p_r, dtype=np.float64),
        },
        grip_cmd_t={
            "L": np.asarray(gc_t_l, dtype=np.float64) - t0,
            "R": np.asarray(gc_t_r, dtype=np.float64) - t0,
        },
        grip_cmd_pos={
            "L": np.asarray(gc_p_l, dtype=np.float64),
            "R": np.asarray(gc_p_r, dtype=np.float64),
        },
        cam_t={k: np.asarray(v, dtype=np.float64) - t0 for k, v in cam_t.items()},
        cam_log_t={k: np.asarray(v, dtype=np.float64) - t0 for k, v in cam_lt.items()},
        cam_h264=cam_bytes,
        grip_state_vel={
            "L": np.asarray(gs_v_l, dtype=np.float64),
            "R": np.asarray(gs_v_r, dtype=np.float64),
        },
        grip_state_cur={
            "L": np.asarray(gs_c_l, dtype=np.float64),
            "R": np.asarray(gs_c_r, dtype=np.float64),
        },
    )
