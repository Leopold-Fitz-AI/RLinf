# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Zero-Torch, Zero-MuJoCo 6214 station deployment client with ROS2 bridge and independent safety guard."""

from __future__ import annotations

import argparse
import io
import json
import logging
import signal
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import msgpack
import numpy as np

try:
    import cv2 as _cv2
except Exception:
    _cv2 = None

from PIL import Image as _PILImage

logger = logging.getLogger("cruzr6214.station_deploy")

# Frozen contract constants duplicated cleanly so this module has ZERO torch/mujoco imports.
EXPECTED_CONTRACT_VERSION = "2.0-real2sim2real"
EXPECTED_CONTROL_HZ = 25
EXPECTED_STATE_DIM = 56
EXPECTED_ACTION_DIM = 16
EXPECTED_IMAGE_SIZE = (224, 224)
EXPECTED_CAMERAS = ("head_cam", "L_wrist_cam", "R_wrist_cam")
PHASE4_ARM_KP_14 = (150.0, 150.0, 130.0, 150.0, 95.0, 130.0, 95.0) * 2
PHASE4_ARM_KD_14 = (24.0, 24.0, 18.0, 22.0, 14.0, 18.0, 14.0) * 2
DEFAULT_FT_GRAVITY_JSON = (
    Path(__file__).resolve().parent / "calib" / "ft_gravity_6214.json"
)
DEFAULT_STEREO_CALIB_JSON = Path("/etc/walker/calibration/stereo/stereo_params.json")
DEFAULT_TASK_PROMPT = (
    "stabilize the G426 fuel tank with silicone pad and peel off the HDPE flash"
)

REAL_JOINT_NAMES_20 = (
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
ARM_IDS_14 = tuple(range(4, 18))

# Exact quaternion chains from cruzr_s2_latest_gripper.xml for pure-NumPy L/R_ft_site orientation FK.
# Each tuple is (wxyz_body_quat, joint_index_in_20_or_None). All revolute joints rotate about local +Z.
_SHARED_TORSO_CHAIN: tuple[
    tuple[tuple[float, float, float, float], int | None], ...
] = (
    ((0.707105, 0.0, 0.0, 0.707108), None),  # lifter_base_link
    ((0.499998, 0.5, -0.500002, -0.5), 0),  # lifter_pitch_1_joint
    ((1.0, 0.0, 0.0, 0.0), 1),  # lifter_pitch_2_joint
    ((1.0, 0.0, 0.0, 0.0), 2),  # lifter_pitch_3_joint
    ((0.707105, 0.707108, 0.0, 0.0), 3),  # waist_yaw_joint
    ((0.0, 1.0, 0.0, 0.0), None),  # torso_link
)
_ARM_FT_CHAINS: dict[
    str, tuple[tuple[tuple[float, float, float, float], int | None], ...]
] = {
    "L": _SHARED_TORSO_CHAIN
    + (
        ((0.454518, 0.541676, -0.541674, 0.454520), None),  # L_arm_base_link
        ((1.0, 0.0, 0.0, 0.0), 4),  # L_shoulder_pitch_joint
        ((0.707105, -0.707108, 0.0, 0.0), 5),  # L_shoulder_roll_joint
        ((0.499998, -0.5, -0.500002, 0.5), 6),  # L_shoulder_yaw_joint
        ((0.707105, -0.707108, 0.0, 0.0), 7),  # L_elbow_roll_joint
        ((0.707105, 0.707108, 0.0, 0.0), 8),  # L_elbow_yaw_joint
        ((-3e-6, 0.707105, -3e-6, -0.707108), 9),  # L_wrist_pitch_joint
        ((0.5, -0.500002, 0.499998, 0.5), 10),  # L_wrist_roll_joint
        ((0.499998, -0.5, 0.5, 0.500002), None),  # L_sixforce_link
    ),
    "R": _SHARED_TORSO_CHAIN
    + (
        ((-0.454524, 0.541671, 0.541676, 0.454518), None),  # R_arm_base_link
        ((1.0, 0.0, 0.0, 0.0), 11),  # R_shoulder_pitch_joint
        ((0.707105, -0.707108, 0.0, 0.0), 12),  # R_shoulder_roll_joint
        ((0.504979, -0.494969, -0.504982, 0.494969), 13),  # R_shoulder_yaw_joint
        ((0.707070, -0.707073, -0.007079, 0.007079), 14),  # R_elbow_roll_joint
        ((0.707105, 0.707108, 0.0, 0.0), 15),  # R_elbow_yaw_joint
        ((-3e-6, 0.707105, -3e-6, -0.707108), 16),  # R_wrist_pitch_joint
        ((0.5, -0.500002, 0.499998, 0.5), 17),  # R_wrist_roll_joint
        ((0.499998, -0.5, 0.5, 0.500002), None),  # R_sixforce_link
    ),
}


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / max(float(np.linalg.norm(q)), 1e-12)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def compute_ft_site_rotmat(side: str, q_full_20: np.ndarray) -> np.ndarray:
    """Compute exact R_world_from_ft_site (3x3) for Cruzr S2 without MuJoCo."""
    q20 = np.asarray(q_full_20, dtype=np.float64).reshape(20)
    q_acc = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for bq, jidx in _ARM_FT_CHAINS[side]:
        q_acc = _qmul(q_acc, np.asarray(bq, dtype=np.float64))
        if jidx is not None:
            half = 0.5 * float(q20[jidx])
            q_acc = _qmul(
                q_acc,
                np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64),
            )
    return _quat_to_rotmat(q_acc)


def _resize_rgb(rgb: np.ndarray, out_wh: tuple[int, int]) -> np.ndarray:
    out_w, out_h = int(out_wh[0]), int(out_wh[1])
    if rgb.shape[1] == out_w and rgb.shape[0] == out_h:
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    if _cv2 is not None:
        return _cv2.resize(rgb, (out_w, out_h), interpolation=_cv2.INTER_AREA)
    resample = getattr(_PILImage, "Resampling", _PILImage).BILINEAR
    return np.asarray(
        _PILImage.fromarray(rgb, mode="RGB").resize((out_w, out_h), resample=resample),
        dtype=np.uint8,
    )


class StereoLeftStationUndistorter:
    """Isotropic camL stereo_left undistortion and ROI crop matching Real2Sim training contract."""

    def __init__(
        self,
        calib_json: Path = DEFAULT_STEREO_CALIB_JSON,
        top_crop_frac: float = 0.28,
        side_crop_frac: float = 0.298,
    ) -> None:
        self.top_crop_frac = float(top_crop_frac)
        self.side_crop_frac = float(side_crop_frac)
        self._map1: np.ndarray | None = None
        self._map2: np.ndarray | None = None
        self._np_ix: np.ndarray | None = None
        self._np_iy: np.ndarray | None = None
        self._wh: tuple[int, int] | None = None
        if calib_json.is_file():
            raw = json.loads(calib_json.read_text(encoding="utf-8"))
            cl = raw.get("camL", raw.get("left", {}))
            w = int(cl.get("width", 1280))
            h = int(cl.get("height", 720))
            fx, fy, cx, cy = (
                float(cl["fx"]),
                float(cl["fy"]),
                float(cl["cx"]),
                float(cl["cy"]),
            )
            raw_dist = cl.get("distortion_coeffs")
            if raw_dist is not None:
                dist = np.zeros(8, dtype=np.float64)
                n_copy = min(len(raw_dist), 8)
                dist[:n_copy] = [float(v) for v in raw_dist[:n_copy]]
            else:
                dist = np.array(
                    [
                        float(cl.get("k1", 0.0)),
                        float(cl.get("k2", 0.0)),
                        float(cl.get("p1", 0.0)),
                        float(cl.get("p2", 0.0)),
                        float(cl.get("k3", 0.0)),
                        float(cl.get("k4", 0.0)),
                        float(cl.get("k5", 0.0)),
                        float(cl.get("k6", 0.0)),
                    ],
                    dtype=np.float64,
                )
            f_iso = float(fy)
            if _cv2 is not None:
                k_l = np.array(
                    [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
                )
                k_new = np.array(
                    [[f_iso, 0.0, 0.5 * w], [0.0, f_iso, 0.5 * h], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                self._map1, self._map2 = _cv2.initUndistortRectifyMap(
                    k_l, dist, np.eye(3), k_new, (w, h), _cv2.CV_16SC2
                )
            else:
                k1, k2, p1, p2, k3, k4, k5, k6 = dist
                y0 = int(round(h * self.top_crop_frac))
                x0 = int(round(w * self.side_crop_frac))
                x1 = int(round(w * (1.0 - self.side_crop_frac)))
                u_grid, v_grid = np.meshgrid(
                    np.arange(x0, x1, dtype=np.float64),
                    np.arange(y0, h, dtype=np.float64),
                )
                xn = (u_grid - 0.5 * w) / f_iso
                yn = (v_grid - 0.5 * h) / f_iso
                r2 = xn * xn + yn * yn
                r4 = r2 * r2
                r6 = r4 * r2
                num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
                den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
                radial = num / np.where(np.abs(den) > 1e-12, den, 1.0)
                xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
                yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
                self._np_ix = np.clip(np.rint(fx * xd + cx).astype(np.int32), 0, w - 1)
                self._np_iy = np.clip(np.rint(fy * yd + cy).astype(np.int32), 0, h - 1)
            self._wh = (w, h)

    def process(self, rgb: np.ndarray) -> np.ndarray:
        out = rgb
        if self._wh is not None and (out.shape[1], out.shape[0]) == self._wh:
            if _cv2 is not None and self._map1 is not None and self._map2 is not None:
                out = _cv2.remap(
                    out, self._map1, self._map2, interpolation=_cv2.INTER_LINEAR
                )
            elif self._np_ix is not None and self._np_iy is not None:
                return out[self._np_iy, self._np_ix]
        h, w = out.shape[:2]
        y0 = int(round(h * self.top_crop_frac))
        x0 = int(round(w * self.side_crop_frac))
        x1 = int(round(w * (1.0 - self.side_crop_frac)))
        return out[y0:h, x0:x1]


class HandshakeMismatchError(RuntimeError):
    """Raised when the remote policy server disagrees with 6214 station control/contract invariants."""


@dataclass(frozen=True)
class StationSafetyConfig:
    """Hardware safety thresholds enforced independently of the remote policy server."""

    max_contact_force_n: float = 75.0
    stall_force_threshold_n: float = 40.0
    max_stall_impulse_ns: float = 30.0  # Calibrated from 307 Line-2 factory MCAPs
    max_wrist_torque_nm: float = 18.0
    max_joint_step_live_rad: float = 0.12  # 3.0 rad/s @ 25 Hz
    max_joint_step_hover_rad: float = 0.04  # 1.0 rad/s @ 25 Hz conservative hover gate
    lowpass_alpha: float = 0.65
    max_infer_rtt_ms: float = 120.0
    max_consecutive_timeouts: int = 3


@dataclass
class SafetyCheckResult:
    safe: bool
    reason: str
    cmd_16: np.ndarray
    ft_l_norm_n: float
    ft_r_norm_n: float
    wrist_tau_max_nm: float
    stall_impulse_l_ns: float
    stall_impulse_r_ns: float


class HardwareSafetyGuard:
    """Independent 6214 safety envelope: Probe-1 gravity-free F/T, stall impulse, wrist torque, E-stop, slew."""

    def __init__(
        self,
        cfg: StationSafetyConfig = StationSafetyConfig(),
        mode: str = "shadow",
        ft_gravity_json: Path | None = DEFAULT_FT_GRAVITY_JSON,
    ) -> None:
        if mode not in ("shadow", "hover", "live"):
            raise ValueError(f"Unsupported deploy mode: {mode!r}")
        self.cfg = cfg
        self.mode = mode
        self.ft_calib: dict[str, Any] = {}
        if ft_gravity_json is not None and ft_gravity_json.is_file():
            self.ft_calib = json.loads(ft_gravity_json.read_text(encoding="utf-8"))
        self._stall_impulse = {"L": 0.0, "R": 0.0}
        self._timeout_streak = 0
        self._tripped = False
        self._trip_reason = ""

    def reset(self) -> None:
        self._stall_impulse = {"L": 0.0, "R": 0.0}
        self._timeout_streak = 0
        self._tripped = False
        self._trip_reason = ""

    def strip_gravity_wrench(
        self,
        side: str,
        raw_wrench_6: np.ndarray,
        q_full_20: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply Probe-1 affine gravity calibration using pure-NumPy Cruzr S2 FK."""
        w = np.asarray(raw_wrench_6, dtype=np.float64).reshape(6).copy()
        if q_full_20 is None or side not in self.ft_calib:
            return w
        cal = self.ft_calib[side]
        r_ws = compute_ft_site_rotmat(side, q_full_20)
        g_site = r_ws.T @ np.array([0.0, 0.0, -9.80665], dtype=np.float64)
        m_grav = np.asarray(cal["M_grav_kg"], dtype=np.float64)
        f_bias = np.asarray(cal["f_bias_affine_N"], dtype=np.float64)
        r_s_from_mj = np.asarray(cal["R_sensor_from_mjsite"], dtype=np.float64)
        com_s = np.asarray(cal["com_sensor_m"], dtype=np.float64)
        t_bias = np.asarray(cal["t_bias_Nm"], dtype=np.float64)
        w[:3] = w[:3] - f_bias - (m_grav @ g_site)
        g_sensor = r_s_from_mj @ g_site
        w[3:6] = w[3:6] - t_bias - np.cross(com_s, float(cal["m_tool_kg"]) * g_sensor)
        return w

    def check_and_filter(
        self,
        *,
        state_56: np.ndarray,
        raw_action_16: np.ndarray | None,
        prev_cmd_16: np.ndarray,
        dt_s: float,
        infer_rtt_ms: float = 0.0,
        timed_out: bool = False,
        physical_estop: bool = False,
    ) -> SafetyCheckResult:
        """Validate sensor state and policy command; clamp or soft-stop to prev_cmd on any fault."""
        st = np.asarray(state_56, dtype=np.float64).reshape(EXPECTED_STATE_DIM)
        prev = np.asarray(prev_cmd_16, dtype=np.float64).reshape(EXPECTED_ACTION_DIM)
        hold_cmd = prev.astype(np.float32)

        ft_l = float(np.linalg.norm(st[44:47]))
        ft_r = float(np.linalg.norm(st[50:53]))
        wrist_tau = float(np.max(np.abs(st[[32, 33, 34, 39, 40, 41]])))

        for side, fn in (("L", ft_l), ("R", ft_r)):
            excess = fn - self.cfg.stall_force_threshold_n
            if excess > 0.0:
                self._stall_impulse[side] += excess * dt_s
            else:
                self._stall_impulse[side] = max(
                    0.0, self._stall_impulse[side] - 20.0 * dt_s
                )

        def _trip(reason: str) -> SafetyCheckResult:
            self._tripped = True
            self._trip_reason = reason
            return SafetyCheckResult(
                safe=False,
                reason=reason,
                cmd_16=hold_cmd,
                ft_l_norm_n=ft_l,
                ft_r_norm_n=ft_r,
                wrist_tau_max_nm=wrist_tau,
                stall_impulse_l_ns=self._stall_impulse["L"],
                stall_impulse_r_ns=self._stall_impulse["R"],
            )

        if self._tripped:
            return _trip(self._trip_reason)
        if physical_estop:
            return _trip("E_PHYSICAL_ESTOP")
        if not np.all(np.isfinite(st)):
            return _trip("E_NON_FINITE_STATE")
        if ft_l > self.cfg.max_contact_force_n or ft_r > self.cfg.max_contact_force_n:
            return _trip(
                f"E_FORCE_LIMIT(L={ft_l:.1f}N,R={ft_r:.1f}N>{self.cfg.max_contact_force_n:.1f}N)"
            )
        if (
            self._stall_impulse["L"] > self.cfg.max_stall_impulse_ns
            or self._stall_impulse["R"] > self.cfg.max_stall_impulse_ns
        ):
            return _trip(
                f"E_STALL_IMPULSE(L={self._stall_impulse['L']:.1f},R={self._stall_impulse['R']:.1f}Ns>"
                f"{self.cfg.max_stall_impulse_ns:.1f}Ns)"
            )
        if wrist_tau > self.cfg.max_wrist_torque_nm:
            return _trip(
                f"E_WRIST_TORQUE({wrist_tau:.2f}Nm>{self.cfg.max_wrist_torque_nm:.1f}Nm)"
            )

        if (
            timed_out
            or infer_rtt_ms > self.cfg.max_infer_rtt_ms
            or raw_action_16 is None
        ):
            self._timeout_streak += 1
            if self._timeout_streak >= self.cfg.max_consecutive_timeouts:
                return _trip(
                    f"E_INFER_TIMEOUT(streak={self._timeout_streak},rtt={infer_rtt_ms:.1f}ms)"
                )
            return SafetyCheckResult(
                safe=True,
                reason=f"HOLD_TIMEOUT(rtt={infer_rtt_ms:.1f}ms)",
                cmd_16=hold_cmd,
                ft_l_norm_n=ft_l,
                ft_r_norm_n=ft_r,
                wrist_tau_max_nm=wrist_tau,
                stall_impulse_l_ns=self._stall_impulse["L"],
                stall_impulse_r_ns=self._stall_impulse["R"],
            )

        self._timeout_streak = 0
        act = np.asarray(raw_action_16, dtype=np.float64).reshape(EXPECTED_ACTION_DIM)
        if not np.all(np.isfinite(act)):
            return _trip("E_NON_FINITE_ACTION")

        max_step = (
            self.cfg.max_joint_step_hover_rad
            if self.mode == "hover"
            else self.cfg.max_joint_step_live_rad
        )
        alpha = float(self.cfg.lowpass_alpha)
        q_filt = prev[:14] + alpha * (act[:14] - prev[:14])
        dq = np.clip(q_filt - prev[:14], -max_step, max_step)
        cmd = np.empty(EXPECTED_ACTION_DIM, dtype=np.float32)
        cmd[:14] = (prev[:14] + dq).astype(np.float32)
        cmd[14:16] = np.clip(act[14:16], 0.0, 1.0).astype(np.float32)

        return SafetyCheckResult(
            safe=True,
            reason="OK",
            cmd_16=cmd,
            ft_l_norm_n=ft_l,
            ft_r_norm_n=ft_r,
            wrist_tau_max_nm=wrist_tau,
            stall_impulse_l_ns=self._stall_impulse["L"],
            stall_impulse_r_ns=self._stall_impulse["R"],
        )


def validate_server_handshake(
    handshake: dict[str, Any],
    *,
    expected_control_hz: int = EXPECTED_CONTROL_HZ,
    expected_kp_14: tuple[float, ...] = PHASE4_ARM_KP_14,
    expected_kd_14: tuple[float, ...] = PHASE4_ARM_KD_14,
) -> None:
    """Reject arming immediately if server contract, frequency, or MIT gains disagree with 6214."""
    if not handshake.get("ok"):
        raise HandshakeMismatchError(f"Server handshake failed: {handshake}")
    if handshake.get("contract_version") != EXPECTED_CONTRACT_VERSION:
        raise HandshakeMismatchError(
            f"Contract version mismatch: server={handshake.get('contract_version')!r} "
            f"!= station={EXPECTED_CONTRACT_VERSION!r}"
        )
    if int(handshake.get("control_hz", -1)) != int(expected_control_hz):
        raise HandshakeMismatchError(
            f"control_hz mismatch: server={handshake.get('control_hz')} != station={expected_control_hz}"
        )
    if int(handshake.get("state_dim", -1)) != EXPECTED_STATE_DIM:
        raise HandshakeMismatchError(
            f"state_dim mismatch: server={handshake.get('state_dim')} != station={EXPECTED_STATE_DIM}"
        )
    if int(handshake.get("action_dim", -1)) != EXPECTED_ACTION_DIM:
        raise HandshakeMismatchError(
            f"action_dim mismatch: server={handshake.get('action_dim')} != station={EXPECTED_ACTION_DIM}"
        )
    if tuple(handshake.get("image_size", ())) != EXPECTED_IMAGE_SIZE:
        raise HandshakeMismatchError(
            f"image_size mismatch: server={handshake.get('image_size')} != station={list(EXPECTED_IMAGE_SIZE)}"
        )
    if tuple(handshake.get("cameras", ())) != EXPECTED_CAMERAS:
        raise HandshakeMismatchError(
            f"cameras mismatch: server={handshake.get('cameras')} != station={list(EXPECTED_CAMERAS)}"
        )
    srv_kp = np.asarray(handshake.get("mit_kp_14", []), dtype=np.float64)
    srv_kd = np.asarray(handshake.get("mit_kd_14", []), dtype=np.float64)
    if srv_kp.shape != (14,) or not np.allclose(srv_kp, expected_kp_14, atol=1e-3):
        raise HandshakeMismatchError(f"MIT kp mismatch: server={srv_kp.tolist()}")
    if srv_kd.shape != (14,) or not np.allclose(srv_kd, expected_kd_14, atol=1e-3):
        raise HandshakeMismatchError(f"MIT kd mismatch: server={srv_kd.tolist()}")
    if not handshake.get("weights_sha256"):
        raise HandshakeMismatchError("Server did not return weights_sha256 fingerprint")


def encode_images_jpeg(
    images: dict[str, np.ndarray], quality: int = 90
) -> dict[str, bytes]:
    """JPEG-encode 224x224 RGB observations for low-latency LAN/WAN transport."""
    out: dict[str, bytes] = {}
    for cam, rgb in images.items():
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if _cv2 is not None:
            bgr = _cv2.cvtColor(arr, _cv2.COLOR_RGB2BGR)
            ok, buf = _cv2.imencode(
                ".jpg", bgr, [int(_cv2.IMWRITE_JPEG_QUALITY), int(quality)]
            )
            if not ok:
                raise RuntimeError(f"JPEG encode failed for {cam}")
            out[cam] = bytes(buf)
        else:
            bio = io.BytesIO()
            _PILImage.fromarray(arr, mode="RGB").save(
                bio, format="JPEG", quality=int(quality)
            )
            out[cam] = bio.getvalue()
    return out


class MsgPackPolicyClient:
    """Synchronous WebSocket + MsgPack client usable by both station_deploy_6214 and closed-loop eval."""

    def __init__(self, url: str, timeout_s: float = 2.0) -> None:
        self.url = url
        self.timeout_s = float(timeout_s)
        self._ws: Any = None
        self.handshake_info: dict[str, Any] = {}

    def connect(
        self, *, validate_6214: bool = True, expected_hz: int = EXPECTED_CONTROL_HZ
    ) -> dict[str, Any]:
        from websockets.sync.client import connect as ws_connect

        self._ws = ws_connect(
            self.url,
            open_timeout=self.timeout_s,
            close_timeout=self.timeout_s,
            max_size=16 * 1024 * 1024,
        )
        resp = self._rpc({"type": "handshake"})
        if validate_6214:
            validate_server_handshake(resp, expected_control_hz=expected_hz)
        self.handshake_info = resp
        return resp

    def close(self) -> None:
        if self._ws is not None:
            try:
                self._rpc({"type": "stop"})
            except Exception:
                pass
            try:
                self._ws.close()
            finally:
                self._ws = None

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._ws is not None, "Client not connected"
        self._ws.send(msgpack.packb(payload, use_bin_type=True))
        raw = self._ws.recv(timeout=self.timeout_s)
        return msgpack.unpackb(raw, raw=False)

    def reset(
        self, episode_id: str, task_prompt: str = DEFAULT_TASK_PROMPT
    ) -> dict[str, Any]:
        return self._rpc(
            {"type": "reset", "episode_id": episode_id, "task_prompt": task_prompt}
        )

    def infer(
        self,
        *,
        step: int,
        timestamp_s: float,
        state_56: np.ndarray,
        images_rgb: dict[str, np.ndarray],
        task_prompt: str = DEFAULT_TASK_PROMPT,
        jpeg_quality: int = 90,
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        t0 = time.perf_counter()
        resp = self._rpc(
            {
                "type": "infer",
                "step": int(step),
                "timestamp_s": float(timestamp_s),
                "state": np.asarray(state_56, dtype=np.float32).tobytes(),
                "images": encode_images_jpeg(images_rgb, quality=jpeg_quality),
                "image_encoding": "jpeg",
                "task_prompt": task_prompt,
            }
        )
        rtt_ms = (time.perf_counter() - t0) * 1e3
        if not resp.get("ok"):
            raise RuntimeError(f"Server infer error: {resp}")
        chunk = np.asarray(resp["action_chunk"], dtype=np.float32)
        return chunk, rtt_ms, resp


@dataclass
class MockStationIO:
    """Offline mock 6214 station interface for zero-hardware E2E testing."""

    inject_force_n: float = 0.0
    inject_step: int = -1
    q_current: np.ndarray = field(
        default_factory=lambda: np.zeros(14, dtype=np.float32)
    )
    grip_current: np.ndarray = field(
        default_factory=lambda: np.array([0.8, 0.8], dtype=np.float32)
    )
    published_cmds: list[np.ndarray] = field(default_factory=list)
    estop_active: bool = False

    def wait_ready(self, timeout_s: float = 5.0) -> dict[str, Any]:
        return {"mock": True, "topics": ["mock"]}

    def read_obs(self, step: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        state = np.zeros(EXPECTED_STATE_DIM, dtype=np.float32)
        state[:14] = self.q_current
        state[42:44] = self.grip_current
        if self.inject_step >= 0 and step >= self.inject_step:
            state[44] = float(self.inject_force_n)
        rng = np.random.default_rng(step + 1)
        imgs = {
            cam: rng.integers(30, 220, size=(224, 224, 3), dtype=np.uint8)
            for cam in EXPECTED_CAMERAS
        }
        return state, imgs

    def publish_cmd(self, cmd_16: np.ndarray) -> None:
        self.published_cmds.append(cmd_16.copy())
        self.q_current = cmd_16[:14].copy()
        self.grip_current = cmd_16[14:16].copy()

    def hold_current_pose(self) -> None:
        pass

    def close(self) -> None:
        pass


class Ros2StationIO6214:
    """Live ROS2 Humble I/O bridge for Cruzr S2 #6214 (zero Torch, zero MuJoCo)."""

    def __init__(
        self,
        *,
        mode: str,
        guard: HardwareSafetyGuard,
        stereo_calib_json: Path = DEFAULT_STEREO_CALIB_JSON,
        allow_missing_cameras: bool = False,
    ) -> None:
        import rclpy
        from ecat_task_msgs.msg import GripCmd, GripStatus
        from geometry_msgs.msg import WrenchStamped
        from rclpy.node import Node
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_interface.msg import Joint, JointsControl, JointsState
        from sensor_msgs.msg import Image, JointState
        from std_msgs.msg import UInt8

        if allow_missing_cameras and mode != "shadow":
            raise ValueError(
                "--allow-missing-cameras is strictly forbidden outside --mode shadow"
            )

        self.mode = mode
        self.guard = guard
        self.allow_missing_cameras = bool(allow_missing_cameras)
        self.undist = StereoLeftStationUndistorter(stereo_calib_json)
        self._Joint = Joint
        self._JointsControl = JointsControl
        self._GripCmd = GripCmd
        self._rclpy = rclpy

        if not rclpy.ok():
            rclpy.init()
        self._node = Node(f"cruzr6214_station_deploy_{mode}")
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()

        self._q20 = np.zeros(20, dtype=np.float64)
        self._dq20 = np.zeros(20, dtype=np.float64)
        self._tau20 = np.zeros(20, dtype=np.float64)
        self._ft_raw = {
            "L": np.zeros(6, dtype=np.float64),
            "R": np.zeros(6, dtype=np.float64),
        }
        self._ft_tare = {
            "L": np.zeros(6, dtype=np.float64),
            "R": np.zeros(6, dtype=np.float64),
        }
        self._grip_pos = {"L": 0.050, "R": 0.050}
        self._images: dict[str, np.ndarray] = {}
        self._rx_ts: dict[str, float] = {}
        self._rx_counts: dict[str, int] = {}
        self.estop_active = False
        self.published_cmds: list[np.ndarray] = []

        self._name_to_idx20 = {n: i for i, n in enumerate(REAL_JOINT_NAMES_20)}

        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        qos_rel = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        # Joint states: primary RDAP JointsState + live /mc/whole_joint_states fallback
        self._node.create_subscription(
            JointsState,
            "/robot/topic/rdap/mc/whole_body/state",
            self._on_wb_state,
            qos_be,
        )
        self._node.create_subscription(
            JointState, "/mc/whole_joint_states", self._on_mc_wjs, qos_be
        )

        # F/T sensors: primary RDAP + live /mc/ft_states fallback
        self._node.create_subscription(
            WrenchStamped,
            "/robot/topic/rdap/left_hand_ft",
            lambda m: self._on_ft("L", m),
            qos_be,
        )
        self._node.create_subscription(
            WrenchStamped,
            "/robot/topic/rdap/right_hand_ft",
            lambda m: self._on_ft("R", m),
            qos_be,
        )
        self._node.create_subscription(
            WrenchStamped,
            "/mc/ft_states/L_hand_ft",
            lambda m: self._on_ft("L", m),
            qos_be,
        )
        self._node.create_subscription(
            WrenchStamped,
            "/mc/ft_states/R_hand_ft",
            lambda m: self._on_ft("R", m),
            qos_be,
        )

        # EtherCAT parallel grippers
        self._node.create_subscription(
            GripStatus, "/ecat/left_grip/state", lambda m: self._on_grip("L", m), qos_be
        )
        self._node.create_subscription(
            GripStatus,
            "/ecat/right_grip/state",
            lambda m: self._on_grip("R", m),
            qos_be,
        )

        # Physical E-stop
        self._node.create_subscription(
            UInt8, "/emb/estop_key_state", self._on_estop, qos_rel
        )

        # Raw camera topics (zero H.264 decode latency)
        self._node.create_subscription(
            Image,
            "/robot/topic/rdap/stereo_left_sensor_camera",
            lambda m: self._on_img("head_cam", m),
            qos_be,
        )
        self._node.create_subscription(
            Image,
            "/robot/topic/rdap/wrist_left_color_sensor_camera",
            lambda m: self._on_img("L_wrist_cam", m),
            qos_be,
        )
        self._node.create_subscription(
            Image,
            "/robot/topic/rdap/wrist_right_color_sensor_camera",
            lambda m: self._on_img("R_wrist_cam", m),
            qos_be,
        )

        # Publishers are NEVER created in shadow mode (physically incapable of commanding actuators)
        self._pub_arm = None
        self._pub_grip_l = None
        self._pub_grip_r = None
        if mode in ("hover", "live"):
            self._pub_arm = self._node.create_publisher(
                JointsControl, "/robot/topic/rdap/mc/whole_body/cmd", qos_be
            )
            self._pub_grip_l = self._node.create_publisher(
                GripCmd, "/ecat/left_grip/cmd", qos_rel
            )
            self._pub_grip_r = self._node.create_publisher(
                GripCmd, "/ecat/right_grip/cmd", qos_rel
            )

        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()

    def _spin_loop(self) -> None:
        while not self._stop_evt.is_set() and self._rclpy.ok():
            try:
                self._rclpy.spin_once(self._node, timeout_sec=0.01)
            except Exception as exc:
                logger.warning("ROS2 spin_once error: %s", exc)
                break

    def _on_wb_state(self, msg: Any) -> None:
        with self._lock:
            for js in msg.states:
                idx = int(js.id)
                if 0 <= idx < 20:
                    self._q20[idx] = float(js.q)
                    self._dq20[idx] = float(js.dq)
                    self._tau20[idx] = float(js.tau)
            self._rx_ts["joints"] = time.monotonic()
            self._rx_counts["joints_rdap"] = self._rx_counts.get("joints_rdap", 0) + 1

    def _on_mc_wjs(self, msg: Any) -> None:
        with self._lock:
            for i, name in enumerate(msg.name):
                idx = self._name_to_idx20.get(name)
                if idx is not None:
                    if i < len(msg.position):
                        self._q20[idx] = float(msg.position[i])
                    if i < len(msg.velocity):
                        self._dq20[idx] = float(msg.velocity[i])
                    if i < len(msg.effort):
                        self._tau20[idx] = float(msg.effort[i])
            self._rx_ts["joints"] = time.monotonic()
            self._rx_counts["joints_mc"] = self._rx_counts.get("joints_mc", 0) + 1

    def _on_ft(self, side: str, msg: Any) -> None:
        w = msg.wrench
        arr = np.array(
            [w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z],
            dtype=np.float64,
        )
        with self._lock:
            self._ft_raw[side] = arr
            self._rx_ts[f"ft_{side}"] = time.monotonic()
            self._rx_counts[f"ft_{side}"] = self._rx_counts.get(f"ft_{side}", 0) + 1

    def _on_grip(self, side: str, msg: Any) -> None:
        with self._lock:
            self._grip_pos[side] = float(msg.pos)
            self._rx_ts[f"grip_{side}"] = time.monotonic()
            self._rx_counts[f"grip_{side}"] = self._rx_counts.get(f"grip_{side}", 0) + 1

    def _on_estop(self, msg: Any) -> None:
        with self._lock:
            self.estop_active = int(msg.data) != 0

    def _on_img(self, cam: str, msg: Any) -> None:
        h, w = int(msg.height), int(msg.width)
        enc = str(msg.encoding).lower()
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        if enc in ("rgb8", "bgr8") and len(buf) >= h * w * 3:
            img = buf[: h * w * 3].reshape(h, w, 3)
            rgb = img if enc == "rgb8" else img[:, :, ::-1]
        elif enc in ("rgba8", "bgra8") and len(buf) >= h * w * 4:
            img = buf[: h * w * 4].reshape(h, w, 4)
            rgb = img[:, :, :3] if enc == "rgba8" else img[:, :, 2::-1]
        else:
            return
        if cam == "head_cam":
            rgb = self.undist.process(rgb)
        rgb224 = _resize_rgb(rgb, EXPECTED_IMAGE_SIZE)
        with self._lock:
            self._images[cam] = rgb224
            self._rx_ts[cam] = time.monotonic()
            self._rx_counts[cam] = self._rx_counts.get(cam, 0) + 1

    def wait_ready(self, timeout_s: float = 5.0) -> dict[str, Any]:
        """Wait for mandatory live ROS2 streams and perform 0.5 s Probe-1 residual F/T tare."""
        required = ["joints", "ft_L", "ft_R", "grip_L", "grip_R"]
        if not self.allow_missing_cameras:
            required.extend(EXPECTED_CAMERAS)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            with self._lock:
                missing = [k for k in required if k not in self._rx_ts]
            if not missing:
                break
            time.sleep(0.05)
        with self._lock:
            missing = [k for k in required if k not in self._rx_ts]
            counts = dict(self._rx_counts)
        if missing:
            raise TimeoutError(
                f"Timed out waiting for 6214 ROS2 topics: missing={missing}, received={counts}"
            )

        # 0.5 s free-air residual tare on top of Probe-1 affine gravity stripping
        samples = {"L": [], "R": []}
        t_tare0 = time.monotonic()
        while time.monotonic() - t_tare0 < 0.5:
            with self._lock:
                q20 = self._q20.copy()
                for s in ("L", "R"):
                    samples[s].append(
                        self.guard.strip_gravity_wrench(s, self._ft_raw[s], q20)
                    )
            time.sleep(0.02)
        with self._lock:
            for s in ("L", "R"):
                self._ft_tare[s] = (
                    np.mean(samples[s], axis=0) if samples[s] else np.zeros(6)
                )
            counts = dict(self._rx_counts)
        return {
            "ros2_ready": True,
            "rx_counts": counts,
            "ft_tare_L_N": [round(float(x), 3) for x in self._ft_tare["L"][:3]],
            "ft_tare_R_N": [round(float(x), 3) for x in self._ft_tare["R"][:3]],
        }

    def read_obs(self, step: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        with self._lock:
            q20 = self._q20.copy()
            dq20 = self._dq20.copy()
            tau20 = self._tau20.copy()
            gl = float(np.clip(self._grip_pos["L"] / 0.050, 0.0, 1.0))
            gr = float(np.clip(self._grip_pos["R"] / 0.050, 0.0, 1.0))
            ft_l = (
                self.guard.strip_gravity_wrench("L", self._ft_raw["L"], q20)
                - self._ft_tare["L"]
            )
            ft_r = (
                self.guard.strip_gravity_wrench("R", self._ft_raw["R"], q20)
                - self._ft_tare["R"]
            )
            imgs: dict[str, np.ndarray] = {}
            for cam in EXPECTED_CAMERAS:
                if cam in self._images:
                    imgs[cam] = self._images[cam].copy()
                elif self.allow_missing_cameras:
                    imgs[cam] = np.zeros(
                        (EXPECTED_IMAGE_SIZE[1], EXPECTED_IMAGE_SIZE[0], 3),
                        dtype=np.uint8,
                    )
                else:
                    raise RuntimeError(
                        f"Camera stream '{cam}' unavailable in {self.mode} mode"
                    )

        arm_idx = list(ARM_IDS_14)
        state = np.concatenate(
            [
                q20[arm_idx],
                dq20[arm_idx],
                tau20[arm_idx],
                np.array([gl, gr]),
                ft_l,
                ft_r,
            ],
            axis=0,
        ).astype(np.float32)
        return state, imgs

    def publish_cmd(self, cmd_16: np.ndarray) -> None:
        if (
            self._pub_arm is None
            or self._pub_grip_l is None
            or self._pub_grip_r is None
        ):
            return
        now = self._node.get_clock().now().to_msg()
        msg = self._JointsControl()
        msg.header.stamp = now
        cmds = []
        for k, jid in enumerate(ARM_IDS_14):
            j = self._Joint()
            j.id = int(jid)
            j.q = float(cmd_16[k])
            j.dq = 0.0
            j.tau = 0.0
            j.kp = float(PHASE4_ARM_KP_14[k])
            j.kd = float(PHASE4_ARM_KD_14[k])
            cmds.append(j)
        msg.cmds = cmds
        self._pub_arm.publish(msg)

        for pub, open_frac in (
            (self._pub_grip_l, float(cmd_16[14])),
            (self._pub_grip_r, float(cmd_16[15])),
        ):
            gmsg = self._GripCmd()
            gmsg.init = 0
            gmsg.mode = 0
            gmsg.stop = 0
            gmsg.reset = 0
            gmsg.homing = 0
            gmsg.pos = float(np.clip(open_frac, 0.0, 1.0) * 0.050)
            gmsg.vel = 0.1
            gmsg.force = 90.0
            gmsg.cur = 0.0
            pub.publish(gmsg)
        self.published_cmds.append(cmd_16.copy())

    def hold_current_pose(self) -> None:
        """Send bounded hold command at current actual joint angles before exiting (never drop torque)."""
        if self._pub_arm is None:
            return
        st, _ = self.read_obs(0)
        hold_16 = np.concatenate([st[:14], st[42:44]]).astype(np.float32)
        for _ in range(5):
            self.publish_cmd(hold_16)
            time.sleep(0.04)

    def close(self) -> None:
        self._stop_evt.set()
        if self._spin_thread.is_alive():
            self._spin_thread.join(timeout=1.0)
        self._node.destroy_node()


def run_station_episode(
    *,
    server_url: str,
    mode: str,
    out_dir: Path,
    episode_id: str,
    max_steps: int = 100,
    replan_interval: int = 5,
    mock_ros: bool = False,
    allow_missing_cameras: bool = False,
    stereo_calib_json: Path = DEFAULT_STEREO_CALIB_JSON,
    inject_force_n: float = 0.0,
    inject_step: int = -1,
    realtime: bool = False,
    task_prompt: str = DEFAULT_TASK_PROMPT,
) -> dict[str, Any]:
    """Run one guarded 25 Hz episode against the remote policy server and save structured logs."""
    client = MsgPackPolicyClient(server_url)
    hs = client.connect(validate_6214=True, expected_hz=EXPECTED_CONTROL_HZ)
    guard = HardwareSafetyGuard(mode=mode)
    guard.reset()

    if mock_ros:
        io: Any = MockStationIO(inject_force_n=inject_force_n, inject_step=inject_step)
    else:
        io = Ros2StationIO6214(
            mode=mode,
            guard=guard,
            stereo_calib_json=stereo_calib_json,
            allow_missing_cameras=allow_missing_cameras,
        )

    stop_requested = threading.Event()

    def _on_signal(signum: int, _frame: Any) -> None:
        logger.warning(
            "Signal %d received; holding current pose and exiting cleanly.", signum
        )
        stop_requested.set()

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)

    rtts_ms: list[float] = []
    states_log: list[np.ndarray] = []
    raw_actions_log: list[np.ndarray] = []
    cmds_log: list[np.ndarray] = []
    ts_log: list[float] = []
    safety_trips: list[dict[str, Any]] = []
    io_ready_info: dict[str, Any] = {}

    try:
        io_ready_info = io.wait_ready(timeout_s=5.0)
        client.reset(episode_id, task_prompt)
        dt = 1.0 / float(EXPECTED_CONTROL_HZ)
        init_state, _ = io.read_obs(0)
        prev_cmd = np.concatenate([init_state[:14], init_state[42:44]]).astype(
            np.float32
        )

        chunk: np.ndarray | None = None
        chunk_cursor = 0

        for step in range(int(max_steps)):
            if stop_requested.is_set():
                break
            t_loop0 = time.perf_counter()
            state, imgs = io.read_obs(step)
            t_s = float(step * dt)

            rtt_ms = 0.0
            timed_out = False
            if chunk is None or chunk_cursor >= min(replan_interval, len(chunk)):
                try:
                    chunk, rtt_ms, _ = client.infer(
                        step=step,
                        timestamp_s=t_s,
                        state_56=state,
                        images_rgb=imgs,
                        task_prompt=task_prompt,
                    )
                    rtts_ms.append(rtt_ms)
                    chunk_cursor = 0
                except Exception as exc:
                    logger.warning("Infer timeout/error at step %d: %s", step, exc)
                    timed_out = True
                    rtt_ms = guard.cfg.max_infer_rtt_ms + 1.0

            raw_act = (
                chunk[chunk_cursor] if (chunk is not None and not timed_out) else None
            )
            chunk_cursor += 1

            res = guard.check_and_filter(
                state_56=state,
                raw_action_16=raw_act,
                prev_cmd_16=prev_cmd,
                dt_s=dt,
                infer_rtt_ms=rtt_ms,
                timed_out=timed_out,
                physical_estop=bool(io.estop_active),
            )

            ts_log.append(t_s)
            states_log.append(state)
            raw_actions_log.append(
                np.asarray(raw_act, dtype=np.float32)
                if raw_act is not None
                else np.full(16, np.nan, dtype=np.float32)
            )
            cmds_log.append(res.cmd_16)

            if not res.safe:
                safety_trips.append(
                    {
                        "step": step,
                        "t_s": round(t_s, 3),
                        "reason": res.reason,
                        "ft_l_norm_n": round(res.ft_l_norm_n, 2),
                        "ft_r_norm_n": round(res.ft_r_norm_n, 2),
                        "wrist_tau_max_nm": round(res.wrist_tau_max_nm, 2),
                    }
                )
                io.hold_current_pose()
                break

            prev_cmd = res.cmd_16
            if mode in ("hover", "live"):
                io.publish_cmd(res.cmd_16)

            if realtime or not mock_ros:
                sleep_s = dt - (time.perf_counter() - t_loop0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
    finally:
        if mode in ("hover", "live"):
            try:
                io.hold_current_pose()
            except Exception:
                pass
        io.close()
        client.close()
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, prev_sigint)
            signal.signal(signal.SIGTERM, prev_sigterm)

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"{episode_id}_trace.npz"
    np.savez_compressed(
        trace_path,
        t_s=np.asarray(ts_log, dtype=np.float64),
        state_56=np.asarray(states_log, dtype=np.float32),
        raw_action_16=np.asarray(raw_actions_log, dtype=np.float32),
        cmd_sent_16=np.asarray(cmds_log, dtype=np.float32),
    )

    record = {
        "episode_id": episode_id,
        "mode": mode,
        "mock_ros": bool(mock_ros),
        "server_url": server_url,
        "contract_version": hs["contract_version"],
        "control_hz": hs["control_hz"],
        "backend": hs["backend"],
        "weights_sha256": hs["weights_sha256"],
        "inference_sha256": hs["inference_sha256"],
        "io_ready": io_ready_info,
        "steps_executed": len(ts_log),
        "motors_commanded": len(io.published_cmds),
        "safety_trips": safety_trips,
        "soft_stopped": bool(safety_trips),
        "rtt_ms_p50": round(float(np.median(rtts_ms)), 2) if rtts_ms else 0.0,
        "rtt_ms_p95": round(float(np.percentile(rtts_ms, 95)), 2) if rtts_ms else 0.0,
        "trace_npz": str(trace_path),
    }
    rec_path = out_dir / f"{episode_id}_deploy_record.json"
    rec_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="Zero-Torch 6214 station deploy client (ROS2 + mock)."
    )
    parser.add_argument("--server-url", type=str, default="ws://127.0.0.1:8765")
    parser.add_argument("--mode", choices=["shadow", "hover", "live"], default="shadow")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--episode-id", type=str, default="ep_station_000")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--replan-interval", type=int, default=5)
    parser.add_argument("--mock-ros", action="store_true")
    parser.add_argument(
        "--allow-missing-cameras", action="store_true", help="Shadow-mode only fallback"
    )
    parser.add_argument(
        "--stereo-calib-json", type=Path, default=DEFAULT_STEREO_CALIB_JSON
    )
    parser.add_argument("--inject-force-n", type=float, default=0.0)
    parser.add_argument("--inject-step", type=int, default=-1)
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()

    rec = run_station_episode(
        server_url=args.server_url,
        mode=args.mode,
        out_dir=args.out_dir,
        episode_id=args.episode_id,
        max_steps=args.max_steps,
        replan_interval=args.replan_interval,
        mock_ros=args.mock_ros,
        allow_missing_cameras=args.allow_missing_cameras,
        stereo_calib_json=args.stereo_calib_json,
        inject_force_n=args.inject_force_n,
        inject_step=args.inject_step,
        realtime=args.realtime,
    )
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
