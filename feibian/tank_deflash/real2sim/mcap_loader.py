# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python loader for Cruzr S2 #6214 raw MCAP recordings and stereo calibration."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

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

DEFAULT_STEREO_CALIB_PATH = (
    Path(__file__).resolve().parent / "calib" / "stereo_params.json"
)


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


@dataclass(frozen=True)
class StereoLeftUndistorter:
    """Undistorts raw 1280x720 stereo_left frames using real 6214 calibration + fixed ROI crop."""

    k_raw: np.ndarray
    dist: np.ndarray
    k_new: np.ndarray
    map1: np.ndarray
    map2: np.ndarray
    roi_xyxy: tuple[int, int, int, int]  # (x0, y0, x1, y1) on undistorted 1280x720
    raw_size: tuple[int, int] = (1280, 720)

    @classmethod
    def from_json(
        cls,
        calib_path: Path = DEFAULT_STEREO_CALIB_PATH,
        top_crop_frac: float = 0.28,
        side_crop_frac: float = 0.298,
        alpha: float = 0.0,
        cam_key: str = "camL",
        isotropic: bool = True,
    ) -> "StereoLeftUndistorter":
        """Build undistorter for 6214 stereo_left_h264 from calibrated stereo_params.json."""
        data = json.loads(Path(calib_path).read_text(encoding="utf-8"))
        c = data[cam_key]
        k_raw = np.array(
            [[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist = np.array(c["distortion_coeffs"][:8], dtype=np.float64)
        w, h = 1280, 720
        import cv2

        if isotropic:
            # Square-pixel centered pinhole (0.00% black border at fy=428.45) matching MuJoCo camera geometry
            f_iso = float(c["fy"])
            k_new = np.array(
                [[f_iso, 0.0, 0.5 * w], [0.0, f_iso, 0.5 * h], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        else:
            k_new, _ = cv2.getOptimalNewCameraMatrix(k_raw, dist, (w, h), alpha, (w, h))
        map1, map2 = cv2.initUndistortRectifyMap(
            k_raw, dist, None, k_new, (w, h), cv2.CV_16SC2
        )
        x0 = int(round(w * side_crop_frac))
        x1 = int(round(w * (1.0 - side_crop_frac)))
        y0 = int(round(h * top_crop_frac))
        y1 = h
        return cls(
            k_raw=k_raw,
            dist=dist,
            k_new=k_new,
            map1=map1,
            map2=map2,
            roi_xyxy=(x0, y0, x1, y1),
            raw_size=(w, h),
        )

    @property
    def cropped_size(self) -> tuple[int, int]:
        x0, y0, x1, y1 = self.roi_xyxy
        return (x1 - x0, y1 - y0)

    @property
    def cropped_fovy_deg(self) -> float:
        """Exact vertical FOV (deg) of the cropped undistorted stereo_left pinhole camera."""
        _, y0, _, y1 = self.roi_xyxy
        h_crop = float(y1 - y0)
        fy = float(self.k_new[1, 1])
        return math.degrees(2.0 * math.atan(0.5 * h_crop / fy))

    @property
    def full_fovy_deg(self) -> float:
        fy = float(self.k_new[1, 1])
        return math.degrees(2.0 * math.atan(0.5 * self.raw_size[1] / fy))

    def undistort(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        return cv2.remap(rgb, self.map1, self.map2, interpolation=cv2.INTER_LINEAR)

    def crop_rendered(self, full_rgb: np.ndarray) -> np.ndarray:
        """Apply the exact same proportional ROI crop to a full-frame (16:9) rendered image."""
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
        x0, y0, x1, y1 = self.roi_xyxy
        return undist[y0:y1, x0:x1]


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


def load_real_episode(
    path: Path | str,
    load_video_bytes: bool = False,
    *,
    expected_mit_gains: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
) -> RealEpisode:
    """Load one 6214 MCAP episode cleanly with zero ROS 2 dependencies."""
    p = Path(path)
    st_t, st_q, st_dq, st_tau = [], [], [], []
    cm_t, cm_q, cm_dq, cm_tau = [], [], [], []
    kp_vec = np.zeros(14, dtype=np.float64)
    kd_vec = np.zeros(14, dtype=np.float64)
    got_gains = False

    ft_t_l, ft_w_l, ft_t_r, ft_w_r = [], [], [], []
    gs_t_l, gs_p_l, gs_t_r, gs_p_r = [], [], [], []
    gc_t_l, gc_p_l, gc_t_r, gc_p_r = [], [], [], []
    cam_t: dict[str, list[float]] = {k: [] for k in CAM_TOPICS}
    cam_lt: dict[str, list[float]] = {k: [] for k in CAM_TOPICS}
    cam_bytes: dict[str, list[bytes]] | None = (
        {k: [] for k in CAM_TOPICS} if load_video_bytes else None
    )

    topic_to_cam = {v: k for k, v in CAM_TOPICS.items()}
    arm_id_to_col = {jid: i for i, jid in enumerate(ARM_IDS)}

    from mcap.reader import make_reader

    with open(p, "rb") as f:
        reader = make_reader(f)
        for _, channel, message in reader.iter_messages():
            t = channel.topic
            pl = memoryview(message.data)
            lt = message.log_time * 1e-9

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
                            expected = (expected_mit_gains[0][col], expected_mit_gains[1][col])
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
                ht, pos, _, _, _ = decode_grip_status(pl)
                gs_t_l.append(ht)
                gs_p_l.append(pos)

            elif t == "/ecat/right_grip/state":
                ht, pos, _, _, _ = decode_grip_status(pl)
                gs_t_r.append(ht)
                gs_p_r.append(pos)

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

    t0 = float(st_t[0])
    dur = float(st_t[-1] - t0)
    return RealEpisode(
        name=p.stem,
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
    )
