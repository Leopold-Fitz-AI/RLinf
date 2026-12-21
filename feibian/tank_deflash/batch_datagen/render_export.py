# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stage-2 multi-process shared-scene rendering, coherent PBR/imaging DR, and O(1) RAM LeRobot v2.1 streaming export."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import multiprocessing as mp
import os
import resource
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import h5py
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image

from .config import (
    SKILL_TASK_PROMPTS,
    BatchGenConfig,
    SkillKind,
    StationKind,
    VisualDRSpec,
    VlaContractConfig,
    load_calibration_bundle,
    resolve_station_spec,
)

try:
    from rlinf.utils.logging import get_logger as _get_rlinf_logger

    _LOGGER = _get_rlinf_logger()
except Exception:
    _LOGGER = logging.getLogger("batch_datagen.render_export")

try:
    import pyarrow as _pa
    import pyarrow.parquet as _pq

    HAS_PYARROW = True
except ImportError:
    _pa = None
    _pq = None
    HAS_PYARROW = False


STATE_NAMES_56: list[str] = (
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

STATE_NAMES_28: list[str] = (
    [f"q_L_{i}" for i in range(7)]
    + [f"q_R_{i}" for i in range(7)]
    + ["grip_pos_L", "grip_pos_R"]
    + [f"ft_L_{a}" for a in ("fx", "fy", "fz", "tx", "ty", "tz")]
    + [f"ft_R_{a}" for a in ("fx", "fy", "fz", "tx", "ty", "tz")]
)

ACTION_NAMES_16: list[str] = (
    [f"q_cmd_L_{i}" for i in range(7)]
    + [f"q_cmd_R_{i}" for i in range(7)]
    + ["grip_cmd_L", "grip_cmd_R"]
)


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via sibling temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write formatted JSON."""
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _euler_xyz_to_quat(rx: float, ry: float, rz: float) -> np.ndarray:
    """Convert intrinsic XYZ Euler angles (rad) to MuJoCo [w, x, y, z] unit quaternion."""
    cx, sx = math.cos(0.5 * rx), math.sin(0.5 * rx)
    cy, sy = math.cos(0.5 * ry), math.sin(0.5 * ry)
    cz, sz = math.cos(0.5 * rz), math.sin(0.5 * rz)
    q = np.array(
        [
            cx * cy * cz - sx * sy * sz,
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
        ],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(q))
    return (
        q / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )


def _peak_rss_mb() -> float:
    """Return current process peak resident set size in MiB."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


# Calibrated Filament PBR baseline intensities (lux for directional, candela/lm for spot)
# for XML scene lights that omit ``intensity`` (which MuJoCo 4.1 Filament loads as 0.0).
DEFAULT_FILAMENT_LIGHT_INTENSITIES: dict[str, float] = {
    "overhead_key": 22000.0,
    "chute_glare_bay": 60000.0,
    "overhead_fill": 10000.0,
}


def calibrated_filament_light_intensity(model: mujoco.MjModel, light_id: int) -> float:
    """Return a calibrated non-zero Filament intensity for a scene light when XML omitted it."""
    if hasattr(model, "light_intensity"):
        base_i = float(model.light_intensity[light_id])
        if base_i > 0.0:
            return base_i
    if hasattr(model, "light_type") and int(model.light_type[light_id]) == int(
        mujoco.mjtLightType.mjLIGHT_IMAGE
    ):
        return 0.0
    name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_LIGHT, light_id) or "").lower()
    if name in DEFAULT_FILAMENT_LIGHT_INTENSITIES:
        return DEFAULT_FILAMENT_LIGHT_INTENSITIES[name]
    if hasattr(model, "light_type") and int(model.light_type[light_id]) == int(
        mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    ):
        return 15000.0
    return 40000.0


def init_calibrated_filament_lights(model: mujoco.MjModel) -> dict[int, float]:
    """Initialize zero-intensity non-IBL scene lights to calibrated Filament baselines in-place."""
    backup: dict[int, float] = {}
    if not hasattr(model, "light_intensity"):
        return backup
    for lid in range(model.nlight):
        orig = float(model.light_intensity[lid])
        if orig <= 0.0:
            cal = calibrated_filament_light_intensity(model, lid)
            if cal > 0.0:
                backup[lid] = orig
                model.light_intensity[lid] = cal
    return backup


def _material_tex_id(model: mujoco.MjModel, mat_id: int, role: int) -> int:
    """Safely look up texture ID for ``(mat_id, role)`` across MuJoCo versions."""
    mat_texid = model.mat_texid
    if mat_texid.ndim == 2:
        if 0 <= role < mat_texid.shape[1]:
            return int(mat_texid[mat_id, role])
        return -1
    if role == int(mujoco.mjtTextureRole.mjTEXROLE_RGB):
        return int(mat_texid[mat_id])
    return -1


def _material_roughness_texture_mean(
    model: mujoco.MjModel, mat_id: int
) -> float | None:
    """Return mean value in ``[0, 1]`` of a material's roughness texture layer, or None if untextured."""
    tex_id = _material_tex_id(
        model, mat_id, int(mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS)
    )
    if tex_id < 0:
        return None
    adr = int(model.tex_adr[tex_id])
    w = int(model.tex_width[tex_id])
    h = int(model.tex_height[tex_id])
    nc = int(model.tex_nchannel[tex_id])
    n_bytes = w * h * nc
    if n_bytes <= 0 or adr + n_bytes > len(model.tex_data):
        return None
    arr = model.tex_data[adr : adr + n_bytes].reshape(h, w, nc)
    return float(arr[:, :, 0].mean()) / 255.0


def assign_parent_splits(
    parent_ids: list[int | str],
    val_fraction: float = 0.15,
    seed: int = 20261216,
) -> dict[int | str, str]:
    """Deterministically assign parent episode IDs to 'train' or 'val' with zero DR leakage.

    All DR copies and post-grasp branches sharing a ``parent_episode_id`` receive the same split.
    """
    unique_parents = sorted(
        set(parent_ids), key=lambda x: (str(type(x).__name__), str(x))
    )
    n = len(unique_parents)
    if n == 0:
        return {}
    if n == 1 or val_fraction <= 0.0:
        return dict.fromkeys(unique_parents, "train")
    if val_fraction >= 1.0:
        return dict.fromkeys(unique_parents, "val")

    scored = []
    for p in unique_parents:
        h = hashlib.sha256(f"{seed}:{p}".encode("utf-8")).digest()
        score = int.from_bytes(h[:8], "big") / float(1 << 64)
        scored.append((score, p))
    scored.sort(key=lambda item: item[0])

    n_val = int(round(n * float(val_fraction)))
    n_val = max(1, min(n - 1, n_val))
    val_set = {p for _, p in scored[:n_val]}
    return {p: ("val" if p in val_set else "train") for p in unique_parents}


def apply_calibrated_cameras(
    model: mujoco.MjModel,
    calib: dict[str, Any] | None,
) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
    """Apply calibrated uncropped head_cam and D405 wrist camera extrinsics/FOV to MjModel.

    Uses full uncropped ``head_cam_opt`` (not pre-cropped FOV) because ``SharedSceneRenderer``
    explicitly applies the calibrated ``stereo_top_crop_frac`` and ``stereo_side_crop_frac`` crop before resizing.
    """
    backup: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    if not calib:
        return backup

    def _apply_cam(
        cam_name: str,
        fovy_deg: float | None,
        pos_delta_m: list[float] | tuple[float, ...] | None,
        rpy_delta_deg: list[float] | tuple[float, ...] | None,
    ) -> None:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cid < 0:
            return
        backup[cid] = (
            model.cam_pos[cid].copy(),
            model.cam_quat[cid].copy(),
            float(model.cam_fovy[cid]),
        )
        if fovy_deg is not None and fovy_deg > 1.0:
            model.cam_fovy[cid] = float(fovy_deg)
        if pos_delta_m is not None:
            model.cam_pos[cid] = model.cam_pos[cid] + np.asarray(
                pos_delta_m, dtype=np.float64
            )
        if rpy_delta_deg is not None and any(
            abs(float(v)) > 1e-9 for v in rpy_delta_deg
        ):
            rx, ry, rz = np.deg2rad([float(v) for v in rpy_delta_deg])
            dq = _euler_xyz_to_quat(float(rx), float(ry), float(rz))
            q_out = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(q_out, model.cam_quat[cid], dq)
            model.cam_quat[cid] = q_out

    hc_opt = calib.get("head_cam_opt", {})
    if hc_opt:
        _apply_cam(
            "head_cam",
            hc_opt.get("fovy"),
            hc_opt.get("pos_delta_m", [0.0, 0.0, 0.0]),
            hc_opt.get("rpy_delta_deg", [0.0, 0.0, 0.0]),
        )

    vc = calib.get("visual_closure", {})
    wrist_map = vc.get("wrist_cams", {})
    wrist_opt = calib.get("wrist_cam_opt", {})
    default_d405_fovy = float(calib.get("wrist_cam_d405_fovy_deg", 58.0))
    for wcam in ("L_wrist_cam", "R_wrist_cam"):
        wcfg = wrist_map.get(wcam) or wrist_opt.get(wcam) or {}
        fovy = wcfg.get("fovy_deg", wcfg.get("fovy", default_d405_fovy))
        pos_m = wcfg.get("pos_delta_m")
        if pos_m is None and "pos_delta_mm" in wcfg:
            pos_m = [float(v) * 1e-3 for v in wcfg["pos_delta_mm"]]
        _apply_cam(wcam, fovy, pos_m, wcfg.get("rpy_delta_deg"))

    return backup


def restore_cameras(
    model: mujoco.MjModel,
    backup: dict[int, tuple[np.ndarray, np.ndarray, float]],
) -> None:
    """Restore original MjModel camera extrinsics and FOV."""
    for cid, (pos, quat, fovy) in backup.items():
        model.cam_pos[cid] = pos
        model.cam_quat[cid] = quat
        model.cam_fovy[cid] = fovy


def set_c2b_wrist_bracket_variant(
    model: mujoco.MjModel,
    variant: str = "pacf",
) -> None:
    """Switch C2b wrist camera bracket mesh/material between ``pacf`` and ``al6061``."""
    v = variant.strip().lower()
    if v in ("pacf", "c2b_pacf", "c2b_pacf_3dprint"):
        mesh_name, mat_name = "lg_cam_bracket_c2b_pacf", "lg_pacf_mat"
    elif v in ("al6061", "c2b_al6061", "c2b_al6061_cnc"):
        mesh_name, mat_name = "lg_cam_bracket_c2b_al6061", "lg_flange_mat"
    else:
        raise ValueError(
            f"Expected C2b bracket variant 'pacf' or 'al6061', got {variant!r}"
        )
    mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, mesh_name)
    mat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_name)
    if mesh_id < 0:
        raise ValueError(f"Mesh {mesh_name!r} not found in MjModel")
    for side in ("L", "R"):
        vis_gid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_lg_cam_bracket_c2b_vis"
        )
        if vis_gid >= 0:
            model.geom_dataid[vis_gid] = mesh_id
            if mat_id >= 0:
                model.geom_matid[vis_gid] = mat_id
        col_gid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_base_cam_bracket_col"
        )
        if col_gid >= 0 and model.geom_type[col_gid] == mujoco.mjtGeom.mjGEOM_MESH:
            model.geom_dataid[col_gid] = mesh_id


# ---------------------------------------------------------------------------
# 1. Causal Camera Delay Ring Buffer
# ---------------------------------------------------------------------------


class CausalCameraDelayBuffer:
    """Strictly causal camera latency ring buffer matching 6214 hardware pipeline delays.

    Enforces ``capture_time_s <= arrive_time_s <= query_time_s`` so future frames are
    never leaked into policy observations.
    """

    def __init__(
        self,
        vla_contract: VlaContractConfig | None = None,
        rng: np.random.Generator | None = None,
        randomize_jitter: bool = True,
        max_history: int = 32,
    ) -> None:
        self.contract = vla_contract or VlaContractConfig()
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.randomize_jitter = bool(randomize_jitter)
        self.max_history = max(4, int(max_history))

        self.nominal_s: dict[str, float] = {
            cam: float(self.contract.camera_latency_ms.get(cam, 0.0)) * 1e-3
            for cam in self.contract.cameras
        }
        self.jitter_s: dict[str, float] = {
            cam: float(self.contract.camera_latency_jitter_ms.get(cam, 0.0)) * 1e-3
            for cam in self.contract.cameras
        }
        self.episode_delay_s: dict[str, float] = {}
        self._buf: dict[str, deque[tuple[float, float, np.ndarray]]] = {
            cam: deque(maxlen=self.max_history) for cam in self.contract.cameras
        }
        self._last_arrive_s: dict[str, float] = dict.fromkeys(
            self.contract.cameras, -math.inf
        )
        self.reset(self.rng)

    def reset(self, rng: np.random.Generator | None = None) -> None:
        """Clear ring buffers and resample per-episode baseline latency offsets."""
        if rng is not None:
            self.rng = rng
        for cam in self.contract.cameras:
            self._buf[cam].clear()
            self._last_arrive_s[cam] = -math.inf
            base = self.nominal_s[cam]
            if self.randomize_jitter and self.jitter_s[cam] > 0.0:
                offset = float(
                    self.rng.uniform(-self.jitter_s[cam], self.jitter_s[cam])
                )
                self.episode_delay_s[cam] = max(0.0, base + offset)
            else:
                self.episode_delay_s[cam] = max(0.0, base)

    def push(self, cam: str, capture_time_s: float, rgb: np.ndarray) -> float:
        """Push a captured frame; returns its simulated arrival timestamp."""
        if cam not in self._buf:
            raise KeyError(f"Unknown camera {cam!r}; expected one of {list(self._buf)}")
        cap_t = float(capture_time_s)
        delay = self.episode_delay_s[cam]
        if self.randomize_jitter and self.jitter_s[cam] > 0.0:
            # Small per-frame micro-jitter (25% of episode jitter) preserving monotonic arrival
            micro = float(
                self.rng.uniform(-0.25 * self.jitter_s[cam], 0.25 * self.jitter_s[cam])
            )
            delay = max(0.0, delay + micro)
        arrive_t = max(cap_t, cap_t + delay, self._last_arrive_s[cam])
        frame = np.asarray(rgb, dtype=np.uint8)
        q = self._buf[cam]
        if not q:
            # Seed t0 pre-buffer frame so querying at the episode's very first timestamp
            # returns the initial frame causally without requiring lookahead.
            q.append((cap_t - 1.0, cap_t, frame))
        q.append((arrive_t, cap_t, frame))
        self._last_arrive_s[cam] = arrive_t
        return arrive_t

    def get_latest_with_meta(
        self, cam: str, query_time_s: float
    ) -> tuple[np.ndarray, float]:
        """Return (latest_available_frame, capture_time_s) strictly respecting causality."""
        if cam not in self._buf:
            raise KeyError(f"Unknown camera {cam!r}; expected one of {list(self._buf)}")
        q = self._buf[cam]
        if not q:
            raise RuntimeError(
                f"CausalCameraDelayBuffer[{cam}] is empty at t={query_time_s:.4f}s"
            )
        qt = float(query_time_s) + 1e-9
        chosen_img: np.ndarray | None = None
        chosen_cap = -math.inf
        for arrive_t, cap_t, img in q:
            if arrive_t <= qt and cap_t <= qt:
                chosen_img = img
                chosen_cap = cap_t
        if chosen_img is None:
            raise RuntimeError(
                f"CausalCameraDelayBuffer[{cam}] has no causal frame available at t={query_time_s:.4f}s "
                f"(earliest capture={q[0][1]:.4f}s, arrival={q[0][0]:.4f}s)"
            )
        return chosen_img, chosen_cap

    def get_latest(self, cam: str, query_time_s: float) -> np.ndarray:
        """Return the latest frame that arrived by ``query_time_s`` without leaking future frames."""
        img, _ = self.get_latest_with_meta(cam, query_time_s)
        return img


# ---------------------------------------------------------------------------
# 2. Temporally Coherent PBR & Imaging Visual Domain Randomization
# ---------------------------------------------------------------------------


@dataclass
class VisualDRSample:
    """Episode-level temporally coherent PBR and imaging DR realization."""

    dr_copy_idx: int
    is_clean: bool
    seed: int
    ibl_intensity_scale: float = 1.0
    headlight_intensity: float = 0.0
    light_diffuse_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    light_ambient_delta: float = 0.0
    light_pos_jitter_m: list[list[float]] = field(default_factory=list)
    light_dir_jitter: list[list[float]] = field(default_factory=list)
    table_roughness: float = 0.35
    table_specular: float = 0.55
    table_shininess: float = 0.55
    table_albedo_scale: float = 1.0
    tank_albedo_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    tank_roughness: float = 0.50
    flash_albedo_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    flash_roughness: float = 0.52
    camera_pos_deltas_m: dict[str, tuple[float, float, float]] = field(
        default_factory=dict
    )
    camera_rot_deltas_deg: dict[str, tuple[float, float, float]] = field(
        default_factory=dict
    )
    exposure_gain: float = 1.0
    gamma: float = 1.0
    rgb_gain: tuple[float, float, float] = (1.0, 1.0, 1.0)
    sensor_noise_std: float = 0.0
    glare_enabled: bool = False
    glare_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    wrist_distractor_enabled: bool = False
    wrist_distractor_params: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CoherentVisualDR:
    """Applies and restores temporally coherent PBR model DR and post-render imaging DR.

    Samples all lighting, material, camera-pose, specular-glare, and wrist-distractor
    parameters ONCE per episode so frames never strobe, while guaranteeing exact restoration
    of ``MjModel`` state between episodes.
    """

    def __init__(
        self,
        spec: VisualDRSpec | None = None,
        cameras: tuple[str, ...] = ("head_cam", "L_wrist_cam", "R_wrist_cam"),
        factory_priors: dict[str, Any] | None = None,
    ) -> None:
        self.spec = spec or VisualDRSpec()
        self.cameras = tuple(cameras)
        self.factory_priors = factory_priors or {}
        self._baseline: dict[str, np.ndarray] | None = None
        self._table_mat_ids: list[int] = []
        self._tank_mat_ids: list[int] = []
        self._flash_mat_ids: list[int] = []
        self._flash_flex_ids: list[int] = []
        self._mat_rough_tex_mean: dict[int, float | None] = {}
        self._mat_has_rgb_tex: dict[int, bool] = {}
        self._calibrated_light_intensity: np.ndarray | None = None
        self._cam_ids: dict[str, int] = {}
        self._grid_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._tone_lut_cache: dict[
            tuple[float, tuple[float, float, float], float],
            tuple[np.ndarray, np.ndarray, np.ndarray],
        ] = {}

    def _capture_baseline(self, model: mujoco.MjModel) -> None:
        if self._baseline is not None:
            return
        self._baseline = {
            "mat_rgba": model.mat_rgba.copy(),
            "mat_specular": model.mat_specular.copy(),
            "mat_shininess": model.mat_shininess.copy(),
            "light_diffuse": model.light_diffuse.copy(),
            "light_ambient": model.light_ambient.copy(),
            "light_specular": model.light_specular.copy(),
            "light_pos": model.light_pos.copy(),
            "light_dir": model.light_dir.copy(),
            "cam_pos": model.cam_pos.copy(),
            "cam_quat": model.cam_quat.copy(),
            "cam_fovy": model.cam_fovy.copy(),
        }
        if hasattr(model, "mat_roughness"):
            self._baseline["mat_roughness"] = model.mat_roughness.copy()
        if hasattr(model, "light_intensity"):
            self._baseline["light_intensity"] = model.light_intensity.copy()
            self._calibrated_light_intensity = np.array(
                [
                    calibrated_filament_light_intensity(model, lid)
                    for lid in range(model.nlight)
                ],
                dtype=np.float64,
            )
        if hasattr(model, "flex_rgba") and model.nflex > 0:
            self._baseline["flex_rgba"] = model.flex_rgba.copy()

        table_ids: set[int] = set()
        tank_ids: set[int] = set()
        flash_ids: set[int] = set()
        rgb_role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)

        for mid in range(model.nmat):
            name = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mid) or ""
            ).lower()
            if "stainless" in name or "table" in name:
                table_ids.add(mid)
            if "tank" in name:
                tank_ids.add(mid)
            if name.startswith("flash") or "clip_hdpe" in name:
                flash_ids.add(mid)
            self._mat_rough_tex_mean[mid] = _material_roughness_texture_mean(model, mid)
            self._mat_has_rgb_tex[mid] = _material_tex_id(model, mid, rgb_role) >= 0

        # Also inspect named geoms in case table_top or tank uses a non-obvious material name
        for gname, bucket in (("table_top", table_ids),):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0 and model.geom_matid[gid] >= 0:
                bucket.add(int(model.geom_matid[gid]))

        # Capture all <flexcomp> flash bodies because XML flexcomp rgba overrides mat_rgba
        flash_flex_ids: list[int] = []
        if hasattr(model, "flex_rgba") and model.nflex > 0:
            for fi in range(model.nflex):
                fname = (
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, fi) or ""
                ).lower()
                if "flash" in fname or "ear" in fname:
                    flash_flex_ids.append(fi)
            if not flash_flex_ids:
                flash_flex_ids = list(range(model.nflex))

        self._table_mat_ids = sorted(table_ids)
        self._tank_mat_ids = sorted(tank_ids)
        self._flash_mat_ids = sorted(flash_ids)
        self._flash_flex_ids = flash_flex_ids
        self._cam_ids = {
            c: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, c)
            for c in self.cameras
        }

    def sample_episode(
        self, dr_copy_idx: int, seed: int, n_lights: int = 4
    ) -> VisualDRSample:
        """Deterministically sample one episode's coherent PBR and imaging DR parameters."""
        if self.spec.clean_first_copy and dr_copy_idx == 0:
            return VisualDRSample(
                dr_copy_idx=0,
                is_clean=True,
                seed=int(seed),
                camera_pos_deltas_m=dict.fromkeys(self.cameras, (0.0, 0.0, 0.0)),
                camera_rot_deltas_deg=dict.fromkeys(self.cameras, (0.0, 0.0, 0.0)),
            )

        rng = np.random.default_rng(
            (int(seed) * 10007 + int(dr_copy_idx) * 97 + 31) & 0xFFFFFFFF
        )
        sp = self.spec

        ibl_scale = float(
            rng.uniform(sp.ibl_intensity_range[0], sp.ibl_intensity_range[1])
        )
        # Subtle warm/cool factory overhead LED temperature tint (pure chromaticity around 1.0
        # so Filament light_intensity carries irradiance scaling cleanly without double-scaling).
        temp_shift = float(rng.uniform(-0.09, 0.09))
        light_rgb = (
            float(np.clip(1.0 + temp_shift, 0.80, 1.25)),
            float(np.clip(1.0 + 0.25 * temp_shift, 0.85, 1.15)),
            float(np.clip(1.0 - temp_shift, 0.80, 1.25)),
        )
        light_pos_jitter = [
            [
                float(rng.uniform(-0.22, 0.22)),
                float(rng.uniform(-0.22, 0.22)),
                float(rng.uniform(-0.12, 0.12)),
            ]
            for _ in range(max(1, n_lights))
        ]
        light_dir_jitter = [
            [
                float(rng.uniform(-0.18, 0.18)),
                float(rng.uniform(-0.18, 0.18)),
                float(rng.uniform(-0.06, 0.06)),
            ]
            for _ in range(max(1, n_lights))
        ]

        tbl_rough = float(
            rng.uniform(sp.table_roughness_range[0], sp.table_roughness_range[1])
        )
        tbl_spec = float(
            np.clip(0.95 - 0.85 * tbl_rough + rng.uniform(-0.08, 0.08), 0.10, 0.95)
        )
        tbl_shine = float(
            np.clip(0.90 - 0.80 * tbl_rough + rng.uniform(-0.08, 0.08), 0.08, 0.92)
        )
        tbl_albedo = float(rng.uniform(0.86, 1.16))

        tk_jit = float(sp.tank_albedo_jitter)
        tank_albedo = tuple(
            float(rng.uniform(1.0 - tk_jit, 1.0 + tk_jit)) for _ in range(3)
        )
        fl_jit = float(sp.flash_albedo_jitter)
        flash_albedo = tuple(
            float(rng.uniform(1.0 - fl_jit, 1.0 + fl_jit)) for _ in range(3)
        )

        hdpe_rough_lo, hdpe_rough_hi = (
            self.factory_priors.get("factory_photometry", {})
            .get("recommended_filament_dr", {})
            .get("hdpe_roughness_range", [0.35, 0.72])
        )
        tank_rough = float(rng.uniform(hdpe_rough_lo, hdpe_rough_hi))
        flash_rough = float(rng.uniform(hdpe_rough_lo, hdpe_rough_hi))

        cam_pos_deltas: dict[str, tuple[float, float, float]] = {}
        cam_rot_deltas: dict[str, tuple[float, float, float]] = {}
        pj = float(sp.camera_pos_jitter_m)
        rj = float(sp.camera_rot_jitter_deg)
        for cam in self.cameras:
            cam_pos_deltas[cam] = (
                float(rng.uniform(-pj, pj)),
                float(rng.uniform(-pj, pj)),
                float(rng.uniform(-pj, pj)),
            )
            cam_rot_deltas[cam] = (
                float(rng.uniform(-rj, rj)),
                float(rng.uniform(-rj, rj)),
                float(rng.uniform(-rj, rj)),
            )

        exposure = float(
            rng.uniform(sp.exposure_gain_range[0], sp.exposure_gain_range[1])
        )
        gamma = float(rng.uniform(sp.gamma_range[0], sp.gamma_range[1]))
        wb = tuple(float(rng.uniform(0.95, 1.05)) for _ in range(3))
        noise_std = float(
            rng.uniform(sp.sensor_noise_std_range[0], sp.sensor_noise_std_range[1])
        )

        # Temporally coherent specular glare sampled ONCE per episode
        # Calibrated to match factory head_cam 4.55% specular saturation fraction on average.
        glare_enabled = bool(rng.random() < sp.specular_glare_prob)
        glare_params: dict[str, dict[str, Any]] = {}
        if glare_enabled:
            lo_s, hi_s = sp.specular_glare_strength_range
            # Primary overhead LED reflection on brushed stainless table in head_cam
            glare_params["head_cam"] = {
                "center_uv": [
                    float(rng.uniform(0.18, 0.82)),
                    float(rng.uniform(0.20, 0.72)),
                ],
                "radius_uv": [
                    float(rng.uniform(0.11, 0.22)),
                    float(rng.uniform(0.06, 0.14)),
                ],
                "angle_rad": float(rng.uniform(-0.45, 0.45)),
                "strength": float(rng.uniform(lo_s, hi_s)),
                "core_boost": float(rng.uniform(0.45, 0.90)),
                "tint_rgb": [
                    float(rng.uniform(0.96, 1.04)),
                    float(rng.uniform(0.97, 1.03)),
                    float(rng.uniform(0.95, 1.05)),
                ],
                "drift_amp_px": float(rng.uniform(0.4, 1.5)),
                "drift_freq_hz": float(rng.uniform(0.06, 0.18)),
                "drift_phase_rad": float(rng.uniform(0.0, 2.0 * math.pi)),
            }
            # Milder secondary reflection on wrist cameras (factory L=3.86%, R=1.39%)
            for wcam, scale in (("L_wrist_cam", 0.70), ("R_wrist_cam", 0.50)):
                if rng.random() < 0.55:
                    glare_params[wcam] = {
                        "center_uv": [
                            float(rng.uniform(0.15, 0.85)),
                            float(rng.uniform(0.15, 0.85)),
                        ],
                        "radius_uv": [
                            float(rng.uniform(0.08, 0.16)),
                            float(rng.uniform(0.06, 0.13)),
                        ],
                        "angle_rad": float(rng.uniform(-math.pi / 2.0, math.pi / 2.0)),
                        "strength": float(rng.uniform(lo_s, hi_s) * scale),
                        "core_boost": float(rng.uniform(0.25, 0.60)),
                        "tint_rgb": [1.0, 1.0, 1.0],
                        "drift_amp_px": float(rng.uniform(0.3, 1.2)),
                        "drift_freq_hz": float(rng.uniform(0.05, 0.15)),
                        "drift_phase_rad": float(rng.uniform(0.0, 2.0 * math.pi)),
                    }

        # Subtle temporally coherent wrist cable/strap distractor near frame edge
        wrist_distractor_enabled = bool(rng.random() < sp.wrist_distractor_prob)
        wrist_distractor_params: dict[str, dict[str, Any]] = {}
        if wrist_distractor_enabled:
            for wcam in ("L_wrist_cam", "R_wrist_cam"):
                if rng.random() < 0.75:
                    side_sign = -1.0 if rng.random() < 0.5 else 1.0
                    wrist_distractor_params[wcam] = {
                        "anchor_uv": [
                            float(0.08 if side_sign < 0 else 0.92)
                            + float(rng.uniform(-0.04, 0.04)),
                            float(rng.uniform(0.72, 0.95)),
                        ],
                        "angle_rad": float(rng.uniform(-0.9, 0.9)),
                        "half_width_uv": float(rng.uniform(0.022, 0.048)),
                        "length_uv": float(rng.uniform(0.18, 0.34)),
                        "color_rgb": [
                            float(rng.uniform(18.0, 48.0)),
                            float(rng.uniform(18.0, 48.0)),
                            float(rng.uniform(20.0, 54.0)),
                        ],
                        "alpha": float(rng.uniform(0.65, 0.90)),
                        "drift_amp_px": float(rng.uniform(0.2, 1.0)),
                        "drift_freq_hz": float(rng.uniform(0.08, 0.22)),
                        "drift_phase_rad": float(rng.uniform(0.0, 2.0 * math.pi)),
                    }

        return VisualDRSample(
            dr_copy_idx=int(dr_copy_idx),
            is_clean=False,
            seed=int(seed),
            ibl_intensity_scale=ibl_scale,
            light_diffuse_scale=light_rgb,
            light_ambient_delta=float(rng.uniform(-0.04, 0.06)),
            light_pos_jitter_m=light_pos_jitter,
            light_dir_jitter=light_dir_jitter,
            table_roughness=tbl_rough,
            table_specular=tbl_spec,
            table_shininess=tbl_shine,
            table_albedo_scale=tbl_albedo,
            tank_albedo_scale=tank_albedo,
            tank_roughness=tank_rough,
            flash_albedo_scale=flash_albedo,
            flash_roughness=flash_rough,
            camera_pos_deltas_m=cam_pos_deltas,
            camera_rot_deltas_deg=cam_rot_deltas,
            exposure_gain=exposure,
            gamma=gamma,
            rgb_gain=wb,
            sensor_noise_std=noise_std,
            glare_enabled=glare_enabled,
            glare_params=glare_params,
            wrist_distractor_enabled=wrist_distractor_enabled,
            wrist_distractor_params=wrist_distractor_params,
        )

    def _albedo_upper(self, mat_id: int) -> float:
        """Allow >1.0 multiplier on textured materials whose XML mat_rgba baseline is [1,1,1,1]."""
        return 2.0 if self._mat_has_rgb_tex.get(mat_id, False) else 1.0

    def _roughness_factor(
        self, mat_id: int, target_effective_roughness: float
    ) -> float:
        """Convert desired effective roughness into ``mat_roughness`` compensating texture mean.

        Filament multiplies ``mat_roughness * roughness_texture``; setting ``mat_roughness``
        directly to ``target`` doubly multiplies textured materials into mirror-like collapse.
        """
        tex_mean = self._mat_rough_tex_mean.get(mat_id)
        if tex_mean is not None and tex_mean > 1e-3:
            return float(np.clip(target_effective_roughness / tex_mean, 0.10, 3.50))
        return float(np.clip(target_effective_roughness, 0.05, 1.0))

    def _apply_calibrated_scene_light_baselines(self, model: mujoco.MjModel) -> None:
        """Populate zero-intensity XML scene lights with calibrated Filament baselines."""
        if (
            not hasattr(model, "light_intensity")
            or self._calibrated_light_intensity is None
        ):
            return
        assert self._baseline is not None
        for lid in range(model.nlight):
            if float(self._baseline["light_intensity"][lid]) <= 0.0:
                cal_i = float(self._calibrated_light_intensity[lid])
                if cal_i > 0.0:
                    model.light_intensity[lid] = cal_i

    def apply_to_model(self, model: mujoco.MjModel, sample: VisualDRSample) -> None:
        """Apply PBR material, light, IBL, and camera-extrinsic DR in-place on ``model``."""
        self._capture_baseline(model)
        self.restore(model)
        if sample.is_clean:
            self._apply_calibrated_scene_light_baselines(model)
            return
        assert self._baseline is not None

        # 1. Table material (stainless steel workbench)
        for mid in self._table_mat_ids:
            model.mat_rgba[mid, :3] = np.clip(
                self._baseline["mat_rgba"][mid, :3] * sample.table_albedo_scale,
                0.02,
                self._albedo_upper(mid),
            )
            model.mat_specular[mid] = float(sample.table_specular)
            model.mat_shininess[mid] = float(sample.table_shininess)
            if hasattr(model, "mat_roughness"):
                model.mat_roughness[mid] = self._roughness_factor(
                    mid, float(sample.table_roughness)
                )

        # 2. Tank HDPE material(s)
        tk_scale = np.asarray(sample.tank_albedo_scale, dtype=np.float32)
        for mid in self._tank_mat_ids:
            model.mat_rgba[mid, :3] = np.clip(
                self._baseline["mat_rgba"][mid, :3] * tk_scale,
                0.01,
                self._albedo_upper(mid),
            )
            if hasattr(model, "mat_roughness"):
                model.mat_roughness[mid] = self._roughness_factor(
                    mid, float(sample.tank_roughness)
                )

        # 3. Flash & clip HDPE materials + <flexcomp> flex_rgba override
        fl_scale = np.asarray(sample.flash_albedo_scale, dtype=np.float32)
        for mid in self._flash_mat_ids:
            model.mat_rgba[mid, :3] = np.clip(
                self._baseline["mat_rgba"][mid, :3] * fl_scale,
                0.01,
                self._albedo_upper(mid),
            )
            if hasattr(model, "mat_roughness"):
                model.mat_roughness[mid] = self._roughness_factor(
                    mid, float(sample.flash_roughness)
                )
        if "flex_rgba" in self._baseline and hasattr(model, "flex_rgba"):
            for fi in self._flash_flex_ids:
                model.flex_rgba[fi, :3] = np.clip(
                    self._baseline["flex_rgba"][fi, :3] * fl_scale,
                    0.01,
                    2.0,
                )

        # 4. Lights + IBL intensity (initializing zero-intensity XML scene lights cleanly)
        rgb_scale = np.asarray(sample.light_diffuse_scale, dtype=np.float32)
        img_light_type = int(mujoco.mjtLightType.mjLIGHT_IMAGE)
        dir_light_type = int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        for lid in range(model.nlight):
            is_ibl = (
                hasattr(model, "light_type")
                and int(model.light_type[lid]) == img_light_type
            )
            is_dir = (
                hasattr(model, "light_type")
                and int(model.light_type[lid]) == dir_light_type
            )
            model.light_diffuse[lid] = np.clip(
                self._baseline["light_diffuse"][lid] * rgb_scale, 0.0, 2.0
            )
            model.light_specular[lid] = np.clip(
                self._baseline["light_specular"][lid] * sample.ibl_intensity_scale,
                0.0,
                2.0,
            )
            model.light_ambient[lid] = np.clip(
                self._baseline["light_ambient"][lid] + sample.light_ambient_delta,
                0.0,
                0.6,
            )
            if (
                hasattr(model, "light_intensity")
                and self._calibrated_light_intensity is not None
            ):
                cal_i = float(self._calibrated_light_intensity[lid])
                if cal_i > 0.0:
                    model.light_intensity[lid] = cal_i * float(
                        sample.ibl_intensity_scale
                    )
            dp_light: np.ndarray | None = None
            if (
                lid < len(sample.light_pos_jitter_m)
                and np.linalg.norm(self._baseline["light_pos"][lid]) > 1e-3
            ):
                dp_light = np.asarray(sample.light_pos_jitter_m[lid], dtype=np.float64)
                model.light_pos[lid] = self._baseline["light_pos"][lid] + dp_light
            if not is_ibl:
                ddir: np.ndarray | None = None
                if lid < len(sample.light_dir_jitter):
                    ddir = np.asarray(sample.light_dir_jitter[lid], dtype=np.float64)
                elif is_dir and dp_light is not None:
                    # Directional lights in Filament use light_dir rather than light_pos;
                    # map overhead lamp lateral shift into an equivalent incident ray tilt.
                    ddir = np.array(
                        [-0.5 * dp_light[0], -0.5 * dp_light[1], 0.0], dtype=np.float64
                    )
                if ddir is not None and float(np.linalg.norm(ddir)) > 1e-9:
                    new_dir = self._baseline["light_dir"][lid] + ddir
                    nrm = float(np.linalg.norm(new_dir))
                    if nrm > 1e-6:
                        model.light_dir[lid] = new_dir / nrm

        # 5. Small camera extrinsics jitter
        for cam_name, cid in self._cam_ids.items():
            if cid < 0:
                continue
            dp = sample.camera_pos_deltas_m.get(cam_name)
            if dp is not None:
                model.cam_pos[cid] = self._baseline["cam_pos"][cid] + np.asarray(
                    dp, dtype=np.float64
                )
            dr_deg = sample.camera_rot_deltas_deg.get(cam_name)
            if dr_deg is not None and any(abs(v) > 1e-9 for v in dr_deg):
                rx, ry, rz = np.deg2rad(dr_deg)
                dq = _euler_xyz_to_quat(float(rx), float(ry), float(rz))
                q_out = np.zeros(4, dtype=np.float64)
                mujoco.mju_mulQuat(q_out, self._baseline["cam_quat"][cid], dq)
                model.cam_quat[cid] = q_out

    def restore(self, model: mujoco.MjModel) -> None:
        """Restore ``model`` materials, lights, flexcomp colors, and cameras to baseline arrays."""
        if self._baseline is None:
            return
        model.mat_rgba[:] = self._baseline["mat_rgba"]
        model.mat_specular[:] = self._baseline["mat_specular"]
        model.mat_shininess[:] = self._baseline["mat_shininess"]
        if "mat_roughness" in self._baseline and hasattr(model, "mat_roughness"):
            model.mat_roughness[:] = self._baseline["mat_roughness"]
        if "flex_rgba" in self._baseline and hasattr(model, "flex_rgba"):
            model.flex_rgba[:] = self._baseline["flex_rgba"]
        model.light_diffuse[:] = self._baseline["light_diffuse"]
        model.light_ambient[:] = self._baseline["light_ambient"]
        model.light_specular[:] = self._baseline["light_specular"]
        model.light_pos[:] = self._baseline["light_pos"]
        model.light_dir[:] = self._baseline["light_dir"]
        if "light_intensity" in self._baseline and hasattr(model, "light_intensity"):
            model.light_intensity[:] = self._baseline["light_intensity"]
        model.cam_pos[:] = self._baseline["cam_pos"]
        model.cam_quat[:] = self._baseline["cam_quat"]
        model.cam_fovy[:] = self._baseline["cam_fovy"]

    def _get_uv_grid(self, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        key = (height, width)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached
        u = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
        v = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        self._grid_cache[key] = (u, v)
        return u, v

    def _get_tone_luts(
        self, sample: VisualDRSample
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return cached per-channel 256-entry float32 LUTs for exposure, white balance, and gamma."""
        key = (
            float(sample.exposure_gain),
            tuple(float(v) for v in sample.rgb_gain),
            float(sample.gamma),
        )
        cached = self._tone_lut_cache.get(key)
        if cached is not None:
            return cached
        ramp = np.arange(256, dtype=np.float32)
        exp_gain = np.float32(sample.exposure_gain)
        use_gamma = abs(sample.gamma - 1.0) > 1e-4
        inv_gamma = np.float32(1.0 / sample.gamma) if use_gamma else np.float32(1.0)
        luts: list[np.ndarray] = []
        for ch_gain in sample.rgb_gain:
            arr = ramp * (np.float32(ch_gain) * exp_gain)
            if use_gamma:
                np.clip(arr, 0.0, 255.0, out=arr)
                arr = np.power(arr / np.float32(255.0), inv_gamma) * np.float32(255.0)
            luts.append(arr.astype(np.float32))
        res = (luts[0], luts[1], luts[2])
        if len(self._tone_lut_cache) >= 64:
            self._tone_lut_cache.clear()
        self._tone_lut_cache[key] = res
        return res

    def apply_to_image(
        self,
        cam_name: str,
        rgb: np.ndarray,
        sample: VisualDRSample,
        step_idx: int,
        time_s: float,
        frame_rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Apply temporally coherent exposure, gamma, specular glare, wrist distractor, and noise."""
        if sample.is_clean:
            return np.asarray(rgb, dtype=np.uint8)

        rgb_u8 = np.asarray(rgb, dtype=np.uint8)
        h, w = rgb_u8.shape[:2]

        # 1 & 2. Exposure + white balance + gamma via cached 256-entry per-channel float32 LUT
        lut_r, lut_g, lut_b = self._get_tone_luts(sample)
        img = np.empty((h, w, 3), dtype=np.float32)
        img[:, :, 0] = lut_r[rgb_u8[:, :, 0]]
        img[:, :, 1] = lut_g[rgb_u8[:, :, 1]]
        img[:, :, 2] = lut_b[rgb_u8[:, :, 2]]

        # 3. Temporally coherent specular glare (episode-fixed lobe + smooth <= 1.5 px drift)
        gcfg = sample.glare_params.get(cam_name) if sample.glare_enabled else None
        if gcfg is not None:
            u, v = self._get_uv_grid(h, w)
            phase = 2.0 * math.pi * float(gcfg["drift_freq_hz"]) * float(
                time_s
            ) + float(gcfg["drift_phase_rad"])
            amp_px = min(1.5, float(gcfg["drift_amp_px"]))
            du_px = amp_px * math.sin(phase)
            dv_px = amp_px * math.cos(0.73 * phase)
            cx = float(gcfg["center_uv"][0]) + du_px / max(1.0, float(w))
            cy = float(gcfg["center_uv"][1]) + dv_px / max(1.0, float(h))
            rx = max(1e-3, float(gcfg["radius_uv"][0]))
            ry = max(1e-3, float(gcfg["radius_uv"][1]))
            ang = float(gcfg["angle_rad"])
            ca, sa = math.cos(ang), math.sin(ang)
            dx = u - np.float32(cx)
            dy = v - np.float32(cy)
            xr = (ca * dx + sa * dy) / np.float32(rx)
            yr = (-sa * dx + ca * dy) / np.float32(ry)
            r2 = xr * xr + yr * yr
            lobe = np.exp(np.float32(-0.5) * r2)
            # Hot specular core produces realistic localized saturation (~4-5% area on head_cam)
            core = np.exp(np.float32(-2.2) * r2)
            tint = np.asarray(gcfg["tint_rgb"], dtype=np.float32)
            strength = np.float32(gcfg["strength"])
            core_boost = np.float32(gcfg.get("core_boost", 0.65))
            glare_add = (255.0 * (strength * lobe + strength * core_boost * core))[
                :, :, None
            ] * tint[None, None, :]
            img += glare_add

        # 4. Optional subtle temporally coherent wrist cable/strap distractor overlay
        dcfg = (
            sample.wrist_distractor_params.get(cam_name)
            if sample.wrist_distractor_enabled
            else None
        )
        if dcfg is not None:
            u, v = self._get_uv_grid(h, w)
            phase = 2.0 * math.pi * float(dcfg["drift_freq_hz"]) * float(
                time_s
            ) + float(dcfg["drift_phase_rad"])
            amp_px = min(1.0, float(dcfg["drift_amp_px"]))
            ax = float(dcfg["anchor_uv"][0]) + (amp_px * math.sin(phase)) / max(
                1.0, float(w)
            )
            ay = float(dcfg["anchor_uv"][1]) + (amp_px * math.cos(phase)) / max(
                1.0, float(h)
            )
            ang = float(dcfg["angle_rad"])
            ca, sa = math.cos(ang), math.sin(ang)
            dx = u - np.float32(ax)
            dy = v - np.float32(ay)
            along = ca * dx + sa * dy
            across = -sa * dx + ca * dy
            hw = max(1e-3, float(dcfg["half_width_uv"]))
            hl = max(1e-3, float(dcfg["length_uv"]) * 0.5)
            # Soft anti-aliased strap silhouette
            edge_w = np.clip(
                (np.float32(hw) - np.abs(across)) / np.float32(0.008), 0.0, 1.0
            )
            edge_l = np.clip(
                (np.float32(hl) - np.abs(along)) / np.float32(0.012), 0.0, 1.0
            )
            mask = (edge_w * edge_l * np.float32(dcfg["alpha"]))[:, :, None]
            strap_rgb = np.asarray(dcfg["color_rgb"], dtype=np.float32)[None, None, :]
            img = img * (1.0 - mask) + strap_rgb * mask

        # 5. Subtle Gaussian sensor noise (direct float32 generation avoids float64 temporary)
        if sample.sensor_noise_std > 1e-4:
            rng = frame_rng
            if rng is None:
                cam_code = sum(ord(ch) * (idx + 1) for idx, ch in enumerate(cam_name))
                rng = np.random.default_rng(
                    (sample.seed * 65537 + step_idx * 131 + cam_code) & 0xFFFFFFFF
                )
            img += rng.standard_normal(size=img.shape, dtype=np.float32) * np.float32(
                sample.sensor_noise_std
            )

        np.clip(img, 0.0, 255.0, out=img)
        return img.astype(np.uint8)


# ---------------------------------------------------------------------------
# 3. Shared Single-Scene-Update Multi-Camera Renderer (Filament PBR & Classic)
# ---------------------------------------------------------------------------


def _exact_vp_frac(px: int, total: int) -> float:
    """Return a fractional viewport coordinate whose ``int(frac * total)`` equals ``px`` exactly."""
    if px <= 0:
        return 0.0
    if px >= total:
        return 1.0
    return (px + 1e-4) / float(total)


class SharedSceneRenderer:
    """High-throughput shared-scene multi-camera renderer for MuJoCo 4.1 Filament and Classic GL.

    Executes kinematics + ``ModelScene.update`` ONCE per policy timestep and batches all cameras
    into a single Filament ``render(views)`` submission onto a shared atlas render target (one
    GPU sync + readback per timestep), then applies ``stereo_top_crop_frac`` and
    ``stereo_side_crop_frac`` to ``head_cam`` and resizes to ``vla_contract.image_size`` via ``PIL.Image``.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        vla_contract: VlaContractConfig | None = None,
        backend: str = "filament",
        allow_backend_fallback: bool = False,
        calib: dict[str, Any] | None = None,
        head_render_wh: tuple[int, int] = (480, 384),
        wrist_render_wh: tuple[int, int] = (320, 240),
        reflections: bool = False,
    ) -> None:
        self.model = model
        self.contract = vla_contract or VlaContractConfig()
        self.requested_backend = str(backend).lower()
        self.allow_backend_fallback = bool(allow_backend_fallback)
        self.render_backend_used: str = self.requested_backend
        self.fallback_triggered: bool = False
        # Screen-space reflections (SSR) sample across the shared multi-camera atlas,
        # bleeding wrist views into head_cam; keep disabled by default on shared atlas.
        self.reflections: bool = bool(reflections)

        self.cameras = tuple(self.contract.cameras)
        self.out_w, self.out_h = (
            int(self.contract.image_size[0]),
            int(self.contract.image_size[1]),
        )
        self.stereo_top_crop_frac = float(self.contract.stereo_top_crop_frac)
        self.stereo_bottom_crop_frac = float(self.contract.stereo_bottom_crop_frac)
        self.stereo_side_crop_frac = float(self.contract.stereo_side_crop_frac)

        vc = (calib or {}).get("visual_closure", {})
        w_wh = vc.get("wrist_cam_render_wh", list(wrist_render_wh))
        self.cam_render_wh: dict[str, tuple[int, int]] = {}
        self.cam_ids: dict[str, int] = {}
        for cam in self.cameras:
            cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
            if cid < 0:
                raise ValueError(f"Camera {cam!r} not found in MuJoCo model")
            self.cam_ids[cam] = int(cid)
            if cam == "head_cam":
                self.cam_render_wh[cam] = (
                    int(head_render_wh[0]),
                    int(head_render_wh[1]),
                )
            else:
                self.cam_render_wh[cam] = (int(w_wh[0]), int(w_wh[1]))

        self._opt = mujoco.MjvOption()
        self._opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self._opt.sitegroup[:] = [0, 0, 0, 0, 0, 0]

        # Filament state
        self._mjrf: Any = None
        self._fl_mod: Any = None
        self._model_scene_mod: Any = None
        self._fl_ctx: Any = None
        self._fl_rend: Any = None
        self._fl_ms: Any = None
        self._fl_atlas_buf: np.ndarray | None = None
        self._fl_viewports: dict[str, tuple[float, float, float, float]] = {}
        self._fl_slices: dict[str, tuple[int, int, int, int]] = {}
        self._fl_bufs: dict[str, np.ndarray] = {}
        self._fl_scns: dict[str, mujoco.MjvScene] = {}
        self._vcams: dict[str, mujoco.MjvCamera] = {}
        for cam, cid in self.cam_ids.items():
            vcam = mujoco.MjvCamera()
            vcam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            vcam.fixedcamid = cid
            self._vcams[cam] = vcam

        # Classic OpenGL state
        self._classic_renderers: dict[tuple[int, int], mujoco.Renderer] = {}

        self._init_backend()

    def _init_backend(self) -> None:
        if self.requested_backend == "filament":
            try:
                self._init_filament()
                self.render_backend_used = "filament"
                return
            except Exception as exc:
                if not self.allow_backend_fallback:
                    raise RuntimeError(
                        f"Requested render_backend='filament' failed and allow_backend_fallback=False: {exc}"
                    ) from exc
                _LOGGER.warning(
                    "Filament PBR renderer initialization failed (%s); falling back to 'classic' OpenGL "
                    "because allow_backend_fallback=True. Recorded render_backend_used='classic'.",
                    exc,
                )
                self.fallback_triggered = True
                self.render_backend_used = "classic"
                self._init_classic()
                return
        elif self.requested_backend == "classic":
            self._init_classic()
            self.render_backend_used = "classic"
            return
        raise ValueError(
            f"Unsupported render_backend={self.requested_backend!r}; expected 'filament' or 'classic'"
        )

    def _init_filament(self) -> None:
        from mujoco import mjrf
        from mujoco.rendering.filament import model_scene
        from mujoco.rendering.filament import renderer as fl_renderer

        self._mjrf = mjrf
        self._fl_mod = fl_renderer
        self._model_scene_mod = model_scene
        saved_stdout_fd = os.dup(1)
        try:
            sys.stdout.flush()
            os.dup2(2, 1)
            if self._fl_ctx is None:
                self._fl_ctx = mjrf.Context(mjrf.ContextConfig())
            # Pack all camera views horizontally into a single atlas render target so
            # mjrf.Context.render() executes one GPU submission, sync, and readback per step
            # (MuJoCo 4.1 Filament allows one ReadRequest per render() call).
            atlas_w = sum(self.cam_render_wh[cam][0] for cam in self.cameras)
            atlas_h = max(self.cam_render_wh[cam][1] for cam in self.cameras)
            self._fl_atlas_buf = np.zeros((atlas_h, atlas_w, 3), dtype=np.uint8)
            self._fl_viewports.clear()
            self._fl_slices.clear()
            self._fl_bufs.clear()
            self._fl_scns.clear()
            x_off = 0
            for cam in self.cameras:
                w, h = self.cam_render_wh[cam]
                self._fl_viewports[cam] = (
                    _exact_vp_frac(x_off, atlas_w),
                    0.0,
                    _exact_vp_frac(w, atlas_w),
                    _exact_vp_frac(h, atlas_h),
                )
                y0 = atlas_h - h
                y1 = atlas_h
                x0 = x_off
                x1 = x_off + w
                self._fl_slices[cam] = (y0, y1, x0, x1)
                self._fl_bufs[cam] = self._fl_atlas_buf[y0:y1, x0:x1]
                self._fl_scns[cam] = mujoco.MjvScene(self.model, maxgeom=1)
                x_off += w
            init_calibrated_filament_lights(self.model)
            self._rebuild_filament_scene()
        finally:
            os.dup2(saved_stdout_fd, 1)
            os.close(saved_stdout_fd)

    def _rebuild_filament_scene(self) -> None:
        """Rebuild Filament Renderer + ModelScene on persistent Context to pick up MjModel PBR edits."""
        assert (
            self._fl_ctx is not None
            and self._fl_mod is not None
            and self._model_scene_mod is not None
            and self._fl_atlas_buf is not None
        )
        # Release previous scene resources before allocating replacements to bound peak memory.
        self._fl_ms = None
        self._fl_rend = None
        self._fl_rend = self._fl_mod.Renderer(self._fl_ctx)
        self._fl_ms = self._model_scene_mod.ModelScene(
            self._fl_ctx, self.model, self._fl_rend.scene("main")
        )
        self._fl_ms._renderables.set_options(self._opt)
        self._fl_rend.target(
            "atlas", self._fl_atlas_buf, self._mjrf.PixelFormat.PIXEL_FORMAT_RGB8
        )

    def _init_classic(self) -> None:
        self._close_classic()
        unique_hw = {(wh[1], wh[0]) for wh in self.cam_render_wh.values()}
        for h, w in sorted(unique_hw):
            self._classic_renderers[(h, w)] = mujoco.Renderer(self.model, h, w)

    def _close_classic(self) -> None:
        for rend in self._classic_renderers.values():
            try:
                rend.close()
            except Exception:
                pass
        self._classic_renderers.clear()

    def sync_model_changes(self, headlight_intensity: float = 0.0) -> None:
        """Synchronize material/light/IBL mutations on ``self.model`` with the active render backend."""
        del headlight_intensity
        if self.render_backend_used == "filament":
            self._rebuild_filament_scene()
        elif self.render_backend_used == "classic":
            # Classic mujoco.Renderer reads model.mat_rgba and model.light_* on update_scene
            pass

    def _postprocess_camera(self, cam: str, rgb_native: np.ndarray) -> np.ndarray:
        """Apply calibrated head_cam top/bottom/side ROI crop (0980 5:3 Option A) and resize."""
        arr = rgb_native
        if cam == "head_cam" and (
            self.stereo_top_crop_frac > 0.0
            or self.stereo_bottom_crop_frac > 0.0
            or self.stereo_side_crop_frac > 0.0
        ):
            h, w = arr.shape[:2]
            y0 = (
                int(round(h * self.stereo_top_crop_frac))
                if self.stereo_top_crop_frac > 0.0
                else 0
            )
            y1 = (
                int(round(h * (1.0 - self.stereo_bottom_crop_frac)))
                if self.stereo_bottom_crop_frac > 0.0
                else h
            )
            x0 = (
                int(round(w * self.stereo_side_crop_frac))
                if self.stereo_side_crop_frac > 0.0
                else 0
            )
            x1 = (
                int(round(w * (1.0 - self.stereo_side_crop_frac)))
                if self.stereo_side_crop_frac > 0.0
                else w
            )
            if 0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w:
                arr = arr[y0:y1, x0:x1, :]
        if arr.shape[1] == self.out_w and arr.shape[0] == self.out_h:
            return np.ascontiguousarray(arr, dtype=np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB").resize(
            (self.out_w, self.out_h), resample=Image.Resampling.BILINEAR
        )
        return np.asarray(pil_img, dtype=np.uint8)

    def render_step(
        self,
        data: mujoco.MjData,
        qpos: np.ndarray | None = None,
        eq_active: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Update kinematics, run one scene update, and batch-render all configured cameras."""
        if qpos is not None:
            data.qpos[:] = qpos
            data.qvel[:] = 0.0
        if eq_active is not None:
            data.eq_active[:] = eq_active
        # Kinematics-only forward pass populates geom/site/camera/light/tendon transforms
        # identically to mj_forward without invoking collision detection or constraint solves.
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)
        mujoco.mj_camlight(self.model, data)
        if self.model.ntendon > 0:
            mujoco.mj_tendon(self.model, data)
        if self.model.nflex > 0:
            mujoco.mj_flex(self.model, data)

        out: dict[str, np.ndarray] = {}
        if self.render_backend_used == "filament":
            try:
                assert (
                    self._fl_ms is not None
                    and self._fl_rend is not None
                    and self._fl_atlas_buf is not None
                )
                # Shared SINGLE scene update + SINGLE batched GPU render/sync across all cameras
                self._fl_ms.update(data)
                views = []
                for cam in self.cameras:
                    scn = self._fl_scns[cam]
                    mujoco.mjv_updateCamera(self.model, data, self._vcams[cam], scn)
                    glcam = mujoco.mjv_averageCamera(scn.camera[0], scn.camera[1])
                    views.append(
                        self._fl_mod.View(
                            scene="main",
                            target="atlas",
                            viewport=self._fl_viewports[cam],
                            camera=glcam,
                            shadows=True,
                            reflections=self.reflections,
                            skybox=True,
                            haze=False,
                            headlight=False,
                            post_processing=True,
                        )
                    )
                self._fl_rend.render(views)
                for cam in self.cameras:
                    y0, y1, x0, x1 = self._fl_slices[cam]
                    out[cam] = self._postprocess_camera(
                        cam, self._fl_atlas_buf[y0:y1, x0:x1]
                    )
                return out
            except Exception as exc:
                if not self.allow_backend_fallback:
                    raise RuntimeError(
                        f"Filament render_step failed and allow_backend_fallback=False: {exc}"
                    ) from exc
                _LOGGER.warning(
                    "Filament render_step failed (%s); falling back to 'classic' OpenGL.",
                    exc,
                )
                self.fallback_triggered = True
                self.render_backend_used = "classic"
                self._init_classic()

        # Classic OpenGL path (reuses renderer per unique resolution)
        for cam in self.cameras:
            w, h = self.cam_render_wh[cam]
            rend = self._classic_renderers[(h, w)]
            rend.update_scene(data, camera=cam, scene_option=self._opt)
            rgb = rend.render()
            out[cam] = self._postprocess_camera(cam, rgb)
        return out

    def close(self) -> None:
        self._close_classic()
        self._fl_rend = None
        self._fl_ms = None
        self._fl_ctx = None
        self._fl_atlas_buf = None
        self._fl_scns.clear()
        self._fl_viewports.clear()
        self._fl_slices.clear()
        self._fl_bufs.clear()

    def __enter__(self) -> SharedSceneRenderer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 4. O(1) RAM Streaming H.264 MP4 Writer (Atomic, Zero Silent Fallback)
# ---------------------------------------------------------------------------


class StreamingMp4Writer:
    """Streams RGB uint8 frames directly to ffmpeg libx264 stdin with atomic replacement.

    Raises ``RuntimeError`` immediately on non-zero ffmpeg exit or broken pipe; never
    falls back to ``mp4v``.
    """

    def __init__(
        self,
        out_path: Path | str,
        width: int,
        height: int,
        fps: float = 25.0,
        crf: int = 20,
        preset: str = "fast",
    ) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_path = self.out_path.with_name(
            f".{self.out_path.name}.tmp.{os.getpid()}.{time.time_ns()}.mp4"
        )
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.crf = int(crf)
        self.preset = str(preset)
        self.frames_written = 0
        self._closed = False

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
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
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:g}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(self.crf),
            "-preset",
            self.preset,
            "-movflags",
            "+faststart",
            str(self.tmp_path),
        ]
        self._stderr_file: Any = tempfile.TemporaryFile(mode="w+b")
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr_file,
            )
        except Exception:
            self._close_stderr()
            self._cleanup_tmp()
            raise

    def write_frame(self, rgb: np.ndarray) -> None:
        """Write one ``(H, W, 3)`` uint8 RGB frame directly into ffmpeg stdin."""
        if self._closed:
            raise RuntimeError(f"StreamingMp4Writer already closed for {self.out_path}")
        if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 frame of shape ({self.height}, {self.width}, 3), "
                f"got {rgb.dtype} {rgb.shape}"
            )
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        except BrokenPipeError as exc:
            if self._proc.poll() is None:
                self._proc.wait()
            stderr_msg = self._drain_stderr()
            self._close_stderr()
            self._cleanup_tmp()
            self._closed = True
            raise RuntimeError(
                f"ffmpeg pipe broke while encoding {self.out_path} at frame {self.frames_written}: {stderr_msg}"
            ) from exc
        self.frames_written += 1

    def _drain_stderr(self) -> str:
        if self._stderr_file is None:
            return ""
        try:
            self._stderr_file.flush()
            self._stderr_file.seek(0)
            return self._stderr_file.read().decode("utf-8", errors="replace").strip()
        except Exception:
            return ""

    def _close_stderr(self) -> None:
        if self._stderr_file is not None:
            try:
                self._stderr_file.close()
            except Exception:
                pass
            self._stderr_file = None

    def _cleanup_tmp(self) -> None:
        if self.tmp_path.exists():
            self.tmp_path.unlink(missing_ok=True)

    def close(self) -> Path:
        """Finalize MP4 encoding, assert ffmpeg rc == 0, and atomically move into place."""
        if self._closed:
            return self.out_path
        self._closed = True
        try:
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                self._proc.stdin.close()
            rc = self._proc.wait()
            if rc != 0:
                stderr_msg = self._drain_stderr()
                self._cleanup_tmp()
                raise RuntimeError(
                    f"ffmpeg exited with non-zero code {rc} encoding {self.out_path}: {stderr_msg}"
                )
            if (
                self.frames_written == 0
                or not self.tmp_path.is_file()
                or self.tmp_path.stat().st_size == 0
            ):
                stderr_msg = self._drain_stderr()
                self._cleanup_tmp()
                raise RuntimeError(
                    f"ffmpeg produced empty video for {self.out_path} "
                    f"(frames_written={self.frames_written}): {stderr_msg}"
                )
            os.replace(self.tmp_path, self.out_path)
            return self.out_path
        except Exception:
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait()
            self._cleanup_tmp()
            raise
        finally:
            self._close_stderr()

    def __enter__(self) -> StreamingMp4Writer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            self._closed = True
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait()
            self._close_stderr()
            self._cleanup_tmp()
        else:
            self.close()


def verify_mp4_stream(video_path: Path) -> dict[str, Any]:
    """Read MP4 metadata and exact frame count via imageio_ffmpeg (zero cv2/av dependency)."""
    n_frames, secs = imageio_ffmpeg.count_frames_and_secs(str(video_path))
    gen = imageio_ffmpeg.read_frames(str(video_path))
    try:
        meta = next(gen)
    finally:
        gen.close()
    size = tuple(int(v) for v in meta.get("size", (0, 0)))
    codec = str(meta.get("codec", ""))
    return {
        "frames": int(n_frames),
        "duration_s": float(secs),
        "size": size,
        "codec": codec,
    }


# ---------------------------------------------------------------------------
# 5. O(1) RAM Streaming Welford + Bounded Reservoir Statistics Accumulator
# ---------------------------------------------------------------------------


class RunningStatsAccumulator:
    """O(1) RAM streaming vector statistics using parallel Welford + bounded reservoir quantiles."""

    def __init__(self, dim: int, max_reservoir: int = 4096, seed: int = 0) -> None:
        self.dim = int(dim)
        self.max_reservoir = max(64, int(max_reservoir))
        self.count: int = 0
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.m2 = np.zeros(self.dim, dtype=np.float64)
        self.min_val = np.full(self.dim, np.inf, dtype=np.float64)
        self.max_val = np.full(self.dim, -np.inf, dtype=np.float64)
        self._reservoir = np.empty((0, self.dim), dtype=np.float32)
        self._rng = np.random.default_rng(int(seed))

    def update_batch(self, arr: np.ndarray) -> None:
        """Ingest a ``(N, D)`` batch in O(1) persistent memory."""
        x = np.asarray(arr, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[0] == 0:
            return
        if x.shape[1] != self.dim:
            raise ValueError(f"Expected feature dim {self.dim}, got {x.shape[1]}")

        n_b = int(x.shape[0])
        mean_b = x.mean(axis=0)
        m2_b = np.sum((x - mean_b) ** 2, axis=0)
        min_b = x.min(axis=0)
        max_b = x.max(axis=0)

        self._merge_moments(n_b, mean_b, m2_b, min_b, max_b)

        # Bounded reservoir update (Vitter-style uniform replacement)
        x32 = x.astype(np.float32)
        cur_len = self._reservoir.shape[0]
        if cur_len < self.max_reservoir:
            take = min(n_b, self.max_reservoir - cur_len)
            self._reservoir = (
                np.concatenate([self._reservoir, x32[:take]], axis=0)
                if cur_len > 0
                else x32[:take].copy()
            )
            rem = x32[take:]
            seen_before = self.count - n_b + take
        else:
            rem = x32
            seen_before = self.count - n_b

        if rem.shape[0] > 0:
            # Vectorized reservoir replacement over remaining rows
            m = rem.shape[0]
            indices = np.arange(seen_before, seen_before + m, dtype=np.int64)
            draws = self._rng.integers(0, indices + 1)
            replace_mask = draws < self.max_reservoir
            if np.any(replace_mask):
                for src_i, dst_i in zip(
                    np.flatnonzero(replace_mask), draws[replace_mask]
                ):
                    self._reservoir[int(dst_i)] = rem[int(src_i)]

    def _merge_moments(
        self,
        n_b: int,
        mean_b: np.ndarray,
        m2_b: np.ndarray,
        min_b: np.ndarray,
        max_b: np.ndarray,
    ) -> None:
        if n_b == 0:
            return
        if self.count == 0:
            self.count = n_b
            self.mean = mean_b.copy()
            self.m2 = m2_b.copy()
            self.min_val = min_b.copy()
            self.max_val = max_b.copy()
            return
        n_a = self.count
        n_tot = n_a + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / n_tot)
        self.m2 = self.m2 + m2_b + (delta * delta) * (n_a * n_b / n_tot)
        self.min_val = np.minimum(self.min_val, min_b)
        self.max_val = np.maximum(self.max_val, max_b)
        self.count = n_tot

    def to_payload(self) -> dict[str, Any]:
        """Export compact worker payload for cross-process merging."""
        return {
            "dim": self.dim,
            "count": self.count,
            "mean": self.mean.copy(),
            "m2": self.m2.copy(),
            "min": self.min_val.copy(),
            "max": self.max_val.copy(),
            "reservoir": self._reservoir.copy(),
        }

    def merge_payload(self, payload: dict[str, Any]) -> None:
        """Merge a compact worker payload into this accumulator."""
        n_b = int(payload["count"])
        if n_b == 0:
            return
        n_a = self.count
        self._merge_moments(
            n_b,
            np.asarray(payload["mean"], dtype=np.float64),
            np.asarray(payload["m2"], dtype=np.float64),
            np.asarray(payload["min"], dtype=np.float64),
            np.asarray(payload["max"], dtype=np.float64),
        )
        res_b = np.asarray(payload["reservoir"], dtype=np.float32)
        if res_b.shape[0] == 0:
            return
        if self._reservoir.shape[0] == 0:
            if res_b.shape[0] <= self.max_reservoir:
                self._reservoir = res_b.copy()
            else:
                pick = self._rng.choice(
                    res_b.shape[0], size=self.max_reservoir, replace=False
                )
                self._reservoir = res_b[pick].copy()
            return

        total_res = self._reservoir.shape[0] + res_b.shape[0]
        if total_res <= self.max_reservoir:
            self._reservoir = np.concatenate([self._reservoir, res_b], axis=0)
            return

        # Proportional weighted merge preserving exact population proportions (n_a vs n_b)
        keep_a = int(round(self.max_reservoir * (n_a / float(n_a + n_b))))
        keep_a = max(1, min(self._reservoir.shape[0], keep_a))
        keep_b = min(res_b.shape[0], self.max_reservoir - keep_a)
        if keep_a + keep_b < self.max_reservoir:
            extra_a = min(
                self._reservoir.shape[0] - keep_a, self.max_reservoir - keep_a - keep_b
            )
            keep_a += extra_a
            extra_b = min(res_b.shape[0] - keep_b, self.max_reservoir - keep_a - keep_b)
            keep_b += extra_b
        idx_a = self._rng.choice(self._reservoir.shape[0], size=keep_a, replace=False)
        idx_b = self._rng.choice(res_b.shape[0], size=keep_b, replace=False)
        self._reservoir = np.concatenate([self._reservoir[idx_a], res_b[idx_b]], axis=0)

    def finalize(self, std_floor: float = 0.0) -> dict[str, Any]:
        """Compute final stats dict: mean, std, min, max, q01, q99, count."""
        if self.count == 0:
            z = [0.0] * self.dim
            return {
                "mean": z,
                "std": [max(std_floor, 0.0)] * self.dim,
                "min": z,
                "max": z,
                "q01": z,
                "q99": z,
                "count": [0],
            }
        var = np.maximum(self.m2 / float(self.count), 0.0)
        std = np.sqrt(var)
        if std_floor > 0.0:
            std = np.maximum(std, std_floor)
        if self._reservoir.shape[0] > 0:
            q01 = np.quantile(self._reservoir.astype(np.float64), 0.01, axis=0)
            q99 = np.quantile(self._reservoir.astype(np.float64), 0.99, axis=0)
        else:
            q01 = self.min_val.copy()
            q99 = self.max_val.copy()
        return {
            "mean": self.mean.tolist(),
            "std": std.tolist(),
            "min": self.min_val.tolist(),
            "max": self.max_val.tolist(),
            "q01": q01.tolist(),
            "q99": q99.tolist(),
            "count": [int(self.count)],
        }


class ImageStatsAccumulator:
    """O(1) RAM exact streaming per-channel RGB image statistics in normalized [0, 1] scale.

    Accumulates exact 256-bin uint8 histograms per RGB channel (6 KiB total) so mean, std,
    min, max, q01, and q99 are exact across every pixel without float64 per-frame copies.
    """

    _BIN_VALUES = np.arange(256, dtype=np.float64) / 255.0

    def __init__(self, max_reservoir: int = 4096, seed: int = 0) -> None:
        del max_reservoir, seed
        self._hist = np.zeros((3, 256), dtype=np.int64)
        self.frame_count: int = 0

    def update_frame(self, rgb: np.ndarray, pixel_sample_k: int = 64) -> None:
        """Update exact per-channel uint8 histograms from a ``(H, W, 3)`` frame in O(1) RAM."""
        del pixel_sample_k
        arr = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
        if arr.shape[0] == 0:
            return
        for ch in range(3):
            self._hist[ch] += np.bincount(arr[:, ch], minlength=256)
        self.frame_count += 1

    def to_payload(self) -> dict[str, Any]:
        return {
            "hist": self._hist.copy(),
            "frame_count": self.frame_count,
        }

    def merge_payload(self, payload: dict[str, Any]) -> None:
        self._hist += np.asarray(payload["hist"], dtype=np.int64)
        self.frame_count += int(payload.get("frame_count", 0))

    def finalize_lerobot(self) -> dict[str, Any]:
        """Return exact LeRobot v2.1 image stats formatted as shape (3, 1, 1)."""
        vals = self._BIN_VALUES
        std_floor = 1e-6
        stats: dict[str, list[list[list[float]]]] = {
            k: [] for k in ("mean", "std", "min", "max", "q01", "q99")
        }
        for ch in range(3):
            h = self._hist[ch]
            n_px = int(h.sum())
            if n_px == 0:
                stats["mean"].append([[0.0]])
                stats["std"].append([[std_floor]])
                stats["min"].append([[0.0]])
                stats["max"].append([[0.0]])
                stats["q01"].append([[0.0]])
                stats["q99"].append([[0.0]])
                continue
            nz = np.flatnonzero(h)
            min_v = float(vals[nz[0]])
            max_v = float(vals[nz[-1]])
            mean_v = float(np.dot(h, vals)) / float(n_px)
            diff = vals - mean_v
            var_v = max(float(np.dot(h, diff * diff)) / float(n_px), 0.0)
            std_v = max(math.sqrt(var_v), std_floor)
            cdf = np.cumsum(h)
            q01_idx = int(
                np.searchsorted(cdf, max(1, int(math.ceil(0.01 * n_px))), side="left")
            )
            q99_idx = int(
                np.searchsorted(cdf, max(1, int(math.ceil(0.99 * n_px))), side="left")
            )
            q01_v = float(vals[min(255, max(0, q01_idx))])
            q99_v = float(vals[min(255, max(0, q99_idx))])
            stats["mean"].append([[mean_v]])
            stats["std"].append([[std_v]])
            stats["min"].append([[min_v]])
            stats["max"].append([[max_v]])
            stats["q01"].append([[q01_v]])
            stats["q99"].append([[q99_v]])
        return {**stats, "count": [int(self.frame_count)]}


# ---------------------------------------------------------------------------
# 6. Tabular Episode Writer (Parquet if pyarrow installed, else Compact HDF5)
# ---------------------------------------------------------------------------


def _write_episode_tabular(
    out_path: Path,
    *,
    state: np.ndarray,
    state_full56: np.ndarray,
    action: np.ndarray,
    timestamp: np.ndarray,
    frame_index: np.ndarray,
    episode_index: np.ndarray,
    global_index: np.ndarray,
    task_index: np.ndarray,
    phase_id: np.ndarray,
    next_done: np.ndarray,
    use_parquet: bool,
) -> Path:
    """Atomically write episode tabular arrays to Parquet (if pyarrow) or compact HDF5."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(
        f".{out_path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    )
    try:
        if use_parquet:
            assert _pa is not None and _pq is not None
            cols = {
                "observation.state": _pa.array(
                    state.astype(np.float32).tolist(),
                    type=_pa.list_(_pa.float32(), int(state.shape[1])),
                ),
                "observation.state_full56": _pa.array(
                    state_full56.astype(np.float32).tolist(),
                    type=_pa.list_(_pa.float32(), int(state_full56.shape[1])),
                ),
                "action": _pa.array(
                    action.astype(np.float32).tolist(),
                    type=_pa.list_(_pa.float32(), int(action.shape[1])),
                ),
                "timestamp": _pa.array(
                    timestamp.astype(np.float32), type=_pa.float32()
                ),
                "frame_index": _pa.array(
                    frame_index.astype(np.int64), type=_pa.int64()
                ),
                "episode_index": _pa.array(
                    episode_index.astype(np.int64), type=_pa.int64()
                ),
                "index": _pa.array(global_index.astype(np.int64), type=_pa.int64()),
                "task_index": _pa.array(task_index.astype(np.int64), type=_pa.int64()),
                "phase_id": _pa.array(phase_id.astype(np.int64), type=_pa.int64()),
                "next.done": _pa.array(next_done.astype(np.bool_), type=_pa.bool_()),
            }
            _pq.write_table(_pa.table(cols), tmp_path)
        else:
            with h5py.File(tmp_path, "w") as h5f:
                h5f.attrs["format"] = "lerobot_v21_hdf5"
                h5f.attrs["num_rows"] = int(len(timestamp))
                h5f.create_dataset(
                    "observation.state",
                    data=state.astype(np.float32),
                    compression="lzf",
                )
                h5f.create_dataset(
                    "observation.state_full56",
                    data=state_full56.astype(np.float32),
                    compression="lzf",
                )
                h5f.create_dataset(
                    "action", data=action.astype(np.float32), compression="lzf"
                )
                h5f.create_dataset("timestamp", data=timestamp.astype(np.float32))
                h5f.create_dataset("frame_index", data=frame_index.astype(np.int64))
                h5f.create_dataset("episode_index", data=episode_index.astype(np.int64))
                h5f.create_dataset("index", data=global_index.astype(np.int64))
                h5f.create_dataset("task_index", data=task_index.astype(np.int64))
                h5f.create_dataset("phase_id", data=phase_id.astype(np.int64))
                h5f.create_dataset("next.done", data=next_done.astype(np.bool_))
        os.replace(tmp_path, out_path)
        return out_path
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# 7. Pass-2 Worker Process Context & Streaming Job Execution
# ---------------------------------------------------------------------------


_WORKER_STATE: dict[str, Any] = {}


def _init_pass2_worker(worker_init: dict[str, Any]) -> None:
    """Initialize one MuJoCo model, calibrated cameras, DR engine, and SharedSceneRenderer per process."""
    if worker_init.get("is_subprocess", False):
        # Worker processes return structured dicts over IPC; route native C++ stdout (e.g. Filament FEngine)
        # to stderr so CLI JSON on stdout stays strictly machine-parseable.
        try:
            sys.stdout.flush()
            os.dup2(2, 1)
        except OSError:
            pass

    scene_xml = Path(worker_init["scene_xml"])
    calib_dir = Path(worker_init["calib_dir"])
    vla_contract = VlaContractConfig(**worker_init["vla_contract"])
    visual_dr_spec = VisualDRSpec(**worker_init["visual_dr"])

    calib_bundle = load_calibration_bundle(
        calib_dir, station=worker_init.get("station")
    )
    real2sim_calib = calib_bundle.get("real2sim", {})
    factory_priors = calib_bundle.get("factory_priors", {})

    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    data = mujoco.MjData(model)
    apply_calibrated_cameras(model, real2sim_calib)

    native_wh = (real2sim_calib.get("head_cam_opt") or {}).get("native_wh")
    if (
        isinstance(native_wh, (list, tuple))
        and len(native_wh) == 2
        and int(native_wh[0]) == 1280
        and int(native_wh[1]) == 720
    ):
        head_render_wh = (640, 360)
    else:
        head_render_wh = (480, 384)

    visual_dr = CoherentVisualDR(
        spec=visual_dr_spec,
        cameras=vla_contract.cameras,
        factory_priors=factory_priors,
    )
    renderer = SharedSceneRenderer(
        model=model,
        vla_contract=vla_contract,
        backend=visual_dr_spec.render_backend,
        allow_backend_fallback=visual_dr_spec.allow_backend_fallback,
        calib=real2sim_calib,
        head_render_wh=head_render_wh,
    )

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "model": model,
            "data": data,
            "visual_dr": visual_dr,
            "renderer": renderer,
            "vla_contract": vla_contract,
            "openpi_compat": bool(worker_init["openpi_compat"]),
            "use_parquet": bool(worker_init["use_parquet"]),
        }
    )


def _cam_export_name(cam: str, contract: VlaContractConfig, openpi_compat: bool) -> str:
    if openpi_compat:
        return contract.openpi_camera_map.get(cam, cam)
    return cam


def _execute_render_job(job: dict[str, Any]) -> dict[str, Any]:
    """Render one (tape_path, dr_copy_idx) episode in O(1) RAM and stream directly to disk."""
    from .tape import derive_policy_steps, read_tape_h5

    t_job_start = time.perf_counter()
    model: mujoco.MjModel = _WORKER_STATE["model"]
    data: mujoco.MjData = _WORKER_STATE["data"]
    visual_dr: CoherentVisualDR = _WORKER_STATE["visual_dr"]
    renderer: SharedSceneRenderer = _WORKER_STATE["renderer"]
    contract: VlaContractConfig = _WORKER_STATE["vla_contract"]
    openpi_compat: bool = _WORKER_STATE["openpi_compat"]
    use_parquet: bool = _WORKER_STATE["use_parquet"]

    tape_path = Path(job["tape_path"])
    lerobot_dir = Path(job["lerobot_dir"])
    ep_idx = int(job["episode_index"])
    chunk_idx = int(job["chunk_index"])
    start_global_idx = int(job["start_global_index"])
    task_idx = int(job["task_index"])
    dr_copy_idx = int(job["dr_copy_idx"])
    split = str(job["split"])
    seed = int(job["seed"])

    tape = read_tape_h5(tape_path)
    derived = derive_policy_steps(tape, policy_hz=contract.policy_hz)

    state_56 = np.asarray(derived["state_56"], dtype=np.float32)
    state_28 = np.asarray(derived["state_28"], dtype=np.float32)
    action_16 = np.asarray(derived["action_16"], dtype=np.float32)
    qpos_seq = np.asarray(derived["qpos"], dtype=np.float64)
    eq_seq = np.asarray(derived["eq_active"], dtype=np.uint8)
    sim_time = np.asarray(derived["sim_time"], dtype=np.float64)
    phase_id = np.asarray(derived["phase_id"], dtype=np.int64)

    n_steps = int(len(sim_time))
    if n_steps == 0:
        raise RuntimeError(
            f"Tape {tape_path} produced 0 policy steps at {contract.policy_hz} Hz"
        )

    state_export = state_28 if openpi_compat else state_56
    timestamps = (sim_time - sim_time[0]).astype(np.float32)
    frame_indices = np.arange(n_steps, dtype=np.int64)
    ep_indices = np.full(n_steps, ep_idx, dtype=np.int64)
    global_indices = np.arange(
        start_global_idx, start_global_idx + n_steps, dtype=np.int64
    )
    task_indices = np.full(n_steps, task_idx, dtype=np.int64)
    next_done = np.zeros(n_steps, dtype=np.bool_)
    next_done[-1] = True

    # Apply episode-level temporally coherent PBR visual DR & sync Filament/GL scene
    dr_sample = visual_dr.sample_episode(
        dr_copy_idx=dr_copy_idx, seed=seed, n_lights=model.nlight
    )
    visual_dr.apply_to_model(model, dr_sample)
    renderer.sync_model_changes()

    delay_rng = np.random.default_rng(
        (seed * 7919 + dr_copy_idx * 101 + 13) & 0xFFFFFFFF
    )
    delay_buf = CausalCameraDelayBuffer(
        vla_contract=contract,
        rng=delay_rng,
        randomize_jitter=not dr_sample.is_clean,
    )
    noise_rng = np.random.default_rng(
        (seed * 31337 + dr_copy_idx * 53 + 7) & 0xFFFFFFFF
    )

    out_w, out_h = int(contract.image_size[0]), int(contract.image_size[1])
    fps = float(contract.policy_hz)

    video_writers: dict[str, StreamingMp4Writer] = {}
    video_paths: dict[str, Path] = {}
    img_accum: dict[str, ImageStatsAccumulator] = {}

    for cam in contract.cameras:
        cam_key = _cam_export_name(cam, contract, openpi_compat)
        vpath = (
            lerobot_dir
            / "videos"
            / f"chunk-{chunk_idx:03d}"
            / f"observation.images.{cam_key}"
            / f"episode_{ep_idx:06d}.mp4"
        )
        video_paths[cam] = vpath
        video_writers[cam] = StreamingMp4Writer(
            vpath, width=out_w, height=out_h, fps=fps
        )
        img_accum[cam] = ImageStatsAccumulator(max_reservoir=1024, seed=seed + ep_idx)

    render_time_s = 0.0
    try:
        for t in range(n_steps):
            t_r0 = time.perf_counter()
            raw_imgs = renderer.render_step(data, qpos=qpos_seq[t], eq_active=eq_seq[t])
            render_time_s += time.perf_counter() - t_r0
            ts_t = float(sim_time[t])
            rel_t = float(timestamps[t])
            for cam in contract.cameras:
                aug = visual_dr.apply_to_image(
                    cam_name=cam,
                    rgb=raw_imgs[cam],
                    sample=dr_sample,
                    step_idx=t,
                    time_s=rel_t,
                    frame_rng=noise_rng,
                )
                delay_buf.push(cam, ts_t, aug)
                delayed = delay_buf.get_latest(cam, ts_t)
                video_writers[cam].write_frame(delayed)
                img_accum[cam].update_frame(delayed)

        for cam in contract.cameras:
            video_writers[cam].close()
    except Exception:
        for w in video_writers.values():
            try:
                w.__exit__(RuntimeError, RuntimeError("abort"), None)
            except Exception:
                pass
        raise
    finally:
        visual_dr.restore(model)

    # Write tabular episode file (Parquet or compact HDF5)
    ext = "parquet" if use_parquet else "h5"
    data_path = (
        lerobot_dir / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{ep_idx:06d}.{ext}"
    )
    _write_episode_tabular(
        data_path,
        state=state_export,
        state_full56=state_56,
        action=action_16,
        timestamp=timestamps,
        frame_index=frame_indices,
        episode_index=ep_indices,
        global_index=global_indices,
        task_index=task_indices,
        phase_id=phase_id,
        next_done=next_done,
        use_parquet=use_parquet,
    )

    # Local O(1) RAM stats for this episode (only compact vectors + bounded reservoir returned)
    st_acc = RunningStatsAccumulator(
        dim=state_export.shape[1], max_reservoir=512, seed=seed + ep_idx
    )
    st_acc.update_batch(state_export)
    st56_acc = RunningStatsAccumulator(
        dim=state_56.shape[1], max_reservoir=512, seed=seed + ep_idx + 1
    )
    st56_acc.update_batch(state_56)
    act_acc = RunningStatsAccumulator(
        dim=action_16.shape[1], max_reservoir=512, seed=seed + ep_idx + 2
    )
    act_acc.update_batch(action_16)

    video_bytes = sum(p.stat().st_size for p in video_paths.values() if p.is_file())
    data_bytes = data_path.stat().st_size if data_path.is_file() else 0

    ep_stats_dict: dict[str, Any] = {
        "observation.state": st_acc.finalize(),
        "observation.state_full56": st56_acc.finalize(),
        "action": act_acc.finalize(),
        "timestamp": {
            "min": [float(timestamps.min())],
            "max": [float(timestamps.max())],
            "mean": [float(timestamps.mean())],
            "std": [float(timestamps.std())],
            "count": [n_steps],
        },
        "frame_index": {
            "min": [0.0],
            "max": [float(n_steps - 1)],
            "mean": [float(frame_indices.mean())],
            "std": [float(frame_indices.std())],
            "count": [n_steps],
        },
        "episode_index": {
            "min": [float(ep_idx)],
            "max": [float(ep_idx)],
            "mean": [float(ep_idx)],
            "std": [0.0],
            "count": [n_steps],
        },
        "index": {
            "min": [float(global_indices[0])],
            "max": [float(global_indices[-1])],
            "mean": [float(global_indices.mean())],
            "std": [float(global_indices.std())],
            "count": [n_steps],
        },
        "task_index": {
            "min": [float(task_idx)],
            "max": [float(task_idx)],
            "mean": [float(task_idx)],
            "std": [0.0],
            "count": [n_steps],
        },
        "phase_id": {
            "min": [float(phase_id.min())],
            "max": [float(phase_id.max())],
            "mean": [float(phase_id.mean())],
            "std": [float(phase_id.std())],
            "count": [n_steps],
        },
    }
    for cam in contract.cameras:
        cam_key = _cam_export_name(cam, contract, openpi_compat)
        ep_stats_dict[f"observation.images.{cam_key}"] = img_accum[
            cam
        ].finalize_lerobot()

    return {
        "episode_index": ep_idx,
        "chunk_index": chunk_idx,
        "start_global_index": start_global_idx,
        "num_steps": n_steps,
        "split": split,
        "task_index": task_idx,
        "task_prompt": str(job["task_prompt"]),
        "parent_episode_id": job["parent_episode_id"],
        "skill": str(job["skill"]),
        "thermal_state": str(job["thermal_state"]),
        "adhesion_level": str(job["adhesion_level"]),
        "recovery_kind": str(job["recovery_kind"]),
        "dr_copy_idx": dr_copy_idx,
        "broken_seams": int(job["broken_seams"]),
        "peak_ext_force_n": float(job["peak_ext_force_n"]),
        "tape_path": str(tape_path),
        "render_backend_used": renderer.render_backend_used,
        "fallback_triggered": bool(renderer.fallback_triggered),
        "wall_s": time.perf_counter() - t_job_start,
        "render_s": render_time_s,
        "video_bytes": int(video_bytes),
        "data_bytes": int(data_bytes),
        "worker_peak_rss_mb": _peak_rss_mb(),
        "ep_stats": ep_stats_dict,
        "state_payload": st_acc.to_payload(),
        "state56_payload": st56_acc.to_payload(),
        "action_payload": act_acc.to_payload(),
        "image_payloads": {
            cam: img_accum[cam].to_payload() for cam in contract.cameras
        },
    }


# ---------------------------------------------------------------------------
# 8. Main Pass-2 Parallel Orchestrator & Atomic LeRobot v2.1 Metadata Writer
# ---------------------------------------------------------------------------


def _inspect_tape_header(tape_path: Path, policy_hz: float) -> dict[str, Any]:
    """Read compact metadata & exact policy step count from a tape HDF5 without decoding full physics."""
    from .tape import derive_policy_steps, read_tape_h5

    tape = read_tape_h5(tape_path)
    spec = json.loads(tape.spec_json) if tape.spec_json else {}
    metrics = json.loads(tape.metrics_json) if tape.metrics_json else {}
    derived = derive_policy_steps(tape, policy_hz=policy_hz)
    n_policy_steps = int(len(derived["sim_time"]))

    skill_str = str(spec.get("skill", SkillKind.PEEL_LONG_FIXED.value))
    try:
        default_prompt = SKILL_TASK_PROMPTS[SkillKind(skill_str)]
    except Exception:
        default_prompt = SKILL_TASK_PROMPTS[SkillKind.PEEL_LONG_FIXED]
    prompt = str(spec.get("task_prompt") or default_prompt)

    broken_seams = int(
        metrics.get(
            "broken_seams",
            int(metrics.get("broken_neg_y", 0)) + int(metrics.get("broken_pos_y", 0)),
        )
    )
    peak_ext_force = float(
        metrics.get(
            "peak_ext_force_max",
            max(
                float(metrics.get("peak_ext_force_L", 0.0)),
                float(metrics.get("peak_ext_force_R", 0.0)),
            ),
        )
    )
    safety_ok = bool(metrics.get("safety_envelope_ok", True))

    return {
        "tape_path": tape_path,
        "n_policy_steps": n_policy_steps,
        "parent_episode_id": spec.get(
            "parent_episode_id", spec.get("episode_id", tape_path.stem)
        ),
        "episode_id": spec.get("episode_id", tape_path.stem),
        "seed": int(spec.get("seed", 0)),
        "skill": skill_str,
        "task_prompt": prompt,
        "thermal_state": str(spec.get("thermal_state", "warm")),
        "adhesion_level": str(spec.get("adhesion_level", "nominal")),
        "recovery_kind": str(spec.get("recovery_kind", "none")),
        "broken_seams": broken_seams,
        "peak_ext_force_n": peak_ext_force,
        "safety_envelope_ok": safety_ok,
    }


def run_parallel_render_and_export(
    cfg: BatchGenConfig,
    tape_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Render accepted physics tapes in parallel and stream directly to LeRobot v2.1 dataset.

    Guarantees:
    - Strictly skips any tape with ``safety_envelope_ok == False``.
    - Parent-episode-ID-grouped deterministic train/val splits (zero DR copy leakage).
    - Standard slice-format splits (train first ``0:N_train``, val ``N_train:N_total``).
    - O(1) RAM streaming MP4 H.264 encoding & Welford/reservoir train-only stats.
    - Complete atomic LeRobot v2.1 metadata + ``manifest_pass2.json``.
    """
    t_wall_start = time.perf_counter()
    out_dir = Path(cfg.out_dir)
    lerobot_dir = out_dir / "lerobot_v21"
    meta_dir = lerobot_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    if tape_paths is None:
        sorted_tapes = sorted((out_dir / "tapes").glob("*.h5"))
    else:
        sorted_tapes = [Path(p) for p in tape_paths]
    accepted_headers: list[dict[str, Any]] = []
    skipped_unsafe: list[str] = []
    skipped_empty: list[str] = []

    for tp in sorted_tapes:
        hdr = _inspect_tape_header(tp, policy_hz=cfg.vla_contract.policy_hz)
        if not hdr["safety_envelope_ok"]:
            skipped_unsafe.append(str(tp))
            continue
        if hdr["n_policy_steps"] <= 0:
            skipped_empty.append(str(tp))
            continue
        accepted_headers.append(hdr)

    if skipped_unsafe:
        _LOGGER.warning(
            "Pass-2 safety filter skipped %d unsafe tape(s) with safety_envelope_ok == False.",
            len(skipped_unsafe),
        )
    if not accepted_headers:
        raise RuntimeError(
            f"No safe, non-empty tapes available for Pass-2 render/export "
            f"(input={len(sorted_tapes)}, skipped_unsafe={len(skipped_unsafe)}, skipped_empty={len(skipped_empty)})"
        )

    # Parent-grouped deterministic splits
    parent_ids = [h["parent_episode_id"] for h in accepted_headers]
    parent_splits = assign_parent_splits(
        parent_ids, val_fraction=cfg.val_fraction, seed=cfg.base_seed
    )

    # Distinct deterministic task_index mapping (preserving canonical SkillKind order first)
    task_to_idx: dict[str, int] = {}
    present_prompts = {h["task_prompt"] for h in accepted_headers}
    for sk in SkillKind:
        p_txt = SKILL_TASK_PROMPTS[sk]
        if p_txt in present_prompts and p_txt not in task_to_idx:
            task_to_idx[p_txt] = len(task_to_idx)
    for h in accepted_headers:
        if h["task_prompt"] not in task_to_idx:
            task_to_idx[h["task_prompt"]] = len(task_to_idx)

    # Expand (tape, dr_copy_idx) jobs; sort train first so splits are exact contiguous slices!
    num_copies = max(1, int(cfg.visual_dr.num_dr_copies))
    raw_jobs: list[dict[str, Any]] = []
    for hdr in accepted_headers:
        split = parent_splits[hdr["parent_episode_id"]]
        for dr_idx in range(num_copies):
            raw_jobs.append(
                {
                    "tape_path": str(hdr["tape_path"]),
                    "n_policy_steps": hdr["n_policy_steps"],
                    "parent_episode_id": hdr["parent_episode_id"],
                    "seed": hdr["seed"],
                    "skill": hdr["skill"],
                    "task_prompt": hdr["task_prompt"],
                    "task_index": task_to_idx[hdr["task_prompt"]],
                    "thermal_state": hdr["thermal_state"],
                    "adhesion_level": hdr["adhesion_level"],
                    "recovery_kind": hdr["recovery_kind"],
                    "broken_seams": hdr["broken_seams"],
                    "peak_ext_force_n": hdr["peak_ext_force_n"],
                    "dr_copy_idx": dr_idx,
                    "split": split,
                    "lerobot_dir": str(lerobot_dir),
                }
            )

    raw_jobs.sort(
        key=lambda j: (
            0 if j["split"] == "train" else 1,
            str(j["parent_episode_id"]),
            j["tape_path"],
            int(j["dr_copy_idx"]),
        )
    )

    chunks_size = 1000
    running_global_idx = 0
    for ep_idx, job in enumerate(raw_jobs):
        job["episode_index"] = ep_idx
        job["chunk_index"] = ep_idx // chunks_size
        job["start_global_index"] = running_global_idx
        running_global_idx += int(job["n_policy_steps"])

    station_spec = resolve_station_spec(cfg.station, cfg.assets_root)
    use_parquet = bool(HAS_PYARROW)
    if not use_parquet:
        _LOGGER.warning(
            "pyarrow is not installed; falling back to HDF5 tabular export "
            "(data_format='hdf5_fallback', .h5 episode files instead of Parquet)."
        )
    data_format = "parquet" if use_parquet else "hdf5_fallback"

    worker_init = {
        "scene_xml": str(station_spec.scene_xml),
        "station": cfg.station.value,
        "calib_dir": str(cfg.calib_dir),
        "vla_contract": asdict(cfg.vla_contract),
        "visual_dr": asdict(cfg.visual_dr),
        "openpi_compat": bool(cfg.openpi_compat),
        "use_parquet": use_parquet,
    }

    effective_workers = max(1, min(int(cfg.pass2_workers), len(raw_jobs)))
    results_by_ep: dict[int, dict[str, Any]] = {}

    if effective_workers == 1:
        _init_pass2_worker(worker_init)
        try:
            for job in raw_jobs:
                res = _execute_render_job(job)
                results_by_ep[int(res["episode_index"])] = res
        finally:
            rend = _WORKER_STATE.get("renderer")
            if rend is not None:
                rend.close()
            _WORKER_STATE.clear()
    else:
        spawn_ctx = mp.get_context("spawn")
        sub_init = dict(worker_init)
        sub_init["is_subprocess"] = True
        # Submit longest episodes first (LPT) to minimize multi-worker straggler tail latency;
        # outputs are reassembled deterministically by episode_index below.
        scheduled_jobs = sorted(
            raw_jobs,
            key=lambda j: (-int(j["n_policy_steps"]), int(j["episode_index"])),
        )
        with ProcessPoolExecutor(
            max_workers=effective_workers,
            mp_context=spawn_ctx,
            initializer=_init_pass2_worker,
            initargs=(sub_init,),
        ) as executor:
            futures = [
                executor.submit(_execute_render_job, job) for job in scheduled_jobs
            ]
            for fut in as_completed(futures):
                res = fut.result()
                results_by_ep[int(res["episode_index"])] = res

    ordered_results = [results_by_ep[i] for i in range(len(raw_jobs))]

    # Aggregate train-only statistics (O(1) RAM parallel Welford + proportional reservoir merge)
    export_state_dim = (
        cfg.vla_contract.state_dim_compact
        if cfg.openpi_compat
        else cfg.vla_contract.state_dim_full
    )
    export_state_names = STATE_NAMES_28 if cfg.openpi_compat else STATE_NAMES_56

    train_results = [r for r in ordered_results if r["split"] == "train"]
    val_results = [r for r in ordered_results if r["split"] == "val"]
    stats_source = train_results if train_results else ordered_results
    if not train_results:
        _LOGGER.warning(
            "No train-split episodes present; computing norm_stats over all exported episodes."
        )

    agg_state = RunningStatsAccumulator(
        dim=export_state_dim, max_reservoir=4096, seed=cfg.base_seed
    )
    agg_state56 = RunningStatsAccumulator(
        dim=cfg.vla_contract.state_dim_full, max_reservoir=4096, seed=cfg.base_seed + 1
    )
    agg_action = RunningStatsAccumulator(
        dim=cfg.vla_contract.action_dim, max_reservoir=4096, seed=cfg.base_seed + 2
    )
    agg_images: dict[str, ImageStatsAccumulator] = {
        cam: ImageStatsAccumulator(max_reservoir=4096, seed=cfg.base_seed + 10 + i)
        for i, cam in enumerate(cfg.vla_contract.cameras)
    }

    for r in stats_source:
        agg_state.merge_payload(r["state_payload"])
        agg_state56.merge_payload(r["state56_payload"])
        agg_action.merge_payload(r["action_payload"])
        for cam in cfg.vla_contract.cameras:
            agg_images[cam].merge_payload(r["image_payloads"][cam])

    state_stats_exact = agg_state.finalize(std_floor=0.0)
    state56_stats_exact = agg_state56.finalize(std_floor=0.0)
    action_stats_exact = agg_action.finalize(std_floor=0.0)

    state_stats_norm = agg_state.finalize(std_floor=1e-6)
    state56_stats_norm = agg_state56.finalize(std_floor=1e-6)
    action_stats_norm = agg_action.finalize(std_floor=1e-6)

    image_stats_lerobot: dict[str, dict[str, Any]] = {}
    for cam in cfg.vla_contract.cameras:
        cam_key = _cam_export_name(cam, cfg.vla_contract, cfg.openpi_compat)
        image_stats_lerobot[f"observation.images.{cam_key}"] = agg_images[
            cam
        ].finalize_lerobot()

    # 1. meta/tasks.jsonl
    tasks_lines = [
        json.dumps({"task_index": tidx, "task": prompt}, ensure_ascii=False)
        for prompt, tidx in sorted(task_to_idx.items(), key=lambda kv: kv[1])
    ]
    _atomic_write_text(meta_dir / "tasks.jsonl", "\n".join(tasks_lines) + "\n")

    # 2. meta/episodes.jsonl & meta/episodes_stats.jsonl
    ep_lines: list[str] = []
    ep_stat_lines: list[str] = []
    for r in ordered_results:
        ep_row = {
            "episode_index": int(r["episode_index"]),
            "tasks": [r["task_prompt"]],
            "length": int(r["num_steps"]),
            "parent_episode_id": r["parent_episode_id"],
            "split": r["split"],
            "skill": r["skill"],
            "thermal_state": r["thermal_state"],
            "adhesion_level": r["adhesion_level"],
            "recovery_kind": r["recovery_kind"],
            "dr_copy_idx": int(r["dr_copy_idx"]),
            "broken_seams": int(r["broken_seams"]),
            "peak_ext_force_n": round(float(r["peak_ext_force_n"]), 3),
            "render_backend_used": r["render_backend_used"],
        }
        ep_lines.append(json.dumps(ep_row, ensure_ascii=False))
        ep_stat_lines.append(
            json.dumps(
                {"episode_index": int(r["episode_index"]), "stats": r["ep_stats"]},
                ensure_ascii=False,
            )
        )
    _atomic_write_text(meta_dir / "episodes.jsonl", "\n".join(ep_lines) + "\n")
    _atomic_write_text(
        meta_dir / "episodes_stats.jsonl", "\n".join(ep_stat_lines) + "\n"
    )

    # 3. meta/stats.json (train-only exact stats + real measured image channel stats)
    meta_stats: dict[str, Any] = {
        "observation.state": state_stats_exact,
        "observation.state_full56": state56_stats_exact,
        "action": action_stats_exact,
    }
    meta_stats.update(image_stats_lerobot)
    _atomic_write_json(meta_dir / "stats.json", meta_stats)

    # 4. Root norm_stats.json (OpenPI-compatible, train-only, safe std floor).
    # Every value under "norm_stats" must match OpenPI NormStats (mean/std/q01/q99);
    # image channel summaries live at top-level "image_stats" (and meta/stats.json).
    norm_stats_payload = {
        "norm_stats": {
            "state": {k: state_stats_norm[k] for k in ("mean", "std", "q01", "q99")},
            "state_full56": {
                k: state56_stats_norm[k] for k in ("mean", "std", "q01", "q99")
            },
            "actions": {k: action_stats_norm[k] for k in ("mean", "std", "q01", "q99")},
        },
        "image_stats": image_stats_lerobot,
        "computed_on_split": "train" if train_results else "all",
        "num_train_episodes": len(train_results),
        "num_train_frames": int(agg_state.count),
    }
    _atomic_write_json(lerobot_dir / "norm_stats.json", norm_stats_payload)

    # 5. meta/info.json (standard slice-format splits, actual codec & data_format, frozen contract)
    fps_int = int(round(cfg.vla_contract.policy_hz))
    out_w, out_h = (
        int(cfg.vla_contract.image_size[0]),
        int(cfg.vla_contract.image_size[1]),
    )
    features: dict[str, Any] = {
        "observation.state": {
            "dtype": "float32",
            "shape": [export_state_dim],
            "names": export_state_names,
        },
        "observation.state_full56": {
            "dtype": "float32",
            "shape": [cfg.vla_contract.state_dim_full],
            "names": STATE_NAMES_56,
        },
        "action": {
            "dtype": "float32",
            "shape": [cfg.vla_contract.action_dim],
            "names": ACTION_NAMES_16,
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
        "phase_id": {"dtype": "int64", "shape": [1], "names": None},
        "next.done": {"dtype": "bool", "shape": [1], "names": None},
    }
    for cam in cfg.vla_contract.cameras:
        cam_key = _cam_export_name(cam, cfg.vla_contract, cfg.openpi_compat)
        features[f"observation.images.{cam_key}"] = {
            "dtype": "video",
            "shape": [out_h, out_w, 3],
            "names": ["height", "width", "channel"],
            "video_info": {
                "video.fps": float(cfg.vla_contract.policy_hz),
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }

    n_total_ep = len(ordered_results)
    n_train_ep = len(train_results)
    n_val_ep = len(val_results)
    splits_dict: dict[str, str] = {"train": f"0:{n_train_ep}"}
    if n_val_ep > 0:
        splits_dict["val"] = f"{n_train_ep}:{n_total_ep}"

    backends_used = sorted({str(r["render_backend_used"]) for r in ordered_results})
    backend_summary = (
        backends_used[0] if len(backends_used) == 1 else ",".join(backends_used)
    )

    robot_type = (
        "cruzr_s2_0980"
        if station_spec.kind == StationKind.FRONT_95CM
        else "cruzr_s2_6214"
    )
    data_ext = "parquet" if use_parquet else "h5"
    info_payload = {
        "codebase_version": "v2.1",
        "robot_type": robot_type,
        "total_episodes": n_total_ep,
        "total_frames": running_global_idx,
        "total_tasks": len(task_to_idx),
        "total_videos": n_total_ep * len(cfg.vla_contract.cameras),
        "total_chunks": (n_total_ep + chunks_size - 1) // chunks_size,
        "chunks_size": chunks_size,
        "fps": fps_int,
        "splits": splits_dict,
        "data_format": data_format,
        "pyarrow_available": use_parquet,
        "video_codec": "h264",
        "data_path": f"data/chunk-{{episode_chunk:03d}}/episode_{{episode_index:06d}}.{data_ext}",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "contract_version": cfg.vla_contract.contract_version,
        "stereo_top_crop_frac": float(cfg.vla_contract.stereo_top_crop_frac),
        "stereo_bottom_crop_frac": float(cfg.vla_contract.stereo_bottom_crop_frac),
        "stereo_side_crop_frac": float(cfg.vla_contract.stereo_side_crop_frac),
        "ft_canonical_frame": str(cfg.vla_contract.ft_canonical_frame),
        "ft_gravity_compensated": bool(cfg.vla_contract.ft_gravity_compensated),
        "openpi_compat": bool(cfg.openpi_compat),
        "render_backend_requested": cfg.visual_dr.render_backend,
        "render_backend_used": backend_summary,
        "features": features,
    }
    _atomic_write_json(meta_dir / "info.json", info_payload)

    # Verify zero parent leakage explicitly
    train_parents = {r["parent_episode_id"] for r in train_results}
    val_parents = {r["parent_episode_id"] for r in val_results}
    leak_parents = train_parents & val_parents
    if leak_parents:
        raise RuntimeError(
            f"Parent episode split leakage detected: {sorted(map(str, leak_parents))}"
        )

    wall_s = max(1e-6, time.perf_counter() - t_wall_start)
    total_video_bytes = sum(int(r["video_bytes"]) for r in ordered_results)
    total_data_bytes = sum(int(r["data_bytes"]) for r in ordered_results)
    meta_bytes = sum(p.stat().st_size for p in meta_dir.rglob("*") if p.is_file())
    if (lerobot_dir / "norm_stats.json").is_file():
        meta_bytes += (lerobot_dir / "norm_stats.json").stat().st_size
    total_disk_mb = (total_video_bytes + total_data_bytes + meta_bytes) / (
        1024.0 * 1024.0
    )
    peak_ram_mb = max(
        [_peak_rss_mb()] + [float(r["worker_peak_rss_mb"]) for r in ordered_results]
    )
    policy_fps = running_global_idx / wall_s
    cam_renders_per_s = (running_global_idx * len(cfg.vla_contract.cameras)) / wall_s

    manifest = {
        "out_dir": str(out_dir),
        "lerobot_dir": str(lerobot_dir),
        "input_tapes": len(sorted_tapes),
        "accepted_tapes": len(accepted_headers),
        "skipped_unsafe_tapes": len(skipped_unsafe),
        "skipped_empty_tapes": len(skipped_empty),
        "num_dr_copies": num_copies,
        "total_episodes": n_total_ep,
        "train_episodes": n_train_ep,
        "val_episodes": n_val_ep,
        "train_parents": len(train_parents),
        "val_parents": len(val_parents),
        "parent_leakage_count": 0,
        "total_frames": running_global_idx,
        "total_tasks": len(task_to_idx),
        "wall_time_s": round(wall_s, 3),
        "policy_fps": round(policy_fps, 2),
        "cam_renders_per_s": round(cam_renders_per_s, 2),
        "pass2_workers": effective_workers,
        "render_backend_requested": cfg.visual_dr.render_backend,
        "render_backend_used": backend_summary,
        "fallback_triggered": any(
            bool(r["fallback_triggered"]) for r in ordered_results
        ),
        "data_format": data_format,
        "pyarrow_available": use_parquet,
        "video_codec": "h264",
        "total_disk_mb": round(total_disk_mb, 3),
        "video_disk_mb": round(total_video_bytes / (1024.0 * 1024.0), 3),
        "data_disk_mb": round(total_data_bytes / (1024.0 * 1024.0), 3),
        "peak_ram_mb": round(peak_ram_mb, 1),
    }
    _atomic_write_json(out_dir / "manifest_pass2.json", manifest)
    return manifest


def verify_lerobot_v21_export(lerobot_dir: Path | str) -> dict[str, Any]:
    """Round-trip verify exported LeRobot v2.1 metadata, tabular files, MP4 streams, and zero leakage."""
    root = Path(lerobot_dir)
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    stats = json.loads((root / "meta" / "stats.json").read_text(encoding="utf-8"))
    norm = json.loads((root / "norm_stats.json").read_text(encoding="utf-8"))[
        "norm_stats"
    ]
    episodes = [
        json.loads(line)
        for line in (root / "meta" / "episodes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    tasks = [
        json.loads(line)
        for line in (root / "meta" / "tasks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    assert info["codebase_version"] == "v2.1"
    assert info["video_codec"] == "h264"
    assert 0.0 <= float(info["stereo_top_crop_frac"]) < 0.5
    assert "stereo_bottom_crop_frac" in info
    assert 0.0 <= float(info["stereo_bottom_crop_frac"]) < 0.5
    assert 0.0 <= float(info["stereo_side_crop_frac"]) < 0.49
    assert info["ft_canonical_frame"] == "real_sensor_env_on_tool"
    assert info["ft_gravity_compensated"] is True
    assert len(episodes) == int(info["total_episodes"])
    assert len(tasks) == int(info["total_tasks"])

    # Verify zero parent leakage
    train_parents = {e["parent_episode_id"] for e in episodes if e["split"] == "train"}
    val_parents = {e["parent_episode_id"] for e in episodes if e["split"] == "val"}
    assert not (train_parents & val_parents), "Parent split leakage detected"

    # Verify real measured image stats (no 0.5 / 0.25 placeholder)
    video_keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    assert len(video_keys) == 3
    for vk in video_keys:
        im_s = stats[vk]
        means = [float(x[0][0]) for x in im_s["mean"]]
        stds = [float(x[0][0]) for x in im_s["std"]]
        assert all(0.0 <= m <= 1.0 for m in means)
        assert not (
            all(abs(m - 0.5) < 1e-6 for m in means)
            and all(abs(s - 0.25) < 1e-6 for s in stds)
        ), f"Placeholder 0.5/0.25 image stats detected for {vk}"

    # Verify OpenPI-compatible norm_stats (no nested "images" dict; every entry has finite arrays & std > 0)
    assert "images" not in norm, (
        "Nested 'images' dict inside norm_stats breaks openpi.shared.normalize.load()"
    )
    for nk, nval in norm.items():
        assert isinstance(nval, dict), (
            f"norm[{nk}] must be a NormStats dict, got {type(nval).__name__}"
        )
        for sk in ("mean", "std", "q01", "q99"):
            assert sk in nval, f"norm[{nk}] missing required OpenPI key {sk!r}"
            vec = np.asarray(nval[sk], dtype=np.float64)
            assert vec.ndim == 1 and vec.size > 0, (
                f"norm[{nk}][{sk}] must be a non-empty 1-D vector"
            )
            assert np.all(np.isfinite(vec)), f"Non-finite norm[{nk}][{sk}]"
        assert np.all(np.asarray(nval["std"], dtype=np.float64) > 0.0), (
            f"Non-positive std in norm[{nk}]"
        )

    state_dim = int(info["features"]["observation.state"]["shape"][0])
    for nk, dim in (("state", state_dim), ("state_full56", 56), ("actions", 16)):
        assert set(norm[nk].keys()) == {"mean", "std", "q01", "q99"}, (
            f"norm[{nk}] keys must match OpenPI NormStats, got {sorted(norm[nk])}"
        )
        for sk in ("mean", "std", "q01", "q99"):
            vec = np.asarray(norm[nk][sk], dtype=np.float64)
            assert vec.shape == (dim,), (
                f"norm[{nk}][{sk}] shape {vec.shape} != ({dim},)"
            )
            assert np.all(np.isfinite(vec)), f"Non-finite norm[{nk}][{sk}]"
        assert np.all(np.asarray(norm[nk]["std"]) > 0.0), (
            f"Non-positive std in norm[{nk}]"
        )

    # Verify every tabular episode & video file
    data_fmt = str(info["data_format"])
    assert data_fmt in ("parquet", "hdf5_fallback", "hdf5"), (
        f"Unexpected data_format {data_fmt!r}"
    )
    chunks_size = int(info["chunks_size"])
    total_frames = 0
    for ep in episodes:
        ep_idx = int(ep["episode_index"])
        chunk_idx = ep_idx // chunks_size
        n_rows = int(ep["length"])
        ext = "parquet" if data_fmt == "parquet" else "h5"
        dpath = root / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{ep_idx:06d}.{ext}"
        assert dpath.is_file(), f"Missing tabular file {dpath}"
        if data_fmt == "parquet":
            assert _pq is not None
            tbl = _pq.read_table(dpath)
            assert tbl.num_rows == n_rows
            st = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
            ac = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
        else:
            with h5py.File(dpath, "r") as f:
                st = np.asarray(f["observation.state"][:], dtype=np.float32)
                ac = np.asarray(f["action"][:], dtype=np.float32)
        assert st.shape == (n_rows, state_dim) and np.all(np.isfinite(st))
        assert ac.shape == (n_rows, 16) and np.all(np.isfinite(ac))

        for vk in video_keys:
            vpath = (
                root
                / "videos"
                / f"chunk-{chunk_idx:03d}"
                / vk
                / f"episode_{ep_idx:06d}.mp4"
            )
            assert vpath.is_file(), f"Missing video {vpath}"
            vinfo = verify_mp4_stream(vpath)
            assert vinfo["frames"] == n_rows, (
                f"{vpath}: frames {vinfo['frames']} != {n_rows}"
            )
            exp_h, exp_w = info["features"][vk]["shape"][:2]
            assert vinfo["size"] == (exp_w, exp_h), (
                f"{vpath}: size {vinfo['size']} != {(exp_w, exp_h)}"
            )
            assert "h264" in vinfo["codec"].lower(), (
                f"{vpath}: codec {vinfo['codec']} is not h264"
            )
        total_frames += n_rows

    assert total_frames == int(info["total_frames"])
    return {
        "verified": True,
        "total_episodes": len(episodes),
        "total_frames": total_frames,
        "data_format": data_fmt,
        "train_parents": len(train_parents),
        "val_parents": len(val_parents),
        "parent_leakage_count": 0,
    }
