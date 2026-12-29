# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Zero-Torch, Zero-MuJoCo 6214 station deployment client with ROS2 bridge and independent safety guard."""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import signal
import threading
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
from PIL import Image as _PILImage

from feibian.tank_deflash.real2sim.mcap_loader import (
    DEFAULT_WRIST_INTRINSICS_PATH,
    D405WristUndistorter,
)

logger = logging.getLogger("cruzr6214.station_deploy")

_CV2_CACHE: tuple[bool, Any] = (False, None)
_MUJOCO_GRAV_CACHE: dict[
    tuple[str, float], tuple[Any, Any, list[int], list[int], np.ndarray]
] = {}


def _get_cv2() -> Any:
    """Lazily import optional OpenCV without failing module import when absent."""
    global _CV2_CACHE
    loaded, mod = _CV2_CACHE
    if not loaded:
        try:
            import cv2 as _cv2_mod

            mod = _cv2_mod
        except Exception:
            mod = None
        _CV2_CACHE = (True, mod)
    return mod


# Frozen contract constants duplicated cleanly so this module has ZERO torch/mujoco imports.
CONTRACT_VERSION_20 = "2.0-real2sim2real"
CONTRACT_VERSION_21 = "2.1-batch-datagen"
EXPECTED_CONTRACT_VERSION = CONTRACT_VERSION_20
EXPECTED_CONTRACT_VERSIONS: tuple[str, ...] = (
    CONTRACT_VERSION_20,
    CONTRACT_VERSION_21,
)
EXPECTED_CONTROL_HZ = 25
EXPECTED_STATE_DIM = 56
EXPECTED_STATE_DIM_21 = 28
EXPECTED_ACTION_DIM = 16
EXPECTED_IMAGE_SIZE = (224, 224)
CAMERAS_20: tuple[str, ...] = ("head_cam", "L_wrist_cam", "R_wrist_cam")
CAMERAS_21: tuple[str, ...] = ("cam_high", "wrist_left", "wrist_right")
EXPECTED_CAMERAS = CAMERAS_20
CAMERA_MAP_20_TO_21: dict[str, str] = {
    "head_cam": "cam_high",
    "L_wrist_cam": "wrist_left",
    "R_wrist_cam": "wrist_right",
}
CAMERA_MAP_21_TO_20: dict[str, str] = {v: k for k, v in CAMERA_MAP_20_TO_21.items()}
STATE_28_INDICES: tuple[int, ...] = (
    tuple(range(0, 14)) + (42, 43) + tuple(range(44, 56))
)
PHASE4_ARM_KP_14 = (150.0, 150.0, 130.0, 150.0, 95.0, 130.0, 95.0) * 2
PHASE4_ARM_KD_14 = (24.0, 24.0, 18.0, 22.0, 14.0, 18.0, 14.0) * 2
PHASE4_ARM_TORQUE_LIMIT_14 = (50.0, 50.0, 45.0, 45.0, 20.0, 20.0, 20.0) * 2
PHASE4_ARM_QD_LIMIT_14 = (2.5, 2.5, 2.5, 2.5, 3.5, 3.5, 3.5) * 2
VEL_FF_CONTACT_FORCE_THRESHOLD_N = 4.0
DEFAULT_ARM_MASS_SCALE = (
    1.0908  # Calibrated 6214 arm mass ratio (eliminates 2.752 Nm gravity FF bias)
)
DEFAULT_GRIPPER_VEL_MPS = (
    0.1623  # Matches calibrated sim gripper ramp speed (162.3 mm/s)
)
# Cruzr S2 per-arm URDF/MJCF joint limits [sh_pit, sh_rol, sh_yaw, elb_rol, elb_yaw, wr_pit, wr_rol]
ARM_JOINT_LOWER_7 = (-2.8623, -1.8850, -2.9322, -2.6529, -2.9322, -1.6580, -2.0245)
ARM_JOINT_UPPER_7 = (2.8623, 0.1222, 2.9322, 0.0349, 2.9322, 1.6580, 2.0245)
DEFAULT_FT_GRAVITY_JSON = (
    Path(__file__).resolve().parent / "calib" / "ft_gravity_6214.json"
)
DEFAULT_STEREO_CALIB_JSON = Path("/etc/walker/calibration/stereo/stereo_params.json")
DEFAULT_WRIST_INTRINSICS_JSON = DEFAULT_WRIST_INTRINSICS_PATH
DEFAULT_TASK_PROMPT = (
    "stabilize the G426 fuel tank with silicone pad and peel off the HDPE flash"
)
SKILL_PROMPTS_21: dict[str, str] = {
    "peel_long_fixed": (
        "stabilize the SX12-2 fuel tank with the silicone pad and peel off the long HDPE flash"
    ),
    "peel_short_fixed": (
        "stabilize the SX12-2 fuel tank with the silicone pad and peel off the short HDPE flash"
    ),
    "align_south_fixed": (
        "align the SX12-2 fuel tank into the south deflashing workspace using bimanual silicone pads"
    ),
    "full_station_cycle": (
        "align the SX12-2 fuel tank, stabilize with the silicone pad, and peel off both long and short HDPE flash"
    ),
    "recovery_peel": (
        "recover grasp alignment, stabilize the SX12-2 fuel tank, and cleanly peel off the HDPE flash"
    ),
    "funnel_south_drop": (
        "funnel the dropped SX12-2 fuel tank into the south long-flash feasible basin using bimanual silicone pads"
    ),
    "funnel_west_align": (
        "funnel the skewed SX12-2 fuel tank into the west short-flash feasible basin using bimanual silicone pads"
    ),
    "flash_pull_west_align": (
        "pull the short HDPE flash from the west corridor to rotate and align the SX12-2 fuel tank into the west deflashing basin without touching the tank hull"
    ),
    "flash_pull_south_align": (
        "pull the long HDPE flash from the south corridor to align the dropped SX12-2 fuel tank into the south deflashing basin without touching the tank hull"
    ),
    "peel_short_west": (
        "stabilize the SX12-2 fuel tank from the west corridor with the silicone pad and peel off the short HDPE flash in two stages"
    ),
    "chained_south_cycle": (
        "funnel the dropped SX12-2 fuel tank into the south basin, stabilize with the silicone pad, and peel off the long HDPE flash"
    ),
    "chained_west_cycle": (
        "funnel the skewed SX12-2 fuel tank into the west basin, stabilize with the silicone pad, and peel off the short HDPE flash"
    ),
    "chained_west_flash_pull_cycle": (
        "pull the short HDPE flash from the west corridor to align the SX12-2 fuel tank without touching the hull, then stabilize with the silicone pad and peel off the short HDPE flash"
    ),
    "chained_south_flash_pull_cycle": (
        "pull the long HDPE flash from the south corridor to align the dropped SX12-2 fuel tank without touching the hull, then stabilize with the silicone pad and peel off the long HDPE flash"
    ),
}
DEFAULT_TASK_PROMPT_21 = SKILL_PROMPTS_21["peel_long_fixed"]


@dataclass(frozen=True)
class ContractProfile:
    """Canonical VLA observation/action wire contract shared across datagen, eval, and deploy."""

    contract_version: str
    state_dim: int
    action_dim: int
    cameras: tuple[str, ...]
    image_size: tuple[int, int] = EXPECTED_IMAGE_SIZE
    control_hz: int = EXPECTED_CONTROL_HZ
    default_task_prompt: str = DEFAULT_TASK_PROMPT


CONTRACT_PROFILES: dict[str, ContractProfile] = {
    CONTRACT_VERSION_20: ContractProfile(
        contract_version=CONTRACT_VERSION_20,
        state_dim=EXPECTED_STATE_DIM,
        action_dim=EXPECTED_ACTION_DIM,
        cameras=CAMERAS_20,
        default_task_prompt=DEFAULT_TASK_PROMPT,
    ),
    CONTRACT_VERSION_21: ContractProfile(
        contract_version=CONTRACT_VERSION_21,
        state_dim=EXPECTED_STATE_DIM_21,
        action_dim=EXPECTED_ACTION_DIM,
        cameras=CAMERAS_21,
        default_task_prompt=DEFAULT_TASK_PROMPT_21,
    ),
}


def pack_obs_for_contract(
    state_vec: np.ndarray,
    images_rgb: dict[str, np.ndarray],
    profile: ContractProfile,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Pack proprioceptive state and RGB camera dict to match ``profile`` on the wire."""
    arr = np.asarray(state_vec, dtype=np.float32).ravel()
    if arr.size == profile.state_dim:
        state_out = arr
    elif arr.size == EXPECTED_STATE_DIM and profile.state_dim == EXPECTED_STATE_DIM_21:
        state_out = arr[list(STATE_28_INDICES)].astype(np.float32, copy=False)
    else:
        raise ValueError(
            f"State vector length {arr.size} incompatible with {profile.contract_version} "
            f"(expected {profile.state_dim} or {EXPECTED_STATE_DIM})"
        )

    if set(profile.cameras).issubset(images_rgb.keys()):
        imgs_out = {cam: images_rgb[cam] for cam in profile.cameras}
    else:
        cmap = (
            CAMERA_MAP_20_TO_21
            if profile.cameras == CAMERAS_21
            else CAMERA_MAP_21_TO_20
        )
        remapped = {cmap.get(k, k): v for k, v in images_rgb.items()}
        missing = [c for c in profile.cameras if c not in remapped]
        if missing:
            raise KeyError(
                f"Missing required cameras {missing} for {profile.contract_version} "
                f"(provided: {sorted(images_rgb.keys())})"
            )
        imgs_out = {cam: remapped[cam] for cam in profile.cameras}
    return state_out, imgs_out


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


# Exact kinematic + inertial chain from cruzr_s2_latest_gripper.xml for pure-NumPy static gravity FF.
# Each entry is (pos_xyz, quat_wxyz, joint_idx_in_20_or_None, mass_kg, ipos_xyz, is_arm_body).
_GRAV_TORSO_CHAIN: tuple[
    tuple[
        tuple[float, float, float],
        tuple[float, float, float, float],
        int | None,
        float,
        tuple[float, float, float],
        bool,
    ],
    ...,
] = (
    (
        (0.0, 0.0, 0.281),
        (0.70710528, 0.0, 0.0, 0.70710828),
        None,
        1.33541,
        (-0.00947714, 0.0, -0.0407742),
        False,
    ),
    (
        (0.0, 0.0, 0.0),
        (0.499998, 0.5, -0.500002, -0.5),
        0,
        14.51700,
        (0.0, 0.138, -0.0171664),
        False,
    ),
    (
        (0.0, 0.276, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        1,
        2.20592,
        (-3.61e-06, 0.126283, 0.0132127),
        False,
    ),
    (
        (0.0, 0.255, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        2,
        3.13684,
        (-2.099e-05, 0.0204149, -0.00839089),
        False,
    ),
    (
        (0.0, 0.0855, 0.0),
        (0.70710528, 0.70710828, 0.0, 0.0),
        3,
        2.38676,
        (0.0001272, -0.0019225, -0.0513928),
        False,
    ),
    (
        (0.0, -0.0046, -0.373136),
        (3e-08, 1.0, 0.0, 0.0),
        None,
        10.06160,
        (-0.00157044, -0.000402, -0.0654658),
        False,
    ),
)
# Combined symmetric parallel-finger pair in pgc_base_link frame (invariant to symmetric slide opening).
_PGC_FINGER_PAIR_MASS_KG = 0.4856
_PGC_FINGER_PAIR_COM_IN_PGC = (-0.019313015, 0.0, 0.19250041)

_GRAV_ARM_CHAINS: dict[
    str,
    tuple[
        tuple[
            tuple[float, float, float],
            tuple[float, float, float, float],
            int | None,
            float,
            tuple[float, float, float],
            bool,
        ],
        ...,
    ],
] = {
    "L": (
        (
            (0.0, 0.15387, 0.0),
            (0.45451831, 0.54167636, -0.54167436, 0.45452031),
            None,
            0.00010,
            (0.0, 0.0, 0.0),
            True,
        ),
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            4,
            0.98147,
            (0.000221, -0.0050932, -0.05263),
            True,
        ),
        (
            (0.0, 0.0, -0.06),
            (0.70710528, -0.70710828, 0.0, 0.0),
            5,
            0.53957,
            (-0.036346, 0.0019751, -0.0052697),
            True,
        ),
        (
            (-0.083, 0.0, 0.0),
            (0.499998, -0.5, -0.500002, 0.5),
            6,
            1.99760,
            (-0.00899, 0.00278, 0.1286),
            True,
        ),
        (
            (-0.019993, 0.0, 0.213),
            (0.70710528, -0.70710828, 0.0, 0.0),
            7,
            0.66750,
            (0.0085304, -0.05741, 0.00089275),
            True,
        ),
        (
            (0.019993, -0.10368, 0.0),
            (0.70710528, 0.70710828, 0.0, 0.0),
            8,
            0.87457,
            (0.00097407, 0.00017933, 0.045777),
            True,
        ),
        (
            (0.0, 0.0, 0.11832),
            (-2.6e-06, 0.70710528, -2.6e-06, -0.70710828),
            9,
            1.31450,
            (-0.038445, -0.0048559, -0.0047721),
            True,
        ),
        (
            (-0.076, 0.0, 0.0),
            (0.5, -0.500002, 0.499998, 0.5),
            10,
            0.15210,
            (-4.59e-06, 0.017056, -0.0007487),
            True,
        ),
        (
            (0.0, 0.07712, 0.0),
            (0.499998, -0.5, 0.5, 0.500002),
            None,
            0.17000,
            (0.00018615, 2.11e-06, -0.011066),
            True,
        ),
        (
            (0.0, 0.0, 0.0),
            (0.70710528, 0.0, 0.0, 0.70710828),
            None,
            1.45240,
            (0.01921819, -0.0023225, 0.10834348),
            True,
        ),
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            None,
            _PGC_FINGER_PAIR_MASS_KG,
            _PGC_FINGER_PAIR_COM_IN_PGC,
            True,
        ),
    ),
    "R": (
        (
            (0.0, -0.15387, 0.0),
            (-0.45452422, 0.54167126, 0.54167626, 0.45451822),
            None,
            0.00010,
            (0.0, 0.0, 0.0),
            True,
        ),
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            11,
            0.98273,
            (-8.87e-05, 0.0050444, -0.052623),
            True,
        ),
        (
            (0.0, 0.0, -0.06),
            (0.70710528, -0.70710828, 0.0, 0.0),
            12,
            0.54340,
            (-0.036091, 0.0019662, 0.0053449),
            True,
        ),
        (
            (-0.083, 0.0, 0.0),
            (0.50497919, -0.49496919, -0.50498219, 0.49496919),
            13,
            1.99650,
            (-0.0090557, -0.0029797, 0.12863),
            True,
        ),
        (
            (-0.019989, -0.00040028, 0.213),
            (0.70706984, -0.70707284, -0.00707909, 0.00707907),
            14,
            0.68337,
            (0.0083606, -0.0579, -0.00065816),
            True,
        ),
        (
            (0.019993, -0.10368, 0.0),
            (0.70710528, 0.70710828, 0.0, 0.0),
            15,
            0.87457,
            (-0.00097407, -0.00017922, 0.045777),
            True,
        ),
        (
            (0.0, 0.0, 0.11832),
            (-2.6e-06, 0.70710528, -2.6e-06, -0.70710828),
            16,
            1.31450,
            (-0.038445, 0.0048559, 0.0047721),
            True,
        ),
        (
            (-0.076, 0.0, 0.0),
            (0.5, -0.500002, 0.499998, 0.5),
            17,
            0.15210,
            (4.63e-06, 0.017056, 0.0007487),
            True,
        ),
        (
            (0.0, 0.07712, 0.0),
            (0.499998, -0.5, 0.5, 0.500002),
            None,
            0.17000,
            (-0.00018615, -2.11e-06, -0.011066),
            True,
        ),
        (
            (0.0, 0.0, 0.0),
            (0.70710528, 0.0, 0.0, 0.70710828),
            None,
            1.45240,
            (0.01921819, 0.0023225, 0.10834348),
            True,
        ),
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            None,
            _PGC_FINGER_PAIR_MASS_KG,
            _PGC_FINGER_PAIR_COM_IN_PGC,
            True,
        ),
    ),
}


def _resolve_scale_14(scale: float | Sequence[float]) -> np.ndarray:
    if isinstance(scale, (int, float, np.floating, np.integer)):
        return np.full(14, float(scale), dtype=np.float64)
    arr = np.asarray(scale, dtype=np.float64).ravel()
    if arr.size == 7:
        return np.concatenate([arr, arr])
    if arr.size == 14:
        return arr
    raise ValueError(
        f"Expected scalar, 7-vector, or 14-vector scale; got shape {arr.shape}"
    )


def _compute_arm_gravity_ff_mujoco(
    q20: np.ndarray,
    robot_xml: Path,
    arm_mass_scale: float,
) -> np.ndarray:
    import mujoco

    key = (str(robot_xml.resolve()), round(float(arm_mass_scale), 6))
    ctx = _MUJOCO_GRAV_CACHE.get(key)
    if ctx is None:
        model = mujoco.MjModel.from_xml_path(str(robot_xml))
        if abs(float(arm_mass_scale) - 1.0) > 1e-6:
            for bid in range(model.nbody):
                bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                if bn.startswith(("L_", "R_")) and model.body_mass[bid] > 0.0:
                    model.body_mass[bid] *= float(arm_mass_scale)
                    model.body_inertia[bid] *= float(arm_mass_scale)
        data = mujoco.MjData(model)
        mujoco.mj_setConst(model, data)
        qadr = [
            int(
                model.jnt_qposadr[
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                ]
            )
            for jn in REAL_JOINT_NAMES_20
        ]
        arm_dofs = [
            int(
                model.jnt_dofadr[
                    mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_JOINT, REAL_JOINT_NAMES_20[i]
                    )
                ]
            )
            for i in ARM_IDS_14
        ]
        tau_buf = np.zeros(model.nv, dtype=np.float64)
        ctx = (model, data, qadr, arm_dofs, tau_buf)
        _MUJOCO_GRAV_CACHE[key] = ctx

    model, data, qadr, arm_dofs, tau_buf = ctx
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    for i, qa in enumerate(qadr):
        data.qpos[qa] = float(q20[i])
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_rne(model, data, 0, tau_buf)
    return tau_buf[arm_dofs].copy()


def _compute_arm_gravity_ff_analytical(
    q20: np.ndarray,
    arm_mass_scale: float,
    g_z: float = -9.81,
) -> np.ndarray:
    """Compute exact Cruzr S2 static gravity holding torque (14,) in pure NumPy."""
    p = np.zeros(3, dtype=np.float64)
    r_mat = np.eye(3, dtype=np.float64)
    for pos, quat, jidx, _, _, _ in _GRAV_TORSO_CHAIN:
        p = p + r_mat @ np.asarray(pos, dtype=np.float64)
        r_mat = r_mat @ _quat_to_rotmat(np.asarray(quat, dtype=np.float64))
        if jidx is not None:
            ang = float(q20[jidx])
            c_a, s_a = math.cos(ang), math.sin(ang)
            r_mat = r_mat @ np.array(
                [[c_a, -s_a, 0.0], [s_a, c_a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
            )
    p_torso = p
    r_torso = r_mat
    g_world = np.array([0.0, 0.0, float(g_z)], dtype=np.float64)

    tau_14 = np.zeros(14, dtype=np.float64)
    for arm_offset, side in ((0, "L"), (7, "R")):
        p_cur = p_torso.copy()
        r_cur = r_torso.copy()
        joint_origins: list[tuple[int, np.ndarray, np.ndarray]] = []
        link_coms: list[tuple[int, float, np.ndarray]] = []
        for idx, (pos, quat, jidx, mass_kg, ipos, is_arm) in enumerate(
            _GRAV_ARM_CHAINS[side]
        ):
            p_cur = p_cur + r_cur @ np.asarray(pos, dtype=np.float64)
            r_cur = r_cur @ _quat_to_rotmat(np.asarray(quat, dtype=np.float64))
            if jidx is not None:
                ang = float(q20[jidx])
                c_a, s_a = math.cos(ang), math.sin(ang)
                r_cur = r_cur @ np.array(
                    [[c_a, -s_a, 0.0], [s_a, c_a, 0.0], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                joint_origins.append((idx, p_cur.copy(), r_cur[:, 2].copy()))
            eff_mass = float(mass_kg) * (float(arm_mass_scale) if is_arm else 1.0)
            p_com = p_cur + r_cur @ np.asarray(ipos, dtype=np.float64)
            link_coms.append((idx, eff_mass, p_com))

        for k, (j_chain_idx, p_j, u_j) in enumerate(joint_origins):
            tau_k = 0.0
            for b_chain_idx, m_b, p_com in link_coms:
                if b_chain_idx >= j_chain_idx:
                    # Holding torque counterbalancing gravity: -u_j . ((p_com - p_j) x (m_b * g))
                    tau_k -= float(np.dot(u_j, np.cross(p_com - p_j, m_b * g_world)))
            tau_14[arm_offset + k] = tau_k
    return tau_14


def compute_arm_gravity_ff(
    q_arm_14: np.ndarray,
    *,
    q_torso_4: np.ndarray | None = None,
    gravity_ff_scale: float | Sequence[float] = 1.0,
    arm_mass_scale: float = 1.0,
    torque_limit_14: Sequence[float] = PHASE4_ARM_TORQUE_LIMIT_14,
    robot_xml: Path | str | None = None,
    use_mujoco: bool = False,
) -> np.ndarray:
    """Compute clamped static gravity feedforward torque ``tau_ff`` (14,) for Cruzr S2 arms.

    Defaults to the pure-NumPy analytical Cruzr S2 chain (zero MuJoCo dependency on the
    station IPC) and optionally delegates to MuJoCo ``mj_rne`` when ``use_mujoco=True``
    or a custom ``robot_xml`` is provided.
    """
    q_arm = np.asarray(q_arm_14, dtype=np.float64).reshape(14)
    q20 = np.zeros(20, dtype=np.float64)
    if q_torso_4 is not None:
        q20[:4] = np.asarray(q_torso_4, dtype=np.float64).reshape(4)
    q20[4:18] = q_arm

    tau_raw: np.ndarray | None = None
    if use_mujoco or robot_xml is not None:
        xml_path = (
            Path(robot_xml)
            if robot_xml is not None
            else (
                Path(__file__).resolve().parents[1]
                / "assets"
                / "latest_gripper_scene"
                / "cruzr_s2_latest_gripper.xml"
            )
        )
        if xml_path.is_file():
            try:
                tau_raw = _compute_arm_gravity_ff_mujoco(q20, xml_path, arm_mass_scale)
            except Exception as exc:
                logger.warning(
                    "MuJoCo gravity FF unavailable (%s); using analytical Cruzr S2 model.",
                    exc,
                )
    if tau_raw is None:
        tau_raw = _compute_arm_gravity_ff_analytical(q20, arm_mass_scale=arm_mass_scale)

    scale_14 = _resolve_scale_14(gravity_ff_scale)
    lim_14 = np.asarray(torque_limit_14, dtype=np.float64).reshape(14)
    return np.clip(scale_14 * tau_raw, -lim_14, lim_14)


def compute_smooth_clamped_dq(
    q_cmd_14: np.ndarray,
    q_prev_14: np.ndarray,
    dt_s: float,
    *,
    ft_l_norm_n: float = 0.0,
    ft_r_norm_n: float = 0.0,
    contact_force_threshold_n: float = VEL_FF_CONTACT_FORCE_THRESHOLD_N,
    qd_limit_14: Sequence[float] = PHASE4_ARM_QD_LIMIT_14,
    max_step_rad: float = 0.35,
) -> np.ndarray:
    """Compute clamped finite-difference velocity FF ``dq``, zeroed per arm on >=4 N contact."""
    q_cmd = np.asarray(q_cmd_14, dtype=np.float64).reshape(14)
    q_prev = np.asarray(q_prev_14, dtype=np.float64).reshape(14)
    qd_lim = np.asarray(qd_limit_14, dtype=np.float64).reshape(14)
    dq_out = np.zeros(14, dtype=np.float64)
    if float(dt_s) <= 1e-6:
        return dq_out

    for sl, f_ext in (
        (slice(0, 7), float(ft_l_norm_n)),
        (slice(7, 14), float(ft_r_norm_n)),
    ):
        if f_ext >= float(contact_force_threshold_n):
            continue
        step = q_cmd[sl] - q_prev[sl]
        if float(np.max(np.abs(step))) > float(max_step_rad):
            continue
        dq_out[sl] = np.clip(step / float(dt_s), -qd_lim[sl], qd_lim[sl])
    return dq_out


def _resize_rgb(rgb: np.ndarray, out_wh: tuple[int, int]) -> np.ndarray:
    out_w, out_h = int(out_wh[0]), int(out_wh[1])
    if rgb.shape[1] == out_w and rgb.shape[0] == out_h:
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    cv2 = _get_cv2()
    if cv2 is not None:
        return cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
    resample = getattr(_PILImage, "Resampling", _PILImage).BILINEAR
    return np.asarray(
        _PILImage.fromarray(rgb, mode="RGB").resize((out_w, out_h), resample=resample),
        dtype=np.uint8,
    )


def unpack_ros_image_rgb(msg: Any) -> np.ndarray | None:
    """Unpack ROS2 ``sensor_msgs/Image`` respecting ``msg.step`` row stride into contiguous RGB."""
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0:
        return None
    enc = str(msg.encoding).lower()
    if enc in ("rgb8", "bgr8"):
        channels = 3
    elif enc in ("rgba8", "bgra8"):
        channels = 4
    else:
        return None

    row_bytes = w * channels
    step = int(getattr(msg, "step", 0) or 0)
    if step == 0:
        step = row_bytes
    if step < row_bytes:
        return None

    buf = np.frombuffer(msg.data, dtype=np.uint8)
    min_required = (h - 1) * step + row_bytes
    if len(buf) < min_required:
        return None

    if len(buf) >= h * step:
        rows = buf[: h * step].reshape(h, step)[:, :row_bytes]
    else:
        rows = np.empty((h, row_bytes), dtype=np.uint8)
        for r in range(h):
            off = r * step
            rows[r] = buf[off : off + row_bytes]
    img = rows.reshape(h, w, channels)
    if enc == "rgb8":
        rgb = img
    elif enc == "bgr8":
        rgb = img[:, :, ::-1]
    elif enc == "rgba8":
        rgb = img[:, :, :3]
    else:
        rgb = img[:, :, 2::-1]
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _numpy_bilinear_remap_rgb(
    rgb: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
) -> np.ndarray:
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


class StereoLeftStationUndistorter:
    """Station-aware stereo undistorter/cropper supporting 6214 ``camR`` and 0980 rectified streams."""

    def __init__(
        self,
        calib_json: Path = DEFAULT_STEREO_CALIB_JSON,
        top_crop_frac: float | None = None,
        side_crop_frac: float | None = None,
        *,
        bottom_crop_frac: float | None = None,
        cam_key: str | None = None,
        input_is_rectified: bool | None = None,
        use_publish_params_fov: bool = True,
        strict_undistort: bool = False,
    ) -> None:
        self._map1: np.ndarray | None = None
        self._map2: np.ndarray | None = None
        self._np_map_x: np.ndarray | None = None
        self._np_map_y: np.ndarray | None = None
        self._wh: tuple[int, int] | None = None
        self.cam_key: str = cam_key or "camR"
        self.input_is_rectified: bool = (
            bool(input_is_rectified) if input_is_rectified is not None else False
        )
        self.strict_undistort: bool = bool(strict_undistort)
        self.calib_loaded: bool = False
        self.undistort_active: bool = False
        self._warned_shape_mismatch: bool = False
        self.k_raw: np.ndarray | None = None
        self.dist: np.ndarray | None = None
        self.k_new: np.ndarray | None = None

        calib_path = Path(calib_json)
        raw: dict[str, Any] | None = None
        is_0980 = "0980" in calib_path.name.lower()
        w, h = 0, 0
        if calib_path.is_file():
            raw = json.loads(calib_path.read_text(encoding="utf-8"))
            self.calib_loaded = True
            pub = raw.get("publish_params") or {}
            if cam_key is not None:
                if cam_key not in raw:
                    raise KeyError(
                        f"Requested stereo cam_key={cam_key!r} missing from {calib_path} "
                        f"(available: {sorted(raw.keys())})"
                    )
                resolved_key = cam_key
            elif (
                isinstance(raw.get("left_cam_intrinsics_key"), str)
                and raw["left_cam_intrinsics_key"] in raw
            ):
                resolved_key = str(raw["left_cam_intrinsics_key"])
            elif bool(raw.get("publish_is_rectified", False)):
                resolved_key = "camL" if "camL" in raw else "camR"
            elif str(raw.get("version", "")) == "1.1.16" and "camR" in raw:
                # 6214 Probe 4 BA proved factory camL/camR are swapped (stereo_left uses camR).
                resolved_key = "camR"
            else:
                resolved_key = (
                    "camL" if "camL" in raw else ("left" if "left" in raw else "camR")
                )

            self.cam_key = resolved_key
            cl = raw[resolved_key]

            for src in (cl, raw, pub):
                sw, sh = src.get("width"), src.get("height")
                if sw is not None and sh is not None and int(sw) > 0 and int(sh) > 0:
                    w, h = int(sw), int(sh)
                    break
            if w <= 0 or h <= 0:
                cx_guess = float(cl.get("cx", pub.get("cx", 640.0)))
                cy_guess = float(cl.get("cy", pub.get("cy", 360.0)))
                w, h = (
                    (1920, 1536)
                    if (cx_guess > 800.0 or cy_guess > 600.0)
                    else (1280, 720)
                )
            self._wh = (w, h)

            is_rectified = (
                bool(raw.get("publish_is_rectified", pub.get("is_rectified", False)))
                if input_is_rectified is None
                else bool(input_is_rectified)
            )
            self.input_is_rectified = is_rectified
            is_0980 = is_0980 or (w == 1920 and h == 1536) or is_rectified
        else:
            logger.warning(
                "Stereo calibration JSON missing at %s; stereo undistortion is INACTIVE (cropping only).",
                calib_path,
            )
            if self.strict_undistort and not self.input_is_rectified:
                raise FileNotFoundError(
                    f"Stereo calibration JSON missing with strict_undistort=True: {calib_path}"
                )

        # Station-aware crop defaults: 0980 uses (top=0.15, bottom=0.10, side=0.0) when unconfigured,
        # while 6214 uses (top=0.28, bottom=0.0, side=0.298). Explicit args override cleanly.
        if (
            top_crop_frac is None
            and bottom_crop_frac is None
            and side_crop_frac is None
        ):
            vla_crops = (raw or {}).get("vla_contract") or {}
            if is_0980:
                self.top_crop_frac = float(vla_crops.get("stereo_top_crop_frac", 0.15))
                self.bottom_crop_frac = float(
                    vla_crops.get("stereo_bottom_crop_frac", 0.10)
                )
                self.side_crop_frac = float(vla_crops.get("stereo_side_crop_frac", 0.0))
            else:
                self.top_crop_frac = float(vla_crops.get("stereo_top_crop_frac", 0.28))
                self.bottom_crop_frac = float(
                    vla_crops.get("stereo_bottom_crop_frac", 0.0)
                )
                self.side_crop_frac = float(
                    vla_crops.get("stereo_side_crop_frac", 0.298)
                )
        else:
            self.top_crop_frac = (
                float(top_crop_frac)
                if top_crop_frac is not None
                else (0.15 if is_0980 else 0.28)
            )
            self.side_crop_frac = (
                float(side_crop_frac)
                if side_crop_frac is not None
                else (0.0 if is_0980 else 0.298)
            )
            self.bottom_crop_frac = (
                float(bottom_crop_frac) if bottom_crop_frac is not None else 0.0
            )

        if raw is None:
            return

        pub = raw.get("publish_params") or {}
        cl = raw[self.cam_key]

        if self.input_is_rectified:
            src = pub if (pub.get("fx") and pub.get("fy")) else cl
            k_rect = np.array(
                [
                    [float(src["fx"]), 0.0, float(src.get("cx", 0.5 * w))],
                    [0.0, float(src["fy"]), float(src.get("cy", 0.5 * h))],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            self.k_raw = k_rect
            self.k_new = k_rect.copy()
            self.dist = np.zeros(8, dtype=np.float64)
            self.undistort_active = False
            return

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
        if use_publish_params_fov and float(pub.get("fy", 0.0)) > 1.0:
            f_iso = float(pub["fy"])
        else:
            f_iso = float(fy)
        k_raw = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        k_new = np.array(
            [[f_iso, 0.0, 0.5 * w], [0.0, f_iso, 0.5 * h], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.k_raw = k_raw
        self.dist = dist
        self.k_new = k_new

        cv2 = _get_cv2()
        if cv2 is not None:
            self._map1, self._map2 = cv2.initUndistortRectifyMap(
                k_raw, dist, np.eye(3), k_new, (w, h), cv2.CV_16SC2
            )
            self.undistort_active = True
        else:
            k1, k2, p1, p2, k3, k4, k5, k6 = dist
            y0 = int(round(h * self.top_crop_frac))
            y1 = int(round(h * (1.0 - self.bottom_crop_frac)))
            x0 = int(round(w * self.side_crop_frac))
            x1 = int(round(w * (1.0 - self.side_crop_frac)))
            u_grid, v_grid = np.meshgrid(
                np.arange(x0, x1, dtype=np.float64),
                np.arange(y0, y1, dtype=np.float64),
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
            self._np_map_x = (fx * xd + cx).astype(np.float32)
            self._np_map_y = (fy * yd + cy).astype(np.float32)
            self.undistort_active = True

    @property
    def raw_size(self) -> tuple[int, int] | None:
        return self._wh

    @property
    def full_fovy_deg(self) -> float:
        if self._wh is None or self.k_new is None:
            return 0.0
        return math.degrees(
            2.0 * math.atan(0.5 * self._wh[1] / float(self.k_new[1, 1]))
        )

    def process(self, rgb: np.ndarray) -> np.ndarray:
        out = rgb
        if not self.input_is_rectified:
            if self._wh is None:
                self.undistort_active = False
                if self.strict_undistort:
                    raise RuntimeError(
                        "Cannot undistort stereo frame: calibration JSON was not loaded"
                    )
            elif (out.shape[1], out.shape[0]) != self._wh:
                self.undistort_active = False
                msg = (
                    f"Stereo image shape {(out.shape[1], out.shape[0])} != calibrated "
                    f"{self._wh}; skipping undistortion."
                )
                if self.strict_undistort:
                    raise ValueError(msg)
                if not self._warned_shape_mismatch:
                    logger.warning("%s", msg)
                    self._warned_shape_mismatch = True
            else:
                cv2 = _get_cv2()
                if (
                    cv2 is not None
                    and self._map1 is not None
                    and self._map2 is not None
                ):
                    out = cv2.remap(
                        out, self._map1, self._map2, interpolation=cv2.INTER_LINEAR
                    )
                    self.undistort_active = True
                elif self._np_map_x is not None and self._np_map_y is not None:
                    self.undistort_active = True
                    return _numpy_bilinear_remap_rgb(
                        out, self._np_map_x, self._np_map_y
                    )
        h, w = out.shape[:2]
        y0 = int(round(h * self.top_crop_frac))
        y1 = int(round(h * (1.0 - self.bottom_crop_frac)))
        x0 = int(round(w * self.side_crop_frac))
        x1 = int(round(w * (1.0 - self.side_crop_frac)))
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(
                f"Invalid stereo crop bounds roi={(x0, y0, x1, y1)} for image {(w, h)}"
            )
        return np.ascontiguousarray(out[y0:y1, x0:x1])


class HandshakeMismatchError(RuntimeError):
    """Raised when the remote policy server disagrees with 6214 station control/contract invariants."""


@dataclass(frozen=True)
class StationSafetyConfig:
    """Hardware safety thresholds enforced independently of the remote policy server."""

    max_contact_force_n: float = 75.0
    stall_force_threshold_n: float = 40.0
    max_stall_impulse_ns: float = 30.0  # Calibrated from 307 Line-2 factory MCAPs
    max_shoulder_torque_nm: float = 50.0  # j0, j1 MJCF/hardware limit (50 Nm)
    max_elbow_torque_nm: float = 45.0  # j2, j3 MJCF/hardware limit (45 Nm)
    max_wrist_torque_nm: float = 18.0
    max_wrist_torque_hard_nm: float = (
        20.5  # Immediate hard fault above 20 Nm hardware cap
    )
    wrist_torque_debounce_s: float = (
        0.16  # 4 ticks @ 25 Hz; filters single-tick CLIP_POP spikes
    )
    max_joint_step_live_rad: float = 0.12  # 3.0 rad/s @ 25 Hz
    max_joint_step_hover_rad: float = 0.04  # 1.0 rad/s @ 25 Hz conservative hover gate
    lowpass_alpha: float = (
        1.0  # 1.0 = no deploy-only lag; overridable via --lowpass-alpha
    )
    gripper_vel_mps: float = DEFAULT_GRIPPER_VEL_MPS
    max_infer_rtt_ms: float = 120.0
    max_consecutive_timeouts: int = 3
    sensor_staleness_timeout_s: float = 0.5
    image_staleness_timeout_s: float = 1.0
    estop_staleness_timeout_s: float = 0.5
    require_estop_heartbeat: bool = True
    arm_joint_lower_14: tuple[float, ...] = ARM_JOINT_LOWER_7 * 2
    arm_joint_upper_14: tuple[float, ...] = ARM_JOINT_UPPER_7 * 2
    joint_limit_margin_rad: float = 0.02
    shoulder_roll_bounds_rad: tuple[float, float] = (-1.85, 0.10)
    elbow_roll_bounds_rad: tuple[float, float] = (-2.35, 0.02)
    wrist_pitch_bounds_rad: tuple[float, float] = (-1.62, 1.62)
    wrist_roll_bounds_rad: tuple[float, float] = (-1.98, 1.98)


def clamp_arm_joint_targets(
    q_14: np.ndarray,
    cfg: StationSafetyConfig = StationSafetyConfig(),
) -> np.ndarray:
    """Enforce per-joint URDF limits plus shoulder/elbow/wrist safety envelopes."""
    q = np.asarray(q_14, dtype=np.float64).reshape(14).copy()
    margin = max(0.0, float(cfg.joint_limit_margin_rad))
    lo = np.asarray(cfg.arm_joint_lower_14, dtype=np.float64).reshape(14) + margin
    hi = np.asarray(cfg.arm_joint_upper_14, dtype=np.float64).reshape(14) - margin
    for arm_off in (0, 7):
        lo[arm_off + 1] = max(lo[arm_off + 1], float(cfg.shoulder_roll_bounds_rad[0]))
        hi[arm_off + 1] = min(hi[arm_off + 1], float(cfg.shoulder_roll_bounds_rad[1]))
        lo[arm_off + 3] = max(lo[arm_off + 3], float(cfg.elbow_roll_bounds_rad[0]))
        hi[arm_off + 3] = min(hi[arm_off + 3], float(cfg.elbow_roll_bounds_rad[1]))
        lo[arm_off + 5] = max(lo[arm_off + 5], float(cfg.wrist_pitch_bounds_rad[0]))
        hi[arm_off + 5] = min(hi[arm_off + 5], float(cfg.wrist_pitch_bounds_rad[1]))
        lo[arm_off + 6] = max(lo[arm_off + 6], float(cfg.wrist_roll_bounds_rad[0]))
        hi[arm_off + 6] = min(hi[arm_off + 6], float(cfg.wrist_roll_bounds_rad[1]))
    hi = np.maximum(lo, hi)
    return np.clip(q, lo, hi)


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
    shoulder_tau_max_nm: float = 0.0
    elbow_tau_max_nm: float = 0.0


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
        self._wrist_over_s = 0.0
        self._timeout_streak = 0
        self._tripped = False
        self._trip_reason = ""

    def reset(self) -> None:
        self._stall_impulse = {"L": 0.0, "R": 0.0}
        self._wrist_over_s = 0.0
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
        spin_alive: bool = True,
        spin_failed_reason: str | None = None,
        sensor_watchdog_ok: bool = True,
        sensor_watchdog_reason: str = "",
        estop_heartbeat_ok: bool = True,
        reused_action_chunk: bool = False,
    ) -> SafetyCheckResult:
        """Validate sensor state, liveness, watchdog, and command; clamp or halt on any fault."""
        st = np.asarray(state_56, dtype=np.float64).reshape(EXPECTED_STATE_DIM)
        prev = np.asarray(prev_cmd_16, dtype=np.float64).reshape(EXPECTED_ACTION_DIM)
        hold_cmd = prev.copy()
        hold_cmd[:14] = clamp_arm_joint_targets(hold_cmd[:14], self.cfg)
        hold_cmd[14:16] = np.clip(hold_cmd[14:16], 0.0, 1.0)
        hold_cmd = hold_cmd.astype(np.float32)

        dt_eff = max(1e-3, float(dt_s))
        ft_l = float(np.linalg.norm(st[44:47]))
        ft_r = float(np.linalg.norm(st[50:53]))
        shoulder_tau = float(np.max(np.abs(st[[28, 29, 35, 36]])))
        elbow_tau = float(np.max(np.abs(st[[30, 31, 37, 38]])))
        wrist_tau = float(np.max(np.abs(st[[32, 33, 34, 39, 40, 41]])))

        for side, fn in (("L", ft_l), ("R", ft_r)):
            excess = fn - self.cfg.stall_force_threshold_n
            if excess > 0.0:
                self._stall_impulse[side] += excess * dt_eff
            else:
                self._stall_impulse[side] = max(
                    0.0, self._stall_impulse[side] - 20.0 * dt_eff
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
                shoulder_tau_max_nm=shoulder_tau,
                elbow_tau_max_nm=elbow_tau,
            )

        if self._tripped:
            return _trip(self._trip_reason)
        if spin_failed_reason:
            return _trip(f"E_ROS_SPIN_DEAD({spin_failed_reason})")
        if not spin_alive:
            return _trip("E_ROS_SPIN_THREAD_DEAD")
        # Check heartbeat staleness BEFORE physical_estop so stale heartbeats report
        # E_ESTOP_HEARTBEAT_STALE while active physical presses report E_PHYSICAL_ESTOP.
        if self.cfg.require_estop_heartbeat and not estop_heartbeat_ok:
            return _trip("E_ESTOP_HEARTBEAT_STALE")
        if physical_estop:
            return _trip("E_PHYSICAL_ESTOP")
        if not sensor_watchdog_ok:
            return _trip(sensor_watchdog_reason or "E_SENSOR_WATCHDOG_STALE")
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
        if shoulder_tau > self.cfg.max_shoulder_torque_nm:
            return _trip(
                f"E_SHOULDER_TORQUE_LIMIT({shoulder_tau:.2f}Nm>{self.cfg.max_shoulder_torque_nm:.1f}Nm)"
            )
        if elbow_tau > self.cfg.max_elbow_torque_nm:
            return _trip(
                f"E_ELBOW_TORQUE_LIMIT({elbow_tau:.2f}Nm>{self.cfg.max_elbow_torque_nm:.1f}Nm)"
            )
        if wrist_tau > self.cfg.max_wrist_torque_hard_nm:
            return _trip(
                f"E_WRIST_TORQUE_HARD({wrist_tau:.2f}Nm>{self.cfg.max_wrist_torque_hard_nm:.1f}Nm)"
            )
        if wrist_tau > self.cfg.max_wrist_torque_nm:
            self._wrist_over_s += dt_eff
            if self._wrist_over_s >= float(self.cfg.wrist_torque_debounce_s):
                return _trip(
                    f"E_WRIST_TORQUE({wrist_tau:.2f}Nm>{self.cfg.max_wrist_torque_nm:.1f}Nm"
                    f" for {self._wrist_over_s:.2f}s)"
                )
        else:
            self._wrist_over_s = 0.0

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
                shoulder_tau_max_nm=shoulder_tau,
                elbow_tau_max_nm=elbow_tau,
            )

        # Only reset timeout streak after a genuinely fresh successful inference;
        # reusing/draining an older action chunk must NOT clear an active timeout streak.
        if not reused_action_chunk:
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
        cmd[:14] = clamp_arm_joint_targets(prev[:14] + dq, self.cfg).astype(np.float32)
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
            shoulder_tau_max_nm=shoulder_tau,
            elbow_tau_max_nm=elbow_tau,
        )


def validate_server_handshake(
    handshake: dict[str, Any],
    *,
    expected_control_hz: int = EXPECTED_CONTROL_HZ,
    expected_kp_14: tuple[float, ...] = PHASE4_ARM_KP_14,
    expected_kd_14: tuple[float, ...] = PHASE4_ARM_KD_14,
    expected_contract_version: str | None = None,
) -> ContractProfile:
    """Reject arming immediately if server contract, identity, frequency, or MIT gains disagree."""
    if not isinstance(handshake, dict):
        raise HandshakeMismatchError(
            f"Expected handshake dict, got {type(handshake).__name__}"
        )
    if not handshake.get("ok"):
        raise HandshakeMismatchError(f"Server handshake failed: {handshake}")
    srv_ver = handshake.get("contract_version")
    if expected_contract_version is not None and expected_contract_version != "auto":
        if expected_contract_version not in CONTRACT_PROFILES:
            raise HandshakeMismatchError(
                f"Unsupported expected_contract_version={expected_contract_version!r} "
                f"(allowed: {list(EXPECTED_CONTRACT_VERSIONS)})"
            )
        if srv_ver != expected_contract_version:
            raise HandshakeMismatchError(
                f"Contract version mismatch: server={srv_ver!r} "
                f"!= station={expected_contract_version!r}"
            )
    elif srv_ver not in CONTRACT_PROFILES:
        raise HandshakeMismatchError(
            f"Contract version mismatch: server={srv_ver!r} "
            f"not in supported={list(EXPECTED_CONTRACT_VERSIONS)}"
        )
    profile = CONTRACT_PROFILES[str(srv_ver)]
    try:
        srv_hz = int(handshake.get("control_hz", -1))
    except (TypeError, ValueError) as exc:
        raise HandshakeMismatchError(
            f"Invalid control_hz in handshake: {handshake.get('control_hz')!r}"
        ) from exc
    if srv_hz != int(expected_control_hz):
        raise HandshakeMismatchError(
            f"control_hz mismatch: server={srv_hz} != station={expected_control_hz}"
        )
    try:
        srv_sdim = int(handshake.get("state_dim", -1))
        srv_adim = int(handshake.get("action_dim", -1))
    except (TypeError, ValueError) as exc:
        raise HandshakeMismatchError(
            f"Invalid state_dim/action_dim in handshake: {handshake}"
        ) from exc
    if srv_sdim != profile.state_dim:
        raise HandshakeMismatchError(
            f"state_dim mismatch for {profile.contract_version}: "
            f"server={srv_sdim} != station={profile.state_dim}"
        )
    if srv_adim != profile.action_dim:
        raise HandshakeMismatchError(
            f"action_dim mismatch for {profile.contract_version}: "
            f"server={srv_adim} != station={profile.action_dim}"
        )
    raw_img_sz = handshake.get("image_size")
    if (
        not isinstance(raw_img_sz, (list, tuple))
        or tuple(raw_img_sz) != profile.image_size
    ):
        raise HandshakeMismatchError(
            f"image_size mismatch: server={raw_img_sz!r} != station={list(profile.image_size)}"
        )
    raw_cams = handshake.get("cameras")
    if not isinstance(raw_cams, (list, tuple)) or tuple(raw_cams) != profile.cameras:
        raise HandshakeMismatchError(
            f"cameras mismatch for {profile.contract_version}: "
            f"server={raw_cams!r} != station={list(profile.cameras)}"
        )
    srv_kp = np.asarray(handshake.get("mit_kp_14", []), dtype=np.float64)
    srv_kd = np.asarray(handshake.get("mit_kd_14", []), dtype=np.float64)
    if srv_kp.shape != (14,) or not np.allclose(srv_kp, expected_kp_14, atol=1e-3):
        raise HandshakeMismatchError(f"MIT kp mismatch: server={srv_kp.tolist()}")
    if srv_kd.shape != (14,) or not np.allclose(srv_kd, expected_kd_14, atol=1e-3):
        raise HandshakeMismatchError(f"MIT kd mismatch: server={srv_kd.tolist()}")
    backend = handshake.get("backend")
    if not isinstance(backend, str) or not backend.strip():
        raise HandshakeMismatchError(
            "Server handshake missing required non-empty 'backend' field"
        )
    weights_sha = handshake.get("weights_sha256")
    if not isinstance(weights_sha, str) or not weights_sha.strip():
        raise HandshakeMismatchError(
            "Server handshake missing required non-empty 'weights_sha256' fingerprint"
        )
    inference_sha = handshake.get("inference_sha256")
    if not isinstance(inference_sha, str) or not inference_sha.strip():
        raise HandshakeMismatchError(
            "Server handshake missing required non-empty 'inference_sha256' fingerprint"
        )
    return profile


def encode_images_jpeg(
    images: dict[str, np.ndarray], quality: int = 90
) -> dict[str, bytes]:
    """JPEG-encode 224x224 RGB observations for low-latency LAN/WAN transport."""
    out: dict[str, bytes] = {}
    cv2 = _get_cv2()
    for cam, rgb in images.items():
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if cv2 is not None:
            bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(
                ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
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
        self.contract_profile: ContractProfile = CONTRACT_PROFILES[
            EXPECTED_CONTRACT_VERSION
        ]

    def connect(
        self,
        *,
        validate_6214: bool = True,
        expected_hz: int = EXPECTED_CONTROL_HZ,
        expected_contract_version: str | None = None,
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
            try:
                self.contract_profile = validate_server_handshake(
                    resp,
                    expected_control_hz=expected_hz,
                    expected_contract_version=expected_contract_version,
                )
            except Exception:
                self.close()
                raise
        elif resp.get("contract_version") in CONTRACT_PROFILES:
            self.contract_profile = CONTRACT_PROFILES[str(resp["contract_version"])]
        self.handshake_info = resp
        return resp

    def close(self, *, send_stop: bool = True) -> None:
        if self._ws is not None:
            if send_stop:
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
        state_56: np.ndarray | None = None,
        state: np.ndarray | None = None,
        images_rgb: dict[str, np.ndarray],
        task_prompt: str = DEFAULT_TASK_PROMPT,
        jpeg_quality: int = 90,
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        raw_state = state if state is not None else state_56
        if raw_state is None:
            raise ValueError("Expected state or state_56 array for infer()")
        state_wire, imgs_wire = pack_obs_for_contract(
            raw_state, images_rgb, self.contract_profile
        )
        t0 = time.perf_counter()
        resp = self._rpc(
            {
                "type": "infer",
                "step": int(step),
                "timestamp_s": float(timestamp_s),
                "state": np.asarray(state_wire, dtype=np.float32).tobytes(),
                "images": encode_images_jpeg(imgs_wire, quality=jpeg_quality),
                "image_encoding": "jpeg",
                "task_prompt": task_prompt,
            }
        )
        rtt_ms = (time.perf_counter() - t0) * 1e3
        if not resp.get("ok"):
            raise RuntimeError(f"Server infer error: {resp}")
        chunk = np.asarray(resp["action_chunk"], dtype=np.float32)
        return chunk, rtt_ms, resp


class AsyncInferenceRunner:
    """Single-slot background RPC worker so the 25 Hz safety loop never blocks on network stalls."""

    def __init__(self, client: Any, profile: ContractProfile) -> None:
        self._client = client
        self._profile = profile
        self._lock = threading.Lock()
        self._req_evt = threading.Event()
        self._done_evt = threading.Event()
        self._stop_evt = threading.Event()
        self._pending_req: dict[str, Any] | None = None
        self._in_flight: bool = False
        self._submit_mono: float = 0.0
        self._result: (
            tuple[np.ndarray | None, float, dict[str, Any] | None, Exception | None]
            | None
        ) = None
        self._thread = threading.Thread(
            target=self._worker_loop, name="station_async_infer", daemon=True
        )
        self._thread.start()

    @property
    def in_flight(self) -> bool:
        with self._lock:
            return self._in_flight

    def submit(
        self,
        *,
        step: int,
        timestamp_s: float,
        state_56: np.ndarray,
        images_rgb: dict[str, np.ndarray],
        task_prompt: str,
    ) -> bool:
        """Queue one inference request if the worker slot is idle; returns False if busy."""
        state_wire, imgs_wire = pack_obs_for_contract(
            state_56, images_rgb, self._profile
        )
        with self._lock:
            if self._in_flight:
                return False
            self._pending_req = {
                "step": int(step),
                "timestamp_s": float(timestamp_s),
                "state_56": state_wire.copy(),
                "images_rgb": {k: v.copy() for k, v in imgs_wire.items()},
                "task_prompt": task_prompt,
            }
            self._result = None
            self._in_flight = True
            self._submit_mono = time.monotonic()
            self._done_evt.clear()
            self._req_evt.set()
            return True

    def poll(
        self, wait_s: float = 0.0
    ) -> tuple[str, np.ndarray | None, float, dict[str, Any] | None, Exception | None]:
        """Poll worker state: ``('idle'|'pending'|'done', chunk, rtt_or_elapsed_ms, resp, exc)``."""
        if wait_s > 0.0:
            self._done_evt.wait(timeout=float(wait_s))
        with self._lock:
            if self._result is not None:
                chunk, rtt_ms, resp, exc = self._result
                self._result = None
                self._in_flight = False
                return "done", chunk, rtt_ms, resp, exc
            if self._in_flight:
                elapsed_ms = max(0.0, (time.monotonic() - self._submit_mono) * 1e3)
                return "pending", None, elapsed_ms, None, None
            return "idle", None, 0.0, None, None

    def _worker_loop(self) -> None:
        while not self._stop_evt.is_set():
            if not self._req_evt.wait(timeout=0.05):
                continue
            self._req_evt.clear()
            with self._lock:
                req = self._pending_req
                self._pending_req = None
            if req is None:
                continue
            t0 = time.monotonic()
            try:
                chunk, rtt_ms, resp = self._client.infer(**req)
                wall_ms = max(0.0, (time.monotonic() - t0) * 1e3)
                eff_rtt_ms = max(float(rtt_ms), wall_ms)
                res = (chunk, eff_rtt_ms, resp, None)
            except Exception as exc:
                wall_ms = max(0.0, (time.monotonic() - t0) * 1e3)
                res = (None, wall_ms, None, exc)
            with self._lock:
                self._result = res
                self._done_evt.set()

    def close(self, timeout_s: float = 0.1) -> None:
        self._stop_evt.set()
        self._req_evt.set()
        if self._thread.is_alive():
            self._thread.join(timeout=float(timeout_s))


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
    published_arm_packets: list[dict[str, np.ndarray]] = field(default_factory=list)
    estop_active: bool = False
    spin_alive: bool = True
    spin_failed_reason: str | None = None
    sensor_watchdog_ok: bool = True
    sensor_watchdog_reason: str = ""
    estop_heartbeat_ok: bool = True

    def wait_ready(self, timeout_s: float = 5.0) -> dict[str, Any]:
        return {"mock": True, "topics": ["mock"]}

    def is_estop_active(self, *, now: float | None = None) -> bool:
        _ = now
        return bool(self.estop_active)

    def check_health(self, *, now: float | None = None) -> dict[str, Any]:
        _ = now
        return {
            "spin_alive": bool(self.spin_alive),
            "spin_failed_reason": self.spin_failed_reason,
            "estop_active": bool(self.estop_active),
            "estop_heartbeat_ok": bool(self.estop_heartbeat_ok),
            "sensor_watchdog_ok": bool(self.sensor_watchdog_ok),
            "sensor_watchdog_reason": str(self.sensor_watchdog_reason),
        }

    def read_state(self, step: int) -> np.ndarray:
        state = np.zeros(EXPECTED_STATE_DIM, dtype=np.float32)
        state[:14] = self.q_current
        state[42:44] = self.grip_current
        if self.inject_step >= 0 and step >= self.inject_step:
            state[44] = float(self.inject_force_n)
        return state

    def read_obs(self, step: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        state = self.read_state(step)
        rng = np.random.default_rng(step + 1)
        imgs = {
            cam: rng.integers(30, 220, size=(224, 224, 3), dtype=np.uint8)
            for cam in EXPECTED_CAMERAS
        }
        return state, imgs

    def publish_cmd(
        self,
        cmd_16: np.ndarray,
        *,
        prev_cmd_14: np.ndarray | None = None,
        dt_s: float = 1.0 / float(EXPECTED_CONTROL_HZ),
        ft_l_norm_n: float = 0.0,
        ft_r_norm_n: float = 0.0,
    ) -> None:
        q_clamped = clamp_arm_joint_targets(cmd_16[:14])
        prev_q = self.q_current if prev_cmd_14 is None else prev_cmd_14
        dq_ff = compute_smooth_clamped_dq(
            q_clamped,
            prev_q,
            dt_s,
            ft_l_norm_n=ft_l_norm_n,
            ft_r_norm_n=ft_r_norm_n,
        )
        tau_ff = compute_arm_gravity_ff(q_clamped)
        out_cmd = np.concatenate(
            [
                q_clamped.astype(np.float32),
                np.clip(cmd_16[14:16], 0.0, 1.0).astype(np.float32),
            ]
        )
        self.published_cmds.append(out_cmd.copy())
        self.published_arm_packets.append(
            {"q": q_clamped.copy(), "dq": dq_ff.copy(), "tau": tau_ff.copy()}
        )
        self.q_current = out_cmd[:14].copy()
        self.grip_current = out_cmd[14:16].copy()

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
        estop_qos_reliability: str = "best_effort",
        primary_topic_hold_s: float = 1.0,
        gravity_ff_scale: float | Sequence[float] = 1.0,
        arm_mass_scale: float = DEFAULT_ARM_MASS_SCALE,
        robot_xml: Path | str | None = None,
        stereo_cam_key: str | None = None,
        stereo_input_is_rectified: bool | None = None,
        stereo_top_crop_frac: float | None = None,
        stereo_bottom_crop_frac: float | None = None,
        stereo_side_crop_frac: float | None = None,
        strict_undistort: bool = False,
        wrist_intrinsics_json: Path | str | None = DEFAULT_WRIST_INTRINSICS_JSON,
        gripper_vel_mps: float | None = None,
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
        rel_norm = str(estop_qos_reliability).strip().lower()
        if rel_norm not in ("best_effort", "reliable"):
            raise ValueError(
                f"Expected estop_qos_reliability in ('best_effort', 'reliable'), got {estop_qos_reliability!r}"
            )

        self.mode = mode
        self.guard = guard
        self.allow_missing_cameras = bool(allow_missing_cameras)
        self.estop_qos_reliability = rel_norm
        self._primary_topic_hold_s = max(0.0, float(primary_topic_hold_s))
        self.gravity_ff_scale = gravity_ff_scale
        self.arm_mass_scale = float(arm_mass_scale)
        self.robot_xml = Path(robot_xml) if robot_xml is not None else None
        self.strict_undistort = bool(strict_undistort)
        self.gripper_vel_mps = (
            float(guard.cfg.gripper_vel_mps)
            if gripper_vel_mps is None
            else float(gripper_vel_mps)
        )
        self.undist = StereoLeftStationUndistorter(
            stereo_calib_json,
            top_crop_frac=stereo_top_crop_frac,
            bottom_crop_frac=stereo_bottom_crop_frac,
            side_crop_frac=stereo_side_crop_frac,
            cam_key=stereo_cam_key,
            input_is_rectified=stereo_input_is_rectified,
            strict_undistort=strict_undistort,
        )
        self.wrist_undist: dict[str, D405WristUndistorter] = {}
        self.wrist_undistort_active: bool = False
        self._warned_wrist_shape: set[str] = set()
        if wrist_intrinsics_json is not None and Path(wrist_intrinsics_json).is_file():
            wpath = Path(wrist_intrinsics_json)
            for wcam in ("L_wrist_cam", "R_wrist_cam"):
                self.wrist_undist[wcam] = D405WristUndistorter.from_json(
                    wpath, cam_name=wcam
                )
            self.wrist_undistort_active = True
        else:
            logger.warning(
                "D405 wrist intrinsics JSON missing at %s; L/R wrist undistortion is INACTIVE.",
                wrist_intrinsics_json,
            )
            if self.strict_undistort:
                raise FileNotFoundError(
                    f"D405 wrist intrinsics JSON missing with strict_undistort=True: {wrist_intrinsics_json}"
                )
        self._Joint = Joint
        self._JointsControl = JointsControl
        self._GripCmd = GripCmd
        self._rclpy = rclpy

        if not rclpy.ok():
            rclpy.init()
        self._node = Node(f"cruzr6214_station_deploy_{mode}")
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._spin_failed_reason: str | None = None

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
        self._primary_topic_seen: dict[str, float] = {}
        # Fail-closed default: stay engaged until a fresh valid /emb/estop_key_state==0 arrives.
        self.estop_active = True
        self.published_cmds: list[np.ndarray] = []
        self._last_cmd_q14: np.ndarray | None = None
        self.last_published_arm_packet: dict[str, np.ndarray] | None = None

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
        qos_estop = qos_be if rel_norm == "best_effort" else qos_rel
        self._estop_qos = qos_estop

        # Joint states: primary RDAP JointsState + legacy /mc/whole_joint_states fallback (arbitrated)
        self._node.create_subscription(
            JointsState,
            "/robot/topic/rdap/mc/whole_body/state",
            self._on_wb_state,
            qos_be,
        )
        self._node.create_subscription(
            JointState, "/mc/whole_joint_states", self._on_mc_wjs, qos_be
        )

        # F/T sensors: primary RDAP + legacy /mc/ft_states fallback (arbitrated)
        self._node.create_subscription(
            WrenchStamped,
            "/robot/topic/rdap/left_hand_ft",
            lambda m: self._on_ft("L", m, is_primary=True),
            qos_be,
        )
        self._node.create_subscription(
            WrenchStamped,
            "/robot/topic/rdap/right_hand_ft",
            lambda m: self._on_ft("R", m, is_primary=True),
            qos_be,
        )
        self._node.create_subscription(
            WrenchStamped,
            "/mc/ft_states/L_hand_ft",
            lambda m: self._on_ft("L", m, is_primary=False),
            qos_be,
        )
        self._node.create_subscription(
            WrenchStamped,
            "/mc/ft_states/R_hand_ft",
            lambda m: self._on_ft("R", m, is_primary=False),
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

        # Physical E-stop (BEST_EFFORT by default to match RDAP publisher QoS)
        self._node.create_subscription(
            UInt8, "/emb/estop_key_state", self._on_estop, qos_estop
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
        try:
            while not self._stop_evt.is_set() and self._rclpy.ok():
                self._rclpy.spin_once(self._node, timeout_sec=0.01)
        except Exception as exc:
            tb = traceback.format_exc()
            logger.error("ROS2 spin_once fatal error: %s\n%s", exc, tb)
            with self._lock:
                self._spin_failed_reason = f"{type(exc).__name__}: {exc}"
        else:
            if not self._stop_evt.is_set():
                with self._lock:
                    if self._spin_failed_reason is None:
                        self._spin_failed_reason = "rclpy context exited unexpectedly"
                        logger.error(
                            "ROS2 spin loop exited unexpectedly: %s",
                            self._spin_failed_reason,
                        )

    def _is_primary_active(self, key: str, now: float) -> bool:
        ts = self._primary_topic_seen.get(key)
        if ts is None:
            return False
        if self._primary_topic_hold_s <= 0.0:
            return True
        return (now - ts) <= self._primary_topic_hold_s

    def _on_wb_state(self, msg: Any) -> None:
        now = time.monotonic()
        with self._lock:
            for js in msg.states:
                idx = int(js.id)
                if 0 <= idx < 20:
                    self._q20[idx] = float(js.q)
                    self._dq20[idx] = float(js.dq)
                    self._tau20[idx] = float(js.tau)
            self._primary_topic_seen["joints"] = now
            self._rx_ts["joints"] = now
            self._rx_counts["joints_rdap"] = self._rx_counts.get("joints_rdap", 0) + 1

    def _on_mc_wjs(self, msg: Any) -> None:
        now = time.monotonic()
        with self._lock:
            if self._is_primary_active("joints", now):
                self._rx_counts["joints_mc_ignored"] = (
                    self._rx_counts.get("joints_mc_ignored", 0) + 1
                )
                return
            for i, name in enumerate(msg.name):
                idx = self._name_to_idx20.get(name)
                if idx is not None:
                    if i < len(msg.position):
                        self._q20[idx] = float(msg.position[i])
                    if i < len(msg.velocity):
                        self._dq20[idx] = float(msg.velocity[i])
                    if i < len(msg.effort):
                        self._tau20[idx] = float(msg.effort[i])
            self._rx_ts["joints"] = now
            self._rx_counts["joints_mc"] = self._rx_counts.get("joints_mc", 0) + 1

    def _on_ft(self, side: str, msg: Any, *, is_primary: bool = True) -> None:
        w = msg.wrench
        arr = np.array(
            [w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z],
            dtype=np.float64,
        )
        now = time.monotonic()
        key = f"ft_{side}"
        with self._lock:
            if not is_primary and self._is_primary_active(key, now):
                self._rx_counts[f"{key}_legacy_ignored"] = (
                    self._rx_counts.get(f"{key}_legacy_ignored", 0) + 1
                )
                return
            self._ft_raw[side] = arr
            if is_primary:
                self._primary_topic_seen[key] = now
            self._rx_ts[key] = now
            count_key = f"{key}_rdap" if is_primary else f"{key}_legacy"
            self._rx_counts[key] = self._rx_counts.get(key, 0) + 1
            self._rx_counts[count_key] = self._rx_counts.get(count_key, 0) + 1

    def _on_grip(self, side: str, msg: Any) -> None:
        with self._lock:
            self._grip_pos[side] = float(msg.pos)
            self._rx_ts[f"grip_{side}"] = time.monotonic()
            self._rx_counts[f"grip_{side}"] = self._rx_counts.get(f"grip_{side}", 0) + 1

    def _on_estop(self, msg: Any) -> None:
        now = time.monotonic()
        with self._lock:
            self.estop_active = int(msg.data) != 0
            self._rx_ts["estop"] = now
            self._rx_counts["estop"] = self._rx_counts.get("estop", 0) + 1

    def _on_img(self, cam: str, msg: Any) -> None:
        rgb = unpack_ros_image_rgb(msg)
        if rgb is None:
            return
        if cam == "head_cam":
            rgb = self.undist.process(rgb)
        elif cam in self.wrist_undist:
            wu = self.wrist_undist[cam]
            if (rgb.shape[1], rgb.shape[0]) == wu.raw_size:
                rgb = wu.undistort(rgb)
            else:
                self.wrist_undistort_active = False
                if self.strict_undistort:
                    raise ValueError(
                        f"Wrist camera {cam} shape {(rgb.shape[1], rgb.shape[0])} != calibrated {wu.raw_size}"
                    )
                if cam not in self._warned_wrist_shape:
                    logger.warning(
                        "Wrist camera %s shape %s != calibrated %s; skipping D405 undistortion.",
                        cam,
                        (rgb.shape[1], rgb.shape[0]),
                        wu.raw_size,
                    )
                    self._warned_wrist_shape.add(cam)
        rgb224 = _resize_rgb(rgb, EXPECTED_IMAGE_SIZE)
        with self._lock:
            self._images[cam] = rgb224
            self._rx_ts[cam] = time.monotonic()
            self._rx_counts[cam] = self._rx_counts.get(cam, 0) + 1

    def is_estop_active(self, *, now: float | None = None) -> bool:
        """Fail-closed E-stop query: True if engaged or heartbeat is missing/stale."""
        t_now = time.monotonic() if now is None else float(now)
        cfg = self.guard.cfg
        with self._lock:
            if self.estop_active:
                return True
            if not cfg.require_estop_heartbeat:
                return False
            ts = self._rx_ts.get("estop")
            if ts is None:
                return True
            return (t_now - ts) > float(cfg.estop_staleness_timeout_s)

    def check_health(self, *, now: float | None = None) -> dict[str, Any]:
        """Inspect spin-thread liveness, E-stop heartbeat, and fail-closed sensor watchdog."""
        t_now = time.monotonic() if now is None else float(now)
        cfg = self.guard.cfg
        spin_alive = bool(
            self._spin_thread is not None and self._spin_thread.is_alive()
        )
        with self._lock:
            spin_failed_reason = self._spin_failed_reason
            estop_raw = bool(self.estop_active)
            rx_ts = dict(self._rx_ts)

        estop_ts = rx_ts.get("estop")
        estop_hb_ok = (
            True
            if not cfg.require_estop_heartbeat
            else (
                estop_ts is not None
                and (t_now - estop_ts) <= float(cfg.estop_staleness_timeout_s)
            )
        )

        stale_reasons: list[str] = []
        for key in ("joints", "ft_L", "ft_R", "grip_L", "grip_R"):
            ts = rx_ts.get(key)
            if ts is None:
                stale_reasons.append(f"{key}=missing")
            elif (t_now - ts) > float(cfg.sensor_staleness_timeout_s):
                stale_reasons.append(f"{key}={t_now - ts:.2f}s")
        if not self.allow_missing_cameras:
            for cam in EXPECTED_CAMERAS:
                ts = rx_ts.get(cam)
                if ts is None:
                    stale_reasons.append(f"{cam}=missing")
                elif (t_now - ts) > float(cfg.image_staleness_timeout_s):
                    stale_reasons.append(f"{cam}={t_now - ts:.2f}s")

        sensor_ok = len(stale_reasons) == 0
        sensor_reason = (
            f"E_SENSOR_WATCHDOG_STALE({','.join(stale_reasons)})"
            if stale_reasons
            else ""
        )
        return {
            "spin_alive": spin_alive,
            "spin_failed_reason": spin_failed_reason,
            "estop_active": estop_raw,
            "estop_heartbeat_ok": estop_hb_ok,
            "sensor_watchdog_ok": sensor_ok,
            "sensor_watchdog_reason": sensor_reason,
        }

    def wait_ready(self, timeout_s: float = 5.0) -> dict[str, Any]:
        """Wait for mandatory fresh ROS2 streams (including E-stop) and perform 0.5 s residual tare."""
        required = ["joints", "ft_L", "ft_R", "grip_L", "grip_R"]
        if self.guard.cfg.require_estop_heartbeat:
            required.append("estop")
        if not self.allow_missing_cameras:
            required.extend(EXPECTED_CAMERAS)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            health = self.check_health()
            if health["spin_failed_reason"] or not health["spin_alive"]:
                raise RuntimeError(
                    f"ROS2 spin thread died during wait_ready: {health['spin_failed_reason'] or 'not_alive'}"
                )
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
            "undistort_active": bool(self.undist.undistort_active),
            "stereo_input_is_rectified": bool(self.undist.input_is_rectified),
            "wrist_undistort_active": bool(self.wrist_undistort_active),
        }

    def read_state(self, step: int = 0) -> np.ndarray:
        """Read fresh 56D proprioceptive + gravity-free F/T state without copying images."""
        _ = step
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
        arm_idx = list(ARM_IDS_14)
        return np.concatenate(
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

    def publish_cmd(
        self,
        cmd_16: np.ndarray,
        *,
        prev_cmd_14: np.ndarray | None = None,
        dt_s: float = 1.0 / float(EXPECTED_CONTROL_HZ),
        ft_l_norm_n: float | None = None,
        ft_r_norm_n: float | None = None,
    ) -> None:
        if (
            self._pub_arm is None
            or self._pub_grip_l is None
            or self._pub_grip_r is None
        ):
            return
        q_clamped = clamp_arm_joint_targets(cmd_16[:14], self.guard.cfg)
        with self._lock:
            q20_now = self._q20.copy()
            ft_l_cur = (
                float(
                    np.linalg.norm(
                        (
                            self.guard.strip_gravity_wrench(
                                "L", self._ft_raw["L"], q20_now
                            )
                            - self._ft_tare["L"]
                        )[:3]
                    )
                )
                if ft_l_norm_n is None
                else float(ft_l_norm_n)
            )
            ft_r_cur = (
                float(
                    np.linalg.norm(
                        (
                            self.guard.strip_gravity_wrench(
                                "R", self._ft_raw["R"], q20_now
                            )
                            - self._ft_tare["R"]
                        )[:3]
                    )
                )
                if ft_r_norm_n is None
                else float(ft_r_norm_n)
            )
        prev_q = (
            np.asarray(prev_cmd_14, dtype=np.float64).reshape(14)
            if prev_cmd_14 is not None
            else (
                self._last_cmd_q14
                if self._last_cmd_q14 is not None
                else q20_now[list(ARM_IDS_14)]
            )
        )
        dq_ff = compute_smooth_clamped_dq(
            q_clamped,
            prev_q,
            dt_s,
            ft_l_norm_n=ft_l_cur,
            ft_r_norm_n=ft_r_cur,
        )
        tau_ff = compute_arm_gravity_ff(
            q_clamped,
            q_torso_4=q20_now[:4],
            gravity_ff_scale=self.gravity_ff_scale,
            arm_mass_scale=self.arm_mass_scale,
            robot_xml=self.robot_xml,
        )

        now = self._node.get_clock().now().to_msg()
        msg = self._JointsControl()
        msg.header.stamp = now
        cmds = []
        for k, jid in enumerate(ARM_IDS_14):
            j = self._Joint()
            j.id = int(jid)
            j.q = float(q_clamped[k])
            j.dq = float(dq_ff[k])
            j.tau = float(tau_ff[k])
            j.kp = float(PHASE4_ARM_KP_14[k])
            j.kd = float(PHASE4_ARM_KD_14[k])
            cmds.append(j)
        msg.cmds = cmds
        self._pub_arm.publish(msg)

        g_clamped = np.clip(cmd_16[14:16], 0.0, 1.0)
        for pub, open_frac in (
            (self._pub_grip_l, float(g_clamped[0])),
            (self._pub_grip_r, float(g_clamped[1])),
        ):
            gmsg = self._GripCmd()
            gmsg.init = 0
            gmsg.mode = 0
            gmsg.stop = 0
            gmsg.reset = 0
            gmsg.homing = 0
            gmsg.pos = float(open_frac * 0.050)
            gmsg.vel = float(self.gripper_vel_mps)
            gmsg.force = 90.0
            gmsg.cur = 0.0
            pub.publish(gmsg)
        self._last_cmd_q14 = q_clamped.copy()
        self.last_published_arm_packet = {
            "q": q_clamped.copy(),
            "dq": dq_ff.copy(),
            "tau": tau_ff.copy(),
        }
        out_16 = np.concatenate(
            [q_clamped.astype(np.float32), g_clamped.astype(np.float32)]
        )
        self.published_cmds.append(out_16)

    def hold_current_pose(self) -> None:
        """Send gravity-compensated zero-velocity hold at current pose before exiting."""
        if self._pub_arm is None:
            return
        with self._lock:
            q_arm = self._q20[list(ARM_IDS_14)].copy()
            gl = float(np.clip(self._grip_pos["L"] / 0.050, 0.0, 1.0))
            gr = float(np.clip(self._grip_pos["R"] / 0.050, 0.0, 1.0))
        q_hold = clamp_arm_joint_targets(q_arm, self.guard.cfg)
        hold_16 = np.concatenate(
            [q_hold.astype(np.float32), np.array([gl, gr], dtype=np.float32)]
        )
        for _ in range(5):
            self.publish_cmd(hold_16, prev_cmd_14=q_hold, dt_s=0.04)
            time.sleep(0.04)

    def close(self) -> None:
        self._stop_evt.set()
        if self._spin_thread.is_alive():
            self._spin_thread.join(timeout=1.0)
        self._node.destroy_node()


def _parse_gravity_ff_scale(raw: str) -> float | tuple[float, ...]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) == 1:
        return float(parts[0])
    return tuple(float(p) for p in parts)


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
    task_prompt: str | None = None,
    safety_cfg: StationSafetyConfig | None = None,
    arm_mass_scale: float = DEFAULT_ARM_MASS_SCALE,
    gravity_ff_scale: float | Sequence[float] = 1.0,
    robot_xml: Path | str | None = None,
    estop_qos_reliability: str = "best_effort",
    stereo_cam_key: str | None = None,
    stereo_input_is_rectified: bool | None = None,
    stereo_top_crop_frac: float | None = None,
    stereo_bottom_crop_frac: float | None = None,
    stereo_side_crop_frac: float | None = None,
    strict_undistort: bool = False,
    wrist_intrinsics_json: Path | str | None = DEFAULT_WRIST_INTRINSICS_JSON,
    contract_profile: str | None = None,
    gripper_vel_mps: float | None = None,
    lowpass_alpha: float | None = None,
    async_infer: bool = True,
) -> dict[str, Any]:
    """Run one guarded 25 Hz episode against the remote policy server and save structured logs."""
    client = MsgPackPolicyClient(server_url)
    hs = client.connect(validate_6214=True, expected_hz=EXPECTED_CONTROL_HZ)
    # Explicit pre-motion handshake validation before opening robot I/O or issuing any motion.
    profile = validate_server_handshake(
        hs,
        expected_control_hz=EXPECTED_CONTROL_HZ,
        expected_contract_version=contract_profile,
    )
    if hasattr(client, "contract_profile"):
        client.contract_profile = profile
    resolved_prompt = (
        task_prompt if task_prompt is not None else profile.default_task_prompt
    )

    cfg = safety_cfg or StationSafetyConfig()
    if lowpass_alpha is not None:
        cfg = replace(cfg, lowpass_alpha=float(lowpass_alpha))
    if gripper_vel_mps is not None:
        cfg = replace(cfg, gripper_vel_mps=float(gripper_vel_mps))
    guard = HardwareSafetyGuard(cfg=cfg, mode=mode)
    guard.reset()

    if mock_ros:
        io: Any = MockStationIO(inject_force_n=inject_force_n, inject_step=inject_step)
    else:
        io = Ros2StationIO6214(
            mode=mode,
            guard=guard,
            stereo_calib_json=stereo_calib_json,
            allow_missing_cameras=allow_missing_cameras,
            estop_qos_reliability=estop_qos_reliability,
            gravity_ff_scale=gravity_ff_scale,
            arm_mass_scale=arm_mass_scale,
            robot_xml=robot_xml,
            stereo_cam_key=stereo_cam_key,
            stereo_input_is_rectified=stereo_input_is_rectified,
            stereo_top_crop_frac=stereo_top_crop_frac,
            stereo_bottom_crop_frac=stereo_bottom_crop_frac,
            stereo_side_crop_frac=stereo_side_crop_frac,
            strict_undistort=strict_undistort,
            wrist_intrinsics_json=wrist_intrinsics_json,
            gripper_vel_mps=cfg.gripper_vel_mps,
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
    held_pose = False
    infer_runner: AsyncInferenceRunner | None = (
        AsyncInferenceRunner(client, profile) if async_infer else None
    )

    def _hold_pose_once() -> None:
        nonlocal held_pose
        if held_pose:
            return
        held_pose = True
        io.hold_current_pose()

    try:
        io_ready_info = io.wait_ready(timeout_s=5.0)
        client.reset(episode_id, resolved_prompt)
        dt = 1.0 / float(EXPECTED_CONTROL_HZ)
        poll_budget_s = min(0.5 * dt, 0.02)
        init_state, _ = io.read_obs(0)
        prev_cmd = np.concatenate(
            [
                clamp_arm_joint_targets(init_state[:14], guard.cfg),
                np.clip(init_state[42:44], 0.0, 1.0),
            ]
        ).astype(np.float32)

        chunk: np.ndarray | None = None
        chunk_cursor = 0
        t_last_tick = time.monotonic()

        for step in range(int(max_steps)):
            if stop_requested.is_set():
                break
            t_loop0 = time.perf_counter()

            # Pre-infer spin & watchdog liveness check so dead ROS2 stops immediately.
            pre_health = io.check_health() if hasattr(io, "check_health") else None
            state, imgs = io.read_obs(step)
            t_s = float(step * dt)

            rtt_ms = 0.0
            timed_out = False
            did_fresh_infer = False
            reused_chunk = True
            raw_act: np.ndarray | None = None

            pre_unhealthy = pre_health is not None and (
                bool(pre_health.get("spin_failed_reason"))
                or not bool(pre_health.get("spin_alive", True))
                or bool(pre_health.get("estop_active", False))
                or not bool(pre_health.get("estop_heartbeat_ok", True))
                or not bool(pre_health.get("sensor_watchdog_ok", True))
            )

            if not pre_unhealthy:
                need_replan = chunk is None or chunk_cursor >= min(
                    replan_interval, len(chunk)
                )
                if infer_runner is not None:
                    if need_replan and not infer_runner.in_flight:
                        infer_runner.submit(
                            step=step,
                            timestamp_s=t_s,
                            state_56=state,
                            images_rgb=imgs,
                            task_prompt=resolved_prompt,
                        )
                    if infer_runner.in_flight:
                        status, new_chunk, res_ms, _, exc = infer_runner.poll(
                            wait_s=poll_budget_s
                        )
                        if status == "done":
                            if exc is not None:
                                logger.warning(
                                    "Infer timeout/error at step %d: %s", step, exc
                                )
                                timed_out = True
                                rtt_ms = max(res_ms, guard.cfg.max_infer_rtt_ms + 1.0)
                                chunk = None
                                chunk_cursor = 0
                            elif res_ms > guard.cfg.max_infer_rtt_ms:
                                # Reject slow chunk: never commit or execute chunk[1..] from a stale RPC.
                                rtts_ms.append(res_ms)
                                rtt_ms = res_ms
                                timed_out = True
                                chunk = None
                                chunk_cursor = 0
                            else:
                                rtts_ms.append(res_ms)
                                rtt_ms = res_ms
                                chunk = new_chunk
                                chunk_cursor = 0
                                did_fresh_infer = True
                                reused_chunk = False
                        elif status == "pending":
                            if res_ms > guard.cfg.max_infer_rtt_ms:
                                timed_out = True
                                rtt_ms = res_ms
                                chunk = None
                                chunk_cursor = 0
                            else:
                                # RPC still in flight within budget: hold pose cleanly without
                                # blocking the 25 Hz safety/E-stop loop.
                                raw_act = prev_cmd
                elif need_replan:
                    try:
                        state_wire, imgs_wire = pack_obs_for_contract(
                            state, imgs, profile
                        )
                        new_chunk, rtt_ms, _ = client.infer(
                            step=step,
                            timestamp_s=t_s,
                            state_56=state_wire,
                            images_rgb=imgs_wire,
                            task_prompt=resolved_prompt,
                        )
                        rtts_ms.append(rtt_ms)
                        if rtt_ms > guard.cfg.max_infer_rtt_ms:
                            timed_out = True
                            chunk = None
                            chunk_cursor = 0
                        else:
                            chunk = new_chunk
                            chunk_cursor = 0
                            did_fresh_infer = True
                            reused_chunk = False
                    except Exception as exc:
                        logger.warning("Infer timeout/error at step %d: %s", step, exc)
                        timed_out = True
                        rtt_ms = guard.cfg.max_infer_rtt_ms + 1.0
                        chunk = None
                        chunk_cursor = 0

                if (
                    raw_act is None
                    and not timed_out
                    and chunk is not None
                    and chunk_cursor < len(chunk)
                ):
                    raw_act = chunk[chunk_cursor]
                    chunk_cursor += 1

            # Re-read fresh state + spin liveness + E-stop + sensor watchdog AFTER RPC/poll
            # and integrate stall impulse over TRUE monotonic elapsed dt_s.
            t_now = time.monotonic()
            dt_elapsed_s = max(1e-3, t_now - t_last_tick)
            t_last_tick = t_now
            if hasattr(io, "read_state"):
                state = io.read_state(step)
            else:
                state, _ = io.read_obs(step)
            health = (
                io.check_health(now=t_now)
                if hasattr(io, "check_health")
                else {
                    "spin_alive": True,
                    "spin_failed_reason": None,
                    "estop_active": bool(io.estop_active),
                    "estop_heartbeat_ok": True,
                    "sensor_watchdog_ok": True,
                    "sensor_watchdog_reason": "",
                }
            )
            # Keep physical E-stop distinct from heartbeat-stale timeout (both fail-closed).
            physical_estop = bool(health.get("estop_active", False))
            estop_hb_ok = bool(health.get("estop_heartbeat_ok", True))

            res = guard.check_and_filter(
                state_56=state,
                raw_action_16=raw_act,
                prev_cmd_16=prev_cmd,
                dt_s=dt_elapsed_s,
                infer_rtt_ms=rtt_ms,
                timed_out=timed_out,
                physical_estop=physical_estop,
                spin_alive=bool(health.get("spin_alive", True)),
                spin_failed_reason=health.get("spin_failed_reason"),
                sensor_watchdog_ok=bool(health.get("sensor_watchdog_ok", True)),
                sensor_watchdog_reason=str(health.get("sensor_watchdog_reason", "")),
                estop_heartbeat_ok=estop_hb_ok,
                reused_action_chunk=reused_chunk if not did_fresh_infer else False,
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
                        "dt_elapsed_s": round(dt_elapsed_s, 4),
                        "reason": res.reason,
                        "ft_l_norm_n": round(res.ft_l_norm_n, 2),
                        "ft_r_norm_n": round(res.ft_r_norm_n, 2),
                        "shoulder_tau_max_nm": round(res.shoulder_tau_max_nm, 2),
                        "elbow_tau_max_nm": round(res.elbow_tau_max_nm, 2),
                        "wrist_tau_max_nm": round(res.wrist_tau_max_nm, 2),
                        "stall_impulse_l_ns": round(res.stall_impulse_l_ns, 2),
                        "stall_impulse_r_ns": round(res.stall_impulse_r_ns, 2),
                    }
                )
                _hold_pose_once()
                break

            prev_cmd_before = prev_cmd
            prev_cmd = res.cmd_16
            if mode in ("hover", "live"):
                io.publish_cmd(
                    res.cmd_16,
                    prev_cmd_14=prev_cmd_before[:14],
                    dt_s=dt_elapsed_s,
                    ft_l_norm_n=res.ft_l_norm_n,
                    ft_r_norm_n=res.ft_r_norm_n,
                )

            if realtime or not mock_ros:
                sleep_s = dt - (time.perf_counter() - t_loop0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
    finally:
        if mode in ("hover", "live") and not held_pose:
            try:
                _hold_pose_once()
            except Exception:
                pass
        was_in_flight = bool(infer_runner is not None and infer_runner.in_flight)
        if infer_runner is not None:
            infer_runner.close(timeout_s=0.02 if was_in_flight else 0.1)
        io.close()
        if was_in_flight and isinstance(client, MsgPackPolicyClient):
            client.close(send_stop=False)
        else:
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

    undist_active = bool(io.undist.undistort_active) if hasattr(io, "undist") else False
    wrist_undist_active = bool(getattr(io, "wrist_undistort_active", False))
    record = {
        "episode_id": episode_id,
        "mode": mode,
        "mock_ros": bool(mock_ros),
        "server_url": server_url,
        "contract_version": profile.contract_version,
        "state_dim": profile.state_dim,
        "cameras": list(profile.cameras),
        "control_hz": hs.get("control_hz", EXPECTED_CONTROL_HZ),
        "backend": hs.get("backend", ""),
        "weights_sha256": hs.get("weights_sha256", ""),
        "inference_sha256": hs.get("inference_sha256", ""),
        "task_prompt": resolved_prompt,
        "arm_mass_scale": float(arm_mass_scale),
        "lowpass_alpha": float(cfg.lowpass_alpha),
        "gripper_vel_mps": float(cfg.gripper_vel_mps),
        "undistort_active": undist_active,
        "wrist_undistort_active": wrist_undist_active,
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
    parser.add_argument(
        "--wrist-intrinsics-json", type=Path, default=DEFAULT_WRIST_INTRINSICS_JSON
    )
    parser.add_argument("--stereo-cam-key", type=str, default=None)
    parser.add_argument(
        "--stereo-input-is-rectified",
        choices=["auto", "true", "false"],
        default="auto",
    )
    parser.add_argument("--stereo-top-crop-frac", type=float, default=None)
    parser.add_argument("--stereo-bottom-crop-frac", type=float, default=None)
    parser.add_argument("--stereo-side-crop-frac", type=float, default=None)
    parser.add_argument("--strict-undistort", action="store_true")
    parser.add_argument("--arm-mass-scale", type=float, default=DEFAULT_ARM_MASS_SCALE)
    parser.add_argument("--gravity-ff-scale", type=str, default="1.0")
    parser.add_argument("--robot-xml", type=Path, default=None)
    parser.add_argument(
        "--estop-qos-reliability",
        choices=["best_effort", "reliable"],
        default="best_effort",
    )
    parser.add_argument(
        "--contract-profile",
        "--contract-version",
        dest="contract_profile",
        choices=["auto", CONTRACT_VERSION_20, CONTRACT_VERSION_21],
        default="auto",
    )
    parser.add_argument("--task-prompt", type=str, default=None)
    parser.add_argument("--lowpass-alpha", type=float, default=None)
    parser.add_argument(
        "--gripper-vel-mps", type=float, default=DEFAULT_GRIPPER_VEL_MPS
    )
    parser.add_argument(
        "--no-async-infer", dest="async_infer", action="store_false", default=True
    )
    parser.add_argument("--inject-force-n", type=float, default=0.0)
    parser.add_argument("--inject-step", type=int, default=-1)
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()

    rect_opt = (
        None
        if args.stereo_input_is_rectified == "auto"
        else (args.stereo_input_is_rectified == "true")
    )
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
        wrist_intrinsics_json=args.wrist_intrinsics_json,
        stereo_cam_key=args.stereo_cam_key,
        stereo_input_is_rectified=rect_opt,
        stereo_top_crop_frac=args.stereo_top_crop_frac,
        stereo_bottom_crop_frac=args.stereo_bottom_crop_frac,
        stereo_side_crop_frac=args.stereo_side_crop_frac,
        strict_undistort=args.strict_undistort,
        arm_mass_scale=args.arm_mass_scale,
        gravity_ff_scale=_parse_gravity_ff_scale(args.gravity_ff_scale),
        robot_xml=args.robot_xml,
        estop_qos_reliability=args.estop_qos_reliability,
        contract_profile=None
        if args.contract_profile == "auto"
        else args.contract_profile,
        task_prompt=args.task_prompt,
        lowpass_alpha=args.lowpass_alpha,
        gripper_vel_mps=args.gripper_vel_mps,
        async_infer=args.async_infer,
        inject_force_n=args.inject_force_n,
        inject_step=args.inject_step,
        realtime=args.realtime,
    )
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
