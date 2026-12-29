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

"""Unified fast clearance-guarded differential IK solver for SX12-2 deflashing.

Pre-allocates a single persistent scratch ``MjData`` and all Jacobian buffers in
``__init__`` (zero per-call ``MjData`` allocations), uses vectorized bounding-sphere
broadphasing before exact ``mj_geomDistance`` queries, and enforces joint-limit,
elbow-floor, ergonomic-posture, and clearance-gradient pushout guards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from .config import SkillKind

# Verified collision-free mirror-symmetric upright-torso ready seed for Cruzr S2,
# matched to DATA_COLLECT_POSE_LEFT wrist branches (eliminates -30 mm table penetration
# and the 176.9 deg R j4 flip; >+95 mm clearance to table and tank on South and West).
UPRIGHT_ERGO_SEED: dict[str, np.ndarray] = {
    "L": np.array(
        [1.700, -1.420, 0.540, -1.250, -2.580, -0.460, -0.880], dtype=np.float64
    ),
    "R": np.array(
        [-1.700, -1.420, -0.540, -1.250, 2.580, 0.460, -0.880], dtype=np.float64
    ),
}
DEFAULT_ERGO_SEED: dict[str, np.ndarray] = UPRIGHT_ERGO_SEED

# Soft elastomer/silicone geom substrings allowed to contact the tank when
# ``allow_tank_contact=True`` (bracing / sidewall sliding).
_SOFT_PAD_KEYWORDS = (
    "palm_pad",
    "nose_bumper",
    "dorsal_bumper",
    "side_bumper",
    "cheek_",
    "spatula",
    "wave_rib",
    "fkm_liner",
    "silicone_",
)

# Bare metal / camera housing geoms on pgc_base_link that must never contact tank.
_RIGID_BASE_HAND_KEYWORDS = (
    "base_housing",
    "base_rail",
    "base_flange",
    "neck_col",
    "cam_bracket",
    "d405_cam",
    "side_adapter",
)


def _normalize(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n > 1e-9:
        return arr / n
    if fallback is not None:
        return np.asarray(fallback, dtype=np.float64).copy()
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def tool_rot(z_axis: np.ndarray, y_axis: np.ndarray) -> np.ndarray:
    """Build a right-handed 3x3 rotation matrix aligning tool +Z and +Y axes."""
    z = _normalize(z_axis, np.array([0.0, 1.0, 0.0]))
    y_raw = np.asarray(y_axis, dtype=np.float64)
    y_orth = y_raw - float(np.dot(y_raw, z)) * z
    if float(np.linalg.norm(y_orth)) < 1e-6:
        alt = (
            np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        )
        y_orth = alt - float(np.dot(alt, z)) * z
    y = _normalize(y_orth)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def rotmat_to_rotvec(R_rel: np.ndarray) -> np.ndarray:
    """Convert a 3x3 relative rotation matrix ``R_target @ R_cur.T`` into a 3D rotvec."""
    tr = float(R_rel[0, 0] + R_rel[1, 1] + R_rel[2, 2])
    ang = float(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))
    if ang < 1e-8:
        return np.zeros(3, dtype=np.float64)
    axis = np.array(
        [
            R_rel[2, 1] - R_rel[1, 2],
            R_rel[0, 2] - R_rel[2, 0],
            R_rel[1, 0] - R_rel[0, 1],
        ],
        dtype=np.float64,
    )
    denom = 2.0 * math.sin(ang)
    if abs(denom) < 1e-7:
        # Near 180 deg: extract axis from largest diagonal element.
        diag = np.diag(R_rel)
        idx = int(np.argmax(diag))
        v = np.zeros(3, dtype=np.float64)
        v[idx] = math.sqrt(max(0.0, 0.5 * (diag[idx] + 1.0)))
        for j in range(3):
            if j != idx:
                v[j] = R_rel[j, idx] / max(2.0 * v[idx], 1e-8)
        return _normalize(v) * ang
    return (axis / denom) * ang


def _base_frame_from_yaw(
    byaw: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute horizontal base axes ``(u_fwd, u_left, u_up)`` from base yaw (rad)."""
    c = math.cos(float(byaw))
    s = math.sin(float(byaw))
    u_fwd = np.array([c, s, 0.0], dtype=np.float64)
    u_left = np.array([-s, c, 0.0], dtype=np.float64)
    u_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return u_fwd, u_left, u_up


def _resolve_base_axes(
    robot_fwd: np.ndarray | None = None,
    robot_left: np.ndarray | None = None,
    env: Any | None = None,
    base_yaw: float | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Resolve ``(u_fwd, u_left, u_up)`` dynamically without hardcoded South-only assumptions."""
    u_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if robot_fwd is not None:
        rf = np.asarray(robot_fwd, dtype=np.float64)
        u_fwd = _normalize(
            np.array([float(rf[0]), float(rf[1]), 0.0], dtype=np.float64),
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
        )
        if robot_left is not None:
            rl = np.asarray(robot_left, dtype=np.float64)
            u_left = _normalize(
                np.array([float(rl[0]), float(rl[1]), 0.0], dtype=np.float64),
                np.array([-u_fwd[1], u_fwd[0], 0.0], dtype=np.float64),
            )
        else:
            u_left = np.array([-u_fwd[1], u_fwd[0], 0.0], dtype=np.float64)
        return u_fwd, u_left, u_up
    if env is not None and hasattr(env, "get_base_frame"):
        _, u_fwd, u_left, u_up_env = env.get_base_frame()
        return u_fwd, u_left, u_up_env
    if base_yaw is not None:
        return _base_frame_from_yaw(base_yaw)
    return None, None, u_up


def human_forehand_clamp_orientation(
    arm: str,
    approach_dir: np.ndarray,
    sheet_normal: np.ndarray,
    *,
    pitch_into_sheet_rad: float = 0.04,
    inward_toe_rad: float = 0.0,
    robot_fwd: np.ndarray | None = None,
    robot_left: np.ndarray | None = None,
    env: Any | None = None,
    base_yaw: float | None = None,
) -> np.ndarray:
    """Mirror-symmetric human forehand jaw-straddle orientation keeping C2b camera outward.

    On ``lpg300_latest`` (both ``L_pgc_base_link`` and ``R_pgc_base_link``), the D405 C2b
    camera and bracket protrude along ``+X_pgc`` (``+12.55 cm``). Setting ``Y_jaw = +n_sheet``
    (``+Z``) for ``L`` and ``Y_jaw = -n_sheet`` (``-Z``) for ``R`` guarantees via the
    right-hand rule (``X_pgc = Y_jaw x Z_approach``) that ``+X_pgc`` ALWAYS points
    outward-forward into open air on both arms (matching 40/40 human teleop demos).
    Optional ``inward_toe_rad > 0`` toes ``+Z_approach`` inward toward robot midline
    (``+u_left`` for ``R``, ``-u_left`` for ``L``), matching natural human forehand reach
    at close workspace distances while swinging ``+X_pgc`` even further forward-outward.
    """
    if arm not in ("L", "R"):
        raise ValueError(f"Expected arm in ('L', 'R'), got {arm!r}")
    ns = _normalize(sheet_normal, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    if ns[2] < 0.0:
        ns = -ns
    u_fwd, u_left, _ = _resolve_base_axes(
        robot_fwd=robot_fwd, robot_left=robot_left, env=env, base_yaw=base_yaw
    )
    z_in = _normalize(
        np.asarray(approach_dir, dtype=np.float64),
        u_fwd if u_fwd is not None else np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    if abs(float(inward_toe_rad)) > 1e-9 and u_left is not None:
        inward_dir = (-u_left) if arm == "L" else u_left
        # Rotate z_in in the horizontal plane toward inward_dir by inward_toe_rad.
        z_h = z_in - float(np.dot(z_in, ns)) * ns
        z_h_n = float(np.linalg.norm(z_h))
        if z_h_n > 1e-6:
            z_h_u = z_h / z_h_n
            t_in = inward_dir - float(np.dot(inward_dir, z_h_u)) * z_h_u
            t_in = t_in - float(np.dot(t_in, ns)) * ns
            if float(np.linalg.norm(t_in)) > 1e-6:
                t_in_u = _normalize(t_in)
                z_rot = (
                    math.cos(float(inward_toe_rad)) * z_h_u
                    + math.sin(float(inward_toe_rad)) * t_in_u
                )
                z_in = _normalize(z_rot * z_h_n + float(np.dot(z_in, ns)) * ns)
    if abs(float(pitch_into_sheet_rad)) > 1e-9:
        z_dir = _normalize(z_in - math.sin(float(pitch_into_sheet_rad)) * ns)
    else:
        z_dir = z_in
    y_dir = ns if arm == "L" else -ns
    return tool_rot(z_dir, y_dir)


def silicone_back_brace_orientation(
    surface_normal: np.ndarray,
    side: str,
    forward_hint: np.ndarray | None = None,
    pitch_rad: float = -0.10,
    robot_fwd: np.ndarray | None = None,
    robot_left: np.ndarray | None = None,
    env: Any | None = None,
    base_yaw: float | None = None,
) -> np.ndarray:
    """Human open-jaw silicone-back press orientation (C2b ``+X_pgc`` UP, ``-X_pgc`` pressing).

    Aligns ``+X_pgc`` (dorsal C2b camera side) with ``+surface_normal`` so the wide-open
    curved silicone jaw backs (``-X_pgc``, ``jaw1/2_silicone_back_col``) press cleanly onto
    the tank surface with zero ``wrist_roll_link`` or ``side_adapter`` penetration.
    """
    n_s = _normalize(surface_normal, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    u_fwd, u_left, u_up = _resolve_base_axes(
        robot_fwd=robot_fwd, robot_left=robot_left, env=env, base_yaw=base_yaw
    )
    if forward_hint is not None:
        fwd = np.asarray(forward_hint, dtype=np.float64)
        if u_fwd is None:
            fh_xy = np.array([float(fwd[0]), float(fwd[1]), 0.0], dtype=np.float64)
            u_fwd = _normalize(fh_xy, np.array([1.0, 0.0, 0.0], dtype=np.float64))
            u_left = np.array([-u_fwd[1], u_fwd[0], 0.0], dtype=np.float64)
    else:
        if u_fwd is None or u_left is None:
            u_fwd = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            u_left = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        inward_sign = -1.0 if side == "L" else 1.0
        fwd = 0.90 * u_fwd + (0.38 * inward_sign) * u_left
    t_proj = fwd - float(np.dot(fwd, n_s)) * n_s
    if float(np.linalg.norm(t_proj)) < 1e-5:
        alt = u_fwd if abs(float(np.dot(n_s, u_fwd))) < 0.8 else (-u_left)
        t_proj = alt - float(np.dot(alt, n_s)) * n_s
    t_dir = _normalize(t_proj)
    z_dir = _normalize(
        math.cos(float(pitch_rad)) * t_dir + math.sin(float(pitch_rad)) * n_s
    )
    x_dir = _normalize(n_s - float(np.dot(n_s, z_dir)) * z_dir, u_up)
    y_dir = _normalize(np.cross(z_dir, x_dir))
    return np.column_stack([x_dir, y_dir, z_dir])


# 45-deg distal-back silicone bevel contact center in L/R_tcp frame at pitch=-47.0 deg:
# preserves wide flat-face torsional grip and deterministic replay while lifting
# silicone_back_col +2.0 mm above adjacent ridges outside recessed hard bosses.
SILICONE_BEVEL_OFFSET_IN_TCP = np.array([-0.02200, 0.0, 0.01100], dtype=np.float64)
BEVEL_BRACE_PITCH_RAD: float = -math.radians(47.0)


def bevel_brace_orientation(
    surface_normal: np.ndarray,
    side: str,
    forward_hint: np.ndarray | None = None,
    pitch_rad: float = BEVEL_BRACE_PITCH_RAD,
    robot_fwd: np.ndarray | None = None,
    robot_left: np.ndarray | None = None,
    env: Any | None = None,
    base_yaw: float | None = None,
) -> np.ndarray:
    """Closed-jaw 45-deg front-bevel silicone press orientation (C2b ``+X_pgc`` UP).

    Pitches the gripper ``~40 deg`` downward so the 45-deg silicone bevel
    (``n_pgc = (-0.707, 0, +0.707)``) contacts the tank hard boss flat with closed
    30.4 mm jaws while keeping the dorsal C2b camera aimed skyward.
    """
    return silicone_back_brace_orientation(
        surface_normal,
        side,
        forward_hint=forward_hint,
        pitch_rad=pitch_rad,
        robot_fwd=robot_fwd,
        robot_left=robot_left,
        env=env,
        base_yaw=base_yaw,
    )


def clamp_orientation(
    n_out: np.ndarray,
    n_sheet: np.ndarray,
    side: str,
    pitch_into_sheet_rad: float = 0.04,
    robot_fwd: np.ndarray | None = None,
    env: Any | None = None,
    base_yaw: float | None = None,
    outward_c2b: bool = False,
) -> np.ndarray:
    """Compute robot-base-frame equivariant jaw-straddle TCP orientation.

    Sets ``+Z_tcp`` pointing into the flash lip (``-n_out``, gently blended into
    the robot's forward hemisphere ``u_fwd`` when ``robot_fwd``/``env``/``base_yaw``
    is provided and ``n_out`` points strongly sideways so the wrist never twists
    90 deg into side obstacles) and ``Y_tcp`` along the local sheet normal ``n_sheet``.
    When ``outward_c2b=True``, mirrors ``Y_tcp = -n_sheet`` on ``R`` so the dorsal C2b
    camera ``+X_pgc`` always points outward-forward into open air on both arms.
    """
    ns = _normalize(n_sheet, np.array([0.0, 0.0, 1.0]))
    if ns[2] < 0.0:
        ns = -ns
    u_fwd, _, _ = _resolve_base_axes(robot_fwd=robot_fwd, env=env, base_yaw=base_yaw)
    z_in = np.asarray(-np.asarray(n_out, dtype=np.float64), dtype=np.float64)
    # Project approach axis onto horizontal plane so gravity-sagged lips (n_out[2] < 0)
    # never tilt the gripper backward and slam the rear wrist housing into table_top.
    z_in[2] = 0.0
    z_in = _normalize(
        z_in,
        u_fwd if u_fwd is not None else np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )
    # Keep jaw approach axis in the robot's forward hemisphere (avoids 90-deg sideways twist).
    if u_fwd is not None and float(np.dot(z_in, u_fwd)) < 0.45:
        z_in = _normalize(0.55 * z_in + 0.55 * u_fwd)
    z_dir = _normalize(z_in - math.sin(pitch_into_sheet_rad) * ns)
    y_dir = -ns if (outward_c2b and side == "R") else ns
    return tool_rot(z_dir, y_dir)


def pad_brace_orientation(
    surface_normal: np.ndarray,
    side: str,
    forward_hint: np.ndarray | None = None,
    jaw_lift_rad: float = 0.18,
    robot_fwd: np.ndarray | None = None,
    robot_left: np.ndarray | None = None,
    env: Any | None = None,
    base_yaw: float | None = None,
) -> np.ndarray:
    """Compute robot-base-frame equivariant silicone-pad orientation pressing flat into a tank surface.

    On ``lpg300_latest``:
      - ``L_side_palm_pad_col`` faces ``-Y_pgc`` -> set ``+Y_pad = +surface_normal``.
      - ``R_side_palm_pad_col`` faces ``+Y_pgc`` -> set ``+Y_pad = -surface_normal``.
    Tilts ``+Z_pad`` slightly away from the surface (along ``+surface_normal``) by
    ``jaw_lift_rad`` so distal jaws and camera housing stay clear of the tank hull.
    """
    n_s = _normalize(surface_normal, np.array([0.0, 0.0, 1.0]))
    u_fwd, u_left, u_up = _resolve_base_axes(
        robot_fwd=robot_fwd, robot_left=robot_left, env=env, base_yaw=base_yaw
    )
    if forward_hint is not None:
        fwd = np.asarray(forward_hint, dtype=np.float64)
        if u_fwd is None:
            fh_xy = np.array([float(fwd[0]), float(fwd[1]), 0.0], dtype=np.float64)
            u_fwd = _normalize(fh_xy, np.array([1.0, 0.0, 0.0], dtype=np.float64))
            u_left = np.array([-u_fwd[1], u_fwd[0], 0.0], dtype=np.float64)
    else:
        if u_fwd is None or u_left is None:
            # Degenerate fallback only when caller omits forward_hint, robot_fwd, env, and base_yaw.
            u_fwd = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            u_left = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        if abs(n_s[2]) > 0.7:
            # Slight inward toe-in toward robot midline (-u_left for L, +u_left for R).
            inward_sign = -1.0 if side == "L" else 1.0
            fwd = 0.98 * u_fwd + (0.15 * inward_sign) * u_left
        else:
            # Sidewall push: point jaws forward along robot u_fwd with slight upward clearance.
            fwd = u_fwd + 0.10 * u_up
    # Project forward hint onto tangent plane, then lift slightly along +n_s.
    t_proj = fwd - float(np.dot(fwd, n_s)) * n_s
    if float(np.linalg.norm(t_proj)) < 1e-5:
        alt = u_fwd if abs(float(np.dot(n_s, u_fwd))) < 0.8 else (-u_left)
        t_proj = alt - float(np.dot(alt, n_s)) * n_s
    t_dir = _normalize(t_proj)
    z_dir = _normalize(math.cos(jaw_lift_rad) * t_dir + math.sin(jaw_lift_rad) * n_s)
    y_dir = n_s if side == "L" else -n_s
    return tool_rot(z_dir, y_dir)


@dataclass
class IKResult:
    """Result of a single clearance-guarded inverse kinematics solve."""

    q: np.ndarray
    success: bool
    pos_err_m: float
    rot_err_rad: float
    min_clearance_m: float
    elbow_z_margin_m: float
    iters: int
    details: dict[str, float] = field(default_factory=dict)


class GuardedDiffIK:
    """Fast clearance-guarded damped-least-squares IK and 50 Hz differential IK solver.

    Uses a single pre-allocated scratch ``MjData`` and vectorized bounding-sphere
    broadphase culling so repeated IK, velocity-IK, and reachability checks never
    allocate MuJoCo buffers or mutate live ``env.data``.
    """

    def __init__(self, env: Any) -> None:
        self.env = env
        self.model: mujoco.MjModel = env.model
        self.station_spec = env.station_spec

        # Single persistent scratch MjData (ZERO allocations during solves).
        self._scratch: mujoco.MjData = mujoco.MjData(self.model)

        # Pre-allocated Jacobian and distance witness buffers.
        nv = int(self.model.nv)
        self._jp_buf = np.zeros((3, nv), dtype=np.float64)
        self._jr_buf = np.zeros((3, nv), dtype=np.float64)
        self._jp_aux = np.zeros((3, nv), dtype=np.float64)
        self._jr_aux = np.zeros((3, nv), dtype=np.float64)
        self._fromto = np.zeros(6, dtype=np.float64)
        self._eye7 = np.eye(7, dtype=np.float64)

        # Arm indexing, limits, and ergonomic seeds.
        self.arm_qpos_idx: dict[str, np.ndarray] = {
            s: np.asarray(env.arm_qpos_idx[s], dtype=int) for s in ("L", "R")
        }
        self.arm_dof_idx: dict[str, np.ndarray] = {
            s: np.asarray(env.arm_dof_idx[s], dtype=int) for s in ("L", "R")
        }
        self.arm_limits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for side in ("L", "R"):
            if hasattr(env, "task") and hasattr(env.task, "arm_limits"):
                lo, hi = env.task.arm_limits[side]
                self.arm_limits[side] = (
                    np.asarray(lo, dtype=np.float64).copy(),
                    np.asarray(hi, dtype=np.float64).copy(),
                )
            else:
                lo_list, hi_list = [], []
                for qadr in self.arm_qpos_idx[side]:
                    j_matches = np.where(self.model.jnt_qposadr == int(qadr))[0]
                    jid = int(j_matches[0])
                    lo_list.append(float(self.model.jnt_range[jid, 0]))
                    hi_list.append(float(self.model.jnt_range[jid, 1]))
                self.arm_limits[side] = (
                    np.asarray(lo_list, dtype=np.float64),
                    np.asarray(hi_list, dtype=np.float64),
                )

        self.ergo_seed: dict[str, np.ndarray] = {}
        self._alt_wrist_seeds: dict[str, list[np.ndarray]] = {"L": [], "R": []}
        for side in ("L", "R"):
            lo, hi = self.arm_limits[side]
            # Always use the verified upright collision-free seed matched to
            # DATA_COLLECT_POSE_LEFT wrist branches (never the crouched-torso table-penetrating seed).
            seed = UPRIGHT_ERGO_SEED[side]
            base = np.clip(seed, lo, hi).copy()
            self.ergo_seed[side] = base
            # Precompute wrist-unwrapped variants (elbow_yaw rotated by +-pi/2, +-pi)
            # so 180-deg flipped pad/clamp orientations converge in <=8 iters without wraparound.
            variants = [base]
            for d_ey in (math.pi * 0.5, -math.pi * 0.5, math.pi, -math.pi):
                cand = base.copy()
                ey = float(base[4] + d_ey)
                if ey > hi[4]:
                    ey -= 2.0 * math.pi
                elif ey < lo[4]:
                    ey += 2.0 * math.pi
                if lo[4] <= ey <= hi[4]:
                    cand[4] = ey
                    variants.append(cand)
            self._alt_wrist_seeds[side] = variants

        # Site and body IDs.
        self.tcp_site_id: dict[str, int] = {
            s: int(env.tcp_site_id[s]) for s in ("L", "R")
        }
        self.pad_site_id: dict[str, int] = {
            s: int(env.pad_site_id[s]) for s in ("L", "R")
        }
        self.ft_site_id: dict[str, int] = {
            s: int(env.ft_site_id[s]) for s in ("L", "R")
        }
        self.elbow_body_id: dict[str, int] = {
            s: int(env.elbow_body_id[s]) for s in ("L", "R")
        }
        self.shoulder_body_id: dict[str, int] = {
            s: int(
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_shoulder_pitch_link"
                )
            )
            for s in ("L", "R")
        }

        # Tank free-joint metadata for scratch reachability evaluation.
        self.tank_body_id = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tank")
        )
        if self.tank_body_id >= 0 and self.model.body_jntadr[self.tank_body_id] >= 0:
            self.tank_qpos_adr = int(
                self.model.jnt_qposadr[self.model.body_jntadr[self.tank_body_id]]
            )
        else:
            self.tank_qpos_adr = -1

        self.table_height_m = float(self.station_spec.table_height_m)
        self.elbow_floor_z = self.table_height_m + float(
            self.station_spec.elbow_floor_margin_m
        )

        # Cache bounding sphere radii for fast broadphase culling.
        self._geom_rbound = np.asarray(self.model.geom_rbound, dtype=np.float64).copy()
        # Planes / infinite geoms have rbound == 0; mark them large so they are never culled.
        self._geom_rbound[self._geom_rbound <= 0.0] = 1e6

        # Partition collision geom IDs ONCE in __init__.
        self._init_collision_geoms()

        # Precompute nominal local flash/brace geometry for <3 ms reachability checks.
        self._init_reachability_cache()

    def _init_collision_geoms(self) -> None:
        m = self.model
        hand_bodies: dict[str, set[int]] = {"L": set(), "R": set()}
        upper_arm_bodies: dict[str, set[int]] = {"L": set(), "R": set()}
        torso_bodies: set[int] = set()

        for side in ("L", "R"):
            for bname in (
                f"{side}_finger1_link",
                f"{side}_finger2_link",
                f"{side}_pgc_base_link",
            ):
                bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname))
                if bid >= 0:
                    hand_bodies[side].add(bid)
            for bname in (f"{side}_shoulder_roll_link", f"{side}_shoulder_yaw_link"):
                bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname))
                if bid >= 0:
                    upper_arm_bodies[side].add(bid)

        for bname in (
            "torso_link",
            "waist_yaw_link",
            "head_pitch_link",
            "lifter_base_link",
            "lifter_pitch_1_link",
            "lifter_pitch_2_link",
            "lifter_pitch_3_link",
            "base_link",
        ):
            bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname))
            if bid >= 0:
                torso_bodies.add(bid)

        arm_all: dict[str, list[int]] = {"L": [], "R": []}
        arm_distal: dict[str, list[int]] = {"L": [], "R": []}
        arm_non_hand: dict[str, list[int]] = {"L": [], "R": []}
        hand_all: dict[str, list[int]] = {"L": [], "R": []}
        hand_metal: dict[str, list[int]] = {"L": [], "R": []}
        hand_soft: dict[str, list[int]] = {"L": [], "R": []}
        upper_arm: dict[str, list[int]] = {"L": [], "R": []}
        torso_geoms: list[int] = []
        tank_geoms: list[int] = []
        table_geoms: list[int] = []
        conveyor_geoms: list[int] = []

        task_metal_geoms: set[int] = set(
            getattr(getattr(self.env, "task", None), "metal_hand_geom_ids", ())
        )
        for gi in range(m.ngeom):
            if m.geom_contype[gi] <= 0:
                continue
            bid = int(m.geom_bodyid[gi])
            gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""

            if (
                bid == self.tank_body_id
                or gn.startswith("clip_boss_")
                or bn.startswith("clip_boss_")
            ):
                tank_geoms.append(gi)
                continue
            if gn.startswith("table_") and any(
                k in gn for k in ("top", "rail", "apron", "stop", "leg")
            ):
                table_geoms.append(gi)
                continue
            if (
                gn == "rear_conveyor_belt"
                or gn.startswith("left_conv_")
                or gn.startswith("plc_")
                or gn.startswith("chute_")
            ):
                conveyor_geoms.append(gi)
                continue
            if bid in torso_bodies or gn == "base_chassis_col":
                torso_geoms.append(gi)
                continue

            for side in ("L", "R"):
                if bn.startswith(f"{side}_"):
                    arm_all[side].append(gi)
                    if "shoulder_pitch" not in bn and "shoulder_roll" not in bn:
                        arm_distal[side].append(gi)
                    if bid in hand_bodies[side]:
                        hand_all[side].append(gi)
                        if task_metal_geoms:
                            is_soft = gi not in task_metal_geoms
                        else:
                            is_soft = (
                                any(k in gn for k in _SOFT_PAD_KEYWORDS)
                                and "jaw" not in gn
                            )
                        if is_soft:
                            hand_soft[side].append(gi)
                        else:
                            hand_metal[side].append(gi)
                            if any(k in gn for k in _RIGID_BASE_HAND_KEYWORDS):
                                arm_non_hand[side].append(gi)
                    else:
                        arm_non_hand[side].append(gi)
                    if bid in upper_arm_bodies[side]:
                        upper_arm[side].append(gi)
                    break

        self.arm_all_geoms: dict[str, np.ndarray] = {
            s: np.asarray(arm_all[s], dtype=np.int32) for s in ("L", "R")
        }
        self.arm_distal_geoms: dict[str, np.ndarray] = {
            s: np.asarray(arm_distal[s], dtype=np.int32) for s in ("L", "R")
        }
        self.arm_non_hand_geoms: dict[str, np.ndarray] = {
            s: np.asarray(arm_non_hand[s], dtype=np.int32) for s in ("L", "R")
        }
        self.hand_all_geoms: dict[str, np.ndarray] = {
            s: np.asarray(hand_all[s], dtype=np.int32) for s in ("L", "R")
        }
        self.hand_metal_geoms: dict[str, np.ndarray] = {
            s: np.asarray(hand_metal[s], dtype=np.int32) for s in ("L", "R")
        }
        self.hand_soft_geoms: dict[str, np.ndarray] = {
            s: np.asarray(hand_soft[s], dtype=np.int32) for s in ("L", "R")
        }
        self.upper_arm_geoms: dict[str, np.ndarray] = {
            s: np.asarray(upper_arm[s], dtype=np.int32) for s in ("L", "R")
        }
        self.torso_geoms = np.asarray(torso_geoms, dtype=np.int32)
        self.tank_geoms = np.asarray(tank_geoms, dtype=np.int32)
        self.table_geoms = np.asarray(table_geoms, dtype=np.int32)
        self.conveyor_geoms = np.asarray(conveyor_geoms, dtype=np.int32)

        # Pre-gather bounding radii per group for fast vectorized broadphase.
        self._r_arm_all = {
            s: self._geom_rbound[self.arm_all_geoms[s]] for s in ("L", "R")
        }
        self._r_arm_distal = {
            s: self._geom_rbound[self.arm_distal_geoms[s]] for s in ("L", "R")
        }
        self._r_arm_non_hand = {
            s: self._geom_rbound[self.arm_non_hand_geoms[s]] for s in ("L", "R")
        }
        self._r_hand_all = {
            s: self._geom_rbound[self.hand_all_geoms[s]] for s in ("L", "R")
        }
        self._r_hand_metal = {
            s: self._geom_rbound[self.hand_metal_geoms[s]] for s in ("L", "R")
        }
        self._r_upper_arm = {
            s: self._geom_rbound[self.upper_arm_geoms[s]] for s in ("L", "R")
        }
        self._r_torso = self._geom_rbound[self.torso_geoms]
        self._r_tank = self._geom_rbound[self.tank_geoms]
        self._r_table = self._geom_rbound[self.table_geoms]
        self._r_conv = self._geom_rbound[self.conveyor_geoms]

    def _init_reachability_cache(self) -> None:
        """Cache local tank flash lip points and brace points from task layout."""
        task = getattr(self.env, "task", None)
        layout = getattr(task, "layout", None) or {}
        self._local_flash_targets: dict[str, dict[str, np.ndarray]] = {}
        flex_sides = layout.get("flex_sides", {})
        for side_name in ("neg_y", "pos_y"):
            fs = flex_sides.get(side_name)
            if not fs:
                continue
            nu, nv = int(fs["nu"]), int(fs["nv"])
            verts = np.asarray(fs["vertices_in_tank"], dtype=np.float64).reshape(
                nv, nu, 3
            )
            # Representative grasp columns: front/initial end & mid-seam.
            if side_name == "neg_y":
                col_start = nu - 4
                col_mid = min(17, nu - 1)
            else:
                # Short flash (pos_y): col 4..6 sits on +X (R arm, z=1.00 m) at yaw ~ pi,
                # cleanly opposite pos_y_front_edge on -X (L arm).
                col_start = 5
                col_mid = nu // 2
            p_seam_s = verts[0, col_start]
            p_lip_s = verts[nv - 1, col_start]
            p_seam_m = verts[0, col_mid]
            p_lip_m = verts[nv - 1, col_mid]
            out_s = _normalize(
                p_lip_s - p_seam_s,
                np.array([0.0, -1.0 if side_name == "neg_y" else 1.0, 0.0]),
            )
            out_m = _normalize(p_lip_m - p_seam_m, out_s)
            self._local_flash_targets[side_name] = {
                "lip_start": p_lip_s,
                "out_start": out_s,
                "lip_mid": p_lip_m,
                "out_mid": out_m,
            }

        press_zones = getattr(task, "front_edge_press_zones", None) or layout.get(
            "front_edge_press_zones", {}
        )
        thick_zones = getattr(task, "thick_zones", None) or layout.get(
            "thick_zones", {}
        )
        self._local_brace_targets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # Use front_edge_press_zones (high flat crown on robot-facing edge) on both sides.
        for side_name, primary_map, primary_key, fallback_map, fallback_key in (
            ("neg_y", press_zones, "neg_y_front_edge", thick_zones, "neg_y_shoulder"),
            ("pos_y", press_zones, "pos_y_front_edge", thick_zones, "pos_y_shoulder"),
        ):
            zinfo = primary_map.get(primary_key) or fallback_map.get(fallback_key)
            if zinfo is not None:
                pos = np.asarray(zinfo["pos_in_tank"], dtype=np.float64)
                nrm = _normalize(zinfo.get("normal_in_tank", [0.0, 0.0, 1.0]))
            else:
                pos = np.array(
                    [-0.08, -0.30 if side_name == "neg_y" else 0.14, 0.25],
                    dtype=np.float64,
                )
                nrm = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            self._local_brace_targets[side_name] = (pos, nrm)

        # Base / torso / waist joint addresses for scratch resets.
        self._base_qadr = np.array(
            [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                ]
                for jn in ("base_x_joint", "base_y_joint")
                if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn) >= 0
            ],
            dtype=int,
        )
        byaw_jid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "base_yaw_joint"
        )
        self._base_yaw_qadr = (
            int(self.model.jnt_qposadr[byaw_jid]) if byaw_jid >= 0 else -1
        )
        waist_jid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "waist_yaw_joint"
        )
        self._waist_qadr = (
            int(self.model.jnt_qposadr[waist_jid]) if waist_jid >= 0 else -1
        )
        self._lifter_qadr = np.array(
            [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                ]
                for jn in (
                    "lifter_pitch_1_joint",
                    "lifter_pitch_2_joint",
                    "lifter_pitch_3_joint",
                )
                if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn) >= 0
            ],
            dtype=int,
        )

    def _site_id(self, side: str, site_kind: str) -> int:
        if site_kind == "tcp":
            return self.tcp_site_id[side]
        if site_kind in ("pad", "palm"):
            return self.pad_site_id[side]
        if site_kind == "ft":
            return self.ft_site_id[side]
        raise ValueError(
            f"Unknown site_kind {site_kind!r}; expected 'tcp', 'pad', or 'ft'"
        )

    def _min_pair_dist_fast(
        self,
        d: mujoco.MjData,
        geoms_a: np.ndarray,
        r_a: np.ndarray,
        geoms_b: np.ndarray,
        r_b: np.ndarray,
        distmax: float = 0.20,
    ) -> tuple[float, int, int, np.ndarray]:
        """Broadphase-culled exact minimum signed distance between two geom sets.

        Returns ``(dmin, best_ga, best_gb, best_fromto_6)``.
        """
        if geoms_a.size == 0 or geoms_b.size == 0:
            return distmax, -1, -1, np.zeros(6, dtype=np.float64)

        pos_a = d.geom_xpos[geoms_a]  # (Na, 3)
        pos_b = d.geom_xpos[geoms_b]  # (Nb, 3)
        diff = pos_a[:, None, :] - pos_b[None, :, :]
        center_dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        lb = center_dist - (r_a[:, None] + r_b[None, :])

        # Find candidate pairs whose sphere lower bound is below distmax.
        mask = lb < distmax
        if not np.any(mask):
            return distmax, -1, -1, np.zeros(6, dtype=np.float64)

        ia, ib = np.nonzero(mask)
        lb_vals = lb[ia, ib]
        if lb_vals.size > 1:
            order = np.argsort(lb_vals)
            ia = ia[order]
            ib = ib[order]
            lb_vals = lb_vals[order]

        m = self.model
        ft = self._fromto
        dmin = distmax
        best_ga = -1
        best_gb = -1
        best_ft = np.zeros(6, dtype=np.float64)

        for idx in range(lb_vals.size):
            if float(lb_vals[idx]) >= dmin:
                # Sorted by lower bound: no remaining pair can beat dmin.
                break
            ga = int(geoms_a[ia[idx]])
            gb = int(geoms_b[ib[idx]])
            val = float(mujoco.mj_geomDistance(m, d, ga, gb, dmin, ft))
            if val < dmin:
                dmin = val
                best_ga = ga
                best_gb = gb
                best_ft[:] = ft
        return dmin, best_ga, best_gb, best_ft

    def _collect_close_pairs(
        self,
        d: mujoco.MjData,
        geoms_a: np.ndarray,
        r_a: np.ndarray,
        geoms_b: np.ndarray,
        r_b: np.ndarray,
        distmax: float,
        max_pairs: int = 4,
    ) -> list[tuple[float, int, int, np.ndarray]]:
        """Return up to ``max_pairs`` closest geom pairs with signed distance ``< distmax``."""
        if geoms_a.size == 0 or geoms_b.size == 0:
            return []
        pos_a = d.geom_xpos[geoms_a]
        pos_b = d.geom_xpos[geoms_b]
        diff = pos_a[:, None, :] - pos_b[None, :, :]
        center_dist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        lb = center_dist - (r_a[:, None] + r_b[None, :])
        mask = lb < distmax
        if not np.any(mask):
            return []
        ia, ib = np.nonzero(mask)
        lb_vals = lb[ia, ib]
        if lb_vals.size > 1:
            order = np.argsort(lb_vals)
            ia = ia[order]
            ib = ib[order]
            lb_vals = lb_vals[order]
        m = self.model
        ft = self._fromto
        hits: list[tuple[float, int, int, np.ndarray]] = []
        for idx in range(min(lb_vals.size, 24)):
            if float(lb_vals[idx]) >= distmax:
                break
            ga = int(geoms_a[ia[idx]])
            gb = int(geoms_b[ib[idx]])
            val = float(mujoco.mj_geomDistance(m, d, ga, gb, distmax, ft))
            if val < distmax:
                hits.append((val, ga, gb, ft.copy()))
        if len(hits) > max_pairs:
            hits.sort(key=lambda item: item[0])
            hits = hits[:max_pairs]
        return hits

    def _flex_non_hand_pairs(
        self,
        d: mujoco.MjData,
        side: str,
        avoid_flex_sides: tuple[str, ...],
        distmax: float,
        max_pairs: int = 3,
    ) -> tuple[float, list[tuple[float, int, int, np.ndarray]]]:
        """Fast sphere-point clearance from non-hand/camera geoms to live deformable flex vertices."""
        if not avoid_flex_sides:
            return distmax, []
        task = getattr(self.env, "task", None)
        if task is None or not hasattr(task, "flex_vertices_world"):
            return distmax, []
        chunks: list[np.ndarray] = []
        flex_sides_map = getattr(task, "flex_sides", {})
        for fside in avoid_flex_sides:
            if fside in flex_sides_map:
                chunks.append(
                    np.asarray(task.flex_vertices_world(fside), dtype=np.float64)[::2]
                )
                if fside == "neg_y" and getattr(task, "has_neg_y_ear", False):
                    ev = np.asarray(task.ear_vertices_world(), dtype=np.float64)
                    if ev.size > 0:
                        chunks.append(ev[::2])
        if not chunks:
            return distmax, []
        verts = np.vstack(chunks)
        geoms_a = self.arm_non_hand_geoms[side]
        r_a = self._r_arm_non_hand[side]
        if geoms_a.size == 0 or verts.shape[0] == 0:
            return distmax, []
        pos_a = d.geom_xpos[geoms_a]
        diff = pos_a[:, None, :] - verts[None, :, :]
        cdist = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
        v_idx = np.argmin(cdist, axis=1)
        g_dists = cdist[np.arange(geoms_a.size), v_idx] - (r_a + 0.005)
        dmin = float(np.min(g_dists))
        if dmin >= distmax:
            return distmax, []
        order = np.argsort(g_dists)
        pairs: list[tuple[float, int, int, np.ndarray]] = []
        for gi_loc in order[:max_pairs]:
            dist_val = float(g_dists[gi_loc])
            if dist_val >= distmax:
                break
            ga = int(geoms_a[gi_loc])
            p_v = verts[int(v_idx[gi_loc])]
            p_g = pos_a[gi_loc]
            n_gv = _normalize(p_g - p_v, np.array([0.0, 0.0, 1.0], dtype=np.float64))
            p_a = p_g - float(r_a[gi_loc]) * n_gv
            ft = np.concatenate([p_a, p_v])
            pairs.append((dist_val, ga, -1, ft))
        return dmin, pairs

    def _resolve_data(
        self, qpos_or_data: mujoco.MjData | np.ndarray, side: str
    ) -> mujoco.MjData:
        """Resolve an MjData, full qpos, or 7-DoF arm q into a forward-kinematics MjData."""
        if isinstance(qpos_or_data, mujoco.MjData):
            return qpos_or_data
        arr = np.asarray(qpos_or_data, dtype=np.float64)
        d = self._scratch
        if arr.size == self.model.nq:
            d.qpos[:] = arr
        elif arr.size == 7:
            d.qpos[:] = self.env.data.qpos
            d.qpos[self.arm_qpos_idx[side]] = arr
        else:
            raise ValueError(
                f"Expected MjData, full qpos ({self.model.nq}), or 7-DoF arm q, got shape {arr.shape}"
            )
        mujoco.mj_kinematics(self.model, d)
        return d

    def clearance_breakdown(
        self,
        qpos_or_data: mujoco.MjData | np.ndarray,
        side: str,
        allow_tank_contact: bool = False,
        distmax: float = 0.18,
        *,
        avoid_flex_sides: tuple[str, ...] = (),
    ) -> tuple[float, dict[str, float], int, int, np.ndarray]:
        """Compute detailed clearance breakdown and closest-pair witness for ``side``.

        When ``allow_tank_contact=True`` (silicone-pad or silicone-back bracing), soft
        silicone geoms may touch the tank while non-hand links, bare metal hand geoms,
        table, conveyor/PLC/chute, torso/lifter/chassis, and self-collision remain strictly guarded.
        """
        d = self._resolve_data(qpos_or_data, side)

        d_tbl, ga_tbl, gb_tbl, ft_tbl = self._min_pair_dist_fast(
            d,
            self.arm_all_geoms[side],
            self._r_arm_all[side],
            self.table_geoms,
            self._r_table,
            distmax,
        )
        d_conv, ga_conv, gb_conv, ft_conv = self._min_pair_dist_fast(
            d,
            self.arm_all_geoms[side],
            self._r_arm_all[side],
            self.conveyor_geoms,
            self._r_conv,
            distmax,
        )
        d_tank_nh, ga_tnh, gb_tnh, ft_tnh = self._min_pair_dist_fast(
            d,
            self.arm_non_hand_geoms[side],
            self._r_arm_non_hand[side],
            self.tank_geoms,
            self._r_tank,
            distmax,
        )
        d_tank_metal, ga_tm, gb_tm, ft_tm = self._min_pair_dist_fast(
            d,
            self.hand_metal_geoms[side],
            self._r_hand_metal[side],
            self.tank_geoms,
            self._r_tank,
            distmax,
        )
        if allow_tank_contact:
            d_tank_hand, ga_th, gb_th, ft_th = (
                distmax,
                -1,
                -1,
                np.zeros(6, dtype=np.float64),
            )
        else:
            d_tank_hand, ga_th, gb_th, ft_th = self._min_pair_dist_fast(
                d,
                self.hand_all_geoms[side],
                self._r_hand_all[side],
                self.tank_geoms,
                self._r_tank,
                distmax,
            )

        d_torso, ga_tr, gb_tr, ft_tr = self._min_pair_dist_fast(
            d,
            self.arm_distal_geoms[side],
            self._r_arm_distal[side],
            self.torso_geoms,
            self._r_torso,
            distmax,
        )
        d_self, ga_sf, gb_sf, ft_sf = self._min_pair_dist_fast(
            d,
            self.hand_all_geoms[side],
            self._r_hand_all[side],
            self.upper_arm_geoms[side],
            self._r_upper_arm[side],
            distmax,
        )
        other = "R" if side == "L" else "L"
        d_other, ga_ot, gb_ot, ft_ot = self._min_pair_dist_fast(
            d,
            self.arm_distal_geoms[side],
            self._r_arm_distal[side],
            self.arm_distal_geoms[other],
            self._r_arm_distal[other],
            distmax,
        )
        d_flex, flex_pairs = self._flex_non_hand_pairs(
            d, side, avoid_flex_sides, distmax
        )
        if flex_pairs:
            f0 = flex_pairs[0]
            flex_cand = (f0[0], f0[1], f0[2], f0[3])
        else:
            flex_cand = (distmax, -1, -1, np.zeros(6, dtype=np.float64))

        # Pick global minimum pair witness for reporting.
        candidates = (
            (d_tbl, ga_tbl, gb_tbl, ft_tbl),
            (d_conv, ga_conv, gb_conv, ft_conv),
            (d_tank_nh, ga_tnh, gb_tnh, ft_tnh),
            (d_tank_metal, ga_tm, gb_tm, ft_tm),
            (d_tank_hand, ga_th, gb_th, ft_th),
            (d_torso, ga_tr, gb_tr, ft_tr),
            (d_self, ga_sf, gb_sf, ft_sf),
            (d_other, ga_ot, gb_ot, ft_ot),
            flex_cand,
        )
        best = min(candidates, key=lambda c: c[0])
        elbow_z = float(d.xpos[self.elbow_body_id[side], 2])
        elbow_margin = elbow_z - self.elbow_floor_z

        details = {
            "d_table": float(d_tbl),
            "d_conveyor": float(d_conv),
            "d_tank_non_hand": float(d_tank_nh),
            "d_tank_metal": float(d_tank_metal),
            "d_tank_hand": float(d_tank_hand),
            "d_torso": float(d_torso),
            "d_self": float(d_self),
            "d_other_arm": float(d_other),
            "elbow_z_margin": float(elbow_margin),
        }
        if avoid_flex_sides:
            details["d_flex"] = float(d_flex)
        return float(best[0]), details, int(best[1]), int(best[2]), best[3]

    def _collect_all_active_clearance_pairs(
        self,
        d: mujoco.MjData,
        side: str,
        allow_tank_contact: bool,
        safe_margin: float,
        *,
        avoid_flex_sides: tuple[str, ...] = (),
    ) -> list[tuple[float, int, int, np.ndarray]]:
        """Collect ALL obstacle pairs with signed distance ``< safe_margin`` for simultaneous barrier repulsion."""
        pairs: list[tuple[float, int, int, np.ndarray]] = []
        pairs.extend(
            self._collect_close_pairs(
                d,
                self.arm_all_geoms[side],
                self._r_arm_all[side],
                self.table_geoms,
                self._r_table,
                safe_margin,
                max_pairs=3,
            )
        )
        pairs.extend(
            self._collect_close_pairs(
                d,
                self.arm_all_geoms[side],
                self._r_arm_all[side],
                self.conveyor_geoms,
                self._r_conv,
                safe_margin,
                max_pairs=3,
            )
        )
        pairs.extend(
            self._collect_close_pairs(
                d,
                self.arm_non_hand_geoms[side],
                self._r_arm_non_hand[side],
                self.tank_geoms,
                self._r_tank,
                safe_margin,
                max_pairs=3,
            )
        )
        pairs.extend(
            self._collect_close_pairs(
                d,
                self.hand_metal_geoms[side],
                self._r_hand_metal[side],
                self.tank_geoms,
                self._r_tank,
                safe_margin,
                max_pairs=3,
            )
        )
        if not allow_tank_contact:
            pairs.extend(
                self._collect_close_pairs(
                    d,
                    self.hand_all_geoms[side],
                    self._r_hand_all[side],
                    self.tank_geoms,
                    self._r_tank,
                    safe_margin,
                    max_pairs=3,
                )
            )
        pairs.extend(
            self._collect_close_pairs(
                d,
                self.arm_distal_geoms[side],
                self._r_arm_distal[side],
                self.torso_geoms,
                self._r_torso,
                safe_margin,
                max_pairs=3,
            )
        )
        pairs.extend(
            self._collect_close_pairs(
                d,
                self.hand_all_geoms[side],
                self._r_hand_all[side],
                self.upper_arm_geoms[side],
                self._r_upper_arm[side],
                safe_margin,
                max_pairs=2,
            )
        )
        other = "R" if side == "L" else "L"
        pairs.extend(
            self._collect_close_pairs(
                d,
                self.arm_distal_geoms[side],
                self._r_arm_distal[side],
                self.arm_distal_geoms[other],
                self._r_arm_distal[other],
                safe_margin,
                max_pairs=2,
            )
        )
        if avoid_flex_sides:
            _, flex_pairs = self._flex_non_hand_pairs(
                d, side, avoid_flex_sides, safe_margin, max_pairs=3
            )
            pairs.extend(flex_pairs)
        return pairs

    def _multi_pair_clearance_pushout(
        self,
        d: mujoco.MjData,
        side: str,
        close_pairs: list[tuple[float, int, int, np.ndarray]],
        safe_margin: float,
        max_push_rad: float = 0.06,
    ) -> np.ndarray:
        """Simultaneous smooth multi-pair barrier repulsion summing ALL active ``< safe_margin`` pairs.

        Prevents 2-cycle oscillation between competing constraints (e.g. tank vs table) by
        combining weighted repulsive gradients across every close pair in one step.
        """
        if not close_pairs:
            return np.zeros(7, dtype=np.float64)
        dof = self.arm_dof_idx[side]
        m = self.model
        inv_margin = 1.0 / max(float(safe_margin), 1e-3)
        dq_sum = np.zeros(7, dtype=np.float64)
        w_sum = 0.0
        for dist_i, ga, _gb, fromto in close_pairs:
            if ga < 0 or dist_i >= safe_margin:
                continue
            body_a = int(m.geom_bodyid[ga])
            p_a = fromto[:3]
            p_b = fromto[3:6]
            sep = p_a - p_b
            sep_norm = float(np.linalg.norm(sep))
            if sep_norm > 1e-6:
                n_push = sep / sep_norm
                if dist_i < 0.0:
                    n_push = _normalize(d.geom_xpos[ga] - p_b, n_push)
            else:
                n_push = _normalize(
                    d.geom_xpos[ga] - p_b, np.array([0.0, 0.0, 1.0], dtype=np.float64)
                )
            mujoco.mj_jac(m, d, self._jp_aux, self._jr_aux, p_a, body_a)
            J_a = self._jp_aux[:, dof]
            jn = n_push @ J_a
            denom = float(np.dot(jn, jn)) + 2.5e-3
            pen = float(safe_margin - dist_i)
            w_i = 0.35 + (pen * inv_margin)
            step_i = min(0.042, 1.25 * pen)
            dq_sum += w_i * (step_i / denom) * jn
            w_sum += w_i
        if w_sum > 1.0:
            dq_sum /= 1.0 + 0.35 * (w_sum - 1.0)
        return np.clip(dq_sum, -max_push_rad, max_push_rad)

    def _adaptive_dls_pinv(
        self,
        Jm: np.ndarray,
        lam_base: float,
        sigma_thresh: float = 0.03,
    ) -> tuple[np.ndarray, float]:
        """Manipulability-adaptive DLS pseudoinverse guarding near-singular ``sigma_min < 0.03``."""
        sv = np.linalg.svd(Jm, compute_uv=False)
        sigma_min = float(sv[-1]) if sv.size > 0 else 0.0
        if sigma_min < sigma_thresh:
            r = max(0.0, 1.0 - sigma_min / max(sigma_thresh, 1e-6))
            lam = math.sqrt(lam_base * lam_base + (0.14 * r) ** 2)
        else:
            lam = lam_base
        dim = int(Jm.shape[0])
        jjt = Jm @ Jm.T + (lam * lam) * np.eye(dim, dtype=np.float64)
        J_pinv = Jm.T @ np.linalg.solve(jjt, np.eye(dim, dtype=np.float64))
        return J_pinv, sigma_min

    def min_clearance(
        self,
        qpos_or_data: mujoco.MjData | np.ndarray,
        side: str,
        allow_tank_contact: bool = False,
    ) -> float:
        """Fast broadphased minimum signed clearance (m) for ``side``."""
        dmin, _, _, _, _ = self.clearance_breakdown(
            qpos_or_data, side, allow_tank_contact=allow_tank_contact
        )
        return dmin

    def _joint_limit_barrier(self, side: str, q: np.ndarray) -> np.ndarray:
        """Smooth repulsive gradient pushing joints away from the outer 8% of limits."""
        lo, hi = self.arm_limits[side]
        span = np.maximum(hi - lo, 1e-3)
        margin = 0.08 * span
        grad = np.zeros(7, dtype=np.float64)
        low_pen = (lo + margin) - q
        high_pen = q - (hi - margin)
        mask_lo = low_pen > 0.0
        mask_hi = high_pen > 0.0
        grad[mask_lo] += 1.6 * (low_pen[mask_lo] / margin[mask_lo]) ** 2
        grad[mask_hi] -= 1.6 * (high_pen[mask_hi] / margin[mask_hi]) ** 2
        return grad

    def _elbow_floor_push(
        self, d: mujoco.MjData, side: str, margin: float = 0.03
    ) -> np.ndarray:
        """Joint-space upward velocity pushing elbow above ``table_z + elbow_floor_margin``."""
        ebid = self.elbow_body_id[side]
        z_err = (self.elbow_floor_z + margin) - float(d.xpos[ebid, 2])
        if z_err <= 0.0:
            return np.zeros(7, dtype=np.float64)
        dof = self.arm_dof_idx[side]
        mujoco.mj_jacBody(self.model, d, self._jp_aux, self._jr_aux, ebid)
        jz = self._jp_aux[2, dof]  # (7,)
        denom = float(np.dot(jz, jz)) + 1e-3
        step_z = min(0.06, 1.5 * z_err)
        return (step_z / denom) * jz

    def _clearance_pushout(
        self,
        d: mujoco.MjData,
        side: str,
        dmin: float,
        ga: int,
        fromto: np.ndarray,
        safe_margin: float,
        max_push_rad: float = 0.06,
    ) -> np.ndarray:
        """Compute repulsive arm joint step pushing closest arm geom away from obstacle."""
        if ga < 0 or dmin >= safe_margin:
            return np.zeros(7, dtype=np.float64)
        body_a = int(self.model.geom_bodyid[ga])
        p_a = fromto[:3]
        p_b = fromto[3:6]
        sep = p_a - p_b
        sep_norm = float(np.linalg.norm(sep))
        if sep_norm > 1e-6:
            n_push = sep / sep_norm
            if dmin < 0.0:
                # When penetrating, fromto points from a to b -> reverse if needed.
                # Verify direction using geom centers.
                n_push = _normalize(d.geom_xpos[ga] - p_b, n_push)
        else:
            n_push = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        dof = self.arm_dof_idx[side]
        mujoco.mj_jac(self.model, d, self._jp_aux, self._jr_aux, p_a, body_a)
        J_a = self._jp_aux[:, dof]  # (3, 7)
        jn = n_push @ J_a  # (7,)
        denom = float(np.dot(jn, jn)) + 2.5e-3
        pen = safe_margin - dmin
        dq_push = (min(0.04, 1.2 * pen) / denom) * jn
        return np.clip(dq_push, -max_push_rad, max_push_rad)

    def get_base_frame(
        self, use_scratch_qpos: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return robot base frame ``(base_pos_3, u_fwd_3, u_left_3, u_up_3)``."""
        if not use_scratch_qpos and hasattr(self.env, "get_base_frame"):
            return self.env.get_base_frame()
        d = self._scratch if use_scratch_qpos else self.env.data
        bx = (
            float(d.qpos[self._base_qadr[0]])
            if self._base_qadr.size >= 1
            else float(self.station_spec.base_se2[0])
        )
        by = (
            float(d.qpos[self._base_qadr[1]])
            if self._base_qadr.size >= 2
            else float(self.station_spec.base_se2[1])
        )
        byaw = (
            float(d.qpos[self._base_yaw_qadr])
            if self._base_yaw_qadr >= 0
            else float(self.station_spec.base_se2[2])
        )
        u_fwd, u_left, u_up = _base_frame_from_yaw(byaw)
        return np.array([bx, by, 0.0], dtype=np.float64), u_fwd, u_left, u_up

    def clamp_orientation(
        self,
        n_out: np.ndarray,
        n_sheet: np.ndarray,
        side: str,
        pitch_into_sheet_rad: float = 0.04,
        robot_fwd: np.ndarray | None = None,
        use_scratch_qpos: bool = False,
        outward_c2b: bool = False,
    ) -> np.ndarray:
        """Equivariant ``clamp_orientation`` using live (or scratch) robot base frame."""
        if robot_fwd is None:
            _, u_fwd, _, _ = self.get_base_frame(use_scratch_qpos=use_scratch_qpos)
        else:
            u_fwd = robot_fwd
        return clamp_orientation(
            n_out,
            n_sheet,
            side,
            pitch_into_sheet_rad=pitch_into_sheet_rad,
            robot_fwd=u_fwd,
            outward_c2b=outward_c2b,
        )

    def human_forehand_clamp_orientation(
        self,
        arm: str,
        approach_dir: np.ndarray,
        sheet_normal: np.ndarray,
        *,
        pitch_into_sheet_rad: float = 0.04,
        inward_toe_rad: float = 0.0,
        robot_fwd: np.ndarray | None = None,
        robot_left: np.ndarray | None = None,
        use_scratch_qpos: bool = False,
    ) -> np.ndarray:
        """Equivariant ``human_forehand_clamp_orientation`` using live or scratch base frame."""
        if robot_fwd is None or robot_left is None:
            _, u_fwd, u_left, _ = self.get_base_frame(use_scratch_qpos=use_scratch_qpos)
            rf = u_fwd if robot_fwd is None else robot_fwd
            rl = u_left if robot_left is None else robot_left
        else:
            rf, rl = robot_fwd, robot_left
        return human_forehand_clamp_orientation(
            arm,
            approach_dir,
            sheet_normal,
            pitch_into_sheet_rad=pitch_into_sheet_rad,
            inward_toe_rad=inward_toe_rad,
            robot_fwd=rf,
            robot_left=rl,
        )

    def silicone_back_brace_orientation(
        self,
        surface_normal: np.ndarray,
        side: str,
        forward_hint: np.ndarray | None = None,
        pitch_rad: float = -0.10,
        robot_fwd: np.ndarray | None = None,
        robot_left: np.ndarray | None = None,
        use_scratch_qpos: bool = False,
    ) -> np.ndarray:
        """Equivariant ``silicone_back_brace_orientation`` using live or scratch base frame."""
        if robot_fwd is None or robot_left is None:
            _, u_fwd, u_left, _ = self.get_base_frame(use_scratch_qpos=use_scratch_qpos)
            rf = u_fwd if robot_fwd is None else robot_fwd
            rl = u_left if robot_left is None else robot_left
        else:
            rf, rl = robot_fwd, robot_left
        return silicone_back_brace_orientation(
            surface_normal,
            side,
            forward_hint=forward_hint,
            pitch_rad=pitch_rad,
            robot_fwd=rf,
            robot_left=rl,
        )

    def bevel_brace_orientation(
        self,
        surface_normal: np.ndarray,
        side: str,
        forward_hint: np.ndarray | None = None,
        pitch_rad: float = BEVEL_BRACE_PITCH_RAD,
        robot_fwd: np.ndarray | None = None,
        robot_left: np.ndarray | None = None,
        use_scratch_qpos: bool = False,
    ) -> np.ndarray:
        """Equivariant ``bevel_brace_orientation`` using live or scratch base frame."""
        if robot_fwd is None or robot_left is None:
            _, u_fwd, u_left, _ = self.get_base_frame(use_scratch_qpos=use_scratch_qpos)
            rf = u_fwd if robot_fwd is None else robot_fwd
            rl = u_left if robot_left is None else robot_left
        else:
            rf, rl = robot_fwd, robot_left
        return bevel_brace_orientation(
            surface_normal,
            side,
            forward_hint=forward_hint,
            pitch_rad=pitch_rad,
            robot_fwd=rf,
            robot_left=rl,
        )

    def pad_brace_orientation(
        self,
        surface_normal: np.ndarray,
        side: str,
        forward_hint: np.ndarray | None = None,
        jaw_lift_rad: float = 0.18,
        robot_fwd: np.ndarray | None = None,
        robot_left: np.ndarray | None = None,
        use_scratch_qpos: bool = False,
    ) -> np.ndarray:
        """Equivariant ``pad_brace_orientation`` using live (or scratch) robot base frame."""
        if robot_fwd is None or robot_left is None:
            _, u_fwd, u_left, _ = self.get_base_frame(use_scratch_qpos=use_scratch_qpos)
            rf = u_fwd if robot_fwd is None else robot_fwd
            rl = u_left if robot_left is None else robot_left
        else:
            rf, rl = robot_fwd, robot_left
        return pad_brace_orientation(
            surface_normal,
            side,
            forward_hint=forward_hint,
            jaw_lift_rad=jaw_lift_rad,
            robot_fwd=rf,
            robot_left=rl,
        )

    def _best_wrist_seed(
        self,
        side: str,
        target_rot: np.ndarray | None,
        site_kind: str,
        use_scratch_qpos: bool = True,
        *,
        prefer_current_q: bool = False,
    ) -> np.ndarray:
        """Pick the ergonomic wrist-roll variant closest to ``target_rot``.

        When ``prefer_current_q=True`` (used for bevel/back bracing), includes the
        live arm posture and penalizes large ``j4`` flips from the current branch so
        the wrist avoids gratuitous 180-deg rollovers during brace approach.
        """
        if target_rot is None:
            return self.ergo_seed[side]
        m = self.model
        d = self._scratch
        if not use_scratch_qpos:
            d.qpos[:] = self.env.data.qpos
        qadr = self.arm_qpos_idx[side]
        saved_q = d.qpos[qadr].copy()
        site = self._site_id(side, site_kind)
        best_q = self.ergo_seed[side]
        best_score = -1e9
        for cand in self._alt_wrist_seeds[side]:
            d.qpos[qadr] = cand
            mujoco.mj_kinematics(m, d)
            cur_r = d.site_xmat[site].reshape(3, 3)
            # Maximize trace(target_rot @ cur_r.T) == sum(target_rot * cur_r).
            tr = float(np.sum(target_rot * cur_r))
            score = (
                tr - 0.15 * abs(float(cand[4] - saved_q[4])) if prefer_current_q else tr
            )
            if score > best_score:
                best_score = score
                best_q = cand
        d.qpos[qadr] = saved_q
        return best_q

    def solve_arm_ik(
        self,
        side: str,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None = None,
        site_kind: str = "tcp",
        q_init: np.ndarray | None = None,
        rot_weight: float = 0.35,
        max_iters: int = 24,
        pos_tol_m: float = 0.003,
        rot_tol_rad: float = 0.05,
        check_clearance: bool = True,
        allow_tank_contact: bool = False,
        safe_margin: float = 0.015,
        q_ref_bias: np.ndarray | None = None,
        null_weight: float = 0.08,
        max_step_rad: float = 0.14,
        allow_reseed: bool = False,
        use_scratch_qpos: bool = False,
        avoid_flex_sides: tuple[str, ...] = (),
    ) -> IKResult:
        """Solve clearance-guarded damped-least-squares IK on scratch ``MjData``.

        Never mutates ``env.data``. When ``use_scratch_qpos=True``, keeps the
        current ``self._scratch.qpos`` base/tank/other-arm state instead of
        copying from ``env.data`` (used internally by ``check_pose_reachability``).
        """
        m = self.model
        d = self._scratch
        if not use_scratch_qpos:
            d.qpos[:] = self.env.data.qpos

        qadr = self.arm_qpos_idx[side]
        dof = self.arm_dof_idx[side]
        lo, hi = self.arm_limits[side]
        site = self._site_id(side, site_kind)
        tgt_p = np.asarray(target_pos, dtype=np.float64)
        tgt_r = (
            None
            if target_rot is None
            else np.asarray(target_rot, dtype=np.float64).reshape(3, 3)
        )

        if q_init is None:
            q_start = np.clip(d.qpos[qadr], lo, hi).copy()
        else:
            q_start = np.clip(np.asarray(q_init, dtype=np.float64), lo, hi).copy()

        # Blend current/start posture with ergonomic seed only on matching branches so
        # wrist configurations on the opposite branch (e.g. flat-pad brace) are never dragged.
        if q_ref_bias is not None:
            q_bias = np.clip(np.asarray(q_ref_bias, dtype=np.float64), lo, hi)
        else:
            q_ergo = self.ergo_seed[side]
            q_bias = 0.70 * q_start + 0.30 * q_ergo
            branch_diff = np.abs(q_start - q_ergo) > 1.2
            q_bias[branch_diff] = q_start[branch_diff]

        def _run_once(q0: np.ndarray, bias: np.ndarray) -> IKResult:
            q_cur = q0.copy()
            jp = self._jp_buf
            jr = self._jr_buf
            eye7 = self._eye7
            pos_err = float("inf")
            rot_err = 0.0
            n_iter = 0

            # Phase 1: fast damped least-squares kinematics convergence (no per-iter GJK).
            for it in range(max_iters):
                n_iter = it + 1
                d.qpos[qadr] = q_cur
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)

                err_p = tgt_p - d.site_xpos[site]
                pos_err = float(np.linalg.norm(err_p))

                if tgt_r is not None:
                    cur_r = d.site_xmat[site].reshape(3, 3)
                    rv = rotmat_to_rotvec(tgt_r @ cur_r.T)
                    rot_err = float(np.linalg.norm(rv))
                    if pos_err <= pos_tol_m and rot_err <= rot_tol_rad:
                        break
                    mujoco.mj_jacSite(m, d, jp, jr, site)
                    # Trust-region clamping keeps large orientation errors from hijacking
                    # position convergence and slamming shoulder_roll into joint limits.
                    ep_step = err_p * (0.16 / pos_err) if pos_err > 0.16 else err_p
                    rv_step = rv * (0.45 / rot_err) if rot_err > 0.45 else rv
                    rw_eff = rot_weight * (0.35 if pos_err > 0.15 else 1.0)
                    Jm = np.vstack([jp[:, dof], jr[:, dof] * rw_eff])
                    em = np.concatenate([ep_step, rv_step * rw_eff])
                else:
                    rot_err = 0.0
                    if pos_err <= pos_tol_m:
                        break
                    mujoco.mj_jacSite(m, d, jp, jr, site)
                    Jm = jp[:, dof]
                    em = err_p

                lam_base = 0.022 if pos_err < 0.05 else 0.042
                J_pinv, _sigma_min = self._adaptive_dls_pinv(Jm, lam_base=lam_base)
                N_proj = eye7 - J_pinv @ Jm

                dq_task = J_pinv @ em
                dq_null = null_weight * (
                    bias - q_cur
                ) + 0.04 * self._joint_limit_barrier(side, q_cur)
                dq = dq_task + N_proj @ dq_null

                dq_elbow = self._elbow_floor_push(d, side, margin=0.025)
                if np.any(dq_elbow):
                    dq = dq + N_proj @ dq_elbow + 0.25 * dq_elbow

                q_cur = np.clip(
                    q_cur + np.clip(dq, -max_step_rad, max_step_rad), lo, hi
                )

            # Phase 2: simultaneous multi-pair barrier clearance refinement ONLY if needed.
            d.qpos[qadr] = q_cur
            mujoco.mj_kinematics(m, d)
            if check_clearance:
                dmin_f, details, _, _, _ = self.clearance_breakdown(
                    d,
                    side,
                    allow_tank_contact=allow_tank_contact,
                    avoid_flex_sides=avoid_flex_sides,
                )
                if dmin_f < safe_margin:
                    for _ in range(10):
                        mujoco.mj_comPos(m, d)
                        err_p = tgt_p - d.site_xpos[site]
                        mujoco.mj_jacSite(m, d, jp, jr, site)
                        if tgt_r is not None:
                            cur_r = d.site_xmat[site].reshape(3, 3)
                            rv = rotmat_to_rotvec(tgt_r @ cur_r.T)
                            Jm = np.vstack([jp[:, dof], jr[:, dof] * rot_weight])
                            em = np.concatenate([err_p, rv * rot_weight])
                        else:
                            Jm = jp[:, dof]
                            em = err_p
                        J_pinv, _sigma_min = self._adaptive_dls_pinv(Jm, lam_base=0.030)
                        N_proj = eye7 - J_pinv @ Jm
                        close_pairs = self._collect_all_active_clearance_pairs(
                            d,
                            side,
                            allow_tank_contact=allow_tank_contact,
                            safe_margin=safe_margin,
                            avoid_flex_sides=avoid_flex_sides,
                        )
                        dq_push = self._multi_pair_clearance_pushout(
                            d, side, close_pairs, safe_margin=safe_margin
                        )
                        # Resolve margins purely in nullspace when safe; relax task smoothly if penetrating.
                        relax = (
                            0.0
                            if dmin_f >= 0.005
                            else float(
                                np.clip(0.45 * (0.005 - dmin_f) / 0.005, 0.05, 0.45)
                            )
                        )
                        dq = J_pinv @ em + N_proj @ dq_push + relax * dq_push
                        q_cur = np.clip(
                            q_cur
                            + np.clip(dq, -max_step_rad * 0.6, max_step_rad * 0.6),
                            lo,
                            hi,
                        )
                        d.qpos[qadr] = q_cur
                        mujoco.mj_kinematics(m, d)
                        dmin_f, details, _, _, _ = self.clearance_breakdown(
                            d,
                            side,
                            allow_tank_contact=allow_tank_contact,
                            avoid_flex_sides=avoid_flex_sides,
                        )
                        if dmin_f >= safe_margin:
                            break
            else:
                elbow_margin = (
                    float(d.xpos[self.elbow_body_id[side], 2]) - self.elbow_floor_z
                )
                dmin_f = 0.20
                details = {"elbow_z_margin": elbow_margin}

            # Evaluate final manipulability sigma_min at converged posture.
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, jp, jr, site)
            J_final = (
                np.vstack([jp[:, dof], jr[:, dof] * rot_weight])
                if tgt_r is not None
                else jp[:, dof]
            )
            sv_final = np.linalg.svd(J_final, compute_uv=False)
            details["sigma_min"] = float(sv_final[-1]) if sv_final.size > 0 else 0.0

            pos_err = float(np.linalg.norm(tgt_p - d.site_xpos[site]))
            if tgt_r is not None:
                cur_r = d.site_xmat[site].reshape(3, 3)
                rot_err = float(np.linalg.norm(rotmat_to_rotvec(tgt_r @ cur_r.T)))
            else:
                rot_err = 0.0

            elbow_margin = float(details.get("elbow_z_margin", 0.1))
            ok = (
                pos_err <= max(pos_tol_m * 2.5, 0.008)
                and (tgt_r is None or rot_err <= max(rot_tol_rad * 2.5, 0.16))
                and (not check_clearance or dmin_f >= 0.002)
                and elbow_margin >= -0.005
            )
            return IKResult(
                q=q_cur,
                success=bool(ok),
                pos_err_m=pos_err,
                rot_err_rad=rot_err,
                min_clearance_m=dmin_f,
                elbow_z_margin_m=elbow_margin,
                iters=n_iter,
                details=details,
            )

        res = _run_once(q_start, q_bias)
        if not res.success and allow_reseed:
            s_sign = 1.0 if side == "L" else -1.0
            wrist_seed = self._best_wrist_seed(
                side, tgt_r, site_kind, use_scratch_qpos=True
            )
            # Forward elbow-out forehand seed in the natural DATA_COLLECT_POSE_LEFT branch.
            forehand_seed = np.clip(
                np.array(
                    [
                        0.95 * s_sign,
                        -1.32,
                        0.72 * s_sign,
                        -1.55,
                        -2.45 * s_sign,
                        -1.10 * s_sign,
                        -0.15,
                    ],
                    dtype=np.float64,
                ),
                lo,
                hi,
            )
            alt_seeds = (
                forehand_seed,
                self.ergo_seed[side],
                wrist_seed,
                np.clip(
                    wrist_seed
                    + np.array([0.0, -0.22, 0.35 * s_sign, -0.15, 0.0, 0.0, 0.0]),
                    lo,
                    hi,
                ),
            )
            best = res
            for seed in alt_seeds:
                cand = _run_once(seed, seed)
                if (
                    cand.success
                    and (
                        not best.success or cand.min_clearance_m > best.min_clearance_m
                    )
                ) or (
                    not best.success
                    and (
                        cand.pos_err_m < best.pos_err_m
                        and cand.min_clearance_m >= best.min_clearance_m - 0.005
                    )
                ):
                    best = cand
                    if best.success and best.min_clearance_m >= safe_margin:
                        break
            res = best
        return res

    def step_differential_ik(
        self,
        side: str,
        v_pos: np.ndarray,
        w_rot: np.ndarray | None = None,
        site_kind: str = "tcp",
        dt: float = 0.02,
        max_dq_rad: float = 0.08,
        check_clearance: bool = True,
        allow_tank_contact: bool = False,
        q_cur: np.ndarray | None = None,
        rot_weight: float = 0.35,
        safe_margin: float = 0.014,
        avoid_flex_sides: tuple[str, ...] = (),
    ) -> np.ndarray:
        """Ultra-fast single-step differential velocity IK (<0.25 ms per tick).

        Uses manipulability-adaptive DLS damping and simultaneous multi-pair smooth
        barrier repulsion across all active obstacles. Returns the next 7-DoF arm
        joint target ``q_des`` clipped to joint limits and ``max_dq_rad`` step bounds.
        """
        m = self.model
        qadr = self.arm_qpos_idx[side]
        dof = self.arm_dof_idx[side]
        lo, hi = self.arm_limits[side]
        site = self._site_id(side, site_kind)

        if q_cur is None:
            # Read-only Jacobian query directly on live env.data (already forward-updated).
            d = self.env.data
            q_now = d.qpos[qadr].copy()
        else:
            d = self._scratch
            d.qpos[:] = self.env.data.qpos
            q_now = np.clip(np.asarray(q_cur, dtype=np.float64), lo, hi)
            d.qpos[qadr] = q_now
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)

        jp = self._jp_buf
        jr = self._jr_buf
        mujoco.mj_jacSite(m, d, jp, jr, site)

        dp = np.asarray(v_pos, dtype=np.float64) * float(dt)
        if w_rot is not None:
            dr = np.asarray(w_rot, dtype=np.float64) * float(dt) * float(rot_weight)
            Jm = np.vstack([jp[:, dof], jr[:, dof] * float(rot_weight)])
            em = np.concatenate([dp, dr])
        else:
            Jm = jp[:, dof]
            em = dp

        J_pinv, _ = self._adaptive_dls_pinv(Jm, lam_base=0.032)
        N_proj = self._eye7 - J_pinv @ Jm

        q_ergo = self.ergo_seed[side]
        ergo_delta = np.clip(q_ergo - q_now, -0.5, 0.5)
        # Never pull across a >1.2 rad wrist branch gap (prevents nullspace saturation drift).
        for k_w in (4, 5, 6):
            if abs(float(q_ergo[k_w] - q_now[k_w])) > 1.2:
                ergo_delta[k_w] = 0.0
        dq_null_raw = 0.020 * ergo_delta + 0.03 * self._joint_limit_barrier(side, q_now)
        dq_null_proj = N_proj @ dq_null_raw
        null_cap = 0.25 * float(max_dq_rad)
        null_peak = float(np.max(np.abs(dq_null_proj)))
        if null_peak > null_cap and null_peak > 1e-12:
            dq_null_proj = dq_null_proj * (null_cap / null_peak)
        dq = J_pinv @ em + dq_null_proj

        dq_elbow = self._elbow_floor_push(d, side, margin=0.020)
        if np.any(dq_elbow):
            dq = dq + N_proj @ dq_elbow + 0.25 * dq_elbow

        if check_clearance:
            close_pairs = self._collect_all_active_clearance_pairs(
                d,
                side,
                allow_tank_contact=allow_tank_contact,
                safe_margin=safe_margin,
                avoid_flex_sides=avoid_flex_sides,
            )
            if close_pairs:
                dmin_c = min(p[0] for p in close_pairs)
                dq_push = self._multi_pair_clearance_pushout(
                    d,
                    side,
                    close_pairs,
                    safe_margin=safe_margin,
                    max_push_rad=max_dq_rad * 0.65,
                )
                relax = (
                    0.0
                    if dmin_c >= 0.005
                    else float(np.clip(0.40 * (0.005 - dmin_c) / 0.005, 0.08, 0.40))
                )
                dq = dq + N_proj @ dq_push + relax * dq_push

        # Scale uniformly rather than elementwise clipping so Cartesian motion direction is preserved.
        dq_peak = float(np.max(np.abs(dq)))
        if dq_peak > float(max_dq_rad) and dq_peak > 1e-12:
            dq = dq * (float(max_dq_rad) / dq_peak)
        return np.clip(q_now + dq, lo, hi)

    def choose_bimanual_roles(
        self, p_peel: np.ndarray, p_brace: np.ndarray
    ) -> tuple[str, str]:
        """Choose ``(peel_arm, brace_arm)`` geometrically to avoid arm crossing.

        Projects ``p_peel - p_brace`` onto the robot's left->right shoulder axis
        (in world coordinates) so the right arm handles the right-most target and
        the left arm handles the left-most target at any tank yaw or station layout.
        """
        d = self.env.data
        p_l = d.xpos[self.shoulder_body_id["L"]]
        p_r = d.xpos[self.shoulder_body_id["R"]]
        _, _, u_left, _ = self.get_base_frame(use_scratch_qpos=False)
        right_axis = _normalize(p_r - p_l, -u_left)
        if float(np.dot(np.asarray(p_peel) - np.asarray(p_brace), right_axis)) >= 0.0:
            return "R", "L"
        return "L", "R"

    def check_pose_reachability(
        self,
        tank_x: float,
        tank_y: float,
        tank_yaw_rad: float,
        skill: SkillKind | str,
        base_se2: tuple[float, float, float] | None = None,
    ) -> tuple[bool, dict[str, float]]:
        """Evaluate equivariant dual-arm reachability & clearance in scratch ``MjData`` (<3 ms).

        Never mutates ``env.data``. Supports both South (``byaw = +pi/2``) and West
        (``byaw = 0``) corridors and all ``SkillKind`` variants (peel, funnel, chained).
        """
        sk = SkillKind(skill) if isinstance(skill, str) else skill
        m = self.model
        d = self._scratch
        d.qpos[:] = self.env.data.qpos

        # Reset robot to requested (or corridor-default) stance in scratch.
        if base_se2 is not None:
            bx, by, byaw = float(base_se2[0]), float(base_se2[1]), float(base_se2[2])
        else:
            bx, by, byaw = self.station_spec.get_base_se2(sk)
        u_fwd, u_left, u_up = _base_frame_from_yaw(byaw)
        u_right = -u_left

        if self._base_qadr.size == 2:
            d.qpos[self._base_qadr[0]] = float(bx)
            d.qpos[self._base_qadr[1]] = float(by)
        if self._base_yaw_qadr >= 0:
            d.qpos[self._base_yaw_qadr] = float(byaw)
        if self._waist_qadr >= 0:
            d.qpos[self._waist_qadr] = float(self.station_spec.waist_yaw_rad)
        if self._lifter_qadr.size == 3:
            d.qpos[self._lifter_qadr] = np.asarray(
                self.station_spec.torso_work_q, dtype=np.float64
            )
        for s in ("L", "R"):
            d.qpos[self.arm_qpos_idx[s]] = self.ergo_seed[s]

        # Place tank at candidate (x, y, yaw) in scratch.
        c = math.cos(float(tank_yaw_rad))
        s_y = math.sin(float(tank_yaw_rad))
        R_tank = np.array(
            [[c, -s_y, 0.0], [s_y, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        p_tank = np.array(
            [float(tank_x), float(tank_y), self.table_height_m], dtype=np.float64
        )
        if self.tank_qpos_adr >= 0:
            d.qpos[self.tank_qpos_adr : self.tank_qpos_adr + 3] = p_tank
            half = 0.5 * float(tank_yaw_rad)
            d.qpos[self.tank_qpos_adr + 3 : self.tank_qpos_adr + 7] = [
                math.cos(half),
                0.0,
                0.0,
                math.sin(half),
            ]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)

        # Quick table-bounds sanity check.
        tx0, tx1 = self.station_spec.table_x_range
        ty0, ty1 = self.station_spec.table_y_range
        if not (
            tx0 + 0.15 <= tank_x <= tx1 - 0.15 and ty0 + 0.25 <= tank_y <= ty1 - 0.25
        ):
            return False, {"reason_table_oob": 1.0}

        if sk in (
            SkillKind.FLASH_PULL_WEST_ALIGN,
            SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE,
        ):
            # Zero-tank-contact pos_y flash pull reachability on interior cols 3..5.
            task = getattr(self.env, "task", None)
            layout = getattr(task, "layout", None) or {}
            fs_py = (layout.get("flex_sides") or {}).get("pos_y")
            if not fs_py:
                return False, {"reason_missing_layout": 1.0}
            nu_py, nv_py = int(fs_py["nu"]), int(fs_py["nv"])
            v_py = np.asarray(fs_py["vertices_in_tank"], dtype=np.float64).reshape(
                nv_py, nu_py, 3
            )
            p_sh_l = d.xpos[self.shoulder_body_id["L"]]
            p_sh_r = d.xpos[self.shoulder_body_id["R"]]
            best_dist = float("inf")
            best_col = -1
            for col in (4, 5, 3):
                if col >= nu_py:
                    continue
                p_lip = p_tank + R_tank @ v_py[nv_py - 1, col]
                dl = float(np.linalg.norm(p_lip - p_sh_l))
                dr = float(np.linalg.norm(p_lip - p_sh_r))
                d_min = min(dl, dr)
                if d_min < best_dist:
                    best_dist = d_min
                    best_col = col
            # Hard Cruzr S2 straight-arm shoulder-to-lip reach ceiling is 0.9035 m.
            if best_dist > 0.900 or best_col < 0:
                return False, {
                    "reason": "pos_y_out_of_reach",
                    "min_shoulder_lip_dist_m": round(best_dist, 4),
                    "best_col": float(best_col),
                }
            return True, {
                "min_shoulder_lip_dist_m": round(best_dist, 4),
                "best_col": float(best_col),
            }

        if sk in (
            SkillKind.FLASH_PULL_SOUTH_ALIGN,
            SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE,
        ):
            # Zero-tank-contact neg_y flash pull reachability on clip-backed L cols 10..13 & R cols 21..22.
            task = getattr(self.env, "task", None)
            layout = getattr(task, "layout", None) or {}
            fs_ny = (layout.get("flex_sides") or {}).get("neg_y")
            if not fs_ny:
                return False, {"reason_missing_layout": 1.0}
            nu_ny, nv_ny = int(fs_ny["nu"]), int(fs_ny["nv"])
            v_ny = np.asarray(fs_ny["vertices_in_tank"], dtype=np.float64).reshape(
                nv_ny, nu_ny, 3
            )
            p_sh_l = d.xpos[self.shoulder_body_id["L"]]
            p_sh_r = d.xpos[self.shoulder_body_id["R"]]
            best_dist = float("inf")
            best_col = -1
            for col in (10, 11, 12, 13):
                if col < nu_ny:
                    p_lip = p_tank + R_tank @ v_ny[nv_ny - 1, col]
                    dl = float(np.linalg.norm(p_lip - p_sh_l))
                    if dl < best_dist:
                        best_dist = dl
                        best_col = col
            for col in (22, 21):
                if col < nu_ny:
                    p_lip = p_tank + R_tank @ v_ny[nv_ny - 1, col]
                    dr = float(np.linalg.norm(p_lip - p_sh_r))
                    if dr < best_dist:
                        best_dist = dr
                        best_col = col
            if best_dist > 0.900 or best_col < 0:
                return False, {
                    "reason": "neg_y_out_of_reach",
                    "min_shoulder_lip_dist_m": round(best_dist, 4),
                    "best_col": float(best_col),
                }
            return True, {
                "min_shoulder_lip_dist_m": round(best_dist, 4),
                "best_col": float(best_col),
            }

        if sk in (
            SkillKind.ALIGN_SOUTH_FIXED,
            SkillKind.FUNNEL_SOUTH_DROP,
            SkillKind.FUNNEL_WEST_ALIGN,
            SkillKind.CHAINED_SOUTH_CYCLE,
            SkillKind.CHAINED_WEST_CYCLE,
        ):
            # Equivariant sidewall reachability check: pick robot-facing tank half.
            # sgn > 0: neg_y faces robot (-u_fwd); sgn < 0: pos_y faces robot (-u_fwd).
            sgn = 1.0 if float(np.dot(R_tank[:, 0], u_right)) >= 0.0 else -1.0
            if sgn > 0.0:
                p_wall_l = p_tank + R_tank @ np.array(
                    [-0.228, -0.24, 0.22], dtype=np.float64
                )
                n_wall_l = _normalize(
                    R_tank @ np.array([-1.0, 0.0, 0.0], dtype=np.float64)
                )
                p_wall_r = p_tank + R_tank @ np.array(
                    [0.215, -0.24, 0.18], dtype=np.float64
                )
                n_wall_r = _normalize(
                    R_tank @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
                )
                fwd_l = _normalize(R_tank @ np.array([0.0, 1.0, 0.0], dtype=np.float64))
                fwd_r = _normalize(
                    R_tank @ np.array([0.0, 0.707, -0.707], dtype=np.float64)
                )
            else:
                p_wall_l = p_tank + R_tank @ np.array(
                    [0.228, 0.20, 0.22], dtype=np.float64
                )
                n_wall_l = _normalize(
                    R_tank @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
                )
                p_wall_r = p_tank + R_tank @ np.array(
                    [-0.228, 0.24, 0.20], dtype=np.float64
                )
                n_wall_r = _normalize(
                    R_tank @ np.array([-1.0, 0.0, 0.0], dtype=np.float64)
                )
                fwd_l = _normalize(u_fwd + 0.10 * u_up)
                fwd_r = _normalize(u_fwd + 0.10 * u_up)

            p_sh_l = d.xpos[self.shoulder_body_id["L"]]
            p_sh_r = d.xpos[self.shoulder_body_id["R"]]
            dist_l = float(np.linalg.norm(p_wall_l - p_sh_l))
            dist_r = float(np.linalg.norm(p_wall_r - p_sh_r))

            is_wide_funnel = sk in (
                SkillKind.FUNNEL_SOUTH_DROP,
                SkillKind.FUNNEL_WEST_ALIGN,
                SkillKind.CHAINED_SOUTH_CYCLE,
                SkillKind.CHAINED_WEST_CYCLE,
            )
            max_wall_dist = 0.90 if is_wide_funnel else 0.84
            if is_wide_funnel:
                # Wide funnel drops may start shifted to one side so one arm reaches first.
                if min(dist_l, dist_r) > max_wall_dist or max(dist_l, dist_r) > 1.02:
                    return False, {
                        "align_wall_l_dist_m": dist_l,
                        "align_wall_r_dist_m": dist_r,
                    }
            elif dist_l > max_wall_dist or dist_r > max_wall_dist:
                return False, {
                    "align_wall_l_dist_m": dist_l,
                    "align_wall_r_dist_m": dist_r,
                }

            jaw_lift_r = 0.34 if sgn > 0.0 else 0.22
            wall_standoff = 0.020 if sgn > 0.0 else 0.025
            rot_l = pad_brace_orientation(
                n_wall_l,
                "L",
                forward_hint=fwd_l,
                jaw_lift_rad=0.18,
                robot_fwd=u_fwd,
                robot_left=u_left,
            )
            rot_r = pad_brace_orientation(
                n_wall_r,
                "R",
                forward_hint=fwd_r,
                jaw_lift_rad=jaw_lift_r,
                robot_fwd=u_fwd,
                robot_left=u_left,
            )
            q_seed_l = self._best_wrist_seed("L", rot_l, "pad", use_scratch_qpos=True)
            q_seed_r = self._best_wrist_seed("R", rot_r, "pad", use_scratch_qpos=True)
            res_l = self.solve_arm_ik(
                "L",
                p_wall_l + wall_standoff * n_wall_l,
                rot_l,
                site_kind="pad",
                q_init=q_seed_l,
                rot_weight=0.35,
                max_iters=18,
                pos_tol_m=0.008,
                max_step_rad=0.22,
                check_clearance=True,
                allow_tank_contact=True,
                safe_margin=0.012,
                use_scratch_qpos=True,
                allow_reseed=True,
            )
            d.qpos[self.arm_qpos_idx["L"]] = res_l.q
            res_r = self.solve_arm_ik(
                "R",
                p_wall_r + wall_standoff * n_wall_r,
                rot_r,
                site_kind="pad",
                q_init=q_seed_r,
                rot_weight=0.35,
                max_iters=18,
                pos_tol_m=0.008,
                max_step_rad=0.22,
                check_clearance=True,
                allow_tank_contact=True,
                safe_margin=0.012,
                use_scratch_qpos=True,
                allow_reseed=True,
            )
            ok_l = (
                res_l.pos_err_m <= 0.018
                and res_l.min_clearance_m >= 0.004
                and res_l.elbow_z_margin_m >= 0.0
            )
            ok_r = (
                res_r.pos_err_m <= 0.018
                and res_r.min_clearance_m >= 0.004
                and res_r.elbow_z_margin_m >= 0.0
            )
            ok = (ok_l or ok_r) if is_wide_funnel else (ok_l and ok_r)
            return bool(ok), {
                "align_l_err_m": res_l.pos_err_m,
                "align_l_clear_m": res_l.min_clearance_m,
                "align_r_err_m": res_r.pos_err_m,
                "align_r_clear_m": res_r.min_clearance_m,
                "align_wall_l_dist_m": dist_l,
                "align_wall_r_dist_m": dist_r,
            }

        if sk in (SkillKind.PEEL_SHORT_FIXED, SkillKind.PEEL_SHORT_WEST):
            flash_side = "pos_y"
        elif sk == SkillKind.PEEL_LONG_FIXED:
            flash_side = "neg_y"
        else:
            # Equivariant facing check: pos_y (+Y_tank) faces robot when dot(R_tank[:, 1], u_fwd) < 0.
            flash_side = (
                "pos_y" if float(np.dot(R_tank[:, 1], u_fwd)) < 0.0 else "neg_y"
            )

        ft = self._local_flash_targets.get(flash_side)
        bt = self._local_brace_targets.get(flash_side)
        if ft is None or bt is None:
            return False, {"reason_missing_layout": 1.0}

        # Confirm the target flash faces generally toward the robot (-u_fwd).
        p_lip_s = p_tank + R_tank @ ft["lip_start"]
        out_s = R_tank @ ft["out_start"]
        p_lip_m = p_tank + R_tank @ ft["lip_mid"]
        out_m = R_tank @ ft["out_mid"]
        # Use collision-hull raycast on CAD-registered same-side Stage-1 hard boss zone.
        if flash_side == "pos_y":
            brace_loc_xy = (-0.168, 0.406)
        else:
            brace_loc_xy = (0.1065, -0.374)
        ray_hit = (
            self.env.raycast_tank_surface_local(
                brace_loc_xy[0], brace_loc_xy[1], data=d
            )
            if hasattr(self.env, "raycast_tank_surface_local")
            else None
        )
        if ray_hit is not None:
            p_brace, n_brace = ray_hit
        else:
            p_brace = p_tank + R_tank @ bt[0]
            n_brace = R_tank @ bt[1]

        # Robot shoulder positions in scratch. Stage-1 peeling is always R peel + L brace.
        p_sh_l = d.xpos[self.shoulder_body_id["L"]]
        p_sh_r = d.xpos[self.shoulder_body_id["R"]]
        peel_arm, brace_arm = "R", "L"

        # Fast shoulder-to-target Euclidean pre-check (Cruzr S2 max reach ~0.88 m).
        p_sh_peel = p_sh_r if peel_arm == "R" else p_sh_l
        p_sh_brace = p_sh_l if brace_arm == "L" else p_sh_r
        dist_peel_s = float(np.linalg.norm(p_lip_s - p_sh_peel))
        dist_peel_m = float(np.linalg.norm(p_lip_m - p_sh_peel))
        dist_brace = float(np.linalg.norm(p_brace - p_sh_brace))
        if dist_peel_s > 0.86 or dist_peel_m > 0.86 or dist_brace > 0.86:
            return False, {
                "dist_peel_start_m": dist_peel_s,
                "dist_peel_mid_m": dist_peel_m,
                "dist_brace_m": dist_brace,
            }

        # Solve closed-jaw 45-deg front-bevel brace IK on the raycasted hard boss zone.
        fwd_brace = _normalize(0.88 * u_fwd - 0.47 * u_left)
        rot_brace = bevel_brace_orientation(
            n_brace,
            brace_arm,
            forward_hint=fwd_brace,
            robot_fwd=u_fwd,
            robot_left=u_left,
        )
        p_brace_tcp = p_brace - rot_brace @ SILICONE_BEVEL_OFFSET_IN_TCP
        q_seed_brace = self._best_wrist_seed(
            brace_arm, rot_brace, "tcp", use_scratch_qpos=True
        )
        res_brace = self.solve_arm_ik(
            brace_arm,
            p_brace_tcp + 0.010 * n_brace,
            rot_brace,
            site_kind="tcp",
            q_init=q_seed_brace,
            rot_weight=0.35,
            max_iters=22,
            pos_tol_m=0.008,
            rot_tol_rad=0.10,
            check_clearance=True,
            allow_tank_contact=True,
            safe_margin=0.008,
            max_step_rad=0.22,
            use_scratch_qpos=True,
            allow_reseed=True,
        )
        d.qpos[self.arm_qpos_idx[brace_arm]] = res_brace.q

        # Solve peel grasp IK at initial lip point (outward C2b forehand straddle bite).
        n_sheet = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        pitch_r = 0.08 if flash_side == "neg_y" else 0.05
        if flash_side == "pos_y":
            z_appr = -out_s.copy()
            z_appr[2] = 0.0
            rot_peel_s = human_forehand_clamp_orientation(
                peel_arm,
                z_appr,
                n_sheet,
                pitch_into_sheet_rad=pitch_r,
                inward_toe_rad=math.radians(28.0),
                robot_fwd=u_fwd,
                robot_left=u_left,
            )
        else:
            rot_peel_s = clamp_orientation(
                out_s,
                n_sheet,
                peel_arm,
                pitch_into_sheet_rad=pitch_r,
                robot_fwd=u_fwd,
                outward_c2b=True,
            )
        p_bite_s = p_lip_s + 0.045 * rot_peel_s[:, 2]
        p_bite_s[2] = max(float(p_bite_s[2]), self.table_height_m + 0.072)
        q_seed_peel = self._best_wrist_seed(
            peel_arm, rot_peel_s, "tcp", use_scratch_qpos=True
        )
        res_peel_s = self.solve_arm_ik(
            peel_arm,
            p_bite_s,
            rot_peel_s,
            site_kind="tcp",
            q_init=q_seed_peel,
            rot_weight=0.28,
            max_iters=22,
            pos_tol_m=0.008,
            rot_tol_rad=0.10,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.012,
            max_step_rad=0.22,
            use_scratch_qpos=True,
            allow_reseed=True,
        )
        d.qpos[self.arm_qpos_idx[peel_arm]] = res_peel_s.q
        mujoco.mj_kinematics(m, d)

        # Inter-arm collision distance check.
        d_arms, _, _, _ = self._min_pair_dist_fast(
            d,
            self.arm_all_geoms["L"],
            self._r_arm_all["L"],
            self.arm_all_geoms["R"],
            self._r_arm_all["R"],
            distmax=0.15,
        )

        # Fast lifted mid-seam peel reachability check (relaxed orientation as in peel loop).
        p_bite_m = p_lip_m - 0.020 * out_m + np.array([0.0, 0.0, 0.08])
        res_peel_m = self.solve_arm_ik(
            peel_arm,
            p_bite_m,
            None,
            site_kind="tcp",
            q_init=res_peel_s.q,
            max_iters=14,
            pos_tol_m=0.010,
            check_clearance=False,
            max_step_rad=0.22,
            use_scratch_qpos=True,
        )

        smin_b = float(res_brace.details.get("sigma_min", 0.05))
        smin_p = float(res_peel_s.details.get("sigma_min", 0.05))
        ok = (
            res_brace.pos_err_m <= 0.018
            and res_brace.min_clearance_m >= 0.002
            and res_brace.elbow_z_margin_m >= 0.0
            and res_peel_s.pos_err_m <= 0.018
            and res_peel_s.min_clearance_m >= 0.004
            and res_peel_s.elbow_z_margin_m >= 0.0
            and res_peel_m.pos_err_m <= 0.025
            and d_arms >= 0.025
            and min(smin_b, smin_p) >= 0.015
        )
        return bool(ok), {
            "brace_err_m": res_brace.pos_err_m,
            "brace_clear_m": res_brace.min_clearance_m,
            "brace_sigma_min": smin_b,
            "peel_start_err_m": res_peel_s.pos_err_m,
            "peel_start_clear_m": res_peel_s.min_clearance_m,
            "peel_start_sigma_min": smin_p,
            "peel_mid_err_m": res_peel_m.pos_err_m,
            "inter_arm_clear_m": float(d_arms),
            "dist_peel_start_m": dist_peel_s,
            "dist_brace_m": dist_brace,
        }

    def check_full_two_stage_feasibility(
        self,
        tank_x: float,
        tank_y: float,
        tank_yaw_rad: float,
        skill: SkillKind | str,
        base_se2: tuple[float, float, float] | None = None,
        *,
        min_sigma: float = 0.02,
        min_clearance_m: float = 0.004,
        max_pos_err_m: float = 0.018,
    ) -> tuple[bool, dict[str, float]]:
        """Certify BOTH Stage 1 and Stage 2 (raycasted brace + outward-C2b clamp + peel endpoints).

        Runs entirely on ``self._scratch`` (never mutates ``env.data``). Checks Stage-1
        (``L`` brace, ``R`` clamp + peel lift) and Stage-2 (``R`` brace, ``L`` clamp + peel
        lift) clearances, position errors, inter-arm spacing, and manipulability ``sigma_min``.
        """
        sk = SkillKind(skill) if isinstance(skill, str) else skill
        if sk not in (
            SkillKind.PEEL_LONG_FIXED,
            SkillKind.PEEL_SHORT_WEST,
            SkillKind.PEEL_SHORT_FIXED,
        ):
            return self.check_pose_reachability(
                tank_x, tank_y, tank_yaw_rad, sk, base_se2=base_se2
            )

        m = self.model
        d = self._scratch
        d.qpos[:] = self.env.data.qpos
        if base_se2 is not None:
            bx, by, byaw = float(base_se2[0]), float(base_se2[1]), float(base_se2[2])
        else:
            bx, by, byaw = self.station_spec.get_base_se2(sk)
        u_fwd, u_left, u_up = _base_frame_from_yaw(byaw)

        if self._base_qadr.size == 2:
            d.qpos[self._base_qadr[0]] = bx
            d.qpos[self._base_qadr[1]] = by
        if self._base_yaw_qadr >= 0:
            d.qpos[self._base_yaw_qadr] = byaw
        if self._waist_qadr >= 0:
            d.qpos[self._waist_qadr] = float(self.station_spec.waist_yaw_rad)
        if self._lifter_qadr.size == 3:
            d.qpos[self._lifter_qadr] = np.asarray(
                self.station_spec.torso_work_q, dtype=np.float64
            )
        for s in ("L", "R"):
            d.qpos[self.arm_qpos_idx[s]] = self.ergo_seed[s]

        c = math.cos(float(tank_yaw_rad))
        s_y = math.sin(float(tank_yaw_rad))
        R_tank = np.array(
            [[c, -s_y, 0.0], [s_y, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        p_tank = np.array(
            [float(tank_x), float(tank_y), self.table_height_m], dtype=np.float64
        )
        if self.tank_qpos_adr >= 0:
            d.qpos[self.tank_qpos_adr : self.tank_qpos_adr + 3] = p_tank
            half = 0.5 * float(tank_yaw_rad)
            d.qpos[self.tank_qpos_adr + 3 : self.tank_qpos_adr + 7] = [
                math.cos(half),
                0.0,
                0.0,
                math.sin(half),
            ]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)

        tx0, tx1 = self.station_spec.table_x_range
        ty0, ty1 = self.station_spec.table_y_range
        if not (
            tx0 + 0.15 <= tank_x <= tx1 - 0.15 and ty0 + 0.25 <= tank_y <= ty1 - 0.25
        ):
            return False, {"reason_table_oob": 1.0}

        flash_side = "neg_y" if sk == SkillKind.PEEL_LONG_FIXED else "pos_y"
        task = getattr(self.env, "task", None)
        layout = getattr(task, "layout", None) or {}
        fs = (layout.get("flex_sides") or {}).get(flash_side)
        if not fs:
            return False, {"reason_missing_layout": 1.0}
        nu, nv = int(fs["nu"]), int(fs["nv"])
        verts = np.asarray(fs["vertices_in_tank"], dtype=np.float64).reshape(nv, nu, 3)

        if flash_side == "neg_y":
            s1_brace_xy = (0.06, -0.28)
            s2_brace_xy = (-0.118, -0.270)
            s1_col = max(0, nu - 5)
            s2_col = min(11, nu - 1)
            s1_lift_loc = np.array([0.14, -0.58, 0.36], dtype=np.float64)
            s2_lift_loc = np.array([-0.26, -0.52, 0.36], dtype=np.float64)
        else:
            s1_brace_xy = (0.05, 0.20)
            s2_brace_xy = (-0.14, 0.14)
            s1_col = min(4, nu - 1)
            s2_col = max(0, nu - 3)
            s1_lift_loc = np.array([-0.14, 0.62, 0.36], dtype=np.float64)
            s2_lift_loc = np.array([0.14, 0.62, 0.36], dtype=np.float64)

        def _eval_stage(
            brace_arm: str,
            peel_arm: str,
            brace_xy: tuple[float, float],
            col_idx: int,
            lift_loc: np.ndarray,
        ) -> tuple[bool, dict[str, float]]:
            for s in ("L", "R"):
                d.qpos[self.arm_qpos_idx[s]] = self.ergo_seed[s]
            mujoco.mj_kinematics(m, d)
            hit = (
                self.env.raycast_tank_surface_local(brace_xy[0], brace_xy[1], data=d)
                if hasattr(self.env, "raycast_tank_surface_local")
                else None
            )
            if hit is None:
                return False, {"raycast_miss": 1.0}
            p_br, n_br = hit
            rot_br = pad_brace_orientation(
                n_br, brace_arm, jaw_lift_rad=0.02, robot_fwd=u_fwd, robot_left=u_left
            )
            q_br_seed = self._best_wrist_seed(
                brace_arm, rot_br, "pad", use_scratch_qpos=True
            )
            res_br = self.solve_arm_ik(
                brace_arm,
                p_br + 0.008 * n_br,
                rot_br,
                site_kind="pad",
                q_init=q_br_seed,
                rot_weight=0.35,
                max_iters=24,
                pos_tol_m=0.006,
                rot_tol_rad=0.10,
                check_clearance=True,
                allow_tank_contact=True,
                safe_margin=0.010,
                max_step_rad=0.22,
                use_scratch_qpos=True,
                allow_reseed=True,
            )
            d.qpos[self.arm_qpos_idx[brace_arm]] = res_br.q
            mujoco.mj_kinematics(m, d)

            p_seam_loc = verts[0, col_idx]
            p_lip_loc = verts[nv - 1, col_idx]
            p_lip = p_tank + R_tank @ p_lip_loc
            n_out = _normalize(R_tank @ (p_lip_loc - p_seam_loc), -u_fwd)
            if flash_side == "pos_y" and peel_arm == "R":
                z_appr = -n_out.copy()
                z_appr[2] = 0.0
                rot_cl = human_forehand_clamp_orientation(
                    peel_arm,
                    z_appr,
                    u_up,
                    pitch_into_sheet_rad=0.06,
                    inward_toe_rad=math.radians(28.0),
                    robot_fwd=u_fwd,
                    robot_left=u_left,
                )
            else:
                rot_cl = clamp_orientation(
                    n_out,
                    u_up,
                    peel_arm,
                    pitch_into_sheet_rad=0.06,
                    robot_fwd=u_fwd,
                    outward_c2b=True,
                )
            p_bite = p_lip + 0.042 * rot_cl[:, 2]
            p_bite[2] = max(float(p_bite[2]), self.table_height_m + 0.075)
            q_cl_seed = self._best_wrist_seed(
                peel_arm, rot_cl, "tcp", use_scratch_qpos=True
            )
            res_cl = self.solve_arm_ik(
                peel_arm,
                p_bite,
                rot_cl,
                site_kind="tcp",
                q_init=q_cl_seed,
                rot_weight=0.30,
                max_iters=24,
                pos_tol_m=0.006,
                rot_tol_rad=0.10,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.012,
                max_step_rad=0.22,
                use_scratch_qpos=True,
                allow_reseed=True,
            )
            d.qpos[self.arm_qpos_idx[peel_arm]] = res_cl.q
            mujoco.mj_kinematics(m, d)
            d_arms, _, _, _ = self._min_pair_dist_fast(
                d,
                self.arm_all_geoms["L"],
                self._r_arm_all["L"],
                self.arm_all_geoms["R"],
                self._r_arm_all["R"],
                distmax=0.15,
            )

            p_lift = p_tank + R_tank @ lift_loc
            res_lift = self.solve_arm_ik(
                peel_arm,
                p_lift,
                None,
                site_kind="tcp",
                q_init=res_cl.q,
                max_iters=18,
                pos_tol_m=0.010,
                check_clearance=True,
                allow_tank_contact=False,
                safe_margin=0.012,
                max_step_rad=0.22,
                use_scratch_qpos=True,
            )

            sig_br = float(res_br.details.get("sigma_min", 0.0))
            sig_cl = float(res_cl.details.get("sigma_min", 0.0))
            sig_lift = float(res_lift.details.get("sigma_min", 0.0))
            stage_ok = bool(
                res_br.pos_err_m <= max_pos_err_m
                and res_br.min_clearance_m >= min_clearance_m
                and res_br.elbow_z_margin_m >= 0.0
                and res_cl.pos_err_m <= max_pos_err_m
                and res_cl.min_clearance_m >= min_clearance_m
                and res_cl.elbow_z_margin_m >= 0.0
                and res_lift.pos_err_m <= max(max_pos_err_m, 0.025)
                and res_lift.min_clearance_m >= min_clearance_m
                and d_arms >= 0.025
                and min(sig_br, sig_cl, sig_lift) >= min_sigma
            )
            return stage_ok, {
                "brace_err_m": res_br.pos_err_m,
                "brace_clear_m": res_br.min_clearance_m,
                "brace_sigma_min": sig_br,
                "clamp_err_m": res_cl.pos_err_m,
                "clamp_clear_m": res_cl.min_clearance_m,
                "clamp_sigma_min": sig_cl,
                "lift_err_m": res_lift.pos_err_m,
                "lift_clear_m": res_lift.min_clearance_m,
                "lift_sigma_min": sig_lift,
                "inter_arm_clear_m": float(d_arms),
            }

        ok1, m1 = _eval_stage("L", "R", s1_brace_xy, s1_col, s1_lift_loc)
        ok2, m2 = _eval_stage("R", "L", s2_brace_xy, s2_col, s2_lift_loc)
        merged: dict[str, float] = {}
        for k, v in m1.items():
            merged[f"s1_{k}"] = float(v)
        for k, v in m2.items():
            merged[f"s2_{k}"] = float(v)
        merged["s1_ok"] = 1.0 if ok1 else 0.0
        merged["s2_ok"] = 1.0 if ok2 else 0.0
        sig_keys = (
            "s1_brace_sigma_min",
            "s1_clamp_sigma_min",
            "s1_lift_sigma_min",
            "s2_brace_sigma_min",
            "s2_clamp_sigma_min",
            "s2_lift_sigma_min",
        )
        merged["min_sigma"] = float(
            min((merged[k] for k in sig_keys if k in merged), default=0.0)
        )
        return bool(ok1 and ok2), merged
