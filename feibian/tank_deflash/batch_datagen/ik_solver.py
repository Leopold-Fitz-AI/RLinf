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

# Canonical ergonomic arm joint seeds for Cruzr S2 (robot-base-frame invariant joint angles).
DEFAULT_ERGO_SEED: dict[str, np.ndarray] = {
    "L": np.array(
        [0.520, -0.902, 0.502, -1.236, -2.592, -1.393, 0.324], dtype=np.float64
    ),
    "R": np.array(
        [-0.368, -0.963, -0.251, -1.255, -0.478, -1.318, -0.105], dtype=np.float64
    ),
}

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
        alt = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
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


def clamp_orientation(
    n_out: np.ndarray,
    n_sheet: np.ndarray,
    side: str,
    pitch_into_sheet_rad: float = 0.04,
    robot_fwd: np.ndarray | None = None,
    env: Any | None = None,
    base_yaw: float | None = None,
) -> np.ndarray:
    """Compute robot-base-frame equivariant jaw-straddle TCP orientation.

    Sets ``+Z_tcp`` pointing into the flash lip (``-n_out``, gently blended into
    the robot's forward hemisphere ``u_fwd`` when ``robot_fwd``/``env``/``base_yaw``
    is provided and ``n_out`` points strongly sideways so the wrist never twists
    90 deg into side obstacles) and ``Y_tcp`` along the local sheet normal ``n_sheet``.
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
    # Align +Y_tcp with +n_sheet (+Z) matching both L_ergo and R_ergo cleanly
    # (zero 180-deg wrist flip; R side pad faces UP away from table_top).
    return tool_rot(z_dir, ns)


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
            if hasattr(env, "task") and hasattr(env.task, "ergo_seed"):
                seed = np.asarray(env.task.ergo_seed[side], dtype=np.float64)
            else:
                seed = DEFAULT_ERGO_SEED[side]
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
            for bname in (f"{side}_finger1_link", f"{side}_finger2_link", f"{side}_pgc_base_link"):
                bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname))
                if bid >= 0:
                    hand_bodies[side].add(bid)
            for bname in (f"{side}_shoulder_roll_link", f"{side}_shoulder_yaw_link"):
                bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname))
                if bid >= 0:
                    upper_arm_bodies[side].add(bid)

        for bname in ("torso_link", "waist_yaw_link", "head_pitch_link"):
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

            if bid == self.tank_body_id:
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
            if bid in torso_bodies:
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
        self._r_arm_all = {s: self._geom_rbound[self.arm_all_geoms[s]] for s in ("L", "R")}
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
            verts = np.asarray(fs["vertices_in_tank"], dtype=np.float64).reshape(nv, nu, 3)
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
            out_s = _normalize(p_lip_s - p_seam_s, np.array([0.0, -1.0 if side_name == "neg_y" else 1.0, 0.0]))
            out_m = _normalize(p_lip_m - p_seam_m, out_s)
            self._local_flash_targets[side_name] = {
                "lip_start": p_lip_s,
                "out_start": out_s,
                "lip_mid": p_lip_m,
                "out_mid": out_m,
            }

        press_zones = (
            getattr(task, "front_edge_press_zones", None)
            or layout.get("front_edge_press_zones", {})
        )
        thick_zones = getattr(task, "thick_zones", None) or layout.get("thick_zones", {})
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
        raise ValueError(f"Unknown site_kind {site_kind!r}; expected 'tcp', 'pad', or 'ft'")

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
    ) -> tuple[float, dict[str, float], int, int, np.ndarray]:
        """Compute detailed clearance breakdown and closest-pair witness for ``side``.

        When ``allow_tank_contact=True`` (silicone-pad bracing), soft silicone pad
        geoms may touch the tank while non-hand links, bare metal hand geoms,
        table, conveyor, and self-collision remain strictly guarded.
        """
        d = self._resolve_data(qpos_or_data, side)

        d_tbl, ga_tbl, gb_tbl, ft_tbl = self._min_pair_dist_fast(
            d, self.arm_all_geoms[side], self._r_arm_all[side], self.table_geoms, self._r_table, distmax
        )
        d_conv, ga_conv, gb_conv, ft_conv = self._min_pair_dist_fast(
            d, self.arm_all_geoms[side], self._r_arm_all[side], self.conveyor_geoms, self._r_conv, distmax
        )
        d_tank_nh, ga_tnh, gb_tnh, ft_tnh = self._min_pair_dist_fast(
            d, self.arm_non_hand_geoms[side], self._r_arm_non_hand[side], self.tank_geoms, self._r_tank, distmax
        )
        d_tank_metal, ga_tm, gb_tm, ft_tm = self._min_pair_dist_fast(
            d, self.hand_metal_geoms[side], self._r_hand_metal[side], self.tank_geoms, self._r_tank, distmax
        )
        if allow_tank_contact:
            d_tank_hand, ga_th, gb_th, ft_th = distmax, -1, -1, np.zeros(6, dtype=np.float64)
        else:
            d_tank_hand, ga_th, gb_th, ft_th = self._min_pair_dist_fast(
                d, self.hand_all_geoms[side], self._r_hand_all[side], self.tank_geoms, self._r_tank, distmax
            )

        d_torso, ga_tr, gb_tr, ft_tr = self._min_pair_dist_fast(
            d, self.arm_distal_geoms[side], self._r_arm_distal[side], self.torso_geoms, self._r_torso, distmax
        )
        d_self, ga_sf, gb_sf, ft_sf = self._min_pair_dist_fast(
            d, self.hand_all_geoms[side], self._r_hand_all[side], self.upper_arm_geoms[side], self._r_upper_arm[side], distmax
        )
        other = "R" if side == "L" else "L"
        d_other, ga_ot, gb_ot, ft_ot = self._min_pair_dist_fast(
            d, self.arm_distal_geoms[side], self._r_arm_distal[side], self.arm_distal_geoms[other], self._r_arm_distal[other], distmax
        )

        # Pick global minimum pair witness for clearance-gradient pushout.
        candidates = (
            (d_tbl, ga_tbl, gb_tbl, ft_tbl),
            (d_conv, ga_conv, gb_conv, ft_conv),
            (d_tank_nh, ga_tnh, gb_tnh, ft_tnh),
            (d_tank_metal, ga_tm, gb_tm, ft_tm),
            (d_tank_hand, ga_th, gb_th, ft_th),
            (d_torso, ga_tr, gb_tr, ft_tr),
            (d_self, ga_sf, gb_sf, ft_sf),
            (d_other, ga_ot, gb_ot, ft_ot),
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
        return float(best[0]), details, int(best[1]), int(best[2]), best[3]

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
        bx = float(d.qpos[self._base_qadr[0]]) if self._base_qadr.size >= 1 else float(self.station_spec.base_se2[0])
        by = float(d.qpos[self._base_qadr[1]]) if self._base_qadr.size >= 2 else float(self.station_spec.base_se2[1])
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
    ) -> np.ndarray:
        """Pick the ergonomic wrist-roll variant closest to ``target_rot``."""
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
        best_tr = -1e9
        for cand in self._alt_wrist_seeds[side]:
            d.qpos[qadr] = cand
            mujoco.mj_kinematics(m, d)
            cur_r = d.site_xmat[site].reshape(3, 3)
            # Maximize trace(target_rot @ cur_r.T) == sum(target_rot * cur_r).
            tr = float(np.sum(target_rot * cur_r))
            if tr > best_tr:
                best_tr = tr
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

        # Blend current/start posture with ergonomic seed to prevent branch flips.
        if q_ref_bias is not None:
            q_bias = np.clip(np.asarray(q_ref_bias, dtype=np.float64), lo, hi)
        else:
            q_bias = 0.70 * q_start + 0.30 * self.ergo_seed[side]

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
                    ep_step = (
                        err_p * (0.16 / pos_err) if pos_err > 0.16 else err_p
                    )
                    rv_step = rv * (0.45 / rot_err) if rot_err > 0.45 else rv
                    rw_eff = rot_weight * (0.35 if pos_err > 0.15 else 1.0)
                    Jm = np.vstack([jp[:, dof], jr[:, dof] * rw_eff])
                    em = np.concatenate([ep_step, rv_step * rw_eff])
                    dim = 6
                else:
                    rot_err = 0.0
                    if pos_err <= pos_tol_m:
                        break
                    mujoco.mj_jacSite(m, d, jp, jr, site)
                    Jm = jp[:, dof]
                    em = err_p
                    dim = 3

                lam = 0.022 if pos_err < 0.05 else 0.042
                jjt = Jm @ Jm.T + (lam * lam) * np.eye(dim, dtype=np.float64)
                J_pinv = Jm.T @ np.linalg.solve(jjt, np.eye(dim, dtype=np.float64))
                N_proj = eye7 - J_pinv @ Jm

                dq_task = J_pinv @ em
                dq_null = null_weight * (bias - q_cur) + 0.04 * self._joint_limit_barrier(
                    side, q_cur
                )
                dq = dq_task + N_proj @ dq_null

                dq_elbow = self._elbow_floor_push(d, side, margin=0.025)
                if np.any(dq_elbow):
                    dq = dq + N_proj @ dq_elbow + 0.25 * dq_elbow

                q_cur = np.clip(q_cur + np.clip(dq, -max_step_rad, max_step_rad), lo, hi)

            # Phase 2: exact broadphased clearance check + pushout refinement ONLY if needed.
            d.qpos[qadr] = q_cur
            mujoco.mj_kinematics(m, d)
            if check_clearance:
                dmin_f, details, ga_c, _, ft_c = self.clearance_breakdown(
                    d, side, allow_tank_contact=allow_tank_contact
                )
                if dmin_f < safe_margin:
                    for _ in range(6):
                        mujoco.mj_comPos(m, d)
                        err_p = tgt_p - d.site_xpos[site]
                        mujoco.mj_jacSite(m, d, jp, jr, site)
                        if tgt_r is not None:
                            cur_r = d.site_xmat[site].reshape(3, 3)
                            rv = rotmat_to_rotvec(tgt_r @ cur_r.T)
                            Jm = np.vstack([jp[:, dof], jr[:, dof] * rot_weight])
                            em = np.concatenate([err_p, rv * rot_weight])
                            dim = 6
                        else:
                            Jm = jp[:, dof]
                            em = err_p
                            dim = 3
                        jjt = Jm @ Jm.T + (0.03**2) * np.eye(dim, dtype=np.float64)
                        J_pinv = Jm.T @ np.linalg.solve(jjt, np.eye(dim, dtype=np.float64))
                        N_proj = eye7 - J_pinv @ Jm
                        dq_push = self._clearance_pushout(
                            d, side, dmin_f, ga_c, ft_c, safe_margin=safe_margin
                        )
                        dq = J_pinv @ em + N_proj @ dq_push + 0.45 * dq_push
                        q_cur = np.clip(
                            q_cur + np.clip(dq, -max_step_rad * 0.6, max_step_rad * 0.6),
                            lo,
                            hi,
                        )
                        d.qpos[qadr] = q_cur
                        mujoco.mj_kinematics(m, d)
                        dmin_f, details, ga_c, _, ft_c = self.clearance_breakdown(
                            d, side, allow_tank_contact=allow_tank_contact
                        )
                        if dmin_f >= safe_margin:
                            break
            else:
                elbow_margin = float(d.xpos[self.elbow_body_id[side], 2]) - self.elbow_floor_z
                dmin_f = 0.20
                details = {"elbow_z_margin": elbow_margin}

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
            alt_seeds = (
                wrist_seed,
                self.ergo_seed[side],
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
                    and (not best.success or cand.min_clearance_m > best.min_clearance_m)
                ) or (
                    not best.success
                    and (cand.pos_err_m < best.pos_err_m and cand.min_clearance_m >= best.min_clearance_m - 0.005)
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
    ) -> np.ndarray:
        """Ultra-fast single-step differential velocity IK (<0.25 ms per tick).

        Returns the next 7-DoF arm joint target ``q_des`` clipped to joint limits
        and ``max_dq_rad`` step bounds.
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
            dim = 6
        else:
            Jm = jp[:, dof]
            em = dp
            dim = 3

        lam = 0.032
        jjt = Jm @ Jm.T + (lam * lam) * np.eye(dim, dtype=np.float64)
        J_pinv = Jm.T @ np.linalg.solve(jjt, np.eye(dim, dtype=np.float64))
        N_proj = self._eye7 - J_pinv @ Jm

        dq_null = 0.025 * (self.ergo_seed[side] - q_now) + 0.03 * self._joint_limit_barrier(
            side, q_now
        )
        dq = J_pinv @ em + N_proj @ dq_null

        dq_elbow = self._elbow_floor_push(d, side, margin=0.020)
        if np.any(dq_elbow):
            dq = dq + N_proj @ dq_elbow + 0.25 * dq_elbow

        if check_clearance:
            dmin_c, _, ga_c, _, ft_c = self.clearance_breakdown(
                d, side, allow_tank_contact=allow_tank_contact, distmax=0.08
            )
            if dmin_c < safe_margin:
                dq_push = self._clearance_pushout(
                    d,
                    side,
                    dmin_c,
                    ga_c,
                    ft_c,
                    safe_margin=safe_margin,
                    max_push_rad=max_dq_rad * 0.65,
                )
                dq = dq + N_proj @ dq_push + 0.40 * dq_push

        dq = np.clip(dq, -max_dq_rad, max_dq_rad)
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
        R_tank = np.array([[c, -s_y, 0.0], [s_y, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        p_tank = np.array([float(tank_x), float(tank_y), self.table_height_m], dtype=np.float64)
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
        if not (tx0 + 0.15 <= tank_x <= tx1 - 0.15 and ty0 + 0.25 <= tank_y <= ty1 - 0.25):
            return False, {"reason_table_oob": 1.0}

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
                p_wall_l = p_tank + R_tank @ np.array([-0.228, -0.24, 0.22], dtype=np.float64)
                n_wall_l = _normalize(R_tank @ np.array([-1.0, 0.0, 0.0], dtype=np.float64))
                p_wall_r = p_tank + R_tank @ np.array([0.215, -0.24, 0.18], dtype=np.float64)
                n_wall_r = _normalize(R_tank @ np.array([1.0, 0.0, 0.0], dtype=np.float64))
                fwd_l = _normalize(R_tank @ np.array([0.0, 1.0, 0.0], dtype=np.float64))
                fwd_r = _normalize(R_tank @ np.array([0.0, 0.707, -0.707], dtype=np.float64))
            else:
                p_wall_l = p_tank + R_tank @ np.array([0.228, 0.20, 0.22], dtype=np.float64)
                n_wall_l = _normalize(R_tank @ np.array([1.0, 0.0, 0.0], dtype=np.float64))
                p_wall_r = p_tank + R_tank @ np.array([-0.228, 0.24, 0.20], dtype=np.float64)
                n_wall_r = _normalize(R_tank @ np.array([-1.0, 0.0, 0.0], dtype=np.float64))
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
                    return False, {"align_wall_l_dist_m": dist_l, "align_wall_r_dist_m": dist_r}
            elif dist_l > max_wall_dist or dist_r > max_wall_dist:
                return False, {"align_wall_l_dist_m": dist_l, "align_wall_r_dist_m": dist_r}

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
            flash_side = "pos_y" if float(np.dot(R_tank[:, 1], u_fwd)) < 0.0 else "neg_y"

        ft = self._local_flash_targets.get(flash_side)
        bt = self._local_brace_targets.get(flash_side)
        if ft is None or bt is None:
            return False, {"reason_missing_layout": 1.0}

        # Confirm the target flash faces generally toward the robot (-u_fwd).
        p_lip_s = p_tank + R_tank @ ft["lip_start"]
        out_s = R_tank @ ft["out_start"]
        p_lip_m = p_tank + R_tank @ ft["lip_mid"]
        out_m = R_tank @ ft["out_mid"]
        p_brace = p_tank + R_tank @ bt[0]
        n_brace = R_tank @ bt[1]

        # Robot shoulder positions in scratch.
        p_sh_l = d.xpos[self.shoulder_body_id["L"]]
        p_sh_r = d.xpos[self.shoulder_body_id["R"]]
        right_axis = _normalize(p_sh_r - p_sh_l, u_right)
        if float(np.dot(p_lip_s - p_brace, right_axis)) >= 0.0:
            peel_arm, brace_arm = "R", "L"
        else:
            peel_arm, brace_arm = "L", "R"

        # Fast shoulder-to-target Euclidean pre-check (Cruzr S2 max reach ~0.88 m).
        p_sh_peel = p_sh_r if peel_arm == "R" else p_sh_l
        p_sh_brace = p_sh_l if brace_arm == "L" else p_sh_r
        dist_peel_s = float(np.linalg.norm(p_lip_s - p_sh_peel))
        dist_peel_m = float(np.linalg.norm(p_lip_m - p_sh_peel))
        dist_brace = float(np.linalg.norm(p_brace - p_sh_brace))
        if dist_peel_s > 0.86 or dist_peel_m > 0.86 or dist_brace > 0.84:
            return False, {
                "dist_peel_start_m": dist_peel_s,
                "dist_peel_mid_m": dist_peel_m,
                "dist_brace_m": dist_brace,
            }

        # Solve brace pad IK (silicone pad pressing tank top/rim with lifted jaws).
        rot_brace = pad_brace_orientation(
            n_brace,
            brace_arm,
            jaw_lift_rad=0.18,
            robot_fwd=u_fwd,
            robot_left=u_left,
        )
        q_seed_brace = self._best_wrist_seed(
            brace_arm, rot_brace, "pad", use_scratch_qpos=True
        )
        res_brace = self.solve_arm_ik(
            brace_arm,
            p_brace + 0.022 * n_brace,
            rot_brace,
            site_kind="pad",
            q_init=q_seed_brace,
            rot_weight=0.35,
            max_iters=18,
            pos_tol_m=0.008,
            rot_tol_rad=0.10,
            check_clearance=True,
            allow_tank_contact=True,
            safe_margin=0.010,
            max_step_rad=0.22,
            use_scratch_qpos=True,
            allow_reseed=True,
        )
        d.qpos[self.arm_qpos_idx[brace_arm]] = res_brace.q

        # Solve peel grasp IK at initial lip point (matching real horizontal straddle bite).
        n_sheet = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        pitch_r = 0.08 if flash_side == "neg_y" else 0.05
        rot_peel_s = clamp_orientation(
            out_s,
            n_sheet,
            peel_arm,
            pitch_into_sheet_rad=pitch_r,
            robot_fwd=u_fwd,
        )
        p_bite_s = p_lip_s + 0.045 * rot_peel_s[:, 2]
        p_bite_s[2] = max(float(p_bite_s[2]), self.table_height_m + 0.072)
        q_seed_peel = self._best_wrist_seed(peel_arm, rot_peel_s, "tcp", use_scratch_qpos=True)
        res_peel_s = self.solve_arm_ik(
            peel_arm,
            p_bite_s,
            rot_peel_s,
            site_kind="tcp",
            q_init=q_seed_peel,
            rot_weight=0.28,
            max_iters=18,
            pos_tol_m=0.008,
            rot_tol_rad=0.10,
            check_clearance=True,
            allow_tank_contact=False,
            safe_margin=0.012,
            max_step_rad=0.22,
            use_scratch_qpos=True,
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

        ok = (
            res_brace.pos_err_m <= 0.018
            and res_brace.min_clearance_m >= 0.002
            and res_brace.elbow_z_margin_m >= 0.0
            and res_peel_s.pos_err_m <= 0.018
            and res_peel_s.min_clearance_m >= 0.004
            and res_peel_s.elbow_z_margin_m >= 0.0
            and res_peel_m.pos_err_m <= 0.025
            and d_arms >= 0.025
        )
        return bool(ok), {
            "brace_err_m": res_brace.pos_err_m,
            "brace_clear_m": res_brace.min_clearance_m,
            "peel_start_err_m": res_peel_s.pos_err_m,
            "peel_start_clear_m": res_peel_s.min_clearance_m,
            "peel_mid_err_m": res_peel_m.pos_err_m,
            "inter_arm_clear_m": float(d_arms),
            "dist_peel_start_m": dist_peel_s,
            "dist_brace_m": dist_brace,
        }
