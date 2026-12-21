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

"""Robot-only kinematics, collision-safe coarse transit, and zero-privilege funnel alignment.

Strict zero-privilege Red Line:
  - Uses ONLY robot kinematics (joint angles, robot-only ``MjModel`` FK/Jacobian),
    6-axis gravity-free wrist F/T sensors, and Stage A ``TankPoseEstimate`` from
    ``HeadRGBDTankLocalizer``.
  - ZERO reads of any scene tank, flash, clip, or table body/geom pose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .deflash_types import (
    TankPoseEstimate,
    shortest_arc_z_to_normal,
    wrap_angle_pi,
)

ARM_JOINT_NAMES: dict[str, tuple[str, ...]] = {
    "L": (
        "L_shoulder_pitch_joint",
        "L_shoulder_roll_joint",
        "L_shoulder_yaw_joint",
        "L_elbow_roll_joint",
        "L_elbow_yaw_joint",
        "L_wrist_pitch_joint",
        "L_wrist_roll_joint",
    ),
    "R": (
        "R_shoulder_pitch_joint",
        "R_shoulder_roll_joint",
        "R_shoulder_yaw_joint",
        "R_elbow_roll_joint",
        "R_elbow_yaw_joint",
        "R_wrist_pitch_joint",
        "R_wrist_roll_joint",
    ),
}
ARM_TOOL_SITES: dict[str, str] = {"L": "L_tcp", "R": "R_tcp"}


@dataclass(frozen=True)
class TransitProgress:
    """Real-time robot-only status of a joint/Cartesian coarse transit step."""

    arrived: bool
    pos_err_m: float
    rot_err_rad: float
    joint_err_rad: float
    force_limited: bool = False


class RobotOnlyDeflashKinematics:
    """Dedicated scratch-``MjData`` robot-only FK/Jacobian solver (zero scene object reads)."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self._scratch = mujoco.MjData(model)
        self.qadr: dict[str, np.ndarray] = {}
        self.dofadr: dict[str, np.ndarray] = {}
        self.q_lo: dict[str, np.ndarray] = {}
        self.q_hi: dict[str, np.ndarray] = {}
        self.site_id: dict[str, int] = {}

        for side in ("L", "R"):
            jids = [
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                for jn in ARM_JOINT_NAMES[side]
            ]
            if any(j < 0 for j in jids):
                raise KeyError(
                    f"Missing arm joint(s) for side={side!r}: {ARM_JOINT_NAMES[side]}"
                )
            self.qadr[side] = np.array(
                [int(model.jnt_qposadr[j]) for j in jids], dtype=np.int64
            )
            self.dofadr[side] = np.array(
                [int(model.jnt_dofadr[j]) for j in jids], dtype=np.int64
            )
            self.q_lo[side] = np.array(
                [float(model.jnt_range[j, 0]) for j in jids], dtype=np.float64
            )
            self.q_hi[side] = np.array(
                [float(model.jnt_range[j, 1]) for j in jids], dtype=np.float64
            )
            sid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_SITE, ARM_TOOL_SITES[side]
            )
            if sid < 0:
                raise KeyError(
                    f"Missing tool site {ARM_TOOL_SITES[side]!r} in MjModel."
                )
            self.site_id[side] = int(sid)

        self._base_qadr = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            for jn in ("base_x_joint", "base_y_joint", "base_yaw_joint")
        ]
        self._torso_qids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            for jn in (
                "lifter_pitch_1_joint",
                "lifter_pitch_2_joint",
                "lifter_pitch_3_joint",
                "waist_yaw_joint",
                "head_yaw_joint",
                "head_pitch_joint",
            )
        ]

    def sync_robot_base_and_torso(self, live_qpos: np.ndarray) -> None:
        """Copy ONLY robot base/torso/head joint angles into scratch ``MjData``."""
        for jid in self._base_qadr + self._torso_qids:
            if jid >= 0:
                adr = int(self.model.jnt_qposadr[jid])
                self._scratch.qpos[adr] = float(live_qpos[adr])

    def fk(self, side: str, q7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return world-frame ``(pos_3, R_3x3)`` of ``side`` TCP site."""
        self._scratch.qpos[self.qadr[side]] = np.asarray(q7, dtype=np.float64).reshape(
            7
        )
        mujoco.mj_kinematics(self.model, self._scratch)
        sid = self.site_id[side]
        pos = np.asarray(self._scratch.site_xpos[sid], dtype=np.float64).copy()
        rot = (
            np.asarray(self._scratch.site_xmat[sid], dtype=np.float64)
            .reshape(3, 3)
            .copy()
        )
        return pos, rot

    def jacobian(self, side: str, q7: np.ndarray) -> np.ndarray:
        """Return 6x7 geometric Jacobian ``[J_pos; J_rot]`` in world frame for ``side``."""
        self._scratch.qpos[self.qadr[side]] = np.asarray(q7, dtype=np.float64).reshape(
            7
        )
        mujoco.mj_kinematics(self.model, self._scratch)
        mujoco.mj_comPos(self.model, self._scratch)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self._scratch, jacp, jacr, self.site_id[side])
        cols = self.dofadr[side]
        return np.vstack([jacp[:, cols], jacr[:, cols]])

    def damped_ik_step(
        self,
        side: str,
        q_cur: np.ndarray,
        target_pos: np.ndarray,
        target_R: np.ndarray,
        *,
        pos_gain: float = 0.65,
        rot_gain: float = 0.55,
        damping: float = 0.035,
        max_dq_rad: float = 0.045,
        q_pref: np.ndarray | None = None,
        nullspace_gain: float = 0.06,
    ) -> tuple[np.ndarray, float, float]:
        """Compute one bounded damped-LS IK step with nullspace limit centering."""
        q = np.asarray(q_cur, dtype=np.float64).reshape(7)
        p_cur, R_cur = self.fk(side, q)
        J = self.jacobian(side, q)

        dp = np.asarray(target_pos, dtype=np.float64).reshape(3) - p_cur
        dR = np.asarray(target_R, dtype=np.float64).reshape(3, 3) @ R_cur.T
        drot = Rotation.from_matrix(dR).as_rotvec()

        pos_err = float(np.linalg.norm(dp))
        rot_err = float(np.linalg.norm(drot))

        dp_cmd = dp * float(pos_gain)
        if np.linalg.norm(dp_cmd) > 0.035:
            dp_cmd = dp_cmd * (0.035 / float(np.linalg.norm(dp_cmd)))
        dr_cmd = drot * float(rot_gain)
        if np.linalg.norm(dr_cmd) > 0.12:
            dr_cmd = dr_cmd * (0.12 / float(np.linalg.norm(dr_cmd)))

        twist = np.concatenate([dp_cmd, dr_cmd], axis=0)
        jjt = J @ J.T + (float(damping) ** 2) * np.eye(6, dtype=np.float64)
        J_pinv = J.T @ np.linalg.inv(jjt)
        dq = J_pinv @ twist

        # Nullspace posture / joint-limit avoidance
        lo, hi = self.q_lo[side], self.q_hi[side]
        q_mid = (
            0.5 * (lo + hi) if q_pref is None else np.asarray(q_pref, dtype=np.float64)
        )
        N = np.eye(7, dtype=np.float64) - J_pinv @ J
        dq = dq + float(nullspace_gain) * (N @ (q_mid - q))

        max_abs = float(np.max(np.abs(dq)))
        if max_abs > float(max_dq_rad):
            dq = dq * (float(max_dq_rad) / max_abs)

        q_next = np.clip(q + dq, lo + 0.02, hi - 0.02)
        return q_next, pos_err, rot_err


def tank_local_to_world(
    est: TankPoseEstimate,
    pt_tank_local: np.ndarray,
) -> np.ndarray:
    """Map a tank-frame point ``(x, y, z_above_table)`` to world frame using ``TankPoseEstimate``."""
    p = np.asarray(pt_tank_local, dtype=np.float64).reshape(3)
    c, s = math.cos(est.yaw_rad), math.sin(est.yaw_rad)
    r_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    r_tilt = shortest_arc_z_to_normal(np.asarray(est.table_normal, dtype=np.float64))
    origin = np.array([est.xy_m[0], est.xy_m[1], est.z_table_m], dtype=np.float64)
    return origin + (r_tilt @ (r_yaw @ p))


class DeflashCoarseTransit:
    """Zero-privilege bimanual coarse transit & staging derived strictly from ``TankPoseEstimate``."""

    def __init__(self, kin: RobotOnlyDeflashKinematics) -> None:
        self.kin = kin

    @staticmethod
    def compute_south_staging_poses(
        est: TankPoseEstimate,
        *,
        brace_xy_local: tuple[float, float] = (0.06, -0.28),
        ear_xy_local: tuple[float, float] = (0.21, -0.45),
        hover_z_m: float = 0.36,
        brace_z_m: float = 0.25,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Compute South long-flash staging hover poses in world frame from ``TankPoseEstimate``."""
        p_l = tank_local_to_world(
            est, np.array([brace_xy_local[0], brace_xy_local[1], brace_z_m + 0.08])
        )
        p_r = tank_local_to_world(
            est, np.array([ear_xy_local[0], ear_xy_local[1], hover_z_m])
        )
        # Canonical downward-facing tool frames aligned with estimated tank yaw & table normal
        r_tilt = shortest_arc_z_to_normal(
            np.asarray(est.table_normal, dtype=np.float64)
        )
        r_yaw = Rotation.from_euler("z", float(est.yaw_rad)).as_matrix()
        r_down_l = (
            r_tilt @ r_yaw @ Rotation.from_euler("xyz", [math.pi, 0.0, 0.0]).as_matrix()
        )
        r_down_r = (
            r_tilt @ r_yaw @ Rotation.from_euler("xyz", [math.pi, 0.0, 0.0]).as_matrix()
        )
        return {"L": (p_l, r_down_l), "R": (p_r, r_down_r)}

    def step_toward_pose(
        self,
        side: str,
        q_cur: np.ndarray,
        target_pos: np.ndarray,
        target_R: np.ndarray,
        ft_wrench_tool: np.ndarray | None = None,
        *,
        max_contact_force_n: float = 35.0,
        pos_tol_m: float = 0.012,
        rot_tol_rad: float = 0.12,
        max_dq_rad: float = 0.04,
    ) -> tuple[np.ndarray, TransitProgress]:
        """Advance one arm toward a Cartesian target with 6-axis F/T admittance guard."""
        force_limited = False
        eff_target = np.asarray(target_pos, dtype=np.float64).copy()
        if ft_wrench_tool is not None:
            f_norm = float(
                np.linalg.norm(np.asarray(ft_wrench_tool[:3], dtype=np.float64))
            )
            if f_norm > float(max_contact_force_n):
                force_limited = True
                # Hold/back off gently along +Z world to prevent overload during coarse transit
                p_cur, _ = self.kin.fk(side, q_cur)
                eff_target = p_cur + np.array([0.0, 0.0, 0.004], dtype=np.float64)

        q_next, pos_err, rot_err = self.kin.damped_ik_step(
            side,
            q_cur,
            eff_target,
            target_R,
            max_dq_rad=max_dq_rad,
        )
        j_err = float(np.max(np.abs(q_next - np.asarray(q_cur, dtype=np.float64))))
        arrived = (
            not force_limited
            and pos_err <= float(pos_tol_m)
            and rot_err <= float(rot_tol_rad)
        )
        return q_next, TransitProgress(
            arrived=arrived,
            pos_err_m=pos_err,
            rot_err_rad=rot_err,
            joint_err_rad=j_err,
            force_limited=force_limited,
        )

    @staticmethod
    def is_estimate_in_basin(
        est: TankPoseEstimate,
        basin_center: tuple[float, float, float],
        basin_half: tuple[float, float, float],
    ) -> bool:
        """Check whether zero-privilege ``TankPoseEstimate`` lies inside target SE(2) basin."""
        dx = abs(float(est.xy_m[0]) - float(basin_center[0]))
        dy = abs(float(est.xy_m[1]) - float(basin_center[1]))
        dyaw = abs(wrap_angle_pi(float(est.yaw_rad) - float(basin_center[2])))
        return (
            dx <= float(basin_half[0])
            and dy <= float(basin_half[1])
            and dyaw <= float(basin_half[2])
        )
