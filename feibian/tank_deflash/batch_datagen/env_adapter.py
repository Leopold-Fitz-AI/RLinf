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

"""Calibrated MuJoCo environment adapter for first-principles batch deflashing datagen.

Wraps ``TankDeflashTask`` with:
  1. Idempotent post-reset re-application of Probe-1..4 calibrated physics & episode DR
     (``table_top`` friction, silicone pad friction & ``solref``, ``arm_mass_scale``,
     sticky seam scaling, and calibrated camera intrinsics/extrinsics).
  2. Dual reversible low-level arm actuation modes:
       - ``POSITION_FF``: exact static gravity + velocity-damping feedforward via a
         reusable scratch ``MjData`` (``< 1 mm`` TCP gravity sag).
       - ``MIT_PHASE4``: exact 500 Hz Phase-4 MIT impedance torque law with 6 ms
         transport-lag ring buffer and per-joint torque clipping.
  3. Calibrated EtherCAT parallel gripper deadtime + velocity-limited ramp
     (``GripperDelayFilter``).
  4. Gravity-free canonical 6-axis external F/T wrench in ``L_ft_site`` / ``R_ft_site``
     frame combining rigid and deformable ``<flexcomp>`` contacts plus adhesion forces,
     verified against analytical gripper subtree gravity subtraction.
  5. Live crack-tip Frenet frame, brace target, jaw straddle, safety envelope, and fast
     (``< 2 ms``) numpy-only (zero-pickle) state snapshot/restore.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from .config import (
    CHAINED_FLASH_PULL_SKILLS,
    FLASH_PULL_ALIGN_SKILLS,
    FLASH_PULL_SKILLS,
    ControlMode,
    EpisodeSpec,
    MitPhase4Params,
    SkillKind,
    SkillPhase,
    StationKind,
    StationSpec,
    is_point_in_tank_hard_zone,
    load_calibration_bundle,
    resolve_station_spec,
)

try:
    from ..real2sim.mit_controller import GripperDelayFilter, GripperDynamicsSpec
    from ..tank_deflash_task import TankDeflashTask, TaskConfig
    from ..tank_spawn import TankSpawnMode, TankSpawnSpec
except ImportError:  # pragma: no cover
    from feibian.tank_deflash.real2sim.mit_controller import (
        GripperDelayFilter,
        GripperDynamicsSpec,
    )
    from feibian.tank_deflash.tank_deflash_task import (
        TankDeflashTask,
        TaskConfig,
    )
    from feibian.tank_deflash.tank_spawn import TankSpawnMode, TankSpawnSpec

_ARM_SIDES: tuple[str, str] = ("L", "R")
_TOP_BRACE_PHASES: frozenset[SkillPhase] = frozenset(
    {
        SkillPhase.BRACE_PRESS,
        SkillPhase.CLAMP,
        SkillPhase.EAR_PEEL,
        SkillPhase.SEAM_PEEL,
        SkillPhase.CLIP_POP,
        SkillPhase.REGRASP,
        SkillPhase.RECOVERY,
    }
)
_SILICONE_PAD_TOKENS: tuple[str, ...] = (
    "palm_pad",
    "silicone",
    "nose_bumper",
    "dorsal_bumper",
    "side_bumper",
    "sponge",
)
_METAL_JAW_TOKENS: tuple[str, ...] = (
    "serrated",
    "hook_tip",
    "_root_col",
    "_shank_col",
)
_METAL_JAW_SOLREF: tuple[float, float] = (0.008, 1.0)


def _euler_xyz_to_quat(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    return np.array(
        [
            cx * cy * cz - sx * sy * sz,
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
        ],
        dtype=np.float64,
    )


def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return fallback.copy()
    return v / n


def _copy_plain(val: Any) -> Any:
    """Zero-pickle shallow/recursive copy for plain scalar/list/dict/ndarray metric fields."""
    if isinstance(val, np.ndarray):
        return val.copy()
    if isinstance(val, dict):
        return {k: _copy_plain(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_copy_plain(v) for v in val]
    if isinstance(val, set):
        return set(val)
    return val


def _point_to_triangles_min_dist(
    pts: np.ndarray,
    v0: np.ndarray,
    e0: np.ndarray,
    e1: np.ndarray,
    a00: np.ndarray,
    a01: np.ndarray,
    a11: np.ndarray,
    det: np.ndarray,
) -> float:
    """Exact minimum Euclidean distance from query points ``pts [P, 3]`` to triangles ``[T, 3]``."""
    best_sq = float("inf")
    for p in pts:
        d = v0 - p[None, :]
        b0 = np.einsum("ij,ij->i", e0, d)
        b1 = np.einsum("ij,ij->i", e1, d)
        s = a01 * b1 - a11 * b0
        t = a01 * b0 - a00 * b1
        # Project onto triangle interior/edges via exact Eberly barycentric clamping
        u = np.where(det > 1e-18, s / np.maximum(det, 1e-18), 0.0)
        v = np.where(det > 1e-18, t / np.maximum(det, 1e-18), 0.0)
        inside = (u >= 0.0) & (v >= 0.0) & ((u + v) <= 1.0)
        if np.any(inside):
            proj = (
                v0[inside] + u[inside, None] * e0[inside] + v[inside, None] * e1[inside]
            )
            sq = float(np.min(np.sum((proj - p[None, :]) ** 2, axis=1)))
            if sq < best_sq:
                best_sq = sq
        # Check all 3 edges for exact closest point outside interior
        for pa, ab in ((v0, e0), (v0, e1), (v0 + e0, e1 - e0)):
            denom = np.maximum(np.sum(ab * ab, axis=1), 1e-18)
            tau = np.clip(np.einsum("ij,ij->i", p[None, :] - pa, ab) / denom, 0.0, 1.0)
            cp = pa + tau[:, None] * ab
            sq_e = float(np.min(np.sum((cp - p[None, :]) ** 2, axis=1)))
            if sq_e < best_sq:
                best_sq = sq_e
    return math.sqrt(max(0.0, best_sq))


def _collect_subtree_bodies(model: mujoco.MjModel, root_bid: int) -> list[int]:
    """Return sorted body IDs in the kinematic subtree rooted at ``root_bid``."""
    bodies = [int(root_bid)]
    for b in range(int(model.nbody)):
        if b == root_bid:
            continue
        p = int(model.body_parentid[b])
        while p > 0:
            if p == root_bid:
                bodies.append(b)
                break
            p = int(model.body_parentid[p])
    return sorted(set(bodies))


def _resolve_mit_params(calib: dict[str, Any]) -> MitPhase4Params:
    """Build ``MitPhase4Params`` from calibration bundle with validated defaults."""
    r2s = calib.get("real2sim", {}) or {}
    vla = r2s.get("vla_contract", {}) or {}
    kp_raw = vla.get("mit_kp_14")
    kd_raw = vla.get("mit_kd_14")
    kp_7 = (
        tuple(float(x) for x in kp_raw[:7])
        if kp_raw and len(kp_raw) >= 7
        else MitPhase4Params.kp_arm_7
    )
    kd_7 = (
        tuple(float(x) for x in kd_raw[:7])
        if kd_raw and len(kd_raw) >= 7
        else MitPhase4Params.kd_arm_7
    )
    s3 = r2s.get("s3_params", {}) or {}
    arm_mass_scale = float(
        s3.get(
            "arm_mass_scale",
            r2s.get("arm_mass_scale", MitPhase4Params.arm_mass_scale),
        )
    )
    transport_lag_s = float(
        s3.get(
            "arm_transport_delay_s",
            r2s.get("identified_transport_delay_s", MitPhase4Params.transport_lag_s),
        )
    )
    grip_dyn = s3.get("gripper_dynamics") or {}
    grip_deadtime_s = float(
        grip_dyn.get("deadtime_s", MitPhase4Params.gripper_deadtime_s)
    )
    grip_speed_mps = float(
        grip_dyn.get("max_speed_mps", MitPhase4Params.gripper_speed_mps)
    )
    return MitPhase4Params(
        kp_arm_7=kp_7,
        kd_arm_7=kd_7,
        torque_limit_7=MitPhase4Params.torque_limit_7,
        arm_mass_scale=arm_mass_scale,
        transport_lag_s=transport_lag_s,
        gripper_deadtime_s=grip_deadtime_s,
        gripper_speed_mps=grip_speed_mps,
        gripper_stroke_m=MitPhase4Params.gripper_stroke_m,
    )


class CalibratedDeflashEnv:
    """Calibrated MuJoCo adapter around ``TankDeflashTask`` for batch data generation."""

    def __init__(
        self,
        station: StationKind | str = StationKind.FRONT_95CM,
        control_mode: ControlMode | str = ControlMode.MIT_PHASE4,
        calib_dir: Path | None = None,
        assets_root: Path | None = None,
        render_width: int = 224,
        render_height: int = 224,
        use_vel_ff: bool = False,
    ) -> None:
        self.station_spec: StationSpec = resolve_station_spec(
            station, assets_root=assets_root
        )
        self.control_mode: ControlMode = (
            control_mode
            if isinstance(control_mode, ControlMode)
            else ControlMode(control_mode)
        )
        self.calib: dict[str, Any] = load_calibration_bundle(
            calib_dir, station=self.station_spec.kind
        )
        self.mit_params: MitPhase4Params = _resolve_mit_params(self.calib)
        ft_grav = self.calib.get("ft_gravity") or {}
        self._ft_R_sensor_from_mjsite: dict[str, np.ndarray] = {}
        for s in _ARM_SIDES:
            raw_r = (ft_grav.get(s) or {}).get("R_sensor_from_mjsite")
            if raw_r is not None:
                self._ft_R_sensor_from_mjsite[s] = np.asarray(
                    raw_r, dtype=np.float64
                ).reshape(3, 3)
            else:
                self._ft_R_sensor_from_mjsite[s] = np.eye(3, dtype=np.float64)

        task_cfg = TaskConfig(
            gripper_mode=self.station_spec.gripper_mode,
            scene_xml=str(self.station_spec.scene_xml),
            layout_json=str(self.station_spec.layout_json),
            primary_side="both",
            from_chute=False,
            render_width=int(render_width),
            render_height=int(render_height),
            adhesion_momentum_conserving=(
                self.station_spec.kind
                in (
                    StationKind.FRONT_95CM,
                    StationKind.FRONT_90CM,
                    StationKind.FRONT_77CM,
                )
            ),
        )
        self.task: TankDeflashTask = TankDeflashTask(task_cfg)
        self._task_metrics_fields: tuple[str, ...] = tuple(
            f.name for f in dataclasses.fields(self.task.metrics)
        )
        self.task.torso_work_q = np.asarray(
            self.station_spec.torso_work_q, dtype=np.float64
        ).copy()
        self.model: mujoco.MjModel = self.task.model
        self.data: mujoco.MjData = self.task.data

        # Required index maps
        self.arm_qpos_idx: dict[str, np.ndarray] = {
            s: self.task.arm_qadr[s].astype(np.int32).copy() for s in _ARM_SIDES
        }
        self.arm_dof_idx: dict[str, np.ndarray] = {
            s: self.task.arm_dofadr[s].astype(np.int32).copy() for s in _ARM_SIDES
        }
        self.arm_act_idx: dict[str, np.ndarray] = {
            s: self.task.arm_act[s].astype(np.int32).copy() for s in _ARM_SIDES
        }
        self.grip_act_idx: dict[str, int] = {
            s: int(self.task.finger_act[s][0]) for s in _ARM_SIDES
        }
        self._finger_act_pair: dict[str, np.ndarray] = {
            s: self.task.finger_act[s].astype(np.int32).copy() for s in _ARM_SIDES
        }
        self.tcp_site_id: dict[str, int] = {
            s: int(self.task.tcp_site[s]) for s in _ARM_SIDES
        }
        self.ft_site_id: dict[str, int] = {
            s: int(self.task.ft_site[s]) for s in _ARM_SIDES
        }
        self.pad_site_id: dict[str, int] = {
            s: (
                int(self.task.palm_site[s])
                if self.task.palm_site[s] >= 0
                else int(self.task.tcp_site[s])
            )
            for s in _ARM_SIDES
        }
        self.elbow_body_id: dict[str, int] = {}
        for s in _ARM_SIDES:
            ebid = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_elbow_roll_link"
            )
            if ebid < 0:
                raise RuntimeError(
                    f"Expected elbow body '{s}_elbow_roll_link' in model"
                )
            self.elbow_body_id[s] = int(ebid)

        self._lifter_dofadr = np.array(
            [int(self.model.jnt_dofadr[j]) for j in self.task.lifter_jids],
            dtype=np.int32,
        )
        self._lifter_kp = np.maximum(
            self.model.actuator_gainprm[self.task.lifter_act, 0]
            .astype(np.float64)
            .copy(),
            1.0,
        )
        self._lifter_ctrl_lo = np.where(
            self.model.actuator_ctrllimited[self.task.lifter_act],
            self.model.actuator_ctrlrange[self.task.lifter_act, 0],
            -10.0,
        ).astype(np.float64)
        self._lifter_ctrl_hi = np.where(
            self.model.actuator_ctrllimited[self.task.lifter_act],
            self.model.actuator_ctrlrange[self.task.lifter_act, 1],
            10.0,
        ).astype(np.float64)
        self._torso_target_q = np.asarray(
            self.station_spec.torso_work_q, dtype=np.float64
        ).copy()
        self._waist_dofadr = int(self.model.jnt_dofadr[self.task.waist_jid])
        self._waist_kp = max(
            float(self.model.actuator_gainprm[self.task.waist_act, 0]), 1.0
        )
        tank_jid = int(self.model.body_jntadr[self.task.tank_body])
        self._tank_dofadr: int = (
            int(self.model.jnt_dofadr[tank_jid]) if tank_jid >= 0 else -1
        )
        self._head_act_ids: list[int] = []
        self._head_qpos_targets: list[tuple[int, float]] = []
        for hname, jname, q_tgt in (
            ("head_yaw_joint_act", "head_yaw_joint", 0.001),
            ("head_pitch_joint_act", "head_pitch_joint", -0.650),
        ):
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, hname)
            if aid >= 0:
                self._head_act_ids.append(int(aid))
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                self._head_qpos_targets.append(
                    (int(self.model.jnt_qposadr[jid]), float(q_tgt))
                )

        # Reusable scratch data & buffers (zero per-call allocations)
        self._scratch_data: mujoco.MjData = mujoco.MjData(self.model)
        self._rne_buf: np.ndarray = np.zeros(self.model.nv, dtype=np.float64)
        self._cforce_buf: np.ndarray = np.zeros(6, dtype=np.float64)

        # Save baseline XML model arrays ONCE for idempotent resets & reversible mode switching
        self._base_body_mass: np.ndarray = self.model.body_mass.copy()
        self._base_body_inertia: np.ndarray = self.model.body_inertia.copy()
        self._baked_arm_mass_scale: float = float(
            (self.task.layout.get("real2sim_physics") or {}).get("arm_mass_scale", 1.0)
        )
        self._arm_body_ids: list[int] = [
            b
            for b in range(int(self.model.nbody))
            if (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            ).startswith(("L_", "R_"))
            and float(self._base_body_mass[b]) > 0.0
        ]

        self._base_act_gaintype: np.ndarray = self.model.actuator_gaintype.copy()
        self._base_act_biastype: np.ndarray = self.model.actuator_biastype.copy()
        self._base_act_gainprm: np.ndarray = self.model.actuator_gainprm.copy()
        self._base_act_biasprm: np.ndarray = self.model.actuator_biasprm.copy()
        self._base_act_ctrllimited: np.ndarray = self.model.actuator_ctrllimited.copy()
        self._base_act_ctrlrange: np.ndarray = self.model.actuator_ctrlrange.copy()
        self._base_act_forcerange: np.ndarray = self.model.actuator_forcerange.copy()
        self._base_dof_armature: np.ndarray = self.model.dof_armature.copy()
        self._base_dof_damping: np.ndarray = self.model.dof_damping.copy()
        self._base_dof_frictionloss: np.ndarray = self.model.dof_frictionloss.copy()

        self._base_geom_friction: np.ndarray = self.model.geom_friction.copy()
        self._base_geom_solref: np.ndarray = self.model.geom_solref.copy()
        self._base_cam_fovy: np.ndarray = self.model.cam_fovy.copy()
        self._base_cam_pos: np.ndarray = self.model.cam_pos.copy()
        self._base_cam_quat: np.ndarray = self.model.cam_quat.copy()
        self._scene_has_baked_calib: bool = bool(
            self.task.layout.get("real2sim_physics")
        )

        # Classify table, silicone pad, PLC/chute, and robot collision geoms ONCE
        self._table_top_gid: int = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        )
        self._plc_chute_geom_ids: set[int] = set()
        self._chute_friction_gids: list[int] = []
        for gi in range(int(self.model.ngeom)):
            gn = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
            ).lower()
            if gn.startswith(("chute_floor_col_", "chute_rail_")):
                self._chute_friction_gids.append(int(gi))
            if self.model.geom_contype[gi] <= 0:
                continue
            if gn.startswith("plc_") or gn.startswith("chute_"):
                self._plc_chute_geom_ids.add(int(gi))
        self._neg_y_damage_eqs: np.ndarray = np.asarray(
            list(self.task.seam_eqs.get("neg_y", ()))
            + list(self.task.ear_seam_eqs)
            + list(self.task.ear_neck_eqs),
            dtype=np.int32,
        )
        self._robot_all_geom_ids: set[int] = {
            int(g) for g in self.task.robot_all_geom_ids
        }
        self._tank_collision_gids: tuple[int, ...] = tuple(
            sorted(int(g) for g in self.task.tank_geom_ids)
        )
        self._tank_collision_gid_set: set[int] = set(self._tank_collision_gids)
        self._wrist_camera_gids: dict[int, str] = {
            int(gi): str(name) for gi, name in self.task._camera_geoms.items()
        }
        self._head_camera_gids: dict[int, str] = {}
        for gi in range(int(self.model.ngeom)):
            if self.model.geom_contype[gi] <= 0:
                continue
            bn = (
                mujoco.mj_id2name(
                    self.model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    int(self.model.geom_bodyid[gi]),
                )
                or ""
            )
            if bn == "head_pitch_link":
                gn = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
                self._head_camera_gids[int(gi)] = gn or "head_pitch_link"
        self._strict_camera_gids: dict[int, str] = {
            **self._wrist_camera_gids,
            **self._head_camera_gids,
        }
        self._floor_gid: int = int(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        )
        self._neg_y_clip_body_ids: set[int] = {
            int(c["boss_body_id"])
            for c in self.task.clip_boss_infos
            if c.get("side") == "neg_y" and int(c.get("boss_body_id", -1)) >= 0
        } | {
            int(b["body_id"])
            for b in self.task.bolster_infos
            if int(b.get("body_id", -1)) >= 0
        }
        self._cam_fromto_buf: np.ndarray = np.zeros(6, dtype=np.float64)
        self._silicone_pad_gids: list[int] = []
        self._metal_jaw_gids: list[int] = []
        all_hand_geoms = self.task.hand_geom_ids["L"] | self.task.hand_geom_ids["R"]
        for gi in sorted(all_hand_geoms):
            gn = (
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
            ).lower()
            if any(tok in gn for tok in _SILICONE_PAD_TOKENS):
                self._silicone_pad_gids.append(int(gi))
            elif any(tok in gn for tok in _METAL_JAW_TOKENS):
                self._metal_jaw_gids.append(int(gi))
        # Restore crisp steel contact compliance [0.008, 1.0] on inner metal jaw teeth/root/shank
        # so pre-baked XMLs that over-softened metal jaw geoms to silicone 0.018 stay physically stiff.
        for gi in self._metal_jaw_gids:
            self._base_geom_solref[gi, 0] = float(_METAL_JAW_SOLREF[0])
            self._base_geom_solref[gi, 1] = float(_METAL_JAW_SOLREF[1])
            self.model.geom_solref[gi, 0] = float(_METAL_JAW_SOLREF[0])
            self.model.geom_solref[gi, 1] = float(_METAL_JAW_SOLREF[1])

        # Precompute gripper subtree bodies/geoms for exact F/T gravity & contact accounting
        self._ee_subtree_bodies: dict[str, list[int]] = {}
        self._ee_subtree_geoms: dict[str, set[int]] = {}
        for s in _ARM_SIDES:
            ft_bid = int(self.model.site_bodyid[self.ft_site_id[s]])
            sub_b = _collect_subtree_bodies(self.model, ft_bid)
            self._ee_subtree_bodies[s] = sub_b
            sub_b_set = set(sub_b)
            self._ee_subtree_geoms[s] = {
                gi
                for gi in range(int(self.model.ngeom))
                if int(self.model.geom_bodyid[gi]) in sub_b_set
                and self.model.geom_contype[gi] > 0
            }

        # Precompute camera-vs-obstacle pairs and local convex hulls for exact clearance checks
        self._cam_obs_gids: dict[int, list[int]] = {}
        self._cam_hull_data: dict[int, dict[str, Any]] = {}
        self._build_camera_clearance_tables()

        self.ee_mass: dict[str, float] = {"L": 0.0, "R": 0.0}
        self.ee_com_site: dict[str, np.ndarray] = {
            "L": np.zeros(3, dtype=np.float64),
            "R": np.zeros(3, dtype=np.float64),
        }

        # Calibrated MIT gain / limit / dynamics arrays
        self._mit_kp_7 = np.asarray(self.mit_params.kp_arm_7, dtype=np.float64)
        self._mit_kd_7 = np.asarray(self.mit_params.kd_arm_7, dtype=np.float64)
        self._mit_lim_7 = np.asarray(self.mit_params.torque_limit_7, dtype=np.float64)
        self._mit_qd_lim_7 = np.array(
            [2.5, 2.5, 2.5, 2.5, 3.5, 3.5, 3.5], dtype=np.float64
        )
        # Gentler wrist velocity-FF cap for funnel pushing so 500 Hz adhesion pushes stay accurate.
        self._mit_qd_lim_funnel_7 = np.array(
            [2.5, 2.5, 2.5, 2.5, 1.2, 1.0, 1.2], dtype=np.float64
        )
        # Per-control-step wrist velocity-FF slew limit so low-inertia 0980 wrists never suffer 20 Nm bang-bang braking spikes.
        # Proximal joints j0..j3 keep immediate velocity FF so open-air TCP tracking lag stays <8 mm.
        self._mit_qd_slew_wrist_3 = np.array([0.50, 0.45, 0.50], dtype=np.float64)
        self.use_vel_ff: bool = bool(use_vel_ff)
        s3 = (self.calib.get("real2sim") or {}).get("s3_params") or {}
        self._mit_armature_7 = np.asarray(
            s3.get("armature_7", [0.8, 0.8, 0.56, 0.8, 0.4, 0.8, 0.56]),
            dtype=np.float64,
        )
        self._mit_damping_7 = np.asarray(
            s3.get("damping_7", [0.1, 0.1, 0.08, 0.1, 0.06, 0.77, 0.54]),
            dtype=np.float64,
        )
        self._mit_frictionloss_7 = np.asarray(
            s3.get("frictionloss_7", [0.0, 0.0, 0.0, 0.0, 0.0, 0.096, 0.058]),
            dtype=np.float64,
        )

        # Solve clean collision-free station ready posture for this station's torso_work_q
        self.home_q: dict[str, np.ndarray] = self._solve_station_home()

        # Controller runtime state (re-initialized in reset_episode)
        self._current_spec: EpisodeSpec | None = None
        self._q_cmd: dict[str, np.ndarray] = {
            s: self.home_q[s].copy() for s in _ARM_SIDES
        }
        self._q_cmd_prev_step: dict[str, np.ndarray] = {
            s: self.home_q[s].copy() for s in _ARM_SIDES
        }
        self._qd_cmd: dict[str, np.ndarray] = {
            s: np.zeros(7, dtype=np.float64) for s in _ARM_SIDES
        }
        self._qd_cmd_prev_step: dict[str, np.ndarray] = {
            s: np.zeros(7, dtype=np.float64) for s in _ARM_SIDES
        }
        self._qd_explicit: dict[str, bool] = {"L": False, "R": False}
        self._vel_ff_hold_arms: set[str] = set()
        self._grip_cmd_frac: dict[str, float] = {"L": 1.0, "R": 1.0}
        self._mit_delay_steps: int = max(
            0,
            int(
                round(self.mit_params.transport_lag_s / float(self.model.opt.timestep))
            ),
        )
        self._mit_q_buf: dict[str, np.ndarray] = {}
        self._mit_qd_buf: dict[str, np.ndarray] = {}
        self._mit_buf_ptr: dict[str, int] = {"L": 0, "R": 0}
        self._grip_filters: dict[str, GripperDelayFilter] = {}
        self._init_controllers(
            deadtime_s=self.mit_params.gripper_deadtime_s,
            speed_mps=self.mit_params.gripper_speed_mps,
        )

        # Safety / peak telemetry trackers
        self._neg_y_removed: bool = False
        self._init_broken_neg_y: int = 0
        self._align_phase_active: bool = False
        self._peak_ext_force_L: float = 0.0
        self._peak_ext_force_R: float = 0.0
        self._peak_brace_force: float = 0.0
        self._peak_wrist_torque_nm: float = 0.0
        self._peak_wrist_j4_j6_torque_nm: float = 0.0
        self._max_tank_tilt_deg: float = 0.0
        self._robot_table_contacts: int = 0
        self._robot_conveyor_contacts: int = 0
        self._robot_plc_contacts: int = 0
        self._robot_self_contacts: int = 0
        self._metal_tank_contacts: int = 0
        self._non_hand_tank_contacts: int = 0
        self._robot_tank_contacts: int = 0
        self._align_phase_robot_tank_contacts: int = 0
        self._robot_tank_peak_n: float = 0.0
        self._camera_all_peak_n: dict[str, float] = {}
        self._align_phase_camera_all_peak_n: dict[str, float] = {}
        self._min_camera_clearance_mm: float = float("inf")
        self._min_camera_clearance_pair: tuple[str, str] = ("", "")
        self._min_wrist_camera_clearance_mm: float = float("inf")
        self._min_wrist_camera_clearance_pair: tuple[str, str] = ("", "")
        self._max_norm_seam_damage_pos_y: float = 0.0
        self._max_norm_seam_damage_neg_y: float = 0.0
        self._from_chute: bool = False
        self._chute_broken_during_slide: int = 0
        self._chute_arrival_accepted: bool = True
        self._chute_settled_pose_xy_yaw_deg: tuple[float, float, float] | None = None
        self._chute_slide_duration_s: float = 0.0
        self._tank_unsupported_steps: int = 0
        self._hard_zone_brace_fn_sum: float = 0.0
        self._soft_zone_brace_fn_sum: float = 0.0
        self._soft_zone_brace_peak_fn_n: float = 0.0
        self._last_substep_plc_fn: float = 0.0
        self._last_substep_self_fn: float = 0.0
        self._last_substep_robot_tank_fn: float = 0.0
        self._last_ft_ext: dict[str, np.ndarray] = {
            "L": np.zeros(6, dtype=np.float64),
            "R": np.zeros(6, dtype=np.float64),
        }

        # Apply calibrated mass & cameras immediately so attributes are valid even pre-reset
        self._apply_arm_mass_scale_idempotent()
        self._apply_camera_calibration_idempotent()
        self._recompute_ee_inertial_params()

    def close(self) -> None:
        """Release underlying renderer resources."""
        self.task.close()

    # ------------------------------------------------------------------ setup helpers
    def _build_camera_clearance_tables(self) -> None:
        """Precompute non-adjacent obstacle pairs and convex-hull triangles for strict camera geoms."""
        m = self.model
        mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
        for cg, cname in self._strict_camera_gids.items():
            cbid = int(m.geom_bodyid[cg])
            ct_c = int(m.geom_contype[cg])
            ca_c = int(m.geom_conaffinity[cg])
            excl_bodies: set[int] = {cbid, int(m.body_parentid[cbid])}
            if cg in self._wrist_camera_gids:
                side = "L" if cname.startswith("L_") else "R"
                ft_bid = int(m.site_bodyid[self.ft_site_id[side]])
                excl_bodies.update(self._ee_subtree_bodies[side])
                excl_bodies.add(int(m.body_parentid[ft_bid]))
            else:
                for b in range(int(m.nbody)):
                    if int(m.body_parentid[b]) == cbid:
                        excl_bodies.add(b)

            obs: list[int] = []
            for og in range(int(m.ngeom)):
                if og == cg or og == self._floor_gid:
                    continue
                if m.geom_contype[og] <= 0 and m.geom_conaffinity[og] <= 0:
                    continue
                obid = int(m.geom_bodyid[og])
                if obid in excl_bodies or obid in self._neg_y_clip_body_ids:
                    continue
                if (ct_c & int(m.geom_conaffinity[og])) == 0 and (
                    int(m.geom_contype[og]) & ca_c
                ) == 0:
                    continue
                obs.append(int(og))
            self._cam_obs_gids[cg] = obs

            if int(m.geom_type[cg]) == mesh_type:
                mid = int(m.geom_dataid[cg])
                vadr = int(m.mesh_vertadr[mid])
                nvert = int(m.mesh_vertnum[mid])
                verts = m.mesh_vert[vadr : vadr + nvert].astype(np.float64)
                if len(verts) >= 4:
                    hull = ConvexHull(verts)
                    eqs = np.asarray(hull.equations, dtype=np.float64)
                    entry: dict[str, Any] = {
                        "normals": eqs[:, :3].copy(),
                        "offsets": eqs[:, 3].copy(),
                    }
                    # Precompute exact triangle arrays for compact wrist camera/bracket hulls
                    if len(hull.simplices) <= 400:
                        tris = verts[hull.simplices]
                        v0 = tris[:, 0, :].copy()
                        e0 = (tris[:, 1, :] - v0).copy()
                        e1 = (tris[:, 2, :] - v0).copy()
                        a00 = np.einsum("ij,ij->i", e0, e0)
                        a01 = np.einsum("ij,ij->i", e0, e1)
                        a11 = np.einsum("ij,ij->i", e1, e1)
                        entry.update(
                            {
                                "v0": v0,
                                "e0": e0,
                                "e1": e1,
                                "a00": a00,
                                "a01": a01,
                                "a11": a11,
                                "det": a00 * a11 - a01 * a01,
                            }
                        )
                    self._cam_hull_data[cg] = entry

    def _solve_station_home(self) -> dict[str, np.ndarray]:
        """Compute clean elbow-down ergonomic IK seed matched to ``station_spec.torso_work_q``."""
        self.task.torso_work_q = np.asarray(
            self.station_spec.torso_work_q, dtype=np.float64
        ).copy()
        hq = self.task._solve_home()
        out: dict[str, np.ndarray] = {}
        for s in _ARM_SIDES:
            lo, hi = self.task.arm_limits[s]
            margin = np.minimum(0.10, 0.15 * (hi - lo))
            out[s] = np.clip(hq[s].astype(np.float64), lo + margin, hi - margin)
        return out

    def _home_q_for_skill(self, skill: Any) -> dict[str, np.ndarray]:
        """Use wide-open ``data_collect_pose_left`` for all 95 cm / mobile skills."""
        _ = skill
        if self.station_spec.kind in (
            StationKind.FRONT_95CM,
            StationKind.FRONT_90CM,
            StationKind.LATEST_MOBILE,
        ):
            return {
                "L": np.array(
                    [2.052, -1.390, 0.543, -1.009, -2.609, -0.420, -1.117],
                    dtype=np.float64,
                ),
                "R": np.array(
                    [-2.052, -1.390, -0.543, -1.009, 2.609, 0.420, -1.117],
                    dtype=np.float64,
                ),
            }
        return self.home_q

    def _apply_arm_mass_scale_idempotent(self) -> None:
        """Apply ``mit_params.arm_mass_scale`` once idempotently from saved baseline."""
        rel_scale = float(self.mit_params.arm_mass_scale) / max(
            self._baked_arm_mass_scale, 1e-6
        )
        self.model.body_mass[:] = self._base_body_mass
        self.model.body_inertia[:] = self._base_body_inertia
        if abs(rel_scale - 1.0) > 1e-6:
            for b in self._arm_body_ids:
                self.model.body_mass[b] = self._base_body_mass[b] * rel_scale
                self.model.body_inertia[b] = self._base_body_inertia[b] * rel_scale
            mujoco.mj_setConst(self.model, self._scratch_data)

    def _apply_camera_calibration_idempotent(self) -> None:
        """Apply calibrated camera intrinsics/extrinsics from ``self.calib`` idempotently."""
        self.model.cam_fovy[:] = self._base_cam_fovy
        self.model.cam_pos[:] = self._base_cam_pos
        self.model.cam_quat[:] = self._base_cam_quat

        stereo = self.calib.get("stereo_params") or {}
        wrist_intr = self.calib.get("wrist_intrinsics") or {}
        r2s = self.calib.get("real2sim") or {}

        head_cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
        if head_cid >= 0:
            hopt = r2s.get("head_cam_opt") or {}
            pub = stereo.get("publish_params") or {}
            fy = float(pub.get("fy", 0.0))
            native_wh = hopt.get("native_wh")
            if native_wh and len(native_wh) >= 2 and float(native_wh[1]) > 1.0:
                img_h = float(native_wh[1])
            elif self.station_spec.kind in (
                StationKind.FRONT_95CM,
                StationKind.FRONT_90CM,
            ):
                img_h = (
                    2.0 * float(pub["cy"])
                    if float(pub.get("cy", 0.0)) > 500.0
                    else 1536.0
                )
            else:
                img_h = 720.0
            if fy > 1.0:
                self.model.cam_fovy[head_cid] = float(
                    np.rad2deg(2.0 * math.atan(img_h / (2.0 * fy)))
                )
            elif hopt.get("fovy") is not None:
                self.model.cam_fovy[head_cid] = float(hopt["fovy"])
            if not self._scene_has_baked_calib:
                rpy_deg = hopt.get("rpy_delta_deg")
                if rpy_deg and any(abs(float(v)) > 1e-9 for v in rpy_deg):
                    dq = _euler_xyz_to_quat(*[math.radians(float(v)) for v in rpy_deg])
                    q_out = np.zeros(4, dtype=np.float64)
                    mujoco.mju_mulQuat(q_out, self._base_cam_quat[head_cid], dq)
                    self.model.cam_quat[head_cid] = q_out

        for cname in ("L_wrist_cam", "R_wrist_cam"):
            cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cname)
            if cid < 0:
                continue
            wmeta = wrist_intr.get(cname) or {}
            K = wmeta.get("K")
            height = float(wmeta.get("height", 480.0))
            if K and len(K) >= 2 and float(K[1][1]) > 1.0:
                self.model.cam_fovy[cid] = float(
                    np.rad2deg(2.0 * math.atan(height / (2.0 * float(K[1][1]))))
                )
            elif r2s.get("wrist_cam_d405_fovy_deg") is not None:
                self.model.cam_fovy[cid] = float(r2s["wrist_cam_d405_fovy_deg"])

    def _recompute_ee_inertial_params(self) -> None:
        """Compute exact MuJoCo gripper subtree mass ``m_ee`` and CoM in ``ft_site`` frame."""
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        for s in _ARM_SIDES:
            sub = self._ee_subtree_bodies[s]
            m_tot = sum(float(self.model.body_mass[b]) for b in sub)
            self.ee_mass[s] = m_tot
            if m_tot > 1e-9:
                com_w = (
                    sum(
                        float(self.model.body_mass[b]) * self.data.xipos[b] for b in sub
                    )
                    / m_tot
                )
                ft_sid = self.ft_site_id[s]
                p_ft = self.data.site_xpos[ft_sid]
                R_ft = self.data.site_xmat[ft_sid].reshape(3, 3)
                self.ee_com_site[s] = R_ft.T @ (com_w - p_ft)
            else:
                self.ee_com_site[s] = np.zeros(3, dtype=np.float64)

    def _configure_arm_actuators(self, mode: ControlMode) -> None:
        """Reversibly configure the 14 arm actuators for ``POSITION_FF`` or ``MIT_PHASE4``."""
        m = self.model
        # Restore exact baseline first so toggling modes is always clean & idempotent
        m.actuator_gaintype[:] = self._base_act_gaintype
        m.actuator_biastype[:] = self._base_act_biastype
        m.actuator_gainprm[:] = self._base_act_gainprm
        m.actuator_biasprm[:] = self._base_act_biasprm
        m.actuator_ctrllimited[:] = self._base_act_ctrllimited
        m.actuator_ctrlrange[:] = self._base_act_ctrlrange
        m.actuator_forcerange[:] = self._base_act_forcerange
        m.dof_armature[:] = self._base_dof_armature
        m.dof_damping[:] = self._base_dof_damping
        m.dof_frictionloss[:] = self._base_dof_frictionloss

        if mode == ControlMode.MIT_PHASE4:
            for s in _ARM_SIDES:
                acts = self.arm_act_idx[s]
                dofs = self.arm_dof_idx[s]
                for k in range(7):
                    aid = int(acts[k])
                    did = int(dofs[k])
                    lim = float(self._mit_lim_7[k])
                    m.actuator_gaintype[aid] = int(mujoco.mjtGain.mjGAIN_FIXED)
                    m.actuator_biastype[aid] = int(mujoco.mjtBias.mjBIAS_NONE)
                    m.actuator_gainprm[aid, 0] = 1.0
                    m.actuator_biasprm[aid, :] = 0.0
                    m.actuator_ctrllimited[aid] = 1
                    m.actuator_ctrlrange[aid, 0] = -lim
                    m.actuator_ctrlrange[aid, 1] = lim
                    m.actuator_forcerange[aid, 0] = -lim
                    m.actuator_forcerange[aid, 1] = lim
                    m.dof_armature[did] = float(self._mit_armature_7[k])
                    m.dof_damping[did] = float(self._mit_damping_7[k])
                    m.dof_frictionloss[did] = float(self._mit_frictionloss_7[k])

        # Refresh task's cached actuator force limits for torque utilization auditing
        for s in _ARM_SIDES:
            self.task._arm_force_lim[s] = np.maximum(
                np.abs(m.actuator_forcerange[self.arm_act_idx[s], 1]), 1e-6
            )

    def set_control_mode(self, mode: ControlMode | str) -> None:
        """Switch arm control mode reversibly between ``POSITION_FF`` and ``MIT_PHASE4``."""
        new_mode = mode if isinstance(mode, ControlMode) else ControlMode(mode)
        self.control_mode = new_mode
        self._configure_arm_actuators(new_mode)
        for s in _ARM_SIDES:
            q_now = self.get_arm_qpos(s)
            self._q_cmd[s] = q_now.copy()
            self._q_cmd_prev_step[s] = q_now.copy()
            self._qd_cmd[s] = np.zeros(7, dtype=np.float64)
            self._qd_explicit[s] = False
            if self._mit_delay_steps > 0:
                self._mit_q_buf[s][:] = q_now[None, :]
                self._mit_qd_buf[s][:] = 0.0
                self._mit_buf_ptr[s] = 0
            if new_mode == ControlMode.POSITION_FF:
                self.command_arm(s, q_now)

    def sync_controllers_to_current_state(self) -> None:
        """Resynchronize arm targets, MIT lag buffers, and gripper filters to live ``data.qpos``."""
        stroke = float(self.mit_params.gripper_stroke_m)
        grip_frac = self.read_gripper_open_frac()
        n_del = self._mit_delay_steps
        for idx, s in enumerate(_ARM_SIDES):
            q_now = self.get_arm_qpos(s)
            self._q_cmd[s] = q_now.copy()
            self._q_cmd_prev_step[s] = q_now.copy()
            self._qd_cmd[s] = np.zeros(7, dtype=np.float64)
            self._qd_explicit[s] = False
            if n_del > 0:
                self._mit_q_buf[s][:] = q_now[None, :]
                self._mit_qd_buf[s][:] = 0.0
                self._mit_buf_ptr[s] = 0
            frac = float(grip_frac[idx])
            self._grip_cmd_frac[s] = frac
            if s in self._grip_filters:
                self._grip_filters[s].reset(stroke * frac)
        self._vel_ff_hold_arms.clear()
        self._last_ft_ext["L"] = self.read_canonical_ft_wrench("L")
        self._last_ft_ext["R"] = self.read_canonical_ft_wrench("R")
        if self.control_mode == ControlMode.POSITION_FF:
            for s in _ARM_SIDES:
                self.command_arm(s, self._q_cmd[s])

    def _init_controllers(self, deadtime_s: float, speed_mps: float) -> None:
        """Initialize 500 Hz MIT transport-lag buffers and EtherCAT gripper delay filters."""
        dt = float(self.model.opt.timestep)
        n_del = self._mit_delay_steps
        stroke = float(self.mit_params.gripper_stroke_m)
        gspec = GripperDynamicsSpec(
            deadtime_s=float(deadtime_s),
            max_speed_mps=float(speed_mps),
            stroke_m=stroke,
        )
        for s in _ARM_SIDES:
            q0 = self._q_cmd[s]
            if n_del > 0:
                self._mit_q_buf[s] = np.repeat(q0[None, :], n_del, axis=0)
                self._mit_qd_buf[s] = np.zeros((n_del, 7), dtype=np.float64)
            else:
                self._mit_q_buf[s] = np.zeros((0, 7), dtype=np.float64)
                self._mit_qd_buf[s] = np.zeros((0, 7), dtype=np.float64)
            self._mit_buf_ptr[s] = 0
            gf = GripperDelayFilter(gspec, dt_s=dt)
            gf.reset(stroke * float(self._grip_cmd_frac[s]))
            self._grip_filters[s] = gf

    def _compute_static_gravity_torques(
        self, qpos_override: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute exact static gravity torques ``g(q)`` (with ``qvel=0, qacc=0``) in ~20 us."""
        d_sc = self._scratch_data
        d_sc.qpos[:] = self.data.qpos if qpos_override is None else qpos_override
        d_sc.qvel[:] = 0.0
        d_sc.qacc[:] = 0.0
        mujoco.mj_kinematics(self.model, d_sc)
        mujoco.mj_comPos(self.model, d_sc)
        mujoco.mj_rne(self.model, d_sc, 0, self._rne_buf)
        return self._rne_buf

    def _set_position_ctrl(self, aid: int, val: float) -> None:
        if self.model.actuator_ctrllimited[aid]:
            lo = float(self.model.actuator_ctrlrange[aid, 0])
            hi = float(self.model.actuator_ctrlrange[aid, 1])
            val = float(np.clip(val, lo, hi))
        self.data.ctrl[aid] = val

    def _reset_peak_trackers(self) -> None:
        self._peak_ext_force_L = 0.0
        self._peak_ext_force_R = 0.0
        self._peak_brace_force = 0.0
        self._peak_wrist_torque_nm = 0.0
        self._peak_wrist_j4_j6_torque_nm = 0.0
        self._max_tank_tilt_deg = 0.0
        self._robot_table_contacts = 0
        self._robot_conveyor_contacts = 0
        self._robot_plc_contacts = 0
        self._robot_self_contacts = 0
        self._metal_tank_contacts = 0
        self._non_hand_tank_contacts = 0
        self._robot_tank_contacts = 0
        self._align_phase_robot_tank_contacts = 0
        self._robot_tank_peak_n = 0.0
        self._camera_all_peak_n = {}
        self._align_phase_camera_all_peak_n = {}
        self._min_camera_clearance_mm = float("inf")
        self._min_camera_clearance_pair = ("", "")
        self._min_wrist_camera_clearance_mm = float("inf")
        self._min_wrist_camera_clearance_pair = ("", "")
        self._max_norm_seam_damage_pos_y = 0.0
        self._max_norm_seam_damage_neg_y = 0.0
        self._tank_unsupported_steps = 0
        self._hard_zone_brace_fn_sum = 0.0
        self._soft_zone_brace_fn_sum = 0.0
        self._soft_zone_brace_peak_fn_n = 0.0
        self._last_substep_plc_fn = 0.0
        self._last_substep_self_fn = 0.0
        self._last_substep_robot_tank_fn = 0.0
        # Zero task contact counters cleanly after settle
        tm = self.task.metrics
        tm.robot_table_contacts = 0
        tm.robot_table_peak_force_n = 0.0
        tm.non_pad_metal_tank_contacts = 0
        tm.non_pad_metal_peak_force_n = 0.0
        tm.non_hand_tank_contacts = 0
        tm.non_hand_peak_force_n = 0.0
        tm.max_tank_tilt_deg = 0.0
        tm.peak_single_arm_force_n = 0.0
        tm.peak_press_hold_force = 0.0
        tm.whole_body_peak_tank_force_n = 0.0
        tm.soft_top_hits = 0
        tm.front_edge_pressed_neg_y = False
        tm.front_edge_pressed_pos_y = False
        tm.safety_stop = False
        if hasattr(self.task, "_front_edge_pressed"):
            self.task._front_edge_pressed = {"neg_y": False, "pos_y": False}
        if hasattr(self.task, "_last_press_top_fn"):
            self.task._last_press_top_fn = 0.0
        if hasattr(tm, "camera_flash_peak_n"):
            tm.camera_flash_peak_n = {}
        if hasattr(tm, "first_failures_s"):
            tm.first_failures_s.clear()

    def _apply_seeded_sticky_seams(self, spec: EpisodeSpec) -> None:
        """Select sticky seam spots deterministically from ``spec.seed`` when DR scaling is active.

        When ``spec.sticky_force_scale == 1.0``, keeps nominal representative sticky spots
        for backward compatibility with nominal regression tests; whenever DR perturbs
        ``sticky_force_scale != 1.0``, re-samples sticky spot locations deterministically
        from ``spec.seed`` and scales their fracture force & impulse.
        """
        t = self.task
        adh_lvl = str(spec.adhesion_level).lower()
        sticky_scale = float(spec.sticky_force_scale)
        if adh_lvl == "off" or abs(sticky_scale - 1.0) <= 1e-6:
            return

        is_cooled = str(spec.thermal_state).lower() == "cooled"
        lvl_mult = 1.20 if adh_lvl == "heavy" else 1.0
        f_sticky_mult = (
            float(t.cfg.seam_sticky_force_mult_cooled)
            if is_cooled
            else float(t.cfg.seam_sticky_force_mult_warm)
        ) * lvl_mult
        imp_sticky_mult = float(t.cfg.seam_sticky_impulse_mult) * lvl_mult
        str_sticky_mult = float(t.cfg.seam_sticky_stretch_mult)

        # Undo fixed randomize=False sticky spots before sampling seed-deterministic spots
        for eq in list(t._sticky_seam_eqs):
            if abs(f_sticky_mult) > 1e-9:
                t.eq_break_force[eq] /= f_sticky_mult
            if abs(imp_sticky_mult) > 1e-9:
                t.eq_fracture_impulse[eq] /= imp_sticky_mult
            if abs(str_sticky_mult) > 1e-9:
                t.eq_break_stretch[eq] /= str_sticky_mult
        t._sticky_seam_eqs = set()

        rng = np.random.default_rng(int(spec.seed) & 0xFFFFFFFF)
        neg_eqs = t.seam_eqs.get("neg_y", [])
        neg_cols = t.seam_col_indices.get("neg_y", list(range(len(neg_eqs))))
        cand_neg = [
            (idx, eq)
            for idx, eq in enumerate(neg_eqs)
            if eq not in t.clip_eq_meta and 3 <= neg_cols[idx] <= 21
        ]
        n_neg = min(int(t.cfg.seam_sticky_count_neg_y), len(cand_neg))
        if n_neg > 0:
            picks = rng.choice(len(cand_neg), size=n_neg, replace=False)
            for idx_pick in picks:
                eq = cand_neg[int(idx_pick)][1]
                t.eq_break_force[eq] *= f_sticky_mult
                t.eq_fracture_impulse[eq] *= imp_sticky_mult
                t.eq_break_stretch[eq] *= str_sticky_mult
                t._sticky_seam_eqs.add(eq)

        pos_eqs = t.seam_eqs.get("pos_y", [])
        pos_cols = t.seam_col_indices.get("pos_y", list(range(len(pos_eqs))))
        cand_pos = [
            (idx, eq) for idx, eq in enumerate(pos_eqs) if 4 <= pos_cols[idx] <= 16
        ]
        n_pos = min(int(t.cfg.seam_sticky_count_pos_y), len(cand_pos))
        if n_pos > 0:
            picks = rng.choice(len(cand_pos), size=n_pos, replace=False)
            for idx_pick in picks:
                eq = cand_pos[int(idx_pick)][1]
                t.eq_break_force[eq] *= f_sticky_mult
                t.eq_fracture_impulse[eq] *= imp_sticky_mult
                t.eq_break_stretch[eq] *= str_sticky_mult
                t._sticky_seam_eqs.add(eq)

        sticky_scale = float(spec.sticky_force_scale)
        if abs(sticky_scale - 1.0) > 1e-6 and t._sticky_seam_eqs:
            for eq in t._sticky_seam_eqs:
                t.eq_break_force[eq] *= sticky_scale
                t.eq_fracture_impulse[eq] *= sticky_scale
        t.metrics.sticky_seam_spots = len(t._sticky_seam_eqs)

    # ------------------------------------------------------------------ reset
    def reset_episode(self, spec: EpisodeSpec) -> dict[str, Any]:
        """Reset physics, re-apply calibrated DR after ``task.reset()``, and settle gently."""
        spec_station = (
            spec.station
            if isinstance(spec.station, StationKind)
            else StationKind(spec.station)
        )
        if spec_station != self.station_spec.kind:
            raise ValueError(
                f"EpisodeSpec station {spec_station.value!r} does not match "
                f"environment station {self.station_spec.kind.value!r}"
            )
        spec_mode = (
            spec.control_mode
            if isinstance(spec.control_mode, ControlMode)
            else ControlMode(spec.control_mode)
        )
        if spec_mode != self.control_mode:
            self.control_mode = spec_mode

        self._current_spec = spec

        # Ensure baseline position actuators while task.reset() runs its internal drape/chute settle
        self._configure_arm_actuators(ControlMode.POSITION_FF)

        use_chute = bool(getattr(spec, "from_chute", False))
        self.task.cfg.thermal_state = str(spec.thermal_state)
        self.task.cfg.adhesion_level = str(spec.adhesion_level)
        self.task.cfg.from_chute = use_chute
        if use_chute:
            chute_spawn = TankSpawnSpec(
                mode=TankSpawnMode.CHUTE_RANDOM,
                chute_dx_range_m=(float(spec.chute_dx_m), float(spec.chute_dx_m)),
                chute_ds_range_m=(float(spec.chute_ds_m), float(spec.chute_ds_m)),
                chute_dyaw_range_deg=(
                    float(spec.chute_dyaw_deg),
                    float(spec.chute_dyaw_deg),
                ),
            )
            self.task.reset(
                seed=int(spec.seed),
                randomize=False,
                thermal_state=str(spec.thermal_state),
                from_chute=True,
                tank_spawn=chute_spawn,
            )
        else:
            self.task.reset(
                seed=int(spec.seed),
                randomize=False,
                thermal_state=str(spec.thermal_state),
                from_chute=False,
            )

        # CRITICAL FIX: Re-apply calibrated physics & episode DR AFTER task.reset()
        self.model.geom_friction[:] = self._base_geom_friction
        self.model.geom_solref[:] = self._base_geom_solref
        if self._table_top_gid >= 0:
            self.model.geom_friction[self._table_top_gid, 0] = float(
                spec.table_friction
            )
        if use_chute:
            chute_mu = float(spec.chute_friction)
            for gi in self._chute_friction_gids:
                self.model.geom_friction[gi, 0] = chute_mu
        for gi in self._silicone_pad_gids:
            self.model.geom_friction[gi, 0] = float(spec.pad_friction)
            self.model.geom_solref[gi, 0] = float(spec.pad_solref_time)
            self.model.geom_solref[gi, 1] = 1.0

        self._apply_arm_mass_scale_idempotent()
        self._apply_camera_calibration_idempotent()

        if use_chute:
            slide_info = self.task.wait_for_tank_slide_down()
            self._from_chute = True
            self._chute_broken_during_slide = int(self.task.metrics.broken)
            self._chute_arrival_accepted = bool(
                (self.task.arrival or {}).get("accepted", False)
            )
            tx_s, ty_s, tyaw_s, _ = self.get_tank_pose_se2()
            self._chute_settled_pose_xy_yaw_deg = (
                float(tx_s),
                float(ty_s),
                float(math.degrees(tyaw_s)),
            )
            self._chute_slide_duration_s = float(
                slide_info.get("slide_duration_s", 0.0)
            )
        else:
            self._from_chute = False
            self._chute_broken_during_slide = 0
            self._chute_arrival_accepted = True
            self._chute_settled_pose_xy_yaw_deg = None
            self._chute_slide_duration_s = 0.0

        # Deterministically seed sticky seam locations from spec.seed & scale by sticky_force_scale
        # (runs after wait_for_tank_slide_down so deferred post-chute cooled params stay intact).
        self._apply_seeded_sticky_seams(spec)

        # Place robot base (explicit spec.base_se2 or corridor default for spec.skill),
        # torso, waist, home arms, open grippers
        if spec.base_se2 is not None:
            bx, by, byaw = (
                float(spec.base_se2[0]),
                float(spec.base_se2[1]),
                float(spec.base_se2[2]),
            )
        else:
            bx, by, byaw = self.station_spec.get_base_se2(spec.skill)
        self.data.qpos[self.task.base_qadr] = [float(bx), float(by)]
        if self.task.has_base_yaw:
            self.data.qpos[self.task.base_yaw_qadr] = float(byaw)
        torso_q = np.asarray(self.station_spec.torso_work_q, dtype=np.float64)
        self._torso_target_q = torso_q.copy()
        self.data.qpos[self.task.lifter_qadr] = torso_q
        self.data.qpos[self.task.waist_qadr] = float(self.station_spec.waist_yaw_rad)
        for qa, q_tgt in self._head_qpos_targets:
            self.data.qpos[qa] = float(q_tgt)

        init_home_q = self._home_q_for_skill(spec.skill)
        for s in _ARM_SIDES:
            self.data.qpos[self.arm_qpos_idx[s]] = init_home_q[s]
            self.data.qpos[self.task.finger_qadr[s]] = self.task.finger_open

        if not use_chute:
            # Place tank + deformable flex at exact episode (x, y, yaw)
            tank_pos = np.array(
                [
                    float(spec.tank_x),
                    float(spec.tank_y),
                    float(self.task.tank_pose0[2]),
                ],
                dtype=np.float64,
            )
            half_yaw = 0.5 * float(spec.tank_yaw_rad)
            tank_quat = np.array(
                [math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)], dtype=np.float64
            )
            self.task.set_tank_and_flex_pose(tank_pos, tank_quat)
            self.task.episode_tank_xy = tank_pos[:2].copy()
            self.task.episode_yaw0 = float(spec.tank_yaw_rad)
            self.task._last_yaw = float(spec.tank_yaw_rad)
            self.task._unwrapped_yaw_delta = 0.0

        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Refresh seam rest offsets at newly placed table pose (chute drops preserve slide rest offsets)
        if not use_chute:
            self.task.seam_ref_in_tank = [
                self.task._seam_offset_in_tank(eq) for eq in range(int(self.model.neq))
            ]

        # Static gravity FF for lifter, waist, base, and head actuators (qvel=0, qacc=0)
        g_bias = self._compute_static_gravity_torques()
        self._set_position_ctrl(int(self.task.base_act[0]), float(bx))
        self._set_position_ctrl(int(self.task.base_act[1]), float(by))
        if self.task.has_base_yaw:
            self._set_position_ctrl(int(self.task.base_yaw_act), float(byaw))
        for k, aid in enumerate(self.task.lifter_act):
            kp_l = max(float(self.model.actuator_gainprm[aid, 0]), 1.0)
            self._set_position_ctrl(
                int(aid), float(torso_q[k] + g_bias[self._lifter_dofadr[k]] / kp_l)
            )
        kp_w = max(float(self.model.actuator_gainprm[self.task.waist_act, 0]), 1.0)
        self._set_position_ctrl(
            int(self.task.waist_act),
            float(self.station_spec.waist_yaw_rad + g_bias[self._waist_dofadr] / kp_w),
        )
        for aid in self._head_act_ids:
            jid = int(self.model.actuator_trnid[aid, 0])
            qa = int(self.model.jnt_qposadr[jid])
            da = int(self.model.jnt_dofadr[jid])
            kp_h = max(float(self.model.actuator_gainprm[aid, 0]), 1.0)
            self._set_position_ctrl(aid, float(self.data.qpos[qa] + g_bias[da] / kp_h))
        for s in _ARM_SIDES:
            for aid in self._finger_act_pair[s]:
                self._set_position_ctrl(int(aid), float(self.task.finger_open))

        # Recompute exact gripper subtree mass & CoM in ft_site frame
        self._recompute_ee_inertial_params()

        # Activate requested arm control mode and initialize 500 Hz queues & gripper filters
        self._configure_arm_actuators(self.control_mode)
        self._vel_ff_hold_arms.clear()
        self.set_active_front_press(None)
        for s in _ARM_SIDES:
            self._q_cmd[s] = init_home_q[s].copy()
            self._q_cmd_prev_step[s] = init_home_q[s].copy()
            self._qd_cmd[s] = np.zeros(7, dtype=np.float64)
            self._qd_cmd_prev_step[s] = np.zeros(7, dtype=np.float64)
            self._qd_explicit[s] = False
            self._grip_cmd_frac[s] = 1.0
        self._init_controllers(
            deadtime_s=float(spec.gripper_deadtime_s),
            speed_mps=float(spec.gripper_speed_mps),
        )
        for s in _ARM_SIDES:
            self.command_arm(s, init_home_q[s])
            self.command_gripper(s, 1.0)

        # Optional post-South state: detach & park neg_y off-stage with zero model mutation
        if bool(getattr(spec, "neg_y_removed", False)):
            self.detach_and_park_neg_y()
        else:
            self._neg_y_removed = False
            self._init_broken_neg_y = 0

        # Gentle 20-substep settle (40 ms) without disturbing tank
        for _ in range(20):
            self._step_single_substep(run_fracture=False)

        # Reset episode clock & all peak trackers cleanly post-settle
        self.data.time = 0.0
        self.task._last_clamped_time = {"neg_y": -1e9, "pos_y": -1e9}
        self.task._seam_break_times = {"neg_y": [], "pos_y": []}
        self.task._detach_time = {
            "neg_y": 0.0 if self._neg_y_removed else None,
            "pos_y": None,
        }
        if self._neg_y_removed:
            self.task._tank_tack_active["neg_y"][:] = False
            self.task._flex_tank_col_enabled["neg_y"] = True
            self.task._ear_premature_break = False
            self.task._negx_slit_peak_force_n = 0.0
        self.task.seam_damage[:] = 0.0
        self.task._filtered_wrench = {
            "L": np.zeros(6, dtype=np.float64),
            "R": np.zeros(6, dtype=np.float64),
        }
        self.task._filtered_tank_fn = {"L": 0.0, "R": 0.0}
        self._align_phase_active = spec.skill in FLASH_PULL_SKILLS
        self._reset_peak_trackers()
        self._last_ft_ext["L"] = self.read_canonical_ft_wrench("L")
        self._last_ft_ext["R"] = self.read_canonical_ft_wrench("R")

        return {
            "sim_time": float(self.data.time),
            "station": self.station_spec.kind.value,
            "control_mode": self.control_mode.value,
            "tank_pose": self.get_tank_pose_se2(),
            "from_chute": bool(self._from_chute),
            "broken_during_slide": int(self._chute_broken_during_slide),
            "arrival_accepted": bool(self._chute_arrival_accepted),
            "settled_tank_pose_xy_yaw_deg": (
                list(self._chute_settled_pose_xy_yaw_deg)
                if self._chute_settled_pose_xy_yaw_deg is not None
                else None
            ),
            "slide_duration_s": float(self._chute_slide_duration_s),
            "q_arm_14": np.concatenate(
                [self.get_arm_qpos("L"), self.get_arm_qpos("R")]
            ),
            "grip_state_2": self.read_gripper_open_frac(),
            "ft_ext_L_6": self._last_ft_ext["L"].copy(),
            "ft_ext_R_6": self._last_ft_ext["R"].copy(),
            "ft_sensor_L_6": self.canonical_to_real_sensor_ft(
                "L", self._last_ft_ext["L"]
            ),
            "ft_sensor_R_6": self.canonical_to_real_sensor_ft(
                "R", self._last_ft_ext["R"]
            ),
            "eq_active": self.data.eq_active.astype(np.uint8).copy(),
            "ee_mass": dict(self.ee_mass),
        }

    def detach_and_park_neg_y(self) -> dict[str, Any]:
        """Detach the 33 tank-facing ``neg_y`` seams and park the ``neg_y`` assembly off-stage.

        Uses zero ``MjModel`` mutations so ``snapshot_state``/``restore_state``, open-loop
        ``verify_tape_replay``, and Pass-2 Filament PBR rendering stay bit-exact. Keeps
        ``ear_neck_eqs`` and tripod equalities active while shifting ``flash_neg_y``,
        ``flash_neg_y_ear``, ``clip_boss_*``, and ``negx_bolster`` rigidly onto the floor
        behind ``press_backdrop_wall`` (``xy = (-5.5, +6.0)``, ``z_min = floor_z + 0.015``).
        """
        m, d, t = self.model, self.data, self.task
        deactivated = list(t.seam_eqs["neg_y"]) + list(t.ear_seam_eqs)
        for eq in deactivated:
            d.eq_active[int(eq)] = 0

        pts_list = [t.flex_vertices_world("neg_y")]
        if t.has_neg_y_ear:
            pts_list.append(t.ear_vertices_world())
        for cinfo in t.clip_boss_infos:
            if cinfo.get("side") == "neg_y" and int(cinfo["boss_body_id"]) >= 0:
                pts_list.append(d.xpos[int(cinfo["boss_body_id"])][None, :])
        for binfo in t.bolster_infos:
            pts_list.append(d.xpos[int(binfo["body_id"])][None, :])
        all_w = np.vstack(pts_list)

        floor_z = (
            float(m.geom_pos[self._floor_gid, 2]) if self._floor_gid >= 0 else -0.133
        )
        shift = np.array(
            [
                -5.5 - float(np.mean(all_w[:, 0])),
                6.0 - float(np.mean(all_w[:, 1])),
                (floor_z + 0.015) - float(np.min(all_w[:, 2])),
            ],
            dtype=np.float64,
        )

        for qadr, dofadr in zip(t.flex_qadrs["neg_y"], t.flex_dofadrs["neg_y"]):
            d.qpos[qadr : qadr + 3] += shift
            d.qvel[dofadr : dofadr + 3] = 0.0
        if t.has_neg_y_ear:
            for qadr, dofadr in zip(t.ear_qadrs, t.ear_dofadrs):
                d.qpos[qadr : qadr + 3] += shift
                d.qvel[dofadr : dofadr + 3] = 0.0
        for cinfo in t.clip_boss_infos:
            if cinfo.get("side") == "neg_y" and int(cinfo["boss_qadr"]) >= 0:
                qadr = int(cinfo["boss_qadr"])
                d.qpos[qadr : qadr + 3] += shift
                if int(cinfo["boss_dofadr"]) >= 0:
                    dadr = int(cinfo["boss_dofadr"])
                    d.qvel[dadr : dadr + 6] = 0.0
        for binfo in t.bolster_infos:
            bid = int(binfo["body_id"])
            qadr = int(binfo["qadr"])
            if qadr >= 0:
                d.qpos[qadr : qadr + 3] += shift
                jadr = int(m.body_jntadr[bid])
                if jadr >= 0:
                    dadr = int(m.jnt_dofadr[jadr])
                    d.qvel[dadr : dadr + 6] = 0.0

        t.seam_damage[deactivated] = 0.0
        t._tank_tack_active["neg_y"][:] = False
        t._detach_time["neg_y"] = 0.0
        t._flex_tank_col_enabled["neg_y"] = True
        t._ear_premature_break = False
        t._negx_slit_peak_force_n = 0.0
        t._clamped_breaks["neg_y"] = 0
        t._unclamped_breaks["neg_y"] = 0
        self._neg_y_removed = True
        self._init_broken_neg_y = len(deactivated)
        mujoco.mj_forward(m, d)
        return {
            "deactivated_eq_count": len(deactivated),
            "remaining_active_eq_count": int(np.sum(d.eq_active > 0.5)),
        }

    def set_align_phase_active(self, active: bool) -> None:
        """Toggle strict alignment-phase contact/camera tracking (used by chained skills)."""
        self._align_phase_active = bool(active)

    # ------------------------------------------------------------------ commands
    def set_vel_ff_hold_arms(self, hold_arms: tuple[str, ...] = ()) -> None:
        """Mark arms in stiff contact so automatic ``qd_des`` velocity FF zeroes on them."""
        self._vel_ff_hold_arms = {str(a) for a in hold_arms if a in _ARM_SIDES}

    def set_active_front_press(
        self,
        arm: str | None,
        flash_side: str | None = None,
    ) -> None:
        """Forward active front-edge brace state to ``self.task`` so brace ticks do not trip ``soft_top_hits``."""
        if not hasattr(self.task, "set_active_front_press"):
            return
        if arm is None:
            self.task.set_active_front_press(None, None)
            return
        resolved_side = flash_side
        if resolved_side is None:
            if self._current_spec is not None:
                sk_val = str(self._current_spec.skill.value)
                if "short" in sk_val or "west" in sk_val:
                    resolved_side = "pos_y"
                elif "long" in sk_val or "south" in sk_val:
                    resolved_side = "neg_y"
            if resolved_side is None:
                _, u_fwd, _, _ = self.get_base_frame()
                R_tank = self.task.tank_rotmat()
                resolved_side = (
                    "pos_y" if float(np.dot(R_tank[:, 1], u_fwd)) < 0.0 else "neg_y"
                )
        self.task.set_active_front_press(str(arm), str(resolved_side))

    def set_use_vel_ff(self, enabled: bool) -> None:
        """Enable or disable automatic velocity feedforward in ``step_control`` (MIT_PHASE4)."""
        self.use_vel_ff = bool(enabled)

    def command_arm(
        self,
        side: str,
        q_des: np.ndarray,
        qd_des: np.ndarray | None = None,
        *,
        hold_contact: bool = False,
    ) -> None:
        """Command 7-DOF arm target using static gravity+damping FF or MIT Phase-4 queue.

        When ``qd_des is None`` in ``MIT_PHASE4`` (and ``use_vel_ff=True`` and ``side`` is
        not held in contact), ``step_control`` automatically computes clamped velocity
        feedforward ``(q_cmd - q_prev_cmd) / dt`` so moving arms cut tracking lag ~8x.
        """
        lo, hi = self.task.arm_limits[side]
        q_t = np.clip(np.asarray(q_des, dtype=np.float64).reshape(7), lo, hi)
        if qd_des is not None:
            qd_t = np.clip(
                np.asarray(qd_des, dtype=np.float64).reshape(7),
                -self._mit_qd_lim_7,
                self._mit_qd_lim_7,
            )
            self._qd_explicit[side] = True
            self._vel_ff_hold_arms.discard(side)
        else:
            qd_t = np.zeros(7, dtype=np.float64)
            self._qd_explicit[side] = False
            if hold_contact:
                self._vel_ff_hold_arms.add(side)
            else:
                self._vel_ff_hold_arms.discard(side)
        self._q_cmd[side] = q_t
        self._qd_cmd[side] = qd_t

        if self.control_mode == ControlMode.POSITION_FF:
            qpos_sc = self.data.qpos.copy()
            qpos_sc[self.arm_qpos_idx[side]] = q_t
            tau_g = self._compute_static_gravity_torques(qpos_sc)[
                self.arm_dof_idx[side]
            ]
            acts = self.arm_act_idx[side]
            kp = np.maximum(self.model.actuator_gainprm[acts, 0], 1.0)
            kd = np.maximum(-self.model.actuator_biasprm[acts, 2], 0.0)
            q_ff = q_t + (tau_g + kd * qd_t) / kp
            for k in range(7):
                self._set_position_ctrl(int(acts[k]), float(q_ff[k]))

    def command_gripper(self, side: str, open_frac: float) -> None:
        """Update target gripper open fraction ``[0.0 closed .. 1.0 open]``."""
        self._grip_cmd_frac[side] = float(np.clip(open_frac, 0.0, 1.0))

    def command_base_se2(self, x: float, y: float, yaw: float) -> None:
        """Command mobile base SE(2) pose when the station does not have a fixed base."""
        if self.station_spec.fixed_base:
            return
        self.task.set_base_se2(float(x), float(y), float(yaw))

    # ------------------------------------------------------------------ stepping
    def _apply_mit_torque_substep(self, side: str, *, push_queue: bool) -> None:
        n_del = self._mit_delay_steps
        if n_del > 0:
            ptr = self._mit_buf_ptr[side]
            q_del = self._mit_q_buf[side][ptr].copy()
            qd_del = self._mit_qd_buf[side][ptr].copy()
            if push_queue:
                self._mit_q_buf[side][ptr] = self._q_cmd[side]
                self._mit_qd_buf[side][ptr] = self._qd_cmd[side]
                self._mit_buf_ptr[side] = (ptr + 1) % n_del
        else:
            q_del = self._q_cmd[side]
            qd_del = self._qd_cmd[side]

        q = self.data.qpos[self.arm_qpos_idx[side]]
        qd = self.data.qvel[self.arm_dof_idx[side]]
        tau_ff = self.data.qfrc_bias[self.arm_dof_idx[side]]
        tau = self._mit_kp_7 * (q_del - q) + self._mit_kd_7 * (qd_del - qd) + tau_ff
        tau = np.clip(tau, -self._mit_lim_7, self._mit_lim_7)
        self.data.ctrl[self.arm_act_idx[side]] = tau

    def _step_gripper_filters_substep(self) -> None:
        dt = float(self.model.opt.timestep)
        stroke = float(self.mit_params.gripper_stroke_m)
        f_open = float(self.task.finger_open)
        f_closed = float(self.task.finger_closed)
        for s in _ARM_SIDES:
            cmd_m = self._grip_cmd_frac[s] * stroke
            pos_m = self._grip_filters[s].step(cmd_m, dt_s=dt)
            frac = float(np.clip(pos_m / max(stroke, 1e-6), 0.0, 1.0))
            target_q = float(
                np.clip(
                    f_closed + frac * (f_open - f_closed),
                    min(f_open, f_closed),
                    max(f_open, f_closed),
                )
            )
            for aid in self._finger_act_pair[s]:
                self._set_position_ctrl(int(aid), target_q)

    def _update_torso_gravity_ff_substep(self) -> None:
        """Continuously update lifter & waist static gravity bias from live ``data.qfrc_bias``."""
        tau_g_l = self.data.qfrc_bias[self._lifter_dofadr]
        q_l_ff = np.clip(
            self._torso_target_q + np.clip(tau_g_l / self._lifter_kp, -0.08, 0.08),
            self._lifter_ctrl_lo,
            self._lifter_ctrl_hi,
        )
        self.data.ctrl[self.task.lifter_act] = q_l_ff
        waist_ff = float(
            self.station_spec.waist_yaw_rad
            + np.clip(
                float(self.data.qfrc_bias[self._waist_dofadr]) / self._waist_kp,
                -0.08,
                0.08,
            )
        )
        self._set_position_ctrl(int(self.task.waist_act), waist_ff)

    def _scan_extra_substep_contacts(self) -> tuple[float, float, float]:
        """Scan active contacts for robot-PLC, robot-self, all robot-tank, and strict camera hits."""
        m = self.model
        d = self.data
        ncon = int(d.ncon)
        if ncon <= 0:
            return 0.0, 0.0, 0.0
        plc_fn = 0.0
        self_fn = 0.0
        robot_tank_fn = 0.0
        plc_g = self._plc_chute_geom_ids
        rob_g = self._robot_all_geom_ids
        tank_g = self._tank_collision_gid_set
        cam_g = self._strict_camera_gids
        con_arr = d.contact
        g1_arr = con_arr.geom1
        g2_arr = con_arr.geom2
        fl_arr = con_arr.flex
        gmask_rob = self.task._gmask_robot_all
        rel_idxs = np.flatnonzero(gmask_rob[g1_arr] | gmask_rob[g2_arr])
        if rel_idxs.size == 0:
            return 0.0, 0.0, 0.0
        cf = self._cforce_buf
        for ci_np in rel_idxs:
            ci = int(ci_np)
            a = int(g1_arr[ci])
            b = int(g2_arr[ci])
            is_flex = int(fl_arr[ci, 0]) >= 0 or int(fl_arr[ci, 1]) >= 0

            # Strict zero-deadband (> 0.0 N) camera contact audit against ALL targets (incl. flex)
            cam_a = cam_g.get(a)
            cam_b = cam_g.get(b)
            if cam_a is not None or cam_b is not None:
                mujoco.mj_contactForce(m, d, ci, cf)
                fn_cam = abs(float(cf[0]))
                if fn_cam > 0.0:
                    for cname in (cam_a, cam_b):
                        if cname is None:
                            continue
                        if fn_cam > self._camera_all_peak_n.get(cname, 0.0):
                            self._camera_all_peak_n[cname] = fn_cam
                        if self._align_phase_active and (
                            fn_cam > self._align_phase_camera_all_peak_n.get(cname, 0.0)
                        ):
                            self._align_phase_camera_all_peak_n[cname] = fn_cam

            if is_flex:
                continue
            in_a = a in rob_g
            in_b = b in rob_g
            if in_a and in_b:
                mujoco.mj_contactForce(m, d, ci, cf)
                fn = abs(float(cf[0]))
                if fn > self_fn:
                    self_fn = fn
                if fn > 3.0 and hasattr(self.task.metrics, "first_failures_s"):
                    self.task.metrics.first_failures_s.setdefault(
                        "self_contact", float(d.time)
                    )
                continue
            og = b if in_a else a
            if og in tank_g:
                mujoco.mj_contactForce(m, d, ci, cf)
                fn_tk = abs(float(cf[0]))
                if fn_tk > robot_tank_fn:
                    robot_tank_fn = fn_tk
            elif og in plc_g:
                mujoco.mj_contactForce(m, d, ci, cf)
                plc_fn += abs(float(cf[0]))
        return plc_fn, self_fn, robot_tank_fn

    def _update_pos_y_seam_damage_peak(self) -> None:
        """Track peak normalized ``pos_y`` and ``neg_y`` seam damage ``max(damage / impulse)``."""
        eqs_pos = self.task._seam_eq_arr.get("pos_y")
        if eqs_pos is not None and eqs_pos.size > 0:
            imp = self.task.eq_fracture_impulse[eqs_pos]
            dmg = self.task.seam_damage[eqs_pos]
            valid = np.isfinite(imp) & (imp > 1e-9)
            if np.any(valid):
                cur = float(np.max(dmg[valid] / imp[valid]))
                if cur > self._max_norm_seam_damage_pos_y:
                    self._max_norm_seam_damage_pos_y = cur
        eqs_neg = self._neg_y_damage_eqs
        if eqs_neg.size > 0:
            imp_n = self.task.eq_fracture_impulse[eqs_neg]
            dmg_n = self.task.seam_damage[eqs_neg]
            valid_n = np.isfinite(imp_n) & (imp_n > 1e-9)
            if np.any(valid_n):
                cur_n = float(np.max(dmg_n[valid_n] / imp_n[valid_n]))
                if cur_n > self._max_norm_seam_damage_neg_y:
                    self._max_norm_seam_damage_neg_y = cur_n

    def _update_camera_clearance_step(self) -> None:
        """Compute exact minimum geometric clearance (mm) for wrist D405/brackets and head link."""
        m = self.model
        d = self.data
        xpos = d.geom_xpos
        xmat = d.geom_xmat
        rb = m.geom_rbound
        ft = self._cam_fromto_buf
        cutoff = 0.25

        pos_y_verts = self.task.flex_vertices_world("pos_y")
        pos_y_r = float(m.flex_radius[self.task.flex_id["pos_y"]])

        best_all = cutoff
        pair_all = ("", "")
        best_wrist = cutoff
        pair_wrist = ("", "")

        for cg, cname in self._strict_camera_gids.items():
            is_wrist = cg in self._wrist_camera_gids
            p_c = xpos[cg]
            r_c = float(rb[cg])
            cx, cy, cz = float(p_c[0]), float(p_c[1]), float(p_c[2])
            local_best = best_wrist if is_wrist else best_all

            # 1. Exact MuJoCo mj_geomDistance against non-adjacent rigid obstacles
            for og in self._cam_obs_gids.get(cg, ()):
                p_o = xpos[og]
                dx = cx - float(p_o[0])
                dy = cy - float(p_o[1])
                dz = cz - float(p_o[2])
                bound = r_c + float(rb[og]) + local_best
                if dx * dx + dy * dy + dz * dz >= bound * bound:
                    continue
                dist = float(mujoco.mj_geomDistance(m, d, cg, og, local_best, ft))
                if dist < best_all:
                    best_all = dist
                    oname = (
                        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, og)
                        or mujoco.mj_id2name(
                            m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[og])
                        )
                        or f"g{og}"
                    )
                    pair_all = (cname, oname)
                if is_wrist and dist < best_wrist:
                    best_wrist = dist
                    oname = (
                        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, og)
                        or mujoco.mj_id2name(
                            m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[og])
                        )
                        or f"g{og}"
                    )
                    pair_wrist = (cname, oname)
                    local_best = best_wrist
                elif not is_wrist:
                    local_best = best_all

            # 2. Exact convex-hull distance against pos_y deformable flex vertices
            if pos_y_verts.size > 0 and cg in self._cam_hull_data:
                diff = pos_y_verts - p_c[None, :]
                d2 = np.einsum("ij,ij->i", diff, diff)
                bound_f = r_c + pos_y_r + local_best
                near = np.flatnonzero(d2 < bound_f * bound_f)
                if near.size > 0:
                    R_c = xmat[cg].reshape(3, 3)
                    v_loc = diff[near] @ R_c
                    hd = self._cam_hull_data[cg]
                    # Exact half-space signed distance (exact inside & on faces, <= exact on edges)
                    signed_lb = (
                        np.max(v_loc @ hd["normals"].T + hd["offsets"][None, :], axis=1)
                        - pos_y_r
                    )
                    min_lb = float(np.min(signed_lb))
                    if min_lb < local_best:
                        if min_lb <= 0.0 or "v0" not in hd:
                            dist_fl = min_lb
                        else:
                            cand_pts = v_loc[signed_lb < local_best]
                            dist_fl = (
                                _point_to_triangles_min_dist(
                                    cand_pts,
                                    hd["v0"],
                                    hd["e0"],
                                    hd["e1"],
                                    hd["a00"],
                                    hd["a01"],
                                    hd["a11"],
                                    hd["det"],
                                )
                                - pos_y_r
                            )
                        if dist_fl < best_all:
                            best_all = dist_fl
                            pair_all = (cname, "flash_pos_y")
                        if is_wrist and dist_fl < best_wrist:
                            best_wrist = dist_fl
                            pair_wrist = (cname, "flash_pos_y")

        best_all_mm = best_all * 1000.0
        if best_all_mm < self._min_camera_clearance_mm:
            self._min_camera_clearance_mm = best_all_mm
            self._min_camera_clearance_pair = pair_all
        best_wrist_mm = best_wrist * 1000.0
        if best_wrist_mm < self._min_wrist_camera_clearance_mm:
            self._min_wrist_camera_clearance_mm = best_wrist_mm
            self._min_wrist_camera_clearance_pair = pair_wrist

    def _accumulate_hard_zone_brace_step(self, phase: SkillPhase) -> None:
        """Accumulate tank-top brace normal force inside vs. outside the 4 CAD hard boss zones."""
        if phase not in _TOP_BRACE_PHASES:
            return
        d = self.data
        ncon = int(d.ncon)
        if ncon <= 0:
            return
        m = self.model
        ee_geoms = self._ee_subtree_geoms["L"] | self._ee_subtree_geoms["R"]
        tank_gids = getattr(self, "_tank_collision_gid_set", None)
        if tank_gids is None:
            tank_gids = {int(g) for g in self._tank_collision_gids}
            self._tank_collision_gid_set = tank_gids
        p_tk = d.xpos[self.task.tank_body]
        R_tk = self.task.tank_rotmat()
        z_tk_w = R_tk[:, 2]
        con_arr = d.contact
        g1_arr = con_arr.geom1
        g2_arr = con_arr.geom2
        fl_arr = con_arr.flex
        pos_arr = con_arr.pos
        frame_arr = con_arr.frame
        cf = self._cforce_buf
        for ci in range(ncon):
            if int(fl_arr[ci, 0]) >= 0 or int(fl_arr[ci, 1]) >= 0:
                continue
            g1 = int(g1_arr[ci])
            g2 = int(g2_arr[ci])
            if not (
                (g1 in ee_geoms and g2 in tank_gids)
                or (g2 in ee_geoms and g1 in tank_gids)
            ):
                continue
            fr = frame_arr[ci]
            n_loc_z = abs(
                float(z_tk_w[0] * fr[0] + z_tk_w[1] * fr[1] + z_tk_w[2] * fr[2])
            )
            if n_loc_z <= 0.5:
                continue
            p_loc = R_tk.T @ (pos_arr[ci] - p_tk)
            if float(p_loc[2]) <= 0.14:
                continue
            mujoco.mj_contactForce(m, d, ci, cf)
            fn = abs(float(cf[0]))
            if fn <= 0.5:
                continue
            if is_point_in_tank_hard_zone(float(p_loc[0]), float(p_loc[1])):
                self._hard_zone_brace_fn_sum += fn
            else:
                self._soft_zone_brace_fn_sum += fn
                if fn > self._soft_zone_brace_peak_fn_n:
                    self._soft_zone_brace_peak_fn_n = fn

    def _step_single_substep(
        self,
        *,
        run_fracture: bool = True,
        update_front_edge_metrics: bool = True,
    ) -> tuple[Any, ...]:
        mujoco.mj_step1(self.model, self.data)
        self._update_torso_gravity_ff_substep()
        self._step_gripper_filters_substep()
        if self.control_mode == ControlMode.MIT_PHASE4:
            for s in _ARM_SIDES:
                self._apply_mit_torque_substep(s, push_queue=True)
        self.task._apply_flash_adhesion_forces(self.task._last_clamp_map)
        mujoco.mj_step2(self.model, self.data)
        scan = self.task._scan_substep_contacts()
        (
            self._last_substep_plc_fn,
            self._last_substep_self_fn,
            self._last_substep_robot_tank_fn,
        ) = self._scan_extra_substep_contacts()
        if update_front_edge_metrics and run_fracture:
            press_top_fn = float(scan[3])
            sub_soft_top = bool(scan[8])
            if self.task._active_front_press is not None:
                press_side_active = self.task._active_front_press[1]
                if press_top_fn > float(self.task.cfg.max_press_force_limit_n):
                    sub_soft_top = True
                elif press_top_fn >= 12.0:
                    self.task._front_edge_pressed[press_side_active] = True
            if sub_soft_top:
                self.task.metrics.soft_top_hits += 1
            self.task.metrics.front_edge_pressed_neg_y = bool(
                self.task._front_edge_pressed["neg_y"]
            )
            self.task.metrics.front_edge_pressed_pos_y = bool(
                self.task._front_edge_pressed["pos_y"]
            )
        clamp_map = scan[10]
        self.task._last_clamp_map = clamp_map
        if run_fracture:
            self.task._update_seam_fracture(clamp_map=clamp_map)
            self._update_pos_y_seam_damage_peak()
            self.task._apply_rear_conveyor_transport()
        return scan

    def step_arm_targets(
        self,
        q_L: np.ndarray | None = None,
        q_R: np.ndarray | None = None,
        *,
        qd_L: np.ndarray | None = None,
        qd_R: np.ndarray | None = None,
        grip_L: float | None = None,
        grip_R: float | None = None,
        n_substeps: int = 10,
        phase: SkillPhase = SkillPhase.IDLE,
        use_vel_ff: bool = True,
        hold_arms: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Atomically command arm/gripper targets and advance physics with smooth velocity FF."""
        if q_L is not None:
            self.command_arm("L", q_L, qd_des=qd_L, hold_contact=("L" in hold_arms))
        if q_R is not None:
            self.command_arm("R", q_R, qd_des=qd_R, hold_contact=("R" in hold_arms))
        if grip_L is not None:
            self.command_gripper("L", grip_L)
        if grip_R is not None:
            self.command_gripper("R", grip_R)
        return self.step_control(
            n_substeps=n_substeps,
            phase=phase,
            use_vel_ff=use_vel_ff,
            hold_arms=hold_arms,
        )

    def step_control(
        self,
        n_substeps: int = 10,
        phase: SkillPhase = SkillPhase.IDLE,
        *,
        use_vel_ff: bool | None = None,
        hold_arms: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Advance physics by ``n_substeps`` (2 ms each -> 50 Hz at ``n_substeps=10``)."""
        n = max(1, int(n_substeps))
        dt_ctrl = float(n) * float(self.model.opt.timestep)
        vel_ff_on = self.use_vel_ff if use_vel_ff is None else bool(use_vel_ff)
        held_set = set(hold_arms) | self._vel_ff_hold_arms
        hold_mask = (
            (1 if "L" in held_set else 0)
            | (2 if "R" in held_set else 0)
            | (0x04 if self._align_phase_active else 0)
        )
        mit_interp_qd0: dict[str, np.ndarray] = {}
        mit_interp_dqd: dict[str, np.ndarray] = {}
        if self.control_mode == ControlMode.MIT_PHASE4:
            use_funnel_qd = (
                phase == SkillPhase.ALIGN_TANK
                or self._align_phase_active
                or (
                    self._current_spec is not None
                    and self._current_spec.skill
                    in (
                        SkillKind.FUNNEL_SOUTH_DROP,
                        SkillKind.FUNNEL_WEST_ALIGN,
                        SkillKind.FLASH_PULL_WEST_ALIGN,
                        SkillKind.FLASH_PULL_SOUTH_ALIGN,
                        SkillKind.ALIGN_SOUTH_FIXED,
                    )
                )
            )
            qd_lim = self._mit_qd_lim_funnel_7 if use_funnel_qd else self._mit_qd_lim_7
            wrist_slew = self._mit_qd_slew_wrist_3 * (dt_ctrl / 0.02)
            for s in _ARM_SIDES:
                if not self._qd_explicit[s]:
                    dq_step = self._q_cmd[s] - self._q_cmd_prev_step[s]
                    if (
                        vel_ff_on
                        and s not in held_set
                        and float(np.max(np.abs(dq_step))) <= 0.35
                    ):
                        f_ext_prev = float(np.linalg.norm(self._last_ft_ext[s][:3]))
                        tfn_prev = float(self.task._filtered_tank_fn.get(s, 0.0))
                        # Smooth contact taper [2 N -> 6 N] instead of a binary 4 N cliff
                        # so low-inertia 0980 wrists never slam +-20 Nm braking spikes on contact entry.
                        contact_scale = float(
                            np.clip((6.0 - max(f_ext_prev, tfn_prev)) / 4.0, 0.0, 1.0)
                        )
                        qd_raw = np.clip(
                            (dq_step / max(dt_ctrl, 1e-6)) * contact_scale,
                            -qd_lim,
                            qd_lim,
                        )
                    else:
                        qd_raw = np.zeros(7, dtype=np.float64)
                    qd_prev = self._qd_cmd_prev_step[s]
                    qd_tgt = qd_raw.copy()
                    qd_tgt[4:] = qd_prev[4:] + np.clip(
                        qd_raw[4:] - qd_prev[4:], -wrist_slew, wrist_slew
                    )
                    self._qd_cmd[s] = qd_tgt
                    if n > 1 and float(np.max(np.abs(qd_tgt[4:] - qd_prev[4:]))) > 1e-9:
                        mit_interp_qd0[s] = qd_prev[4:].copy()
                        mit_interp_dqd[s] = (qd_tgt[4:] - qd_prev[4:]).copy()

        acc_ft_L = np.zeros(6, dtype=np.float64)
        acc_ft_R = np.zeros(6, dtype=np.float64)
        tfn_L = 0.0
        tfn_R = 0.0
        wb_total_sum = 0.0
        wb_press_top_sum = 0.0
        wb_non_hand_max = 0.0
        wb_metal_hand_max = 0.0
        wb_conv_max = 0.0
        wb_plc_max = 0.0
        wb_self_max = 0.0
        wb_robot_tank_max = 0.0
        wb_table_max = 0.0
        wb_soft_top = False
        wb_tilt_max = 0.0
        tau_util_max = 0.0
        wrist_tau_max = 0.0
        wrist_j4_j6_tau_max = 0.0
        any_tank_supported = False

        acts_L = self.arm_act_idx["L"]
        acts_R = self.arm_act_idx["R"]
        lim_L = self.task._arm_force_lim["L"]
        lim_R = self.task._arm_force_lim["R"]

        for sub_i in range(n):
            if mit_interp_qd0:
                frac = float(sub_i + 1) / float(n)
                for s in mit_interp_qd0:
                    self._qd_cmd[s][4:] = mit_interp_qd0[s] + frac * mit_interp_dqd[s]
            (
                _wrenches,
                hand_tfn,
                tot_fn,
                press_top_fn,
                nh_fn,
                mh_fn,
                conv_fn,
                table_fn,
                top_hit,
                tilt_deg,
                _clamp_map,
            ) = self._step_single_substep(
                run_fracture=True, update_front_edge_metrics=False
            )

            acc_ft_L += self.read_canonical_ft_wrench("L")
            acc_ft_R += self.read_canonical_ft_wrench("R")
            tfn_L += float(hand_tfn["L"])
            tfn_R += float(hand_tfn["R"])
            wb_total_sum += float(tot_fn)
            wb_press_top_sum += float(press_top_fn)
            if nh_fn > wb_non_hand_max:
                wb_non_hand_max = float(nh_fn)
            if mh_fn > wb_metal_hand_max:
                wb_metal_hand_max = float(mh_fn)
            if conv_fn > wb_conv_max:
                wb_conv_max = float(conv_fn)
            if self._last_substep_plc_fn > wb_plc_max:
                wb_plc_max = float(self._last_substep_plc_fn)
            if self._last_substep_self_fn > wb_self_max:
                wb_self_max = float(self._last_substep_self_fn)
            if self._last_substep_robot_tank_fn > wb_robot_tank_max:
                wb_robot_tank_max = float(self._last_substep_robot_tank_fn)
            if table_fn > wb_table_max:
                wb_table_max = float(table_fn)
            if top_hit:
                wb_soft_top = True
            if tilt_deg > wb_tilt_max:
                wb_tilt_max = float(tilt_deg)
            if not any_tank_supported and self.task.tank_supported_on_table():
                any_tank_supported = True

            tau_L = self.data.actuator_force[acts_L]
            tau_R = self.data.actuator_force[acts_R]
            u_l = float(np.max(np.abs(tau_L) / lim_L)) * 100.0
            u_r = float(np.max(np.abs(tau_R) / lim_R)) * 100.0
            if u_l > tau_util_max:
                tau_util_max = u_l
            if u_r > tau_util_max:
                tau_util_max = u_r
            w_t = float(max(np.max(np.abs(tau_L[5:7])), np.max(np.abs(tau_R[5:7]))))
            if w_t > wrist_tau_max:
                wrist_tau_max = w_t
            w_t46 = float(max(np.max(np.abs(tau_L[4:7])), np.max(np.abs(tau_R[4:7]))))
            if w_t46 > wrist_j4_j6_tau_max:
                wrist_j4_j6_tau_max = w_t46

        for s in _ARM_SIDES:
            self._q_cmd_prev_step[s] = self._q_cmd[s].copy()
            self._qd_cmd_prev_step[s] = self._qd_cmd[s].copy()
            self._qd_explicit[s] = False

        inv_n = 1.0 / float(n)
        ft_ext_L = acc_ft_L * inv_n
        ft_ext_R = acc_ft_R * inv_n
        self._last_ft_ext["L"] = ft_ext_L
        self._last_ft_ext["R"] = ft_ext_R
        ft_sensor_L = self.canonical_to_real_sensor_ft("L", ft_ext_L)
        ft_sensor_R = self.canonical_to_real_sensor_ft("R", ft_ext_R)
        tfn_L_avg = tfn_L * inv_n
        tfn_R_avg = tfn_R * inv_n

        # Match TankDeflashTask.step() 50 Hz front-edge overpressure & engagement check
        wb_press_top_avg = wb_press_top_sum * inv_n
        if self.task._active_front_press is not None:
            press_side_active = self.task._active_front_press[1]
            if wb_press_top_avg > float(self.task.cfg.max_press_force_limit_n):
                wb_soft_top = True
            elif wb_press_top_avg >= 12.0:
                self.task._front_edge_pressed[press_side_active] = True

        # Keep task's filtered wrench gravity-free (rotated into TCP frame) so task audits stay accurate
        for s, ft_ext in (("L", ft_ext_L), ("R", ft_ext_R)):
            R_ft = self.data.site_xmat[self.ft_site_id[s]].reshape(3, 3)
            R_tcp = self.data.site_xmat[self.tcp_site_id[s]].reshape(3, 3)
            R_t_f = R_tcp.T @ R_ft
            self.task._filtered_wrench[s] = np.concatenate(
                [R_t_f @ ft_ext[:3], R_t_f @ ft_ext[3:6]]
            )

        self.task._filtered_tank_fn["L"] = tfn_L_avg
        self.task._filtered_tank_fn["R"] = tfn_R_avg
        self.task._wb_peak_fn_step = wb_total_sum * inv_n
        self.task._wb_non_hand_fn_step = wb_non_hand_max
        self.task._wb_metal_hand_fn_step = wb_metal_hand_max
        self.task._wb_conv_fn_step = wb_conv_max
        self.task._wb_table_fn_step = wb_table_max
        self.task._wb_soft_top_step = wb_soft_top
        self.task._wb_tilt_deg_step = wb_tilt_max
        self.task._arm_torque_util_step = tau_util_max
        self.task._update_metrics()

        # Update adapter peak safety trackers
        f_l_norm = float(np.linalg.norm(ft_ext_L[:3]))
        f_r_norm = float(np.linalg.norm(ft_ext_R[:3]))
        if f_l_norm > self._peak_ext_force_L:
            self._peak_ext_force_L = f_l_norm
        if f_r_norm > self._peak_ext_force_R:
            self._peak_ext_force_R = f_r_norm
        brace_f = max(tfn_L_avg, tfn_R_avg)
        if brace_f > self._peak_brace_force:
            self._peak_brace_force = brace_f
        if wrist_tau_max > self._peak_wrist_torque_nm:
            self._peak_wrist_torque_nm = wrist_tau_max
        if wrist_j4_j6_tau_max > self._peak_wrist_j4_j6_torque_nm:
            self._peak_wrist_j4_j6_torque_nm = wrist_j4_j6_tau_max
        if wb_tilt_max > self._max_tank_tilt_deg:
            self._max_tank_tilt_deg = wb_tilt_max
        if wb_table_max > 1.0:
            self._robot_table_contacts += 1
        if wb_conv_max > 1.0:
            self._robot_conveyor_contacts += 1
        if wb_plc_max > 1.0:
            self._robot_plc_contacts += 1
        if wb_self_max > 3.0:
            self._robot_self_contacts += 1
        if wb_metal_hand_max > 3.0:
            self._metal_tank_contacts += 1
        if wb_non_hand_max > 3.0:
            self._non_hand_tank_contacts += 1
        if wb_robot_tank_max > 0.0:
            self._robot_tank_contacts += 1
            if wb_robot_tank_max > self._robot_tank_peak_n:
                self._robot_tank_peak_n = wb_robot_tank_max
            if self._align_phase_active or phase == SkillPhase.ALIGN_TANK:
                self._align_phase_robot_tank_contacts += 1
        self._accumulate_hard_zone_brace_step(phase)
        # Check across all substeps of the 20 ms step so 1-substep rigid contact chatter does not false-trip.
        if not any_tank_supported:
            self._tank_unsupported_steps += 1
        self._update_camera_clearance_step()

        q_arm_14 = np.concatenate([self.get_arm_qpos("L"), self.get_arm_qpos("R")])
        qd_arm_14 = np.concatenate(
            [
                self.data.qvel[self.arm_dof_idx["L"]],
                self.data.qvel[self.arm_dof_idx["R"]],
            ]
        )
        return {
            "sim_time": float(self.data.time),
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "q_arm_14": q_arm_14,
            "qd_arm_14": qd_arm_14,
            "tau_arm_14": self.read_arm_torques(),
            "q_cmd_14": np.concatenate([self._q_cmd["L"], self._q_cmd["R"]]),
            "grip_state_2": self.read_gripper_open_frac(),
            "grip_cmd_2": np.array(
                [self._grip_cmd_frac["L"], self._grip_cmd_frac["R"]], dtype=np.float64
            ),
            "ft_ext_L_6": ft_ext_L.copy(),
            "ft_ext_R_6": ft_ext_R.copy(),
            "ft_sensor_L_6": ft_sensor_L,
            "ft_sensor_R_6": ft_sensor_R,
            "eq_active": self.data.eq_active.astype(np.uint8).copy(),
            "phase_id": int(phase),
            "vel_ff_hold_mask": int(hold_mask),
        }

    # ------------------------------------------------------------------ sensing
    def read_canonical_ft_wrench(self, side: str) -> np.ndarray:
        """Gravity-free 6-axis external wrench ``[fx, fy, fz, tx, ty, tz]`` in ``ft_site`` frame.

        Sums all MuJoCo external contact wrenches (both rigid body contacts and deformable
        ``<flexcomp>`` flash contacts) plus applied adhesion forces on the gripper subtree
        rooted at ``L_ft_site``/``R_ft_site`` (exerted BY gripper ON environment), expressed
        in ``ft_site`` frame. Eliminates both static gripper gravity and free-air inertial spikes.
        """
        m = self.model
        d = self.data
        ft_sid = self.ft_site_id[side]
        p_ft = d.site_xpos[ft_sid]
        R_ft = d.site_xmat[ft_sid].reshape(3, 3)

        sub_geoms = self._ee_subtree_geoms[side]
        f_w = np.zeros(3, dtype=np.float64)
        t_w = np.zeros(3, dtype=np.float64)
        cf = self._cforce_buf

        ncon = int(d.ncon)
        if ncon > 0:
            con_arr = d.contact
            g1_arr = con_arr.geom1
            g2_arr = con_arr.geom2
            pos_arr = con_arr.pos
            frame_arr = con_arr.frame
            for ci in range(ncon):
                g1 = int(g1_arr[ci])
                g2 = int(g2_arr[ci])
                in1 = g1 in sub_geoms
                in2 = g2 in sub_geoms
                if in1 == in2:
                    continue
                mujoco.mj_contactForce(m, d, ci, cf)
                c0, c1, c2 = float(cf[0]), float(cf[1]), float(cf[2])
                fr = frame_arr[ci]
                fx = float(fr[0]) * c0 + float(fr[3]) * c1 + float(fr[6]) * c2
                fy = float(fr[1]) * c0 + float(fr[4]) * c1 + float(fr[7]) * c2
                fz = float(fr[2]) * c0 + float(fr[5]) * c1 + float(fr[8]) * c2
                if in2:
                    fx, fy, fz = -fx, -fy, -fz
                f_w[0] += fx
                f_w[1] += fy
                f_w[2] += fz
                cp = pos_arr[ci]
                rx = float(cp[0]) - float(p_ft[0])
                ry = float(cp[1]) - float(p_ft[1])
                rz = float(cp[2]) - float(p_ft[2])
                t_w[0] += ry * fz - rz * fy
                t_w[1] += rz * fx - rx * fz
                t_w[2] += rx * fy - ry * fx

        # Include any momentum-conserving external adhesion wrenches on subtree bodies
        for b in self._ee_subtree_bodies[side]:
            xf = d.xfrc_applied[b]
            if float(np.dot(xf, xf)) > 1e-18:
                f_hand_on_env = -xf[:3]
                t_hand_on_env = -xf[3:6] + np.cross(d.xipos[b] - p_ft, f_hand_on_env)
                f_w += f_hand_on_env
                t_w += t_hand_on_env

        return np.concatenate([R_ft.T @ f_w, R_ft.T @ t_w])

    def canonical_to_real_sensor_ft(
        self, side: str, wrench_canonical: np.ndarray
    ) -> np.ndarray:
        """Convert MuJoCo ``ft_site`` ``F_tool_on_env`` to real sensor ``F_env_on_tool``.

        Applies ``-R_sensor_from_mjsite[side]`` to both force ``[:3]`` and torque ``[3:6]``
        so sign and coordinate frame match real robot 6214, ``export_lerobot_v21.py``,
        ``station_deploy_6214.py``, and ``TankDeflashTask.wrist_sensors()``.
        """
        if side not in _ARM_SIDES:
            raise ValueError(f"Expected side in {_ARM_SIDES}, got {side!r}")
        w = np.asarray(wrench_canonical, dtype=np.float64).reshape(6)
        r_mat = self._ft_R_sensor_from_mjsite[side]
        return np.concatenate([-(r_mat @ w[:3]), -(r_mat @ w[3:6])])

    def read_real_sensor_ft_wrench(self, side: str) -> np.ndarray:
        """Gravity-free 6-axis external wrench ``F_env_on_tool`` in calibrated real sensor frame."""
        return self.canonical_to_real_sensor_ft(
            side, self.read_canonical_ft_wrench(side)
        )

    def read_sensor_ft_gravity_compensated(self, side: str) -> np.ndarray:
        """MuJoCo wrist ``<force>/<torque>`` sensor minus analytical subtree gravity + flex contacts.

        Matches ``read_canonical_ft_wrench(side)`` to ``< 0.5 N`` at quasi-static equilibrium
        across all wrist orientations.
        """
        m = self.model
        d = self.data
        f_adr = self.task.ft_force_adr[side]
        t_adr = self.task.ft_torque_adr[side]
        if f_adr < 0 or t_adr < 0:
            return self.read_canonical_ft_wrench(side)

        ft_sid = self.ft_site_id[side]
        p_ft = d.site_xpos[ft_sid]
        R_ft = d.site_xmat[ft_sid].reshape(3, 3)

        sub = self._ee_subtree_bodies[side]
        m_ee = self.ee_mass[side]
        com_w = sum(float(m.body_mass[b]) * d.xipos[b] for b in sub) / max(m_ee, 1e-9)
        r_com_site = R_ft.T @ (com_w - p_ft)

        fg_site = R_ft.T @ (m_ee * m.opt.gravity)
        tg_site = np.cross(r_com_site, fg_site)
        f_site = d.sensordata[f_adr : f_adr + 3] + fg_site
        t_site = d.sensordata[t_adr : t_adr + 3] + tg_site

        # Add deformable <flexcomp> contacts omitted by MuJoCo's cfrc_int force/torque sensors
        sub_geoms = self._ee_subtree_geoms[side]
        f_flex_w = np.zeros(3, dtype=np.float64)
        t_flex_w = np.zeros(3, dtype=np.float64)
        cf = self._cforce_buf
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            if con.flex[0] < 0 and con.flex[1] < 0:
                continue
            g1, g2 = int(con.geom1), int(con.geom2)
            in1 = g1 in sub_geoms
            in2 = g2 in sub_geoms
            if in1 == in2:
                continue
            mujoco.mj_contactForce(m, d, ci, cf)
            f_1on2_w = con.frame.reshape(3, 3).T @ cf[:3]
            f_h = f_1on2_w if in1 else -f_1on2_w
            f_flex_w += f_h
            t_flex_w += np.cross(con.pos - p_ft, f_h)

        return np.concatenate([f_site + R_ft.T @ f_flex_w, t_site + R_ft.T @ t_flex_w])

    def read_arm_torques(self) -> np.ndarray:
        """True 14-D Nm joint actuator torques ``[L(7), R(7)]`` (never zeros)."""
        return np.concatenate(
            [
                self.data.actuator_force[self.arm_act_idx["L"]],
                self.data.actuator_force[self.arm_act_idx["R"]],
            ]
        ).astype(np.float64)

    def read_gripper_open_frac(self) -> np.ndarray:
        """Measured ``[L, R]`` gripper open fractions in ``[0.0 closed .. 1.0 open]``."""
        f_open = float(self.task.finger_open)
        f_closed = float(self.task.finger_closed)
        span = f_open - f_closed
        if abs(span) < 1e-9:
            return np.zeros(2, dtype=np.float64)
        out = np.zeros(2, dtype=np.float64)
        for idx, s in enumerate(_ARM_SIDES):
            q_mean = float(np.mean(self.data.qpos[self.task.finger_qadr[s]]))
            out[idx] = float(np.clip((q_mean - f_closed) / span, 0.0, 1.0))
        return out

    def get_arm_qpos(self, side: str) -> np.ndarray:
        """Current 7-DOF joint positions (rad) for arm ``side`` (``'L'`` or ``'R'``)."""
        return self.data.qpos[self.arm_qpos_idx[side]].astype(np.float64).copy()

    def get_site_pose(self, site_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Current world ``(pos_3, rotmat_3x3)`` for a MuJoCo site ID."""
        return (
            self.data.site_xpos[site_id].astype(np.float64).copy(),
            self.data.site_xmat[site_id].reshape(3, 3).astype(np.float64).copy(),
        )

    def get_base_frame(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return live robot base frame ``(base_pos_3, u_fwd_3, u_left_3, u_up_3)`` from ``data.qpos``.

        Convention:
          - ``u_fwd  = [cos(byaw), sin(byaw), 0]``
          - ``u_left = [-sin(byaw), cos(byaw), 0]``
          - ``u_up   = [0, 0, 1]``
        """
        bx = float(self.data.qpos[self.task.base_qadr[0]])
        by = float(self.data.qpos[self.task.base_qadr[1]])
        if self.task.has_base_yaw:
            byaw = float(self.data.qpos[self.task.base_yaw_qadr])
        else:
            byaw = float(self.station_spec.base_se2[2])
        c = math.cos(byaw)
        s = math.sin(byaw)
        base_pos = np.array([bx, by, 0.0], dtype=np.float64)
        u_fwd = np.array([c, s, 0.0], dtype=np.float64)
        u_left = np.array([-s, c, 0.0], dtype=np.float64)
        u_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return base_pos, u_fwd, u_left, u_up

    def get_tank_pose_se2(self) -> tuple[float, float, float, float]:
        """Current tank ``(x, y, yaw_rad, tilt_deg)`` in world frame."""
        pos = self.data.xpos[self.task.tank_body]
        R_tank = self.task.tank_rotmat()
        yaw = float(math.atan2(float(R_tank[1, 0]), float(R_tank[0, 0])))
        tilt_deg = float(
            math.degrees(math.acos(float(np.clip(R_tank[2, 2], -1.0, 1.0))))
        )
        return float(pos[0]), float(pos[1]), yaw, tilt_deg

    def get_tank_vel_se2(self) -> tuple[float, float, float]:
        """Current tank planar velocity ``(vx, vy, wz)`` in world frame (m/s, m/s, rad/s)."""
        if self._tank_dofadr < 0:
            return 0.0, 0.0, 0.0
        da = self._tank_dofadr
        vx = float(self.data.qvel[da])
        vy = float(self.data.qvel[da + 1])
        R_tank = self.task.tank_rotmat()
        w_world = R_tank @ self.data.qvel[da + 3 : da + 6]
        return vx, vy, float(w_world[2])

    # ------------------------------------------------------------------ flash & task geometry
    def get_seam_state(self, flash_side: str) -> dict[str, Any]:
        """Return live seam fracture status and active column indices for ``flash_side``."""
        eqs = self.task.seam_eqs[flash_side]
        cols = self.task.seam_col_indices.get(flash_side, list(range(len(eqs))))
        active_cols = [
            int(cols[i]) for i, eq in enumerate(eqs) if self.data.eq_active[eq] > 0.5
        ]
        broken_main = len(eqs) - len(active_cols)

        ear_eqs = self.task.ear_seam_eqs if flash_side == "neg_y" else []
        ear_broken = int(sum(1 for eq in ear_eqs if self.data.eq_active[eq] <= 0.5))
        total = len(eqs) + len(ear_eqs)
        broken = broken_main + ear_broken
        intact = total - broken
        crack_tip_col = int(active_cols[-1]) if active_cols else None

        return {
            "total": int(total),
            "broken": int(broken),
            "intact": int(intact),
            "broken_ratio": float(broken / max(1, total)),
            "active_cols": active_cols,
            "crack_tip_col": crack_tip_col,
            "ear_broken": ear_broken,
            "ear_premature_break": bool(self.task._ear_premature_break),
            "pos_y_sheet_tear": bool(self.task._pos_y_sheet_torn),
        }

    def get_crack_tip_frenet(
        self,
        flash_side: str,
        from_end: str = "pos_x",
        col_offset: int = 0,
    ) -> dict[str, Any]:
        """Compute live crack-tip Frenet frame and graspable outer-lip pose for ``flash_side``."""
        fmeta = self.task.flex_sides[flash_side]
        nu, nv = int(fmeta["nu"]), int(fmeta["nv"])
        eqs = self.task.seam_eqs[flash_side]
        zones = self.task.seam_zones.get(flash_side, [""] * len(eqs))
        verts = self.task.flex_vertices_world(flash_side).reshape(nv, nu, 3)

        R_tank = self.task.tank_rotmat()
        out_fallback = _normalize(
            R_tank @ np.asarray(fmeta["outward_dir_in_tank"], dtype=np.float64),
            np.array([0.0, -1.0, 0.0], dtype=np.float64),
        )

        active_idxs = [i for i, eq in enumerate(eqs) if self.data.eq_active[eq] > 0.5]
        ear_active = (
            [
                i
                for i, eq in enumerate(self.task.ear_seam_eqs)
                if self.data.eq_active[eq] > 0.5
            ]
            if (flash_side == "neg_y" and self.task.has_neg_y_ear)
            else []
        )

        # If main sheet is fully detached but fragile ear remains attached, target the ear
        if not active_idxs and ear_active and self.task.ear_meta is not None:
            em = self.task.ear_meta
            enu, env = int(em["nu"]), int(em["nv"])
            everts = self.task.ear_vertices_world().reshape(env, enu, 3)
            ecol = int(ear_active[-1] if from_end == "pos_x" else ear_active[0])
            pos_3 = everts[0, ecol].copy()
            lip_pos_3 = everts[env - 1, ecol].copy()
            c_prev = max(0, ecol - 1)
            c_next = min(enu - 1, ecol + 1)
            t_raw = (
                (everts[0, c_prev] - everts[0, c_next])
                if from_end == "pos_x"
                else (everts[0, c_next] - everts[0, c_prev])
            )
            t_seam = _normalize(
                t_raw, R_tank[:, 0] * (-1.0 if from_end == "pos_x" else 1.0)
            )
            n_out = _normalize(lip_pos_3 - pos_3, out_fallback)
            n_sheet = _normalize(
                np.cross(t_seam, n_out), np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            if n_sheet[2] < 0.0:
                n_sheet = -n_sheet
            return {
                "col": ecol,
                "grasp_col": ecol,
                "pos_3": pos_3,
                "lip_pos_3": lip_pos_3,
                "t_seam": t_seam,
                "n_sheet": n_sheet,
                "n_out": n_out,
                "is_clip": False,
                "is_ear": True,
                "zone": "ear",
            }

        if active_idxs:
            tip_idx = active_idxs[-1] if from_end == "pos_x" else active_idxs[0]
        else:
            tip_idx = (nu - 1) if from_end == "pos_x" else 0

        tip_col = int(np.clip(tip_idx, 0, nu - 1))
        pos_3 = verts[0, tip_col].copy()

        # Choose graspable outer-lip column within [0.15, 0.22] m of crack tip when possible
        grasp_col = int(np.clip(tip_col + int(col_offset), 0, nu - 1))
        lip_pos_3 = verts[nv - 1, grasp_col].copy()
        span = float(np.linalg.norm(lip_pos_3 - pos_3))

        if span > 0.22:
            # Step grasp_col back toward tip_col first
            step_dir = -1 if grasp_col > tip_col else (1 if grasp_col < tip_col else 0)
            while step_dir != 0 and grasp_col != tip_col and span > 0.22:
                grasp_col += step_dir
                lip_pos_3 = verts[nv - 1, grasp_col].copy()
                span = float(np.linalg.norm(lip_pos_3 - pos_3))
            # If outer row itself is > 0.22 m from seam, slide slightly inward along sheet toward seam
            if span > 0.22:
                inward_dir = (pos_3 - lip_pos_3) / max(span, 1e-9)
                lip_pos_3 = pos_3 - inward_dir * 0.20
        elif span < 0.15:
            # Look 1-3 cols toward the peeled flap side for a wider outer lip within 0.22 m
            peel_dir = 1 if from_end == "pos_x" else -1
            best_col = grasp_col
            best_dist = span
            for delta in (1, 2, 3):
                cand = grasp_col + peel_dir * delta
                if 0 <= cand < nu:
                    d_c = float(np.linalg.norm(verts[nv - 1, cand] - pos_3))
                    if best_dist < d_c <= 0.22:
                        best_col = cand
                        best_dist = d_c
            grasp_col = best_col
            lip_pos_3 = verts[nv - 1, grasp_col].copy()

        # Seam tangent pointing from crack tip TOWARD remaining intact seam
        if from_end == "pos_x":
            c_to = max(0, tip_col - 1)
            c_from = min(nu - 1, tip_col + 1) if tip_col == 0 else tip_col
            t_raw = verts[0, c_to] - verts[0, c_from]
            t_fallback = -R_tank[:, 0]
        else:
            c_to = min(nu - 1, tip_col + 1)
            c_from = max(0, tip_col - 1) if tip_col == nu - 1 else tip_col
            t_raw = verts[0, c_to] - verts[0, c_from]
            t_fallback = R_tank[:, 0]
        t_seam = _normalize(t_raw, _normalize(t_fallback, np.array([-1.0, 0.0, 0.0])))

        # Outward vector from seam rim to outer lip at grasp_col
        out_raw = verts[nv - 1, grasp_col] - verts[0, grasp_col]
        n_out = _normalize(out_raw, out_fallback)

        # Local sheet normal from lip tangent x outward vector, oriented upward (+Z)
        c_lo = max(0, grasp_col - 1)
        c_hi = min(nu - 1, grasp_col + 1)
        lip_tan = verts[nv - 1, c_hi] - verts[nv - 1, c_lo]
        n_sheet = _normalize(
            np.cross(lip_tan, n_out),
            _normalize(
                np.cross(t_seam, n_out), np.array([0.0, 0.0, 1.0], dtype=np.float64)
            ),
        )
        if n_sheet[2] < 0.0:
            n_sheet = -n_sheet

        eq_tip = eqs[tip_col]
        is_clip = eq_tip in self.task.clip_eq_meta
        is_ear = bool(
            flash_side == "neg_y"
            and self.task.has_neg_y_ear
            and len(ear_active) > 0
            and tip_col >= nu - 3
        )
        zone = str(zones[tip_col]) if tip_col < len(zones) else ""

        return {
            "col": tip_col,
            "grasp_col": grasp_col,
            "pos_3": pos_3,
            "lip_pos_3": lip_pos_3,
            "t_seam": t_seam,
            "n_sheet": n_sheet,
            "n_out": n_out,
            "is_clip": is_clip,
            "is_ear": is_ear,
            "zone": zone,
        }

    def get_brace_target(
        self, flash_side: str, crack_pos: np.ndarray
    ) -> dict[str, Any]:
        """Return safe thick-wall / front-edge silicone-pad contact point inboard of ``crack_pos``."""
        R_tank = self.task.tank_rotmat()
        p_tank = self.data.xpos[self.task.tank_body]
        crack_w = np.asarray(crack_pos, dtype=np.float64).reshape(3)
        crack_loc = R_tank.T @ (crack_w - p_tank)

        zkey = f"{flash_side}_front_edge"
        if zkey in self.task.front_edge_press_zones:
            z = self.task.front_edge_press_zones[zkey]
            x_lo, x_hi = float(z["x_range_in_tank"][0]), float(z["x_range_in_tank"][1])
            y_lo, y_hi = float(z["y_range_in_tank"][0]), float(z["y_range_in_tank"][1])
            margin = 0.01
            bx = float(
                np.clip(
                    crack_loc[0], min(x_lo + margin, x_hi), max(x_hi - margin, x_lo)
                )
            )
            by = float(
                np.clip(
                    crack_loc[1], min(y_lo + margin, y_hi), max(y_hi - margin, y_lo)
                )
            )
            bz = float(z.get("z_top", z["pos_in_tank"][2]))
            p_loc = np.array([bx, by, bz], dtype=np.float64)
            n_loc = np.asarray(
                z.get("normal_in_tank", [0.0, 0.0, 1.0]), dtype=np.float64
            )
        else:
            tkey = (
                f"{flash_side}_shoulder"
                if f"{flash_side}_shoulder" in self.task.thick_zones
                else "center_crown"
            )
            tz = self.task.thick_zones[tkey]
            p_loc = np.asarray(tz["pos_in_tank"], dtype=np.float64)
            n_loc = np.asarray(
                tz.get("normal_in_tank", [0.0, 0.0, 1.0]), dtype=np.float64
            )

        pos_3 = p_tank + R_tank @ p_loc
        normal_3 = _normalize(
            R_tank @ n_loc, np.array([0.0, 0.0, 1.0], dtype=np.float64)
        )
        valid = bool(
            pos_3[2] > float(self.station_spec.table_height_m) + 0.05
            and float(normal_3[2]) > 0.70
        )
        return {
            "pos_3": pos_3,
            "normal_3": normal_3,
            "valid": valid,
        }

    def get_jaw_straddle(self, arm: str, flash_side: str) -> dict[str, Any]:
        """Return live dual-jaw straddle status and contact force on ``flash_side``."""
        straddled, fn_sum, n1, n2 = self.task.flash_clamp_detail(arm, flash_side)
        return {
            "straddled": bool(straddled),
            "jaw1_contacts": int(n1),
            "jaw2_contacts": int(n2),
            "total_force_n": float(fn_sum),
        }

    def raycast_tank_surface(
        self,
        xy_world: np.ndarray | tuple[float, float],
        z_from: float = 1.65,
        normal_out: bool = True,
        *,
        data: mujoco.MjData | None = None,
        stencil_m: float = 0.008,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Raycast vertically against the TRUE MuJoCo tank collision hulls (never visual meshes).

        Ignores robot, flex, and visual geoms so hits cannot be occluded by an arm above
        the tank and always reflect the true physics collision surface (eliminating the
        -22.3 mm visual-vs-collision discrepancy).
        """
        m = self.model
        d = self.data if data is None else data
        x0 = float(xy_world[0])
        y0 = float(xy_world[1])
        zf = float(z_from)
        vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)

        def _hit_z(x: float, y: float) -> float | None:
            pnt = np.array([x, y, zf], dtype=np.float64)
            best = -1.0
            for gi in self._tank_collision_gids:
                if int(m.geom_type[gi]) == mesh_type:
                    dist = float(mujoco.mj_rayMesh(m, d, gi, pnt, vec))
                else:
                    dist = float(
                        mujoco.mju_rayGeom(
                            d.geom_xpos[gi],
                            d.geom_xmat[gi],
                            m.geom_size[gi],
                            pnt,
                            vec,
                            int(m.geom_type[gi]),
                        )
                    )
                if dist >= 0.0 and (best < 0.0 or dist < best):
                    best = dist
            if best < 0.0:
                return None
            return zf - best

        z0 = _hit_z(x0, y0)
        if z0 is None:
            return None
        pos_world = np.array([x0, y0, z0], dtype=np.float64)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if not normal_out:
            return pos_world, up

        eps = max(float(stencil_m), 1e-3)
        z_xp = _hit_z(x0 + eps, y0)
        z_xm = _hit_z(x0 - eps, y0)
        z_yp = _hit_z(x0, y0 + eps)
        z_ym = _hit_z(x0, y0 - eps)

        if z_xp is not None and z_xm is not None:
            tx = np.array([2.0 * eps, 0.0, z_xp - z_xm], dtype=np.float64)
        elif z_xp is not None:
            tx = np.array([eps, 0.0, z_xp - z0], dtype=np.float64)
        elif z_xm is not None:
            tx = np.array([eps, 0.0, z0 - z_xm], dtype=np.float64)
        else:
            tx = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        if z_yp is not None and z_ym is not None:
            ty = np.array([0.0, 2.0 * eps, z_yp - z_ym], dtype=np.float64)
        elif z_yp is not None:
            ty = np.array([0.0, eps, z_yp - z0], dtype=np.float64)
        elif z_ym is not None:
            ty = np.array([0.0, eps, z0 - z_ym], dtype=np.float64)
        else:
            ty = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        n_raw = np.cross(tx, ty)
        if float(n_raw[2]) < 0.0:
            n_raw = -n_raw
        n_world = _normalize(n_raw, up)
        return pos_world, n_world

    def raycast_tank_surface_local(
        self,
        lx: float,
        ly: float,
        z_from: float = 1.65,
        normal_out: bool = True,
        *,
        data: mujoco.MjData | None = None,
        stencil_m: float = 0.008,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Raycast true tank collision hull at tank-local ``(lx, ly)`` in live or scratch ``data``."""
        d = self.data if data is None else data
        p_tk = d.xpos[self.task.tank_body]
        R_tk = d.xmat[self.task.tank_body].reshape(3, 3)
        p_w = p_tk + R_tk @ np.array([float(lx), float(ly), 0.0], dtype=np.float64)
        return self.raycast_tank_surface(
            (float(p_w[0]), float(p_w[1])),
            z_from=z_from,
            normal_out=normal_out,
            data=d,
            stencil_m=stencil_m,
        )

    def get_arm_mit_kp(self, arm: str) -> np.ndarray:
        """Return calibrated 7-DOF MIT proportional gains for ``arm``."""
        if arm not in _ARM_SIDES:
            raise ValueError(f"Expected arm in {_ARM_SIDES}, got {arm!r}")
        return np.asarray(self.mit_params.kp_arm_7, dtype=np.float64).copy()

    def get_arm_effective_kp(self, arm: str) -> np.ndarray:
        """Return active 7-DOF joint stiffness ``Kp`` (Nm/rad) for the current control mode."""
        if arm not in _ARM_SIDES:
            raise ValueError(f"Expected arm in {_ARM_SIDES}, got {arm!r}")
        if self.control_mode == ControlMode.MIT_PHASE4:
            return self.get_arm_mit_kp(arm)
        acts = self.arm_act_idx[arm]
        return np.maximum(
            self.model.actuator_gainprm[acts, 0].astype(np.float64).copy(), 1.0
        )

    def get_safety_metrics(self) -> dict[str, Any]:
        """Return consolidated episode safety, contact, and seam-fracture metrics."""
        s_neg = self.get_seam_state("neg_y")
        s_pos = self.get_seam_state("pos_y")
        raw_broken_neg = int(s_neg["broken"])
        broken_neg = (
            max(0, raw_broken_neg - self._init_broken_neg_y)
            if self._neg_y_removed
            else raw_broken_neg
        )
        total_neg = int(s_neg["total"])
        broken_pos = int(s_pos["broken"])
        total_pos = int(s_pos["total"])

        total_broken = broken_neg + broken_pos
        clamped_neg = (
            0 if self._neg_y_removed else int(self.task._clamped_breaks["neg_y"])
        )
        clamped_total = clamped_neg + int(self.task._clamped_breaks["pos_y"])
        clamped_ratio = float(clamped_total / total_broken) if total_broken > 0 else 0.0

        peak_max = max(self._peak_ext_force_L, self._peak_ext_force_R)
        cam_all_peak_max = max(self._camera_all_peak_n.values(), default=0.0)
        align_cam_all_peak_max = max(
            self._align_phase_camera_all_peak_n.values(), default=0.0
        )
        tank_supported = bool(self.task.tank_supported_on_table())
        cur_skill = self._current_spec.skill if self._current_spec is not None else None
        wrist_lim = 18.0 if cur_skill in FLASH_PULL_ALIGN_SKILLS else 20.5
        safety_ok = bool(
            peak_max <= 75.0
            and self._peak_brace_force <= 52.0
            and self._peak_wrist_torque_nm <= wrist_lim
            and self._peak_wrist_j4_j6_torque_nm <= wrist_lim
            and self._max_tank_tilt_deg <= 3.0
            and self._robot_table_contacts == 0
            and self._robot_conveyor_contacts == 0
            and self._robot_plc_contacts == 0
            and self._robot_self_contacts == 0
            and self._metal_tank_contacts == 0
            and self._non_hand_tank_contacts == 0
        )
        if cur_skill == SkillKind.FLASH_PULL_WEST_ALIGN:
            safety_ok = bool(
                safety_ok
                and self._robot_tank_contacts == 0
                and cam_all_peak_max <= 0.0
                and self._max_norm_seam_damage_pos_y < 1.0
                and tank_supported
                and self._tank_unsupported_steps == 0
                and float(self.data.time) <= 30.0
            )
        elif cur_skill == SkillKind.FLASH_PULL_SOUTH_ALIGN:
            safety_ok = bool(
                safety_ok
                and self._robot_tank_contacts == 0
                and cam_all_peak_max <= 0.0
                and self._max_norm_seam_damage_neg_y < 1.0
                and tank_supported
                and self._tank_unsupported_steps == 0
                and float(self.data.time) <= 35.0
            )
        elif cur_skill in CHAINED_FLASH_PULL_SKILLS:
            safety_ok = bool(
                safety_ok
                and self._align_phase_robot_tank_contacts == 0
                and align_cam_all_peak_max <= 0.0
                and tank_supported
                and self._tank_unsupported_steps == 0
            )
        hz_tot = float(self._hard_zone_brace_fn_sum + self._soft_zone_brace_fn_sum)
        hz_ratio = (
            float(self._hard_zone_brace_fn_sum / hz_tot) if hz_tot > 1e-6 else 1.0
        )
        min_cam_mm = (
            round(float(self._min_camera_clearance_mm), 2)
            if math.isfinite(self._min_camera_clearance_mm)
            else None
        )
        min_wcam_mm = (
            round(float(self._min_wrist_camera_clearance_mm), 2)
            if math.isfinite(self._min_wrist_camera_clearance_mm)
            else None
        )
        return {
            "peak_ext_force_L": round(float(self._peak_ext_force_L), 3),
            "peak_ext_force_R": round(float(self._peak_ext_force_R), 3),
            "peak_ext_force_max": round(float(peak_max), 3),
            "peak_brace_force": round(float(self._peak_brace_force), 3),
            "peak_wrist_torque_nm": round(float(self._peak_wrist_torque_nm), 3),
            "peak_wrist_j4_j6_torque_nm": round(
                float(self._peak_wrist_j4_j6_torque_nm), 3
            ),
            "wrist_within_deploy_18nm": bool(self._peak_wrist_j4_j6_torque_nm <= 18.0),
            "max_tank_tilt_deg": round(float(self._max_tank_tilt_deg), 3),
            "robot_table_contacts": int(self._robot_table_contacts),
            "robot_conveyor_contacts": int(self._robot_conveyor_contacts),
            "robot_plc_contacts": int(self._robot_plc_contacts),
            "robot_self_contacts": int(self._robot_self_contacts),
            "metal_tank_contacts": int(self._metal_tank_contacts),
            "non_hand_tank_contacts": int(self._non_hand_tank_contacts),
            "robot_tank_contacts": int(self._robot_tank_contacts),
            "align_phase_robot_tank_contacts": int(
                self._align_phase_robot_tank_contacts
            ),
            "robot_tank_peak_n": round(float(self._robot_tank_peak_n), 3),
            "hard_zone_brace_fn_ratio": round(hz_ratio, 4),
            "hard_zone_brace_total_fn_n": round(hz_tot, 2),
            "soft_zone_brace_peak_fn_n": round(
                float(self._soft_zone_brace_peak_fn_n), 3
            ),
            "clamped_break_ratio": round(clamped_ratio, 4),
            "neg_y_removed": bool(self._neg_y_removed),
            "init_broken_neg_y": int(self._init_broken_neg_y),
            "broken_neg_y": broken_neg,
            "total_neg_y": total_neg,
            "broken_pos_y": broken_pos,
            "total_pos_y": total_pos,
            "max_norm_seam_damage_pos_y": round(
                float(self._max_norm_seam_damage_pos_y), 4
            ),
            "max_norm_seam_damage_neg_y": round(
                float(self._max_norm_seam_damage_neg_y), 4
            ),
            "from_chute": bool(self._from_chute),
            "chute_broken_during_slide": int(self._chute_broken_during_slide),
            "chute_arrival_accepted": bool(self._chute_arrival_accepted),
            "chute_settled_pose_xy_yaw_deg": (
                [round(float(v), 4) for v in self._chute_settled_pose_xy_yaw_deg]
                if self._chute_settled_pose_xy_yaw_deg is not None
                else None
            ),
            "chute_slide_duration_s": round(float(self._chute_slide_duration_s), 3),
            "ear_premature_break": bool(self.task._ear_premature_break),
            "pos_y_sheet_tear": bool(self.task._pos_y_sheet_torn),
            "camera_flash_peak_n": {
                str(k): round(float(v), 3)
                for k, v in getattr(
                    self.task.metrics, "camera_flash_peak_n", {}
                ).items()
            },
            "camera_all_peak_n": {
                str(k): round(float(v), 3) for k, v in self._camera_all_peak_n.items()
            },
            "camera_all_peak_max_n": round(float(cam_all_peak_max), 3),
            "align_phase_camera_all_peak_max_n": round(
                float(align_cam_all_peak_max), 3
            ),
            "min_camera_clearance_mm": min_cam_mm,
            "min_camera_clearance_pair": list(self._min_camera_clearance_pair),
            "min_wrist_camera_clearance_mm": min_wcam_mm,
            "min_wrist_camera_clearance_pair": list(
                self._min_wrist_camera_clearance_pair
            ),
            "tank_supported_on_table": tank_supported,
            "tank_unsupported_steps": int(self._tank_unsupported_steps),
            "sim_time_s": round(float(self.data.time), 4),
            "safety_envelope_ok": safety_ok,
        }

    # ------------------------------------------------------------------ fast numpy snapshot/restore
    def snapshot_state(self) -> dict[str, Any]:
        """Fast (``< 2 ms``) numpy-only (zero-pickle) full physics, fracture, and controller snapshot."""
        d = self.data
        m = self.model
        t = self.task

        pad_tack_snap: dict[tuple[str, str], dict[str, Any]] = {}
        for k, st in t._pad_tack_state.items():
            pad_tack_snap[k] = {
                "hold_s": float(st["hold_s"]),
                "verts": np.asarray(st["verts"], dtype=np.int32),
                "local_anchors": (
                    np.asarray(st["local_anchors"], dtype=np.float64).copy()
                    if st["local_anchors"]
                    else np.zeros((0, 3), dtype=np.float64)
                ),
                "release_active": bool(st["release_active"]),
                "release_open_z": float(st["release_open_z"]),
                "prev_tcp": None
                if st["prev_tcp"] is None
                else np.asarray(st["prev_tcp"], dtype=np.float64).copy(),
                "shake_disp": float(st["shake_disp"]),
                "impulse": float(st["impulse"]),
            }

        grip_snap = {
            s: {
                "pos_m": float(self._grip_filters[s]._pos_m),
                "queue": np.asarray(
                    list(self._grip_filters[s]._queue), dtype=np.float64
                ),
                "deadtime_s": float(self._grip_filters[s].spec.deadtime_s),
                "max_speed_mps": float(self._grip_filters[s].spec.max_speed_mps),
                "stroke_m": float(self._grip_filters[s].spec.stroke_m),
            }
            for s in _ARM_SIDES
        }

        mj_data_copy = mujoco.MjData(m)
        mujoco.mj_copyData(mj_data_copy, m, d)
        return {
            "mj_data": mj_data_copy,
            "time": float(d.time),
            "qpos": d.qpos.copy(),
            "qvel": d.qvel.copy(),
            "act": d.act.copy(),
            "ctrl": d.ctrl.copy(),
            "qfrc_applied": d.qfrc_applied.copy(),
            "xfrc_applied": d.xfrc_applied.copy(),
            "eq_active": d.eq_active.copy(),
            "mocap_pos": d.mocap_pos.copy(),
            "mocap_quat": d.mocap_quat.copy(),
            "qacc_warmstart": d.qacc_warmstart.copy(),
            "qacc": d.qacc.copy(),
            "sensordata": d.sensordata.copy(),
            "efc_force": d.efc_force[: int(d.nefc)].copy(),
            "geom_friction": m.geom_friction.copy(),
            "geom_solref": m.geom_solref.copy(),
            "flex_conaffinity": m.flex_conaffinity.copy(),
            "flex_stiffness": m.flex_stiffness.copy(),
            "flex_bending": m.flex_bending.copy(),
            "eq_break_force": t.eq_break_force.copy(),
            "eq_break_stretch": t.eq_break_stretch.copy(),
            "eq_fracture_impulse": t.eq_fracture_impulse.copy(),
            "seam_damage": t.seam_damage.copy(),
            "seam_ref_in_tank": np.asarray(t.seam_ref_in_tank, dtype=np.float64).copy(),
            "sticky_seam_eqs": np.asarray(sorted(t._sticky_seam_eqs), dtype=np.int32),
            "seam_break_times_neg_y": np.asarray(
                t._seam_break_times["neg_y"], dtype=np.float64
            ),
            "seam_break_times_pos_y": np.asarray(
                t._seam_break_times["pos_y"], dtype=np.float64
            ),
            "clip_peak_forces": dict(t._clip_peak_forces),
            "clip_break_times": dict(t._clip_break_times),
            "ear_premature_break": bool(t._ear_premature_break),
            "ear_pull_speed_mps": float(t._ear_pull_speed_mps),
            "ear_peak_pull_speed_mps": float(t._ear_peak_pull_speed_mps),
            "zipper_tip_breaks": int(t._zipper_tip_breaks),
            "zipper_total_breaks": int(t._zipper_total_breaks),
            "last_clamped_time": dict(t._last_clamped_time),
            "pos_y_max_clamp_span_m": float(t._pos_y_max_clamp_span_m),
            "pos_y_min_corner_peel_deg": float(t._pos_y_min_corner_peel_deg),
            "pos_y_sheet_tear_damage": float(t._pos_y_sheet_tear_damage),
            "pos_y_sheet_tear_peak_ns": float(t._pos_y_sheet_tear_peak_ns),
            "pos_y_sheet_torn": bool(t._pos_y_sheet_torn),
            "clamped_breaks": dict(t._clamped_breaks),
            "unclamped_breaks": dict(t._unclamped_breaks),
            "detach_time": dict(t._detach_time),
            "flex_tank_col_enabled": dict(t._flex_tank_col_enabled),
            "adhesion_xfrc_bodies": np.asarray(t._adhesion_xfrc_bodies, dtype=np.int32),
            "adhesion_active": bool(t._adhesion_active),
            "adhesion_substep": int(t._adhesion_substep),
            "tank_tack_active": {k: v.copy() for k, v in t._tank_tack_active.items()},
            "tank_tack_peak_force_n": float(t._tank_tack_peak_force_n),
            "tank_tack_detach_events": int(t._tank_tack_detach_events),
            "pad_tack_peak_force_n": float(t._pad_tack_peak_force_n),
            "pad_release_clean": dict(t._pad_release_clean),
            "pad_tack_state": pad_tack_snap,
            "last_clamp_map": (
                None if t._last_clamp_map is None else dict(t._last_clamp_map)
            ),
            "filtered_wrench": {k: v.copy() for k, v in t._filtered_wrench.items()},
            "filtered_tank_fn": dict(t._filtered_tank_fn),
            "episode_tank_xy": t.episode_tank_xy.copy(),
            "episode_yaw0": float(t.episode_yaw0),
            "last_yaw": float(t._last_yaw),
            "unwrapped_yaw_delta": float(t._unwrapped_yaw_delta),
            "control_mode": self.control_mode.value,
            "q_cmd": {s: self._q_cmd[s].copy() for s in _ARM_SIDES},
            "q_cmd_prev_step": {s: self._q_cmd_prev_step[s].copy() for s in _ARM_SIDES},
            "qd_cmd": {s: self._qd_cmd[s].copy() for s in _ARM_SIDES},
            "qd_cmd_prev_step": {
                s: self._qd_cmd_prev_step[s].copy() for s in _ARM_SIDES
            },
            "qd_explicit": dict(self._qd_explicit),
            "vel_ff_hold_arms": sorted(self._vel_ff_hold_arms),
            "active_front_press": getattr(t, "_active_front_press", None),
            "front_edge_pressed": dict(
                getattr(t, "_front_edge_pressed", {"neg_y": False, "pos_y": False})
            ),
            "last_press_top_fn": float(getattr(t, "_last_press_top_fn", 0.0)),
            "carry_clamped_release": dict(
                getattr(t, "_carry_clamped_release", {"neg_y": False, "pos_y": False})
            ),
            "negx_slit_peak_force_n": float(getattr(t, "_negx_slit_peak_force_n", 0.0)),
            "task_metrics": {
                fname: _copy_plain(getattr(t.metrics, fname))
                for fname in self._task_metrics_fields
            },
            "camera_flash_peak_n": dict(getattr(t.metrics, "camera_flash_peak_n", {})),
            "grip_cmd_frac": dict(self._grip_cmd_frac),
            "mit_q_buf": {s: self._mit_q_buf[s].copy() for s in _ARM_SIDES},
            "mit_qd_buf": {s: self._mit_qd_buf[s].copy() for s in _ARM_SIDES},
            "mit_buf_ptr": dict(self._mit_buf_ptr),
            "grip_filters": grip_snap,
            "peak_ext_force_L": float(self._peak_ext_force_L),
            "peak_ext_force_R": float(self._peak_ext_force_R),
            "peak_brace_force": float(self._peak_brace_force),
            "peak_wrist_torque_nm": float(self._peak_wrist_torque_nm),
            "peak_wrist_j4_j6_torque_nm": float(self._peak_wrist_j4_j6_torque_nm),
            "max_tank_tilt_deg": float(self._max_tank_tilt_deg),
            "robot_table_contacts": int(self._robot_table_contacts),
            "robot_conveyor_contacts": int(self._robot_conveyor_contacts),
            "robot_plc_contacts": int(self._robot_plc_contacts),
            "robot_self_contacts": int(self._robot_self_contacts),
            "metal_tank_contacts": int(self._metal_tank_contacts),
            "non_hand_tank_contacts": int(self._non_hand_tank_contacts),
            "neg_y_removed": bool(self._neg_y_removed),
            "init_broken_neg_y": int(self._init_broken_neg_y),
            "align_phase_active": bool(self._align_phase_active),
            "robot_tank_contacts": int(self._robot_tank_contacts),
            "align_phase_robot_tank_contacts": int(
                self._align_phase_robot_tank_contacts
            ),
            "robot_tank_peak_n": float(self._robot_tank_peak_n),
            "camera_all_peak_n": dict(self._camera_all_peak_n),
            "align_phase_camera_all_peak_n": dict(self._align_phase_camera_all_peak_n),
            "min_camera_clearance_mm": float(self._min_camera_clearance_mm),
            "min_camera_clearance_pair": tuple(self._min_camera_clearance_pair),
            "min_wrist_camera_clearance_mm": float(self._min_wrist_camera_clearance_mm),
            "min_wrist_camera_clearance_pair": tuple(
                self._min_wrist_camera_clearance_pair
            ),
            "max_norm_seam_damage_pos_y": float(self._max_norm_seam_damage_pos_y),
            "max_norm_seam_damage_neg_y": float(self._max_norm_seam_damage_neg_y),
            "from_chute": bool(self._from_chute),
            "chute_broken_during_slide": int(self._chute_broken_during_slide),
            "chute_arrival_accepted": bool(self._chute_arrival_accepted),
            "chute_settled_pose_xy_yaw_deg": self._chute_settled_pose_xy_yaw_deg,
            "chute_slide_duration_s": float(self._chute_slide_duration_s),
            "tank_unsupported_steps": int(self._tank_unsupported_steps),
            "hard_zone_brace_fn_sum": float(self._hard_zone_brace_fn_sum),
            "soft_zone_brace_fn_sum": float(self._soft_zone_brace_fn_sum),
            "soft_zone_brace_peak_fn_n": float(self._soft_zone_brace_peak_fn_n),
            "last_ft_ext": {s: self._last_ft_ext[s].copy() for s in _ARM_SIDES},
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        """Restore full MuJoCo physics, fracture damage, adhesion, and controller queues."""
        d = self.data
        m = self.model
        t = self.task

        snap_mode = ControlMode(snap["control_mode"])
        if snap_mode != self.control_mode:
            self.control_mode = snap_mode
            self._configure_arm_actuators(snap_mode)

        m.geom_friction[:] = snap["geom_friction"]
        m.geom_solref[:] = snap["geom_solref"]
        m.flex_conaffinity[:] = snap["flex_conaffinity"]
        m.flex_stiffness[:] = snap["flex_stiffness"]
        m.flex_bending[:] = snap["flex_bending"]

        if "mj_data" in snap:
            mujoco.mj_copyData(d, m, snap["mj_data"])
        else:
            d.time = float(snap["time"])
            d.qpos[:] = snap["qpos"]
            d.qvel[:] = snap["qvel"]
            d.act[:] = snap["act"]
            d.ctrl[:] = snap["ctrl"]
            d.qfrc_applied[:] = snap["qfrc_applied"]
            d.xfrc_applied[:] = snap["xfrc_applied"]
            d.eq_active[:] = snap["eq_active"]
            d.mocap_pos[:] = snap["mocap_pos"]
            d.mocap_quat[:] = snap["mocap_quat"]
            d.qacc_warmstart[:] = snap["qacc_warmstart"]
            mujoco.mj_forward(m, d)
            d.qacc_warmstart[:] = snap["qacc_warmstart"]
            d.qacc[:] = snap["qacc"]
            if "sensordata" in snap:
                d.sensordata[:] = snap["sensordata"]
            if "efc_force" in snap and int(d.nefc) == int(len(snap["efc_force"])):
                d.efc_force[: int(d.nefc)] = snap["efc_force"]

        t.eq_break_force[:] = snap["eq_break_force"]
        t.eq_break_stretch[:] = snap["eq_break_stretch"]
        t.eq_fracture_impulse[:] = snap["eq_fracture_impulse"]
        t.seam_damage[:] = snap["seam_damage"]
        t.seam_ref_in_tank = [v.copy() for v in snap["seam_ref_in_tank"]]
        t._sticky_seam_eqs = {int(x) for x in snap["sticky_seam_eqs"]}
        t._seam_break_times = {
            "neg_y": snap["seam_break_times_neg_y"].tolist(),
            "pos_y": snap["seam_break_times_pos_y"].tolist(),
        }
        t._clip_peak_forces = dict(snap["clip_peak_forces"])
        t._clip_break_times = dict(snap["clip_break_times"])
        t._ear_premature_break = bool(snap["ear_premature_break"])
        t._ear_pull_speed_mps = float(snap["ear_pull_speed_mps"])
        t._ear_peak_pull_speed_mps = float(snap["ear_peak_pull_speed_mps"])
        t._zipper_tip_breaks = int(snap["zipper_tip_breaks"])
        t._zipper_total_breaks = int(snap["zipper_total_breaks"])
        t._last_clamped_time = dict(snap["last_clamped_time"])
        t._pos_y_max_clamp_span_m = float(snap["pos_y_max_clamp_span_m"])
        t._pos_y_min_corner_peel_deg = float(snap["pos_y_min_corner_peel_deg"])
        t._pos_y_sheet_tear_damage = float(snap["pos_y_sheet_tear_damage"])
        t._pos_y_sheet_tear_peak_ns = float(snap["pos_y_sheet_tear_peak_ns"])
        t._pos_y_sheet_torn = bool(snap["pos_y_sheet_torn"])
        t._clamped_breaks = dict(snap["clamped_breaks"])
        t._unclamped_breaks = dict(snap["unclamped_breaks"])
        t._detach_time = dict(snap["detach_time"])
        t._flex_tank_col_enabled = dict(snap["flex_tank_col_enabled"])
        t._adhesion_xfrc_bodies = snap["adhesion_xfrc_bodies"].tolist()
        t._adhesion_active = bool(snap["adhesion_active"])
        t._adhesion_substep = int(snap["adhesion_substep"])
        t._tank_tack_active = {k: v.copy() for k, v in snap["tank_tack_active"].items()}
        t._tank_tack_peak_force_n = float(snap["tank_tack_peak_force_n"])
        t._tank_tack_detach_events = int(snap["tank_tack_detach_events"])
        t._pad_tack_peak_force_n = float(snap["pad_tack_peak_force_n"])
        t._pad_release_clean = dict(snap["pad_release_clean"])
        for k, st in snap["pad_tack_state"].items():
            t._pad_tack_state[k] = {
                "hold_s": float(st["hold_s"]),
                "verts": st["verts"].tolist(),
                "local_anchors": [row.copy() for row in st["local_anchors"]],
                "release_active": bool(st["release_active"]),
                "release_open_z": float(st["release_open_z"]),
                "prev_tcp": None if st["prev_tcp"] is None else st["prev_tcp"].copy(),
                "shake_disp": float(st["shake_disp"]),
                "impulse": float(st["impulse"]),
            }
        t._last_clamp_map = (
            None if snap["last_clamp_map"] is None else dict(snap["last_clamp_map"])
        )
        t._filtered_wrench = {k: v.copy() for k, v in snap["filtered_wrench"].items()}
        t._filtered_tank_fn = dict(snap["filtered_tank_fn"])
        t.episode_tank_xy = snap["episode_tank_xy"].copy()
        t.episode_yaw0 = float(snap["episode_yaw0"])
        t._last_yaw = float(snap["last_yaw"])
        t._unwrapped_yaw_delta = float(snap["unwrapped_yaw_delta"])

        for s in _ARM_SIDES:
            self._q_cmd[s] = snap["q_cmd"][s].copy()
            self._q_cmd_prev_step[s] = (
                snap["q_cmd_prev_step"][s].copy()
                if "q_cmd_prev_step" in snap
                else snap["q_cmd"][s].copy()
            )
            self._qd_cmd[s] = snap["qd_cmd"][s].copy()
            self._qd_cmd_prev_step[s] = (
                snap["qd_cmd_prev_step"][s].copy()
                if "qd_cmd_prev_step" in snap
                else snap["qd_cmd"][s].copy()
            )
            self._qd_explicit[s] = bool(snap.get("qd_explicit", {}).get(s, False))
            self._grip_cmd_frac[s] = float(snap["grip_cmd_frac"][s])
            self._mit_q_buf[s] = snap["mit_q_buf"][s].copy()
            self._mit_qd_buf[s] = snap["mit_qd_buf"][s].copy()
            self._mit_buf_ptr[s] = int(snap["mit_buf_ptr"][s])
            gs = snap["grip_filters"][s]
            gf = GripperDelayFilter(
                GripperDynamicsSpec(
                    deadtime_s=float(gs["deadtime_s"]),
                    max_speed_mps=float(gs["max_speed_mps"]),
                    stroke_m=float(gs["stroke_m"]),
                ),
                dt_s=float(m.opt.timestep),
            )
            gf._pos_m = float(gs["pos_m"])
            gf._queue.clear()
            gf._queue.extend(float(x) for x in gs["queue"])
            self._grip_filters[s] = gf

        self._vel_ff_hold_arms = set(snap.get("vel_ff_hold_arms", ()))
        if hasattr(t, "_active_front_press"):
            t._active_front_press = snap.get("active_front_press")
        if hasattr(t, "_front_edge_pressed") and "front_edge_pressed" in snap:
            t._front_edge_pressed = dict(snap["front_edge_pressed"])
        if hasattr(t, "_last_press_top_fn") and "last_press_top_fn" in snap:
            t._last_press_top_fn = float(snap["last_press_top_fn"])
        if hasattr(t, "_carry_clamped_release") and "carry_clamped_release" in snap:
            t._carry_clamped_release = dict(snap["carry_clamped_release"])
        if hasattr(t, "_negx_slit_peak_force_n") and "negx_slit_peak_force_n" in snap:
            t._negx_slit_peak_force_n = float(snap["negx_slit_peak_force_n"])
        if "task_metrics" in snap:
            for fname, fval in snap["task_metrics"].items():
                if hasattr(t.metrics, fname):
                    setattr(t.metrics, fname, _copy_plain(fval))
        elif hasattr(t.metrics, "camera_flash_peak_n"):
            t.metrics.camera_flash_peak_n = dict(snap.get("camera_flash_peak_n", {}))

        self._peak_ext_force_L = float(snap["peak_ext_force_L"])
        self._peak_ext_force_R = float(snap["peak_ext_force_R"])
        self._peak_brace_force = float(snap["peak_brace_force"])
        self._peak_wrist_torque_nm = float(snap["peak_wrist_torque_nm"])
        self._peak_wrist_j4_j6_torque_nm = float(
            snap.get("peak_wrist_j4_j6_torque_nm", 0.0)
        )
        self._max_tank_tilt_deg = float(snap["max_tank_tilt_deg"])
        self._robot_table_contacts = int(snap["robot_table_contacts"])
        self._robot_conveyor_contacts = int(snap.get("robot_conveyor_contacts", 0))
        self._robot_plc_contacts = int(snap.get("robot_plc_contacts", 0))
        self._robot_self_contacts = int(snap.get("robot_self_contacts", 0))
        self._metal_tank_contacts = int(snap["metal_tank_contacts"])
        self._non_hand_tank_contacts = int(snap["non_hand_tank_contacts"])
        self._neg_y_removed = bool(snap.get("neg_y_removed", False))
        self._init_broken_neg_y = int(snap.get("init_broken_neg_y", 0))
        self._align_phase_active = bool(snap.get("align_phase_active", False))
        self._robot_tank_contacts = int(snap.get("robot_tank_contacts", 0))
        self._align_phase_robot_tank_contacts = int(
            snap.get("align_phase_robot_tank_contacts", 0)
        )
        self._robot_tank_peak_n = float(snap.get("robot_tank_peak_n", 0.0))
        self._camera_all_peak_n = dict(snap.get("camera_all_peak_n", {}))
        self._align_phase_camera_all_peak_n = dict(
            snap.get("align_phase_camera_all_peak_n", {})
        )
        self._min_camera_clearance_mm = float(
            snap.get("min_camera_clearance_mm", float("inf"))
        )
        self._min_camera_clearance_pair = tuple(
            snap.get("min_camera_clearance_pair", ("", ""))
        )
        self._min_wrist_camera_clearance_mm = float(
            snap.get("min_wrist_camera_clearance_mm", float("inf"))
        )
        self._min_wrist_camera_clearance_pair = tuple(
            snap.get("min_wrist_camera_clearance_pair", ("", ""))
        )
        self._max_norm_seam_damage_pos_y = float(
            snap.get("max_norm_seam_damage_pos_y", 0.0)
        )
        self._max_norm_seam_damage_neg_y = float(
            snap.get("max_norm_seam_damage_neg_y", 0.0)
        )
        self._from_chute = bool(snap.get("from_chute", False))
        self._chute_broken_during_slide = int(snap.get("chute_broken_during_slide", 0))
        self._chute_arrival_accepted = bool(snap.get("chute_arrival_accepted", True))
        raw_settled = snap.get("chute_settled_pose_xy_yaw_deg")
        self._chute_settled_pose_xy_yaw_deg = (
            (float(raw_settled[0]), float(raw_settled[1]), float(raw_settled[2]))
            if raw_settled is not None
            else None
        )
        self._chute_slide_duration_s = float(snap.get("chute_slide_duration_s", 0.0))
        self._tank_unsupported_steps = int(snap.get("tank_unsupported_steps", 0))
        self._hard_zone_brace_fn_sum = float(snap.get("hard_zone_brace_fn_sum", 0.0))
        self._soft_zone_brace_fn_sum = float(snap.get("soft_zone_brace_fn_sum", 0.0))
        self._soft_zone_brace_peak_fn_n = float(
            snap.get("soft_zone_brace_peak_fn_n", 0.0)
        )
        self._last_ft_ext = {s: snap["last_ft_ext"][s].copy() for s in _ARM_SIDES}
