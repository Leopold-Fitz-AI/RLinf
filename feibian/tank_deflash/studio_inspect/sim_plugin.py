# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Simulation-side MuJoCo Studio plugin running live CAD clip & fragile-ear fracture physics."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np

_TANK_DEFLASH_DIR = Path(__file__).resolve().parent.parent
if str(_TANK_DEFLASH_DIR) not in sys.path:
    sys.path.insert(0, str(_TANK_DEFLASH_DIR))

from tank_spawn import (  # noqa: E402
    TankSpawnMode,
    TankSpawnSpec,
    WorkbenchSpawnGeometry,
    sample_tank_pose,
)

_LATEST_LAYOUT_PATH = (
    _TANK_DEFLASH_DIR
    / "assets"
    / "latest_gripper_scene"
    / "scene_layout_latest_gripper.json"
)
_LEGACY_LAYOUT_PATH = (
    _TANK_DEFLASH_DIR / "assets" / "scene" / "scene_layout_lpg300.json"
)

ARM_JOINTS = (
    "shoulder_pitch_joint",
    "shoulder_roll_joint",
    "shoulder_yaw_joint",
    "elbow_roll_joint",
    "elbow_yaw_joint",
    "wrist_pitch_joint",
    "wrist_roll_joint",
)
LIFTER_JOINTS = ("lifter_pitch_1_joint", "lifter_pitch_2_joint", "lifter_pitch_3_joint")


class TankClipSimPlugin(plugin.SimPlugin):
    """Runs live directional CAD clip fracture, fragile +X ear tear-off, and interactive demos."""

    # Class-level defaults survive hot reload cleanly
    action: str = "manual"
    thermal_state: str = "warm"
    clip_break_force_n: float = 38.0
    clip_inplane_lock_mult: float = 2.0
    clip_wrong_side_lock_mult: float = 3.6
    ear_neck_break_force_n: float = 11.5
    pull_force_n: float = 68.0
    clip_peel_angle_ref_deg: float = 32.0
    clip_neighbor_shield_mult: float = 1.35
    clip_interior_shield_mult: float = 1.35
    clip_fracture_impulse_ns: float = 0.55
    ear_neck_fracture_impulse_ns: float = 0.10
    ear_slow_speed_mps: float = 0.14
    ear_fast_speed_mps: float = 0.34
    ear_slow_neck_mult: float = 0.62
    ear_fast_neck_mult: float = 3.00
    pos_y_seam_scale: float = 0.58
    pos_y_relief_weak_mult: float = 0.82
    outer_shell_bending_mult: float = 4.2
    outer_shell_stiffness_mult: float = 2.0
    parison_tail_bending_mult: float = 2.2
    parison_tail_stiffness_mult: float = 1.25
    interior_strength_mult: float = 2.5
    damage_heal_rate_n: float = 8.0

    _initialized: bool = False
    _model_id: int = -1
    _step_counter: int = 0
    _action_t0: float = 0.0
    _last_fracture_time: float = 0.0
    _last_tel_time: float = -1.0
    _layout: dict | None = None
    _tank_body: int = -1
    _tank_qadr: int = 0
    _tank_dofadr: int = 0
    _tank_xml_pos0: np.ndarray | None = None
    _tank_xml_quat0: np.ndarray | None = None
    _tank_pos0: np.ndarray | None = None
    _tank_quat0: np.ndarray | None = None
    _spawn_geometry: WorkbenchSpawnGeometry | None = None
    _spawn_rng: np.random.Generator | None = None
    _flex_qadrs: dict | None = None
    _ear_qadrs: list | None = None
    _clip_boss_infos: list | None = None
    _bolster_infos: list | None = None
    _base_flex_stiffness: np.ndarray | None = None
    _base_flex_bending: np.ndarray | None = None
    _seam_eqs: dict | None = None
    _seam_cols: dict | None = None
    _seam_zones: dict | None = None
    _flex_body_ids: dict | None = None
    _clip_meta: dict | None = None
    _clip_order: list | None = None
    _ear_seam_eqs: list | None = None
    _ear_neck_eqs: list | None = None
    _ear_body_ids: list | None = None
    _ear_dofadrs: list | None = None
    _ear_lip_vids: list | None = None
    _ear_nu: int = 0
    _ear_nv: int = 0
    _eq_break_force: np.ndarray | None = None
    _eq_break_stretch: np.ndarray | None = None
    _eq_fracture_impulse: np.ndarray | None = None
    _seam_damage: np.ndarray | None = None
    _seam_ref_in_tank: list | None = None
    _clip_break_times: dict | None = None
    _clip_live_state: dict | None = None
    _ear_premature_break: bool = False
    _ear_pull_speed_mps: float = 0.0
    _ear_neck_eff_n: float = 13.0
    _robot_park_ctrl: np.ndarray | None = None

    @staticmethod
    def _resolve_layout_path(model: mujoco.MjModel) -> Path:
        has_latest_gripper = (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "L_lg_base_rails_vis")
            >= 0
        )
        if has_latest_gripper and _LATEST_LAYOUT_PATH.exists():
            return _LATEST_LAYOUT_PATH
        if _LEGACY_LAYOUT_PATH.exists():
            return _LEGACY_LAYOUT_PATH
        return _LATEST_LAYOUT_PATH

    def _init_from_model(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """One-time model inspection + zoned flex elasticity (idempotent across resets & hot reloads)."""
        if self._model_id != id(model) or not self._initialized:
            layout_path = self._resolve_layout_path(model)
            self._layout = json.loads(layout_path.read_text(encoding="utf-8"))
            self._tank_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tank")
            tank_jid = int(model.body_jntadr[self._tank_body])
            self._tank_qadr = int(model.jnt_qposadr[tank_jid])
            self._tank_dofadr = int(model.jnt_dofadr[tank_jid])

            d_ref = mujoco.MjData(model)
            mujoco.mj_forward(model, d_ref)
            self._tank_xml_pos0 = d_ref.xpos[self._tank_body].copy()
            self._tank_xml_quat0 = d_ref.xquat[self._tank_body].copy()
            self._spawn_geometry = WorkbenchSpawnGeometry.from_model_and_layout(
                model, self._layout, self._tank_xml_pos0, self._tank_xml_quat0
            )
            if self._spawn_rng is None:
                self._spawn_rng = np.random.default_rng(0)

            # Cache pristine unscaled XML flex arrays per MjModel instance so neither resets nor
            # Studio hot reloads can ever compound-scale model.flex_stiffness / model.flex_bending!
            cache = getattr(sys.modules["mujoco"], "_tank_clip_raw_flex_cache", None)
            if cache is None:
                cache = {}
                setattr(sys.modules["mujoco"], "_tank_clip_raw_flex_cache", cache)
            if id(model) not in cache:
                cache[id(model)] = (
                    model.flex_stiffness.copy(),
                    model.flex_bending.copy(),
                )
            raw_stiff, raw_bend = cache[id(model)]

            self._seam_eqs = {}
            self._seam_cols = {}
            self._seam_zones = {}
            self._flex_body_ids = {}
            self._flex_qadrs = {}
            self._clip_meta = {}
            self._clip_boss_infos = []
            self._bolster_infos = []
            self._clip_order = []
            self._ear_seam_eqs = []
            self._ear_neck_eqs = []
            self._ear_body_ids = []
            self._ear_qadrs = []
            self._ear_dofadrs = []
            self._ear_lip_vids = []
            self._ear_nu = 0
            self._ear_nv = 0
            clip_name_to_eq: dict[str, int] = {}
            zoned_specs: list[tuple[int, int, int, list[str]]] = []

            for side_name, fmeta in self._layout["flex_sides"].items():
                fname = fmeta["name"]
                fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, fname)
                zoned_specs.append(
                    (fid, int(fmeta["nu"]), int(fmeta["nv"]), list(fmeta.get("row_zones", [])))
                )
                cnt = int(model.flex_vertnum[fid])
                self._flex_body_ids[side_name] = [
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{fname}_{v}")
                    for v in range(cnt)
                ]
                self._flex_qadrs[side_name] = [
                    int(model.jnt_qposadr[model.body_jntadr[b]])
                    for b in self._flex_body_ids[side_name]
                ]
                for bol in fmeta.get("bolsters", []):
                    bol_bid = mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_BODY, str(bol["body_name"])
                    )
                    if bol_bid >= 0:
                        self._bolster_infos.append(
                            {
                                "qadr": int(model.jnt_qposadr[model.body_jntadr[bol_bid]]),
                                "pos_in_tank": np.asarray(
                                    bol["pos_in_tank"], dtype=np.float64
                                ),
                            }
                        )
                eqs = [
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, en)
                    for en in fmeta["seam_eq_names"]
                ]
                self._seam_eqs[side_name] = eqs
                self._seam_cols[side_name] = [
                    int(c) for c in fmeta.get("seam_col_indices", list(range(len(eqs))))
                ]
                self._seam_zones[side_name] = list(
                    fmeta.get("seam_zones", [""] * len(eqs))
                )
                for c in fmeta.get("clips", []):
                    eid = mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_EQUALITY, str(c["eq_name"])
                    )
                    if eid < 0:
                        continue
                    cname = str(c["name"])
                    clip_name_to_eq[cname] = eid
                    fn = np.asarray(
                        c.get("flange_normal_in_tank", [0.0, 0.0, 1.0]), dtype=np.float64
                    )
                    fn /= max(float(np.linalg.norm(fn)), 1e-9)
                    self._clip_meta[eid] = {
                        "name": cname,
                        "side": side_name,
                        "zone": str(c.get("zone", "")),
                        "flange_normal_local": fn,
                        "paired_clip_name": c.get("paired_clip_name"),
                        "paired_clip_eq_id": None,
                    }
                    self._clip_order.append(eid)
                    boss_name = c.get("boss_body_name")
                    if boss_name:
                        boss_bid = mujoco.mj_name2id(
                            model, mujoco.mjtObj.mjOBJ_BODY, str(boss_name)
                        )
                        if boss_bid >= 0:
                            self._clip_boss_infos.append(
                                {
                                    "boss_qadr": int(
                                        model.jnt_qposadr[model.body_jntadr[boss_bid]]
                                    ),
                                    "boss_pos_in_tank": np.asarray(
                                        c["boss_pos_in_tank"], dtype=np.float64
                                    ),
                                }
                            )

                if side_name == "neg_y" and fmeta.get("sub_flex_ear"):
                    em = fmeta["sub_flex_ear"]
                    efid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, str(em["name"]))
                    if efid >= 0:
                        ecnt = int(model.flex_vertnum[efid])
                        self._ear_nu = int(em["nu"])
                        self._ear_nv = int(em["nv"])
                        zoned_specs.append(
                            (efid, self._ear_nu, self._ear_nv, list(em.get("row_zones", [])))
                        )
                        self._ear_body_ids = [
                            mujoco.mj_name2id(
                                model, mujoco.mjtObj.mjOBJ_BODY, f"{em['name']}_{v}"
                            )
                            for v in range(ecnt)
                        ]
                        self._ear_qadrs = [
                            int(model.jnt_qposadr[model.body_jntadr[b]])
                            for b in self._ear_body_ids
                        ]
                        self._ear_dofadrs = [
                            int(model.jnt_dofadr[model.body_jntadr[b]])
                            for b in self._ear_body_ids
                        ]
                        self._ear_lip_vids = list(em.get("lip_vertex_indices", []))
                        self._ear_seam_eqs = [
                            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, en)
                            for en in em["seam_eq_names"]
                        ]
                        self._ear_neck_eqs = [
                            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, nn)
                            for nn in em["neck_eq_names"]
                        ]

            for cinfo in self._clip_meta.values():
                pname = cinfo.get("paired_clip_name")
                if pname and pname in clip_name_to_eq:
                    cinfo["paired_clip_eq_id"] = clip_name_to_eq[pname]

            # Build spatially-zoned semi-rigid base elasticity strictly from pristine raw_stiff/raw_bend!
            stiff = raw_stiff.copy()
            bend = raw_bend.copy()

            def _row_mult(row: int, nv: int, rzones: list[str]) -> tuple[float, float]:
                rz = rzones[row] if row < len(rzones) else ""
                if rz in ("seam", "hinge") or row <= 1:
                    return 1.0, 1.0
                if rz == "parison_tail" or (nv >= 7 and row == nv - 1):
                    return self.parison_tail_stiffness_mult, self.parison_tail_bending_mult
                return self.outer_shell_stiffness_mult, self.outer_shell_bending_mult

            for fid, nu, nv, rzones in zoned_specs:
                eadr = int(model.flex_elemadr[fid])
                enum = int(model.flex_elemnum[fid])
                for loc_e in range(enum):
                    e = eadr + loc_e
                    v_ids = model.flex_elem[3 * e : 3 * e + 3]
                    rows = [int(v) // nu for v in v_ids]
                    sm = 1.0 if min(rows) == 0 else float(np.mean([_row_mult(r, nv, rzones)[0] for r in rows]))
                    stiff[21 * e : 21 * (e + 1)] *= sm
                dadr = int(model.flex_edgeadr[fid])
                dnum = int(model.flex_edgenum[fid])
                for loc_d in range(dnum):
                    ed = dadr + loc_d
                    v0, v1 = int(model.flex_edge[ed, 0]), int(model.flex_edge[ed, 1])
                    r0, r1 = v0 // nu, v1 // nu
                    if min(r0, r1) == 0 or max(r0, r1) <= 1:
                        bm = 1.0
                    elif min(r0, r1) == 1 and max(r0, r1) >= 2:
                        bm = 2.5
                    else:
                        bm = 0.5 * (_row_mult(r0, nv, rzones)[1] + _row_mult(r1, nv, rzones)[1])
                    bend[17 * ed : 17 * (ed + 1)] *= bm

            self._base_flex_stiffness = stiff
            self._base_flex_bending = bend
            self._model_id = id(model)
            self._initialized = True

        self._reset_sim_state(model, data)

    def _reset_sim_state(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """Idempotently park robot, clear all external forces, and reset tank/flash/clip states."""
        data.xfrc_applied[:] = 0.0
        # Park Cruzr S2 arms back and up so the entire tank + flash + clips are 100% unobstructed
        ctrl = np.zeros(model.nu, dtype=np.float64)
        park_targets = {
            "base_x_joint": -0.20,
            "base_y_joint": 0.0,
            "base_yaw_joint": 0.0,
            "waist_yaw_joint": 0.0,
            "lifter_pitch_1_joint": -0.25,
            "lifter_pitch_2_joint": 0.20,
            "lifter_pitch_3_joint": 0.05,
            "L_shoulder_pitch_joint": 0.35,
            "L_shoulder_roll_joint": -0.65,
            "L_shoulder_yaw_joint": 0.45,
            "L_elbow_roll_joint": -1.55,
            "L_elbow_yaw_joint": -1.20,
            "L_wrist_pitch_joint": -0.60,
            "L_wrist_roll_joint": 0.0,
            "R_shoulder_pitch_joint": -0.35,
            "R_shoulder_roll_joint": -0.65,
            "R_shoulder_yaw_joint": -0.45,
            "R_elbow_roll_joint": -1.55,
            "R_elbow_yaw_joint": 1.20,
            "R_wrist_pitch_joint": -0.60,
            "R_wrist_roll_joint": 0.0,
        }
        for jname, val in park_targets.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                qadr = int(model.jnt_qposadr[jid])
                lo, hi = model.jnt_range[jid]
                clamped = float(np.clip(val, lo, hi)) if hi > lo else val
                data.qpos[qadr] = clamped
                aname = jname.replace("_joint", "_act") if jname.endswith("_joint") else f"{jname}_act"
                aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{jname}_act")
                if aid < 0:
                    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
                if aid >= 0:
                    ctrl[aid] = clamped
        self._robot_park_ctrl = ctrl
        data.ctrl[:] = ctrl
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

        self._tank_pos0 = data.xpos[self._tank_body].copy()
        self._tank_quat0 = data.xquat[self._tank_body].copy()
        self._last_fracture_time = float(data.time)
        self._last_tel_time = -1.0
        self._seam_ref_in_tank = [
            self._offset_in_tank(model, data, eq) for eq in range(model.neq)
        ]
        self._reset_fracture_state(model, data)

    def _reset_fracture_state(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self._eq_break_force = np.full(model.neq, np.inf, dtype=np.float64)
        self._eq_break_stretch = np.full(model.neq, np.inf, dtype=np.float64)
        self._eq_fracture_impulse = np.full(model.neq, np.inf, dtype=np.float64)
        self._seam_damage = np.zeros(model.neq, dtype=np.float64)
        self._clip_break_times = {}
        self._clip_live_state = {
            eid: (0.0, self.clip_break_force_n, 0.0, False) for eid in self._clip_order
        }
        self._ear_premature_break = False
        self._ear_pull_speed_mps = 0.0
        self._ear_neck_eff_n = self.ear_neck_break_force_n
        self._apply_physics_params(model)
        for eq in (
            self._seam_eqs["neg_y"]
            + self._seam_eqs["pos_y"]
            + self._ear_seam_eqs
            + self._ear_neck_eqs
        ):
            data.eq_active[eq] = 1

    def _apply_physics_params(self, model: mujoco.MjModel) -> None:
        if self._base_flex_stiffness is None:
            return
        is_cooled = self.thermal_state == "cooled"
        if is_cooled:
            model.flex_stiffness[:] = self._base_flex_stiffness * 1.35
            model.flex_bending[:] = self._base_flex_bending * 1.18
            node_f, imp_thr = 25.0, 0.38
        else:
            model.flex_stiffness[:] = self._base_flex_stiffness
            model.flex_bending[:] = self._base_flex_bending
            node_f, imp_thr = 17.25, 0.45

        for eq in self._seam_eqs["neg_y"]:
            if eq in self._clip_meta:
                self._eq_break_force[eq] = float(self.clip_break_force_n)
                self._eq_break_stretch[eq] = 0.045
                self._eq_fracture_impulse[eq] = float(self.clip_fracture_impulse_ns)
            else:
                self._eq_break_force[eq] = node_f
                self._eq_break_stretch[eq] = 0.14
                self._eq_fracture_impulse[eq] = imp_thr

        pzones = self._seam_zones.get("pos_y", [])
        for idx, eq in enumerate(self._seam_eqs["pos_y"]):
            zm = (
                self.pos_y_relief_weak_mult
                if (idx < len(pzones) and pzones[idx] == "pos_y_relief_weak")
                else 1.0
            )
            self._eq_break_force[eq] = node_f * self.pos_y_seam_scale * zm
            self._eq_break_stretch[eq] = 0.14
            self._eq_fracture_impulse[eq] = imp_thr * self.pos_y_seam_scale * zm

        for eq in self._ear_seam_eqs:
            self._eq_break_force[eq] = node_f
            self._eq_break_stretch[eq] = 0.14
            self._eq_fracture_impulse[eq] = imp_thr

        for eq in self._ear_neck_eqs:
            self._eq_break_force[eq] = float(self.ear_neck_break_force_n)
            self._eq_break_stretch[eq] = 0.025
            self._eq_fracture_impulse[eq] = float(self.ear_neck_fracture_impulse_ns)

    @staticmethod
    def _offset_in_tank(model: mujoco.MjModel, data: mujoco.MjData, eq_id: int) -> np.ndarray:
        b1 = int(model.eq_obj1id[eq_id])
        b2 = int(model.eq_obj2id[eq_id])
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, data.xquat[b2])
        return rot.reshape(3, 3).T @ (data.xpos[b1] - data.xpos[b2])

    @staticmethod
    def _seam_force_vectors(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        fvecs = np.zeros((model.neq, 3), dtype=np.float64)
        nefc = int(data.nefc)
        if nefc == 0:
            return fvecs
        eq_type = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        etypes = data.efc_type[:nefc]
        eids = data.efc_id[:nefc]
        eforce = data.efc_force[:nefc]
        counts = np.zeros(model.neq, dtype=np.int32)
        for ci in range(nefc):
            if etypes[ci] != eq_type:
                continue
            eid = int(eids[ci])
            ax = int(counts[eid])
            if ax < 3:
                fvecs[eid, ax] = float(eforce[ci])
            counts[eid] = ax + 1
        return fvecs

    def _brace_tank(self, data: mujoco.MjData, compliant: bool = False) -> None:
        """ZOH-stable human-hand tank stabilization (unconditionally stable up to dt_tick = 40 ms).

        Tank mass is 6.2 kg and min inertia I_yy = 0.180 kg*m^2. Gains satisfy
        kd_rot * 0.04 / I_yy = 0.84 < 1.0 so multi-step StepControl ticks never oscillate.
        """
        b = self._tank_body
        dp = self._tank_pos0 - data.xpos[b]
        v = data.qvel[self._tank_dofadr : self._tank_dofadr + 3]
        w = data.qvel[self._tank_dofadr + 3 : self._tank_dofadr + 6]
        q_cur = data.xquat[b]
        q_err = np.zeros(4)
        mujoco.mju_mulQuat(
            q_err,
            self._tank_quat0,
            np.array([q_cur[0], -q_cur[1], -q_cur[2], -q_cur[3]]),
        )
        rot_err = 2.0 * q_err[1:4] * (1.0 if q_err[0] >= 0 else -1.0)
        if compliant:
            # Loose single-hand hold for wrong-side pull demo: lets tank slide ~8-11 cm smoothly
            f_xy = np.clip(360.0 * dp[:2] - 55.0 * v[:2], -140.0, 140.0)
            f_z = float(np.clip(160.0 * dp[2] - 25.0 * v[2] - 10.0, -55.0, 20.0))
            tau = np.clip(36.0 * rot_err - 3.6 * w, -28.0, 28.0)
        else:
            # Firm two-hand press onto worktable: ZOH-stable up to 40 ms & handles Cooled 96 N peels
            f_xy = np.clip(480.0 * dp[:2] - 68.0 * v[:2], -220.0, 220.0)
            f_z = float(np.clip(180.0 * dp[2] - 28.0 * v[2] - 18.0, -140.0, 20.0))
            tau = np.clip(52.0 * rot_err - 4.0 * w, -85.0, 85.0)
        data.xfrc_applied[b, 0] = f_xy[0]
        data.xfrc_applied[b, 1] = f_xy[1]
        data.xfrc_applied[b, 2] = f_z
        data.xfrc_applied[b, 3:6] = tau

    @staticmethod
    def _hover_piece(
        data: mujoco.MjData,
        lift_bids: list[int],
        target_pos: np.ndarray,
        mass_kg: float,
    ) -> None:
        """ZOH-stable centroid-damped hover holding a detached flash piece clear of the tank."""
        if not lift_bids:
            return
        pts = np.array([data.xpos[b] for b in lift_bids], dtype=np.float64)
        vels = np.array([data.cvel[b, 3:6] for b in lift_bids], dtype=np.float64)
        c_pos = np.mean(pts, axis=0)
        c_vel = np.mean(vels, axis=0)
        err = target_pos - c_pos
        kp_xy = 16.0 * mass_kg
        kd_xy = 7.0 * mass_kg
        kp_z = 28.0 * mass_kg
        kd_z = 8.5 * mass_kg
        f_tot = np.array(
            [
                np.clip(kp_xy * err[0] - kd_xy * c_vel[0], -16.0 * mass_kg, 16.0 * mass_kg),
                np.clip(kp_xy * err[1] - kd_xy * c_vel[1], -16.0 * mass_kg, 16.0 * mass_kg),
                np.clip(
                    kp_z * err[2] - kd_z * c_vel[2] + 9.81 * mass_kg,
                    -10.0 * mass_kg,
                    24.0 * mass_kg,
                ),
            ],
            dtype=np.float64,
        )
        n = len(lift_bids)
        per_f = f_tot / n
        # Gentle Z-leveling across lift points (stable for ~8 g vertices up to dt_tick = 40 ms)
        k_lv_p = 1.4 * (mass_kg / n)
        k_lv_d = 0.28 * (mass_kg / n)
        for i, b in enumerate(lift_bids):
            dz_rel = float(c_pos[2] - pts[i, 2])
            vz_rel = float(vels[i, 2] - c_vel[2])
            f_b = per_f.copy()
            f_b[2] += float(np.clip(k_lv_p * dz_rel - k_lv_d * vz_rel, -1.2, 1.2))
            data.xfrc_applied[b, :3] += f_b

    @staticmethod
    def _apply_cluster_pull(
        data: mujoco.MjData,
        pbids: list[int],
        weights: list[float],
        force_vec: np.ndarray,
        damp_total: float = 1.2,
    ) -> None:
        """Apply bounded pull force with ZOH-safe cluster-average damping (zero Nyquist buzz)."""
        if not pbids:
            return
        v_avg = np.mean([data.cvel[b, 3:6] for b in pbids], axis=0)
        f_net = force_vec - damp_total * v_avg
        for w, b in zip(weights, pbids):
            data.xfrc_applied[b, :3] += w * f_net

    @messages.handler
    def on_post_model(self, event: messages.PostModelEvent) -> None:
        self._init_from_model(event.model, event.data)
        self._publish_telemetry(event.data)

    @messages.handler
    def on_reset(self, event: messages.ResetEvent) -> None:
        del event
        if self.handle.model is not None and self.handle.data is not None:
            self.action = "manual"
            self._init_from_model(self.handle.model, self.handle.data)
            self._publish_telemetry(self.handle.data)

    @messages.handler
    def on_physics_params(self, snap: user_messages.PhysicsParamsSnapshot) -> None:
        self.thermal_state = snap.thermal_state
        self.clip_break_force_n = float(snap.clip_break_force_n)
        self.clip_inplane_lock_mult = float(snap.clip_inplane_lock_mult)
        self.clip_wrong_side_lock_mult = float(snap.clip_wrong_side_lock_mult)
        self.ear_neck_break_force_n = float(snap.ear_neck_break_force_n)
        self.pull_force_n = float(snap.pull_force_n)
        if self._initialized and self.handle.model is not None:
            self._apply_physics_params(self.handle.model)

    def _set_tank_and_flex_pose(
        self, model: mujoco.MjModel, data: mujoco.MjData, pos: np.ndarray, quat: np.ndarray
    ) -> None:
        pos = np.asarray(pos, dtype=np.float64)
        quat = np.asarray(quat, dtype=np.float64)
        data.qpos[self._tank_qadr : self._tank_qadr + 3] = pos
        data.qpos[self._tank_qadr + 3 : self._tank_qadr + 7] = quat

        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)
        R = rot.reshape(3, 3)

        rot0 = np.zeros(9)
        mujoco.mju_quat2Mat(rot0, self._tank_xml_quat0)
        R0 = rot0.reshape(3, 3)
        for side_name, fmeta in self._layout["flex_sides"].items():
            v_local = np.asarray(fmeta["vertices_in_tank"], dtype=np.float64)
            for vid, qadr in enumerate(self._flex_qadrs[side_name]):
                p0_w = self._tank_xml_pos0 + R0 @ v_local[vid]
                p_w = pos + R @ v_local[vid]
                data.qpos[qadr : qadr + 3] = p_w - p0_w
            if side_name == "neg_y" and fmeta.get("sub_flex_ear") and self._ear_qadrs:
                ev_local = np.asarray(
                    fmeta["sub_flex_ear"]["vertices_in_tank"], dtype=np.float64
                )
                for vid, qadr in enumerate(self._ear_qadrs):
                    p0_w = self._tank_xml_pos0 + R0 @ ev_local[vid]
                    p_w = pos + R @ ev_local[vid]
                    data.qpos[qadr : qadr + 3] = p_w - p0_w
        for cinfo in self._clip_boss_infos:
            qadr = cinfo["boss_qadr"]
            if qadr >= 0:
                data.qpos[qadr : qadr + 3] = pos + R @ cinfo["boss_pos_in_tank"]
                data.qpos[qadr + 3 : qadr + 7] = quat
        for binfo in self._bolster_infos:
            qadr = binfo["qadr"]
            if qadr >= 0:
                data.qpos[qadr : qadr + 3] = pos + R @ binfo["pos_in_tank"]
                data.qpos[qadr + 3 : qadr + 7] = quat
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

    @messages.handler
    def on_action_command(self, event: user_messages.ActionCommandEvent) -> None:
        model, data = self.handle.model, self.handle.data
        if model is None or data is None:
            return
        if not self._initialized or self._model_id != id(model):
            self._init_from_model(model, data)
        if event.action == "reset":
            mujoco.mj_resetData(model, data)
            self.action = "manual"
            self._reset_sim_state(model, data)
            self._publish_telemetry(data)
            return
        if event.action == "randomize_tank":
            mujoco.mj_resetData(model, data)
            self.action = "manual"
            self._reset_sim_state(model, data)
            if self._spawn_geometry is not None and self._spawn_rng is not None:
                sp = sample_tank_pose(
                    self._spawn_geometry,
                    TankSpawnSpec(mode=TankSpawnMode.TABLE_RANDOM),
                    self._spawn_rng,
                )
                self._set_tank_and_flex_pose(model, data, sp.pos, sp.quat)
                self._tank_pos0 = data.xpos[self._tank_body].copy()
                self._tank_quat0 = data.xquat[self._tank_body].copy()
                self._seam_ref_in_tank = [
                    self._offset_in_tank(model, data, eq) for eq in range(model.neq)
                ]
                self._reset_fracture_state(model, data)
            self._publish_telemetry(data)
            return
        if event.action == "manual":
            # Explicitly zero all demo external forces so Manual / Stop leaves zero phantom load!
            data.xfrc_applied[:] = 0.0
            self.action = "manual"
            self._publish_telemetry(data)
            return
        # Auto-reset cleanly before starting a fresh scripted peel demo
        mujoco.mj_resetData(model, data)
        self._reset_sim_state(model, data)
        self.action = event.action
        self._action_t0 = float(data.time)
        self._last_fracture_time = float(data.time)
        self._publish_telemetry(data)

    @messages.handler
    def on_pre_step(self, event: messages.PreStepEvent) -> None:
        model, data = event.model, event.data
        if not self._initialized:
            self._init_from_model(model, data)
        if self._robot_park_ctrl is not None:
            data.ctrl[:] = self._robot_park_ctrl
        if self.action == "manual":
            return

        data.xfrc_applied[:] = 0.0
        elapsed = max(0.0, float(data.time) - self._action_t0)
        ramp = min(1.0, elapsed / 0.45)
        R_tank = data.xmat[self._tank_body].reshape(3, 3)
        R0 = np.zeros(9)
        mujoco.mju_quat2Mat(R0, self._tank_quat0)
        R_tank0 = R0.reshape(3, 3)

        if self.action == "lock_nx":
            # Matches vid2 0:04-0:12: compliant human-hand hold lets tank shift ~8-11 cm under
            # full 75 N 45-deg pull on -X arm while sequential-locked clips (>135 N) NEVER pop!
            self._brace_tank(data, compliant=True)
            nu = int(self._layout["flex_sides"]["neg_y"]["nu"])
            nv = int(self._layout["flex_sides"]["neg_y"]["nv"])
            pull_dir = R_tank @ np.array([-0.72, 0.0, 0.69])
            pull_dir /= np.linalg.norm(pull_dir)
            pbids = [self._flex_body_ids["neg_y"][(nv - 2) * nu + c] for c in (6, 7, 8, 9)]
            f_pull = 75.0 * ramp
            self._apply_cluster_pull(
                data, pbids, [1.0 / len(pbids)] * len(pbids), f_pull * pull_dir, damp_total=0.8
            )

        elif self.action == "peel_negy":
            # Full sequential +X->-X peel (vid2 0:15-0:30): briskly flips +X ear intact first,
            # sweeps front clip -> -X double clips -> -X spear, then hovers intact piece clear of tank!
            self._brace_tank(data)
            eq_list = self._seam_eqs["neg_y"]
            nu = int(self._layout["flex_sides"]["neg_y"]["nu"])
            nv = int(self._layout["flex_sides"]["neg_y"]["nv"])
            active_e = [i for i, eq in enumerate(self._ear_seam_eqs) if data.eq_active[eq] > 0.5]
            active_m = [i for i, eq in enumerate(eq_list) if data.eq_active[eq] > 0.5]

            if active_e:
                # Phase 1: brisk flip of +X ear + adjacent -Y corner keeps ear neck 0/3 intact
                brisk_ramp = min(1.0, elapsed / 0.14)
                pull_dir = R_tank @ np.array([0.22, -0.32, 0.92])
                pull_dir /= np.linalg.norm(pull_dir)
                ear_pbids = [
                    self._ear_body_ids[(self._ear_nv - 1) * self._ear_nu + c]
                    for c in (self._ear_nu - 3, self._ear_nu - 2, self._ear_nu - 1)
                ]
                corner_pbids = [
                    self._flex_body_ids["neg_y"][(nv - 2) * nu + c] for c in (nu - 2, nu - 1)
                ]
                ear_f = (46.0 if self.thermal_state != "cooled" else 78.0) * brisk_ramp
                self._apply_cluster_pull(
                    data, ear_pbids, [1.0 / len(ear_pbids)] * len(ear_pbids), ear_f * pull_dir, damp_total=0.6
                )
                self._apply_cluster_pull(
                    data,
                    corner_pbids,
                    [0.5, 0.5],
                    ((0.55 if self.thermal_state != "cooled" else 0.35) * ear_f) * pull_dir,
                    damp_total=0.8,
                )
            elif active_m:
                # Phase 2: sweep along active -Y seam from +X around front clip to -X double clips
                cur_i = active_m[-1]
                cols = sorted({max(0, cur_i - 1), cur_i, min(nu - 1, cur_i + 1)})
                pbids = [self._flex_body_ids["neg_y"][(nv - 2) * nu + c] for c in cols]
                p_s = data.xpos[self._flex_body_ids["neg_y"][cur_i]]
                p_l = data.xpos[self._flex_body_ids["neg_y"][(nv - 2) * nu + cur_i]]
                ov = p_l - p_s
                ov[2] = 0.0
                ov /= max(float(np.linalg.norm(ov)), 1e-6)
                peel_dir = 0.45 * ov + 0.89 * np.array([0.0, 0.0, 1.0])
                f_pull = self.pull_force_n * ramp
                is_clip_col = eq_list[cur_i] in self._clip_meta
                weights = [
                    (0.72 if c_idx == cur_i else 0.28 / max(1, len(cols) - 1))
                    if (is_clip_col and len(cols) > 1)
                    else (1.0 / len(cols))
                    for c_idx in cols
                ]
                self._apply_cluster_pull(data, pbids, weights, f_pull * peel_dir, damp_total=1.5)
                # Support already-peeled +X ear lightly against gravity so it doesn't drag the neck
                ear_lip = [self._ear_body_ids[(self._ear_nv - 1) * self._ear_nu + c] for c in (1, 4, 7)]
                for eb in ear_lip:
                    data.xfrc_applied[eb, 2] += 0.65
            else:
                # Phase 3: hover entire detached U-flash + intact ear cleanly ABOVE & CLEAR of tank
                lift_bids = [
                    self._flex_body_ids["neg_y"][(nv - 2) * nu + c]
                    for c in range(0, nu, 3)
                ]
                target = self._tank_pos0 + R_tank0 @ np.array([-0.04, -0.58, 0.50])
                self._hover_piece(data, lift_bids, target, mass_kg=1.63)
                ear_lip = [self._ear_body_ids[(self._ear_nv - 1) * self._ear_nu + c] for c in (0, 3, 6)]
                ear_tgt = self._tank_pos0 + R_tank0 @ np.array([0.30, -0.44, 0.48])
                self._hover_piece(data, ear_lip, ear_tgt, mass_kg=0.17)

        elif self.action in ("break_ear", "break_ear_slow"):
            # Matches vid1 7.5s: slow pull on +X ear snaps thin neck (3/3 [PREMATURE SNAP!]),
            # then tears the severed small ear completely off the tank (8/8) and holds it clear,
            # leaving the entire -Y main flash (0/25) & all 3 clips still stuck on the tank!
            self._brace_tank(data)
            neck_intact = any(data.eq_active[eq] > 0.5 for eq in self._ear_neck_eqs)
            active_e = [i for i, eq in enumerate(self._ear_seam_eqs) if data.eq_active[eq] > 0.5]
            if neck_intact:
                # Stage 1: gradual slow pull in +Y/+X/+Z (direct tension across the y=-0.383 neck slit,
                # keeping v < 0.12 m/s so viscoelastic neck threshold softens to 7.1 N and snaps 3/3!)
                slow_ramp = min(1.0, elapsed / 1.35)
                pull_dir = R_tank @ np.array([0.60, 0.55, 0.58])
                pull_dir /= np.linalg.norm(pull_dir)
                pbids = [self._ear_body_ids[(self._ear_nv - 1) * self._ear_nu + c] for c in (0, 1, 2)]
                f_mag = (52.0 if self.thermal_state != "cooled" else 76.0) * slow_ramp
                self._apply_cluster_pull(
                    data, pbids, [1.0 / len(pbids)] * len(pbids), f_mag * pull_dir, damp_total=1.2
                )
            elif active_e:
                # Stage 2: neck has snapped — peel from outer free tip (active_e[-1] -> 0) upward & outward
                # so all 8/8 ear seam nodes cleanly detach from the tank!
                cur_c = active_e[-1]
                cols = sorted({max(0, cur_c - 1), cur_c})
                pbids = [self._ear_body_ids[(self._ear_nv - 1) * self._ear_nu + c] for c in cols]
                pull_dir = R_tank @ np.array([0.32, -0.15, 0.93])
                pull_dir /= np.linalg.norm(pull_dir)
                f_mag = 54.0 if self.thermal_state != "cooled" else 82.0
                self._apply_cluster_pull(
                    data, pbids, [1.0 / len(pbids)] * len(pbids), f_mag * pull_dir, damp_total=0.8
                )
            else:
                # Stage 3: severed +X ear completely detached — hover clearly over bright front table
                ear_lip = [self._ear_body_ids[(self._ear_nv - 1) * self._ear_nu + c] for c in (0, 3, 6)]
                ear_tgt = self._tank_pos0 + R_tank0 @ np.array([0.68, -0.22, 0.34])
                self._hover_piece(data, ear_lip, ear_tgt, mass_kg=0.17)

        elif self.action == "peel_ear_fast":
            # Matches vid1 ("除非我非常快"): brisk continuous flip from +X ear keeps neck 0/3 INTACT,
            # peels +X ear (8/8) AND carries smoothly into -Y front corner + front clip (~10/25),
            # then holds the intact joined ear + front apron clearly raised while +Y stays 0/21!
            self._brace_tank(data)
            nu = int(self._layout["flex_sides"]["neg_y"]["nu"])
            nv = int(self._layout["flex_sides"]["neg_y"]["nv"])
            active_e = [i for i, eq in enumerate(self._ear_seam_eqs) if data.eq_active[eq] > 0.5]
            eq_list = self._seam_eqs["neg_y"]
            active_m = [i for i, eq in enumerate(eq_list) if data.eq_active[eq] > 0.5]
            ear_lip = [self._ear_body_ids[(self._ear_nv - 1) * self._ear_nu + c] for c in (1, 4, 7)]
            fast_ramp = min(1.0, elapsed / 0.14)

            if active_e:
                # Stage 1: brisk ramped flip (no velocity step impulse -> zero collateral shock to +Y!)
                pull_dir = R_tank @ np.array([0.22, -0.32, 0.92])
                pull_dir /= np.linalg.norm(pull_dir)
                ear_pbids = [
                    self._ear_body_ids[(self._ear_nv - 1) * self._ear_nu + c]
                    for c in (self._ear_nu - 3, self._ear_nu - 2, self._ear_nu - 1)
                ]
                main_pbids = [self._flex_body_ids["neg_y"][(nv - 2) * nu + c] for c in (nu - 2, nu - 1)]
                ear_f = (46.0 if self.thermal_state != "cooled" else 78.0) * fast_ramp
                self._apply_cluster_pull(
                    data, ear_pbids, [1.0 / len(ear_pbids)] * len(ear_pbids), ear_f * pull_dir, damp_total=0.6
                )
                self._apply_cluster_pull(
                    data,
                    main_pbids,
                    [0.5, 0.5],
                    ((0.55 if self.thermal_state != "cooled" else 0.35) * ear_f) * pull_dir,
                    damp_total=0.8,
                )
            elif active_m and active_m[-1] >= 16:
                # Stage 2: carry seamlessly into -Y +X wing & front clip (cols 24 -> 16) with ear intact
                cur_i = active_m[-1]
                cols = sorted({max(0, cur_i - 1), cur_i, min(nu - 1, cur_i + 1)})
                pbids = [self._flex_body_ids["neg_y"][(nv - 2) * nu + c] for c in cols]
                p_s = data.xpos[self._flex_body_ids["neg_y"][cur_i]]
                p_l = data.xpos[self._flex_body_ids["neg_y"][(nv - 2) * nu + cur_i]]
                ov = p_l - p_s
                ov[2] = 0.0
                ov /= max(float(np.linalg.norm(ov)), 1e-6)
                peel_dir = 0.42 * ov + 0.91 * np.array([0.0, 0.0, 1.0])
                f_pull = self.pull_force_n * min(1.0, elapsed / 0.42)
                is_clip_col = eq_list[cur_i] in self._clip_meta
                weights = [
                    (0.72 if c_idx == cur_i else 0.28 / max(1, len(cols) - 1))
                    if (is_clip_col and len(cols) > 1)
                    else (1.0 / len(cols))
                    for c_idx in cols
                ]
                self._apply_cluster_pull(data, pbids, weights, f_pull * peel_dir, damp_total=1.4)
                # Gently lift ear along with the raised front apron so neck experiences zero sag strain
                for eb in ear_lip:
                    data.xfrc_applied[eb, 2] += 0.80
            else:
                # Stage 3: raise free outer peeled front-right corner + intact ear clearly like an open hood
                # (holding only free outer cols 19/22/24 so we never yank the still-pinned tank!)
                flap_bids = [self._flex_body_ids["neg_y"][(nv - 2) * nu + c] for c in (19, 22, 24)]
                flap_tgt = self._tank_pos0 + R_tank0 @ np.array([0.24, -0.56, 0.41])
                self._hover_piece(data, flap_bids, flap_tgt, mass_kg=0.38)
                ear_tgt = self._tank_pos0 + R_tank0 @ np.array([0.40, -0.44, 0.43])
                self._hover_piece(data, ear_lip, ear_tgt, mass_kg=0.17)

        elif self.action == "peel_posy":
            # Smooth effortless ZOH-stable peel on +Y short flash (no clips, matches vid2 0:31-0:39!)
            self._brace_tank(data)
            eq_list = self._seam_eqs["pos_y"]
            cols_p = self._seam_cols["pos_y"]
            nu = int(self._layout["flex_sides"]["pos_y"]["nu"])
            nv = int(self._layout["flex_sides"]["pos_y"]["nv"])
            active = [i for i, eq in enumerate(eq_list) if data.eq_active[eq] > 0.5]
            if active:
                col_c = cols_p[active[0]]
                cols = sorted({max(0, col_c - 1), col_c, min(nu - 1, col_c + 1)})
                pbids = [self._flex_body_ids["pos_y"][(nv - 2) * nu + c] for c in cols]
                p_s = data.xpos[self._flex_body_ids["pos_y"][col_c]]
                p_l = data.xpos[self._flex_body_ids["pos_y"][(nv - 2) * nu + col_c]]
                ov = p_l - p_s
                ov[2] = 0.0
                ov /= max(float(np.linalg.norm(ov)), 1e-6)
                peel_dir = 0.48 * ov + 0.88 * np.array([0.0, 0.0, 1.0])
                f_mag = (34.0 if self.thermal_state != "cooled" else 52.0) * ramp
                self._apply_cluster_pull(
                    data, pbids, [1.0 / len(pbids)] * len(pbids), f_mag * peel_dir, damp_total=1.2
                )
            else:
                # Hover detached +Y short flash cleanly above & clear of +Y side of tank
                lift_bids = [
                    self._flex_body_ids["pos_y"][(nv - 2) * nu + c]
                    for c in range(0, nu, 3)
                ]
                target = self._tank_pos0 + R_tank0 @ np.array([-0.02, 0.58, 0.44])
                self._hover_piece(data, lift_bids, target, mass_kg=1.10)

    @messages.handler
    def on_post_step(self, event: messages.PostStepEvent) -> None:
        model, data = event.model, event.data
        if not self._initialized:
            return
        self._update_fracture(model, data)
        self._step_counter += 1
        t_now = float(data.time)
        if self._last_tel_time < 0.0 or (t_now - self._last_tel_time) >= 0.04:
            self._last_tel_time = t_now
            self._publish_telemetry(data)

    def _update_fracture(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        t_now = float(data.time)
        dt_raw = t_now - self._last_fracture_time
        self._last_fracture_time = t_now
        if dt_raw <= 1e-9:
            return
        # Use actual elapsed sim time across StepControl multi-substep advances!
        dt = float(np.clip(dt_raw, float(model.opt.timestep), 0.04))
        f_vecs = self._seam_force_vectors(model, data)
        forces = np.linalg.norm(f_vecs, axis=1)
        R_tank = data.xmat[self._tank_body].reshape(3, 3)
        peel_ref = max(float(self.clip_peel_angle_ref_deg), 1.0)

        for side_name, eq_list in self._seam_eqs.items():
            n_eq = len(eq_list)
            cols = self._seam_cols[side_name]
            zones = self._seam_zones.get(side_name, [""] * n_eq)
            active_snap = [bool(data.eq_active[eq]) for eq in eq_list]
            front_idxs = [i for i, z in enumerate(zones) if z == "front_apron"]
            front_apron_peeled = (
                sum(1 for i in front_idxs if not active_snap[i])
                >= max(1, len(front_idxs) // 2)
                if front_idxs
                else True
            )
            for idx, eq in enumerate(eq_list):
                if not active_snap[idx]:
                    if eq in self._clip_meta:
                        self._clip_live_state[eq] = (0.0, float(self._eq_break_force[eq]), 0.0, False)
                    continue
                left_torn = (idx == 0) or (not active_snap[idx - 1])
                right_torn = (idx == n_eq - 1) or (not active_snap[idx + 1])
                near_window = (idx > 0 and abs(cols[idx] - cols[idx - 1]) > 1) or (
                    idx + 1 < n_eq and abs(cols[idx + 1] - cols[idx]) > 1
                )
                is_tip = left_torn or right_torn
                f = float(forces[eq])

                if eq in self._clip_meta:
                    cinfo = self._clip_meta[eq]
                    n_peel = R_tank @ cinfo["flange_normal_local"]
                    f_peel = abs(float(np.dot(f_vecs[eq], n_peel)))
                    f_plane = float(
                        np.linalg.norm(f_vecs[eq] - float(np.dot(f_vecs[eq], n_peel)) * n_peel)
                    )
                    peel_deg = float(np.rad2deg(np.arctan2(f_peel, max(f_plane, 1e-6))))
                    alpha = float(np.clip(peel_deg / peel_ref, 0.0, 1.0))
                    dir_m = 1.0 + (1.0 - alpha) * (self.clip_inplane_lock_mult - 1.0)
                    seq_locked = bool(
                        cinfo.get("zone") == "neg_x_clip_arm"
                        and not (right_torn and front_apron_peeled)
                    )
                    wrong_m = self.clip_wrong_side_lock_mult if seq_locked else 1.0
                    peq = cinfo.get("paired_clip_eq_id")
                    paired_locked = (
                        peq is not None
                        and data.eq_active[peq] > 0.5
                        and ((not is_tip) or alpha < 0.5)
                    )
                    p_m = self.clip_neighbor_shield_mult if paired_locked else 1.0
                    c_m = 1.0 if is_tip else self.clip_interior_shield_mult
                    f_eff = float(self._eq_break_force[eq]) * dir_m * wrong_m * p_m * c_m
                    self._clip_live_state[eq] = (f, f_eff, peel_deg, seq_locked)
                else:
                    mult = 1.0 if is_tip else (1.45 if near_window else self.interior_strength_mult)
                    f_eff = float(self._eq_break_force[eq]) * mult

                if f > f_eff:
                    self._seam_damage[eq] += (f - f_eff) * dt
                else:
                    self._seam_damage[eq] = max(0.0, self._seam_damage[eq] - self.damage_heal_rate_n * dt)

                broken = self._seam_damage[eq] >= self._eq_fracture_impulse[eq]
                if not broken and is_tip:
                    stretch = float(
                        np.linalg.norm(
                            self._offset_in_tank(model, data, eq) - self._seam_ref_in_tank[eq]
                        )
                    )
                    if eq in self._clip_meta:
                        broken = (stretch > self._eq_break_stretch[eq]) and (f >= 0.85 * f_eff)
                    else:
                        broken = stretch > self._eq_break_stretch[eq]
                if broken:
                    data.eq_active[eq] = 0
                    if eq in self._clip_meta:
                        self._clip_break_times[eq] = round(t_now, 2)

        # +X fragile ear seam & breakable neck
        if self._ear_seam_eqs:
            ea = [bool(data.eq_active[eq]) for eq in self._ear_seam_eqs]
            ne = len(ea)
            for idx, eq in enumerate(self._ear_seam_eqs):
                if not ea[idx]:
                    continue
                is_tip = idx == 0 or idx == ne - 1 or (not ea[idx - 1]) or (not ea[idx + 1])
                f = float(forces[eq])
                f_eff = float(self._eq_break_force[eq]) * (1.0 if is_tip else self.interior_strength_mult)
                if f > f_eff:
                    self._seam_damage[eq] += (f - f_eff) * dt
                else:
                    self._seam_damage[eq] = max(0.0, self._seam_damage[eq] - self.damage_heal_rate_n * dt)
                if self._seam_damage[eq] >= self._eq_fracture_impulse[eq]:
                    data.eq_active[eq] = 0

        if self._ear_neck_eqs:
            # Viscoelastic pull-speed coupling (models 油箱细节1.mp4 "除非我非常快")
            v_tank = data.qvel[self._tank_dofadr : self._tank_dofadr + 3]
            w_tank = data.qvel[self._tank_dofadr + 3 : self._tank_dofadr + 6]
            p_tank = data.xpos[self._tank_body]
            if self._ear_lip_vids:
                spds = []
                for vid in self._ear_lip_vids:
                    d_adr = self._ear_dofadrs[vid]
                    v_v = data.qvel[d_adr : d_adr + 3]
                    r_v = data.xpos[self._ear_body_ids[vid]] - p_tank
                    spds.append(float(np.linalg.norm(v_v - (v_tank + np.cross(w_tank, r_v)))))
                inst_spd = float(np.mean(spds))
            else:
                inst_spd = 0.0
            tau = 0.015 if inst_spd >= self._ear_pull_speed_mps else 0.280
            ema_a = min(1.0, dt / tau)
            self._ear_pull_speed_mps = (1.0 - ema_a) * self._ear_pull_speed_mps + ema_a * inst_spd
            spd_frac = float(
                np.clip(
                    (self._ear_pull_speed_mps - self.ear_slow_speed_mps)
                    / max(self.ear_fast_speed_mps - self.ear_slow_speed_mps, 1e-3),
                    0.0,
                    1.0,
                )
            )
            rate_mult = self.ear_slow_neck_mult + spd_frac * (
                self.ear_fast_neck_mult - self.ear_slow_neck_mult
            )
            imp_rate_mult = 1.0 + 1.5 * spd_frac
            self._ear_neck_eff_n = float(self.ear_neck_break_force_n) * rate_mult

            na = [bool(data.eq_active[eq]) for eq in self._ear_neck_eqs]
            nn = len(na)
            for idx, eq in enumerate(self._ear_neck_eqs):
                if not na[idx]:
                    continue
                is_tip = (idx == nn - 1) or (idx + 1 < nn and not na[idx + 1]) or (idx > 0 and not na[idx - 1])
                f = float(forces[eq])
                f_eff = float(self._eq_break_force[eq]) * rate_mult * (1.0 if is_tip else 1.45)
                if f > f_eff:
                    self._seam_damage[eq] += (f - f_eff) * dt
                else:
                    self._seam_damage[eq] = max(0.0, self._seam_damage[eq] - self.damage_heal_rate_n * dt)
                if self._seam_damage[eq] >= (self._eq_fracture_impulse[eq] * imp_rate_mult):
                    data.eq_active[eq] = 0
            if all(not data.eq_active[eq] for eq in self._ear_neck_eqs):
                main_b = sum(1 for eq in self._seam_eqs["neg_y"] if not data.eq_active[eq])
                if main_b < max(1, len(self._seam_eqs["neg_y"]) // 2):
                    self._ear_premature_break = True

    def _publish_telemetry(self, data: mujoco.MjData) -> None:
        if not self._initialized:
            return
        rows = []
        for eid in self._clip_order:
            cinfo = self._clip_meta[eid]
            f_now, f_eff, p_deg, seq_l = self._clip_live_state.get(
                eid, (0.0, self.clip_break_force_n, 0.0, False)
            )
            rows.append(
                user_messages.ClipRow(
                    name=cinfo["name"].replace("clip_neg_y_", ""),
                    force_n=round(f_now, 1),
                    eff_threshold_n=round(f_eff, 1),
                    peel_angle_deg=round(p_deg, 1),
                    seq_locked=bool(seq_l),
                    broken=bool(data.eq_active[eid] < 0.5),
                    break_time_s=self._clip_break_times.get(eid),
                )
            )
        shift_mm = float(np.linalg.norm(data.xpos[self._tank_body][:2] - self._tank_pos0[:2]) * 1000.0)
        self.handle.send_to_viewer(
            user_messages.InspectorTelemetry(
                sim_time=round(float(data.time), 2),
                action=self.action,
                thermal_state=self.thermal_state,
                neg_y_broken=sum(1 for e in self._seam_eqs["neg_y"] if not data.eq_active[e]),
                neg_y_total=len(self._seam_eqs["neg_y"]),
                pos_y_broken=sum(1 for e in self._seam_eqs["pos_y"] if not data.eq_active[e]),
                pos_y_total=len(self._seam_eqs["pos_y"]),
                ear_seam_broken=sum(1 for e in self._ear_seam_eqs if not data.eq_active[e]),
                ear_seam_total=len(self._ear_seam_eqs),
                ear_neck_broken=sum(1 for e in self._ear_neck_eqs if not data.eq_active[e]),
                ear_neck_total=len(self._ear_neck_eqs),
                ear_premature_break=self._ear_premature_break,
                ear_pull_speed_mps=round(float(self._ear_pull_speed_mps), 2),
                ear_neck_eff_n=round(float(self._ear_neck_eff_n), 1),
                tank_shift_mm=round(shift_mm, 1),
                clips=tuple(rows),
            )
        )
