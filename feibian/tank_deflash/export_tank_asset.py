# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Export a clean, self-contained standalone asset package for the V2 SX12 Fuel Tank + Flash.

Produces:
  feibian/sx12_tank_with_flash_v2/
    ├── model.xml                     # Standalone MuJoCo MJCF (tank + 3 flex skirts + 3 CAD clips + bolster)
    ├── scene.xml                     # Ready-to-run MuJoCo / Studio preview scene (tabletop + IBL + cameras)
    ├── sx12_tank_with_flash_v2.mjz   # Single-file MuJoCo .mjz archive
    ├── tank_flash_physics.py         # Standalone zero-dep runtime physics (zoned stiffness, clip lock, ear rate tear)
    ├── tank_meta.json                # Clean V2 CAD/clip/flex/fracture metadata
    ├── README.md                     # Usage guide (MuJoCo, Studio, Python API, GLB)
    ├── meshes/                       # Exact 16 V2 .obj meshes (visual + convex hulls + flex + clip bosses + bolster)
    ├── textures/                     # Exact 12 V2 .png PBR maps (albedo/normal/roughness) + studio IBL
    └── export_3d/
        └── sx12_tank_with_flash_v2.glb  # Combined PBR glTF 2.0 binary (+Y up) for Quick Look / Blender / Isaac
  feibian/sx12_tank_with_flash_v2.zip    # Portable zip archive of the entire standalone folder

Usage::

    .venv-sim/bin/python feibian/tank_deflash/export_tank_asset.py
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import zipfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
import trimesh


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _look_at_quat(pos: np.ndarray, target: np.ndarray) -> tuple[float, float, float, float]:
    z = pos - target
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross([1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    mat = np.eye(4)
    mat[:3, 0], mat[:3, 1], mat[:3, 2] = x, y, z
    q = trimesh.transformations.quaternion_from_matrix(mat)
    return tuple(float(v) for v in q)


STANDALONE_PHYSICS_PY = '''# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Standalone V2 SX12 Fuel Tank + Flash runtime physics controller for MuJoCo.

Applies the calibrated runtime mechanics that static MJCF XML cannot represent natively:
  1. Spatially-zoned semi-rigid blow-molded HDPE flash shell stiffness:
       - Inner hinge rows (iv=0..1): 1.0x supple hinge
       - Corrugated outer tray (iv=2..5): 4.2x bending, 2.0x membrane stiffness
       - Parison pinch-off tail (iv=6): 2.2x bending, 1.25x membrane stiffness
       - Warm (120C) vs Cooled (1.35x stiffness / 1.18x bending) toggle, idempotent across resets
  2. CAD Omega-keyhole directional & sequential snap-clip lock:
       - 3 clips on -Y long flash: clip_neg_y_negx_rear, clip_neg_y_negx_front, clip_neg_y_front
       - Perpendicular peel threshold: 38.0 N (Warm) / 58.0 N (Cooled)
       - In-plane shear lock multiplier: 2.0x; wrong-side (-X first) sequential lock: 3.6x (>135 N)
  3. Rate-dependent viscoelastic +X fragile ear neck fracture:
       - Asymmetric EMA relaxation (tau_up=15 ms, tau_down=280 ms)
       - Slow pull (v <= 0.14 m/s): softens to 0.62x (~7.1 N) -> premature neck snap!
       - Fast flip (v >= 0.34 m/s): hardens to 3.00x (~34.5 N) -> neck stays intact!
  4. Light-effort +Y short flash peel (0.58x seam scale, 0.82x relief zone).

Quick start::

    import mujoco
    from tank_flash_physics import TankFlashPhysics

    model = mujoco.MjModel.from_xml_path("scene.xml")
    data = mujoco.MjData(model)
    phys = TankFlashPhysics(model, data, "tank_meta.json")
    phys.reset(thermal_state="warm")

    for _ in range(500):
        mujoco.mj_step(model, data)
        phys.step_fracture()
    print(phys.get_status())
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import sys

import mujoco
import numpy as np


@dataclasses.dataclass
class TankFlashConfig:
    """Calibrated V2 SX12 tank flash fracture and elasticity parameters."""

    thermal_state: str = "warm"  # "warm" (120C post-mold) | "cooled"
    # Spatially-zoned semi-rigid shell multipliers (on top of XML baseline)
    outer_shell_bending_mult: float = 4.2
    outer_shell_stiffness_mult: float = 2.0
    parison_tail_bending_mult: float = 2.2
    parison_tail_stiffness_mult: float = 1.25
    cooled_stiffness_scale: float = 1.35
    cooled_bending_scale: float = 1.18
    # Regular seam thresholds
    seam_break_force_warm_n: float = 17.25
    seam_break_force_cooled_n: float = 25.0
    seam_fracture_impulse_warm_ns: float = 0.45
    seam_fracture_impulse_cooled_ns: float = 0.38
    seam_break_stretch_m: float = 0.14
    interior_strength_mult: float = 2.5
    pos_y_seam_scale: float = 0.58
    pos_y_relief_weak_mult: float = 0.82
    damage_heal_rate_n: float = 8.0
    # CAD Omega-keyhole snap clips (-Y long flash)
    clip_break_force_warm_n: float = 38.0
    clip_break_force_cooled_n: float = 58.0
    clip_fracture_impulse_ns: float = 0.55
    clip_break_stretch_m: float = 0.045
    clip_peel_angle_ref_deg: float = 32.0
    clip_inplane_lock_mult: float = 2.0
    clip_wrong_side_lock_mult: float = 3.6
    clip_neighbor_shield_mult: float = 1.35
    clip_interior_shield_mult: float = 1.35
    # Viscoelastic +X fragile ear neck
    ear_neck_break_force_warm_n: float = 11.5
    ear_neck_break_force_cooled_n: float = 17.5
    ear_neck_fracture_impulse_ns: float = 0.10
    ear_neck_break_stretch_m: float = 0.025
    ear_slow_speed_mps: float = 0.14
    ear_fast_speed_mps: float = 0.34
    ear_slow_neck_mult: float = 0.62
    ear_fast_neck_mult: float = 3.00


class TankFlashPhysics:
    """Stateful runtime fracture & zoned-elasticity controller for the SX12 tank asset."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        meta_path: str | Path | None = None,
        cfg: TankFlashConfig | None = None,
        prefix: str = "",
    ) -> None:
        self.model = model
        self.data = data
        self.cfg = cfg or TankFlashConfig()
        self.prefix = prefix

        if meta_path is None:
            meta_path = Path(__file__).resolve().parent / "tank_meta.json"
        self.meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))

        self.tank_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}tank")
        if self.tank_body < 0:
            raise ValueError(f"Body '{prefix}tank' not found in MjModel.")
        jadr = int(model.body_jntadr[self.tank_body])
        self.tank_dofadr = int(model.jnt_dofadr[jadr]) if jadr >= 0 else -1

        # Cache pristine unscaled XML flex elasticity arrays per MjModel instance (idempotent across resets)
        cache = getattr(sys.modules["mujoco"], "_sx12_raw_flex_cache", None)
        if cache is None:
            cache = {}
            setattr(sys.modules["mujoco"], "_sx12_raw_flex_cache", cache)
        if id(model) not in cache:
            cache[id(model)] = (model.flex_stiffness.copy(), model.flex_bending.copy())
        raw_stiff, raw_bend = cache[id(model)]

        self.seam_eqs: dict[str, list[int]] = {}
        self.seam_cols: dict[str, list[int]] = {}
        self.seam_zones: dict[str, list[str]] = {}
        self.clip_meta: dict[int, dict] = {}
        self.clip_order: list[int] = []
        self.ear_seam_eqs: list[int] = []
        self.ear_neck_eqs: list[int] = []
        self.ear_body_ids: list[int] = []
        self.ear_dofadrs: list[int] = []
        self.ear_lip_vids: list[int] = []

        clip_name_to_eq: dict[str, int] = {}
        zoned_specs: list[tuple[int, int, int, list[str]]] = []

        for side_name, fmeta in self.meta["flex_sides"].items():
            fname = f"{prefix}{fmeta['name']}"
            fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, fname)
            if fid < 0:
                continue
            zoned_specs.append(
                (fid, int(fmeta["nu"]), int(fmeta["nv"]), list(fmeta.get("row_zones", [])))
            )
            eqs = [
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"{prefix}{en}")
                for en in fmeta["seam_eq_names"]
            ]
            self.seam_eqs[side_name] = eqs
            self.seam_cols[side_name] = [
                int(c) for c in fmeta.get("seam_col_indices", list(range(len(eqs))))
            ]
            self.seam_zones[side_name] = list(fmeta.get("seam_zones", [""] * len(eqs)))

            for c in fmeta.get("clips", []):
                eid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"{prefix}{c['eq_name']}")
                if eid < 0:
                    continue
                cname = str(c["name"])
                clip_name_to_eq[cname] = eid
                fn = np.asarray(c.get("flange_normal_in_tank", [0.0, 0.0, 1.0]), dtype=np.float64)
                fn /= max(float(np.linalg.norm(fn)), 1e-9)
                self.clip_meta[eid] = {
                    "name": cname,
                    "side": side_name,
                    "zone": str(c.get("zone", "")),
                    "flange_normal_local": fn,
                    "paired_clip_name": c.get("paired_clip_name"),
                    "paired_clip_eq_id": None,
                }
                self.clip_order.append(eid)

            if fmeta.get("sub_flex_ear"):
                em = fmeta["sub_flex_ear"]
                efname = f"{prefix}{em['name']}"
                efid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, efname)
                if efid >= 0:
                    zoned_specs.append(
                        (efid, int(em["nu"]), int(em["nv"]), list(em.get("row_zones", [])))
                    )
                    ecnt = int(model.flex_vertnum[efid])
                    self.ear_body_ids = [
                        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{efname}_{v}")
                        for v in range(ecnt)
                    ]
                    self.ear_dofadrs = [
                        int(model.jnt_dofadr[model.body_jntadr[b]]) for b in self.ear_body_ids
                    ]
                    self.ear_lip_vids = list(em.get("lip_vertex_indices", []))
                    self.ear_seam_eqs = [
                        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"{prefix}{en}")
                        for en in em["seam_eq_names"]
                    ]
                    self.ear_neck_eqs = [
                        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"{prefix}{nn}")
                        for nn in em["neck_eq_names"]
                    ]

        for cinfo in self.clip_meta.values():
            pname = cinfo.get("paired_clip_name")
            if pname and pname in clip_name_to_eq:
                cinfo["paired_clip_eq_id"] = clip_name_to_eq[pname]

        # Precompute spatially-zoned base elasticity arrays from pristine raw XML arrays
        stiff = raw_stiff.copy()
        bend = raw_bend.copy()

        def _row_mult(row: int, nv: int, rzones: list[str]) -> tuple[float, float]:
            rz = rzones[row] if row < len(rzones) else ""
            if rz in ("seam", "hinge") or row <= 1:
                return 1.0, 1.0
            if rz == "parison_tail" or (nv >= 7 and row == nv - 1):
                return self.cfg.parison_tail_stiffness_mult, self.cfg.parison_tail_bending_mult
            return self.cfg.outer_shell_stiffness_mult, self.cfg.outer_shell_bending_mult

        for fid, nu, nv, rzones in zoned_specs:
            eadr = int(model.flex_elemadr[fid])
            for loc_e in range(int(model.flex_elemnum[fid])):
                e = eadr + loc_e
                v_ids = model.flex_elem[3 * e : 3 * e + 3]
                rows = [int(v) // nu for v in v_ids]
                sm = 1.0 if min(rows) == 0 else float(np.mean([_row_mult(r, nv, rzones)[0] for r in rows]))
                stiff[21 * e : 21 * (e + 1)] *= sm
            dadr = int(model.flex_edgeadr[fid])
            for loc_d in range(int(model.flex_edgenum[fid])):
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
        self._eq_break_force = np.full(model.neq, np.inf, dtype=np.float64)
        self._eq_break_stretch = np.full(model.neq, np.inf, dtype=np.float64)
        self._eq_fracture_impulse = np.full(model.neq, np.inf, dtype=np.float64)
        self._seam_damage = np.zeros(model.neq, dtype=np.float64)
        self._seam_ref_in_tank: list[np.ndarray] = []
        self._clip_break_times: dict[int, float] = {}
        self._clip_live_state: dict[int, tuple[float, float, float, bool]] = {}
        self.ear_premature_break: bool = False
        self.ear_pull_speed_mps: float = 0.0
        self.ear_neck_eff_n: float = self.cfg.ear_neck_break_force_warm_n
        self._last_time: float = 0.0
        self.reset(thermal_state=self.cfg.thermal_state)

    def _offset_in_tank(self, eq_id: int) -> np.ndarray:
        b1 = int(self.model.eq_obj1id[eq_id])
        b2 = int(self.model.eq_obj2id[eq_id])
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, self.data.xquat[b2])
        return rot.reshape(3, 3).T @ (self.data.xpos[b1] - self.data.xpos[b2])

    def _seam_force_vectors(self) -> np.ndarray:
        fvecs = np.zeros((self.model.neq, 3), dtype=np.float64)
        nefc = int(self.data.nefc)
        if nefc == 0:
            return fvecs
        eq_type = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        etypes = self.data.efc_type[:nefc]
        eids = self.data.efc_id[:nefc]
        eforce = self.data.efc_force[:nefc]
        counts = np.zeros(self.model.neq, dtype=np.int32)
        for ci in range(nefc):
            if etypes[ci] != eq_type:
                continue
            eid = int(eids[ci])
            ax = int(counts[eid])
            if ax < 3:
                fvecs[eid, ax] = float(eforce[ci])
            counts[eid] = ax + 1
        return fvecs

    def apply_zoned_elasticity(self, thermal_state: str | None = None) -> None:
        """Apply spatially-zoned flex stiffness & fracture thresholds for 'warm' or 'cooled' HDPE."""
        if thermal_state is not None:
            self.cfg.thermal_state = thermal_state
        is_cooled = self.cfg.thermal_state == "cooled"
        if is_cooled:
            self.model.flex_stiffness[:] = self._base_flex_stiffness * self.cfg.cooled_stiffness_scale
            self.model.flex_bending[:] = self._base_flex_bending * self.cfg.cooled_bending_scale
            node_f = self.cfg.seam_break_force_cooled_n
            imp_thr = self.cfg.seam_fracture_impulse_cooled_ns
            clip_f = self.cfg.clip_break_force_cooled_n
            neck_f = self.cfg.ear_neck_break_force_cooled_n
        else:
            self.model.flex_stiffness[:] = self._base_flex_stiffness
            self.model.flex_bending[:] = self._base_flex_bending
            node_f = self.cfg.seam_break_force_warm_n
            imp_thr = self.cfg.seam_fracture_impulse_warm_ns
            clip_f = self.cfg.clip_break_force_warm_n
            neck_f = self.cfg.ear_neck_break_force_warm_n

        for eq in self.seam_eqs.get("neg_y", []):
            if eq in self.clip_meta:
                self._eq_break_force[eq] = clip_f
                self._eq_break_stretch[eq] = self.cfg.clip_break_stretch_m
                self._eq_fracture_impulse[eq] = self.cfg.clip_fracture_impulse_ns
            else:
                self._eq_break_force[eq] = node_f
                self._eq_break_stretch[eq] = self.cfg.seam_break_stretch_m
                self._eq_fracture_impulse[eq] = imp_thr

        pzones = self.seam_zones.get("pos_y", [])
        for idx, eq in enumerate(self.seam_eqs.get("pos_y", [])):
            zm = (
                self.cfg.pos_y_relief_weak_mult
                if (idx < len(pzones) and pzones[idx] == "pos_y_relief_weak")
                else 1.0
            )
            self._eq_break_force[eq] = node_f * self.cfg.pos_y_seam_scale * zm
            self._eq_break_stretch[eq] = self.cfg.seam_break_stretch_m
            self._eq_fracture_impulse[eq] = imp_thr * self.cfg.pos_y_seam_scale * zm

        for eq in self.ear_seam_eqs:
            self._eq_break_force[eq] = node_f
            self._eq_break_stretch[eq] = self.cfg.seam_break_stretch_m
            self._eq_fracture_impulse[eq] = imp_thr

        for eq in self.ear_neck_eqs:
            self._eq_break_force[eq] = neck_f
            self._eq_break_stretch[eq] = self.cfg.ear_neck_break_stretch_m
            self._eq_fracture_impulse[eq] = self.cfg.ear_neck_fracture_impulse_ns

        self.ear_neck_eff_n = neck_f

    def reset(self, thermal_state: str | None = None) -> None:
        """Re-arm all seam, clip, and ear-neck constraints and capture fresh rest offsets."""
        mujoco.mj_forward(self.model, self.data)
        self._seam_ref_in_tank = [self._offset_in_tank(eq) for eq in range(self.model.neq)]
        self._seam_damage[:] = 0.0
        self._clip_break_times.clear()
        self.ear_premature_break = False
        self.ear_pull_speed_mps = 0.0
        self._last_time = float(self.data.time)
        self.apply_zoned_elasticity(thermal_state)
        for eq in (
            self.seam_eqs.get("neg_y", [])
            + self.seam_eqs.get("pos_y", [])
            + self.ear_seam_eqs
            + self.ear_neck_eqs
        ):
            self.data.eq_active[eq] = 1
        self._clip_live_state = {
            eid: (0.0, float(self._eq_break_force[eid]), 0.0, False) for eid in self.clip_order
        }

    def step_fracture(self, dt: float | None = None) -> None:
        """Advance fracture damage, directional clip locking, and viscoelastic ear-neck state."""
        t_now = float(self.data.time)
        if dt is None:
            dt_raw = t_now - self._last_time
            self._last_time = t_now
            if dt_raw <= 1e-9:
                return
            dt = float(np.clip(dt_raw, float(self.model.opt.timestep), 0.04))
        else:
            self._last_time = t_now

        f_vecs = self._seam_force_vectors()
        forces = np.linalg.norm(f_vecs, axis=1)
        R_tank = self.data.xmat[self.tank_body].reshape(3, 3)
        peel_ref = max(float(self.cfg.clip_peel_angle_ref_deg), 1.0)

        for side_name, eq_list in self.seam_eqs.items():
            n_eq = len(eq_list)
            cols = self.seam_cols[side_name]
            zones = self.seam_zones.get(side_name, [""] * n_eq)
            active_snap = [bool(self.data.eq_active[eq]) for eq in eq_list]
            front_idxs = [i for i, z in enumerate(zones) if z == "front_apron"]
            front_apron_peeled = (
                sum(1 for i in front_idxs if not active_snap[i]) >= max(1, len(front_idxs) // 2)
                if front_idxs
                else True
            )
            for idx, eq in enumerate(eq_list):
                if not active_snap[idx]:
                    if eq in self.clip_meta:
                        self._clip_live_state[eq] = (0.0, float(self._eq_break_force[eq]), 0.0, False)
                    continue
                left_torn = (idx == 0) or (not active_snap[idx - 1])
                right_torn = (idx == n_eq - 1) or (not active_snap[idx + 1])
                near_window = (idx > 0 and abs(cols[idx] - cols[idx - 1]) > 1) or (
                    idx + 1 < n_eq and abs(cols[idx + 1] - cols[idx]) > 1
                )
                is_tip = left_torn or right_torn
                f = float(forces[eq])

                if eq in self.clip_meta:
                    cinfo = self.clip_meta[eq]
                    n_peel = R_tank @ cinfo["flange_normal_local"]
                    f_peel = abs(float(np.dot(f_vecs[eq], n_peel)))
                    f_plane = float(
                        np.linalg.norm(f_vecs[eq] - float(np.dot(f_vecs[eq], n_peel)) * n_peel)
                    )
                    peel_deg = float(np.rad2deg(np.arctan2(f_peel, max(f_plane, 1e-6))))
                    alpha = float(np.clip(peel_deg / peel_ref, 0.0, 1.0))
                    dir_m = 1.0 + (1.0 - alpha) * (self.cfg.clip_inplane_lock_mult - 1.0)
                    seq_locked = bool(
                        cinfo.get("zone") == "neg_x_clip_arm"
                        and not (right_torn and front_apron_peeled)
                    )
                    wrong_m = self.cfg.clip_wrong_side_lock_mult if seq_locked else 1.0
                    peq = cinfo.get("paired_clip_eq_id")
                    paired_locked = (
                        peq is not None
                        and self.data.eq_active[peq] > 0.5
                        and ((not is_tip) or alpha < 0.5)
                    )
                    p_m = self.cfg.clip_neighbor_shield_mult if paired_locked else 1.0
                    c_m = 1.0 if is_tip else self.cfg.clip_interior_shield_mult
                    f_eff = float(self._eq_break_force[eq]) * dir_m * wrong_m * p_m * c_m
                    self._clip_live_state[eq] = (f, f_eff, peel_deg, seq_locked)
                else:
                    mult = 1.0 if is_tip else (1.45 if near_window else self.cfg.interior_strength_mult)
                    f_eff = float(self._eq_break_force[eq]) * mult

                if f > f_eff:
                    self._seam_damage[eq] += (f - f_eff) * dt
                else:
                    self._seam_damage[eq] = max(0.0, self._seam_damage[eq] - self.cfg.damage_heal_rate_n * dt)

                broken = self._seam_damage[eq] >= self._eq_fracture_impulse[eq]
                if not broken and is_tip:
                    stretch = float(np.linalg.norm(self._offset_in_tank(eq) - self._seam_ref_in_tank[eq]))
                    if eq in self.clip_meta:
                        broken = (stretch > self._eq_break_stretch[eq]) and (f >= 0.85 * f_eff)
                    else:
                        broken = stretch > self._eq_break_stretch[eq]
                if broken:
                    self.data.eq_active[eq] = 0
                    if eq in self.clip_meta:
                        self._clip_break_times[eq] = round(t_now, 3)

        # +X fragile ear seam
        if self.ear_seam_eqs:
            ea = [bool(self.data.eq_active[eq]) for eq in self.ear_seam_eqs]
            ne = len(ea)
            for idx, eq in enumerate(self.ear_seam_eqs):
                if not ea[idx]:
                    continue
                is_tip = idx == 0 or idx == ne - 1 or (not ea[idx - 1]) or (not ea[idx + 1])
                f = float(forces[eq])
                f_eff = float(self._eq_break_force[eq]) * (1.0 if is_tip else self.cfg.interior_strength_mult)
                if f > f_eff:
                    self._seam_damage[eq] += (f - f_eff) * dt
                else:
                    self._seam_damage[eq] = max(0.0, self._seam_damage[eq] - self.cfg.damage_heal_rate_n * dt)
                if self._seam_damage[eq] >= self._eq_fracture_impulse[eq]:
                    self.data.eq_active[eq] = 0

        # +X viscoelastic rate-dependent ear neck
        if self.ear_neck_eqs:
            if self.tank_dofadr >= 0:
                v_tank = self.data.qvel[self.tank_dofadr : self.tank_dofadr + 3]
                w_tank = self.data.qvel[self.tank_dofadr + 3 : self.tank_dofadr + 6]
            else:
                v_tank = np.zeros(3)
                w_tank = np.zeros(3)
            p_tank = self.data.xpos[self.tank_body]
            if self.ear_lip_vids:
                spds = []
                for vid in self.ear_lip_vids:
                    d_adr = self.ear_dofadrs[vid]
                    v_v = self.data.qvel[d_adr : d_adr + 3]
                    r_v = self.data.xpos[self.ear_body_ids[vid]] - p_tank
                    spds.append(float(np.linalg.norm(v_v - (v_tank + np.cross(w_tank, r_v)))))
                inst_spd = float(np.mean(spds))
            else:
                inst_spd = 0.0
            tau = 0.015 if inst_spd >= self.ear_pull_speed_mps else 0.280
            ema_a = min(1.0, dt / tau)
            self.ear_pull_speed_mps = (1.0 - ema_a) * self.ear_pull_speed_mps + ema_a * inst_spd
            spd_frac = float(
                np.clip(
                    (self.ear_pull_speed_mps - self.cfg.ear_slow_speed_mps)
                    / max(self.cfg.ear_fast_speed_mps - self.cfg.ear_slow_speed_mps, 1e-3),
                    0.0,
                    1.0,
                )
            )
            rate_mult = self.cfg.ear_slow_neck_mult + spd_frac * (
                self.cfg.ear_fast_neck_mult - self.cfg.ear_slow_neck_mult
            )
            imp_rate_mult = 1.0 + 1.5 * spd_frac
            base_neck_f = (
                self.cfg.ear_neck_break_force_cooled_n
                if self.cfg.thermal_state == "cooled"
                else self.cfg.ear_neck_break_force_warm_n
            )
            self.ear_neck_eff_n = base_neck_f * rate_mult

            na = [bool(self.data.eq_active[eq]) for eq in self.ear_neck_eqs]
            nn = len(na)
            for idx, eq in enumerate(self.ear_neck_eqs):
                if not na[idx]:
                    continue
                is_tip = (idx == nn - 1) or (idx + 1 < nn and not na[idx + 1]) or (idx > 0 and not na[idx - 1])
                f = float(forces[eq])
                f_eff = float(self._eq_break_force[eq]) * rate_mult * (1.0 if is_tip else 1.45)
                if f > f_eff:
                    self._seam_damage[eq] += (f - f_eff) * dt
                else:
                    self._seam_damage[eq] = max(0.0, self._seam_damage[eq] - self.cfg.damage_heal_rate_n * dt)
                if self._seam_damage[eq] >= (self._eq_fracture_impulse[eq] * imp_rate_mult):
                    self.data.eq_active[eq] = 0
            if all(not self.data.eq_active[eq] for eq in self.ear_neck_eqs):
                neg_eqs = self.seam_eqs.get("neg_y", [])
                main_b = sum(1 for eq in neg_eqs if not self.data.eq_active[eq])
                if main_b < max(1, len(neg_eqs) // 2):
                    self.ear_premature_break = True

    def get_status(self) -> dict:
        """Return live seam, clip, and +X ear neck fracture telemetry."""
        clips = {}
        for eid in self.clip_order:
            cinfo = self.clip_meta[eid]
            f_now, f_eff, p_deg, seq_l = self._clip_live_state.get(
                eid, (0.0, float(self._eq_break_force[eid]), 0.0, False)
            )
            clips[cinfo["name"]] = {
                "broken": bool(self.data.eq_active[eid] < 0.5),
                "break_time_s": self._clip_break_times.get(eid),
                "force_n": round(f_now, 2),
                "eff_threshold_n": round(f_eff, 2),
                "peel_angle_deg": round(p_deg, 1),
                "seq_locked": bool(seq_l),
            }
        neg_eqs = self.seam_eqs.get("neg_y", [])
        pos_eqs = self.seam_eqs.get("pos_y", [])
        return {
            "time_s": round(float(self.data.time), 3),
            "thermal_state": self.cfg.thermal_state,
            "neg_y_broken": sum(1 for e in neg_eqs if not self.data.eq_active[e]),
            "neg_y_total": len(neg_eqs),
            "pos_y_broken": sum(1 for e in pos_eqs if not self.data.eq_active[e]),
            "pos_y_total": len(pos_eqs),
            "ear_seam_broken": sum(1 for e in self.ear_seam_eqs if not self.data.eq_active[e]),
            "ear_seam_total": len(self.ear_seam_eqs),
            "ear_neck_broken": sum(1 for e in self.ear_neck_eqs if not self.data.eq_active[e]),
            "ear_neck_total": len(self.ear_neck_eqs),
            "ear_premature_break": self.ear_premature_break,
            "ear_pull_speed_mps": round(self.ear_pull_speed_mps, 3),
            "ear_neck_eff_n": round(self.ear_neck_eff_n, 2),
            "clips": clips,
        }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    m = mujoco.MjModel.from_xml_path(str(root / "scene.xml"))
    d = mujoco.MjData(m)
    phys = TankFlashPhysics(m, d, root / "tank_meta.json")
    for _ in range(1000):  # 2.0 s idle settle
        mujoco.mj_step(m, d)
        phys.step_fracture()
    print("2.0s idle settle status:", json.dumps(phys.get_status(), indent=2))
'''


def _export_combined_glb(
    meshes_dir: Path,
    tex_dir: Path,
    meta: dict,
    out_glb: Path,
) -> None:
    """Export a single combined PBR glTF 2.0 binary (.glb, standard +Y up) for Quick Look / Blender / Isaac."""
    scene = trimesh.Scene()
    # Standard glTF 2.0 is +Y up; MuJoCo is +Z up -> rotate -90 deg about X so Quick Look & Blender sit flat!
    R_z_to_y = trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1.0, 0.0, 0.0])

    def _pbr_mat(name: str, albedo_png: str | None, normal_png: str | None = None,
                 base_rgba=(22, 24, 28, 255), roughness: float = 0.34, metallic: float = 0.04,
                 double_sided: bool = False):
        kwargs = {
            "name": name,
            "roughnessFactor": roughness,
            "metallicFactor": metallic,
            "doubleSided": double_sided,
        }
        if albedo_png and (tex_dir / albedo_png).exists():
            kwargs["baseColorTexture"] = Image.open(tex_dir / albedo_png).convert("RGBA")
        else:
            kwargs["baseColorFactor"] = base_rgba
        if normal_png and (tex_dir / normal_png).exists():
            kwargs["normalTexture"] = Image.open(tex_dir / normal_png).convert("RGB")
        return trimesh.visual.material.PBRMaterial(**kwargs)

    def _add_mesh(node_name: str, obj_path: Path, mat, pos=(0.0, 0.0, 0.0)):
        m = trimesh.load(obj_path, force="mesh", process=False)
        if hasattr(m.visual, "uv") and m.visual.uv is not None:
            m.visual = trimesh.visual.TextureVisuals(uv=m.visual.uv, material=mat)
        else:
            m.visual = trimesh.visual.TextureVisuals(material=mat)
        T_local = np.eye(4)
        T_local[:3, 3] = np.asarray(pos, dtype=np.float64)
        scene.add_geometry(m, node_name=node_name, geom_name=node_name, transform=R_z_to_y @ T_local)

    # 1. Main tank body (satin black HDPE)
    _add_mesh(
        "sx12_tank_body",
        meshes_dir / meta["tank_body"]["visual_mesh"],
        _pbr_mat("tank_hdpe_mat", "tank_hdpe_albedo.png", roughness=0.45, metallic=0.03),
    )

    # 2. Three deformable flash skirts (double-sided glossy black corrugated HDPE with normal maps)
    neg_y = meta["flex_sides"]["neg_y"]
    _add_mesh(
        "flash_neg_y_long",
        meshes_dir / neg_y["mesh_file"],
        _pbr_mat(
            "flash_neg_y_mat",
            "flash_neg_y_albedo.png",
            "flash_neg_y_normal.png",
            roughness=0.28,
            metallic=0.04,
            double_sided=True,
        ),
    )
    if neg_y.get("sub_flex_ear"):
        ear = neg_y["sub_flex_ear"]
        _add_mesh(
            "flash_neg_y_ear",
            meshes_dir / ear["mesh_file"],
            _pbr_mat(
                "flash_neg_y_ear_mat",
                "flash_neg_y_ear_albedo.png",
                "flash_neg_y_ear_normal.png",
                roughness=0.28,
                metallic=0.04,
                double_sided=True,
            ),
        )
    pos_y = meta["flex_sides"]["pos_y"]
    _add_mesh(
        "flash_pos_y_short",
        meshes_dir / pos_y["mesh_file"],
        _pbr_mat(
            "flash_pos_y_mat",
            "flash_pos_y_albedo.png",
            "flash_pos_y_normal.png",
            roughness=0.28,
            metallic=0.04,
            double_sided=True,
        ),
    )

    # 3. Three CAD Omega-keyhole clip bosses & -X corrugated bolster
    clip_mat = _pbr_mat("clip_hdpe_mat", None, base_rgba=(18, 20, 23, 255), roughness=0.28, metallic=0.05)
    for c in neg_y.get("clips", []):
        _add_mesh(
            f"clip_boss_{c['name']}",
            meshes_dir / c["boss_mesh"],
            clip_mat,
            pos=c["boss_pos_in_tank"],
        )
    for bol in neg_y.get("bolsters", []):
        _add_mesh(
            bol["name"],
            meshes_dir / bol["mesh_file"],
            clip_mat,
            pos=bol["pos_in_tank"],
        )

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    out_glb.write_bytes(scene.export(file_type="glb"))


def export_asset(src_assets_dir: Path, out_dir: Path, tank_mass: float = 6.2, flash_total_mass: float = 2.9) -> None:
    src_tank = src_assets_dir / "tank"
    src_tex = src_assets_dir / "textures"
    meta = json.loads((src_tank / "tank_meta.json").read_text(encoding="utf-8"))

    # Clean output directory
    if out_dir.exists():
        shutil.rmtree(out_dir)
    meshes_dir = out_dir / "meshes"
    tex_dir = out_dir / "textures"
    export_3d_dir = out_dir / "export_3d"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)
    export_3d_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy exact active V2 meshes (zero legacy bloat)
    body_meta = meta["tank_body"]
    flex_sides = meta["flex_sides"]
    mesh_files: set[str] = {body_meta["visual_mesh"]}
    for h in body_meta["hulls"]:
        mesh_files.add(h["hull_mesh"])
    for mfile in meta.get("clip_boss_meshes", {}).values():
        mesh_files.add(mfile)
    for fmeta in flex_sides.values():
        mesh_files.add(fmeta["mesh_file"])
        if fmeta.get("sub_flex_ear"):
            mesh_files.add(fmeta["sub_flex_ear"]["mesh_file"])
        for c in fmeta.get("clips", []):
            mesh_files.add(c["boss_mesh"])
            if c.get("boss_hull_mesh"):
                mesh_files.add(c["boss_hull_mesh"])
        for bol in fmeta.get("bolsters", []):
            mesh_files.add(bol["mesh_file"])

    for mf in sorted(mesh_files):
        shutil.copy2(src_tank / mf, meshes_dir / mf)

    # 2. Copy exact active V2 PBR textures + studio IBL
    tex_files = [
        "tank_hdpe_albedo.png",
        "tank_hdpe_roughness.png",
        "flash_neg_y_albedo.png",
        "flash_neg_y_normal.png",
        "flash_neg_y_roughness.png",
        "flash_neg_y_ear_albedo.png",
        "flash_neg_y_ear_normal.png",
        "flash_neg_y_ear_roughness.png",
        "flash_pos_y_albedo.png",
        "flash_pos_y_normal.png",
        "flash_pos_y_roughness.png",
        "studio_ibl_cubemap.png",
    ]
    for tf in tex_files:
        shutil.copy2(src_tex / tf, tex_dir / tf)

    # 3. Build standalone model.xml (canonical tank local frame: origin (0,0,0), +Z up, resting on z=0)
    mesh_assets: list[str] = [
        f'    <mesh name="tank_body" file="meshes/{body_meta["visual_mesh"]}"/>',
    ]
    for mkey, mfile in meta.get("clip_boss_meshes", {}).items():
        if mkey.endswith("_hull"):
            mesh_assets.append(f'    <mesh name="{mkey}" file="meshes/{mfile}" maxhullvert="32"/>')
        else:
            mesh_assets.append(f'    <mesh name="{mkey}" file="meshes/{mfile}"/>')

    tank_hull_geoms: list[str] = []
    for h in body_meta["hulls"]:
        mname = f"tank_body_hull_{h['index']}"
        mesh_assets.append(f'    <mesh name="{mname}" file="meshes/{h["hull_mesh"]}" maxhullvert="64"/>')
        tank_hull_geoms.append(
            f'      <geom name="{mname}_geom" type="mesh" mesh="{mname}" '
            f'density="0" contype="4" conaffinity="7" condim="4" '
            f'friction="0.25 0.004 0.001" solref="0.008 1" solimp="0.92 0.98 0.001" '
            f'group="3" rgba="0.85 0.35 0.25 0.35"/>'
        )

    raw_mass_sum = 0.0
    for fmeta in flex_sides.values():
        raw_mass_sum += float(fmeta.get("mass_kg", 1.0))
        if fmeta.get("sub_flex_ear"):
            raw_mass_sum += float(fmeta["sub_flex_ear"].get("mass_kg", 0.17))
    mass_scale = flash_total_mass / max(raw_mass_sum, 1e-6)

    tank_clip_sites: list[str] = []
    flex_xml: list[str] = []
    clip_boss_xml: list[str] = []
    eq_xml: list[str] = []
    export_flex_meta: dict[str, dict] = {}

    for side_name, fmeta in flex_sides.items():
        fname = fmeta["name"]
        seam_ids = list(fmeta["seam_vertex_indices"])
        lip_ids = list(fmeta["lip_vertex_indices"])
        side_mass = float(fmeta.get("mass_kg", 1.45)) * mass_scale
        is_neg = side_name == "neg_y"
        flex_young = "4.6e6" if is_neg else "3.8e6"
        flex_thick = "0.0026" if is_neg else "0.0023"
        flex_mat = "flash_neg_y_mat" if is_neg else "flash_pos_y_mat"

        flex_xml.append(
            f'    <flexcomp name="{fname}" type="mesh" file="meshes/{fmeta["mesh_file"]}"\n'
            f'              pos="0 0 0" quat="1 0 0 0"\n'
            f'              radius="0.0072" mass="{side_mass:.4f}" dim="2"\n'
            f'              material="{flex_mat}" rgba="1 1 1 1">\n'
            f'      <contact contype="8" conaffinity="3" selfcollide="none" condim="4"\n'
            f'               friction="1.4 0.03 0.003" solref="0.006 1" solimp="0.94 0.99 0.001"/>\n'
            f'      <elasticity young="{flex_young}" poisson="0.42" thickness="{flex_thick}"\n'
            f'                  elastic2d="both" damping="0.48"/>\n'
            f"    </flexcomp>"
        )

        clips_in = list(fmeta.get("clips", []))
        clip_by_vid = {int(c["seam_vertex_id"]): c for c in clips_in}
        clips_out: list[dict] = []
        bolsters_out: list[dict] = []
        seam_eq_names: list[str] = []
        seam_col_indices: list[int] = []

        for idx, vid in enumerate(seam_ids):
            seam_col_indices.append(int(vid))
            c = clip_by_vid.get(int(vid))
            if c is not None:
                cname = str(c["name"])
                ename = f"clip_lock_{cname}"
                seam_eq_names.append(ename)
                eq_xml.append(
                    f'    <connect name="{ename}" body1="{fname}_{vid}" body2="tank" '
                    f'anchor="0 0 0" solref="0.003 1" solimp="0.97 0.995 0.0005"/>'
                )
                tank_clip_sites.append(
                    f'      <site name="clip_site_{cname}" type="cylinder" '
                    f'pos="{_fmt(c["pos_in_tank"])}" size="0.008 0.008" '
                    f'group="4" rgba="0.95 0.25 0.25 0.48"/>'
                )
                boss_name = f"clip_boss_{cname}"
                boss_mesh = Path(str(c["boss_mesh"])).stem
                boss_hull = Path(str(c["boss_hull_mesh"])).stem if c.get("boss_hull_mesh") else ""
                hull_line = (
                    f'      <geom name="{boss_name}_col" type="mesh" mesh="{boss_hull}" '
                    f'density="0" contype="8" conaffinity="1" condim="4" friction="0.8 0.02 0.002" '
                    f'group="3" rgba="0.9 0.3 0.2 0.35"/>\n'
                    if boss_hull
                    else ""
                )
                clip_boss_xml.append(
                    f'    <body name="{boss_name}" pos="{_fmt(c["boss_pos_in_tank"])}" quat="1 0 0 0">\n'
                    f'      <freejoint name="{boss_name}_free"/>\n'
                    f'      <inertial pos="0 0 0.010" mass="0.008" diaginertia="5e-6 5e-6 5e-6"/>\n'
                    f'      <geom name="{boss_name}_vis" type="mesh" mesh="{boss_mesh}" '
                    f'material="clip_hdpe_mat" density="0" contype="0" conaffinity="0" group="2"/>\n'
                    f"{hull_line}"
                    f"    </body>"
                )
                for ti, tvid in enumerate(c["tripod_vertex_ids"]):
                    eq_xml.append(
                        f'    <connect name="clip_tripod_{cname}_{ti}" '
                        f'body1="{fname}_{tvid}" body2="{boss_name}" '
                        f'anchor="0 0 0" solref="0.008 1" solimp="0.92 0.98 0.001"/>'
                    )
                c_out = dict(c)
                c_out["eq_name"] = ename
                c_out["boss_body_name"] = boss_name
                c_out["seam_list_idx"] = idx
                clips_out.append(c_out)
            else:
                ename = f"seam_{side_name}_{idx}"
                seam_eq_names.append(ename)
                eq_xml.append(
                    f'    <connect name="{ename}" body1="{fname}_{vid}" body2="tank" '
                    f'anchor="0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>'
                )

        for bol in fmeta.get("bolsters", []):
            bname = str(bol["name"])
            bmesh = Path(str(bol["mesh_file"])).stem
            clip_boss_xml.append(
                f'    <body name="{bname}" pos="{_fmt(bol["pos_in_tank"])}" quat="1 0 0 0">\n'
                f'      <freejoint name="{bname}_free"/>\n'
                f'      <inertial pos="0 0 0.004" mass="0.015" diaginertia="4e-5 1.2e-5 4e-5"/>\n'
                f'      <geom name="{bname}_vis" type="mesh" mesh="{bmesh}" '
                f'material="clip_hdpe_mat" density="0" contype="0" conaffinity="0" group="2"/>\n'
                f"    </body>"
            )
            for ti, tvid in enumerate(bol["tripod_vertex_ids"]):
                eq_xml.append(
                    f'    <connect name="bolster_tripod_{bname}_{ti}" '
                    f'body1="{fname}_{tvid}" body2="{bname}" '
                    f'anchor="0 0 0" solref="0.008 1" solimp="0.92 0.98 0.001"/>'
                )
            bolsters_out.append(dict(bol))

        ear_out: dict | None = None
        if fmeta.get("sub_flex_ear"):
            em = fmeta["sub_flex_ear"]
            ename_flex = em["name"]
            ear_mass = float(em.get("mass_kg", 0.17)) * mass_scale
            flex_xml.append(
                f'    <flexcomp name="{ename_flex}" type="mesh" file="meshes/{em["mesh_file"]}"\n'
                f'              pos="0 0 0" quat="1 0 0 0"\n'
                f'              radius="0.0058" mass="{ear_mass:.4f}" dim="2"\n'
                f'              material="flash_neg_y_ear_mat" rgba="1 1 1 1">\n'
                f'      <contact contype="8" conaffinity="3" selfcollide="none" condim="4"\n'
                f'               friction="1.4 0.03 0.003" solref="0.006 1" solimp="0.94 0.99 0.001"/>\n'
                f'      <elasticity young="4.2e6" poisson="0.42" thickness="0.0024"\n'
                f'                  elastic2d="both" damping="0.48"/>\n'
                f"    </flexcomp>"
            )
            ear_seam_eqs: list[str] = []
            for eidx, evid in enumerate(em["seam_vertex_indices"]):
                eq_n = f"seam_{ename_flex}_{eidx}"
                ear_seam_eqs.append(eq_n)
                eq_xml.append(
                    f'    <connect name="{eq_n}" body1="{ename_flex}_{evid}" body2="tank" '
                    f'anchor="0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>'
                )
            neck_eqs: list[str] = []
            for bp in em["neck_bridge_pairs"]:
                nq = str(bp["name"])
                neck_eqs.append(nq)
                eq_xml.append(
                    f'    <connect name="{nq}" body1="{ename_flex}_{bp["ear_vertex_id"]}" '
                    f'body2="{fname}_{bp["main_vertex_id"]}" '
                    f'anchor="0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>'
                )
            ear_out = {
                "name": ename_flex,
                "mesh_file": em["mesh_file"],
                "nu": int(em["nu"]),
                "nv": int(em["nv"]),
                "n_verts": int(em["n_verts"]),
                "mass_kg": round(ear_mass, 4),
                "slit_y_in_tank": float(em["slit_y_in_tank"]),
                "row_zones": list(em.get("row_zones", [])),
                "seam_vertex_indices": list(em["seam_vertex_indices"]),
                "lip_vertex_indices": list(em["lip_vertex_indices"]),
                "seam_eq_names": ear_seam_eqs,
                "neck_eq_names": neck_eqs,
                "neck_bridge_pairs": list(em["neck_bridge_pairs"]),
            }

        export_flex_meta[side_name] = {
            "name": fname,
            "mesh_file": fmeta["mesh_file"],
            "nu": int(fmeta["nu"]),
            "nv": int(fmeta["nv"]),
            "n_verts": int(fmeta["n_verts"]),
            "mass_kg": round(side_mass, 4),
            "row_zones": list(fmeta.get("row_zones", [])),
            "seam_vertex_indices": seam_ids,
            "seam_col_indices": seam_col_indices,
            "seam_zones": list(fmeta.get("seam_zones", [])),
            "lip_vertex_indices": lip_ids,
            "seam_eq_names": seam_eq_names,
            "outward_dir_in_tank": fmeta["outward_dir_in_tank"],
            "clips": clips_out,
            "bolsters": bolsters_out,
            "sub_flex_ear": ear_out,
        }

    tank_com = body_meta["center_mass"]
    unit_inertia = body_meta.get("unit_diaginertia", [0.0792, 0.0291, 0.0903])
    tank_diaginertia = [round(float(v) * tank_mass, 5) for v in unit_inertia]

    model_xml = f"""<mujoco model="sx12_tank_with_flash_v2">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="discrete" solver="Newton" iterations="80" cone="elliptic" impratio="12"/>
  <size memory="120M"/>

  <asset>
    <texture name="tank_hdpe_albedo" type="2d" file="textures/tank_hdpe_albedo.png" colorspace="sRGB"/>
    <texture name="tank_hdpe_rough" type="2d" file="textures/tank_hdpe_roughness.png" colorspace="linear"/>
    <texture name="flash_neg_y_albedo" type="2d" file="textures/flash_neg_y_albedo.png" colorspace="sRGB"/>
    <texture name="flash_neg_y_normal" type="2d" file="textures/flash_neg_y_normal.png" colorspace="linear"/>
    <texture name="flash_neg_y_rough" type="2d" file="textures/flash_neg_y_roughness.png" colorspace="linear"/>
    <texture name="flash_neg_y_ear_albedo" type="2d" file="textures/flash_neg_y_ear_albedo.png" colorspace="sRGB"/>
    <texture name="flash_neg_y_ear_normal" type="2d" file="textures/flash_neg_y_ear_normal.png" colorspace="linear"/>
    <texture name="flash_neg_y_ear_rough" type="2d" file="textures/flash_neg_y_ear_roughness.png" colorspace="linear"/>
    <texture name="flash_pos_y_albedo" type="2d" file="textures/flash_pos_y_albedo.png" colorspace="sRGB"/>
    <texture name="flash_pos_y_normal" type="2d" file="textures/flash_pos_y_normal.png" colorspace="linear"/>
    <texture name="flash_pos_y_rough" type="2d" file="textures/flash_pos_y_roughness.png" colorspace="linear"/>

    <material name="tank_hdpe_mat" rgba="1 1 1 1" specular="0.42" shininess="0.52"
              roughness="1.0" metallic="0.03">
      <layer texture="tank_hdpe_albedo" role="rgb"/>
      <layer texture="tank_hdpe_rough" role="roughness"/>
    </material>
    <material name="clip_hdpe_mat" rgba="0.068 0.072 0.080 1" specular="0.72" shininess="0.80"
              roughness="0.28" metallic="0.05"/>
    <material name="flash_neg_y_mat" rgba="1 1 1 1" specular="0.62" shininess="0.70"
              roughness="1.0" metallic="0.04">
      <layer texture="flash_neg_y_albedo" role="rgb"/>
      <layer texture="flash_neg_y_normal" role="normal"/>
      <layer texture="flash_neg_y_rough" role="roughness"/>
    </material>
    <material name="flash_neg_y_ear_mat" rgba="1 1 1 1" specular="0.62" shininess="0.70"
              roughness="1.0" metallic="0.04">
      <layer texture="flash_neg_y_ear_albedo" role="rgb"/>
      <layer texture="flash_neg_y_ear_normal" role="normal"/>
      <layer texture="flash_neg_y_ear_rough" role="roughness"/>
    </material>
    <material name="flash_pos_y_mat" rgba="1 1 1 1" specular="0.62" shininess="0.70"
              roughness="1.0" metallic="0.04">
      <layer texture="flash_pos_y_albedo" role="rgb"/>
      <layer texture="flash_pos_y_normal" role="normal"/>
      <layer texture="flash_pos_y_rough" role="roughness"/>
    </material>

{chr(10).join(mesh_assets)}
  </asset>

  <worldbody>
    <!-- SX12 blow-molded HDPE fuel tank body (6.2 kg net + 2.9 kg flash = 9.1 kg gross) -->
    <body name="tank" pos="0 0 0" quat="1 0 0 0">
      <freejoint name="tank_free"/>
      <inertial pos="{_fmt(tank_com)}" mass="{tank_mass:.3f}" diaginertia="{_fmt(tank_diaginertia)}"/>
      <geom name="tank_body_vis" type="mesh" mesh="tank_body" material="tank_hdpe_mat"
            density="0" contype="0" conaffinity="0" group="2"/>
{chr(10).join(tank_hull_geoms)}
{chr(10).join(tank_clip_sites)}
    </body>

    <!-- Deformable 2D Kirchhoff-Love HDPE flash aprons (-Y U-shaped + +X fragile ear, +Y short) -->
{chr(10).join(flex_xml)}

    <!-- 3D CAD Omega-keyhole clip bosses & -X corrugated side bolster -->
{chr(10).join(clip_boss_xml)}
  </worldbody>

  <equality>
{chr(10).join(eq_xml)}
  </equality>
</mujoco>
"""
    (out_dir / "model.xml").write_text(model_xml, encoding="utf-8")

    # 4. Build standalone studio preview scene.xml
    cam_iso = _look_at_quat(np.array([0.85, -1.05, 0.92]), np.array([0.0, -0.02, 0.14]))
    cam_top = _look_at_quat(np.array([0.0, -0.01, 1.45]), np.array([0.0, 0.0, 0.14]))
    cam_negx = _look_at_quat(np.array([-0.82, -0.58, 0.42]), np.array([-0.22, -0.34, 0.14]))
    cam_ear = _look_at_quat(np.array([0.62, -0.68, 0.40]), np.array([0.22, -0.34, 0.10]))
    cam_posy = _look_at_quat(np.array([0.55, 0.95, 0.52]), np.array([0.0, 0.36, 0.12]))

    scene_xml = f"""<mujoco model="sx12_tank_with_flash_v2_scene">
  <include file="model.xml"/>

  <statistic center="0 0 0.16" extent="1.2"/>

  <visual>
    <headlight diffuse="0.46 0.48 0.50" ambient="0.30 0.31 0.33" specular="0.28 0.28 0.30"/>
    <rgba haze="0.72 0.76 0.81 1"/>
    <quality shadowsize="4096" offsamples="4"/>
    <global offwidth="1920" offheight="1080"/>
  </visual>

  <asset>
    <texture name="studio_sky" type="skybox" builtin="gradient"
             rgb1="0.78 0.81 0.86" rgb2="0.48 0.52 0.58" width="256" height="256"/>
    <texture name="studio_ibl_tex" type="cube" file="textures/studio_ibl_cubemap.png"
             gridsize="6 1" gridlayout="RLUDFB" colorspace="linear"/>
    <texture name="table_grid" type="2d" builtin="checker" rgb1="0.72 0.74 0.77" rgb2="0.66 0.68 0.71"
             width="256" height="256" mark="edge" markrgb="0.58 0.60 0.63"/>
    <material name="studio_table_mat" texture="table_grid" texrepeat="12 12"
              specular="0.25" shininess="0.35" roughness="0.55" metallic="0.18"/>
  </asset>

  <worldbody>
    <light name="studio_ibl_light" type="image" texture="studio_ibl_tex" intensity="38000"/>
    <light name="key_light" pos="0.8 -1.2 2.2" dir="-0.3 0.45 -0.84" directional="true"
           diffuse="0.72 0.74 0.78" specular="0.62 0.64 0.68" castshadow="true"/>
    <light name="fill_light" pos="-1.1 1.0 1.9" dir="0.45 -0.40 -0.80" directional="true"
           diffuse="0.38 0.40 0.44" specular="0.24 0.26 0.28" castshadow="false"/>

    <camera name="hero_iso" pos="0.85 -1.05 0.92" quat="{_fmt(cam_iso)}" fovy="44"/>
    <camera name="top_down" pos="0.0 -0.01 1.45" quat="{_fmt(cam_top)}" fovy="48"/>
    <camera name="neg_x_clips" pos="-0.82 -0.58 0.42" quat="{_fmt(cam_negx)}" fovy="38"/>
    <camera name="pos_x_ear" pos="0.62 -0.68 0.40" quat="{_fmt(cam_ear)}" fovy="38"/>
    <camera name="pos_y_flash" pos="0.55 0.95 0.52" quat="{_fmt(cam_posy)}" fovy="42"/>

    <!-- Neutral stainless studio tabletop at z = 0 -->
    <geom name="table_plane" type="plane" size="4 4 0.1" pos="0 0 0"
          material="studio_table_mat" contype="2" conaffinity="15" condim="4"
          friction="0.30 0.016 0.002" solref="0.008 1" group="0"/>
  </worldbody>
</mujoco>
"""
    (out_dir / "scene.xml").write_text(scene_xml, encoding="utf-8")

    # 5. Write clean standalone tank_meta.json & tank_flash_physics.py
    export_meta = {
        "asset_name": "sx12_tank_with_flash_v2",
        "version": "2.0",
        "units": "meters_kilograms_seconds",
        "frame_convention": "Z_up_origin_base_center",
        "tank_mass_net_kg": tank_mass,
        "flash_mass_total_kg": flash_total_mass,
        "tank_mass_gross_kg": round(tank_mass + flash_total_mass, 3),
        "tank_diaginertia": tank_diaginertia,
        "tank_body": {
            "visual_mesh": body_meta["visual_mesh"],
            "bbox_min": body_meta["bbox_min"],
            "bbox_max": body_meta["bbox_max"],
            "extents": body_meta["extents"],
            "center_mass": body_meta["center_mass"],
            "hulls": body_meta["hulls"],
            "thick_zones": body_meta["thick_zones"],
            "front_edge_press_zones": body_meta.get("front_edge_press_zones", {}),
        },
        "flex_sides": export_flex_meta,
    }
    (out_dir / "tank_meta.json").write_text(json.dumps(export_meta, indent=2), encoding="utf-8")
    (out_dir / "tank_flash_physics.py").write_text(STANDALONE_PHYSICS_PY, encoding="utf-8")

    # 6. Export genuine self-contained single-file MuJoCo .mjz archive right beside out_dir
    mjz_path = out_dir.parent / f"{out_dir.name}.mjz"
    if mjz_path.exists():
        mjz_path.unlink()
    with zipfile.ZipFile(mjz_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(out_dir / "scene.xml", arcname="scene.xml")
        zf.write(out_dir / "model.xml", arcname="model.xml")
        for p in sorted(meshes_dir.glob("*")):
            zf.write(p, arcname=f"meshes/{p.name}")
        for p in sorted(tex_dir.glob("*")):
            zf.write(p, arcname=f"textures/{p.name}")

    # 7. Export combined PBR glTF 2.0 binary (.glb) for Quick Look / Blender / Isaac Sim
    glb_path = export_3d_dir / "sx12_tank_with_flash_v2.glb"
    _export_combined_glb(meshes_dir, tex_dir, meta, glb_path)

    # 8. Write clean bilingual README.md
    readme = """# SX12 Blow-Molded Fuel Tank with V2 Deformable Flash & CAD Snap Clips

Self-contained MuJoCo 4.x + 3D PBR asset package of the **SX12 blow-molded HDPE fuel tank (6.2 kg net + 2.9 kg flash = 9.1 kg gross)** with real-production corrugated flash skirts, 3 CAD Omega-keyhole snap clips, arched `-X` corrugated bolster, and rate-dependent `+X` fragile ear.

## Package Contents

| Path | Description |
|---|---|
| `model.xml` | Standalone MuJoCo MJCF (tank body + 8 convex hulls + 3 deformable `<flexcomp>` skirts + 3 clip bosses + `-X` bolster + 69 `<connect>` constraints), centered at `(0, 0, 0)`, `+Z` up |
| `scene.xml` | Ready-to-preview MuJoCo / MuJoCo Studio tabletop scene (`<include file="model.xml"/>` + IBL + 5 inspection cameras) |
| `../sx12_tank_with_flash_v2.mjz` | Single-file MuJoCo 4.x `.mjz` archive (`mujoco.MjSpec.from_file("sx12_tank_with_flash_v2.mjz").compile()`) |
| `tank_flash_physics.py` | Zero-dependency runtime physics module (spatially-zoned shell stiffness, directional & sequential `-X` clip lock, viscoelastic pull-speed-coupled `+X` ear neck, Warm/Cooled switch) |
| `tank_meta.json` | Clean CAD metadata (mass, inertia, bounding box, thick zones, clip coordinates & normals, ear neck bridges) |
| `export_3d/sx12_tank_with_flash_v2.glb` | Combined PBR glTF 2.0 binary (`+Y` up, embedded albedo + normal maps) for macOS Quick Look, Blender, or Isaac Sim |
| `meshes/` | 16 V2 `.obj` meshes (visual tank, 8 convex hulls, 3 flex grids, 2 clip boss visuals + 2 robot-only hulls, `-X` bolster) |
| `textures/` | 12 V2 `.png` PBR maps (`1024×1024` / `512×512` zero-noise mold-zoned albedo/normal/roughness + studio IBL) |

## Quick Start

### 1. Preview in MuJoCo / MuJoCo Studio
```bash
python -m mujoco.viewer --mjcf=scene.xml
# or load the single-file .mjz in MuJoCo 4.x Python / Studio:
python -c "import mujoco; m = mujoco.MjSpec.from_file('../sx12_tank_with_flash_v2.mjz').compile(); print(m.nbody, m.nflex)"
```
> Press `Shift+4` in MuJoCo viewer to toggle the 3 red CAD Omega-keyhole clip diagnostic sites.

### 2. Simulate with Full V2 Clip Lock & Viscoelastic Fracture in Python
```python
import mujoco
from tank_flash_physics import TankFlashPhysics

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
phys = TankFlashPhysics(model, data, "tank_meta.json")
phys.reset(thermal_state="warm")  # or "cooled"

for _ in range(1000):
    mujoco.mj_step(model, data)
    phys.step_fracture()

print(phys.get_status())
```

## Key Calibrated Specifications

- **Masses**: Tank body `6.20 kg` + `-Y` long flash `1.63 kg` + `+X` fragile ear `0.17 kg` + `+Y` short flash `1.10 kg` = `9.10 kg` gross.
- **Shell Stiffness (spatially zoned)**: inner hinge `1.0×`, corrugated outer tray `4.2×` bending / `2.0×` stiffness, parison tail `2.2×` / `1.25×` (Cooled: `×1.18` bending / `×1.35` stiffness).
- **3 CAD Omega-Keyhole Clips (`-Y`)**:
  - Perpendicular peel: `38 N` (Warm) / `58 N` (Cooled).
  - In-plane shear lock: `2.0×`; wrong-side `-X` sequential lock (until `front_apron >= 50%` peeled): `3.6×` (`>135 N`).
- **`+X` Fragile Ear Neck (rate-dependent viscoelastic)**:
  - Slow pull (`v <= 0.14 m/s`): `0.62×` (`~7.1 N` warm) -> premature neck snap.
  - Fast continuous flip (`v >= 0.34 m/s`): `3.00×` (`~34.5 N` warm) -> neck stays intact.
- **`+Y` Short Flash**: light-effort `0.58×` peel (no clips).
- **Collision Bitmasks**: Tank hulls `contype=4, conaffinity=7`; Flash flex `contype=8, conaffinity=3`; Clip boss hulls `contype=8, conaffinity=1` (robot-only); Tabletop `contype=2, conaffinity=15`.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    # 9. Build portable zip archive right beside out_dir
    zip_path = out_dir.parent / f"{out_dir.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=str(Path(out_dir.name) / p.relative_to(out_dir)))

    print(f"[export] Standalone folder : {out_dir}")
    print(f"[export] MuJoCo .mjz       : {mjz_path} ({mjz_path.stat().st_size / 1e6:.2f} MB)")
    print(f"[export] Combined PBR .glb : {glb_path} ({glb_path.stat().st_size / 1e6:.2f} MB)")
    print(f"[export] Portable .zip     : {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")
    print(f"[export] Meshes copied     : {len(list(meshes_dir.glob('*')))}")
    print(f"[export] Textures copied   : {len(list(tex_dir.glob('*')))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--assets",
        default="/Users/leopoldfitz/Documents/GitHub/RLinf/feibian/tank_deflash/assets",
    )
    ap.add_argument(
        "--out",
        default="/Users/leopoldfitz/Documents/GitHub/RLinf/feibian/sx12_tank_with_flash_v2",
    )
    args = ap.parse_args()
    export_asset(Path(args.assets), Path(args.out))


if __name__ == "__main__":
    main()
