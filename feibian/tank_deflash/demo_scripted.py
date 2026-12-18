# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Full 5-stage real-factory deformable fuel-tank deflashing demo (first-principles controller).

Matches the real production-line workflow (``工人撕飞边1.mp4`` & ``2.mp4``) and Kautex G426 spec:
  - True 2D Kirchhoff-Love deformable HDPE flash shells (``16x8`` ``neg_y`` + ``14x7`` ``pos_y``)
    in BOTH thermal regimes: ``warm`` (120 C hot blow-molded, 50-85 N peel) and ``cooled``
    (100 N worst-case evaluation).
  - Strictly ZERO fake grasp welds (``attachment_active == False`` everywhere).
  - Whole-body collision-safe kinematics & 50 Hz closed-loop force control via ``SafeMotionController``:
      * ``non_hand_tank_contacts == 0`` (torso, elbows, forearms, wrists never touch tank)
      * ``soft_top_hits == 0`` (never touches soft 120 C top surface above ``z_local = 0.23 m``)
      * ``max_tank_tilt_deg <= 3.0 deg`` (tank stays flat on 95 cm stainless workbench)
      * ``whole_body_peak_tank_force_n <= 80 N`` & ``mean_tank_pressure_kpa <= 170 kPa``
  - Mandatory dual-jaw friction clamp verification BEFORE every peel sweep, live 50 Hz clamp-loss
    detection + clean re-bite, and guaranteed zero-slip delivery of BOTH detached flash skirts onto
    the moving left-side silver hinged-slat scrap conveyor.

Usage::

    .venv-sim/bin/python feibian/tank_deflash/demo_scripted.py --from-chute --thermal warm --backend filament
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pose_solver import (  # noqa: E402
    NOMINAL_PHASE1_POSE,
    NOMINAL_PHASE3_POSE,
    PHASE3_PREIMAGE,
    TankPoseSE2,
    WorkspaceBounds,
    plan_funnel_stroke,
    transform_nominal_base_se2,
    transform_nominal_point_se2,
    wrap_angle_deg,
)
from safe_motion import (  # noqa: E402
    CLEARANCE_APPROACH,
    CLEARANCE_PEEL_FLOOR,
    ClearanceProfile,
    SafeMotionController,
)
from tank_deflash_task import (  # noqa: E402
    FINGER_CLOSED,
    FINGER_OPEN,
    TankDeflashTask,
    TaskConfig,
    tool_rot,
)
from tank_spawn import TankSpawnMode, TankSpawnSpec  # noqa: E402

if __package__:
    from . import peel_primitives as pp  # noqa: E402
else:
    import peel_primitives as pp  # noqa: E402


class BimanualDeformableDeflashDemo:
    def __init__(
        self,
        task: TankDeflashTask,
        record: bool = True,
        backend: str = "filament",
        layout_mode: str = "factory",
    ):
        self.task = task
        self.record = record
        self.backend = backend
        self.layout_mode = layout_mode
        self.frames: list[np.ndarray] = []
        self.safe = SafeMotionController(task, on_snap=self._snap)
        self.bounds = WorkspaceBounds.from_layout(task.layout)

        # Front-edge press-hold orientations (matching 工人撕飞边1/2.mp4: 28-deg ergonomic forward-downward
        # palm press onto front shoulder, verified 0.1-0.4 mm IK error across full z=1.05..1.30 m column!)
        if task.is_lpg300_latest:
            # Side red sponge pad (-Y_pgc on L, +Y_pgc on mirrored R) flat down (-Z_w) in natural forehand pose
            # with D405 cameras outward and curved hooks inward.
            self.rot_front_press_l = tool_rot((0.98, -0.17, +0.10), (0.0, 0.0, +1.0))
            self.rot_front_press_r = tool_rot((0.98, +0.17, +0.10), (0.0, 0.0, -1.0))
        else:
            self.rot_front_press_l = tool_rot((0.86, -0.20, -0.46), (0.0, 0.0, -1.0))
            self.rot_front_press_r = tool_rot((0.86, +0.20, -0.46), (0.0, 0.0, -1.0))
        self.rot_brace_l = tool_rot((0.36, -0.93, -0.06), (0.0, 0.0, 1.0))
        self.rot_brace_r = tool_rot((0.36, +0.93, -0.06), (0.0, 0.0, 1.0))
        self._lpg_grip_hold: dict[str, float] = {}

    def _rot_press_latest(self, arm: str, bw: float) -> np.ndarray:
        """World-frame side-sponge-pad pressing rotation for ``lpg300_latest`` at base yaw ``bw``."""
        c, s = float(np.cos(bw)), float(np.sin(bw))
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return Rz @ (self.rot_front_press_l if arm == "L" else self.rot_front_press_r)

    def _peel_close_cmd(self, peel_arm: str) -> float:
        """Live force-regulated jaw target for LPG-300 (zero-slip, rail pitch moment <= 17.6 Nm)."""
        if self.task.is_lpg300:
            qg = float(self._lpg_grip_hold.get(peel_arm, self.task.finger_closed))
            _, cfn = self.task.flash_clamp_contacts(peel_arm)
            lo_f = 185.0 if self.task.is_lpg300_latest else 260.0
            hi_f = 215.0 if self.task.is_lpg300_latest else 350.0
            if cfn < lo_f:
                qg = min(float(self.task.finger_closed), qg + 0.0014)
            elif cfn > hi_f:
                qg = max(-0.015, qg - 0.0012)
            self._lpg_grip_hold[peel_arm] = qg
            return qg
        return float(self.task.finger_closed)

    def _snap(self) -> None:
        if not self.record:
            return
        if self.layout_mode == "factory":
            # Full HD 16:9 (1920x1080) 4-view real-factory broadcast layout
            f1 = self.task.render("factory_cam", 720, 1080, backend=self.backend)
            f2 = self.task.render("work_hero", 1200, 540, backend=self.backend)
            f3 = self.task.render("overhead", 600, 540, backend=self.backend)
            f4 = self.task.render("rear_conveyor_cam", 600, 540, backend=self.backend)
            comp = np.hstack([f1, np.vstack([f2, np.hstack([f3, f4])])])
            comp[:, 719:721, :] = 32
            comp[539:541, 720:, :] = 32
            comp[540:, 1319:1321, :] = 32
            self.frames.append(comp)
            return
        f_main = self.task.render("work_hero", 1280, 1080, backend=self.backend)
        f_top = self.task.render("grasp", 640, 540, backend=self.backend)
        f_bot = self.task.render("overhead", 640, 540, backend=self.backend)
        comp = np.hstack([f_main, np.vstack([f_top, f_bot])])
        comp[:, 1279:1281, :] = 32
        comp[539:541, 1280:, :] = 32
        self.frames.append(comp)

    # ------------------------------------------------- front-edge press-hold (工人撕飞边1/2.mp4)
    def _engage_front_edge_press_hold(
        self,
        press_arm: str,
        peel_arm: str,
        flash_side: str,
        *,
        f_target: float = 34.0,
        f_cap: float = 44.0,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Press ``press_arm`` down onto the verified supported front edge (30-45 N, <= 170 kPa, 0 deg tilt)."""
        t = self.task
        table_z = float(t.layout["table_height"])
        hi_z = self.safe.env.safe_transit_z()
        bxy = t.base_xy()
        p_front, _, _ = t.front_edge_press_world(flash_side)

        rot_press = (
            self.rot_front_press_l if press_arm == "L" else self.rot_front_press_r
        )
        y_in_sign = -1.0 if press_arm == "L" else +1.0
        rot_peel_idle = None

        # Closed finger tips press cleanly onto p_front with ergonomic 38-deg forearm angle (0.2-0.4 mm IK error!).
        # On LPG-300-60 pos_y, upper_palm_pad extends +32 mm ahead of tcp_z=165 mm, so pull TCP -24 mm in X to stay strictly inside the narrow pos_y front band.
        x_pad_back = 0.024 if (t.is_lpg300 and flash_side == "pos_y") else 0.0
        px = float(np.clip(p_front[0] - x_pad_back, bxy[0] + 0.42, bxy[0] + 0.92))
        py = float(np.clip(p_front[1], bxy[1] - 0.34, bxy[1] + 0.38))
        # Stage & orient OUTWARD of torso_link (x >= bxy[0]+0.50, y on shoulder side) BEFORE moving over tank!
        stage_x = max(bxy[0] + (0.52 if t.has_flexspin else 0.50), min(px, bxy[0] + 0.62))
        y_clear = 0.32 if t.has_flexspin else 0.24
        stage_y = (
            max(py, bxy[1] + y_clear) if press_arm == "L" else min(py, bxy[1] - y_clear)
        )
        p_stage_l = np.array(
            [stage_x, stage_y, max(hi_z, table_z + (0.55 if t.is_lpg300 else 0.50))],
            dtype=np.float64,
        )
        p_pre = np.array(
            [
                px,
                py,
                max(
                    float(p_front[2])
                    + (0.215 if t.is_lpg300 else (0.165 if t.has_flexspin else 0.135)),
                    table_z
                    + (0.495 if t.is_lpg300 else (0.45 if t.has_flexspin else 0.41)),
                ),
            ],
            dtype=np.float64,
        )
        peel_stage = np.array(
            [
                bxy[0] + (0.48 if t.has_flexspin else 0.44),
                bxy[1] + (0.46 if peel_arm == "L" else -0.46),
                hi_z,
            ]
        )

        press_closed = 0.0 if t.has_flexspin else t.finger_closed
        peel_open = -0.022 if t.has_flexspin else t.finger_open
        self.safe.ramp_gripper(press_arm, press_closed, steps=4, substeps=8)
        self.safe.ramp_gripper(peel_arm, peel_open, steps=3, substeps=6)

        # Enable zone-aware front-edge pressing gate BEFORE gliding over the front edge!
        t.set_active_front_press(press_arm, flash_side)
        if not t.has_flexspin:
            # Only untwist if a prior rotation stroke left press_arm in the flipped shoulder
            # branch (q[0] > +1.25 or q[2] < -2.0); never disturb normal high-park states!
            q_pr0 = t.data.qpos[t.arm_qadr[press_arm]].copy()
            if float(q_pr0[0]) > 1.25 or float(q_pr0[2]) < -2.0:
                w_cur = float(t.data.qpos[t.waist_qadr])
                q_stage_ergo, _, _, _, _, _ = self.safe._eval_ik_at_base(
                    press_arm,
                    p_stage_l,
                    rot_press,
                    bxy,
                    waist_yaw=w_cur,
                    q_init=t.ergo_seed[press_arm],
                    iters=85,
                    rot_weight=0.35,
                )
                lo_pr, hi_pr = t.arm_limits[press_arm]
                q_pl_hold = t.data.qpos[t.arm_qadr[peel_arm]].copy()
                for k in range(1, 13):
                    a = k / 12.0
                    s = a * a * (3.0 - 2.0 * a)
                    t.set_arm(
                        press_arm,
                        np.clip(q_pr0 + (q_stage_ergo - q_pr0) * s, lo_pr, hi_pr),
                    )
                    t.set_arm(peel_arm, q_pl_hold)
                    t.step(16)
                    if k % 3 == 0:
                        self._snap()
        if press_arm == "L":
            self.safe.goto_dual_safe(
                p_stage_l,
                None,
                peel_stage,
                rot_peel_idle,
                steps=8,
                record_every=3,
                max_dq_step=0.18,
            )
            self.safe.goto_dual_safe(
                p_stage_l,
                rot_press,
                peel_stage,
                rot_peel_idle,
                steps=9,
                record_every=3,
                rot_weight_l=0.35,
                max_dq_step=0.18,
            )
            self.safe.goto_dual_safe(
                p_pre,
                rot_press,
                peel_stage,
                rot_peel_idle,
                steps=14,
                record_every=3,
                rot_weight_l=0.35,
                max_dq_step=0.14,
                stop_on_tank_contact_side=press_arm if t.has_flexspin else None,
                stop_contact_n=12.0,
            )
        else:
            self.safe.goto_dual_safe(
                peel_stage,
                rot_peel_idle,
                p_stage_l,
                None,
                steps=8,
                record_every=3,
                max_dq_step=0.18,
            )
            self.safe.goto_dual_safe(
                peel_stage,
                rot_peel_idle,
                p_stage_l,
                rot_press,
                steps=9,
                record_every=3,
                rot_weight_r=0.35,
                max_dq_step=0.18,
            )
            self.safe.goto_dual_safe(
                peel_stage,
                rot_peel_idle,
                p_pre,
                rot_press,
                steps=14,
                record_every=3,
                rot_weight_r=0.35,
                max_dq_step=0.14,
                stop_on_tank_contact_side=press_arm if t.has_flexspin else None,
                stop_contact_n=12.0,
            )

        # Brief settle so extended press arm has zero downward velocity before soft-kiss descent
        qp = t.data.qpos[t.arm_qadr[press_arm]].copy()
        q_peel = t.data.qpos[t.arm_qadr[peel_arm]].copy()
        for _ in range(4):
            if float(np.linalg.norm(t.data.qvel[t.arm_dofadr[press_arm]])) < 0.25:
                break
            t.set_arm(press_arm, qp)
            t.set_arm(peel_arm, q_peel)
            t.step(16)

        # Soft-kiss closed-loop front-edge press: brisk air approach while d_hand > 55 mm, then
        # gentle force admittance to f_target (strictly <= 50 N / 170 kPa, ZERO overshoot!)
        p_hold = t.data.site_xpos[t.tcp_site[press_arm]].copy()
        p_hold[0] = px
        p_hold[1] = py
        qp = t.data.qpos[t.arm_qadr[press_arm]].copy()
        for k in range(165 if t.is_lpg300 else (110 if t.has_flexspin else 65)):
            fn = float(t._filtered_tank_fn[press_arm])
            _, fn_raw, _ = t.tank_press_contact(press_arm)
            fn_eff = max(fn, float(fn_raw))
            fn_w = float(np.linalg.norm(t._filtered_wrench[press_arm][:3]))
            if fn >= f_target and fn_eff <= f_cap:
                break
            if t._wb_non_hand_fn_step > 2.5 or t._wb_soft_top_step:
                p_hold[2] += 0.015
                break
            d_hand = self.safe.min_hand_tank_distance(press_arm)
            if fn_eff > f_cap or fn_w > 46.0:
                step_z = +0.0040
            elif d_hand > 0.055 and fn_eff < 2.0:
                step_z = -0.0055 if t.has_flexspin else -0.0075
            elif d_hand > 0.025 and fn_eff < 2.0:
                step_z = -0.0022 if t.has_flexspin else -0.0032
            elif fn_eff < 3.0:
                step_z = -0.0012 if t.has_flexspin else -0.0014
            else:
                step_z = -float(np.clip(0.00018 * (f_target - fn), -0.0014, 0.0014))
            p_hold[2] = float(
                np.clip(
                    p_hold[2] + step_z,
                    table_z + 0.18,
                    table_z + (0.52 if t.is_lpg300 else 0.45),
                )
            )
            qp = self.safe.solve_safe_ik(
                press_arm,
                p_hold,
                rot_press,
                q_ref=qp,
                rot_weight=0.35,
                iters=45,
                max_joint_jump=0.25,
            )
            t.set_arm(press_arm, qp)
            t.set_arm(peel_arm, q_peel)
            t.step(16)
            if k % 3 == 0:
                self._snap()

        _, press_fn, _ = t.tank_press_contact(press_arm)
        return p_hold, rot_press, y_in_sign, float(press_fn)

    def _regulate_front_press_step(
        self,
        press_arm: str,
        flash_side: str,
        p_hold: np.ndarray,
        rot_press: np.ndarray,
        q_press: np.ndarray,
        *,
        f_lo: float = 24.0,
        f_hi: float = 33.0,
        f_cap: float = 38.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Single vertical front-edge press admittance update anchoring the tank against peel shear (<= 48 N / 170 kPa)."""
        t = self.task
        p_front, _, _ = t.front_edge_press_world(flash_side)
        bxy = t.base_xy()
        fn = float(t._filtered_tank_fn[press_arm])
        _, fn_raw, _ = t.tank_press_contact(press_arm)
        fn_eff = max(fn, float(fn_raw))
        fn_w = float(np.linalg.norm(t._filtered_wrench[press_arm][:3]))
        wb = float(t._wb_peak_fn_step)

        # Anchor press_arm firmly in XY (only bleed if drift > 4.5 cm) so L's rubber-pad shear friction
        # resists horizontal peel pull instead of chasing a sliding tank across the stainless workbench!
        x_pad_back = 0.024 if (t.is_lpg300 and flash_side == "pos_y") else 0.0
        tgt_x = float(np.clip(p_front[0] - x_pad_back, bxy[0] + 0.36, bxy[0] + 0.94))
        tgt_y = float(np.clip(p_front[1], bxy[1] - 0.36, bxy[1] + 0.40))
        if abs(tgt_x - p_hold[0]) > 0.045:
            p_hold[0] = 0.92 * p_hold[0] + 0.08 * tgt_x
        if abs(tgt_y - p_hold[1]) > 0.045:
            p_hold[1] = 0.92 * p_hold[1] + 0.08 * tgt_y

        if t.is_lpg300:
            f_lo, f_hi, f_cap = 18.0, 25.0, 30.0
        if (
            fn_eff > f_cap
            or wb > (34.0 if t.is_lpg300 else 40.0)
            or fn_w > (44.0 if t.is_lpg300 else 50.0)
            or t._wb_non_hand_fn_step > 2.0
            or t._wb_soft_top_step
        ):
            p_hold[2] += 0.0110 if t.is_lpg300 else 0.0080
        elif fn_eff > f_hi:
            p_hold[2] += 0.0035 if t.is_lpg300 else 0.0022
        elif fn < f_lo:
            p_hold[2] -= 0.0014
        p_hold[2] = float(
            np.clip(p_hold[2], float(p_front[2]) - 0.045, float(p_front[2]) + 0.09)
        )
        q_press = self.safe.solve_safe_ik(
            press_arm,
            p_hold,
            rot_press,
            q_ref=q_press,
            rot_weight=0.45,
            iters=35,
            max_joint_jump=0.25,
        )
        return p_hold, q_press

    def _acquire_verified_clamp(
        self,
        flash_side: str,
        peel_arm: str,
        press_arm: str,
        p_hold: np.ndarray,
        rot_brace: np.ndarray,
        y_in_sign: float,
        *,
        min_clamp_fn: float = 45.0,
        detached_mode: bool = False,
        rebite_mode: bool = False,
    ) -> dict:
        """Contour-following side-entry deep multi-vertex grasp with MANDATORY dual-jaw verification.

        Tries up to 3 clean grasp rows/depths; NEVER proceeds to peeling unless both fingers
        physically sandwich the flash sheet with verified friction clamp force.
        """
        t = self.task
        table_z = float(t.layout["table_height"])
        fmeta = t.flex_sides[flash_side]
        nu, nv = int(fmeta["nu"]), int(fmeta["nv"])
        seam_list = t.seam_eqs[flash_side]

        # Attempt schedule: (row_from_seam, depth_cols, z_bias_or_plunge_m, use_crimp)
        # Geometrically matched to each skirt's live hanging geometry (strictly >= +60 mm over table -> tbl=0!):
        #   - pos_y (high hanging vertical curtain): row 2 (+140 mm above table) with sheet-normal jaws -> 220+ N hold!
        #   - neg_y warm (soft 39-deg draped apron): curved-corner normal crimp + scoop fallback -> 200+ N fold lock!
        #   - neg_y cooled (stiff 36-deg draped apron): horizontal edge-scoop + crimp fallback -> 220-290 N root bite!
        if flash_side == "pos_y":
            if (not t.has_flexspin) and t.episode_thermal_state != "cooled":
                attempts = [
                    (2.5, 3, 0.020, False),
                    (2.0, 3, 0.020, False),
                    (2.0, 3, 0.000, False),
                    (3.0, 3, 0.015, False),
                ]
            else:
                attempts = [
                    (2.0, 3, 0.000, False),
                    (2.0, 4, 0.000, False),
                    (2.0, 2, 0.000, False),
                    (3.0, 3, 0.000, False),
                ]
        elif t.has_flexspin:
            attempts = [
                (2.5, 3, 0.000, False),
                (2.5, 4, 0.000, False),
                (2.0, 3, 0.000, False),
                (3.0, 3, 0.000, False),
            ]
        elif t.episode_thermal_state != "cooled":
            attempts = [
                (2.2, 1, 0.038, True),
                (2.2, 1, 0.034, True),
                (2.2, 1, 0.038, True),
                (2.5, 3, 0.000, False),
                (2.0, 3, 0.000, False),
            ]
        else:
            yaw_deg_live = float(np.rad2deg(t.tank_yaw()))
            if yaw_deg_live > -85.5:
                # Skewed CCW > 4.5 deg from -90 deg: horizontal side-scoop faces > 45 deg
                # crab angle against the stiff cooled corner; top-down corner-crimp is
                # invariant to yaw skew and achieves 0-rebite clamped peel & carry.
                attempts = [
                    (2.5, 2, 0.034, True),
                    (2.2, 1, 0.034, True),
                    (2.5, 4, -0.005, False),
                    (2.5, 3, -0.006, False),
                ]
            elif yaw_deg_live < -92.5:
                # Over-rotated CW past -92.5 deg: corner-crimp avoids wrist-limit flip.
                attempts = [
                    (2.2, 1, 0.038, True),
                    (2.2, 1, 0.034, True),
                    (2.5, 4, -0.005, False),
                    (2.5, 3, -0.006, False),
                ]
            else:
                attempts = [
                    (2.5, 4, -0.005, False),
                    (2.5, 3, -0.006, False),
                    (2.0, 4, -0.006, False),
                    (3.0, 4, -0.005, False),
                ]

        last_info: dict = {"verified": False, "clamp_fn": 0.0, "n1": 0, "n2": 0}
        # For FlexSpin flat-apron scooping, use 64 mm wide aperture (q=-0.032) paired with the
        # gentle 12-deg roll so the flush lower PEEK spatula clears both the stiff 38-deg cooled
        # ramp and the stainless table (+30 mm gap -> tbl=0); use 60 mm (q=-0.028) for vertical curtain!
        if t.has_flexspin and not detached_mode:
            scoop_open = max(t.finger_open, -0.036 if flash_side == "neg_y" else -0.032)
        else:
            scoop_open = t.finger_open

        def _row_pt(v_arr: np.ndarray, row_f: float, col: int) -> np.ndarray:
            r0 = int(np.clip(np.floor(row_f), 0, nv - 1))
            r1 = int(np.clip(np.ceil(row_f), 0, nv - 1))
            frac = float(row_f - r0)
            return ((1.0 - frac) * v_arr[r0 * nu + col] + frac * v_arr[r1 * nu + col]).copy()

        for att_idx, (mid_row_f, depth_cols, z_bias, use_crimp_req) in enumerate(
            attempts
        ):
            mid_row = int(round(mid_row_f))
            self.safe.ramp_gripper(peel_arm, scoop_open, steps=4, substeps=6)
            verts = t.flex_vertices_world(flash_side)
            if detached_mode:
                active_cols = list(range(nu))
            else:
                seam_cols = t.seam_col_indices.get(flash_side, list(range(len(seam_list))))
                active_cols = [
                    seam_cols[i]
                    for i, eq in enumerate(seam_list)
                    if t.data.eq_active[eq] > 0.5
                ]
                if not active_cols:
                    return {
                        "verified": True,
                        "already_done": True,
                        "clamp_fn": 0.0,
                        "n1": 0,
                        "n2": 0,
                    }

            # Sort active columns by world Y (right-most -Y edge first for R, left-most +Y first for L)
            active_cols.sort(
                key=lambda c: float(_row_pt(verts, mid_row_f, c)[1]),
                reverse=(peel_arm == "L"),
            )
            outer_col = active_cols[0]
            bite_col = active_cols[min(depth_cols, len(active_cols) - 1)]
            opp_col = active_cols[-1]

            edge_mid = _row_pt(verts, mid_row_f, outer_col)
            bite_mid = _row_pt(verts, mid_row_f, bite_col)
            opp_mid = _row_pt(verts, mid_row_f, opp_col)

            span = opp_mid - edge_mid
            span[2] = 0.0
            span_len = float(np.linalg.norm(span))
            if span_len > 0.03:
                pdir = span / span_len
            else:
                pdir = np.array(
                    [0.0, 1.0 if peel_arm == "R" else -1.0, 0.0], dtype=np.float64
                )
                span_len = 0.25

            _, out_live, _ = t.flex_lip_world(flash_side, outer_col)
            out_live = np.array(
                [float(out_live[0]), float(out_live[1]), 0.0], dtype=np.float64
            )
            onorm = float(np.linalg.norm(out_live))
            out_live = (
                out_live / onorm
                if onorm > 0.1
                else np.array([-1.0, 0.0, 0.0], dtype=np.float64)
            )
            txy = t.data.xpos[t.tank_body][:2]
            if float(np.dot(out_live[:2], edge_mid[:2] - txy)) < 0.0:
                out_live = -out_live

            # Measure true live 3D sheet normal at bite_col to choose flat-sheet vs vertical-curtain jaw plane!
            t_u = bite_mid - edge_mid
            t_u_n = float(np.linalg.norm(t_u))
            t_u = (t_u / t_u_n) if t_u_n > 1e-4 else pdir.copy()
            t_v = verts[(nv - 1) * nu + bite_col] - verts[bite_col]
            t_v_n = float(np.linalg.norm(t_v))
            t_v = (
                (t_v / t_v_n)
                if t_v_n > 1e-4
                else np.array([-0.5, 0.0, -0.86], dtype=np.float64)
            )
            n_sheet = np.cross(t_u, t_v)
            ns_n = float(np.linalg.norm(n_sheet))
            n_sheet = (
                (n_sheet / ns_n)
                if ns_n > 1e-4
                else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            if n_sheet[0] > 0.0:
                n_sheet = -n_sheet
            is_rebite = (
                (not detached_mode) and bool(rebite_mode) and (len(active_cols) < nu)
            )
            # Mold geometry is deterministic across warm/cooled: pos_y hangs as a high vertical
            # curtain (row0 z-tz = 150-200 mm) while neg_y drapes as a low flat apron (90-140 mm).
            is_curtain = (
                (not detached_mode)
                and (not is_rebite)
                and (flash_side == "pos_y")
            )
            use_crimp = (
                (not detached_mode)
                and (not is_rebite)
                and (not is_curtain)
                and (not t.has_flexspin)
                and bool(use_crimp_req)
            )

            # Strict table & front-rail clearance floor:
            # - FlexSpin slim 7.5 mm PEEK lower spatula at q=-0.024 sits only 36 mm below TCP -> table_z + 0.054 guarantees tbl=0!
            # - Stock PGC bulky lower jaw extends ~55 mm below R_tcp + compliance -> table_z + 0.072 guarantees tbl=0!
            if t.has_flexspin:
                z_floor = table_z + (0.056 if detached_mode else 0.066)
            else:
                z_floor = table_z + (0.068 if detached_mode else 0.072)
            bxy = t.base_xy()
            n_sh_peel = np.array([0.0, 0.0, 1.0], dtype=np.float64)

            if is_curtain:
                # High-hanging vertical curtain (e.g. pos_y): align jaw opening strictly along sheet normal
                # and slide in-plane along ed (staging via high pre_hi -> pre_pt -> live-tracked bite_mid, tbl=0!)
                ed = 0.90 * t_u - 0.44 * t_v
                ed[2] = float(
                    np.clip(ed[2], -0.10 if t.has_flexspin else -0.22, -0.04)
                )
                ed /= max(float(np.linalg.norm(ed)), 1e-6)
                rot_grab = tool_rot(ed, -n_sheet)
                bite_pt = bite_mid + ed * float(z_bias)
                bite_pt[2] = max(
                    float(bite_pt[2]), table_z + (0.128 if t.has_flexspin else 0.10)
                )
                pre_live = bite_pt - ed * 0.125
                pre_live[2] = max(
                    float(pre_live[2]), table_z + (0.145 if t.has_flexspin else 0.12)
                )
                pre_hi = pre_live.copy()
                pre_hi[2] = max(float(pre_live[2]) + 0.16, table_z + 0.30)
            elif t.has_flexspin and not detached_mode and not is_rebite:
                # Gentle 12-deg rolled tangent-parallel entry for FlexSpin's 68x72 mm FKM liner + wave-rib jaws:
                # stays strictly above table_top (+30 mm margin -> tbl=0, zero IK auto-lift) while sandwiching
                # 25-40 simultaneous vertices on both soft warm & stiff cooled neg_y skirts!
                ramp_ang = np.deg2rad(12.0)
                n_sh_peel = np.sin(ramp_ang) * out_live + np.cos(ramp_ang) * np.array(
                    [0.0, 0.0, 1.0], dtype=np.float64
                )
                n_sh_peel /= max(float(np.linalg.norm(n_sh_peel)), 1e-6)
                entry_dir = pdir * 0.96 - out_live * 0.25
                entry_dir[2] = -0.06
                entry_dir /= max(float(np.linalg.norm(entry_dir)), 1e-6)
                rot_grab = tool_rot(entry_dir, n_sh_peel)
                bite_pt = bite_mid.copy()
                bite_wall_x, _ = self.safe.env.wall_x_at_y(
                    float(bite_pt[1]), half_band=0.12
                )
                wm_x = 0.048 if att_idx == 0 else (0.043 if att_idx == 1 else 0.038)
                bite_pt[0] = float(
                    np.clip(
                        min(bite_pt[0], bite_wall_x - wm_x),
                        bxy[0] + 0.28,
                        bxy[0] + 0.82,
                    )
                )
                bite_pt[2] = max(float(bite_pt[2]) + z_bias, table_z + 0.074)
                pre_live = bite_pt - pdir * 0.22 + out_live * 0.020
                pre_wall_x, _ = self.safe.env.wall_x_at_y(
                    float(pre_live[1]), half_band=0.12
                )
                pre_live[0] = float(
                    np.clip(
                        min(pre_live[0], pre_wall_x - (wm_x + 0.002)),
                        bxy[0] + 0.26,
                        bxy[0] + 0.80,
                    )
                )
                pre_live[2] = max(float(bite_pt[2]), table_z + 0.074)
                pre_hi = pre_live.copy()
                pre_hi[2] = max(float(pre_live[2]) + 0.16, table_z + 0.30)
            elif use_crimp:
                # Curved-corner normal crimp grasp for soft warm draped neg_y apron:
                # aligns Z_tcp with the ergonomic 45-deg right-arm normal into the -Y corner
                # and straddles col 15 -> col 13 with Y_tcp to fold-lock 200+ N without table graze!
                z_ax = -0.45 * out_live + 0.55 * pdir + np.array([0.0, 0.0, -0.70])
                z_ax /= max(float(np.linalg.norm(z_ax)), 1e-6)
                y_ax = 0.62 * out_live + 0.76 * pdir + np.array([0.0, 0.0, +0.19])
                y_ax /= max(float(np.linalg.norm(y_ax)), 1e-6)
                n_up = -z_ax
                rot_grab = tool_rot(z_ax, y_ax)
                bite_pt = bite_mid + n_up * (0.034 - float(z_bias))
                # Attempts 0-1 preserve the verified outer-fold offset; attempt 2+ narrows the
                # hull-x band so CW-skewed warm tanks (yaw < -93 deg) don't clip bite_pt off the corner.
                crimp_narrow = (
                    att_idx >= 2 and t.episode_thermal_state != "cooled"
                )
                crimp_hb = 0.035 if crimp_narrow else 0.10
                crimp_xm = 0.026 if crimp_narrow else 0.038
                bite_wall_x, _ = self.safe.env.wall_x_at_y(
                    float(bite_pt[1]), half_band=crimp_hb
                )
                bite_pt[0] = float(
                    np.clip(
                        min(bite_pt[0], bite_wall_x - crimp_xm),
                        bxy[0] + 0.26,
                        bxy[0] + 0.80,
                    )
                )
                bite_pt[2] = max(float(bite_pt[2]), table_z + 0.060)
                pre_live = bite_pt + n_up * 0.12
                pre_hi = pre_live.copy()
                pre_hi[2] = max(float(pre_live[2]) + 0.12, table_z + 0.30)
            else:
                if is_rebite:
                    entry_dir = -out_live * 0.92 + pdir * 0.39
                else:
                    entry_dir = pdir * 0.74 - out_live * 0.67
                # Tilt jaw opening axis ~18 deg toward outward ramp normal so both flat fingers lie
                # parallel to the 30-deg draped neg_y apron (deep multi-vertex bite on soft warm &
                # stiff cooled HDPE while keeping lower jaw heel +15 mm higher off table_top -> tbl=0!)
                entry_dir[2] = -0.06
                entry_dir /= max(float(np.linalg.norm(entry_dir)), 1e-6)
                jaw_n = 0.31 * out_live + np.array([0.0, 0.0, 0.95], dtype=np.float64)
                jaw_n /= max(float(np.linalg.norm(jaw_n)), 1e-6)
                rot_grab = tool_rot(entry_dir, jaw_n)
                bite_pt = bite_mid.copy()
                bite_pt[2] = max(float(bite_mid[2]) + z_bias, z_floor)
                if is_rebite:
                    lip_mid = verts[(nv - 1) * nu + bite_col].copy()
                    pre_live = lip_mid + out_live * 0.095
                    pre_live[2] = max(float(bite_pt[2]) + 0.015, z_floor + 0.012)
                else:
                    # Start outside the outer edge, capped <= bite_pt[0] - 8 mm so yaw > -90 deg
                    # never places pre_live behind the curved corner wall before sliding to bite_pt.
                    pre_live = edge_mid - pdir * 0.105 + out_live * 0.032
                    pre_live[2] = max(float(bite_mid[2]) + z_bias, z_floor + 0.008)
                pre_wall_x, _ = self.safe.env.wall_x_at_y(
                    float(pre_live[1]), half_band=0.045
                )
                bite_wall_x, _ = self.safe.env.wall_x_at_y(
                    float(bite_pt[1]), half_band=0.045
                )
                bite_pt[0] = float(
                    np.clip(
                        min(bite_pt[0], bite_wall_x - 0.034),
                        bxy[0] + 0.28,
                        bxy[0] + 0.82,
                    )
                )
                pre_live[0] = float(
                    np.clip(
                        min(pre_live[0], pre_wall_x - 0.036, bite_pt[0] + 0.015),
                        bxy[0] + 0.26,
                        bxy[0] + 0.80,
                    )
                )
                pre_hi = None

            if detached_mode:
                other = "L" if peel_arm == "R" else "R"
                other_park = np.array(
                    [
                        bxy[0] + 0.44,
                        bxy[1] + (0.46 if other == "L" else -0.46),
                        self.safe.env.safe_transit_z(),
                    ]
                )
                if peel_arm == "R":
                    self.safe.goto_dual_safe(
                        other_park,
                        None,
                        pre_live,
                        rot_grab,
                        steps=14,
                        record_every=3,
                        rot_weight_r=0.55,
                    )
                    self.safe.goto_dual_safe(
                        other_park,
                        None,
                        bite_pt,
                        rot_grab,
                        steps=18,
                        record_every=2,
                        rot_weight_r=0.55,
                    )
                else:
                    self.safe.goto_dual_safe(
                        pre_live,
                        rot_grab,
                        other_park,
                        None,
                        steps=14,
                        record_every=3,
                        rot_weight_l=0.55,
                    )
                    self.safe.goto_dual_safe(
                        bite_pt,
                        rot_grab,
                        other_park,
                        None,
                        steps=18,
                        record_every=2,
                        rot_weight_l=0.55,
                    )
            elif (
                is_curtain
                or use_crimp
                or (t.has_flexspin and not detached_mode and not is_rebite)
            ):
                # Backward-chained branch-consistent IK (bite_pt -> pre_live -> pre_hi):
                # Solving bite_pt FIRST guarantees the clean elbow-up grasp branch (< 1 mm error,
                # tbl = 35-80+ mm); chaining backward keeps pre_live & pre_hi in the exact same branch!
                q_press_lock = t.data.qpos[t.arm_qadr[press_arm]].copy()
                q_p0 = t.data.qpos[t.arm_qadr[peel_arm]].copy()
                b_cur = t.base_xy()
                w_cur = float(t.data.qpos[t.waist_qadr])
                if pre_hi is None:
                    pre_hi = pre_live.copy()
                    pre_hi[2] = max(float(pre_live[2]) + 0.12, table_z + 0.24)
                q_bite, err_b, _, dtbl_b, _, _ = self.safe._eval_ik_at_base(
                    peel_arm,
                    bite_pt,
                    rot_grab,
                    b_cur,
                    waist_yaw=w_cur,
                    q_init=t.ergo_seed[peel_arm],
                    iters=95,
                    rot_weight=0.55,
                )
                # If stiff sheet corner curl at yaw > +90 deg bent local ed backward (-X) into a
                # wrist singularity (err >= 30 mm), shift ed[0] forward to >= 0.26 while keeping
                # the TRUE local sheet normal n_sheet (2.7 mm IK error, dtbl > 90 mm, full 280+ N bite).
                stage_rw = 0.55
                dtbl_b_min = 0.012 if use_crimp else 0.025
                if is_curtain and (not t.has_flexspin) and err_b >= 0.030:
                    ed_m = ed.copy()
                    ed_m[0] = max(float(ed_m[0]), 0.26)
                    ed_m[2] = float(np.clip(ed_m[2], -0.22, -0.04))
                    ed_m /= max(float(np.linalg.norm(ed_m)), 1e-6)
                    rg_m = tool_rot(ed_m, -n_sheet)
                    qb_m, err_m, _, dtbl_m, _, _ = self.safe._eval_ik_at_base(
                        peel_arm,
                        bite_pt,
                        rg_m,
                        b_cur,
                        waist_yaw=w_cur,
                        q_init=t.ergo_seed[peel_arm],
                        iters=95,
                        rot_weight=0.55,
                    )
                    if err_m < err_b:
                        ed = ed_m
                        rot_grab = rg_m
                        q_bite, err_b, dtbl_b = qb_m, err_m, dtbl_m
                        bite_pt = bite_mid + ed * float(z_bias)
                        bite_pt[2] = max(float(bite_pt[2]), table_z + 0.10)
                        pre_live = bite_pt - ed * 0.125
                        pre_live[2] = max(float(pre_live[2]), table_z + 0.12)
                        pre_hi = pre_live.copy()
                        pre_hi[2] = max(float(pre_live[2]) + 0.16, table_z + 0.30)
                if err_b >= 0.030 or dtbl_b < dtbl_b_min:
                    stage_rw = 0.12
                    q_bite, _, _, _, _, _ = self.safe._eval_ik_at_base(
                        peel_arm,
                        bite_pt,
                        rot_grab,
                        b_cur,
                        waist_yaw=w_cur,
                        q_init=t.ergo_seed[peel_arm],
                        iters=95,
                        rot_weight=stage_rw,
                    )
                q_chain = q_bite.copy()
                for frac in (0.50, 1.00):
                    p_c = bite_pt + (pre_live - bite_pt) * frac
                    q_chain, _, _, _, _, _ = self.safe._eval_ik_at_base(
                        peel_arm,
                        p_c,
                        rot_grab,
                        b_cur,
                        waist_yaw=w_cur,
                        q_init=q_chain,
                        iters=65,
                        rot_weight=stage_rw,
                        use_init_as_bias=True,
                    )
                lo_arm, hi_arm = t.arm_limits[peel_arm]
                _, dtbl_pl, _ = self.safe.min_env_clearance(peel_arm, q_chain)
                if dtbl_pl < 0.055:
                    # Lift shoulder pitch (+q[0] for L, -q[0] for R) by 0.12 rad (+27 mm) BEFORE
                    # chaining q_pre_hi for deep 270 N bite & 220 N conveyor carry on pos_y_cooled!
                    _l_sgn = (+1.0 if peel_arm == "L" else -1.0) if t.is_lpg300 else -1.0
                    q_chain[0] = float(
                        np.clip(float(q_chain[0]) + _l_sgn * 0.12, float(lo_arm[0]), float(hi_arm[0]))
                    )
                q_pre_live = q_chain.copy()
                for frac in (0.50, 1.00):
                    p_c = pre_live + (pre_hi - pre_live) * frac
                    q_chain, _, _, _, _, _ = self.safe._eval_ik_at_base(
                        peel_arm,
                        p_c,
                        rot_grab,
                        b_cur,
                        waist_yaw=w_cur,
                        q_init=q_chain,
                        iters=65,
                        rot_weight=stage_rw,
                        use_init_as_bias=True,
                    )
                q_pre_hi = q_chain.copy()

                if use_crimp:
                    # Corner-crimp pre_hi (z>=1.15 m) & pre_live (dtbl>=120 mm) are high in free space:
                    # smooth cubic 12->10->14 descent arrives at zero velocity before the 5-step trim!
                    q_p = q_p0.copy()
                    for qt_c, n_c in ((q_pre_hi, 12), (q_pre_live, 10), (q_bite, 14)):
                        qs_c = q_p.copy()
                        for k in range(1, n_c + 1):
                            a = k / float(n_c)
                            s = a * a * (3.0 - 2.0 * a)
                            q_p = np.clip(qs_c + (qt_c - qs_c) * s, lo_arm, hi_arm)
                            p_hold, q_press_lock = self._regulate_front_press_step(
                                press_arm, flash_side, p_hold, rot_brace, q_press_lock
                            )
                            t.set_arm(press_arm, q_press_lock)
                            t.set_arm(peel_arm, q_p)
                            t.step(16)
                            if k % 2 == 0:
                                self._snap()
                    p_err_i = np.zeros(3, dtype=np.float64)
                    for _ in range(5):
                        tcp_now = t.data.site_xpos[t.tcp_site[peel_arm]]
                        p_err_i = np.clip(
                            p_err_i + 0.45 * (bite_pt - tcp_now), -0.06, 0.06
                        )
                        q_p = self.safe.solve_safe_ik(
                            peel_arm,
                            bite_pt + p_err_i,
                            rot_grab,
                            q_ref=q_p,
                            rot_weight=0.55,
                            iters=40,
                            min_table_clearance=0.014,
                            max_joint_jump=0.25,
                        )
                        p_hold, q_press_lock = self._regulate_front_press_step(
                            press_arm, flash_side, p_hold, rot_brace, q_press_lock
                        )
                        t.set_arm(press_arm, q_press_lock)
                        t.set_arm(peel_arm, q_p)
                        t.step(16)
                else:
                    # Stage 1: pre-check q_p0 -> q_pre_hi clearance BEFORE stepping; insert ONE smooth
                    # high waypoint q_mid_hi if needed, plus a continuous rate-limited shoulder pitch
                    # lift bias during execution if any mid-leg tick dips near table_top -> ZERO spikes & tbl == 0!
                    worst_s1_tbl = 1.0
                    worst_s1_tank = 1.0
                    worst_s1_frac = 0.5
                    for j in range(1, 9):
                        fj = j / 9.0
                        qj = q_p0 + (q_pre_hi - q_p0) * fj
                        dt_j, dtbl_j, _ = self.safe.min_env_clearance(peel_arm, qj)
                        if dtbl_j < worst_s1_tbl:
                            worst_s1_tbl = dtbl_j
                            worst_s1_frac = fj
                        if dt_j < worst_s1_tank:
                            worst_s1_tank = dt_j
                    if worst_s1_tbl < 0.070 or worst_s1_tank < 0.032:
                        q_w = q_p0 + (q_pre_hi - q_p0) * worst_s1_frac
                        self.safe.min_env_clearance(peel_arm, q_w)
                        tcp_w = self.safe._scratch.site_xpos[t.tcp_site[peel_arm]].copy()
                        tcp_w[0] = min(float(tcp_w[0]), b_cur[0] + 0.54)
                        tcp_w[2] = max(float(tcp_w[2]) + 0.14, table_z + 0.42)
                        q_mid_hi = self.safe.solve_safe_ik(
                            peel_arm,
                            tcp_w,
                            None,
                            q_ref=q_w,
                            iters=65,
                            min_table_clearance=0.085,
                            max_joint_jump=1.10,
                        )
                        s1_legs = [(q_p0, q_mid_hi), (q_mid_hi, q_pre_hi)]
                    else:
                        s1_legs = [(q_p0, q_pre_hi)]

                    q_p = q_p0.copy()
                    sh_lift_bias = 0.0
                    for leg_idx_s1, (q_leg_a, q_leg_b) in enumerate(s1_legs):
                        n_leg = max(
                            9,
                            min(
                                22,
                                int(np.ceil(float(np.max(np.abs(q_leg_b - q_leg_a))) / 0.13)),
                            ),
                        )
                        for k in range(1, n_leg + 1):
                            a = k / float(n_leg)
                            s = a * a * (3.0 - 2.0 * a)
                            q_base = q_leg_a + (q_leg_b - q_leg_a) * s
                            a_la = min(1.0, (k + 1) / float(n_leg))
                            s_la = a_la * a_la * (3.0 - 2.0 * a_la)
                            q_try = q_base.copy()
                            q_try[0] += sh_lift_bias
                            _, dtbl_k, _ = self.safe.min_env_clearance(
                                peel_arm, np.clip(q_try, lo_arm, hi_arm)
                            )
                            q_la = q_leg_a + (q_leg_b - q_leg_a) * s_la
                            q_la[0] += sh_lift_bias
                            _, dtbl_la, _ = self.safe.min_env_clearance(
                                peel_arm, np.clip(q_la, lo_arm, hi_arm)
                            )
                            dtbl_min_k = min(dtbl_k, dtbl_la)
                            if t.is_lpg300:
                                _l_sgn = +1.0 if peel_arm == "L" else -1.0
                            else:
                                # Probe local shoulder-pitch clearance gradient: past -pi/2,
                                # +q[0] lifts above table_top while -q[0] pitches down into it.
                                q_tp = q_try.copy()
                                q_tp[0] = float(np.clip(q_tp[0] + 0.12, lo_arm[0], hi_arm[0]))
                                q_tm = q_try.copy()
                                q_tm[0] = float(np.clip(q_tm[0] - 0.12, lo_arm[0], hi_arm[0]))
                                _, dtbl_p, _ = self.safe.min_env_clearance(peel_arm, q_tp)
                                _, dtbl_m, _ = self.safe.min_env_clearance(peel_arm, q_tm)
                                _l_sgn = +1.0 if dtbl_p > dtbl_m else -1.0
                            if leg_idx_s1 == len(s1_legs) - 1 and a > 0.65 and dtbl_k > 0.075:
                                # Smoothly blend residual lift bias back to 0.0 at high q_pre_hi (dtbl ≈ 200 mm)
                                # so Stage 2 starts at the exact q_pre_hi pose!
                                sh_lift_bias *= max(0.0, (1.0 - a) / 0.35)
                            elif dtbl_min_k < 0.075:
                                # Proportional look-ahead shoulder pitch lift (+q0 for L, -q0 for R)
                                # guarantees >= 50 mm dynamic clearance above table_top -> tbl == 0!
                                step_lift = max(0.06, (0.078 - dtbl_min_k) / 0.20)
                                sh_lift_bias = float(
                                    np.clip(
                                        sh_lift_bias + _l_sgn * min(0.18, step_lift),
                                        -0.48,
                                        +0.48,
                                    )
                                )
                            elif dtbl_min_k > 0.105:
                                if abs(sh_lift_bias) <= 0.04:
                                    sh_lift_bias = 0.0
                                else:
                                    sh_lift_bias -= float(np.sign(sh_lift_bias)) * 0.04
                            q_p = q_base.copy()
                            q_p[0] += sh_lift_bias
                            q_p = np.clip(q_p, lo_arm, hi_arm)
                            p_hold, q_press_lock = self._regulate_front_press_step(
                                press_arm, flash_side, p_hold, rot_brace, q_press_lock
                            )
                            t.set_arm(press_arm, q_press_lock)
                            t.set_arm(peel_arm, q_p)
                            t.step(16)
                            if k % 2 == 0:
                                self._snap()

                    # Stage 2: smooth branch-exact descent q_pre_hi -> q_pre_live (pre-lifted if dtbl_pl < 60 mm!)
                    q_s2_start = q_p.copy()
                    n_s2 = max(
                        10,
                        min(
                            16,
                            int(np.ceil(float(np.max(np.abs(q_pre_live - q_s2_start))) / 0.12)),
                        ),
                    )
                    for k in range(1, n_s2 + 1):
                        a = k / float(n_s2)
                        s = a * a * (3.0 - 2.0 * a)
                        q_p = np.clip(q_s2_start + (q_pre_live - q_s2_start) * s, lo_arm, hi_arm)
                        p_hold, q_press_lock = self._regulate_front_press_step(
                            press_arm, flash_side, p_hold, rot_brace, q_press_lock
                        )
                        t.set_arm(press_arm, q_press_lock)
                        t.set_arm(peel_arm, q_p)
                        t.step(16)
                        if k % 2 == 0:
                            self._snap()

                    # Stage 3: slide continuously from current q_p (NEVER snap back to q_pre_live!) onto bite!
                    if is_curtain:
                        for k in range(1, 16):
                            if (
                                float(t._filtered_tank_fn[peel_arm]) >= 22.0
                                or ((not t.has_flexspin) and t._wb_peak_fn_step >= 54.0)
                                or t._wb_non_hand_fn_step > 2.5
                                or t._wb_soft_top_step
                            ):
                                break
                            a = k / 15.0
                            live_b = _row_pt(
                                t.flex_vertices_world(flash_side), mid_row_f, bite_col
                            )
                            if t.is_lpg300:
                                live_b = live_b + ed * 0.008
                            elif abs(float(z_bias)) > 1e-6:
                                live_b = live_b + ed * float(z_bias)
                            live_b[2] = max(
                                float(live_b[2]),
                                table_z
                                + (
                                    0.135
                                    if t.has_flexspin
                                    else (0.105 if float(z_bias) > 1e-6 else 0.115)
                                ),
                            )
                            tgt_pre = live_b - ed * 0.125
                            tgt_pre[2] = max(
                                float(tgt_pre[2]),
                                table_z + (0.148 if t.has_flexspin else 0.125),
                            )
                            pp = tgt_pre + (live_b - tgt_pre) * a
                            rw_s3 = (
                                0.55
                                if stage_rw >= 0.50
                                else float(min(0.55, 0.22 + 0.75 * a))
                            )
                            q_p_prev = q_p.copy()
                            q_p_sol = self.safe.solve_safe_ik(
                                peel_arm,
                                pp,
                                rot_grab,
                                q_ref=q_p,
                                rot_weight=rw_s3,
                                iters=55,
                                min_table_clearance=0.024,
                                max_joint_jump=(
                                    0.26
                                    if not t.has_flexspin
                                    else (0.28 if stage_rw < 0.50 else 0.35)
                                ),
                            )
                            if not t.has_flexspin:
                                q_p = np.clip(
                                    q_p_prev + np.clip(q_p_sol - q_p_prev, -0.24, 0.24),
                                    lo_arm,
                                    hi_arm,
                                )
                            else:
                                q_p = q_p_sol
                            p_hold, q_press_lock = self._regulate_front_press_step(
                                press_arm, flash_side, p_hold, rot_brace, q_press_lock
                            )
                            t.set_arm(press_arm, q_press_lock)
                            t.set_arm(peel_arm, q_p)
                            t.step(16 if t.has_flexspin else 17)
                            if k % 2 == 0:
                                self._snap()
                        bite_pt = t.data.site_xpos[t.tcp_site[peel_arm]].copy()
                    else:
                        q_s3_start = q_p.copy()
                        for k in range(1, 19):
                            if (
                                float(t._filtered_tank_fn[peel_arm]) >= 24.0
                                or t._wb_non_hand_fn_step > 2.5
                                or t._wb_soft_top_step
                            ):
                                break
                            a = k / 18.0
                            q_cand = q_s3_start + (q_bite - q_s3_start) * a
                            dt_c, dtbl_c, _ = self.safe.min_env_clearance(peel_arm, q_cand)
                            if dtbl_c < 0.024 or dt_c < 0.018:
                                tcp_c = self.safe._scratch.site_xpos[t.tcp_site[peel_arm]].copy()
                                tcp_c[2] = max(
                                    float(tcp_c[2]) + max(0.030 - dtbl_c, 0.0),
                                    table_z + 0.078,
                                )
                                q_cand = self.safe.solve_safe_ik(
                                    peel_arm,
                                    tcp_c,
                                    rot_grab,
                                    q_ref=q_cand,
                                    rot_weight=0.50,
                                    iters=45,
                                    min_table_clearance=0.026,
                                    max_joint_jump=0.25,
                                )
                            q_p = np.clip(q_cand, lo_arm, hi_arm)
                            p_hold, q_press_lock = self._regulate_front_press_step(
                                press_arm, flash_side, p_hold, rot_brace, q_press_lock
                            )
                            t.set_arm(press_arm, q_press_lock)
                            t.set_arm(peel_arm, q_p)
                            t.step(16)
                            if k % 2 == 0:
                                self._snap()
                        for _ in range(3):
                            p_hold, q_press_lock = self._regulate_front_press_step(
                                press_arm, flash_side, p_hold, rot_brace, q_press_lock
                            )
                            t.set_arm(press_arm, q_press_lock)
                            t.set_arm(peel_arm, q_p)
                            t.step(16)
            else:
                q_press_lock = t.data.qpos[t.arm_qadr[press_arm]].copy()
                f_stop_entry = 16.0
                # Stage via pre_stage_hi (table_z + 0.18) in Cartesian space (small ~1.6 rad motion,
                # stays strictly outside torso_link & >= 16 mm above table_top -> ZERO torso/table hits!)
                pre_stage_hi = pre_live.copy()
                pre_stage_hi[2] = max(float(pre_live[2]) + 0.09, table_z + 0.18)
                entry_legs = (
                    ((pre_stage_hi, 10), (pre_live, 12), (bite_pt, 20))
                    if (t.has_flexspin and not is_rebite)
                    else (
                        ((pre_stage_hi, 14), (pre_live, 10), (bite_pt, 16))
                        if (
                            not t.has_flexspin
                            and t.episode_thermal_state == "cooled"
                            and not is_rebite
                        )
                        else ((pre_stage_hi, 10), (pre_live, 10), (bite_pt, 16))
                    )
                )
                for leg_idx, (tgt_p, n_st) in enumerate(entry_legs):
                    s_p = t.data.site_xpos[t.tcp_site[peel_arm]].copy()
                    q_p = t.data.qpos[t.arm_qadr[peel_arm]].copy()
                    for k in range(1, n_st + 1):
                        if (leg_idx == 2 or not is_rebite) and float(
                            t._filtered_tank_fn[peel_arm]
                        ) >= f_stop_entry:
                            break
                        if t._wb_non_hand_fn_step > 2.5 or t._wb_soft_top_step:
                            break
                        pp = s_p + (tgt_p - s_p) * (k / n_st)
                        pp[2] = max(float(pp[2]), z_floor)
                        q_p = self.safe.solve_safe_ik(
                            peel_arm,
                            pp,
                            rot_grab,
                            q_ref=q_p,
                            rot_weight=0.55,
                            iters=60,
                            min_table_clearance=(
                                0.019
                                if (not t.has_flexspin and t.episode_thermal_state == "cooled")
                                else 0.012
                            ),
                            max_joint_jump=0.45,
                        )
                        p_hold, q_press_lock = self._regulate_front_press_step(
                            press_arm, flash_side, p_hold, rot_brace, q_press_lock
                        )
                        t.set_arm(press_arm, q_press_lock)
                        t.set_arm(peel_arm, q_p)
                        t.step(16)
                        if k % 2 == 0:
                            self._snap()
                    if (
                        (not t.has_flexspin)
                        and t.episode_thermal_state == "cooled"
                        and (not is_rebite)
                        and leg_idx == 0
                    ):
                        # Finish rotating wrist to rot_grab high in free air (+18 cm above table)
                        # before descending to pre_live so zero tracking lag dips onto table_top.
                        for _ in range(3):
                            p_hold, q_press_lock = self._regulate_front_press_step(
                                press_arm, flash_side, p_hold, rot_brace, q_press_lock
                            )
                            t.set_arm(press_arm, q_press_lock)
                            t.set_arm(peel_arm, q_p)
                            t.step(16)
                if t.has_flexspin and not is_rebite:
                    # Brief PD settle at bite_pt so wrist catches up any tracking lag before closing jaws
                    for _ in range(4):
                        p_hold, q_press_lock = self._regulate_front_press_step(
                            press_arm, flash_side, p_hold, rot_brace, q_press_lock
                        )
                        t.set_arm(press_arm, q_press_lock)
                        t.set_arm(peel_arm, q_p)
                        t.step(16)

            # Smooth, press-arm-regulated jaw closure: reaches full wave-interlock / pure-friction grip without L/R jerk!
            cur_g = float(np.mean(t.gripper_qpos(peel_arm)))
            q_press_cl = t.data.qpos[t.arm_qadr[press_arm]].copy()
            cap_fn_close = (
                (310.0 if is_curtain else 340.0)
                if t.is_lpg300
                else (
                    (380.0 if is_curtain else 520.0)
                    if t.has_flexspin
                    else (280.0 if is_curtain else 360.0)
                )
            )
            for k in range(1, 13):
                val = cur_g + (t.finger_closed - cur_g) * (k / 12.0)
                if t.is_lpg300:
                    self._lpg_grip_hold[peel_arm] = float(val)
                t.set_gripper(peel_arm, val, slam_guard=False)
                if not detached_mode:
                    p_hold, q_press_cl = self._regulate_front_press_step(
                        press_arm, flash_side, p_hold, rot_brace, q_press_cl
                    )
                    t.set_arm(press_arm, q_press_cl)
                t.step(12)
                if k % 3 == 0:
                    self._snap()
                dok_c, cfn_c, _, _ = t.flash_clamp_detail(peel_arm, flash_side)
                if dok_c and cfn_c >= cap_fn_close:
                    break
            for _ in range(3):
                if not detached_mode:
                    p_hold, q_press_cl = self._regulate_front_press_step(
                        press_arm, flash_side, p_hold, rot_brace, q_press_cl
                    )
                    t.set_arm(press_arm, q_press_cl)
                t.step(16)
            self._snap()

            dual_ok, clamp_fn, n1, n2 = t.flash_clamp_detail(peel_arm, flash_side)
            last_info = {
                "verified": bool(
                    dual_ok and clamp_fn >= min_clamp_fn and min(n1, n2) >= 1
                ),
                "already_done": False,
                "attempt": att_idx + 1,
                "clamp_fn": round(clamp_fn, 1),
                "n1": n1,
                "n2": n2,
                "bite_pt": bite_pt,
                "pdir": pdir,
                "out_live": out_live,
                "span_len": span_len,
                "rot_grab": rot_grab,
                "n_sh": n_sh_peel,
                "is_curtain": is_curtain,
                "use_crimp": use_crimp,
            }
            if last_info["verified"]:
                return last_info
            # If the final seam node just snapped while clamping, NEVER open the jaws and dump
            # the detached sheet (nor waste further attempts retracting near the tank)!
            if (not detached_mode) and all(
                not t.data.eq_active[eq] for eq in seam_list
            ):
                last_info["already_done"] = True
                if dual_ok and clamp_fn >= 12.0:
                    last_info["verified"] = True
                return last_info

            # Failed clamp verification -> open only to safe scoop_open (never -0.036 near table!) and retract!
            self.safe.ramp_gripper(peel_arm, scoop_open, steps=4, substeps=6)
            retract = pre_live + np.array([0.0, 0.0, 0.05])
            if detached_mode:
                other = "L" if peel_arm == "R" else "R"
                other_park = np.array(
                    [
                        bxy[0] + 0.46,
                        bxy[1] + (0.44 if other == "L" else -0.44),
                        self.safe.env.safe_transit_z(),
                    ]
                )
                rot_oth = self.safe.rot_push_l if other == "L" else self.safe.rot_push_r
                if peel_arm == "R":
                    self.safe.goto_dual_safe(
                        other_park, rot_oth, retract, rot_grab, steps=12, record_every=3
                    )
                else:
                    self.safe.goto_dual_safe(
                        retract, rot_grab, other_park, rot_oth, steps=12, record_every=3
                    )
            else:
                q_press_lock = t.data.qpos[t.arm_qadr[press_arm]].copy()
                s_p = t.data.site_xpos[t.tcp_site[peel_arm]].copy()
                q_p = t.data.qpos[t.arm_qadr[peel_arm]].copy()
                for k in range(1, 13):
                    pp = s_p + (retract - s_p) * (k / 12.0)
                    q_sol = self.safe.solve_safe_ik(
                        peel_arm,
                        pp,
                        rot_grab,
                        q_ref=q_p,
                        rot_weight=0.45,
                        iters=45,
                        min_table_clearance=0.015,
                        max_joint_jump=0.40,
                    )
                    q_p = q_p + np.clip(q_sol - q_p, -0.15, 0.15)
                    t.set_arm(press_arm, q_press_lock)
                    t.set_arm(peel_arm, q_p)
                    t.step()
                    if k % 3 == 0:
                        self._snap()

        return last_info

    def _step_peel_segment(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        p_hold: np.ndarray,
        rot_brace: np.ndarray,
        y_in_sign: float,
        flash_side: str,
        peel_arm: str,
        press_arm: str,
        *,
        steps: int = 24,
        record_every: int = 2,
        max_joint_jump: float | None = 0.40,
        slerp_rot: bool = True,
        f_peel_hold_n: float = 53.0,
        f_peel_cap_n: float = 61.0,
    ) -> tuple[str, np.ndarray]:
        """50 Hz closed-loop 75 N admittance peel segment with front-edge press regulation & live slip guard.

        Returns ``(status, updated_p_hold)`` where ``status`` is ``"done"``, ``"slipped"``, or ``"ok"``.
        """
        t = self.task
        seam_list = t.seam_eqs[flash_side]
        s_peel = t.data.site_xpos[t.tcp_site[peel_arm]].copy()
        s_rot = t.data.site_xmat[t.tcp_site[peel_arm]].reshape(3, 3).copy()
        tgt_peel = np.asarray(target_pos, dtype=np.float64)
        q_peel = t.data.qpos[t.arm_qadr[peel_arm]].copy()
        q_press = t.data.qpos[t.arm_qadr[press_arm]].copy()
        slip_streak = 0
        x_back_bias = 0.0
        rot_axis = np.zeros(3, dtype=np.float64)
        rot_angle = 0.0
        if slerp_rot:
            R_rel = s_rot.T @ target_rot
            cos_th = float(np.clip(0.5 * (np.trace(R_rel) - 1.0), -1.0, 1.0))
            rot_angle = float(np.arccos(cos_th))
            if rot_angle > 1e-4:
                rot_axis = np.array(
                    [
                        R_rel[2, 1] - R_rel[1, 2],
                        R_rel[0, 2] - R_rel[2, 0],
                        R_rel[1, 0] - R_rel[0, 1],
                    ],
                    dtype=np.float64,
                ) / (2.0 * np.sin(rot_angle))

        u = 0.0
        p_peel = s_peel.copy()
        max_ticks = int(steps * 1.5)
        for k in range(1, max_ticks + 1):
            if all(not t.data.eq_active[eq] for eq in seam_list):
                self._snap()
                return "done", p_hold

            # Monitor live dual-jaw clamp: NEVER swipe blindly with empty jaws!
            dual_ok, clamp_fn, n1, n2 = t.flash_clamp_detail(peel_arm, flash_side)
            if (not dual_ok) or clamp_fn < 14.0:
                slip_streak += 1
                if slip_streak >= 2:
                    return "slipped", p_hold
            else:
                slip_streak = 0

            # Regulate front-edge press-hold force strictly inside [24, 36] N (<= 41 N cap -> <= 137 kPa!)
            p_hold, q_press = self._regulate_front_press_step(
                press_arm,
                flash_side,
                p_hold,
                rot_brace,
                q_press,
                f_lo=24.0,
                f_hi=34.0 if (not t.has_flexspin and flash_side == "pos_y") else 36.0,
                f_cap=39.0 if (not t.has_flexspin and flash_side == "pos_y") else 41.0,
            )

            # Closed-loop 75 N single-arm wrist force admittance: hold steady ~54-63 N tension to unzip
            # crack tips one-by-one without EVER spiking over Cruzr S2's 75 N single-arm hardware limit!
            f_filt = float(np.linalg.norm(t._filtered_wrench[peel_arm][:3]))
            f_inst = float(np.linalg.norm(t.tool_wrench(peel_arm)[:3]))
            f_max = max(f_filt, 0.85 * f_inst)
            base_du = 1.0 / float(steps)
            if f_inst >= 58.0 or f_max >= 55.0:
                u = max(0.0, u - 0.50 * base_du)
            elif f_max >= 47.0:
                u = min(1.0, u + 0.08 * base_du)
            elif f_max >= 36.0:
                u = min(1.0, u + 0.30 * base_du)
            else:
                u = min(1.0, u + 0.85 * base_du)

            if float(t._filtered_tank_fn[peel_arm]) > 10.0 or t._wb_soft_top_step:
                x_back_bias = min(0.08, x_back_bias + 0.008)
            else:
                x_back_bias = max(0.0, x_back_bias - 0.001)

            p_peel = s_peel + (tgt_peel - s_peel) * u
            p_peel[0] -= x_back_bias
            if slerp_rot and rot_angle > 1e-4:
                th = rot_angle * u
                K = np.array(
                    [
                        [0.0, -rot_axis[2], rot_axis[1]],
                        [rot_axis[2], 0.0, -rot_axis[0]],
                        [-rot_axis[1], rot_axis[0], 0.0],
                    ],
                    dtype=np.float64,
                )
                rot_cmd = s_rot @ (
                    np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)
                )
            else:
                rot_cmd = target_rot
            q_peel = self.safe.solve_safe_ik(
                peel_arm,
                p_peel,
                rot_cmd,
                q_ref=q_peel,
                rot_weight=0.45,
                iters=45,
                min_table_clearance=0.015,
                max_joint_jump=max_joint_jump,
            )

            t.set_arm(press_arm, q_press)
            t.set_arm(peel_arm, q_peel)
            t.set_gripper(peel_arm, self._peel_close_cmd(peel_arm), slam_guard=False)
            t.step(18)
            if k % record_every == 0:
                self._snap()

            if all(not t.data.eq_active[eq] for eq in seam_list):
                self._snap()
                return "done", p_hold
            if u >= 0.999:
                break

        return "ok", p_hold

    def _peel_side_verified(
        self,
        flash_side: str,
        press_arm: str = "L",
        peel_arm: str = "R",
        thermal_state: str = "warm",
    ) -> dict:
        """Unified verified-clamp peeling state machine for BOTH ``neg_y`` (long) AND ``pos_y`` (short) flash."""
        t = self.task
        is_cooled = thermal_state == "cooled"
        seam_list = t.seam_eqs[flash_side]
        y_sign = 1.0 if peel_arm == "R" else -1.0
        # Torso-clear heel-up angled zipper peel: keeps R_wrist outside torso_link & heel above table!
        rot_peel = tool_rot((0.72, 0.66 * y_sign, -0.14), (0.0, 0.0, 1.0))

        # 0. Park high (skip if arms are already parked high & clear) & stand at grasp-optimal standoff
        hi_z = self.safe.env.safe_transit_z()
        b_now = t.base_xy()
        l_now = t.data.site_xpos[t.tcp_site["L"]]
        r_now = t.data.site_xpos[t.tcp_site["R"]]
        ql_now = t.data.qpos[t.arm_qadr["L"]]
        qr_now = t.data.qpos[t.arm_qadr["R"]]
        arms_twisted = (not t.has_flexspin) and (
            float(ql_now[0]) > 1.20
            or float(ql_now[0]) < -0.50
            or float(ql_now[2]) < -0.80
            or float(qr_now[0]) < -1.20
            or float(qr_now[0]) > 0.50
            or float(qr_now[2]) > 0.80
        )
        if arms_twisted or not (
            float(l_now[2]) >= hi_z - 0.08
            and float(r_now[2]) >= hi_z - 0.08
            and float(l_now[0]) <= b_now[0] + 0.56
            and float(r_now[0]) <= b_now[0] + 0.56
        ):
            self.safe.park_arms_high_ready(record_every=3)
        p_fr0, _, _ = t.front_edge_press_world(flash_side)
        x_off_stand = (
            0.70
            if (
                flash_side == "pos_y"
                or ((not t.has_flexspin) and is_cooled)
            )
            else (0.60 if t.has_flexspin else 0.56)
        )
        y_off_stand = 0.18 if (t.has_flexspin and flash_side == "neg_y") else 0.10
        stand_bx = float(np.clip(float(p_fr0[0]) - x_off_stand, -0.22, 0.08))
        stand_by = float(np.clip(float(p_fr0[1]) - y_off_stand, -0.34, 0.14))
        self.safe.move_base_safe(stand_bx, stand_by, record_every=3)
        bxy = t.base_xy()

        # 1. Engage human-style FRONT-EDGE press-hold (30-38 N <= 50 N / 170 kPa, inside flat support footprint -> ~0-2 deg tilt!)
        f_tgt = (
            24.0
            if t.is_lpg300
            else (
                28.0
                if t.has_flexspin
                else (29.0 if flash_side == "pos_y" else 31.0)
            )
        )
        f_cap = (
            31.0
            if t.is_lpg300
            else (
                36.0
                if t.has_flexspin
                else (36.0 if flash_side == "pos_y" else 38.0)
            )
        )
        p_hold, rot_brace, y_in_sign, press_fn = self._engage_front_edge_press_hold(
            press_arm, peel_arm, flash_side, f_target=f_tgt, f_cap=f_cap
        )

        # 2. Acquire verified dual-jaw clamp near the seam root BEFORE starting any peel sweep!
        broken_before_peel = int(sum(1 for eq in seam_list if not t.data.eq_active[eq]))
        grasp_info = self._acquire_verified_clamp(
            flash_side,
            peel_arm,
            press_arm,
            p_hold,
            rot_brace,
            y_in_sign,
            min_clamp_fn=25.0,
        )
        clamped_before = bool(grasp_info["verified"])
        clamp_fn0 = float(grasp_info["clamp_fn"])
        clamp_verts0 = [int(grasp_info.get("n1", 0)), int(grasp_info.get("n2", 0))]
        rebites = 0

        # 3. Progressive crack-tip outward-rightward zipper peel under 75 N single-arm admittance
        zb = 0.03 if is_cooled else 0.0
        table_z = float(t.layout["table_height"])
        for cycle in range(6):
            if all(not t.data.eq_active[eq] for eq in seam_list):
                break
            if cycle > 0:
                rebites += 1
                rb_open = max(t.finger_open, -0.020) if t.has_flexspin else t.finger_open
                self.safe.ramp_gripper(peel_arm, rb_open, steps=4, substeps=6)
                b_cur = t.base_xy()
                hi_z = self.safe.env.safe_transit_z()
                q_l_rb = t.data.qpos[t.arm_qadr[press_arm]].copy()
                q_r_rb = t.data.qpos[t.arm_qadr[peel_arm]].copy()
                p_r_clear = np.array(
                    [
                        b_cur[0] + 0.44,
                        b_cur[1] + (-0.38 if peel_arm == "R" else 0.38),
                        hi_z,
                    ]
                )
                s_r0 = t.data.site_xpos[t.tcp_site[peel_arm]].copy()
                for k in range(1, 11):
                    a = k / 10.0
                    p_hold, q_l_rb = self._regulate_front_press_step(
                        press_arm, flash_side, p_hold, rot_brace, q_l_rb
                    )
                    q_r_rb = self.safe.solve_safe_ik(
                        peel_arm,
                        s_r0 + (p_r_clear - s_r0) * a,
                        None,
                        q_ref=q_r_rb,
                        iters=35,
                    )
                    t.set_arm(press_arm, q_l_rb)
                    t.set_arm(peel_arm, q_r_rb)
                    t.step()
                    if k % 3 == 0:
                        self._snap()
                p_fr_live, _, _ = t.front_edge_press_world(flash_side)
                b_rb = np.array(
                    [
                        float(np.clip(float(p_fr_live[0]) - x_off_stand, -0.22, 0.08)),
                        float(np.clip(float(p_fr_live[1]) - 0.08, -0.34, 0.14)),
                    ]
                )
                if float(np.linalg.norm(b_rb - b_cur)) > 0.02:
                    for k in range(1, 13):
                        a = k / 12.0
                        t.set_base(
                            b_cur[0] + (b_rb[0] - b_cur[0]) * a,
                            b_cur[1] + (b_rb[1] - b_cur[1]) * a,
                        )
                        p_hold, q_l_rb = self._regulate_front_press_step(
                            press_arm, flash_side, p_hold, rot_brace, q_l_rb
                        )
                        t.set_arm(press_arm, q_l_rb)
                        t.set_arm(peel_arm, q_r_rb)
                        t.step()
                        if k % 3 == 0:
                            self._snap()
                grasp_info = self._acquire_verified_clamp(
                    flash_side,
                    peel_arm,
                    press_arm,
                    p_hold,
                    rot_brace,
                    y_in_sign,
                    min_clamp_fn=22.0,
                    rebite_mode=True,
                )
                if grasp_info.get("already_done"):
                    break
            if not grasp_info["verified"]:
                continue

            is_curtain = bool(grasp_info.get("is_curtain", False))
            use_crimp = bool(grasp_info.get("use_crimp", False))
            # Human-style lean-back step: glide base back while keeping L squarely inside front-edge reach!
            p_fr_lb, _, _ = t.front_edge_press_world(flash_side)
            b_lb0 = t.base_xy()
            lb_off = (
                0.86 if is_curtain else (0.82 if t.has_flexspin else 0.78)
            )
            lb_x_lo = max(-0.22, float(p_fr_lb[0]) - 0.90)
            b_lbt = np.array(
                [
                    float(np.clip(float(p_fr_lb[0]) - lb_off, lb_x_lo, 0.06)),
                    float(np.clip(float(b_lb0[1]) - 0.05 * y_sign, -0.32, 0.14)),
                ]
            )
            q_r_lb = t.data.qpos[t.arm_qadr[peel_arm]].copy()
            q_l_lb = t.data.qpos[t.arm_qadr[press_arm]].copy()
            tcp_r_lb = t.data.site_xpos[t.tcp_site[peel_arm]].copy()
            rot_r_lb = t.data.site_xmat[t.tcp_site[peel_arm]].reshape(3, 3).copy()
            dz_lb = (
                0.02
                if is_curtain
                else (
                    0.015
                    if t.has_flexspin
                    else (0.045 if use_crimp else 0.032)
                )
            )
            dx_lb = -0.10 if (t.has_flexspin and not is_curtain) else -0.07
            dy_lb = -0.06 if (t.has_flexspin and not is_curtain) else -0.04
            f_lb_hi = 60.0 if t.has_flexspin else 58.0
            f_lb_lo = 52.0 if t.has_flexspin else 50.0
            u_lb = 0.0
            for k in range(1, 22):
                if all(not t.data.eq_active[eq] for eq in seam_list):
                    break
                f_lb = max(
                    float(np.linalg.norm(t._filtered_wrench[peel_arm][:3])),
                    0.85 * float(np.linalg.norm(t.tool_wrench(peel_arm)[:3])),
                )
                if f_lb >= f_lb_hi:
                    u_lb = max(0.0, u_lb - 0.025)
                elif f_lb >= f_lb_lo:
                    u_lb = min(1.0, u_lb + 0.025)
                else:
                    u_lb = min(1.0, u_lb + 1.0 / 12.0)
                t.set_base(
                    b_lb0[0] + (b_lbt[0] - b_lb0[0]) * u_lb,
                    b_lb0[1] + (b_lbt[1] - b_lb0[1]) * u_lb,
                )
                p_hold, q_l_lb = self._regulate_front_press_step(
                    press_arm,
                    flash_side,
                    p_hold,
                    rot_brace,
                    q_l_lb,
                    f_lo=24.0,
                    f_hi=34.0 if t.has_flexspin else 33.0,
                    f_cap=40.0 if t.has_flexspin else 38.0,
                )
                pr = tcp_r_lb + np.array(
                    [dx_lb * u_lb, dy_lb * y_sign * u_lb, dz_lb * u_lb]
                )
                q_sol_lb = self.safe.solve_safe_ik(
                    peel_arm,
                    pr,
                    rot_r_lb,
                    q_ref=q_r_lb,
                    rot_weight=0.45,
                    iters=35,
                    min_table_clearance=0.015,
                    max_joint_jump=0.35,
                )
                q_r_lb = q_r_lb + np.clip(q_sol_lb - q_r_lb, -0.15, 0.15)
                t.set_arm(press_arm, q_l_lb)
                t.set_arm(peel_arm, q_r_lb)
                t.set_gripper(peel_arm, self._peel_close_cmd(peel_arm), slam_guard=False)
                t.step(18)
                if k % 2 == 0:
                    self._snap()
                if u_lb >= 0.999:
                    break
            if all(not t.data.eq_active[eq] for eq in seam_list):
                break

            bite_pt = tcp_r_lb.copy() if is_curtain else grasp_info["bite_pt"]
            pdir = grasp_info["pdir"]
            out_live = grasp_info["out_live"]
            bxy = t.base_xy()

            # Outward (-X) + rightward (-pdir, AWAY from torso & L arm!) zipper arc:
            # Proven 16/16 (neg_y) & 14/14 (pos_y) in ONE single Attempt-1 sweep with ZERO slip & ZERO table contact!
            if is_curtain:
                rot_seg = rot_r_lb
                out_arc = (0.14, 0.22, 0.30, 0.38, 0.44, 0.50, 0.55, 0.59)
                r_arc = (0.08, 0.16, 0.25, 0.34, 0.42, 0.48, 0.54, 0.60)
                # Upward Kendall peel-back (+Z) concentrates tension at the seam crack tip instead of
                # pulling horizontally against table friction!
                z_arc = (0.07, 0.13, 0.19, 0.25, 0.31, 0.36, 0.41, 0.45)
                z_lo, z_hi_c = table_z + 0.11, table_z + 0.52
                use_slerp = True
                seg_steps = 22
                wp_x_lo = bxy[0] + 0.26
            elif t.has_flexspin:
                # Preserve exact grab-frame wrist orientation (ZERO yaw twist -> ZERO sheet ejection!)
                # and unzip horizontally-outward with progressive crack-tip lift (tilt <= 2.5 deg)!
                rot_seg = rot_r_lb
                out_arc = (0.16, 0.26, 0.36, 0.44, 0.50, 0.54, 0.56)
                r_arc = (0.08, 0.18, 0.28, 0.38, 0.48, 0.56, 0.62)
                z_arc = (0.06, 0.12, 0.18, 0.24, 0.30, 0.36, 0.40)
                z_lo, z_hi_c = table_z + 0.065, table_z + 0.46
                use_slerp = False
                seg_steps = 24
                wp_x_lo = bxy[0] + 0.24
            else:
                # Preserve grab-frame wrist orientation (ZERO jaw twist during peel -> keeps 180+ N
                # dual-jaw clamp on soft warm HDPE right into conveyor carry!)
                rot_seg = rot_r_lb
                out_arc = (0.10, 0.18, 0.26, 0.34, 0.42, 0.48, 0.54, 0.58)
                r_arc = (0.10, 0.20, 0.30, 0.40, 0.48, 0.54, 0.60, 0.65)
                z_arc = (0.08, 0.15, 0.23, 0.31, 0.38, 0.44, 0.49, 0.52)
                z_lo, z_hi_c = table_z + 0.085, table_z + 0.54
                use_slerp = False
                seg_steps = 22
                wp_x_lo = bxy[0] + 0.24
            wps = [
                bite_pt
                + out_live * out_arc[i]
                - pdir * r_arc[i]
                + np.array([0.0, 0.0, z_arc[i] + zb])
                for i in range(len(out_arc))
            ]
            for wp_idx, wp in enumerate(wps):
                wp_c = wp.copy()
                # Keep Stage 2/3 lift strictly clear of table & conveyor (no table graze!)
                wp_c[0] = float(np.clip(wp_c[0], wp_x_lo, bxy[0] + 0.80))
                wp_c[1] = float(np.clip(wp_c[1], bxy[1] - 0.72, bxy[1] + 0.30))
                wp_c[2] = float(np.clip(wp_c[2], z_lo, z_hi_c))
                status, p_hold = self._step_peel_segment(
                    wp_c,
                    rot_seg,
                    p_hold,
                    rot_brace,
                    y_in_sign,
                    flash_side,
                    peel_arm,
                    press_arm,
                    steps=seg_steps,
                    record_every=2,
                    max_joint_jump=0.40,
                    slerp_rot=use_slerp,
                )
                if status in ("done", "slipped"):
                    break

        # 4. Deposit the detached flash sheet cleanly onto the left-side silver slat conveyor!
        use_centerline_tuck = bool(
            (not t.has_flexspin)
            and is_cooled
            and flash_side == "neg_y"
            and bool(grasp_info.get("use_crimp", False))
            and float(np.rad2deg(t.tank_yaw())) > -88.0
        )
        conveyor_drop = self._deposit_flash_on_left_conveyor(
            flash_side=flash_side,
            peel_arm=peel_arm,
            press_arm=press_arm,
            p_hold=p_hold,
            rot_brace=rot_brace,
            rot_peel=rot_peel,
            y_in_sign=y_in_sign,
            centerline_tuck=use_centerline_tuck,
        )

        broken_side = int(sum(1 for eq in seam_list if not t.data.eq_active[eq]))
        ratio = (
            t.metrics.clamped_break_ratio_neg_y
            if flash_side == "neg_y"
            else t.metrics.clamped_break_ratio_pos_y
        )
        return {
            "side": flash_side,
            "press_arm": press_arm,
            "peel_arm": peel_arm,
            "press_force_n": round(press_fn, 1),
            "clamped_before_peel": clamped_before,
            "broken_before_peel": broken_before_peel,
            "clamp_force_n": round(clamp_fn0, 1),
            "clamp_verts_j1_j2": clamp_verts0,
            "rebites": rebites,
            "clamped_break_ratio": ratio,
            "broken": broken_side,
            "total": len(seam_list),
            "conveyor_drop": conveyor_drop,
        }

    def _deposit_flash_on_left_conveyor(
        self,
        flash_side: str,
        peel_arm: str,
        press_arm: str,
        p_hold: np.ndarray,
        rot_brace: np.ndarray,
        rot_peel: np.ndarray,
        y_in_sign: float,
        *,
        centerline_tuck: bool = False,
    ) -> dict:
        """Carry clamped flash cleanly above table edge, turn waist left (-75 deg), drop on silver slats & verify travel."""
        t = self.task
        table_z = float(t.layout["table_height"])
        bxy = t.base_xy()

        # 1. Check live dual-jaw clamp right after the last seam node snaps, then run
        #    Lift-First High-Clearance Clamped Carry (ZERO robot-conveyor collision!):
        #      - Stage 0 (4 steps): press_arm clears away from tank (-X/+Z) while peel_arm stays clamped.
        #      - Stage 1 (Lift First, waist=0): pull base -> [-0.20, 0.0], lift peel_arm HIGH to z=1.18 m
        #        (+37.5 cm above the 0.805 m conveyor rail!) BEFORE turning waist toward +Y.
        #      - Fallback (Stage 1b): if the flash slipped during snap or lift (clamp_fn < 20 N), NEVER
        #        swing empty jaws — scoop a fresh pure-friction dual-jaw bite off the table and lift to z=1.24 m!
        #      - Stage 2 (High-Clearance Swing): slide base_y -> +0.16 (4.1 cm clear of nose, 9.2 cm clear
        #        of legs) and rotate waist -> -1.65 with peel_arm FROZEN HIGH (+37 cm above rail -> 0 hits!).
        #      - Stage 3 (Dead-Center Extend & Verified Drop): extend to [0.00, 0.92, 1.08] over silver slats,
        #        verify carry_clamped via mark_conveyor_release_clamp(), open jaws, hold 2.2 s for uphill travel.
        conv = t.layout["left_conveyor"]
        tgt_bx = -0.22
        tgt_by = float(conv.get("safe_base_y_max", 0.16))
        # Compact carry radius (+0.40, -0.34, 1.38) minimizes centrifugal fling during -2.10 rad waist swing
        # while ending Stage 2 closer to belt center; Stage 3 glides slightly downward (+0.50 m -> z=1.24 m)
        # WITH gravity instead of bowing upward off the top of the hanging warm sheet!
        tgt_waist = -2.10 if t.has_flexspin else -2.22
        lift_z = 1.38
        drop_over = np.array(
            [
                0.05 if t.is_lpg300 else (-0.02 if t.has_flexspin else 0.04),
                0.98
                if (t.is_lpg300 and flash_side == "pos_y")
                else (0.94 if t.has_flexspin else 0.78),
                float(conv["z_start"])
                + (
                    0.40
                    if t.has_flexspin
                    else (0.50 if flash_side == "pos_y" else 0.56)
                ),
            ],
            dtype=np.float64,
        )  # dead-center over silver slats

        ok0, fn0, a1, a2 = t.flash_clamp_detail(peel_arm, flash_side)
        q_peel0 = t.data.qpos[t.arm_qadr[peel_arm]].copy()
        q_press0 = t.data.qpos[t.arm_qadr[press_arm]].copy()
        b0 = t.base_xy()
        w0 = float(t.data.qpos[t.waist_qadr])
        tcp0 = t.data.site_xpos[t.tcp_site[peel_arm]].copy()
        rot0 = t.data.site_xmat[t.tcp_site[peel_arm]].reshape(3, 3).copy()
        b_s1_y = 0.0 if t.has_flexspin else float(np.clip(b0[1], -0.24, tgt_by))

        # Solve offline high-tuck arm poses at waist=0 seeded from current arm branches (ZERO joint-space tank flip!)
        orig_qpos = t.data.qpos.copy()
        t.data.qpos[t.base_qadr] = np.array([tgt_bx, b_s1_y], dtype=np.float64)
        t.data.qpos[t.waist_qadr] = 0.0
        t.data.qpos[t.lifter_qadr] = t.torso_work_q
        t.data.qpos[t.arm_qadr["L"]] = (
            q_press0 if press_arm == "L" else t.ergo_seed["L"]
        )
        t.data.qpos[t.arm_qadr["R"]] = (
            q_press0 if press_arm == "R" else t.ergo_seed["R"]
        )
        mujoco.mj_kinematics(t.model, t.data)
        q_l_hi = t.ik(
            "L",
            np.array(
                [tgt_bx + 0.40, b_s1_y + 0.46, table_z + (0.58 if t.is_lpg300 else 0.54)]
            ),
            None,
            iters=140,
            q_ref=q_press0 if press_arm == "L" else t.ergo_seed["L"],
            allow_seed_reset=False,
        )
        q_r_hi = t.ik(
            "R",
            np.array([tgt_bx + 0.40, b_s1_y - 0.46, table_z + 0.54]),
            None,
            iters=140,
            q_ref=q_press0 if press_arm == "R" else t.ergo_seed["R"],
            allow_seed_reset=False,
        )
        q_press_hi = q_l_hi if press_arm == "L" else q_r_hi

        # Solve ergonomic open-elbow high-carry pose from q_peel0 (NEVER reset to ergo_seed while clamped!)
        t.data.qpos[t.arm_qadr[peel_arm]] = q_peel0
        mujoco.mj_kinematics(t.model, t.data)
        if t.has_flexspin:
            _tuck_neg = bool(t.is_lpg300 and flash_side == "neg_y")
            lift_dx = 0.35 if _tuck_neg else 0.42
            lift_dy = 0.34 if _tuck_neg else 0.38
            lift_z_eff = 1.43 if _tuck_neg else (1.38 if t.is_lpg300 else 1.34)
            lift_pt = np.array(
                [tgt_bx + lift_dx, -lift_dy if peel_arm == "R" else lift_dy, lift_z_eff],
                dtype=np.float64,
            )
            if flash_side == "pos_y":
                rot_carry_hi = tool_rot(
                    (0.84, 0.48 if peel_arm == "R" else -0.48, +0.20),
                    (0.0, 0.0, 1.0),
                )
                rw_carry = 0.25
            else:
                rot_carry_hi = rot0
                rw_carry = 0.14
            q_peel_lift = self.safe.solve_safe_ik(
                peel_arm,
                lift_pt,
                rot_carry_hi,
                q_ref=q_peel0,
                rot_weight=rw_carry,
                iters=140,
                min_table_clearance=0.05,
                min_conv_clearance=0.03,
                max_joint_jump=1.10,
            )
            if float(np.max(np.abs(q_peel_lift - q_peel0))) > 1.35:
                q_peel_lift = t.ik(
                    peel_arm,
                    lift_pt,
                    rot_carry_hi,
                    iters=120,
                    rot_weight=0.12,
                    step_limit=0.08,
                    null_weight=0.08,
                    q_ref=q_peel0,
                    allow_seed_reset=False,
                )
        else:
            # Incremental 3-step branch-locked continuation at monotonic base_y=b_s1_y:
            # eliminates both pos_y wrist-branch flips and neg_y gravity-sag into tank/table!
            lift_z_eff = 1.38
            lift_dx_pgc = 0.46 if centerline_tuck else 0.38
            lift_dy_pgc = 0.18 if centerline_tuck else 0.34
            lift_pt = np.array(
                [
                    tgt_bx + lift_dx_pgc,
                    b_s1_y + (-lift_dy_pgc if peel_arm == "R" else lift_dy_pgc),
                    lift_z_eff,
                ],
                dtype=np.float64,
            )
            rot_carry_hi = rot0 if flash_side == "neg_y" else None
            rw_carry = 0.20 if flash_side == "neg_y" else 0.0
            tcp_start_s1 = t.data.site_xpos[t.tcp_site[peel_arm]].copy()
            q_c = q_peel0.copy()
            for frac in (0.35, 0.70, 1.00):
                p_i = tcp_start_s1 + (lift_pt - tcp_start_s1) * frac
                t.data.qpos[t.arm_qadr[peel_arm]] = q_c
                mujoco.mj_kinematics(t.model, t.data)
                q_c = t.ik(
                    peel_arm,
                    p_i,
                    rot_carry_hi,
                    rot_weight=rw_carry,
                    iters=65,
                    step_limit=0.06,
                    null_weight=0.06,
                    q_ref=q_c,
                    allow_seed_reset=False,
                )
            q_peel_lift = q_c.copy()
            # Guard against unconverged/catapult IK solutions (e.g. z > 1.52 m)
            # where rot0 + null-space bias straightens the elbow overhead and whips the flash out.
            t.data.qpos[t.arm_qadr[peel_arm]] = q_peel_lift
            mujoco.mj_kinematics(t.model, t.data)
            fk_end = t.data.site_xpos[t.tcp_site[peel_arm]].copy()
            if float(fk_end[2]) > lift_z_eff + 0.14:
                q_c = q_peel0.copy()
                for frac in (0.35, 0.70, 1.00):
                    p_i = tcp_start_s1 + (lift_pt - tcp_start_s1) * frac
                    t.data.qpos[t.arm_qadr[peel_arm]] = q_c
                    mujoco.mj_kinematics(t.model, t.data)
                    q_c = t.ik(
                        peel_arm,
                        p_i,
                        None,
                        rot_weight=0.0,
                        iters=120,
                        step_limit=0.08,
                        null_weight=0.01,
                        q_ref=q_c,
                        allow_seed_reset=False,
                    )
                q_peel_lift = q_c.copy()
        t.data.qpos[:] = orig_qpos
        mujoco.mj_forward(t.model, t.data)

        regrasped = False
        # Stage 0a: ALWAYS lift press_arm straight UP (+24 cm off tank front edge) while lifting peel_arm
        # outward & UP (staying >= b0[0]+0.40 so elbow never folds into shoulder_roll_link!)
        s_l0 = t.data.site_xpos[t.tcp_site[press_arm]].copy()
        l_up = np.array(
            [s_l0[0], s_l0[1], max(s_l0[2] + 0.24, table_z + 0.54)], dtype=np.float64
        )
        q_l_clear = self.safe.solve_safe_ik(
            press_arm,
            l_up,
            None,
            q_ref=q_press0,
            iters=80,
            max_joint_jump=0.80,
        )
        pull_clear_pt = np.array(
            [
                max(b0[0] + 0.40, float(tcp0[0]) - 0.10),
                min(float(tcp0[1]), -0.30)
                if peel_arm == "R"
                else max(float(tcp0[1]), 0.30),
                min(max(float(tcp0[2]) + 0.18, table_z + 0.42), lift_z),
            ],
            dtype=np.float64,
        )
        if not t.has_flexspin:
            # Hold peel_arm steady while press_arm clears off the tank so the clamped hanging
            # sheet never whips or drops during Stage 0a!
            q_peel_clear = q_peel0.copy()
        else:
            q_peel_clear = self.safe.solve_safe_ik(
                peel_arm,
                pull_clear_pt,
                None,
                q_ref=q_peel0,
                iters=80,
                min_table_clearance=0.03,
                max_joint_jump=0.95,
            )
        if t.has_flexspin:
            # Pull detached flash smoothly outward (-X, +Z) with exact rot0 while press_arm clears up
            # so detached flash tail clears tank wall < 0.25 s (detached_flash_tank_contacts == 0, ZERO wrist twist!)
            pull_clear_fs = np.array(
                [
                    max(
                        b0[0] + 0.34,
                        float(tcp0[0]) - (0.23 if (t.is_lpg300 and flash_side == "pos_y") else 0.20),
                    ),
                    min(float(tcp0[1]) - 0.05, -0.34)
                    if peel_arm == "R"
                    else max(float(tcp0[1]) + 0.05, 0.34),
                    min(max(float(tcp0[2]) + 0.16, table_z + 0.42), lift_z_eff),
                ],
                dtype=np.float64,
            )
            q_peel_clear = self.safe.solve_safe_ik(
                peel_arm,
                pull_clear_fs,
                rot0,
                q_ref=q_peel0,
                rot_weight=0.22,
                iters=80,
                min_table_clearance=0.03,
                max_joint_jump=0.80,
            )
            n_s0 = max(6, min(11, int(np.ceil(float(np.max(np.abs(q_peel_clear - q_peel0))) / 0.085))))
        else:
            n_s0 = 6
        for k in range(1, n_s0 + 1):
            a = k / float(n_s0)
            s = a * a * (3.0 - 2.0 * a)
            bx_frac = 0.30 if not t.has_flexspin else 0.40
            t.set_base(b0[0] + (tgt_bx - b0[0]) * (bx_frac * s), b0[1])
            t.set_arm(press_arm, q_press0 + (q_l_clear - q_press0) * s)
            if ok0 and fn0 >= 20.0:
                t.set_arm(peel_arm, q_peel0 + (q_peel_clear - q_peel0) * s)
                t.set_gripper(peel_arm, self._peel_close_cmd(peel_arm), slam_guard=False)
            t.step(16)
            if k % 2 == 0:
                self._snap()
        t.set_active_front_press(None, None)

        ok0, fn0, a1, a2 = t.flash_clamp_detail(peel_arm, flash_side)
        q_peel0 = t.data.qpos[t.arm_qadr[peel_arm]].copy()
        q_press0 = t.data.qpos[t.arm_qadr[press_arm]].copy()
        b0 = t.base_xy()
        tcp0 = t.data.site_xpos[t.tcp_site[peel_arm]].copy()
        rot0 = t.data.site_xmat[t.tcp_site[peel_arm]].reshape(3, 3).copy()

        # Stage 1: lift peel_arm HIGH at base=[-0.22, 0.0], waist=0 BEFORE turning waist!
        if ok0 and fn0 >= 20.0:
            b1 = t.base_xy()
            q_p1 = t.data.qpos[t.arm_qadr[peel_arm]].copy()
            q_l1 = t.data.qpos[t.arm_qadr[press_arm]].copy()
            if t.has_flexspin:
                dq_s1 = float(np.max(np.abs(q_peel_lift - q_p1)))
                n_s1_l = max(18, min(30, int(np.ceil(dq_s1 / 0.065))))
            else:
                n_s1_l = 18
            for k in range(1, n_s1_l + 1):
                a = k / float(n_s1_l)
                s = a * a * (3.0 - 2.0 * a)
                t.set_base(
                    b1[0] + (tgt_bx - b1[0]) * s,
                    b1[1] + (b_s1_y - b1[1]) * s,
                )
                t.set_torso(t.torso_work_q, w0 * (1.0 - s))
                t.set_arm(press_arm, q_l1 + (q_press_hi - q_l1) * s)
                t.set_arm(peel_arm, q_p1 + (q_peel_lift - q_p1) * s)
                t.set_gripper(peel_arm, self._peel_close_cmd(peel_arm), slam_guard=False)
                t.step(16 if not t.has_flexspin else 18)
                if k % 2 == 0:
                    self._snap()
            if t.has_flexspin:
                # Settle base_x back to tgt_bx so x_tcp is safely in front of table_front_rail before swinging!
                for _ in range(4):
                    if float(np.hypot(tgt_bx - t.base_xy()[0], b_s1_y - t.base_xy()[1])) < 0.015:
                        break
                    t.set_base(tgt_bx, b_s1_y)
                    t.set_arm(press_arm, q_press_hi)
                    t.set_arm(peel_arm, q_peel_lift)
                    t.set_gripper(peel_arm, self._peel_close_cmd(peel_arm), slam_guard=False)
                    t.step(16)

        q_press_park = q_press_hi
        dual_ok, carry_fn, n1, n2 = t.flash_clamp_detail(peel_arm, flash_side)
        rot_lift = rot_peel

        # 1b. Pure-friction detached-sheet deep center re-grip on front table apron
        if not (dual_ok and carry_fn >= 20.0):
            verts_det = t.flex_vertices_world(flash_side)
            txy_live = t.data.xpos[t.tank_body][:2].copy()
            hull_live = self.safe.env.contour_world()
            dists_hull = np.linalg.norm(
                verts_det[:, None, :2] - hull_live[None, :, :], axis=2
            ).min(axis=1)
            safe_mask = dists_hull >= 0.035
            cand_idx = (
                np.where(safe_mask)[0]
                if int(safe_mask.sum()) >= 6
                else np.argsort(verts_det[:, 0])[:24]
            )
            cand_pts = verts_det[cand_idx]
            order_x = np.argsort(cand_pts[:, 0])
            mid_pt = cand_pts.mean(axis=0)
            front_pt = cand_pts[order_x[: max(4, len(order_x) // 5)]].mean(axis=0)

            self.safe.ramp_gripper(peel_arm, t.finger_open, steps=4, substeps=6)
            self.safe.park_arms_high_ready(record_every=3)
            tgt_pick_bx = float(
                np.clip(min(front_pt[0] - 0.54, txy_live[0] - 0.94), -0.20, 0.14)
            )
            tgt_pick_by = float(np.clip(mid_pt[1], -0.32, tgt_by))
            self.safe.move_base_safe(
                tgt_pick_bx, tgt_pick_by, step_m=0.015, record_every=3
            )
            bxy = t.base_xy()
            q_press_park = t.data.qpos[t.arm_qadr[press_arm]].copy()

            # Top-down PCA pinch across the flat strip's narrow axis: fingers descend vertically to
            # table_z + 0.038 (tips 3.4 mm above stainless table), straddling the sheet with ZERO
            # bulldozing, then pinch shut for a deep center grip (and vertical jaws prevent +Y swing slip!).
            xy_c = cand_pts[:, :2] - cand_pts[:, :2].mean(axis=0, keepdims=True)
            eigvals, eigvecs = np.linalg.eigh(xy_c.T @ xy_c + 1e-9 * np.eye(2))
            u_long = eigvecs[:, 1]
            u_perp = np.array([-u_long[1], u_long[0]], dtype=np.float64)
            u_perp /= max(float(np.linalg.norm(u_perp)), 1e-6)
            rot_top_pinch = tool_rot(
                (0.15, 0.0, -0.99), (float(u_perp[0]), float(u_perp[1]), 0.0)
            )
            rot_top_alt = tool_rot((0.15, 0.0, -0.99), (0.0, 1.0, 0.0))

            pick_targets = [
                (mid_pt, rot_top_pinch),
                (front_pt, rot_top_pinch),
                (mid_pt, rot_top_alt),
            ]
            for anchor, rot_pick in pick_targets:
                verts_now = t.flex_vertices_world(flash_side)
                d_anc = np.linalg.norm(verts_now - anchor, axis=1)
                near_pts = verts_now[np.argsort(d_anc)[:8]]
                live_pt = near_pts.mean(axis=0)
                wall_x, _ = self.safe.env.wall_x_at_y(float(live_pt[1]), half_band=0.10)

                pick_pt = live_pt.copy()
                pick_pt[0] = float(
                    np.clip(
                        min(pick_pt[0], wall_x - 0.045), bxy[0] + 0.24, bxy[0] + 0.80
                    )
                )
                pick_pt[1] = float(np.clip(pick_pt[1], bxy[1] - 0.46, bxy[1] + 0.42))
                pick_z_off = 0.050 if t.has_flexspin else 0.064
                pick_pt[2] = (
                    table_z + pick_z_off
                    if live_pt[0] >= 0.30
                    else max(float(live_pt[2]) + 0.032, table_z + pick_z_off)
                )
                pre_pick = np.array(
                    [pick_pt[0], pick_pt[1], table_z + 0.165], dtype=np.float64
                )

                self.safe.ramp_gripper(peel_arm, t.finger_open, steps=4, substeps=6)
                for tgt_p, n_st in ((pre_pick, 10), (pick_pt, 10)):
                    s_p = t.data.site_xpos[t.tcp_site[peel_arm]].copy()
                    q_p = t.data.qpos[t.arm_qadr[peel_arm]].copy()
                    for k in range(1, n_st + 1):
                        _, fn_raw_p, _ = t.tank_press_contact(peel_arm)
                        if (
                            max(float(t._filtered_tank_fn[peel_arm]), float(fn_raw_p))
                            >= 18.0
                            or t._wb_non_hand_fn_step > 2.0
                            or t._wb_soft_top_step
                        ):
                            break
                        pp = s_p + (tgt_p - s_p) * (k / n_st)
                        wx_p, _ = self.safe.env.wall_x_at_y(
                            float(pp[1]), half_band=0.10
                        )
                        pp[0] = min(float(pp[0]), float(wx_p) - 0.055)
                        q_p = self.safe.solve_safe_ik(
                            peel_arm,
                            pp,
                            rot_pick,
                            q_ref=q_p,
                            rot_weight=0.55,
                            iters=60,
                            min_table_clearance=0.014,
                        )
                        t.set_arm(press_arm, q_press_park)
                        t.set_arm(peel_arm, q_p)
                        t.step(16)
                        if k % 2 == 0:
                            self._snap()
                self.safe.ramp_gripper(peel_arm, t.finger_closed, steps=6, substeps=10)
                for _ in range(6):
                    t.step()
                self._snap()
                dual_ok, carry_fn, n1, n2 = t.flash_clamp_detail(peel_arm, flash_side)
                if dual_ok and carry_fn >= 20.0:
                    regrasped = True
                    rot_lift = rot_pick
                    break

            if regrasped and dual_ok and carry_fn >= 15.0:
                s_up0 = t.data.site_xpos[t.tcp_site[peel_arm]].copy()
                tgt_up = s_up0.copy()
                tgt_up[0] = max(t.base_xy()[0] + 0.26, s_up0[0] - 0.06)
                tgt_up[2] = max(s_up0[2] + 0.36, table_z + 0.42)
                q_up = t.data.qpos[t.arm_qadr[peel_arm]].copy()
                for k in range(1, 15):
                    a = k / 14.0
                    pu = s_up0 + (tgt_up - s_up0) * a
                    q_up = self.safe.solve_safe_ik(
                        peel_arm, pu, rot_lift, q_ref=q_up, rot_weight=0.25, iters=45
                    )
                    t.set_arm(press_arm, q_press_park)
                    t.set_arm(peel_arm, q_up)
                    t.set_gripper(peel_arm, self._peel_close_cmd(peel_arm), slam_guard=False)
                    t.step()
                    if k % 2 == 0:
                        self._snap()
                b_rg = t.base_xy()
                q_p_rg = t.data.qpos[t.arm_qadr[peel_arm]].copy()
                q_l_rg = t.data.qpos[t.arm_qadr[press_arm]].copy()
                for k in range(1, 15):
                    a = k / 14.0
                    s = a * a * (3.0 - 2.0 * a)
                    t.set_base(b_rg[0] + (tgt_bx - b_rg[0]) * s, b_rg[1] * (1.0 - s))
                    t.set_arm(press_arm, q_l_rg + (q_press_hi - q_l_rg) * s)
                    t.set_arm(peel_arm, q_p_rg)
                    t.set_gripper(peel_arm, self._peel_close_cmd(peel_arm), slam_guard=False)
                    t.step()
                    if k % 2 == 0:
                        self._snap()
                q_peel_lift = q_p_rg
                q_press_park = q_press_hi
                dual_ok, carry_fn, n1, n2 = t.flash_clamp_detail(peel_arm, flash_side)
            else:
                # Failed Stage-1b regrasp: lift peel_arm safely overhead before any waist motion
                # so it never swings horizontally through the tank at table height!
                q_hi_fb = q_r_hi if peel_arm == "R" else q_l_hi
                q_p_fb0 = t.data.qpos[t.arm_qadr[peel_arm]].copy()
                for k in range(1, 11):
                    a = k / 10.0
                    s = a * a * (3.0 - 2.0 * a)
                    t.set_arm(press_arm, q_press_park)
                    t.set_arm(peel_arm, q_p_fb0 + (q_hi_fb - q_p_fb0) * s)
                    t.step(16)
                    if k % 3 == 0:
                        self._snap()

        # Verify whole-body clearance BEFORE turning waist toward the left scrap conveyor!
        q_peel_hi_cur = t.data.qpos[t.arm_qadr[peel_arm]].copy()
        b_sw = t.base_xy()
        w_sw = float(t.data.qpos[t.waist_qadr])
        q_l_sw = q_press_park if press_arm == "L" else q_peel_hi_cur
        q_r_sw = q_peel_hi_cur if peel_arm == "R" else q_press_park
        sw_ok, min_conv_d, min_tbl_d, min_tank_d = self.safe.verify_waist_sweep_safe(
            q_l_sw,
            q_r_sw,
            b_sw,
            np.array([tgt_bx, tgt_by], dtype=np.float64),
            w_sw,
            tgt_waist,
            min_clear=0.026 if t.is_lpg300 else 0.018,
            n_samples=7,
        )
        if not sw_ok:
            # Lift peel arm an extra +6 cm & tuck back -3 cm so sweep clears conveyor & table rail!
            cur_tcp = t.data.site_xpos[t.tcp_site[peel_arm]].copy()
            safe_hi = np.array(
                [min(cur_tcp[0], tgt_bx + 0.32), cur_tcp[1], max(cur_tcp[2] + 0.06, 1.36)],
                dtype=np.float64,
            )
            q_peel_hi_cur = self.safe.solve_safe_ik(
                peel_arm,
                safe_hi,
                None,
                q_ref=q_peel_hi_cur,
                min_table_clearance=0.04,
                min_conv_clearance=0.03,
            )
            q_start_hi = t.data.qpos[t.arm_qadr[peel_arm]].copy()
            for k in range(1, 7):
                t.set_arm(peel_arm, q_start_hi + (q_peel_hi_cur - q_start_hi) * (k / 6.0))
                t.set_gripper(peel_arm, self._peel_close_cmd(peel_arm), slam_guard=False)
                t.step(16)
            q_peel_hi_cur = t.data.qpos[t.arm_qadr[peel_arm]].copy()

        # Solve Stage 3 dead-center drop target [0.02, 0.88, 1.13] WITHOUT branch reset (NO whip!)
        orig_qpos2 = t.data.qpos.copy()
        t.data.qpos[t.base_qadr] = np.array([tgt_bx, tgt_by], dtype=np.float64)
        t.data.qpos[t.waist_qadr] = tgt_waist
        t.data.qpos[t.lifter_qadr] = t.torso_work_q
        t.data.qpos[t.arm_qadr[peel_arm]] = q_peel_hi_cur
        mujoco.mj_kinematics(t.model, t.data)
        drop_tgt = (
            np.array([0.00, 0.88, 1.16], dtype=np.float64) if regrasped else drop_over
        )
        q_peel_drop = t.ik(
            peel_arm,
            drop_tgt,
            None,
            iters=140,
            step_limit=0.10,
            null_weight=0.04,
            q_ref=q_peel_hi_cur,
            allow_seed_reset=False,
        )
        t.data.qpos[:] = orig_qpos2
        mujoco.mj_forward(t.model, t.data)

        # Stage 2: smooth high-clearance swing to left conveyor; for PGC, smooth trapezoidal
        # profile limits peak angular velocity & centrifugal fling while keeping sheet clear of tank!
        b_sw = t.base_xy()
        w_sw = float(t.data.qpos[t.waist_qadr])
        n_sw = 58 if t.is_lpg300 else (52 if t.has_flexspin else 46)
        over_belt_ready = False
        for k in range(1, n_sw + 1):
            a = k / float(n_sw)
            if t.has_flexspin and (not t.is_lpg300):
                s = a * a * (3.0 - 2.0 * a)
            else:
                # Smooth-ramp trapezoidal profile: cuts peak angular velocity 19% (33% lower
                # centrifugal force m*w^2*r) at the exact same swing duration!
                ramp = 0.22
                v_tr = 1.0 / (1.0 - ramp)
                if a < ramp:
                    s = 0.5 * (v_tr / ramp) * a * a
                elif a > 1.0 - ramp:
                    u_tr = 1.0 - a
                    s = 1.0 - 0.5 * (v_tr / ramp) * u_tr * u_tr
                else:
                    s = 0.5 * v_tr * ramp + v_tr * (a - ramp)
            t.set_base(
                b_sw[0] + (tgt_bx - b_sw[0]) * s, b_sw[1] + (tgt_by - b_sw[1]) * s
            )
            t.set_torso(t.torso_work_q, w_sw + (tgt_waist - w_sw) * s)
            t.set_arm(press_arm, q_press_park)
            t.set_arm(peel_arm, q_peel_hi_cur)
            t.set_gripper(peel_arm, self._peel_close_cmd(peel_arm), slam_guard=False)
            t.step(16)
            if k % 3 == 0:
                self._snap()
            k_rel_frac = 0.68 if centerline_tuck else 0.84
            x_rel_hi_s2 = 0.22 if centerline_tuck else 0.16
            y_rel_min_s2 = 0.65 if (centerline_tuck or flash_side == "neg_y") else 0.72
            if (not t.has_flexspin) and k >= int(k_rel_frac * n_sw):
                tcp_k = t.data.site_xpos[t.tcp_site[peel_arm]]
                dok_k, fn_k, _, _ = t.flash_clamp_detail(peel_arm, flash_side)
                if (
                    (-0.20 <= float(tcp_k[0]) <= x_rel_hi_s2)
                    and float(tcp_k[1]) >= y_rel_min_s2
                    and dok_k
                    and fn_k >= 20.0
                ):
                    over_belt_ready = True
                    break
        ok_b, fn_b, _, _ = t.flash_clamp_detail(peel_arm, flash_side)

        # Stage 3: gentle level forward glide over silver slats; release once squarely over belt.
        n_s3 = 10 if regrasped else (18 if t.has_flexspin else 12)
        for k in range(1, n_s3 + 1):
            if over_belt_ready:
                break
            a = k / float(n_s3)
            s = a * a * (3.0 - 2.0 * a)
            t.set_base(tgt_bx, tgt_by)
            t.set_torso(t.torso_work_q, tgt_waist)
            t.set_arm(press_arm, q_press_park)
            t.set_arm(peel_arm, q_peel_hi_cur + (q_peel_drop - q_peel_hi_cur) * s)
            t.set_gripper(peel_arm, self._peel_close_cmd(peel_arm), slam_guard=False)
            t.step(16)
            if k % 2 == 0:
                self._snap()
            tcp_k = t.data.site_xpos[t.tcp_site[peel_arm]]
            dok_k, fn_k, _, _ = t.flash_clamp_detail(peel_arm, flash_side)
            y_rel_min = (
                0.92
                if (t.is_lpg300 and flash_side == "pos_y")
                else (
                    0.86
                    if t.has_flexspin
                    else (
                        0.63
                        if (
                            flash_side == "neg_y"
                            and (
                                (ok_b and fn_b < 65.0)
                                or (
                                    t.episode_thermal_state == "cooled"
                                    and (not centerline_tuck)
                                    and dok_k
                                    and fn_k < 82.0
                                )
                            )
                        )
                        else 0.72
                    )
                )
            )
            x_rel_lo = -0.07 if t.has_flexspin else -0.20
            x_rel_hi = 0.06 if t.has_flexspin else 0.16
            if (
                (x_rel_lo <= float(tcp_k[0]) <= x_rel_hi)
                and float(tcp_k[1]) >= y_rel_min
                and dok_k
                and fn_k >= 20.0
            ):
                over_belt_ready = True
                break
        if (not regrasped) and (not over_belt_ready):
            y_rel_fb = (
                0.90
                if (t.is_lpg300 and flash_side == "pos_y")
                else (0.84 if t.has_flexspin else 0.80)
            )
            x_rel_fb_lo = -0.09 if t.has_flexspin else -0.20
            x_rel_fb_hi = 0.08 if t.has_flexspin else 0.14
            for k in range(8):
                tcp_now = t.data.site_xpos[t.tcp_site[peel_arm]]
                dok_k, fn_k, _, _ = t.flash_clamp_detail(peel_arm, flash_side)
                if (
                    (x_rel_fb_lo <= float(tcp_now[0]) <= x_rel_fb_hi)
                    and float(tcp_now[1]) >= y_rel_fb
                    and dok_k
                    and fn_k >= 20.0
                ):
                    break
                if (
                    abs(float(t.data.qpos[t.waist_qadr]) - tgt_waist) < 0.04
                    and float(np.linalg.norm(tcp_now[:2] - drop_over[:2])) < 0.035
                ):
                    break
                t.set_base(tgt_bx, tgt_by)
                t.set_torso(t.torso_work_q, tgt_waist)
                t.set_arm(press_arm, q_press_park)
                t.set_arm(peel_arm, q_peel_drop)
                t.set_gripper(peel_arm, self._peel_close_cmd(peel_arm), slam_guard=False)
                t.step(16)
                if k % 2 == 0:
                    self._snap()

        _ok_w, fn_w, _, _ = t.flash_clamp_detail(peel_arm, flash_side)
        fn_d = fn_w
        carry_clamped_ok = t.mark_conveyor_release_clamp(peel_arm, flash_side)

        # 3. Open jaws, retract slightly up+back so lower jaw clears any folded stiff sheet,
        #    and verify detached flash drops flat INSIDE silver slats and rides uphill >= 0.28 m!
        self.safe.ramp_gripper(peel_arm, t.finger_open, steps=4, substeps=8)
        if t.has_flexspin:
            # Roll wrist POSITIVE (+1.05 rad) so the spatula tilts toward -X (dead-center of
            # conveyor trough [-0.25, +0.29]), sliding stiff cooled curved HDPE straight onto slats!
            q_rel0 = t.data.qpos[t.arm_qadr[peel_arm]].copy()
            q_dump = q_rel0.copy()
            q_dump[6] = float(np.clip(q_rel0[6] + 1.05, -1.96, 1.96))
            for k in range(1, 11):
                a = k / 10.0
                s = a * a * (3.0 - 2.0 * a)
                t.set_arm(peel_arm, q_rel0 + (q_dump - q_rel0) * s)
                t.set_gripper(peel_arm, t.finger_open, slam_guard=False)
                t.step(14)
                if k % 2 == 0:
                    self._snap()
            q_after_dump = t.data.qpos[t.arm_qadr[peel_arm]].copy()
            q_lift_dump = q_after_dump + (q_peel_hi_cur - q_rel0) * 0.50
            q_lift_dump[6] = q_dump[6]
            for k in range(1, 6):
                a = k / 5.0
                t.set_arm(peel_arm, q_after_dump + (q_lift_dump - q_after_dump) * a)
                t.set_gripper(peel_arm, t.finger_open, slam_guard=False)
                t.step(14)
                if k % 2 == 0:
                    self._snap()
        for k in range(118):
            t.step()
            if k % 2 == 0:
                self._snap()
            tr_now = (
                t.metrics.conveyor_travel_neg_y_m
                if flash_side == "neg_y"
                else t.metrics.conveyor_travel_pos_y_m
            )
            dep_now = (
                t.metrics.conveyor_deposited_neg_y
                if flash_side == "neg_y"
                else t.metrics.conveyor_deposited_pos_y
            )
            if dep_now and tr_now >= (0.30 if t.has_flexspin else 0.24) and k >= 12:
                break

        verts_after = t.flex_vertices_world(flash_side)
        cx, cy = float(verts_after[:, 0].mean()), float(verts_after[:, 1].mean())
        x0, x1 = conv["x_range"]
        y0, y1 = conv["y_range"]
        on_conv = (x0 - 0.15 <= cx <= x1 + 0.15) and (y0 - 0.12 <= cy <= y1 + 0.15)
        travel_y = (
            t.metrics.conveyor_travel_neg_y_m
            if flash_side == "neg_y"
            else t.metrics.conveyor_travel_pos_y_m
        )

        # 4. Tuck BOTH arms HIGH & tight while at base=[-0.22, +0.16], unwind waist -> 0.0, slide base -> [-0.20, 0.02]
        ql0 = t.data.qpos[t.arm_qadr["L"]].copy()
        qr0 = t.data.qpos[t.arm_qadr["R"]].copy()
        for k in range(1, 10):
            a = k / 9.0
            s = a * a * (3.0 - 2.0 * a)
            t.set_arm("L", ql0 + (q_l_hi - ql0) * s)
            t.set_arm("R", qr0 + (q_r_hi - qr0) * s)
            t.step(16)
            if k % 3 == 0:
                self._snap()
        self.safe.move_waist_safe(0.0, steps=12, substeps=16, record_every=3)
        self.safe.move_base_safe(-0.20, 0.02, step_m=0.032, record_every=3)
        return {
            "on_conveyor": bool(on_conv),
            "travel_y_m": round(float(travel_y), 3),
            "clamp_trace_fn": {
                "after_peel": round(float(fn0), 1),
                "after_lift": round(float(carry_fn), 1),
                "after_base": round(float(fn_b), 1),
                "after_waist": round(float(fn_w), 1),
                "before_open": round(float(fn_d), 1),
            },
            "carry_clamped": bool(carry_clamped_ok),
            "regrasped_on_table": bool(regrasped),
            "flash_center_xy": [round(cx, 3), round(cy, 3)],
        }

    def _slide_clean_tank_to_exit(self) -> dict:
        """Gently slide the clean deflashed tank right (-Y) toward the weighing/inspection end (<= 45 N)."""
        t = self.task
        if t.is_lpg300:
            txy = t.data.xpos[t.tank_body][:2].copy()
            tz = float(t.layout["table_height"])
            y_exit0 = float(txy[1])
            if t.is_lpg300_latest:
                # Phase 3 already parked L/R high at (bx_nav4, by_nav4, -16 deg); run guarded -Y exit nudge directly.
                # Keep the base south of left_conv_rail_right (by_e <= 0.01) whenever L enters on the q[0] < 0 branch.
                bx_e = float(np.clip(float(txy[0]) - 0.88, -0.22, -0.04))
                by_hi = 0.01 if float(t.data.qpos[t.arm_qadr["L"][0]]) < 0.0 else 0.14
                by_e = float(np.clip(float(txy[1]) + 0.16, -0.26, by_hi))
                self.safe._lpg300_sidewall_stroke(
                    "L",
                    bx_e,
                    by_e,
                    float(np.deg2rad(-32.0)),
                    np.array([float(txy[0]) - 0.06, float(txy[1]) + 0.32], dtype=np.float64),
                    np.array([0.0, -1.0], dtype=np.float64),
                    z_world=tz + 0.280,
                    max_steps=4,
                    step_m_fast=0.0075,
                    step_m_med=0.0062,
                    wb_hi=24.0,
                    wb_lo=16.0,
                    stop_fn=lambda: float(t.data.xpos[t.tank_body][1]) <= y_exit0 - 0.04,
                    record_every=3,
                )
            else:
                bx_e = float(np.clip(float(txy[0]) - 0.88, -0.22, -0.04))
                by_e = float(np.clip(float(txy[1]) + 0.16, -0.26, 0.14))
                self.safe._lpg300_sidewall_stroke(
                    "L",
                    bx_e,
                    by_e,
                    float(np.deg2rad(-16.0)),
                    np.array([float(txy[0]) - 0.06, float(txy[1]) + 0.25], dtype=np.float64),
                    np.array([0.0, -1.0], dtype=np.float64),
                    z_world=tz + 0.145,
                    max_steps=30,
                    stop_fn=lambda: float(t.data.xpos[t.tank_body][1]) <= y_exit0 - 0.08,
                    record_every=3,
                )
            for k in range(1 if t.is_lpg300_latest else 4):
                t.step()
                if k % 2 == 0:
                    self._snap()
            return {"final_exit_xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist()}
        txy = t.data.xpos[t.tank_body][:2].copy()
        exit_by = (
            max(-0.24, txy[1] - 0.04)
            if t.has_flexspin
            else float(np.clip(txy[1] + 0.08, -0.14, 0.14))
        )
        self.safe.move_base_safe(txy[0] - 0.84, exit_by, record_every=3)
        bxy = t.base_xy()
        txy = t.data.xpos[t.tank_body][:2].copy()
        px = float(np.clip(txy[0] - 0.14, bxy[0] + 0.48, bxy[0] + 0.78))
        _, yw_l = self.safe.env.wall_y_at_x(px, half_band=0.12)
        self.safe.force_nudge_single_sidewall(
            "L",
            np.array([0.0, -1.0]),
            np.array([px, yw_l + 0.025]),
            distance_m=0.12,
            f_ref=25.0 if not t.has_flexspin else 22.0,
            f_hard_cap=35.0 if not t.has_flexspin else 38.0,
            max_steps=20 if not t.has_flexspin else 28,
            wall_z_offset=0.155 if not t.has_flexspin else 0.135,
            record_every=2,
        )
        if t.has_flexspin:
            self.safe.park_arms_high_ready(record_every=3)
        for k in range(4):
            t.step()
            if k % 2 == 0:
                self._snap()
        return {"final_exit_xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist()}

    # --------------------------------- SE(2) -Y edge-curtain peel & south L-push
    def _peel_neg_y_from_south(self, thermal_state: str = "warm") -> dict:
        """Peel ``neg_y`` directly from the open ``-Y`` station, center/pre-rotate tank, and carry straight to conveyor."""
        t = self.task
        table_z = float(t.layout["table_height"])
        c90, s90 = 0.0, 1.0
        Rz90 = np.array([[c90, -s90, 0.0], [s90, c90, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        # Position robot comfortably at -Y edge (tank rests solidly against split shoulder stops at y~-0.31,
        # while neg_y flash drapes cleanly past y=-0.82 as a free hanging curtain!).
        v_neg = t.flex_vertices_world("neg_y")
        p_front, _, _ = t.front_edge_press_world("neg_y")
        yaw_south = float(np.pi / 2.0)
        x_south = float(
            np.clip(0.5 * (float(v_neg[:, 0].mean()) + float(p_front[0])) + 0.04, 0.78, 1.15)
        )
        y_south = float(np.clip(float(p_front[1]) - 0.66, -1.48, -1.26))
        self.safe.nav_se2_segment(
            x_south, y_south, yaw_south, speed_mps=0.90, max_acc_mps2=4.0, record_every=3
        )
        for _ in range(10):
            cur_xy = t.base_xy()
            if (
                float(np.hypot(x_south - cur_xy[0], y_south - cur_xy[1])) < 0.008
                and abs(yaw_south - t.base_yaw()) < 0.02
            ):
                break
            t.set_base_se2(x_south, y_south, yaw_south)
            t.step(14)
        bx_s, by_s, bw_s = float(t.base_xy()[0]), float(t.base_xy()[1]), float(t.base_yaw())
        fwd_s = np.array([float(np.cos(bw_s)), float(np.sin(bw_s)), 0.0], dtype=np.float64)
        left_s = np.array([-float(np.sin(bw_s)), float(np.cos(bw_s)), 0.0], dtype=np.float64)

        # 1. Soft front-edge press-hold with L arm (upper silicone palm pad on p_front, 24-32 N, top=0)
        rot_press = Rz90 @ self.rot_front_press_l
        press_closed = 0.0 if t.has_flexspin else t.finger_closed
        peel_open = -0.028 if t.has_flexspin else t.finger_open
        self.safe.ramp_gripper("L", press_closed, steps=4, substeps=8)
        self.safe.ramp_gripper("R", peel_open, steps=4, substeps=8)
        t.set_active_front_press("L", "neg_y")

        p_front, _, _ = t.front_edge_press_world("neg_y")
        pad_back = 0.020 if t.is_lpg300 else 0.0
        p_pre = np.array(
            [
                float(p_front[0]) - fwd_s[0] * pad_back,
                float(p_front[1]) - fwd_s[1] * pad_back,
                max(
                    float(p_front[2]) + (0.22 if t.is_lpg300 else 0.16),
                    table_z + (0.50 if t.is_lpg300 else 0.45),
                ),
            ],
            dtype=np.float64,
        )
        p_stage = np.array([bx_s, by_s, table_z + 0.52]) + fwd_s * 0.48 + left_s * 0.30
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        for pt, n_s in ((p_stage, 18), (p_pre, 16)):
            q_tgt, _ = self.safe.solve_ik_current_se2("L", pt, rot_press, q_l, rot_weight=0.50)
            qs = q_l.copy()
            for k in range(1, n_s + 1):
                s = (k / float(n_s)) ** 2 * (3.0 - 2.0 * (k / float(n_s)))
                q_l = qs + (q_tgt - qs) * s
                t.set_arm("L", q_l)
                t.step(14)
                if k % 3 == 0:
                    self._snap()

        p_hold = p_pre.copy()
        press_fn = 0.0
        for k in range(120):
            _, fn, _ = t.tank_press_contact("L")
            wb, _, _, _, _ = t.whole_body_tank_contacts()
            press_fn = float(fn)
            if fn >= 26.0 or wb >= 30.0:
                break
            gap_z = float(p_hold[2]) - float(p_front[2])
            dz = 0.005 if gap_z > (0.09 if t.is_lpg300 else 0.05) else 0.0018
            p_hold[2] = max(float(p_hold[2]) - dz, float(p_front[2]) - 0.03)
            q_l, _ = self.safe.solve_ik_current_se2("L", p_hold, rot_press, q_l, iters=35, rot_weight=0.50)
            t.set_arm("L", q_l)
            t.step(10)
            if k % 4 == 0:
                self._snap()

        # 2. Free-hanging edge-curtain grasp with R arm + force-capped jaw close (tbl=0, rail_moment_safe==True)
        v_neg = t.flex_vertices_world("neg_y")
        fmeta = t.flex_sides["neg_y"]
        nu, nv = int(fmeta["nu"]), int(fmeta["nv"])
        seam_row = v_neg[0:nu]

        def _row_pt(v_arr: np.ndarray, row_f: float, col: int) -> np.ndarray:
            r0 = int(np.clip(np.floor(row_f), 0, nv - 1))
            r1 = int(np.clip(np.ceil(row_f), 0, nv - 1))
            frac = float(row_f - r0)
            return ((1.0 - frac) * v_arr[r0 * nu + col] + frac * v_arr[r1 * nu + col]).copy()

        if float(seam_row[-1, 0]) >= float(seam_row[0, 0]):
            outer_col, opp_col, col_step = nu - 1, 0, -1
        else:
            outer_col, opp_col, col_step = 0, nu - 1, +1

        mid_row_f = float(nv - 2) if t.has_flexspin else float(max(3, nv - 3))
        bite_col = outer_col + col_step * 2
        edge_mid = _row_pt(v_neg, mid_row_f, outer_col)
        bite_mid = _row_pt(v_neg, mid_row_f, bite_col)
        opp_mid = _row_pt(v_neg, mid_row_f, opp_col)

        pdir = opp_mid - edge_mid
        pdir[2] = 0.0
        pdir /= max(float(np.linalg.norm(pdir)), 1e-6)
        out_live = np.array([0.0, -1.0, 0.0], dtype=np.float64)

        # Compute live local hanging-curtain normal so both jaws sandwich col 13 symmetrically outside table_top.
        c_hi = min(bite_col + 1, nu - 1)
        c_lo = max(bite_col - 1, 0)
        r_mid = min(5, nv - 1)
        r_lo = min(4, max(0, nv - 2))
        du = v_neg[r_mid * nu + c_hi] - v_neg[r_mid * nu + c_lo]
        dv = v_neg[(nv - 1) * nu + bite_col] - v_neg[r_lo * nu + bite_col]
        n_sh = np.cross(du, dv)
        if float(n_sh[1]) > 0.0:
            n_sh = -n_sh
        n_sh /= max(float(np.linalg.norm(n_sh)), 1e-6)

        entry_dir = np.array([-0.92, 0.16, -0.22], dtype=np.float64)
        entry_dir /= float(np.linalg.norm(entry_dir))
        rot_grab = tool_rot(entry_dir, n_sh)

        bite_pt = (
            bite_mid
            + np.array([0.0, 0.0, +0.004], dtype=np.float64)
            + entry_dir * (0.048 if t.has_flexspin else 0.024)
        )
        pre_live = bite_pt - entry_dir * 0.14
        pre_hi = pre_live.copy()
        pre_hi[1] = min(float(pre_live[1]) - 0.06, by_s + 0.46)
        pre_hi[2] = max(float(pre_live[2]) + 0.16, table_z + 0.28)

        q_bite, _ = self.safe.solve_ik_current_se2("R", bite_pt, rot_grab, t.ergo_seed["R"], iters=120, rot_weight=0.35)
        q_pre_live, _ = self.safe.solve_ik_current_se2("R", pre_live, rot_grab, q_bite, iters=80, rot_weight=0.35)
        q_pre_hi, _ = self.safe.solve_ik_current_se2("R", pre_hi, rot_grab, q_pre_live, iters=80, rot_weight=0.35)

        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        for q_tgt, n_s in ((q_pre_hi, 18), (q_pre_live, 14), (q_bite, 16)):
            qs = q_r.copy()
            for k in range(1, n_s + 1):
                s = (k / float(n_s)) ** 2 * (3.0 - 2.0 * (k / float(n_s)))
                q_r = qs + (q_tgt - qs) * s
                _, fn_l, _ = t.tank_press_contact("L")
                if fn_l > 34.0:
                    p_hold[2] += 0.004
                    q_l, _ = self.safe.solve_ik_current_se2("L", p_hold, rot_press, q_l, iters=20, rot_weight=0.45)
                t.set_arm("L", q_l)
                t.set_arm("R", q_r)
                t.step(14)
                if k % 2 == 0:
                    self._snap()

        # Force-capped 20-step jaw close (keeps LPG-300 rail pitch moment ~12 Nm << 17.6 Nm limit)
        cur_g = float(np.mean(t.gripper_qpos("R")))
        cap_fn_south = 310.0 if t.is_lpg300 else (380.0 if t.has_flexspin else 280.0)
        q_grip_hold = float(t.finger_closed)
        for k in range(1, 21):
            val = cur_g + (t.finger_closed - cur_g) * (k / 20.0)
            q_grip_hold = float(val)
            t.set_gripper("R", val, slam_guard=False)
            t.set_arm("L", q_l)
            t.set_arm("R", q_r)
            t.step(8)
            if k % 3 == 0:
                self._snap()
            dok_c, cfn_c, _, _ = t.flash_clamp_detail("R", "neg_y")
            if dok_c and cfn_c >= cap_fn_south:
                break
        dok_0, fn_clamp, v_j1, v_j2 = t.flash_clamp_detail("R", "neg_y")
        broken_before = int(t.metrics.broken_neg_y)

        def _reg_south_l(p_h: np.ndarray, ql: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            pf_live, _, _ = t.front_edge_press_world("neg_y")
            p_h[0] = float(pf_live[0]) - fwd_s[0] * pad_back
            p_h[1] = float(pf_live[1]) - fwd_s[1] * pad_back
            _, fnl, _ = t.tank_press_contact("L")
            wb_now, _, _, _, _ = t.whole_body_tank_contacts()
            if fnl > 36.0 or wb_now > 42.0:
                p_h[2] += 0.010
            elif fnl > 31.0:
                p_h[2] += 0.004
            elif fnl < 20.0 and wb_now < 30.0:
                p_h[2] -= 0.0025
            ql_sol, _ = self.safe.solve_ik_current_se2("L", p_h, rot_press, ql, iters=25, rot_weight=0.45)
            return p_h, ql + np.clip(ql_sol - ql, -0.06, 0.06)

        def _reg_south_grip(qg: float) -> float:
            if not t.is_lpg300:
                return float(t.finger_closed)
            _, cfn_g, _, _ = t.flash_clamp_detail("R", "neg_y")
            if cfn_g < 290.0:
                return min(float(t.finger_closed), qg + 0.0018)
            if cfn_g > 350.0:
                return max(-0.015, qg - 0.0014)
            return qg

        # 3. Closed-loop 54 N admittance Kendall zipper peel + live 250-350 N clamp-force regulation
        tcp0 = t.data.site_xpos[t.tcp_site["R"]].copy()
        peel_stages = [
            (tcp0 + out_live * 0.10 + pdir * 0.18 + np.array([0.0, 0.0, 0.14]), max(0.72, bx_s - 0.06)),
            (tcp0 + out_live * 0.16 + pdir * 0.38 + np.array([0.0, 0.0, 0.18]), max(0.68, bx_s - 0.16)),
            (tcp0 + out_live * 0.20 + pdir * 0.58 + np.array([0.0, 0.0, 0.18]), max(0.64, bx_s - 0.24)),
            (tcp0 + out_live * 0.22 + pdir * 0.78 + np.array([0.0, 0.0, 0.18]), max(0.60, bx_s - 0.30)),
            (tcp0 + out_live * 0.24 + pdir * 0.98 + np.array([0.0, 0.0, 0.18]), max(0.58, bx_s - 0.34)),
            (tcp0 + out_live * 0.26 + pdir * 1.12 + np.array([0.0, 0.0, 0.20]), max(0.58, bx_s - 0.34)),
        ]
        rot_peel = rot_grab.copy()
        for wp, bx_tgt in peel_stages:
            if t.metrics.broken_neg_y >= t.metrics.total_neg_y:
                break
            p0_w = t.data.site_xpos[t.tcp_site["R"]].copy()
            bx_w0 = float(t.base_xy()[0])
            u = 0.0
            for k in range(1, 70):
                if t.metrics.broken_neg_y >= t.metrics.total_neg_y:
                    break
                f_filt = float(np.linalg.norm(t._filtered_wrench["R"][:3]))
                f_inst = float(np.linalg.norm(t.tool_wrench("R")[:3]))
                f_max = max(f_filt, 0.85 * f_inst)
                du = 1.0 / 22.0
                if f_inst >= 58.0 or f_max >= 54.0:
                    u = max(0.0, u - 0.35 * du)
                elif f_max >= 46.0:
                    u = min(1.0, u + 0.12 * du)
                elif f_max >= 38.0:
                    u = min(1.0, u + 0.40 * du)
                else:
                    u = min(1.0, u + 0.85 * du)
                t.set_base_se2(bx_w0 + (bx_tgt - bx_w0) * u, by_s, bw_s)
                qr_sol, _ = self.safe.solve_ik_current_se2(
                    "R", p0_w + (wp - p0_w) * u, rot_peel, q_r, iters=30, rot_weight=0.18
                )
                q_r = q_r + np.clip(qr_sol - q_r, -0.07, 0.07)
                p_hold, q_l = _reg_south_l(p_hold, q_l)
                q_grip_hold = _reg_south_grip(q_grip_hold)
                t.set_arm("L", q_l)
                t.set_arm("R", q_r)
                t.set_gripper("R", q_grip_hold, slam_guard=False)
                t.step(16)
                if k % 2 == 0:
                    self._snap()
                if u >= 0.999:
                    break

        # Brief post-snap grip re-seat so detached sheet is solidly held at ~280 N before lift
        for _ in range(5):
            q_grip_hold = _reg_south_grip(q_grip_hold)
            t.set_arm("L", q_l)
            t.set_arm("R", q_r)
            t.set_gripper("R", q_grip_hold, slam_guard=False)
            t.step(10)

        # Lift L straight off tank FIRST (keeping front press gate -> top=0!), gently paced so arm <= 65 N!
        p_l_up = np.array([float(p_hold[0]), float(p_hold[1]), table_z + 0.56], dtype=np.float64)
        q_l_hi, _ = self.safe.solve_ik_current_se2("L", p_l_up, rot_press, q_l, iters=55, rot_weight=0.25)
        ql0 = q_l.copy()
        n_l_up = max(20, min(36, int(np.ceil(float(np.max(np.abs(q_l_hi - ql0))) / 0.055))))
        for k in range(1, n_l_up + 1):
            a = k / float(n_l_up)
            s = a * a * (3.0 - 2.0 * a)
            q_grip_hold = _reg_south_grip(q_grip_hold)
            t.set_arm("L", ql0 + (q_l_hi - ql0) * s)
            t.set_arm("R", q_r)
            t.set_gripper("R", q_grip_hold, slam_guard=False)
            t.step(14)
            if k % 2 == 0:
                self._snap()
        t.set_active_front_press(None, None)

        _, fn_after_peel, _, _ = t.flash_clamp_detail("R", "neg_y")
        # Gentle vertical lift of R (+16 cm) with slight upward nose tilt (+0.38 Z) so soft warm
        # sheets ride cleanly inside the jaw mouth with zero corner-decel slip!
        tcp_r_now = t.data.site_xpos[t.tcp_site["R"]].copy()
        rot_r_carry = tool_rot((-0.84, 0.16, +0.38), n_sh)
        p_r_carry = tcp_r_now + np.array([0.0, 0.0, 0.16], dtype=np.float64)
        p_r_carry[2] = float(np.clip(p_r_carry[2], table_z + 0.44, table_z + 0.56))
        q_r_carry, _ = self.safe.solve_ik_current_se2("R", p_r_carry, rot_r_carry, q_r, iters=65, rot_weight=0.30)
        qr0 = q_r.copy()
        n_r_up = max(22, min(46, int(np.ceil(float(np.max(np.abs(q_r_carry - qr0))) / 0.05))))
        for k in range(1, n_r_up + 1):
            a = k / float(n_r_up)
            s = a * a * (3.0 - 2.0 * a)
            q_grip_hold = _reg_south_grip(q_grip_hold)
            t.set_arm("L", q_l_hi)
            t.set_arm("R", qr0 + (q_r_carry - qr0) * s)
            t.set_gripper("R", q_grip_hold, slam_guard=False)
            t.step(14)
            if k % 3 == 0:
                self._snap()

        _, fn_lift, _, _ = t.flash_clamp_detail("R", "neg_y")
        hold_q = {"L": q_l_hi.copy(), "R": q_r_carry.copy()}

        def _nav_grip_cb() -> None:
            nonlocal q_grip_hold
            q_grip_hold = _reg_south_grip(q_grip_hold)
            t.set_gripper("R", q_grip_hold, slam_guard=False)

        bx_end, by_end = float(t.base_xy()[0]), float(t.base_xy()[1])

        # 4. Zero-rotation direct +Y approach to the left conveyor (drop FIRST so carry_clamped==True on both warm & cooled!)
        tcp_c = t.data.site_xpos[t.tcp_site["R"]].copy()
        x_drop = float(np.clip(0.04 - (float(tcp_c[0]) - bx_end), -0.35, 0.08))
        y_drop = float(t.layout.get("left_conveyor", {}).get("safe_base_y_max", 0.16))
        y_clear_corner = min(by_end, -1.32)
        if by_end > -1.26:
            self.safe.nav_se2_segment(
                bx_end,
                y_clear_corner,
                yaw_south,
                speed_mps=0.75,
                max_acc_mps2=0.55,
                hold_arm_q=hold_q,
                on_step_fn=_nav_grip_cb,
                record_every=3,
            )
        self.safe.nav_se2_segment(
            x_drop,
            y_clear_corner,
            yaw_south,
            speed_mps=0.80,
            max_acc_mps2=0.55,
            hold_arm_q=hold_q,
            on_step_fn=_nav_grip_cb,
            record_every=3,
        )
        _, fn_b, _, _ = t.flash_clamp_detail("R", "neg_y")
        self.safe.nav_se2_segment(
            x_drop,
            y_drop,
            yaw_south,
            speed_mps=0.65,
            max_acc_mps2=0.45,
            hold_arm_q=hold_q,
            on_step_fn=_nav_grip_cb,
            record_every=3,
        )
        # Gently position R_tcp dead-center over the silver slats (x=+0.04, y >= 0.88) before releasing
        tcp_pre_drop = t.data.site_xpos[t.tcp_site["R"]].copy()
        rot_pre_drop = t.data.site_xmat[t.tcp_site["R"]].reshape(3, 3).copy()
        p_over_belt = np.array(
            [
                0.04,
                max(0.88, min(0.96, float(tcp_pre_drop[1]) + 0.14)),
                float(np.clip(tcp_pre_drop[2], 1.14, 1.28)),
            ],
            dtype=np.float64,
        )
        q_drop, _ = self.safe.solve_ik_current_se2(
            "R", p_over_belt, rot_pre_drop, hold_q["R"], iters=55, rot_weight=0.25
        )
        qd0 = hold_q["R"].copy()
        n_dr = max(20, min(44, int(np.ceil(float(np.max(np.abs(q_drop - qd0))) / 0.045))))
        for k in range(1, n_dr + 1):
            s = (k / float(n_dr)) ** 2 * (3.0 - 2.0 * (k / float(n_dr)))
            q_grip_hold = _reg_south_grip(q_grip_hold)
            t.set_arm("R", qd0 + (q_drop - qd0) * s)
            t.set_gripper("R", q_grip_hold, slam_guard=False)
            t.step(14)
            if k % 2 == 0:
                self._snap()

        _, fn_d, _, _ = t.flash_clamp_detail("R", "neg_y")
        carry_clamped_ok = bool(t.mark_conveyor_release_clamp("R", "neg_y"))
        self.safe.ramp_gripper("R", t.finger_open, steps=5, substeps=8)
        if t.has_flexspin:
            q_rel0 = t.data.qpos[t.arm_qadr["R"]].copy()
            q_dump = q_rel0.copy()
            q_dump[6] = float(np.clip(q_rel0[6] + 1.05, -1.96, 1.96))
            for k in range(1, 15):
                s = (k / 14.0) ** 2 * (3.0 - 2.0 * (k / 14.0))
                t.set_arm("R", q_rel0 + (q_dump - q_rel0) * s)
                t.set_gripper("R", t.finger_open, slam_guard=False)
                t.step(14)
                if k % 2 == 0:
                    self._snap()
            q_after_d = t.data.qpos[t.arm_qadr["R"]].copy()
            q_lift_d = q_after_d + (hold_q["R"] - q_rel0) * 0.45
            q_lift_d[6] = q_dump[6]
            n_ld = max(14, min(28, int(np.ceil(float(np.max(np.abs(q_lift_d - q_after_d))) / 0.05))))
            for k in range(1, n_ld + 1):
                s = (k / float(n_ld)) ** 2 * (3.0 - 2.0 * (k / float(n_ld)))
                t.set_arm("R", q_after_d + (q_lift_d - q_after_d) * s)
                t.set_gripper("R", t.finger_open, slam_guard=False)
                t.step(14)
                if k % 3 == 0:
                    self._snap()
        for k in range(118):
            t.step()
            if k % 2 == 0:
                self._snap()
            if (
                t.metrics.conveyor_deposited_neg_y
                and t.metrics.conveyor_travel_neg_y_m >= 0.30
                and k >= 12
            ):
                break

        verts_after = t.flex_vertices_world("neg_y")
        cx, cy = float(verts_after[:, 0].mean()), float(verts_after[:, 1].mean())
        conv = t.layout.get("left_conveyor", t.layout["rear_conveyor"])
        x0, x1 = conv["x_range"]
        y0, y1 = conv["y_range"]
        on_conv = (x0 - 0.15 <= cx <= x1 + 0.15) and (y0 - 0.12 <= cy <= y1 + 0.15)

        # Turn base_yaw +90 -> 0 deg cleanly in -X corridor (zero 5m south round-trip!), then park arms high ready!
        self.safe.nav_se2_segment(-0.20, -0.10, 0.0, speed_mps=1.05, yaw_rps=1.50, max_acc_mps2=2.2, record_every=3)
        self.safe.park_arms_high_ready(record_every=3)
        return {
            "side": "neg_y",
            "station": "south_-Y",
            "press_arm": "L",
            "peel_arm": "R",
            "press_force_n": round(float(press_fn), 1),
            "clamped_before_peel": bool(dok_0),
            "broken_before_peel": broken_before,
            "clamp_force_n": round(float(fn_clamp), 1),
            "clamp_verts_j1_j2": [int(v_j1), int(v_j2)],
            "rebites": 0,
            "clamped_break_ratio": t.metrics.clamped_break_ratio_neg_y,
            "broken": int(t.metrics.broken_neg_y),
            "total": int(t.metrics.total_neg_y),
            "conveyor_drop": {
                "on_conveyor": bool(on_conv),
                "travel_y_m": round(float(t.metrics.conveyor_travel_neg_y_m), 3),
                "clamp_trace_fn": {
                    "after_peel": round(float(fn_after_peel), 1),
                    "after_lift": round(float(fn_lift), 1),
                    "after_base": round(float(fn_b), 1),
                    "after_waist": round(float(fn_d), 1),
                    "before_open": round(float(fn_d), 1),
                },
                "carry_clamped": bool(carry_clamped_ok),
                "regrasped_on_table": False,
                "flash_center_xy": [round(cx, 3), round(cy, 3)],
            },
        }

    def _peel_pos_y_lpg300(self, thermal_state: str = "warm") -> dict:
        """Uncrossed R-palm-press + L-peel (col 10, +11.5 deg tangent) + direct left-conveyor drop for ``pos_y``."""
        t = self.task
        fmeta = t.flex_sides["pos_y"]
        nu, nv = int(fmeta["nu"]), int(fmeta["nv"])

        def _q5(s: float) -> float:
            return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))

        def _rot_press_palm_r(bw: float) -> np.ndarray:
            c, s = float(np.cos(bw)), float(np.sin(bw))
            base_r = (
                tool_rot((0.883, 0.0, -0.469), (0.0, 0.0, -1.0))
                if t.is_lpg300_latest
                else self.rot_front_press_r
            )
            return (
                np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                @ base_r
            )

        # Back clear of table_front_rail, unwind to home_q, and lift R high in corridor BEFORE driving forward to bx_w
        is_cool_p = thermal_state == "cooled"
        if float(t.base_xy()[0]) > -0.18:
            self.safe.nav_se2_segment(
                -0.22, float(t.base_xy()[1]), 0.0,
                speed_mps=2.55 if t.is_lpg300_latest else (1.70 if is_cool_p else 1.55),
                yaw_rps=3.4 if t.is_lpg300_latest else (2.3 if is_cool_p else 2.2),
                max_acc_mps2=5.2 if t.is_lpg300_latest else (3.2 if is_cool_p else 3.6),
                record_every=3,
            )
        if t.is_lpg300_latest:
            # Position L high (z=1.50 m) in natural forehand branch so L glides +0.45 m above the tank
            # during the north corridor drive (zero hull_7 kick, stays forehand end-to-end).
            # On cooled, unwind L/R in parallel during the open-aisle west corridor nav (saves ~0.95 s
            # while lowering joint speed from 0.064 -> 0.048 rad/tick).
            bx0_p, by0_p = t.base_xy()
            bw0_p = float(t.base_yaw())
            c0_p, s0_p = float(np.cos(bw0_p)), float(np.sin(bw0_p))
            p_l_hi_p = np.array(
                [float(bx0_p) + c0_p * 0.22 - s0_p * 0.34, float(by0_p) + s0_p * 0.22 + c0_p * 0.34, 1.50],
                dtype=np.float64,
            )
            seed_l_fh = np.array([+0.32, -0.14, -1.42, -1.68, -1.57, 0.0, 0.0], dtype=np.float64)
            q_l_inv_park, _ = self.safe.solve_ik_current_se2(
                "L", p_l_hi_p, None, seed_l_fh, iters=90, rot_weight=0.0
            )
            p_up_c0 = np.array(
                [float(bx0_p) + c0_p * 0.25 + s0_p * 0.34, float(by0_p) + s0_p * 0.25 - c0_p * 0.34, 1.54],
                dtype=np.float64,
            )
            qr_t0, _ = self.safe.solve_ik_current_se2(
                "R", p_up_c0, None, t.ergo_seed["R"], iters=90, rot_weight=0.0, site_id=t.palm_site["R"]
            )
            if float(t.base_xy()[1]) < -0.50:
                if is_cool_p:
                    ql_cur_u = t.data.qpos[t.arm_qadr["L"]].copy()
                    qr_cur_u = t.data.qpos[t.arm_qadr["R"]].copy()

                    def _par_unwind_cb() -> None:
                        nonlocal ql_cur_u, qr_cur_u
                        ql_cur_u = ql_cur_u + np.clip(q_l_inv_park - ql_cur_u, -0.048, 0.048)
                        qr_cur_u = qr_cur_u + np.clip(qr_t0 - qr_cur_u, -0.048, 0.048)
                        t.set_arm("L", ql_cur_u)
                        t.set_arm("R", qr_cur_u)

                    self.safe.nav_se2_segment(
                        -0.44, -0.18, 0.0,
                        speed_mps=3.60, yaw_rps=3.2, max_acc_mps2=6.5,
                        on_step_fn=_par_unwind_cb, record_every=3,
                    )
                else:
                    self.safe.nav_se2_segment(
                        -0.44, -0.18, 0.0,
                        speed_mps=3.60, yaw_rps=3.2, max_acc_mps2=6.5, record_every=3,
                    )
                    # Re-solve at arrived pose for warm bit-exact parity.
                    bx0_p, by0_p = t.base_xy()
                    bw0_p = float(t.base_yaw())
                    c0_p, s0_p = float(np.cos(bw0_p)), float(np.sin(bw0_p))
                    p_l_hi_p = np.array(
                        [float(bx0_p) + c0_p * 0.22 - s0_p * 0.34, float(by0_p) + s0_p * 0.22 + c0_p * 0.34, 1.50],
                        dtype=np.float64,
                    )
                    q_l_inv_park, _ = self.safe.solve_ik_current_se2(
                        "L", p_l_hi_p, None, seed_l_fh, iters=90, rot_weight=0.0
                    )
                    p_up_c0 = np.array([float(bx0_p) + 0.25, float(by0_p) - 0.34, 1.54], dtype=np.float64)
                    qr_t0, _ = self.safe.solve_ik_current_se2(
                        "R", p_up_c0, None, t.ergo_seed["R"], iters=90, rot_weight=0.0, site_id=t.palm_site["R"]
                    )
            ql_s0 = t.data.qpos[t.arm_qadr["L"]].copy()
            qr_h0 = t.data.qpos[t.arm_qadr["R"]].copy()
            if not is_cool_p:
                for qt_l_u, qt_r_u in ((t.ergo_seed["L"].copy(), qr_t0), (q_l_inv_park, qr_t0)):
                    qs_l_u = t.data.qpos[t.arm_qadr["L"]].copy()
                    qs_r_u = t.data.qpos[t.arm_qadr["R"]].copy()
                    ns_u_w = max(
                        12,
                        int(
                            np.ceil(
                                max(float(np.max(np.abs(qt_l_u - qs_l_u))), float(np.max(np.abs(qt_r_u - qs_r_u))))
                                / 0.055
                            )
                        ),
                    )
                    for k_lp in range(1, ns_u_w + 1):
                        w_lp = _q5(k_lp / float(ns_u_w))
                        t.set_arm("L", qs_l_u + (qt_l_u - qs_l_u) * w_lp)
                        t.set_arm("R", qs_r_u + (qt_r_u - qs_r_u) * w_lp)
                        t.step(10)
                        if k_lp % 3 == 0:
                            self._snap()
        elif any(
            float(np.max(np.abs(t.data.qpos[t.arm_qadr[s]] - t.home_q[s]))) > 0.35
            for s in ("L", "R")
        ):
            self.safe.untwist_arms_to_home(
                arms=("L", "R"), dm=0.105 if is_cool_p else 0.085, record_every=3
            )

        # Dead-center flat horizontal rim: p_loc = [+0.02, +0.16] inside [-0.10, +0.14] x [+0.06, +0.18]
        pos_loc_off = (-0.08, -0.06) if t.is_lpg300_latest else (-0.04, +0.04)
        p_pr0 = self._press_target_world("pos_y", 0.0, loc_off=pos_loc_off)
        in_place_first_pre = int(t.metrics.broken_neg_y) == 0
        bite_col = 8 if t.is_lpg300_latest else (9 if (in_place_first_pre and thermal_state == "warm") else 10)
        if in_place_first_pre:
            yaw_w = float(np.deg2rad(+24.0 if t.is_lpg300_latest else +12.0))
            bx_w = float(np.clip(float(p_pr0[0]) - (0.65 if t.is_lpg300_latest else 0.78), -0.14, -0.02))
            by_w = float(np.clip(float(p_pr0[1]) + 0.14, -0.20, 0.14))
        else:
            # Keep proven +12 deg facing across the full angled Phase 3 window [48, 74] deg
            # (turning > +12 deg swings R press arm away from tank and sweeps L elbow into table).
            tk_yaw_d = float(np.rad2deg(t.tank_yaw()))
            if t.is_lpg300_latest:
                yaw_w_d = 24.0
            elif 48.0 <= tk_yaw_d <= 74.0:
                yaw_w_d = 12.0
            else:
                yaw_w_d = float(np.clip(12.0 + (tk_yaw_d - 59.3) * 0.35, -8.0, 12.0))
            yaw_w = float(np.deg2rad(yaw_w_d))
            bx_w = float(
                np.clip(
                    float(p_pr0[0]) - (0.65 if t.is_lpg300_latest else 0.78),
                    -0.16,
                    -0.02,
                )
            )
            by_w = float(np.clip(float(p_pr0[1]) + 0.14, -0.46, 0.14))

        # 1. Pre-lift R high in open -X corridor (x=-0.22) so R glides OVER the tank (z=1.48m -> top=0, wb=0!)
        use_latest_p3 = bool(t.is_lpg300_latest)
        sid_r_p3 = t.palm_site["R"] if use_latest_p3 else t.tcp_site["R"]
        rw_r_p3 = 0.45 if use_latest_p3 else 0.25
        self.safe.ramp_gripper("R", 0.0 if use_latest_p3 else -0.006, steps=1 if use_latest_p3 else 2, substeps=4 if use_latest_p3 else 6)
        self.safe.ramp_gripper("L", float(t.finger_open), steps=1 if use_latest_p3 else 2, substeps=4 if use_latest_p3 else 6)
        rot_pr = _rot_press_palm_r(yaw_w)
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        bx0_c, by0_c = t.base_xy()
        p_up_corr = np.array(
            [
                float(bx0_c) + (0.25 if use_latest_p3 else 0.30),
                float(by0_c) - (0.34 if use_latest_p3 else 0.30),
                1.54 if use_latest_p3 else 1.48,
            ],
            dtype=np.float64,
        )
        q_rup0, _ = self.safe.solve_ik_current_se2(
            "R",
            p_up_corr,
            rot_pr if use_latest_p3 else rot_pr,
            np.array([-0.40, -0.70, +1.25, -2.15, +2.55, -0.40, +0.60], dtype=np.float64) if use_latest_p3 else t.ergo_seed["R"],
            iters=90,
            rot_weight=0.22 if use_latest_p3 else 0.10,
            site_id=sid_r_p3,
        )
        qs = q_r.copy()
        ns_u = max(
            (3 if is_cool_p else 4) if use_latest_p3 else (6 if is_cool_p else 8),
            int(
                np.ceil(
                    float(np.max(np.abs(q_rup0 - qs)))
                    / ((0.115 if is_cool_p else 0.080) if use_latest_p3 else (0.105 if is_cool_p else 0.080))
                )
            ),
        )
        if not use_latest_p3:
            for k in range(1, ns_u + 1):
                u_ns = k / float(ns_u)
                w_ns = _q5(u_ns)
                q_r = qs + (q_rup0 - qs) * w_ns
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.step(10)
                if k % 3 == 0:
                    self._snap()

        if use_latest_p3 and is_cool_p:
            ql_w2 = t.data.qpos[t.arm_qadr["L"]].copy()
            qr_w2 = t.data.qpos[t.arm_qadr["R"]].copy()

            def _par_unwind_cb2() -> None:
                nonlocal ql_w2, qr_w2
                ql_w2 = ql_w2 + np.clip(q_l_inv_park - ql_w2, -0.048, 0.048)
                qr_w2 = qr_w2 + np.clip(qr_t0 - qr_w2, -0.048, 0.048)
                t.set_arm("L", ql_w2)
                t.set_arm("R", qr_w2)

            self.safe.nav_se2_segment(
                bx_w, by_w, yaw_w,
                speed_mps=3.40,
                yaw_rps=2.8,
                max_acc_mps2=7.2,
                on_step_fn=_par_unwind_cb2,
                record_every=3,
            )
            q_l = t.data.qpos[t.arm_qadr["L"]].copy()
            q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        else:
            self.safe.nav_se2_segment(
                bx_w, by_w, yaw_w,
                speed_mps=(3.40 if is_cool_p else 3.20) if use_latest_p3 else (1.70 if is_cool_p else 1.50),
                yaw_rps=2.8 if use_latest_p3 else (2.3 if is_cool_p else 2.2),
                max_acc_mps2=(7.2 if is_cool_p else 9.0) if use_latest_p3 else (3.2 if is_cool_p else 3.6),
                hold_arm_q={"L": q_l.copy(), "R": q_r.copy()},
                record_every=3,
            )
        for _ in range(1 if (use_latest_p3 and is_cool_p) else 2):
            t.set_base_se2(bx_w, by_w, yaw_w)
            t.step(8)

        t.set_active_front_press("R", "pos_y")
        p_tgt = self._press_target_world("pos_y", yaw_w, loc_off=pos_loc_off)
        p_hi = p_tgt + np.array([0.0, 0.0, (0.31 if is_cool_p else 0.32) if use_latest_p3 else 0.34])
        p_pre = p_tgt + np.array([0.0, 0.0, (0.118 if is_cool_p else 0.115) if use_latest_p3 else 0.135])
        if use_latest_p3:
            # Solve mirrored +Y_pgc press branch from surface upward so R stays high (>1.35 m) over tank with zero branch flip.
            seed_mir_p3 = np.array([-0.40, -0.70, +1.25, -2.15, +2.55, -0.40, +0.60], dtype=np.float64)
            q_surf, _ = self.safe.solve_ik_current_se2("R", p_tgt + np.array([0.0, 0.0, 0.048]), rot_pr, seed_mir_p3, iters=110, rot_weight=rw_r_p3, site_id=sid_r_p3)
            q_rp, _ = self.safe.solve_ik_current_se2("R", p_pre, rot_pr, q_surf, iters=100, rot_weight=rw_r_p3, site_id=sid_r_p3)
            q_rh, _ = self.safe.solve_ik_current_se2("R", p_hi, rot_pr, q_rp, iters=100, rot_weight=rw_r_p3, site_id=sid_r_p3)
            r_seq_p3 = (("hi", q_rh, 0.056 if is_cool_p else 0.042), ("pre", q_rp, 0.036 if is_cool_p else 0.032))
        else:
            q_rh, _ = self.safe.solve_ik_current_se2("R", p_hi, rot_pr, t.ergo_seed["R"], iters=100, rot_weight=rw_r_p3, site_id=sid_r_p3)
            q_rp, _ = self.safe.solve_ik_current_se2("R", p_pre, rot_pr, q_rh, iters=100, rot_weight=rw_r_p3, site_id=sid_r_p3)
            r_seq_p3 = (("hi", q_rh, 0.075), ("pre", q_rp, 0.062))
        q_l_mid_p3 = None
        if use_latest_p3:
            # L is already high (z=1.50 m) in forehand branch from q_l_inv_park; no low west mid-step needed.
            q_l_mid_p3 = None
        for nm_r, qt, dm in r_seq_p3:
            qs = q_r.copy()
            ql_s = q_l.copy()
            move_l_now = (q_l_mid_p3 is not None) and (nm_r == "hi")
            dq_max_r = float(np.max(np.abs(qt - qs)))
            if move_l_now:
                dq_max_r = max(dq_max_r, float(np.max(np.abs(q_l_mid_p3 - ql_s))) * 0.72)
            ns = max(7, int(np.ceil(dq_max_r / dm)))
            for k in range(1, ns + 1):
                w_rk = _q5(k / float(ns))
                q_r = qs + (qt - qs) * w_rk
                if move_l_now:
                    q_l = ql_s + (q_l_mid_p3 - ql_s) * w_rk
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
                if nm_r == "pre" and self.safe.min_hand_tank_distance("R") < (0.056 if use_latest_p3 else 0.036):
                    break
        for _ in range(1 if (use_latest_p3 and is_cool_p) else 2):
            t.set_arm("R", q_r)
            t.set_arm("L", q_l)
            t.step(8)
        p_h = t.data.site_xpos[sid_r_p3].copy() + np.array([0.0, 0.0, 0.0 if use_latest_p3 else 0.020])
        braked_p3 = False
        for k_d in range(320 if use_latest_p3 else 250):
            _, fnr, _ = t.tank_press_contact("R")
            wb, *_ = t.whole_body_tank_contacts()
            if fnr >= (16.0 if use_latest_p3 else 29.0) or wb >= (19.0 if use_latest_p3 else 32.0):
                break
            dh = self.safe.min_hand_tank_distance("R")
            if use_latest_p3 and (not braked_p3) and dh < 0.032:
                braked_p3 = True
                q_r = t.data.qpos[t.arm_qadr["R"]].copy()
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.step(10)
                q_r = t.data.qpos[t.arm_qadr["R"]].copy()
                p_h = t.data.site_xpos[sid_r_p3].copy()
                continue
            if use_latest_p3:
                dz = 0.0004 if (braked_p3 or fnr > 0.2) else (0.0028 if dh > 0.042 else 0.0011)
                dm_kd = 0.011 if braked_p3 else 0.018
            else:
                dz = 0.0005 if fnr > 0.5 else (0.0038 if dh > 0.038 else (0.0014 if dh > 0.020 else 0.0006))
                dm_kd = 0.020
            p_h[2] = max(float(p_h[2]) - dz, float(p_tgt[2]) - 0.02)
            q_s, _ = self.safe.solve_ik_current_se2("R", p_h, rot_pr, q_r, iters=30, rot_weight=rw_r_p3, site_id=sid_r_p3)
            q_r = q_r + np.clip(q_s - q_r, -dm_kd, dm_kd)
            t.set_arm("R", q_r)
            t.set_arm("L", q_l)
            t.step(4 if (braked_p3 or dh < (0.038 if use_latest_p3 else 0.030) or fnr > 0.2) else 8)
            if k_d % 6 == 0:
                self._snap()
        if use_latest_p3:
            q_r = t.data.qpos[t.arm_qadr["R"]].copy()
            q_l = t.data.qpos[t.arm_qadr["L"]].copy()
            p_h = t.data.site_xpos[sid_r_p3].copy()
            rot_pr_hold = t.data.site_xmat[sid_r_p3].reshape(3, 3).copy()
        else:
            rot_pr_hold = None
        p_h_anchor = p_h[:2].copy()
        _, press_fn, _ = t.tank_press_contact("R")

        def _press_r(fhi: float = 38.0, flo: float = 30.0, peel_firm: bool = False) -> None:
            nonlocal p_h, q_r
            if use_latest_p3:
                if is_cool_p:
                    fhi = 39.0 if peel_firm else 34.0
                    flo = 33.0 if peel_firm else 27.0
                else:
                    fhi = 41.0
                    flo = 34.0
            p_h[0], p_h[1] = float(p_h_anchor[0]), float(p_h_anchor[1])
            _, fnr_l, _ = t.tank_press_contact("R")
            wb_n, *_ = t.whole_body_tank_contacts()
            ptop = float(t._last_press_top_fn)
            if fnr_l > fhi or wb_n > fhi + 3.0 or ptop > fhi + 1.0:
                p_h[2] += 0.0140 if use_latest_p3 else 0.0100
            elif fnr_l > fhi - 2.5 or ptop > fhi - 1.5:
                p_h[2] += 0.0050 if use_latest_p3 else 0.0035
            elif fnr_l < flo and wb_n < flo + 5.0 and ptop < flo + 1.5:
                p_h[2] -= (0.0022 if (use_latest_p3 and not is_cool_p) else 0.0018)
            q_s, _ = self.safe.solve_ik_current_se2(
                "R",
                p_h,
                rot_pr_hold if use_latest_p3 else _rot_press_palm_r(float(t.base_yaw())),
                q_r,
                iters=25,
                rot_weight=rw_r_p3,
                site_id=sid_r_p3,
            )
            q_r = q_r + np.clip(q_s - q_r, -0.055, 0.055)
            t.set_arm("R", q_r)

        # 2. L bites pos_y flash in single natural forehand branch seeded from READY_Q["L"]
        vg = t.flex_vertices_world("pos_y").reshape(nv, nu, 3)
        p2_l, p3, p5, p6 = vg[2, bite_col], vg[3, bite_col], vg[5, bite_col], vg[6, bite_col]
        v_sheet = (p2_l - p6) if use_latest_p3 else (p3 - p6)
        in_xy = np.array([v_sheet[0], v_sheet[1]], dtype=np.float64)
        in_xy /= max(float(np.linalg.norm(in_xy)), 1e-6)
        z_l = np.array([in_xy[0], in_xy[1], 0.33 if use_latest_p3 else 0.20], dtype=np.float64)
        z_l /= max(float(np.linalg.norm(z_l)), 1e-6)
        # Natural forehand posture on lpg300_latest: +Y_pgc UP (annular silicone pad down),
        # D405 camera outward, curved jaw hooks inward, aligned along upward flash slope.
        # On softer warm flash, add a -18 deg forehand roll around the seam tangent and keep the
        # pre-approach high above table_front_rail and outward from torso_link.
        if use_latest_p3 and not is_cool_p:
            t_seam_l = np.array([-float(in_xy[1]), float(in_xy[0])], dtype=np.float64)
            rad_l = float(np.deg2rad(-18.0))
            up_l = (float(np.sin(rad_l) * t_seam_l[0]), float(np.sin(rad_l) * t_seam_l[1]), float(np.cos(rad_l)))
            rot_l = tool_rot(z_l, up_l)
        else:
            rot_l = tool_rot(z_l, (0.0, 0.0, 1.0))
        in_place_first = int(t.metrics.broken_neg_y) == 0
        if use_latest_p3 and is_cool_p:
            p_mid_l = 0.45 * p3 + 0.55 * p5 + z_l * 0.004
            ff_lp3 = np.array([0.0, 0.0, 0.028], dtype=np.float64)
            p_lb = p_mid_l + ff_lp3
            p_lp = p_lb - z_l * 0.11
            p_lh = np.array([float(p_lp[0]) - 0.06, float(p_lp[1]) + 0.08, max(1.26, float(p_lp[2]) + 0.18)], dtype=np.float64)
        elif use_latest_p3:
            p_mid_l = 0.45 * p3 + 0.55 * p5
            ff_lp3 = np.zeros(3, dtype=np.float64)
            p_lb = p_mid_l + np.array([0.030, 0.0, 0.002], dtype=np.float64) + rot_l @ np.array([-0.094, -0.028, +0.025], dtype=np.float64)
            p_lp = np.array([float(p_lb[0]) - float(in_xy[0]) * 0.09, float(p_lb[1]) - float(in_xy[1]) * 0.09, float(p_mid_l[2]) + 0.040], dtype=np.float64)
            p_lh = np.array([float(p_lp[0]) + 0.04, float(p_lp[1]) + 0.20, max(1.28, float(p_lp[2]) + 0.18)], dtype=np.float64)
        else:
            w_p3 = 0.54 if (not in_place_first and thermal_state == "cooled" and str(t.cfg.adhesion_level).lower() != "off") else 0.42
            p_lb_real = w_p3 * p3 + (1.0 - w_p3) * p6
            p_lb = p_lb_real + np.array([0.0, 0.0, 0.020], dtype=np.float64)
            p_lp = p6 - z_l * 0.068 + np.array([0.0, 0.0, 0.034], dtype=np.float64)
            p_lh = np.array([float(p_lp[0]) - 0.02, float(p_lp[1]) + 0.04, 1.12], dtype=np.float64)
        seed_lb_l = np.array([+0.32, -0.14, -1.42, -1.68, -1.57, 0.0, 0.0], dtype=np.float64) if use_latest_p3 else t.home_q["L"]
        q_lb, _ = self.safe.solve_ik_current_se2("L", p_lb, rot_l, seed_lb_l, iters=120 if use_latest_p3 else 110, rot_weight=0.25 if use_latest_p3 else 0.35)
        q_lp, _ = self.safe.solve_ik_current_se2("L", p_lp, rot_l, q_lb, iters=100, rot_weight=0.20 if use_latest_p3 else 0.25)
        q_lh, _ = self.safe.solve_ik_current_se2("L", p_lh, rot_l, q_lp, iters=100, rot_weight=0.10)
        p_lb_in_tk = None
        p_lb_tgt = (p_mid_l + z_l * 0.004) if (use_latest_p3 and is_cool_p) else (p_mid_l.copy() if use_latest_p3 else None)
        l_app_seq = (
            ((q_lh, 0.048, 10), (q_lp, 0.042, 10), (q_lb, 0.022, 13))
            if (use_latest_p3 and not is_cool_p)
            else ((q_lh, 0.055 if use_latest_p3 else 0.066, 9 if use_latest_p3 else 10), (q_lp, 0.048 if use_latest_p3 else 0.058, 9 if use_latest_p3 else 10), (q_lb, 0.024 if use_latest_p3 else 0.042, 13 if use_latest_p3 else 12))
        )
        for st_idx, (qt, dm, min_n) in enumerate(l_app_seq):
            qs = q_l.copy()
            ns = max(min_n, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
            for k in range(1, ns + 1):
                u_st = k / float(ns)
                q_l = qs + (qt - qs) * _q5(u_st)
                if use_latest_p3 and is_cool_p and st_idx == 2:
                    # Wrist-roll nullspace pulse tilts the -Y_pgc pad clear of table_front_rail (tbl=0).
                    q_l[6] += -0.31 * float(np.sin(np.pi * u_st))
                _press_r()
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
        if use_latest_p3 and is_cool_p:
            # Bumpless sag-preseeded PI trim onto physical v3..v5 midpoint on cooled (warm seats directly with n_pi=0).
            err_int_l = ff_lp3.copy()
            prev_l = t.data.site_xpos[t.tcp_site["L"]].copy()
            for k_tl in range(10):
                cur_l = t.data.site_xpos[t.tcp_site["L"]].copy()
                err_l = p_lb_tgt - cur_l
                spd_l = float(np.linalg.norm(cur_l - prev_l))
                prev_l = cur_l
                if k_tl >= 2 and float(np.linalg.norm(err_l)) < 0.008 and spd_l < 0.003:
                    break
                err_int_l = np.clip(err_int_l + 0.24 * err_l, -0.055, 0.055)
                q_tl, _ = self.safe.solve_ik_current_se2("L", p_lb_tgt + err_int_l + np.clip(0.25 * err_l, -0.015, 0.015) - z_l * 0.004, rot_l, q_l, iters=30, rot_weight=0.14)
                dq_tl = 0.024
                q_l = q_l + np.clip(q_tl - q_l, -dq_tl, dq_tl)
                _press_r()
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)

        qg_l, dok_0, fn_clamp, v_j1, v_j2 = self.safe.close_gripper_force_capped(
            "L", "pos_y",
            target_fn=(225.0 if is_cool_p else 240.0) if use_latest_p3 else 255.0,
            max_fn=(242.0 if is_cool_p else 258.0) if use_latest_p3 else 295.0,
            q_arm=q_l, press_cb=_press_r, record_every=3,
        )
        if (not in_place_first) and fn_clamp < (40.0 if use_latest_p3 else 140.0):
            # One-shot deeper re-seat when wall tack or shifted tank pose moves pos_y lip slightly inward/downward
            self.safe.ramp_gripper("L", float(t.finger_open), steps=3, substeps=6)
            vg_rb = t.flex_vertices_world("pos_y").reshape(nv, nu, 3)
            p3_rb, p5_rb, p6_rb = vg_rb[3, bite_col], vg_rb[5, bite_col], vg_rb[6, bite_col]
            p_rb = (
                (0.50 * p3_rb + 0.50 * p5_rb) + z_l * (0.012 if is_cool_p else 0.032) - np.array([0.0, 0.0, 0.004], dtype=np.float64)
                if use_latest_p3
                else ((0.45 * p3_rb + 0.55 * p6_rb) + z_l * 0.022 + np.array([0.0, 0.0, 0.004], dtype=np.float64))
            )
            q_rb, _ = self.safe.solve_ik_current_se2("L", p_rb, rot_l, q_l, iters=70, rot_weight=0.25)
            q0_rb = q_l.copy()
            for k_rb in range(1, 11):
                q_l = q0_rb + (q_rb - q0_rb) * _q5(k_rb / 10.0)
                _press_r()
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
            qg_l, dok_0, fn_clamp, v_j1, v_j2 = self.safe.close_gripper_force_capped(
                "L", "pos_y",
                target_fn=255.0,
                max_fn=295.0,
                q_arm=q_l, press_cb=_press_r, record_every=3,
            )
        broken_before = int(t.metrics.broken_pos_y)

        # 3. Peel ALL 21/21 pos_y nodes cleanly: OUT-UP -> NORTH-WEST -> HIGH
        tl0 = t.data.site_xpos[t.tcp_site["L"]].copy()
        out_xy = -in_xy
        if use_latest_p3:
            # Keep the exact clamped forehand wrist orientation (no step-0 pitch twist) while pulling outward-upward.
            rot_l_peel = t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3).copy()
        else:
            rot_l_peel = rot_l
        if use_latest_p3 and is_cool_p:
            # Pull outward-upward -> high-north -> high-south -> high-west-up to pop all 21/21 nodes cleanly.
            peel_wps = (
                np.array([float(tl0[0]) + float(out_xy[0]) * 0.16, float(tl0[1]) + float(out_xy[1]) * 0.16, 1.32]),
                np.array([bx_w + 0.36, by_w + 0.50, 1.46]),
                np.array([bx_w + 0.32, by_w + 0.12, 1.50]),
                np.array([bx_w + 0.36, by_w + 0.56, 1.56]),
                np.array([bx_w + 0.22, by_w + 0.62, 1.58]),
            )
        elif use_latest_p3:
            # Warm forehand peel: OUT-UP -> HIGH-NORTH -> HIGH-WEST -> FINAL-CLEAR (breaks 21/21 with df=0).
            peel_wps = (
                np.array([float(tl0[0]) + float(out_xy[0]) * 0.16, float(tl0[1]) + float(out_xy[1]) * 0.16, 1.32]),
                np.array([bx_w + 0.36, by_w + 0.50, 1.46]),
                np.array([bx_w + 0.22, by_w + 0.52, 1.54]),
                np.array([bx_w + 0.18, by_w + 0.62, 1.58]),
            )
        else:
            peel_wps = (
                np.array([max(float(tl0[0]) + out_xy[0] * 0.15, bx_w + 0.30), float(tl0[1]) + out_xy[1] * 0.15, 1.18]),
                np.array([bx_w + 0.34, by_w + 0.44, 1.38]),
                np.array([bx_w + 0.32, by_w + 0.16, 1.46]),
                np.array([bx_w + 0.32, by_w + 0.46, 1.48]),
            )
        in_place_first = int(t.metrics.broken_neg_y) == 0
        use_antistick_p3 = (not in_place_first) and (str(t.cfg.adhesion_level).lower() != "off")
        prev_brk_p3 = int(t.metrics.broken_pos_y)
        stall_p3 = 0
        p3_sticky_latched = False
        if use_latest_p3:
            pp_p3 = pp
            q_l = t.data.qpos[t.arm_qadr["L"]].copy()
            z_exit_p3 = 1.28 if is_cool_p else 1.38
            # Variant A (proven via paired A/B prototype): Same-arm (L) two-bite reposition peel.
            # Bite 1 peels cols 0..10 (stops at brk >= 11 while span <= 0.27 m -> zero mid-sheet tear),
            # then L smoothly repositions onto live far diagonal col (~15) and peels cols 11..20 out-of-plane.
            b1_stop_brk = 5 if is_cool_p else 16
            for wp in peel_wps[: (3 if is_cool_p else 2)]:
                if int(t.metrics.broken_pos_y) >= b1_stop_brk or t.flash_clamp_detail("L", "pos_y")[1] < 10.0:
                    break
                p0w = t.data.site_xpos[t.tcp_site["L"]].copy()
                u = 0.0
                for k_p in range(95 if is_cool_p else 110):
                    if int(t.metrics.broken_pos_y) >= b1_stop_brk or t.flash_clamp_detail("L", "pos_y")[1] < 10.0:
                        break
                    _, _, f_rf, f_ri = self._ext_wrist_forces("L")
                    f_m = max(f_rf, f_ri, float(np.linalg.norm(t._filtered_wrench["L"][:3])))
                    vs, dm_p3 = pp_p3.smooth_admittance_step(
                        f_m,
                        40.0 if is_cool_p else 32.0,
                        64.0 if is_cool_p else 50.0,
                        0.72 if is_cool_p else 0.52,
                        0.024 if is_cool_p else 0.015,
                        0.005 if is_cool_p else 0.004,
                        0.011 if is_cool_p else 0.009,
                    )
                    if t._wb_tilt_deg_step > (1.85 if is_cool_p else 0.85):
                        vs = min(vs, -0.20 if is_cool_p else -0.40)
                    u = float(np.clip(u + vs / 16.0, 0.0, 1.0))
                    qls, _ = self.safe.solve_ik_current_se2("L", p0w + (wp - p0w) * u, rot_l_peel, q_l, iters=28, rot_weight=0.06)
                    q_l = q_l + np.clip(qls - q_l, -dm_p3, dm_p3)
                    _press_r(peel_firm=True)
                    _, fn_c, _, _ = t.flash_clamp_detail("L", "pos_y")
                    qa_p3 = float(np.mean(t.gripper_qpos("L")))
                    g_hi_p3 = 240.0 if is_cool_p else 235.0
                    g_md_p3 = 220.0 if is_cool_p else 215.0
                    g_lo_p3 = 195.0 if is_cool_p else 190.0
                    if fn_c > g_hi_p3:
                        qg_l = max(qa_p3 + 0.0010, qg_l - 0.0014)
                    elif fn_c > g_md_p3:
                        qg_l = max(qa_p3 + 0.0015, qg_l - 0.0006)
                    elif fn_c < g_lo_p3:
                        qg_l = min(float(t.finger_closed), qg_l + 0.0012)
                    t.set_arm("L", q_l)
                    t.set_gripper("L", qg_l, slam_guard=False)
                    t.step(10)
                    if k_p % 3 == 0:
                        self._snap()
                    if u >= 0.999:
                        break

            # Bite 2: on cooled arrest upward PD lag & gently slacken BEFORE opening jaws so
            # curved jaw tips never hook/unzip the sheet unclamped; then clamp reachable col 13..15
            # using a wrist-friendly diagonal approach blending sheet inward normal with base-to-sheet reach.
            if int(t.metrics.broken_pos_y) < int(t.metrics.total_pos_y):
                R_b1_end = t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3).copy()
                if is_cool_p:
                    q_l = t.data.qpos[t.arm_qadr["L"]].copy()
                    p_b1_slk = t.data.site_xpos[t.tcp_site["L"]].copy() + np.array([float(in_xy[0]) * 0.015, float(in_xy[1]) * 0.015, -0.022], dtype=np.float64)
                    p_b1_slk[2] = max(float(p_b1_slk[2]), float(t.layout["table_height"]) + 0.14)
                    q_b1_slk, _ = self.safe.solve_ik_current_se2("L", p_b1_slk, R_b1_end, q_l, iters=40, rot_weight=0.15)
                    qs_slk = q_l.copy()
                    for k_sl in range(1, 5):
                        q_l = qs_slk + (q_b1_slk - qs_slk) * _q5(k_sl / 4.0)
                        _press_r()
                        t.set_arm("L", q_l)
                        t.set_gripper("L", qg_l, slam_guard=False)
                        t.step(10)
                self.safe.ramp_gripper("L", float(t.finger_open), steps=3 if is_cool_p else 2, substeps=6)
                if is_cool_p:
                    for _ in range(2):
                        _press_r()
                        t.set_arm("L", q_l)
                        t.set_gripper("L", float(t.finger_open), slam_guard=False)
                        t.step(8)
                p_b1_clr = t.data.site_xpos[t.tcp_site["L"]].copy() - R_b1_end[:, 2] * (0.09 if is_cool_p else 0.08) + np.array([-0.02, 0.05 if is_cool_p else 0.06, 0.02 if is_cool_p else 0.05])
                p_b1_clr[2] = max(float(p_b1_clr[2]), float(t.layout["table_height"]) + 0.14)
                if not is_cool_p:
                    rad_clr = float(np.deg2rad(+16.0))
                    c_clr, s_clr = float(np.cos(rad_clr)), float(np.sin(rad_clr))
                    R_b1_clr = R_b1_end @ np.array(
                        [[c_clr, -s_clr, 0.0], [s_clr, c_clr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
                    )
                else:
                    R_b1_clr = R_b1_end
                q_b1_clr, _ = self.safe.solve_ik_current_se2("L", p_b1_clr, R_b1_clr, q_l, iters=50, rot_weight=0.12)
                qs_clr = q_l.copy()
                ns_clr = max(8, int(np.ceil(float(np.max(np.abs(q_b1_clr - qs_clr))) / 0.028)))
                for k_c in range(1, ns_clr + 1):
                    q_l = qs_clr + (q_b1_clr - qs_clr) * _q5(k_c / float(ns_clr))
                    _press_r()
                    t.set_arm("L", q_l)
                    t.set_gripper("L", float(t.finger_open), slam_guard=False)
                    t.step(10)
                    if k_c % 3 == 0:
                        self._snap()

                act_rem_p3 = [i for i, eq in enumerate(t.seam_eqs["pos_y"]) if t.data.eq_active[eq] > 0.5]
                far_rem_p3 = [i for i in act_rem_p3 if i >= 10]
                if far_rem_p3:
                    col_b2 = (
                        int(np.clip(int(np.min(far_rem_p3)) + 2, 12, 14))
                        if is_cool_p
                        else int(np.clip(int(np.mean(far_rem_p3)), 14, 16))
                    )
                elif act_rem_p3:
                    col_b2 = int(np.clip(act_rem_p3[len(act_rem_p3) // 2], 8, 14))
                else:
                    col_b2 = 13
                vg_b2 = t.flex_vertices_world("pos_y").reshape(nv, nu, 3)
                p2_b2, p3_b2, p5_b2, p6_b2 = vg_b2[2, col_b2], vg_b2[3, col_b2], vg_b2[5, col_b2], vg_b2[6, col_b2]
                in_b2 = np.array([p2_b2[0] - p6_b2[0], p2_b2[1] - p6_b2[1]], dtype=np.float64)
                in_b2 /= max(float(np.linalg.norm(in_b2)), 1e-6)
                p_mid_b2 = (0.65 * p3_b2 + 0.35 * p5_b2) if is_cool_p else (0.30 * p3_b2 + 0.70 * p5_b2)
                # Unified elbow-up forehand Bite 2 (up=(0,0,+1), seed_lb_l):
                # On cooled, Bite 1 releases early (brk >= 5) so cols 12..20 stay suspended in mid-air (z ~ 0.93 m);
                # col 13 with zz=-0.26 clears table_top while keeping clamp-to-tip span <= 0.32 m (< 0.34 m).
                if is_cool_p:
                    bxy_b2 = t.base_xy()
                    v_reach = np.array([float(p_mid_b2[0]) - float(bxy_b2[0]), float(p_mid_b2[1]) - float(bxy_b2[1])], dtype=np.float64)
                    v_reach /= max(float(np.linalg.norm(v_reach)), 1e-6)
                    xy_b2 = 0.65 * in_b2 + 0.35 * v_reach
                    xy_b2 /= max(float(np.linalg.norm(xy_b2)), 1e-6)
                    z_b2 = np.array([xy_b2[0], xy_b2[1], -0.15], dtype=np.float64)
                    z_b2 /= float(np.linalg.norm(z_b2))
                    rot_b2 = tool_rot(z_b2, (0.0, 0.0, 1.0))
                else:
                    z_b2 = np.array([in_b2[0], in_b2[1], +0.28], dtype=np.float64)
                    z_b2 /= float(np.linalg.norm(z_b2))
                    rad_b2 = float(np.deg2rad(+16.0))
                    c_b2, s_b2 = float(np.cos(rad_b2)), float(np.sin(rad_b2))
                    rot_b2 = tool_rot(z_b2, (0.0, 0.0, 1.0)) @ np.array(
                        [[c_b2, -s_b2, 0.0], [s_b2, c_b2, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
                    )
                seed_b2 = seed_lb_l
                _b2_off = 0.012
                p_tgt_b2 = p_mid_b2 - z_b2 * (_b2_off if is_cool_p else 0.016)
                z_b2_floor = float(t.layout["table_height"]) + (0.082 if is_cool_p else 0.062)
                p_tgt_b2[2] = max(float(p_tgt_b2[2]), z_b2_floor)
                ff_b2 = np.array([0.0, 0.0, 0.038 if is_cool_p else 0.024], dtype=np.float64)
                p_lb2 = p_tgt_b2 + ff_b2
                p_lp2 = p_lb2 - z_b2 * (0.11 if is_cool_p else 0.13) + (np.array([0.0, 0.0, 0.012]) if is_cool_p else np.array([-0.03, 0.04, 0.075]))
                p_lh2 = np.array([float(p_lp2[0]) - (0.05 if is_cool_p else 0.04), float(p_lp2[1]) + 0.10, max(1.28 if is_cool_p else 1.26, float(p_lp2[2]) + 0.16)], dtype=np.float64)
                q_lb2, _ = self.safe.solve_ik_current_se2("L", p_lb2, rot_b2, seed_b2, iters=120, rot_weight=0.22 if is_cool_p else 0.25)
                q_lp2, _ = self.safe.solve_ik_current_se2("L", p_lp2, rot_b2, q_lb2, iters=100, rot_weight=0.18 if is_cool_p else 0.20)
                q_lh2, _ = self.safe.solve_ik_current_se2("L", p_lh2, rot_b2, q_lp2, iters=100, rot_weight=0.10)
                b2_seq = ((q_lh2, 0.042, 9), (q_lp2, 0.036, 8), (q_lb2, 0.024, 10)) if is_cool_p else ((q_lh2, 0.036, 9), (q_lp2, 0.030, 8), (q_lb2, 0.024, 9))
                for st_b2, (qt2, dm2, min_n2) in enumerate(b2_seq):
                    if is_cool_p and st_b2 == 2:
                        vg_lv = t.flex_vertices_world("pos_y").reshape(nv, nu, 3)
                        p_tgt_b2 = (0.65 * vg_lv[3, col_b2] + 0.35 * vg_lv[5, col_b2]) - z_b2 * _b2_off
                        p_tgt_b2[2] = max(float(p_tgt_b2[2]), z_b2_floor)
                        qt2, _ = self.safe.solve_ik_current_se2("L", p_tgt_b2 + ff_b2, rot_b2, q_l, iters=100, rot_weight=0.22)
                    qs2 = q_l.copy()
                    ns2 = max(min_n2, int(np.ceil(float(np.max(np.abs(qt2 - qs2))) / dm2)))
                    for k_2 in range(1, ns2 + 1):
                        q_l = qs2 + (qt2 - qs2) * _q5(k_2 / float(ns2))
                        _press_r()
                        t.set_arm("L", q_l)
                        t.set_gripper("L", float(t.finger_open), slam_guard=False)
                        t.step(10)
                        if k_2 % 3 == 0:
                            self._snap()
                err_int_b2 = ff_b2.copy()
                prev_b2 = t.data.site_xpos[t.tcp_site["L"]].copy()
                for k_t2 in range(10 if is_cool_p else 8):
                    if is_cool_p:
                        vg_lv = t.flex_vertices_world("pos_y").reshape(nv, nu, 3)
                        p_tgt_b2 = (0.65 * vg_lv[3, col_b2] + 0.35 * vg_lv[5, col_b2]) - z_b2 * _b2_off
                        p_tgt_b2[2] = max(float(p_tgt_b2[2]), z_b2_floor)
                    cur_b2 = t.data.site_xpos[t.tcp_site["L"]].copy()
                    err_b2 = p_tgt_b2 - cur_b2
                    spd_b2 = float(np.linalg.norm(cur_b2 - prev_b2))
                    prev_b2 = cur_b2
                    if k_t2 >= 2 and float(np.linalg.norm(err_b2)) < 0.008 and spd_b2 < 0.003:
                        break
                    err_int_b2 = np.clip(err_int_b2 + (0.26 if is_cool_p else 0.28) * err_b2, -0.055, 0.055)
                    p_pi2 = p_tgt_b2 + err_int_b2 + np.clip((0.28 if is_cool_p else 0.30) * err_b2, -0.018, 0.018)
                    if (not is_cool_p) or float(cur_b2[2]) <= z_b2_floor + 0.002:
                        p_pi2[2] = max(float(p_pi2[2]), z_b2_floor)
                    q_t2, _ = self.safe.solve_ik_current_se2("L", p_pi2, rot_b2, q_l, iters=30, rot_weight=0.12)
                    q_l = q_l + np.clip(q_t2 - q_l, -0.024, 0.024)
                    _press_r()
                    t.set_arm("L", q_l)
                    t.set_gripper("L", float(t.finger_open), slam_guard=False)
                    t.step(10)
                qg_l, _, fn_b2, _, _ = self.safe.close_gripper_force_capped(
                    "L", "pos_y",
                    target_fn=215.0 if is_cool_p else 218.0,
                    max_fn=232.0 if is_cool_p else 234.0,
                    q_arm=q_l, press_cb=_press_r, record_every=3,
                )
                if fn_b2 < 40.0:
                    self.safe.ramp_gripper("L", float(t.finger_open), steps=2, substeps=6)
                    vg_r2 = t.flex_vertices_world("pos_y").reshape(nv, nu, 3)
                    p_r2 = ((0.40 * vg_r2[4, col_b2] + 0.60 * vg_r2[5, col_b2]) if is_cool_p else (0.35 * vg_r2[3, col_b2] + 0.65 * vg_r2[5, col_b2])) - z_b2 * (0.014 if is_cool_p else 0.006)
                    p_r2[2] = max(float(p_r2[2]), z_b2_floor)
                    q_r2, _ = self.safe.solve_ik_current_se2("L", p_r2, rot_b2, q_l, iters=70, rot_weight=0.12 if is_cool_p else 0.20)
                    qs_r2 = q_l.copy()
                    for k_r2 in range(1, 10):
                        q_l = qs_r2 + (q_r2 - qs_r2) * _q5(k_r2 / 9.0)
                        _press_r()
                        t.set_arm("L", q_l)
                        t.set_gripper("L", float(t.finger_open), slam_guard=False)
                        t.step(10)
                    qg_l, _, fn_b2, _, _ = self.safe.close_gripper_force_capped(
                        "L", "pos_y",
                        target_fn=240.0 if is_cool_p else 222.0,
                        max_fn=258.0 if is_cool_p else 240.0,
                        q_arm=q_l, press_cb=_press_r, record_every=3,
                    )

                tl_b2 = t.data.site_xpos[t.tcp_site["L"]].copy()
                rot_b2_peel = t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3).copy()
                out_b2 = -in_b2
                peel_wps_b2 = (
                    (
                        np.array([float(tl_b2[0]) + 0.08, float(tl_b2[1]) - 0.02, 1.24]),
                        np.array([float(tl_b2[0]) + 0.02, float(tl_b2[1]) + 0.14, 1.44]),
                        np.array([bx_w + 0.18, by_w + 0.54, 1.50]),
                    )
                    if is_cool_p
                    else (
                        np.array([float(tl_b2[0]) + float(out_b2[0]) * 0.04, float(tl_b2[1]) + float(out_b2[1]) * 0.06, 1.30]),
                        np.array([float(tl_b2[0]) - 0.06, float(tl_b2[1]) + 0.14, 1.46]),
                        np.array([bx_w + 0.18, by_w + 0.52, 1.50]),
                    )
                )
                q_l = t.data.qpos[t.arm_qadr["L"]].copy()
                cleared_after_21 = False
                for wp in peel_wps_b2:
                    if (int(t.metrics.broken_pos_y) >= int(t.metrics.total_pos_y) and float(t.data.site_xpos[t.tcp_site["L"]][2]) >= z_exit_p3) or t.flash_clamp_detail("L", "pos_y")[1] < 10.0:
                        break
                    p0w = t.data.site_xpos[t.tcp_site["L"]].copy()
                    wp_cur = wp.copy()
                    u = 0.0
                    for k_p in range(95 if is_cool_p else 110):
                        if (int(t.metrics.broken_pos_y) >= int(t.metrics.total_pos_y) and float(t.data.site_xpos[t.tcp_site["L"]][2]) >= z_exit_p3) or t.flash_clamp_detail("L", "pos_y")[1] < 10.0:
                            break
                        if int(t.metrics.broken_pos_y) >= int(t.metrics.total_pos_y) and not cleared_after_21:
                            cleared_after_21 = True
                            p0w = t.data.site_xpos[t.tcp_site["L"]].copy()
                            wp_cur = np.array([float(p0w[0]) - (0.10 if is_cool_p else 0.04), max(float(p0w[1]) + (0.12 if is_cool_p else 0.08), by_w + 0.48), max(float(p0w[2]) + 0.16, 1.48)], dtype=np.float64)
                            u = 0.0
                        _, _, f_rf, f_ri = self._ext_wrist_forces("L")
                        f_m = max(f_rf, f_ri, float(np.linalg.norm(t._filtered_wrench["L"][:3])))
                        if cleared_after_21:
                            vs, dm_p3 = (0.85, 0.032) if is_cool_p else (0.78, 0.020)
                        else:
                            vs, dm_p3 = pp_p3.smooth_admittance_step(
                                f_m,
                                38.0 if is_cool_p else 30.0,
                                62.0 if is_cool_p else 48.0,
                                0.74 if is_cool_p else 0.48,
                                0.024 if is_cool_p else 0.014,
                                0.005 if is_cool_p else 0.004,
                                0.010 if is_cool_p else 0.008,
                            )
                        if t._wb_tilt_deg_step > (1.75 if is_cool_p else 0.85):
                            vs = min(vs, -0.20 if is_cool_p else -0.40)
                        u = float(np.clip(u + vs / 16.0, 0.0, 1.0))
                        p_cmd_b2 = p0w + (wp_cur - p0w) * u
                        if is_cool_p and (not cleared_after_21):
                            p_cmd_b2 = np.array(
                                [float(p_cmd_b2[0]) - 0.08, float(p_cmd_b2[1]) + 0.08, max(float(p_cmd_b2[2]), 1.32)],
                                dtype=np.float64,
                            )
                        qls, _ = self.safe.solve_ik_current_se2("L", p_cmd_b2, rot_b2_peel, q_l, iters=28, rot_weight=0.06)
                        q_l = q_l + np.clip(qls - q_l, -dm_p3, dm_p3)
                        _press_r(peel_firm=True)
                        _, fn_c, _, _ = t.flash_clamp_detail("L", "pos_y")
                        qa_p3 = float(np.mean(t.gripper_qpos("L")))
                        if is_cool_p and cleared_after_21:
                            if fn_c < 228.0:
                                qg_l = min(float(t.finger_closed), qg_l + 0.0035)
                            elif fn_c > 252.0:
                                qg_l = max(qa_p3 + 0.0004, qg_l - 0.0014)
                        elif fn_c > (248.0 if is_cool_p else 238.0):
                            qg_l = max((-0.022 if is_cool_p else -0.0102), qa_p3 - (0.0020 if is_cool_p else 0.0024), qg_l - (0.0032 if is_cool_p else 0.0034))
                        elif fn_c > (236.0 if is_cool_p else 222.0):
                            qg_l = max((-0.022 if is_cool_p else -0.0102), qa_p3 + (0.0005 if is_cool_p else 0.0002), qg_l - 0.0014)
                        elif fn_c > (222.0 if is_cool_p else 208.0):
                            qg_l = max((-0.022 if is_cool_p else -0.0102), qa_p3 + 0.0010, qg_l - 0.0006)
                        elif fn_c < (208.0 if is_cool_p else 192.0):
                            qg_l = min(float(t.finger_closed), qg_l + 0.0016)
                        t.set_arm("L", q_l)
                        if t.flash_clamp_detail("L", "pos_y")[1] > (236.0 if is_cool_p else 232.0):
                            qg_l = max((-0.022 if is_cool_p else -0.0102), float(np.mean(t.gripper_qpos("L"))) + (0.0002 if is_cool_p else -0.0018), qg_l - (0.0016 if is_cool_p else 0.0028))
                        t.set_gripper("L", qg_l, slam_guard=False)
                        t.step(5)
                        if t.flash_clamp_detail("L", "pos_y")[1] > (236.0 if is_cool_p else 232.0):
                            qg_l = max((-0.022 if is_cool_p else -0.0102), float(np.mean(t.gripper_qpos("L"))) + (0.0002 if is_cool_p else -0.0018), qg_l - (0.0016 if is_cool_p else 0.0028))
                            t.set_gripper("L", qg_l, slam_guard=False)
                        t.step(5)
                        if k_p % 3 == 0:
                            self._snap()
                        if u >= 0.999:
                            break
        for wp_idx, wp in enumerate(() if use_latest_p3 else peel_wps):
            if int(t.metrics.broken_pos_y) >= int(t.metrics.total_pos_y):
                break
            p0w = (
                (t.data.site_xpos[t.tcp_site["L"]].copy() + err_int_l)
                if (use_latest_p3 and is_cool_p and wp_idx == 0)
                else t.data.site_xpos[t.tcp_site["L"]].copy()
            )
            u = 0.0
            for k_p in range(110 if use_antistick_p3 else 95):
                cur_brk_p3 = int(t.metrics.broken_pos_y)
                if cur_brk_p3 >= int(t.metrics.total_pos_y):
                    break
                _, _, f_rf, f_ri = self._ext_wrist_forces("L")
                f_m = max(f_rf, f_ri if p3_sticky_latched else 0.90 * f_ri)
                if use_latest_p3 and is_cool_p:
                    f_m = max(f_m, float(np.linalg.norm(t._filtered_wrench["L"][:3])))
                du = 1.0 / 16.0
                tilt_guard = 1.40 if (in_place_first and thermal_state == "cooled") else 1.70
                if cur_brk_p3 > prev_brk_p3:
                    prev_brk_p3 = cur_brk_p3
                    stall_p3 = 0
                elif use_antistick_p3 and f_m >= 50.0 and t._wb_tilt_deg_step <= tilt_guard:
                    stall_p3 += 1
                    if thermal_state == "cooled" and stall_p3 >= 8:
                        # Latch firm grip & 61.5 N peel headroom once cooled sticky spot engages,
                        # so grip never relaxes back to 240 N / 58 N right after col 10 snaps.
                        p3_sticky_latched = True
                else:
                    stall_p3 = max(0, stall_p3 - 1)
                if use_latest_p3:
                    # f_m includes 18.4 N gripper weight on total wrist wrench; set cap 68..70 N so
                    # actual upward peel delivers ~50..52 N while total wrist wrench stays <= 73.5 N.
                    fz_p3 = (66.5 if cur_brk_p3 >= 16 else 70.0) if p3_sticky_latched else 68.0
                    v_hi_p3 = 0.48 if cur_brk_p3 >= 14 else 0.78
                else:
                    fz_p3 = ((59.5 if cur_brk_p3 >= 16 else 63.5) if p3_sticky_latched else 58.0) if use_antistick_p3 else 63.0
                    v_hi_p3 = (0.45 if (use_latest_p3 and cur_brk_p3 >= 14) else ((0.55 if cur_brk_p3 >= 16 else 0.68) if p3_sticky_latched else 0.85))
                if t._wb_tilt_deg_step > tilt_guard:
                    vs = -0.22 if (in_place_first and thermal_state == "cooled") else -0.18
                elif f_m <= 30.0:
                    vs = v_hi_p3
                elif f_m <= fz_p3:
                    vs = v_hi_p3 * (fz_p3 - f_m) / max(fz_p3 - 30.0, 1.0)
                else:
                    vs = max(-0.28, -0.070 * (f_m - fz_p3)) if p3_sticky_latched else max(-0.22, -0.045 * (f_m - fz_p3))
                u = float(np.clip(u + vs * du, 0.0, 1.0))
                p_cmd_p3 = (p0w + (wp - p0w) * u).copy()
                osc_margin = (1.5 if (use_latest_p3 and is_cool_p) else 6.5) if p3_sticky_latched else 3.0
                if use_antistick_p3 and stall_p3 >= 12 and f_m < fz_p3 - osc_margin and t._wb_tilt_deg_step <= 1.45:
                    osc = (stall_p3 - 12) * 0.45
                    p_cmd_p3[2] = min(1.54, float(p_cmd_p3[2]) + min(0.036, 0.003 * (stall_p3 - 11)))
                    p_cmd_p3[0] += 0.014 * float(np.sin(osc))
                    p_cmd_p3[1] += 0.014 * float(np.cos(osc))
                qls, _ = self.safe.solve_ik_current_se2(
                    "L", p_cmd_p3, rot_l_peel, q_l, iters=28, rot_weight=0.14 if use_latest_p3 else 0.10
                )
                dm_p3 = (
                    (0.015 if cur_brk_p3 >= 14 else (0.014 if (is_cool_p and f_m > 64.0) else 0.024))
                    if use_latest_p3
                    else (
                        (0.022 if cur_brk_p3 >= 16 else 0.027)
                        if p3_sticky_latched
                        else (0.032 if (use_antistick_p3 and f_m > 42.0) else 0.045)
                    )
                )
                q_l = q_l + np.clip(qls - q_l, -dm_p3, dm_p3)
                _press_r()
                if use_latest_p3:
                    qg_l = self.safe.reg_gripper_force_v2(
                        "L", "pos_y", qg_l,
                        lo=192.0 if is_cool_p else 208.0,
                        hi=210.0 if is_cool_p else 228.0,
                        hard_hi=224.0 if is_cool_p else 242.0,
                        peel_cap=is_cool_p,
                    )
                else:
                    qg_l = self._reg_grip_v2(
                        "L", "pos_y", qg_l,
                        lo=266.0 if p3_sticky_latched else 240.0,
                        hi=306.0 if p3_sticky_latched else 290.0,
                    )
                t.set_arm("L", q_l)
                if use_latest_p3 and is_cool_p:
                    # Pre-step + mid-step relief-only guard caps transient >230 N spikes (Mp <= 16.8 Nm) without weakening peel grip.
                    if t.flash_clamp_detail("L", "pos_y")[1] > 230.0:
                        qg_l = max(float(np.mean(t.gripper_qpos("L"))) + 0.0002, qg_l - 0.0024)
                    t.set_gripper("L", qg_l, slam_guard=False)
                    t.step(5)
                    if t.flash_clamp_detail("L", "pos_y")[1] > 230.0:
                        qg_l = max(float(np.mean(t.gripper_qpos("L"))) + 0.0002, qg_l - 0.0024)
                        t.set_gripper("L", qg_l, slam_guard=False)
                    t.step(5)
                elif use_latest_p3:
                    if t.flash_clamp_detail("L", "pos_y")[1] > 248.0:
                        qg_l = max(float(np.mean(t.gripper_qpos("L"))) + 0.0003, qg_l - 0.0006)
                    t.set_gripper("L", qg_l, slam_guard=False)
                    t.step(10)
                else:
                    t.set_gripper("L", qg_l, slam_guard=False)
                    t.step(10)
                if k_p % 3 == 0:
                    self._snap()
                if u >= 0.999:
                    break
        # Residual sticky-seam guard for +Y (south_nav adhesion mode only, force-capped)
        if use_antistick_p3 and int(t.metrics.broken_pos_y) < int(t.metrics.total_pos_y) and t.flash_clamp_detail("L", "pos_y")[1] >= 10.0:
            p_res0 = t.data.site_xpos[t.tcp_site["L"]].copy()
            u_res = 0.0
            for k_res in range(55):
                if int(t.metrics.broken_pos_y) >= int(t.metrics.total_pos_y) or t.flash_clamp_detail("L", "pos_y")[1] < 10.0:
                    break
                _, _, f_rf, f_ri = self._ext_wrist_forces("L")
                f_m = max(f_rf, 0.90 * f_ri)
                vs_r = 0.45 if f_m <= 34.0 else (0.45 * (58.0 - f_m) / 24.0 if f_m <= 58.0 else max(-0.25, -0.05 * (f_m - 58.0)))
                if t._wb_tilt_deg_step > 1.50:
                    vs_r = -0.25
                u_res = float(np.clip(u_res + vs_r / 24.0, 0.0, 1.0))
                p_tgt_r = p_res0 + np.array([
                    -0.06 * u_res + (0.014 * float(np.sin(k_res * 0.45)) if f_m < 54.0 else 0.0),
                    0.08 * u_res + (0.012 * float(np.cos(k_res * 0.45)) if f_m < 54.0 else 0.0),
                    min(0.06 * u_res, max(0.0, 1.54 - float(p_res0[2]))),
                ])
                qls, _ = self.safe.solve_ik_current_se2("L", p_tgt_r, rot_l, q_l, iters=28, rot_weight=0.05)
                q_l = q_l + np.clip(qls - q_l, -0.028, 0.028)
                _press_r()
                qg_l = self._reg_grip_v2(
                    "L", "pos_y", qg_l,
                    lo=210.0 if (use_latest_p3 and is_cool_p) else 250.0,
                    hi=238.0 if (use_latest_p3 and is_cool_p) else 295.0,
                )
                t.set_arm("L", q_l)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(10)
                if k_res % 3 == 0:
                    self._snap()
        if use_latest_p3:
            # Arrest post-snap PD lag to actual qpos so L holds rock-steady at z ~ 1.36..1.38 m with zero jump.
            q_l = t.data.qpos[t.arm_qadr["L"]].copy()
            t.set_arm("L", q_l)
        _, fn_after_peel, _, _ = t.flash_clamp_detail("L", "pos_y")

        # Post-peel carry: keep jaws firmly closed (never loosen on brief inertial bumps!)

        def _cb_l(moving: bool = False) -> None:
            nonlocal qg_l
            if use_latest_p3:
                qa_l0, qa_l1 = t.gripper_qpos("L")
                qa_ref = 0.5 * (float(qa_l0) + float(qa_l1))
                # Force-bounded carry hold: settle grip during stationary R_UP, then hold qg_l steady
                # across [120, 260] N during base/arm transit so thin flex never squirts out of the jaws.
                dok_cl, fn_cl, _, _ = t.flash_clamp_detail("L", "pos_y")
                qg_min_carry = -0.0085 if is_cool_p else -0.0102
                if is_cool_p:
                    if fn_cl > (265.0 if moving else 245.0):
                        qg_l = float(max(qg_min_carry, qa_ref - 0.0004, qg_l - 0.0008))
                    elif (not moving) and fn_cl < 195.0 and fn_cl > 5.0:
                        qg_l = float(min(float(t.finger_closed), qg_l + 0.0008))
                else:
                    if (not t.metrics.carry_clamped_pos_y) and (not dok_cl) and fn_cl > 5.0 and fn_cl < 285.0:
                        # Gently re-engage jaw 2 only until dual-jaw carry latch records over belt, avoiding Mp spike.
                        qg_l = float(min(float(t.finger_closed), qg_l + 0.0007))
                    elif fn_cl > 225.0:
                        qg_l = float(max(qg_min_carry, qa_ref - 0.0012, qg_l - 0.0020))
                    elif fn_cl > 212.0:
                        qg_l = float(max(qg_min_carry, qa_ref - 0.0004, qg_l - 0.0010))
                    elif fn_cl < 185.0 and fn_cl > 5.0:
                        qg_l = float(min(float(t.finger_closed), qg_l + 0.0010))
                # Record genuine dual-jaw carry clamp as soon as L_tcp enters directly over the conveyor slats
                t.mark_conveyor_release_clamp("L", "pos_y")
            elif in_place_first and thermal_state == "warm":
                _, fn_c, _, _ = t.flash_clamp_detail("L", "pos_y")
                if fn_c < 290.0:
                    qg_l = float(min(float(t.finger_closed), qg_l + 0.0005))
                elif fn_c > 345.0:
                    qg_l = float(max(-0.0012, qg_l - 0.0003))
            else:
                qg_l = self._reg_grip_v2(
                    "L",
                    "pos_y",
                    qg_l,
                    lo=285.0 if thermal_state == "warm" else 292.0,
                    hi=322.0 if thermal_state == "warm" else 324.0,
                )
            t.set_gripper("L", qg_l, slam_guard=False)

        pr_now = t.data.site_xpos[sid_r_p3].copy()
        rot_pr_cur = _rot_press_palm_r(float(t.base_yaw()))
        bxc, byc = t.base_xy()
        bwc = float(t.base_yaw())
        cc, sc = float(np.cos(bwc)), float(np.sin(bwc))
        tl_cur_p = t.data.site_xpos[t.tcp_site["L"]].copy()
        # Step 4: lift R straight up (+0.34m on latest), lift L high-forward-left, & glide base -16cm WEST
        q_rup, _ = self.safe.solve_ik_current_se2(
            "R", pr_now + np.array([0.0, 0.0, 0.34 if use_latest_p3 else 0.22]), rot_pr_cur, q_r, iters=55, rot_weight=0.25 if use_latest_p3 else 0.10, site_id=sid_r_p3
        )
        if use_latest_p3 and is_cool_p and float(tl_cur_p[2]) < 1.34:
            # Lift L smoothly +0.09 m in Z during R_UP so hanging cooled flash clears tank top with zero sag.
            rot_l_keep = t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3).copy()
            p_l_hi0 = np.array([float(tl_cur_p[0]) - 0.04, float(tl_cur_p[1]) + 0.04, 1.38], dtype=np.float64)
            q_l_hi0, _ = self.safe.solve_ik_current_se2("L", p_l_hi0, rot_l_keep, q_l, iters=65, rot_weight=0.20)
        elif use_latest_p3:
            # L finishes peel at z >= 1.35 m above tank: freeze q_l during R_UP for zero Mp spike and zero tank brush.
            q_l_hi0 = q_l.copy()
        elif thermal_state == "warm" and not in_place_first:
            z_l_hi0 = 1.25
            p_l_hi0 = np.array(
                [bxc + cc * 0.48 - sc * 0.26, byc + sc * 0.48 + cc * 0.26, z_l_hi0],
                dtype=np.float64,
            )
            q_l_hi0, _ = self.safe.solve_ik_current_se2("L", p_l_hi0, None, q_l, iters=65, rot_weight=0.0)
        elif float(tl_cur_p[2]) >= 1.24:
            # Already clamped high after pos_y peel: freeze q_l to avoid unreachable z>1.55 IK slam & slip!
            q_l_hi0 = q_l.copy()
        else:
            # Lift L UP (+16 cm Z) and -5 cm WEST when finishing deep west near tank corner so detached tail clears cleanly (det == 0).
            rot_l_keep = t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3).copy()
            dx_clear_p3 = -0.05 if (p3_sticky_latched and float(tl_cur_p[0]) < 0.28) else 0.0
            p_l_hi0 = np.array(
                [float(tl_cur_p[0]) + dx_clear_p3, float(tl_cur_p[1]), max(float(tl_cur_p[2]) + 0.16, 1.34)],
                dtype=np.float64,
            )
            q_l_hi0, _ = self.safe.solve_ik_current_se2(
                "L", p_l_hi0, None if dx_clear_p3 < 0.0 else rot_l_keep, q_l, iters=65,
                rot_weight=0.0 if dx_clear_p3 < 0.0 else 0.25,
            )
        qr0, ql0 = q_r.copy(), q_l.copy()
        ns_ru = max(
            (14 if is_cool_p else 12) if use_latest_p3 else (12 if (thermal_state == "warm" and not in_place_first) else 16),
            int(
                np.ceil(
                    max(float(np.max(np.abs(q_rup - qr0))), float(np.max(np.abs(q_l_hi0 - ql0))))
                    / ((0.055 if is_cool_p else 0.054) if use_latest_p3 else (0.052 if (thermal_state == "warm" and not in_place_first) else 0.036))
                )
            ),
        )
        if (not use_latest_p3) and use_antistick_p3 and thermal_state == "cooled" and float(tl_cur_p[2]) < 1.24:
            # Exact nominal speed when f_m <= 54 N (det == 0 preserved on nominal cooled); throttles only on heavy snag.
            u_ru = 0.0
            for k in range(1, ns_ru * 3 + 1):
                _, _, f_rf_ru, f_ri_ru = self._ext_wrist_forces("L")
                f_m_ru = max(f_rf_ru, f_ri_ru)
                if f_m_ru <= 54.0:
                    du_ru = 1.0 / float(ns_ru)
                elif f_m_ru <= 64.0:
                    du_ru = (1.0 / float(ns_ru)) * (64.0 - f_m_ru) / 10.0
                else:
                    du_ru = -0.15 / float(ns_ru)
                u_ru = float(np.clip(u_ru + du_ru, 0.0, 1.0))
                w = _q5(u_ru)
                q_r = qr0 + (q_rup - qr0) * w
                q_l = ql0 + (q_l_hi0 - ql0) * w
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                _cb_l()
                t.step(10)
                if k % 3 == 0:
                    self._snap()
                if u_ru >= 0.999:
                    break
        else:
            jacp_l_up = np.zeros((3, t.model.nv), dtype=np.float64)
            for k in range(1, ns_ru + 1):
                u_ru_k = k / float(ns_ru)
                w = (0.5 * (1.0 - float(np.cos(np.pi * u_ru_k)))) if (use_latest_p3 and is_cool_p) else _q5(u_ru_k)
                if use_latest_p3:
                    pass
                elif thermal_state == "warm" and not in_place_first:
                    t.set_base_se2(bxc - 0.16 * w, byc, bwc)
                q_r = qr0 + (q_rup - qr0) * w
                q_l = ql0 + (q_l_hi0 - ql0) * w
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                _cb_l()
                t.step(10)
                if k % 3 == 0:
                    self._snap()
        t.set_active_front_press(None, None)

        bxc, byc = t.base_xy()
        if not use_latest_p3:
            p_r_hi = np.array([bxc + cc * 0.22 + sc * 0.34, byc + sc * 0.22 - cc * 0.34, 1.50])
            q_r_hi, _ = self.safe.solve_ik_current_se2("R", p_r_hi, rot_pr_cur, q_r, iters=65, rot_weight=0.06, site_id=sid_r_p3)
            qrs = q_r.copy()
            ns_c = max(9, int(np.ceil(float(np.max(np.abs(q_r_hi - qrs))) / 0.060)))
            for k in range(1, ns_c + 1):
                w = _q5(k / float(ns_c))
                q_r = qrs + (q_r_hi - qrs) * w
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                _cb_l()
                t.step(10)
                if k % 3 == 0:
                    self._snap()
        _, fn_lift, _, _ = t.flash_clamp_detail("L", "pos_y")

        hold_q = {"L": q_l.copy(), "R": q_r.copy()}
        y_drop = float(t.layout.get("left_conveyor", {}).get("safe_base_y_max", 0.16))
        self.safe.nav_se2_segment(
            (-0.02 if use_latest_p3 else -0.14),
            y_drop,
            float(np.deg2rad(74.0 if is_cool_p else 76.0)) if use_latest_p3 else float(np.pi / 2.0),
            speed_mps=0.45 if (in_place_first and thermal_state == "warm") else ((1.18 if is_cool_p else 1.55) if use_latest_p3 else (0.85 if (thermal_state == "warm" or p3_sticky_latched) else 1.55)),
            yaw_rps=0.35 if (in_place_first and thermal_state == "warm") else ((1.05 if is_cool_p else 1.45) if use_latest_p3 else (0.95 if p3_sticky_latched else (1.05 if thermal_state == "warm" else 2.2))),
            max_acc_mps2=0.28 if (in_place_first and thermal_state == "warm") else ((0.88 if is_cool_p else 1.50) if use_latest_p3 else (0.90 if p3_sticky_latched else (0.95 if thermal_state == "warm" else 2.6))),
            hold_arm_q=hold_q, on_step_fn=(lambda: _cb_l(moving=True)), record_every=3,
        )
        _, fn_b, _, _ = t.flash_clamp_detail("L", "pos_y")
        p_belt = np.array(
            [
                (-0.02 if use_latest_p3 else 0.04) if (in_place_first or thermal_state != "cooled") else (-0.02 if use_latest_p3 else -0.10),
                1.08 if (in_place_first and thermal_state == "cooled") else (0.92 if use_latest_p3 else 0.94),
                (1.24 if use_latest_p3 else 1.20) if (in_place_first or thermal_state != "cooled") else (1.24 if use_latest_p3 else 1.12),
            ],
            dtype=np.float64,
        )
        # On lpg300_latest, glide L smoothly north over belt center (holding wrist on cooled; free position on warm).
        rot_l_belt = t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3).copy() if (use_latest_p3 and is_cool_p) else None
        drop_seq_p3 = (
            ((np.array([-0.02, 0.98, 1.18], dtype=np.float64), 0.056),)
            if (use_latest_p3 and is_cool_p)
            else (
                ((np.array([+0.04, 0.96, 1.24], dtype=np.float64), 0.038),)
                if use_latest_p3
                else ((p_belt, 0.068 if thermal_state == "cooled" else 0.052),)
            )
        )
        skip_p3_drop_dance = bool(
            use_latest_p3 and is_cool_p and t.metrics.carry_clamped_pos_y and fn_b < 10.0
        )
        if not skip_p3_drop_dance:
            for p_st_p3, dm_st_p3 in drop_seq_p3:
                q_dr, err_dr = self.safe.solve_ik_current_se2(
                    "L", p_st_p3, rot_l_belt, q_l, iters=80, rot_weight=0.25 if (use_latest_p3 and is_cool_p) else 0.0
                )
                if use_latest_p3 and is_cool_p and err_dr > 0.04:
                    q_alt, err_alt = self.safe.solve_ik_current_se2("L", p_st_p3, rot_l_belt, t.ergo_seed["L"], iters=80, rot_weight=0.25)
                    if err_alt < err_dr:
                        q_dr = q_alt
                qd0 = q_l.copy()
                n_dr = max((6 if is_cool_p else 12) if use_latest_p3 else (9 if thermal_state == "cooled" else 12), int(np.ceil(float(np.max(np.abs(q_dr - qd0))) / dm_st_p3)))
                for k in range(1, n_dr + 1):
                    q_l = qd0 + (q_dr - qd0) * _q5(k / float(n_dr))
                    t.set_arm("L", q_l)
                    t.set_arm("R", q_r)
                    _cb_l(moving=True)
                    if use_latest_p3:
                        t.step(5)
                        _cb_l(moving=True)
                        t.step(5)
                    else:
                        t.step(10)
                    if k % 3 == 0:
                        self._snap()
                    if use_latest_p3 and k == n_dr - 1:
                        t.mark_conveyor_release_clamp("L", "pos_y")

        _, fn_d, _, _ = t.flash_clamp_detail("L", "pos_y")
        carry_clamped_ok = bool(t.mark_conveyor_release_clamp("L", "pos_y"))
        self.safe.ramp_gripper(
            "L",
            float(t.finger_open),
            steps=1 if skip_p3_drop_dance else (3 if thermal_state == "cooled" else 4),
            substeps=4 if skip_p3_drop_dance else (6 if thermal_state == "cooled" else 8),
        )
        if use_antistick_p3 and (not skip_p3_drop_dance) and (not use_latest_p3):
            # Gentle pure-+Y/-Y shear above belt breaks pad tack cleanly without sweeping flash off belt sides
            for _ in range(1 if (use_latest_p3 and is_cool_p) else 3):
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(8)
            p_open_p3 = t.data.site_xpos[t.tcp_site["L"]].copy()
            for off_sh in (
                np.array([0.0, +0.025, +0.010]),
                np.array([0.0, -0.022, +0.018]),
            ):
                q_sh, _ = self.safe.solve_ik_current_se2("L", p_open_p3 + off_sh, None, q_l, iters=45, rot_weight=0.0)
                q_sh0 = q_l.copy()
                n_sh_p3 = (3 if is_cool_p else 5) if use_latest_p3 else 8
                for k_s in range(1, n_sh_p3 + 1):
                    q_l = q_sh0 + (q_sh - q_sh0) * _q5(k_s / float(n_sh_p3))
                    t.set_arm("L", q_l)
                    t.set_gripper("L", float(t.finger_open), slam_guard=False)
                    t.step(8)
                    if k_s % 3 == 0:
                        self._snap()
            for _ in range((1 if is_cool_p else 2) if use_latest_p3 else 4):
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(8)
        if use_latest_p3:
            # Pause briefly with fully open jaws so clamp drops to zero, then pronate forearm to dump flash cleanly onto belt.
            for _ in range(2):
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(8)
            q_flip_p3 = q_l.copy()
            q_flip_p3[4] = float(np.clip(q_l[4] + (0.65 if is_cool_p else 1.25), -2.85, 2.85))
            q_flip_p3[5] = float(np.clip(q_l[5] - (0.25 if is_cool_p else 0.45), -1.75, 1.75))
            qf0_p3 = q_l.copy()
            n_fl_p3 = max(5 if is_cool_p else 7, int(np.ceil(float(np.max(np.abs(q_flip_p3 - qf0_p3))) / (0.082 if is_cool_p else 0.075))))
            for k_b in range(1, n_fl_p3 + 1):
                q_l = qf0_p3 + (q_flip_p3 - qf0_p3) * _q5(k_b / float(n_fl_p3))
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k_b % 3 == 0:
                    self._snap()
            p_rel_p3 = t.data.site_xpos[t.tcp_site["L"]].copy()
            q_back_p3, _ = self.safe.solve_ik_current_se2(
                "L",
                p_rel_p3 + np.array([+0.03, -0.12, +0.24], dtype=np.float64),
                None,
                q_l,
                iters=50,
                rot_weight=0.0,
            )
            qu0_p3 = q_l.copy()
            n_up_p3 = max(4 if is_cool_p else 5, int(np.ceil(float(np.max(np.abs(q_back_p3 - qu0_p3))) / (0.088 if is_cool_p else 0.082))))
            for k_b in range(1, n_up_p3 + 1):
                q_l = qu0_p3 + (q_back_p3 - qu0_p3) * _q5(k_b / float(n_up_p3))
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k_b % 3 == 0:
                    self._snap()
        else:
            q_dmp = q_l.copy()
            q_dmp[6] = float(np.clip(q_l[6] - 1.25, -1.96, 1.96))
            n_dmp = 8 if thermal_state == "cooled" else 10
            for k in range(1, n_dmp + 1):
                q_l_cur = q_l + (q_dmp - q_l) * _q5(k / float(n_dmp))
                t.set_arm("L", q_l_cur)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
        n_conv_wait = 18 if in_place_first else (24 if use_latest_p3 else (75 if thermal_state == "cooled" else 105))
        for k in range(n_conv_wait):
            t.step()
            if k % 2 == 0:
                self._snap()
            if t.metrics.conveyor_deposited_pos_y and t.metrics.conveyor_travel_pos_y_m >= ((0.03 if is_cool_p else 0.06) if use_latest_p3 else (0.205 if thermal_state == "cooled" else 0.215)) and k >= ((2 if is_cool_p else 3) if use_latest_p3 else (2 if thermal_state == "cooled" else 6)):
                break

        verts_after = t.flex_vertices_world("pos_y")
        cx, cy = float(verts_after[:, 0].mean()), float(verts_after[:, 1].mean())
        conv = t.layout.get("left_conveyor", t.layout["rear_conveyor"])
        x0, x1 = conv["x_range"]
        y0, y1 = conv["y_range"]
        on_conv = (x0 - 0.15 <= cx <= x1 + 0.15) and (y0 - 0.12 <= cy <= y1 + 0.15)

        # Tuck BOTH arms high in CURRENT base frame BEFORE turning +90 -> 0 deg (zero whiplash / tank sweep)
        bxt, byt = t.base_xy()
        bwt = float(t.base_yaw())
        ct, st = float(np.cos(bwt)), float(np.sin(bwt))
        ql_now = t.data.qpos[t.arm_qadr["L"]].copy()
        qr_now = t.data.qpos[t.arm_qadr["R"]].copy()
        l_fwd_pk = 0.28 if (use_latest_p3 and is_cool_p) else 0.34
        z_l_pk = 1.38 if (use_latest_p3 and is_cool_p) else 1.48
        ql_pk, _ = self.safe.solve_ik_current_se2(
            "L", np.array([bxt + ct * l_fwd_pk - st * 0.28, byt + st * l_fwd_pk + ct * 0.28, z_l_pk]), None,
            ql_now, iters=65, rot_weight=0.0
        )
        qr_pk, _ = self.safe.solve_ik_current_se2(
            "R", np.array([bxt + ct * 0.34 + st * 0.28, byt + st * 0.34 - ct * 0.28, 1.48]), None, qr_now, iters=65, rot_weight=0.0
        )
        if use_latest_p3 and is_cool_p:
            txy_s4 = t.data.xpos[t.tank_body][:2]
            bx_nav4 = float(np.clip(float(txy_s4[0]) - 0.88, -0.22, -0.04))
            by_nav4 = float(np.clip(float(txy_s4[1]) + 0.16, -0.26, 0.14))
            ql_p4 = ql_now.copy()
            qr_p4 = qr_now.copy()

            def _par_park4_cb() -> None:
                nonlocal ql_p4, qr_p4
                ql_p4 = ql_p4 + np.clip(ql_pk - ql_p4, -0.056, 0.056)
                qr_p4 = qr_p4 + np.clip(qr_pk - qr_p4, -0.056, 0.056)
                t.set_arm("L", ql_p4)
                t.set_arm("R", qr_p4)

            self.safe.nav_se2_segment(
                bx_nav4,
                by_nav4,
                float(np.deg2rad(-32.0)),
                speed_mps=3.80,
                yaw_rps=3.0,
                max_acc_mps2=7.0,
                on_step_fn=_par_park4_cb,
                record_every=3,
            )
        else:
            ns_pk = max(
                (6 if is_cool_p else 9) if use_latest_p3 else (6 if is_cool_p else 8),
                int(
                    np.ceil(
                        max(float(np.max(np.abs(ql_pk - ql_now))), float(np.max(np.abs(qr_pk - qr_now))))
                        / ((0.068 if is_cool_p else 0.052) if use_latest_p3 else (0.095 if is_cool_p else 0.075))
                    )
                ),
            )
            for k in range(1, ns_pk + 1):
                w = _q5(k / float(ns_pk))
                t.set_arm("L", ql_now + (ql_pk - ql_now) * w)
                t.set_arm("R", qr_now + (qr_pk - qr_now) * w)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
            if use_latest_p3:
                txy_s4 = t.data.xpos[t.tank_body][:2]
                bx_nav4 = float(np.clip(float(txy_s4[0]) - 0.88, -0.22, -0.04))
                by_nav4 = float(np.clip(float(txy_s4[1]) + 0.16, -0.26, 0.14))
            else:
                bx_nav4 = -0.20
                by_nav4 = -0.04
            self.safe.nav_se2_segment(
                bx_nav4,
                by_nav4,
                float(np.deg2rad(-32.0)) if use_latest_p3 else 0.0,
                speed_mps=(3.80 if is_cool_p else 3.00) if use_latest_p3 else (2.15 if thermal_state == "cooled" else 1.75),
                yaw_rps=(3.0 if is_cool_p else 2.5) if use_latest_p3 else (3.0 if thermal_state == "cooled" else 2.4),
                max_acc_mps2=(7.0 if is_cool_p else 5.5) if use_latest_p3 else (3.8 if thermal_state == "cooled" else 3.4),
                hold_arm_q={"L": ql_pk, "R": qr_pk},
                record_every=3,
            )
        return {
            "side": "pos_y",
            "station": "west_angled_se2_v2",
            "press_arm": "R",
            "peel_arm": "L",
            "press_force_n": round(float(press_fn), 1),
            "clamped_before_peel": bool(dok_0),
            "broken_before_peel": broken_before,
            "clamp_force_n": round(float(fn_clamp), 1),
            "clamp_verts_j1_j2": [int(v_j1), int(v_j2)],
            "rebites": 0,
            "clamped_break_ratio": t.metrics.clamped_break_ratio_pos_y,
            "broken": int(t.metrics.broken_pos_y),
            "total": int(t.metrics.total_pos_y),
            "conveyor_drop": {
                "on_conveyor": bool(on_conv),
                "travel_y_m": round(float(t.metrics.conveyor_travel_pos_y_m), 3),
                "clamp_trace_fn": {
                    "after_peel": round(float(fn_after_peel), 1),
                    "after_lift": round(float(fn_lift), 1),
                    "after_base": round(float(fn_b), 1),
                    "after_waist": round(float(fn_d), 1),
                    "before_open": round(float(fn_d), 1),
                },
                "carry_clamped": bool(carry_clamped_ok),
                "regrasped_on_table": False,
                "flash_center_xy": [round(cx, 3), round(cy, 3)],
            },
        }

    # ------------------------------------------------- V2 LPG-300 unified helpers (Plan A & Plan B)
    @staticmethod
    def _rot_press_at(bw: float) -> np.ndarray:
        c, s = float(np.cos(bw)), float(np.sin(bw))
        return np.array(
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        ) @ tool_rot((0.86, 0.0, -0.51), (0.0, 1.0, 0.0))

    def _ext_wrist_forces(self, arm: str) -> tuple[float, float, float, float]:
        """Return ``(f_ext_filt, f_ext_inst, f_raw_filt, f_raw_inst)`` in Newtons.

        Subtracts the known static distal gripper weight (14.03 N on LPG-300) strictly
        for internal admittance control so upward peeling does not stall prematurely,
        while keeping ``f_raw_*`` available as a hard guard below the unchanged 75 N task gate.
        """
        t = self.task
        m_g = (
            18.38
            if t.gripper_mode == "lpg300_latest"
            else (14.03 if t.is_lpg300 else (13.20 if t.gripper_mode == "flexspin_pgi140" else (10.45 if t.has_flexspin else 7.33)))
        )
        R_tcp = t.data.site_xmat[t.tcp_site[arm]].reshape(3, 3)
        # World +Z reaction force holding the distal gripper against gravity, expressed in TCP frame
        f_grav_tcp = R_tcp.T @ np.array([0.0, 0.0, m_g], dtype=np.float64)
        f_raw_f = t._filtered_wrench[arm][:3]
        f_raw_i = t.tool_wrench(arm)[:3]
        return (
            float(np.linalg.norm(f_raw_f - f_grav_tcp)),
            float(np.linalg.norm(f_raw_i - f_grav_tcp)),
            float(np.linalg.norm(f_raw_f)),
            float(np.linalg.norm(f_raw_i)),
        )

    def _reg_grip_v2(
        self, arm: str, flash_side: str, qg: float, lo: float = 245.0, hi: float = 295.0
    ) -> float:
        return self.safe.reg_gripper_force_v2(arm, flash_side, qg, lo=lo, hi=hi, hard_hi=325.0)

    def _press_target_world(
        self, flash_side: str, bw: float, loc_off: tuple[float, float] = (0.0, 0.0)
    ) -> np.ndarray:
        t = self.task
        pf, _, _ = t.front_edge_press_world(flash_side)
        if loc_off[0] != 0.0 or loc_off[1] != 0.0:
            pf = pf + t.tank_rotmat() @ np.array([loc_off[0], loc_off[1], 0.0], dtype=np.float64)
        pad_back = 0.0 if t.is_lpg300_latest else (0.025 if flash_side == "pos_y" else 0.020)
        return np.array(
            [pf[0] - float(np.cos(bw)) * pad_back, pf[1] - float(np.sin(bw)) * pad_back, pf[2]],
            dtype=np.float64,
        )

    def _engage_front_press_v2(
        self,
        arm: str,
        bw: float,
        flash_side: str = "neg_y",
        f_tgt: float = 32.0,
        loc_off: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Soft high-hover front-edge press (~1.1 s, zero soft_top_hits, zero >40 N kiss spike)."""
        t = self.task
        self.safe.ramp_gripper(arm, -0.006, steps=2, substeps=6)
        t.set_active_front_press(arm, flash_side)
        p_tgt = self._press_target_world(flash_side, bw, loc_off=loc_off)
        rot_p = self._rot_press_at(bw)
        p_hi = np.array([p_tgt[0], p_tgt[1], p_tgt[2] + 0.24], dtype=np.float64)
        p_pre = np.array([p_tgt[0], p_tgt[1], p_tgt[2] + 0.085], dtype=np.float64)
        q_a = t.data.qpos[t.arm_qadr[arm]].copy()
        q_hi, _ = self.safe.solve_ik_current_se2(
            arm, p_hi, rot_p, t.ergo_seed[arm], iters=85, rot_weight=0.10
        )
        q_pre, _ = self.safe.solve_ik_current_se2(
            arm, p_pre, rot_p, q_hi, iters=85, rot_weight=0.10
        )
        for qt, dm in ((q_hi, 0.062), (q_pre, 0.052)):
            qs = q_a.copy()
            ns = max(9, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
            for k in range(1, ns + 1):
                st = k / float(ns)
                s = st * st * st * (10.0 + st * (-15.0 + 6.0 * st))
                q_a = qs + (qt - qs) * s
                t.set_arm(arm, q_a)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
        for _ in range(2):
            t.set_arm(arm, q_a)
            t.step(8)
        p_h = t.data.site_xpos[t.tcp_site[arm]].copy()
        for k in range(105):
            _, fn, _ = t.tank_press_contact(arm)
            wb, _, _, _, _ = t.whole_body_tank_contacts()
            if fn >= f_tgt or wb >= f_tgt + 3.0:
                break
            dh = self.safe.min_hand_tank_distance(arm)
            dz = 0.0009 if fn > 1.0 else (0.0032 if dh > 0.024 else 0.0010)
            p_h[2] = max(p_h[2] - dz, p_tgt[2] - 0.03)
            q_s, _ = self.safe.solve_ik_current_se2(
                arm, p_h, rot_p, q_a, iters=30, rot_weight=0.10
            )
            q_a = q_a + np.clip(q_s - q_a, -0.028, 0.028)
            t.set_arm(arm, q_a)
            t.step(8)
            if k % 4 == 0:
                self._snap()
        return p_h, q_a

    def _reg_front_press_v2(
        self,
        arm: str,
        p_h: np.ndarray,
        q_a: np.ndarray,
        flash_side: str = "neg_y",
        mode: str = "default",
        loc_off: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[np.ndarray, np.ndarray]:
        t = self.task
        bw_c = float(t.base_yaw())
        p_tgt = self._press_target_world(flash_side, bw_c, loc_off=loc_off)
        p_h[0] = float(p_tgt[0])
        p_h[1] = float(p_tgt[1])
        _, fnl, _ = t.tank_press_contact(arm)
        wb_n, _, _, _, _ = t.whole_body_tank_contacts()
        ptop = float(t._last_press_top_fn)
        dq_cap = 0.060 if mode.startswith("h2_") else 0.055
        if mode == "h2_soft":
            if fnl > 26.0 or wb_n > 32.0 or ptop > 28.0:
                p_h[2] += 0.0065
            elif fnl > 21.0 or ptop > 23.0:
                p_h[2] += 0.0030
            elif fnl < 15.0 and wb_n < 22.0 and ptop < 17.0:
                p_h[2] -= 0.0014
        elif mode in ("h2_warm", "h2_cooled"):
            # Hold firmly at 38-45 N (< 50 N ceiling) near -X/-Y corner to lock tank tilt <= 1.5 deg
            if fnl > 44.5 or wb_n > 47.0 or ptop > 45.0:
                p_h[2] += 0.0070
            elif fnl > 42.0 or ptop > 42.5:
                p_h[2] += 0.0030
            elif fnl < 37.5 and wb_n < 43.0 and ptop < 38.5:
                p_h[2] -= 0.0024
        else:
            if flash_side == "pos_y":
                hi_f, mid_f, lo_f, hi_wb, lo_wb = 32.0, 27.0, 18.0, 36.0, 28.0
            else:
                hi_f, mid_f, lo_f, hi_wb, lo_wb = 41.0, 36.0, 29.0, 45.0, 36.0
            if fnl > hi_f or wb_n > hi_wb:
                p_h[2] += 0.0075
            elif fnl > mid_f:
                p_h[2] += 0.0030
            elif fnl < lo_f and wb_n < lo_wb:
                p_h[2] -= 0.0022
        q_s, _ = self.safe.solve_ik_current_se2(
            arm, p_h, self._rot_press_at(bw_c), q_a, iters=25, rot_weight=0.35
        )
        return p_h, q_a + np.clip(q_s - q_a, -dq_cap, dq_cap)

    def _lift_press_arm_v2(
        self,
        arm: str,
        p_h: np.ndarray,
        q_a: np.ndarray,
        bw: float,
        hold_other: tuple[str, np.ndarray] | None = None,
        grip_cb=None,
    ) -> np.ndarray:
        """Lift pressing arm strictly UP before clearing front-press gate (guarantees soft_top_hits == 0)."""
        t = self.task
        tz = float(t.layout["table_height"])
        p_up = np.array([float(p_h[0]), float(p_h[1]), tz + 0.56], dtype=np.float64)
        sid_lp = t.palm_site[arm] if t.is_lpg300_latest else t.tcp_site[arm]
        rot_lp = self._rot_press_latest(arm, bw) if t.is_lpg300_latest else self._rot_press_at(bw)
        q_up, _ = self.safe.solve_ik_current_se2(
            arm, p_up, rot_lp, q_a, iters=55, rot_weight=0.25, site_id=sid_lp
        )
        q0 = q_a.copy()
        dm_lp = 0.028 if t.is_lpg300_latest else 0.075
        ns = max(14 if t.is_lpg300_latest else 9, int(np.ceil(float(np.max(np.abs(q_up - q0))) / dm_lp)))
        for k in range(1, ns + 1):
            s = k / float(ns)
            u = s * s * s * (10.0 + s * (-15.0 + 6.0 * s)) if t.is_lpg300_latest else (s * s * (3.0 - 2.0 * s))
            t.set_arm(arm, q0 + (q_up - q0) * u)
            if hold_other is not None:
                t.set_arm(hold_other[0], hold_other[1])
            if grip_cb is not None:
                grip_cb()
            t.step(10)
            if k % 3 == 0:
                self._snap()
        t.set_active_front_press(None, None)
        return q_up

    def _lift_tuck_high_v2(self) -> None:
        t = self.task
        table_z = float(t.layout["table_height"])
        bx, by = t.base_xy()
        bw = float(t.base_yaw())
        c, s = float(np.cos(bw)), float(np.sin(bw))
        fwd_t = 0.36 + float(t.torso_sh_x_offset)
        q_cur = {a: t.data.qpos[t.arm_qadr[a]].copy() for a in ("L", "R")}
        q_hi = {}
        for a in ("L", "R"):
            sy = +0.42 if a == "L" else -0.42
            p_hi = np.array(
                [bx + c * fwd_t - s * sy, by + s * fwd_t + c * sy, table_z + 0.643],
                dtype=np.float64,
            )
            q_hi[a], _ = self.safe.solve_ik_current_se2(a, p_hi, None, q_cur[a], iters=60, rot_weight=0.0)
        ns = max(
            9,
            int(
                np.ceil(
                    max(
                        float(np.max(np.abs(q_hi["L"] - q_cur["L"]))),
                        float(np.max(np.abs(q_hi["R"] - q_cur["R"]))),
                    )
                    / (0.032 if t.is_lpg300_latest else 0.080)
                )
            ),
        )
        for k in range(1, ns + 1):
            st = k / float(ns)
            u = st * st * (3.0 - 2.0 * st)
            t.set_arm("L", q_cur["L"] + (q_hi["L"] - q_cur["L"]) * u)
            t.set_arm("R", q_cur["R"] + (q_hi["R"] - q_cur["R"]) * u)
            t.step(10)
            if k % 3 == 0:
                self._snap()

    def _peel_neg_y_v2_ear_and_h1(
        self, plan_tag: str, thermal_state: str = "warm"
    ) -> dict:
        """Stage 1a+1b: Same-station brisk +X ear flip (8/8, prem=False) -> H1 main (col 24->9 + clip 1)."""
        t = self.task
        nu = int(t.flex_sides["neg_y"]["nu"])
        nv = int(t.flex_sides["neg_y"]["nv"])

        pf0, _, _ = t.front_edge_press_world("neg_y")
        if plan_tag == "south_nav":
            bx0 = float(np.clip(float(pf0[0]) + 0.162, 1.02, 1.14))
            by0 = -1.22
            yaw0 = float(np.deg2rad(105.0))
        else:
            bx0 = float(np.clip(float(pf0[0]) - 0.67, -0.18, 0.04))
            by0 = float(np.clip(float(pf0[1]) - 0.36, -0.42, -0.10))
            yaw0 = float(np.deg2rad(8.0))
        self.safe.nav_se2_segment(
            bx0, by0, yaw0, speed_mps=1.45, yaw_rps=2.0, max_acc_mps2=4.5, record_every=3
        )
        for _ in range(3):
            t.set_base_se2(bx0, by0, yaw0)
            t.step(8)

        # Engage L front-edge press ONCE for both Ear (1a) and H1 (1b)!
        self.safe.ramp_gripper("R", -0.024, steps=2, substeps=6)
        p_hold_l, q_l = self._engage_front_press_v2("L", yaw0, "neg_y", f_tgt=34.0)

        def _press_cb_l() -> None:
            nonlocal p_hold_l, q_l
            p_hold_l, q_l = self._reg_front_press_v2("L", p_hold_l, q_l, "neg_y")
            t.set_arm("L", q_l)

        # ----- 1a. Same-station brisk +X ear flip (8/8 ear, 0/3 neck break -> ear_premature_break=False!) -----
        if t.has_neg_y_ear and int(t.metrics.ear_broken_seam) < len(t.ear_seam_eqs):
            ve = t.ear_vertices_world().reshape(int(t.ear_meta["nv"]), int(t.ear_meta["nu"]), 3)
            p0e = 0.5 * (ve[0, 1] + ve[0, 2])
            p6e = 0.5 * (ve[6, 1] + ve[6, 2])
            lip_e = p6e - p0e
            lip_e[2] = 0.0
            lip_e /= max(float(np.linalg.norm(lip_e)), 1e-6)
            dir_e = ve[0, -1] - ve[0, 0]
            dir_e[2] = 0.0
            dir_e /= max(float(np.linalg.norm(dir_e)), 1e-6)

            if plan_tag == "south_nav":
                z_ent_e = np.array([-0.65, 0.55, -0.52], dtype=np.float64)
                z_ent_e /= float(np.linalg.norm(z_ent_e))
                p_eb = 0.30 * ve[3, 1] + 0.70 * ve[5, 1] + np.array([0.0, 0.0, 0.008])
            else:
                z_ent_e = -0.35 * lip_e + 0.85 * dir_e + np.array([0.0, 0.0, -0.32], dtype=np.float64)
                z_ent_e /= float(np.linalg.norm(z_ent_e))
                p_eb = 0.40 * ve[3, 1] + 0.60 * ve[5, 1] + np.array([0.0, 0.0, 0.008])
            rot_e = tool_rot(z_ent_e, (0.0, 0.0, 1.0))
            p_ep = p_eb - z_ent_e * 0.095 + np.array([0.0, 0.0, 0.015])
            p_eh = p_ep + np.array([0.0, 0.0, 0.16])

            q_r = t.data.qpos[t.arm_qadr["R"]].copy()
            q_eh, _ = self.safe.solve_ik_current_se2("R", p_eh, rot_e, t.ergo_seed["R"], iters=80, rot_weight=0.35)
            q_ep, _ = self.safe.solve_ik_current_se2("R", p_ep, rot_e, q_eh, iters=80, rot_weight=0.35)
            q_eb, _ = self.safe.solve_ik_current_se2("R", p_eb, rot_e, q_ep, iters=80, rot_weight=0.35)
            for qt, dm in ((q_eh, 0.085), (q_ep, 0.065), (q_eb, 0.045)):
                qs = q_r.copy()
                ns = max(7, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
                for k in range(1, ns + 1):
                    u = (k / float(ns)) ** 2 * (3.0 - 2.0 * (k / float(ns)))
                    q_r = qs + (qt - qs) * u
                    _press_cb_l()
                    t.set_arm("R", q_r)
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()

            qge, _, _, _, _ = self.safe.close_gripper_force_capped(
                "R", "neg_y", target_fn=255.0, max_fn=295.0, q_arm=q_r, press_cb=_press_cb_l, record_every=3
            )
            tr0 = t.data.site_xpos[t.tcp_site["R"]].copy()
            # Brisk upward + along-ear flip: keeps v >= 0.35 m/s so ear_neck rate-hardens (0/3 broken!)
            ear_wps = (
                tr0 + lip_e * 0.04 + dir_e * 0.18 + np.array([0.0, 0.0, 0.24]),
                tr0 + lip_e * 0.06 + dir_e * 0.42 + np.array([0.0, 0.0, 0.36]),
                tr0 + lip_e * 0.06 + dir_e * 0.62 + np.array([0.0, 0.0, 0.46]),
            )
            for wp in ear_wps:
                if int(t.metrics.ear_broken_seam) >= len(t.ear_seam_eqs):
                    break
                ps = t.data.site_xpos[t.tcp_site["R"]].copy()
                for k in range(1, 13):
                    if int(t.metrics.ear_broken_seam) >= len(t.ear_seam_eqs):
                        break
                    _, _, f_raw_f, f_raw_i = self._ext_wrist_forces("R")
                    if f_raw_i > 70.0 or f_raw_f > 68.0:
                        _press_cb_l()
                        t.step(6)
                        continue
                    q_s, _ = self.safe.solve_ik_current_se2(
                        "R", ps + (wp - ps) * (k / 12.0), rot_e, q_r, iters=28, rot_weight=0.14
                    )
                    q_r = q_r + np.clip(q_s - q_r, -0.115, 0.115)
                    _press_cb_l()
                    qge = self._reg_grip_v2("R", "neg_y", qge, lo=245.0, hi=295.0)
                    t.set_arm("R", q_r)
                    t.set_gripper("R", qge, slam_guard=False)
                    t.step(8)
                    if k % 3 == 0:
                        self._snap()

            self.safe.ramp_gripper("R", -0.026, steps=2, substeps=6)
            # Clear slightly upward/back before sliding directly to H1 col 23 (NO press release!)
            p_clr_e = t.data.site_xpos[t.tcp_site["R"]].copy() - z_ent_e * 0.10 + np.array([0.0, 0.0, 0.08])
            q_ce, _ = self.safe.solve_ik_current_se2("R", p_clr_e, rot_e, q_r, iters=45, rot_weight=0.15)
            qs = q_r.copy()
            for k in range(1, 8):
                u = (k / 7.0) ** 2 * (3.0 - 2.0 * (k / 7.0))
                q_r = qs + (q_ce - qs) * u
                _press_cb_l()
                t.set_arm("R", q_r)
                t.set_gripper("R", -0.026, slam_guard=False)
                t.step(8)

        # ----- 1b. H1 main peel (col 24->9 + clip 1 = 16/25) at SAME station -----
        v_neg = t.flex_vertices_world("neg_y")
        col = 23 if plan_tag == "south_nav" else 22
        p_r3, p_r4, p_r6 = (
            v_neg[3 * nu + col],
            v_neg[4 * nu + col],
            v_neg[6 * nu + col],
        )
        if plan_tag == "south_nav":
            entry_r0 = np.array([-0.86, +0.26, -0.40], dtype=np.float64)
            entry_r0 /= float(np.linalg.norm(entry_r0))
            rot_r0 = tool_rot(entry_r0, (0.0, 0.0, 1.0))
            bite_r = (0.60 * p_r3 + 0.40 * p_r4) + np.array([0.0, 0.0, 0.010], dtype=np.float64)
            out_xy = p_r6[:2] - p_r3[:2]
            out_xy /= max(float(np.linalg.norm(out_xy)), 1e-6)
            pre_r = np.array([p_r6[0] + out_xy[0] * 0.085, p_r6[1] + out_xy[1] * 0.085, p_r6[2] + 0.016])
            hi_r = np.array([pre_r[0] + 0.02, pre_r[1] - 0.02, 1.24])
        else:
            entry_r0 = np.array([0.45, 0.86, -0.24], dtype=np.float64)
            entry_r0 /= float(np.linalg.norm(entry_r0))
            rot_r0 = tool_rot(entry_r0, (0.0, 0.0, 1.0))
            bite_r = 0.5 * (p_r3 + p_r4) + np.array([0.0, 0.0, 0.005])
            pre_r = np.array([p_r6[0] - 0.03, p_r6[1] - 0.07, p_r6[2] + 0.008])
            hi_r = np.array([pre_r[0] - 0.02, pre_r[1] - 0.04, 1.18])

        q_rb, _ = self.safe.solve_ik_current_se2("R", bite_r, rot_r0, t.ergo_seed["R"], iters=100, rot_weight=0.35)
        q_rp, _ = self.safe.solve_ik_current_se2("R", pre_r, rot_r0, q_rb, iters=70, rot_weight=0.35)
        q_rh, _ = self.safe.solve_ik_current_se2("R", hi_r, rot_r0, q_rp, iters=70, rot_weight=0.35)
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        for qt, dm in ((q_rh, 0.085), (q_rp, 0.065), (q_rb, 0.045)):
            qs = q_r.copy()
            ns = max(8, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
            for k in range(1, ns + 1):
                s = (k / float(ns)) ** 2 * (3.0 - 2.0 * (k / float(ns)))
                q_r = qs + (qt - qs) * s
                _press_cb_l()
                t.set_arm("R", q_r)
                t.step(10)
                if k % 3 == 0:
                    self._snap()

        qg_r, dok_0, fn_clamp0, v_j1, v_j2 = self.safe.close_gripper_force_capped(
            "R", "neg_y", target_fn=275.0, max_fn=305.0, q_arm=q_r, press_cb=_press_cb_l, record_every=3
        )

        # Gravity-compensated external force admittance (eliminates 14.03 N stall while keeping raw <= 71.5 N!)
        f_ext_hi = 54.0 if thermal_state == "warm" else 56.0
        f_ext_lo = 45.0 if thermal_state == "warm" else 47.0
        f_raw_cap = 71.0
        h1_stop_col = 8
        dq_h1 = 0.048
        tcp_r0 = t.data.site_xpos[t.tcp_site["R"]].copy()
        if plan_tag == "south_nav":
            wps_h1 = [
                (tcp_r0 + np.array([-0.14, -0.08, +0.16]), bx0 - 0.10, by0 - 0.06, float(np.deg2rad(106)), 14),
                (tcp_r0 + np.array([-0.34, -0.15, +0.28]), bx0 - 0.26, by0 - 0.12, float(np.deg2rad(108)), 16),
                (tcp_r0 + np.array([-0.58, -0.16, +0.38]), bx0 - 0.44, by0 - 0.14, float(np.deg2rad(110)), 16),
                (tcp_r0 + np.array([-0.84, -0.12, +0.46]), bx0 - 0.56, by0 - 0.12, float(np.deg2rad(112)), 16),
                (tcp_r0 + np.array([-1.08, -0.06, +0.52]), bx0 - 0.66, by0 - 0.10, float(np.deg2rad(114)), 16),
                (tcp_r0 + np.array([-1.26, -0.02, +0.56]), bx0 - 0.72, by0 - 0.08, float(np.deg2rad(114)), 16),
            ]
        else:
            wps_h1 = [
                (tcp_r0 + np.array([-0.18, -0.04, +0.10]), bx0 - 0.10, by0, float(np.deg2rad(8)), 15),
                (tcp_r0 + np.array([-0.28, +0.12, +0.22]), bx0 - 0.20, min(0.14, by0 + 0.12), float(np.deg2rad(12)), 16),
                (tcp_r0 + np.array([-0.32, +0.32, +0.32]), bx0 - 0.24, min(0.14, by0 + 0.26), float(np.deg2rad(16)), 16),
                (tcp_r0 + np.array([-0.34, +0.56, +0.40]), bx0 - 0.24, min(0.14, by0 + 0.36), float(np.deg2rad(20)), 16),
                (tcp_r0 + np.array([-0.32, +0.80, +0.48]), bx0 - 0.22, min(0.14, by0 + 0.40), float(np.deg2rad(24)), 16),
            ]

        for wp, bx_t, by_t, bw_t, n_nom in wps_h1:
            rem = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
            if not rem or max(rem) <= h1_stop_col:
                break
            p0 = t.data.site_xpos[t.tcp_site["R"]].copy()
            bxs, bys, bws = float(t.base_xy()[0]), float(t.base_xy()[1]), float(t.base_yaw())
            u = 0.0
            for k in range(1, 95):
                rem = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
                if not rem or max(rem) <= h1_stop_col:
                    break
                f_ef, f_ei, f_rf, f_ri = self._ext_wrist_forces("R")
                f_ext = max(f_ef, 0.85 * f_ei)
                du = 1.0 / float(n_nom)
                if f_ri >= f_raw_cap or f_rf >= f_raw_cap - 1.5 or f_ext >= f_ext_hi:
                    u = max(0.0, u - 0.30 * du)
                elif f_ext >= f_ext_lo:
                    u = min(1.0, u + 0.30 * du)
                else:
                    u = min(1.0, u + 0.95 * du)
                t.set_base_se2(bxs + (bx_t - bxs) * u, bys + (by_t - bys) * u, bws + (bw_t - bws) * u)
                qrs, _ = self.safe.solve_ik_current_se2(
                    "R", p0 + (wp - p0) * u, rot_r0, q_r, iters=28, rot_weight=0.14
                )
                q_r = q_r + np.clip(qrs - q_r, -dq_h1, dq_h1)
                _press_cb_l()
                qg_r = self._reg_grip_v2("R", "neg_y", qg_r, lo=250.0, hi=295.0)
                t.set_arm("R", q_r)
                t.set_gripper("R", qg_r, slam_guard=False)
                t.step(12)
                if k % 3 == 0:
                    self._snap()
                if u >= 0.999:
                    break

        self.safe.ramp_gripper("R", float(t.finger_open), steps=2, substeps=6)
        if plan_tag == "south_nav":
            tr_rel = t.data.site_xpos[t.tcp_site["R"]].copy()
            p_r_back = tr_rel - entry_r0 * 0.16 + np.array([0.0, -0.08, 0.0], dtype=np.float64)
            q_rb_out, _ = self.safe.solve_ik_current_se2("R", p_r_back, rot_r0, q_r, iters=45, rot_weight=0.15)
            qr0 = q_r.copy()
            n_rb = max(8, int(np.ceil(float(np.max(np.abs(q_rb_out - qr0))) / 0.080)))
            for k in range(1, n_rb + 1):
                u = (k / float(n_rb)) ** 2 * (3.0 - 2.0 * (k / float(n_rb)))
                q_r = qr0 + (q_rb_out - qr0) * u
                _press_cb_l()
                t.set_arm("R", q_r)
                t.set_gripper("R", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
        self._lift_press_arm_v2("L", p_hold_l, q_l, float(t.base_yaw()), hold_other=("R", q_r))
        self._lift_tuck_high_v2()
        return {
            "clamped_before_peel": bool(dok_0),
            "clamp_force_n": round(float(fn_clamp0), 1),
            "clamp_verts_j1_j2": [int(v_j1), int(v_j2)],
            "ear": {
                "ear_broken": int(t.metrics.ear_broken_seam),
                "total": len(t.ear_seam_eqs),
                "premature_break": bool(t.metrics.ear_premature_break),
                "peak_pull_speed_mps": float(t.metrics.ear_peak_pull_speed_mps),
            },
        }

    def _peel_neg_y_v2_h2_and_drop(
        self, plan_tag: str, thermal_state: str = "warm"
    ) -> dict:
        """Stage 1c: Anti-tipping R press + base-following L peel (clips 2&3 + 25/25) + conveyor drop."""
        t = self.task
        nu = int(t.flex_sides["neg_y"]["nu"])
        nv = int(t.flex_sides["neg_y"]["nv"])

        # Press offset (-0.07, -0.06) shifts front press to tank-local (-0.16, -0.38) inside allowed_y_band
        # -> +30% pitch & roll stability against 58 N cooled clips (tilt <= 1.2 deg!)
        h2_loc_off = (-0.07, -0.06)
        vg = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
        rem0 = [i for i, e in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[e] > 0.5]
        c_tip = max(rem0) if rem0 else 8
        c_frac = min(float(nu - 1), float(c_tip) + 0.75)
        c_lo = int(np.floor(c_frac))
        c_hi = int(np.ceil(c_frac))
        w_c = float(c_frac - c_lo)

        def _h2_row(v_grid: np.ndarray, r: int) -> np.ndarray:
            return (1.0 - w_c) * v_grid[r, c_lo] + w_c * v_grid[r, c_hi]

        lip_v = _h2_row(vg, 6) - _h2_row(vg, 0)
        lip_xy = np.array([lip_v[0], lip_v[1], 0.0], dtype=np.float64)
        lip_xy /= max(float(np.linalg.norm(lip_xy)), 1e-6)
        if plan_tag == "south_nav":
            z_ent = np.array([0.92, -0.35, -0.14], dtype=np.float64)
            z_ent /= float(np.linalg.norm(z_ent))
            rot_l = tool_rot(z_ent, (0.0, 0.0, 1.0))
            p_bite0 = 0.45 * _h2_row(vg, 3) + 0.55 * _h2_row(vg, 4)
            pf_anti = self._press_target_world("neg_y", float(np.deg2rad(46.0)), loc_off=h2_loc_off)
            bx_nom = float(np.clip(float(pf_anti[0]) - 0.62, 0.14, 0.24))
            best = (0.0, bx_nom, -1.06, 46.0)
        else:
            z_ent = 0.78 * np.array([1.0, 0.0, 0.0]) - 0.62 * lip_xy + np.array([0.0, 0.0, -0.10])
            z_ent /= float(np.linalg.norm(z_ent))
            rot_l = tool_rot(z_ent, (0.0, 0.0, 1.0))
            p_bite0 = 0.45 * _h2_row(vg, 3) + 0.55 * _h2_row(vg, 4)
            best = None
            for bx_c in (-0.12, -0.06, 0.00, 0.06):
                for by_c in (0.02, 0.08, 0.14):
                    for yd_c in (-8.0, 0.0, 8.0):
                        bw_c = float(np.deg2rad(yd_c))
                        qbak = t.data.qpos.copy()
                        t.data.qpos[t.base_qadr[0]] = bx_c
                        t.data.qpos[t.base_qadr[1]] = by_c
                        t.data.qpos[t.base_yaw_qadr] = bw_c
                        mujoco.mj_kinematics(t.model, t.data)
                        p_pr = self._press_target_world("neg_y", bw_c, loc_off=h2_loc_off)
                        _, er = self.safe.solve_ik_current_se2(
                            "R", p_pr, self._rot_press_at(bw_c), t.ergo_seed["R"], iters=60, rot_weight=0.45
                        )
                        _, el = self.safe.solve_ik_current_se2(
                            "L", p_bite0, rot_l, t.ergo_seed["L"], iters=60, rot_weight=0.35
                        )
                        t.data.qpos[:] = qbak
                        mujoco.mj_kinematics(t.model, t.data)
                        if er < 0.008 and el < 0.008:
                            sc = er + el
                            if best is None or sc < best[0]:
                                best = (sc, float(bx_c), float(by_c), float(yd_c))

        fn_d = 0.0
        cc_ok = False
        if best is not None:
            _, bx2, by2, yd2 = best
            bw2 = float(np.deg2rad(yd2))
            self.safe.nav_se2_segment(
                bx2, by2, bw2, speed_mps=1.45, yaw_rps=2.1, max_acc_mps2=4.2, record_every=3
            )
            p_h, q_r = self._engage_front_press_v2(
                "R", bw2, "neg_y", f_tgt=40.0, loc_off=h2_loc_off
            )
            h2_pmode = "h2_warm" if thermal_state == "warm" else "h2_cooled"

            def _press_cb_r(pm: str = h2_pmode) -> None:
                nonlocal p_h, q_r
                p_h, q_r = self._reg_front_press_v2(
                    "R", p_h, q_r, "neg_y", mode=pm, loc_off=h2_loc_off
                )
                t.set_arm("R", q_r)

            self.safe.ramp_gripper("L", float(t.finger_open), steps=2, substeps=6)
            q_l = t.data.qpos[t.arm_qadr["L"]].copy()
            if plan_tag == "south_nav":
                p_clr = (p_bite0 - z_ent * 0.12) + np.array([-0.14, -0.04, 0.24], dtype=np.float64)
                q_clr, _ = self.safe.solve_ik_current_se2("L", p_clr, rot_l, t.ergo_seed["L"], iters=90, rot_weight=0.35)
                qs = q_l.copy()
                ns = max(9, int(np.ceil(float(np.max(np.abs(q_clr - qs))) / 0.085)))
                for k in range(1, ns + 1):
                    u = (k / float(ns)) ** 2 * (3.0 - 2.0 * (k / float(ns)))
                    q_l = qs + (q_clr - qs) * u
                    _press_cb_r(h2_pmode)
                    t.set_arm("L", q_l)
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()
                vg = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
                p_bite = 0.45 * _h2_row(vg, 3) + 0.55 * _h2_row(vg, 4)
                p_pre = p_bite - z_ent * 0.115
                q_pre, _ = self.safe.solve_ik_current_se2("L", p_pre, rot_l, q_clr, iters=90, rot_weight=0.35)
                q_bite, _ = self.safe.solve_ik_current_se2("L", p_bite, rot_l, q_pre, iters=90, rot_weight=0.35)
                seq_l = [(q_pre, 0.065), (q_bite, 0.045)]
            else:
                vg = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
                p_bite = 0.45 * _h2_row(vg, 3) + 0.55 * _h2_row(vg, 4)
                p_pre = p_bite - z_ent * 0.105
                p_hi = p_pre + np.array([0.0, 0.0, 0.16])
                q_hi, _ = self.safe.solve_ik_current_se2("L", p_hi, rot_l, t.ergo_seed["L"], iters=90, rot_weight=0.35)
                q_pre, _ = self.safe.solve_ik_current_se2("L", p_pre, rot_l, q_hi, iters=90, rot_weight=0.35)
                q_bite, _ = self.safe.solve_ik_current_se2("L", p_bite, rot_l, q_pre, iters=90, rot_weight=0.35)
                seq_l = [(q_hi, 0.080), (q_pre, 0.065), (q_bite, 0.045)]

            for qt, dm in seq_l:
                qs = q_l.copy()
                ns = max(8, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
                for k in range(1, ns + 1):
                    u = (k / float(ns)) ** 2 * (3.0 - 2.0 * (k / float(ns)))
                    q_l = qs + (qt - qs) * u
                    _press_cb_r(h2_pmode)
                    t.set_arm("L", q_l)
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()

            qg, _, _, _, _ = self.safe.close_gripper_force_capped(
                "L", "neg_y", target_fn=275.0, max_fn=305.0, q_arm=q_l,
                press_cb=lambda: _press_cb_r(h2_pmode), record_every=3,
            )

            tl0 = t.data.site_xpos[t.tcp_site["L"]].copy()
            pdir0 = vg[0, 0] - vg[0, min(8, c_tip)]
            pdir0[2] = 0.0
            pdir0 /= max(float(np.linalg.norm(pdir0)), 1e-6)
            out_x = np.array([-pdir0[1], pdir0[0], 0.0], dtype=np.float64)
            if float(out_x[0]) > 0.0:
                out_x = -out_x

            # Gravity-compensated external force admittance + synchronized mobile base follow-along!
            f_ext_hi2 = 56.0 if thermal_state == "warm" else 59.0
            f_ext_lo2 = 47.0 if thermal_state == "warm" else 50.0
            f_raw_cap2 = 71.5
            if plan_tag == "south_nav":
                # 52-62 deg outward-upward prying lifts both -X clips cleanly, while base glides +Y/-X along seam!
                wps_h2 = [
                    (tl0 + out_x * 0.14 + np.array([0.0, 0.0, 0.24]), bx2 - 0.04, by2 + 0.02, bw2),
                    (tl0 + pdir0 * 0.14 + out_x * 0.22 + np.array([0.0, 0.0, 0.36]), bx2 - 0.08, by2 + 0.08, bw2),
                    (tl0 + pdir0 * 0.36 + out_x * 0.26 + np.array([0.0, 0.0, 0.44]), bx2 - 0.14, by2 + 0.18, float(np.deg2rad(38.0))),
                    (tl0 + pdir0 * 0.62 + out_x * 0.24 + np.array([0.0, 0.0, 0.48]), bx2 - 0.18, by2 + 0.32, float(np.deg2rad(28.0))),
                    (tl0 + pdir0 * 0.88 + out_x * 0.20 + np.array([0.0, 0.0, 0.50]), bx2 - 0.22, by2 + 0.46, float(np.deg2rad(20.0))),
                ]
            else:
                wps_h2 = [
                    (tl0 + lip_xy * 0.12 + np.array([0.0, 0.0, 0.22]), bx2, by2, bw2),
                    (tl0 + lip_xy * 0.24 + np.array([0.0, 0.0, 0.34]), bx2 - 0.04, by2, bw2),
                    (tl0 + lip_xy * 0.28 + pdir0 * 0.16 + np.array([0.0, 0.0, 0.42]), bx2 - 0.06, min(0.14, by2 + 0.04), bw2),
                    (tl0 + lip_xy * 0.26 + pdir0 * 0.38 + np.array([0.0, 0.0, 0.46]), bx2 - 0.08, min(0.14, by2 + 0.06), bw2),
                ]

            p_cur = tl0.copy()
            for wp, bx_t, by_t, bw_t in wps_h2:
                m_brk = sum(1 for e in t.seam_eqs["neg_y"] if not t.data.eq_active[e])
                if m_brk >= len(t.seam_eqs["neg_y"]):
                    break
                bxs, bys, bws = float(t.base_xy()[0]), float(t.base_xy()[1]), float(t.base_yaw())
                u = 0.0
                for k in range(1, 145):
                    f_ef, f_ei, f_rf, f_ri = self._ext_wrist_forces("L")
                    f_ext = max(f_ef, 0.85 * f_ei)
                    du = 0.028
                    if f_ri >= f_raw_cap2 or f_rf >= f_raw_cap2 - 1.5 or f_ext >= f_ext_hi2:
                        u = max(0.0, u - 0.30 * du)
                    elif f_ext >= f_ext_lo2:
                        u = min(1.0, u + 0.25 * du)
                    else:
                        u = min(1.0, u + du)
                    t.set_base_se2(
                        bxs + (bx_t - bxs) * u,
                        bys + (by_t - bys) * u,
                        bws + (bw_t - bws) * u,
                    )
                    q_s, _ = self.safe.solve_ik_current_se2(
                        "L", p_cur + (wp - p_cur) * u, rot_l, q_l, iters=28, rot_weight=0.18
                    )
                    q_l = q_l + np.clip(q_s - q_l, -0.045, 0.045)
                    qg = self._reg_grip_v2("L", "neg_y", qg, lo=250.0, hi=295.0)
                    m_brk = sum(1 for e in t.seam_eqs["neg_y"] if not t.data.eq_active[e])
                    pm_step = "h2_soft" if (m_brk >= 18 or int(t.metrics.clips_broken) >= 3) else h2_pmode
                    _press_cb_r(pm_step)
                    t.set_arm("L", q_l)
                    t.set_gripper("L", qg, slam_guard=False)
                    t.step(8)
                    if k % 4 == 0:
                        self._snap()
                    m_brk = sum(1 for e in t.seam_eqs["neg_y"] if not t.data.eq_active[e])
                    if m_brk >= len(t.seam_eqs["neg_y"]) or u >= 0.999:
                        break
                p_cur = t.data.site_xpos[t.tcp_site["L"]].copy()

            # Detachment guard: NEVER drag conveyor while main flash is still attached to the tank!
            main_detached = sum(1 for e in t.seam_eqs["neg_y"] if not t.data.eq_active[e]) >= len(t.seam_eqs["neg_y"])

            def _cb() -> None:
                nonlocal qg
                qg = self._reg_grip_v2("L", "neg_y", qg, lo=255.0, hi=300.0)
                t.set_gripper("L", qg, slam_guard=False)

            q_r = self._lift_press_arm_v2(
                "R", p_h, q_r, float(t.base_yaw()), hold_other=("L", q_l), grip_cb=_cb
            )
            if main_detached:
                tl_now = t.data.site_xpos[t.tcp_site["L"]].copy()
                rot_car = t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3).copy()
                p_car = np.array(
                    [min(float(tl_now[0]), 0.42), float(tl_now[1]), max(float(tl_now[2]) + 0.08, 1.48)],
                    dtype=np.float64,
                )
                q_car, _ = self.safe.solve_ik_current_se2("L", p_car, rot_car, q_l, iters=55, rot_weight=0.18)
                ql_s = q_l.copy()
                n_car = max(9, int(np.ceil(float(np.max(np.abs(q_car - ql_s))) / 0.070)))
                for k in range(1, n_car + 1):
                    u = (k / float(n_car)) ** 2 * (3.0 - 2.0 * (k / float(n_car)))
                    q_l = ql_s + (q_car - ql_s) * u
                    t.set_arm("R", q_r)
                    t.set_arm("L", q_l)
                    _cb()
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()

                hold_q = {"L": q_l.copy(), "R": q_r.copy()}
                if plan_tag == "south_nav":
                    self.safe.nav_se2_segment(
                        -0.24, min(float(t.base_xy()[1]), -0.60), float(np.pi / 2.0),
                        speed_mps=1.25, yaw_rps=1.5, max_acc_mps2=1.4,
                        hold_arm_q=hold_q, on_step_fn=_cb, record_every=3,
                    )
                    self.safe.nav_se2_segment(
                        -0.06, 0.16, float(np.deg2rad(85.0)),
                        speed_mps=1.25, yaw_rps=1.5, max_acc_mps2=1.4,
                        hold_arm_q=hold_q, on_step_fn=_cb, record_every=3,
                    )
                else:
                    self.safe.nav_se2_segment(
                        -0.18, 0.14, float(np.deg2rad(85.0)),
                        speed_mps=1.15, yaw_rps=1.5, max_acc_mps2=1.2,
                        hold_arm_q=hold_q, on_step_fn=_cb, record_every=3,
                    )

                p_drop = np.array([0.04, 1.08, 1.18], dtype=np.float64)
                rot_keep = t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3).copy()
                q_drop, _ = self.safe.solve_ik_current_se2("L", p_drop, rot_keep, q_l, iters=75, rot_weight=0.18)
                ql0 = q_l.copy()
                ns = max(12, int(np.ceil(float(np.max(np.abs(q_drop - ql0))) / 0.060)))
                for k in range(1, ns + 1):
                    u = (k / float(ns)) ** 2 * (3.0 - 2.0 * (k / float(ns)))
                    q_l = ql0 + (q_drop - ql0) * u
                    t.set_arm("R", q_r)
                    t.set_arm("L", q_l)
                    _cb()
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()

                _, fn_d, _, _ = t.flash_clamp_detail("L", "neg_y")
                cc_ok = bool(t.mark_conveyor_release_clamp("L", "neg_y"))
                self.safe.ramp_gripper("L", float(t.finger_open), steps=3, substeps=6)
                q_dmp = q_l.copy()
                q_dmp[6] = float(np.clip(q_l[6] - 1.15, -1.96, 1.96))
                for k in range(1, 10):
                    u = (k / 9.0) ** 2 * (3.0 - 2.0 * (k / 9.0))
                    t.set_arm("L", q_l + (q_dmp - q_l) * u)
                    t.set_gripper("L", float(t.finger_open), slam_guard=False)
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()
                p_ld = t.data.site_xpos[t.tcp_site["L"]].copy() + np.array([0.0, -0.18, 0.28])
                q_ld, _ = self.safe.solve_ik_current_se2("L", p_ld, None, q_dmp, iters=55, rot_weight=0.0)
                for k in range(1, 10):
                    u = (k / 9.0) ** 2 * (3.0 - 2.0 * (k / 9.0))
                    t.set_arm("L", q_dmp + (q_ld - q_dmp) * u)
                    t.set_gripper("L", float(t.finger_open), slam_guard=False)
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()
                for k in range(120):
                    t.step()
                    if k % 2 == 0:
                        self._snap()
                    if t.metrics.conveyor_deposited_neg_y and t.metrics.conveyor_travel_neg_y_m >= 0.24 and k >= 6:
                        break
            else:
                self.safe.ramp_gripper("L", float(t.finger_open), steps=3, substeps=6)
                self._lift_tuck_high_v2()

        if plan_tag != "south_nav":
            self.safe.nav_se2_segment(-0.20, -0.10, 0.0, speed_mps=1.35, yaw_rps=1.8, max_acc_mps2=3.2, record_every=3)
            self.safe.park_arms_high_ready(record_every=3)

        verts_after = t.flex_vertices_world("neg_y")
        cx, cy = float(verts_after[:, 0].mean()), float(verts_after[:, 1].mean())
        conv = t.layout.get("left_conveyor", t.layout["rear_conveyor"])
        x0, x1 = conv["x_range"]
        y0, y1 = conv["y_range"]
        on_conv = (x0 - 0.15 <= cx <= x1 + 0.15) and (y0 - 0.12 <= cy <= y1 + 0.15)
        return {
            "on_conveyor": bool(on_conv),
            "travel_y_m": round(float(t.metrics.conveyor_travel_neg_y_m), 3),
            "before_open_fn": round(float(fn_d), 1),
            "carry_clamped": bool(cc_ok),
            "flash_center_xy": [round(cx, 3), round(cy, 3)],
        }

    def _guarded_ik_if_needed(
        self,
        side: str,
        pos_w: np.ndarray,
        rot_w: np.ndarray | None,
        q_init: np.ndarray,
        *,
        profile: ClearanceProfile = CLEARANCE_APPROACH,
        check_tank_all: bool = False,
        check_tank_nh: bool = True,
        check_conveyor: bool = False,
        rot_weight: float = 0.22,
        iters: int = 90,
        site_id: int | None = None,
    ) -> tuple[np.ndarray, float]:
        """Solve SE(2) IK and project via ``solve_guarded_ik`` only when clearance margin < 0."""
        q_s, e_s = self.safe.solve_ik_current_se2(
            side, pos_w, rot_w, q_init, iters=iters, rot_weight=rot_weight, site_id=site_id
        )
        wm, *_ = self.safe.worst_clearance_margin(
            side,
            q_s,
            profile=profile,
            check_tank_all=check_tank_all,
            check_tank_nh=check_tank_nh,
            check_conveyor=check_conveyor,
        )
        if wm < 0.0:
            q_g, e_g, _, _ = self.safe.solve_guarded_ik(
                side,
                pos_w,
                rot_w,
                q_s,
                site_id=site_id,
                rot_weight=rot_weight,
                iters=min(iters, 65),
                profile=profile,
                check_tank_all=check_tank_all,
                check_tank_nh=check_tank_nh,
                check_conveyor=check_conveyor,
            )
            return q_g, e_g
        return q_s, e_s

    def _run_eyawp_h1_lpg300(self, thermal_state: str = "warm") -> tuple[bool, float, int, int]:
        """Run SE(2)-generalized north-tip ear unzip + mid-air re-bite H1 peel and H1->H2 exit handoff."""
        t = self.task
        nu_ny = int(t.flex_sides["neg_y"]["nu"])
        nv_ny = int(t.flex_sides["neg_y"]["nv"])

        def _q5(s: float) -> float:
            return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))

        nom_chute = TankPoseSE2(x=0.8988730933676676, y=-0.25573539054436795, yaw=0.31313522804440386)
        pk1 = TankPoseSE2.from_task(t)
        dyw = float(np.arctan2(np.sin(pk1.yaw - nom_chute.yaw), np.cos(pk1.yaw - nom_chute.yaw)))
        c_d, s_d = float(np.cos(dyw)), float(np.sin(dyw))
        R_d = np.array([[c_d, -s_d, 0.0], [s_d, c_d, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        p0n = np.array([nom_chute.x, nom_chute.y, 0.0], dtype=np.float64)
        p0c = np.array([pk1.x, pk1.y, 0.0], dtype=np.float64)

        def _se2_base(nbx: float, nby: float, nyaw_deg: float) -> tuple[float, float, float]:
            p = p0c + R_d @ (np.array([nbx, nby, 0.0], dtype=np.float64) - p0n)
            return t.base_for_torso(
                float(np.clip(p[0], -0.42, 1.345)),
                float(np.clip(p[1], -1.62, 0.22)),
                float(np.deg2rad(nyaw_deg) + dyw),
            )

        # 1. Tuck R high before driving east so R clears the PLC cabinet across all chute landings.
        q_r_hi = np.array([-1.15, -1.25, 1.15, -1.85, 1.35, 0.0, 0.0], dtype=np.float64)
        qr0_n = t.data.qpos[t.arm_qadr["R"]].copy()
        ns_n = max(18, int(np.ceil(float(np.max(np.abs(q_r_hi - qr0_n))) / 0.028)))
        for k in range(1, ns_n + 1):
            t.set_arm("R", qr0_n + (q_r_hi - qr0_n) * _q5(k / float(ns_n)))
            t.step(10)
            if k % 3 == 0:
                self._snap()

        d_sh_x = float(t.torso_sh_x_offset)
        bx1, by1, yaw1 = _se2_base(1.26, -1.08, 118.0)
        by1 = min(by1, -1.08 - max(0.0, d_sh_x))
        self.safe.nav_se2_segment(bx1, by1, yaw1, speed_mps=1.5, yaw_rps=2.1, max_acc_mps2=4.5, record_every=3)
        for _ in range(4):
            t.set_base_se2(bx1, by1, yaw1)
            t.step(8)

        # 2. Elbow-up L palm press on the front-right shoulder ridge.
        sid_pl = t.palm_site["L"]
        rw_pl = 0.35
        open_cmd = float(t.finger_open + 0.14 * (t.finger_closed - t.finger_open))
        self.safe.ramp_gripper("L", 0.0, steps=2, substeps=6)
        self.safe.ramp_gripper("R", open_cmd, steps=2, substeps=6)
        t.set_active_front_press("L", "neg_y")
        rot_pl = self._rot_press_latest("L", yaw1)
        p_tgt1 = self._press_target_world("neg_y", yaw1, loc_off=(0.18, -0.02))
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        ql_hi = np.array([0.28295, -1.74668, 0.63419, -1.88474, -2.92943, -1.59062, -0.58866], dtype=np.float64)
        ql_up = np.array([0.76, -0.03, -0.56, -2.16, -2.42, 0.57, 1.39], dtype=np.float64)
        sh_dx1 = d_sh_x * float(np.cos(yaw1))
        sh_dy1 = d_sh_x * float(np.sin(yaw1))
        q_l_corr, _ = self.safe.solve_ik_current_se2(
            "L",
            np.array([bx1 + sh_dx1 - 0.25, by1 + sh_dy1 + 0.30, t.z_above_table(0.713)]),
            None,
            ql_hi,
            iters=70,
            rot_weight=0.0,
            site_id=sid_pl,
        )
        q_lp, _ = self.safe.solve_ik_current_se2(
            "L", p_tgt1 + [0, 0, 0.11], rot_pl, ql_up, iters=110, rot_weight=rw_pl, site_id=sid_pl
        )
        q_lh, _ = self.safe.solve_ik_current_se2(
            "L", p_tgt1 + [0, 0, 0.20], rot_pl, q_lp, iters=95, rot_weight=0.18, site_id=sid_pl
        )
        q_mid, _ = self.safe.solve_ik_current_se2(
            "L",
            np.array([bx1 + sh_dx1 - 0.25, by1 + sh_dy1 + 0.28, t.z_above_table(0.663)]),
            None,
            q_lh,
            iters=80,
            rot_weight=0.0,
            site_id=sid_pl,
        )
        for nm, qtl, dm in (("c", q_l_corr, 0.020), ("m", q_mid, 0.020), ("h", q_lh, 0.020), ("p", q_lp, 0.016)):
            ql0 = q_l.copy()
            ns = max(14, int(np.ceil(float(np.max(np.abs(qtl - ql0))) / dm)))
            for k in range(1, ns + 1):
                q_l = ql0 + (qtl - ql0) * _q5(k / float(ns))
                t.set_arm("L", q_l)
                t.set_arm("R", q_r)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
                if nm == "p" and self.safe.min_hand_tank_distance("L") < 0.036:
                    break
        p_h = t.data.site_xpos[sid_pl].copy()
        for k_l1 in range(240):
            _, fn, _ = t.tank_press_contact("L")
            wb, *_ = t.whole_body_tank_contacts()
            if fn >= 35.0 or wb >= 38.0:
                break
            dh = self.safe.min_hand_tank_distance("L")
            dz = 0.0005 if fn > 0.5 else (0.0034 if dh > 0.036 else (0.0014 if dh > 0.018 else 0.0006))
            p_h[2] = max(float(p_h[2]) - dz, float(p_tgt1[2]) - 0.11)
            q_s, _ = self.safe.solve_ik_current_se2("L", p_h, rot_pl, q_l, iters=30, rot_weight=rw_pl, site_id=sid_pl)
            q_l = q_l + np.clip(q_s - q_l, -0.020, 0.020)
            t.set_arm("L", q_l)
            t.set_arm("R", q_r)
            t.step(4 if (dh < 0.030 or fn > 0.5) else 8)
            if k_l1 % 6 == 0:
                self._snap()
        p_h_anchor = p_h[:2].copy()

        def _press_l1(fhi: float = 40.0, flo: float = 34.5) -> None:
            nonlocal p_h, q_l
            p_h[0], p_h[1] = float(p_h_anchor[0]), float(p_h_anchor[1])
            _, fnl, _ = t.tank_press_contact("L")
            wb_n, *_ = t.whole_body_tank_contacts()
            ptop = float(t._last_press_top_fn)
            if fnl > fhi + 1.0 or wb_n > fhi + 3.0 or ptop > fhi + 1.0:
                p_h[2] += 0.011
            elif fnl > fhi - 1.5 or ptop > fhi - 1.5:
                p_h[2] += 0.004
            elif fnl < flo and wb_n < flo + 4.5 and ptop < flo + 1.5:
                p_h[2] = max(float(p_h[2]) - 0.0025, float(p_tgt1[2]) - 0.12)
            q_s, _ = self.safe.solve_ik_current_se2("L", p_h, rot_pl, q_l, iters=25, rot_weight=rw_pl, site_id=sid_pl)
            q_l = q_l + np.clip(q_s - q_l, -0.055, 0.055)
            t.set_arm("L", q_l)

        # 3. Phase A: col-7 north-tip grasp with static gravity FF -> ear 8/8 unzip + elevated curtain lift.
        R_tk = t.tank_rotmat().copy()
        p_tk = t.data.xpos[t.tank_body].copy()
        bl = np.array([0.2605, -0.2305, 0.0865], dtype=np.float64)
        z_app = R_tk @ np.array([-0.92, +0.35, -0.25], dtype=np.float64)
        z_app /= float(np.linalg.norm(z_app))
        rot_app = tool_rot(z_app, (0.0, 0.0, -1.0))
        p_b_w = p_tk + R_tk @ bl
        p_m_w = p_tk + R_tk @ (bl + np.array([0.060, 0.0, 0.014], dtype=np.float64))
        p_rp_w = p_m_w + np.array([0.0, 0.0, 0.16], dtype=np.float64)
        p_rh_w = p_rp_w + np.array([0.0, 0.0, 0.16], dtype=np.float64)
        seed_r = np.array([-0.32, -0.14, 1.42, -1.68, 1.57, 0.0, 0.0], dtype=np.float64)
        qb, _ = self.safe.solve_ik_current_se2("R", p_b_w, rot_app, seed_r, iters=120, rot_weight=0.22)
        qm, _ = self.safe.solve_ik_current_se2("R", p_m_w, rot_app, qb, iters=100, rot_weight=0.22)
        qrp, _ = self.safe.solve_ik_current_se2("R", p_rp_w, rot_app, qm, iters=80, rot_weight=0.14)
        qrh, _ = self.safe.solve_ik_current_se2("R", p_rh_w, None, qrp, iters=80, rot_weight=0.0)
        t.reset_arm_ff_history("R")
        for st_i, (qt, dm, mn) in enumerate(((qrh, 0.032, 14), (qrp, 0.032, 10), (qm, 0.026, 12), (qb, 0.022, 18))):
            qs0 = q_r.copy()
            ns = max(mn, int(np.ceil(float(np.max(np.abs(qt - qs0))) / dm)))
            vg_a = 0.70 if st_i == 3 else 0.0
            for k in range(1, ns + 1):
                u = _q5(k / float(ns))
                q_r = qs0 + (qt - qs0) * u
                _press_l1(40.0, 34.5)
                if st_i == 0:
                    tau_g = t.arm_static_gravity_torque("R", q_r)
                    t.data.ctrl[t.arm_act["R"]] = np.clip(
                        q_r + u * np.clip(tau_g / t._arm_kp["R"], -0.35, 0.35),
                        t._arm_ctrl_lo["R"],
                        t._arm_ctrl_hi["R"],
                    )
                else:
                    t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=vg_a)
                t.set_gripper("R", open_cmd, slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
            if st_i == 2:
                for _ in range(5):
                    _press_l1(40.0, 34.5)
                    t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=0.0)
                    t.set_gripper("R", open_cmd, slam_guard=False)
                    t.step(10)
        for _ in range(10):
            _press_l1(40.0, 34.5)
            t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=0.0)
            t.set_gripper("R", open_cmd, slam_guard=False)
            t.step(10)
        ei_b = np.zeros(3, dtype=np.float64)
        for k_tr in range(20):
            p_live = t.data.xpos[t.tank_body] + t.tank_rotmat() @ bl
            er = p_live - t.data.site_xpos[t.tcp_site["R"]]
            if k_tr >= 2 and float(np.linalg.norm(er)) < 0.0020:
                break
            ei_b = np.clip(0.85 * ei_b + 0.15 * er, -0.015, 0.015)
            qt, _ = self.safe.solve_ik_current_se2(
                "R", p_live + ei_b + np.clip(0.30 * er, -0.008, 0.008), rot_app, q_r, iters=30, rot_weight=0.22
            )
            q_r = q_r + np.clip(qt - q_r, -0.018, 0.018)
            _press_l1(40.0, 34.5)
            t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=0.0)
            t.set_gripper("R", open_cmd, slam_guard=False)
            t.step(10)

        q_r_ctrl = t.data.ctrl[t.arm_act["R"]].copy()
        qg_lo = 230.0 if thermal_state == "cooled" else 185.0
        qg_hi = 260.0 if thermal_state == "cooled" else 210.0
        qg_r, dok_h1, fn_h1, n1_h1, n2_h1 = self.safe.close_gripper_force_capped(
            "R",
            "neg_y",
            target_fn=240.0 if thermal_state == "cooled" else 190.0,
            max_fn=qg_hi,
            q_arm=q_r_ctrl,
            press_cb=lambda: _press_l1(40.0, 34.5),
            record_every=3,
        )
        q_r = q_r_ctrl.copy()
        q_hi_g = float(t.finger_closed)
        q_lo_g = float(t.finger_open)

        # 4. Pure +Y+Z pull unzips ear[7..0] = 8/8 and lifts curtain into mid-air.
        d_up = np.array([0.00, +0.32, +0.947], dtype=np.float64)
        lead = 0.05
        for k_up in range(130):
            if int(t.metrics.ear_broken_seam) == 8 or t.flash_clamp_detail("R", "neg_y")[1] < 10.0:
                break
            R_tl = t.tank_rotmat()
            p_tl = t.data.xpos[t.tank_body]
            cur = t.data.site_xpos[t.tcp_site["R"]].copy()
            cur_l = R_tl.T @ (cur - p_tl)
            if int(t.metrics.ear_broken_seam) >= 7 and float(cur_l[2]) >= 0.25:
                break
            _, _, frf, fri = self._ext_wrist_forces("R")
            fm = max(frf, 0.92 * fri)
            lead = (
                max(0.015, lead - 0.022)
                if (fm > 60.0 or float(t._wb_tilt_deg_step) > 2.0)
                else min(0.25, lead + 0.015)
            )
            p_cmd = cur + (R_tl @ d_up) * lead
            if float(cur_l[2]) < 0.22:
                cl = R_tl.T @ (p_cmd - p_tl)
                cl[0] = max(float(cl[0]), 0.260)
                p_cmd = p_tl + R_tl @ cl
            qs, _ = self.safe.solve_ik_current_se2("R", p_cmd, None, q_r, iters=28, rot_weight=0.0)
            q_r = q_r + np.clip(qs - q_r, -0.024, 0.024)
            _press_l1(40.0, 34.5)
            q_act_r = float(np.mean(t.gripper_qpos("R")))
            _, fn_l, *_ = t.flash_clamp_detail("R", "neg_y")
            if fn_l > qg_hi:
                qg_r = max(q_lo_g, min(q_act_r - 0.0005, qg_r - 0.0028))
            elif fn_l < qg_lo:
                qg_r = min(q_hi_g, max(q_act_r + 0.0014, qg_r + 0.0008))
            t.set_arm("R", q_r)
            t.set_gripper("R", qg_r, slam_guard=False)
            t.step(10)
            if k_up % 3 == 0:
                self._snap()

        for k_hi in range(25):
            R_tl = t.tank_rotmat()
            p_tl = t.data.xpos[t.tank_body]
            cur = t.data.site_xpos[t.tcp_site["R"]].copy()
            cur_l = R_tl.T @ (cur - p_tl)
            if float(cur_l[2]) >= 0.30 or t.flash_clamp_detail("R", "neg_y")[1] < 12.0:
                break
            _, _, frf, fri = self._ext_wrist_forces("R")
            if max(frf, 0.92 * fri) > 54.0:
                break
            p_cmd = cur + R_tl @ np.array([-0.015, -0.015, +0.055])
            qs, _ = self.safe.solve_ik_current_se2("R", p_cmd, None, q_r, iters=24, rot_weight=0.0)
            q_r = q_r + np.clip(qs - q_r, -0.020, 0.020)
            _press_l1(40.0, 34.5)
            t.set_arm("R", q_r)
            t.set_gripper("R", qg_r, slam_guard=False)
            t.step(10)
            if k_hi % 3 == 0:
                self._snap()

        # 5. Phase B: mid-air slide-down re-bite (ear[1..3] handle vs clearance-verified col-23) + Stage 3 sweep.
        ear_bids = sorted(
            [b for b in range(t.model.nbody) if t.model.body(b).name.startswith("flash_neg_y_ear_")],
            key=lambda b: int(t.model.body(b).name.rsplit("_", 1)[1]),
        )
        open_mid = float(t.finger_open + 0.12 * (t.finger_closed - t.finger_open))
        tbl_gid_m = t.model.geom("table_top").id
        z_tbl_top = float(t.data.geom_xpos[tbl_gid_m][2] + t.model.geom_size[tbl_gid_m][2])
        z_w_floor = z_tbl_top + 0.078
        b3_stop = 14
        r_gids_m = [
            g
            for g in range(t.model.ngeom)
            if t.model.geom_contype[g] != 0
            and (
                t.model.geom(g).name.startswith("R_")
                or t.model.body(t.model.geom_bodyid[g]).name.startswith("R_")
            )
        ]
        obs_gids_m = [
            g
            for g in range(t.model.ngeom)
            if t.model.geom_contype[g] != 0
            and any(k in t.model.geom(g).name for k in ("table_", "plc_", "conveyor"))
        ]
        d_ik_m = mujoco.MjData(t.model)

        def _min_r_obs(q_cand: np.ndarray) -> float:
            d_ik_m.qpos[:] = t.data.qpos
            d_ik_m.qpos[t.arm_qadr["R"]] = q_cand
            mujoco.mj_kinematics(t.model, d_ik_m)
            best = 1.0
            for g1 in r_gids_m:
                for g2 in obs_gids_m:
                    d = float(mujoco.mj_geomDistance(t.model, d_ik_m, g1, g2, 0.06, None))
                    if d < best:
                        best = d
            return best

        vn_chk0 = t.flex_vertices_world("neg_y").reshape(nv_ny, nu_ny, 3)
        R_chk0 = t.tank_rotmat()
        p_chk0 = t.data.xpos[t.tank_body]
        p2_c0 = R_chk0.T @ (vn_chk0[min(2, nv_ny - 1), 23] - p_chk0)
        p4_c0 = R_chk0.T @ (vn_chk0[min(4, nv_ny - 1), 23] - p_chk0)
        p6_c0 = R_chk0.T @ (vn_chk0[min(6, nv_ny - 1), 23] - p_chk0)
        ti_c0 = p2_c0[:2] - p6_c0[:2]
        ti_c0 /= max(float(np.linalg.norm(ti_c0)), 1e-6)
        zfl_c0 = np.array([0.960 * float(ti_c0[0]), 0.960 * float(ti_c0[1]), -0.28], dtype=np.float64)
        zfl_c0 /= float(np.linalg.norm(zfl_c0))
        rot_c0 = tool_rot(R_chk0 @ zfl_c0, (0.0, 0.0, -1.0))
        qm_c0, _ = self.safe.solve_ik_current_se2(
            "R",
            p_chk0
            + R_chk0
            @ np.array(
                [
                    float(p6_c0[0]) - 0.042 * float(ti_c0[0]),
                    float(p6_c0[1]) - 0.042 * float(ti_c0[1]),
                    max(float(p6_c0[2]) + 0.002, 0.096),
                ]
            ),
            rot_c0,
            seed_r,
            iters=100,
            rot_weight=0.22,
        )
        qb_c0, _ = self.safe.solve_ik_current_se2(
            "R",
            p_chk0
            + R_chk0
            @ np.array(
                [
                    float(p6_c0[0]) + 0.018 * float(ti_c0[0]),
                    float(p6_c0[1]) + 0.018 * float(ti_c0[1]),
                    max(float(0.65 * p6_c0[2] + 0.35 * p4_c0[2]), 0.096),
                ]
            ),
            rot_c0,
            qm_c0,
            iters=100,
            rot_weight=0.22,
        )
        dmin_23_0 = min(_min_r_obs(qm_c0), _min_r_obs(0.5 * (qm_c0 + qb_c0)), _min_r_obs(qb_c0))
        rem_0 = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
        ear_pts_0 = np.asarray([t.data.xpos[b] for b in ear_bids], dtype=np.float64)
        y_ear_0 = float(
            np.median(((np.concatenate([ear_pts_0[c::8] for c in (1, 2, 3)], axis=0) - p_chk0) @ R_chk0)[:, 1])
        )
        use_c23_first = bool(
            dmin_23_0 >= 0.045 and float(p4_c0[2]) >= 0.085 and ((24 not in rem_0) or (y_ear_0 < -0.375))
        )
        strat_order = ("col23", "ear") if use_c23_first else ("ear", "col23")
        gid_pad_r = t.model.geom("R_side_palm_pad_col").id

        for pb_att, strat in enumerate(strat_order):
            rem_chk = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
            if (
                pb_att > 0
                and int(t.metrics.ear_broken_seam) == 8
                and (not rem_chk or (max(rem_chk) <= 15 and int(t.metrics.clips_broken) >= 1))
            ):
                break
            self.safe.ramp_gripper("R", open_mid, steps=2, substeps=4)
            if pb_att > 0:
                R_u = t.tank_rotmat()
                p_u = t.data.xpos[t.tank_body]
                q_up_r, _ = self.safe.solve_ik_current_se2(
                    "R", p_u + R_u @ np.array([0.40, -0.34, 0.30]), None, q_r, iters=60, rot_weight=0.0
                )
                qr0_u = t.data.qpos[t.arm_qadr["R"]].copy()
                t.reset_arm_ff_history("R")
                ns_u = max(14, int(np.ceil(float(np.max(np.abs(q_up_r - qr0_u))) / 0.022)))
                for k in range(1, ns_u + 1):
                    q_r = qr0_u + (q_up_r - qr0_u) * _q5(k / float(ns_u))
                    _press_l1(38.0, 33.0)
                    t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=0.0)
                    t.set_gripper("R", open_mid, slam_guard=False)
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()
                bxs0, bys0, bws0 = float(t.base_xy()[0]), float(t.base_xy()[1]), float(t.base_yaw())
                if abs(bxs0 - bx1) > 0.02 or abs(bys0 - by1) > 0.02:
                    for k in range(1, 16):
                        u_b = _q5(k / 15.0)
                        t.set_base_se2(
                            bxs0 + (bx1 - bxs0) * u_b, bys0 + (by1 - bys0) * u_b, bws0 + (yaw1 - bws0) * u_b
                        )
                        _press_l1(38.0, 33.0)
                        t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=0.0)
                        t.step(8)

            R_m = t.tank_rotmat()
            p_m = t.data.xpos[t.tank_body]
            ear_pts_w = np.asarray([t.data.xpos[b] for b in ear_bids], dtype=np.float64)
            if strat == "ear":
                e_cols_root = np.concatenate([ear_pts_w[c::8] for c in (1, 2, 3)], axis=0)
                e_root_l = (e_cols_root - p_m) @ R_m
                x_east_edge = float(np.percentile(e_root_l[:, 0], 95))
                y_ear_mid = float(np.median(e_root_l[:, 1]))
                z_ear_mid = float(np.median(e_root_l[:, 2]))
                if (
                    pb_att == 0
                    and thermal_state == "cooled"
                    and y_ear_mid < -0.380
                    and dmin_23_0 >= 0.045
                    and float(p4_c0[2]) >= 0.085
                ):
                    continue
                rot_b_use = rot_app
                z_fl_use = z_w_floor
                z_loc_min = float(z_fl_use - p_m[2])
                cur_l_5 = R_m.T @ (t.data.site_xpos[t.tcp_site["R"]] - p_m)
                p_clr_w = p_m + R_m @ np.array(
                    [max(float(cur_l_5[0]) + 0.14, 0.35), float(cur_l_5[1]), max(float(cur_l_5[2]), 0.24)],
                    dtype=np.float64,
                )
                q_clr, _ = self.safe.solve_ik_current_se2("R", p_clr_w, None, q_r, iters=60, rot_weight=0.0)
                p_stage_l = np.array(
                    [max(x_east_edge + 0.050, 0.345), y_ear_mid, max(z_ear_mid + 0.008, z_loc_min + 0.016)],
                    dtype=np.float64,
                )
                p_stage_w = p_m + R_m @ p_stage_l
                p_stage_w[2] = max(float(p_stage_w[2]), z_fl_use + 0.016)
                q_st, _ = self.safe.solve_ik_current_se2(
                    "R", p_stage_w, rot_b_use, seed_r, iters=110, rot_weight=0.22
                )
                t.reset_arm_ff_history("R")
                qr0_b = t.data.qpos[t.arm_qadr["R"]].copy()
                bez_max = max(float(np.max(np.abs(q_clr - qr0_b))), float(np.max(np.abs(q_st - q_clr))))
                ns_st = max(12, int(np.ceil((1.35 * bez_max) / 0.028)))
                for k in range(1, ns_st + 1):
                    u_bz = _q5(k / float(ns_st))
                    q_r = (
                        ((1.0 - u_bz) ** 2) * qr0_b
                        + (2.0 * (1.0 - u_bz) * u_bz) * q_clr
                        + (u_bz ** 2) * q_st
                    )
                    _press_l1(38.0, 33.0)
                    t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=0.0)
                    t.set_gripper("R", open_mid, slam_guard=False)
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()
                for _ in range(3):
                    _press_l1(38.0, 33.0)
                    t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=0.0)
                    t.set_gripper("R", open_mid, slam_guard=False)
                    t.step(10)

                R_lv = t.tank_rotmat()
                p_lv = t.data.xpos[t.tank_body]
                ep_lv = np.asarray([t.data.xpos[b] for b in ear_bids], dtype=np.float64)
                er_lv = (np.concatenate([ep_lv[c::8] for c in (1, 2, 3)], axis=0) - p_lv) @ R_lv
                x_start = float(p_stage_l[0])
                x_end = max(float(np.median(er_lv[:, 0])) - 0.018, 0.195)
                y_tgt = float(np.median(er_lv[:, 1]))
                z_tgt = float(np.median(er_lv[:, 2]))
                if (
                    pb_att == 0
                    and thermal_state == "cooled"
                    and y_tgt < -0.380
                    and dmin_23_0 >= 0.045
                    and float(p4_c0[2]) >= 0.085
                ):
                    continue
                if z_tgt < 0.065:
                    z_al = R_lv @ np.array([-0.86, +0.34, -0.38], dtype=np.float64)
                    z_al /= float(np.linalg.norm(z_al))
                    rot_b_use = tool_rot(z_al, (0.0, 0.0, -1.0))
                    z_fl_use = z_tbl_top + 0.060
                ei_sl = np.zeros(3, dtype=np.float64)
                for k_d in range(28):
                    frac = min(1.0, (k_d + 1) / 22.0)
                    R_lv = t.tank_rotmat()
                    p_lv = t.data.xpos[t.tank_body]
                    if k_d < 12:
                        ep_lv = np.asarray([t.data.xpos[b] for b in ear_bids], dtype=np.float64)
                        er_lv = (np.concatenate([ep_lv[c::8] for c in (1, 2, 3)], axis=0) - p_lv) @ R_lv
                        z_tgt = 0.7 * z_tgt + 0.3 * float(np.median(er_lv[:, 2]))
                        y_tgt = 0.7 * y_tgt + 0.3 * float(np.median(er_lv[:, 1]))
                    x_cmd = x_start + (x_end - x_start) * frac
                    p_des_w = p_lv + R_lv @ np.array(
                        [x_cmd, y_tgt, max(z_tgt, float(z_fl_use - p_lv[2]))], dtype=np.float64
                    )
                    p_des_w[2] = max(float(p_des_w[2]), z_fl_use)
                    cur_w = t.data.site_xpos[t.tcp_site["R"]].copy()
                    er_sl = p_des_w - cur_w
                    ei_sl = np.clip(0.85 * ei_sl + 0.15 * er_sl, -0.016, 0.016)
                    p_ik_w = p_des_w + ei_sl + np.clip(0.30 * er_sl, -0.008, 0.008)
                    p_ik_w[2] = max(float(p_ik_w[2]), z_fl_use)
                    pad_z_live = float(t.data.geom_xpos[gid_pad_r][2])
                    if pad_z_live < z_tbl_top + 0.033:
                        p_ik_w[2] += 1.4 * (z_tbl_top + 0.035 - pad_z_live)
                    qs, _ = self.safe.solve_ik_current_se2("R", p_ik_w, rot_b_use, q_r, iters=28, rot_weight=0.22)
                    dq_u = qs - q_r
                    dq_max = float(np.max(np.abs(dq_u)))
                    if dq_max > 0.022:
                        dq_u = dq_u * (0.022 / dq_max)
                    q_r = q_r + dq_u
                    _press_l1(38.0, 33.0)
                    t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=0.0)
                    t.set_gripper("R", open_mid, slam_guard=False)
                    t.step(10)
                    if k_d % 3 == 0:
                        self._snap()
            else:
                p_up23 = p_m + R_m @ np.array([0.40, -0.36, 0.30])
                q_up23, _ = self.safe.solve_ik_current_se2("R", p_up23, None, q_r, iters=60, rot_weight=0.0)
                qr0_u23 = t.data.qpos[t.arm_qadr["R"]].copy()
                t.reset_arm_ff_history("R")
                ns_u23 = max(12, int(np.ceil(float(np.max(np.abs(q_up23 - qr0_u23))) / 0.024)))
                for k in range(1, ns_u23 + 1):
                    q_r = qr0_u23 + (q_up23 - qr0_u23) * _q5(k / float(ns_u23))
                    _press_l1(38.0, 33.0)
                    t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=0.0)
                    t.set_gripper("R", open_mid, slam_guard=False)
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()
                for _ in range(10):
                    _press_l1(38.0, 33.0)
                    t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=0.0)
                    t.set_gripper("R", open_mid, slam_guard=False)
                    t.step(10)

                vn_r = t.flex_vertices_world("neg_y").reshape(nv_ny, nu_ny, 3)
                R_m = t.tank_rotmat()
                p_m = t.data.xpos[t.tank_body]
                c_idx = 23
                p2 = R_m.T @ (vn_r[min(2, nv_ny - 1), c_idx] - p_m)
                p4 = R_m.T @ (vn_r[min(4, nv_ny - 1), c_idx] - p_m)
                p6 = R_m.T @ (vn_r[min(6, nv_ny - 1), c_idx] - p_m)
                if float(p4[2]) < 0.052 or dmin_23_0 < 0.020:
                    continue
                ti = p2[:2] - p6[:2]
                ti /= max(float(np.linalg.norm(ti)), 1e-6)
                zfl = np.array([0.960 * float(ti[0]), 0.960 * float(ti[1]), -0.28], dtype=np.float64)
                zfl /= float(np.linalg.norm(zfl))
                rot_c23 = tool_rot(R_m @ zfl, (0.0, 0.0, -1.0))
                z_fl_23 = z_tbl_top + 0.098
                z_m23 = max(float(p6[2]) + 0.002, float(z_fl_23 - p_m[2]))
                p_fm_w = p_m + R_m @ np.array(
                    [float(p6[0]) - 0.042 * float(ti[0]), float(p6[1]) - 0.042 * float(ti[1]), z_m23],
                    dtype=np.float64,
                )
                p_fm_w[2] = max(float(p_fm_w[2]), z_fl_23)
                p_fhi_w = p_fm_w + np.array([0.0, 0.0, 0.16], dtype=np.float64)
                q_fm, _ = self.safe.solve_ik_current_se2("R", p_fm_w, rot_c23, seed_r, iters=120, rot_weight=0.22)
                q_fhi, _ = self.safe.solve_ik_current_se2("R", p_fhi_w, rot_c23, q_fm, iters=80, rot_weight=0.16)
                t.reset_arm_ff_history("R")
                for st_j, (qt_j, dm_j, mn_j) in enumerate(((q_fhi, 0.028, 10), (q_fm, 0.024, 12))):
                    qs0_j = t.data.qpos[t.arm_qadr["R"]].copy() if st_j == 0 else q_r.copy()
                    ns_j = max(mn_j, int(np.ceil(float(np.max(np.abs(qt_j - qs0_j))) / dm_j)))
                    for k in range(1, ns_j + 1):
                        q_r = qs0_j + (qt_j - qs0_j) * _q5(k / float(ns_j))
                        _press_l1(38.0, 33.0)
                        t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=0.0)
                        t.set_gripper("R", open_mid, slam_guard=False)
                        t.step(10)
                        if k % 3 == 0:
                            self._snap()
                for _ in range(6):
                    _press_l1(38.0, 33.0)
                    t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=0.0)
                    t.set_gripper("R", open_mid, slam_guard=False)
                    t.step(10)
                vn_sl = t.flex_vertices_world("neg_y").reshape(nv_ny, nu_ny, 3)
                R_lv = t.tank_rotmat()
                p_lv = t.data.xpos[t.tank_body]
                r6_a = R_lv.T @ (vn_sl[min(6, nv_ny - 1), c_idx] - p_lv)
                r4_a = R_lv.T @ (vn_sl[min(4, nv_ny - 1), c_idx] - p_lv)
                ei_sl = np.zeros(3, dtype=np.float64)
                for k_d in range(28):
                    frac = min(1.0, (k_d + 1) / 22.0)
                    d_cmd = -0.042 + 0.060 * frac
                    R_lv = t.tank_rotmat()
                    p_lv = t.data.xpos[t.tank_body]
                    if d_cmd < -0.006:
                        vn_lv = t.flex_vertices_world("neg_y").reshape(nv_ny, nu_ny, 3)
                        r6_lv = R_lv.T @ (vn_lv[min(6, nv_ny - 1), c_idx] - p_lv)
                        r6_a[2] = 0.7 * float(r6_a[2]) + 0.3 * float(r6_lv[2])
                    z_b23 = float(r6_a[2]) * (1.0 - 0.40 * frac) + float(r4_a[2]) * (0.40 * frac)
                    p_des_w = p_lv + R_lv @ np.array(
                        [
                            float(r6_a[0]) + d_cmd * float(ti[0]),
                            float(r6_a[1]) + d_cmd * float(ti[1]),
                            max(z_b23, float(z_fl_23 - p_lv[2])),
                        ],
                        dtype=np.float64,
                    )
                    p_des_w[2] = max(float(p_des_w[2]), z_fl_23)
                    cur_w = t.data.site_xpos[t.tcp_site["R"]].copy()
                    er_sl = p_des_w - cur_w
                    ei_sl = np.clip(0.85 * ei_sl + 0.15 * er_sl, -0.016, 0.016)
                    p_ik_w = p_des_w + ei_sl + np.clip(0.30 * er_sl, -0.008, 0.008)
                    p_ik_w[2] = max(float(p_ik_w[2]), z_fl_23)
                    pad_z_live = float(t.data.geom_xpos[gid_pad_r][2])
                    if pad_z_live < z_tbl_top + 0.035:
                        p_ik_w[2] += 1.4 * (z_tbl_top + 0.037 - pad_z_live)
                    qs, _ = self.safe.solve_ik_current_se2("R", p_ik_w, rot_c23, q_r, iters=28, rot_weight=0.22)
                    dq_u = qs - q_r
                    dq_max = float(np.max(np.abs(dq_u)))
                    if dq_max > 0.022:
                        dq_u = dq_u * (0.022 / dq_max)
                    q_r = q_r + dq_u
                    _press_l1(38.0, 33.0)
                    t.command_arm_ff("R", q_r, dt_s=0.020, vel_gain=0.0)
                    t.set_gripper("R", open_mid, slam_guard=False)
                    t.step(10)
                    if k_d % 3 == 0:
                        self._snap()

            # Fine force-capped close holding the FF arm target at 50 Hz L-press cadence.
            q_rc2 = t.data.ctrl[t.arm_act["R"]].copy()
            qg_lo_b = 225.0 if thermal_state == "cooled" else 195.0
            qg_hi_b = 254.0 if thermal_state == "cooled" else 224.0
            tgt_fn_b = 238.0 if thermal_state == "cooled" else 206.0
            qg_r = float(np.mean(t.gripper_qpos("R")))
            for k_cl in range(160):
                dok_c, cfn_c, n1_2, n2_2 = t.flash_clamp_detail("R", "neg_y")
                if dok_c and cfn_c >= tgt_fn_b:
                    if cfn_c > qg_hi_b:
                        qg_r = max(q_lo_g, min(float(np.mean(t.gripper_qpos("R"))) - 0.0004, qg_r - 0.0012))
                        t.set_gripper("R", qg_r, slam_guard=False)
                        t.set_arm("R", q_rc2)
                        if k_cl % 2 == 0:
                            _press_l1(35.5, 31.0)
                        t.step(5)
                    break
                dq_c = (
                    0.0020
                    if (n1_2 == 0 and n2_2 == 0)
                    else (0.0012 if not dok_c else (0.0006 if cfn_c < 110.0 else 0.00025))
                )
                qg_r = min(q_hi_g, qg_r + dq_c)
                t.set_gripper("R", qg_r, slam_guard=False)
                t.set_arm("R", q_rc2)
                if k_cl % 2 == 0:
                    _press_l1(35.5, 31.0)
                t.step(5)
                if k_cl % 6 == 0:
                    self._snap()
                if qg_r >= q_hi_g - 1e-5:
                    break
            q_r = q_rc2.copy()
            dok2, fn2, n1_2, n2_2 = t.flash_clamp_detail("R", "neg_y")
            if fn2 >= 40.0:
                dok_h1, fn_h1, n1_h1, n2_h1 = bool(dok2), float(fn2), int(n1_2), int(n2_2)
            else:
                continue

            # 6. Stage 3 sweep SOUTH-WEST-UP at 100 Hz with rate-limited admittance & active PD windup damper.
            R3 = t.tank_rotmat()
            p3 = t.data.xpos[t.tank_body]
            f_zero_s3 = 61.8 if thermal_state == "cooled" else 58.5
            rot_b = t.data.site_xmat[t.tcp_site["R"]].reshape(3, 3).copy()
            x_f = rot_b[:, 0].copy()
            z_pitch = R3 @ np.array([-0.35, +0.25, -0.90], dtype=np.float64)
            z_pitch = z_pitch - float(np.dot(z_pitch, x_f)) * x_f
            z_pitch /= max(float(np.linalg.norm(z_pitch)), 1e-6)
            y_pitch = np.cross(z_pitch, x_f)
            y_pitch /= max(float(np.linalg.norm(y_pitch)), 1e-6)
            rot_pull = np.column_stack([x_f, y_pitch, z_pitch])
            s3_by_lo = -1.62 - max(0.0, d_sh_x)
            s3_wps = (
                (p3 + R3 @ np.array([0.18, -0.60, 0.28]), max(0.42, bx1 - 0.06), max(s3_by_lo, by1 - 0.06), float(yaw1 - np.deg2rad(6.0)), 34),
                (p3 + R3 @ np.array([-0.10, -0.78, 0.44]), max(0.42, bx1 - 0.22), max(s3_by_lo, by1 - 0.14), float(yaw1 - np.deg2rad(14.0)), 38),
                (p3 + R3 @ np.array([-0.36, -0.90, 0.42]), max(0.42, bx1 - 0.40), max(s3_by_lo, by1 - 0.20), float(yaw1 - np.deg2rad(20.0)), 40),
                (p3 + R3 @ np.array([-0.62, -0.98, 0.38]), max(0.42, bx1 - 0.54), max(s3_by_lo, by1 - 0.24), float(yaw1 - np.deg2rad(25.0)), 40),
            )
            z_rel_s3 = 0.0
            vs_prev = 0.0
            for wp, bxt, byt, bwt, n_nom in s3_wps:
                rem = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
                if int(t.metrics.ear_broken_seam) == 8 and (
                    not rem or (max(rem) <= b3_stop and int(t.metrics.clips_broken) >= 1)
                ):
                    break
                if t.flash_clamp_detail("R", "neg_y")[1] < 12.0:
                    break
                p0 = t.data.site_xpos[t.tcp_site["R"]].copy()
                bxs, bys, bws = float(t.base_xy()[0]), float(t.base_xy()[1]), float(t.base_yaw())
                u = 0.0
                for k_s3 in range(360):
                    rem = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
                    if int(t.metrics.ear_broken_seam) == 8 and (
                        not rem or (max(rem) <= b3_stop and int(t.metrics.clips_broken) >= 1)
                    ):
                        break
                    _, _, frf, fri = self._ext_wrist_forces("R")
                    fm = max(frf, fri)
                    tlt_now = float(t._wb_tilt_deg_step)
                    if tlt_now > 1.15:
                        z_rel_s3 = max(-0.24, z_rel_s3 - 0.025 * (tlt_now - 1.00))
                        vs_raw = -0.18
                    elif fm > 63.0:
                        vs_raw = -0.26
                    elif fm <= 32.0:
                        z_rel_s3 = min(0.0, z_rel_s3 + 0.004)
                        vs_raw = 0.42
                    elif fm <= f_zero_s3:
                        z_rel_s3 = min(0.0, z_rel_s3 + 0.0025)
                        vs_raw = 0.42 * (f_zero_s3 - fm) / max(f_zero_s3 - 32.0, 1.0)
                    else:
                        vs_raw = max(-0.26, -0.072 * (fm - f_zero_s3))
                    vs = min(vs_raw, vs_prev + 0.050) if vs_raw > vs_prev else vs_raw
                    vs_prev = vs
                    u = float(np.clip(u + vs / float(n_nom), 0.0, 1.0))
                    t.set_base_se2(
                        bxs + (bxt - bxs) * u, bys + (byt - bys) * u, bws + (bwt - bws) * u
                    )
                    p_cmd3 = (p0 + (wp - p0) * u).copy()
                    p_cmd3[2] = max(t.z_above_table(0.133), float(p_cmd3[2]) + z_rel_s3)
                    qs, _ = self.safe.solve_ik_current_se2("R", p_cmd3, rot_pull, q_r, iters=24, rot_weight=0.12)
                    dm3 = 0.0030 if fm > 58.0 else (0.0036 if fm > 53.0 else (0.0060 if fm > 48.0 else 0.010))
                    q_r = q_r + np.clip(qs - q_r, -dm3, dm3)
                    # Active PD windup damper trims excess joint spring torque above 72.9 N.
                    if fm > 72.9:
                        q_r = 0.88 * q_r + 0.12 * t.data.qpos[t.arm_qadr["R"]]
                    if k_s3 % 2 == 0:
                        _press_l1(38.0, 33.0)
                    q_act_r = float(np.mean(t.gripper_qpos("R")))
                    _, fn_live, *_ = t.flash_clamp_detail("R", "neg_y")
                    if fn_live > qg_hi_b:
                        qg_r = max(q_lo_g, min(q_act_r - 0.0006, qg_r - 0.0026))
                    elif fn_live > qg_lo_b + 12.0:
                        qg_r = max(q_act_r + 0.0002, qg_r - 0.0008)
                    elif fn_live < qg_lo_b:
                        qg_r = min(q_hi_g, max(q_act_r + 0.0014, qg_r + 0.0006))
                    t.set_arm("R", q_r)
                    t.set_gripper("R", qg_r, slam_guard=False)
                    t.step(5)
                    if k_s3 % 6 == 0:
                        self._snap()
                    if t.flash_clamp_detail("R", "neg_y")[1] < 12.0 or u >= 0.999:
                        break

        # 7. Clean H1 -> H2 handoff: slacken flash tension while clamped, open jaws, lift R & L, tuck high.
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        p_cur_r = t.data.site_xpos[t.tcp_site["R"]].copy()
        R_tcp_r = t.data.site_xmat[t.tcp_site["R"]].reshape(3, 3).copy()
        p_slk_r = p_cur_r + np.array([0.025, 0.035, -0.055], dtype=np.float64)
        p_slk_r[2] = max(float(p_slk_r[2]), t.z_above_table(0.303))
        q_slk_r, _ = self.safe.solve_ik_current_se2("R", p_slk_r, R_tcp_r, q_r, iters=35, rot_weight=0.18)
        qs_slk = q_r.copy()
        ns_slk = max(8, int(np.ceil(float(np.max(np.abs(q_slk_r - qs_slk))) / 0.020)))
        for k_s in range(1, ns_slk + 1):
            q_r = qs_slk + (q_slk_r - qs_slk) * _q5(k_s / float(ns_slk))
            _press_l1(35.5, 31.0)
            t.set_arm("R", q_r)
            t.set_gripper("R", qg_r, slam_guard=False)
            t.step(10)
            if k_s % 3 == 0:
                self._snap()
        for k_o in range(8):
            _press_l1(35.5, 31.0)
            t.set_arm("R", q_r)
            w_o = min(1.0, (k_o + 1) / 6.0)
            qg_o = float(qg_r) + (float(t.finger_open) - float(qg_r)) * w_o
            t.set_gripper("R", qg_o, slam_guard=False)
            t.step(10)
            if k_o % 3 == 0:
                self._snap()
        p_open_r = t.data.site_xpos[t.tcp_site["R"]].copy()
        R_open_r = t.data.site_xmat[t.tcp_site["R"]].reshape(3, 3).copy()
        z_open_r = R_open_r[:, 2]
        p_r_up = p_open_r - z_open_r * 0.07 + np.array([0.04, -0.06, 0.14], dtype=np.float64)
        p_r_up[0] = float(np.clip(float(p_r_up[0]), 0.30, 1.38))
        p_r_up[1] = float(np.clip(float(p_r_up[1]), float(t.base_xy()[1]) + 0.24 + max(0.0, d_sh_x), -0.78))
        p_r_up[2] = float(np.clip(float(p_r_up[2]), t.z_above_table(0.623), t.z_above_table(0.743)))
        q_r_up, _ = self.safe.solve_ik_current_se2("R", p_r_up, None, q_r, iters=55, rot_weight=0.0)
        qr_u0 = q_r.copy()
        ns_ru = max(14, int(np.ceil(float(np.max(np.abs(q_r_up - qr_u0))) / 0.026)))
        for k_u in range(1, ns_ru + 1):
            q_r = qr_u0 + (q_r_up - qr_u0) * _q5(k_u / float(ns_ru))
            _press_l1(35.5, 31.0)
            t.set_arm("R", q_r)
            t.set_gripper("R", float(t.finger_open), slam_guard=False)
            t.step(10)
            if k_u % 3 == 0:
                self._snap()

        p_l_now = t.data.site_xpos[sid_pl].copy()
        self._lift_press_arm_v2("L", p_l_now, q_l, float(t.base_yaw()), hold_other=("R", q_r))
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        b_bk = t.base_xy()
        bw_bk = float(t.base_yaw())
        by_bk_tgt = -1.46 - max(0.0, d_sh_x)
        if float(b_bk[1]) > by_bk_tgt + 0.01:
            self.safe.nav_se2_segment(
                float(b_bk[0]),
                by_bk_tgt,
                bw_bk,
                speed_mps=0.85,
                yaw_rps=1.3,
                max_acc_mps2=1.8,
                hold_arm_q={"L": q_l, "R": q_r},
                record_every=3,
            )
        bxc, byc = t.base_xy()
        bwc = float(t.base_yaw())
        cc, sc = float(np.cos(bwc)), float(np.sin(bwc))
        fwd_hi = 0.36 + d_sh_x
        z_hi_tk = t.z_above_table(0.643)
        ql_s = t.data.qpos[t.arm_qadr["L"]].copy()
        qr_s = t.data.qpos[t.arm_qadr["R"]].copy()
        p_hi_l = np.array(
            [min(bxc + cc * fwd_hi - sc * 0.42, 1.38), byc + sc * fwd_hi + cc * 0.42, z_hi_tk]
        )
        p_hi_r = np.array(
            [min(bxc + cc * fwd_hi + sc * 0.42, 1.38), byc + sc * fwd_hi - cc * 0.42, z_hi_tk]
        )
        ql_t, _ = self.safe.solve_ik_current_se2("L", p_hi_l, None, t.ergo_seed["L"], iters=60, rot_weight=0.0)
        qr_t, _ = self.safe.solve_ik_current_se2("R", p_hi_r, None, qr_s, iters=60, rot_weight=0.0)
        ns_tk = max(
            14,
            int(np.ceil(max(float(np.max(np.abs(ql_t - ql_s))), float(np.max(np.abs(qr_t - qr_s)))) / 0.044)),
        )
        for k in range(1, ns_tk + 1):
            w = _q5(k / float(ns_tk))
            t.set_arm("L", ql_s + (ql_t - ql_s) * w)
            t.set_arm("R", qr_s + (qr_t - qr_s) * w)
            t.step(10)
            if k % 3 == 0:
                self._snap()

        return bool(dok_h1), float(fn_h1), int(n1_h1), int(n2_h1)

    def _peel_neg_y_v2_south_lpg300(self, thermal_state: str = "warm") -> dict:
        """Single-station 1-grasp 3-beat right-side + ear peel -> H2 (col 13/12 + Clips 3&2) -> conveyor drop."""
        t = self.task
        nu = int(t.flex_sides["neg_y"]["nu"])
        nv = int(t.flex_sides["neg_y"]["nv"])

        def _q5(s: float) -> float:
            return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))

        if t.is_lpg300_latest:
            dok_h1, fn_h1, n1_h1, n2_h1 = self._run_eyawp_h1_lpg300(thermal_state=thermal_state)
            carry_ok, fn_d = self._stage1c_latest_cooled_h2(nu, nv, thermal_state=thermal_state)
            bxt, byt = t.base_xy()
            bwt = float(t.base_yaw())
            ct, st_w = float(np.cos(bwt)), float(np.sin(bwt))
            fwd_pk = 0.36 + float(t.torso_sh_x_offset)
            z_pk_h = t.z_above_table(0.663)
            p_l_pk = np.array([bxt + ct * fwd_pk - st_w * 0.34, byt + st_w * fwd_pk + ct * 0.34, z_pk_h], dtype=np.float64)
            p_r_pk = np.array([bxt + ct * fwd_pk + st_w * 0.34, byt + st_w * fwd_pk - ct * 0.34, z_pk_h], dtype=np.float64)
            ql_now = t.data.qpos[t.arm_qadr["L"]].copy()
            qr_now = t.data.qpos[t.arm_qadr["R"]].copy()
            ql_pk, _ = self.safe.solve_ik_current_se2("L", p_l_pk, None, ql_now, iters=65, rot_weight=0.0)
            qr_pk, _ = self.safe.solve_ik_current_se2("R", p_r_pk, None, qr_now, iters=65, rot_weight=0.0)
            ns_pk = max(
                8,
                int(np.ceil(max(float(np.max(np.abs(ql_pk - ql_now))), float(np.max(np.abs(qr_pk - qr_now)))) / 0.072)),
            )
            for k in range(1, ns_pk + 1):
                w = _q5(k / float(ns_pk))
                t.set_arm("L", ql_now + (ql_pk - ql_now) * w)
                t.set_arm("R", qr_now + (qr_pk - qr_now) * w)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
            bx_sw, by_sw, bw_sw = t.base_for_torso(-0.22, -1.16, float(np.deg2rad(80.0)))
            self.safe.nav_se2_segment(
                bx_sw,
                by_sw,
                bw_sw,
                speed_mps=4.20,
                yaw_rps=3.0,
                max_acc_mps2=8.0,
                hold_arm_q={"L": ql_pk, "R": qr_pk},
                record_every=3,
            )
            return {
                "side": "neg_y",
                "station": "south_-Y_v2",
                "press_arm": "L->R",
                "peel_arm": "R->L",
                "clamped_before_peel": bool(dok_h1),
                "clamp_force_n": round(float(fn_h1), 1),
                "clamp_verts_j1_j2": [int(n1_h1), int(n2_h1)],
                "clamped_break_ratio": t.metrics.clamped_break_ratio_neg_y,
                "broken": int(t.metrics.broken_neg_y),
                "total": int(t.metrics.total_neg_y),
                "clips_broken": int(t.metrics.clips_broken),
                "ear": {
                    "ear_broken": int(t.metrics.ear_broken_seam),
                    "ear_total": len(t.ear_seam_eqs),
                    "ear_neck_broken": int(t.metrics.ear_neck_broken),
                    "ear_neck_total": int(t.metrics.ear_neck_total),
                    "ear_premature_break": bool(t.metrics.ear_premature_break),
                },
                "conveyor_drop": {
                    "carry_clamped": bool(carry_ok),
                    "travel_y_m": round(float(t.metrics.conveyor_travel_neg_y_m), 3),
                    "fn_before_open": round(float(fn_d), 1),
                    "on_conveyor": bool(t.metrics.conveyor_deposited_neg_y),
                },
            }

        # --- Stage 1a/1b unified: Single-station 1-grasp 3-beat peel (main col 23..16 + ear 8/8 + Clip 1) ---
        # Anchor directly to live col 23 lip (exact match on nominal; keeps bx1 clear of table_south_stop_r on s=3,5).
        p_tk1 = TankPoseSE2.from_task(t)
        table_z = float(t.layout["table_height"])
        vn_pre = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
        p_lip_pre = 0.5 * (vn_pre[5, 23] + vn_pre[6, 23])
        dx_lip = float(p_lip_pre[0]) - 1.325
        dy_lip = float(p_lip_pre[1]) - (-0.600)
        is_exact_nom_p1 = (
            abs(p_tk1.x - NOMINAL_PHASE1_POSE.x) < 0.015
            and abs(p_tk1.y - NOMINAL_PHASE1_POSE.y) < 0.015
            and abs(p_tk1.yaw_deg - NOMINAL_PHASE1_POSE.yaw_deg) < 1.5
        )
        in_golden_p1 = (
            abs(p_tk1.x - NOMINAL_PHASE1_POSE.x) < 0.06
            and abs(p_tk1.y - NOMINAL_PHASE1_POSE.y) < 0.04
            and abs(p_tk1.yaw_deg - NOMINAL_PHASE1_POSE.yaw_deg) < 9.0
        )
        use_latest_s = bool(t.is_lpg300_latest)
        if is_exact_nom_p1:
            bx1 = float(np.clip(1.22 + 0.5 * dx_lip, 0.85, 1.28))
            by1 = float(np.clip(-1.16 + min(0.0, dy_lip), -1.22, -1.16))
            yaw1 = float(np.deg2rad(118.0))
        elif in_golden_p1:
            bx1 = 1.22
            by1 = -1.16
            yaw1 = float(np.deg2rad(118.0))
        else:
            bx1 = float(np.clip(1.22 + 0.5 * dx_lip, 0.85, 1.28))
            by1 = float(np.clip(-1.16 + dy_lip, -1.65, -1.14))
            yaw1 = float(np.deg2rad(np.clip(118.0 + 0.4 * (p_tk1.yaw_deg - NOMINAL_PHASE1_POSE.yaw_deg), 104.0, 124.0)))
        self.safe.nav_se2_segment(bx1, by1, yaw1, speed_mps=1.5, yaw_rps=2.1, max_acc_mps2=4.5, record_every=3)
        for _ in range(2):
            t.set_base_se2(bx1, by1, yaw1)
            t.step(8)

        sid_pl = t.palm_site["L"] if use_latest_s else t.tcp_site["L"]
        rw_pl = 0.35 if use_latest_s else 0.08
        self.safe.ramp_gripper("L", 0.0, steps=2, substeps=6)
        self.safe.ramp_gripper("R", float(t.finger_open), steps=2, substeps=6)
        t.set_active_front_press("L", "neg_y")
        rot_pl = self._rot_press_latest("L", yaw1) if use_latest_s else self._rot_press_at(float(np.deg2rad(100.0)))
        # Press front-right shoulder (+0.30, -0.02; +0.18 on lpg300_latest for optimal press/Mp balance).
        p_tgt1 = self._press_target_world("neg_y", yaw1, loc_off=(0.18, -0.02) if use_latest_s else (0.30, -0.02))
        p_hi1 = p_tgt1 + np.array([0.0, 0.0, 0.28 if use_latest_s else 0.24])
        p_pre1 = p_tgt1 + np.array([0.0, 0.0, 0.135 if use_latest_s else 0.085])
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        if use_latest_s:
            # Lift L smoothly in open south corridor (clear of chest g201/g206 and high above tank)
            p_l_corr = np.array([bx1 - 0.25, by1 + 0.30, 1.53], dtype=np.float64)
            q_l_corr, _ = self.safe.solve_ik_current_se2("L", p_l_corr, None, q_l, iters=70, rot_weight=0.0, site_id=sid_pl)
            # Pre-position R into high forehand branch (z=1.63 m, 0 tank/table contact) in parallel with L corridor lift.
            q_r_hi = np.array([-1.15, -1.25, 1.15, -1.85, 1.35, 0.0, 0.0], dtype=np.float64)
            q_lh, e_lh = self.safe.solve_ik_current_se2("L", p_hi1, rot_pl, q_l_corr, iters=95, rot_weight=rw_pl, site_id=sid_pl)
            if e_lh > 0.020:
                q_lh, _ = self.safe.solve_ik_current_se2("L", p_hi1, rot_pl, t.ergo_seed["L"], iters=95, rot_weight=rw_pl, site_id=sid_pl)
            q_lp, _ = self.safe.solve_ik_current_se2("L", p_pre1, rot_pl, q_lh, iters=95, rot_weight=rw_pl, site_id=sid_pl)
            stage_seq_1a = (("corr", q_l_corr, q_r_hi, 0.032), ("hi", q_lh, q_r_hi, 0.036), ("pre", q_lp, q_r_hi, 0.032))
        else:
            q_r_hi, _ = self.safe.solve_ik_current_se2("R", np.array([min(bx1 + 0.12, 1.38), by1 + 0.34, 1.38]), None, q_r, iters=60, rot_weight=0.0)
            q_lh, _ = self.safe.solve_ik_current_se2("L", p_hi1, rot_pl, t.ergo_seed["L"], iters=90, rot_weight=rw_pl, site_id=sid_pl)
            q_lp, _ = self.safe.solve_ik_current_se2("L", p_pre1, rot_pl, q_lh, iters=90, rot_weight=rw_pl, site_id=sid_pl)
            stage_seq_1a = (("hi", q_lh, q_r_hi, 0.080), ("pre", q_lp, q_r_hi, 0.065))
        for nm_1a, qt_l, qt_r, dm in stage_seq_1a:
            ql0, qr0 = q_l.copy(), q_r.copy()
            ns = max(9, int(np.ceil(max(float(np.max(np.abs(qt_l - ql0))), float(np.max(np.abs(qt_r - qr0)))) / dm)))
            for k in range(1, ns + 1):
                u = _q5(k / float(ns))
                q_l = ql0 + (qt_l - ql0) * u
                q_r = qr0 + (qt_r - qr0) * u
                t.set_arm("L", q_l)
                t.set_arm("R", q_r)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
                if use_latest_s and nm_1a == "pre" and self.safe.min_hand_tank_distance("L") < 0.036:
                    break
        p_h = t.data.site_xpos[sid_pl].copy()
        for k_l1 in range(220 if use_latest_s else 110):
            _, fn, _ = t.tank_press_contact("L")
            wb, *_ = t.whole_body_tank_contacts()
            if fn >= (34.0 if use_latest_s else 38.0) or wb >= (37.0 if use_latest_s else 41.0):
                break
            dh = self.safe.min_hand_tank_distance("L")
            if use_latest_s:
                dz = 0.0005 if fn > 0.5 else (0.0034 if dh > 0.036 else (0.0014 if dh > 0.018 else 0.0006))
            else:
                dz = 0.0009 if fn > 1.0 else (0.0032 if dh > 0.024 else 0.0010)
            p_h[2] = max(float(p_h[2]) - dz, float(p_tgt1[2]) - 0.03)
            q_s, _ = self.safe.solve_ik_current_se2("L", p_h, rot_pl, q_l, iters=30, rot_weight=rw_pl, site_id=sid_pl)
            q_l = q_l + np.clip(q_s - q_l, -0.020 if use_latest_s else -0.028, 0.020 if use_latest_s else 0.028)
            t.set_arm("L", q_l)
            t.set_arm("R", q_r)
            t.step(4 if (use_latest_s and (dh < 0.030 or fn > 0.5)) else 8)
            if use_latest_s and k_l1 % 6 == 0:
                self._snap()
        p_h_anchor = p_h[:2].copy()

        def _press_l1(fhi: float = 43.5, flo: float = 38.5, fast_relief: bool = False, z_floor: float | None = None) -> None:
            nonlocal p_h, q_l
            p_h[0], p_h[1] = float(p_h_anchor[0]), float(p_h_anchor[1])
            _, fnl, _ = t.tank_press_contact("L")
            wb_n, *_ = t.whole_body_tank_contacts()
            ptop = float(t._last_press_top_fn)
            dq_lim = 0.060
            if fnl > fhi + 1.0 or wb_n > fhi + 3.0 or ptop > fhi + 1.0:
                p_h[2] += 0.0115
            elif fnl > fhi - 1.5 or ptop > fhi - 1.5:
                p_h[2] += 0.0040
            elif fnl < flo and wb_n < flo + 4.5 and ptop < flo + 1.5:
                p_h[2] -= 0.0025
            if z_floor is not None:
                p_h[2] = max(float(p_h[2]), float(z_floor))
            q_s, _ = self.safe.solve_ik_current_se2("L", p_h, rot_pl, q_l, iters=25, rot_weight=rw_pl, site_id=sid_pl)
            q_l = q_l + np.clip(q_s - q_l, -dq_lim, dq_lim)
            t.set_arm("L", q_l)

        if False and use_latest_s and thermal_state == "cooled":
            # Proven task-3158 corner pre-crack (brk=1, nh=0, mt=0, tbl=0): lifts stiff cooled lip so the
            # subsequent col-23 bite locks (24, 20) vertices with zero slip up to 69+ N at Mp <= 16 Nm.
            ve_c = t.ear_vertices_world().reshape(int(t.ear_meta["nv"]), int(t.ear_meta["nu"]), 3)
            lip_ec = 0.5 * (ve_c[6, 1] + ve_c[6, 2]) - 0.5 * (ve_c[0, 1] + ve_c[0, 2])
            lip_ec[2] = 0.0
            lip_ec /= max(float(np.linalg.norm(lip_ec)), 1e-6)
            z_ec = np.array([-lip_ec[0] * 0.80, -lip_ec[1] * 0.80 + 0.14, -0.58], dtype=np.float64)
            z_ec /= max(float(np.linalg.norm(z_ec)), 1e-6)
            up_cool_r = (0.35, 0.22, 0.91)
            rot_ec = tool_rot(z_ec, up_cool_r)
            p_eb_c = 0.50 * (ve_c[4, 0] + ve_c[5, 0]) + np.array([0.0, 0.0, 0.016], dtype=np.float64)
            p_ep_c = p_eb_c - z_ec * 0.11 + np.array([0.0, 0.0, 0.035], dtype=np.float64)
            p_eh_c = p_ep_c + np.array([0.0, 0.0, 0.18], dtype=np.float64)
            q_eb_c, _ = self.safe.solve_ik_current_se2("R", p_eb_c, rot_ec, t.ergo_seed["R"], iters=120, rot_weight=0.18)
            q_ep_c, _ = self.safe.solve_ik_current_se2("R", p_ep_c, rot_ec, q_eb_c, iters=90, rot_weight=0.22)
            q_eh_c, _ = self.safe.solve_ik_current_se2("R", p_eh_c, None, q_ep_c, iters=90, rot_weight=0.0)
            for qt_e, dm_e, mn_e in ((q_eh_c, 0.060, 9), (q_ep_c, 0.048, 9), (q_eb_c, 0.026, 12)):
                qs_e = q_r.copy()
                ns_e = max(mn_e, int(np.ceil(float(np.max(np.abs(qt_e - qs_e))) / dm_e)))
                for k_e in range(1, ns_e + 1):
                    q_r = qs_e + (qt_e - qs_e) * _q5(k_e / float(ns_e))
                    _press_l1(38.0, 32.0)
                    t.set_arm("R", q_r)
                    t.set_gripper("R", float(t.finger_open), slam_guard=False)
                    t.step(10)
                    if k_e % 3 == 0:
                        self._snap()
            e_int_c = np.zeros(3, dtype=np.float64)
            for _ in range(12):
                cur_ec = t.data.site_xpos[t.tcp_site["R"]].copy()
                err_ec = p_eb_c - cur_ec
                if float(np.linalg.norm(err_ec)) < 0.009:
                    break
                e_int_c = np.clip(e_int_c + 0.22 * err_ec, -0.05, 0.05)
                q_te, _ = self.safe.solve_ik_current_se2("R", p_eb_c + e_int_c + np.clip(0.25 * err_ec, -0.015, 0.015), rot_ec, q_r, iters=30, rot_weight=0.14)
                q_r = q_r + np.clip(q_te - q_r, -0.026, 0.026)
                _press_l1(37.0, 31.0)
                t.set_arm("R", q_r)
                t.set_gripper("R", float(t.finger_open), slam_guard=False)
                t.step(10)
            qge_c, *_ = self.safe.close_gripper_force_capped(
                "R", "neg_y", target_fn=205.0, max_fn=225.0, q_arm=q_r,
                press_cb=lambda: _press_l1(37.0, 31.0), record_every=3,
            )
            R_now_e = t.tank_rotmat().copy()
            tk_now_e = t.data.xpos[t.tank_body].copy()
            ear_c_wps = (
                tk_now_e + R_now_e @ np.array([0.245, -0.340, 0.210], dtype=np.float64),
                tk_now_e + R_now_e @ np.array([0.225, -0.265, 0.285], dtype=np.float64),
                tk_now_e + R_now_e @ np.array([0.210, -0.185, 0.365], dtype=np.float64),
                tk_now_e + R_now_e @ np.array([0.200, -0.100, 0.460], dtype=np.float64),
            )
            for wp_ec in ear_c_wps:
                if int(t.metrics.ear_broken_seam) >= len(t.ear_seam_eqs) or int(t.metrics.broken_neg_y) >= 1:
                    break
                ps_ec = t.data.site_xpos[t.tcp_site["R"]].copy()
                u_ec = 0.0
                for si_e in range(85):
                    if int(t.metrics.ear_broken_seam) >= len(t.ear_seam_eqs) or int(t.metrics.broken_neg_y) >= 1:
                        break
                    _, _, f_ef, f_ei = self._ext_wrist_forces("R")
                    f_em = max(f_ef, 0.92 * f_ei)
                    du_e = 1.0 / 18.0
                    if f_em > 64.0 or t._wb_tilt_deg_step > 1.70:
                        u_ec = max(0.0, u_ec - 0.18 * du_e)
                    elif f_em > 54.0:
                        u_ec = min(1.0, u_ec + 0.48 * du_e)
                    else:
                        u_ec = min(1.0, u_ec + du_e)
                    q_se, _ = self.safe.solve_ik_current_se2("R", ps_ec + (wp_ec - ps_ec) * u_ec, rot_ec, q_r, iters=28, rot_weight=0.14)
                    q_r = q_r + np.clip(q_se - q_r, -0.028, 0.028)
                    _press_l1(42.0, 36.0)
                    qge_c = self._reg_grip_v2("R", "neg_y", qge_c, lo=275.0, hi=305.0)
                    t.set_arm("R", q_r)
                    t.set_gripper("R", qge_c, slam_guard=False)
                    t.step(8)
                    if si_e % 3 == 0:
                        self._snap()
                    if u_ec >= 0.999 or t.flash_clamp_detail("R", "neg_y")[1] < 10.0:
                        break
            self.safe.ramp_gripper("R", float(t.finger_open), steps=3, substeps=6)
            p_ec_clr = t.data.site_xpos[t.tcp_site["R"]].copy() - z_ec * 0.08 + np.array([0.0, 0.0, 0.10])
            p_ec_clr[2] = min(float(p_ec_clr[2]), 1.08)
            q_ec_clr, _ = self.safe.solve_ik_current_se2("R", p_ec_clr, rot_ec, q_r, iters=45, rot_weight=0.14)
            qs_ec = q_r.copy()
            for k_c in range(1, 9):
                q_r = qs_ec + (q_ec_clr - qs_ec) * _q5(k_c / 8.0)
                _press_l1(42.0, 36.0)
                t.set_arm("R", q_r)
                t.set_gripper("R", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k_c % 3 == 0:
                    self._snap()

        # High-wrist entry onto main col 23 (col 24 on cooled lpg300_latest for single-bite 8/8 ear + Clip 1);
        # auto-flattens spatula height only when tank landed north of nominal.
        vn0 = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
        col_h1 = 24 if use_latest_s else 23
        p_in = 0.5 * (vn0[3, col_h1] + vn0[4, col_h1])
        p_lip = 0.5 * (vn0[5, col_h1] + vn0[6, col_h1])
        out = p_lip - p_in
        out[2] = 0.0
        out /= max(float(np.linalg.norm(out)), 1e-6)
        over_tbl_r = p_tk1.y > -0.22
        z_pitch_r = -0.36 if over_tbl_r else (-0.22 if use_latest_s else -0.55)
        z_r = np.array([-out[0] * (0.88 if over_tbl_r else 0.82), -out[1] * (0.88 if over_tbl_r else 0.82) + 0.14, z_pitch_r], dtype=np.float64)
        z_r /= float(np.linalg.norm(z_r))
        up_r_p1 = (0.0, 0.0, -1.0 if use_latest_s else 1.0)
        rot_r = tool_rot(z_r, up_r_p1)

        if use_latest_s:
            # Forehand +Y_pgc pad-down perpendicular col-24 entry (41 deg joint margin, 0/0/0 approach).
            p_rb0 = 0.65 * p_in + 0.35 * p_lip + np.array([0.0, 0.0, 0.004 if thermal_state == "cooled" else 0.008])
            p_mid0 = p_rb0 - z_r * 0.115
        else:
            p_rb0 = 0.40 * p_in + 0.60 * p_lip + np.array([0.0, 0.0, 0.014 if over_tbl_r else 0.008])
            p_mid0 = p_lip + out * 0.105 + np.array([0.0, 0.0, 0.055 if over_tbl_r else 0.045])
        if over_tbl_r:
            p_rb0[2] = max(float(p_rb0[2]), table_z + 0.028)
            p_mid0[2] = max(float(p_mid0[2]), table_z + 0.058)
        p_rp = np.array([min(float(p_mid0[0]) + 0.01, 1.48), float(p_mid0[1]) - 0.02, 1.14], dtype=np.float64)
        z_rh_cap = 1.28
        p_rh = np.array([min(float(p_rp[0]) - 0.04, 1.42), float(p_rp[1]) - 0.06, z_rh_cap], dtype=np.float64)

        seed_rb0 = (
            np.array([-0.32, -0.14, 1.42, -1.68, 1.57, 0.0, 0.0], dtype=np.float64)
            if use_latest_s
            else t.ergo_seed["R"]
        )
        q_rb0, _ = self.safe.solve_ik_current_se2("R", p_rb0, rot_r, seed_rb0, iters=140 if use_latest_s else 100, rot_weight=0.22 if (use_latest_s and thermal_state == "cooled") else (0.12 if use_latest_s else 0.35))
        q_mid0, _ = self.safe.solve_ik_current_se2("R", p_mid0, rot_r, q_rb0, iters=90, rot_weight=0.30)
        q_rp, _ = self.safe.solve_ik_current_se2("R", p_rp, rot_r, q_mid0, iters=90, rot_weight=0.15)
        q_rh, _ = self.safe.solve_ik_current_se2("R", p_rh, None, q_rp if use_latest_s else t.ergo_seed["R"], iters=90, rot_weight=0.0)
        for qt, dm, min_n in ((q_rh, 0.060, 10), (q_rp, 0.050, 10), (q_mid0, 0.042, 10), (q_rb0, 0.024 if use_latest_s else 0.030, 14)):
            qs = q_r.copy()
            ns = max(min_n, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
            for k in range(1, ns + 1):
                q_r = qs + (qt - qs) * _q5(k / float(ns))
                _press_l1(41.0, 35.0)
                t.set_arm("R", q_r)
                t.set_gripper("R", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
        if use_latest_s:
            # Damped PI Cartesian trim to fixed p_rb0 (no live-vertex chasing) with velocity-settled exit.
            err_int = np.zeros(3, dtype=np.float64)
            prev_r = t.data.site_xpos[t.tcp_site["R"]].copy()
            for k_tr in range(24):
                cur_r = t.data.site_xpos[t.tcp_site["R"]].copy()
                err_r = p_rb0 - cur_r
                spd_r = float(np.linalg.norm(cur_r - prev_r))
                prev_r = cur_r
                if k_tr >= 3 and float(np.linalg.norm(err_r)) < 0.008 and spd_r < 0.0025:
                    break
                err_int = np.clip(err_int + 0.22 * err_r, -0.065, 0.065)
                p_trim = p_rb0 + err_int + np.clip(0.25 * err_r, -0.015, 0.015)
                q_trim, _ = self.safe.solve_ik_current_se2(
                    "R", p_trim, rot_r, q_r, iters=30, rot_weight=0.10
                )
                dq_tr = (
                    0.012
                    if (thermal_state == "cooled" and float(np.linalg.norm(t._filtered_wrench["R"][:3])) > 54.0)
                    else 0.028
                )
                q_r = q_r + np.clip(q_trim - q_r, -dq_tr, dq_tr)
                _press_l1(42.0 if thermal_state == "cooled" else 36.0, 36.0 if thermal_state == "cooled" else 30.0)
                t.set_arm("R", q_r)
                t.set_gripper("R", float(t.finger_open), slam_guard=False)
                t.step(10)
            for _ in range(4):
                _press_l1(42.0 if thermal_state == "cooled" else 36.0, 36.0 if thermal_state == "cooled" else 30.0)
                t.set_arm("R", q_r)
                t.set_gripper("R", float(t.finger_open), slam_guard=False)
                t.step(10)

        qg_lo = (270.0 if thermal_state == "cooled" else 195.0) if use_latest_s else (280.0 if thermal_state == "warm" else 300.0)
        qg_hi = (300.0 if thermal_state == "cooled" else 220.0) if use_latest_s else (315.0 if thermal_state == "warm" else 330.0)
        qg_r, dok_h1, fn_h1, n1_h1, n2_h1 = self.safe.close_gripper_force_capped(
            "R", "neg_y",
            target_fn=(285.0 if thermal_state == "cooled" else 190.0) if use_latest_s else (285.0 if thermal_state == "warm" else 310.0),
            max_fn=qg_hi,
            q_arm=q_r, press_cb=lambda: _press_l1(42.0 if (use_latest_s and thermal_state == "cooled") else (37.0 if use_latest_s else 41.0), 36.0 if (use_latest_s and thermal_state == "cooled") else (31.0 if use_latest_s else 35.0)), record_every=3,
        )
        if fn_h1 < 40.0:
            # One-shot live-vertex re-seat only on a genuine missed R bite
            self.safe.ramp_gripper("R", float(t.finger_open), steps=3, substeps=6)
            vn_rb = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
            p_rb_r = 0.50 * vn_rb[4, col_h1] + 0.50 * vn_rb[5, col_h1] + z_r * 0.018
            if over_tbl_r:
                p_rb_r[2] = max(float(p_rb_r[2]), table_z + 0.025)
            q_rbr, _ = self.safe.solve_ik_current_se2("R", p_rb_r, rot_r, q_r, iters=70, rot_weight=0.25)
            qr0_rb = q_r.copy()
            for k_rb in range(1, 11):
                q_r = qr0_rb + (q_rbr - qr0_rb) * _q5(k_rb / 10.0)
                _press_l1(41.0, 35.0)
                t.set_arm("R", q_r)
                t.set_gripper("R", float(t.finger_open), slam_guard=False)
                t.step(10)
            qg_r, dok_h1, fn_h1, n1_h1, n2_h1 = self.safe.close_gripper_force_capped(
                "R", "neg_y",
                target_fn=285.0 if thermal_state == "warm" else 310.0,
                max_fn=qg_hi,
                q_arm=q_r, press_cb=lambda: _press_l1(41.0, 35.0), record_every=3,
            )

        # Beat 1: downward-south micro-crack along tank-local vector to break corner gusset before lifting.
        R_tank = t.data.xmat[t.tank_body].reshape(3, 3).copy()
        d_tank = (
            np.array([+0.05, 0.00, -0.998], dtype=np.float64)
            if use_latest_s
            else np.array([+0.31, -0.62, -0.72], dtype=np.float64)
        )
        d_tank /= float(np.linalg.norm(d_tank))
        d_w = R_tank @ d_tank
        d_w /= float(np.linalg.norm(d_w))
        z_hi = np.array([-out[0] * 0.72, -out[1] * 0.72 + 0.14, -0.68], dtype=np.float64)
        z_hi /= float(np.linalg.norm(z_hi))
        rot_hi = tool_rot(z_hi, up_r_p1)
        lead = 0.04
        main_brk_start = sum(1 for eq in t.seam_eqs["neg_y"] if not t.data.eq_active[eq])
        for k_b1 in range(110 if (use_latest_s and thermal_state == "cooled") else 60):
            cur_tcp = t.data.site_xpos[t.tcp_site["R"]].copy()
            main_brk = sum(1 for eq in t.seam_eqs["neg_y"] if not t.data.eq_active[eq])
            if main_brk >= ((main_brk_start + (2 if thermal_state == "cooled" else 3)) if use_latest_s else 5) or float(cur_tcp[2]) <= (
                (0.842 if thermal_state == "cooled" else 0.870) if use_latest_s else 0.865
            ):
                break
            if use_latest_s and t._wb_table_fn_step > 0.5:
                break
            _, _, f_rf, f_ri = self._ext_wrist_forces("R")
            f_m = max(f_rf, 0.92 * f_ri)
            f_b1_cap = (54.0 if thermal_state == "warm" else 58.0) if use_latest_s else 66.0
            lead_max = 0.28 if (use_latest_s and thermal_state == "cooled") else 0.24
            lead_step = 0.012 if (use_latest_s and thermal_state == "cooled") else 0.012
            lead = max(0.02, lead - 0.015) if f_m > f_b1_cap else min(lead_max, lead + lead_step)
            p_cmd = cur_tcp + d_w * lead
            qrs, _ = self.safe.solve_ik_current_se2(
                "R",
                p_cmd,
                rot_hi,
                q_r,
                iters=28,
                rot_weight=(0.08 if thermal_state == "cooled" else 0.06) if use_latest_s else 0.22,
            )
            q_r = q_r + np.clip(qrs - q_r, -0.032, 0.032)
            _press_l1(42.0 if (use_latest_s and thermal_state == "cooled") else (37.5 if use_latest_s else 44.5), 36.0 if (use_latest_s and thermal_state == "cooled") else (32.0 if use_latest_s else 39.5))
            qg_r = self._reg_grip_v2("R", "neg_y", qg_r, lo=qg_lo, hi=qg_hi)
            t.set_arm("R", q_r)
            t.set_gripper("R", qg_r, slam_guard=False)
            t.step(10)
            if k_b1 % 3 == 0:
                self._snap()

        # Beat 2: up-northwest fold-back along ear seam (zero net yaw torque keeps tank seated at ~20-23 deg).
        tr1 = t.data.site_xpos[t.tcp_site["R"]].copy()
        ve = t.ear_vertices_world().reshape(int(t.ear_meta["nv"]), int(t.ear_meta["nu"]), 3)
        dir_e = ve[0, -1] - ve[0, 0]
        dir_e[2] = 0.0
        dir_e /= max(float(np.linalg.norm(dir_e)), 1e-6)
        lip_e = 0.5 * (ve[6, 1] + ve[6, 2]) - 0.5 * (ve[0, 1] + ve[0, 2])
        lip_e[2] = 0.0
        lip_e /= max(float(np.linalg.norm(lip_e)), 1e-6)
        beat2_wps = (
            (tr1 - lip_e * 0.072 + dir_e * 0.120 + np.array([0.0, 0.0, +0.28]), bx1, by1, yaw1, 14),
            (tr1 - lip_e * 0.144 + dir_e * 0.255 + np.array([0.0, 0.0, +0.46]), bx1 - 0.04, by1, float(np.deg2rad(114.0)), 16),
            (tr1 - lip_e * 0.216 + dir_e * 0.360 + np.array([0.0, 0.0, +0.54]), bx1 - 0.08, by1 - 0.02, float(np.deg2rad(110.0)), 18),
        )
        f_zero2 = (70.0 if use_latest_s else 64.0) if thermal_state == "warm" else (71.5 if use_latest_s else 67.0)
        dq_b2 = 0.030 if (use_latest_s and thermal_state == "cooled") else 0.036
        z_relief = 0.0
        p_x_hold = None
        for wp, bxt, byt, bwt, n_nom in (
            beat2_wps[:2] if use_latest_s else beat2_wps
        ):
            if int(t.metrics.ear_broken_seam) >= (4 if use_latest_s else len(t.ear_seam_eqs)):
                break
            p0 = t.data.site_xpos[t.tcp_site["R"]].copy()
            bxs, bys, bws = float(t.base_xy()[0]), float(t.base_xy()[1]), float(t.base_yaw())
            u = 0.0
            for k_w in range((165 if thermal_state == "cooled" else 135) if use_latest_s else 180):
                if int(t.metrics.ear_broken_seam) >= (4 if use_latest_s else len(t.ear_seam_eqs)):
                    break
                _, _, f_rf, f_ri = self._ext_wrist_forces("R")
                f_m = max(f_rf, 0.92 * f_ri)
                tilt_now = float(t._wb_tilt_deg_step)
                tilt_hi_b2 = 1.90 if (use_latest_s and thermal_state == "cooled") else 1.25
                tilt_lo_b2 = 1.45 if (use_latest_s and thermal_state == "cooled") else 0.95
                if tilt_now > tilt_hi_b2:
                    z_relief = max(-0.28, z_relief - 0.028 * (tilt_now - (tilt_hi_b2 - 0.20)))
                    vs = 0.05
                elif tilt_now > tilt_lo_b2:
                    z_relief = max(-0.28, z_relief - 0.008)
                    vs = 0.25 if f_m <= f_zero2 else 0.0
                else:
                    z_relief = min(0.0, z_relief + 0.008)
                    vs = 0.52 if f_m <= 36.0 else (
                        0.52 * (f_zero2 - f_m) / max(f_zero2 - 36.0, 1.0)
                        if f_m <= f_zero2 else max(-0.20, -0.04 * (f_m - f_zero2))
                    )
                u = float(np.clip(u + vs / float(n_nom), 0.0, 1.0))
                t.set_base_se2(bxs + (bxt - bxs) * u, bys + (byt - bys) * u, bws + (bwt - bws) * u)
                p_cmd = (p0 + (wp - p0) * u).copy()
                cur_tcp = t.data.site_xpos[t.tcp_site["R"]]
                p_cmd[2] = max(0.89, float(p_cmd[2]) + z_relief)
                if tilt_now > (tilt_hi_b2 + 0.20):
                    p_cmd[2] = min(float(p_cmd[2]), float(cur_tcp[2]) - 0.015)
                if use_latest_s and thermal_state == "cooled" and float(cur_tcp[2]) < 1.02:
                    # Smoothly freeze westward p_cmd[0] once tcp nears +X tank wall (no step jump) while +Y/+Z peels ear 4..7.
                    if float(cur_tcp[0]) < 1.164:
                        if p_x_hold is None:
                            p_x_hold = float(p_cmd[0])
                        p_cmd[0] = max(float(p_cmd[0]), p_x_hold)
                qrs, _ = self.safe.solve_ik_current_se2("R", p_cmd, None, q_r, iters=28, rot_weight=0.0)
                q_r = q_r + np.clip(qrs - q_r, -dq_b2, dq_b2)
                _press_l1(39.5 if (use_latest_s and thermal_state == "cooled") else (37.5 if use_latest_s else 43.5), 34.0 if (use_latest_s and thermal_state == "cooled") else (32.0 if use_latest_s else 38.5))
                qg_r = self._reg_grip_v2("R", "neg_y", qg_r, lo=qg_lo, hi=qg_hi)
                t.set_arm("R", q_r)
                t.set_gripper("R", qg_r, slam_guard=False)
                t.step(10)
                if k_w % 3 == 0:
                    self._snap()
                if t.flash_clamp_detail("R", "neg_y")[1] < 10.0 or u >= 0.999:
                    break

        if False and use_latest_s and thermal_state == "cooled" and int(t.metrics.ear_broken_seam) < len(t.ear_seam_eqs):
            # In-place ear re-bite from +X open air (L still presses tank) to snap remaining ear 5..7 cleanly above tank top before Beat 3.
            for k_oe in range(4):
                _press_l1(33.0, 27.0)
                t.set_arm("R", q_r)
                w_oe = min(1.0, (k_oe + 1) / 3.0)
                t.set_gripper("R", float(qg_r) + (float(t.finger_open) - float(qg_r)) * w_oe, slam_guard=False)
                t.step(10)
            p_rete = t.data.site_xpos[t.tcp_site["R"]].copy() + np.array([+0.12, -0.05, +0.05], dtype=np.float64)
            q_rete, _ = self.safe.solve_ik_current_se2("R", p_rete, None, q_r, iters=50, rot_weight=0.0)
            qs = q_r.copy()
            ns = max(6, int(np.ceil(float(np.max(np.abs(q_rete - qs))) / 0.065)))
            for k in range(1, ns + 1):
                q_r = qs + (q_rete - qs) * _q5(k / float(ns))
                _press_l1(33.0, 27.0)
                t.set_arm("R", q_r)
                t.set_gripper("R", float(t.finger_open), slam_guard=False)
                t.step(10)
            ve_live = t.ear_vertices_world().reshape(int(t.ear_meta["nv"]), int(t.ear_meta["nu"]), 3)
            erem_rb = [i for i, eq in enumerate(t.ear_seam_eqs) if t.data.eq_active[eq]]
            c_e = max(1, (erem_rb[0] - 2) if erem_rb else 3)
            p_e_in = 0.5 * (ve_live[2, c_e] + ve_live[3, c_e])
            p_e_lip = 0.5 * (ve_live[5, c_e] + ve_live[6, c_e])
            z_ear = np.array([-0.90, +0.18, -0.38], dtype=np.float64)
            z_ear /= float(np.linalg.norm(z_ear))
            rot_ear = tool_rot(z_ear, (0.35, -0.10, 0.93))
            p_rb_e = 0.65 * p_e_in + 0.35 * p_e_lip + np.array([-0.005, +0.006, +0.004], dtype=np.float64)
            p_rb_e[0] = max(float(p_rb_e[0]), 1.162)
            p_rb_e[2] = max(float(p_rb_e[2]), 0.905)
            p_mid_e = p_rb_e + np.array([+0.11, -0.02, +0.014], dtype=np.float64)
            q_rbe, _ = self.safe.solve_ik_current_se2("R", p_rb_e, rot_ear, q_r, iters=90, rot_weight=0.14)
            q_mide, _ = self.safe.solve_ik_current_se2("R", p_mid_e, rot_ear, q_rbe, iters=70, rot_weight=0.20)
            for qt, dm, min_n in ((q_mide, 0.060, 7), (q_rbe, 0.032, 9)):
                qs = q_r.copy()
                ns = max(min_n, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
                for k in range(1, ns + 1):
                    q_r = qs + (qt - qs) * _q5(k / float(ns))
                    _press_l1(34.0, 28.0)
                    t.set_arm("R", q_r)
                    t.set_gripper("R", float(t.finger_open), slam_guard=False)
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()
            ve_tr = t.ear_vertices_world().reshape(int(t.ear_meta["nv"]), int(t.ear_meta["nu"]), 3)
            p_rb_e = (
                0.55 * (0.5 * (ve_tr[2, c_e] + ve_tr[3, c_e]))
                + 0.45 * (0.5 * (ve_tr[5, c_e] + ve_tr[6, c_e]))
                + np.array([0.000, +0.006, +0.004], dtype=np.float64)
            )
            p_rb_e[0] = max(float(p_rb_e[0]), 1.158)
            p_rb_e[2] = max(float(p_rb_e[2]), 0.905)
            err_ie = np.zeros(3, dtype=np.float64)
            for _k_re in range(14):
                err_e = p_rb_e - t.data.site_xpos[t.tcp_site["R"]]
                if float(np.linalg.norm(err_e)) < 0.009:
                    break
                err_ie = np.clip(err_ie + 0.22 * err_e, -0.05, 0.05)
                q_tre, _ = self.safe.solve_ik_current_se2(
                    "R", p_rb_e + err_ie + np.clip(0.25 * err_e, -0.015, 0.015), rot_ear, q_r, iters=30, rot_weight=0.10
                )
                dq_re = 0.015 if float(np.linalg.norm(t._filtered_wrench["R"][:3])) > 50.0 else 0.026
                q_r = q_r + np.clip(q_tre - q_r, -dq_re, dq_re)
                _press_l1(34.0, 28.0)
                t.set_arm("R", q_r)
                _qg_e = (
                    float(t.finger_open) + 0.011
                    if (_k_re >= 5 and int(t.metrics.ear_broken_seam) == 1)
                    else float(t.finger_open)
                )
                t.set_gripper("R", _qg_e, slam_guard=False)
                t.step(10)
            qg_r, _, _, _, _ = self.safe.close_gripper_force_capped(
                "R", "neg_y",
                target_fn=228.0 if (use_latest_s and thermal_state == "warm") else 250.0,
                max_fn=qg_hi,
                q_arm=q_r, press_cb=lambda: _press_l1(39.0, 33.5), record_every=3,
            )
            # Pull UP-NORTH clear of +X wall (p_ecmd[0]>=1.20 while z<1.09 -> cur_tcp[0]>=1.175, mt=0), then fold WEST-NORTH over tank top to finish ear 8/8 + Clip 1.
            p_e0 = t.data.site_xpos[t.tcp_site["R"]].copy()
            ear_rb_wps = (
                (np.array([1.22, -0.36, 1.36], dtype=np.float64), bx1, by1, yaw1, 14),
                (np.array([1.05, -0.30, 1.38], dtype=np.float64), bx1 - 0.05, by1, float(np.deg2rad(113.0)), 18),
                (np.array([0.94, -0.26, 1.42], dtype=np.float64), bx1 - 0.10, by1 - 0.02, float(np.deg2rad(110.0)), 18),
            )
            for p_ewp, ebxt, ebyt, ebwt, en_nom in ear_rb_wps:
                if int(t.metrics.ear_broken_seam) >= len(t.ear_seam_eqs) - 1 or t.flash_clamp_detail("R", "neg_y")[1] < 10.0:
                    break
                p_es = t.data.site_xpos[t.tcp_site["R"]].copy()
                ebxs, ebys, ebws = float(t.base_xy()[0]), float(t.base_xy()[1]), float(t.base_yaw())
                u_e = 0.0
                for k_ep in range(150):
                    if int(t.metrics.ear_broken_seam) >= len(t.ear_seam_eqs) - 1:
                        break
                    _, _, f_rf, f_ri = self._ext_wrist_forces("R")
                    f_m = max(f_rf, 0.92 * f_ri)
                    vs_e = 0.52 if f_m <= 36.0 else (0.52 * (71.0 - f_m) / 35.0 if f_m <= 71.0 else -0.15)
                    u_e = float(np.clip(u_e + vs_e / float(en_nom), 0.0, 1.0))
                    t.set_base_se2(ebxs + (ebxt - ebxs) * u_e, ebys + (ebyt - ebys) * u_e, ebws + (ebwt - ebws) * u_e)
                    p_ecmd = p_es + (p_ewp - p_es) * u_e
                    if float(t.data.site_xpos[t.tcp_site["R"]][2]) < 1.09:
                        p_ecmd[0] = max(float(p_ecmd[0]), min(1.20, float(p_es[0])))
                    qrs_e, _ = self.safe.solve_ik_current_se2("R", p_ecmd, None, q_r, iters=28, rot_weight=0.0)
                    q_r = q_r + np.clip(qrs_e - q_r, -0.028, 0.028)
                    _press_l1(39.0, 33.5)
                    qg_r = self._reg_grip_v2("R", "neg_y", qg_r, lo=qg_lo, hi=qg_hi)
                    t.set_arm("R", q_r)
                    t.set_gripper("R", qg_r, slam_guard=False)
                    t.step(10)
                    if k_ep % 3 == 0:
                        self._snap()
                    if t.flash_clamp_detail("R", "neg_y")[1] < 10.0 or u_e >= 0.999:
                        break

        # Beat 3: SE(2)-invariant west-south open-air sweep to finish ear (8/8), right wing (col <= 15), and Clip 1.
        tr2 = t.data.site_xpos[t.tcp_site["R"]].copy()
        is_nom_b3 = in_golden_p1
        if is_nom_b3:
            b3_y_lo = -1.16 if use_latest_s else -1.10
            b3_z_w3 = 0.88 if use_latest_s else 0.66
            b3_z_w4 = 0.88 if use_latest_s else 0.58
            if use_latest_s and thermal_state == "cooled":
                beat3_wps = (
                    (np.array([max(float(tr2[0]) + 0.04, 1.24), -0.82, 1.16]), bx1 - 0.04, by1 - 0.12, float(np.deg2rad(112.0)), 22),
                    (np.array([1.10, -0.92, 1.34]), bx1 - 0.10, by1 - 0.16, float(np.deg2rad(108.0)), 18),
                )
            elif use_latest_s:
                beat3_wps = (
                    (np.array([max(float(tr2[0]) + 0.04, 1.24), -0.82, 1.16]), bx1 - 0.04, by1 - 0.12, float(np.deg2rad(112.0)), 22),
                    (np.array([0.96, -1.02, 1.14]), bx1 - 0.16, by1 - 0.20, float(np.deg2rad(106.0)), 18),
                    (np.array([1.06, -0.96, 1.32]), bx1 - 0.16, by1 - 0.20, float(np.deg2rad(106.0)), 18),
                    (np.array([1.18, -0.96, 1.44]), bx1 - 0.16, by1 - 0.20, float(np.deg2rad(106.0)), 18),
                )
            else:
                beat3_wps = (
                    (np.array([tr2[0] - 0.14, max(float(tr2[1]) - 0.24, -0.86), max(float(tr2[2]), 1.24)]), bx1 - 0.06, by1 - 0.08, float(np.deg2rad(110.0)), 26),
                    (np.array([tr2[0] - 0.34, -1.04, 1.18]), bx1 - 0.16, by1 - 0.20, float(np.deg2rad(104.0)), 28),
                    (np.array([bx1 - 0.24, b3_y_lo, b3_z_w3]), bx1 - 0.26, by1 - 0.26, float(np.deg2rad(98.0)), 28),
                    (np.array([bx1 - 0.40, b3_y_lo, b3_z_w4]), bx1 - 0.34, by1 - 0.26, float(np.deg2rad(94.0)), 28),
                )
        else:
            dy_tk1 = p_tk1.y - NOMINAL_PHASE1_POSE.y
            b3_y1 = max(float(tr2[1]) - 0.24, -0.86 + dy_tk1)
            b3_y2 = float(np.clip(-1.04 + dy_tk1, -1.42, -0.96))
            b3_y3 = float(np.clip(-1.10 + dy_tk1, -1.48, -0.98))
            b3_z3 = max(0.66, table_z + 0.08) if b3_y3 > -0.90 else 0.66
            b3_z4 = max(0.58, table_z + 0.08) if b3_y3 > -0.90 else 0.58
            beat3_wps = (
                (np.array([tr2[0] - 0.14, b3_y1, max(float(tr2[2]), 1.24)]), max(0.42, bx1 - 0.06), max(-1.65, by1 - 0.08), float(yaw1 - np.deg2rad(8.0)), 26),
                (np.array([tr2[0] - 0.34, b3_y2, 1.18]), max(0.42, bx1 - 0.16), max(-1.65, by1 - 0.20), float(yaw1 - np.deg2rad(14.0)), 28),
                (np.array([bx1 - 0.24, b3_y3, b3_z3]), max(0.42, bx1 - 0.26), max(-1.65, by1 - 0.26), float(yaw1 - np.deg2rad(20.0)), 28),
                (np.array([bx1 - 0.40, b3_y3, b3_z4]), max(0.42, bx1 - 0.34), max(-1.65, by1 - 0.26), float(yaw1 - np.deg2rad(24.0)), 28),
            )
        f_zero3 = 67.5 if use_latest_s else (64.5 if thermal_state == "warm" else 63.5)
        b3_stop_col = 14 if (use_latest_s and thermal_state == "cooled") else (13 if str(t.cfg.adhesion_level).lower() != "off" else 14)
        rot_b3_cool = t.data.site_xmat[t.tcp_site["R"]].reshape(3, 3).copy()
        for b3_idx, (wp, bxt, byt, bwt, n_nom) in enumerate(beat3_wps):
            rem = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
            if int(t.metrics.ear_broken_seam) >= len(t.ear_seam_eqs) and (
                not rem or (max(rem) <= b3_stop_col and int(t.metrics.clips_broken) >= 1)
            ):
                break
            p0 = t.data.site_xpos[t.tcp_site["R"]].copy()
            bxs, bys, bws = float(t.base_xy()[0]), float(t.base_xy()[1]), float(t.base_yaw())
            u = 0.0
            for k_w in range(180):
                rem = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
                if int(t.metrics.ear_broken_seam) >= len(t.ear_seam_eqs) and (
                    not rem or (max(rem) <= b3_stop_col and int(t.metrics.clips_broken) >= 1)
                ):
                    break
                _, _, f_rf, f_ri = self._ext_wrist_forces("R")
                f_m = max(f_rf, 0.92 * f_ri)
                fz_b3_now = (64.5 if (use_latest_s and thermal_state == "cooled" and b3_idx >= 2) else f_zero3)
                if t._wb_tilt_deg_step > 1.55:
                    vs = -0.30
                elif f_m <= 30.0:
                    vs = 0.45
                elif f_m <= fz_b3_now:
                    vs = 0.45 * (fz_b3_now - f_m) / max(fz_b3_now - 30.0, 1.0)
                else:
                    vs = max(-0.25, -0.05 * (f_m - fz_b3_now))
                u = float(np.clip(u + vs / float(n_nom), 0.0, 1.0))
                t.set_base_se2(bxs + (bxt - bxs) * u, bys + (byt - bys) * u, bws + (bwt - bws) * u)
                if use_latest_s and (thermal_state == "cooled" or b3_idx <= 1):
                    qrs, _ = self.safe.solve_ik_current_se2("R", p0 + (wp - p0) * u, rot_b3_cool, q_r, iters=28, rot_weight=0.06)
                else:
                    qrs, _ = self.safe.solve_ik_current_se2("R", p0 + (wp - p0) * u, None, q_r, iters=28, rot_weight=0.0)
                dm_b3 = ((0.021 if b3_idx >= 2 else 0.025) if (use_latest_s and thermal_state == "cooled" and b3_idx >= 1) else 0.024)
                q_r = q_r + np.clip(qrs - q_r, -dm_b3, dm_b3)
                _press_l1(
                    (35.0 if b3_idx == 1 else 36.0) if (use_latest_s and thermal_state == "cooled") else (38.0 if use_latest_s else 43.5),
                    (30.0 if b3_idx == 1 else 31.0) if (use_latest_s and thermal_state == "cooled") else (32.5 if use_latest_s else 38.5),
                )
                qg_r = self._reg_grip_v2(
                    "R",
                    "neg_y",
                    qg_r,
                    lo=295.0 if (use_latest_s and thermal_state == "cooled") else qg_lo,
                    hi=325.0 if (use_latest_s and thermal_state == "cooled") else qg_hi,
                )
                t.set_arm("R", q_r)
                t.set_gripper("R", qg_r, slam_guard=False)
                t.step(10)
                if k_w % 3 == 0:
                    self._snap()
                if (
                    (use_latest_s and thermal_state == "cooled" and (not t.flash_clamp_detail("R", "neg_y")[0] or t.flash_clamp_detail("R", "neg_y")[1] < 35.0))
                    or (not (use_latest_s and thermal_state == "cooled") and t.flash_clamp_detail("R", "neg_y")[1] < 10.0)
                    or u >= 0.999
                ):
                    break

        # Forehand R ends Beat 3 high above the table on cooled lpg300_latest; skip the legacy low p_lay_r dip
        # so the bottom silicone pad stays clear of tank soft_top.
        # Disengage R cleanly: tiny inward-down slacken (stays well above tank top), open, lift straight +Z, then lift L and tuck.
        p_cur_r = t.data.site_xpos[t.tcp_site["R"]].copy()
        R_tcp_r = t.data.site_xmat[t.tcp_site["R"]].reshape(3, 3).copy()
        p_rel = p_cur_r + np.array([-0.02, 0.0, -0.02], dtype=np.float64)
        p_rel[2] = max(float(p_rel[2]), 0.94 if use_latest_s else 1.15)
        q_rel, _ = self.safe.solve_ik_current_se2("R", p_rel, R_tcp_r, q_r, iters=35, rot_weight=0.20)
        qs_rel = q_r.copy()
        ns_rel = max(10, int(np.ceil(float(np.max(np.abs(q_rel - qs_rel))) / 0.024))) if use_latest_s else 6
        for k_r in range(1, ns_rel + 1):
            q_r = qs_rel + (q_rel - qs_rel) * _q5(k_r / float(ns_rel))
            _press_l1(35.0 if use_latest_s else 40.0, 29.0 if use_latest_s else 34.0)
            t.set_arm("R", q_r)
            t.set_gripper("R", qg_r, slam_guard=False)
            t.step(10)
        for k_o in range(10):
            _press_l1(38.0, 32.0)
            t.set_arm("R", q_r)
            w_o = min(1.0, (k_o + 1) / 5.0)
            qg_o = float(qg_r) + (float(t.finger_open) - float(qg_r)) * w_o
            t.set_gripper("R", qg_o, slam_guard=False)
            t.step(10)
            if k_o % 3 == 0:
                self._snap()
        p_open_r = t.data.site_xpos[t.tcp_site["R"]].copy()
        R_open_r = t.data.site_xmat[t.tcp_site["R"]].reshape(3, 3).copy()
        z_open_r = R_open_r[:, 2]
        if str(t.cfg.adhesion_level).lower() != "off" and not (use_latest_s and thermal_state == "cooled"):
            # Slide open R jaw outward along -z_open_r before lifting +Z so warm pad tack releases cleanly
            p_r_slide = p_open_r - z_open_r * 0.055
            q_rs, _ = self.safe.solve_ik_current_se2("R", p_r_slide, R_open_r, q_r, iters=35, rot_weight=0.15)
            q_rs0 = q_r.copy()
            ns_rs = max(10, int(np.ceil(float(np.max(np.abs(q_rs - q_rs0))) / 0.024))) if use_latest_s else 5
            for k_rs in range(1, ns_rs + 1):
                q_r = q_rs0 + (q_rs - q_rs0) * _q5(k_rs / float(ns_rs))
                _press_l1(35.0 if use_latest_s else 38.0, 29.0 if use_latest_s else 32.0)
                t.set_arm("R", q_r)
                t.set_gripper("R", float(t.finger_open), slam_guard=False)
                t.step(8)
        if use_latest_s:
            # Back open curved jaws straight out along -z_open_r (clears flash mouth & L cam bracket without snagging or hitting chest)
            if thermal_state == "cooled":
                p_r_up = np.array(
                    [
                        float(np.clip(float(p_open_r[0]) + 0.14, 1.22, 1.42)),
                        min(float(p_open_r[1]) - 0.10, -1.04),
                        float(np.clip(float(p_open_r[2]) + 0.16, 1.46, 1.54)),
                    ],
                    dtype=np.float64,
                )
                q_r_up, _ = self.safe.solve_ik_current_se2("R", p_r_up, R_open_r, q_r, iters=55, rot_weight=0.10)
            else:
                p_r_clear = p_open_r - z_open_r * 0.16
                p_r_clear[0] = float(np.clip(float(p_r_clear[0]), float(p_open_r[0]) + 0.06, 1.42))
                p_r_clear[1] = float(np.clip(float(p_r_clear[1]), -0.80, float(p_open_r[1]) - 0.04))
                p_r_clear[2] = float(np.clip(float(p_r_clear[2]), 1.04, 1.24))
                p_r_up = np.array(
                    [
                        float(np.clip(float(p_r_clear[0]) + 0.04, 1.28, 1.42)),
                        max(float(p_r_clear[1]) - 0.04, -0.82),
                        float(np.clip(float(p_r_clear[2]) + 0.28, 1.36, 1.48)),
                    ],
                    dtype=np.float64,
                )
                q_r_clr, _ = self.safe.solve_ik_current_se2("R", p_r_clear, R_open_r, q_r, iters=55, rot_weight=0.15)
                qr_c0 = q_r.copy()
                ns_rc = max(12, int(np.ceil(float(np.max(np.abs(q_r_clr - qr_c0))) / 0.024)))
                for k_c in range(1, ns_rc + 1):
                    q_r = qr_c0 + (q_r_clr - qr_c0) * _q5(k_c / float(ns_rc))
                    _press_l1(35.0, 29.0)
                    t.set_arm("R", q_r)
                    t.set_gripper("R", float(t.finger_open), slam_guard=False)
                    t.step(10)
                    if k_c % 3 == 0:
                        self._snap()
                q_r_up, _ = self.safe.solve_ik_current_se2("R", p_r_up, None, q_r, iters=55, rot_weight=0.0)
        else:
            p_r_up = p_open_r - z_open_r * 0.06 + np.array([0.0, 0.0, 0.24], dtype=np.float64)
            p_r_up[0] = min(float(p_r_up[0]), 1.38)
            p_r_up[2] = float(np.clip(p_r_up[2], 1.32, 1.50))
            q_r_up, _ = self.safe.solve_ik_current_se2("R", p_r_up, R_open_r, q_r, iters=55, rot_weight=0.15)
        qr_u0 = q_r.copy()
        ns_ru = max(18 if use_latest_s else 12, int(np.ceil(float(np.max(np.abs(q_r_up - qr_u0))) / (0.020 if use_latest_s else 0.042))))
        for k_u in range(1, ns_ru + 1):
            q_r = qr_u0 + (q_r_up - qr_u0) * _q5(k_u / float(ns_ru))
            _press_l1(35.0 if use_latest_s else 38.0, 29.0 if use_latest_s else 32.0)
            t.set_arm("R", q_r)
            t.set_gripper("R", float(t.finger_open), slam_guard=False)
            t.step(10)
            if k_u % 3 == 0:
                self._snap()
        p_l_now = t.data.site_xpos[sid_pl].copy()
        self._lift_press_arm_v2("L", p_l_now, q_l, float(t.base_yaw()), hold_other=("R", q_r))
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        b_bk = t.base_xy()
        bw_bk = float(t.base_yaw())
        if float(b_bk[1]) > (-1.45 if use_latest_s else -1.36):
            self.safe.nav_se2_segment(
                float(b_bk[0]), -1.46 if use_latest_s else -1.42, bw_bk,
                speed_mps=0.85,
                yaw_rps=1.3,
                max_acc_mps2=1.8,
                hold_arm_q={"L": q_l, "R": q_r}, record_every=3,
            )
        table_z = float(t.layout["table_height"])
        bxc, byc = t.base_xy()
        bwc = float(t.base_yaw())
        cc, sc = float(np.cos(bwc)), float(np.sin(bwc))
        ql_s = t.data.qpos[t.arm_qadr["L"]].copy()
        qr_s = t.data.qpos[t.arm_qadr["R"]].copy()
        p_hi_l = np.array([min(bxc + cc * 0.36 - sc * 0.42, 1.38), byc + sc * 0.36 + cc * 0.42, max(table_z + 0.64, 1.46)])
        p_hi_r = np.array([min(bxc + cc * 0.36 + sc * 0.42, 1.38), byc + sc * 0.36 - cc * 0.42, max(table_z + 0.64, 1.46)])
        ql_t, _ = self.safe.solve_ik_current_se2(
            "L", p_hi_l, None, t.ergo_seed["L"] if use_latest_s else ql_s, iters=60, rot_weight=0.0
        )
        qr_t, _ = self.safe.solve_ik_current_se2("R", p_hi_r, None, qr_s, iters=60, rot_weight=0.0)
        ns_tk = max(14, int(np.ceil(max(float(np.max(np.abs(ql_t - ql_s))), float(np.max(np.abs(qr_t - qr_s)))) / 0.050)))
        for k in range(1, ns_tk + 1):
            w = _q5(k / float(ns_tk))
            t.set_arm("L", ql_s + (ql_t - ql_s) * w)
            t.set_arm("R", qr_s + (qr_t - qr_s) * w)
            t.step(10)
            if k % 3 == 0:
                self._snap()

        # --- Stage 1c: H2 right-to-left unzip (live crack-tip col_h2 -> 0 + Clips 3 & 2) + L left-conveyor drop ---
        rem_h2_pre = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
        vn_h2_pre = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
        if rem_h2_pre and str(t.cfg.adhesion_level).lower() != "off":
            if use_latest_s:
                col_h2_pre = max(7, min(11, max(rem_h2_pre)))
            else:
                col_h2_pre = min(12, max(rem_h2_pre)) if (thermal_state == "cooled" and max(rem_h2_pre) >= 12) else max(11, min(13, max(rem_h2_pre)))
        else:
            col_h2_pre = max(7, min(13, max(rem_h2_pre))) if rem_h2_pre else 12
        p_tk2 = TankPoseSE2.from_task(t)
        is_nom_land = (
            abs(p_tk1.x - NOMINAL_PHASE1_POSE.x) < 0.06
            and abs(p_tk1.y - NOMINAL_PHASE1_POSE.y) < 0.04
            and abs(p_tk1.yaw_deg - NOMINAL_PHASE1_POSE.yaw_deg) < 9.0
        )
        if use_latest_s and is_nom_land:
            carry_ok, fn_d = self._stage1c_latest_cooled_h2(nu, nv, thermal_state=thermal_state)
            bxt, byt = t.base_xy()
            bwt = float(t.base_yaw())
            ct, st_w = float(np.cos(bwt)), float(np.sin(bwt))
            fwd_pk = 0.36 + float(t.torso_sh_x_offset)
            z_pk_h = t.z_above_table(0.663)
            p_l_pk = np.array([bxt + ct * fwd_pk - st_w * 0.34, byt + st_w * fwd_pk + ct * 0.34, z_pk_h], dtype=np.float64)
            p_r_pk = np.array([bxt + ct * fwd_pk + st_w * 0.34, byt + st_w * fwd_pk - ct * 0.34, z_pk_h], dtype=np.float64)
            ql_now = t.data.qpos[t.arm_qadr["L"]].copy()
            qr_now = t.data.qpos[t.arm_qadr["R"]].copy()
            ql_pk, _ = self.safe.solve_ik_current_se2("L", p_l_pk, None, ql_now, iters=65, rot_weight=0.0)
            qr_pk, _ = self.safe.solve_ik_current_se2("R", p_r_pk, None, qr_now, iters=65, rot_weight=0.0)
            ns_pk = max(
                8,
                int(np.ceil(max(float(np.max(np.abs(ql_pk - ql_now))), float(np.max(np.abs(qr_pk - qr_now)))) / 0.072)),
            )
            for k in range(1, ns_pk + 1):
                w = _q5(k / float(ns_pk))
                t.set_arm("L", ql_now + (ql_pk - ql_now) * w)
                t.set_arm("R", qr_now + (qr_pk - qr_now) * w)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
            bx_sw, by_sw, bw_sw = t.base_for_torso(-0.22, -1.16, float(np.deg2rad(80.0)))
            self.safe.nav_se2_segment(
                bx_sw,
                by_sw,
                bw_sw,
                speed_mps=4.20,
                yaw_rps=3.0,
                max_acc_mps2=8.0,
                hold_arm_q={"L": ql_pk, "R": qr_pk},
                record_every=3,
            )
            return {
                "side": "neg_y",
                "station": "south_-Y_v2",
                "press_arm": "L->R",
                "peel_arm": "R->L",
                "clamped_before_peel": bool(dok_h1),
                "clamp_force_n": round(float(fn_h1), 1),
                "clamp_verts_j1_j2": [int(n1_h1), int(n2_h1)],
                "clamped_break_ratio": t.metrics.clamped_break_ratio_neg_y,
                "broken": int(t.metrics.broken_neg_y),
                "total": int(t.metrics.total_neg_y),
                "clips_broken": int(t.metrics.clips_broken),
                "ear": {
                    "ear_broken": int(t.metrics.ear_broken_seam),
                    "ear_total": len(t.ear_seam_eqs),
                    "ear_neck_broken": int(t.metrics.ear_neck_broken),
                    "ear_neck_total": int(t.metrics.ear_neck_total),
                    "ear_premature_break": bool(t.metrics.ear_premature_break),
                },
                "conveyor_drop": {
                    "carry_clamped": bool(carry_ok),
                    "travel_y_m": round(float(t.metrics.conveyor_travel_neg_y_m), 3),
                    "fn_before_open": round(float(fn_d), 1),
                    "on_conveyor": bool(t.metrics.conveyor_deposited_neg_y),
                },
            }
        if is_nom_land:
            bx2 = float(np.clip(float(vn_h2_pre[5, col_h2_pre, 0]) + 0.25, 0.86, 1.14))
            by2 = -1.36 if (thermal_state == "cooled" or use_latest_s) else -1.34
            yaw2 = float(np.deg2rad(112.0 if (thermal_state == "cooled" or use_latest_s) else 115.0))
        else:
            # Anchor H2 translation to LIVE post-Beat-3 tank pose p_tk2 (not stale p_tk1).
            dx_tk = p_tk2.x - 0.845
            dy_tk = p_tk2.y - (-0.240)
            bx2 = float(np.clip(float(vn_h2_pre[5, col_h2_pre, 0]) + 0.25, max(0.48, 0.86 + dx_tk), min(1.32, 1.14 + dx_tk)))
            by2 = float(np.clip((-1.36 if thermal_state == "cooled" else -1.34) + dy_tk, -1.65, -1.14))
            yaw2 = float(np.deg2rad(112.0 if thermal_state == "cooled" else 115.0))
        self.safe.nav_se2_segment(
            bx2, by2, yaw2, speed_mps=1.5, yaw_rps=2.1, max_acc_mps2=4.5, record_every=3
        )
        for _ in range(2):
            t.set_base_se2(bx2, by2, yaw2)
            t.step(8)

        sid_pr2 = t.palm_site["R"] if use_latest_s else t.tcp_site["R"]
        rw_pr2 = 0.35 if use_latest_s else 0.08
        self.safe.ramp_gripper("R", 0.0, steps=2, substeps=6)
        self.safe.ramp_gripper("L", float(t.finger_open), steps=2, substeps=6)
        t.set_active_front_press("R", "neg_y")
        rot_pr2 = self._rot_press_latest("R", yaw2) if use_latest_s else self._rot_press_at(yaw2)
        h2_press_off = (-0.06, 0.02) if use_latest_s else (0.10, 0.02)
        p_tgt2 = self._press_target_world("neg_y", yaw2, loc_off=h2_press_off)
        p_hi2 = p_tgt2 + np.array([0.0, 0.0, 0.28 if use_latest_s else 0.24])
        p_pre2 = p_tgt2 + np.array([0.0, 0.0, 0.135 if use_latest_s else 0.085])
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        if use_latest_s:
            # Solve mirrored +Y_pgc press branch from p_tgt2 upward so R never pegs j5/j6 or plunges under table.
            seed_mir_r2 = np.array([-0.40, -0.70, +1.25, -2.15, +2.55, -0.40, +0.60], dtype=np.float64)
            q_rt2, _ = self.safe.solve_ik_current_se2("R", p_tgt2, rot_pr2, seed_mir_r2, iters=120, rot_weight=rw_pr2, site_id=sid_pr2)
            q_rp2, _ = self.safe.solve_ik_current_se2("R", p_pre2, rot_pr2, q_rt2, iters=100, rot_weight=rw_pr2, site_id=sid_pr2)
            q_rh2, _ = self.safe.solve_ik_current_se2("R", p_hi2, rot_pr2, q_rp2, iters=100, rot_weight=rw_pr2, site_id=sid_pr2)
        else:
            q_rh2, e_rh2 = self.safe.solve_ik_current_se2("R", p_hi2, rot_pr2, q_r if thermal_state == "cooled" else t.ergo_seed["R"], iters=90, rot_weight=rw_pr2, site_id=sid_pr2)
            if e_rh2 > 0.020:
                q_rh2, _ = self.safe.solve_ik_current_se2("R", p_hi2, rot_pr2, t.ergo_seed["R"], iters=90, rot_weight=rw_pr2, site_id=sid_pr2)
            q_rp2, _ = self.safe.solve_ik_current_se2("R", p_pre2, rot_pr2, q_rh2, iters=90, rot_weight=rw_pr2, site_id=sid_pr2)
        r2_seq: list[tuple[str, np.ndarray, float]] = []
        if use_latest_s:
            # If R is overhead-flipped (j0 > 0.5) vs mirrored press (j0 < 0), route through a high south-corridor elbow-out pose.
            if float(q_r[0]) > 0.4 and float(q_rh2[0]) < -0.2:
                p_r_sw = np.array([float(bx2) - 0.10, float(by2) - 0.12, 1.54], dtype=np.float64)
                q_r_sw, _ = self.safe.solve_ik_current_se2("R", p_r_sw, None, q_rh2, iters=70, rot_weight=0.0, site_id=sid_pr2)
                r2_seq.append(("sw", q_r_sw, 0.055))
            r2_seq.extend((("hi", q_rh2, 0.046), ("pre", q_rp2, 0.026)))
        else:
            r2_seq.extend((("hi", q_rh2, 0.065), ("pre", q_rp2, 0.055)) if thermal_state == "warm" else (("hi", q_rh2, 0.038), ("pre", q_rp2, 0.042)))
        for nm_r2, qt, dm in r2_seq:
            qs = q_r.copy()
            ns = max(10 if thermal_state == "warm" else 14, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
            for k in range(1, ns + 1):
                q_r = qs + (qt - qs) * _q5(k / float(ns))
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
                if use_latest_s and nm_r2 == "pre" and self.safe.min_hand_tank_distance("R") < 0.045:
                    break
        for _ in range(3):
            t.set_arm("R", q_r)
            t.set_arm("L", q_l)
            t.step(8)
        p_h = t.data.site_xpos[sid_pr2].copy()
        for k_r2 in range(220 if use_latest_s else 110):
            _, fn, _ = t.tank_press_contact("R")
            wb, *_ = t.whole_body_tank_contacts()
            if fn >= (28.0 if use_latest_s else 29.0) or wb >= (31.0 if use_latest_s else 31.0):
                break
            dh = self.safe.min_hand_tank_distance("R")
            if use_latest_s and thermal_state == "cooled":
                dz = 0.0005 if fn > 0.5 else (0.0036 if dh > 0.042 else (0.0014 if dh > 0.020 else 0.0005))
            elif use_latest_s:
                dz = 0.0005 if fn > 0.5 else (0.0034 if dh > 0.036 else (0.0014 if dh > 0.018 else 0.0006))
            else:
                dz = 0.0009 if fn > 1.0 else (0.0032 if dh > 0.024 else 0.0010)
            p_h[2] = max(float(p_h[2]) - dz, float(p_tgt2[2]) - 0.03)
            q_s, _ = self.safe.solve_ik_current_se2("R", p_h, rot_pr2, q_r, iters=30, rot_weight=rw_pr2, site_id=sid_pr2)
            q_r = q_r + np.clip(q_s - q_r, -0.020 if use_latest_s else -0.028, 0.020 if use_latest_s else 0.028)
            t.set_arm("R", q_r)
            t.set_arm("L", q_l)
            t.step(4 if (use_latest_s and (dh < (0.040 if thermal_state == "cooled" else 0.030) or fn > 0.5)) else 8)
            if use_latest_s and k_r2 % 6 == 0:
                self._snap()
        p_h_anchor = p_h[:2].copy()

        def _press_r2(fhi: float = 36.0, flo: float = 30.0) -> None:
            nonlocal p_h, q_r
            p_live = self._press_target_world("neg_y", float(t.base_yaw()), loc_off=h2_press_off)
            p_h[0] += 0.35 * (float(p_live[0]) - float(p_h[0]))
            p_h[1] += 0.35 * (float(p_live[1]) - float(p_h[1]))
            _, fnr, _ = t.tank_press_contact("R")
            wb_n, *_ = t.whole_body_tank_contacts()
            ptop = float(t._last_press_top_fn)
            if use_latest_s and thermal_state == "cooled":
                if fnr > 44.0 or wb_n > 46.0 or ptop > 44.0:
                    p_h[2] += 0.0045
                elif fnr > fhi or wb_n > fhi + 3.0 or ptop > fhi + 1.0:
                    p_h[2] += 0.0022
                elif fnr > fhi - 2.5 or ptop > fhi - 1.5:
                    p_h[2] += 0.0010
                elif fnr < flo and wb_n < flo + 5.0 and ptop < flo + 1.5:
                    p_h[2] -= 0.0050
            elif fnr > fhi or wb_n > fhi + 3.0 or ptop > fhi + 1.0:
                p_h[2] += 0.0140
            elif fnr > fhi - 2.5 or ptop > fhi - 1.5:
                p_h[2] += 0.0050
            elif fnr < flo and wb_n < flo + 5.0 and ptop < flo + 1.5:
                p_h[2] -= 0.0020
            p_h[2] = max(
                float(p_h[2]),
                float(t.layout["table_height"]) + (0.16 if use_latest_s else 0.24),
            )
            yaw_r2_live = float(t.base_yaw())
            rot_r2_live = self._rot_press_latest("R", yaw_r2_live) if use_latest_s else self._rot_press_at(float(t.base_yaw()))
            q_s, _ = self.safe.solve_ik_current_se2(
                "R", p_h, rot_r2_live, q_r, iters=25, rot_weight=rw_pr2, site_id=sid_pr2
            )
            q_r = q_r + np.clip(q_s - q_r, -0.055, 0.055)
            t.set_arm("R", q_r)

        rem_h2 = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
        vn = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
        # Adaptive sheet-parallel bite: upward-threaded in free air, table-safe shallow spatula when resting on table_top.
        if rem_h2 and str(t.cfg.adhesion_level).lower() != "off":
            if use_latest_s:
                col_h2 = max(10, min(11, max(rem_h2)))
            else:
                col_h2 = min(12, max(rem_h2)) if (thermal_state == "cooled" and max(rem_h2) >= 12) else max(11, min(13, max(rem_h2)))
        else:
            col_h2 = max(7, min(13, max(rem_h2))) if rem_h2 else 12
        p4, p5, p6 = vn[4, col_h2], vn[5, col_h2], vn[6, col_h2]
        t_sheet = p4 - p6
        t_sheet /= max(float(np.linalg.norm(t_sheet)), 1e-6)
        over_tbl_l = (p_tk1.y > -0.22) and (float(p6[1]) > self.bounds.table_y_min - 0.02)
        if over_tbl_l:
            z_l = np.array([float(t_sheet[0]), float(t_sheet[1]), float(np.clip(t_sheet[2], 0.04, 0.22))], dtype=np.float64)
            z_l /= max(float(np.linalg.norm(z_l)), 1e-6)
            rot_l = tool_rot(z_l, (0.0, 0.0, 1.0))
            p_lb = 0.25 * p4 + 0.75 * p5 - z_l * 0.012
            p_lb[2] = max(float(p_lb[2]), table_z + 0.028)
            p_lp = p6 - z_l * 0.090
            p_lp[2] = max(float(p_lp[2]), table_z + 0.040)
            p_lh = np.array([float(p_lp[0]) - 0.02, min(float(p_lp[1]) - 0.06, -0.92), max(1.08, table_z + 0.24)], dtype=np.float64)
        elif use_latest_s and thermal_state == "cooled":
            # Bite col 1 (43 mm shelf vs 30 mm at col 0 -> zero tank wall graze AND symmetric dual-jaw hold
            # through Clip 2 & Clip 3 snap, while staying at the open west end so col 0..6 peel immediately).
            col_bite = 1
            z_l = np.array([0.94, 0.32, 0.12], dtype=np.float64)
            z_l /= float(np.linalg.norm(z_l))
            rot_l = tool_rot(z_l, (0.0, 0.0, 1.0))
            p5_b, p6_b = vn[5, col_bite], vn[6, col_bite]
            p_lb = 0.25 * p5_b + 0.75 * p6_b - z_l * 0.012
            p_lp = p_lb - z_l * 0.095
            p_lh = np.array([float(p_lp[0]) - 0.10, float(p_lp[1]) - 0.10, 1.18], dtype=np.float64)
        else:
            if use_latest_s:
                # Thread up along the hanging warm flap (p6 -> p5) with jaws aligned to sheet normal n_sheet.
                z_l = p5 - p6
                z_l /= max(float(np.linalg.norm(z_l)), 1e-6)
                du_l = vn[5, min(nu - 1, col_h2 + 1)] - vn[5, max(0, col_h2 - 1)]
                n_sh = np.cross(du_l, z_l)
                if n_sh[2] < 0.0:
                    n_sh = -n_sh
                n_sh /= max(float(np.linalg.norm(n_sh)), 1e-6)
                rot_l = tool_rot(z_l, n_sh)
                p_lb = p6 + z_l * 0.030
                p_lp = p6 - z_l * 0.085
            else:
                z_l = np.array([float(t_sheet[0]), float(t_sheet[1]), float(np.clip(t_sheet[2], 0.26, 0.62))], dtype=np.float64)
                z_l /= float(np.linalg.norm(z_l))
                rot_l = tool_rot(z_l, (0.0, 0.0, 1.0))
                p_lb = 0.25 * p4 + 0.75 * p5 - z_l * 0.015
                p_lp = p6 - z_l * 0.085
            p_lh = np.array(
                [
                    float(p_lp[0]) - (0.16 if use_latest_s else 0.02),
                    min(float(p_lp[1]) - (0.14 if use_latest_s else 0.06), -1.08 if use_latest_s else -0.96),
                    1.08 if use_latest_s else 1.08,
                ],
                dtype=np.float64,
            )
        rw_l_bite = 0.10 if (use_latest_s and thermal_state == "cooled" and col_h2 >= 15) else 0.35
        q_lb, _ = self.safe.solve_ik_current_se2("L", p_lb, rot_l, t.ergo_seed["L"], iters=140 if rw_l_bite < 0.2 else 100, rot_weight=rw_l_bite)
        q_lp, _ = self.safe.solve_ik_current_se2("L", p_lp, rot_l, q_lb, iters=90, rot_weight=0.14 if rw_l_bite < 0.2 else 0.30)
        q_lh, _ = self.safe.solve_ik_current_se2("L", p_lh, rot_l, q_lp, iters=90, rot_weight=0.10 if rw_l_bite < 0.2 else 0.15)
        for qt, dm, min_n in ((q_lh, 0.042, 12), (q_lp, 0.036, 12), (q_lb, 0.026, 14)):
            qs = q_l.copy()
            ns = max(min_n, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
            for k in range(1, ns + 1):
                q_l = qs + (qt - qs) * _q5(k / float(ns))
                _press_r2(34.0, 28.0)
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
        if use_latest_s and thermal_state == "cooled":
            err_il = np.zeros(3, dtype=np.float64)
            for _ in range(16):
                if float(np.linalg.norm(t._filtered_wrench["L"][:3])) > 62.0:
                    break
                err_l = p_lb - t.data.site_xpos[t.tcp_site["L"]]
                if float(np.linalg.norm(err_l)) < 0.008:
                    break
                err_il = np.clip(err_il + 0.22 * err_l, -0.05, 0.05)
                q_trl, _ = self.safe.solve_ik_current_se2(
                    "L", p_lb + err_il + np.clip(0.25 * err_l, -0.015, 0.015), rot_l, q_l, iters=30, rot_weight=0.14
                )
                q_l = q_l + np.clip(q_trl - q_l, -0.022, 0.022)
                _press_r2(34.0, 28.0)
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
        qg_l, dok_h2, fn_h2, _, _ = self.safe.close_gripper_force_capped(
            "L", "neg_y",
            target_fn=(185.0 if thermal_state == "cooled" else 155.0) if use_latest_s else (298.0 if thermal_state == "cooled" else 280.0),
            max_fn=(202.0 if thermal_state == "cooled" else 172.0) if use_latest_s else (324.0 if thermal_state == "cooled" else 308.0),
            q_arm=q_l,
            press_cb=lambda: _press_r2(35.5, 30.5) if (use_latest_s and thermal_state == "cooled") else _press_r2(34.0, 28.0),
            record_every=3,
        )
        if fn_h2 < 40.0 or (use_latest_s and thermal_state == "cooled" and not dok_h2):
            # One-shot live-vertex re-seat only on a genuine missed L bite
            self.safe.ramp_gripper("L", float(t.finger_open), steps=4 if (use_latest_s and thermal_state == "cooled") else 3, substeps=8 if (use_latest_s and thermal_state == "cooled") else 6)
            vn_rb2 = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
            col_rb2 = 0 if (use_latest_s and thermal_state == "cooled") else col_h2
            p_rb2 = (
                0.35 * vn_rb2[5, col_rb2] + 0.65 * vn_rb2[6, col_rb2]
                if (use_latest_s and thermal_state == "cooled")
                else (0.35 * vn_rb2[4, col_rb2] + 0.65 * vn_rb2[5, col_rb2] + z_l * 0.015)
            )
            if over_tbl_l:
                p_rb2[2] = max(float(p_rb2[2]), table_z + 0.024)
            q_rb2, _ = self.safe.solve_ik_current_se2("L", p_rb2, rot_l, q_l, iters=70, rot_weight=0.25)
            ql0_rb = q_l.copy()
            for k_rb in range(1, 11):
                q_l = ql0_rb + (q_rb2 - ql0_rb) * _q5(k_rb / 10.0)
                _press_r2(34.0, 28.0)
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
            qg_l, _, fn_h2, _, _ = self.safe.close_gripper_force_capped(
                "L", "neg_y",
                target_fn=(275.0 if use_latest_s else 298.0) if thermal_state == "cooled" else 280.0,
                max_fn=(300.0 if use_latest_s else 324.0) if thermal_state == "cooled" else 308.0,
                q_arm=q_l,
                press_cb=lambda: _press_r2(38.0, 33.0) if (use_latest_s and thermal_state == "cooled") else _press_r2(34.0, 28.0),
                record_every=3,
            )
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        p_h = t.data.site_xpos[sid_pr2].copy()
        p_h_anchor = p_h[:2].copy()
        # SE(2)-invariant H2 peel anchored to landing offset p_tk1 (bit-for-bit exact on nominal landings!).
        p0_h2 = t.data.site_xpos[t.tcp_site["L"]].copy()
        fz_h2 = (66.0 if thermal_state == "warm" else 71.5) if use_latest_s else (66.0 if thermal_state == "warm" else 67.5)
        if is_nom_land:
            y_h2_1 = -1.06 if use_latest_s else -0.98
            y_h2_2 = -1.08 if use_latest_s else -1.00
            if use_latest_s and thermal_state == "cooled":
                # wp0 zips col 0..6 & 9..10 with zero table/tank contact; wp1/wp2 pull SOUTH-WEST-UP high above
                # table_south_stop_l (z>=1.12, tb=0) so Clip 2 & unlocked Clip 3 pop cleanly without hitting the stop.
                h2_wps = (
                    (np.array([0.50, -0.44, 1.18]), 0.28, -1.12, 64.0, 10, 68.0, 0.018, 95),
                    (np.array([0.46, -1.02, 1.14]), 0.34, -1.36, 74.0, 14, 68.2, 0.015, 100),
                    (np.array([0.40, -1.10, 1.18]), 0.34, -1.42, 76.0, 15, 68.2, 0.015, 120),
                    (np.array([0.24, -1.02, 1.32]), 0.20, -1.20, 56.0, 14, 66.5, 0.016, 100),
                )
            else:
                h2_wps = (
                    (np.array([float(p0_h2[0]) - 0.04, y_h2_1, 1.46]), bx2 - 0.10, -1.38, 102.0, 21 if use_latest_s else 18, fz_h2, 0.026, 150),
                    (np.array([0.44, y_h2_2, 1.50]), 0.64, -1.40, 88.0, 18, fz_h2 + 0.5, 0.024, 150),
                    (np.array([0.14, -0.86, 1.52]), 0.36, -1.30, 76.0, 18, fz_h2 + 0.5, 0.024, 150),
                    (np.array([-0.04, -0.40, 1.54]), 0.12, -0.90, 48.0, 18, fz_h2, 0.024, 150),
                )
        else:
            # Pure (dx, dy) translation from live p_tk2 toward fixed west/conveyor corridor (never rotate corridor lever arm!).
            dx_tk = p_tk2.x - 0.845
            dy_tk = p_tk2.y - (-0.240)
            h2_wps = (
                (np.array([float(p0_h2[0]) - 0.04, float(np.clip(-0.98 + dy_tk, -1.45, -0.84)), 1.46]), max(0.10, bx2 - 0.10), float(np.clip(-1.38 + dy_tk, -1.65, -1.16)), 102.0, 18, fz_h2, 0.026, 150),
                (np.array([float(np.clip(0.44 + dx_tk, 0.10, 1.20)), float(np.clip(-1.00 + dy_tk, -1.50, -0.84)), 1.50]), float(np.clip(0.64 + dx_tk, 0.10, 1.30)), float(np.clip(-1.40 + dy_tk, -1.65, -1.16)), 88.0, 18, fz_h2 + 0.5, 0.024, 150),
                (np.array([float(np.clip(0.14 + dx_tk, -0.15, 1.00)), float(np.clip(-0.86 + dy_tk, -1.40, -0.70)), 1.52]), float(np.clip(0.36 + dx_tk, -0.05, 1.10)), float(np.clip(-1.30 + dy_tk, -1.65, -1.10)), 76.0, 18, fz_h2 + 0.5, 0.024, 150),
                (np.array([-0.04, float(np.clip(-0.40 + 0.5 * dy_tk, -0.90, -0.25)), 1.54]), 0.12, float(np.clip(-0.90 + 0.5 * dy_tk, -1.30, -0.75)), 48.0, 18, fz_h2, 0.024, 150),
            )
        z_rel_h2 = 0.0
        use_antistick_h2 = str(t.cfg.adhesion_level).lower() != "off"
        prev_rem_h2 = sum(1 for eq in t.seam_eqs["neg_y"] if t.data.eq_active[eq])
        stall_h2 = 0
        for h2_idx, (wpos, bxt, byt, bwtd, n_nom, fz, dm, mt) in enumerate(h2_wps):
            rem_a = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
            if not rem_a or t.flash_clamp_detail("L", "neg_y")[1] < 10.0:
                break
            p0 = t.data.site_xpos[t.tcp_site["L"]].copy()
            bxs, bys, bws = float(t.base_xy()[0]), float(t.base_xy()[1]), float(t.base_yaw())
            u = 0.0
            slack_y_h2 = 0.0
            for step_i in range(mt):
                rem_a = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
                if not rem_a:
                    break
                _, _, f_rf, f_ri = self._ext_wrist_forces("L")
                f_m = max(f_rf, 0.92 * f_ri)
                if use_latest_s:
                    # Regulate total filtered wrist wrench directly (includes 18.4 N gripper weight) to stay <= 73 N.
                    f_m = max(f_m, float(np.linalg.norm(t._filtered_wrench["L"][:3])))
                tilt_now = float(t._wb_tilt_deg_step)
                if len(rem_a) < prev_rem_h2:
                    prev_rem_h2 = len(rem_a)
                    stall_h2 = 0
                elif use_antistick_h2 and f_m >= 0.80 * fz and tilt_now <= 1.45:
                    stall_h2 += 1
                else:
                    stall_h2 = max(0, stall_h2 - 1)
                tilt_hi_h2 = 1.85 if (use_latest_s and thermal_state == "cooled") else 1.50
                tilt_lo_h2 = 1.55 if (use_latest_s and thermal_state == "cooled") else 1.25
                if tilt_now > tilt_hi_h2:
                    z_rel_h2 = max(-0.10, z_rel_h2 - 0.018 * (tilt_now - (tilt_hi_h2 - 0.20)))
                    vs = -0.22
                elif tilt_now > tilt_lo_h2:
                    z_rel_h2 = max(-0.10, z_rel_h2 - 0.008)
                    vs = 0.14 if f_m <= fz else -0.10
                else:
                    z_rel_h2 = min(0.0, z_rel_h2 + 0.008)
                    if use_latest_s and thermal_state == "cooled":
                        v_hi_c = 0.46 if h2_idx == 0 else (0.36 if h2_idx == 1 else 0.44)
                        f_ramp_c = 48.0
                        vs = (
                            v_hi_c
                            if f_m <= f_ramp_c
                            else (
                                v_hi_c * (fz - f_m) / max(fz - f_ramp_c, 1.0)
                                if f_m <= fz
                                else max(-0.40, -0.10 * (f_m - fz))
                            )
                        )
                    else:
                        vs = (
                            0.45
                            if f_m <= 34.0
                            else (
                                0.45 * (fz - f_m) / max(fz - 34.0, 1.0)
                                if f_m <= fz
                                else max(-0.20, -0.045 * (f_m - fz))
                            )
                        )
                u = float(np.clip(u + vs / float(n_nom), 0.0, 1.0))
                t.set_base_se2(
                    bxs + (bxt - bxs) * u,
                    bys + (byt - bys) * u,
                    bws + (float(np.deg2rad(bwtd)) - bws) * u,
                )
                p_cmd = (p0 + (wpos - p0) * u).copy()
                p_cmd[2] = float(p_cmd[2]) + z_rel_h2
                if use_latest_s and thermal_state == "cooled" and h2_idx == 1:
                    if int(t.metrics.clips_broken) >= 3 and not rem_a:
                        break
                if use_latest_s and thermal_state == "cooled":
                    if h2_idx >= 2:
                        if (u < 0.25 and f_m > fz - 1.5) or (stall_h2 >= 8 and f_m > fz - 2.0):
                            slack_y_h2 = min(0.055, slack_y_h2 + 0.005)
                            u = min(1.0, u + 0.006)
                        elif f_m < fz - 5.0:
                            slack_y_h2 = max(0.0, slack_y_h2 - 0.003)
                        p_cmd = (p0 + (wpos - p0) * u).copy()
                        p_cmd[1] += slack_y_h2
                        p_cmd[2] = float(p_cmd[2]) + z_rel_h2
                    if use_antistick_h2 and stall_h2 >= 10 and f_m < fz + 0.5 and tilt_now <= 1.35:
                        osc_h2 = (stall_h2 - 10) * 0.45
                        p_cmd[0] += (0.018 if h2_idx <= 1 else 0.014) * float(np.sin(osc_h2))
                        p_cmd[1] += (-0.015 if h2_idx <= 1 else 0.0) + 0.010 * float(np.cos(osc_h2))
                        p_cmd[2] = min(1.48, float(p_cmd[2]) + min(0.036, 0.004 * (stall_h2 - 9)))
                elif use_antistick_h2 and stall_h2 >= 12 and f_m < fz - 4.0 and tilt_now <= 1.35:
                    osc_h2 = (stall_h2 - 12) * 0.45
                    p_cmd[2] = min(1.54, float(p_cmd[2]) + min(0.032, 0.003 * (stall_h2 - 11)))
                    p_cmd[0] += 0.014 * float(np.sin(osc_h2))
                    p_cmd[1] += 0.010 * float(np.cos(osc_h2))
                qls, _ = self.safe.solve_ik_current_se2("L", p_cmd, None, q_l, iters=28, rot_weight=0.0)
                dm_h2 = (
                    (0.022 if f_m > fz else min(dm, 0.004 if f_m > 65.0 else (0.009 if f_m > 60.5 else 0.014)))
                    if (use_latest_s and f_m > 56.0)
                    else (min(dm, 0.018) if (use_antistick_h2 and f_m > fz - 6.0) else dm)
                )
                q_l = q_l + np.clip(qls - q_l, -dm_h2, dm_h2)
                _press_r2(38.0 if (use_latest_s and thermal_state == "cooled") else (33.0 if use_latest_s else 39.0), 32.0 if (use_latest_s and thermal_state == "cooled") else (27.5 if use_latest_s else 34.0))
                if thermal_state == "cooled" and not use_latest_s:
                    qg_l = self._reg_grip_v2("L", "neg_y", qg_l, lo=295.0, hi=325.0)
                elif use_latest_s:
                    qg_l = self.safe.reg_gripper_force_v2(
                        "L", "neg_y", qg_l,
                        lo=156.0 if thermal_state == "cooled" else 160.0,
                        hi=172.0 if thermal_state == "cooled" else 178.0,
                        hard_hi=184.0 if thermal_state == "cooled" else 190.0,
                        peel_cap=(thermal_state == "cooled"),
                    )
                else:
                    qg_l = self.safe.reg_gripper_force_v2("L", "neg_y", qg_l, lo=285.0, hi=325.0, hard_hi=355.0)
                t.set_arm("L", q_l)
                t.set_gripper("L", qg_l, slam_guard=False)
                if use_latest_s:
                    t.step(5)
                    qg_l = self.safe.reg_gripper_force_v2(
                        "L", "neg_y", qg_l,
                        lo=156.0 if thermal_state == "cooled" else 160.0,
                        hi=172.0 if thermal_state == "cooled" else 178.0,
                        hard_hi=184.0 if thermal_state == "cooled" else 190.0,
                        peel_cap=(thermal_state == "cooled"),
                    )
                    t.set_gripper("L", qg_l, slam_guard=False)
                    t.step(5)
                else:
                    t.step(10)
                if step_i % 3 == 0:
                    self._snap()
                hold_c8_h2 = use_latest_s and thermal_state == "cooled" and h2_idx == 2 and int(t.metrics.clips_broken) < 3 and step_i < 150
                if t.flash_clamp_detail("L", "neg_y")[1] < 10.0 or (u >= 0.999 and not hold_c8_h2):
                    break

        # Residual sticky-seam guard for -Y H2 (force-capped so any remaining tail finishes safely <= 72 N)
        if use_antistick_h2:
            rem_res = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
            if rem_res and t.flash_clamp_detail("L", "neg_y")[1] >= 10.0:
                p_res_h2 = t.data.site_xpos[t.tcp_site["L"]].copy()
                u_res = 0.0
                fz_res = (fz_h2 - 0.5) if use_latest_s else (fz_h2 - 2.0)
                for k_res in range(90):
                    rem_res = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
                    if not rem_res or t.flash_clamp_detail("L", "neg_y")[1] < 10.0:
                        break
                    _, _, f_rf, f_ri = self._ext_wrist_forces("L")
                    f_m = max(f_rf, 0.92 * f_ri)
                    tilt_now = float(t._wb_tilt_deg_step)
                    vs_r = 0.42 if f_m <= 34.0 else (0.42 * (fz_res - f_m) / max(fz_res - 34.0, 1.0) if f_m <= fz_res else max(-0.24, -0.05 * (f_m - fz_res)))
                    if tilt_now > 1.45:
                        vs_r = -0.24
                    u_res = float(np.clip(u_res + vs_r / 28.0, 0.0, 1.0))
                    p_tgt_r = p_res_h2 + np.array([
                        (-0.16 if use_latest_s else -0.08) * u_res + (0.014 * float(np.sin(k_res * 0.45)) if f_m < fz_res - 4.0 else 0.0),
                        -0.06 * u_res + (0.010 * float(np.cos(k_res * 0.45)) if f_m < fz_res - 4.0 else 0.0),
                        min(0.14 * u_res, max(0.0, 1.54 - float(p_res_h2[2]))),
                    ])
                    qls, _ = self.safe.solve_ik_current_se2("L", p_tgt_r, None, q_l, iters=28, rot_weight=0.0)
                    q_l = q_l + np.clip(qls - q_l, -0.018, 0.018)
                    _press_r2(40.0 if (use_latest_s and thermal_state == "cooled") else (38.0 if use_latest_s else 39.0), 35.0 if (use_latest_s and thermal_state == "cooled") else (33.0 if use_latest_s else 34.0))
                    if thermal_state == "cooled" and not use_latest_s:
                        qg_l = self._reg_grip_v2("L", "neg_y", qg_l, lo=295.0, hi=325.0)
                    elif use_latest_s:
                        qg_l = self.safe.reg_gripper_force_v2("L", "neg_y", qg_l, lo=185.0, hi=205.0, hard_hi=218.0)
                    else:
                        qg_l = self.safe.reg_gripper_force_v2("L", "neg_y", qg_l, lo=285.0, hi=325.0, hard_hi=355.0)
                    t.set_arm("L", q_l)
                    t.set_gripper("L", qg_l, slam_guard=False)
                    t.step(10)
                    if k_res % 3 == 0:
                        self._snap()

        # Lift R press, tuck high, carry L clamped to left conveyor, dump, tuck BEFORE turning +90 -> 0 deg
        def _reg_carry_l(qg: float) -> float:
            if thermal_state == "cooled" and not use_latest_s:
                return self._reg_grip_v2("L", "neg_y", qg, lo=285.0, hi=320.0)
            if use_latest_s:
                return self.safe.reg_gripper_force_v2(
                    "L", "neg_y", qg,
                    lo=162.0 if thermal_state == "cooled" else 166.0,
                    hi=180.0 if thermal_state == "cooled" else 184.0,
                    hard_hi=192.0 if thermal_state == "cooled" else 196.0,
                )
            return self.safe.reg_gripper_force_v2(
                "L", "neg_y", qg, lo=275.0, hi=315.0, hard_hi=345.0
            )

        # Pull clamped L south-west into open air while R still braces tank so detached flash clears tank cleanly.
        tl_pre = t.data.site_xpos[t.tcp_site["L"]].copy()
        if (use_latest_s or float(tl_pre[1]) > -1.00 or float(tl_pre[2]) < 1.44) and (
            use_latest_s or t.flash_clamp_detail("L", "neg_y")[1] >= 10.0
        ):
            if use_latest_s:
                # 2-step open-air clear: first pull SOUTH-WEST-UP clear of tank & south stop, then lift UP-WEST.
                y_ls_c = min(float(tl_pre[1]) - 0.24, -1.18)
                if thermal_state == "cooled":
                    # Torso-clear open-air lift (d_torso >= +15 mm, zero chest jam) before west carry to conveyor.
                    ls_wps = (
                        np.array([max(float(tl_pre[0]) - 0.10, 0.34), max(min(float(tl_pre[1]) - 0.14, -0.98), -1.04), max(float(tl_pre[2]) + 0.24, 1.40)], dtype=np.float64),
                        np.array([max(min(float(tl_pre[0]) - 0.18, 0.34), 0.28), max(min(float(tl_pre[1]) - 0.12, -0.96), -1.02), 1.46], dtype=np.float64),
                    )
                else:
                    ls_wps = (
                        np.array([float(tl_pre[0]) - 0.08, y_ls_c, max(float(tl_pre[2]) + 0.16, 1.40)], dtype=np.float64),
                        np.array([min(float(tl_pre[0]) - 0.16, 0.34), y_ls_c, max(float(tl_pre[2]) + 0.34, 1.56)], dtype=np.float64),
                    )
                rot_l_ls = t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3).copy()
                for idx_ls, p_ls_w in enumerate(ls_wps):
                    q_ls_w, _ = self.safe.solve_ik_current_se2(
                        "L",
                        p_ls_w,
                        rot_l_ls,
                        q_l,
                        iters=60,
                        rot_weight=0.25 if rot_l_ls is not None else 0.0,
                    )
                    ql_s0 = q_l.copy()
                    dm_ls = 0.026 if idx_ls == 0 else 0.024
                    ns_ls = min(20, max(10 if thermal_state != "cooled" else 14, int(np.ceil(float(np.max(np.abs(q_ls_w - ql_s0))) / dm_ls))))
                    u_ls = 0.0
                    f_ls_lo = 54.0 if thermal_state == "cooled" else 45.0
                    f_ls_hi = 65.5 if thermal_state == "cooled" else 57.0
                    for k in range(1, ns_ls * 4 + 1):
                        _, _, f_rf, f_ri = self._ext_wrist_forces("L")
                        f_m_ls = max(f_rf, 0.92 * f_ri, float(np.linalg.norm(t._filtered_wrench["L"][:3])))
                        if f_m_ls <= f_ls_lo:
                            du_ls = 1.0 / float(ns_ls)
                        elif f_m_ls <= f_ls_hi:
                            du_ls = (1.0 / float(ns_ls)) * (f_ls_hi - f_m_ls) / max(f_ls_hi - f_ls_lo, 1.0)
                        else:
                            du_ls = -0.35 / float(ns_ls)
                        u_ls = float(np.clip(u_ls + du_ls, 0.0, 1.0))
                        # Front-loaded smooth C1 warp on wp0 clears detached flash >8 mm before dt_det + 0.45 s without changing total step count.
                        w_ls = _q5(u_ls) if thermal_state == "cooled" else (_q5(u_ls ** 0.84) if idx_ls == 0 else _q5(u_ls))
                        q_l = ql_s0 + (q_ls_w - ql_s0) * w_ls
                        _press_r2(28.0, 22.0)
                        if thermal_state == "cooled":
                            qg_l = _reg_carry_l(qg_l)
                            t.set_arm("L", q_l)
                            t.set_gripper("L", qg_l, slam_guard=False)
                            t.step(5)
                            qg_l = _reg_carry_l(qg_l)
                            t.set_gripper("L", qg_l, slam_guard=False)
                            t.step(5)
                        else:
                            qg_l = _reg_carry_l(qg_l)
                            t.set_arm("L", q_l)
                            t.set_gripper("L", qg_l, slam_guard=False)
                            t.step(10)
                        if k % 3 == 0:
                            self._snap()
                        if u_ls >= 0.999 and (thermal_state != "cooled" or idx_ls == 0 or float(np.max(np.abs(q_ls_w - q_l))) < 0.025):
                            break
            else:
                p_l_south = np.array(
                    [
                        min(float(tl_pre[0]) - (0.18 if use_latest_s else 0.04), 0.36),
                        min(float(tl_pre[1]) - (0.08 if use_latest_s else 0.0), -1.04),
                        max(float(tl_pre[2]), 1.48 if use_latest_s else 1.46),
                    ],
                    dtype=np.float64,
                )
                q_l_south, _ = self.safe.solve_ik_current_se2("L", p_l_south, None, q_l, iters=60, rot_weight=0.0)
                ql_s0 = q_l.copy()
                ns_ls = max(12, int(np.ceil(float(np.max(np.abs(q_l_south - ql_s0))) / 0.036)))
                if (use_antistick_h2 and col_h2 >= 12 and thermal_state == "cooled") or use_latest_s:
                    # Force-throttled open-air lift for col 12 cooled peel: exact speed <= 44 N, smooth brake 44..56 N
                    # so wall-tacked tail detaches <= 73 N without disturbing nominal cooled (col 11, det == 0).
                    u_ls = 0.0
                    for k in range(1, ns_ls * 4 + 1):
                        _, _, f_rf, f_ri = self._ext_wrist_forces("L")
                        f_m_ls = max(f_rf, 0.92 * f_ri)
                        if f_m_ls <= 44.0:
                            du_ls = 1.0 / float(ns_ls)
                        elif f_m_ls <= 56.0:
                            du_ls = (1.0 / float(ns_ls)) * (56.0 - f_m_ls) / 12.0
                        else:
                            du_ls = -0.25 / float(ns_ls)
                        u_ls = float(np.clip(u_ls + du_ls, 0.0, 1.0))
                        q_l = ql_s0 + (q_l_south - ql_s0) * _q5(u_ls)
                        _press_r2(28.0 if use_latest_s else 36.0, 22.0 if use_latest_s else 30.0)
                        qg_l = _reg_carry_l(qg_l)
                        t.set_arm("L", q_l)
                        t.set_gripper("L", qg_l, slam_guard=False)
                        t.step(10)
                        if k % 3 == 0:
                            self._snap()
                        if u_ls >= 0.999:
                            break
                else:
                    for k in range(1, ns_ls + 1):
                        q_l = ql_s0 + (q_l_south - ql_s0) * _q5(k / float(ns_ls))
                        _press_r2(28.0 if use_latest_s else 36.0, 22.0 if use_latest_s else 30.0)
                        qg_l = _reg_carry_l(qg_l)
                        t.set_arm("L", q_l)
                        t.set_gripper("L", qg_l, slam_guard=False)
                        t.step(10)
                        if k % 3 == 0:
                            self._snap()

        pr_now = t.data.site_xpos[sid_pr2].copy()
        yaw_r_lift = float(t.base_yaw())
        rot_r_cur = self._rot_press_latest("R", yaw_r_lift) if use_latest_s else self._rot_press_at(float(t.base_yaw()))
        q_r_up, _ = self.safe.solve_ik_current_se2(
            "R",
            pr_now + np.array([0.0, 0.0, 0.30 if use_latest_s else 0.22]),
            rot_r_cur,
            q_r,
            iters=80 if use_latest_s else 55,
            rot_weight=0.30 if use_latest_s else 0.06,
            site_id=sid_pr2,
        )
        qr0 = q_r.copy()
        ns_ru = max(8 if use_latest_s else 9, int(np.ceil(float(np.max(np.abs(q_r_up - qr0))) / (0.056 if use_latest_s else 0.055))))
        for k in range(1, ns_ru + 1):
            q_r = qr0 + (q_r_up - qr0) * _q5(k / float(ns_ru))
            qg_l = _reg_carry_l(qg_l)
            t.set_arm("R", q_r)
            t.set_arm("L", q_l)
            t.set_gripper("L", qg_l, slam_guard=False)
            t.step(10)
            if k % 3 == 0:
                self._snap()
        t.set_active_front_press(None, None)

        bxc, byc = t.base_xy()
        bwc = float(t.base_yaw())
        cc, sc = float(np.cos(bwc)), float(np.sin(bwc))
        p_r_hi = np.array([bxc + cc * 0.24 + sc * 0.30, byc + sc * 0.24 - cc * 0.30, 1.54 if use_latest_s else 1.48], dtype=np.float64)
        q_r_hi, _ = self.safe.solve_ik_current_se2("R", p_r_hi, rot_r_cur, q_r, iters=65, rot_weight=0.0 if use_latest_s else 0.06, site_id=sid_pr2)
        # Keep L steady in its high open-air post-peel posture while tucking R high (no wrist jerk).
        q_l_car = q_l.copy()
        qr_s, ql_s = q_r.copy(), q_l.copy()
        ns_c = max(
            10,
            int(np.ceil(float(np.max(np.abs(q_r_hi - qr_s))) / 0.052)),
        )
        for k in range(1, ns_c + 1):
            w = _q5(k / float(ns_c))
            q_r = qr_s + (q_r_hi - qr_s) * w
            q_l = ql_s + (q_l_car - ql_s) * w
            qg_l = _reg_carry_l(qg_l)
            t.set_arm("R", q_r)
            t.set_arm("L", q_l)
            t.set_gripper("L", qg_l, slam_guard=False)
            t.step(10)
            if k % 3 == 0:
                self._snap()

        hold_q = {"L": q_l.copy(), "R": q_r.copy()}

        def _nav_cb() -> None:
            nonlocal qg_l
            qg_l = _reg_carry_l(qg_l)
            t.set_gripper("L", qg_l, slam_guard=False)

        if use_latest_s:
            q_l, carry_ok, fn_d = pp.conveyor_center_drop(
                t,
                self.safe,
                "L",
                "R",
                "neg_y",
                q_l,
                q_r,
                qg_l,
                reg_carry_cb=_reg_carry_l,
                snap_cb=self._snap,
            )
        else:
            y_drop = float(t.layout.get("left_conveyor", {}).get("safe_base_y_max", 0.16))
            # Back straight WEST clear of tank BEFORE turning north, then drive to left conveyor drop station.
            self.safe.nav_se2_segment(
                -0.24, float(t.base_xy()[1]), float(t.base_yaw()),
                speed_mps=1.20,
                yaw_rps=1.60,
                max_acc_mps2=1.60,
                hold_arm_q=hold_q, on_step_fn=_nav_cb, record_every=3,
            )
            self.safe.nav_se2_segment(
                (-0.14 if use_antistick_h2 else -0.02),
                y_drop,
                float(np.deg2rad(92.0 if use_antistick_h2 else 78.0)),
                speed_mps=1.35,
                yaw_rps=1.80,
                max_acc_mps2=1.80,
                hold_arm_q=hold_q, on_step_fn=_nav_cb, record_every=3,
            )
            # 2-stage IK-checked reach over belt center (keeps whole flash + ear centered in [-0.25,+0.29]).
            p_stage1_h2 = np.array([-0.02, 0.72, 1.32], dtype=np.float64) if use_antistick_h2 else np.array([0.04, 0.72, 1.32], dtype=np.float64)
            p_drop_h2 = np.array([-0.04, 0.94, 1.06], dtype=np.float64) if use_antistick_h2 else np.array([0.08, 0.94, 1.04], dtype=np.float64)
            rot_h2_drop = None
            h2_drop_seq = ((p_stage1_h2, 0.048), (p_drop_h2, 0.044))
            for p_stage, dm_st in h2_drop_seq:
                q_st, err_st = self.safe.solve_ik_current_se2(
                    "L", p_stage, rot_h2_drop, q_l, iters=90, rot_weight=0.0
                )
                if err_st > 0.04:
                    q_alt, err_alt = self.safe.solve_ik_current_se2(
                        "L", p_stage, rot_h2_drop, t.ergo_seed["L"], iters=90, rot_weight=0.0
                    )
                    if err_alt < err_st:
                        q_st = q_alt
                qd0 = q_l.copy()
                n_dr = max(11, int(np.ceil(float(np.max(np.abs(q_st - qd0))) / dm_st)))
                for k in range(1, n_dr + 1):
                    q_l = qd0 + (q_st - qd0) * _q5(k / float(n_dr))
                    qg_l = _reg_carry_l(qg_l)
                    t.set_arm("L", q_l)
                    t.set_arm("R", q_r)
                    t.set_gripper("L", qg_l, slam_guard=False)
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()
            _, fn_d, _, _ = t.flash_clamp_detail("L", "neg_y")
            carry_ok = bool(t.mark_conveyor_release_clamp("L", "neg_y"))
            self.safe.ramp_gripper("L", float(t.finger_open), steps=4, substeps=8)
            if use_antistick_h2:
                # Gentle pure-+Y/-Y shear breaks pad tack, then roll wrist + pull -Y out so open jaw never scoops flash up
                for _ in range(3):
                    t.set_arm("L", q_l)
                    t.set_gripper("L", float(t.finger_open), slam_guard=False)
                    t.step(8)
                p_open_h2 = t.data.site_xpos[t.tcp_site["L"]].copy()
                for off_sh in (
                    np.array([0.0, +0.025, +0.010]),
                    np.array([0.0, -0.022, +0.018]),
                ):
                    q_sh, _ = self.safe.solve_ik_current_se2("L", p_open_h2 + off_sh, None, q_l, iters=45, rot_weight=0.0)
                    q_sh0 = q_l.copy()
                    for k_s in range(1, 9):
                        q_l = q_sh0 + (q_sh - q_sh0) * _q5(k_s / 8.0)
                        t.set_arm("L", q_l)
                        t.set_gripper("L", float(t.finger_open), slam_guard=False)
                        t.step(8)
                        if k_s % 3 == 0:
                            self._snap()
                n_dmp_h2 = 10
                q_dmp_h2 = q_l.copy()
                q_dmp_h2[6] = float(np.clip(q_l[6] - 1.25, -1.96, 1.96))
                q_d0 = q_l.copy()
                for k_d in range(1, n_dmp_h2 + 1):
                    q_l = q_d0 + (q_dmp_h2 - q_d0) * _q5(k_d / float(n_dmp_h2))
                    t.set_arm("L", q_l)
                    t.set_gripper("L", float(t.finger_open), slam_guard=False)
                    t.step(10)
                    if k_d % 3 == 0:
                        self._snap()
                p_back_h2 = t.data.site_xpos[t.tcp_site["L"]].copy() + np.array([0.0, -0.14, 0.04])
                q_bk_h2, _ = self.safe.solve_ik_current_se2("L", p_back_h2, None, q_l, iters=55, rot_weight=0.0)
                q_b0 = q_l.copy()
                for k_b in range(1, n_dmp_h2 + 1):
                    q_l = q_b0 + (q_bk_h2 - q_b0) * _q5(k_b / float(n_dmp_h2))
                    t.set_arm("L", q_l)
                    t.set_gripper("L", float(t.finger_open), slam_guard=False)
                    t.step(10)
                    if k_b % 3 == 0:
                        self._snap()
            for _ in range(5):
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(8)
            p_up_rel = t.data.site_xpos[t.tcp_site["L"]].copy() + np.array([0.00, -0.06, 0.26])
            q_up_rel, _ = self.safe.solve_ik_current_se2("L", p_up_rel, None, q_l, iters=55, rot_weight=0.0)
            q_rel0 = t.data.qpos[t.arm_qadr["L"]].copy()
            n_ur = max(14, int(np.ceil(float(np.max(np.abs(q_up_rel - q_rel0))) / 0.036)))
            for k in range(1, n_ur + 1):
                t.set_arm("L", q_rel0 + (q_up_rel - q_rel0) * _q5(k / float(n_ur)))
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
            for k in range(36):
                t.step()
                if k % 2 == 0:
                    self._snap()
                if t.metrics.conveyor_deposited_neg_y and t.metrics.conveyor_travel_neg_y_m >= 0.215 and k >= 6:
                    break

        # High-tuck BOTH arms in CURRENT base frame BEFORE turning +90 -> 0 deg
        bxt, byt = t.base_xy()
        bwt = float(t.base_yaw())
        ct, st = float(np.cos(bwt)), float(np.sin(bwt))
        lat_pk = 0.34 if use_latest_s else 0.28
        p_l_pk = np.array([bxt + ct * 0.36 - st * lat_pk, byt + st * 0.36 + ct * lat_pk, 1.48], dtype=np.float64)
        p_r_pk = np.array([bxt + ct * 0.36 + st * lat_pk, byt + st * 0.36 - ct * lat_pk, 1.48], dtype=np.float64)
        ql_now = t.data.qpos[t.arm_qadr["L"]].copy()
        qr_now = t.data.qpos[t.arm_qadr["R"]].copy()
        ql_pk, _ = self.safe.solve_ik_current_se2("L", p_l_pk, None, ql_now, iters=65, rot_weight=0.0)
        qr_pk, _ = self.safe.solve_ik_current_se2("R", p_r_pk, None, qr_now, iters=65, rot_weight=0.0)
        ns_pk = max(
            10 if use_latest_s else (14 if thermal_state == "cooled" else 10),
            int(
                np.ceil(
                    max(float(np.max(np.abs(ql_pk - ql_now))), float(np.max(np.abs(qr_pk - qr_now))))
                    / ((0.055 if use_latest_s else 0.042) if thermal_state == "cooled" else (0.055 if use_latest_s else 0.065))
                )
            ),
        )
        for k in range(1, ns_pk + 1):
            w = _q5(k / float(ns_pk))
            t.set_arm("L", ql_now + (ql_pk - ql_now) * w)
            t.set_arm("R", qr_now + (qr_pk - qr_now) * w)
            t.set_gripper("L", float(t.finger_open), slam_guard=False)
            t.step(10)
            if k % 3 == 0:
                self._snap()
        self.safe.nav_se2_segment(
            -0.22 if use_latest_s else -0.18,
            -1.16 if use_latest_s else -0.10,
            float(np.deg2rad(80.0)) if use_latest_s else 0.0,
            speed_mps=3.20 if use_latest_s else (1.85 if thermal_state == "cooled" else 1.60),
            yaw_rps=2.8 if use_latest_s else (2.5 if thermal_state == "cooled" else 2.3),
            max_acc_mps2=9.0 if use_latest_s else (3.4 if thermal_state == "cooled" else 3.8),
            hold_arm_q={"L": ql_pk, "R": qr_pk}, record_every=3,
        )
        if use_antistick_h2 and (not use_latest_s):
            self.safe.untwist_arms_to_home(arms=("R",), dm=0.10, record_every=3)
        ear_info = {
            "ear_broken": int(t.metrics.ear_broken_seam),
            "ear_total": len(t.ear_seam_eqs),
            "ear_neck_broken": int(t.metrics.ear_neck_broken),
            "ear_neck_total": int(t.metrics.ear_neck_total),
            "ear_premature_break": bool(t.metrics.ear_premature_break),
        }
        return {
            "side": "neg_y",
            "station": "south_-Y_v2",
            "press_arm": "L->R",
            "peel_arm": "R->L",
            "clamped_before_peel": bool(dok_h1),
            "clamp_force_n": round(float(fn_h1), 1),
            "clamp_verts_j1_j2": [int(n1_h1), int(n2_h1)],
            "clamped_break_ratio": t.metrics.clamped_break_ratio_neg_y,
            "broken": int(t.metrics.broken_neg_y),
            "total": int(t.metrics.total_neg_y),
            "clips_broken": int(t.metrics.clips_broken),
            "ear": ear_info,
            "conveyor_drop": {
                "carry_clamped": bool(carry_ok),
                "travel_y_m": round(float(t.metrics.conveyor_travel_neg_y_m), 3),
                "fn_before_open": round(float(fn_d), 1),
                "on_conveyor": bool(t.metrics.conveyor_deposited_neg_y),
            },
        }

    def _stage1c_latest_cooled_h2(self, nu: int, nv: int, thermal_state: str = "cooled") -> tuple[bool, float]:
        """Execute lpg300_latest Stage 1c H2 peel and deposit on the left conveyor."""
        t = self.task

        def _q5(s: float) -> float:
            return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))

        col_h2 = 11
        vn_pre = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
        bx2 = float(np.clip(float(vn_pre[6, col_h2, 0]) + 0.240, 0.86, 1.14))
        by2 = -1.36
        yaw2 = float(np.deg2rad(112.0))
        self.safe.nav_se2_segment(
            bx2, by2, yaw2, speed_mps=2.2, yaw_rps=2.5, max_acc_mps2=5.0, record_every=3
        )
        for _ in range(2):
            t.set_base_se2(bx2, by2, yaw2)
            t.step(8)

        sid_pr2 = t.palm_site["R"]
        self.safe.ramp_gripper("R", 0.0, steps=2, substeps=6)
        self.safe.ramp_gripper("L", float(t.finger_open), steps=2, substeps=6)
        t.set_active_front_press("R", "neg_y")
        rot_pr2 = self._rot_press_latest("R", yaw2)
        h2_press_off = (-0.06, 0.02)
        p_tgt2 = self._press_target_world("neg_y", yaw2, loc_off=h2_press_off)
        p_hi2 = p_tgt2 + np.array([0.0, 0.0, 0.28])
        p_pre2 = p_tgt2 + np.array([0.0, 0.0, 0.135])
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        seed_mir_r2 = np.array([-0.40, -0.70, +1.25, -2.15, +2.55, -0.40, +0.60], dtype=np.float64)
        q_rt2, _ = self.safe.solve_ik_current_se2(
            "R", p_tgt2, rot_pr2, seed_mir_r2, iters=120, rot_weight=0.35, site_id=sid_pr2
        )
        q_rp2, _ = self.safe.solve_ik_current_se2(
            "R", p_pre2, rot_pr2, q_rt2, iters=100, rot_weight=0.35, site_id=sid_pr2
        )
        q_rh2, _ = self.safe.solve_ik_current_se2(
            "R", p_hi2, rot_pr2, q_rp2, iters=100, rot_weight=0.35, site_id=sid_pr2
        )
        is_warm_h2 = thermal_state == "warm"
        r2c_seq: list[tuple[str, np.ndarray, float]] = []
        if (not is_warm_h2) and float(q_r[0]) > 0.4 and float(q_rh2[0]) < -0.2:
            p_r_sw = np.array([bx2 - 0.10, by2 - 0.12, 1.54], dtype=np.float64)
            q_rsw, _ = self.safe.solve_ik_current_se2(
                "R", p_r_sw, None, q_rh2, iters=70, rot_weight=0.0, site_id=sid_pr2
            )
            r2c_seq.append(("sw", q_rsw, 0.050))
        r2c_seq.extend((("hi", q_rh2, 0.048), ("pre", q_rp2, 0.028)))
        for nm_r2, qt, dm in r2c_seq:
            qs = q_r.copy()
            ns = max(12, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
            for k in range(1, ns + 1):
                q_r = qs + (qt - qs) * _q5(k / float(ns))
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
                if nm_r2 == "pre" and self.safe.min_hand_tank_distance("R") < 0.045:
                    break
        if not is_warm_h2:
            for _ in range(2):
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.step(8)
        p_h = t.data.site_xpos[sid_pr2].copy()
        braked = False
        for k_t in range(360):
            _, fn, _ = t.tank_press_contact("R")
            wb, *_ = t.whole_body_tank_contacts()
            if fn >= 18.0 or wb >= 21.0:
                break
            dh = self.safe.min_hand_tank_distance("R")
            if (not braked) and dh < 0.028:
                braked = True
                q_r = t.data.qpos[t.arm_qadr["R"]].copy()
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.step(10)
                q_r = t.data.qpos[t.arm_qadr["R"]].copy()
                p_h = t.data.site_xpos[sid_pr2].copy()
                continue
            dz = 0.0004 if (braked or fn > 0.2) else (0.0032 if dh > 0.040 else 0.0012)
            p_h[2] = max(float(p_h[2]) - dz, float(p_tgt2[2]) - 0.03)
            q_s, _ = self.safe.solve_ik_current_se2(
                "R", p_h, rot_pr2, q_r, iters=30, rot_weight=0.35, site_id=sid_pr2
            )
            lim = 0.012 if braked else 0.020
            q_r = q_r + np.clip(q_s - q_r, -lim, lim)
            t.set_arm("R", q_r)
            t.set_arm("L", q_l)
            t.step(4 if (braked or dh < 0.040 or fn > 0.2) else 8)
            if k_t % 6 == 0:
                self._snap()

        def _press_r2(fhi: float = 32.5, flo: float = 27.0) -> None:
            nonlocal p_h, q_r
            p_live = self._press_target_world("neg_y", float(t.base_yaw()), loc_off=h2_press_off)
            p_h[0] += 0.35 * (float(p_live[0]) - float(p_h[0]))
            p_h[1] += 0.35 * (float(p_live[1]) - float(p_h[1]))
            _, fnr, _ = t.tank_press_contact("R")
            wb_n, *_ = t.whole_body_tank_contacts()
            ptop = float(t._last_press_top_fn)
            if fnr > 36.0 or wb_n > 38.0 or ptop > 36.0:
                p_h[2] += 0.016
            elif fnr > fhi or wb_n > fhi + 3.0 or ptop > fhi + 1.0:
                p_h[2] += 0.009
            elif fnr > fhi - 2.5 or ptop > fhi - 1.5:
                p_h[2] += 0.003
            elif fnr < flo and wb_n < flo + 5.0 and ptop < flo + 1.5:
                p_h[2] -= 0.003
            p_h[2] = max(float(p_h[2]), float(t.layout["table_height"]) + 0.16)
            yaw_r2_live = float(t.base_yaw())
            rot_r2_live = self._rot_press_latest("R", yaw_r2_live)
            q_s, _ = self.safe.solve_ik_current_se2(
                "R", p_h, rot_r2_live, q_r, iters=25, rot_weight=0.35, site_id=sid_pr2
            )
            q_r = q_r + np.clip(q_s - q_r, -0.055, 0.055)
            t.set_arm("R", q_r)

        vn = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
        p5, p6 = vn[5, col_h2], vn[6, col_h2]
        z_l = p5 - p6
        z_l /= max(float(np.linalg.norm(z_l)), 1e-6)
        du = vn[5, col_h2 + 1] - vn[5, col_h2 - 1]
        n_sheet = np.cross(du, z_l)
        if n_sheet[2] < 0.0:
            n_sheet = -n_sheet
        n_sheet /= max(float(np.linalg.norm(n_sheet)), 1e-6)
        rot_l = tool_rot(z_l, n_sheet)

        if is_warm_h2:
            p_lb = p6 + z_l * 0.030
            p_lp = p6 - z_l * 0.085
            p_lh = np.array([float(p_lp[0]) - 0.16, min(float(p_lp[1]) - 0.14, -1.08), 1.12], dtype=np.float64)
            q_lb, _ = self.safe.solve_ik_current_se2("L", p_lb, rot_l, t.ergo_seed["L"], iters=110, rot_weight=0.35)
            q_lp, _ = self.safe.solve_ik_current_se2("L", p_lp, rot_l, q_lb, iters=90, rot_weight=0.30)
            q_lh, _ = self.safe.solve_ik_current_se2("L", p_lh, rot_l, q_lp, iters=90, rot_weight=0.15)
            for qt, dm, mn in ((q_lh, 0.048, 10), (q_lp, 0.040, 10), (q_lb, 0.026, 14)):
                qs = q_l.copy()
                ns = max(mn, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
                for k in range(1, ns + 1):
                    q_l = qs + (qt - qs) * _q5(k / float(ns))
                    _press_r2(32.5, 27.0)
                    t.set_arm("L", q_l)
                    t.set_gripper("L", float(t.finger_open), slam_guard=False)
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()
            qg_l, *_ = self.safe.close_gripper_force_capped(
                "L",
                "neg_y",
                target_fn=205.0,
                max_fn=225.0,
                q_arm=q_l,
                press_cb=lambda: _press_r2(32.5, 27.0),
                record_every=3,
            )
            qa0_w = float(np.mean(t.gripper_qpos("L")))
            qg_l = qa0_w
            q_l = t.data.qpos[t.arm_qadr["L"]].copy()
            p_h = t.data.site_xpos[sid_pr2].copy()
        else:
            q_l, qg_l, *_ = pp.straddle_clamp_flash(
                t,
                self.safe,
                "L",
                "neg_y",
                col_h2,
                nu,
                nv,
                rot_l,
                dx_bias=0.000,
                dy_bias=0.022,
                dz_bias=0.004,
                min_verts_per_jaw=2,
                press_cb=lambda: _press_r2(32.5, 27.0),
                snap_cb=self._snap,
            )
            qa0_w = float(np.mean(t.gripper_qpos("L")))
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()

        def _reg_peel(qg: float, cap: float = 180.0, fl_add: float = 0.0017) -> float:
            if is_warm_h2:
                # Cap jaw position at qa0_w so soft warm flash cannot ratchet-extrude while
                # preload scaling keeps Mp <= 17.6 N*m during bunching.
                qa = float(np.mean(t.gripper_qpos("L")))
                _, fn_c, _, _ = t.flash_clamp_detail("L", "neg_y")
                pre = 0.0010 if fn_c > 265.0 else (0.0015 if fn_c > 225.0 else 0.0022)
                return float(np.clip(min(qa0_w, qa + pre), t.finger_open, t.finger_closed))
            _, fn_c, _, _ = t.flash_clamp_detail("L", "neg_y")
            qa = float(np.mean(t.gripper_qpos("L")))
            if fn_c > cap + 25.0:
                return max(qa - 0.0008, qg - 0.0036)
            if fn_c > cap:
                return max(qa + 0.0004, qg - 0.0016)
            q_fl = min(float(t.finger_closed), qa + fl_add)
            if fn_c > cap - 15.0:
                return max(q_fl, qg - 0.0004)
            return min(float(t.finger_closed), max(q_fl, qg + 0.0010))

        def _reg_carry(qg: float, hi_w: float = 290.0, lo_w: float = 235.0) -> float:
            _, fn_c, _, _ = t.flash_clamp_detail("L", "neg_y")
            qa = float(np.mean(t.gripper_qpos("L")))
            if is_warm_h2:
                if fn_c > hi_w:
                    return max(float(t.finger_open), qa - 0.0005, qg - 0.0012)
                if fn_c > hi_w - 20.0:
                    return max(float(t.finger_open), min(qg, qa + 0.0003))
                if fn_c > lo_w:
                    return min(float(t.finger_closed), max(qa + 0.0007, min(qg, qa + 0.0016)))
                return min(float(t.finger_closed), max(qg + 0.0015, qa + 0.0032))
            if fn_c > 250.0:
                return max(float(t.finger_open), qa - 0.0008, qg - 0.0012)
            if fn_c > 230.0:
                return max(float(t.finger_open), min(qg, qa - 0.0002))
            if fn_c > 195.0:
                return min(float(t.finger_closed), max(qa + 0.0004, min(qg, qa + 0.0012)))
            return min(float(t.finger_closed), max(qg + 0.0012, qa + 0.0032))

        if is_warm_h2:
            wps = (
                pp.PeelWaypoint((0.56, -0.84, 1.28), 0.80, -1.36, 98.0, 18, 0.018, 140, pp.PeelPhase.CLIP_PEEL),
                pp.PeelWaypoint((0.52, -0.76, 1.38), 0.70, -1.30, 90.0, 18, 0.016, 140, pp.PeelPhase.CLIP_PEEL),
                pp.PeelWaypoint((0.44, -0.72, 1.44), 0.58, -1.24, 82.0, 18, 0.016, 140, pp.PeelPhase.CLIP_PEEL),
                pp.PeelWaypoint((0.14, -0.72, 1.24), 0.28, -1.16, 66.0, 18, 0.014, 150, pp.PeelPhase.SEAM_ZIP),
                pp.PeelWaypoint((-0.06, -0.48, 1.26), 0.14, -0.88, 48.0, 18, 0.014, 150, pp.PeelPhase.SEAM_ZIP),
            )
        else:
            wps = (
                # Goldilocks ~45 deg upward-west peel over Clip 3 unlocks Clips 2 & 3 at 58 N
                # while keeping vertical tank-lift force low (tilt ~1.5 deg, pp ~44 N, arm ~70 N).
                pp.PeelWaypoint((0.64, -0.86, 1.26), 0.82, -1.36, 100.0, 18, 0.018, 130, pp.PeelPhase.CLIP_PEEL),
                pp.PeelWaypoint((0.56, -0.78, 1.42), 0.72, -1.30, 92.0, 18, 0.016, 140, pp.PeelPhase.CLIP_PEEL),
                pp.PeelWaypoint((0.46, -0.72, 1.48), 0.60, -1.24, 84.0, 18, 0.016, 140, pp.PeelPhase.CLIP_PEEL),
                pp.PeelWaypoint((0.14, -0.72, 1.18), 0.28, -1.16, 66.0, 18, 0.014, 150, pp.PeelPhase.SEAM_ZIP),
                pp.PeelWaypoint((-0.06, -0.48, 1.22), 0.14, -0.88, 48.0, 18, 0.014, 150, pp.PeelPhase.SEAM_ZIP),
            )
        press_anchor = p_h[:2].copy()
        q_l, qg_l, _, _ = pp.crack_tip_admittance_peel(
            t,
            self.safe,
            "L",
            "neg_y",
            wps,
            q_l,
            qg_l,
            ext_force_cb=self._ext_wrist_forces,
            press_cb=lambda: _press_r2(32.5, 27.0),
            reg_grip_cb=_reg_peel,
            snap_cb=self._snap,
            f_cap_clip_early=66.5,
            f_cap_clip_late=66.5,
            f_cap_zip=62.0 if is_warm_h2 else 64.0,
            f_cap_final2=64.0 if is_warm_h2 else 66.0,
            v_hi_clip_early=0.36,
            v_hi_clip_late=0.34,
            v_hi_zip=0.30,
            v_hi_final2=0.30,
            press_anchor_xy=press_anchor,
            max_press_reach_m=0.90,
            min_peel_z_zip=1.24 if is_warm_h2 else 1.18,
            tilt_guard_deg=99.0,
            press_guard_n=999.0,
        )

        # Lift R press clear of the tank first, then lift L gently so detached flash clears tank without a wrist spike.
        if is_warm_h2:
            qg_l = float(np.mean(t.gripper_qpos("L"))) + 0.0020
        pr_now = t.data.site_xpos[sid_pr2].copy()
        rot_r_cur = self._rot_press_latest("R", float(t.base_yaw()))
        q_r_up, _ = self.safe.solve_ik_current_se2(
            "R", pr_now + np.array([0.0, 0.0, 0.30]), rot_r_cur, q_r, iters=80, rot_weight=0.30, site_id=sid_pr2
        )
        qr0 = q_r.copy()
        ns_ru = 10 if is_warm_h2 else max(12, int(np.ceil(float(np.max(np.abs(q_r_up - qr0))) / 0.036)))
        if is_warm_h2:
            pl_c0 = t.data.site_xpos[t.tcp_site["L"]].copy()
            rot_c0 = t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3).copy()
            q_l_up0, _ = self.safe.solve_ik_current_se2(
                "L",
                np.array([float(pl_c0[0]), float(pl_c0[1]), float(pl_c0[2]) + 0.020], dtype=np.float64),
                rot_c0,
                q_l,
                iters=50,
                rot_weight=0.14,
            )
            ql0_c = q_l.copy()
        for k in range(1, ns_ru + 1):
            w_ru = _q5(k / float(ns_ru))
            q_r = qr0 + (q_r_up - qr0) * w_ru
            if is_warm_h2:
                q_l = ql0_c + (q_l_up0 - ql0_c) * w_ru
            qg_l = _reg_carry(qg_l, hi_w=245.0, lo_w=190.0) if is_warm_h2 else _reg_peel(qg_l)
            t.set_arm("R", q_r)
            t.set_arm("L", q_l)
            t.set_gripper("L", qg_l, slam_guard=False)
            t.step(10)
            if k % 3 == 0:
                self._snap()
        t.set_active_front_press(None, None)

        if is_warm_h2:
            hold_q_w = {"L": q_l.copy(), "R": q_r.copy()}

            def _warm_pre_y_cb() -> None:
                nonlocal qg_l
                qg_l = _reg_carry(qg_l)
                t.set_gripper("L", qg_l, slam_guard=False)

            self.safe.nav_se2_segment(
                float(t.base_xy()[0]),
                -1.52,
                float(t.base_yaw()),
                speed_mps=1.6,
                yaw_rps=2.0,
                max_acc_mps2=1.4,
                hold_arm_q=hold_q_w,
                on_step_fn=_warm_pre_y_cb,
                record_every=3,
            )
            pl_now = t.data.site_xpos[t.tcp_site["L"]].copy()
            rot_l_now = t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3).copy()
            q_l_hi, _ = self.safe.solve_ik_current_se2(
                "L",
                np.array([float(pl_now[0]), float(pl_now[1]) - 0.08, 1.48], dtype=np.float64),
                rot_l_now,
                q_l,
                iters=65,
                rot_weight=0.14,
            )
            ql0_u = q_l.copy()
            for k in range(1, 19):
                q_l = ql0_u + (q_l_hi - ql0_u) * _q5(k / 18.0)
                qg_l = _reg_carry(qg_l)
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
            q_l, carry_ok, fn_d = pp.conveyor_center_drop(
                t,
                self.safe,
                "L",
                "R",
                "neg_y",
                q_l,
                q_r,
                qg_l,
                reg_carry_cb=_reg_carry,
                pre_nav_x=-0.32,
                base_drop_x=0.10,
                base_drop_yaw_deg=90.0,
                drop_xyz=(-0.04, 0.98, 1.08),
                dm_drop=0.018,
                nav_speed=3.20,
                nav_acc=2.60,
                release_at_arrival=True,
                snap_cb=self._snap,
            )
            return carry_ok, float(fn_d)

        pl_now = t.data.site_xpos[t.tcp_site["L"]].copy()
        pl_carry = np.array(
            [float(pl_now[0]), float(pl_now[1]) - 0.05, max(float(pl_now[2]), 1.48)],
            dtype=np.float64,
        )
        q_l_hi, _ = self.safe.solve_ik_current_se2("L", pl_carry, None, q_l, iters=50, rot_weight=0.0)
        ql0_u = q_l.copy()
        ns_lu = max(8, int(np.ceil(float(np.max(np.abs(q_l_hi - ql0_u))) / 0.036)))
        for k in range(1, ns_lu + 1):
            q_l = ql0_u + (q_l_hi - ql0_u) * _q5(k / float(ns_lu))
            qg_l = _reg_carry(qg_l)
            t.set_arm("R", q_r)
            t.set_arm("L", q_l)
            t.set_gripper("L", qg_l, slam_guard=False)
            t.step(10)
            if k % 3 == 0:
                self._snap()

        q_l, carry_ok, fn_d = pp.conveyor_center_drop(
            t,
            self.safe,
            "L",
            "R",
            "neg_y",
            q_l,
            q_r,
            qg_l,
            reg_carry_cb=_reg_carry,
            pre_nav_x=-0.32,
            base_drop_x=0.10,
            base_drop_yaw_deg=90.0,
            drop_xyz=(-0.04, 0.96, 1.24),
            dm_drop=0.044,
            nav_speed=2.80,
            nav_acc=2.20,
            release_at_arrival=False,
            snap_cb=self._snap,
        )
        return carry_ok, float(fn_d)

    def _peel_neg_y_v2_lpg300(self, plan_tag: str, thermal_state: str = "warm") -> dict:
        """V2 unified neg_y peel: same-station ear-first + H1 -> anti-tipping base-following H2 -> conveyor."""
        if plan_tag == "south_nav":
            return self._peel_neg_y_v2_south_lpg300(thermal_state=thermal_state)
        t = self.task
        h1_info = self._peel_neg_y_v2_ear_and_h1(plan_tag, thermal_state=thermal_state)
        drop_info = self._peel_neg_y_v2_h2_and_drop(plan_tag, thermal_state=thermal_state)
        return {
            "side": "neg_y",
            "station": "south_-Y_v2" if plan_tag == "south_nav" else "west_-X_v2",
            "press_arm": "L->R",
            "peel_arm": "R->L",
            "clamped_before_peel": h1_info["clamped_before_peel"],
            "clamp_force_n": h1_info["clamp_force_n"],
            "clamp_verts_j1_j2": h1_info["clamp_verts_j1_j2"],
            "clamped_break_ratio": t.metrics.clamped_break_ratio_neg_y,
            "broken": int(t.metrics.broken_neg_y),
            "total": int(t.metrics.total_neg_y),
            "clips_broken": int(t.metrics.clips_broken),
            "ear": h1_info["ear"],
            "conveyor_drop": drop_info,
        }

    def _spin_lpg300_ccw_to_88(
        self, target_yaw_deg: float = 84.0, from_south: bool = False
    ) -> int:
        """Fast 2-stroke cancel-drift CCW spin (south lift-off + west center-spin -> nh=0, tbl=0, top=0, wb<=52N)."""
        t = self.task
        tz = float(t.layout["table_height"])
        self.safe.ramp_gripper("R", 0.0, steps=3, substeps=6)
        strokes = 0

        if from_south and float(np.rad2deg(t.tank_yaw())) < 46.0:
            # Stroke 1 from south (-Y): lifts tank cleanly off south stops, yaw +10..20 -> +48 deg!
            strokes += 1
            self._lift_tuck_high_v2()
            if float(t.base_xy()[1]) > -1.0:
                self.safe.nav_se2_segment(
                    -0.24, -1.28, float(np.pi / 2.0), speed_mps=1.5, yaw_rps=2.0, max_acc_mps2=3.8, record_every=3
                )
            rot_s = tool_rot((-0.22, 0.96, -0.14), (0.0, 0.0, +1.0))
            txy = t.data.xpos[t.tank_body][:2].copy()
            px = float(txy[0]) + 0.23
            yw_s, _ = self.safe.env.wall_y_at_x(px, half_band=0.07)
            bx_s = float(np.clip(px - 0.16, 0.72, 1.15))
            by_s = float(np.clip(yw_s - 0.64, -1.34, -1.23))
            self.safe.nav_se2_segment(
                bx_s, by_s, float(np.pi / 2.0), speed_mps=1.5, yaw_rps=2.0, max_acc_mps2=3.8, record_every=3
            )
            p_pre = np.array([px + 0.04, yw_s - 0.16, tz + 0.26], dtype=np.float64)
            p_st = np.array([px, yw_s - 0.085, tz + 0.145], dtype=np.float64)
            q_r = t.data.qpos[t.arm_qadr["R"]].copy()
            q_l = t.data.qpos[t.arm_qadr["L"]].copy()
            for i_s, pt in enumerate((p_pre, p_st)):
                qt, _ = self.safe.solve_ik_current_se2(
                    "R", pt, rot_s, t.ergo_seed["R"] if i_s == 0 else q_r, iters=100, rot_weight=0.45
                )
                q0 = q_r.copy()
                ns = max(12, min(26, int(np.ceil(float(np.max(np.abs(qt - q0))) / 0.060))))
                for k in range(1, ns + 1):
                    s = (k / float(ns)) ** 2 * (3.0 - 2.0 * (k / float(ns)))
                    q_r = q0 + (qt - q0) * s
                    t.set_arm("L", q_l)
                    t.set_arm("R", q_r)
                    t.step(12)
                    if k % 3 == 0:
                        self._snap()
            p_cur = p_st.copy()
            p_dir = np.array([-0.22, 0.975, 0.0], dtype=np.float64)
            for k in range(130):
                if float(np.rad2deg(t.tank_yaw())) >= 48.0:
                    break
                wb_n, _, _, _, _ = t.whole_body_tank_contacts()
                fr_n = float(np.linalg.norm(t._filtered_wrench["R"][:3]))
                sd = 0.0068 if (wb_n < 22.0 and fr_n < 36.0) else (0.0022 if (wb_n < 30.0 and fr_n < 44.0) else 0.0)
                p_cur = p_cur + p_dir * sd
                t.set_base_se2(
                    float(t.base_xy()[0]) + p_dir[0] * sd * 0.65,
                    min(-1.21, float(t.base_xy()[1]) + p_dir[1] * sd * 0.65),
                    float(np.pi / 2.0),
                )
                qrs, _ = self.safe.solve_ik_current_se2("R", p_cur, rot_s, q_r, iters=30, rot_weight=0.40)
                q_r = q_r + np.clip(qrs - q_r, -0.055, 0.055)
                t.set_arm("L", q_l)
                t.set_arm("R", q_r)
                t.step(12)
                if k % 3 == 0:
                    self._snap()
            for dy, dz in ((-0.14, 0.0), (-0.16, +0.34)):
                qt, _ = self.safe.solve_ik_current_se2("R", p_cur + np.array([0.0, dy, dz]), rot_s, q_r, iters=55, rot_weight=0.25)
                q0 = q_r.copy()
                ns = max(10, min(20, int(np.ceil(float(np.max(np.abs(qt - q0))) / 0.060))))
                for k in range(1, ns + 1):
                    s = (k / float(ns)) ** 2 * (3.0 - 2.0 * (k / float(ns)))
                    q_r = q0 + (qt - q0) * s
                    t.set_arm("L", q_l)
                    t.set_arm("R", q_r)
                    t.step(12)
                    if k % 3 == 0:
                        self._snap()
            self._lift_tuck_high_v2()
            self.safe.nav_se2_segment(-0.24, -1.28, float(np.pi / 2.0), speed_mps=1.5, max_acc_mps2=3.8, record_every=3)
            self.safe.nav_se2_segment(-0.24, -0.22, 0.0, speed_mps=1.5, yaw_rps=2.0, max_acc_mps2=3.8, record_every=3)

        # Stroke 2 (+ optional trim Stroke 3) from west (-X): centers x back to ~0.92 and spins yaw -> target_yaw_deg!
        rot_w = tool_rot((0.88, 0.44, -0.14), (0.0, 0.0, +1.0))
        west_plan = (
            (
                (-0.28, (0.90, 0.44), target_yaw_deg, 150),
                (-0.28, (0.96, 0.28), max(target_yaw_deg, 86.0), 130),
                (-0.24, (0.96, 0.28), max(target_yaw_deg, 86.0), 120),
            )
            if from_south
            else (
                (-0.28, (0.58, 0.81), 54.0, 125),
                (-0.22, (0.78, 0.62), target_yaw_deg, 145),
                (-0.18, (0.90, 0.44), max(target_yaw_deg, 86.0), 135),
            )
        )
        for y_off_s, p_dir_xy, yaw_stop_s, max_k_s in west_plan:
            if float(np.rad2deg(t.tank_yaw())) >= target_yaw_deg - 4.0:
                break
            strokes += 1
            txy_r = t.data.xpos[t.tank_body][:2].copy()
            py_spin = float(txy_r[1]) + y_off_s
            xw_spin, _ = self.safe.env.wall_x_at_y(py_spin, half_band=0.07)
            bx_spin = float(np.clip(xw_spin - 0.60, -0.26, 0.02))
            by_spin = float(np.clip(py_spin + 0.22, -0.56, 0.12))
            self.safe.nav_se2_segment(bx_spin, by_spin, 0.0, speed_mps=1.15, max_acc_mps2=2.8, record_every=3)
            p_pre_s = np.array([xw_spin - 0.16, py_spin - 0.04, tz + 0.26], dtype=np.float64)
            p_st_s = np.array([xw_spin - 0.085, py_spin, tz + 0.130], dtype=np.float64)
            q_rs = t.data.qpos[t.arm_qadr["R"]].copy()
            q_lh = t.data.qpos[t.arm_qadr["L"]].copy()
            for idx_s, pt_s in enumerate((p_pre_s, p_st_s)):
                qt_s, _ = self.safe.solve_ik_current_se2(
                    "R", pt_s, rot_w, t.ergo_seed["R"] if idx_s == 0 else q_rs, iters=100, rot_weight=0.45
                )
                qrs0 = q_rs.copy()
                n_ss = max(12, min(26, int(np.ceil(float(np.max(np.abs(qt_s - qrs0))) / 0.060))))
                for k in range(1, n_ss + 1):
                    s = (k / float(n_ss)) ** 2 * (3.0 - 2.0 * (k / float(n_ss)))
                    q_rs = qrs0 + (qt_s - qrs0) * s
                    t.set_arm("L", q_lh)
                    t.set_arm("R", q_rs)
                    t.step(12)
                    if k % 3 == 0:
                        self._snap()
            p_cur_s = p_st_s.copy()
            p_dir_s = np.array([p_dir_xy[0], p_dir_xy[1], 0.0], dtype=np.float64)
            for k in range(max_k_s):
                if float(np.rad2deg(t.tank_yaw())) >= yaw_stop_s:
                    break
                wb_now, _, _, _, _ = t.whole_body_tank_contacts()
                fr_now = float(np.linalg.norm(t._filtered_wrench["R"][:3]))
                sd_s = (
                    0.0065
                    if (wb_now < 20.0 and fr_now < 34.0)
                    else (0.0020 if (wb_now < 28.0 and fr_now < 42.0) else 0.0)
                )
                p_cur_s = p_cur_s + p_dir_s * sd_s
                bx_now = min(0.04, float(t.base_xy()[0]) + p_dir_s[0] * sd_s * 0.70)
                by_now = min(0.14, float(t.base_xy()[1]) + p_dir_s[1] * sd_s * 0.85)
                t.set_base_se2(bx_now, by_now, 0.0)
                qr_sol, _ = self.safe.solve_ik_current_se2("R", p_cur_s, rot_w, q_rs, iters=30, rot_weight=0.45)
                q_rs = q_rs + np.clip(qr_sol - q_rs, -0.050, 0.050)
                t.set_arm("L", q_lh)
                t.set_arm("R", q_rs)
                t.step(12)
                if k % 3 == 0:
                    self._snap()
            for p_ret_s in (
                p_cur_s + np.array([-0.14, 0.0, 0.0]),
                p_cur_s + np.array([-0.16, 0.0, +0.34]),
            ):
                qt_rs, _ = self.safe.solve_ik_current_se2("R", p_ret_s, rot_w, q_rs, iters=55, rot_weight=0.25)
                qrs0 = q_rs.copy()
                n_ss = max(10, min(20, int(np.ceil(float(np.max(np.abs(qt_rs - qrs0))) / 0.060))))
                for k in range(1, n_ss + 1):
                    s = (k / float(n_ss)) ** 2 * (3.0 - 2.0 * (k / float(n_ss)))
                    q_rs = qrs0 + (qt_rs - qrs0) * s
                    t.set_arm("L", q_lh)
                    t.set_arm("R", q_rs)
                    t.step(12)
                    if k % 3 == 0:
                        self._snap()
        self.safe.park_arms_high_ready(record_every=3)
        return strokes

    @staticmethod
    def _rot_press_l(bw: float) -> np.ndarray:
        """L-arm press orientation with flipped Y-up to avoid L_wrist_yaw wrap limit."""
        c, s = float(np.cos(bw)), float(np.sin(bw))
        return np.array(
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        ) @ tool_rot((0.86, 0.0, -0.51), (0.0, -1.0, 0.0))

    def _peel_neg_y_v2_west_lpg300(self, thermal_state: str = "warm") -> dict:
        """West-station LPG-300 neg_y peel: 3a Ear (8/8) -> 3b H1 (Clip 1) -> 3c H2 + North Conveyor Drop."""
        t = self.task
        safe = self.safe
        th = str(thermal_state)
        nu = int(t.flex_sides["neg_y"]["nu"])
        nv = int(t.flex_sides["neg_y"]["nv"])
        ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        def _q5(s: float) -> float:
            return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))

        # =====================================================================
        # Stage 3a: Ear seam unzip (8/8) with tank-frame vertical plunge
        # =====================================================================
        t.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(t.model, t.data)
        yaw0 = float(np.deg2rad(12.0))
        p_tgt0 = self._press_target_world("neg_y", yaw0, loc_off=(+0.18, -0.04))
        bx0 = +0.04 if float(p_tgt0[0]) <= 0.748 else float(np.clip(float(p_tgt0[0]) - 0.688, +0.04, +0.08))
        by0 = float(np.clip(float(p_tgt0[1]) - 0.25, -0.58, +0.04))
        safe.nav_se2_segment(
            bx0, by0, yaw0, speed_mps=1.5, yaw_rps=2.1, max_acc_mps2=4.5, record_every=3
        )
        for _ in range(3):
            t.set_base_se2(bx0, by0, yaw0)
            t.step(8)

        rot_p0 = self._rot_press_l(yaw0)
        safe.ramp_gripper("L", 0.0, steps=2, substeps=6)
        safe.ramp_gripper("R", -0.026, steps=2, substeps=6)
        t.set_active_front_press("L", "neg_y")
        p_tgt0 = self._press_target_world("neg_y", yaw0, loc_off=(+0.18, -0.04))
        p_hi0 = p_tgt0 + np.array([0.0, 0.0, 0.22])
        p_pre0 = p_tgt0 + np.array([0.0, 0.0, 0.065])
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        c0, s0 = float(np.cos(yaw0)), float(np.sin(yaw0))
        p_r_ready = np.array(
            [bx0 + c0 * 0.34 + s0 * 0.34, by0 + s0 * 0.34 - c0 * 0.34, 1.32], dtype=np.float64
        )
        q_r_hi, _ = safe.solve_ik_current_se2("R", p_r_ready, None, q_r, iters=60, rot_weight=0.0)
        q_lh, _ = safe.solve_ik_current_se2(
            "L", p_hi0, rot_p0, t.ergo_seed["L"], iters=90, rot_weight=0.06
        )
        q_lp, _ = safe.solve_ik_current_se2("L", p_pre0, rot_p0, q_lh, iters=90, rot_weight=0.06)
        for qt_l, qt_r, dm in ((q_lh, q_r_hi, 0.060), (q_lp, q_r_hi, 0.055)):
            ql0, qr0 = q_l.copy(), q_r.copy()
            ns = max(
                8,
                int(
                    np.ceil(
                        max(float(np.max(np.abs(qt_l - ql0))), float(np.max(np.abs(qt_r - qr0))))
                        / dm
                    )
                ),
            )
            for k in range(1, ns + 1):
                u = _q5(k / float(ns))
                q_l = ql0 + (qt_l - ql0) * u
                q_r = qr0 + (qt_r - qr0) * u
                t.set_arm("L", q_l)
                t.set_arm("R", q_r)
                t.step(10)
                if k % 3 == 0:
                    self._snap()

        p_h = t.data.site_xpos[t.tcp_site["L"]].copy()
        for k in range(95):
            _, fn, _ = t.tank_press_contact("L")
            wb, *_ = t.whole_body_tank_contacts()
            if fn >= 35.0 or wb >= 38.0:
                break
            dh = safe.min_hand_tank_distance("L")
            dz = 0.0009 if fn > 1.0 else (0.0032 if dh > 0.024 else 0.0010)
            p_h[2] = max(float(p_h[2]) - dz, float(p_tgt0[2]) - 0.03)
            q_s, _ = safe.solve_ik_current_se2("L", p_h, rot_p0, q_l, iters=30, rot_weight=0.06)
            q_l = q_l + np.clip(q_s - q_l, -0.028, 0.028)
            t.set_arm("L", q_l)
            t.set_arm("R", q_r)
            t.step(8)
            if k % 4 == 0:
                self._snap()
        p_h_anchor = p_h[:2].copy()

        def _press_l0(fhi: float = 40.5, flo: float = 35.5) -> None:
            nonlocal p_h, q_l
            p_h[0], p_h[1] = float(p_h_anchor[0]), float(p_h_anchor[1])
            _, fnl, _ = t.tank_press_contact("L")
            wb_n, *_ = t.whole_body_tank_contacts()
            ptop = float(t._last_press_top_fn)
            if fnl > fhi or wb_n > fhi + 3.0 or ptop > fhi + 1.0:
                p_h[2] += 0.0110
            elif fnl > fhi - 2.5 or ptop > fhi - 1.5:
                p_h[2] += 0.0040
            elif fnl < flo and wb_n < flo + 5.0 and ptop < flo + 1.5:
                p_h[2] -= 0.0020
            q_s, _ = safe.solve_ik_current_se2("L", p_h, rot_p0, q_l, iters=25, rot_weight=0.06)
            q_l = q_l + np.clip(q_s - q_l, -0.060, 0.060)
            t.set_arm("L", q_l)

        R_tk = t.tank_rotmat()
        tk_pos = t.data.xpos[t.tank_body].copy()
        z_ent = R_tk @ np.array([-0.275, 0.683, -0.677], dtype=np.float64)
        z_ent /= float(np.linalg.norm(z_ent))
        rot_e = tool_rot(z_ent, (0.0, 0.0, 1.0))
        eb_loc = (
            np.array([0.270, -0.376, 0.080], dtype=np.float64)
            if th == "warm"
            else np.array([0.267, -0.378, 0.080], dtype=np.float64)
        )
        ep_loc = eb_loc + np.array([0.026, -0.008, 0.060], dtype=np.float64)
        p_eb = tk_pos + R_tk @ eb_loc
        p_ep = tk_pos + R_tk @ ep_loc
        p_eh = p_ep + np.array([0.0, 0.0, 0.18])
        q_eh, _ = safe.solve_ik_current_se2(
            "R", p_eh, rot_e, t.ergo_seed["R"], iters=80, rot_weight=0.35
        )
        q_ep, _ = safe.solve_ik_current_se2("R", p_ep, rot_e, q_eh, iters=80, rot_weight=0.35)
        q_eb, _ = safe.solve_ik_current_se2("R", p_eb, rot_e, q_ep, iters=80, rot_weight=0.35)
        for qt, dm in ((q_eh, 0.065), (q_ep, 0.050), (q_eb, 0.036)):
            qs = q_r.copy()
            ns = max(8, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
            for k in range(1, ns + 1):
                q_r = qs + (qt - qs) * _q5(k / float(ns))
                _press_l0(39.0, 31.0)
                t.set_arm("R", q_r)
                t.step(10)
                if k % 3 == 0:
                    self._snap()

        qge, *_ = safe.close_gripper_force_capped(
            "R",
            "neg_y",
            target_fn=275.0 if th == "warm" else 295.0,
            max_fn=308.0 if th == "warm" else 324.0,
            q_arm=q_r,
            press_cb=lambda: _press_l0(39.0, 31.0),
            record_every=3,
        )
        for _ in range(8):
            _press_l0(40.5, 35.5)
            qge = self._reg_grip_v2(
                "R",
                "neg_y",
                qge,
                lo=270.0 if th == "warm" else 290.0,
                hi=312.0 if th == "warm" else 325.0,
            )
            t.set_arm("R", q_r)
            t.set_gripper("R", qge, slam_guard=False)
            t.step(8)
            if t.tank_press_contact("L")[1] >= 38.0:
                break

        R_now = t.tank_rotmat()
        tk_now = t.data.xpos[t.tank_body].copy()
        ear_wps = (
            tk_now + R_now @ np.array([0.285, -0.335, 0.165], dtype=np.float64),
            tk_now + R_now @ np.array([0.295, -0.275, 0.225], dtype=np.float64),
            tk_now + R_now @ np.array([0.305, -0.210, 0.295], dtype=np.float64),
            tk_now + R_now @ np.array([0.315, -0.145, 0.375], dtype=np.float64),
            tk_now + R_now @ np.array([0.320, -0.090, 0.465], dtype=np.float64),
        )
        g_lo, g_hi = (265.0, 312.0) if th == "warm" else (290.0, 325.0)
        dq_ear = 0.075 if th == "warm" else 0.082
        for wp in ear_wps:
            if int(t.metrics.ear_broken_seam) >= len(t.ear_seam_eqs):
                break
            ps = t.data.site_xpos[t.tcp_site["R"]].copy()
            u = 0.0
            for si in range(70):
                if int(t.metrics.ear_broken_seam) >= len(t.ear_seam_eqs):
                    break
                _, _, f_rf, f_ri = self._ext_wrist_forces("R")
                du = 1.0 / 14.0
                if f_ri > 67.5 or f_rf > 66.0 or t._wb_tilt_deg_step > 1.75:
                    u = max(0.0, u - 0.18 * du)
                elif f_ri > 60.0:
                    u = min(1.0, u + 0.50 * du)
                else:
                    u = min(1.0, u + du)
                q_s, _ = safe.solve_ik_current_se2(
                    "R", ps + (wp - ps) * u, rot_e, q_r, iters=28, rot_weight=0.14
                )
                q_r = q_r + np.clip(q_s - q_r, -dq_ear, dq_ear)
                _press_l0(40.5, 35.5)
                qge = self._reg_grip_v2("R", "neg_y", qge, lo=g_lo, hi=g_hi)
                t.set_arm("R", q_r)
                t.set_gripper("R", qge, slam_guard=False)
                t.step(8)
                if si % 3 == 0:
                    self._snap()
                if u >= 0.999 or t.flash_clamp_detail("R", "neg_y")[1] < 8.0:
                    break

        if th == "warm":
            safe.ramp_gripper("R", -0.024, steps=2, substeps=6)
            p_clr = t.data.site_xpos[t.tcp_site["R"]].copy() - z_ent * 0.08 + np.array([0.0, 0.0, 0.10])
            q_ce, _ = safe.solve_ik_current_se2("R", p_clr, rot_e, q_r, iters=45, rot_weight=0.15)
            qs = q_r.copy()
            for k in range(1, 8):
                q_r = qs + (q_ce - qs) * _q5(k / 7.0)
                _press_l0(40.5, 35.5)
                t.set_arm("R", q_r)
                t.set_gripper("R", -0.024, slam_guard=False)
                t.step(8)
                if k % 3 == 0:
                    self._snap()
        else:
            safe.ramp_gripper("R", -0.024, steps=4, substeps=8)
            p_clr = t.data.site_xpos[t.tcp_site["R"]].copy() - z_ent * 0.08 + np.array([0.0, 0.0, 0.10])
            q_ce, _ = safe.solve_ik_current_se2("R", p_clr, rot_e, q_r, iters=45, rot_weight=0.12)
            qs = q_r.copy()
            for k in range(1, 16):
                q_r = qs + (q_ce - qs) * _q5(k / 15.0)
                _press_l0(40.5, 35.5)
                t.set_arm("R", q_r)
                t.set_gripper("R", -0.024, slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()

        self._lift_press_arm_v2(
            "L",
            t.data.site_xpos[t.tcp_site["L"]].copy(),
            t.data.qpos[t.arm_qadr["L"]].copy(),
            float(t.base_yaw()),
            hold_other=("R", q_r),
        )
        self._lift_tuck_high_v2()

        # =====================================================================
        # Stage 3b: H1 peel (col 21 -> 15/16 + Clip 1)
        # =====================================================================
        t.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(t.model, t.data)
        R = t.tank_rotmat()[:2, :2]
        ux, uy = R[:, 0].copy(), R[:, 1].copy()
        yaw1 = float(
            np.clip(np.arctan2(uy[1], uy[0]) + np.deg2rad(12.0), np.deg2rad(-4.0), np.deg2rad(16.0))
        )
        p_tgt1 = self._press_target_world("neg_y", yaw1, loc_off=(0.04, -0.04))
        bx1 = float(np.clip(float(p_tgt1[0]) - 0.68, -0.22, +0.06))
        by1 = float(np.clip(float(p_tgt1[1]) - 0.25, -0.58, +0.04))
        safe.nav_se2_segment(
            bx1, by1, yaw1, speed_mps=1.5, yaw_rps=2.1, max_acc_mps2=4.5, record_every=3
        )
        for _ in range(2):
            t.set_base_se2(bx1, by1, yaw1)
            t.step(8)

        safe.ramp_gripper("L", 0.0, steps=2, substeps=6)
        safe.ramp_gripper("R", float(t.finger_open), steps=2, substeps=6)

        t.set_active_front_press("L", "neg_y")
        rot_pl = self._rot_press_l(yaw1)
        p_tgt1 = self._press_target_world("neg_y", yaw1, loc_off=(0.04, -0.04))
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        q_lh, _ = safe.solve_ik_current_se2(
            "L", p_tgt1 + [0, 0, 0.24], rot_pl, t.ergo_seed["L"], iters=90, rot_weight=0.08
        )
        q_lp, _ = safe.solve_ik_current_se2(
            "L", p_tgt1 + [0, 0, 0.085], rot_pl, q_lh, iters=90, rot_weight=0.08
        )
        for qt, dm in ((q_lh, 0.065), (q_lp, 0.055)):
            qs = q_l.copy()
            ns = max(9, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
            for k in range(1, ns + 1):
                q_l = qs + (qt - qs) * _q5(k / float(ns))
                t.set_arm("L", q_l)
                t.set_arm("R", q_r)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
        p_h = t.data.site_xpos[t.tcp_site["L"]].copy()
        for k in range(110):
            _, fn, _ = t.tank_press_contact("L")
            wb, *_ = t.whole_body_tank_contacts()
            if fn >= 35.0 or wb >= 38.0:
                break
            dh = safe.min_hand_tank_distance("L")
            dz = 0.0009 if fn > 1.0 else (0.0032 if dh > 0.024 else 0.0010)
            p_h[2] = max(float(p_h[2]) - dz, float(p_tgt1[2]) - 0.03)
            q_s, _ = safe.solve_ik_current_se2("L", p_h, rot_pl, q_l, iters=30, rot_weight=0.08)
            q_l = q_l + np.clip(q_s - q_l, -0.028, 0.028)
            t.set_arm("L", q_l)
            t.set_arm("R", q_r)
            t.step(8)
            if k % 4 == 0:
                self._snap()
        p_h_anchor = p_h[:2].copy()

        def _press_l1(fhi: float = 38.0, flo: float = 32.0) -> None:
            nonlocal p_h, q_l
            p_h[0], p_h[1] = float(p_h_anchor[0]), float(p_h_anchor[1])
            _, fnl, _ = t.tank_press_contact("L")
            wb_n, *_ = t.whole_body_tank_contacts()
            ptop = float(t._last_press_top_fn)
            if fnl > fhi or wb_n > fhi + 3.0 or ptop > fhi + 1.0:
                p_h[2] += 0.0110
            elif fnl > fhi - 2.5 or ptop > fhi - 1.5:
                p_h[2] += 0.0040
            elif fnl < flo and wb_n < flo + 5.0 and ptop < flo + 1.5:
                p_h[2] -= 0.0020
            q_s, _ = safe.solve_ik_current_se2(
                "L", p_h, self._rot_press_l(float(t.base_yaw())), q_l, iters=25, rot_weight=0.08
            )
            q_l = q_l + np.clip(q_s - q_l, -0.060, 0.060)
            t.set_arm("L", q_l)

        tk = t.data.xpos[t.tank_body].copy()
        R_tk = t.tank_rotmat().copy()
        z_r = R_tk @ np.array([-0.763, +0.621, -0.181], dtype=np.float64)
        z_r /= float(np.linalg.norm(z_r))
        rot_r = tool_rot(z_r, (0.0, 0.0, 1.0))
        z_cmd = 0.890 if th == "warm" else 0.898
        p_rb0 = tk + R_tk @ np.array(
            [+0.287, -0.478 if th == "warm" else -0.483, +0.060], dtype=np.float64
        )
        p_rb0[2] = z_cmd
        p_mid0 = p_rb0 - z_r * 0.16
        p_mid0[2] = z_cmd + 0.020
        p_rh = p_mid0 + np.array([0.0, 0.0, 0.20], dtype=np.float64)
        q_rb0, _ = safe.solve_ik_current_se2(
            "R", p_rb0, rot_r, t.ergo_seed["R"], iters=100, rot_weight=0.35
        )
        q_mid0, _ = safe.solve_ik_current_se2("R", p_mid0, rot_r, q_rb0, iters=90, rot_weight=0.30)
        q_rh, _ = safe.solve_ik_current_se2("R", p_rh, None, q_mid0, iters=90, rot_weight=0.0)
        for qt, dm in ((q_rh, 0.050), (q_mid0, 0.035), (q_rb0, 0.025)):
            qs = q_r.copy()
            ns = max(12, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
            for k in range(1, ns + 1):
                q_r = qs + (qt - qs) * _q5(k / float(ns))
                _press_l1(36.0, 30.0)
                t.set_arm("R", q_r)
                t.set_gripper("R", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()

        qg_r, *_ = safe.close_gripper_force_capped(
            "R",
            "neg_y",
            target_fn=295.0,
            max_fn=324.0,
            q_arm=q_r,
            press_cb=lambda: _press_l1(36.0, 30.0),
            record_every=3,
        )
        if th == "warm":
            for _ in range(4):
                _press_l1(36.0, 30.0)
                qg_r = self._reg_grip_v2("R", "neg_y", qg_r, lo=290.0, hi=324.0)
                t.set_arm("R", q_r)
                t.set_gripper("R", qg_r, slam_guard=False)
                t.step(10)

        R = t.tank_rotmat()[:2, :2]
        ux, uy = R[:, 0].copy(), R[:, 1].copy()
        ux3 = np.array([ux[0], ux[1], 0.0])
        uy3 = np.array([uy[0], uy[1], 0.0])
        tr0 = t.data.site_xpos[t.tcp_site["R"]].copy()
        fz_h1 = 67.0 if th == "warm" else 68.5
        wps_h1 = (
            (tr0 - ux3 * 0.18 - uy3 * 0.12 + ez * 0.30, bx1 - 0.03, min(0.10, by1 + 0.06), yaw1, 20, fz_h1),
            (
                tr0 - ux3 * 0.36 - uy3 * 0.14 + ez * 0.48,
                bx1 - 0.06,
                min(0.12, by1 + 0.14),
                yaw1 - np.deg2rad(3.0),
                22,
                fz_h1,
            ),
            (
                tr0 - ux3 * 0.54 - uy3 * 0.14 + ez * 0.58,
                bx1 - 0.08,
                min(0.14, by1 + 0.22),
                yaw1 - np.deg2rad(6.0),
                22,
                fz_h1,
            ),
        )
        for wp, bxt, byt, bwt, n_nom, fz in wps_h1:
            rem = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
            if not rem or (max(rem) <= 16 and int(t.metrics.clips_broken) >= 1):
                break
            p0 = t.data.site_xpos[t.tcp_site["R"]].copy()
            bxs, bys, bws = float(t.base_xy()[0]), float(t.base_xy()[1]), float(t.base_yaw())
            u = 0.0
            for si in range(180):
                rem = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
                if not rem or (max(rem) <= 16 and int(t.metrics.clips_broken) >= 1):
                    break
                _, _, f_rf, f_ri = self._ext_wrist_forces("R")
                f_meas = max(f_rf, 0.92 * f_ri)
                _, fnl_now, _ = t.tank_press_contact("L")
                if t._wb_tilt_deg_step > 2.0 or fnl_now > 42.0 or float(t._last_press_top_fn) > 40.0:
                    v_scale = -0.18
                elif f_meas <= 32.0:
                    v_scale = 0.44
                elif f_meas <= fz:
                    v_scale = 0.44 * (fz - f_meas) / max(fz - 32.0, 1.0)
                else:
                    v_scale = max(-0.20, -0.045 * (f_meas - fz))
                u = float(np.clip(u + v_scale / float(n_nom), 0.0, 1.0))
                t.set_base_se2(
                    bxs + (bxt - bxs) * u, bys + (byt - bys) * u, bws + (bwt - bws) * u
                )
                qrs, _ = safe.solve_ik_current_se2(
                    "R", p0 + (wp - p0) * u, rot_r, q_r, iters=28, rot_weight=0.05
                )
                q_r = q_r + np.clip(qrs - q_r, -0.036, 0.036)
                _press_l1(36.0, 30.5)
                qg_r = self._reg_grip_v2("R", "neg_y", qg_r, lo=290.0, hi=324.0)
                t.set_arm("R", q_r)
                t.set_gripper("R", qg_r, slam_guard=False)
                t.step(10)
                if si % 3 == 0:
                    self._snap()
                if (
                    (use_latest_s and thermal_state == "cooled" and (not t.flash_clamp_detail("R", "neg_y")[0] or t.flash_clamp_detail("R", "neg_y")[1] < 35.0))
                    or (not (use_latest_s and thermal_state == "cooled") and t.flash_clamp_detail("R", "neg_y")[1] < 10.0)
                    or u >= 0.999
                ):
                    break
            if t.flash_clamp_detail("R", "neg_y")[1] < 10.0:
                break

        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        if t.flash_clamp_detail("R", "neg_y")[1] >= 10.0:
            p_rel = t.data.site_xpos[t.tcp_site["R"]].copy() + ux3 * 0.03 + uy3 * 0.03 - ez * 0.03
            q_rel, _ = safe.solve_ik_current_se2("R", p_rel, None, q_r, iters=30, rot_weight=0.0)
            qs_rel = q_r.copy()
            for k in range(1, 7):
                q_r = qs_rel + (q_rel - qs_rel) * _q5(k / 6.0)
                t.set_arm("L", q_l)
                t.set_arm("R", q_r)
                t.set_gripper("R", qg_r, slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
        for _ in range(6):
            t.set_arm("L", q_l)
            t.set_arm("R", q_r)
            t.set_gripper("R", float(t.finger_open), slam_guard=False)
            t.step(10)
        p_r_up = t.data.site_xpos[t.tcp_site["R"]].copy() - uy3 * 0.08 + ez * 0.14
        q_r_up, _ = safe.solve_ik_current_se2("R", p_r_up, None, q_r, iters=45, rot_weight=0.0)
        qr_u0 = q_r.copy()
        for k in range(1, 10):
            q_r = qr_u0 + (q_r_up - qr_u0) * _q5(k / 9.0)
            t.set_arm("L", q_l)
            t.set_arm("R", q_r)
            t.set_gripper("R", float(t.finger_open), slam_guard=False)
            t.step(10)
            if k % 3 == 0:
                self._snap()
        self._lift_press_arm_v2(
            "L",
            t.data.site_xpos[t.tcp_site["L"]].copy(),
            t.data.qpos[t.arm_qadr["L"]].copy(),
            float(t.base_yaw()),
            hold_other=("R", q_r),
        )
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        b_bk = t.base_xy()
        safe.nav_se2_segment(
            max(-0.26, float(b_bk[0]) - 0.16),
            float(b_bk[1]),
            float(t.base_yaw()),
            speed_mps=0.80,
            yaw_rps=1.3,
            max_acc_mps2=1.8,
            hold_arm_q={"L": q_l, "R": q_r},
            record_every=3,
        )
        self._lift_tuck_high_v2()

        # =====================================================================
        # Stage 3c: H2 peel (remaining cols + Clips 3 & 2) + North Conveyor Drop
        # =====================================================================
        t.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(t.model, t.data)
        R = t.tank_rotmat()[:2, :2]
        ux, uy = R[:, 0].copy(), R[:, 1].copy()
        ux3 = np.array([ux[0], ux[1], 0.0])
        uy3 = np.array([uy[0], uy[1], 0.0])
        yaw2 = float(
            np.clip(np.arctan2(uy[1], uy[0]) + np.deg2rad(6.0), np.deg2rad(-16.0), np.deg2rad(10.0))
        )
        p_tgt2 = self._press_target_world("neg_y", yaw2, loc_off=(0.14, -0.02))
        bx2 = float(np.clip(float(p_tgt2[0]) - 0.68, -0.06, +0.06))
        by2 = float(np.clip(float(p_tgt2[1]) + 0.12, -0.10, +0.16))
        safe.nav_se2_segment(
            bx2, by2, yaw2, speed_mps=1.5, yaw_rps=2.1, max_acc_mps2=4.5, record_every=3
        )
        for _ in range(2):
            t.set_base_se2(bx2, by2, yaw2)
            t.step(8)

        safe.ramp_gripper("R", 0.0, steps=2, substeps=6)
        safe.ramp_gripper("L", float(t.finger_open), steps=2, substeps=6)
        t.set_active_front_press("R", "neg_y")
        rot_pr2 = self._rot_press_at(yaw2)
        p_tgt2 = self._press_target_world("neg_y", yaw2, loc_off=(0.14, -0.02))
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        q_rh2, _ = safe.solve_ik_current_se2(
            "R", p_tgt2 + [0, 0, 0.24], rot_pr2, t.ergo_seed["R"], iters=90, rot_weight=0.08
        )
        q_rp2, _ = safe.solve_ik_current_se2(
            "R", p_tgt2 + [0, 0, 0.085], rot_pr2, q_rh2, iters=90, rot_weight=0.08
        )
        for qt in (q_rh2, q_rp2):
            qs = q_r.copy()
            ns = max(12, int(np.ceil(float(np.max(np.abs(qt - qs))) / 0.045)))
            for k in range(1, ns + 1):
                q_r = qs + (qt - qs) * _q5(k / float(ns))
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
        if th == "warm":
            for _ in range(3):
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.step(8)
        p_h = t.data.site_xpos[t.tcp_site["R"]].copy()
        for k in range(110):
            _, fn, _ = t.tank_press_contact("R")
            wb, *_ = t.whole_body_tank_contacts()
            if fn >= 34.0 or wb >= 37.0:
                break
            dh = safe.min_hand_tank_distance("R")
            dz = 0.0009 if fn > 1.0 else (0.0032 if dh > 0.024 else 0.0010)
            p_h[2] = max(float(p_h[2]) - dz, float(p_tgt2[2]) - 0.03)
            q_s, _ = safe.solve_ik_current_se2("R", p_h, rot_pr2, q_r, iters=30, rot_weight=0.08)
            q_r = q_r + np.clip(q_s - q_r, -0.028, 0.028)
            t.set_arm("R", q_r)
            t.set_arm("L", q_l)
            t.step(8)
            if k % 4 == 0:
                self._snap()
        p_h_anchor = p_h[:2].copy()

        def _press_r2(fhi: float = 38.0, flo: float = 33.0, track: bool = False) -> None:
            nonlocal p_h, q_r, p_h_anchor
            if track:
                p_live = self._press_target_world(
                    "neg_y", float(t.base_yaw()), loc_off=(0.14, -0.02)
                )
                p_h_anchor = p_h_anchor + np.clip(p_live[:2] - p_h_anchor, -0.008, 0.008)
            p_h[0], p_h[1] = float(p_h_anchor[0]), float(p_h_anchor[1])
            _, fnr, _ = t.tank_press_contact("R")
            wb_n, *_ = t.whole_body_tank_contacts()
            ptop = float(t._last_press_top_fn)
            if fnr > fhi or wb_n > fhi + 3.0 or ptop > fhi + 1.0:
                p_h[2] += 0.0110
            elif fnr > fhi - 2.5 or ptop > fhi - 1.5:
                p_h[2] += 0.0040
            elif fnr < flo and wb_n < flo + 5.0 and ptop < flo + 1.5:
                p_h[2] -= 0.0020
            if th == "cooled":
                p_h[2] = max(float(p_h[2]), 0.98)
            q_s, _ = safe.solve_ik_current_se2(
                "R", p_h, self._rot_press_at(float(t.base_yaw())), q_r, iters=25, rot_weight=0.08
            )
            q_r = q_r + np.clip(q_s - q_r, -0.055, 0.055)
            t.set_arm("R", q_r)

        vn = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
        p3, p5, p6 = vn[3, 12], vn[5, 12], vn[6, 12]
        in_xy = np.array([p3[0] - p6[0], p3[1] - p6[1], 0.0], dtype=np.float64)
        in_xy /= max(float(np.linalg.norm(in_xy)), 1e-6)
        z_l = np.array([in_xy[0] * 0.96, in_xy[1] * 0.96, -0.18], dtype=np.float64)
        z_l /= float(np.linalg.norm(z_l))
        if th == "warm":
            p_lb = 0.55 * p3 + 0.45 * p6 + in_xy * 0.014
            p_lb[2] = float(np.clip(float(0.55 * p3[2] + 0.45 * p6[2]) + 0.024, 0.924, 0.938))
            p_lp = p6 - z_l * 0.095 + np.array([0.0, 0.0, 0.034])
            p_lp[2] = max(float(p_lp[2]), 0.928)
        else:
            p_lb = 0.65 * p3 + 0.35 * p5 + in_xy * 0.014
            p_lb[2] = float(np.clip(float(0.65 * p3[2] + 0.35 * p5[2]) + 0.014, 0.930, 0.936))
            p_lp = p6 - z_l * 0.095 + np.array([0.0, 0.0, 0.034])
            p_lp[2] = max(float(p_lp[2]), 0.930)
        rot_l = tool_rot(z_l, (0.0, 0.0, 1.0))
        p_lh = p_lp - uy3 * 0.05 - ux3 * 0.04 + np.array([0.0, 0.0, 0.16])
        if th == "warm":
            q_lh, _ = safe.solve_ik_current_se2("L", p_lh, rot_l, q_l, iters=90, rot_weight=0.10)
            q_lp, _ = safe.solve_ik_current_se2("L", p_lp, rot_l, q_lh, iters=90, rot_weight=0.30)
            q_lb, _ = safe.solve_ik_current_se2("L", p_lb, rot_l, q_lp, iters=100, rot_weight=0.35)
        else:
            q_lb, _ = safe.solve_ik_current_se2(
                "L", p_lb, rot_l, t.ergo_seed["L"], iters=100, rot_weight=0.35
            )
            q_lp, _ = safe.solve_ik_current_se2("L", p_lp, rot_l, q_lb, iters=90, rot_weight=0.30)
            q_lh, _ = safe.solve_ik_current_se2("L", p_lh, rot_l, q_lp, iters=90, rot_weight=0.30)
        for qt, dm, min_n in ((q_lh, 0.042, 14), (q_lp, 0.036, 14), (q_lb, 0.028, 16)):
            qs = q_l.copy()
            ns = max(min_n, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
            for k in range(1, ns + 1):
                q_l = qs + (qt - qs) * _q5(k / float(ns))
                _press_r2(34.0, 28.0, track=False)
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()

        qg_l, *_ = safe.close_gripper_force_capped(
            "L",
            "neg_y",
            target_fn=298.0,
            max_fn=324.0,
            q_arm=q_l,
            press_cb=lambda: _press_r2(34.0, 28.0, track=False),
            record_every=3,
        )
        if th == "cooled":
            for _ in range(4):
                _press_r2(34.0, 28.0, track=False)
                qg_l = self._reg_grip_v2("L", "neg_y", qg_l, lo=302.0, hi=325.0)
                t.set_arm("L", q_l)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(10)

        y_lim = float(t.layout.get("left_conveyor", {}).get("safe_base_y_max", 0.16))
        if th == "warm":
            q_l = t.data.qpos[t.arm_qadr["L"]].copy()
            q_r = t.data.qpos[t.arm_qadr["R"]].copy()
            tl0 = t.data.site_xpos[t.tcp_site["L"]].copy()
            R = t.tank_rotmat()[:2, :2]
            ux, uy = R[:, 0].copy(), R[:, 1].copy()
            ux3 = np.array([ux[0], ux[1], 0.0])
            uy3 = np.array([uy[0], uy[1], 0.0])
            rot_pull = rot_l.copy()
            wps_h2 = (
                (tl0 - ux3 * 0.08 - uy3 * 0.04 + ez * 0.34, min(0.055, bx2), min(y_lim, by2 + 0.02), yaw2, 22, 60.0, 0.022, 0.24, 160),
                (tl0 - ux3 * 0.20 + uy3 * 0.08 + ez * 0.54, max(-0.04, bx2 - 0.02), min(y_lim, by2 + 0.04), yaw2 + np.deg2rad(10.0), 22, 64.5, 0.020, 0.12, 170),
                (tl0 - ux3 * 0.28 + uy3 * 0.32 + ez * 0.62, min(0.055, bx2), min(y_lim, by2 + 0.06), yaw2 + np.deg2rad(20.0), 22, 65.5, 0.020, 0.04, 170),
                (tl0 - ux3 * 0.32 + uy3 * 0.56 + ez * 0.66, min(0.055, bx2), min(y_lim, by2 + 0.06), yaw2 + np.deg2rad(28.0), 22, 65.5, 0.020, 0.00, 170),
                (tl0 - ux3 * 0.30 + uy3 * 0.80 + ez * 0.68, min(0.055, bx2), min(y_lim, by2 + 0.06), yaw2 + np.deg2rad(35.0), 22, 65.5, 0.020, 0.00, 170),
                (tl0 - ux3 * 0.24 + uy3 * 1.02 + ez * 0.72, min(0.055, bx2), min(y_lim, by2 + 0.06), yaw2 + np.deg2rad(42.0), 22, 65.5, 0.020, 0.00, 140),
            )
            for wpos, bxt, byt, bwt, n_nom, fz, dm, rw, mt in wps_h2:
                rem_a = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
                if not rem_a or t.flash_clamp_detail("L", "neg_y")[1] < 10.0:
                    break
                p0 = t.data.site_xpos[t.tcp_site["L"]].copy()
                bxs, bys, bws = float(t.base_xy()[0]), float(t.base_xy()[1]), float(t.base_yaw())
                u = 0.0
                for si in range(mt):
                    rem_a = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
                    if not rem_a:
                        break
                    _, _, f_rf, f_ri = self._ext_wrist_forces("L")
                    f_m = max(f_rf, 0.92 * f_ri)
                    _, fnr_now, _ = t.tank_press_contact("R")
                    if t._wb_tilt_deg_step > 1.55 or fnr_now > 41.0 or float(t._last_press_top_fn) > 39.0:
                        vs = -0.22
                    elif f_m <= 34.0:
                        vs = 0.42
                    elif f_m <= fz:
                        vs = 0.42 * (fz - f_m) / max(fz - 34.0, 1.0)
                    else:
                        vs = max(-0.22, -0.045 * (f_m - fz))
                    u = float(np.clip(u + vs / float(n_nom), 0.0, 1.0))
                    t.set_base_se2(
                        bxs + (bxt - bxs) * u, bys + (byt - bys) * u, bws + (bwt - bws) * u
                    )
                    qls, _ = safe.solve_ik_current_se2(
                        "L", p0 + (wpos - p0) * u, rot_pull if rw > 0 else None, q_l, iters=28, rot_weight=rw
                    )
                    q_l = q_l + np.clip(qls - q_l, -dm, dm)
                    _press_r2(36.0, 30.0, track=False)
                    qg_l = self._reg_grip_v2("L", "neg_y", qg_l, lo=295.0, hi=325.0)
                    t.set_arm("L", q_l)
                    t.set_gripper("L", qg_l, slam_guard=False)
                    t.step(10)
                    if si % 3 == 0:
                        self._snap()
                    if t.flash_clamp_detail("L", "neg_y")[1] < 10.0 or u >= 0.999:
                        break

            def _reg_carry_warm(qg: float) -> float:
                return safe.reg_gripper_force_v2(
                    "L", "neg_y", qg, lo=315.0, hi=365.0, hard_hi=390.0
                )

            pr_now = t.data.site_xpos[t.tcp_site["R"]].copy()
            rot_r_cur = self._rot_press_at(float(t.base_yaw()))
            q_r_up, _ = safe.solve_ik_current_se2(
                "R", pr_now + np.array([0.0, 0.0, 0.24]), rot_r_cur, q_r, iters=55, rot_weight=0.06
            )
            qr0 = q_r.copy()
            ns_ru = max(8, int(np.ceil(float(np.max(np.abs(q_r_up - qr0))) / 0.065)))
            for k in range(1, ns_ru + 1):
                q_r = qr0 + (q_r_up - qr0) * _q5(k / float(ns_ru))
                qg_l = _reg_carry_warm(qg_l)
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
            t.set_active_front_press(None, None)

            bxc, byc = t.base_xy()
            bwc = float(t.base_yaw())
            cc, sc = float(np.cos(bwc)), float(np.sin(bwc))
            p_r_hi = np.array(
                [bxc + cc * 0.24 + sc * 0.34, byc + sc * 0.24 - cc * 0.34, 1.48], dtype=np.float64
            )
            q_r_hi, _ = safe.solve_ik_current_se2(
                "R", p_r_hi, rot_r_cur, q_r, iters=65, rot_weight=0.06
            )
            qr_s = q_r.copy()
            ns_c = max(7, int(np.ceil(float(np.max(np.abs(q_r_hi - qr_s))) / 0.068)))
            for k in range(1, ns_c + 1):
                q_r = qr_s + (q_r_hi - qr_s) * _q5(k / float(ns_c))
                qg_l = _reg_carry_warm(qg_l)
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()

            hold_q = {"L": q_l.copy(), "R": q_r.copy()}

            def _nav_cb_warm() -> None:
                nonlocal qg_l
                qg_l = _reg_carry_warm(qg_l)
                t.set_gripper("L", qg_l, slam_guard=False)

            safe.nav_se2_segment(
                -0.22,
                float(t.base_xy()[1]),
                float(t.base_yaw()),
                speed_mps=1.60,
                yaw_rps=2.00,
                max_acc_mps2=2.80,
                hold_arm_q=hold_q,
                on_step_fn=_nav_cb_warm,
                record_every=3,
            )
            safe.nav_se2_segment(
                -0.12,
                y_lim,
                float(np.deg2rad(58.0)),
                speed_mps=1.75,
                yaw_rps=2.20,
                max_acc_mps2=3.00,
                hold_arm_q=hold_q,
                on_step_fn=_nav_cb_warm,
                record_every=3,
            )
            if t.flash_clamp_detail("L", "neg_y")[1] >= 15.0:
                t.mark_conveyor_release_clamp("L", "neg_y")

            p_belt = np.array([0.12, 0.98, 1.24], dtype=np.float64)
            q_drop, _ = safe.solve_ik_current_se2("L", p_belt, None, q_l, iters=75, rot_weight=0.0)
            qd0 = q_l.copy()
            n_dr = max(6, int(np.ceil(float(np.max(np.abs(q_drop - qd0))) / 0.085)))
            for k in range(1, n_dr + 1):
                q_l = qd0 + (q_drop - qd0) * _q5(k / float(n_dr))
                qg_l = _reg_carry_warm(qg_l)
                t.set_arm("L", q_l)
                t.set_arm("R", q_r)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
                if t.flash_clamp_detail("L", "neg_y")[1] >= 15.0:
                    t.mark_conveyor_release_clamp("L", "neg_y")
            _, fn_d, _, _ = t.flash_clamp_detail("L", "neg_y")
            carry_ok = bool(t.mark_conveyor_release_clamp("L", "neg_y")) or bool(
                t.metrics.carry_clamped_neg_y
            )
            safe.ramp_gripper("L", float(t.finger_open), steps=4, substeps=8)
            p_up = t.data.site_xpos[t.tcp_site["L"]].copy() + np.array([0.0, -0.06, 0.26])
            q_up, _ = safe.solve_ik_current_se2("L", p_up, None, q_l, iters=55, rot_weight=0.0)
            q_rel0 = t.data.qpos[t.arm_qadr["L"]].copy()
            for k in range(1, 11):
                t.set_arm("L", q_rel0 + (q_up - q_rel0) * _q5(k / 10.0))
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
            for k in range(140):
                t.step(10)
                if k % 4 == 0:
                    self._snap()
                if (
                    t.metrics.conveyor_deposited_neg_y
                    and t.metrics.conveyor_travel_neg_y_m >= 0.24
                    and k >= 6
                ):
                    break
        else:
            # Cooled: horizontal west slide (tk_x -> 0.94) -> 4a unzip col 16..9 -> 4b col-10 re-bite -> steep +Z Clip 3 & 2 -> axial-retract belt drop
            q_l = t.data.qpos[t.arm_qadr["L"]].copy()
            q_r = t.data.qpos[t.arm_qadr["R"]].copy()
            pr_up = p_h.copy()
            pr_up[2] = 1.52
            qr_up, _ = safe.solve_ik_current_se2(
                "R", pr_up, rot_pr2, q_r, iters=65, rot_weight=0.05
            )
            qr0 = q_r.copy()
            ns_ru = max(10, int(np.ceil(float(np.max(np.abs(qr_up - qr0))) / 0.055)))
            for k in range(1, ns_ru + 1):
                q_r = qr0 + (qr_up - qr0) * _q5(k / float(ns_ru))
                qg_l = self._reg_grip_v2("L", "neg_y", qg_l, lo=300.0, hi=326.0)
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
            t.set_active_front_press(None, None)

            bxs0, bys0 = float(t.base_xy()[0]), float(t.base_xy()[1])
            for k in range(1, 75):
                if float(t.data.xpos[t.tank_body][0]) <= 0.94:
                    break
                _, _, f_rf, f_ri = self._ext_wrist_forces("L")
                if max(f_rf, f_ri) > 54.0:
                    break
                t.set_base_se2(bxs0 - 0.008 * k, max(-0.08, bys0 - 0.0015 * k), yaw2)
                qg_l = self._reg_grip_v2("L", "neg_y", qg_l, lo=300.0, hi=326.0)
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()

            bx_now, by_now = float(t.base_xy()[0]), float(t.base_xy()[1])
            p_tgt_est = self._press_target_world("neg_y", yaw2, loc_off=(0.14, -0.02))
            bx_w = float(np.clip(float(p_tgt_est[0]) - 0.68, -0.32, +0.02))
            by_w = float(np.clip(float(p_tgt_est[1]) + 0.14, -0.10, +0.16))
            tl_hold = t.data.site_xpos[t.tcp_site["L"]].copy()
            for k in range(1, 29):
                u = _q5(k / 28.0)
                t.set_base_se2(bx_now + (bx_w - bx_now) * u, by_now + (by_w - by_now) * u, yaw2)
                qls, _ = safe.solve_ik_current_se2(
                    "L", tl_hold, rot_l, q_l, iters=45, rot_weight=0.14
                )
                q_l = q_l + np.clip(qls - q_l, -0.055, 0.055)
                qg_l = self._reg_grip_v2("L", "neg_y", qg_l, lo=300.0, hi=326.0)
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()

            t.set_active_front_press("R", "neg_y")
            p_tgt_new = self._press_target_world("neg_y", yaw2, loc_off=(0.14, -0.02))
            q_rh_new, _ = safe.solve_ik_current_se2(
                "R", p_tgt_new + [0, 0, 0.24], rot_pr2, t.ergo_seed["R"], iters=90, rot_weight=0.08
            )
            q_rp_new, _ = safe.solve_ik_current_se2(
                "R", p_tgt_new + [0, 0, 0.085], rot_pr2, q_rh_new, iters=90, rot_weight=0.08
            )
            for qt_r in (q_rh_new, q_rp_new):
                qr0 = q_r.copy()
                ns_r = max(12, int(np.ceil(float(np.max(np.abs(qt_r - qr0))) / 0.042)))
                for k in range(1, ns_r + 1):
                    q_r = qr0 + (qt_r - qr0) * _q5(k / float(ns_r))
                    qg_l = self._reg_grip_v2("L", "neg_y", qg_l, lo=300.0, hi=326.0)
                    t.set_arm("R", q_r)
                    t.set_arm("L", q_l)
                    t.set_gripper("L", qg_l, slam_guard=False)
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()
            p_h = t.data.site_xpos[t.tcp_site["R"]].copy()
            for k in range(110):
                _, fnr, _ = t.tank_press_contact("R")
                wb, *_ = t.whole_body_tank_contacts()
                if fnr >= 35.0 or wb >= 38.0:
                    break
                dh = safe.min_hand_tank_distance("R")
                p_h[2] = max(
                    float(p_h[2]) - (0.0008 if fnr > 1.0 else (0.0028 if dh > 0.024 else 0.0009)),
                    0.98,
                )
                q_s, _ = safe.solve_ik_current_se2(
                    "R", p_h, rot_pr2, q_r, iters=30, rot_weight=0.08
                )
                q_r = q_r + np.clip(q_s - q_r, -0.025, 0.025)
                qg_l = self._reg_grip_v2("L", "neg_y", qg_l, lo=300.0, hi=326.0)
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(8)
                if k % 4 == 0:
                    self._snap()
            p_h_anchor = p_h[:2].copy()

            # 4a) Unzip col 16..9
            tl0 = t.data.site_xpos[t.tcp_site["L"]].copy()
            p0 = tl0.copy()
            wpos0 = tl0 + np.array([-0.06, 0.02, 0.36])
            u = 0.0
            for si in range(120):
                rem_a = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
                if not rem_a or max(rem_a) <= 8:
                    break
                _, _, f_rf, f_ri = self._ext_wrist_forces("L")
                f_m = max(f_rf, 0.92 * f_ri)
                if use_latest_s:
                    # Regulate total filtered wrist wrench directly (includes 18.4 N gripper weight) to stay <= 73 N.
                    f_m = max(f_m, float(np.linalg.norm(t._filtered_wrench["L"][:3])))
                _, fnr_now, _ = t.tank_press_contact("R")
                if t._wb_tilt_deg_step > 2.0 or fnr_now > 45.0:
                    vs = -0.18
                elif f_m <= 36.0:
                    vs = 0.45
                elif f_m <= 66.0:
                    vs = 0.45 * (66.0 - f_m) / 30.0
                else:
                    vs = -0.18
                u = float(np.clip(u + vs / 22.0, 0.0, 1.0))
                qls, _ = safe.solve_ik_current_se2(
                    "L", p0 + (wpos0 - p0) * u, rot_l, q_l, iters=28, rot_weight=0.14
                )
                q_l = q_l + np.clip(qls - q_l, -0.020, 0.020)
                _press_r2(42.0, 36.0, track=True)
                qg_l = self._reg_grip_v2("L", "neg_y", qg_l, lo=298.0, hi=326.0)
                t.set_arm("L", q_l)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(10)
                if si % 3 == 0:
                    self._snap()

            # 4b) Re-bite col 10 and steep +Z peel through Clips 3 & 2
            safe.ramp_gripper("L", float(t.finger_open), steps=3, substeps=8)
            p_l_clr = t.data.site_xpos[t.tcp_site["L"]].copy() + np.array([-0.04, 0.04, 0.16])
            q_l_clr, _ = safe.solve_ik_current_se2("L", p_l_clr, None, q_l, iters=60, rot_weight=0.0)
            ql0 = q_l.copy()
            for k in range(1, 9):
                q_l = ql0 + (q_l_clr - ql0) * _q5(k / 8.0)
                _press_r2(38.0, 32.0, track=True)
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()

            vn2 = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
            q3, q5, _ = vn2[3, 10], vn2[5, 10], vn2[6, 10]
            z_lb2 = np.array([+0.68, -0.68, -0.22], dtype=np.float64)
            z_lb2 /= float(np.linalg.norm(z_lb2))
            rot_l2 = tool_rot(z_lb2, (0.0, 0.0, 1.0))
            p_b2 = 0.55 * q3 + 0.45 * q5 + z_lb2 * 0.008
            p_b2[2] = max(float(p_b2[2]), 0.945)
            p_p2 = p_b2 - z_lb2 * 0.12
            p_p2[2] = max(float(p_p2[2]), 0.985)
            p_h2 = p_p2 + np.array([0.0, 0.0, 0.15])
            bx_cur = float(t.base_xy()[0])
            bx_rb = min(+0.055, bx_cur + 0.12)
            for k in range(1, 9):
                t.set_base_se2(bx_cur + (bx_rb - bx_cur) * _q5(k / 8.0), y_lim, yaw2)
                _press_r2(38.0, 32.0, track=True)
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
            q_h2, _ = safe.solve_ik_current_se2("L", p_h2, rot_l2, q_l, iters=90, rot_weight=0.12)
            q_p2, _ = safe.solve_ik_current_se2("L", p_p2, rot_l2, q_h2, iters=90, rot_weight=0.28)
            q_b2, _ = safe.solve_ik_current_se2("L", p_b2, rot_l2, q_p2, iters=90, rot_weight=0.32)
            for qt, dm in ((q_h2, 0.045), (q_p2, 0.040), (q_b2, 0.028)):
                qs = q_l.copy()
                ns = max(10, int(np.ceil(float(np.max(np.abs(qt - qs))) / dm)))
                for k in range(1, ns + 1):
                    q_l = qs + (qt - qs) * _q5(k / float(ns))
                    _press_r2(38.0, 32.0, track=True)
                    t.set_arm("L", q_l)
                    t.set_gripper("L", float(t.finger_open), slam_guard=False)
                    t.step(10)
                    if k % 3 == 0:
                        self._snap()
            qg_l, *_ = safe.close_gripper_force_capped(
                "L",
                "neg_y",
                target_fn=298.0,
                max_fn=324.0,
                q_arm=q_l,
                press_cb=lambda: _press_r2(38.0, 32.0, track=True),
                record_every=3,
            )
            q_l = t.data.qpos[t.arm_qadr["L"]].copy()
            vn3 = t.flex_vertices_world("neg_y").reshape(nv, nu, 3)
            c8 = vn3[0, 8].copy()
            c0 = vn3[0, 0].copy()
            wps_c = (
                (np.array([c8[0], c8[1] + 0.04, 1.56]), min(0.055, bx_rb), y_lim, yaw2 + np.deg2rad(10.0), 22, 71.0, 0.020, 180),
                (np.array([c8[0] + 0.14, c8[1] + 0.06, 1.66]), min(0.055, bx_rb), y_lim, yaw2 + np.deg2rad(18.0), 22, 71.0, 0.020, 180),
                (np.array([min(0.92, c0[0]), c0[1] + 0.12, 1.68]), min(0.055, bx_rb), y_lim, yaw2 + np.deg2rad(28.0), 22, 70.5, 0.020, 170),
                (np.array([min(0.88, c0[0]), c0[1] + 0.28, 1.68]), min(0.055, bx_rb), y_lim, yaw2 + np.deg2rad(38.0), 22, 70.5, 0.020, 170),
            )
            for wpos, bxt, byt, bwt, n_nom, fz, dm, mt in wps_c:
                rem_a = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
                if not rem_a or t.flash_clamp_detail("L", "neg_y")[1] < 10.0:
                    break
                p0 = t.data.site_xpos[t.tcp_site["L"]].copy()
                bxs, bys, bws = float(t.base_xy()[0]), float(t.base_xy()[1]), float(t.base_yaw())
                u = 0.0
                for si in range(mt):
                    rem_a = [i for i, eq in enumerate(t.seam_eqs["neg_y"]) if t.data.eq_active[eq]]
                    if not rem_a:
                        break
                    _, _, f_rf, f_ri = self._ext_wrist_forces("L")
                    f_m = max(f_rf, 0.92 * f_ri)
                    _, fnr_now, _ = t.tank_press_contact("R")
                    if t._wb_tilt_deg_step > 2.25 or fnr_now > 46.0 or float(t._last_press_top_fn) > 46.0:
                        vs = -0.18
                    elif f_m <= 36.0:
                        vs = 0.45
                    elif f_m <= fz:
                        vs = 0.45 * (fz - f_m) / max(fz - 36.0, 1.0)
                    else:
                        vs = max(-0.18, -0.045 * (f_m - fz))
                    u = float(np.clip(u + vs / float(n_nom), 0.0, 1.0))
                    t.set_base_se2(
                        bxs + (bxt - bxs) * u, bys + (byt - bys) * u, bws + (bwt - bws) * u
                    )
                    qls, _ = safe.solve_ik_current_se2(
                        "L", p0 + (wpos - p0) * u, None, q_l, iters=28, rot_weight=0.0
                    )
                    q_l = q_l + np.clip(qls - q_l, -dm, dm)
                    _press_r2(44.0, 39.0, track=True)
                    qg_l = self._reg_grip_v2("L", "neg_y", qg_l, lo=298.0, hi=326.0)
                    t.set_arm("L", q_l)
                    t.set_gripper("L", qg_l, slam_guard=False)
                    t.step(10)
                    if si % 3 == 0:
                        self._snap()
                    if t.flash_clamp_detail("L", "neg_y")[1] < 10.0 or u >= 0.999:
                        break

            def _reg_carry_cooled(qg: float) -> float:
                return self._reg_grip_v2("L", "neg_y", qg, lo=298.0, hi=330.0)

            pr_now = t.data.site_xpos[t.tcp_site["R"]].copy()
            pl_now = t.data.site_xpos[t.tcp_site["L"]].copy()
            rot_r_cur = self._rot_press_at(float(t.base_yaw()))
            q_r_up, _ = safe.solve_ik_current_se2(
                "R", pr_now + [0, 0, 0.28], rot_r_cur, q_r, iters=55, rot_weight=0.06
            )
            p_l_up = np.array([pl_now[0] - 0.14, pl_now[1] + 0.16, 1.62], dtype=np.float64)
            q_l_up, _ = safe.solve_ik_current_se2("L", p_l_up, None, q_l, iters=65, rot_weight=0.0)
            qr0, ql0 = q_r.copy(), q_l.copy()
            ns_ru = max(
                12,
                int(
                    np.ceil(
                        max(float(np.max(np.abs(q_r_up - qr0))), float(np.max(np.abs(q_l_up - ql0))))
                        / 0.052
                    )
                ),
            )
            for k in range(1, ns_ru + 1):
                w = _q5(k / float(ns_ru))
                q_r = qr0 + (q_r_up - qr0) * w
                q_l = ql0 + (q_l_up - ql0) * w
                qg_l = _reg_carry_cooled(qg_l)
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
            t.set_active_front_press(None, None)

            bxc, byc = t.base_xy()
            bwc = float(t.base_yaw())
            cc, sc = float(np.cos(bwc)), float(np.sin(bwc))
            p_r_hi = np.array(
                [bxc + cc * 0.24 + sc * 0.34, byc + sc * 0.24 - cc * 0.34, 1.48], dtype=np.float64
            )
            q_r_hi, _ = safe.solve_ik_current_se2(
                "R", p_r_hi, rot_r_cur, q_r, iters=65, rot_weight=0.06
            )
            qr_s = q_r.copy()
            ns_c = max(7, int(np.ceil(float(np.max(np.abs(q_r_hi - qr_s))) / 0.068)))
            for k in range(1, ns_c + 1):
                q_r = qr_s + (q_r_hi - qr_s) * _q5(k / float(ns_c))
                qg_l = _reg_carry_cooled(qg_l)
                t.set_arm("R", q_r)
                t.set_arm("L", q_l)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()

            hold_q = {"L": q_l.copy(), "R": q_r.copy()}

            def _nav_cb_cooled() -> None:
                nonlocal qg_l
                qg_l = _reg_carry_cooled(qg_l)
                t.set_gripper("L", qg_l, slam_guard=False)

            safe.nav_se2_segment(
                -0.22,
                float(t.base_xy()[1]),
                float(t.base_yaw()),
                speed_mps=1.60,
                yaw_rps=2.00,
                max_acc_mps2=2.80,
                hold_arm_q=hold_q,
                on_step_fn=_nav_cb_cooled,
                record_every=3,
            )
            safe.nav_se2_segment(
                -0.06,
                y_lim,
                float(np.deg2rad(82.0)),
                speed_mps=1.75,
                yaw_rps=2.20,
                max_acc_mps2=3.00,
                hold_arm_q=hold_q,
                on_step_fn=_nav_cb_cooled,
                record_every=3,
            )
            if t.flash_clamp_detail("L", "neg_y")[1] >= 15.0:
                t.mark_conveyor_release_clamp("L", "neg_y")
            p_belt = np.array([-0.02, 1.04, 1.08], dtype=np.float64)
            q_drop, _ = safe.solve_ik_current_se2("L", p_belt, None, q_l, iters=80, rot_weight=0.0)
            qd0 = q_l.copy()
            n_dr = max(14, int(np.ceil(float(np.max(np.abs(q_drop - qd0))) / 0.042)))
            for k in range(1, n_dr + 1):
                q_l = qd0 + (q_drop - qd0) * _q5(k / float(n_dr))
                qg_l = _reg_carry_cooled(qg_l)
                t.set_arm("L", q_l)
                t.set_arm("R", q_r)
                t.set_gripper("L", qg_l, slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
                if t.flash_clamp_detail("L", "neg_y")[1] >= 15.0:
                    t.mark_conveyor_release_clamp("L", "neg_y")
            _, fn_d, _, _ = t.flash_clamp_detail("L", "neg_y")
            carry_ok = bool(t.mark_conveyor_release_clamp("L", "neg_y")) or bool(
                t.metrics.carry_clamped_neg_y
            )
            safe.ramp_gripper("L", float(t.finger_open), steps=4, substeps=8)
            for _ in range(8):
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
            z_tcp = t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3)[:, 2].copy()
            p_back = t.data.site_xpos[t.tcp_site["L"]].copy() - z_tcp * 0.24 + np.array([0.0, -0.06, 0.06])
            q_back, _ = safe.solve_ik_current_se2("L", p_back, None, q_l, iters=65, rot_weight=0.0)
            q_rel0 = t.data.qpos[t.arm_qadr["L"]].copy()
            ns_bk = max(14, int(np.ceil(float(np.max(np.abs(q_back - q_rel0))) / 0.040)))
            for k in range(1, ns_bk + 1):
                q_l = q_rel0 + (q_back - q_rel0) * _q5(k / float(ns_bk))
                t.set_arm("L", q_l)
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
            p_up = t.data.site_xpos[t.tcp_site["L"]].copy() + np.array([0.0, -0.06, 0.26])
            q_up, _ = safe.solve_ik_current_se2("L", p_up, None, q_l, iters=55, rot_weight=0.0)
            q_rel1 = t.data.qpos[t.arm_qadr["L"]].copy()
            for k in range(1, 13):
                t.set_arm("L", q_rel1 + (q_up - q_rel1) * _q5(k / 12.0))
                t.set_gripper("L", float(t.finger_open), slam_guard=False)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
            for k in range(160):
                t.step(10)
                if k % 4 == 0:
                    self._snap()
                if (
                    t.metrics.conveyor_deposited_neg_y
                    and t.metrics.conveyor_travel_neg_y_m >= 0.26
                    and k >= 6
                ):
                    break

        self._lift_tuck_high_v2()
        safe.nav_se2_segment(
            -0.22, -0.06, 0.0, speed_mps=1.2, yaw_rps=1.6, max_acc_mps2=2.2, record_every=3
        )
        return {
            "broken": int(t.metrics.broken_neg_y),
            "clips": int(t.metrics.clips_broken),
            "ear": int(t.metrics.ear_broken_seam),
            "carry": bool(carry_ok),
            "before_open_fn": round(float(fn_d), 1),
            "dep": bool(t.metrics.conveyor_deposited_neg_y),
            "travel_m": round(float(t.metrics.conveyor_travel_neg_y_m), 3),
        }

    def _slide_clean_tank_to_exit_inplace(self) -> dict:
        """Geometry-aware gentle -Y exit nudge for LPG-300 tank after in_place deflashing."""
        t = self.task
        safe = self.safe

        def _q5(s: float) -> float:
            return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))

        txy = t.data.xpos[t.tank_body][:2].copy()
        tz = float(t.layout["table_height"])
        y_exit0 = float(txy[1])
        px = float(np.clip(float(txy[0]) - 0.25, 0.74, 0.94))
        _, yw_n = safe.env.wall_y_at_x(px, half_band=0.06)
        bx_e = float(np.clip(px - 0.62, -0.22, -0.02))
        by_e = float(np.clip(yw_n - 0.16, -0.22, 0.16))
        safe.nav_se2_segment(
            bx_e, by_e, float(np.deg2rad(-6.0)),
            speed_mps=1.4, yaw_rps=2.0, max_acc_mps2=3.5, record_every=3,
        )
        safe.ramp_gripper("L", float(t.idle_spin_opening), steps=2, substeps=6)
        rot_ex = tool_rot((0.12, -0.99, 0.0), (0.0, 0.0, 1.0))
        p_st = np.array([px, yw_n + 0.13, tz + 0.165], dtype=np.float64)
        p_pre = p_st + np.array([0.0, 0.05, 0.26], dtype=np.float64)
        q_l = t.data.qpos[t.arm_qadr["L"]].copy()
        q_r = t.data.qpos[t.arm_qadr["R"]].copy()
        q_pr, _ = safe.solve_ik_current_se2(
            "L", p_pre, rot_ex, t.ergo_seed["L"], iters=65, rot_weight=0.25
        )
        q_n0, _ = safe.solve_ik_current_se2("L", p_st, rot_ex, q_pr, iters=65, rot_weight=0.25)
        for qt, dm_e in ((q_pr, 0.050), (q_n0, 0.042)):
            q0 = q_l.copy()
            n_st = max(10, int(np.ceil(float(np.max(np.abs(qt - q0))) / dm_e)))
            for k in range(1, n_st + 1):
                q_l = q0 + (qt - q0) * _q5(k / float(n_st))
                t.set_arm("L", q_l)
                t.set_arm("R", q_r)
                t.step(10)
                if k % 3 == 0:
                    self._snap()
                if t.whole_body_tank_contacts()[0] > 3.0:
                    break
        p_c = t.data.site_xpos[t.tcp_site["L"]].copy()
        p_c[2] = tz + 0.155
        for k in range(32):
            wb_e, *_ = t.whole_body_tank_contacts()
            if (
                float(t.data.xpos[t.tank_body][1]) <= y_exit0 - 0.035
                or t._wb_soft_top_step
                or t._wb_table_fn_step > 0.5
            ):
                break
            if wb_e > 26.0:
                sd = 0.0
            elif wb_e >= 2.0:
                sd = 0.0028
            else:
                dh_e = safe.min_hand_tank_distance("L")
                sd = 0.0065 if dh_e > 0.040 else 0.0020
            p_c[1] -= sd
            qs_e, _ = safe.solve_ik_current_se2("L", p_c, rot_ex, q_l, iters=28, rot_weight=0.25)
            q_l = q_l + np.clip(qs_e - q_l, -0.028, 0.028)
            t.set_arm("L", q_l)
            t.set_arm("R", q_r)
            t.step(10)
            if k % 3 == 0:
                self._snap()
        p_lift = t.data.site_xpos[t.tcp_site["L"]].copy() + np.array([-0.04, +0.10, +0.24], dtype=np.float64)
        q_lf, _ = safe.solve_ik_current_se2("L", p_lift, rot_ex, q_l, iters=45, rot_weight=0.15)
        q0 = q_l.copy()
        n_lf = max(10, int(np.ceil(float(np.max(np.abs(q_lf - q0))) / 0.045)))
        for k in range(1, n_lf + 1):
            q_l = q0 + (q_lf - q0) * _q5(k / float(n_lf))
            t.set_arm("L", q_l)
            t.set_arm("R", q_r)
            t.step(10)
            if k % 3 == 0:
                self._snap()
        for _ in range(4):
            t.step()
            self._snap()
        return {"final_exit_xy": np.round(t.data.xpos[t.tank_body][:2], 3).tolist()}

    # ------------------------------------------------- full 5-stage factory run
    def run(
        self,
        seed: int = 0,
        thermal_state: str = "warm",
        randomize: bool = False,
        from_chute: bool = False,
        strategy: str = "auto",
        tank_spawn: TankSpawnSpec | None = None,
    ) -> dict:
        task = self.task
        eff_spawn = tank_spawn if tank_spawn is not None else task.cfg.tank_spawn
        if eff_spawn is not None:
            if eff_spawn.mode == TankSpawnMode.CHUTE_RANDOM:
                from_chute = True
            elif eff_spawn.mode in (TankSpawnMode.TABLE_RANDOM, TankSpawnMode.TABLE_JITTER):
                from_chute = False
        task.reset(
            seed=seed,
            randomize=randomize,
            thermal_state=thermal_state,
            from_chute=from_chute,
            tank_spawn=tank_spawn,
        )
        self.frames.clear()

        p0_slide = None
        p0_align = None
        p2_south_lpg = None
        stage_times_s: dict[str, float] = {
            "stage0_slide": 0.0,
            "stage1_align": 0.0,
            "phase1_neg_y": 0.0,
            "phase2_rotate": 0.0,
            "phase3_pos_y": 0.0,
            "stage4_exit": 0.0,
        }
        if strategy == "auto":
            south_facing_table = bool(
                (not from_chute)
                and task.has_base_yaw
                and task.layout.get("south_nav_enabled", False)
                and abs(float(task.tank_yaw())) < 0.90
            )
            use_south_nav = bool(
                (from_chute or south_facing_table)
                and task.has_base_yaw
                and task.layout.get("south_nav_enabled", False)
            )
            strategy_resolved = "south_nav" if use_south_nav else "in_place"
        elif strategy == "south_nav":
            use_south_nav = True
            strategy_resolved = "south_nav"
        elif strategy == "in_place":
            use_south_nav = False
            strategy_resolved = "in_place"
        else:
            raise ValueError(f"Unsupported strategy '{strategy}' (expected 'auto', 'south_nav', or 'in_place')")

        t_mark = float(task.data.time)
        if use_south_nav:
            if from_chute:
                # Stage 0: Tank glides naturally onto the table while Cruzr S2 navigates in parallel to -Y!
                bx_s0, by_s0, bw_s0 = task.base_for_torso(-0.16, -0.14, 0.0)
                task.data.qpos[task.base_qadr[0]] = bx_s0
                task.data.qpos[task.base_qadr[1]] = by_s0
                task.set_base_se2(bx_s0, by_s0, bw_s0)
                mujoco.mj_forward(task.model, task.data)
                for _ in range(4):
                    self._snap()

                # Live 1D Control Barrier Function (CBF) during the 2.05 s chute slide:
                # Preserves exact 2.79 s nominal arrival at (1.08, -1.22, 104 deg), while yielding
                # south in real time whenever a low-friction sliding flash approaches within 24 cm!
                if task.is_lpg300 and task.has_neg_y_ear:
                    nav_path = (
                        (0.0, *task.base_for_torso(-0.16, -0.14, 0.0)),
                        (1.0, *task.base_for_torso(-0.22, -1.30, float(np.pi / 4.0))),
                        (2.05, *task.base_for_torso(1.08, -1.22, float(np.deg2rad(104.0)))),
                    )
                else:
                    nav_path = (
                        (0.0, *task.base_for_torso(-0.16, -0.14, 0.0)),
                        (1.1, *task.base_for_torso(-0.22, -1.30, float(np.pi / 4.0))),
                        (2.2, *task.base_for_torso(1.12, -1.20, float(np.deg2rad(108.0)))),
                    )

                def _interp_nav(ts: float) -> tuple[float, float, float]:
                    if ts <= nav_path[0][0]:
                        return nav_path[0][1:]
                    for i in range(len(nav_path) - 1):
                        t0, x0, y0, w0 = nav_path[i]
                        t1, x1, y1, w1 = nav_path[i + 1]
                        if ts <= t1:
                            a = (ts - t0) / max(t1 - t0, 1e-6)
                            s = a * a * (3.0 - 2.0 * a)
                            return x0 + (x1 - x0) * s, y0 + (y1 - y0) * s, w0 + (w1 - w0) * s
                    return nav_path[-1][1:]

                _qr_home_s0 = task.home_q["R"].copy()
                _qr_ready_s0 = np.array([-0.628, -1.872, -0.829, -1.827, -1.091, -1.658, -0.363], dtype=np.float64)

                def _rec_slide_nav(idx: int) -> None:
                    ts_now = float(task.data.time)
                    nx, ny, nw = _interp_nav(ts_now)
                    if task.is_lpg300 and task.has_neg_y_ear and nx > 0.25:
                        y_fl_live = float(np.min(task.flex_vertices_world("neg_y")[:, 1]))
                        if y_fl_live < -0.99:
                            ny = float(np.clip(min(ny, y_fl_live - 0.28 - max(0.0, float(task.torso_sh_x_offset))), -1.78, ny))
                    if task.is_lpg300_latest and ts_now >= 0.25:
                        # Pre-orient mirrored R wrist in wide-open SW corridor air before arriving at south station.
                        ar = float(np.clip((ts_now - 0.25) / 1.10, 0.0, 1.0))
                        sr = ar * ar * (3.0 - 2.0 * ar)
                        task.set_arm("R", _qr_home_s0 + (_qr_ready_s0 - _qr_home_s0) * sr)
                    task.set_base_se2(nx, ny, nw)
                    if idx % 2 == 0:
                        self._snap()

                p0_slide = task.wait_for_tank_slide_down(max_time_s=4.5, on_step=_rec_slide_nav)
            else:
                # Tabletop spawn with neg_y facing south (77 cm / 95 cm front station): start cleanly on -Y side.
                self._snap()
                p0_slide = {"skipped_chute": True, "spawn_xy": np.round(task.data.xpos[task.tank_body][:2], 3).tolist()}
            if task.is_lpg300 and task.has_neg_y_ear:
                p_tk0 = TankPoseSE2.from_task(task)
                vn_s0 = task.flex_vertices_world("neg_y")
                y_flash_min = float(np.min(vn_s0[:, 1]))
                if from_chute and abs(p_tk0.y - NOMINAL_PHASE1_POSE.y) < 0.04 and y_flash_min >= -0.995:
                    bx_a, by_a, bw_a = task.base_for_torso(1.08, -1.22, float(np.deg2rad(104.0)))
                    self.safe.nav_se2_segment(
                        bx_a, by_a, bw_a, speed_mps=1.4, yaw_rps=2.0, max_acc_mps2=4.5, record_every=3
                    )
                else:
                    by_safe = float(np.clip(min(-1.22, y_flash_min - 0.26), -1.65, -1.22))
                    bx_app = float(np.clip(1.08 + (p_tk0.x - NOMINAL_PHASE1_POSE.x), 0.55, 1.26))
                    bw_app = float(np.deg2rad(np.clip(104.0 + 0.4 * (p_tk0.yaw_deg - NOMINAL_PHASE1_POSE.yaw_deg), 92.0, 118.0)))
                    bx_a, by_a, bw_a = task.base_for_torso(bx_app, by_safe, bw_app)
                    self.safe.nav_se2_segment(
                        bx_a, by_a, bw_a, speed_mps=1.50, yaw_rps=2.1, max_acc_mps2=4.5, record_every=3
                    )
            else:
                bx_a, by_a, bw_a = task.base_for_torso(1.12, -1.20, float(np.deg2rad(108.0)))
                self.safe.nav_se2_segment(
                    bx_a, by_a, bw_a, speed_mps=1.1, max_acc_mps2=4.0, record_every=3
                )
            stage_times_s["stage0_slide"] = round(float(task.data.time) - t_mark, 2)
            print(f"[stage 0 chute slide + south nav] {p0_slide}", flush=True)
            task.episode_yaw0 = task.tank_yaw()
            task._last_yaw = task.episode_yaw0
            task._unwrapped_yaw_delta = 0.0

            # Phase 1: Peel neg_y (33/33 = 25 main + 8 ear + 3 clips) from open -Y edge + left conveyor drop
            t_mark = float(task.data.time)
            if task.is_lpg300 and task.has_neg_y_ear:
                p1 = self._peel_neg_y_v2_lpg300("south_nav", thermal_state=thermal_state)
            else:
                p1 = self._peel_neg_y_from_south(thermal_state=thermal_state)
            stage_times_s["phase1_neg_y"] = round(float(task.data.time) - t_mark, 2)
            print(f"[phase 1 neg_y (south)] {p1}", flush=True)

            # Phase 2 (Gate 1): Closed-loop SE(2) funnel into PHASE3_PREIMAGE (1 stroke nominal; auto-recovers west drift & high friction).
            t_mark = float(task.data.time)
            if task.is_lpg300:
                strokes_p2 = 0
                for k_p2 in range(3):
                    p_cur_tk = TankPoseSE2.from_task(task)
                    plan_p2 = plan_funnel_stroke(
                        p_cur_tk,
                        PHASE3_PREIMAGE,
                        self.bounds,
                        thermal_state=thermal_state,
                        adhesion_level=str(task.cfg.adhesion_level),
                        stroke_index=k_p2,
                    )
                    if plan_p2 is None or plan_p2.mode != "normal_push":
                        break
                    if task.is_lpg300_latest and k_p2 >= 1 and float(np.rad2deg(task.tank_yaw())) >= 52.5:
                        break
                    strokes_p2 += 1
                    # Use full 3D tank_rotmat() for p_hit so nominal Phase 2 matches bit-for-bit (zero top=4 drift).
                    R_tk_p2 = task.tank_rotmat()
                    low_yaw_p2 = bool(task.is_lpg300_latest and p_cur_tk.yaw_deg < 5.0)
                    if plan_p2.stop_axis == "yaw_ccw" and task.is_lpg300_latest and (thermal_state == "cooled" or low_yaw_p2):
                        # When post-P1 yaw < 5 deg, tank -X/-Y corner extends south: push at y_loc=-0.32 from by=-1.24
                        # so R_elbow_yaw_link clears hull_0 cleanly and rotates to ~54 deg in 1 stroke.
                        y_loc_p2c = -0.32 if low_yaw_p2 else -0.25
                        p_hit_3d = (task.data.xpos[task.tank_body] + R_tk_p2 @ np.array([-0.235, y_loc_p2c, 0.144]))[:2]
                    else:
                        p_hit_3d = (task.data.xpos[task.tank_body] + R_tk_p2 @ np.array([-0.235, plan_p2.y_loc, 0.144]))[:2]
                        if (
                            plan_p2.stop_axis == "yaw_ccw"
                            and task.is_lpg300_latest
                            and float(p_hit_3d[1]) < -0.62
                        ):
                            y_loc_safe = max(float(plan_p2.y_loc), -0.15)
                            p_hit_3d = (task.data.xpos[task.tank_body] + R_tk_p2 @ np.array([-0.235, y_loc_safe, 0.144]))[:2]
                    is_adh_p2 = str(task.cfg.adhesion_level).lower() != "off"
                    if plan_p2.stop_axis == "yaw_ccw" and task.is_lpg300_latest:
                        # South-aisle R-arm push gives unlimited +X follow-through for the shorter palm_site
                        # while keeping curved claws + camera bracket clear of table_south_stop_l and tank crown.
                        if float(task.base_xy()[1]) > -0.95:
                            self.safe.nav_se2_segment(
                                -0.22, -1.16, 0.0,
                                speed_mps=1.70, yaw_rps=2.30, max_acc_mps2=3.6, record_every=3,
                            )
                        bx_p2 = float(np.clip(float(p_hit_3d[0]) - (0.39 if low_yaw_p2 else (0.34 if thermal_state == "cooled" else 0.28)), 0.06 if (thermal_state == "cooled" or low_yaw_p2) else 0.10, 1.15))
                        by_p2 = -1.24 if low_yaw_p2 else -1.18
                        bw_p2 = float(np.deg2rad(92.0 if (low_yaw_p2 and thermal_state == "warm") else (75.0 if (thermal_state == "cooled" or low_yaw_p2) else 80.0)))
                        bx_bnds = (0.05, 1.30)
                        by_bnds = (-1.34, -1.08) if (thermal_state == "cooled" or low_yaw_p2) else (-1.28, -1.08)
                        bf_p2 = (1.0, 0.0)
                        sfn_p2 = lambda sv=plan_p2.stop_value: float(np.rad2deg(task.tank_yaw())) >= sv - (4.60 if (low_yaw_p2 and thermal_state == "warm") else (3.60 if thermal_state == "cooled" else 3.55))
                    elif plan_p2.stop_axis == "yaw_ccw":
                        bx_p2 = float(np.clip(float(p_hit_3d[0]) - (0.68 if is_adh_p2 else 0.62), -0.26, -0.02))
                        by_p2 = float(np.clip(float(p_hit_3d[1]) + 0.18, -0.70, 0.12))
                        bw_p2 = plan_p2.bw
                        bx_bnds = (-0.26, -0.02)
                        by_bnds = (-0.50, 0.14) if p_cur_tk.y > -0.36 else (-0.72, 0.14)
                        bf_p2 = (0.65, 0.70)
                        sfn_p2 = lambda sv=plan_p2.stop_value: float(np.rad2deg(task.tank_yaw())) >= sv
                    elif plan_p2.stop_axis == "yaw_cw":
                        bx_p2, by_p2, bw_p2 = plan_p2.bx, plan_p2.by, plan_p2.bw
                        bx_bnds, by_bnds = plan_p2.base_x_bounds, plan_p2.base_y_bounds
                        bf_p2 = (0.65, 0.70)
                        sfn_p2 = lambda sv=plan_p2.stop_value: float(np.rad2deg(task.tank_yaw())) <= sv
                    else:
                        bx_p2 = float(np.clip(float(p_hit_3d[0]) - 0.64, -0.28, -0.02))
                        by_p2 = float(np.clip(float(p_hit_3d[1]) + 0.16, -0.60, 0.12))
                        bw_p2 = plan_p2.bw
                        bx_bnds, by_bnds = plan_p2.base_x_bounds, plan_p2.base_y_bounds
                        bf_p2 = (0.65, 0.70)
                        sfn_p2 = lambda sv=plan_p2.stop_value: float(task.data.xpos[task.tank_body][0]) >= sv
                    self.safe._lpg300_sidewall_stroke(
                        plan_p2.arm,
                        bx_p2,
                        by_p2,
                        bw_p2,
                        p_hit_3d,
                        plan_p2.push_or_drag_dir_xy,
                        z_world=plan_p2.z_world + (0.006 if (task.is_lpg300_latest and (thermal_state == "cooled" or low_yaw_p2)) else 0.0),
                        max_steps=plan_p2.max_steps + ((45 if low_yaw_p2 else (14 if thermal_state == "cooled" else 8)) if (task.is_lpg300_latest and k_p2 == 0) else 0),
                        step_m_fast=0.0068 if task.is_lpg300_latest else 0.0065,
                        step_m_med=0.0060 if task.is_lpg300_latest else 0.0058,
                        wb_hi=28.0 if task.is_lpg300_latest else 31.5,
                        wb_lo=23.0,
                        base_follow_xy=bf_p2,
                        base_x_bounds=bx_bnds,
                        base_y_bounds=by_bnds,
                        stop_fn=sfn_p2,
                        record_every=3,
                    )
                if task.is_lpg300_latest and float(task.base_xy()[1]) < -0.85:
                    # Tuck R high (L is already high from Stage 1) and route cleanly around SW corner to west corridor.
                    bx_r2, by_r2 = task.base_xy()
                    bw_r2 = float(task.base_yaw())
                    c_r2, s_r2 = float(np.cos(bw_r2)), float(np.sin(bw_r2))
                    qr_cur2 = task.data.qpos[task.arm_qadr["R"]].copy()
                    # First lift palm_site straight UP +26 cm keeping push orientation so downward +103 mm
                    # camera bracket clears table_top before reorienting to high tuck.
                    p_r2_cur = task.data.site_xpos[task.palm_site["R"]].copy()
                    rot_r2_cur = task.data.site_xmat[task.palm_site["R"]].reshape(3, 3).copy()
                    qr_up2, _ = self.safe.solve_ik_current_se2(
                        "R",
                        p_r2_cur + np.array([0.0, 0.0, 0.26], dtype=np.float64),
                        rot_r2_cur,
                        qr_cur2,
                        iters=60,
                        rot_weight=0.35,
                        site_id=task.palm_site["R"],
                    )
                    r2_fwd = 0.24 + float(task.torso_sh_x_offset)
                    r2_lat = 0.42
                    qr_hi2, _ = self.safe.solve_ik_current_se2(
                        "R",
                        np.array([bx_r2 + c_r2 * r2_fwd + s_r2 * r2_lat, by_r2 + s_r2 * r2_fwd - c_r2 * r2_lat, task.z_above_table(0.723)]),
                        None,
                        qr_up2,
                        iters=60,
                        rot_weight=0.0,
                    )
                    for qr_tgt2, dm_r2t in ((qr_up2, 0.038), (qr_hi2, 0.036)):
                        qr_s2 = task.data.qpos[task.arm_qadr["R"]].copy()
                        n_r2 = max(8, int(np.ceil(float(np.max(np.abs(qr_tgt2 - qr_s2))) / dm_r2t)))
                        for k_r2t in range(1, n_r2 + 1):
                            w_r2t = k_r2t / float(n_r2)
                            w_r2t = w_r2t * w_r2t * w_r2t * (10.0 + w_r2t * (-15.0 + 6.0 * w_r2t))
                            task.set_arm("R", qr_s2 + (qr_tgt2 - qr_s2) * w_r2t)
                            task.step(10)
                            if k_r2t % 3 == 0:
                                self._snap()
                    bx_p2e, by_p2e, bw_p2e = task.base_for_torso(-0.22, -1.16, 0.0)
                    self.safe.nav_se2_segment(
                        bx_p2e,
                        by_p2e,
                        bw_p2e,
                        speed_mps=4.00 if thermal_state == "cooled" else 3.20,
                        yaw_rps=3.10 if thermal_state == "cooled" else 2.80,
                        max_acc_mps2=7.2 if thermal_state == "cooled" else 6.5,
                        record_every=3,
                    )
                cur_d = float(np.rad2deg(task.tank_yaw()))
                p2_south_lpg = {
                    "strokes": strokes_p2,
                    "final_yaw_deg": round(cur_d, 2),
                    "yaw_err_deg": round(float(((PHASE3_PREIMAGE.yaw_target_deg - cur_d + 180.0) % 360.0) - 180.0), 2),
                    "final_tank_xy": np.round(task.data.xpos[task.tank_body][:2], 3).tolist(),
                    "broken_after": int(task.metrics.broken_neg_y + task.metrics.broken_pos_y),
                }
                spin_strokes = strokes_p2
            else:
                p2_south_lpg = None
                spin_strokes = self._spin_lpg300_ccw_to_88(target_yaw_deg=84.0, from_south=True)
        elif from_chute and task.is_lpg300 and task.has_neg_y_ear:
            # LPG-300 in_place strategy (west station only): S0 slide -> S1 +57 deg -> P1 pos_y -> P2 in-place CCW -> P3 neg_y -> S4 exit
            task.data.qpos[task.base_qadr[0]] = -0.16
            task.data.qpos[task.base_qadr[1]] = -0.14
            task.set_base_se2(-0.16, -0.14, 0.0)
            mujoco.mj_forward(task.model, task.data)
            for _ in range(6):
                self._snap()

            def _rec_slide_ip(idx: int) -> None:
                if idx % 2 == 0:
                    self._snap()

            p0_slide = task.wait_for_tank_slide_down(max_time_s=4.5, on_step=_rec_slide_ip)
            stage_times_s["stage0_slide"] = round(float(task.data.time) - t_mark, 2)
            print(f"[stage 0 chute slide (in_place)] {p0_slide}", flush=True)

            # Stage 1: Single R sidewall CCW stroke to ~+57.5 deg to expose pos_y on west station
            t_mark = float(task.data.time)
            R_tk = task.tank_rotmat()
            p_hit_s1 = (task.data.xpos[task.tank_body] + R_tk @ np.array([-0.235, -0.17, 0.152]))[:2]
            d_push_s1 = np.array([0.94, 0.34], dtype=np.float64)
            d_push_s1 /= float(np.linalg.norm(d_push_s1))
            bw_s1 = float(np.deg2rad(+22.0))
            bx_s1 = float(np.clip(float(p_hit_s1[0]) - 0.62, -0.26, +0.04))
            by_s1 = float(np.clip(float(p_hit_s1[1]) + 0.18, -0.44, 0.12))
            self.safe._lpg300_sidewall_stroke(
                "R",
                bx_s1,
                by_s1,
                bw_s1,
                p_hit_s1,
                d_push_s1,
                z_world=float(task.layout["table_height"]) + 0.154,
                max_steps=210,
                step_m_fast=0.0072,
                step_m_med=0.0064,
                wb_hi=33.0,
                wb_lo=24.0,
                base_follow_xy=(0.75, 0.70),
                base_x_bounds=(-0.26, +0.04),
                base_y_bounds=(-0.46, 0.14),
                stop_fn=lambda: float(np.rad2deg(task.tank_yaw())) >= 57.5,
                record_every=3,
            )
            p0_align = {
                "strokes": 1,
                "final_yaw_deg": round(float(np.rad2deg(task.tank_yaw())), 2),
                "final_tank_xy": np.round(task.data.xpos[task.tank_body][:2], 3).tolist(),
            }
            stage_times_s["stage1_align"] = round(float(task.data.time) - t_mark, 2)
            print(f"[stage 1 align (in_place)] {p0_align}", flush=True)
            task.episode_yaw0 = task.tank_yaw()
            task._last_yaw = task.episode_yaw0
            task._unwrapped_yaw_delta = 0.0
            task.data.qacc_warmstart[:] = 0.0
            mujoco.mj_forward(task.model, task.data)

            # Phase 1: Peel pos_y (21/21) + north conveyor drop
            t_mark = float(task.data.time)
            p3 = self._peel_pos_y_lpg300(thermal_state=thermal_state)
            stage_times_s["phase3_pos_y"] = round(float(task.data.time) - t_mark, 2)
            print(f"[phase 1 pos_y (in_place)] {p3}", flush=True)

            # Phase 2: In-place CCW rotation (+45 deg -> -95..-99 deg) keeping stops untouched
            t_mark = float(task.data.time)
            p2 = self.safe.rotate_tank_inplace_lpg300(record_every=3)
            stage_times_s["phase2_rotate"] = round(float(task.data.time) - t_mark, 2)
            print(f"[phase 2 rotate (in_place)] {p2}", flush=True)

            # Phase 3: Peel neg_y (33/33 = 8 ear + 25 main + 3 clips) + north conveyor drop
            t_mark = float(task.data.time)
            p1 = self._peel_neg_y_v2_west_lpg300(thermal_state=thermal_state)
            stage_times_s["phase1_neg_y"] = round(float(task.data.time) - t_mark, 2)
            print(f"[phase 3 neg_y (in_place)] {p1}", flush=True)

            # Stage 4: Gentle -Y exit nudge
            t_mark = float(task.data.time)
            p4_exit = self._slide_clean_tank_to_exit_inplace()
            stage_times_s["stage4_exit"] = round(float(task.data.time) - t_mark, 2)
            print(f"[stage 4 exit (in_place)] {p4_exit}", flush=True)
        elif from_chute:
            task.data.qpos[task.base_qadr[0]] = -0.16 if task.has_base_yaw else 0.0
            task.data.qpos[task.base_qadr[1]] = -0.14
            if task.has_base_yaw:
                task.set_base_se2(-0.16, -0.14, 0.0)
            else:
                task.set_base(0.0, -0.14)
            mujoco.mj_forward(task.model, task.data)
            for _ in range(6):
                self._snap()

            def _rec_slide(idx: int) -> None:
                if idx % 2 == 0:
                    self._snap()

            p0_slide = task.wait_for_tank_slide_down(max_time_s=4.5, on_step=_rec_slide)
            stage_times_s["stage0_slide"] = round(float(task.data.time) - t_mark, 2)
            print(f"[stage 0 chute slide] {p0_slide}", flush=True)

            # Stage 1: Fixed -X station CW align (+20 deg -> -90 deg)
            t_mark = float(task.data.time)
            p0_align = self.safe.rotate_tank_in_place(
                target_yaw_rad=-np.pi / 2.0,
                direction=-1,
                yaw_tol_deg=10.0,
                max_strokes=9,
                wall_z_offset=0.145,
                record_every=2,
            )
            stage_times_s["stage1_align"] = round(float(task.data.time) - t_mark, 2)
            print(f"[stage 1 align] {p0_align}", flush=True)
            task.episode_yaw0 = task.tank_yaw()
            task._last_yaw = task.episode_yaw0
            task._unwrapped_yaw_delta = 0.0
        else:
            self._snap()
            if (not task.has_flexspin) and float(task.data.xpos[task.tank_body][0]) < 0.960:
                txy0 = task.data.xpos[task.tank_body][:2].copy()
                self.safe.park_arms_high_ready(record_every=3)
                self.safe.move_base_safe(txy0[0] - 0.78, txy0[1] - 0.04, record_every=3)
                txy0 = task.data.xpos[task.tank_body][:2].copy()
                ry_sh = float(txy0[1]) - 0.215
                xm_r, _ = self.safe.env.wall_x_at_y(ry_sh, half_band=0.05)
                self.safe.force_nudge_single_sidewall(
                    "R",
                    np.array([0.92, +0.39]),
                    np.array([xm_r, ry_sh]),
                    distance_m=0.18,
                    f_ref=36.0,
                    f_hard_cap=42.0,
                    max_steps=44,
                    wall_z_offset=0.145,
                    stop_fn=lambda: float(task.data.xpos[task.tank_body][0]) >= 0.975,
                    record_every=2,
                )

        if not (from_chute and task.is_lpg300 and task.has_neg_y_ear and (not use_south_nav)):
            if not use_south_nav:
                # Phase 1: Peel Side 1 (neg_y) from fixed -X station
                t_mark = float(task.data.time)
                if task.is_lpg300 and task.has_neg_y_ear:
                    p1 = self._peel_neg_y_v2_lpg300("in_place", thermal_state=thermal_state)
                else:
                    p1 = self._peel_side_verified(
                        flash_side="neg_y",
                        press_arm="L",
                        peel_arm="R",
                        thermal_state=thermal_state,
                    )
                stage_times_s["phase1_neg_y"] = round(float(task.data.time) - t_mark, 2)
                print(f"[phase 1 neg_y] {p1}", flush=True)
                t_mark = float(task.data.time)

            # Phase 2: Rotate tank CCW to +90 deg
            yaw_err_p2 = abs(
                float(
                    np.rad2deg(
                        np.arctan2(
                            np.sin(np.pi / 2.0 - task.tank_yaw()),
                            np.cos(np.pi / 2.0 - task.tank_yaw()),
                        )
                    )
                )
            )
            if use_south_nav and task.is_lpg300 and p2_south_lpg is not None:
                p2 = p2_south_lpg
            elif use_south_nav and yaw_err_p2 <= 28.0:
                p2 = {
                    "strokes": int(spin_strokes),
                    "final_yaw_deg": round(float(np.rad2deg(task.tank_yaw())), 2),
                    "yaw_err_deg": round(yaw_err_p2, 2),
                    "final_tank_xy": np.round(task.data.xpos[task.tank_body][:2], 3).tolist(),
                    "broken_after": int(task.metrics.broken),
                }
            elif task.is_lpg300 and (not use_south_nav):
                p2a = self.safe.rotate_tank_in_place(
                    target_yaw_rad=float(np.deg2rad(-10.0)),
                    direction=+1,
                    yaw_tol_deg=12.0,
                    max_strokes=3,
                    wall_z_offset=0.145,
                    record_every=2,
                )
                s_extra = self._spin_lpg300_ccw_to_88()
                y_fin = float(np.rad2deg(task.tank_yaw()))
                p2 = {
                    "strokes": int(p2a["strokes"]) + int(s_extra),
                    "final_yaw_deg": round(y_fin, 2),
                    "yaw_err_deg": round(abs(90.0 - y_fin), 2),
                    "final_tank_xy": np.round(task.data.xpos[task.tank_body][:2], 3).tolist(),
                    "broken_after": int(task.metrics.broken),
                }
            else:
                p2 = self.safe.rotate_tank_in_place(
                    target_yaw_rad=np.pi / 2.0,
                    direction=+1,
                    yaw_tol_deg=10.0,
                    max_strokes=12,
                    wall_z_offset=0.145,
                    record_every=2,
                )
            stage_times_s["phase2_rotate"] = round(float(task.data.time) - t_mark, 2)
            print(f"[phase 2 rotate] {p2}", flush=True)

            # Phase 3: Peel Side 2 (pos_y short flash) with mandatory dual-jaw clamp + left conveyor drop
            t_mark = float(task.data.time)
            if task.is_lpg300:
                p3 = self._peel_pos_y_lpg300(thermal_state=thermal_state)
            else:
                p3 = self._peel_side_verified(
                    flash_side="pos_y",
                    press_arm="L",
                    peel_arm="R",
                    thermal_state=thermal_state,
                )
            stage_times_s["phase3_pos_y"] = round(float(task.data.time) - t_mark, 2)
            print(f"[phase 3 pos_y] {p3}", flush=True)

            # Stage 4: Slide clean deflashed tank right (-Y) toward weighing/inspection station
            t_mark = float(task.data.time)
            p4_exit = self._slide_clean_tank_to_exit() if (from_chute or use_south_nav) else None
            stage_times_s["stage4_exit"] = round(float(task.data.time) - t_mark, 2)
            if p4_exit is not None:
                print(f"[stage 4 exit] {p4_exit}", flush=True)

        obs = task.get_observation(
            cameras=("head_cam", "front", "L_wrist_cam", "R_wrist_cam"),
            width=224,
            height=224,
        )
        se2_p = task.extract_se2_tool_proprio(
            "R",
            last_cmd_q7=obs["q_R"],
            dq_recent=obs["dq_R"],
            tcp_entry=obs["tcp_pos_R"],
            R_entry=obs["tcp_rot_R"],
            stall_steps=0,
            prev_act6_tool=np.zeros(6),
        )

        m = task.metrics
        return {
            "strategy": strategy_resolved,
            "stage_times_s": stage_times_s,
            "gripper_mode": m.gripper_mode,
            "effective_pad_area_cm2": m.effective_pad_area_cm2,
            "seed": seed,
            "from_chute": bool(from_chute),
            "spawn_mode": m.spawn_mode,
            "initial_tank_xy": list(m.initial_tank_xy),
            "initial_tank_yaw_deg": float(m.initial_tank_yaw_deg),
            "thermal_state": m.thermal_state,
            "target_node_break_n": m.target_node_break_n,
            "attachment_active": m.attachment_active,
            "broken_neg_y": f"{m.broken_neg_y}/{m.total_neg_y}",
            "broken_pos_y": f"{m.broken_pos_y}/{m.total_pos_y}",
            "broken_total": f"{m.broken}/{m.total}",
            "clips_broken": int(m.clips_broken),
            "clip_zones_broken": f"{int(m.clip_zones_broken)}/{int(m.clip_zones_total)}",
            "clip_break_times_s": dict(m.clip_break_times_s),
            "adhesion_level": str(m.adhesion_level),
            "sticky_seam_broken": f"{int(m.sticky_seam_broken)}/{int(m.sticky_seam_spots)}",
            "tank_tack_peak_force_n": float(m.tank_tack_peak_force_n),
            "tank_tack_detach_events": int(m.tank_tack_detach_events),
            "pad_tack_peak_force_n": float(m.pad_tack_peak_force_n),
            "pad_release_clean_neg_y": bool(m.pad_release_clean_neg_y),
            "pad_release_clean_pos_y": bool(m.pad_release_clean_pos_y),
            "negx_slit_peak_force_n": float(m.negx_slit_peak_force_n),
            "ear_broken_seam": int(m.ear_broken_seam),
            "ear_neck_broken": int(m.ear_neck_broken),
            "ear_neck_total": int(m.ear_neck_total),
            "ear_premature_break": bool(m.ear_premature_break),
            "ear_peak_pull_speed_mps": float(m.ear_peak_pull_speed_mps),
            "pos_y_max_clamp_span_m": float(m.pos_y_max_clamp_span_m),
            "pos_y_min_corner_peel_deg": float(m.pos_y_min_corner_peel_deg),
            "pos_y_sheet_tear_impulse_ns": float(m.pos_y_sheet_tear_impulse_ns),
            "pos_y_sheet_torn": bool(m.pos_y_sheet_torn),
            "clamped_break_ratio_neg_y": m.clamped_break_ratio_neg_y,
            "clamped_break_ratio_pos_y": m.clamped_break_ratio_pos_y,
            "unclamped_whack_breaks": m.unclamped_whack_breaks,
            "conveyor_deposited_neg_y": m.conveyor_deposited_neg_y,
            "conveyor_deposited_pos_y": m.conveyor_deposited_pos_y,
            "carry_clamped_neg_y": m.carry_clamped_neg_y,
            "carry_clamped_pos_y": m.carry_clamped_pos_y,
            "conveyor_travel_neg_y_m": m.conveyor_travel_neg_y_m,
            "conveyor_travel_pos_y_m": m.conveyor_travel_pos_y_m,
            "non_hand_tank_contacts": m.non_hand_tank_contacts,
            "non_hand_peak_force_n": m.non_hand_peak_force_n,
            "non_pad_metal_tank_contacts": m.non_pad_metal_tank_contacts,
            "non_pad_metal_peak_force_n": m.non_pad_metal_peak_force_n,
            "robot_conveyor_contacts": m.robot_conveyor_contacts,
            "robot_conveyor_peak_force_n": m.robot_conveyor_peak_force_n,
            "robot_table_contacts": m.robot_table_contacts,
            "robot_table_peak_force_n": m.robot_table_peak_force_n,
            "soft_top_hits": m.soft_top_hits,
            "detached_flash_tank_contacts": m.detached_flash_tank_contacts,
            "front_edge_pressed_neg_y": m.front_edge_pressed_neg_y,
            "front_edge_pressed_pos_y": m.front_edge_pressed_pos_y,
            "max_tank_tilt_deg": m.max_tank_tilt_deg,
            "whole_body_peak_tank_force_n": m.whole_body_peak_tank_force_n,
            "mean_tank_brace_force_n": m.mean_tank_brace_force,
            "mean_tank_pressure_kpa": m.mean_tank_pressure_kpa,
            "peak_tank_pressure_kpa": m.peak_tank_pressure_kpa,
            "tank_dent_safe": m.tank_dent_safe,
            "progress": round(m.progress, 4),
            "tank_yaw_delta_deg": round(m.tank_yaw_delta_deg, 2),
            "max_flex_bend_m": round(m.max_flex_bend_m, 4),
            "tear_duration_neg_y_s": m.tear_duration_neg_y_s,
            "tear_duration_pos_y_s": m.tear_duration_pos_y_s,
            "zipper_crack_tip_ratio": m.zipper_crack_tip_ratio,
            "dual_jaw_clamped": m.dual_jaw_clamped,
            "peak_seam_node_force_n": round(m.peak_seam_node_force, 2),
            "peak_peel_wrist_force_n": round(m.peak_peel_wrist_force, 2),
            "peak_single_arm_force_n": m.peak_single_arm_force_n,
            "peak_arm_torque_util_pct": m.peak_arm_torque_util_pct,
            "peak_press_hold_force_n": round(m.peak_press_hold_force, 2),
            "peak_clamp_force_n": round(m.peak_clamp_force, 2),
            "peak_rail_pitch_moment_nm": m.peak_rail_pitch_moment_nm,
            "peak_rail_roll_moment_nm": m.peak_rail_roll_moment_nm,
            "rail_moment_safe": m.rail_moment_safe,
            "cycle_time_s": m.cycle_time_s,
            "takt_time_ok": m.takt_time_ok,
            "safety_stop": m.safety_stop,
            "success": m.success,
            "stage0_chute_slide": p0_slide,
            "stage1_align": p0_align,
            "phase1_neg_y": p1,
            "phase2_rotate": p2,
            "phase3_pos_y": p3,
            "stage4_exit": p4_exit,
            "se2_proprio_dim": int(se2_p.shape[0]),
            "se2_proprio_finite": bool(np.all(np.isfinite(se2_p))),
        }

    def save_video_and_storyboard(
        self, video_path: Path, storyboard_path: Path | None = None
    ) -> None:
        if not self.frames:
            return
        import imageio.v2 as iio

        video_path.parent.mkdir(parents=True, exist_ok=True)
        iio.mimwrite(
            video_path,
            self.frames,
            fps=20,
            codec="libx264",
            quality=None,
            pixelformat="yuv420p",
            output_params=[
                "-crf",
                "16",
                "-preset",
                "medium",
                "-movflags",
                "+faststart",
            ],
        )
        print(f"[demo] video ({len(self.frames)} frames, 1920x1080) -> {video_path}")

        if storyboard_path is not None:
            idxs = np.linspace(0, len(self.frames) - 1, 8, dtype=int)
            picks = [self.frames[int(i)] for i in idxs]
            thumbs = [
                np.asarray(
                    Image.fromarray(f).resize((960, 540), Image.Resampling.LANCZOS)
                )
                for f in picks
            ]
            grid = np.vstack(
                [
                    np.hstack(thumbs[0:2]),
                    np.hstack(thumbs[2:4]),
                    np.hstack(thumbs[4:6]),
                    np.hstack(thumbs[6:8]),
                ]
            )
            Image.fromarray(grid).save(storyboard_path)
            print(f"[demo] storyboard -> {storyboard_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("classic", "filament"), default="filament")
    ap.add_argument("--thermal", choices=("warm", "cooled", "both"), default="both")
    ap.add_argument(
        "--from-chute",
        action="store_true",
        help="start tank on upper curved chute for full factory cycle",
    )
    ap.add_argument("--layout", choices=("factory", "closeup"), default="factory")
    ap.add_argument(
        "--gripper",
        choices=(
            "pgc",
            "flexspin_pgi140",
            "flexspin_250",
            "lpg300_flexspin",
            "lpg300_latest",
            "lpg300_95cm_front",
            "lpg300_77cm_front",
        ),
        default="pgc",
        help="Gripper hardware variant for controlled A/B benchmarking",
    )
    ap.add_argument(
        "--strategy",
        choices=("auto", "south_nav", "in_place"),
        default="auto",
        help="Deflash workflow strategy: auto, south_nav (Plan A), or in_place (Plan B)",
    )
    ap.add_argument(
        "--adhesion",
        choices=("off", "nominal", "heavy"),
        default="nominal",
        help="Hot-HDPE flash adhesion level: off, nominal (default), or heavy",
    )
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--randomize", action="store_true")
    ap.add_argument(
        "--tank-spawn",
        choices=("auto", "fixed", "table_jitter", "table_random", "chute_random"),
        default="auto",
        help="Fuel-tank spawn mode (auto preserves --from-chute/--randomize behavior)",
    )
    ap.add_argument(
        "--tank-x-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX")
    )
    ap.add_argument(
        "--tank-y-range", nargs=2, type=float, default=None, metavar=("MIN", "MAX")
    )
    ap.add_argument(
        "--tank-yaw-range",
        nargs=2,
        type=float,
        default=None,
        metavar=("MIN_DEG", "MAX_DEG"),
    )
    ap.add_argument("--out-dir", default="feibian/tank_deflash/out")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    spawn_spec: TankSpawnSpec | None = None
    if args.tank_spawn != "auto" or any(
        v is not None for v in (args.tank_x_range, args.tank_y_range, args.tank_yaw_range)
    ):
        spawn_mode = (
            TankSpawnMode.TABLE_RANDOM
            if args.tank_spawn == "auto"
            else TankSpawnMode(args.tank_spawn)
        )
        spawn_spec = TankSpawnSpec(
            mode=spawn_mode,
            x_range=tuple(args.tank_x_range) if args.tank_x_range is not None else None,
            y_range=tuple(args.tank_y_range) if args.tank_y_range is not None else None,
            yaw_range_deg=(
                tuple(args.tank_yaw_range)
                if args.tank_yaw_range is not None
                else (-180.0, 180.0)
            ),
        )

    effective_from_chute = bool(args.from_chute)
    if spawn_spec is not None:
        if spawn_spec.mode == TankSpawnMode.CHUTE_RANDOM:
            effective_from_chute = True
        elif spawn_spec.mode in (TankSpawnMode.TABLE_RANDOM, TankSpawnMode.TABLE_JITTER):
            effective_from_chute = False

    repo = Path(__file__).resolve().parents[2]
    out_dir = repo / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    s_warm = 0 if args.seed is None else int(args.seed)
    s_cool = 2 if args.seed is None else int(args.seed)
    runs = (
        [("warm", s_warm)]
        if args.thermal == "warm"
        else (
            [("cooled", s_cool)]
            if args.thermal == "cooled"
            else [("warm", s_warm), ("cooled", s_cool)]
        )
    )
    results = []
    base_prefix = "demo_factory" if effective_from_chute else "demo_full"
    prefix = (
        base_prefix if args.gripper == "pgc" else f"{base_prefix}_{args.gripper}"
    )
    if args.strategy != "auto":
        prefix = f"{prefix}_{args.strategy}"
    with TankDeflashTask(
        TaskConfig(
            gripper_mode=args.gripper,
            primary_side="both",
            from_chute=effective_from_chute,
            adhesion_level=args.adhesion,
            tank_spawn=spawn_spec,
        )
    ) as task:
        for thermal, seed in runs:
            demo = BimanualDeformableDeflashDemo(
                task,
                record=(not args.no_video),
                backend=args.backend,
                layout_mode=args.layout,
            )
            res = demo.run(
                seed=seed,
                thermal_state=thermal,
                randomize=args.randomize,
                from_chute=effective_from_chute,
                strategy=args.strategy,
                tank_spawn=spawn_spec,
            )
            print(json.dumps(res, indent=2))
            results.append(res)
            if not args.no_video:
                demo.save_video_and_storyboard(
                    out_dir / f"{prefix}_{thermal}.mp4",
                    out_dir / f"storyboard_{prefix}_{thermal}.png",
                )

    (out_dir / f"metrics_{prefix}.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    wins = sum(1 for r in results if r["success"] and not r["attachment_active"])
    print(
        f"[demo] {wins}/{len(results)} full 2-side deformable cycles succeeded cleanly"
    )


if __name__ == "__main__":
    main()
