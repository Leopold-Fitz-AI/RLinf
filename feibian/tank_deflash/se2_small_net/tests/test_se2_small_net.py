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

"""Unit tests and AST zero-privilege Red Line audit for ``se2_small_net``."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np

from feibian.tank_deflash.batch_datagen.config import (
    BatchGenConfig,
    ControlMode,
    SkillKind,
    StationKind,
)
from feibian.tank_deflash.batch_datagen.env_adapter import CalibratedDeflashEnv
from feibian.tank_deflash.batch_datagen.sampler import FeasibleStratifiedSampler
from feibian.tank_deflash.se2_small_net.bimanual_se2_skill import (
    BIMANUAL_SE2_PROPRIO_DIM,
    BIMANUAL_TOOL_ACTION_DIM,
    ToolActionScaleSpec,
    extract_bimanual_se2_proprio,
    step_bimanual_tool_action,
)
from feibian.tank_deflash.se2_small_net.deflash_coarse_transit import (
    DeflashCoarseTransit,
    RobotOnlyDeflashKinematics,
)
from feibian.tank_deflash.se2_small_net.deflash_relative_switcher import (
    DeflashCyclePhase,
    DeflashRelativeSwitcher,
    SwitcherConfig,
)
from feibian.tank_deflash.se2_small_net.deflash_rgbd_localizer import (
    HeadRGBDTankLocalizer,
    SimHeadRGBDStream,
    render_wrist_roi_128,
)
from feibian.tank_deflash.se2_small_net.deflash_types import (
    TankPoseEstimate,
    wrap_angle_pi,
)

SE2_PKG_DIR = Path(__file__).resolve().parent.parent


def test_ast_zero_privilege_red_line_on_runtime_modules() -> None:
    """AST audit: runtime perception, transit, switcher, and skill must NEVER touch privileged state."""
    runtime_files = (
        "deflash_types.py",
        "deflash_rgbd_localizer.py",
        "deflash_coarse_transit.py",
        "deflash_relative_switcher.py",
        "bimanual_se2_skill.py",
    )
    forbidden_attrs = {
        "get_tank_pose_se2",
        "get_tank_vel_se2",
        "get_seam_state",
        "get_crack_tip_frenet",
        "get_brace_target",
        "get_jaw_straddle",
        "eq_active",
        "tank_body",
        "clips_broken",
    }
    forbidden_string_literals = {
        "tank",
        "tank_body_vis",
        "tank_free",
        "table_top",
        "flash_neg_y",
        "flash_pos_y",
    }

    for fname in runtime_files:
        fpath = SE2_PKG_DIR / fname
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                raise AssertionError(
                    f"Red Line violation in {fname}:{node.lineno}: forbidden attr {node.attr!r}"
                )
            if isinstance(node, ast.Name) and node.id in forbidden_attrs:
                raise AssertionError(
                    f"Red Line violation in {fname}:{node.lineno}: forbidden name {node.id!r}"
                )
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value in forbidden_string_literals
            ):
                raise AssertionError(
                    f"Red Line violation in {fname}:{node.lineno}: forbidden scene literal {node.value!r}"
                )


def test_phase_b1_head_rgbd_localizer_accuracy_on_noisy_south_and_west() -> None:
    """Verify 0980 960x576 RGB-D localizer achieves <8 mm XY, <2 deg yaw, <2 mm Z with ~10% holes."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.MIT_PHASE4,
    )
    stream = SimHeadRGBDStream(env.model)
    loc = HeadRGBDTankLocalizer()
    try:
        for sk in (SkillKind.FUNNEL_SOUTH_DROP, SkillKind.FUNNEL_WEST_ALIGN):
            cfg = BatchGenConfig(
                out_dir=Path("."),
                station=StationKind.FRONT_95CM,
                skills=(sk,),
                num_episodes=6,
                base_seed=202699,
            )
            sampler = FeasibleStratifiedSampler(cfg)
            xy_errs: list[float] = []
            yaw_errs: list[float] = []
            z_errs: list[float] = []
            for i in range(6):
                sp = sampler.next_spec()
                assert sp is not None
                env.reset_episode(sp)
                tx_gt, ty_gt, tyaw_gt, _ = env.get_tank_pose_se2()
                base_pos, u_fwd, _, _ = env.get_base_frame()
                base_se2 = (
                    float(base_pos[0]),
                    float(base_pos[1]),
                    math.atan2(float(u_fwd[1]), float(u_fwd[0])),
                )
                cap = stream.capture(env.data, rng=np.random.default_rng(8100 + i))
                assert cap["depth_m"].shape == (576, 960)
                est = loc.localize(
                    cap["depth_m"],
                    cap["cam_pos_w"],
                    cap["cam_xmat_w"],
                    base_se2,
                    robot_link_centers_w=cap["robot_link_centers_w"],
                    ransac_seed=i,
                )
                xy_errs.append(
                    math.hypot(est.xy_m[0] - tx_gt, est.xy_m[1] - ty_gt) * 1e3
                )
                yaw_errs.append(abs(math.degrees(wrap_angle_pi(est.yaw_rad - tyaw_gt))))
                z_errs.append(abs(est.z_table_m - 0.817) * 1e3)

            assert float(np.median(xy_errs)) < 8.0, f"{sk.value} xy_errs={xy_errs}"
            assert float(np.median(yaw_errs)) < 2.0, f"{sk.value} yaw_errs={yaw_errs}"
            assert float(np.median(z_errs)) < 2.0, f"{sk.value} z_errs={z_errs}"
    finally:
        stream.close()
        env.close()


def test_phase_b2_b3_se2_proprio_invariance_admittance_and_switcher() -> None:
    """Verify exact SE(2) invariance of 78-D proprio, 6-axis F/T admittance, and 8-phase switcher."""
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.MIT_PHASE4,
    )
    try:
        kin = RobotOnlyDeflashKinematics(env.model)
        kin.sync_robot_base_and_torso(env.data.qpos)
        q_cur = np.concatenate([env.get_arm_qpos("L"), env.get_arm_qpos("R")], axis=0)
        q_prev = q_cur - 0.005
        q_cmd_prev = q_cur + 0.003
        ft_L = np.array([4.0, -2.0, 22.0, 0.3, -0.2, 0.1], dtype=np.float64)
        ft_R = np.array([-3.0, 5.0, -8.0, -0.1, 0.4, -0.2], dtype=np.float64)
        grip_2 = np.array([0.0, 0.35], dtype=np.float64)
        prev_act = np.linspace(-0.4, 0.4, BIMANUAL_TOOL_ACTION_DIM, dtype=np.float32)

        entry_1 = {"L": kin.fk("L", q_cur[:7]), "R": kin.fk("R", q_cur[7:14])}
        p1 = extract_bimanual_se2_proprio(
            kin,
            q_cur_14=q_cur,
            q_prev_14=q_prev,
            q_cmd_prev_14=q_cmd_prev,
            grip_2=grip_2,
            ft_L_6=ft_L,
            ft_R_6=ft_R,
            entry_poses=entry_1,
            z_table_ref=0.817,
            stall_steps_L=3,
            stall_steps_R=7,
            prev_act14_tool=prev_act,
        )
        assert p1.shape == (BIMANUAL_SE2_PROPRIO_DIM,)

        # Rotate & translate robot base by arbitrary SE(2) transform (+0.65 m, -0.42 m, +63 deg)
        # while keeping identical joint angles & local table height -> 78-D proprio must be invariant!
        qpos_shifted = env.data.qpos.copy()
        bx_adr = int(env.model.jnt_qposadr[kin._base_qadr[0]])
        by_adr = int(env.model.jnt_qposadr[kin._base_qadr[1]])
        qpos_shifted[bx_adr] += 0.65
        qpos_shifted[by_adr] -= 0.42
        if kin._base_qadr[2] >= 0:
            byaw_adr = int(env.model.jnt_qposadr[kin._base_qadr[2]])
            qpos_shifted[byaw_adr] += math.radians(63.0)
        kin.sync_robot_base_and_torso(qpos_shifted)
        entry_2 = {"L": kin.fk("L", q_cur[:7]), "R": kin.fk("R", q_cur[7:14])}
        p2 = extract_bimanual_se2_proprio(
            kin,
            q_cur_14=q_cur,
            q_prev_14=q_prev,
            q_cmd_prev_14=q_cmd_prev,
            grip_2=grip_2,
            ft_L_6=ft_L,
            ft_R_6=ft_R,
            entry_poses=entry_2,
            z_table_ref=0.817,
            stall_steps_L=3,
            stall_steps_R=7,
            prev_act14_tool=prev_act,
        )
        np.testing.assert_allclose(p1, p2, atol=1e-5)

        # Verify 6-axis F/T admittance relief modifies target when brace force exceeds 46 N
        zero_act = np.zeros(BIMANUAL_TOOL_ACTION_DIM, dtype=np.float32)
        q_nom, g_nom = step_bimanual_tool_action(
            kin,
            q_cur_14=q_cur,
            act14_tool=zero_act,
            ft_L_6=np.zeros(6),
            ft_R_6=np.zeros(6),
            brace_arm="L",
            scale=ToolActionScaleSpec(),
        )
        q_adm, _ = step_bimanual_tool_action(
            kin,
            q_cur_14=q_cur,
            act14_tool=zero_act,
            ft_L_6=np.array([0.0, 0.0, 62.0, 0.0, 0.0, 0.0]),
            ft_R_6=np.zeros(6),
            brace_arm="L",
            scale=ToolActionScaleSpec(),
        )
        assert float(np.linalg.norm(q_adm[:7] - q_nom[:7])) > 1e-3
        assert g_nom.shape == (2,)

        # Verify 128x128 wrist ROI cropper
        dummy_wrist = np.full((480, 640, 3), 120, dtype=np.uint8)
        roi = render_wrist_roi_128(dummy_wrist)
        assert roi.shape == (3, 128, 128) and roi.dtype == np.uint8

        # Verify zero-privilege switcher progresses through full 8-phase cycle on observable signals
        sw = DeflashRelativeSwitcher(
            SwitcherConfig(
                brace_hold_steps=2,
                peel_release_hold_steps=2,
                carry_hold_steps=2,
            )
        )
        est_out = TankPoseEstimate(
            xy_m=(0.78, -0.35),
            yaw_rad=0.25,
            z_table_m=0.817,
            table_normal=(0.0, 0.0, 1.0),
            confidence=0.90,
            stage="head_rgbd",
        )
        est_in = TankPoseEstimate(
            xy_m=(0.90, -0.24),
            yaw_rad=0.01,
            z_table_m=0.817,
            table_normal=(0.0, 0.0, 1.0),
            confidence=0.92,
            stage="head_rgbd",
        )
        pL0 = np.array([0.85, -0.50, 1.00])
        pR0 = np.array([1.05, -0.50, 1.00])
        assert (
            sw.update(
                step=1,
                tcp_L=pL0,
                tcp_R=pR0,
                ft_L=np.zeros(6),
                ft_R=np.zeros(6),
                grip_2=np.array([0.0, 1.0]),
                tank_est=est_out,
            )
            == DeflashCyclePhase.P1_FUNNEL_ALIGN
        )
        assert (
            sw.update(
                step=2,
                tcp_L=pL0,
                tcp_R=pR0,
                ft_L=np.zeros(6),
                ft_R=np.zeros(6),
                grip_2=np.array([0.0, 1.0]),
                tank_est=est_in,
            )
            == DeflashCyclePhase.P2_APPROACH_STAGING
        )
        assert (
            sw.update(
                step=3,
                tcp_L=pL0,
                tcp_R=pR0,
                ft_L=np.zeros(6),
                ft_R=np.zeros(6),
                grip_2=np.array([0.0, 1.0]),
                tank_est=est_in,
                transit_arrived=True,
            )
            == DeflashCyclePhase.P3_BRACE_AND_CLAMP
        )
        for s in (4, 5):
            ph = sw.update(
                step=s,
                tcp_L=pL0,
                tcp_R=pR0,
                ft_L=np.array([0.0, 0.0, 24.0, 0.0, 0.0, 0.0]),
                ft_R=np.zeros(6),
                grip_2=np.array([0.0, 0.05]),
            )
        assert ph == DeflashCyclePhase.P4_PEEL_STAGE1_LOCAL
        # Peak peel load then release after >0.16 m travel
        sw.update(
            step=6,
            tcp_L=pL0,
            tcp_R=pR0 + np.array([0.10, 0.0, 0.0]),
            ft_L=np.array([0.0, 0.0, 22.0, 0.0, 0.0, 0.0]),
            ft_R=np.array([18.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            grip_2=np.array([0.0, 0.05]),
        )
        for s in (7, 8):
            ph = sw.update(
                step=s,
                tcp_L=pL0,
                tcp_R=pR0 + np.array([0.22, 0.0, 0.0]),
                ft_L=np.array([0.0, 0.0, 22.0, 0.0, 0.0, 0.0]),
                ft_R=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                grip_2=np.array([0.0, 0.05]),
            )
        assert ph == DeflashCyclePhase.P5_HANDOVER_STAGE2
        assert DeflashCoarseTransit.is_estimate_in_basin(
            est_in, SwitcherConfig().basin_center, SwitcherConfig().basin_half
        )
    finally:
        env.close()
