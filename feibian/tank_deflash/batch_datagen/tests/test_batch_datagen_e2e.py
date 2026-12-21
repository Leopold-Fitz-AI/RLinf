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

"""End-to-end unit and integration tests for batch_datagen."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from feibian.tank_deflash.batch_datagen.config import (
    SKILL_TASK_PROMPTS,
    BatchGenConfig,
    ControlMode,
    EpisodeSpec,
    QualityGateSpec,
    SkillKind,
    StationKind,
    VisualDRSpec,
    VlaContractConfig,
    load_calibration_bundle,
    resolve_station_spec,
)
from feibian.tank_deflash.batch_datagen.env_adapter import CalibratedDeflashEnv
from feibian.tank_deflash.batch_datagen.ik_solver import GuardedDiffIK
from feibian.tank_deflash.batch_datagen.orchestrator import run_full_batch
from feibian.tank_deflash.batch_datagen.primitives import SkillExecutor
from feibian.tank_deflash.batch_datagen.render_export import (
    HAS_PYARROW,
    CausalCameraDelayBuffer,
    CoherentVisualDR,
    RunningStatsAccumulator,
    SharedSceneRenderer,
    VisualDRSample,
    assign_parent_splits,
    run_parallel_render_and_export,
    verify_lerobot_v21_export,
)
from feibian.tank_deflash.batch_datagen.sampler import (
    FeasibleStratifiedSampler,
    make_branch_specs,
)
from feibian.tank_deflash.batch_datagen.tape import (
    CompactPhysicsTape,
    build_tape_from_rollout,
    derive_policy_steps,
    evaluate_quality_gate,
    read_tape_h5,
    verify_tape_replay,
    write_tape_h5,
)


def test_sampler_determinism_yaw_convention_and_branching(tmp_path: Path) -> None:
    cfg = BatchGenConfig(
        out_dir=tmp_path,
        skills=(
            SkillKind.FUNNEL_SOUTH_DROP,
            SkillKind.PEEL_LONG_FIXED,
            SkillKind.FUNNEL_WEST_ALIGN,
            SkillKind.PEEL_SHORT_WEST,
        ),
        num_episodes=8,
        base_seed=1234,
    )
    s1 = FeasibleStratifiedSampler(cfg)
    s2 = FeasibleStratifiedSampler(cfg)
    specs1 = [s1.next_spec() for _ in range(8)]
    specs2 = [s2.next_spec() for _ in range(8)]
    assert all(sp is not None for sp in specs1)
    assert [sp.to_dict() for sp in specs1 if sp is not None] == [
        sp.to_dict() for sp in specs2 if sp is not None
    ]

    for sp in specs1:
        assert sp is not None
        if sp.skill in (SkillKind.PEEL_LONG_FIXED, SkillKind.FUNNEL_SOUTH_DROP):
            assert abs(sp.tank_yaw_rad) < 0.6
        elif sp.skill in (SkillKind.PEEL_SHORT_WEST, SkillKind.FUNNEL_WEST_ALIGN):
            delta = abs(
                ((sp.tank_yaw_rad - 0.5 * math.pi + math.pi) % (2 * math.pi)) - math.pi
            )
            assert delta < 0.6

    assert specs1[0] is not None
    branches = make_branch_specs(specs1[0], 3)
    assert len(branches) == 3
    assert all(b.parent_episode_id == specs1[0].parent_episode_id for b in branches)
    assert len({b.seed for b in branches}) == 3


def test_causal_camera_delay_and_parent_grouped_splits() -> None:
    contract = VlaContractConfig()
    buf = CausalCameraDelayBuffer(contract, rng=np.random.default_rng(7))
    for k in range(10):
        t = k * 0.04
        frame = np.full((8, 8, 3), k, dtype=np.uint8)
        buf.push("head_cam", t, frame)
        delayed = buf.get_latest("head_cam", t)
        assert int(delayed[0, 0, 0]) <= k
        if k >= 4:
            assert int(delayed[0, 0, 0]) < k

    parents = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    split_map = assign_parent_splits(parents, val_fraction=0.2, seed=42)
    assert set(split_map.keys()) == {0, 1, 2, 3, 4}
    assert "train" in split_map.values()
    assert "val" in split_map.values()


def test_running_stats_accumulator_exact_merge() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(loc=2.5, scale=0.7, size=(200, 4)).astype(np.float32)
    b = rng.normal(loc=-1.0, scale=1.3, size=(150, 4)).astype(np.float32)
    acc1 = RunningStatsAccumulator(dim=4, max_reservoir=500, seed=1)
    acc2 = RunningStatsAccumulator(dim=4, max_reservoir=500, seed=2)
    acc1.update_batch(a)
    acc2.update_batch(b)
    acc1.merge_payload(acc2.to_payload())
    summary = acc1.finalize()
    combined = np.concatenate([a, b], axis=0)
    np.testing.assert_allclose(summary["mean"], combined.mean(axis=0), atol=1e-4)
    np.testing.assert_allclose(summary["std"], combined.std(axis=0), atol=1e-3)
    np.testing.assert_allclose(summary["min"], combined.min(axis=0), atol=1e-5)
    np.testing.assert_allclose(summary["max"], combined.max(axis=0), atol=1e-5)


def test_ik_reachability_and_real_peel_rollout_replay(tmp_path: Path) -> None:
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.POSITION_FF,
    )
    try:
        ik = GuardedDiffIK(env)
        executor = SkillExecutor(env, ik)

        ok_nom, _ = ik.check_pose_reachability(
            0.90, -0.24, 0.0, SkillKind.PEEL_LONG_FIXED
        )
        ok_short, _ = ik.check_pose_reachability(
            0.90, -0.24, math.pi, SkillKind.PEEL_SHORT_FIXED
        )
        ok_west, _ = ik.check_pose_reachability(
            0.96, 0.0, 0.5 * math.pi, SkillKind.PEEL_SHORT_WEST
        )
        ok_oob, _ = ik.check_pose_reachability(
            2.50, 2.50, 0.0, SkillKind.PEEL_LONG_FIXED
        )
        assert ok_nom is True
        assert ok_short is True
        assert ok_west is True
        assert ok_oob is False

        spec = EpisodeSpec(
            episode_id=1,
            seed=101,
            parent_episode_id=1,
            skill=SkillKind.ALIGN_SOUTH_FIXED,
            station=StationKind.FRONT_95CM,
            control_mode=ControlMode.POSITION_FF,
            tank_x=0.83,
            tank_y=-0.24,
            tank_yaw_rad=0.0,
            thermal_state="warm",
            adhesion_level="nominal",
        )
        res = executor.run_episode(spec, capture_branch_snapshot=False)
        assert res.success, f"Rollout failed: {res.failure_reason}"

        tape = build_tape_from_rollout(res, env)
        gate_ok, reasons = evaluate_quality_gate(tape, QualityGateSpec())
        assert gate_ok, f"Quality gate failed: {reasons}"
        assert float(np.std(tape.tau_arm)) > 0.1
        assert (
            float(np.max(np.linalg.norm(tape.ft_ext_L[:, :3], axis=-1))) > 5.0
            or float(np.max(np.linalg.norm(tape.ft_ext_R[:, :3], axis=-1))) > 5.0
        )

        tape_path = tmp_path / "ep_000001.h5"
        write_tape_h5(tape, tape_path)
        loaded = read_tape_h5(tape_path)
        np.testing.assert_allclose(loaded.qpos, tape.qpos)
        np.testing.assert_allclose(loaded.tau_arm, tape.tau_arm)
        np.testing.assert_allclose(loaded.ft_ext_L, tape.ft_ext_L)

        derived = derive_policy_steps(loaded, policy_hz=25.0)
        assert derived["state_56"].shape[1] == 56
        assert derived["state_28"].shape[1] == 28
        assert derived["action_16"].shape[1] == 16

        replay = verify_tape_replay(loaded, env, max_rmse_mm=5.0)
        assert replay["passed"], f"Replay failed: {replay}"
        assert replay["max_tcp_rmse_mm"] < 2.0
    finally:
        env.close()


def test_end_to_end_multiprocess_batch_with_filament_export(tmp_path: Path) -> None:
    cfg = BatchGenConfig(
        out_dir=tmp_path / "e2e_batch",
        station=StationKind.FRONT_95CM,
        skills=(
            SkillKind.FUNNEL_SOUTH_DROP,
            SkillKind.PEEL_LONG_FIXED,
            SkillKind.FUNNEL_WEST_ALIGN,
            SkillKind.PEEL_SHORT_WEST,
        ),
        control_mode=ControlMode.MIT_PHASE4,
        num_episodes=4,
        base_seed=777,
        pass1_workers=4,
        pass2_workers=2,
        branches_per_prefix=1,
        target_peel_seams=8,
        visual_dr=VisualDRSpec(num_dr_copies=2, render_backend="filament"),
        verify_replay_fraction=0.5,
    )
    report = run_full_batch(cfg)
    assert report["pass1"]["num_accepted"] == 4
    assert report["pass2"]["total_episodes"] == 8
    lerobot_dir = cfg.out_dir / "lerobot_v21"
    verify = verify_lerobot_v21_export(lerobot_dir)
    assert verify["verified"], f"LeRobot verification failed: {verify}"


def _sobel_grad_corr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    def _sobel_mag(im: np.ndarray) -> np.ndarray:
        g = im.astype(np.float32).mean(axis=2)
        gx = (
            -g[:-2, :-2]
            + g[:-2, 2:]
            - 2.0 * g[1:-1, :-2]
            + 2.0 * g[1:-1, 2:]
            - g[2:, :-2]
            + g[2:, 2:]
        )
        gy = (
            -g[:-2, :-2]
            - 2.0 * g[:-2, 1:-1]
            - g[:-2, 2:]
            + g[2:, :-2]
            + 2.0 * g[2:, 1:-1]
            + g[2:, 2:]
        )
        return np.hypot(gx, gy)

    ea = _sobel_mag(img_a)
    eb = _sobel_mag(img_b)
    ea = ea - ea.mean()
    eb = eb - eb.mean()
    return float((ea * eb).sum() / (np.linalg.norm(ea) * np.linalg.norm(eb) + 1e-12))


def test_filament_camera_alignment_and_zero_ssr_crosstalk() -> None:
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.POSITION_FF,
    )
    try:
        spec = EpisodeSpec(
            episode_id=0,
            seed=42,
            parent_episode_id=0,
            skill=SkillKind.PEEL_LONG_FIXED,
            station=StationKind.FRONT_95CM,
            control_mode=ControlMode.POSITION_FF,
            tank_x=0.90,
            tank_y=-0.24,
            tank_yaw_rad=0.0,
        )
        env.reset_episode(spec)
        calib_95 = load_calibration_bundle(station=StationKind.FRONT_95CM)["real2sim"]

        # Verify mjv_averageCamera eliminates the -34 mm VR left-eye camera offset (< 0.001 mm)
        scn = mujoco.MjvScene(env.model, maxgeom=1)
        for cam in ("head_cam", "L_wrist_cam", "R_wrist_cam"):
            cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
            vcam = mujoco.MjvCamera()
            vcam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            vcam.fixedcamid = cid
            mujoco.mjv_updateCamera(env.model, env.data, vcam, scn)
            avg_cam = mujoco.mjv_averageCamera(scn.camera[0], scn.camera[1])
            err_mm = (
                float(np.linalg.norm(np.asarray(avg_cam.pos) - env.data.cam_xpos[cid]))
                * 1000.0
            )
            assert err_mm < 0.001, f"{cam} origin offset {err_mm:.6f} mm >= 0.001 mm"

        with SharedSceneRenderer(env.model, backend="filament", calib=calib_95) as r_fl:
            fl_imgs = r_fl.render_step(env.data)
        with SharedSceneRenderer(env.model, backend="classic", calib=calib_95) as r_cl:
            cl_imgs = r_cl.render_step(env.data)

        for cam in ("head_cam", "L_wrist_cam", "R_wrist_cam"):
            corr = _sobel_grad_corr(fl_imgs[cam], cl_imgs[cam])
            assert corr >= 0.70, (
                f"{cam} Filament-vs-Classic gradient corr {corr:.4f} < 0.70"
            )

        # Shared multi-camera atlas must have 0.0 pixel SSR crosstalk vs standalone single-camera render
        single_contract = VlaContractConfig(cameras=("head_cam",))
        with SharedSceneRenderer(
            env.model, vla_contract=single_contract, backend="filament", calib=calib_95
        ) as r_single:
            single_head = r_single.render_step(env.data)["head_cam"]
        max_crosstalk = float(
            np.abs(
                fl_imgs["head_cam"].astype(np.float32) - single_head.astype(np.float32)
            ).max()
        )
        assert max_crosstalk == 0.0, (
            f"Expected 0.0 SSR atlas crosstalk, got max diff {max_crosstalk}"
        )
    finally:
        env.close()


def test_filament_visual_dr_flexcomp_lights_roughness_and_bright_albedo() -> None:
    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM,
        control_mode=ControlMode.POSITION_FF,
    )
    try:
        spec = EpisodeSpec(
            episode_id=0,
            seed=42,
            parent_episode_id=0,
            skill=SkillKind.PEEL_LONG_FIXED,
            station=StationKind.FRONT_95CM,
            control_mode=ControlMode.POSITION_FF,
            tank_x=0.90,
            tank_y=-0.24,
            tank_yaw_rad=0.0,
        )
        env.reset_episode(spec)
        m, d = env.model, env.data
        calib_95 = load_calibration_bundle(station=StationKind.FRONT_95CM)["real2sim"]
        single_head_contract = VlaContractConfig(cameras=("head_cam",))

        orig_mat_rgba = m.mat_rgba.copy()
        orig_mat_rough = m.mat_roughness.copy()
        orig_flex_rgba = m.flex_rgba.copy()
        orig_light_int = m.light_intensity.copy()
        orig_light_dir = m.light_dir.copy()

        dr = CoherentVisualDR(cameras=("head_cam", "L_wrist_cam", "R_wrist_cam"))

        def _render_head_fl() -> np.ndarray:
            with SharedSceneRenderer(
                m, vla_contract=single_head_contract, backend="filament", calib=calib_95
            ) as rend:
                return rend.render_step(d)["head_cam"].copy()

        # 1. Clean baseline initializes zero-intensity XML scene lights to calibrated intensities > 0
        dr.apply_to_model(m, VisualDRSample(dr_copy_idx=0, is_clean=True, seed=0))
        assert all(float(m.light_intensity[i]) > 0.0 for i in range(m.nlight)), (
            f"Expected all scene lights > 0.0, got {m.light_intensity.tolist()}"
        )

        # 2. Live <flexcomp> albedo DR (darkening & non-clamped brightening, ROI mean_abs_diff > 5.0)
        dr.apply_to_model(
            m,
            VisualDRSample(
                dr_copy_idx=1,
                is_clean=False,
                seed=0,
                flash_albedo_scale=(1.0, 1.0, 1.0),
            ),
        )
        im_base = _render_head_fl()

        dr.apply_to_model(
            m,
            VisualDRSample(
                dr_copy_idx=1,
                is_clean=False,
                seed=1,
                flash_albedo_scale=(1.0, 0.0, 1.0),
            ),
        )
        assert not np.allclose(m.flex_rgba[:, :3], orig_flex_rgba[:, :3])
        im_mag = _render_head_fl()
        flash_roi = (
            np.abs(im_mag.astype(np.float32) - im_base.astype(np.float32)).max(axis=2)
            > 2.0
        )
        assert int(flash_roi.sum()) > 500

        dr.apply_to_model(
            m,
            VisualDRSample(
                dr_copy_idx=1,
                is_clean=False,
                seed=2,
                flash_albedo_scale=(0.4, 0.4, 0.4),
            ),
        )
        im_dark = _render_head_fl()
        dr.apply_to_model(
            m,
            VisualDRSample(
                dr_copy_idx=1,
                is_clean=False,
                seed=3,
                flash_albedo_scale=(1.8, 1.8, 1.8),
            ),
        )
        assert float(m.flex_rgba[0, 0]) > 1.0, (
            "Bright flash flex_rgba was clamped to 1.0"
        )
        im_bright = _render_head_fl()

        dark_signed = float(
            (im_dark.astype(np.float32) - im_base.astype(np.float32))[flash_roi].mean()
        )
        bright_signed = float(
            (im_bright.astype(np.float32) - im_base.astype(np.float32))[
                flash_roi
            ].mean()
        )
        assert dark_signed < -5.0, (
            f"Expected flash darkening < -5.0, got {dark_signed:.2f}"
        )
        assert bright_signed > 5.0, (
            f"Expected flash brightening > +5.0, got {bright_signed:.2f}"
        )

        # 3. Live scene lights DR: intensity, position/direction, and color temperature
        dr.apply_to_model(
            m,
            VisualDRSample(
                dr_copy_idx=1, is_clean=False, seed=10, ibl_intensity_scale=1.45
            ),
        )
        im_lint = _render_head_fl()
        assert (
            float(
                np.abs(im_lint.astype(np.float32) - im_base.astype(np.float32)).mean()
            )
            > 1.0
        )

        dr.apply_to_model(
            m,
            VisualDRSample(
                dr_copy_idx=1,
                is_clean=False,
                seed=11,
                light_pos_jitter_m=[
                    [0.0, 0.0, 0.0],
                    [0.45, -0.45, 0.0],
                    [0.45, -0.45, -0.2],
                    [-0.45, 0.45, 0.0],
                ],
            ),
        )
        im_lpos = _render_head_fl()
        assert (
            float(
                np.abs(im_lpos.astype(np.float32) - im_base.astype(np.float32)).mean()
            )
            > 0.5
        )

        dr.apply_to_model(
            m,
            VisualDRSample(
                dr_copy_idx=1,
                is_clean=False,
                seed=12,
                light_diffuse_scale=(1.25, 1.0, 0.75),
            ),
        )
        im_lcol = _render_head_fl()
        assert (
            float(
                np.abs(im_lcol.astype(np.float32) - im_base.astype(np.float32)).mean()
            )
            > 0.3
        )

        # 4. Roughness texture compensation (no double-multiplication) & non-clamped table bright albedo
        mid_tbl = mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_MATERIAL, "stainless_steel_mat"
        )
        mid_tank = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "tank_hdpe_mat")
        dr.apply_to_model(
            m,
            VisualDRSample(
                dr_copy_idx=1,
                is_clean=False,
                seed=20,
                table_roughness=0.18,
                tank_roughness=0.25,
                table_albedo_scale=1.25,
            ),
        )
        tbl_tmean = dr._mat_rough_tex_mean[mid_tbl]
        tank_tmean = dr._mat_rough_tex_mean[mid_tank]
        assert tbl_tmean is not None and tank_tmean is not None
        assert abs(float(m.mat_roughness[mid_tbl]) * tbl_tmean - 0.18) < 1e-3
        assert abs(float(m.mat_roughness[mid_tank]) * tank_tmean - 0.25) < 1e-3
        assert float(m.mat_rgba[mid_tbl, 0]) > 1.2, (
            "Bright table mat_rgba was clamped to 1.0"
        )
        im_rlow = _render_head_fl()

        dr.apply_to_model(
            m,
            VisualDRSample(
                dr_copy_idx=1,
                is_clean=False,
                seed=21,
                table_roughness=0.65,
                tank_roughness=0.72,
                table_albedo_scale=1.25,
            ),
        )
        assert abs(float(m.mat_roughness[mid_tbl]) * tbl_tmean - 0.65) < 1e-3
        assert abs(float(m.mat_roughness[mid_tank]) * tank_tmean - 0.72) < 1e-3
        im_rhi = _render_head_fl()
        assert (
            float(np.abs(im_rhi.astype(np.float32) - im_rlow.astype(np.float32)).mean())
            > 1.0
        )

        # 5. Exact restore
        dr.restore(m)
        np.testing.assert_array_equal(m.mat_rgba, orig_mat_rgba)
        np.testing.assert_array_equal(m.mat_roughness, orig_mat_rough)
        np.testing.assert_array_equal(m.flex_rgba, orig_flex_rgba)
        np.testing.assert_array_equal(m.light_intensity, orig_light_int)
        np.testing.assert_array_equal(m.light_dir, orig_light_dir)
    finally:
        env.close()


def test_lerobot_export_openpi_norm_stats_codec_and_hdf5_fallback(
    tmp_path: Path,
) -> None:
    from feibian.tank_deflash.real2sim.export_lerobot_v21 import (
        _count_mp4_frames,
        _probe_mp4_codec,
        _write_mp4,
    )

    sp95 = resolve_station_spec(StationKind.FRONT_95CM)
    m = mujoco.MjModel.from_xml_path(str(sp95.scene_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    tapes_dir = tmp_path / "tapes"
    tapes_dir.mkdir(parents=True)
    n_50hz = 10
    qpos_seq = np.repeat(d.qpos[None, :].astype(np.float32), n_50hz, axis=0)
    qvel_seq = np.zeros((n_50hz, m.nv), dtype=np.float32)
    eq_seq = np.repeat(d.eq_active[None, :].astype(np.uint8), n_50hz, axis=0)
    for ep_i in range(2):
        ep_spec = EpisodeSpec(
            episode_id=ep_i,
            seed=200 + ep_i,
            parent_episode_id=ep_i,
            skill=SkillKind.PEEL_LONG_FIXED,
            station=StationKind.FRONT_95CM,
            control_mode=ControlMode.MIT_PHASE4,
            tank_x=0.90,
            tank_y=-0.24,
            tank_yaw_rad=0.0,
        )
        tape = CompactPhysicsTape(
            sim_time=np.arange(n_50hz, dtype=np.float64) * 0.02,
            qpos=qpos_seq,
            qvel=qvel_seq,
            q_arm=(
                np.linspace(0.0, 0.1 + 0.05 * ep_i, n_50hz)[:, None] * np.ones((1, 14))
            ).astype(np.float32),
            qd_arm=np.full((n_50hz, 14), 0.02, dtype=np.float32),
            tau_arm=np.full((n_50hz, 14), 1.5, dtype=np.float32),
            q_cmd=(
                np.linspace(0.0, 0.12 + 0.05 * ep_i, n_50hz)[:, None] * np.ones((1, 14))
            ).astype(np.float32),
            grip_state=np.ones((n_50hz, 2), dtype=np.float32),
            grip_cmd=np.ones((n_50hz, 2), dtype=np.float32),
            ft_ext_L=np.full((n_50hz, 6), 0.5, dtype=np.float32),
            ft_ext_R=np.full((n_50hz, 6), -0.5, dtype=np.float32),
            eq_active=eq_seq,
            phase_id=np.ones(n_50hz, dtype=np.uint8),
            init_qpos=d.qpos.copy(),
            init_qvel=np.zeros(m.nv, dtype=np.float64),
            init_eq_active=d.eq_active.astype(np.uint8).copy(),
            spec_json=json.dumps(ep_spec.to_dict()),
            metrics_json=json.dumps({"safety_envelope_ok": True, "broken_seams": 33}),
        )
        write_tape_h5(tape, tapes_dir / f"ep_{ep_i:06d}.h5")

    cfg = BatchGenConfig(
        out_dir=tmp_path,
        station=StationKind.FRONT_95CM,
        pass2_workers=1,
        visual_dr=VisualDRSpec(num_dr_copies=2, render_backend="filament"),
    )
    manifest = run_parallel_render_and_export(cfg)
    lerobot_dir = tmp_path / "lerobot_v21"
    verify = verify_lerobot_v21_export(lerobot_dir)
    assert verify["verified"]

    # OpenPI norm_stats.json compatibility: no nested "images" dict inside norm_stats
    payload = json.loads((lerobot_dir / "norm_stats.json").read_text(encoding="utf-8"))
    norm = payload["norm_stats"]
    assert "images" not in norm
    assert "image_stats" in payload
    assert set(norm.keys()) == {"state", "state_full56", "actions"}
    for key, stats_dict in norm.items():
        for stat_k in ("mean", "std", "q01", "q99"):
            vec = np.asarray(stats_dict[stat_k], dtype=np.float64)
            assert vec.ndim == 1 and vec.size > 0 and np.all(np.isfinite(vec)), (
                f"Invalid norm_stats[{key}][{stat_k}]"
            )
        assert np.all(np.asarray(stats_dict["std"], dtype=np.float64) > 0.0)

    info = json.loads((lerobot_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    expected_fmt = "parquet" if HAS_PYARROW else "hdf5_fallback"
    assert info["data_format"] == expected_fmt
    assert manifest["data_format"] == expected_fmt
    assert info["pyarrow_available"] is HAS_PYARROW

    # export_lerobot_v21._write_mp4 must encode genuine H.264 via imageio_ffmpeg when PyAV is absent
    vid_path = tmp_path / "codec_check.mp4"
    frames = np.full((6, 64, 64, 3), 128, dtype=np.uint8)
    codec = _write_mp4(frames, vid_path, fps=25)
    assert codec == "h264"
    assert "h264" in _probe_mp4_codec(vid_path)
    n_vid, wh_vid = _count_mp4_frames(vid_path)
    assert n_vid == 6 and wh_vid == (64, 64)


def test_sim_collector_bridge_station_fov_aspect_glare_and_prompts() -> None:
    from feibian.tank_deflash.real2sim.sim_collector_bridge import (
        apply_calibrated_cameras_to_model,
        apply_imaging_dr,
        apply_rich_visual_dr_to_model,
        get_camera_native_render_wh,
        get_head_cam_crop_fracs,
        load_real2sim_profile,
        resolve_canonical_task_prompt,
        restore_cameras_on_model,
        restore_rich_visual_dr_on_model,
    )

    calib = load_real2sim_profile()["calib"]
    m95 = mujoco.MjModel.from_xml_path(
        str(resolve_station_spec(StationKind.FRONT_95CM).scene_xml)
    )
    m77 = mujoco.MjModel.from_xml_path(
        str(resolve_station_spec(StationKind.FRONT_77CM).scene_xml)
    )

    b95 = apply_calibrated_cameras_to_model(m95, calib)
    b77 = apply_calibrated_cameras_to_model(m77, calib)
    cid95 = mujoco.mj_name2id(m95, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
    cid77 = mujoco.mj_name2id(m77, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
    assert abs(float(m95.cam_fovy[cid95]) - 90.06) < 0.05
    assert abs(float(m77.cam_fovy[cid77]) - 80.08) < 0.05

    wh95 = get_camera_native_render_wh("head_cam", calib, model=m95)
    wh77 = get_camera_native_render_wh("head_cam", calib, model=m77)
    top95, bot95, side95 = get_head_cam_crop_fracs(calib, model=m95)
    top77, bot77, side77 = get_head_cam_crop_fracs(calib, model=m77)
    aspect_95 = (wh95[0] * (1.0 - 2.0 * side95)) / (wh95[1] * (1.0 - top95 - bot95))
    aspect_77 = (wh77[0] * (1.0 - 2.0 * side77)) / (wh77[1] * (1.0 - top77 - bot77))
    assert wh95 == (480, 384) and abs(aspect_95 - 5.0 / 3.0) < 1e-3
    assert wh77 == (640, 360) and abs(aspect_77 - 1.0) < 0.05
    restore_cameras_on_model(m95, b95)
    restore_cameras_on_model(m77, b77)

    # Episode-consistent specular glare: 0.0 frame-to-frame flicker
    dr_meta, dr_bk = apply_rich_visual_dr_to_model(
        m95, seed=7, dr_idx=1, rich_dr_ratio=1.0
    )
    dr_meta["strong_glare"] = True
    dr_meta["glare_params"] = {
        "center_uv": [0.42, 0.51],
        "radius_frac": 0.16,
        "strength": 75.0,
    }
    dr_meta["sensor_noise_std"] = 0.0
    dr_meta["jpeg_quality"] = 100
    dr_meta["motion_blur"] = False
    dummy = np.full((224, 224, 3), 90, dtype=np.uint8)
    rng = np.random.default_rng(123)
    f0 = apply_imaging_dr(dummy, dr_meta, cam_name="head_cam", rng=rng)
    f1 = apply_imaging_dr(dummy, dr_meta, cam_name="head_cam", rng=rng)
    assert float(np.abs(f1.astype(np.float32) - f0.astype(np.float32)).max()) == 0.0
    assert float(np.abs(f0.astype(np.float32) - dummy.astype(np.float32)).max()) > 20.0
    restore_rich_visual_dr_on_model(m95, dr_bk)

    # Canonical task prompts from batch_datagen/config.py
    for sk in (
        SkillKind.PEEL_LONG_FIXED,
        SkillKind.PEEL_SHORT_FIXED,
        SkillKind.ALIGN_SOUTH_FIXED,
    ):
        assert resolve_canonical_task_prompt(sk.value) == SKILL_TASK_PROMPTS[sk]
