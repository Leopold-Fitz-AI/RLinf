# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end behavior tests for the two-pass SE(2) tank-deflashing trajectory pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
for _p in (str(_REPO_ROOT), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from feibian.tank_deflash.se2_skill_collector import (
    run_audit,
    run_pass1_physics,
    run_pass2_render,
)
from feibian.tank_deflash.tank_spawn import TankSpawnMode
from feibian.tank_deflash.traj_schema import (
    EPISODE_REQUIRED_GROUPS,
    PRIVILEGED_OBS_FORBIDDEN_SUBSTRINGS,
    TAPE_REQUIRED_GROUPS,
    CollectionConfig,
    SkillId,
    is_valid_h5_episode,
    merge_episodes_to_dataset_h5,
    read_physics_tape_h5,
    verify_tape_replay,
)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"control_hz": 0},
        {"control_hz": -10},
        {"control_hz": 30},
        {"control_hz": 12},
        {"control_hz": True},
        {"cameras": ()},
        {"cameras": ("head_cam", "head_cam")},
        {"cameras": ("",)},
        {"image_size": (16, 224)},
        {"image_size": (224, 31)},
        {"image_size": (224,)},
        {"render_backend": "vulkan"},
        {"visual_dr_copies": 0},
        {"visual_dr_copies": -2},
        {"visual_dr_copies": False},
        {"perturb_recovery_prob": -0.01},
        {"perturb_recovery_prob": 1.01},
        {"perturb_recovery_prob": float("nan")},
        {"skill": "unknown_skill"},
        {"spawn_mode": "unknown_spawn"},
        {"thermal_modes": ()},
        {"thermal_modes": ("molten",)},
        {"adhesion_levels": ()},
        {"adhesion_levels": ("superglue",)},
        {"max_single_arm_force_n": 0.0},
        {"max_tank_tilt_deg": -1.0},
    ],
)
def test_collection_config_rejects_invalid_inputs(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        CollectionConfig(**kwargs)


@pytest.fixture(scope="module")
def pipeline_workspace(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out_dir = tmp_path_factory.mktemp("tank_traj_e2e")
    cfg = CollectionConfig(
        gripper_mode="lpg300_latest",
        skill=SkillId.CLAMP_PEEL,
        spawn_mode=TankSpawnMode.TABLE_RANDOM,
        control_hz=25,
        cameras=("head_cam", "L_wrist_cam", "R_wrist_cam"),
        image_size=(224, 224),
        render_backend="filament",
        visual_dr_copies=2,
    )
    seeds = list(range(12))
    m1 = run_pass1_physics(cfg, seeds, out_dir, workers=2, overwrite=False, save_rejected=False)
    return {"out_dir": out_dir, "cfg": cfg, "seeds": seeds, "manifest_pass1": m1}


def test_pass1_produces_safe_tapes_and_is_idempotent(pipeline_workspace: dict) -> None:
    out_dir: Path = pipeline_workspace["out_dir"]
    cfg: CollectionConfig = pipeline_workspace["cfg"]
    m1: dict = pipeline_workspace["manifest_pass1"]

    assert m1["total_seeds"] == 12
    assert m1["accepted_count"] >= 3, f"Expected >= 3 accepted tapes, got {m1}"
    assert (out_dir / "manifest_pass1.json").is_file()

    tape_paths = sorted((out_dir / "tapes").glob("ep_*.h5"))
    assert len(tape_paths) == m1["accepted_count"]

    mtimes_before: dict[Path, float] = {}
    for tp in tape_paths:
        assert is_valid_h5_episode(tp, TAPE_REQUIRED_GROUPS)
        mtimes_before[tp] = tp.stat().st_mtime
        tape = read_physics_tape_h5(tp)
        assert tape.meta.accepted is True
        assert tape.meta.reject_reason == ""
        assert len(tape.sim_time) >= 40
        assert len(tape.init_state_bytes) > 100
        dts = np.diff(tape.sim_time)
        assert np.allclose(dts, 0.02, atol=1e-4)
        metrics = tape.meta.metrics
        assert float(metrics["peak_single_arm_force_n"]) <= cfg.max_single_arm_force_n
        assert float(metrics["max_tank_tilt_deg"]) <= cfg.max_tank_tilt_deg
        assert int(metrics["non_hand_tank_contacts"]) == 0
        assert int(metrics["non_pad_metal_tank_contacts"]) == 0
        assert int(metrics["robot_table_contacts"]) == 0
        assert bool(metrics["ear_premature_break"]) is False

    accepted_seeds = [read_physics_tape_h5(tp).meta.seed for tp in tape_paths]
    m1_rerun = run_pass1_physics(cfg, accepted_seeds, out_dir, workers=2, overwrite=False)
    assert m1_rerun["skipped_existing_count"] == len(accepted_seeds)
    assert m1_rerun["accepted_count"] == len(accepted_seeds)
    for tp, mt in mtimes_before.items():
        assert tp.stat().st_mtime == mt


def test_pass2_filament_render_dr_and_zero_privilege(pipeline_workspace: dict) -> None:
    out_dir: Path = pipeline_workspace["out_dir"]
    cfg: CollectionConfig = pipeline_workspace["cfg"]
    m1: dict = pipeline_workspace["manifest_pass1"]

    m2 = run_pass2_render(cfg, out_dir, overwrite=False)
    assert m2["accepted_tapes_found"] == m1["accepted_count"]
    assert m2["rendered_episodes"] == m1["accepted_count"] * cfg.visual_dr_copies
    assert m2["total_frames"] > 0
    assert (out_dir / "manifest_pass2.json").is_file()

    m2_rerun = run_pass2_render(cfg, out_dir, overwrite=False)
    assert m2_rerun["rendered_episodes"] == 0
    assert m2_rerun["skipped_existing"] == m2["total_episodes"]

    ep_paths = sorted((out_dir / "dataset").glob("ep_*.h5"))
    assert len(ep_paths) == m1["accepted_count"] * cfg.visual_dr_copies

    req_obs = ("proprio_se2_L", "proprio_se2_R", "q_L", "q_R", "grip", "wrench_L", "wrench_R", "base_se2")
    req_act = (
        "tool_cmd_6d_L",
        "tool_cmd_6d_R",
        "joint_target_L",
        "joint_target_R",
        "gripper",
        "base_se2_delta",
    )

    by_seed_dr: dict[int, dict[int, float]] = {}
    for ep in ep_paths:
        assert is_valid_h5_episode(ep, EPISODE_REQUIRED_GROUPS)
        with h5py.File(ep, "r") as h5f:
            k_len = int(h5f["meta/sim_time"].shape[0])
            assert k_len >= 20
            assert int(h5f.attrs["control_hz"]) == 25

            for key in h5f["obs"].keys():
                low = key.lower()
                assert not any(sub in low for sub in PRIVILEGED_OBS_FORBIDDEN_SUBSTRINGS), (
                    f"Privileged key '{key}' leaked into obs/"
                )

            for k in req_obs:
                arr = h5f[f"obs/{k}"][:]
                assert arr.shape[0] == k_len
                assert np.all(np.isfinite(arr))
            for k in req_act:
                arr = h5f[f"action/{k}"][:]
                assert arr.shape[0] == k_len
                assert np.all(np.isfinite(arr))

            assert h5f["obs/proprio_se2_L"].shape == (k_len, 37)
            assert h5f["obs/proprio_se2_R"].shape == (k_len, 37)
            assert h5f["meta/phase_id"].shape == (k_len,)
            assert h5f["privileged/tank_pose_se2"].shape == (k_len, 3)

            for cam in cfg.cameras:
                rgb = h5f[f"obs/rgb/{cam}"][:]
                assert rgb.shape == (k_len, 224, 224, 3)
                assert rgb.dtype == np.uint8
                assert float(rgb.mean()) > 5.0
                assert int(rgb.max()) > 30

            seed = int(h5f.attrs["seed"])
            dr_idx = int(h5f.attrs["dr_index"])
            by_seed_dr.setdefault(seed, {})[dr_idx] = float(h5f["obs/rgb/head_cam"][0].mean())

    for seed, dr_means in by_seed_dr.items():
        assert 0 in dr_means and 1 in dr_means
        assert abs(dr_means[0] - dr_means[1]) > 2.0, (
            f"DR copies for seed {seed} did not differ in brightness: {dr_means}"
        )


def test_merge_episodes_to_dataset_h5(pipeline_workspace: dict) -> None:
    out_dir: Path = pipeline_workspace["out_dir"]
    ep_paths = sorted((out_dir / "dataset").glob("ep_*.h5"))
    assert len(ep_paths) >= 6

    merged_path = out_dir / "merged_test.h5"
    summary = merge_episodes_to_dataset_h5(ep_paths, merged_path)
    assert summary["num_demos"] == len(ep_paths)
    assert summary["control_hz"] == 25
    assert summary["gripper_mode"] == "lpg300_latest"
    assert is_valid_h5_episode(merged_path, ("data",))

    with h5py.File(merged_path, "r") as dst:
        assert int(dst.attrs["num_demos"]) == len(ep_paths)
        assert json.loads(str(dst.attrs["cameras"])) == ["L_wrist_cam", "R_wrist_cam", "head_cam"]
        total_frames = 0
        for idx, ep in enumerate(ep_paths):
            demo = dst[f"data/demo_{idx}"]
            with h5py.File(ep, "r") as src:
                assert demo["obs/rgb/head_cam"].shape == src["obs/rgb/head_cam"].shape
                assert demo["action/tool_cmd_6d_L"].shape == src["action/tool_cmd_6d_L"].shape
                assert demo["privileged/tank_pose_se2"].shape == src["privileged/tank_pose_se2"].shape
                total_frames += int(src["meta/sim_time"].shape[0])
        assert int(dst.attrs["total_frames"]) == total_frames == summary["total_frames"]


def test_independent_replay_and_audit(pipeline_workspace: dict) -> None:
    out_dir: Path = pipeline_workspace["out_dir"]
    tape_paths = sorted((out_dir / "tapes").glob("ep_*.h5"))
    assert len(tape_paths) >= 3

    rep = verify_tape_replay(tape_paths[0], control_hz=25, check_tool_cmd=True)
    assert rep.joint_tcp_rmse_mm < 2.0
    assert rep.joint_peak_force_err_n < 1.5
    assert rep.tool_peak_force_err_n < 5.0
    assert rep.broken_match is True
    assert rep.safety_ok is True
    assert rep.passed is True

    audit = run_audit(out_dir, control_hz=25, replay_sample_n=3, check_tool_cmd=True)
    assert audit["all_passed"] is True, f"Audit failed: {audit}"
    assert audit["episodes_ok"] is True
    assert audit["replay_ok"] is True
    assert audit["spatial_coverage"]["count"] >= 3
    assert len(audit["spatial_coverage"]["x_range"]) == 2
    assert len(audit["spatial_coverage"]["y_range"]) == 2
    assert len(audit["spatial_coverage"]["yaw_deg_range"]) == 2
    assert (out_dir / "audit_report.json").is_file()
