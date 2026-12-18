# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end behavior tests for the two-pass SE(2) tank-deflashing trajectory pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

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
        {"timed_peel": True},
        {"timed_peel": True, "skill": SkillId.PEEL_SHORT_FIXED, "control_hz": 50},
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


@pytest.mark.parametrize("native", [False, True])
def test_station_recorder_preserves_clock_and_vla_state(tmp_path: Path, native: bool) -> None:
    """Verify variable ticks, dual torque channels and the real policy action grid."""
    import pickle

    from feibian.tank_deflash.real2sim.eval_policy_closed_loop import _extract_state_56
    from feibian.tank_deflash.real2sim.sim_collector_bridge import (
        export_pass1_tape_to_vla_contract_h5,
    )
    from feibian.tank_deflash.se2_skill_collector import (
        StepTapeRecorder,
        collection_versions,
    )
    from feibian.tank_deflash.stage_bench import StageProbe
    from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, TaskConfig
    from feibian.tank_deflash.traj_schema import (
        SCHEMA_VERSION,
        TapeMetadata,
        derive_actions_from_tape,
        write_physics_tape_h5,
    )

    cfg = CollectionConfig(skill=SkillId.PEEL_SHORT_FIXED)
    with TankDeflashTask(
        TaskConfig(gripper_mode="lpg300_latest", controller_mode="mit_phase4")
    ) as task:
        task.reset(seed=1, randomize=False)
        task.tare_wrists()
        start = task.save_state()
        initial_obs = _extract_state_56(task)[0]
        if native:
            task.action_tick = 0
        with StageProbe(task) as probe:
            with StepTapeRecorder(task) as rec:
                task.step(5)
                task.command_arm_ff(
                    "L", task.arm_target("L") + 0.01, qdot_des=np.full(7, 0.08)
                )
                task.set_arm("R", task.arm_target("R") - 0.01)
                task.step(8)
                task.set_gripper("L", task.finger_closed, slam_guard=False)
                task.step(15)
                partial = task.save_state()
                task.step(19)
            assert probe.step_count == 47
        assert "step" not in task.__dict__
        assert task.data.time - start["mj_data"]["time"] == pytest.approx(0.094)
        meta = TapeMetadata(
            SCHEMA_VERSION,
            1,
            "lpg300_latest",
            cfg.skill.value,
            "aligned",
            "warm",
            "nominal",
            "both",
            "pos_y",
            "west",
            (0.89, -0.15),
            90,
            True,
            "",
            False,
            {"controller_mode": "mit_phase4", "versions": collection_versions(cfg)},
        )
        path = tmp_path / "tape.h5"
        tape = rec.to_tape(meta, pickle.dumps(start))
        write_physics_tape_h5(path, tape)
        tape = read_physics_tape_h5(path)
        np.testing.assert_array_equal(tape.raw["step_lengths"], [5, 8, 15, 19])
        np.testing.assert_array_equal(tape.substeps, [10, 10, 10, 10, 7])
        np.testing.assert_allclose(np.diff(tape.raw["time"]), 0.002)
        np.testing.assert_allclose(tape.raw["dq_target"][6, :7], 0.068)
        assert tape.raw["applied"].shape == (47, 3, 14)
        assert tape.raw["tau"].shape == (47, 14)
        for key in ("tau", "q", "dq", "ft"):
            np.testing.assert_array_equal(
                tape.raw["response_" + key][:-1], tape.raw[key][1:]
            )
        np.testing.assert_array_equal(
            tape.raw["response_q"][-1],
            task.data.qpos[np.r_[task.arm_qadr["L"], task.arm_qadr["R"]]],
        )
        actions = derive_actions_from_tape(tape, task)
        np.testing.assert_array_equal(actions.step_indices, [0, 2, 4])
        vla = tmp_path / "vla.h5"
        frames = {
            cam: np.zeros((3, 224, 224, 3), dtype=np.uint8) for cam in cfg.cameras
        }
        kwargs = {
            "tape": tape,
            "actions": actions,
            "task": task,
            "rgb_by_cam": frames,
            "out_h5_path": vla,
        }
        with pytest.raises(ValueError, match="replay"):
            export_pass1_tape_to_vla_contract_h5(**kwargs)
        tape.meta.metrics["replay_passed"] = True
        export_pass1_tape_to_vla_contract_h5(**kwargs)
        with h5py.File(vla) as file:
            assert file["obs/state"].shape == (3, 56)
            assert file["action/mit_cmd"].shape == (3, 16)
            assert set(file["obs"]) == {"state", "timestamp_s", "images"}
            np.testing.assert_allclose(file["obs/state"][0], initial_obs, atol=1e-6)
            cmd = file["action/mit_cmd"][0]
            mit = task.mit
            if native:
                held = tape.raw["policy_action"]
                np.testing.assert_array_equal(file["action/mit_cmd"][:], held[::20])
                np.testing.assert_array_equal(held[:20], np.broadcast_to(cmd, (20, 16)))
                np.testing.assert_allclose(cmd, tape.raw["target"][0], atol=1e-6)
                np.testing.assert_allclose(
                    mit.kp * held[20, :14],
                    mit.kp * tape.raw["target"][20, :14]
                    + mit.kd * mit.params.vel_ff_scale * tape.raw["dq_target"][20],
                    atol=3e-5,
                )
                final = task.data.qpos.copy()
                task.load_state(partial)
                task.step(19)
                np.testing.assert_array_equal(task.data.qpos, final)
                held[8, 0] += 0.01
                with pytest.raises(ValueError, match="within a 25 Hz interval"):
                    derive_actions_from_tape(tape, task)
                return
            expected = (
                mit.kp * tape.raw["target"][:20, :14]
                + mit.kd * mit.params.vel_ff_scale * tape.raw["dq_target"][:20]
            ).mean(axis=0)
            np.testing.assert_allclose(mit.kp * cmd[:14], expected, atol=3e-5)
            np.testing.assert_allclose(
                cmd[14:], tape.raw["target"][:20, 14:].mean(axis=0), atol=1e-6
            )
        tape.raw["response_tau"][7, 6] = 18.01
        with pytest.raises(ValueError, match="safety envelope"):
            export_pass1_tape_to_vla_contract_h5(**kwargs)


def test_station_resume_rejects_changed_physics(tmp_path: Path) -> None:
    from dataclasses import replace

    cfg = CollectionConfig(skill=SkillId.PEEL_LONG_FIXED)
    run_pass1_physics(cfg, [], tmp_path, workers=1)
    with pytest.raises(ValueError, match="Incompatible physics"):
        run_pass1_physics(
            replace(cfg, south_base_se2=(1.12, -1.42, 2.1)), [], tmp_path, workers=1
        )
    with pytest.raises(ValueError, match="Incompatible physics"):
        run_pass1_physics(
            replace(cfg, table_friction_range=(0.16, 0.18)), [], tmp_path, workers=1
        )


def test_station_train_split_and_video_round_trip(tmp_path: Path) -> None:
    """Keep visual variants together and compute normalization on train only."""
    pytest.importorskip("pyarrow")
    pytest.importorskip("av")
    from feibian.tank_deflash.real2sim.export_lerobot_v21 import (
        export_lerobot_v21_dataset,
        verify_lerobot_v21_dataset,
    )
    from feibian.tank_deflash.real2sim.sim_collector_bridge import (
        export_sim_episode_to_vla_contract_h5,
    )
    from feibian.tank_deflash.se2_skill_collector import collection_versions

    cfg = CollectionConfig(skill=SkillId.PEEL_SHORT_FIXED)
    src, dest = tmp_path / "fixtures", tmp_path / "dataset"
    src.mkdir()
    zeros = np.zeros((5, 14))
    for seed in (1, 2):
        for variant in (0, 1):
            name = f"ep_{seed}_dr{variant}"
            export_sim_episode_to_vla_contract_h5(
                out_h5_path=src / (name + ".h5"),
                sim_time=np.arange(5) / 25,
                q_arm_14=zeros + seed / 10,
                dq_arm_14=zeros,
                tau_arm_14=zeros,
                grip_pos_2=zeros[:, :2],
                ft_net_l_6=zeros[:, :6],
                ft_net_r_6=zeros[:, :6],
                q_cmd_14=zeros,
                grip_cmd_2=zeros[:, :2],
                rgb_by_cam={
                    cam: np.full((5, 224, 224, 3), seed * 30 + variant * 40, np.uint8)
                    for cam in cfg.cameras
                },
                episode_name=name,
                extra_attrs={
                    "versions": collection_versions(cfg),
                    "parent_seed": seed,
                    "dr_index": variant,
                    "skill": cfg.skill.value,
                    "replay_passed": True,
                    "controller_mode": "mit_phase4",
                },
            )
    export_lerobot_v21_dataset(sim_dirs=[src], real_mcap_paths=[], out_dir=dest)
    report = verify_lerobot_v21_dataset(dest)
    assert report["total_frames_checked"] == 20
    assert report["train_parents"] == report["val_parents"] == 1
    assert report["parent_leakage_count"] == 0
    train = json.loads((dest / "meta" / "r2s2r_sidecar.json").read_text())["episodes"][
        0
    ]
    assert train["split"] == "train"
    stats = json.loads((dest / "norm_stats.json").read_text())["norm_stats"]
    assert stats["state"]["mean"][0] == int(train["parent_id"].split(":")[-1]) / 10

    with h5py.File(src / "ep_1_dr0.h5", "r+") as h5:
        h5["action/mit_kp"][0] += 1
    with pytest.raises(ValueError, match="MIT gain mismatch"):
        export_lerobot_v21_dataset(
            sim_dirs=[src], real_mcap_paths=[], out_dir=tmp_path / "incompatible"
        )


@pytest.mark.parametrize(
    ("side", "pose"),
    [("south", 3), ("west", 3), ("south", 1), ("west", 2)],
    ids=["south", "west", "south-offset", "west-offset"],
)
def test_timed_station_demo_round_trip(side: str, pose: int, tmp_path: Path) -> None:
    """Require a continuous demonstration and an independent policy-rate replay."""
    from feibian.tank_deflash.station_validation import validate_pose
    from feibian.tank_deflash.timed_peel import peel_candidates

    result = validate_pose(side, pose, tmp_path, timed_peel=True)
    assert result["passed"], result["outcome"]
    tape = read_physics_tape_h5(Path(result["tape"]))
    assert tape.meta.accepted and not tape.meta.perturbed_recovery
    events = tape.meta.metrics["events"]
    assert [e["arm"] for e in events if e["stage"] == "close"] == ["R", "L"]
    assert [e["arm"] for e in events if e["stage"] == "trial_pull"] == ["R", "L"]
    handoff = next(e for e in events if e["stage"] == "handoff")
    assert handoff["outward_m"] > 0 and handoff["lip_margin_m"] > 0
    audit = json.loads((tmp_path / side / "replay.json").read_text())
    assert audit["details"]["transport"]["clearance_m"] > 0
    sensors = audit["details"]["substep_audit"]
    assert sensors["min_support_10ms_n"] >= 12
    assert sensors["released_lip_min_gap_m"] > 0
    assert sensors["first_clear_time_s"] >= sensors["breaks"][-1]["time_s"] - 0.002
    assert sensors["min_detached_gap_m"] <= sensors["min_exit_gap_m"]
    assert sensors["min_exit_gap_m"] > 0
    assert sensors["max_tank_displacement_m"] == pytest.approx(
        tape.meta.metrics["substep_audit"]["max_tank_displacement_m"]
    )
    if side == "south" and pose == 3:
        assert sensors["max_tank_displacement_m"] < 0.05
        assert sensors["max_tank_yaw_change_deg"] < 10
    attempts = tape.meta.metrics["planning_attempts"]
    order = peel_candidates(tape.meta.active_side)
    ranks = [order.index(a["profile"]) for a in attempts]
    assert ranks[0] == 0 and ranks == sorted(set(ranks))
    assert attempts[-1]["profile"] == tape.meta.metrics["peel_profile"]
    assert attempts[-1]["accepted"] and not attempts[-1]["recovery"]
    assert not attempts[-1]["failures_s"]
    if side == "south" and pose == 1:
        assert len(attempts) == 1
    if side == "west" and pose == 2:
        assert len(attempts) > 1
        assert set(tape.raw["step_lengths"]) == {5, 10}
        assert audit["joint_peak_force_err_n"] == 0
    assert all(a["failures_s"] or a["recovery"] for a in attempts[:-1])
    assert result["outcome"]["sim_duration_s"] <= (25 if side == "south" else 15)
    assert result["outcome"]["held_arm"] == "L"
    assert len(tape.raw["policy_action"]) == round(
        500 * result["outcome"]["sim_duration_s"]
    )
    assert audit["num_steps"] == (len(tape.raw["policy_action"]) + 19) // 20


def test_preview_does_not_advance_events_or_pad_partial_actions() -> None:
    """Include the last visual interval without adding a synthetic 25 Hz action."""
    from feibian.tank_deflash.peel_preview import video_steps

    for duration, expected in ((0.04, [0]), (0.042, [0, 2]), (0.078, [0, 2])):
        times = 0.75 + np.arange(int(np.ceil(duration / 0.02))) * 0.02
        assert list(video_steps(times, duration)) == expected
    with pytest.raises(ValueError, match="50 Hz"):
        video_steps(np.array([0.75, 0.80]), 0.04)


def test_random_station_case_accounting() -> None:
    """Keep a failed initial plan in the denominator after a successful retry."""
    from feibian.tank_deflash.station_benchmark import cases, summarize

    schedule = cases(100, 6214000)
    assert len({seed for _, seed, _ in schedule}) == 200
    for side in ("south", "west"):
        for thermal in ("warm", "cooled"):
            assert sum((s, t) == (side, thermal) for s, _, t in schedule) == 50

    stall = {
        "passed": False,
        "reason": "incomplete_neg_y",
        "broken": 0,
        "outcome": {"sim_duration_s": 7.8},
        "stage": "unload",
        "events": [{"stall_s": 1.62}],
        "failures": {"incomplete_neg_y": 8.55, "peel_stopped": 8.55},
    }
    success = {"passed": True}
    failure = {**stall, "failures": {"whole_body": 7.0, "lost_material": 8.55}}
    row = {
        "side": "south",
        "thermal": "warm",
        "seed": 0,
        "attempts": [success],
        "first": True,
        "searched": True,
        "selected": "gentle",
    }
    search = {
        **row,
        "seed": 1,
        "first": False,
        "attempts": [stall, success],
        "selected": "aligned",
    }
    missed = {
        **search,
        "seed": 2,
        "thermal": "cooled",
        "searched": False,
        "attempts": [stall, {**failure, "broken": 5}],
    }
    result = summarize([row, search, missed])
    group = result["south"]
    assert (group["first"], group["searched"], group["n"]) == (1, 2, 3)
    assert (group["attempts"], group["additional"]) == (5, 1)
    assert group["thermal"]["warm"]["searched_pct"] == 100
    assert group["thermal"]["cooled"]["searched_pct"] == 0
    assert group["reasons"] == {"whole_body": 1}
    assert group["first_failures"] == {"stall": 2}
    assert result["west"]["searched_pct"] is None
    with pytest.raises(ValueError, match="duplicates"):
        summarize([row, row])


def test_station_search_cost_and_replay_prefixes() -> None:
    """Count physical tries through the first successful replay, including lost work."""
    from feibian.tank_deflash.station_benchmark import summarize

    miss = {
        "passed": False,
        "reason": "replay_failed",
        "broken": 21,
        "outcome": {"sim_duration_s": 14.0},
    }
    rows = []
    for seed, rank in enumerate((1, 3, 5, 6, None)):
        tries = [miss] * (rank or 6)
        if rank:
            tries[-1] = {**miss, "passed": True}
        rows.append(
            {
                "seed": seed,
                "side": "west",
                "thermal": "cooled",
                "attempts": tries,
                "first": rank == 1,
                "searched": rank is not None,
                "wall_s": 2.0 * len(tries),
                "selected": "deep_scoop" if rank else None,
            }
        )
    summary = summarize(rows)
    for group in (summary["west"], summary["west"]["thermal"]["cooled"]):
        assert [group[k] for k in ("first", "top3", "top5", "searched")] == [1, 2, 3, 4]
        assert group["mean_attempts"] == 4.2
        assert group["worker_s_per_success"] == 10.5
        assert group["searched_ci95_pct"] == pytest.approx([37.55, 96.38], abs=0.01)
    assert summary["south"]["mean_attempts"] is None
    assert summarize(rows[-1:])["west"]["worker_s_per_success"] is None


def test_station_candidate_prefixes() -> None:
    """A shared failure may skip a later scoop but never a different entry."""
    from feibian.tank_deflash.timed_peel import peel_candidates, shared_failure_profiles

    assert peel_candidates("pos_y", "warm")[0] == "position_first"
    skipped = shared_failure_profiles(
        "pos_y", "position_first", 14, [{"stage": "fold"}]
    )
    assert skipped == {"high_scoop", "lifted", "oblique"}
    assert not shared_failure_profiles(
        "pos_y", "position_first", 14, [{"stage": "support_edge"}]
    )
    assert shared_failure_profiles("neg_y", "gentle", 13, []) == {
        "aligned",
        "inboard",
        "shear",
    }
    right_press = [{"stage": "press", "arm": "R"}]
    assert shared_failure_profiles("neg_y", "gentle", 20, right_press) == {"aligned"}
    assert not shared_failure_profiles("neg_y", "inboard", 20, right_press)
    assert not shared_failure_profiles(
        "neg_y", "gentle", 20, [{"stage": "trial_pull", "arm": "L"}]
    )


def test_station_budget_counts_only_executed_trials() -> None:
    """Failing a shared prefix leaves room for an independent fallback."""
    from feibian.tank_deflash.timed_peel import (
        candidate_trials,
        shared_failure_profiles,
    )

    for side, warm, cold in (("neg_y", 4, 7), ("pos_y", 6, 11)):
        assert len(list(candidate_trials(side, "warm", set()))) == warm
        assert len(list(candidate_trials(side, "cooled", set()))) == cold
    skipped = set()
    trials = candidate_trials("neg_y", "warm", skipped)
    first = next(trials)
    assert first == "inboard"
    skipped.update(shared_failure_profiles("neg_y", first, 20, [{"stage": "fold"}]))
    assert list(trials) == ["nominal", "shear"]


def test_cold_peel_alternatives_survive_diverging_motion() -> None:
    """Reuse failures only while both hands have identical commands."""
    from feibian.tank_deflash.timed_peel import peel_candidates, shared_failure_profiles

    for side in ("pos_y", "neg_y"):
        warm = peel_candidates(side)
        cold = peel_candidates(side, "cooled")
        assert cold[-len(warm) :] == warm
        assert len(cold) == len(set(cold))

    ears = set(peel_candidates("neg_y", "cooled")) - set(peel_candidates("neg_y"))
    assert len(ears) >= 2
    for profile in ears:
        assert not shared_failure_profiles("neg_y", profile, 0, [])
        assert not shared_failure_profiles("neg_y", profile, 15, [])

    first = peel_candidates("pos_y", "cooled")[0]
    assert first == "tangent_exit"
    same_exit = {"deep_scoop", "raised_entry", "steep_scoop"}
    assert shared_failure_profiles("pos_y", first, 0, []) == same_exit | {"cold_guide"}
    events = [{"stage": "peel", "arm": "R", "guide_out": True}]
    for stage in ("fold", "handoff"):
        events.append({"stage": stage, "arm": "R"})
        assert shared_failure_profiles("pos_y", first, 15, events) == same_exit
        assert not shared_failure_profiles("pos_y", "cold_guide", 15, events)
    events.append({"stage": "release_sheet", "arm": "R"})
    assert not shared_failure_profiles("pos_y", first, 15, events)
    assert shared_failure_profiles("pos_y", "deep_scoop", 15, events) == {
        "raised_entry",
        "steep_scoop",
    }
    events.append({"stage": "support_edge", "arm": "L"})
    assert not shared_failure_profiles("pos_y", "deep_scoop", 15, events)


def test_cold_short_peel_releases_before_closing_empty_jaw(tmp_path: Path) -> None:
    """Check release timing on a cold sheet prone to catching the retreating jaw."""
    from feibian.tank_deflash import station_benchmark as benchmark

    cfg = benchmark.config("west", "cooled")
    versions = benchmark.collector.collection_versions(cfg)
    seed = 6214011
    result = benchmark._trial((tmp_path, "west", seed, "cooled", versions))
    assert result["first"] and result["searched"], result["attempts"][0]["failures"]
    attempt = result["attempts"][0]
    assert attempt["passed"] and attempt["broken"] == 21
    path = tmp_path / "west" / str(seed) / (result["selected"] + ".h5")
    with h5py.File(path) as tape:
        times = tape["physics/time"][:].ravel()
        target = tape["physics/policy_action"][:, -1]
        assert not tape.attrs["perturbed_recovery"]
    events = attempt["events"]
    handoff = next(e["time_s"] for e in events if e["stage"] == "handoff")
    released = next(
        e["time_s"] for e in events if e["stage"] == "release_press" and e["arm"] == "L"
    )
    scoop = next(e["time_s"] for e in events if e["stage"] == "support_edge")
    closes = times[np.flatnonzero(np.diff(target) < -0.4) + 1]
    after_handoff = closes[closes > handoff]
    assert len(after_handoff) == 1
    assert released < after_handoff[0] < scoop


def test_cold_long_peel_reaches_supported_left_pull(tmp_path: Path) -> None:
    """Track the first clip and handoff independently of final acceptance."""
    from feibian.tank_deflash import station_benchmark as benchmark

    cfg = benchmark.config("south", "cooled")
    versions = benchmark.collector.collection_versions(cfg)
    result = benchmark._trial((tmp_path, "south", 6214002, "cooled", versions))
    attempt = result["attempts"][0]
    outcome = attempt["outcome"]
    assert outcome["safe"] and outcome["clips_broken"] >= 1
    assert attempt["broken"] >= 23
    assert attempt["audit"]["min_support_10ms_n"] >= 12
    bites = [event for event in attempt["events"] if event["stage"] == "bite"]
    assert [event["arm"] for event in bites] == ["R", "L"]
    assert all(min(event["jaws"]) > 0 for event in bites)
    assert attempt["audit"]["breaks"][-1]["arm"] == "L"
    if attempt["broken"] < 33:
        assert not attempt["accepted"] and not result["first"]


@pytest.mark.parametrize(
    ("side", "thermal", "seed"),
    [("south", "warm", 6214012), ("west", "cooled", 6214035)],
)
def test_first_plan_clears_tail_on_replay(
    side: str, thermal: str, seed: int, tmp_path: Path
) -> None:
    """Exercise the shifted brace and the rotated exit under full dynamics."""
    from feibian.tank_deflash import station_benchmark as benchmark

    cfg = benchmark.config(side, thermal)
    versions = benchmark.collector.collection_versions(cfg)
    result = benchmark._trial((tmp_path, side, seed, thermal, versions))
    assert result["first"], result["attempts"][0]["failures"]
    assert len(result["attempts"]) == 1
    directory = tmp_path / side / str(seed)
    report = json.loads((directory / (result["selected"] + ".json")).read_text())
    assert report["passed"] and report["control_hz"] == 25
    audit = report["details"]["substep_audit"]
    assert audit["min_exit_gap_m"] > 0
    assert audit["first_clear_time_s"] < result["attempts"][0]["events"][-1]["time_s"]
    assert report["details"]["transport"]["clearance_m"] > 0


def test_station_benchmark_rejects_stale_run(tmp_path: Path) -> None:
    """Refuse cached scores when the frozen seed schedule or content has changed."""
    from feibian.tank_deflash.station_benchmark import benchmark

    (tmp_path / "spec.json").write_text('{"cases": []}')
    with pytest.raises(ValueError, match="Incompatible benchmark"):
        benchmark(tmp_path, 1, 0, 1)


def test_correction_requires_live_off_window_tank() -> None:
    """A pre-aligned tank or a new short-side fixture cannot supply correction labels."""
    from dataclasses import replace

    from feibian.tank_deflash import station_benchmark as bench

    for side, seed, rejected in (
        ("south", 6214012, "already_aligned"),
        ("west", 6214001, "missing_south_delivery"),
    ):
        cfg = bench.config(side, "warm")
        if side == "west":
            cfg = replace(cfg, tank_x_range_m=(0.864, 0.864))
        with bench.TankDeflashTask(
            bench.collector._collection_task_config(cfg, None)
        ) as task:
            safe = bench.SafeMotionController(task)
            bench.collector.prepare_station_episode(
                task, safe, cfg, seed, "warm", np.random.default_rng(seed)
            )
            before = task.data.time
            tape = bench.collector.record_correction_and_peel(
                task, safe, cfg, seed, "warm"
            )
            assert not tape.meta.accepted
            assert rejected in tape.meta.reject_reason
            assert not tape.meta.metrics["events"]
            assert task.data.time == before
            assert task.action_tick is None and task.post_step_observer is None


def test_aligned_peel_pair_round_trip(tmp_path: Path) -> None:
    """Carry a single off-window tank through both physical stations with two replays."""
    from dataclasses import replace

    from feibian.tank_deflash import fixed_base_deflash_controller as fixed
    from feibian.tank_deflash import station_benchmark as bench
    from feibian.tank_deflash import timed_peel

    cfg = replace(
        bench.config("south", "warm"),
        tank_x_range_m=(0.85, 0.85),
        tank_y_range_m=(-0.56, -0.56),
        tank_yaw_range_deg=(14.5, 14.5),
    )
    seed = 6214012
    with bench.TankDeflashTask(
        bench.collector._collection_task_config(cfg, None)
    ) as task:
        safe = bench.SafeMotionController(task)
        bench.collector.prepare_station_episode(
            task, safe, cfg, seed, "warm", np.random.default_rng(seed)
        )
        task.tare_wrists()
        for side, budget in (("south", 25), ("west", 15)):
            if side == "west":
                cfg = bench.config("west", "warm")
            start = task.data.time
            tape = bench.collector.record_correction_and_peel(
                task, safe, cfg, seed, "warm"
            )
            assert tape.meta.accepted, tape.meta.reject_reason
            assert not tape.meta.perturbed_recovery
            metrics = tape.meta.metrics
            assert metrics["alignment"]["stable_s"] >= 0.4
            events = metrics["events"]
            assert events[0]["time_s"] == pytest.approx(start)
            assert [e["arm"] for e in events if e["stage"] == "close"] == ["R", "L"]
            assert metrics["outcome"]["sim_duration_s"] <= budget
            assert task.action_tick is None and task.post_step_observer is None
            assert len(tape.raw["policy_action"]) == round(
                (task.data.time - start) * 500
            )
            path = tmp_path / f"{side}.h5"
            bench.write_physics_tape_h5(path, tape)
            replay = verify_tape_replay(path, control_hz=25)
            assert replay.passed, replay.details
            assert replay.details["alignment"]["exit"] == pytest.approx(
                metrics["alignment"]["exit"]
            )
            assert replay.details["transport"]["clearance_m"] > 0
            if side == "south":
                fixed.deliver_long_and_lock_west(
                    task,
                    safe,
                    metrics["transport_grip_command"],
                    fixed.FixedBaseDeflashConfig(),
                )
                assert task.metrics.conveyor_deposited_neg_y
                assert task.metrics.pad_release_clean_neg_y
                assert task.metrics.broken_pos_y == 0
            else:
                # An outward-swinging tail can hit the lifter after the arm stops.
                for _ in range(20):
                    task.apply_policy_action(tape.raw["policy_action"][-1], 20)
                    assert not task.metrics.first_failures_s
                    assert not task.safety_failures()
                    assert task.flash_clamp_detail("L", "pos_y")[0]
                    outline = timed_peel.footprint(task, "pos_y")
                    assert timed_peel.projected_clearance(*outline) > 0


def test_random_table_pair_reproduces_tank_and_keeps_robot_fixed() -> None:
    """Only the incoming tank pose and sampled material vary between resets."""
    from feibian.tank_deflash import se2_skill_collector as collector
    from feibian.tank_deflash import station_benchmark as bench

    args = collector.build_cli_parser().parse_args(
        ["paired", "--out-dir", "run", "--seed", "31"]
    )
    cfg = args.table_bounds.south_config("warm")
    assert cfg.spawn_mode == TankSpawnMode.TABLE_RANDOM
    with bench.TankDeflashTask(collector._collection_task_config(cfg, None)) as task:
        safe = bench.SafeMotionController(task)
        records = []
        for seed in (31, 32, 31):
            station, record = collector.prepare_random_table_pair(
                task, safe, cfg, seed, "warm"
            )
            records.append(record)
            assert task.arrival is None and task.metrics.broken == 0
            assert task.locked_base == station.south_base_se2
            assert task.episode_tank_xy == pytest.approx(record["pose"][:2])
            assert np.rad2deg(task.episode_yaw0) == pytest.approx(record["pose"][2])
            x, y, yaw = record["pose"]
            assert 0.895 <= x <= 0.905
            assert -0.500 <= y <= -0.490
            assert 13.5 <= yaw <= 14.5
        assert records[0] == records[2]
        assert records[0]["pose"] != records[1]["pose"]
        assert records[0]["home_q"] == records[1]["home_q"]
        assert records[0]["south_base_se2"] == records[1]["south_base_se2"]


def test_random_table_pair_rejects_single_arm_window(tmp_path: Path) -> None:
    """An invalid subrange must fail before drawing even a valid sample from it."""
    from feibian.tank_deflash.se2_skill_collector import main

    path = tmp_path / "outside"
    with pytest.raises(ValueError, match="two-arm draw window"):
        main(
            [
                "paired",
                "--out-dir",
                str(path),
                "--seed",
                "31",
                "--table-bounds",
                "0.85",
                "0.905",
                "-0.5",
                "-0.49",
                "13.5",
                "14.5",
            ]
        )
    assert not path.exists()


def test_short_peel_rejects_backhand_at_left_close() -> None:
    """Reject a camera-inward wrist even before the first left pull."""
    from feibian.tank_deflash import fixed_base_deflash_controller as fixed
    from feibian.tank_deflash import station_benchmark as bench

    cfg = bench.config("west", "warm")
    with bench.TankDeflashTask(bench.collector._collection_task_config(cfg, None)) as task:
        bench.collector.prepare_station_episode(
            task, bench.SafeMotionController(task), cfg, 31, "warm", np.random.default_rng(31)
        )
        # Recorded counterexample at left closure with the side pad facing up.
        q = np.array([0.9126, -0.3372, -1.2809, -0.1455, 1.3637, 0.928, 1.3715])
        task.data.qpos[task.arm_qadr["L"]] = q
        task.set_arm("L", q)
        audit = fixed.PeelSubstepAudit("pos_y", task.stage_events, timed=True)
        task.post_step_observer = audit.observe
        task.mark_stage("close", 3, arm="L")
        task.step(1)
        assert task.metrics.first_failures_s["left_backhand"] == task.data.time


def test_flash_alignment_rejects_south_start_without_motion() -> None:
    """The short sheet must be reachable without changing stands mid-stroke."""
    from feibian.tank_deflash import se2_skill_collector as collector
    from feibian.tank_deflash import station_benchmark as bench
    from feibian.tank_deflash.flash_alignment import align_by_flash
    from feibian.tank_deflash.stage_bench import UnsafeStage

    cfg = collector.TablePoseRanges().south_config("warm")
    with bench.TankDeflashTask(collector._collection_task_config(cfg, None)) as task:
        safe = bench.SafeMotionController(task)
        collector.prepare_random_table_pair(task, safe, cfg, 31, "warm")
        task.tare_wrists()
        start = task.data.time
        with pytest.raises(UnsafeStage, match="expected_west_table_start"):
            align_by_flash(task, safe)
        assert task.data.time == start
        assert task.action_tick is None and task.post_step_observer is None


def test_two_sheet_draw_replays_without_touching_tank(tmp_path: Path) -> None:
    """A cooled placement with a close flank pad needs a shallow right entry."""
    from feibian.tank_deflash import fixed_base_deflash_controller as fixed
    from feibian.tank_deflash.flash_alignment import collect_flash_alignment

    path = tmp_path / "flash_draw"
    result = collect_flash_alignment(path, 6214112, "cooled")
    assert result["passed"], result
    report = result["replay"]
    assert report == result["alignment"]
    assert report["robot_tank_contacts"] == report["peak_damage_increase"] == 0
    assert report["min_robot_tank_gap_m"] > 0 and report["stable_s"] >= 0.4
    assert min(report["min_grip_n"].values()) >= 25
    assert min(report["min_bite_m"].values()) >= 0.004
    assert max(result["max_abs_error"].values()) == 0
    tape = read_physics_tape_h5(path / "alignment.h5")
    assert [e["stage"] for e in result["events"]].count("draw") == 1
    assert np.all(tape.base_cmd_se2 == fixed.FixedBaseDeflashConfig.west_base_se2)
    assert np.all(tape.eq_active == tape.eq_active[0])
    assert tape.raw["policy_action"].shape == (round(report["duration_s"] * 500), 16)
    assert verify_tape_replay(path / "alignment.h5", control_hz=25).passed


@pytest.mark.parametrize("offset", [-10.0, 10.0])
def test_flash_alignment_turns_both_ways_at_target_center(
    tmp_path: Path, offset: float
) -> None:
    """Correct yaw without using a large translation to enter the peel window."""
    from feibian.tank_deflash.fixed_base_deflash_controller import south_alignment_box
    from feibian.tank_deflash.flash_alignment import collect_flash_alignment
    from feibian.tank_deflash.pose_solver import TankPoseSE2

    box = south_alignment_box()
    pose = TankPoseSE2(
        box.x_center, box.y_target, np.deg2rad(box.yaw_target_deg + offset)
    )
    path = tmp_path / "turn"
    result = collect_flash_alignment(path, 64600, "cooled", initial=pose)
    assert result["passed"], result
    assert not result["random_placement_valid"]
    report = result["replay"]
    assert report == result["alignment"]
    tape = read_physics_tape_h5(path / "alignment.h5")
    assert tape.meta.spawn_mode == "fixed"
    assert np.all(tape.eq_active == tape.eq_active[0])
    np.testing.assert_allclose(
        tape.tank_pose_se2[0, :2], [box.x_center, box.y_target], atol=0.001
    )
    draw = next(e for e in result["events"] if e["stage"] == "draw")
    assert (draw["start"][2] - box.yaw_target_deg) * np.sign(offset) > 8.0
    assert abs(report["exit"][2] - box.yaw_target_deg) <= box.yaw_tol_deg
    assert report["max_xy_excursion_m"] < 0.015
    assert report["min_robot_tank_gap_m"] > 0
    assert report["peak_damage_increase"] == 0 and report["stable_s"] >= 0.4
    assert max(result["max_abs_error"].values()) == 0


@pytest.mark.parametrize("dx, dy, seed", [(-0.03, 0, 64700), (0, -0.03, 64702)])
def test_flash_alignment_releases_without_rotating_tank(
    tmp_path: Path, dx: float, dy: float, seed: int
) -> None:
    """A successful push must survive unloading and hook withdrawal."""
    from feibian.tank_deflash.fixed_base_deflash_controller import south_alignment_box
    from feibian.tank_deflash.flash_alignment import collect_flash_alignment
    from feibian.tank_deflash.pose_solver import TankPoseSE2

    box = south_alignment_box()
    start = TankPoseSE2(
        box.x_center + dx, box.y_target + dy, np.deg2rad(box.yaw_target_deg)
    )
    result = collect_flash_alignment(tmp_path / "push", seed, initial=start)
    assert result["passed"], result
    x, y, yaw = result["replay"]["exit"]
    assert box.contains(TankPoseSE2(x, y, np.deg2rad(yaw)))
    assert result["replay"]["robot_tank_contacts"] == 0
    assert result["replay"]["peak_damage_increase"] == 0


def test_table_draw_trims_yaw_before_unloading() -> None:
    """Keep a high-yaw draw in the south handoff window without damaging the sheet."""
    from feibian.tank_deflash import fixed_base_deflash_controller as fixed
    from feibian.tank_deflash import se2_skill_collector as collector
    from feibian.tank_deflash import station_benchmark as bench
    from feibian.tank_deflash.chute_reception import correct_south_offset

    cfg = collector.TablePoseRanges().south_config("warm")
    with bench.TankDeflashTask(collector._collection_task_config(cfg, None)) as task:
        safe = bench.SafeMotionController(task)
        station, _ = collector.prepare_random_table_pair(task, safe, cfg, 6214105, "warm")
        task.tare_wrists()
        audit = fixed.CorrectionAudit(
            task, fixed.PeelSubstepAudit("neg_y", task.stage_events)
        )
        task.post_step_observer = audit.observe
        task.action_tick = 0
        correct_south_offset(task, safe)
        report = audit.finish(task)
        trim = next(e for e in task.stage_events if e["stage"] == "wall_yaw_trim")
        assert 0 < trim["stroke_m"] <= 0.004
        assert report["peak_damage_increase"] == 0
        assert report["duration_s"] == pytest.approx(13.84)
        assert task.locked_base == station.south_base_se2
        assert task.metrics.broken == 0


def test_random_table_pair_round_trip(tmp_path: Path) -> None:
    """Replay the entire tabletop draw, transfer and forehand peel without a new tank."""
    from feibian.tank_deflash.se2_skill_collector import run_paired_station

    path = tmp_path / "table"
    report = run_paired_station(path, 6214103)
    assert report["passed"] and report["source"] == "table_random", report
    assert not (path / "arrival.npz").exists()
    assert report["transfer"]["clean"] and report["transfer"]["short_breaks"] == 0
    replay = report["cycle_replay"]
    assert replay["passed"] and replay["table_spawn"] == report["table_spawn"]
    assert not replay["failure_times"] and not report["failures_s"]
    segments = replay["segments"]
    assert list(segments) == ["tare", "south", "transfer", "west"]
    ticks = sum(segment["substeps"] for segment in segments.values())
    assert ticks / 500 + report["table_spawn"]["reset_duration_s"] == pytest.approx(
        report["cycle_time_s"]
    )
    for side, budget in (("south", 25), ("west", 15)):
        assert report[side]["replay"] and not report[side]["recovery"]
        separate = json.loads((path / side / "replay.json").read_text())
        assert separate["joint_peak_force_err_n"] == 0
        assert report[side]["outcome"]["sim_duration_s"] <= budget
        assert replay["transport"][side]["clearance_m"] > 0
        assert report[side]["alignment"]["peak_damage_increase"] == 0
    west = read_physics_tape_h5(path / "west" / "pair.h5")
    events = west.meta.metrics["events"]
    assert [e["arm"] for e in events if e["stage"] == "close"] == ["R", "L"]
    audit = json.loads((path / "west" / "replay.json").read_text())["details"][
        "substep_audit"
    ]
    assert audit["min_left_pad_down_cos"] > 0
    assert audit["min_left_camera_out_cos"] > 0
    assert audit["breaks"][-1]["arm"] == "L"
    assert audit["breaks"][-1]["count"] == 21


def test_paired_chute_rejection_precedes_station_commands(tmp_path: Path) -> None:
    """Keep impact damage out of the station data even on a flat landing."""
    from feibian.tank_deflash.se2_skill_collector import run_paired_station

    path = tmp_path / "infeed"
    report = run_paired_station(path, 7720000, None)
    assert not report["passed"] and report["failure"] == "failed_arrival"
    assert report["arrival"]["broken_during_slide"] > 0
    assert not report["arrival"]["retracted"]
    assert "unexpected_break" in report["failures_s"]
    assert "tilt" not in report["failures_s"]
    assert not (path / "south").exists() and not (path / "west").exists()
    with np.load(path / "arrival.npz") as trace:
        assert trace["policy_action"].shape == (len(trace["time"]), 16)


def test_random_infeed_both_stations_and_return(tmp_path: Path) -> None:
    """Replay every command from the inclined release through both belt deliveries."""
    from feibian.tank_deflash.se2_skill_collector import run_paired_station

    path = tmp_path / "cycle"
    report = run_paired_station(path, 7728699, None)
    assert report["passed"], report
    assert report["arrival"]["chute_peak_tilt_deg"] > 40
    assert report["arrival"]["table_peak_tilt_deg"] <= 3
    assert not report["failures_s"]
    assert report["west"]["alignment"]["duration_s"] < 29.44
    for side, budget in (("south", 25), ("west", 15)):
        assert report[side]["replay"]
        assert not report[side]["recovery"]
        assert report[side]["outcome"]["sim_duration_s"] <= budget
    replay = report["cycle_replay"]
    assert replay["home"] and replay["task_success"] and replay["passed"]
    assert replay["duration_s"] == pytest.approx(report["cycle_time_s"])
    assert min(replay["travel_m"]) >= 0.20
    segments = replay["segments"]
    assert list(segments) == ["arrival", "tare", "south", "transfer", "west", "return"]
    assert segments["arrival"]["broken"] == 0
    assert segments["transfer"]["broken"] == 33
    assert segments["return"]["broken"] == 54
    assert sum(v["substeps"] for v in segments.values()) == round(
        replay["duration_s"] * 500
    )


def test_single_draw_station_replay(tmp_path: Path) -> None:
    """One tank must make both trips to the conveyor without a second alignment."""
    from feibian.tank_deflash.joint_station import run_joint_station
    from feibian.tank_deflash.stage_bench import UnsafeStage

    path = tmp_path / "direct"
    recorded = run_joint_station(path, 6214112)
    assert recorded["passed"], recorded
    replay = run_joint_station(path, 6214112, replay=True)
    assert replay["passed"], replay
    stages = replay["segments"]
    assert list(stages) == ["draw", "transit", "south", "transfer", "west", "return"]
    assert stages["draw"]["alignment"]["min_robot_tank_gap_m"] > 0
    assert stages["transfer"]["long"] == 33 and stages["transfer"]["short"] == 0
    assert stages["transfer"]["exit"] == stages["west"]["entry"]
    assert stages["west"]["short"] == 21
    assert stages["west"]["audit"]["min_left_camera_out_cos"] > 0
    for phase in ("south", "west"):
        assert not stages[phase]["transport"]["failures"]
        assert stages[phase]["transport"]["clearance_m"] > 0
        assert stages[phase]["audit"]["min_exit_gap_m"] > 0
    for stage in stages.values():
        assert not stage["safety"] and not stage["failures"]
        assert max(stage["max_error"].values()) == 0.0
    assert replay["metrics"]["conveyor_deposited_neg_y"]
    assert replay["metrics"]["conveyor_deposited_pos_y"]
    assert replay["metrics"]["success"]
    with pytest.raises(UnsafeStage, match="reset_or_version_mismatch"):
        run_joint_station(path, 6214113, replay=True)
