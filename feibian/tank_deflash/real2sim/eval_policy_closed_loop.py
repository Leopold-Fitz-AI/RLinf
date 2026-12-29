# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""WP4: Closed-loop calibrated MuJoCo OOD evaluation gate via live WP3 WebSocket+MsgPack server."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from feibian.tank_deflash.real2sim.sim_collector_bridge import (
    DEFAULT_CALIB_JSON,
    DEFAULT_PRIORS_JSON,
    apply_calibrated_cameras_to_model,
    apply_imaging_dr,
    apply_rich_visual_dr_to_model,
    load_real2sim_profile,
    render_calibrated_camera,
    restore_cameras_on_model,
    restore_rich_visual_dr_on_model,
)
from feibian.tank_deflash.real2sim.station_deploy_6214 import (
    CONTRACT_PROFILES,
    CONTRACT_VERSION_20,
    CONTRACT_VERSION_21,
    EXPECTED_CONTRACT_VERSION,
    ContractProfile,
    MsgPackPolicyClient,
    compute_smooth_clamped_dq,
    pack_obs_for_contract,
    validate_server_handshake,
)
from feibian.tank_deflash.real2sim.vla_contract import (
    CAMERAS_20,
    CameraDelayBuffer,
    VlaContractSpec,
    resolve_task_prompt,
    sanitize_and_clip_action,
)
from feibian.tank_deflash.tank_deflash_task import (
    TankDeflashTask,
    TaskConfig,
)


class CheckpointFingerprintError(RuntimeError):
    """Raised when resuming an eval directory with a mismatched server checkpoint/inference fingerprint."""


DEFAULT_FROZEN_SUITES: dict[str, dict[str, Any]] = {
    "id": {
        "seeds": list(range(1000, 1030)),
        "rich_dr": False,
        "pose_ood": False,
        "thermal_state": "warm",
    },
    "appearance_ood": {
        "seeds": list(range(2000, 2030)),
        "rich_dr": True,
        "pose_ood": False,
        "thermal_state": "warm",
    },
    "pose_physics_ood": {
        "seeds": list(range(3000, 3030)),
        "rich_dr": True,
        "pose_ood": True,
        "thermal_state": "random",
    },
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _finger_open_closed(task: TankDeflashTask) -> tuple[float, float]:
    """Read actual finger slide joint range (open, closed) from compiled MjModel."""
    jid = mujoco.mj_name2id(task.model, mujoco.mjtObj.mjOBJ_JOINT, "L_finger1_joint")
    return float(task.model.jnt_range[jid, 0]), float(task.model.jnt_range[jid, 1])


def _extract_state_56(task: TankDeflashTask) -> tuple[np.ndarray, float, float, float]:
    """Read exact 56-dim VLA contract state from MuJoCo TankDeflashTask."""
    q_l = np.array([task.data.qpos[a] for a in task.arm_qadr["L"]], dtype=np.float64)
    q_r = np.array([task.data.qpos[a] for a in task.arm_qadr["R"]], dtype=np.float64)
    dq_l = np.array([task.data.qvel[a] for a in task.arm_dofadr["L"]], dtype=np.float64)
    dq_r = np.array([task.data.qvel[a] for a in task.arm_dofadr["R"]], dtype=np.float64)
    tau_l = np.array(
        [task.data.actuator_force[a] for a in task.arm_act["L"]], dtype=np.float64
    )
    tau_r = np.array(
        [task.data.actuator_force[a] for a in task.arm_act["R"]], dtype=np.float64
    )

    f_open, f_closed = _finger_open_closed(task)
    # 0 = closed, 1 = open (matching sim_collector_bridge.py & VlaContractSpec)
    g_l = float(
        np.clip(
            (task.data.qpos[task.finger_qadr["L"][0]] - f_closed) / (f_open - f_closed),
            0.0,
            1.0,
        )
    )
    g_r = float(
        np.clip(
            (task.data.qpos[task.finger_qadr["R"][0]] - f_closed) / (f_open - f_closed),
            0.0,
            1.0,
        )
    )

    ft_l, ft_r = task.wrist_sensors()

    state = np.concatenate(
        [q_l, q_r, dq_l, dq_r, tau_l, tau_r, np.array([g_l, g_r]), ft_l, ft_r],
        axis=0,
    ).astype(np.float32)

    ft_max_n = float(max(np.linalg.norm(ft_l[:3]), np.linalg.norm(ft_r[:3])))
    wrist_tau_max = float(max(np.max(np.abs(tau_l[4:7])), np.max(np.abs(tau_r[4:7]))))
    return (
        state,
        ft_max_n,
        wrist_tau_max,
        float(max(np.linalg.norm(ft_l[:3]), np.linalg.norm(ft_r[:3]))),
    )


def _apply_pose_physics_ood_jitter(task: TankDeflashTask, seed: int) -> dict[str, Any]:
    """Perturb tank friction, silicone compliance, and flash fracture force for pose_physics_ood suite."""
    rng = np.random.default_rng(seed * 97 + 13)
    mu_tbl = float(rng.uniform(0.11, 0.22))
    pad_tc = float(rng.uniform(0.014, 0.028))
    pad_mu = float(rng.uniform(0.38, 0.58))
    for gid in range(task.model.ngeom):
        gname = mujoco.mj_id2name(task.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        low = gname.lower()
        if gname == "table_top":
            task.model.geom_friction[gid, 0] = mu_tbl
        if "silicone" in low or "side_palm_pad" in low:
            task.model.geom_solref[gid, 0] = pad_tc
            task.model.geom_friction[gid, 0] = pad_mu
    return {
        "mu_table": round(mu_tbl, 4),
        "pad_solref_tc": round(pad_tc, 4),
        "pad_mu": round(pad_mu, 4),
    }


def _step_policy_action(
    task: TankDeflashTask,
    safe_act: np.ndarray,
    substeps_per_step: int,
    *,
    dq_ff: np.ndarray | None = None,
) -> Any:
    """Apply sanitized 16D action with optional clamped velocity FF parity on MIT Phase-4."""
    if dq_ff is None or task.mit is None:
        return task.apply_policy_action(safe_act, substeps_per_step)
    action = np.asarray(safe_act, dtype=np.float64).reshape(16)
    dq_arr = np.asarray(dq_ff, dtype=np.float64).reshape(14)
    if (
        not np.isfinite(action).all()
        or not np.isfinite(dq_arr).all()
        or substeps_per_step < 1
    ):
        raise ValueError(
            f"Expected finite 16D action, 14D dq_ff, and positive substeps; got {substeps_per_step}"
        )
    for i, arm in enumerate("LR"):
        task.set_arm(arm, action[7 * i : 7 * i + 7])
        task.set_gripper(
            arm,
            task.finger_closed
            + action[14 + i] * (task.finger_open - task.finger_closed),
            slam_guard=False,
        )
    task.dq_target[:] = dq_arr
    task.grip_target[:] = np.clip(action[14:], 0.0, 1.0)
    for offset in range(0, substeps_per_step, 10):
        task.step(min(10, substeps_per_step - offset))
    return task.metrics


def run_single_closed_loop_episode(
    *,
    task: TankDeflashTask,
    client: MsgPackPolicyClient,
    spec: VlaContractSpec,
    calib: dict[str, Any],
    priors: dict[str, Any],
    suite_name: str,
    seed: int,
    rich_dr: bool,
    pose_ood: bool,
    thermal_state: str,
    max_steps: int,
    replan_interval: int,
    render_backend: str,
    task_prompt: str,
    init_mode: str = "clamp_peel_station",
    contract_profile: ContractProfile | None = None,
    use_vel_ff: bool = True,
) -> dict[str, Any]:
    """Run one 25 Hz closed-loop MuJoCo episode against the live policy server."""
    t0 = time.perf_counter()
    active_profile = (
        contract_profile
        or getattr(client, "contract_profile", None)
        or CONTRACT_PROFILES.get(
            spec.contract_version, CONTRACT_PROFILES[EXPECTED_CONTRACT_VERSION]
        )
    )
    station_placed = False
    fixed_side = ""
    if init_mode in ("align_south_fixed", "peel_long_fixed", "peel_short_fixed"):
        from feibian.tank_deflash.safe_motion import SafeMotionController
        from feibian.tank_deflash.se2_skill_collector import prepare_station_episode
        from feibian.tank_deflash.traj_schema import CollectionConfig, SkillId

        cfg = CollectionConfig(skill=SkillId(init_mode), thermal_modes=(thermal_state,))
        _, _, fixed_side = prepare_station_episode(
            task,
            SafeMotionController(task),
            cfg,
            seed,
            thermal_state,
            np.random.default_rng(seed),
        )
        station_placed = True
    elif init_mode == "clamp_peel_station":
        from feibian.tank_deflash.safe_motion import SafeMotionController
        from feibian.tank_deflash.se2_skill_collector import (
            WorkspaceBounds,
            _place_robot_at_station,
            find_se2_grasp_station,
        )
        from feibian.tank_deflash.tank_spawn import TankSpawnMode, TankSpawnSpec

        # Find a valid reachable clamp_peel starting station deterministically from seed
        spawn_mode = (
            TankSpawnMode.TABLE_RANDOM if pose_ood else TankSpawnMode.TABLE_JITTER
        )
        bounds = WorkspaceBounds.from_layout(task.layout)
        for attempt in range(12):
            task.reset(
                seed=seed + attempt * 997,
                randomize=True,
                thermal_state=thermal_state,
                tank_spawn=TankSpawnSpec(mode=spawn_mode),
            )
            safe = SafeMotionController(task)
            station = find_se2_grasp_station(task, safe, bounds)
            if station is not None:
                q_l = station["q_lh"] if station["arm"] == "L" else station["q_park_L"]
                q_r = station["q_lh"] if station["arm"] == "R" else station["q_park_R"]
                _place_robot_at_station(
                    task, station["bx"], station["by"], station["bw"], q_l, q_r
                )
                station_placed = True
                break
    if not station_placed:
        task.reset(seed=seed, randomize=pose_ood, thermal_state=thermal_state)
    ood_phys = {}

    cam_backup = apply_calibrated_cameras_to_model(task.model, calib)
    # Initialize calibrated Filament scene lights for BOTH clean (id) and rich_dr suites.
    dr_meta, dr_backup = apply_rich_visual_dr_to_model(
        task.model,
        seed=seed,
        dr_idx=1 if rich_dr else 0,
        priors=priors,
        rich_dr_ratio=1.0 if rich_dr else 0.0,
    )

    img_rng = np.random.default_rng(seed * 313 + 7)
    delay_buf = CameraDelayBuffer(
        latency=spec.latency, rng=np.random.default_rng(seed + 99), randomize=True
    )
    dt = 1.0 / float(spec.control_hz)
    ep_id = f"{suite_name}_seed{seed}"
    client.reset(ep_id, task_prompt)

    substeps_per_step = max(1, int(round(dt / float(task.model.opt.timestep))))

    west_audit = None
    if fixed_side == "pos_y":
        from feibian.tank_deflash.fixed_base_deflash_controller import ShortPeelAudit

        west_audit = ShortPeelAudit()
    if fixed_side:
        task.set_active_front_press("L", fixed_side)
    task.tare_wrists(spec.ft_tare_window_s)
    prev_q_cmd_14 = _extract_state_56(task)[0][:14].astype(float)

    chunk: np.ndarray | None = None
    chunk_cursor = 0
    max_ft_n = 0.0
    max_wrist_tau_nm = 0.0
    force_violations = 0
    wrist_torque_violations = 0
    rtts_ms: list[float] = []
    success = False
    peel_frac = 0.0

    physics_backup = (task.model.geom_friction.copy(), task.model.geom_solref.copy())
    step = -1
    try:
        if pose_ood:
            ood_phys = _apply_pose_physics_ood_jitter(task, seed)
        for step in range(int(max_steps)):
            t_s = float(step * dt)
            # Push freshly rendered calibrated frames into causal CameraDelayBuffer
            for cam in CAMERAS_20:
                rgb = render_calibrated_camera(
                    task,
                    cam,
                    out_size=spec.image_size,
                    backend=render_backend,
                    calib=calib,
                )
                if rich_dr:
                    rgb = apply_imaging_dr(rgb, dr_meta, cam_name=cam, rng=img_rng)
                delay_buf.push(cam, t_s, rgb)
            delayed_imgs = {cam: delay_buf.get_latest(cam, t_s) for cam in CAMERAS_20}

            state_56, step_ft_n, step_wrist_nm, _ = _extract_state_56(task)
            ft_l_norm = float(np.linalg.norm(state_56[44:47]))
            ft_r_norm = float(np.linalg.norm(state_56[50:53]))
            max_ft_n = max(max_ft_n, step_ft_n)
            max_wrist_tau_nm = max(max_wrist_tau_nm, step_wrist_nm)
            if step_ft_n > spec.safety.max_contact_force_n:
                force_violations += 1
            if step_wrist_nm > spec.safety.max_wrist_torque_nm:
                wrist_torque_violations += 1

            if (
                force_violations
                or wrist_torque_violations
                or task.metrics.first_failures_s
            ):
                break
            if chunk is None or chunk_cursor >= min(replan_interval, len(chunk)):
                state_wire, imgs_wire = pack_obs_for_contract(
                    state_56, delayed_imgs, active_profile
                )
                chunk, rtt_ms, _ = client.infer(
                    step=step,
                    timestamp_s=t_s,
                    state_56=state_wire,
                    images_rgb=imgs_wire,
                    task_prompt=task_prompt,
                )
                rtts_ms.append(rtt_ms)
                chunk_cursor = 0

            raw_act = chunk[chunk_cursor]
            chunk_cursor += 1
            prev_q_before = prev_q_cmd_14.copy()
            safe_act = sanitize_and_clip_action(
                raw_act, prev_q_cmd_14, safety=spec.safety
            )
            prev_q_cmd_14 = safe_act[:14].astype(np.float64)
            dq_ff = (
                compute_smooth_clamped_dq(
                    prev_q_cmd_14,
                    prev_q_before,
                    dt_s=dt,
                    ft_l_norm_n=ft_l_norm,
                    ft_r_norm_n=ft_r_norm,
                )
                if use_vel_ff
                else None
            )

            if fixed_side and task._active_front_press == ("L", fixed_side):
                # Only allow the other press hand after a partial peel and release.
                if (
                    getattr(task.metrics, "broken_" + fixed_side)
                    and not task.flash_clamp_detail("R", fixed_side)[0]
                    and task._filtered_tank_fn["L"] < 2
                ):
                    task.set_active_front_press("R", fixed_side)
            metrics = _step_policy_action(
                task, safe_act, substeps_per_step, dq_ff=dq_ff
            )
            if west_audit:
                west_audit.observe(task)
                if west_audit.failure:
                    break
            if metrics.first_failures_s or force_violations or wrist_torque_violations:
                break
            if init_mode == "align_south_fixed":
                from feibian.tank_deflash.fixed_base_deflash_controller import (
                    south_alignment_box,
                )
                from feibian.tank_deflash.pose_solver import TankPoseSE2

                success = not metrics.broken and south_alignment_box().contains(
                    TankPoseSE2.from_task(task)
                )
                if success or metrics.broken:
                    break
                continue
            if fixed_side:
                from feibian.tank_deflash.fixed_base_deflash_controller import (
                    held_arm,
                    peel_complete,
                )

                peel_frac = getattr(metrics, "broken_" + fixed_side) / max(
                    1, getattr(metrics, "total_" + fixed_side)
                )
                success = bool(
                    peel_complete(task, fixed_side)
                    and getattr(metrics, "clamped_break_ratio_" + fixed_side)
                    >= task.cfg.min_clamped_break_ratio
                    and held_arm(task, fixed_side)
                    and (
                        not west_audit
                        or (
                            west_audit.finished_left
                            and held_arm(task, fixed_side) == "L"
                        )
                    )
                )
                if success:
                    break
                continue
            bn = int(getattr(metrics, "broken_neg_y", 0))
            tn = int(getattr(metrics, "total_neg_y", 0))
            bp = int(getattr(metrics, "broken_pos_y", 0))
            tp = int(getattr(metrics, "total_pos_y", 0))
            b_all = int(getattr(metrics, "broken", 0))
            t_all = int(getattr(metrics, "total", 0))
            side_frac = max(
                bn / max(tn, 1) if tn > 0 else 0.0,
                bp / max(tp, 1) if tp > 0 else 0.0,
                b_all / max(t_all, 1) if t_all > 0 else 0.0,
            )
            peel_frac = max(peel_frac, float(side_frac))
            if peel_frac >= 1.0:
                from feibian.tank_deflash.fixed_base_deflash_controller import held_arm

                success = any(
                    getattr(metrics, "broken_" + side)
                    == getattr(metrics, "total_" + side)
                    and getattr(metrics, "clamped_break_ratio_" + side)
                    >= task.cfg.min_clamped_break_ratio
                    and held_arm(task, side)
                    for side in ("neg_y", "pos_y")
                )
                if success:
                    break
    finally:
        task.model.geom_friction[:], task.model.geom_solref[:] = physics_backup
        if dr_backup is not None:
            restore_rich_visual_dr_on_model(task.model, dr_backup)
        restore_cameras_on_model(task.model, cam_backup)

    return {
        "episode_id": ep_id,
        "suite": suite_name,
        "seed": int(seed),
        "success": bool(success),
        "handoff_failure": west_audit.failure if west_audit else "",
        "peel_fraction": round(float(peel_frac), 4),
        "steps_executed": int(step + 1) if max_steps > 0 else 0,
        "max_contact_force_n": round(float(max_ft_n), 2),
        "max_wrist_torque_nm": round(float(max_wrist_tau_nm), 2),
        "force_violations": int(force_violations),
        "wrist_torque_violations": int(wrist_torque_violations),
        "safety_clean": bool(
            not task.metrics.first_failures_s
            and force_violations == 0
            and wrist_torque_violations == 0
        ),
        "failures_s": task.metrics.first_failures_s,
        "rtt_ms_p50": round(float(np.median(rtts_ms)), 2) if rtts_ms else 0.0,
        "wall_s": round(float(time.perf_counter() - t0), 2),
        "visual_mode": dr_meta.get("visual_mode", "clean"),
        "ood_physics": ood_phys,
    }


def _extract_env_state_56(
    env: Any,
) -> tuple[np.ndarray, float, float]:
    """Extract canonical 56-D state (with real_sensor_env_on_tool gravity-free F/T) from CalibratedDeflashEnv."""
    q_l = np.asarray(env.get_arm_qpos("L"), dtype=np.float64)
    q_r = np.asarray(env.get_arm_qpos("R"), dtype=np.float64)
    dq_l = np.array(
        [env.data.qvel[a] for a in env.task.arm_dofadr["L"]], dtype=np.float64
    )
    dq_r = np.array(
        [env.data.qvel[a] for a in env.task.arm_dofadr["R"]], dtype=np.float64
    )
    tau_14 = np.asarray(env.read_arm_torques(), dtype=np.float64).reshape(14)
    grip_2 = np.asarray(env.read_gripper_open_frac(), dtype=np.float64).reshape(2)
    ft_l = np.asarray(env.read_real_sensor_ft_wrench("L"), dtype=np.float64).reshape(6)
    ft_r = np.asarray(env.read_real_sensor_ft_wrench("R"), dtype=np.float64).reshape(6)
    state_56 = np.concatenate(
        [q_l, q_r, dq_l, dq_r, tau_14, grip_2, ft_l, ft_r], axis=0
    ).astype(np.float32)
    ft_max_n = float(max(np.linalg.norm(ft_l[:3]), np.linalg.norm(ft_r[:3])))
    wrist_tau_max = float(
        max(np.max(np.abs(tau_14[4:7])), np.max(np.abs(tau_14[11:14])))
    )
    return state_56, ft_max_n, wrist_tau_max


def run_station_closed_loop_episode(
    *,
    env: Any,
    renderer: Any,
    visual_dr: Any,
    vla_cfg: Any,
    client: MsgPackPolicyClient,
    spec: VlaContractSpec,
    skill: str,
    suite_name: str,
    seed: int,
    rich_dr: bool,
    pose_ood: bool,
    thermal_state: str,
    max_steps: int,
    replan_interval: int,
    task_prompt: str,
    contract_profile: ContractProfile,
    use_vel_ff: bool = True,
) -> dict[str, Any]:
    """Run one 25 Hz closed-loop episode on CalibratedDeflashEnv (0980 95cm or 6214 77cm).

    Uses the exact same station dynamics, metal jaw solref, camera crops, calibrated
    Filament PBR lighting, CoherentVisualDR, and CausalCameraDelayBuffer as batch_datagen.
    """
    from feibian.tank_deflash.batch_datagen.config import (
        BatchGenConfig,
        SkillKind,
        SkillPhase,
    )
    from feibian.tank_deflash.batch_datagen.render_export import (
        CausalCameraDelayBuffer,
    )
    from feibian.tank_deflash.batch_datagen.sampler import FeasibleStratifiedSampler

    t0 = time.perf_counter()
    skill_kind = SkillKind(skill)
    sampler_cfg = BatchGenConfig(
        out_dir=Path("."),
        station=env.station_spec.kind,
        skills=(skill_kind,),
        control_mode=env.control_mode,
        num_episodes=1,
        base_seed=int(seed),
    )
    sampler = FeasibleStratifiedSampler(sampler_cfg)
    ep_spec = sampler.next_spec()
    if ep_spec is None:
        raise RuntimeError(
            f"Failed to sample EpisodeSpec for skill={skill!r}, seed={seed}"
        )
    if thermal_state in ("hot", "warm", "cooled"):
        ep_spec.thermal_state = thermal_state
    if pose_ood:
        rng_ood = np.random.default_rng(int(seed) * 97 + 13)
        ep_spec.table_friction = float(rng_ood.uniform(0.11, 0.22))
        ep_spec.pad_solref_time = float(rng_ood.uniform(0.014, 0.028))
        ep_spec.pad_friction = float(rng_ood.uniform(0.38, 0.58))

    env.reset_episode(ep_spec)
    env.set_use_vel_ff(bool(use_vel_ff))

    dr_sample = visual_dr.sample_episode(
        dr_copy_idx=1 if rich_dr else 0,
        seed=int(seed),
        n_lights=env.model.nlight,
    )
    visual_dr.apply_to_model(env.model, dr_sample)
    renderer.sync_model_changes()

    delay_buf = CausalCameraDelayBuffer(
        vla_contract=vla_cfg,
        rng=np.random.default_rng(int(seed) * 7919 + 13),
        randomize_jitter=bool(rich_dr),
    )
    noise_rng = np.random.default_rng(int(seed) * 31337 + 7)

    dt = 1.0 / float(spec.control_hz)
    substeps_per_step = max(1, int(round(dt / float(env.model.opt.timestep))))
    ep_id = f"{suite_name}_{skill_kind.value}_seed{seed}"
    client.reset(ep_id, task_prompt)

    state_init, _, _ = _extract_env_state_56(env)
    prev_q_cmd_14 = state_init[:14].astype(np.float64)

    chunk: np.ndarray | None = None
    chunk_cursor = 0
    max_ft_n = 0.0
    max_wrist_tau_nm = 0.0
    force_violations = 0
    wrist_torque_violations = 0
    rtts_ms: list[float] = []
    success = False
    peel_frac = 0.0
    step = -1

    basin = env.station_spec.get_basin(skill_kind, base_se2=ep_spec.base_se2)
    is_flash_pull = skill_kind in (
        SkillKind.FLASH_PULL_WEST_ALIGN,
        SkillKind.FLASH_PULL_SOUTH_ALIGN,
    )
    is_funnel = skill_kind in (
        SkillKind.FUNNEL_SOUTH_DROP,
        SkillKind.FUNNEL_WEST_ALIGN,
        SkillKind.FLASH_PULL_WEST_ALIGN,
        SkillKind.FLASH_PULL_SOUTH_ALIGN,
        SkillKind.ALIGN_SOUTH_FIXED,
    )
    is_long = skill_kind in (
        SkillKind.PEEL_LONG_FIXED,
        SkillKind.CHAINED_SOUTH_CYCLE,
        SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE,
    )
    is_short = skill_kind in (
        SkillKind.PEEL_SHORT_WEST,
        SkillKind.PEEL_SHORT_FIXED,
        SkillKind.CHAINED_WEST_CYCLE,
        SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE,
    )

    try:
        for step in range(int(max_steps)):
            t_s = float(step * dt)
            raw_imgs = renderer.render_step(env.data)
            delayed_imgs: dict[str, np.ndarray] = {}
            for cam in CAMERAS_20:
                aug = visual_dr.apply_to_image(
                    cam_name=cam,
                    rgb=raw_imgs[cam],
                    sample=dr_sample,
                    step_idx=step,
                    time_s=t_s,
                    frame_rng=noise_rng,
                )
                delay_buf.push(cam, t_s, aug)
                delayed_imgs[cam] = delay_buf.get_latest(cam, t_s)

            state_56, step_ft_n, step_wrist_nm = _extract_env_state_56(env)
            max_ft_n = max(max_ft_n, step_ft_n)
            max_wrist_tau_nm = max(max_wrist_tau_nm, step_wrist_nm)
            if step_ft_n > spec.safety.max_contact_force_n:
                force_violations += 1
            if step_wrist_nm > spec.safety.max_wrist_torque_nm:
                wrist_torque_violations += 1
            if force_violations or wrist_torque_violations:
                break

            if chunk is None or chunk_cursor >= min(replan_interval, len(chunk)):
                state_wire, imgs_wire = pack_obs_for_contract(
                    state_56, delayed_imgs, contract_profile
                )
                chunk, rtt_ms, _ = client.infer(
                    step=step,
                    timestamp_s=t_s,
                    state_56=state_wire,
                    images_rgb=imgs_wire,
                    task_prompt=task_prompt,
                )
                rtts_ms.append(rtt_ms)
                chunk_cursor = 0

            raw_act = chunk[chunk_cursor]
            chunk_cursor += 1
            safe_act = sanitize_and_clip_action(
                raw_act, prev_q_cmd_14, safety=spec.safety
            )
            prev_q_cmd_14 = safe_act[:14].astype(np.float64)

            env.command_arm("L", safe_act[:7])
            env.command_arm("R", safe_act[7:14])
            env.command_gripper("L", float(safe_act[14]))
            env.command_gripper("R", float(safe_act[15]))
            env.step_control(
                n_substeps=substeps_per_step,
                phase=SkillPhase.ALIGN_TANK if is_funnel else SkillPhase.IDLE,
                use_vel_ff=bool(use_vel_ff),
            )

            sm = env.get_safety_metrics()
            bn = int(sm["broken_neg_y"])
            tn = max(1, int(sm["total_neg_y"]))
            bp = int(sm["broken_pos_y"])
            tp = max(1, int(sm["total_pos_y"]))

            if is_funnel:
                tx, ty, tyaw, _ = env.get_tank_pose_se2()
                if (bn + bp) > 0:
                    break
                if is_flash_pull:
                    if (
                        int(sm.get("robot_tank_contacts", 0)) > 0
                        or float(sm.get("camera_all_peak_max_n", 0.0)) > 0.0
                        or not bool(sm.get("tank_supported_on_table", True))
                    ):
                        break
                    if skill_kind == SkillKind.FLASH_PULL_WEST_ALIGN:
                        dx_b, _dy_b, dyaw_b = basin.error_to_center(tx, ty, tyaw)
                        m2_ok = (
                            abs(dx_b) <= basin.half_x_m
                            and abs(math.degrees(dyaw_b)) <= basin.half_yaw_deg
                            and -0.575 <= ty <= 0.185
                        )
                        if basin.contains(tx, ty, tyaw) or m2_ok:
                            success = True
                            break
                    elif basin.contains(tx, ty, tyaw):
                        success = True
                        break
                elif basin.contains(tx, ty, tyaw):
                    success = True
                    break
            elif is_long:
                peel_frac = max(peel_frac, float(bn) / float(tn))
                if bn >= tn:
                    success = True
                    break
            elif is_short:
                peel_frac = max(peel_frac, float(bp) / float(tp))
                if bp >= tp:
                    success = True
                    break
    finally:
        visual_dr.restore(env.model)

    sm_final = env.get_safety_metrics()
    safety_clean = bool(
        sm_final["safety_envelope_ok"]
        and force_violations == 0
        and wrist_torque_violations == 0
    )
    return {
        "episode_id": ep_id,
        "suite": suite_name,
        "skill": skill_kind.value,
        "station": env.station_spec.kind.value,
        "seed": int(seed),
        "success": bool(success and safety_clean),
        "handoff_failure": "",
        "peel_fraction": round(float(peel_frac), 4),
        "steps_executed": int(step + 1) if max_steps > 0 else 0,
        "max_contact_force_n": round(
            float(max(max_ft_n, sm_final["peak_ext_force_max"])), 2
        ),
        "max_wrist_torque_nm": round(
            float(max(max_wrist_tau_nm, sm_final["peak_wrist_j4_j6_torque_nm"])), 2
        ),
        "force_violations": int(force_violations),
        "wrist_torque_violations": int(wrist_torque_violations),
        "safety_clean": safety_clean,
        "failures_s": {},
        "safety_metrics": sm_final,
        "rtt_ms_p50": round(float(np.median(rtts_ms)), 2) if rtts_ms else 0.0,
        "wall_s": round(float(time.perf_counter() - t0), 2),
        "visual_mode": "clean" if dr_sample.is_clean else "rich_dr",
        "ood_physics": {
            "table_friction": round(float(ep_spec.table_friction), 4),
            "pad_solref_time": round(float(ep_spec.pad_solref_time), 4),
            "pad_friction": round(float(ep_spec.pad_friction), 4),
        }
        if pose_ood
        else {},
    }


def evaluate_policy_closed_loop(
    *,
    server_url: str,
    out_dir: Path,
    suites: list[str],
    episodes_per_suite: int = 30,
    max_steps: int = 250,
    replan_interval: int = 5,
    render_backend: str = "filament",
    calib_json: Path = DEFAULT_CALIB_JSON,
    priors_json: Path = DEFAULT_PRIORS_JSON,
    ood_success_threshold: float = 0.85,
    task_prompt: str | None = None,
    init_mode: str = "clamp_peel_station",
    contract_version: str | None = None,
    use_vel_ff: bool = True,
    station: str = "lpg300_latest",
    skill: str = "peel_long_fixed",
) -> dict[str, Any]:
    """Run resumable closed-loop OOD evaluation gate against live WP3 WebSocket+MsgPack policy server."""
    client = MsgPackPolicyClient(server_url, timeout_s=15.0)
    hs = client.connect(
        validate_6214=True,
        expected_hz=25,
        expected_contract_version=contract_version,
    )
    contract_profile = validate_server_handshake(
        hs,
        expected_control_hz=25,
        expected_contract_version=contract_version,
    )
    use_batch_station = station in (
        "lpg300_95cm_front",
        "lpg300_90cm_front",
        "lpg300_77cm_front",
    )
    if task_prompt is not None:
        resolved_prompt = task_prompt
    elif use_batch_station:
        from feibian.tank_deflash.batch_datagen.config import (
            SKILL_TASK_PROMPTS,
            SkillKind,
        )

        resolved_prompt = SKILL_TASK_PROMPTS[SkillKind(skill)]
    else:
        resolved_prompt = resolve_task_prompt(
            init_mode, contract_version=contract_profile.contract_version
        )

    eval_json_path = out_dir / "eval.json"
    completed: dict[str, dict[str, Any]] = {}
    if eval_json_path.is_file():
        prev = json.loads(eval_json_path.read_text(encoding="utf-8"))
        srv_w = hs.get("weights_sha256")
        srv_i = hs.get("inference_sha256")
        if prev.get("weights_sha256") != srv_w or prev.get("inference_sha256") != srv_i:
            client.close()
            raise CheckpointFingerprintError(
                f"Existing {eval_json_path} belongs to weights={prev.get('weights_sha256')!r}, "
                f"inference={prev.get('inference_sha256')!r}; connected server has "
                f"weights={srv_w!r}, inference={srv_i!r}. "
                "Use a fresh --out-dir for a new checkpoint."
            )
        for ep in prev.get("episodes", []):
            completed[ep["episode_id"]] = ep

    profile = load_real2sim_profile(calib_json, priors_json)
    calib = profile["calib"]
    priors = profile["priors"]
    spec = VlaContractSpec.for_contract(contract_profile.contract_version)

    def _summarize(ep_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
        eps = sorted(ep_map.values(), key=lambda e: (e["suite"], e["seed"]))
        per_suite: dict[str, Any] = {}
        ood_eps: list[dict[str, Any]] = []
        for sname in suites:
            s_eps = [e for e in eps if e["suite"] == sname]
            n_s = len(s_eps)
            n_ok = sum(1 for e in s_eps if e["success"])
            f_v = sum(int(e["force_violations"]) for e in s_eps)
            w_v = sum(int(e["wrist_torque_violations"]) for e in s_eps)
            per_suite[sname] = {
                "n_episodes": n_s,
                "success_rate": round(n_ok / max(n_s, 1), 4),
                "force_violations": f_v,
                "wrist_torque_violations": w_v,
            }
            if "ood" in sname:
                ood_eps.extend(s_eps)
        all_target = ood_eps if ood_eps else eps
        ood_sr = sum(1 for e in all_target if e["success"]) / max(len(all_target), 1)
        tot_fv = sum(int(e["force_violations"]) for e in eps)
        tot_wv = sum(int(e["wrist_torque_violations"]) for e in eps)
        gate_passed = bool(
            len(all_target) > 0
            and ood_sr >= ood_success_threshold
            and tot_fv == 0
            and tot_wv == 0
            and all(e["safety_clean"] for e in eps)
        )
        return {
            "contract_version": contract_profile.contract_version,
            "station": station,
            "skill": skill if use_batch_station else init_mode,
            "state_dim": contract_profile.state_dim,
            "cameras": list(contract_profile.cameras),
            "render_backend": render_backend,
            "task_prompt": resolved_prompt,
            "use_vel_ff": bool(use_vel_ff),
            "backend": hs.get("backend", ""),
            "weights_sha256": hs.get("weights_sha256", ""),
            "inference_sha256": hs.get("inference_sha256", ""),
            "server_url": server_url,
            "suites_requested": suites,
            "episodes_per_suite": int(episodes_per_suite),
            "per_suite": per_suite,
            "ood_success_rate": round(float(ood_sr), 4),
            "ood_success_threshold": float(ood_success_threshold),
            "total_force_violations": int(tot_fv),
            "total_wrist_torque_violations": int(tot_wv),
            "gate_passed": gate_passed,
            "episodes": eps,
        }

    newly_executed = 0
    try:
        if use_batch_station:
            from feibian.tank_deflash.batch_datagen.config import (
                ControlMode,
                StationKind,
                VisualDRSpec,
                load_vla_contract_config,
            )
            from feibian.tank_deflash.batch_datagen.env_adapter import (
                CalibratedDeflashEnv,
            )
            from feibian.tank_deflash.batch_datagen.render_export import (
                CoherentVisualDR,
                SharedSceneRenderer,
            )

            station_kind = StationKind(station)
            calib_dir = calib_json.parent if calib_json.is_file() else calib_json
            vla_cfg = load_vla_contract_config(calib_dir, station=station_kind)
            env = CalibratedDeflashEnv(
                station=station_kind,
                control_mode=ControlMode.MIT_PHASE4,
                calib_dir=calib_dir,
            )
            renderer = SharedSceneRenderer(
                env.model,
                vla_contract=vla_cfg,
                backend=render_backend,
                allow_backend_fallback=False,
                calib=env.calib,
            )
            visual_dr = CoherentVisualDR(
                spec=VisualDRSpec(render_backend=render_backend),
                cameras=vla_cfg.cameras,
                factory_priors=env.calib.get("factory_priors"),
            )
            try:
                for sname in suites:
                    if sname not in DEFAULT_FROZEN_SUITES:
                        raise ValueError(f"Unknown eval suite: {sname!r}")
                    scfg = DEFAULT_FROZEN_SUITES[sname]
                    seeds = scfg["seeds"][: int(episodes_per_suite)]
                    for seed in seeds:
                        ep_id = f"{sname}_{skill}_seed{seed}"
                        if ep_id in completed:
                            continue
                        res = run_station_closed_loop_episode(
                            env=env,
                            renderer=renderer,
                            visual_dr=visual_dr,
                            vla_cfg=vla_cfg,
                            client=client,
                            spec=spec,
                            skill=skill,
                            suite_name=sname,
                            seed=seed,
                            rich_dr=bool(scfg["rich_dr"]),
                            pose_ood=bool(scfg["pose_ood"]),
                            thermal_state=str(scfg["thermal_state"]),
                            max_steps=max_steps,
                            replan_interval=replan_interval,
                            task_prompt=resolved_prompt,
                            contract_profile=contract_profile,
                            use_vel_ff=use_vel_ff,
                        )
                        completed[ep_id] = res
                        newly_executed += 1
                        _atomic_write_json(eval_json_path, _summarize(completed))
            finally:
                renderer.close()
                env.close()
        else:
            with TankDeflashTask(
                TaskConfig(
                    gripper_mode="lpg300_latest",
                    controller_mode="mit_phase4",
                    calibration_path=str(calib_json),
                )
            ) as task:
                for sname in suites:
                    if sname not in DEFAULT_FROZEN_SUITES:
                        raise ValueError(f"Unknown eval suite: {sname!r}")
                    scfg = DEFAULT_FROZEN_SUITES[sname]
                    seeds = scfg["seeds"][: int(episodes_per_suite)]
                    for seed in seeds:
                        ep_id = f"{sname}_seed{seed}"
                        if ep_id in completed:
                            continue
                        res = run_single_closed_loop_episode(
                            task=task,
                            client=client,
                            spec=spec,
                            calib=calib,
                            priors=priors,
                            suite_name=sname,
                            seed=seed,
                            rich_dr=bool(scfg["rich_dr"]),
                            pose_ood=bool(scfg["pose_ood"]),
                            thermal_state=str(scfg["thermal_state"]),
                            max_steps=max_steps,
                            replan_interval=replan_interval,
                            render_backend=render_backend,
                            task_prompt=resolved_prompt,
                            init_mode=init_mode,
                            contract_profile=contract_profile,
                            use_vel_ff=use_vel_ff,
                        )
                        completed[ep_id] = res
                        newly_executed += 1
                        _atomic_write_json(eval_json_path, _summarize(completed))
    finally:
        client.close()

    summary = _summarize(completed)
    summary["newly_executed"] = newly_executed
    _atomic_write_json(eval_json_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Closed-loop calibrated MuJoCo OOD evaluation gate."
    )
    parser.add_argument("--server-url", type=str, default="ws://127.0.0.1:8765")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--suites",
        type=str,
        nargs="+",
        default=["id", "appearance_ood", "pose_physics_ood"],
        choices=list(DEFAULT_FROZEN_SUITES.keys()),
    )
    parser.add_argument("--episodes-per-suite", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--replan-interval", type=int, default=5)
    parser.add_argument(
        "--render-backend", choices=["classic", "filament"], default="filament"
    )
    parser.add_argument("--calib-json", type=Path, default=DEFAULT_CALIB_JSON)
    parser.add_argument("--priors-json", type=Path, default=DEFAULT_PRIORS_JSON)
    parser.add_argument(
        "--task-prompt",
        type=str,
        default=None,
        help="Explicit language prompt override (defaults to matching skill/contract prompt).",
    )
    parser.add_argument(
        "--contract-version",
        choices=["auto", CONTRACT_VERSION_20, CONTRACT_VERSION_21],
        default="auto",
    )
    parser.add_argument(
        "--no-use-vel-ff",
        dest="use_vel_ff",
        action="store_false",
        default=True,
        help="Disable smooth clamped velocity FF parity in closed-loop MIT eval.",
    )
    parser.add_argument(
        "--station",
        choices=[
            "lpg300_latest",
            "lpg300_95cm_front",
            "lpg300_90cm_front",
            "lpg300_77cm_front",
        ],
        default="lpg300_latest",
        help="Station geometry/dynamics profile (use lpg300_95cm_front or lpg300_90cm_front for 0980 C2b batch_datagen parity).",
    )
    parser.add_argument(
        "--skill",
        choices=[
            "peel_long_fixed",
            "peel_short_west",
            "peel_short_fixed",
            "funnel_south_drop",
            "funnel_west_align",
            "flash_pull_west_align",
            "flash_pull_south_align",
            "chained_south_cycle",
            "chained_west_cycle",
            "chained_west_flash_pull_cycle",
            "chained_south_flash_pull_cycle",
        ],
        default="peel_long_fixed",
        help="Target skill when --station is lpg300_95cm_front, lpg300_90cm_front, or lpg300_77cm_front.",
    )
    parser.add_argument(
        "--init-mode",
        choices=[
            "clamp_peel_station",
            "home",
            "align_south_fixed",
            "peel_long_fixed",
            "peel_short_fixed",
        ],
        default="clamp_peel_station",
    )
    args = parser.parse_args()

    summary = evaluate_policy_closed_loop(
        server_url=args.server_url,
        out_dir=args.out_dir,
        suites=args.suites,
        episodes_per_suite=args.episodes_per_suite,
        max_steps=args.max_steps,
        replan_interval=args.replan_interval,
        render_backend=args.render_backend,
        calib_json=args.calib_json,
        priors_json=args.priors_json,
        task_prompt=args.task_prompt,
        init_mode=args.init_mode,
        contract_version=None
        if args.contract_version == "auto"
        else args.contract_version,
        use_vel_ff=args.use_vel_ff,
        station=args.station,
        skill=args.skill,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
