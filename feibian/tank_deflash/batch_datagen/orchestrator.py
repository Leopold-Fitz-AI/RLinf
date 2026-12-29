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

"""Parallel work-stealing Stage-1 physics orchestrator, replay audit, and Stage-2 coordinator."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import multiprocessing
import os
import time
import uuid
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    CAM_FLASH_EXEMPT_SKILLS,
    CHAINED_FLASH_PULL_SKILLS,
    FLASH_PULL_ALIGN_SKILLS,
    HARD_ZONE_BRACE_EXEMPT_SKILLS,
    BatchGenConfig,
    ControlMode,
    EpisodeSpec,
    PhysicsDRSpec,
    QualityGateSpec,
    SkillKind,
    StationKind,
)
from .sampler import (
    FeasibleStratifiedSampler,
    ReachabilityFn,
    load_dagger_seeds,
    make_branch_specs,
)
from .tape import (
    CompactPhysicsTape,
    QualityGate,
    TapeReplayVerifier,
    build_tape_from_rollout,
    is_valid_tape_h5,
    read_tape_h5,
    write_tape_h5,
)

logger = logging.getLogger(__name__)

# Process-local persistent simulation context initialized once per Pass-1 worker.
_PASS1_WORKER_CTX: dict[str, Any] = {}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(
        f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    )
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(_json_safe(payload), f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def _summarize_distribution(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"count": 0}
    return {
        "count": int(len(arr)),
        "min": round(float(np.min(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _extract_attr_or_key(obj: Any, names: tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val
    return default


def _build_worker_context(
    station: StationKind,
    control_mode: ControlMode,
    calib_dir: Path,
    assets_root: Path | None,
    gate_spec: QualityGateSpec,
    physics_dr: PhysicsDRSpec,
    tapes_dir: Path,
) -> dict[str, Any]:
    from .env_adapter import CalibratedDeflashEnv
    from .ik_solver import GuardedDiffIK
    from .primitives import SkillExecutor

    env = CalibratedDeflashEnv(
        station=station,
        control_mode=control_mode,
        calib_dir=calib_dir,
        assets_root=assets_root,
    )
    ik = GuardedDiffIK(env)
    executor = SkillExecutor(env, ik)
    gate = QualityGate(gate_spec)
    return {
        "env": env,
        "ik": ik,
        "executor": executor,
        "gate": gate,
        "physics_dr": physics_dr,
        "tapes_dir": tapes_dir,
    }


def _init_pass1_worker(
    station_val: str,
    control_mode_val: str,
    calib_dir_str: str,
    assets_root_str: str | None,
    gate_dict: dict[str, Any],
    physics_dr_dict: dict[str, Any],
    tapes_dir_str: str,
) -> None:
    """Initialize CalibratedDeflashEnv + GuardedDiffIK + SkillExecutor once per worker process."""
    global _PASS1_WORKER_CTX
    _PASS1_WORKER_CTX = _build_worker_context(
        station=StationKind(station_val),
        control_mode=ControlMode(control_mode_val),
        calib_dir=Path(calib_dir_str),
        assets_root=Path(assets_root_str) if assets_root_str is not None else None,
        gate_spec=QualityGateSpec(**gate_dict),
        physics_dr=PhysicsDRSpec(**physics_dr_dict),
        tapes_dir=Path(tapes_dir_str),
    )


def _merge_branch_rollout(
    base_result: Any,
    branch_result: Any,
    branch_spec: EpisodeSpec,
) -> dict[str, Any]:
    """Combine prefix steps with suffix branch steps so every branch tape is self-contained from t=0."""
    branch_steps = _extract_attr_or_key(
        branch_result, ("steps", "telemetry", "step_records", "records"), []
    )
    prefix_steps = _extract_attr_or_key(base_result, ("prefix_steps",))
    if prefix_steps is None:
        prefix_count = _extract_attr_or_key(
            base_result, ("prefix_step_count", "branch_step_index")
        )
        base_steps = _extract_attr_or_key(
            base_result, ("steps", "telemetry", "step_records", "records"), []
        )
        if prefix_count is not None and base_steps:
            prefix_steps = list(base_steps[: int(prefix_count)])
        else:
            prefix_steps = []

    merged_steps = list(branch_steps)
    if prefix_steps and branch_steps:
        t_pref_last = float(
            prefix_steps[-1].get("sim_time", prefix_steps[-1].get("t", 0.0))
        )
        t_br_first = float(
            branch_steps[0].get("sim_time", branch_steps[0].get("t", 0.0))
        )
        # Only prepend prefix when run_from_snapshot returned the post-snapshot suffix.
        if t_br_first > t_pref_last - 1e-6:
            merged_steps = list(prefix_steps) + list(branch_steps)

    init_snap = _extract_attr_or_key(base_result, ("init_snapshot", "init_state"))
    if init_snap is None:
        init_snap = _extract_attr_or_key(branch_result, ("init_snapshot", "init_state"))
    init_qpos = _extract_attr_or_key(base_result, ("init_qpos",))
    if init_qpos is None:
        init_qpos = _extract_attr_or_key(branch_result, ("init_qpos",))
    init_qvel = _extract_attr_or_key(base_result, ("init_qvel",))
    if init_qvel is None:
        init_qvel = _extract_attr_or_key(branch_result, ("init_qvel",))
    init_eq_active = _extract_attr_or_key(base_result, ("init_eq_active",))
    if init_eq_active is None:
        init_eq_active = _extract_attr_or_key(branch_result, ("init_eq_active",))

    metrics = dict(_extract_attr_or_key(branch_result, ("metrics",), {}) or {})
    metrics["branch_index"] = int(branch_spec.branch_index)
    metrics["parent_episode_id"] = int(branch_spec.parent_episode_id)
    return {
        "spec": branch_spec,
        "steps": merged_steps,
        "init_snapshot": init_snap,
        "init_qpos": init_qpos,
        "init_qvel": init_qvel,
        "init_eq_active": init_eq_active,
        "metrics": metrics,
    }


_WRIST_J4_J6_INDICES: tuple[int, ...] = (4, 5, 6, 11, 12, 13)


_CAM_FLASH_EXEMPT_SKILLS: tuple[SkillKind, ...] = CAM_FLASH_EXEMPT_SKILLS


def _compute_safety_envelope_ok(
    tape: CompactPhysicsTape,
    metrics: dict[str, Any],
    gate_spec: QualityGateSpec | QualityGate | None = None,
) -> bool:
    """Evaluate the physical safety envelope against ``gate_spec`` across all 6 contact channels and load/tilt limits."""
    if "safety_envelope_ok" in metrics and not bool(metrics["safety_envelope_ok"]):
        return False

    if isinstance(gate_spec, QualityGate):
        gs = gate_spec.spec
    elif gate_spec is not None:
        gs = gate_spec
    else:
        gs = QualityGateSpec()

    peak_force = float(metrics.get("peak_ext_force_max", 0.0))
    peak_wrist_ext_moment = float(metrics.get("peak_wrist_ext_moment_nm", 0.0))
    if (
        len(tape.sim_time) > 0
        and np.all(np.isfinite(tape.ft_ext_L))
        and np.all(np.isfinite(tape.ft_ext_R))
    ):
        peak_force = max(
            peak_force,
            float(np.max(np.linalg.norm(tape.ft_ext_L[:, :3], axis=1))),
            float(np.max(np.linalg.norm(tape.ft_ext_R[:, :3], axis=1))),
        )
        peak_wrist_ext_moment = max(
            peak_wrist_ext_moment,
            float(np.max(np.linalg.norm(tape.ft_ext_L[:, 3:], axis=1))),
            float(np.max(np.linalg.norm(tape.ft_ext_R[:, 3:], axis=1))),
        )
    peak_brace = float(metrics.get("peak_brace_force", 0.0))
    peak_wrist = max(
        float(metrics.get("peak_wrist_j4_j6_torque_nm", 0.0)),
        float(metrics.get("peak_wrist_torque_nm", 0.0)),
    )
    if len(tape.sim_time) > 0 and np.all(np.isfinite(tape.tau_arm)):
        peak_wrist = max(
            peak_wrist,
            float(np.max(np.abs(tape.tau_arm[:, _WRIST_J4_J6_INDICES]))),
        )
    max_tilt = float(metrics.get("max_tank_tilt_deg", 0.0))

    raw_cam_flash = metrics.get("camera_flash_peak_n", 0.0)
    if isinstance(raw_cam_flash, dict):
        camera_flash_peak_n = max(
            (float(v) for v in raw_cam_flash.values()), default=0.0
        )
    else:
        camera_flash_peak_n = float(raw_cam_flash or 0.0)
    skill: SkillKind | None = None
    if tape.spec_json:
        try:
            skill = tape.spec.skill
        except Exception:
            skill = None
    cam_flash_exempt = skill in CAM_FLASH_EXEMPT_SKILLS if skill is not None else False
    hz_exempt = skill in HARD_ZONE_BRACE_EXEMPT_SKILLS if skill is not None else False
    cam_flash_ok = cam_flash_exempt or (
        camera_flash_peak_n <= gs.max_camera_flash_peak_n
    )
    hz_tot = float(metrics.get("hard_zone_brace_total_fn_n", 0.0) or 0.0)
    hz_ratio = float(metrics.get("hard_zone_brace_fn_ratio", 1.0))
    hard_zone_ok = (
        (not gs.require_hard_zone_brace)
        or hz_exempt
        or hz_tot <= 0.0
        or hz_ratio >= gs.min_hard_zone_brace_fn_ratio
    )
    wrist_cap = (
        gs.max_flash_pull_wrist_torque_nm
        if skill in FLASH_PULL_ALIGN_SKILLS
        else gs.max_wrist_torque_nm
    )
    flash_pull_ok = True
    if skill in FLASH_PULL_ALIGN_SKILLS:
        dur_s = (
            float(tape.sim_time[-1] - tape.sim_time[0])
            if len(tape.sim_time) > 1
            else float(metrics.get("duration_s", metrics.get("sim_time_s", 0.0)))
        )
        dur_cap = (
            gs.max_south_flash_pull_duration_s
            if skill == SkillKind.FLASH_PULL_SOUTH_ALIGN
            else gs.max_flash_pull_duration_s
        )
        dmg_key = (
            "max_norm_seam_damage_neg_y"
            if skill == SkillKind.FLASH_PULL_SOUTH_ALIGN
            else "max_norm_seam_damage_pos_y"
        )
        cam_all_peak = float(metrics.get("camera_all_peak_max_n", camera_flash_peak_n))
        flash_pull_ok = bool(
            int(metrics.get("robot_tank_contacts", 0))
            <= gs.max_flash_pull_robot_tank_contacts
            and cam_all_peak <= gs.max_flash_pull_camera_peak_n
            and float(metrics.get(dmg_key, 0.0)) < gs.max_flash_pull_norm_seam_damage
            and (
                not gs.require_tank_supported_on_table
                or (
                    bool(metrics.get("tank_supported_on_table", True))
                    and int(metrics.get("tank_unsupported_steps", 0)) == 0
                )
            )
            and dur_s <= dur_cap
        )
    elif skill in CHAINED_FLASH_PULL_SKILLS:
        flash_pull_ok = bool(
            int(metrics.get("align_phase_robot_tank_contacts", 0))
            <= gs.max_flash_pull_robot_tank_contacts
            and float(metrics.get("align_phase_camera_all_peak_max_n", 0.0))
            <= gs.max_flash_pull_camera_peak_n
            and (
                not gs.require_tank_supported_on_table
                or (
                    bool(metrics.get("tank_supported_on_table", True))
                    and int(metrics.get("tank_unsupported_steps", 0)) == 0
                )
            )
        )

    return bool(
        peak_force <= gs.max_single_arm_ext_force_n
        and peak_brace <= gs.max_brace_force_n
        and peak_wrist <= wrist_cap
        and peak_wrist_ext_moment <= gs.max_wrist_ext_moment_nm
        and max_tilt <= gs.max_tank_tilt_deg
        and cam_flash_ok
        and hard_zone_ok
        and flash_pull_ok
        and int(metrics.get("robot_table_contacts", 0)) <= gs.max_robot_table_contacts
        and int(metrics.get("robot_conveyor_contacts", 0))
        <= gs.max_robot_conveyor_contacts
        and int(metrics.get("robot_plc_contacts", 0)) <= gs.max_robot_plc_contacts
        and int(metrics.get("robot_self_contacts", 0)) <= gs.max_robot_self_contacts
        and int(metrics.get("metal_tank_contacts", 0)) <= gs.max_metal_tank_contacts
        and int(metrics.get("non_hand_tank_contacts", 0))
        <= gs.max_non_hand_tank_contacts
    )


def _evaluate_and_save_tape(
    ctx: dict[str, Any],
    result: Any,
    spec: EpisodeSpec,
    wall_s: float,
) -> dict[str, Any]:
    env = ctx["env"]
    gate: QualityGate = ctx["gate"]
    tapes_dir: Path = ctx["tapes_dir"]

    tape: CompactPhysicsTape = build_tape_from_rollout(result, env)
    gate_ok, reasons = gate.evaluate(tape)

    metrics = tape.metrics
    safety_ok = _compute_safety_envelope_ok(tape, metrics, gate.spec)
    metrics["safety_envelope_ok"] = bool(safety_ok)
    all_reasons = list(reasons)
    if not safety_ok and "safety_envelope_violated" not in all_reasons:
        all_reasons.append("safety_envelope_violated")
    accepted = bool(gate_ok and safety_ok)
    metrics["gate_ok"] = bool(gate_ok)
    metrics["reject_reasons"] = all_reasons
    tape.metrics_json = json.dumps(_json_safe(metrics), sort_keys=True)

    tape_path_str: str | None = None
    if accepted:
        tape_path = tapes_dir / f"ep_{spec.episode_id:06d}.h5"
        write_tape_h5(tape, tape_path)
        tape_path_str = str(tape_path)

    duration_s = (
        float(tape.sim_time[-1] - tape.sim_time[0]) if len(tape.sim_time) > 1 else 0.0
    )
    return {
        "episode_id": int(spec.episode_id),
        "parent_episode_id": int(spec.parent_episode_id),
        "branch_index": int(spec.branch_index),
        "skill": spec.skill.value,
        "thermal_state": spec.thermal_state,
        "adhesion_level": spec.adhesion_level,
        "recovery_kind": spec.recovery_kind.value,
        "accepted": bool(accepted),
        "reject_reasons": all_reasons,
        "tape_path": tape_path_str,
        "num_steps_50hz": int(tape.num_steps),
        "duration_s": round(duration_s, 4),
        "wall_s": round(wall_s, 4),
        "metrics": metrics,
    }


def _execute_spec_with_ctx(
    ctx: dict[str, Any],
    spec: EpisodeSpec,
    branches_per_prefix: int,
) -> list[dict[str, Any]]:
    executor = ctx["executor"]
    physics_dr: PhysicsDRSpec = ctx["physics_dr"]
    outcomes: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    try:
        base_result = executor.run_episode(
            spec,
            capture_branch_snapshot=(branches_per_prefix > 1),
        )
        wall0 = time.perf_counter() - t0
        outcomes.append(_evaluate_and_save_tape(ctx, base_result, spec, wall0))
    except Exception as exc:
        logger.warning(
            "Episode %d (%s) raised exception during rollout: %s",
            spec.episode_id,
            spec.skill.value,
            exc,
        )
        outcomes.append(
            {
                "episode_id": int(spec.episode_id),
                "parent_episode_id": int(spec.parent_episode_id),
                "branch_index": 0,
                "skill": spec.skill.value,
                "thermal_state": spec.thermal_state,
                "adhesion_level": spec.adhesion_level,
                "recovery_kind": spec.recovery_kind.value,
                "accepted": False,
                "reject_reasons": [f"rollout_exception:{type(exc).__name__}"],
                "tape_path": None,
                "num_steps_50hz": 0,
                "duration_s": 0.0,
                "wall_s": round(time.perf_counter() - t0, 4),
                "metrics": {"error": str(exc)},
            }
        )
        return outcomes

    if branches_per_prefix > 1:
        snap = _extract_attr_or_key(
            base_result, ("branch_snapshot", "prefix_snapshot", "snapshot")
        )
        if snap is not None and hasattr(executor, "run_from_snapshot"):
            branch_specs = make_branch_specs(
                spec,
                branches_per_prefix,
                dr=physics_dr,
                start_episode_id=spec.episode_id,
            )
            for b_spec in branch_specs[1:]:
                tb = time.perf_counter()
                try:
                    b_raw = executor.run_from_snapshot(b_spec, snap)
                    merged = _merge_branch_rollout(base_result, b_raw, b_spec)
                    wall_b = time.perf_counter() - tb
                    outcomes.append(
                        _evaluate_and_save_tape(ctx, merged, b_spec, wall_b)
                    )
                except Exception as exc:
                    logger.warning(
                        "Branch episode %d (parent=%d, b=%d) failed: %s",
                        b_spec.episode_id,
                        b_spec.parent_episode_id,
                        b_spec.branch_index,
                        exc,
                    )
                    outcomes.append(
                        {
                            "episode_id": int(b_spec.episode_id),
                            "parent_episode_id": int(b_spec.parent_episode_id),
                            "branch_index": int(b_spec.branch_index),
                            "skill": b_spec.skill.value,
                            "thermal_state": b_spec.thermal_state,
                            "adhesion_level": b_spec.adhesion_level,
                            "recovery_kind": b_spec.recovery_kind.value,
                            "accepted": False,
                            "reject_reasons": [
                                f"branch_exception:{type(exc).__name__}"
                            ],
                            "tape_path": None,
                            "num_steps_50hz": 0,
                            "duration_s": 0.0,
                            "wall_s": round(time.perf_counter() - tb, 4),
                            "metrics": {"error": str(exc)},
                        }
                    )

    return outcomes


def _run_pass1_worker_task(
    spec_dict: dict[str, Any],
    branches_per_prefix: int,
) -> list[dict[str, Any]]:
    """Worker entrypoint executing one parent EpisodeSpec (plus optional post-grasp branches)."""
    if not _PASS1_WORKER_CTX:
        raise RuntimeError("Pass-1 worker context was not initialized")
    spec = EpisodeSpec.from_dict(spec_dict)
    return _execute_spec_with_ctx(_PASS1_WORKER_CTX, spec, branches_per_prefix)


def _cfg_to_serializable_dict(cfg: BatchGenConfig) -> dict[str, Any]:
    raw = asdict(cfg)
    raw["out_dir"] = str(cfg.out_dir)
    raw["calib_dir"] = str(cfg.calib_dir)
    raw["assets_root"] = str(cfg.assets_root) if cfg.assets_root is not None else None
    raw["station"] = cfg.station.value
    raw["control_mode"] = cfg.control_mode.value
    raw["skills"] = [s.value for s in cfg.skills]
    return raw


def run_stage1_batch(
    cfg: BatchGenConfig,
    *,
    dagger_seeds_path: Path | None = None,
    reachability_fn: ReachabilityFn | None = None,
) -> dict[str, Any]:
    """Run Stage-1 parallel work-stealing physics collection and write ``manifest_pass1.json``."""
    t_start = time.perf_counter()
    out_dir = Path(cfg.out_dir)
    tapes_dir = out_dir / "tapes"
    tapes_dir.mkdir(parents=True, exist_ok=True)

    branches = max(1, int(cfg.branches_per_prefix))
    num_target = int(cfg.num_episodes)
    if num_target <= 0:
        raise ValueError(f"BatchGenConfig.num_episodes must be > 0, got {num_target}")

    dagger_specs = (
        load_dagger_seeds(dagger_seeds_path, cfg=cfg)
        if dagger_seeds_path is not None
        else None
    )

    # Build lightweight local context for < 2 ms pre-filtering (and in-process reuse when workers <= 1).
    local_ctx: dict[str, Any] | None = None
    eff_reachability = reachability_fn
    if eff_reachability is None or cfg.pass1_workers <= 1:
        local_ctx = _build_worker_context(
            station=cfg.station,
            control_mode=cfg.control_mode,
            calib_dir=cfg.calib_dir,
            assets_root=cfg.assets_root,
            gate_spec=cfg.quality_gate,
            physics_dr=cfg.physics_dr,
            tapes_dir=tapes_dir,
        )
        if eff_reachability is None and hasattr(
            local_ctx["ik"], "check_pose_reachability"
        ):
            eff_reachability = local_ctx["ik"].check_pose_reachability

    sampler = FeasibleStratifiedSampler(
        cfg,
        method="sobol",
        reachability_fn=eff_reachability,
        dagger_seeds=dagger_specs,
    )

    max_episode_attempts = max(
        num_target, int(math.ceil(num_target * cfg.max_oversample_factor))
    )
    max_parent_attempts = max(1, int(math.ceil(max_episode_attempts / float(branches))))

    accepted_records: list[dict[str, Any]] = []
    all_outcomes: list[dict[str, Any]] = []
    rejection_hist: Counter[str] = Counter()
    total_sim_time_s = 0.0
    parents_submitted = 0
    sampler_exhausted = False

    def _record_outcomes(outcomes: list[dict[str, Any]]) -> None:
        nonlocal total_sim_time_s
        for rec in outcomes:
            all_outcomes.append(rec)
            total_sim_time_s += float(rec.get("duration_s", 0.0))
            if rec["accepted"]:
                accepted_records.append(rec)
            else:
                reasons = rec.get("reject_reasons") or ["unknown"]
                for r in reasons:
                    rejection_hist[str(r).split(":", 1)[0]] += 1

    if cfg.pass1_workers <= 1:
        assert local_ctx is not None
        while (
            len(accepted_records) < num_target
            and parents_submitted < max_parent_attempts
        ):
            spec = sampler.next_spec(id_stride=branches)
            if spec is None:
                sampler_exhausted = True
                break
            parents_submitted += 1
            outcomes = _execute_spec_with_ctx(local_ctx, spec, branches)
            _record_outcomes(outcomes)
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        initargs = (
            cfg.station.value,
            cfg.control_mode.value,
            str(cfg.calib_dir),
            str(cfg.assets_root) if cfg.assets_root is not None else None,
            asdict(cfg.quality_gate),
            asdict(cfg.physics_dr),
            str(tapes_dir),
        )
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=int(cfg.pass1_workers),
            mp_context=mp_ctx,
            initializer=_init_pass1_worker,
            initargs=initargs,
        ) as pool:
            in_flight: set[concurrent.futures.Future[list[dict[str, Any]]]] = set()

            def _top_up() -> None:
                nonlocal parents_submitted, sampler_exhausted
                remaining_needed = num_target - len(accepted_records)
                if remaining_needed <= 0 or sampler_exhausted:
                    return
                needed_parents = max(
                    1, int(math.ceil(remaining_needed / float(branches)))
                )
                target_in_flight = min(int(cfg.pass1_workers), needed_parents)
                while (
                    len(in_flight) < target_in_flight
                    and parents_submitted < max_parent_attempts
                ):
                    spec = sampler.next_spec(id_stride=branches)
                    if spec is None:
                        sampler_exhausted = True
                        break
                    parents_submitted += 1
                    fut = pool.submit(_run_pass1_worker_task, spec.to_dict(), branches)
                    in_flight.add(fut)

            _top_up()
            while in_flight:
                done, in_flight = concurrent.futures.wait(
                    in_flight,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done:
                    outcomes = fut.result()
                    _record_outcomes(outcomes)
                if len(accepted_records) >= num_target:
                    # Cancel any queued futures that have not yet begun executing.
                    for pending in list(in_flight):
                        if pending.cancel():
                            in_flight.discard(pending)
                else:
                    _top_up()

    # Keep deterministic ordering by episode_id and trim any surplus accepted beyond num_target.
    accepted_records.sort(key=lambda r: int(r["episode_id"]))
    if len(accepted_records) > num_target:
        surplus = accepted_records[num_target:]
        accepted_records = accepted_records[:num_target]
        for extra in surplus:
            p = extra.get("tape_path")
            if p and Path(p).exists():
                try:
                    Path(p).unlink()
                except OSError:
                    pass

    wall_time_s = max(time.perf_counter() - t_start, 1e-6)
    num_accepted = len(accepted_records)
    num_attempted = len(all_outcomes)
    num_rejected = sum(1 for r in all_outcomes if not r["accepted"])
    yield_pct = (100.0 * num_accepted / num_attempted) if num_attempted > 0 else 0.0
    episodes_per_min = (num_accepted / wall_time_s) * 60.0
    sim_x_realtime = total_sim_time_s / wall_time_s

    per_skill_attempted = Counter(r["skill"] for r in all_outcomes)
    per_skill_accepted = Counter(r["skill"] for r in accepted_records)
    per_skill_yield: dict[str, dict[str, Any]] = {}
    for sk_name in sorted(
        set(per_skill_attempted.keys()) | set(per_skill_accepted.keys())
    ):
        att = int(per_skill_attempted.get(sk_name, 0))
        acc = int(per_skill_accepted.get(sk_name, 0))
        per_skill_yield[sk_name] = {
            "accepted": acc,
            "attempted": att,
            "yield_pct": round((100.0 * acc / att) if att > 0 else 0.0, 2),
        }
    telemetry_distributions = {
        key: _summarize_distribution(
            [
                float(r["metrics"][key])
                for r in accepted_records
                if key in r.get("metrics", {}) and r["metrics"][key] is not None
            ]
        )
        for key in (
            "broken_neg_y",
            "broken_pos_y",
            "peak_ext_force_max",
            "peak_brace_force",
            "peak_wrist_torque_nm",
            "max_tank_tilt_deg",
            "clamped_break_ratio",
            "max_norm_seam_damage_pos_y",
            "min_wrist_camera_clearance_mm",
        )
    }
    telemetry_distributions["duration_s"] = _summarize_distribution(
        [float(r["duration_s"]) for r in accepted_records]
    )

    prefilter_stats = sampler.get_stats()
    peak_force_max = float(
        telemetry_distributions["peak_ext_force_max"].get("max", 0.0)
    )
    max_tilt_deg = float(telemetry_distributions["max_tank_tilt_deg"].get("max", 0.0))
    physics_summary = {
        "peak_ext_force_max_n": round(peak_force_max, 4),
        "max_tank_tilt_deg": round(max_tilt_deg, 4),
        "peak_brace_force_max_n": float(
            telemetry_distributions["peak_brace_force"].get("max", 0.0)
        ),
        "peak_wrist_torque_max_nm": float(
            telemetry_distributions["peak_wrist_torque_nm"].get("max", 0.0)
        ),
    }
    manifest = {
        "stage": "pass1",
        "out_dir": str(out_dir),
        "tapes_dir": str(tapes_dir),
        "station": cfg.station.value,
        "control_mode": cfg.control_mode.value,
        "pass1_workers": int(cfg.pass1_workers),
        "branches_per_prefix": branches,
        "num_requested": num_target,
        "num_accepted": num_accepted,
        "accepted_episodes": num_accepted,
        "num_attempted": num_attempted,
        "attempted_episodes": num_attempted,
        "num_rejected": num_rejected,
        "parents_submitted": parents_submitted,
        "yield_pct": round(yield_pct, 2),
        "prefilter_pass_pct": prefilter_stats["prefilter_pass_pct"],
        "prefilter_stats": prefilter_stats,
        "wall_time_s": round(wall_time_s, 3),
        "total_sim_time_s": round(total_sim_time_s, 3),
        "episodes_per_min": round(episodes_per_min, 2),
        "sim_x_realtime": round(sim_x_realtime, 3),
        "rejection_histogram": dict(rejection_hist),
        "per_skill_attempted": dict(per_skill_attempted),
        "per_skill_accepted": dict(per_skill_accepted),
        "per_skill_yield": per_skill_yield,
        "physics_summary": physics_summary,
        "telemetry_distributions": telemetry_distributions,
        "accepted_tapes": [
            str(r["tape_path"]) for r in accepted_records if r.get("tape_path")
        ],
        "episodes": [
            {k: v for k, v in r.items() if k != "metrics"}
            | {
                "broken_neg_y": r["metrics"].get("broken_neg_y", 0),
                "broken_pos_y": r["metrics"].get("broken_pos_y", 0),
                "funnel_in_basin": r["metrics"].get("funnel_in_basin"),
                "peak_ext_force_max": r["metrics"].get("peak_ext_force_max", 0.0),
                "max_tank_tilt_deg": r["metrics"].get("max_tank_tilt_deg", 0.0),
            }
            for r in accepted_records
        ],
    }

    manifest_path = _write_json_atomic(out_dir / "manifest_pass1.json", manifest)
    logger.info(
        "Stage 1 finished: %d/%d accepted (yield=%.1f%%, prefilter=%.1f%%, %.2f ep/min, %.2fx realtime) -> %s",
        num_accepted,
        num_target,
        yield_pct,
        prefilter_stats["prefilter_pass_pct"],
        episodes_per_min,
        sim_x_realtime,
        manifest_path,
    )
    return manifest


def _resolve_tape_paths(
    cfg: BatchGenConfig, tape_paths: list[Path] | None
) -> list[Path]:
    if tape_paths is not None:
        return [Path(p) for p in tape_paths]
    manifest_path = Path(cfg.out_dir) / "manifest_pass1.json"
    if manifest_path.is_file():
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        listed = [Path(p) for p in data.get("accepted_tapes", []) if Path(p).is_file()]
        if listed:
            return listed
    tapes_dir = Path(cfg.out_dir) / "tapes"
    if not tapes_dir.is_dir():
        return []
    return sorted(p for p in tapes_dir.glob("ep_*.h5") if is_valid_tape_h5(p))


def run_stage2_render_export(
    cfg: BatchGenConfig,
    tape_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Run Stage-2 parallel rendering and O(1)-RAM streaming LeRobot v2.1 export."""
    from .render_export import run_parallel_render_and_export

    resolved = _resolve_tape_paths(cfg, tape_paths)
    if not resolved:
        logger.warning(
            "Stage 2 skipped: no valid Pass-1 tapes found in %s", cfg.out_dir
        )
        return {"skipped": True, "reason": "no_tapes", "num_tapes": 0}
    return run_parallel_render_and_export(cfg, resolved)


def run_replay_audit(
    cfg: BatchGenConfig,
    tape_paths: list[Path],
    *,
    fraction: float | None = None,
) -> dict[str, Any]:
    """Audit a deterministic subset of Pass-1 tapes via open-loop dual-arm physics replay."""
    frac = cfg.verify_replay_fraction if fraction is None else float(fraction)
    if not tape_paths or frac <= 0.0:
        return {
            "num_audited": 0,
            "num_passed": 0,
            "pass_rate": 1.0,
            "max_tcp_rmse_mm": 0.0,
            "results": [],
        }

    from .env_adapter import CalibratedDeflashEnv

    n_audit = min(len(tape_paths), max(1, int(math.ceil(len(tape_paths) * frac))))
    rng = np.random.default_rng(cfg.base_seed + 4242)
    chosen_idx = sorted(
        int(i) for i in rng.choice(len(tape_paths), size=n_audit, replace=False)
    )
    chosen_paths = [Path(tape_paths[i]) for i in chosen_idx]

    env = CalibratedDeflashEnv(
        station=cfg.station,
        control_mode=cfg.control_mode,
        calib_dir=cfg.calib_dir,
        assets_root=cfg.assets_root,
    )
    try:
        verifier = TapeReplayVerifier(
            env, max_rmse_mm=cfg.quality_gate.max_replay_tcp_rmse_mm
        )

        results: list[dict[str, Any]] = []
        for p in chosen_paths:
            tape = read_tape_h5(p)
            rep = verifier.verify(tape)
            rep["tape_path"] = str(p)
            results.append(rep)
    finally:
        env.close()

    num_passed = sum(1 for r in results if r["passed"])
    max_rmse = max((float(r["max_tcp_rmse_mm"]) for r in results), default=0.0)
    return {
        "num_audited": len(results),
        "num_passed": num_passed,
        "pass_rate": round(num_passed / max(len(results), 1), 4),
        "max_tcp_rmse_mm": round(max_rmse, 4),
        "results": results,
    }


def run_full_batch(
    cfg: BatchGenConfig,
    *,
    dagger_seeds_path: Path | None = None,
    reachability_fn: ReachabilityFn | None = None,
    block_export_on_replay_fail: bool = True,
) -> dict[str, Any]:
    """Run Stage-1 physics batch -> optional replay audit -> Stage-2 render/export -> report."""
    t_start = time.perf_counter()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage1 = run_stage1_batch(
        cfg,
        dagger_seeds_path=dagger_seeds_path,
        reachability_fn=reachability_fn,
    )
    accepted_paths = [Path(p) for p in stage1.get("accepted_tapes", [])]

    replay_audit = run_replay_audit(cfg, accepted_paths)
    replay_num_audited = int(replay_audit.get("num_audited", 0))
    replay_num_passed = int(replay_audit.get("num_passed", 0))
    replay_num_failed = replay_num_audited - replay_num_passed
    should_block = bool(
        getattr(cfg, "block_export_on_replay_fail", block_export_on_replay_fail)
        and block_export_on_replay_fail
    )
    if should_block and replay_num_failed > 0:
        failed_tapes = [
            str(r.get("tape_path", ""))
            for r in replay_audit.get("results", [])
            if not r.get("passed", False)
        ]
        logger.error(
            "Stage 2 export aborted: replay audit failed on %d/%d tapes "
            "(max_tcp_rmse_mm=%.4f, failed_tapes=%s)",
            replay_num_failed,
            replay_num_audited,
            float(replay_audit.get("max_tcp_rmse_mm", 0.0)),
            failed_tapes,
        )
        stage2: dict[str, Any] = {
            "skipped": True,
            "blocked": True,
            "reason": "replay_audit_failed",
            "num_tapes": len(accepted_paths),
            "replay_num_audited": replay_num_audited,
            "replay_num_failed": replay_num_failed,
            "failed_tapes": failed_tapes,
        }
    else:
        stage2 = run_stage2_render_export(cfg, accepted_paths)

    total_wall_s = time.perf_counter() - t_start
    report = {
        "config": _cfg_to_serializable_dict(cfg),
        "pass1": stage1,
        "stage1": stage1,
        "replay_audit": replay_audit,
        "pass2": stage2,
        "stage2": stage2,
        "total_wall_time_s": round(total_wall_s, 3),
    }
    report_path = _write_json_atomic(out_dir / "batch_report.json", report)
    logger.info("Full batch completed in %.2fs -> %s", total_wall_s, report_path)
    return report
