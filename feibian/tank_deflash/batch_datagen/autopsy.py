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

"""Reusable first-violation contact autopsy and paired-CRN DR evaluator.

Run across any set of skills with identical deterministic Sobol seeds to measure
exact pass rates, per-skill rejection histograms, and the FIRST contact/force/tilt
violation ``(step, phase, geom1, geom2, dist_mm, force_N, tilt_deg)`` on every
failing episode.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing as mp
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

if __package__ in (None, ""):
    _pkg_dir = Path(__file__).resolve().parent
    _parent = str(_pkg_dir.parent)
    _repo = str(_pkg_dir.parent.parent.parent)
    for _p in (_repo, _parent):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    __package__ = "batch_datagen"

from .config import (
    CAM_FLASH_EXEMPT_SKILLS,
    CHAINED_FLASH_PULL_SKILLS,
    FLASH_PULL_ALIGN_SKILLS,
    HARD_ZONE_BRACE_EXEMPT_SKILLS,
    BatchGenConfig,
    ControlMode,
    EpisodeSpec,
    QualityGateSpec,
    SkillKind,
    SkillPhase,
    StationKind,
)
from .env_adapter import CalibratedDeflashEnv
from .ik_solver import GuardedDiffIK
from .primitives import SkillExecutor
from .sampler import FeasibleStratifiedSampler
from .tape import build_tape_from_rollout, evaluate_quality_gate

_WORKER_ENV: CalibratedDeflashEnv | None = None
_WORKER_IK: GuardedDiffIK | None = None
_WORKER_EX: SkillExecutor | None = None
_WRIST_J4_J6_INDICES: tuple[int, ...] = (4, 5, 6, 11, 12, 13)
_CAM_FLASH_EXEMPT_SKILLS: tuple[SkillKind, ...] = CAM_FLASH_EXEMPT_SKILLS


def _max_camera_flash_peak(raw: Any) -> tuple[float, str]:
    if isinstance(raw, dict):
        if not raw:
            return 0.0, "-"
        best_k, best_v = max(raw.items(), key=lambda kv: float(kv[1]))
        return float(best_v), str(best_k)
    return float(raw or 0.0), "-"


def _init_worker(station_val: str, control_val: str) -> None:
    global _WORKER_ENV, _WORKER_IK, _WORKER_EX
    _WORKER_ENV = CalibratedDeflashEnv(
        station=StationKind(station_val),
        control_mode=ControlMode(control_val),
    )
    _WORKER_IK = GuardedDiffIK(_WORKER_ENV)
    _WORKER_EX = SkillExecutor(_WORKER_ENV, _WORKER_IK)


def _find_first_violation(
    env: CalibratedDeflashEnv,
    step_idx: int,
    phase: SkillPhase,
    tel: dict[str, Any],
    gate: QualityGateSpec | None = None,
) -> dict[str, Any] | None:
    """Inspect live ``env.data.contact`` and telemetry for the first violation."""
    g = gate if gate is not None else QualityGateSpec()
    m, d, t = env.model, env.data, env.task
    metal_ids = getattr(t, "metal_hand_geom_ids", None) or ()
    nh_ids = getattr(t, "robot_non_hand_geom_ids", None) or ()
    tank_ids = getattr(t, "tank_geom_ids", None) or ()
    table_ids = getattr(t, "table_geom_ids", None) or ()
    conveyor_ids = getattr(t, "conveyor_geom_ids", None) or ()
    plc_ids = getattr(env, "_plc_chute_geom_ids", None) or ()
    robot_ids = getattr(t, "robot_all_geom_ids", None) or ()

    ft_l = np.asarray(tel["ft_ext_L_6"], dtype=np.float64).reshape(6)
    ft_r = np.asarray(tel["ft_ext_R_6"], dtype=np.float64).reshape(6)
    f_max = max(float(np.linalg.norm(ft_l[:3])), float(np.linalg.norm(ft_r[:3])))
    ext_mom_max = max(
        float(np.linalg.norm(ft_l[3:6])), float(np.linalg.norm(ft_r[3:6]))
    )
    tilt = float(env.get_tank_pose_se2()[3])
    phase_name = SkillPhase(int(phase)).name
    time_s = round(float(tel["sim_time"]), 3)

    def _make_viol(
        kind: str,
        geom1: str,
        geom2: str,
        dist_mm: float,
        **extra: Any,
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "kind": kind,
            "step": step_idx,
            "time_s": time_s,
            "phase": phase_name,
            "geom1": geom1,
            "geom2": geom2,
            "dist_mm": round(dist_mm, 2),
            "force_n": round(f_max, 1),
            "tilt_deg": round(tilt, 2),
        }
        rec.update(extra)
        return rec

    def _contact_channel_tripped(attr_name: str, cap: int) -> bool:
        cnt = int(getattr(env, attr_name, 0))
        return cap == 0 or cnt > cap

    cur_spec = getattr(env, "_current_spec", None)
    cur_skill = getattr(cur_spec, "skill", None) if cur_spec is not None else None
    is_flash_pull = cur_skill in FLASH_PULL_ALIGN_SKILLS
    is_chained_fp = cur_skill in CHAINED_FLASH_PULL_SKILLS
    strict_align_now = is_flash_pull or (
        is_chained_fp
        and (
            bool(getattr(env, "_align_phase_active", False))
            or phase == SkillPhase.ALIGN_TANK
        )
    )
    strict_cam_gids = getattr(env, "_strict_camera_gids", None) or {}

    for k in range(int(d.ncon)):
        c = d.contact[k]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 < 0 or g2 < 0 or c.dist > 0.0005:
            continue
        flex = getattr(c, "flex", (-1, -1))
        is_flex = int(flex[0]) >= 0 or int(flex[1]) >= 0
        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g1) or f"g{g1}"
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g2) or f"g{g2}"
        dist_mm = float(c.dist) * 1000.0
        # 0. Strict flash-pull gates: ZERO robot-tank hull contact & ZERO camera contact
        if strict_align_now:
            if (not is_flex) and (
                (g1 in robot_ids and g2 in tank_ids)
                or (g2 in robot_ids and g1 in tank_ids)
            ):
                return _make_viol("robot_tank", n1, n2, dist_mm)
            if g1 in strict_cam_gids or g2 in strict_cam_gids:
                cam_nm = strict_cam_gids.get(g1) or strict_cam_gids.get(g2) or n1
                other_nm = "flash" if is_flex else (n2 if g1 in strict_cam_gids else n1)
                return _make_viol("camera_all", cam_nm, other_nm, dist_mm)
        # 1. Table contact
        if (
            (g1 in table_ids and g2 in robot_ids)
            or (g2 in table_ids and g1 in robot_ids)
        ) and _contact_channel_tripped(
            "_robot_table_contacts", g.max_robot_table_contacts
        ):
            return _make_viol("table", n1, n2, dist_mm)
        # 2. Conveyor contact
        if (
            (g1 in conveyor_ids and g2 in robot_ids)
            or (g2 in conveyor_ids and g1 in robot_ids)
        ) and _contact_channel_tripped(
            "_robot_conveyor_contacts", g.max_robot_conveyor_contacts
        ):
            return _make_viol("conveyor", n1, n2, dist_mm)
        # 3. PLC / chute contact
        if (
            (g1 in plc_ids and g2 in robot_ids) or (g2 in plc_ids and g1 in robot_ids)
        ) and _contact_channel_tripped("_robot_plc_contacts", g.max_robot_plc_contacts):
            return _make_viol("plc", n1, n2, dist_mm)
        # 4. Robot self contact
        if (
            not is_flex
            and g1 in robot_ids
            and g2 in robot_ids
            and _contact_channel_tripped(
                "_robot_self_contacts", g.max_robot_self_contacts
            )
        ):
            return _make_viol("self", n1, n2, dist_mm)
        # 5. Metal hand tank contact
        if (
            (g1 in metal_ids and g2 in tank_ids) or (g2 in metal_ids and g1 in tank_ids)
        ) and _contact_channel_tripped(
            "_metal_tank_contacts", g.max_metal_tank_contacts
        ):
            return _make_viol("metal", n1, n2, dist_mm)
        # 6. Non-hand tank contact
        if (
            (g1 in nh_ids and g2 in tank_ids) or (g2 in nh_ids and g1 in tank_ids)
        ) and _contact_channel_tripped(
            "_non_hand_tank_contacts", g.max_non_hand_tank_contacts
        ):
            return _make_viol("non_hand", n1, n2, dist_mm)

    # Substep-counter fallback for all 6 contact channels when contact occurred mid-substep
    for kind, attr_name, cap in (
        ("table", "_robot_table_contacts", g.max_robot_table_contacts),
        ("conveyor", "_robot_conveyor_contacts", g.max_robot_conveyor_contacts),
        ("plc", "_robot_plc_contacts", g.max_robot_plc_contacts),
        ("self", "_robot_self_contacts", g.max_robot_self_contacts),
        ("metal", "_metal_tank_contacts", g.max_metal_tank_contacts),
        ("non_hand", "_non_hand_tank_contacts", g.max_non_hand_tank_contacts),
    ):
        cnt = int(getattr(env, attr_name, 0))
        if cnt > cap:
            return _make_viol(kind, "-", "-", 0.0, count=cnt)

    if strict_align_now:
        rt_attr = (
            "_robot_tank_contacts"
            if is_flash_pull
            else "_align_phase_robot_tank_contacts"
        )
        rt_cnt = int(getattr(env, rt_attr, 0))
        if rt_cnt > g.max_flash_pull_robot_tank_contacts:
            return _make_viol("robot_tank", "-", "tank", 0.0, count=rt_cnt)
        cam_dict = (
            getattr(env, "_camera_all_peak_n", {})
            if is_flash_pull
            else getattr(env, "_align_phase_camera_all_peak_n", {})
        )
        cam_all_pk, cam_all_nm = _max_camera_flash_peak(cam_dict)
        if cam_all_pk > g.max_flash_pull_camera_peak_n:
            return _make_viol(
                "camera_all",
                cam_all_nm,
                "-",
                0.0,
                camera_all_peak_n=round(cam_all_pk, 3),
            )

    if f_max > g.max_single_arm_ext_force_n:
        return _make_viol("force", "-", "-", 0.0)

    tfn = getattr(t, "_filtered_tank_fn", None) or {}
    brace_f = max(
        float(tfn.get("L", 0.0)),
        float(tfn.get("R", 0.0)),
        float(getattr(env, "_peak_brace_force", 0.0)),
        float(tel.get("brace_force_n", tel.get("peak_brace_force", 0.0))),
    )
    if brace_f > g.max_brace_force_n:
        return _make_viol("brace_force", "-", "-", 0.0, brace_force_n=round(brace_f, 1))

    wrist_tau = max(
        float(getattr(env, "_peak_wrist_j4_j6_torque_nm", 0.0)),
        float(getattr(env, "_peak_wrist_torque_nm", 0.0)),
    )
    tau_arm = tel.get("tau_arm_14")
    if tau_arm is not None:
        tau_arr = np.asarray(tau_arm, dtype=np.float64).reshape(-1)
        if len(tau_arr) >= 14 and np.all(np.isfinite(tau_arr)):
            wrist_tau = max(
                wrist_tau, float(np.max(np.abs(tau_arr[list(_WRIST_J4_J6_INDICES)])))
            )
    wrist_cap = (
        g.max_flash_pull_wrist_torque_nm if is_flash_pull else g.max_wrist_torque_nm
    )
    if wrist_tau > wrist_cap:
        return _make_viol(
            "wrist_torque", "-", "-", 0.0, wrist_torque_nm=round(wrist_tau, 2)
        )

    if ext_mom_max > g.max_wrist_ext_moment_nm:
        return _make_viol(
            "wrist_ext_moment", "-", "-", 0.0, wrist_ext_moment_nm=round(ext_mom_max, 2)
        )

    cam_exempt = cur_skill in CAM_FLASH_EXEMPT_SKILLS
    hz_exempt = cur_skill in HARD_ZONE_BRACE_EXEMPT_SKILLS
    raw_cam_flash = tel.get("camera_flash_peak_n")
    if raw_cam_flash is None:
        raw_cam_flash = getattr(getattr(t, "metrics", None), "camera_flash_peak_n", 0.0)
    cam_flash_peak_n, cam_flash_geom = _max_camera_flash_peak(raw_cam_flash)
    if not cam_exempt and cam_flash_peak_n > g.max_camera_flash_peak_n:
        return _make_viol(
            "camera_flash",
            cam_flash_geom,
            "flash",
            0.0,
            camera_flash_peak_n=round(cam_flash_peak_n, 2),
        )

    if tilt > g.max_tank_tilt_deg:
        return _make_viol("tilt", "-", "-", 0.0)
    if (is_flash_pull or is_chained_fp) and g.require_tank_supported_on_table:
        unsupp = int(getattr(env, "_tank_unsupported_steps", 0))
        if unsupp > 0:
            return _make_viol(
                "tank_unsupported", "tank", "table_top", 0.0, count=unsupp
            )
    if is_flash_pull:
        norm_dmg = float(getattr(env, "_max_norm_seam_damage_pos_y", 0.0))
        if norm_dmg >= g.max_flash_pull_norm_seam_damage:
            return _make_viol(
                "seam_damage",
                "pos_y",
                "tank",
                0.0,
                max_norm_seam_damage_pos_y=round(norm_dmg, 4),
            )
    if g.require_hard_zone_brace and not hz_exempt:
        hz_sum = float(getattr(env, "_hard_zone_brace_fn_sum", 0.0))
        sz_sum = float(getattr(env, "_soft_zone_brace_fn_sum", 0.0))
        hz_tot = hz_sum + sz_sum
        if hz_tot > 100.0 and (hz_sum / hz_tot) < g.min_hard_zone_brace_fn_ratio:
            return _make_viol(
                "soft_zone_brace",
                "gripper",
                "tank_soft_shell",
                0.0,
                hard_zone_brace_fn_ratio=round(hz_sum / hz_tot, 4),
                soft_zone_brace_peak_fn_n=round(
                    float(getattr(env, "_soft_zone_brace_peak_fn_n", 0.0)), 2
                ),
            )
    return None


def _run_one_autopsy(
    spec_dict: dict[str, Any], gate_dict: dict[str, Any]
) -> dict[str, Any]:
    assert _WORKER_ENV is not None and _WORKER_EX is not None
    env = _WORKER_ENV
    ex = _WORKER_EX
    spec = EpisodeSpec.from_dict(spec_dict)
    gate = QualityGateSpec(**gate_dict)

    first_viol: dict[str, Any] | None = None
    step_counter = [0]
    orig_step = env.step_control

    def _wrapped_step(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal first_viol
        tel = orig_step(*args, **kwargs)
        step_counter[0] += 1
        if first_viol is None:
            raw_phase = tel.get("phase_id", kwargs.get("phase", SkillPhase.IDLE))
            try:
                phase_val = SkillPhase(int(raw_phase))
            except (TypeError, ValueError):
                phase_val = SkillPhase.IDLE
            v = _find_first_violation(env, step_counter[0], phase_val, tel, gate=gate)
            if v is not None:
                first_viol = v
        return tel

    t0 = time.perf_counter()
    env.step_control = _wrapped_step  # type: ignore[method-assign]
    try:
        res = ex.run_episode(spec, capture_branch_snapshot=False)
        tape = build_tape_from_rollout(res, env)
        gate_ok, reasons = evaluate_quality_gate(tape, gate)
    except Exception as exc:
        return {
            "episode_id": spec.episode_id,
            "skill": spec.skill.value,
            "thermal": spec.thermal_state,
            "adhesion": spec.adhesion_level,
            "pose": [
                round(spec.tank_x, 3),
                round(spec.tank_y, 3),
                round(math.degrees(spec.tank_yaw_rad), 1),
            ],
            "gate_ok": False,
            "reasons": [f"exception:{type(exc).__name__}:{exc}"],
            "first_violation": first_viol,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        env.step_control = orig_step  # type: ignore[method-assign]

    m = res.metrics
    cam_flash_peak, _ = _max_camera_flash_peak(m.get("camera_flash_peak_n", 0.0))
    wrist_tau_peak = max(
        float(m.get("peak_wrist_j4_j6_torque_nm", 0.0)),
        float(m.get("peak_wrist_torque_nm", 0.0)),
    )
    return {
        "episode_id": spec.episode_id,
        "skill": spec.skill.value,
        "thermal": spec.thermal_state,
        "adhesion": spec.adhesion_level,
        "pose": [
            round(spec.tank_x, 3),
            round(spec.tank_y, 3),
            round(math.degrees(spec.tank_yaw_rad), 1),
        ],
        "mu_t": round(spec.table_friction, 3),
        "gate_ok": bool(gate_ok),
        "reasons": reasons,
        "broken_neg": int(m.get("broken_neg_y", 0)),
        "broken_pos": int(m.get("broken_pos_y", 0)),
        "clmp": round(float(m.get("clamped_break_ratio", 0.0)), 2),
        "in_basin": bool(m.get("funnel_in_basin", False)),
        "F_max": round(float(m.get("peak_ext_force_max", 0.0)), 1),
        "br_max": round(float(m.get("peak_brace_force", 0.0)), 1),
        "wrist_tau": round(wrist_tau_peak, 2),
        "cam_flash": round(cam_flash_peak, 2),
        "cam_all_peak_n": round(float(m.get("camera_all_peak_max_n", 0.0)), 3),
        "min_wcam_mm": m.get("min_wrist_camera_clearance_mm"),
        "max_seam_dmg": round(float(m.get("max_norm_seam_damage_pos_y", 0.0)), 4),
        "robot_tank": int(m.get("robot_tank_contacts", 0)),
        "tank_supp": bool(m.get("tank_supported_on_table", True)),
        "dur_s": round(float(m.get("sim_time_s", 0.0)), 2),
        "tilt": round(float(m.get("max_tank_tilt_deg", 0.0)), 2),
        "tbl": int(m.get("robot_table_contacts", 0)),
        "met": int(m.get("metal_tank_contacts", 0)),
        "nh": int(m.get("non_hand_tank_contacts", 0)),
        "conv": int(m.get("robot_conveyor_contacts", 0)),
        "plc": int(m.get("robot_plc_contacts", 0)),
        "self_c": int(m.get("robot_self_contacts", 0)),
        "hz_ratio": round(float(m.get("hard_zone_brace_fn_ratio", 1.0)), 4),
        "first_violation": first_viol,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def run_autopsy_sweep(
    skills: tuple[SkillKind, ...],
    n_per_skill: int = 16,
    *,
    station: StationKind = StationKind.FRONT_95CM,
    control_mode: ControlMode = ControlMode.MIT_PHASE4,
    base_seed: int = 20261216,
    workers: int = 6,
    out_json: Path | None = None,
    gate: QualityGateSpec | None = None,
) -> dict[str, Any]:
    """Run deterministic CRN autopsy sweep across skills and return structured report."""
    env = CalibratedDeflashEnv(station=station, control_mode=control_mode)
    ik = GuardedDiffIK(env)
    gate_spec = gate if gate is not None else QualityGateSpec()

    specs: list[EpisodeSpec] = []
    prefilter_by_skill: dict[str, dict[str, Any]] = {}
    for sk in skills:
        cfg = BatchGenConfig(
            out_dir=Path("/tmp/autopsy_unused"),
            station=station,
            skills=(sk,),
            control_mode=control_mode,
            num_episodes=n_per_skill,
            base_seed=base_seed,
        )
        sampler = FeasibleStratifiedSampler(
            cfg, reachability_fn=ik.check_pose_reachability
        )
        got: list[EpisodeSpec] = []
        for _ in range(n_per_skill):
            sp = sampler.next_spec()
            if sp is None:
                break
            got.append(sp)
        prefilter_by_skill[sk.value] = sampler.get_stats()
        specs.extend(got)
    env.close()

    t0 = time.perf_counter()
    mp_ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=int(workers),
        mp_context=mp_ctx,
        initializer=_init_worker,
        initargs=(station.value, control_mode.value),
    ) as pool:
        futs = [
            pool.submit(_run_one_autopsy, sp.to_dict(), asdict(gate_spec))
            for sp in specs
        ]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            results.append(rec)
            sys.stderr.write(
                f"  [{idx:2d}/{len(specs)}] {rec['skill']:18s} ep={rec['episode_id']:2d} "
                f"ok={int(rec['gate_ok'])} wall={rec['wall_s']:5.1f}s "
                f"c=({rec.get('tbl', 0)},{rec.get('met', 0)},{rec.get('nh', 0)},"
                f"{rec.get('conv', 0)},{rec.get('plc', 0)},{rec.get('self_c', 0)}) "
                f"reasons={rec['reasons'][:2]}\n"
            )
            sys.stderr.flush()

    results.sort(key=lambda r: (r["skill"], r["episode_id"]))
    wall_s = round(time.perf_counter() - t0, 2)

    summary: dict[str, Any] = {
        "station": station.value,
        "control_mode": control_mode.value,
        "base_seed": base_seed,
        "n_per_skill": n_per_skill,
        "wall_s": wall_s,
        "per_skill": {},
        "episodes": results,
    }
    for sk in skills:
        rows = [r for r in results if r["skill"] == sk.value]
        n_ok = sum(1 for r in rows if r["gate_ok"])
        reason_hist = Counter(
            rsn.split(":")[0] for r in rows if not r["gate_ok"] for rsn in r["reasons"]
        )
        viol_hist = Counter(
            f"{r['first_violation']['kind']}:{r['first_violation']['geom1']}<->{r['first_violation']['geom2']}@{r['first_violation']['phase']}"
            for r in rows
            if not r["gate_ok"] and r.get("first_violation")
        )
        summary["per_skill"][sk.value] = {
            "passed": n_ok,
            "total": len(rows),
            "yield_pct": round(100.0 * n_ok / max(len(rows), 1), 1),
            "prefilter_pct": round(
                prefilter_by_skill[sk.value].get("prefilter_pass_pct", 0.0), 1
            ),
            "reason_hist": dict(reason_hist.most_common(8)),
            "first_viol_top": dict(viol_hist.most_common(6)),
        }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="First-violation contact autopsy sweep.")
    ap.add_argument(
        "--skills",
        type=str,
        default="funnel_south_drop,peel_long_fixed,funnel_west_align,peel_short_west,peel_short_fixed",
    )
    ap.add_argument("--n-per-skill", type=int, default=16)
    ap.add_argument("--station", type=str, default=StationKind.FRONT_95CM.value)
    ap.add_argument("--control-mode", type=str, default=ControlMode.MIT_PHASE4.value)
    ap.add_argument("--base-seed", type=int, default=20261216)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    skills = tuple(SkillKind(s.strip()) for s in args.skills.split(",") if s.strip())
    rep = run_autopsy_sweep(
        skills=skills,
        n_per_skill=args.n_per_skill,
        station=StationKind(args.station),
        control_mode=ControlMode(args.control_mode),
        base_seed=args.base_seed,
        workers=args.workers,
        out_json=args.out_json,
    )
    sys.stdout.write(
        f"Autopsy sweep ({rep['station']}, {rep['control_mode']}, wall={rep['wall_s']}s):\n"
    )
    for sk, info in rep["per_skill"].items():
        sys.stdout.write(
            f"  {sk:20s}: {info['passed']:2d}/{info['total']:2d} ({info['yield_pct']:5.1f}%) "
            f"| prefilter={info['prefilter_pct']:5.1f}% | top_reasons={info['reason_hist']}\n"
        )
        if info["first_viol_top"]:
            sys.stdout.write(f"      first_viol: {info['first_viol_top']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
