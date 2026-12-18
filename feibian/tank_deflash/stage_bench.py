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
"""Stage-level MuJoCo + TankDeflashTask checkpointing and diagnostic probe.

Allows saving/restoring exact simulation state at stage boundaries (~2 ms) so
downstream stages (Stage 1c, Phase 3) can be iterated in 4-7 s instead of
re-simulating 30-55 s from t=0, while recording exact timestamps and contact
geom pairs for any force or collision spike.
"""

from __future__ import annotations

import copy
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

_SKIP_ATTRS = frozenset(
    {
        "model",
        "mit",
        "_ff_scratch",
        "substep_observer",
        "data",
        "_ik_data",
        "_classic_renderers",
        "_filament_renderers",
        "_tank_surface_tree",
        "rng",
    }
)

_STATE_SPEC = int(mujoco.mjtState.mjSTATE_FULLPHYSICS) | int(
    mujoco.mjtState.mjSTATE_CTRL
) | int(mujoco.mjtState.mjSTATE_QFRC_APPLIED) | int(
    mujoco.mjtState.mjSTATE_XFRC_APPLIED
)


def capture_task_state(task: Any, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Capture a bit-exact snapshot of MuJoCo physics and TankDeflashTask state."""
    m = task.model
    d = task.data
    state_buf = np.empty(mujoco.mj_stateSize(m, _STATE_SPEC), dtype=np.float64)
    mujoco.mj_getState(m, d, state_buf, _STATE_SPEC)

    attrs: dict[str, Any] = {}
    for k, v in task.__dict__.items():
        if k in _SKIP_ATTRS or callable(v):
            continue
        attrs[k] = copy.deepcopy(v)

    return {
        "mit": task.mit.save() if task.mit else None,
        "mj_state": state_buf,
        "eq_active": d.eq_active.copy(),
        "qacc_warmstart": d.qacc_warmstart.copy(),
        "model_flex_stiffness": m.flex_stiffness.copy(),
        "model_flex_bending": m.flex_bending.copy(),
        "model_flex_conaffinity": m.flex_conaffinity.copy(),
        "model_geom_friction": m.geom_friction.copy(),
        "rng_state": copy.deepcopy(task.rng.bit_generator.state),
        "attrs": attrs,
        "extra": copy.deepcopy(extra or {}),
    }


def restore_task_state(task: Any, snap: dict[str, Any]) -> dict[str, Any]:
    """Restore a snapshot captured by capture_task_state into task in place."""
    m = task.model
    d = task.data

    if task.mit:
        task.mit.load(snap["mit"])
    m.flex_stiffness[:] = snap["model_flex_stiffness"]
    m.flex_bending[:] = snap["model_flex_bending"]
    m.flex_conaffinity[:] = snap["model_flex_conaffinity"]
    m.geom_friction[:] = snap["model_geom_friction"]

    for k, v in snap["attrs"].items():
        setattr(task, k, copy.deepcopy(v))
    task.rng.bit_generator.state = copy.deepcopy(snap["rng_state"])

    d.eq_active[:] = snap["eq_active"]
    mujoco.mj_setState(m, d, snap["mj_state"], _STATE_SPEC)
    d.qacc_warmstart[:] = snap["qacc_warmstart"]
    mujoco.mj_forward(m, d)
    return copy.deepcopy(snap.get("extra", {}))


def save_checkpoint(
    task: Any, path: str | Path, extra: dict[str, Any] | None = None
) -> Path:
    """Persist a task snapshot to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    snap = capture_task_state(task, extra=extra)
    with out.open("wb") as f:
        pickle.dump(snap, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def load_checkpoint(task: Any, path: str | Path) -> dict[str, Any]:
    """Load a persisted task snapshot from disk and restore it into task."""
    with Path(path).open("rb") as f:
        snap = pickle.load(f)
    return restore_task_state(task, snap)


def _active_robot_contacts(task: Any, min_fn: float = 2.0) -> list[str]:
    """Return human-readable active robot contact pairs above min_fn."""
    m = task.model
    d = task.data
    f6 = np.zeros(6, dtype=np.float64)
    hits: list[str] = []
    for ci in range(int(d.ncon)):
        c = d.contact[ci]
        g1 = (
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1))
            if int(c.geom1) >= 0
            else f"flex{int(c.flex[0])}"
        )
        g2 = (
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2))
            if int(c.geom2) >= 0
            else f"flex{int(c.flex[1])}"
        )
        s = f"{g1}<->{g2}"
        if any(tok in s for tok in ("left_", "right_", "L_", "R_", "torso", "base")):
            mujoco.mj_contactForce(m, d, ci, f6)
            if abs(float(f6[0])) >= min_fn:
                hits.append(f"{s}({float(f6[0]):.1f}N)")
    return hits[:6]


class UnsafeStage(RuntimeError):
    """Raised after the first unsafe control interval of a guarded rollout."""


class StageProbe:
    """Wrap task.step to record peak force/collision events with timestamps and culprits."""

    def __init__(self, task: Any, *, stop_on_failure: bool = False) -> None:
        self.stop_on_failure = stop_on_failure
        self.checkpoint = None
        self.onset = None
        self._event_cursor = len(task.stage_events)
        self._last_checkpoint = -1.0
        self._had_step = "step" in task.__dict__
        self.task = task
        self._orig_step = task.step
        self.events: list[dict[str, Any]] = []
        self._prev: dict[str, float] = {}
        self.t_wall_start = time.perf_counter()
        self.t_sim_start = float(task.data.time)
        self.step_count = 0

    def _snapshot_metrics(self) -> dict[str, float]:
        m = self.task.metrics
        return {
            "arm": float(m.peak_single_arm_force_n),
            "pp": float(m.peak_press_hold_force),
            "Mp": float(m.peak_rail_pitch_moment_nm),
            "metal": float(m.non_pad_metal_tank_contacts),
            "soft_top": float(m.soft_top_hits),
            "table": float(m.robot_table_contacts),
            "conv": float(m.robot_conveyor_contacts),
        }

    def __enter__(self) -> StageProbe:
        self._prev = self._snapshot_metrics()
        self.t_wall_start = time.perf_counter()
        self.t_sim_start = float(self.task.data.time)

        def _wrapped_step(n_substeps: int | None = None) -> Any:
            if self.stop_on_failure and self.onset is None:
                events = self.task.stage_events[self._event_cursor :]
                self._event_cursor += len(events)
                if any(
                    e["stage"] in {"unload", "outside_jaws", "transit_blocked"}
                    for e in events
                ):
                    self.onset = self.task.save_state()
            if (
                self.stop_on_failure
                and self.task.data.time - self._last_checkpoint >= 0.1
            ):
                self.checkpoint = self.task.save_state()
                self._last_checkpoint = self.task.data.time
            res = self._orig_step(n_substeps)
            self.step_count += int(n_substeps or self.task.cfg.control_decim)
            cur = self._snapshot_metrics()
            for key in ("arm", "pp", "Mp", "metal", "soft_top", "table", "conv"):
                thr = 0.5 if key in ("arm", "pp") else (0.15 if key == "Mp" else 0.5)
                if cur[key] > self._prev[key] + thr:
                    self.events.append(
                        {
                            "t": round(float(self.task.data.time), 3),
                            "metric": key,
                            "val": round(cur[key], 2),
                            "contacts": _active_robot_contacts(self.task),
                        }
                    )
                    self._prev[key] = cur[key]
            if self.stop_on_failure and self.task.metrics.first_failures_s:
                raise UnsafeStage(",".join(self.task.metrics.first_failures_s))
            return res

        self.task.step = _wrapped_step
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._had_step:
            self.task.step = self._orig_step
        else:
            del self.task.step

    def summary_str(self, label: str = "stage", side: str = "neg_y") -> str:
        """Format a compact diagnostic summary with peak events."""
        t = self.task
        m = t.metrics
        wall_s = time.perf_counter() - self.t_wall_start
        sim_dt = float(t.data.time) - self.t_sim_start
        rem = [i for i, eq in enumerate(t.seam_eqs[side]) if t.data.eq_active[eq]]
        fc = np.mean(t.flex_vertices_world(side), axis=0)
        brk = int(m.broken_neg_y if side == "neg_y" else m.broken_pos_y)
        tot = int(m.total_neg_y if side == "neg_y" else m.total_pos_y)
        on_conv = bool(
            m.conveyor_deposited_neg_y if side == "neg_y" else m.conveyor_deposited_pos_y
        )
        trav = float(
            m.conveyor_travel_neg_y_m if side == "neg_y" else m.conveyor_travel_pos_y_m
        )
        lines = [
            f"[{label}] wall={wall_s:.2f}s sim={self.t_sim_start:.2f}->{t.data.time:.2f}s (+{sim_dt:.2f}s) "
            f"brk={brk}/{tot} rem={rem[:6]} ear={m.ear_broken_seam}/8 clips={m.clips_broken}/3 "
            f"on_conv={on_conv}(trav={trav:.3f}m) fc={np.round(fc, 3).tolist()} "
            f"col={m.non_pad_metal_tank_contacts}/{m.soft_top_hits}/{m.robot_table_contacts}/{m.robot_conveyor_contacts} "
            f"pp={m.peak_press_hold_force:.1f} arm={m.peak_single_arm_force_n:.1f} Mp={m.peak_rail_pitch_moment_nm:.2f} "
            f"tilt={m.max_tank_tilt_deg:.2f}"
        ]
        # Report the worst peak event for each metric that exceeded a watch level.
        watch = {"arm": 70.0, "pp": 46.0, "Mp": 16.5, "metal": 1.0, "soft_top": 1.0, "table": 1.0, "conv": 1.0}
        by_key: dict[str, dict[str, Any]] = {}
        for ev in self.events:
            k = ev["metric"]
            if ev["val"] >= watch[k]:
                by_key[k] = ev
        for k, ev in by_key.items():
            lines.append(f"  peak {k}={ev['val']} @ t={ev['t']:.3f}s contacts={ev['contacts']}")
        return "\n".join(lines)


def save_failure_diagnostics(
    task: Any, tape: Any, folder: Path, checkpoint: dict | None = None
) -> None:
    """Save a restart point and local views. The post-stop coast stays out of the tape."""
    from PIL import Image

    folder.mkdir(exist_ok=True, parents=True)
    final = task.save_state()
    onset = getattr(task, "diagnostic_onset", None)
    if onset:
        (folder / "first_replan.pkl").write_bytes(pickle.dumps(onset))
    if checkpoint:
        (folder / "before.pkl").write_bytes(pickle.dumps(checkpoint))
    (folder / "failure.pkl").write_bytes(pickle.dumps(final))
    if tape.raw is None or not len(tape.sim_time):
        return
    raw = tape.raw
    np.savetxt(
        folder / "loads.csv",
        np.column_stack(
            (
                raw["time"],
                np.linalg.norm(raw["ft"][:, :, :3], axis=2),
                np.max(np.abs(raw["tau"].reshape(-1, 2, 7)), axis=2),
            )
        ),
        delimiter=",",
        header="time_s,left_n,right_n,left_peak_nm,right_peak_nm",
    )
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation = 0.49, -19
    cam.azimuth = float(np.rad2deg(task.base_yaw())) + 80
    hits = []
    force = np.zeros(6)
    for ci, contact in enumerate(task.data.contact):
        if (
            contact.geom1 not in task.robot_all_geom_ids
            and contact.geom2 not in task.robot_all_geom_ids
        ):
            continue
        mujoco.mj_contactForce(task.model, task.data, ci, force)
        if abs(force[0]) >= 0.5:
            hits.append(
                {
                    "xyz": contact.pos.tolist(),
                    "normal_n": float(abs(force[0])),
                    "geoms": [
                        task.model.geom(g).name if g >= 0 else "flex"
                        for g in (contact.geom1, contact.geom2)
                    ],
                }
            )
    if hits and task.metrics.first_failures_s:
        cam.lookat[:] = max(hits, key=lambda h: h["normal_n"])["xyz"]
    else:
        arm = next((e["arm"] for e in reversed(task.stage_events) if "arm" in e), "R")
        cam.lookat[:] = task.data.site_xpos[task.tcp_site[arm]]
    details = {
        "stop_s": float(task.data.time),
        "reason": tape.meta.reject_reason,
        "contacts": hits,
        "probe": tape.meta.metrics["probe"],
        "versions": tape.meta.metrics["versions"],
    }
    (folder / "contacts.json").write_text(json.dumps(details, indent=2))
    try:

        def snapshot(name: str) -> None:
            Image.fromarray(task.render(cam, width=480, height=360)).save(
                folder / (name + ".png")
            )

        snapshot("failure")
        cam.azimuth -= 160
        snapshot("opposite")
        cam.azimuth += 160
        for arm in "LR":
            task.set_arm(arm, task.data.qpos[task.arm_qadr[arm]])
        task.step(10)
        snapshot("coast_20ms")
        if checkpoint:
            task.load_state(checkpoint)
            snapshot("before")
        if onset:
            task.load_state(onset)
            arm = next(e["arm"] for e in reversed(task.stage_events) if "arm" in e)
            cam.lookat[:] = task.data.site_xpos[task.tcp_site[arm]]
            snapshot("first_replan")
    finally:
        task.load_state(final)


def _run_self_test() -> int:
    """Verify bit-exact checkpoint restore equivalence and snapshot latency."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tank_deflash_task import TankDeflashTask, TaskConfig

    t = TankDeflashTask(
        TaskConfig(
            gripper_mode="lpg300_latest",
            primary_side="both",
            from_chute=True,
            thermal_state="cooled",
        )
    )
    t.reset(seed=2)
    t.step(1250)  # 2.5 s (past chute slide & cooled activation)
    t0 = time.perf_counter()
    snap = capture_task_state(t, extra={"tag": "selftest"})
    t_cap_ms = (time.perf_counter() - t0) * 1000.0

    # Reference rollout: +0.5 s from checkpoint
    t.step(250)
    ref_qpos = t.data.qpos.copy()
    ref_qvel = t.data.qvel.copy()
    ref_arm = float(t.metrics.peak_single_arm_force_n)
    ref_mp = float(t.metrics.peak_rail_pitch_moment_nm)
    ref_eq = t.data.eq_active.copy()

    # Restore and repeat +0.5 s
    t1 = time.perf_counter()
    meta = restore_task_state(t, snap)
    t_res_ms = (time.perf_counter() - t1) * 1000.0
    assert meta == {"tag": "selftest"}, f"Unexpected extra metadata: {meta}"

    with StageProbe(t) as probe:
        t.step(250)

    dq = float(np.max(np.abs(t.data.qpos - ref_qpos)))
    dv = float(np.max(np.abs(t.data.qvel - ref_qvel)))
    da = abs(float(t.metrics.peak_single_arm_force_n) - ref_arm)
    dm = abs(float(t.metrics.peak_rail_pitch_moment_nm) - ref_mp)
    deq = int(np.sum(t.data.eq_active != ref_eq))

    print(
        f"[stage_bench self-test] capture={t_cap_ms:.2f}ms restore={t_res_ms:.2f}ms "
        f"dq={dq:.2e} dv={dv:.2e} darm={da:.2e} dMp={dm:.2e} deq={deq}"
    )
    print(probe.summary_str("selftest"))
    assert dq < 1e-6 and dv < 1e-5 and da < 1e-6 and dm < 1e-6 and deq == 0, (
        f"Checkpoint restore mismatch: dq={dq}, dv={dv}, da={da}, dm={dm}, deq={deq}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_self_test())
