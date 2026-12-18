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
"""Replicate real-robot bimanual press-and-peel deflashing from south-40cm init.

Reproduces the human demonstration (``feibian/shucai.mcap``) on the 95 cm
south-facing Real2Sim2Real workstation (``tank_deflash_95cm_front.xml``) using
dual arms only with torso and mobile base strictly fixed:

  - ``neg_y`` (long flash, ``shucai.mcap``): 33/33 seams (8/8 ear) + 3/3 clips
  - ``pos_y`` (short flash): 21/21 seams + 0 mid-sheet tear

Both runs start, operate, and end with torso/head locked at
``data_collect_pose_left`` and enforce same-side bracing: left hand presses the
right tank shoulder while right hand peels the right flash; right hand presses
the left tank shoulder while left hand peels the left flash.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from feibian.tank_deflash.fixed_base_deflash_controller import (
    _READY_Q_L,
    _READY_Q_R,
    BimanualCoupledPress,
    PeelSubstepAudit,
    SkillOutcome,
    _active_seam_indices,
    _admittance_pull_waypoints,
    _all_env_geoms,
    _build_outcome,
    _clear_transit,
    _ear_active_count,
    _execute_planned_clamp,
    _force_target,
    _lock_base_cmd,
    _move_arm_cartesian_safe,
    _move_arm_smooth,
    _reg_gripper_peel,
    _release_sheet,
    _rot_press_pad,
    _rot_with_local_roll,
    measure_bite,
    peel_complete,
    plan_fixed_base_grasp,
)
from feibian.tank_deflash.real2sim.mit_controller import xyaxes_to_quat
from feibian.tank_deflash.safe_motion import SafeMotionController
from feibian.tank_deflash.se2_skill_collector import _build_obstacle_geoms
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, TaskConfig, tool_rot

# Exact 20-DOF data_collect_pose_left (lifter3, waist1, L_arm7, R_arm7, head2).
DATA_COLLECT_POSE_LEFT = np.array(
    [
        -0.002,
        -0.001,
        -0.175,
        0.0,
        2.052,
        -1.390,
        0.543,
        -1.009,
        -2.609,
        -0.420,
        -1.117,
        -2.052,
        -1.390,
        -0.543,
        -1.009,
        2.609,
        0.420,
        -1.117,
        0.001,
        -0.650,
    ],
    dtype=np.float64,
)
READY_Q_L = DATA_COLLECT_POSE_LEFT[4:11].copy()
READY_Q_R = DATA_COLLECT_POSE_LEFT[11:18].copy()

DEFAULT_CALIB_JSON = Path(
    "feibian/tank_deflash/real2sim/calib/real2sim_6214_calibrated.json"
)
DEFAULT_OUT_DIR = Path("feibian/tank_deflash/out/real_action_replay")


@dataclass(frozen=True)
class RealActionSetup:
    """Initial geometry and control parameters for real-action replay."""

    side: Literal["neg_y", "pos_y"] = "neg_y"
    base_se2: tuple[float, float, float] = (0.9000, -1.4097, math.pi / 2.0)
    torso_q: tuple[float, float, float] = (-0.002, -0.001, -0.175)
    waist_yaw: float = 0.0
    head_q: tuple[float, float] = (0.001, -0.650)
    tank_x: float = 0.9000
    table_south_y: float = -0.8200
    thermal_state: str = "warm"
    press_force_lo_n: float = 24.0
    press_force_hi_n: float = 33.0
    press_oppose_shift_m: float = 0.008
    clip_push_mode: Literal["coupled_pad", "push_pop"] = "coupled_pad"
    release_left_side: bool = True
    seed: int = 0


@dataclass
class InitCheck:
    """Measured initial-state placement and static stability metrics."""

    side: str
    base_se2: tuple[float, float, float]
    torso_front_gap_cm: float
    chassis_front_gap_cm: float
    tank_pos: tuple[float, float, float]
    tank_yaw_deg: float
    tank_body_edge_err_mm: float
    flash_overhang_cm: float
    static_robot_contacts: int
    static_tank_drift_mm: float
    static_seam_breaks: int
    ok: bool


class SnapshotRecorder:
    """Records MuJoCo state snapshots during simulation for offline rendering."""

    def __init__(self, task: TankDeflashTask, min_dt_s: float = 1.0 / 30.0) -> None:
        self.task = task
        self.min_dt_s = float(min_dt_s)
        self.last_t = -1e9
        self.times: list[float] = []
        self.qpos: list[np.ndarray] = []
        self.eq_active: list[np.ndarray] = []
        self.labels: list[str] = []
        self.current_label = "init"

    def set_label(self, label: str) -> None:
        self.current_label = label

    def capture(self, force: bool = False) -> None:
        t = float(self.task.data.time)
        if not force and (t - self.last_t) < self.min_dt_s:
            return
        self.last_t = t
        self.times.append(t)
        self.qpos.append(self.task.data.qpos.copy())
        self.eq_active.append(self.task.data.eq_active.copy())
        self.labels.append(self.current_label)


def _body_mesh_y_bounds(
    model: mujoco.MjModel, data: mujoco.MjData, body_name: str
) -> tuple[float, float]:
    ymin, ymax = 1e9, -1e9
    for gid in range(model.ngeom):
        bname = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid])
            or ""
        )
        if bname != body_name or model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = int(model.geom_dataid[gid])
        vadr, vnum = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        verts = model.mesh_vert[vadr : vadr + vnum]
        w = verts @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
        ymin = min(ymin, float(w[:, 1].min()))
        ymax = max(ymax, float(w[:, 1].max()))
    return ymin, ymax


def _lock_head_and_torso(task: TankDeflashTask, setup: RealActionSetup) -> None:
    m, d = task.model, task.data
    q_torso = np.asarray(setup.torso_q, dtype=np.float64)
    d.qpos[task.lifter_qadr] = q_torso
    d.qpos[task.waist_qadr] = float(setup.waist_yaw)
    task.set_torso(q_torso, float(setup.waist_yaw))
    for jname, aname, val in (
        ("head_yaw_joint", "head_yaw_joint_act", setup.head_q[0]),
        ("head_pitch_joint", "head_pitch_joint_act", setup.head_q[1]),
    ):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        if jid >= 0:
            d.qpos[int(m.jnt_qposadr[jid])] = float(val)
        if aid >= 0:
            d.ctrl[aid] = float(val)


def setup_real_action_env(
    setup: RealActionSetup, *, verify_static_s: float = 0.20
) -> tuple[TankDeflashTask, SafeMotionController, InitCheck]:
    """Initialize 95 cm front scene at exact south-40cm pose and verify stability."""
    cfg = TaskConfig(
        gripper_mode="lpg300_95cm_front",
        controller_mode="mit_phase4",
        calibration_path=str(DEFAULT_CALIB_JSON),
        primary_side=setup.side,
        thermal_state=setup.thermal_state,
        torso_work_q=setup.torso_q,
        require_pos_y_no_sheet_tear=(setup.side == "pos_y"),
    )
    task = TankDeflashTask(cfg)
    task.reset(seed=setup.seed, randomize=False, from_chute=False)

    m, d = task.model, task.data
    tank_yaw_deg = 0.0 if setup.side == "neg_y" else 180.0
    yaw = math.radians(tank_yaw_deg)
    quat = np.array(
        [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64
    )
    z_top = float(task.layout["table_height"])
    probe_pos = np.array([setup.tank_x, -0.24, z_top], dtype=np.float64)
    task.set_tank_and_flex_pose(probe_pos, quat)
    mujoco.mj_forward(m, d)
    ymin_probe, _ = _body_mesh_y_bounds(m, d, "tank")
    dy_tank = float(setup.table_south_y) - ymin_probe
    tank_pos = np.array([setup.tank_x, probe_pos[1] + dy_tank, z_top], dtype=np.float64)
    task.set_tank_and_flex_pose(tank_pos, quat)
    task.episode_tank_xy = tank_pos[:2].copy()

    bx, by, bw = setup.base_se2
    d.qpos[task.base_qadr] = [bx, by]
    d.qpos[task.base_yaw_qadr] = bw
    task.set_base_se2(bx, by, bw)
    task.locked_base = setup.base_se2

    _lock_head_and_torso(task, setup)
    d.qpos[task.arm_qadr["L"]] = READY_Q_L
    d.qpos[task.arm_qadr["R"]] = READY_Q_R
    task.set_arm("L", READY_Q_L)
    task.set_arm("R", READY_Q_R)
    for side in ("L", "R"):
        d.qpos[task.finger_qadr[side]] = float(task.finger_open)
        task.set_gripper(side, float(task.finger_open), slam_guard=False)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    if task.mit is not None:
        task.mit.reset()
    task.seam_ref_in_tank = [task._seam_offset_in_tank(eq) for eq in range(m.neq)]
    task.episode_yaw0 = task.tank_yaw()
    task._last_yaw = task.episode_yaw0
    task._unwrapped_yaw_delta = 0.0
    task.metrics.first_failures_s.clear()

    _, torso_ymax = _body_mesh_y_bounds(m, d, "torso_link")
    _, chassis_ymax = _body_mesh_y_bounds(m, d, "base_link")
    tank_ymin, _ = _body_mesh_y_bounds(m, d, "tank")
    f_pts = task.flex_vertices_world(setup.side)
    flash_ymin = float(f_pts[:, 1].min())

    tank_xy0 = d.xpos[task.tank_body][:2].copy()
    seams0 = len(_active_seam_indices(task, setup.side))
    n_steps = max(1, int(round(verify_static_s / (m.opt.timestep * 10))))
    for _ in range(n_steps):
        task.set_base_se2(bx, by, bw)
        task.set_torso(np.asarray(setup.torso_q, dtype=np.float64), setup.waist_yaw)
        task.set_arm("L", READY_Q_L)
        task.set_arm("R", READY_Q_R)
        task.set_gripper("L", float(task.finger_open))
        task.set_gripper("R", float(task.finger_open))
        task.step(10)

    rcon = 0
    for i in range(d.ncon):
        c = d.contact[i]
        b1 = (
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1]) or ""
        )
        b2 = (
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2]) or ""
        )
        if any(
            k in b1 or k in b2
            for k in ("L_", "R_", "torso", "waist", "lifter", "head", "base_")
        ):
            rcon += 1
    drift_mm = float(np.linalg.norm(d.xpos[task.tank_body][:2] - tank_xy0) * 1000.0)
    breaks = seams0 - len(_active_seam_indices(task, setup.side))

    torso_gap_cm = (setup.table_south_y - torso_ymax) * 100.0
    chassis_gap_cm = (setup.table_south_y - chassis_ymax) * 100.0
    edge_err_mm = (tank_ymin - setup.table_south_y) * 1000.0
    overhang_cm = (setup.table_south_y - flash_ymin) * 100.0

    ok = (
        abs(torso_gap_cm - 40.0) < 0.2
        and abs(edge_err_mm) < 0.5
        and rcon == 0
        and drift_mm < 1.5
        and breaks == 0
        and not task.safety_failures()
    )
    check = InitCheck(
        side=setup.side,
        base_se2=setup.base_se2,
        torso_front_gap_cm=round(torso_gap_cm, 2),
        chassis_front_gap_cm=round(chassis_gap_cm, 2),
        tank_pos=tuple(round(float(v), 4) for v in tank_pos),
        tank_yaw_deg=tank_yaw_deg,
        tank_body_edge_err_mm=round(edge_err_mm, 2),
        flash_overhang_cm=round(overhang_cm, 2),
        static_robot_contacts=rcon,
        static_tank_drift_mm=round(drift_mm, 2),
        static_seam_breaks=breaks,
        ok=ok,
    )
    safe = SafeMotionController(task)
    return task, safe, check


class _TorsoLockObserver:
    """Wrap PeelSubstepAudit while tracking commanded and actual torso/waist drift."""

    def __init__(
        self,
        setup: RealActionSetup,
        inner: Callable[[TankDeflashTask], None] | None = None,
    ) -> None:
        self.torso_q0 = np.asarray(setup.torso_q, dtype=np.float64)
        self.waist_q0 = float(setup.waist_yaw)
        self.inner = inner
        self.max_torso_cmd_drift_rad = 0.0
        self.max_waist_cmd_drift_rad = 0.0
        self.max_torso_drift_rad = 0.0
        self.max_waist_drift_rad = 0.0

    def observe(self, task: TankDeflashTask, *args: Any, **kwargs: Any) -> None:
        if task._torso_target_q is not None:
            q3_cmd, w_cmd = task._torso_target_q
            self.max_torso_cmd_drift_rad = max(
                self.max_torso_cmd_drift_rad,
                float(np.max(np.abs(np.asarray(q3_cmd) - self.torso_q0))),
            )
            self.max_waist_cmd_drift_rad = max(
                self.max_waist_cmd_drift_rad,
                abs(float(w_cmd) - self.waist_q0),
            )
        dt = float(np.max(np.abs(task.data.qpos[task.lifter_qadr] - self.torso_q0)))
        dw = abs(float(task.data.qpos[task.waist_qadr]) - self.waist_q0)
        if dt > self.max_torso_drift_rad:
            self.max_torso_drift_rad = dt
        if dw > self.max_waist_drift_rad:
            self.max_waist_drift_rad = dw
        if self.inner is not None:
            self.inner(task, *args, **kwargs)

    def summary(self) -> dict[str, Any]:
        return {
            "stage": "torso_lock_audit",
            "max_torso_cmd_drift_rad": round(self.max_torso_cmd_drift_rad, 6),
            "max_waist_cmd_drift_rad": round(self.max_waist_cmd_drift_rad, 6),
            "max_torso_actual_drift_rad": round(self.max_torso_drift_rad, 5),
            "max_waist_actual_drift_rad": round(self.max_waist_drift_rad, 5),
            "torso_locked_ok": bool(
                self.max_torso_cmd_drift_rad < 1e-6
                and self.max_waist_cmd_drift_rad < 1e-6
            ),
        }


def _unfold_arm_from_ready(
    task: TankDeflashTask,
    safe: SafeMotionController,
    arm: str,
    base_se2: tuple[float, float, float],
    *,
    press_cb: Callable[[], None] | None = None,
    snap_cb: Callable[[], None] | None = None,
) -> np.ndarray:
    """Lift arm smoothly above tank from DATA_COLLECT_POSE_LEFT into high staging."""
    other = "R" if arm == "L" else "L"
    q_other = task.arm_target(other).copy()
    x_hi = 0.46 if arm == "L" else 1.34
    p_hi = np.array([x_hi, -1.05, float(task.z_above_table(0.54))], dtype=np.float64)
    q_cur = task.data.qpos[task.arm_qadr[arm]].copy()
    q_hi, _ = safe.solve_ik_current_se2(
        arm, p_hi, None, q_cur, iters=80, rot_weight=0.0
    )
    _move_arm_smooth(
        task,
        arm,
        q_hi,
        other_arm=other,
        q_other=q_other,
        base_se2=base_se2,
        dm=0.014,
        min_steps=20,
        grip_cmd=float(task.finger_open),
        press_cb=press_cb,
        snap_cb=snap_cb,
    )
    q_mid = _READY_Q_L.copy() if arm == "L" else _READY_Q_R.copy()
    obs = _build_obstacle_geoms(task)
    route = _clear_transit(
        task,
        arm,
        task.data.qpos[task.arm_qadr[arm]].copy(),
        q_mid,
        q_other,
        obs,
        _all_env_geoms(task, obs),
    )
    waypoints = route if route is not None else [q_mid]
    q_last = task.data.qpos[task.arm_qadr[arm]].copy()
    for wp in waypoints:
        q_last = _move_arm_smooth(
            task,
            arm,
            wp,
            other_arm=other,
            q_other=q_other,
            base_se2=base_se2,
            dm=0.014,
            min_steps=20,
            grip_cmd=float(task.finger_open),
            press_cb=press_cb,
            snap_cb=snap_cb,
        )
    return q_last


def _return_arm_to_wide_ready(
    task: TankDeflashTask,
    safe: SafeMotionController,
    arm: str,
    base_se2: tuple[float, float, float],
    *,
    open_gripper: bool = True,
    press_cb: Callable[[], None] | None = None,
    snap_cb: Callable[[], None] | None = None,
) -> np.ndarray:
    """Lift arm clear of tank and table, then return to DATA_COLLECT_POSE_LEFT."""
    other = "R" if arm == "L" else "L"
    q_other = task.arm_target(other).copy()
    p_cur = task.data.site_xpos[task.tcp_site[arm]].copy()
    g_cmd = float(task.finger_open) if open_gripper else None
    if open_gripper:
        safe.ramp_gripper(arm, float(task.finger_open), steps=3, substeps=6)

    if float(p_cur[2]) < float(task.z_above_table(0.42)):
        p_up = np.array(
            [
                float(np.clip(p_cur[0], 0.35, 1.40)),
                float(p_cur[1]),
                float(task.z_above_table(0.46)),
            ],
            dtype=np.float64,
        )
        _move_arm_cartesian_safe(
            task,
            safe,
            arm,
            p_up,
            None,
            other_arm=other,
            q_other=q_other,
            base_se2=base_se2,
            grip_cmd=g_cmd,
            press_cb=press_cb,
            snap_cb=snap_cb,
            min_transit_z_above_table=0.44,
            max_world_x=1.42,
        )

    q_target = READY_Q_L.copy() if arm == "L" else READY_Q_R.copy()
    obs = _build_obstacle_geoms(task)
    route = _clear_transit(
        task,
        arm,
        task.data.qpos[task.arm_qadr[arm]].copy(),
        q_target,
        q_other,
        obs,
        _all_env_geoms(task, obs),
    )
    waypoints = route if route is not None else [q_target]
    q_last = task.data.qpos[task.arm_qadr[arm]].copy()
    for wp in waypoints:
        q_last = _move_arm_smooth(
            task,
            arm,
            wp,
            other_arm=other,
            q_other=q_other,
            base_se2=base_se2,
            dm=0.022,
            min_steps=10,
            grip_cmd=g_cmd,
            press_cb=press_cb,
            snap_cb=snap_cb,
        )
    return q_last


def _peel_along_arc(
    task: TankDeflashTask,
    safe: SafeMotionController,
    arm: str,
    side: str,
    waypoints: list[tuple[np.ndarray, int]],
    q_arm: np.ndarray,
    qg: float,
    *,
    base_se2: tuple[float, float, float],
    press: BimanualCoupledPress,
    oppose_dir_xy: np.ndarray,
    stop_fn: Callable[[], bool] | None = None,
    f_soft: float = 54.0,
    f_cap: float = 68.0,
    dm_fast: float = 0.014,
    tilt_guard_deg: float = 2.2,
    rot_tgt: np.ndarray | None = None,
    rot_weight: float = 0.0,
    snap_cb: Callable[[], None] | None = None,
) -> tuple[np.ndarray, float]:
    """Direct force-capped Cartesian peel with coupled top-press holding."""
    q_cur = q_arm.copy()
    bx, by, bw = base_se2
    task.mark_stage(
        "peel",
        2,
        arm=arm,
        side=side,
        brace=press.arm,
        press_n=float(task._filtered_tank_fn[press.arm]),
    )
    for wp_idx, (wpos, n_steps) in enumerate(waypoints):
        if stop_fn is not None and stop_fn():
            break
        p0 = task.data.site_xpos[task.tcp_site[arm]].copy()
        w_tgt = np.asarray(wpos, dtype=np.float64)
        u = 0.0
        step_du = 1.0 / float(max(n_steps, 1))
        rw_cur = rot_weight if (rot_tgt is not None and wp_idx == 0) else 0.0
        r_cur = rot_tgt if rw_cur > 0.0 else None
        for step_i in range(int(n_steps * 2.2)):
            if stop_fn is not None and stop_fn():
                break
            if task.metrics.first_failures_s:
                return q_cur, qg
            if not task.flash_clamp_detail(arm, side)[0]:
                return q_cur, qg
            f_m = float(np.linalg.norm(task._filtered_wrench[arm][:3]))
            tlt = float(task._wb_tilt_deg_step)
            if tlt > tilt_guard_deg or f_m > f_cap:
                scale = -0.15
                dm = 0.005
            elif f_m > f_soft:
                frac = (f_cap - f_m) / max(f_cap - f_soft, 1.0)
                scale = float(np.clip(0.30 + 0.70 * frac, 0.25, 1.0))
                dm = dm_fast * (0.55 + 0.45 * frac)
            else:
                scale = 1.0
                dm = dm_fast
            u = float(np.clip(u + step_du * scale, 0.0, 1.0))
            p_cmd = p0 + (w_tgt - p0) * u
            q_sol, _ = safe.solve_ik_current_se2(
                arm, p_cmd, r_cur, q_cur, iters=30, rot_weight=rw_cur
            )
            q_cur = q_cur + np.clip(q_sol - q_cur, -dm, dm)
            press.hold_step(oppose_dir_xy=oppose_dir_xy, peel_force_n=f_m)
            qg = max(qg, _reg_gripper_peel(task, arm, side, qg))
            task.set_base_se2(bx, by, bw)
            task.set_arm(arm, q_cur)
            task.set_gripper(arm, qg, slam_guard=False)
            task.step(5)
            qg = max(qg, _reg_gripper_peel(task, arm, side, qg))
            task.set_gripper(arm, qg, slam_guard=False)
            task.step(5)
            if snap_cb is not None and step_i % 3 == 0:
                snap_cb()
            if (
                u >= 0.999
                and float(
                    np.linalg.norm(task.data.site_xpos[task.tcp_site[arm]] - w_tgt)
                )
                < 0.025
            ):
                break
    return q_cur, float(qg)


def _raycast_tank_top_z(
    task: TankDeflashTask, x_tk: float, y_tk: float
) -> float | None:
    """Return local z of tank top surface at (x_tk, y_tk) via downward raycast."""
    R_tk = task.tank_rotmat()
    p_tk = task.data.xpos[task.tank_body]
    p_from = p_tk + R_tk @ np.array([x_tk, y_tk, 0.50], dtype=np.float64)
    vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomid = np.array([-1], dtype=np.int32)
    dist = mujoco.mj_ray(task.model, task.data, p_from, vec, None, 1, -1, geomid)
    if dist > 0.0 and int(geomid[0]) in task.tank_geom_ids:
        p_hit = p_from + dist * vec
        return float((R_tk.T @ (p_hit - p_tk))[2])
    return None


def _engage_same_side_press(
    task: TankDeflashTask,
    safe: SafeMotionController,
    arm: str,
    side: str,
    base_se2: tuple[float, float, float],
    tank_xy_candidates: tuple[tuple[float, float], ...],
    *,
    f_lo: float = 22.0,
    f_hi: float = 34.0,
    oppose_shift_m: float = 0.008,
    wrist_cap_nm: float = 6.5,
    yaw_offset_deg: float = 0.0,
    other_hold_grip: float | None = None,
    snap_cb: Callable[[], None] | None = None,
) -> BimanualCoupledPress | None:
    """Raycast exact tank height at (x_tk, y_tk) and softly engage wrist-capped press."""
    other = "R" if arm == "L" else "L"
    bx, by, bw = base_se2
    sid = task.palm_site[arm]
    rot_p = _rot_press_pad(arm, bw, flash_side="neg_y")
    if abs(yaw_offset_deg) > 1e-6:
        c_y, s_y = (
            math.cos(math.radians(yaw_offset_deg)),
            math.sin(math.radians(yaw_offset_deg)),
        )
        rot_p = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]]) @ rot_p
    # Roll R wrist away from sloped tank shoulder (+14-17 mm metal clearance on both sides).
    if side == "pos_y" and arm == "R":
        rot_p = _rot_with_local_roll(rot_p, -8.0)
    elif side == "neg_y" and arm == "R":
        rot_p = _rot_with_local_roll(rot_p, +10.0)
    kp = task.mit.kp.reshape(2, 7)["LR".index(arm)]
    q_other = task.arm_target(other).copy()
    zone = task.front_edge_press_zones[f"{side}_front_edge"]
    ylo, yhi = zone["allowed_y_band_in_tank"]
    R_tk = task.tank_rotmat().copy()
    p_tk = task.data.xpos[task.tank_body].copy()

    q_rdy_a = _READY_Q_L if arm == "L" else _READY_Q_R
    q_init_a = READY_Q_L if arm == "L" else READY_Q_R
    chosen: tuple[float, float, float, np.ndarray, np.ndarray] | None = None
    for x_tk, y_tk in tank_xy_candidates:
        if not (-0.21 <= x_tk <= 0.19 and ylo <= y_tk <= yhi):
            continue
        z_surf = _raycast_tank_top_z(task, x_tk, y_tk)
        if z_surf is None:
            continue
        p_surf = p_tk + R_tk @ np.array([x_tk, y_tk, z_surf], dtype=np.float64)
        p_pre = p_surf + np.array([0.0, 0.0, 0.115], dtype=np.float64)
        p_hi = p_surf + np.array([0.0, 0.0, 0.28], dtype=np.float64)
        q_cur = task.data.qpos[task.arm_qadr[arm]].copy()
        q_surf, err_s = q_cur.copy(), 1e9
        seeds = (
            (q_init_a, task.ergo_seed[arm], q_cur, q_rdy_a)
            if arm == "R"
            else (q_rdy_a, task.ergo_seed[arm], q_init_a, q_cur)
        )
        for sd in seeds:
            cs, es = safe.solve_ik_current_se2(
                arm,
                p_surf + np.array([0.0, 0.0, 0.004]),
                rot_p,
                sd,
                iters=90,
                rot_weight=0.20,
                site_id=sid,
            )
            if es < err_s:
                q_surf, err_s = cs, es
            if arm == "R" and err_s < 0.010:
                break
        q_pre, err_p = safe.solve_ik_current_se2(
            arm, p_pre, rot_p, q_surf, iters=80, rot_weight=0.20, site_id=sid
        )
        q_hi, _ = safe.solve_ik_current_se2(
            arm, p_hi, rot_p, q_pre, iters=70, rot_weight=0.14, site_id=sid
        )
        if err_s < 0.030 and err_p < 0.035:
            chosen = (x_tk, y_tk, z_surf, q_hi, q_pre)
            break
    if chosen is None:
        return None

    x_tk, y_tk, z_surf, q_hi, q_pre = chosen
    safe.ramp_gripper(arm, 0.0, steps=2, substeps=5)
    # Declare active front press before overhead approach so legal press-zone touches never trip soft_top.
    task.set_active_front_press(arm, side)
    obs = _build_obstacle_geoms(task)
    env_gids = _all_env_geoms(task, obs)
    if arm == "R":
        # Stay high overhead in the READY_Q_R branch (q_r_hi already oriented with rot_p).
        waypoints = [q_hi, q_pre]
    else:
        route = _clear_transit(
            task,
            arm,
            task.data.qpos[task.arm_qadr[arm]].copy(),
            q_hi,
            q_other,
            obs,
            env_gids,
        )
        waypoints = list(route) if route is not None else [q_hi]
        waypoints.append(q_pre)
    for wp in waypoints:
        q_c = task.data.qpos[task.arm_qadr[arm]].copy()
        n_mv = max(16, int(np.ceil(float(np.max(np.abs(wp - q_c))) / 0.014)))
        for km in range(1, n_mv + 1):
            q_d = q_c + (wp - q_c) * (km / float(n_mv))
            q_a = task.data.qpos[task.arm_qadr[arm]]
            q_d[4:] = q_a[4:] + np.clip(q_d[4:] - q_a[4:], -3.4 / kp[4:], 3.4 / kp[4:])
            task.set_base_se2(bx, by, bw)
            task.set_arm(arm, q_d)
            task.set_arm(other, q_other)
            task.set_gripper(arm, 0.0, slam_guard=False)
            if other_hold_grip is not None:
                task.set_gripper(other, other_hold_grip, slam_guard=False)
            task.step(10)
            if snap_cb is not None and km % 3 == 0:
                snap_cb()
            if task.metrics.first_failures_s:
                task.set_active_front_press(None, None)
                return None

    p_desc = task.data.site_xpos[sid].copy()
    if side == "pos_y" and arm == "R":
        p_desc[:2] = p_surf[:2]
    tk_xy0 = task.data.xpos[task.tank_body][:2].copy()
    q_d = task.data.qpos[task.arm_qadr[arm]].copy()
    for kd in range(280):
        fn_now = float(task._filtered_tank_fn[arm])
        if task.metrics.first_failures_s:
            task.set_active_front_press(None, None)
            return None
        if fn_now >= 12.0:
            break
        dz = 0.0020 if fn_now < 0.3 else 0.0007
        p_desc[2] -= dz
        if fn_now > 0.3:
            drift = task.data.xpos[task.tank_body][:2] - tk_xy0
            p_desc[:2] = p_desc[:2] - np.clip(0.20 * drift, -0.0010, 0.0010)
        q_s, _ = safe.solve_ik_current_se2(
            arm, p_desc, rot_p, q_d, iters=30, rot_weight=0.20, site_id=sid
        )
        q_d = q_d + np.clip(q_s - q_d, -0.007, 0.007)
        q_a = task.data.qpos[task.arm_qadr[arm]]
        q_d[4:] = q_a[4:] + np.clip(
            q_d[4:] - q_a[4:], -wrist_cap_nm / kp[4:], wrist_cap_nm / kp[4:]
        )
        task.set_base_se2(bx, by, bw)
        task.set_arm(arm, q_d)
        task.set_arm(other, q_other)
        task.set_gripper(arm, 0.0, slam_guard=False)
        if other_hold_grip is not None:
            task.set_gripper(other, other_hold_grip, slam_guard=False)
        task.step(6 if fn_now > 0.3 else 8)
        if snap_cb is not None and kd % 4 == 0:
            snap_cb()

    if float(task._filtered_tank_fn[arm]) < 5.0 or task.metrics.first_failures_s:
        task.set_active_front_press(None, None)
        return None

    z_pos = np.asarray(zone["pos_in_tank"], dtype=np.float64)
    press = BimanualCoupledPress(
        task,
        safe,
        arm,
        side,
        base_se2,
        loc_off=(float(x_tk - z_pos[0]), float(y_tk - z_pos[1])),
        f_lo=f_lo,
        f_hi=f_hi,
        oppose_shift_m=oppose_shift_m,
    )
    press.rot_p = rot_p
    press.engaged = True
    press.joint_preload = True
    press.q_arm = q_d.copy()
    press.contact_q = task.data.qpos[task.arm_qadr[arm]].copy()
    press.brace_n = float(min(f_lo + 4.0, f_hi - 2.0))
    press.p_h = (
        p_desc.copy()
        if (side == "pos_y" and arm == "R")
        else task.data.site_xpos[sid].copy()
    )
    press.p_tgt = press.p_h.copy()
    press.anchor_local = (
        press.p_h - task.data.xpos[task.tank_body]
    ) @ task.tank_rotmat()
    press.tk_xy0 = task.data.xpos[task.tank_body][:2].copy()
    press.p_anchor_xy = press.p_h[:2].copy()
    return press


def _trim_clamp_overhang(
    task: TankDeflashTask,
    safe: SafeMotionController,
    arm: str,
    side: str,
    col: int,
    base_se2: tuple[float, float, float],
    *,
    press: BimanualCoupledPress | None = None,
    bite_depth: float = 0.044,
    target_fn: float = 205.0,
    snap_cb: Callable[[], None] | None = None,
) -> tuple[dict[str, Any] | None, np.ndarray, float, bool]:
    """Closed-loop live-edge straddle clamp for overhanging drooping flash columns."""
    other = "R" if arm == "L" else "L"
    bx, by, bw = base_se2
    fmeta = task.flex_sides[side]
    nu, nv = int(fmeta["nu"]), int(fmeta["nv"])
    tid = task.tcp_site[arm]
    kp_o = task.mit.kp.reshape(2, 7)["LR".index(other)]

    def _hold_other() -> None:
        if press is not None and press.engaged:
            press.hold_step()
            q_ao = task.data.qpos[task.arm_qadr[other]]
            press.q_arm[4:] = q_ao[4:] + np.clip(
                press.q_arm[4:] - q_ao[4:], -12.0 / kp_o[4:], 12.0 / kp_o[4:]
            )
            task.set_arm(other, press.q_arm)

    vn = task.flex_vertices_world(side).reshape(nv, nu, 3)
    p6 = vn[-1, col].copy()
    p5 = vn[-2, col].copy()
    z_in = p5 - p6
    z_in[2] = max(float(z_in[2]), 0.0)
    z_in /= max(float(np.linalg.norm(z_in)), 1e-6)
    c_lo, c_hi = max(0, col - 1), min(nu - 1, col + 1)
    du = vn[-2, c_hi] - vn[-2, c_lo]
    n_sheet = np.cross(du, z_in)
    if float(n_sheet[2]) < 0.0:
        n_sheet = -n_sheet
    n_norm = float(np.linalg.norm(n_sheet))
    n_sheet = n_sheet / n_norm if n_norm > 1e-6 else np.array([0.0, 0.0, 1.0])
    rot_tgt = tool_rot(z_in, n_sheet)

    p_pre = p6 - z_in * 0.09
    q_cur = task.data.qpos[task.arm_qadr[arm]].copy()
    q_rdy = _READY_Q_R if arm == "R" else _READY_Q_L
    q_pre, err_pre = safe.solve_ik_current_se2(
        arm, p_pre, rot_tgt, q_rdy, iters=120, rot_weight=0.10
    )
    if err_pre > 0.040:
        q_pre, err_pre = safe.solve_ik_current_se2(
            arm, p_pre, rot_tgt, task.ergo_seed[arm], iters=120, rot_weight=0.10
        )
    if err_pre > 0.045:
        return None, q_cur, float(task.finger_open), False

    safe.ramp_gripper(arm, float(task.finger_open), steps=2, substeps=5)
    obs = _build_obstacle_geoms(task)
    env_gids = _all_env_geoms(task, obs)
    route = _clear_transit(
        task,
        arm,
        q_cur,
        q_pre,
        task.data.qpos[task.arm_qadr[other]].copy(),
        obs,
        env_gids,
    )
    waypoints = list(route) if route is not None else [q_pre]
    for wp in waypoints:
        _move_arm_smooth(
            task,
            arm,
            wp,
            other_arm=None if (press is not None and press.engaged) else other,
            q_other=None
            if (press is not None and press.engaged)
            else task.arm_target(other).copy(),
            base_se2=base_se2,
            dm=0.014,
            min_steps=16,
            grip_cmd=float(task.finger_open),
            press_cb=_hold_other if (press is not None and press.engaged) else None,
            snap_cb=snap_cb,
        )
        if task.metrics.first_failures_s:
            return None, task.arm_target(arm).copy(), float(task.finger_open), False

    # Steps 0..1 align vertical jaw center at standoff with damped integral gain (0.75)
    # and low rot_weight (0.08); Steps 2..3 slide straight into the open slot.
    p_cmd = p_pre.copy()
    q_c = task.data.qpos[task.arm_qadr[arm]].copy()
    for k in range(4):
        tcp_now = task.data.site_xpos[tid].copy()
        rmat_now = task.data.site_xmat[tid].reshape(3, 3).copy()
        vn = task.flex_vertices_world(side).reshape(nv, nu, 3)
        p56 = vn[-2:, col].copy()
        proj = (p56 - tcp_now) @ rmat_now
        miss_y = float(np.mean(proj[:, 1]))
        if k < 2:
            p_cmd = p_cmd + rmat_now[:, 1] * (
                0.75 * float(np.clip(miss_y, -0.08, 0.08))
            )
        else:
            if k == 3 and abs(miss_y) < 0.010 and float(proj[1, 2]) < -0.025:
                break
            dz_step = float(np.clip(float(proj[1, 2]) + bite_depth, -0.02, 0.13))
            p_cmd = (
                p_cmd
                + rmat_now[:, 1] * (0.75 * float(np.clip(miss_y, -0.04, 0.04)))
                + rmat_now[:, 2] * dz_step
            )
        # South of table edge (y < -0.87) the flash overhangs in open air; keep floor only over table.
        z_floor = (
            float(task.z_above_table(-0.04))
            if float(p_cmd[1]) < -0.87
            else float(task.z_above_table(0.088))
        )
        p_cmd[2] = max(float(p_cmd[2]), z_floor)
        q_cmd, _ = safe.solve_ik_current_se2(
            arm, p_cmd, rot_tgt, q_c, iters=120, rot_weight=0.08
        )
        _, dtbl_k, _ = safe.min_env_clearance(
            arm,
            q_cmd,
            check_table=True,
            check_conveyor=False,
            check_tank_non_hand=False,
        )
        if dtbl_k < 0.012:
            p_cmd[2] += 0.008
            q_cmd, _ = safe.solve_ik_current_se2(
                arm, p_cmd, rot_tgt, q_c, iters=120, rot_weight=0.08
            )
        _move_arm_smooth(
            task,
            arm,
            q_cmd,
            other_arm=None if (press is not None and press.engaged) else other,
            q_other=None
            if (press is not None and press.engaged)
            else task.arm_target(other).copy(),
            base_se2=base_se2,
            dm=0.010,
            min_steps=16,
            grip_cmd=float(task.finger_open),
            press_cb=_hold_other if (press is not None and press.engaged) else None,
            snap_cb=snap_cb,
        )
        if task.metrics.first_failures_s:
            return None, task.arm_target(arm).copy(), float(task.finger_open), False
        q_c = task.data.qpos[task.arm_qadr[arm]].copy()

    qg, *_ = safe.close_gripper_force_capped(
        arm,
        side,
        target_fn=target_fn,
        max_fn=target_fn + 25.0,
        q_arm=task.arm_target(arm),
        press_cb=_hold_other if (press is not None and press.engaged) else None,
        record_every=3,
    )
    if snap_cb is not None:
        snap_cb()
    cl, fn, _, _ = task.flash_clamp_detail(arm, side)
    bcol, bdep = measure_bite(task, arm, side)
    plan = {
        "col": col,
        "rot_target": rot_tgt,
        "actual_col": float(bcol),
        "actual_depth": float(bdep),
    }
    return (
        plan,
        task.arm_target(arm).copy(),
        float(qg),
        bool(cl and fn >= 45.0 and bdep >= 0.004),
    )


def _front_clip_active(task: TankDeflashTask) -> bool:
    for eq_id, meta in getattr(task, "clip_eq_meta", {}).items():
        nm = str(meta.get("name", ""))
        if "front" in nm and "negx" not in nm and task.data.eq_active[eq_id] > 0.5:
            return True
    return False


def _trim_clamp_short_left(
    task: TankDeflashTask,
    safe: SafeMotionController,
    side: str,
    col_cands: tuple[int, ...],
    base_se2: tuple[float, float, float],
    press: BimanualCoupledPress,
    *,
    snap_cb: Callable[[], None] | None = None,
) -> tuple[dict[str, Any] | None, bool, float]:
    """Closed-loop table-cleared trim clamp for L arm on pos_y Stage 2."""
    plan = None
    for ho in (True,):
        plan = plan_fixed_base_grasp(
            task,
            safe,
            "L",
            side,
            col_cands,
            base_se2,
            press.q_arm,
            bite_depth=0.038,
            handoff=ho,
        )
        if plan is not None:
            break
    if plan is None or task.metrics.first_failures_s:
        return None, False, float(task.finger_open)

    col = int(plan["col"])
    rot_tgt = plan["rot_target"].copy()
    z_in = rot_tgt[:, 2].copy()
    fmeta = task.flex_sides[side]
    tid = task.tcp_site["L"]
    kp_r = task.mit.kp.reshape(2, 7)[1]

    def _safe_press() -> None:
        press.hold_step()
        q_ar = task.data.qpos[task.arm_qadr["R"]]
        press.q_arm[4:] = q_ar[4:] + np.clip(
            press.q_arm[4:] - q_ar[4:], -5.2 / kp_r[4:], 5.2 / kp_r[4:]
        )
        task.set_arm("R", press.q_arm)

    # Transit through high-left midpoint so L clears both table and bracing R arm.
    q_l_mid, _ = safe.solve_ik_current_se2(
        "L",
        np.array([0.46, -0.74, float(task.z_above_table(0.44))]),
        None,
        task.data.qpos[task.arm_qadr["L"]].copy(),
        iters=90,
        rot_weight=0.0,
    )
    for wp_l in (q_l_mid, plan["q_lh"]):
        _move_arm_smooth(
            task,
            "L",
            wp_l,
            other_arm=None,
            q_other=None,
            base_se2=base_se2,
            dm=0.012,
            min_steps=22,
            grip_cmd=float(task.finger_open),
            press_cb=_safe_press,
            snap_cb=snap_cb,
        )
        if task.metrics.first_failures_s:
            return plan, False, float(task.finger_open)

    _move_arm_smooth(
        task,
        "L",
        plan["q_lp"],
        other_arm=None,
        q_other=None,
        base_se2=base_se2,
        dm=0.012,
        min_steps=20,
        grip_cmd=float(task.finger_open),
        press_cb=_safe_press,
        snap_cb=snap_cb,
    )
    if task.metrics.first_failures_s:
        return plan, False, float(task.finger_open)

    vn = task.flex_vertices_world(side).reshape(int(fmeta["nv"]), int(fmeta["nu"]), 3)
    p6 = vn[-1, col].copy()
    z_floor = float(task.z_above_table(0.095))
    p_cmd = p6 + z_in * 0.048
    p_cmd[2] = max(float(p_cmd[2]), z_floor)
    q_cur = task.data.qpos[task.arm_qadr["L"]].copy()

    for k in range(4):
        q_cmd, ik_err = safe.solve_ik_current_se2(
            "L", p_cmd, rot_tgt, q_cur, iters=100, rot_weight=0.25
        )
        if ik_err > 0.020:
            q_cmd2, ik_err2 = safe.solve_ik_current_se2(
                "L", p_cmd, rot_tgt, q_cur, iters=120, rot_weight=0.10
            )
            if ik_err2 < ik_err:
                q_cmd, ik_err = q_cmd2, ik_err2
        if ik_err > 0.035:
            break
        _, dtbl_k, _ = safe.min_env_clearance(
            "L",
            q_cmd,
            check_table=True,
            check_conveyor=False,
            check_tank_non_hand=False,
        )
        if dtbl_k < 0.011:
            p_cmd[2] += 0.005
            q_cmd, ik_err = safe.solve_ik_current_se2(
                "L", p_cmd, rot_tgt, q_cur, iters=100, rot_weight=0.25
            )
        _move_arm_smooth(
            task,
            "L",
            q_cmd,
            other_arm=None,
            q_other=None,
            base_se2=base_se2,
            dm=0.010,
            min_steps=16 if k == 0 else 12,
            grip_cmd=float(task.finger_open),
            press_cb=_safe_press,
            snap_cb=snap_cb,
        )
        for st_i in range(8):
            _safe_press()
            task.step(5)
            _safe_press()
            task.step(5)
            if snap_cb is not None and st_i % 3 == 0:
                snap_cb()
        if task.metrics.first_failures_s:
            return plan, False, float(task.finger_open)
        tcp_now = task.data.site_xpos[tid].copy()
        rmat_now = task.data.site_xmat[tid].reshape(3, 3).copy()
        vn = task.flex_vertices_world(side).reshape(
            int(fmeta["nv"]), int(fmeta["nu"]), 3
        )
        p56 = vn[-2:, col].copy()
        proj = (p56 - tcp_now) @ rmat_now
        miss_y = float(np.mean(proj[:, 1]))
        if abs(miss_y) < 0.012 and float(proj[1, 2]) < 0.018:
            break
        p_des_now = p56[1] + z_in * 0.048 + rmat_now[:, 1] * miss_y
        p_cmd = p_cmd + np.clip(p_des_now - tcp_now, -0.028, 0.028)
        p_cmd[2] = max(float(p_cmd[2]), z_floor)
        q_cur = task.data.qpos[task.arm_qadr["L"]].copy()

    qg, *_ = safe.close_gripper_force_capped(
        "L",
        side,
        target_fn=185.0,
        max_fn=210.0,
        q_arm=task.arm_target("L"),
        press_cb=_safe_press,
        record_every=3,
    )
    if snap_cb is not None:
        snap_cb()
    cl, fn, _, _ = task.flash_clamp_detail("L", side)
    bcol, bdep = measure_bite(task, "L", side)
    plan["actual_col"] = bcol
    plan["actual_depth"] = float(bdep)
    return plan, bool(cl and fn >= 45.0 and bdep >= 0.004), float(qg)


def _clear_left_and_return_ready(
    task: TankDeflashTask,
    safe: SafeMotionController,
    setup: RealActionSetup,
    press_r: BimanualCoupledPress,
    *,
    goal_clear: np.ndarray,
    step_lim: np.ndarray,
    drop_pts: tuple[np.ndarray, ...],
    use_clear_transit: bool,
    r_out_z_off: float,
    l_out_xy: tuple[float, float],
    l_out_z_off: float,
    snap_cb: Callable[[], None] | None = None,
    set_lbl: Callable[[str], None] | None = None,
) -> None:
    """Clear detached flash off tank within 0.45 s, drop on left, and return ready."""
    base_se2 = setup.base_se2
    kp_l = task.mit.kp.reshape(2, 7)[0]
    kp_r = task.mit.kp.reshape(2, 7)[1]

    if set_lbl is not None:
        set_lbl("stage2_L_drop_left")
    # Lift R gently off tank top in parallel with L clearance lift to prevent post-peel press spikes.
    press_r.engaged = False
    p_r_up = task.data.site_xpos[press_r.sid].copy() + np.array([0.0, 0.0, 0.22])
    q_r_lift, _ = safe.solve_ik_current_se2(
        "R",
        p_r_up,
        press_r.rot_p,
        task.data.qpos[task.arm_qadr["R"]].copy(),
        iters=60,
        rot_weight=0.15,
        site_id=press_r.sid,
    )
    q_r_cur = [task.data.qpos[task.arm_qadr["R"]].copy()]

    def _lift_r() -> None:
        q_r_cur[0] = q_r_cur[0] + np.clip(q_r_lift - q_r_cur[0], -0.010, 0.010)
        q_ar = task.data.qpos[task.arm_qadr["R"]]
        q_r_cur[0][4:] = q_ar[4:] + np.clip(
            q_r_cur[0][4:] - q_ar[4:], -3.0 / kp_r[4:], 3.0 / kp_r[4:]
        )
        task.set_arm("R", q_r_cur[0])
        task.set_gripper("R", float(task.finger_open), slam_guard=False)

    goal0, _ = safe.solve_ik_current_se2(
        "L",
        goal_clear,
        None,
        task.data.qpos[task.arm_qadr["L"]].copy(),
        iters=110,
        rot_weight=0.0,
    )
    carry = task.data.qpos[task.arm_qadr["L"]].copy()
    for ks in range(30):
        carry = carry + np.clip(goal0 - carry, -step_lim, step_lim)
        q_al = task.data.qpos[task.arm_qadr["L"]]
        carry[4:] = q_al[4:] + np.clip(
            carry[4:] - q_al[4:], -9.5 / kp_l[4:], 9.5 / kp_l[4:]
        )
        _lift_r()
        _lock_base_cmd(task, base_se2)
        task.set_arm("L", carry)
        task.set_gripper("L", float(task.finger_closed), slam_guard=False)
        task.step(5)
        _lift_r()
        task.step(5)
        if snap_cb is not None and ks % 2 == 0:
            snap_cb()
        if task.metrics.first_failures_s:
            return

    for pt_drop in drop_pts:
        q_dr, _ = safe.solve_ik_current_se2(
            "L",
            pt_drop,
            None,
            task.data.qpos[task.arm_qadr["L"]].copy(),
            iters=90,
            rot_weight=0.0,
        )
        _move_arm_smooth(
            task,
            "L",
            q_dr,
            other_arm=None,
            q_other=None,
            base_se2=base_se2,
            dm=0.016,
            min_steps=16,
            grip_cmd=float(task.finger_closed),
            press_cb=_lift_r,
            snap_cb=snap_cb,
        )
        if task.metrics.first_failures_s:
            return

    if setup.release_left_side:
        for ks in range(20):
            _lift_r()
            task.set_gripper("L", float(task.finger_open), slam_guard=False)
            task.step(10)
            if snap_cb is not None and ks % 2 == 0:
                snap_cb()

    if set_lbl is not None:
        set_lbl("return_ready")
    # _lift_r already lifted R +12 cm vertically off the tank top; clear active-press flag directly.
    task.set_active_front_press(None, None)

    if use_clear_transit:
        obs_pre = _build_obstacle_geoms(task)
        env_pre = _all_env_geoms(task, obs_pre)
        q_r_out, _ = safe.solve_ik_current_se2(
            "R",
            np.array([1.36, -1.14, float(task.z_above_table(r_out_z_off))]),
            None,
            task.ergo_seed["R"],
            iters=90,
            rot_weight=0.0,
        )
        rt_ro = _clear_transit(
            task,
            "R",
            task.data.qpos[task.arm_qadr["R"]].copy(),
            q_r_out,
            task.arm_target("L").copy(),
            obs_pre,
            env_pre,
        )
        for wp_ro in rt_ro if rt_ro is not None else [q_r_out]:
            _move_arm_smooth(
                task,
                "R",
                wp_ro,
                other_arm="L",
                q_other=task.arm_target("L").copy(),
                base_se2=base_se2,
                dm=0.014,
                min_steps=20,
                grip_cmd=float(task.finger_open),
                snap_cb=snap_cb,
            )
        q_l_out, _ = safe.solve_ik_current_se2(
            "L",
            np.array(
                [l_out_xy[0], l_out_xy[1], float(task.z_above_table(l_out_z_off))]
            ),
            None,
            task.ergo_seed["L"],
            iters=90,
            rot_weight=0.0,
        )
        rt_lo = _clear_transit(
            task,
            "L",
            task.data.qpos[task.arm_qadr["L"]].copy(),
            q_l_out,
            task.arm_target("R").copy(),
            obs_pre,
            env_pre,
        )
        for wp_lo in rt_lo if rt_lo is not None else [q_l_out]:
            _move_arm_smooth(
                task,
                "L",
                wp_lo,
                other_arm="R",
                q_other=task.arm_target("R").copy(),
                base_se2=base_se2,
                dm=0.014,
                min_steps=20,
                grip_cmd=float(task.finger_open),
                snap_cb=snap_cb,
            )
    else:
        q_r_out, _ = safe.solve_ik_current_se2(
            "R",
            np.array([1.36, -1.14, float(task.z_above_table(r_out_z_off))]),
            None,
            task.data.qpos[task.arm_qadr["R"]].copy(),
            iters=90,
            rot_weight=0.0,
        )
        _move_arm_smooth(
            task,
            "R",
            q_r_out,
            other_arm="L",
            q_other=task.arm_target("L").copy(),
            base_se2=base_se2,
            dm=0.014,
            min_steps=20,
            grip_cmd=float(task.finger_open),
            snap_cb=snap_cb,
        )
        q_l_out, _ = safe.solve_ik_current_se2(
            "L",
            np.array(
                [l_out_xy[0], l_out_xy[1], float(task.z_above_table(l_out_z_off))]
            ),
            None,
            task.data.qpos[task.arm_qadr["L"]].copy(),
            iters=90,
            rot_weight=0.0,
        )
        _move_arm_smooth(
            task,
            "L",
            q_l_out,
            other_arm="R",
            q_other=task.arm_target("R").copy(),
            base_se2=base_se2,
            dm=0.014,
            min_steps=20,
            grip_cmd=float(task.finger_open),
            snap_cb=snap_cb,
        )

    obs_end = _build_obstacle_geoms(task)
    env_end = _all_env_geoms(task, obs_end)
    for arm_f, q_f in (("R", READY_Q_R), ("L", READY_Q_L)):
        oth_f = "L" if arm_f == "R" else "R"
        rt_f = _clear_transit(
            task,
            arm_f,
            task.data.qpos[task.arm_qadr[arm_f]].copy(),
            q_f,
            task.arm_target(oth_f).copy(),
            obs_end,
            env_end,
        )
        for wp_f in rt_f if rt_f is not None else [q_f]:
            _move_arm_smooth(
                task,
                arm_f,
                wp_f,
                other_arm=oth_f,
                q_other=task.arm_target(oth_f).copy(),
                base_se2=base_se2,
                dm=0.011,
                min_steps=24,
                grip_cmd=float(task.finger_open),
                snap_cb=snap_cb,
            )
    for ks in range(15):
        _lock_base_cmd(task, base_se2)
        task.step(10)
        if snap_cb is not None and ks % 3 == 0:
            snap_cb()


def run_real_long_peel(
    task: TankDeflashTask,
    safe: SafeMotionController,
    setup: RealActionSetup,
    recorder: SnapshotRecorder | None = None,
) -> SkillOutcome:
    """Replicate ``shucai.mcap`` long-flash deflash with fixed torso & same-side press."""
    t0_sim = float(task.data.time)
    t0_wall = time.perf_counter()
    base_se2 = setup.base_se2
    bx, by, bw = base_se2
    task.locked_base = base_se2
    stages: list[dict[str, Any]] = []
    snap_cb = recorder.capture if recorder is not None else None
    prev_obs = task.post_step_observer
    prev_tick = task.action_tick
    inner_obs = prev_obs
    if task.mit is not None and inner_obs is None:
        audit = PeelSubstepAudit(
            "neg_y", task.stage_events, event_start=len(task.stage_events)
        )
        inner_obs = audit.observe
    torso_obs = _TorsoLockObserver(setup, inner_obs)
    task.post_step_observer = torso_obs.observe
    if task.mit is not None and task.action_tick is None:
        task.action_tick = 0

    def set_lbl(lbl: str) -> None:
        if recorder is not None:
            recorder.set_label(lbl)

    def abort(reason: str) -> SkillOutcome:
        stages.append(torso_obs.summary())
        return _build_outcome(
            "real_long_peel", task, t0_sim, t0_wall, base_se2, False, reason, stages
        )

    try:
        if task.safety_failures() or task.metrics.first_failures_s:
            return abort("invalid_start")
        if recorder is not None:
            set_lbl("init_ready")
            recorder.capture(force=True)

        # --- Stage 1 (fixed torso): L presses RIGHT shoulder -> R peels +X ear (Block A) & right apron + front clip (Block B) ---
        set_lbl("stage1_L_press")
        _unfold_arm_from_ready(task, safe, "L", base_se2, snap_cb=snap_cb)
        q_r_hi0, _ = safe.solve_ik_current_se2(
            "R",
            np.array([1.36, -0.96, float(task.z_above_table(0.56))]),
            None,
            task.data.qpos[task.arm_qadr["R"]].copy(),
            iters=80,
            rot_weight=0.0,
        )
        _move_arm_smooth(
            task,
            "R",
            q_r_hi0,
            other_arm="L",
            q_other=task.arm_target("L").copy(),
            base_se2=base_se2,
            dm=0.016,
            min_steps=16,
            grip_cmd=float(task.finger_open),
            snap_cb=snap_cb,
        )

        press_l = _engage_same_side_press(
            task,
            safe,
            "L",
            "neg_y",
            base_se2,
            ((+0.06, -0.32), (+0.05, -0.32), (+0.04, -0.32)),
            f_lo=26.0,
            f_hi=36.0,
            oppose_shift_m=max(0.012, setup.press_oppose_shift_m),
            snap_cb=snap_cb,
        )
        if press_l is None or task.metrics.first_failures_s:
            return abort("press_l_failed")
        pl_w_lock = press_l.q_arm[4:].copy()
        _orig_pl_hold = press_l.hold_step

        def _pl_hold_locked(
            oppose_dir_xy: np.ndarray | None = None, peel_force_n: float = 0.0
        ) -> None:
            _orig_pl_hold(oppose_dir_xy=oppose_dir_xy, peel_force_n=peel_force_n)
            if press_l.engaged:
                press_l.q_arm[4:] = pl_w_lock
                task.set_arm("L", press_l.q_arm)

        press_l.hold_step = _pl_hold_locked  # type: ignore[method-assign]
        for ks in range(12):
            press_l.hold_step()
            task.step(10)
            if snap_cb is not None and ks % 3 == 0:
                snap_cb()
        p_pl_tk = (
            task.data.site_xpos[press_l.sid] - task.data.xpos[task.tank_body]
        ) @ task.tank_rotmat()

        # Record undeformed ear tip (ear[7]) and south-east wing corner before Block A.
        ear0 = task.ear_vertices_world().reshape(-1, int(task.ear_meta["nu"]), 3)
        p_tip0 = 0.5 * (ear0[-3, -2] + ear0[-2, -1]) + np.array([0.008, 0.002, 0.0])
        p_se0 = ear0[-2, 0].copy() + np.array([0.010, -0.005, 0.0])
        R_tk = task.tank_rotmat().copy()
        oppose_r = (R_tk @ np.array([-0.30, +0.95, 0.0]))[:2]
        tid_r = task.tcp_site["R"]

        # Block A: clamp +X ear[7] free tip (camera-up, flatter pitch for >5.5 mm dual-jaw bite) and lift +Z to unzip ear[7..1].
        set_lbl("stage1_R_clamp_ear")
        z_ear = np.array([-0.42, +0.89, -0.16], dtype=np.float64)
        z_ear /= float(np.linalg.norm(z_ear))
        rot_ear = tool_rot(z_ear, np.array([0.0, 0.0, -1.0]))
        ear_seed = np.array([-0.32, -0.14, 1.42, -1.68, 1.57, 0.0, 0.0])
        p_bite_e = p_tip0 + np.array([-0.006, +0.002, -0.025])
        p_pre_e = p_bite_e - z_ear * 0.072
        qb_e, _ = min(
            (
                safe.solve_ik_current_se2(
                    "R", p_bite_e, rot_ear, sd, iters=120, rot_weight=0.10
                )
                for sd in (_READY_Q_R, ear_seed, task.ergo_seed["R"])
            ),
            key=lambda x: x[1],
        )
        qm_e, _ = safe.solve_ik_current_se2(
            "R", p_pre_e, rot_ear, qb_e, iters=100, rot_weight=0.10
        )
        qp_e, _ = safe.solve_ik_current_se2(
            "R", p_pre_e + [0, 0, 0.16], rot_ear, qm_e, iters=80, rot_weight=0.06
        )
        qh_e, _ = safe.solve_ik_current_se2(
            "R", p_pre_e + [0, 0, 0.34], None, qp_e, iters=80, rot_weight=0.0
        )
        for wp_e in (qh_e, qp_e, qm_e, qb_e):
            _move_arm_smooth(
                task,
                "R",
                wp_e,
                other_arm=None,
                q_other=None,
                base_se2=base_se2,
                dm=0.012,
                min_steps=18,
                grip_cmd=float(task.finger_open),
                press_cb=press_l.hold_step,
                snap_cb=snap_cb,
            )
            if task.metrics.first_failures_s:
                return abort("unsafe_long_ear_approach")

        qg_r, *_ = safe.close_gripper_force_capped(
            "R",
            "neg_y",
            target_fn=215.0,
            max_fn=240.0,
            q_arm=task.arm_target("R"),
            press_cb=press_l.hold_step,
            record_every=3,
        )
        for _ in range(18):
            cl_e, fn_e, _, _ = task.flash_clamp_detail("R", "neg_y")
            if fn_e >= 190.0:
                break
            qg_r = min(float(task.finger_closed), qg_r + 0.002)
            press_l.hold_step()
            task.set_gripper("R", qg_r, slam_guard=False)
            task.step(10)
        if (
            not task.flash_clamp_detail("R", "neg_y")[0]
            or task.metrics.first_failures_s
        ):
            return abort("right_ear_bite_unconfirmed")

        set_lbl("stage1_R_peel")
        qg_r = float(task.finger_closed)
        start_e = task.data.site_xpos[tid_r].copy()
        q_r, qg_r = _peel_along_arc(
            task,
            safe,
            "R",
            "neg_y",
            [(start_e + np.array([-0.015, +0.01, +0.20]), 34)],
            task.arm_target("R").copy(),
            qg_r,
            base_se2=base_se2,
            press=press_l,
            oppose_dir_xy=oppose_r,
            stop_fn=lambda: int(task.metrics.ear_broken_seam) >= 7,
            f_soft=54.0,
            f_cap=66.0,
            dm_fast=0.011,
            tilt_guard_deg=2.2,
            snap_cb=snap_cb,
        )
        if task.metrics.first_failures_s:
            return abort("unsafe_long_ear_peel")
        if not _release_sheet(task, safe, "R", "neg_y", press_l):
            return abort("snag_on_ear_release")

        # Block B: clamp right wing corner and sweep SW-UP to finish ear (8/8), right apron, and front clip.
        if (
            _ear_active_count(task) > 0
            or _front_clip_active(task)
            or any(i >= 16 for i in _active_seam_indices(task, "neg_y"))
        ):
            set_lbl("stage1_R_clamp")
            q_r_hi_b, _ = safe.solve_ik_current_se2(
                "R",
                np.array([1.32, -0.94, float(task.z_above_table(0.52))]),
                None,
                task.data.qpos[task.arm_qadr["R"]].copy(),
                iters=80,
                rot_weight=0.0,
            )
            _move_arm_smooth(
                task,
                "R",
                q_r_hi_b,
                other_arm=None,
                q_other=None,
                base_se2=base_se2,
                dm=0.016,
                min_steps=16,
                grip_cmd=float(task.finger_open),
                press_cb=press_l.hold_step,
                snap_cb=snap_cb,
            )
            fmeta_ny = task.flex_sides["neg_y"]
            vn_ny = task.flex_vertices_world("neg_y").reshape(
                int(fmeta_ny["nv"]), int(fmeta_ny["nu"]), 3
            )
            p_se = 0.5 * (vn_ny[-2, 23] + p_se0)
            z_se = np.array([-0.75, +0.65, -0.15], dtype=np.float64)
            z_se /= float(np.linalg.norm(z_se))
            rot_se = tool_rot(z_se, np.array([0.0, 0.0, -1.0]))
            pre_se = p_se - z_se * 0.078
            qb_se, _ = safe.solve_ik_current_se2(
                "R", p_se, rot_se, _READY_Q_R, iters=120, rot_weight=0.14
            )
            qm_se, _ = safe.solve_ik_current_se2(
                "R", pre_se, rot_se, qb_se, iters=100, rot_weight=0.14
            )
            qp_se, _ = safe.solve_ik_current_se2(
                "R", pre_se + [0, 0, 0.16], rot_se, qm_se, iters=80, rot_weight=0.08
            )
            qh_se, _ = safe.solve_ik_current_se2(
                "R", pre_se + [0, 0, 0.34], None, qp_se, iters=80, rot_weight=0.0
            )
            for wp_se in (qh_se, qp_se, qm_se, qb_se):
                _move_arm_smooth(
                    task,
                    "R",
                    wp_se,
                    other_arm=None,
                    q_other=None,
                    base_se2=base_se2,
                    dm=0.012,
                    min_steps=18,
                    grip_cmd=float(task.finger_open),
                    press_cb=press_l.hold_step,
                    snap_cb=snap_cb,
                )
                if task.metrics.first_failures_s:
                    return abort("unsafe_long_right_approach")

            qg_r, *_ = safe.close_gripper_force_capped(
                "R",
                "neg_y",
                target_fn=215.0,
                max_fn=240.0,
                q_arm=task.arm_target("R"),
                press_cb=press_l.hold_step,
                record_every=3,
            )
            if (
                not task.flash_clamp_detail("R", "neg_y")[0]
                or task.metrics.first_failures_s
            ):
                return abort("right_bite_unconfirmed")

            set_lbl("stage1_R_peel")
            qg_r = float(task.finger_closed)
            wp_b = [
                (np.array([1.22, -0.82, float(task.z_above_table(0.32))]), 32),
                (np.array([1.14, -0.88, float(task.z_above_table(0.46))]), 36),
                (np.array([0.98, -0.92, float(task.z_above_table(0.58))]), 38),
                (np.array([0.84, -0.92, float(task.z_above_table(0.68))]), 40),
            ]
            if setup.clip_push_mode == "push_pop":
                # Optional micro-dip before steep upward clip pop for A/B comparison.
                wp_b.insert(
                    0, (np.array([1.14, -0.80, float(task.z_above_table(0.16))]), 14)
                )
            q_r, qg_r = _peel_along_arc(
                task,
                safe,
                "R",
                "neg_y",
                wp_b,
                task.arm_target("R").copy(),
                qg_r,
                base_se2=base_se2,
                press=press_l,
                oppose_dir_xy=oppose_r,
                stop_fn=lambda: (
                    all(i < 16 for i in _active_seam_indices(task, "neg_y"))
                    and _ear_active_count(task) == 0
                    and not _front_clip_active(task)
                ),
                f_soft=54.0,
                f_cap=66.0,
                dm_fast=0.012,
                tilt_guard_deg=2.2,
                snap_cb=snap_cb,
            )
            if task.metrics.first_failures_s:
                return abort("unsafe_long_right")
            set_lbl("stage1_R_release")
            if not _release_sheet(task, safe, "R", "neg_y", press_l):
                return abort("snag_on_release")

        stages.append(
            {
                "stage": "long_stage1_R_peel_L_press_right",
                "press_L_tk": [round(float(v), 3) for v in p_pl_tk],
                "same_side_ok": bool(float(p_pl_tk[0]) > 0.0),
                "broken_neg_y": int(task.metrics.broken_neg_y),
                "clips_broken": int(task.metrics.clips_broken),
                "ear_broken": int(task.metrics.ear_broken_seam),
                "peak_f": round(float(task.metrics.peak_single_arm_force_n), 1),
            }
        )
        if (
            _ear_active_count(task)
            or _front_clip_active(task)
            or any(i >= 16 for i in _active_seam_indices(task, "neg_y"))
        ):
            return abort("long_right_incomplete")

        _return_arm_to_wide_ready(
            task,
            safe,
            "R",
            base_se2,
            open_gripper=True,
            press_cb=press_l.hold_step,
            snap_cb=snap_cb,
        )
        press_l.release_high(snap_cb=snap_cb)
        _return_arm_to_wide_ready(
            task, safe, "L", base_se2, open_gripper=True, snap_cb=snap_cb
        )

        # --- Stage 2 (fixed torso): R presses LEFT tank shoulder -> L peels left half ---
        set_lbl("stage2_R_press")
        obs = _build_obstacle_geoms(task)
        env_gids = _all_env_geoms(task, obs)
        rot_pr = _rot_with_local_roll(
            _rot_press_pad("R", base_se2[2], flash_side="neg_y"), +10.0
        )
        q_r_hi, _ = safe.solve_ik_current_se2(
            "R",
            np.array([1.14, -0.88, float(task.z_above_table(0.56))]),
            rot_pr,
            READY_Q_R,
            iters=90,
            rot_weight=0.14,
            site_id=task.palm_site["R"],
        )
        _move_arm_smooth(
            task,
            "R",
            q_r_hi,
            other_arm="L",
            q_other=task.arm_target("L").copy(),
            base_se2=base_se2,
            dm=0.014,
            min_steps=24,
            grip_cmd=float(task.finger_open),
            snap_cb=snap_cb,
        )
        q_l_hi, _ = safe.solve_ik_current_se2(
            "L",
            np.array([0.48, -0.94, float(task.z_above_table(0.56))]),
            None,
            task.ergo_seed["L"],
            iters=90,
            rot_weight=0.0,
        )
        rt_l0 = _clear_transit(
            task,
            "L",
            task.data.qpos[task.arm_qadr["L"]].copy(),
            q_l_hi,
            task.arm_target("R").copy(),
            obs,
            env_gids,
        )
        for wp in rt_l0 if rt_l0 is not None else [q_l_hi]:
            _move_arm_smooth(
                task,
                "L",
                wp,
                other_arm="R",
                q_other=task.arm_target("R").copy(),
                base_se2=base_se2,
                dm=0.016,
                min_steps=20,
                grip_cmd=float(task.finger_open),
                snap_cb=snap_cb,
            )
        for ks in range(12):
            _lock_base_cmd(task, base_se2)
            task.step(10)
            if snap_cb is not None and ks % 3 == 0:
                snap_cb()

        press_r = _engage_same_side_press(
            task,
            safe,
            "R",
            "neg_y",
            base_se2,
            ((-0.08, -0.30), (-0.06, -0.30), (-0.08, -0.32)),
            f_lo=34.0,
            f_hi=42.0,
            oppose_shift_m=setup.press_oppose_shift_m,
            snap_cb=snap_cb,
        )
        if press_r is None or task.metrics.first_failures_s:
            return abort("press_r_failed")
        kp_r_s2 = task.mit.kp.reshape(2, 7)[1]
        pr_w_lock = press_r.q_arm[4:].copy()
        pr_contact_q0 = press_r.contact_q.copy()
        pr_brace_cmd = [38.0]
        _orig_pr_hold = press_r.hold_step

        def _pr_hold_guarded(
            oppose_dir_xy: np.ndarray | None = None, peel_force_n: float = 0.0
        ) -> None:
            if not press_r.engaged:
                return
            fn_r_now = float(task._filtered_tank_fn["R"])
            wb_r_now = float(task._wb_peak_fn_step)
            if wb_r_now > 54.0 or fn_r_now > press_r.f_hi + 1.0:
                pr_brace_cmd[0] = max(30.0, pr_brace_cmd[0] - 2.0)
            elif fn_r_now < press_r.f_lo:
                pr_brace_cmd[0] = min(
                    80.0, pr_brace_cmd[0] + (3.0 if fn_r_now < 28.0 else 1.5)
                )
            # Keep contact_q anchored at initial contact so R never bleeds force upward or slides south.
            press_r.contact_q = pr_contact_q0.copy()
            press_r.brace_n = pr_brace_cmd[0]
            _orig_pr_hold(oppose_dir_xy=oppose_dir_xy, peel_force_n=peel_force_n)
            press_r.contact_q = pr_contact_q0.copy()
            q_ar = task.data.qpos[task.arm_qadr["R"]]
            press_r.q_arm[4:] = q_ar[4:] + np.clip(
                pr_w_lock - q_ar[4:], -12.5 / kp_r_s2[4:], 12.5 / kp_r_s2[4:]
            )
            task.set_arm("R", press_r.q_arm)

        press_r.hold_step = _pr_hold_guarded  # type: ignore[method-assign]
        for ks in range(18):
            press_r.hold_step()
            task.step(10)
            if snap_cb is not None and ks % 3 == 0:
                snap_cb()
        p_pr_tk = (
            task.data.site_xpos[press_r.sid] - task.data.xpos[task.tank_body]
        ) @ task.tank_rotmat()

        set_lbl("stage2_L_clamp")
        plan_l, q_l, qg_l, ok_l = (
            None,
            task.arm_target("L").copy(),
            float(task.finger_open),
            False,
        )
        for c_try in (12, 13, 11):
            plan_l, q_l, qg_l, ok_l = _trim_clamp_overhang(
                task,
                safe,
                "L",
                "neg_y",
                c_try,
                base_se2,
                press=press_r,
                bite_depth=0.056,
                target_fn=220.0,
                snap_cb=snap_cb,
            )
            if ok_l or task.metrics.first_failures_s:
                break
        if not ok_l or plan_l is None or task.metrics.first_failures_s:
            return abort("left_bite_unconfirmed")

        set_lbl("stage2_L_peel")
        qg_l = float(task.finger_closed)
        for _ in range(8):
            press_r.hold_step()
            task.set_gripper("L", qg_l, slam_guard=False)
            task.step(5)
        R_tk = task.tank_rotmat().copy()
        p_tk = task.data.xpos[task.tank_body].copy()
        wp_l = [
            (p_tk + R_tk @ np.array([-0.30, -0.46, 0.46]), None, 18, 0.014, 140),
            (p_tk + R_tk @ np.array([-0.38, -0.38, 0.56]), None, 18, 0.015, 140),
            (p_tk + R_tk @ np.array([-0.46, -0.28, 0.66]), None, 20, 0.015, 160),
            (p_tk + R_tk @ np.array([-0.52, -0.22, 0.74]), None, 20, 0.015, 160),
        ]
        if setup.clip_push_mode == "push_pop":
            wp_l.insert(
                0,
                (p_tk + R_tk @ np.array([-0.22, -0.48, 0.20]), None, 10, 0.012, 45),
            )
        oppose_l = (R_tk @ np.array([+0.55, +0.83, 0.0]))[:2]

        def _pl_fn(b: int) -> tuple[float, float, float] | None:
            if 14 in _active_seam_indices(task, "neg_y"):
                return (-6.0, -6.0, 46.0)
            return (-6.0, +4.0, 52.0)

        q_l, qg_l = _admittance_pull_waypoints(
            task,
            safe,
            "L",
            "neg_y",
            wp_l,
            q_l,
            qg_l,
            base_se2=base_se2,
            press=press_r,
            oppose_dir_xy=oppose_l,
            stop_fn=lambda: (
                peel_complete(task, "neg_y") or int(task.metrics.clips_broken) >= 3
            ),
            qa_cap=None,
            f_soft=50.0,
            f_cap=66.0,
            v_hi=0.28,
            tilt_guard_deg=2.2,
            preload=_pl_fn,
            wrist_cap=3.5,
            snap_cb=snap_cb,
        )
        if task.metrics.first_failures_s:
            return abort("unsafe_long_left_init")

        if not peel_complete(task, "neg_y"):
            R_tk = task.tank_rotmat().copy()
            p_tk = task.data.xpos[task.tank_body].copy()
            press_r.follow_tail = False
            kp_l = task.mit.kp.reshape(2, 7)[0]
            kp_r = task.mit.kp.reshape(2, 7)[1]
            q_l = task.arm_target("L").copy()
            qg_l = float(task.finger_closed)
            task.mark_stage(
                "peel",
                2,
                arm="L",
                side="neg_y",
                brace="R",
                press_n=float(task._filtered_tank_fn["R"]),
            )

            if 14 in _active_seam_indices(task, "neg_y"):
                p0 = task.data.site_xpos[task.tcp_site["L"]].copy()
                w_tgt = p_tk + R_tk @ np.array([-0.28, -0.54, 0.60])
                u = 0.0
                for k_arc in range(216):
                    if (
                        peel_complete(task, "neg_y")
                        or task.metrics.first_failures_s
                        or (14 not in _active_seam_indices(task, "neg_y"))
                        or not task.flash_clamp_detail("L", "neg_y")[0]
                    ):
                        break
                    f_m = float(np.linalg.norm(task._filtered_wrench["L"][:3]))
                    tlt = float(task._wb_tilt_deg_step)
                    fn_p = float(task._filtered_tank_fn["R"])
                    wb_p = float(task._wb_peak_fn_step)
                    if tlt > 2.00 or fn_p > 39.0 or wb_p > 46.0 or f_m > 65.0:
                        scale = (
                            -0.35
                            if (tlt > 2.25 or fn_p > 42.0 or wb_p > 49.0 or f_m > 69.0)
                            else 0.0
                        )
                        dm = 0.004
                    elif tlt > 1.70 or fn_p < 18.0:
                        scale, dm = 0.0, 0.004
                    elif f_m > 54.0 or fn_p > 35.0 or tlt > 1.35:
                        scale, dm = 0.30, 0.005
                    else:
                        scale, dm = 1.0, 0.010
                    u = float(np.clip(u + scale / 48.0, 0.0, 1.0))
                    q_sol, _ = safe.solve_ik_current_se2(
                        "L", p0 + (w_tgt - p0) * u, None, q_l, iters=30, rot_weight=0.0
                    )
                    q_l = q_l + np.clip(q_sol - q_l, -dm, dm)
                    for _ in range(2):
                        q_act_l = task.data.qpos[task.arm_qadr["L"]]
                        q_l[4:] = q_act_l[4:] + np.clip(
                            q_l[4:] - q_act_l[4:], -7.2 / kp_l[4:], 7.2 / kp_l[4:]
                        )
                        press_r.hold_step(oppose_dir_xy=oppose_l, peel_force_n=f_m)
                        q_act_r = task.data.qpos[task.arm_qadr["R"]]
                        press_r.q_arm[4:] = q_act_r[4:] + np.clip(
                            press_r.q_arm[4:] - q_act_r[4:],
                            -12.5 / kp_r[4:],
                            12.5 / kp_r[4:],
                        )
                        task.set_arm("R", press_r.q_arm)
                        task.set_base_se2(bx, by, bw)
                        task.set_arm("L", q_l)
                        task.set_gripper("L", qg_l, slam_guard=False)
                        task.step(5)
                    if snap_cb is not None and k_arc % 3 == 0:
                        snap_cb()

            if not task.metrics.first_failures_s and not peel_complete(task, "neg_y"):
                press_r.f_lo, press_r.f_hi = 28.0, 36.0
                # Start arc_b from actual joint state and pull high west-south-up (0.1 mm IK,
                # well clear of both tank top and bracing R arm) to unzip seams 5->0.
                q_l = task.data.qpos[task.arm_qadr["L"]].copy()
                arc_b = [
                    (np.array([0.50, -0.74, float(task.z_above_table(0.60))]), 34),
                    (np.array([0.46, -0.78, float(task.z_above_table(0.70))]), 36),
                    (np.array([0.44, -0.82, float(task.z_above_table(0.78))]), 38),
                    (np.array([0.44, -0.88, float(task.z_above_table(0.84))]), 40),
                    (np.array([0.50, -0.92, float(task.z_above_table(0.88))]), 40),
                ]
                for widx, (wpos, n_steps) in enumerate(arc_b, start=1):
                    if peel_complete(task, "neg_y") or task.metrics.first_failures_s:
                        break
                    p0 = task.data.site_xpos[task.tcp_site["L"]].copy()
                    w_tgt = np.asarray(wpos, dtype=np.float64)
                    u = 0.0
                    for k_arc in range(int(n_steps * 4.5)):
                        if (
                            peel_complete(task, "neg_y")
                            or task.metrics.first_failures_s
                        ):
                            break
                        if not task.flash_clamp_detail("L", "neg_y")[0]:
                            break
                        f_m = float(np.linalg.norm(task._filtered_wrench["L"][:3]))
                        tlt = float(task._wb_tilt_deg_step)
                        fn_p = float(task._filtered_tank_fn["R"])
                        wb_p = float(task._wb_peak_fn_step)
                        bn = int(task.metrics.broken_neg_y)
                        clips_done = int(task.metrics.clips_broken) >= 3
                        if clips_done:
                            press_r.f_lo, press_r.f_hi = (
                                (28.0, 38.0) if widx >= 3 else (24.0, 34.0)
                            )
                        elif tlt >= 1.00:
                            press_r.f_lo, press_r.f_hi = 37.0, 43.0
                        else:
                            press_r.f_lo, press_r.f_hi = 30.0, 37.0
                        tau_wl_max = float(
                            np.max(
                                np.abs(
                                    task.data.qfrc_actuator[task.arm_dofadr["L"]][4:]
                                )
                            )
                        )
                        if (
                            tlt > 2.35
                            or fn_p > 44.0
                            or wb_p > 49.0
                            or f_m > 66.0
                            or tau_wl_max > 14.5
                        ):
                            scale = (
                                -0.25
                                if (
                                    tlt > 2.60
                                    or fn_p > 46.5
                                    or wb_p > 52.0
                                    or f_m > 70.0
                                    or tau_wl_max > 16.0
                                )
                                else 0.0
                            )
                            dm = 0.004
                        elif fn_p < (12.5 if clips_done else 22.0):
                            scale, dm = 0.0, 0.004
                        elif (
                            f_m > 58.0
                            or fn_p > 41.0
                            or tlt > 1.55
                            or tau_wl_max > 12.5
                            or bn >= 32
                        ):
                            scale, dm = 0.40, 0.005
                        else:
                            scale = 0.75 if clips_done else 1.0
                            dm = 0.007 if clips_done else 0.009
                        u = float(np.clip(u + scale / float(n_steps), 0.0, 1.0))
                        w_eff = w_tgt
                        q_sol, _ = safe.solve_ik_current_se2(
                            "L",
                            p0 + (w_eff - p0) * u,
                            None,
                            q_l,
                            iters=30,
                            rot_weight=0.0,
                        )
                        q_l = q_l + np.clip(q_sol - q_l, -dm, dm)
                        p_feed = 0.0 if (clips_done or fn_p > 40.0) else min(f_m, 42.0)
                        for _ in range(2):
                            q_act_l = task.data.qpos[task.arm_qadr["L"]]
                            w_lim_l = (
                                2.4
                                if float(
                                    np.max(
                                        np.abs(
                                            task.data.qfrc_actuator[
                                                task.arm_dofadr["L"]
                                            ][4:]
                                        )
                                    )
                                )
                                > 13.0
                                else 6.0
                            )
                            q_l[4:] = q_act_l[4:] + np.clip(
                                q_l[4:] - q_act_l[4:],
                                -w_lim_l / kp_l[4:],
                                w_lim_l / kp_l[4:],
                            )
                            r_tcp_z = float(task.data.site_xpos[task.tcp_site["R"]][2])
                            if (not clips_done) or r_tcp_z > float(
                                task.z_above_table(0.18)
                            ):
                                press_r.hold_step(
                                    oppose_dir_xy=oppose_l, peel_force_n=p_feed
                                )
                            q_act_r = task.data.qpos[task.arm_qadr["R"]]
                            press_r.q_arm[4:] = q_act_r[4:] + np.clip(
                                press_r.q_arm[4:] - q_act_r[4:],
                                -12.5 / kp_r[4:],
                                12.5 / kp_r[4:],
                            )
                            task.set_arm("R", press_r.q_arm)
                            task.set_base_se2(bx, by, bw)
                            task.set_arm("L", q_l)
                            task.set_gripper("L", qg_l, slam_guard=False)
                            task.step(5)
                        if snap_cb is not None and k_arc % 3 == 0:
                            snap_cb()
                        if (
                            u >= 0.999
                            and float(
                                np.linalg.norm(
                                    task.data.site_xpos[task.tcp_site["L"]] - w_tgt
                                )
                            )
                            < 0.025
                        ):
                            break

        stages.append(
            {
                "stage": "long_stage2_L_peel_R_press_left",
                "press_R_tk": [round(float(v), 3) for v in p_pr_tk],
                "same_side_ok": bool(float(p_pr_tk[0]) < 0.0),
                "broken_neg_y": int(task.metrics.broken_neg_y),
                "clips_broken": int(task.metrics.clips_broken),
                "ear_broken": int(task.metrics.ear_broken_seam),
                "peak_f": round(float(task.metrics.peak_single_arm_force_n), 1),
            }
        )
        if task.metrics.first_failures_s:
            return abort("unsafe_long_left")
        if not peel_complete(task, "neg_y"):
            return abort("long_left_incomplete")

        _clear_left_and_return_ready(
            task,
            safe,
            setup,
            press_r,
            goal_clear=np.array([0.38, -1.04, float(task.z_above_table(0.72))]),
            step_lim=np.array(
                [0.14, 0.14, 0.14, 0.14, 0.036, 0.036, 0.036], dtype=np.float64
            ),
            drop_pts=(
                np.array([0.40, -0.98, float(task.z_above_table(0.54))]),
                np.array([0.38, -1.00, float(task.z_above_table(0.46))]),
            ),
            use_clear_transit=True,
            r_out_z_off=0.56,
            l_out_xy=(0.42, -1.10),
            l_out_z_off=0.54,
            snap_cb=snap_cb,
            set_lbl=set_lbl,
        )
        if task.metrics.first_failures_s or task.safety_failures():
            return abort("unsafe_long_exit")
        stages.append(torso_obs.summary())
        if recorder is not None:
            recorder.capture(force=True)
    finally:
        task.post_step_observer = prev_obs
        task.action_tick = prev_tick
        task.held_action = None

    return _build_outcome(
        "real_long_peel", task, t0_sim, t0_wall, base_se2, True, "", stages
    )


def run_real_short_peel(
    task: TankDeflashTask,
    safe: SafeMotionController,
    setup: RealActionSetup,
    recorder: SnapshotRecorder | None = None,
) -> SkillOutcome:
    """Replicate short-flash deflash (21/21, 0 tear) with fixed torso & same-side press."""
    t0_sim = float(task.data.time)
    t0_wall = time.perf_counter()
    base_se2 = setup.base_se2
    task.locked_base = base_se2
    stages: list[dict[str, Any]] = []
    snap_cb = recorder.capture if recorder is not None else None
    prev_obs = task.post_step_observer
    prev_tick = task.action_tick
    inner_obs = prev_obs
    if task.mit is not None and inner_obs is None:
        audit = PeelSubstepAudit(
            "pos_y", task.stage_events, event_start=len(task.stage_events)
        )
        inner_obs = audit.observe
    torso_obs = _TorsoLockObserver(setup, inner_obs)
    task.post_step_observer = torso_obs.observe
    if task.mit is not None and task.action_tick is None:
        task.action_tick = 0
    side = "pos_y"

    def set_lbl(lbl: str) -> None:
        if recorder is not None:
            recorder.set_label(lbl)

    def abort(reason: str) -> SkillOutcome:
        stages.append(torso_obs.summary())
        return _build_outcome(
            "real_short_peel", task, t0_sim, t0_wall, base_se2, False, reason, stages
        )

    try:
        if task.safety_failures() or task.metrics.first_failures_s:
            return abort("invalid_start")
        total = len(task.seam_eqs[side])
        if len(_active_seam_indices(task, side)) != total:
            return abort("short_not_intact")
        if recorder is not None:
            set_lbl("init_ready")
            recorder.capture(force=True)

        # --- Stage 1 (fixed torso): R clamps col 6 -> L presses RIGHT side -> R peels ---
        set_lbl("stage1_R_clamp")
        _unfold_arm_from_ready(task, safe, "L", base_se2, snap_cb=snap_cb)
        _unfold_arm_from_ready(task, safe, "R", base_se2, snap_cb=snap_cb)
        press1 = BimanualCoupledPress(
            task,
            safe,
            "L",
            side,
            base_se2,
            loc_off=(-0.10, +0.24),
            f_lo=24.0,
            f_hi=33.0,
            oppose_shift_m=setup.press_oppose_shift_m,
        )
        press1.rot_p = _rot_press_pad("L", base_se2[2], flash_side="neg_y")
        press1.q_arm = task.arm_target("L").copy()
        task.mark_stage("approach_end", 0, arm="R", side=side)
        plan1 = plan_fixed_base_grasp(
            task,
            safe,
            "R",
            side,
            (6, 7),
            base_se2,
            task.data.qpos[task.arm_qadr["L"]].copy(),
            bite_depth=0.048,
            handoff=False,
        )
        if plan1 is None:
            return abort("no_short_right_plan")
        _, qg1, cl1 = _execute_planned_clamp(
            task,
            safe,
            "R",
            side,
            plan1,
            base_se2=base_se2,
            press=press1,
            target_fn=185.0,
            snap_cb=snap_cb,
        )
        if not cl1 or task.metrics.first_failures_s:
            return abort("short_right_bite_failed")

        set_lbl("stage1_L_press")
        press1 = _engage_same_side_press(
            task,
            safe,
            "L",
            side,
            base_se2,
            ((-0.04, +0.26), (-0.06, +0.26), (-0.04, +0.24)),
            f_lo=28.0,
            f_hi=38.0,
            oppose_shift_m=setup.press_oppose_shift_m,
            wrist_cap_nm=4.2,
            other_hold_grip=qg1,
            snap_cb=snap_cb,
        )
        if press1 is None or task.metrics.first_failures_s:
            return abort("press1_failed")
        for ks in range(10):
            press1.hold_step()
            task.set_gripper("R", qg1, slam_guard=False)
            task.step(10)
            if snap_cb is not None and ks % 3 == 0:
                snap_cb()
        p_p1_w = task.data.site_xpos[press1.sid].copy()
        tk_x0 = float(task.data.xpos[task.tank_body][0])

        set_lbl("stage1_R_peel")
        tid1 = task.tcp_site["R"]
        tgt1 = task.data.site_xpos[tid1].copy()
        tgt1[2] += 0.004
        q1, _ = safe.solve_ik_current_se2(
            "R",
            tgt1,
            plan1["rot_target"],
            task.data.qpos[task.arm_qadr["R"]].copy(),
            iters=30,
            rot_weight=0.3,
        )
        task.mark_stage(
            "trial_pull",
            1,
            arm="R",
            brace="L",
            side=side,
            press_n=float(task._filtered_tank_fn["L"]),
        )
        for _ in range(8):
            press1.hold_step()
            task.set_arm("R", q1)
            task.step(5)
            if snap_cb is not None:
                snap_cb()
        start1 = task.data.site_xpos[tid1].copy()
        rot1 = task.tank_rotmat().copy()
        oppose1 = (rot1 @ [0.0, -1.0, 0.0])[:2]
        q1, qg1 = _peel_along_arc(
            task,
            safe,
            "R",
            side,
            [
                (start1 + rot1 @ [+0.04, +0.006, 0.120], 26),
                (start1 + rot1 @ [+0.08, -0.030, 0.215], 30),
            ],
            q1,
            qg1,
            base_se2=base_se2,
            press=press1,
            oppose_dir_xy=oppose1,
            stop_fn=lambda: (
                (not _active_seam_indices(task, side))
                or min(_active_seam_indices(task, side)) >= 2
                or len(_active_seam_indices(task, side)) <= 18
            ),
            f_soft=54.0,
            f_cap=66.0,
            dm_fast=0.012,
            snap_cb=snap_cb,
        )
        if (
            not task.metrics.first_failures_s
            and _active_seam_indices(task, side)
            and min(_active_seam_indices(task, side)) < 2
        ):
            p_s1b = task.data.site_xpos[tid1].copy()
            q1, qg1 = _peel_along_arc(
                task,
                safe,
                "R",
                side,
                [
                    (p_s1b + np.array([+0.16, +0.01, +0.05]), 26),
                    (p_s1b + np.array([+0.28, +0.02, +0.11]), 30),
                ],
                q1,
                qg1,
                base_se2=base_se2,
                press=press1,
                oppose_dir_xy=oppose1,
                stop_fn=lambda: (
                    (not _active_seam_indices(task, side))
                    or min(_active_seam_indices(task, side)) >= 2
                ),
                f_soft=54.0,
                f_cap=66.0,
                dm_fast=0.012,
                snap_cb=snap_cb,
            )

        q_hold1 = task.data.qpos[task.arm_qadr["R"]].copy()
        quiet1 = 0
        last_b1 = int(task.metrics.broken_pos_y)
        for ks in range(95):
            press1.hold_step(oppose_dir_xy=oppose1, peel_force_n=0.0)
            task.set_arm("R", q_hold1)
            task.set_gripper("R", qg1, slam_guard=False)
            task.step(10)
            if snap_cb is not None and ks % 3 == 0:
                snap_cb()
            cb1 = int(task.metrics.broken_pos_y)
            if cb1 == last_b1:
                quiet1 += 1
                if quiet1 >= 35:
                    break
            else:
                last_b1 = cb1
                quiet1 = 0

        bcol1, _ = measure_bite(task, "R", side)
        stages.append(
            {
                "stage": "short_stage1_R_peel_L_press_right",
                "press_L_wx_off": round(float(p_p1_w[0] - tk_x0), 3),
                "same_side_ok": bool(float(p_p1_w[0] - tk_x0) > 0.0),
                "broken_pos_y": int(task.metrics.broken_pos_y),
                "col": round(float(bcol1), 2),
                "peak_f": round(float(task.metrics.peak_single_arm_force_n), 1),
            }
        )
        if task.metrics.first_failures_s or task.metrics.pos_y_sheet_torn:
            return abort("unsafe_short_stage1")

        set_lbl("stage1_R_release")
        if (
            not _release_sheet(task, safe, "R", side, press1)
            or task.metrics.first_failures_s
        ):
            return abort("snag_on_short_release")
        press1.f_lo, press1.f_hi = 14.0, 20.0
        kp_l1 = task.mit.kp.reshape(2, 7)[0]

        def _hold_p1_soft() -> None:
            press1.hold_step()
            q_al = task.data.qpos[task.arm_qadr["L"]]
            press1.q_arm[4:] = q_al[4:] + np.clip(
                press1.q_arm[4:] - q_al[4:], -3.2 / kp_l1[4:], 3.2 / kp_l1[4:]
            )
            task.set_arm("L", press1.q_arm)

        # Retract R horizontally south-right first to clear the hanging flap before lifting up.
        p_r_now = task.data.site_xpos[tid1].copy()
        for pt_clr in (
            np.array([max(float(p_r_now[0]) + 0.08, 1.24), -1.12, float(p_r_now[2])]),
            np.array([1.36, -1.12, float(task.z_above_table(0.50))]),
        ):
            q_r_clr, _ = safe.solve_ik_current_se2(
                "R",
                pt_clr,
                None,
                task.data.qpos[task.arm_qadr["R"]].copy(),
                iters=80,
                rot_weight=0.0,
            )
            _move_arm_smooth(
                task,
                "R",
                q_r_clr,
                other_arm=None,
                q_other=None,
                base_se2=base_se2,
                dm=0.014,
                min_steps=16,
                grip_cmd=float(task.finger_open),
                press_cb=_hold_p1_soft,
                snap_cb=snap_cb,
            )
        _return_arm_to_wide_ready(
            task,
            safe,
            "R",
            base_se2,
            open_gripper=True,
            press_cb=_hold_p1_soft,
            snap_cb=snap_cb,
        )
        # Soft vertical lift off tank top to avoid wrist-metal contact.
        press1.engaged = False
        p_l_up = task.data.site_xpos[press1.sid].copy() + np.array([0.0, 0.0, 0.18])
        q_l_up, _ = safe.solve_ik_current_se2(
            "L",
            p_l_up,
            press1.rot_p,
            task.data.qpos[task.arm_qadr["L"]].copy(),
            iters=70,
            rot_weight=0.15,
            site_id=press1.sid,
        )
        q_l_c = task.data.qpos[task.arm_qadr["L"]].copy()
        for ks in range(28):
            q_l_c = q_l_c + np.clip(q_l_up - q_l_c, -0.010, 0.010)
            q_al = task.data.qpos[task.arm_qadr["L"]]
            q_l_c[4:] = q_al[4:] + np.clip(
                q_l_c[4:] - q_al[4:], -3.2 / kp_l1[4:], 3.2 / kp_l1[4:]
            )
            task.set_base_se2(*base_se2)
            task.set_arm("L", q_l_c)
            task.set_gripper("L", 0.0, slam_guard=False)
            task.step(10)
            if snap_cb is not None and ks % 3 == 0:
                snap_cb()
        task.set_active_front_press(None, None)
        q_l_wide, _ = safe.solve_ik_current_se2(
            "L",
            np.array([0.46, -0.96, float(task.z_above_table(0.54))]),
            None,
            task.ergo_seed["L"],
            iters=90,
            rot_weight=0.0,
        )
        _move_arm_smooth(
            task,
            "L",
            q_l_wide,
            other_arm="R",
            q_other=task.arm_target("R").copy(),
            base_se2=base_se2,
            dm=0.016,
            min_steps=18,
            grip_cmd=float(task.finger_open),
            snap_cb=snap_cb,
        )

        # --- Stage 2 (fixed torso): R presses LEFT side -> L clamps col 19 & peels ---
        set_lbl("stage2_R_press")
        # Keep R in the READY_Q_R branch oriented with press2 rot_p (+168 mm tank clearance).
        rot_p2 = _rot_with_local_roll(
            _rot_press_pad("R", base_se2[2], flash_side="neg_y"), -8.0
        )
        q_r_hi, _ = safe.solve_ik_current_se2(
            "R",
            np.array([1.14, -0.88, float(task.z_above_table(0.56))]),
            rot_p2,
            READY_Q_R,
            iters=90,
            rot_weight=0.14,
            site_id=task.palm_site["R"],
        )
        _move_arm_smooth(
            task,
            "R",
            q_r_hi,
            other_arm="L",
            q_other=task.arm_target("L").copy(),
            base_se2=base_se2,
            dm=0.014,
            min_steps=20,
            grip_cmd=float(task.finger_open),
            snap_cb=snap_cb,
        )

        press2 = _engage_same_side_press(
            task,
            safe,
            "R",
            side,
            base_se2,
            ((+0.06, +0.28), (+0.08, +0.28), (+0.06, +0.26)),
            f_lo=26.0,
            f_hi=36.0,
            oppose_shift_m=setup.press_oppose_shift_m,
            wrist_cap_nm=5.2,
            snap_cb=snap_cb,
        )
        if press2 is None or task.metrics.first_failures_s:
            return abort("press2_failed")
        kp_r = task.mit.kp.reshape(2, 7)[1]
        p2_anchor_xy = press2.p_h[:2].copy()
        p2_q_ref = press2.q_arm.copy()
        p2_brace_n = [24.0]
        p2_brace_cap = [34.0]
        p2_brace_rate = [2.5]

        def _press2_hold(
            oppose_dir_xy: np.ndarray | None = None, peel_force_n: float = 0.0
        ) -> None:
            if not press2.engaged:
                return
            fn_r = float(task._filtered_tank_fn["R"])
            wb_r = float(task._wb_peak_fn_step)
            drift_xy = task.data.xpos[task.tank_body][:2] - press2.tk_xy0
            shift_xy = -np.clip(0.65 * drift_xy, -0.020, 0.020)
            if oppose_dir_xy is not None and peel_force_n > 14.0:
                od = np.asarray(oppose_dir_xy[:2], dtype=np.float64)
                n_od = float(np.linalg.norm(od))
                if n_od > 1e-6:
                    a_od = float(np.clip((peel_force_n - 14.0) / 36.0, 0.0, 1.0))
                    shift_xy = shift_xy + (od / n_od) * (press2.oppose_shift_m * a_od)
            tgt_xy = p2_anchor_xy + np.clip(shift_xy, -0.015, 0.015)
            if wb_r > 50.0:
                p2_brace_n[0] = max(22.0, p2_brace_n[0] - 2.5)
            elif fn_r > press2.f_hi + 1.0:
                p2_brace_n[0] = max(24.0, p2_brace_n[0] - 1.5)
            elif fn_r < press2.f_lo:
                p2_brace_n[0] = min(
                    p2_brace_cap[0],
                    p2_brace_n[0] + (p2_brace_rate[0] if fn_r < 22.0 else 1.2),
                )
            jac = np.zeros((3, task.model.nv))
            mujoco.mj_jacSite(task.model, task.data, jac, None, press2.sid)
            err_xy = tgt_xy - task.data.site_xpos[press2.sid, :2]
            force_w = np.array(
                [
                    float(np.clip(600.0 * err_xy[0], -5.0, 5.0)),
                    float(np.clip(600.0 * err_xy[1], -5.0, 5.0)),
                    -p2_brace_n[0],
                ],
                dtype=np.float64,
            )
            delta = jac[:, task.arm_dofadr["R"]].T @ force_w / kp_r
            desired = p2_q_ref.copy()
            desired[:4] = p2_q_ref[:4] + np.clip(delta[:4], -0.25, 0.25)
            desired[4:] = p2_q_ref[4:]
            press2.q_arm = press2.q_arm + np.clip(desired - press2.q_arm, -0.010, 0.010)
            _lock_base_cmd(task, base_se2)
            task.set_arm("R", press2.q_arm)
            task.set_gripper("R", 0.0, slam_guard=False)

        press2.hold_step = _press2_hold  # type: ignore[method-assign]
        for ks in range(35):
            press2.hold_step()
            task.step(10)
            if snap_cb is not None and ks % 3 == 0:
                snap_cb()
            if ks >= 12 and float(task._filtered_tank_fn["R"]) >= 24.0:
                break
        p_p2_w = task.data.site_xpos[press2.sid].copy()

        set_lbl("stage2_L_clamp")
        task.mark_stage("approach_end", 0, arm="L", side=side)
        plan2, cl2, qg2 = _trim_clamp_short_left(
            task, safe, side, (19, 18, 20), base_se2, press2, snap_cb=snap_cb
        )
        if plan2 is None or not cl2 or task.metrics.first_failures_s:
            return abort("short_left_bite_failed")

        set_lbl("stage2_L_peel")
        p2_brace_cap[0] = 56.0
        p2_brace_rate[0] = 3.0
        press2.f_lo, press2.f_hi = 26.0, 34.0
        for _ in range(35):
            press2.hold_step()
            task.set_gripper("L", qg2, slam_guard=False)
            task.step(10)
            if float(task._filtered_tank_fn["R"]) >= 28.0:
                break
        tid2 = task.tcp_site["L"]
        rot2 = task.tank_rotmat().copy()
        q2 = task.arm_target("L").copy()
        oppose2 = (rot2 @ [0.0, -1.0, 0.0])[:2]
        task.mark_stage(
            "peel",
            2,
            arm="L",
            side=side,
            brace="R",
            press_n=float(task._filtered_tank_fn["R"]),
        )
        qg2 = float(task.finger_closed)
        for step_i in range(520):
            act = _active_seam_indices(task, side)
            if not act or task.metrics.first_failures_s:
                break
            both_c, _, _, _ = task.flash_clamp_detail("L", side)
            if not both_c:
                break
            dmg = task._pos_y_sheet_tear_damage / task.cfg.pos_y_sheet_tear_impulse_ns
            if dmg > 0.72:
                break
            broken_now = int(task.metrics.broken_pos_y)
            f_m = float(np.linalg.norm(task._filtered_wrench["L"][:3]))
            fn_p2 = float(task._filtered_tank_fn["R"])
            if fn_p2 < 24.0:
                # Hold/relax L gently while R rebuilds bracing preload so peel never runs unsupported.
                q2 = 0.94 * q2 + 0.06 * task.data.qpos[task.arm_qadr["L"]].copy()
            elif broken_now >= 16:
                p_cur = task.data.site_xpos[tid2].copy()
                fast_tail = broken_now >= 18
                q_sol, _ = safe.solve_ik_current_se2(
                    "L",
                    np.array(
                        [
                            min(p_cur[0] - 0.18, 0.46 if fast_tail else 0.56),
                            min(p_cur[1] - 0.24, -0.96 if fast_tail else -0.86),
                            float(task.z_above_table(0.72)),
                        ]
                    ),
                    None,
                    q2,
                    iters=30,
                    rot_weight=0.0,
                )
                s_arm = 0.018 if fast_tail else 0.010
                step_pre = np.array(
                    [s_arm, s_arm, s_arm, s_arm, 0.008, 0.008, 0.008], dtype=np.float64
                )
                q2 = q2 + np.clip(q_sol - q2, -step_pre, step_pre)
            else:
                if broken_now < 12:
                    f_req = (+4.0, -4.0, 36.0)
                elif broken_now < 15:
                    f_req = (0.0, -10.0, 32.0)
                else:
                    f_req = (-6.0, -12.0, 30.0)
                if f_m > 56.0:
                    scale_f = max(0.4, (64.0 - f_m) / 8.0)
                    f_req = tuple(v * scale_f for v in f_req)
                q_sol = _force_target(task, "L", f_req, wrist_cap=3.4)
                q2 = q2 + np.clip(q_sol - q2, -0.0038, 0.0038)
                if f_m > 62.0:
                    q2 = 0.75 * q2 + 0.25 * task.data.qpos[task.arm_qadr["L"]].copy()
            press2.hold_step(oppose_dir_xy=oppose2, peel_force_n=f_m)
            _lock_base_cmd(task, base_se2)
            task.set_arm("L", q2)
            task.set_gripper("L", qg2, slam_guard=False)
            task.step(5)
            press2.hold_step(oppose_dir_xy=oppose2, peel_force_n=f_m)
            task.set_gripper("L", qg2, slam_guard=False)
            task.step(5)
            if snap_cb is not None and step_i % 3 == 0:
                snap_cb()

        stages.append(
            {
                "stage": "short_stage2_L_peel_R_press_left",
                "press_R_wx_off": round(float(p_p2_w[0] - tk_x0), 3),
                "same_side_ok": bool(float(p_p2_w[0] - tk_x0) < 0.0),
                "broken_pos_y": int(task.metrics.broken_pos_y),
                "col": round(float(plan2.get("actual_col", 19.0)), 2),
                "peak_f": round(float(task.metrics.peak_single_arm_force_n), 1),
            }
        )
        if task.metrics.first_failures_s or task.metrics.pos_y_sheet_torn:
            return abort("unsafe_short_stage2")
        if int(task.metrics.broken_pos_y) < total:
            return abort("short_left_incomplete")

        _clear_left_and_return_ready(
            task,
            safe,
            setup,
            press2,
            goal_clear=np.array([0.42, -1.06, float(task.z_above_table(0.72))]),
            step_lim=np.array(
                [0.16, 0.16, 0.16, 0.16, 0.040, 0.040, 0.040], dtype=np.float64
            ),
            drop_pts=(
                np.array([0.44, -1.02, float(task.z_above_table(0.56))]),
                np.array([0.38, -1.00, float(task.z_above_table(0.46))]),
            ),
            use_clear_transit=True,
            r_out_z_off=0.56,
            l_out_xy=(0.40, -1.14),
            l_out_z_off=0.52,
            snap_cb=snap_cb,
            set_lbl=set_lbl,
        )
        if task.metrics.first_failures_s or task.safety_failures():
            return abort("unsafe_short_exit")
        stages.append(torso_obs.summary())
        if recorder is not None:
            recorder.capture(force=True)
    finally:
        task.post_step_observer = prev_obs
        task.action_tick = prev_tick
        task.held_action = None

    return _build_outcome(
        "real_short_peel", task, t0_sim, t0_wall, base_se2, True, "", stages
    )


def render_replay_videos(
    setup: RealActionSetup,
    recorder: SnapshotRecorder,
    out_dir: Path,
    *,
    fps: int = 30,
) -> dict[str, str]:
    """Render 3-view oblique/side/top MP4, calibrated stereo MP4, and keyframe sheet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = json.loads(DEFAULT_CALIB_JSON.read_text())
    p4h = calib["field_probes_6214"]["probe4_head_stereo"]
    hl, hr = p4h["head_left"], p4h["head_right"]

    scene_xml = (
        "feibian/tank_deflash/assets/scene_95cm_front/tank_deflash_95cm_front.xml"
    )
    spec = mujoco.MjSpec.from_file(scene_xml)
    spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), 1280)
    spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), 720)
    head_body = spec.body("head_pitch_link")
    for c in spec.cameras:
        if c.name == "head_cam":
            c.pos = list(hl["pos_m"])
            c.quat = xyaxes_to_quat(hl["mj_xyaxes"]).tolist()
            c.fovy = 80.08
    cam_r = head_body.add_camera()
    cam_r.name = "head_cam_right"
    cam_r.pos = list(hr["pos_m"])
    cam_r.quat = xyaxes_to_quat(hr["mj_xyaxes"]).tolist()
    cam_r.fovy = 80.08

    m = spec.compile()
    d = mujoco.MjData(m)
    for fid in range(m.nflex):
        fname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_FLEX, fid) or ""
        if setup.side in fname:
            m.flex_rgba[fid] = [0.15, 0.42, 0.92, 1.0]

    prefix = f"sim_{setup.side}"
    mp4_views = out_dir / f"{prefix}_views.mp4"
    mp4_stereo = out_dir / f"{prefix}_stereo.mp4"
    png_keys = out_dir / f"{prefix}_keyframes.png"

    times = np.asarray(recorder.times, dtype=np.float64)
    if len(times) == 0:
        return {}
    t_end = float(times[-1])
    sample_ts = np.arange(float(times[0]), t_end + 1e-6, 1.0 / fps)
    idxs = np.clip(np.searchsorted(times, sample_ts, side="left"), 0, len(times) - 1)

    # Dimensions divisible by 16 for libx264 without macroblock resizing.
    w_v, h_v = 560, 416
    w_s, h_s = 640, 368
    cam_oblique = mujoco.MjvCamera()
    cam_oblique.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_oblique.lookat[:] = [0.90, -0.78, 1.02]
    cam_oblique.distance = 1.75
    cam_oblique.azimuth = 148.0
    cam_oblique.elevation = -52.0

    cam_side = mujoco.MjvCamera()
    cam_side.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_side.lookat[:] = [0.90, -0.92, 1.02]
    cam_side.distance = 2.05
    cam_side.azimuth = 0.0
    cam_side.elevation = -10.0

    cam_top = mujoco.MjvCamera()
    cam_top.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_top.lookat[:] = [0.90, -0.74, 0.95]
    cam_top.distance = 2.05
    cam_top.azimuth = 90.0
    cam_top.elevation = -86.0

    key_indices = np.linspace(0, len(idxs) - 1, 8, dtype=int).tolist()
    key_frames: list[tuple[float, str, np.ndarray]] = []

    with (
        mujoco.Renderer(m, height=h_v, width=w_v) as rv,
        mujoco.Renderer(m, height=h_s, width=w_s) as rs,
        imageio.get_writer(str(mp4_views), fps=fps, codec="libx264", quality=7) as wv,
        imageio.get_writer(str(mp4_stereo), fps=fps, codec="libx264", quality=7) as ws,
    ):
        for frame_i, snap_i in enumerate(idxs):
            d.qpos[:] = recorder.qpos[snap_i]
            d.eq_active[:] = recorder.eq_active[snap_i]
            mujoco.mj_forward(m, d)
            t_cur = float(recorder.times[snap_i] - recorder.times[0])
            lbl = recorder.labels[snap_i]

            rv.update_scene(d, camera=cam_oblique)
            im_ob = rv.render().copy()
            rv.update_scene(d, camera=cam_side)
            im_sd = rv.render().copy()
            rv.update_scene(d, camera=cam_top)
            im_tp = rv.render().copy()

            strip = np.concatenate([im_ob, im_sd, im_tp], axis=1)
            pil = Image.fromarray(strip)
            draw = ImageDraw.Draw(pil)
            draw.rectangle([8, 8, 420, 36], fill=(0, 0, 0))
            draw.text((14, 14), f"t={t_cur:5.2f}s | {lbl}", fill=(255, 255, 100))
            wv.append_data(np.asarray(pil))

            if frame_i in key_indices:
                key_frames.append((t_cur, lbl, im_ob.copy()))

            rs.update_scene(d, camera="head_cam")
            im_l = rs.render().copy()
            rs.update_scene(d, camera="head_cam_right")
            im_r = rs.render().copy()
            st = np.concatenate([im_l, im_r], axis=1)
            ws.append_data(st)

    if key_frames:
        cols = 4
        rows = (len(key_frames) + cols - 1) // cols
        grid = Image.new("RGB", (w_v * cols, h_v * rows), (20, 20, 20))
        draw = ImageDraw.Draw(grid)
        for k, (t_k, lbl_k, im_k) in enumerate(key_frames):
            r, c = divmod(k, cols)
            grid.paste(Image.fromarray(im_k), (c * w_v, r * h_v))
            draw.rectangle(
                [c * w_v + 6, r * h_v + 6, c * w_v + 340, r * h_v + 32],
                fill=(0, 0, 0),
            )
            draw.text(
                (c * w_v + 12, r * h_v + 12),
                f"t={t_k:4.1f}s {lbl_k}",
                fill=(255, 255, 100),
            )
        grid.save(png_keys)

    return {
        "views_mp4": str(mp4_views),
        "stereo_mp4": str(mp4_stereo),
        "keyframes_png": str(png_keys),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replicate real-robot bimanual deflashing."
    )
    parser.add_argument("--side", choices=("neg_y", "pos_y", "both"), default="both")
    parser.add_argument(
        "--clip-push-mode",
        choices=("coupled_pad", "push_pop"),
        default="coupled_pad",
        help="Clip-unlock strategy: coupled pad counter-push or peeling-arm push_pop dip.",
    )
    parser.add_argument(
        "--init-only", action="store_true", help="Run Unit 1 static init check only."
    )
    parser.add_argument(
        "--render", action="store_true", help="Render multi-view + stereo videos."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    sides: tuple[Literal["neg_y", "pos_y"], ...] = (
        ("neg_y", "pos_y") if args.side == "both" else (args.side,)
    )
    summary: dict[str, Any] = {}
    for side in sides:
        setup = RealActionSetup(side=side, clip_push_mode=args.clip_push_mode)
        task, safe, init_chk = setup_real_action_env(setup)
        print(f"\n=== [{side}] Init Check ===")
        print(json.dumps(asdict(init_chk), indent=2))
        entry: dict[str, Any] = {"init": asdict(init_chk)}
        if not args.init_only:
            rec = SnapshotRecorder(task) if args.render else None
            if side == "neg_y":
                outcome = run_real_long_peel(task, safe, setup, recorder=rec)
            else:
                outcome = run_real_short_peel(task, safe, setup, recorder=rec)
            print(f"\n=== [{side}] Peel Outcome ===")
            print(json.dumps(outcome.to_dict(), indent=2))
            entry["outcome"] = outcome.to_dict()
            if args.render and rec is not None:
                entry["renders"] = render_replay_videos(setup, rec, args.out_dir)
                print(f"=== [{side}] Renders ===")
                print(json.dumps(entry["renders"], indent=2))
        summary[side] = entry

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
