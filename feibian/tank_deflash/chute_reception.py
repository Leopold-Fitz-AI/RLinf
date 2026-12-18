# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""South station wall correction and optional chute brake."""

from __future__ import annotations

import numpy as np

from feibian.tank_deflash import fixed_base_deflash_controller as fixed
from feibian.tank_deflash.front_pull_controller import FrontPullController
from feibian.tank_deflash.safe_motion import SafeMotionController
from feibian.tank_deflash.stage_bench import UnsafeStage
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, tool_rot

# Left arm IK at TCP (0.992, -0.86, 0.981), rotated so the camera is above the lip.
_MID = np.array(
    [
        1.6369919373554012,
        -0.14140330899103837,
        0.6760189089782979,
        -2.100449390221283,
        -2.3757166086719157,
        0.7092656981167353,
        1.2527582098102688,
    ]
)
_SWEEP = np.array(
    [-0.12454094320238684, -3.0, 3.0, -3.0, 2.6, -1.2670478918018357, 2.6]
)


def _brake_q(
    task: TankDeflashTask, t: float, advance: float = 0.0, rate: float = 1.0
) -> np.ndarray:
    """Return the 25 Hz fixed-station sweep with the legal elbow and shoulder margins."""
    low, high = task.arm_limits["L"]
    phase = np.clip((t - 1.12 + 0.04 + advance) * rate - 0.185, -0.185, 0.126)
    return np.clip(_MID + phase * _SWEEP, low + 0.035, high - 0.035)


def brake_home(
    task: TankDeflashTask, base: tuple[float, float, float]
) -> dict[str, np.ndarray]:
    """Configure before reset. Right arm stays high, the left hand receives the incoming edge."""
    ready = FrontPullController(task)._high_ready_q(base)
    ready["L"] = _brake_q(task, 0.0)
    return ready


def _receive(task: TankDeflashTask) -> dict:
    """Run from the original chute release. Retain all failure flags for the caller's audit."""
    if not task.mit or task.locked_base is None or task.data.time != 0.0:
        raise ValueError("Expected a fixed-base MIT chute reset at t=0.")
    task.mark_stage("receive", 3, arm="L")
    task.set_gripper("L", task.finger_closed)
    advance, rate = 0.0, 1.0
    for tick in range(50):
        if tick == 24:
            # Estimate how soon the leading wall reaches the brake after the bend.
            x, y = task.data.xpos[task.tank_body, :2]
            speed = -float(task.data.qvel[task.tank_dofadr + 1])
            if y - speed * 0.44 < -0.45 or x < 0.90:
                advance, rate = 0.055, 0.90
            task.mark_stage(
                "brake", 3, arm="L", speed_mps=speed, advance_s=advance, rate=rate
            )
        task.set_arm("L", _brake_q(task, task.data.time, advance, rate))
        task.step(10)
        task.step(10)
    task.mark_stage("settle_arrival", 3)
    result = task.wait_for_tank_slide_down()
    result["slide_duration_s"] = round(float(task.data.time), 6)
    return result


def _retract(task: TankDeflashTask, safe: SafeMotionController) -> bool:
    """Withdraw above the flexible edge, swing wide of the head, then tuck both arms."""
    t = task
    arm = "L"
    p = t.data.site_xpos[t.tcp_site[arm]].copy()
    rot = t.data.site_xmat[t.tcp_site[arm]].reshape(3, 3).copy()
    q = t.q_target[:7].copy()
    ready = {a: fixed.compact_ready_arm_q(t, safe, a, t.locked_base) for a in "LR"}
    if t.action_tick % 20:
        t.step(20 - t.action_tick % 20)
    t.mark_stage("unload_wall", 4, arm="L")

    def drift(target: dict[str, np.ndarray], n: int, release: bool = False) -> bool:
        q0 = t.q_target.reshape(2, 7).copy()
        goal = np.stack([target.get(a, q0[i]) for i, a in enumerate("LR")])
        n = max(int(np.ceil(1.6 * np.max(abs(goal - q0)) / 0.08)), n)
        for i in range(n):
            a = (i + 1) / n
            a = a * a * (3 - 2 * a)
            cmd = q0 + (goal - q0) * a
            t.set_arm("L", cmd[0])
            t.set_arm("R", cmd[1])
            if release:
                t.set_gripper("L", t.finger_open)
            t.step(10)
            t.step(10)
            if t.metrics.first_failures_s or t.metrics.broken:
                return False
        return True

    q, _ = safe.solve_ik_current_se2(
        "L", p + [-0.02, -0.05, 0.03], rot, q, rot_weight=0.2
    )
    if not drift({"L": q}, 10):
        return False
    q, _ = safe.solve_ik_current_se2("L", p + [-0.22, -0.02, 0.25], None, q)
    high = FrontPullController(t)._high_ready_q(t.locked_base)
    return (
        drift({"L": q}, 17, True)
        and drift(high, 34, True)
        and drift(ready, 34, True)
        and drift(ready, 14, True)
    )


def receive_at_south(task: TankDeflashTask, safe: SafeMotionController) -> dict:
    """Measure the incoming slide. Reject any failed arrival before normal handling."""
    if task.arrival is None or task.action_tick is not None:
        raise ValueError("Expected a fresh chute episode with no running controller")
    previous = task.post_step_observer
    audit = fixed.PeelSubstepAudit(
        "neg_y", task.stage_events, event_start=len(task.stage_events)
    )
    task.post_step_observer = audit.observe
    task.action_tick = 0
    try:
        result = _receive(task)
        result["retracted"] = False
        if task.arrival["accepted"] and not task.metrics.first_failures_s:
            result["retracted"] = _retract(task, safe)
        result.update(task.arrival)
        result["accepted"] = bool(
            result["retracted"]
            and not task.metrics.first_failures_s
            and not task.safety_failures()
            and not task.metrics.broken
        )
        result["audit"] = audit.summary()
        task.arrival["accepted"] = result["accepted"]
        return result
    finally:
        task.post_step_observer = previous
        task.action_tick = None
        task.held_action = None


def _face(angle: float, roll: float) -> np.ndarray:
    return tool_rot(
        [np.sin(angle), np.cos(angle), -0.29],
        [np.cos(roll) * np.cos(angle), -np.cos(roll) * np.sin(angle), np.sin(roll)],
    )


def correct_south_offset(task: TankDeflashTask, safe: SafeMotionController) -> None:
    """Apply the two-arm correction. The caller owns the clock and cumulative audit."""
    t = task
    if (
        not t.mit
        or t.locked_base is None
        or t.action_tick is None
        or t.action_tick % 20
    ):
        raise ValueError("Expected fixed MIT base on a 25 Hz boundary")
    ready = np.stack(
        [fixed.compact_ready_arm_q(t, safe, a, t.locked_base) for a in "LR"]
    )
    start = np.stack([t.arm_target(a) for a in "LR"])
    if np.max(np.abs(start - ready)) > 0.05 or t.metrics.broken:
        raise UnsafeStage("expected compact arms and intact seams")
    t.mark_stage("align_approach", 3)
    if t.metrics.first_failures_s:
        raise UnsafeStage("unsafe_south_entry")
    frames = [_face(0.26, -0.15), _face(-0.63, 0.0)]
    wall = np.array([[0.7209, -0.714, 1.001], [1.155, -0.570, 1.004]])
    pre = wall - np.array([[0.081, 0.012, 0], [-0.081, 0.012, 0]])
    loaded = wall + np.array([[0.024, -0.010, 0], [-0.020, -0.016, 0]])
    sweep = np.array([[-0.018, -0.072, 0], [-0.091, -0.057, 0]])
    high = pre + [0.0, 0.0, 0.11]

    def ik(points: np.ndarray, previous: np.ndarray) -> np.ndarray:
        out = []
        for i, a in enumerate("LR"):
            q, err = safe.solve_ik_current_se2(
                a, points[i], frames[i], previous[i], iters=70, rot_weight=0.19
            )
            if err > 0.006:
                raise UnsafeStage(
                    f"expected {a} IK error <= 6mm, found {err * 1000:.2f}mm"
                )
            out.append(q)
        return np.array(out)

    def tick(q: np.ndarray) -> None:
        t.set_arm("L", q[0])
        t.set_arm("R", q[1])
        for _ in range(2):
            t.step(10)
            if t.metrics.first_failures_s or t.metrics.broken or t.safety_failures():
                raise UnsafeStage("unsafe rigid-wall correction")

    def transit(a: np.ndarray, b: np.ndarray, count: int) -> None:
        for i in range(count):
            tick(a + (b - a) * fixed._q5((i + 1) / count))

    qp = ik(pre, ready)
    qh = ik(high, qp)
    for arm in "LR":
        t.set_gripper(arm, 0.0, slam_guard=False)
    transit(start, qh, 58)
    transit(qh, qp, 20)
    q = qp
    for i in range(39):
        u = (i + 1) / 39
        q = ik(pre + (loaded - pre) * (0.4 * u + 0.6 * fixed._q5(u)), q)
        tick(q)
    t.mark_stage("wall_draw", 3)
    trim = 0.0
    for i in range(68):
        u = (i + 1) / 68
        p = loaded + sweep * (0.6 * u + 0.4 * fixed._q5(u))
        # The table draw unwinds by about 1.4 degrees after this point.
        # Trim the excess with opposing tangential strokes before unloading.
        if i == 55 and t.arrival is None:
            yaw = float(np.rad2deg(t.tank_yaw()))
            if yaw > 16.55:
                trim = min(0.004, (yaw - 16.40) * 0.0045)
                t.mark_stage("wall_yaw_trim", 3, yaw_deg=yaw, stroke_m=trim)
        if trim:
            offset = trim * fixed._q5((i + 1 - 55) / 13)
            p[0, 1] += offset
            p[1, 1] -= offset
        p[0, 0] += 0.016 * 4 * u * (1 - u)
        q = ik(p, q)
        tick(q)
    t.mark_stage("unload_wall", 4)
    release = p + np.array([[-0.105, 0.0, 0.008], [0.095, 0.0, 0.0]])
    for i in range(37):
        u = (i + 1) / 37
        q = ik(p + (release - p) * (0.7 * u + 0.3 * fixed._q5(u)), q)
        tick(q)
    raised = release + np.array([[0.0, 0.03, 0.138], [0.0, 0.03, 0.080]])
    qr = ik(raised, q)
    transit(q, qr, 20)
    qh[0] = ik(high + np.array([[-0.01, -0.022, 0.065], [0.0, 0.0, 0.0]]), qh)[0]
    transit(qr, qh, 30)
    transit(qh, ready, 58)
    for arm in "LR":
        t.set_gripper(arm, t.finger_open, slam_guard=False)
    for _ in range(16):
        tick(ready)
