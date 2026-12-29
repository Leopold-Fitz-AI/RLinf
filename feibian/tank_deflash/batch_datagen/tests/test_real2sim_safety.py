# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Real2Sim deployment safety, calibration separation, and lazy imports."""

from __future__ import annotations

import importlib
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from feibian.tank_deflash.batch_datagen.config import (
    DEFAULT_CALIB_DIR,
    QualityGateSpec,
    StationKind,
    load_vla_contract_config,
)
from feibian.tank_deflash.real2sim import mcap_loader
from feibian.tank_deflash.real2sim import station_deploy_6214 as deploy
from feibian.tank_deflash.real2sim.mit_controller import (
    DEFAULT_ROBOT_XML,
    SysIdParams,
    build_real2sim_model,
    read_sim_ft_wrench_gravity_free,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
CANONICAL_CALIB_DIR = DEFAULT_CALIB_DIR
STEREO_6214_JSON = CANONICAL_CALIB_DIR / "stereo_params.json"
STEREO_0980_JSON = CANONICAL_CALIB_DIR / "stereo_params_0980.json"
WRIST_6214_JSON = CANONICAL_CALIB_DIR / "wrist_intrinsics_6214.json"


def _valid_handshake(**overrides: Any) -> dict[str, Any]:
    hs: dict[str, Any] = {
        "ok": True,
        "contract_version": deploy.EXPECTED_CONTRACT_VERSION,
        "control_hz": deploy.EXPECTED_CONTROL_HZ,
        "state_dim": deploy.EXPECTED_STATE_DIM,
        "action_dim": deploy.EXPECTED_ACTION_DIM,
        "image_size": list(deploy.EXPECTED_IMAGE_SIZE),
        "cameras": list(deploy.EXPECTED_CAMERAS),
        "mit_kp_14": list(deploy.PHASE4_ARM_KP_14),
        "mit_kd_14": list(deploy.PHASE4_ARM_KD_14),
        "backend": "openpi_pi05",
        "weights_sha256": "a" * 64,
        "inference_sha256": "b" * 64,
    }
    hs.update(overrides)
    return hs


def _install_fake_ros2(
    monkeypatch: pytest.MonkeyPatch, *, spin_side_effect: Any = None
):
    """Install minimal fake ROS2 modules at the rclpy boundary for hardware-free unit tests."""
    subscriptions: dict[str, dict[str, Any]] = {}
    publishers: dict[str, list[Any]] = {}
    state = {"ok": True, "spin_calls": 0}

    class ReliabilityPolicy:
        BEST_EFFORT = "BEST_EFFORT"
        RELIABLE = "RELIABLE"

    class HistoryPolicy:
        KEEP_LAST = "KEEP_LAST"

    class QoSProfile:
        def __init__(self, *, reliability: Any, history: Any, depth: int) -> None:
            self.reliability = reliability
            self.history = history
            self.depth = depth

    class _FakeClockNow:
        def to_msg(self) -> types.SimpleNamespace:
            return types.SimpleNamespace(sec=0, nanosec=0)

    class _FakeClock:
        def now(self) -> _FakeClockNow:
            return _FakeClockNow()

    class _FakePublisher:
        def __init__(self, topic: str) -> None:
            self.topic = topic
            self.msgs: list[Any] = []
            publishers[topic] = self.msgs

        def publish(self, msg: Any) -> None:
            self.msgs.append(msg)

    class Node:
        def __init__(self, name: str) -> None:
            self.name = name
            self.destroyed = False

        def create_subscription(
            self, msg_type: Any, topic: str, cb: Any, qos: Any
        ) -> Any:
            subscriptions[topic] = {"msg_type": msg_type, "cb": cb, "qos": qos}
            return subscriptions[topic]

        def create_publisher(
            self, msg_type: Any, topic: str, qos: Any
        ) -> _FakePublisher:
            _ = msg_type, qos
            return _FakePublisher(topic)

        def get_clock(self) -> _FakeClock:
            return _FakeClock()

        def destroy_node(self) -> None:
            self.destroyed = True

    class _Header:
        def __init__(self) -> None:
            self.stamp = None

    class Joint:
        def __init__(self) -> None:
            self.id = 0
            self.q = 0.0
            self.dq = 0.0
            self.tau = 0.0
            self.kp = 0.0
            self.kd = 0.0

    class JointsControl:
        def __init__(self) -> None:
            self.header = _Header()
            self.cmds: list[Any] = []

    class JointsState:
        pass

    class GripCmd:
        def __init__(self) -> None:
            self.init = 0
            self.mode = 0
            self.stop = 0
            self.reset = 0
            self.homing = 0
            self.pos = 0.0
            self.vel = 0.0
            self.force = 0.0
            self.cur = 0.0

    class GripStatus:
        pass

    class WrenchStamped:
        pass

    class Image:
        pass

    class JointState:
        pass

    class UInt8:
        pass

    rclpy_mod = types.ModuleType("rclpy")
    rclpy_mod.ok = lambda: state["ok"]  # type: ignore[attr-defined]
    rclpy_mod.init = lambda: state.update({"ok": True})  # type: ignore[attr-defined]

    def _spin_once(node: Any, timeout_sec: float = 0.01) -> None:
        _ = node, timeout_sec
        state["spin_calls"] += 1
        if spin_side_effect is not None:
            spin_side_effect(state["spin_calls"])
        time.sleep(0.005)

    rclpy_mod.spin_once = _spin_once  # type: ignore[attr-defined]

    rclpy_node_mod = types.ModuleType("rclpy.node")
    rclpy_node_mod.Node = Node  # type: ignore[attr-defined]

    rclpy_qos_mod = types.ModuleType("rclpy.qos")
    rclpy_qos_mod.HistoryPolicy = HistoryPolicy  # type: ignore[attr-defined]
    rclpy_qos_mod.QoSProfile = QoSProfile  # type: ignore[attr-defined]
    rclpy_qos_mod.ReliabilityPolicy = ReliabilityPolicy  # type: ignore[attr-defined]

    ecat_mod = types.ModuleType("ecat_task_msgs")
    ecat_msg_mod = types.ModuleType("ecat_task_msgs.msg")
    ecat_msg_mod.GripCmd = GripCmd  # type: ignore[attr-defined]
    ecat_msg_mod.GripStatus = GripStatus  # type: ignore[attr-defined]

    geom_mod = types.ModuleType("geometry_msgs")
    geom_msg_mod = types.ModuleType("geometry_msgs.msg")
    geom_msg_mod.WrenchStamped = WrenchStamped  # type: ignore[attr-defined]

    si_mod = types.ModuleType("sensor_interface")
    si_msg_mod = types.ModuleType("sensor_interface.msg")
    si_msg_mod.Joint = Joint  # type: ignore[attr-defined]
    si_msg_mod.JointsControl = JointsControl  # type: ignore[attr-defined]
    si_msg_mod.JointsState = JointsState  # type: ignore[attr-defined]

    sm_mod = types.ModuleType("sensor_msgs")
    sm_msg_mod = types.ModuleType("sensor_msgs.msg")
    sm_msg_mod.Image = Image  # type: ignore[attr-defined]
    sm_msg_mod.JointState = JointState  # type: ignore[attr-defined]

    std_mod = types.ModuleType("std_msgs")
    std_msg_mod = types.ModuleType("std_msgs.msg")
    std_msg_mod.UInt8 = UInt8  # type: ignore[attr-defined]

    for name, mod in (
        ("rclpy", rclpy_mod),
        ("rclpy.node", rclpy_node_mod),
        ("rclpy.qos", rclpy_qos_mod),
        ("ecat_task_msgs", ecat_mod),
        ("ecat_task_msgs.msg", ecat_msg_mod),
        ("geometry_msgs", geom_mod),
        ("geometry_msgs.msg", geom_msg_mod),
        ("sensor_interface", si_mod),
        ("sensor_interface.msg", si_msg_mod),
        ("sensor_msgs", sm_mod),
        ("sensor_msgs.msg", sm_msg_mod),
        ("std_msgs", std_mod),
        ("std_msgs.msg", std_msg_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    return subscriptions, publishers, state, ReliabilityPolicy


def _make_wrench_msg(
    fx: float, fy: float, fz: float, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0
) -> Any:
    return types.SimpleNamespace(
        wrench=types.SimpleNamespace(
            force=types.SimpleNamespace(x=fx, y=fy, z=fz),
            torque=types.SimpleNamespace(x=tx, y=ty, z=tz),
        )
    )


# ---------------------------------------------------------------------------
# 1. Dead _spin_thread / _spin_failed_reason triggers immediate halt
# ---------------------------------------------------------------------------
def test_ros2_spin_thread_crash_sets_reason_and_halts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _boom(_calls: int) -> None:
        raise RuntimeError("DDS executor fault")

    _install_fake_ros2(monkeypatch, spin_side_effect=_boom)
    guard = deploy.HardwareSafetyGuard(mode="live")
    io = deploy.Ros2StationIO6214(
        mode="live",
        guard=guard,
        stereo_calib_json=STEREO_6214_JSON,
    )
    try:
        io._spin_thread.join(timeout=1.0)
        assert not io._spin_thread.is_alive()
        health = io.check_health()
        assert health["spin_alive"] is False
        assert health["spin_failed_reason"] is not None
        assert "DDS executor fault" in health["spin_failed_reason"]

        res = guard.check_and_filter(
            state_56=np.zeros(deploy.EXPECTED_STATE_DIM, dtype=np.float32),
            raw_action_16=np.zeros(deploy.EXPECTED_ACTION_DIM, dtype=np.float32),
            prev_cmd_16=np.zeros(deploy.EXPECTED_ACTION_DIM, dtype=np.float32),
            dt_s=0.04,
            spin_alive=health["spin_alive"],
            spin_failed_reason=health["spin_failed_reason"],
        )
        assert res.safe is False
        assert res.reason.startswith("E_ROS_SPIN_DEAD(")
    finally:
        io.close()

    # Also verify run_station_episode halts on step 0 with zero motion when spin thread dies.
    class _FakeClient:
        def __init__(self, url: str, timeout_s: float = 2.0) -> None:
            _ = url, timeout_s

        def connect(
            self, *, validate_6214: bool = True, expected_hz: int = 25
        ) -> dict[str, Any]:
            hs = _valid_handshake(control_hz=expected_hz)
            if validate_6214:
                deploy.validate_server_handshake(hs, expected_control_hz=expected_hz)
            return hs

        def reset(self, episode_id: str, task_prompt: str = "") -> dict[str, Any]:
            _ = episode_id, task_prompt
            return {"ok": True}

        def infer(self, **kwargs: Any) -> tuple[np.ndarray, float, dict[str, Any]]:
            _ = kwargs
            return np.zeros((5, 16), dtype=np.float32), 10.0, {"ok": True}

        def close(self) -> None:
            pass

    monkeypatch.setattr(deploy, "MsgPackPolicyClient", _FakeClient)
    real_mock_io = deploy.MockStationIO

    class _DeadSpinMockIO(real_mock_io):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.spin_alive = False
            self.spin_failed_reason = "RuntimeError: executor crashed"

    monkeypatch.setattr(deploy, "MockStationIO", _DeadSpinMockIO)
    rec = deploy.run_station_episode(
        server_url="ws://fake",
        mode="live",
        out_dir=tmp_path,
        episode_id="ep_spin_dead",
        max_steps=10,
        mock_ros=True,
    )
    assert rec["soft_stopped"] is True
    assert rec["motors_commanded"] == 0
    assert rec["steps_executed"] == 1
    assert "E_ROS_SPIN_DEAD" in rec["safety_trips"][0]["reason"]


# ---------------------------------------------------------------------------
# 2. Primary-vs-legacy topic arbitration prevents legacy topic overwrite
# ---------------------------------------------------------------------------
def test_primary_vs_legacy_topic_arbitration(monkeypatch: pytest.MonkeyPatch) -> None:
    subs, _, _, _ = _install_fake_ros2(monkeypatch)
    guard = deploy.HardwareSafetyGuard(mode="shadow")
    io = deploy.Ros2StationIO6214(
        mode="shadow",
        guard=guard,
        stereo_calib_json=STEREO_6214_JSON,
        allow_missing_cameras=True,
        primary_topic_hold_s=2.0,
    )
    try:
        # 1) Legacy works BEFORE any primary message is seen.
        legacy_wjs = types.SimpleNamespace(
            name=["L_shoulder_pitch_joint"],
            position=[0.25],
            velocity=[0.01],
            effort=[1.5],
        )
        subs["/mc/whole_joint_states"]["cb"](legacy_wjs)
        assert io._q20[4] == pytest.approx(0.25)

        # 2) Once primary RDAP joints arrive, legacy MUST NOT overwrite them.
        primary_wb = types.SimpleNamespace(
            states=[types.SimpleNamespace(id=4, q=0.77, dq=0.12, tau=6.5)]
        )
        subs["/robot/topic/rdap/mc/whole_body/state"]["cb"](primary_wb)
        assert io._q20[4] == pytest.approx(0.77)

        stale_legacy = types.SimpleNamespace(
            name=["L_shoulder_pitch_joint"],
            position=[-1.88],
            velocity=[-0.99],
            effort=[42.0],
        )
        subs["/mc/whole_joint_states"]["cb"](stale_legacy)
        assert io._q20[4] == pytest.approx(0.77)
        assert io._dq20[4] == pytest.approx(0.12)
        assert io._tau20[4] == pytest.approx(6.5)
        assert io._rx_counts["joints_mc_ignored"] == 1

        # 3) Same strict arbitration for Left and Right F/T topics.
        subs["/robot/topic/rdap/left_hand_ft"]["cb"](_make_wrench_msg(12.0, -3.0, 5.0))
        subs["/robot/topic/rdap/right_hand_ft"]["cb"](_make_wrench_msg(-4.0, 9.0, 2.0))
        subs["/mc/ft_states/L_hand_ft"]["cb"](_make_wrench_msg(99.0, 99.0, 99.0))
        subs["/mc/ft_states/R_hand_ft"]["cb"](_make_wrench_msg(-88.0, -88.0, -88.0))

        np.testing.assert_allclose(io._ft_raw["L"][:3], [12.0, -3.0, 5.0])
        np.testing.assert_allclose(io._ft_raw["R"][:3], [-4.0, 9.0, 2.0])
        assert io._rx_counts["ft_L_legacy_ignored"] == 1
        assert io._rx_counts["ft_R_legacy_ignored"] == 1
    finally:
        io.close()


# ---------------------------------------------------------------------------
# 3. E-stop QoS is BEST_EFFORT & fail-closed on missing/stale heartbeat
# ---------------------------------------------------------------------------
def test_estop_qos_best_effort_and_fail_closed_watchdog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subs, _, _, ReliabilityPolicy = _install_fake_ros2(monkeypatch)
    cfg = deploy.StationSafetyConfig(
        sensor_staleness_timeout_s=0.25,
        image_staleness_timeout_s=0.50,
        estop_staleness_timeout_s=0.25,
        require_estop_heartbeat=True,
    )
    guard = deploy.HardwareSafetyGuard(cfg=cfg, mode="live")
    io = deploy.Ros2StationIO6214(
        mode="live",
        guard=guard,
        stereo_calib_json=STEREO_6214_JSON,
    )
    try:
        # E-stop subscription MUST use BEST_EFFORT QoS by default to match RDAP publisher.
        assert (
            subs["/emb/estop_key_state"]["qos"].reliability
            == ReliabilityPolicy.BEST_EFFORT
        )

        # Fail-closed before any heartbeat arrives.
        assert io.estop_active is True
        assert io.is_estop_active() is True
        h0 = io.check_health()
        assert h0["estop_heartbeat_ok"] is False
        assert h0["sensor_watchdog_ok"] is False

        # Feed fresh valid heartbeats on all required streams EXCEPT estop first -> wait_ready MUST time out!
        subs["/robot/topic/rdap/mc/whole_body/state"]["cb"](
            types.SimpleNamespace(
                states=[types.SimpleNamespace(id=4, q=0.0, dq=0.0, tau=0.0)]
            )
        )
        subs["/robot/topic/rdap/left_hand_ft"]["cb"](_make_wrench_msg(0.0, 0.0, 0.0))
        subs["/robot/topic/rdap/right_hand_ft"]["cb"](_make_wrench_msg(0.0, 0.0, 0.0))
        subs["/ecat/left_grip/state"]["cb"](types.SimpleNamespace(pos=0.05))
        subs["/ecat/right_grip/state"]["cb"](types.SimpleNamespace(pos=0.05))
        raw_img = np.zeros((16, 16, 3), dtype=np.uint8)
        img_msg = types.SimpleNamespace(
            height=16, width=16, encoding="rgb8", step=48, data=raw_img.tobytes()
        )
        for topic in (
            "/robot/topic/rdap/stereo_left_sensor_camera",
            "/robot/topic/rdap/wrist_left_color_sensor_camera",
            "/robot/topic/rdap/wrist_right_color_sensor_camera",
        ):
            subs[topic]["cb"](img_msg)

        with pytest.raises(TimeoutError, match="estop"):
            io.wait_ready(timeout_s=0.12)

        # Now deliver fresh E-stop release (data=0) -> healthy!
        subs["/emb/estop_key_state"]["cb"](types.SimpleNamespace(data=0))

        t_fresh = time.monotonic()
        assert io.is_estop_active(now=t_fresh) is False
        h_ok = io.check_health(now=t_fresh)
        assert h_ok["spin_alive"] is True
        assert h_ok["estop_heartbeat_ok"] is True
        assert h_ok["sensor_watchdog_ok"] is True

        # Advance time beyond staleness timeout -> fail-closed trips immediately!
        t_stale = t_fresh + 1.5
        assert io.is_estop_active(now=t_stale) is True
        h_stale = io.check_health(now=t_stale)
        assert h_stale["estop_heartbeat_ok"] is False
        assert h_stale["sensor_watchdog_ok"] is False
        assert "E_SENSOR_WATCHDOG_STALE" in h_stale["sensor_watchdog_reason"]

        res = guard.check_and_filter(
            state_56=np.zeros(deploy.EXPECTED_STATE_DIM, dtype=np.float32),
            raw_action_16=np.zeros(deploy.EXPECTED_ACTION_DIM, dtype=np.float32),
            prev_cmd_16=np.zeros(deploy.EXPECTED_ACTION_DIM, dtype=np.float32),
            dt_s=0.04,
            estop_heartbeat_ok=h_stale["estop_heartbeat_ok"],
            sensor_watchdog_ok=h_stale["sensor_watchdog_ok"],
            sensor_watchdog_reason=h_stale["sensor_watchdog_reason"],
        )
        assert res.safe is False
        assert res.reason == "E_ESTOP_HEARTBEAT_STALE"
    finally:
        io.close()


# ---------------------------------------------------------------------------
# 4. True elapsed dt_s stall impulse (2.0 s RPC -> 40 Ns > 30 Ns) & timeout streak
# ---------------------------------------------------------------------------
def test_slow_rpc_true_dt_stall_impulse_and_timeout_streak(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_clock = {"t": 100.0}
    monkeypatch.setattr(deploy.time, "monotonic", lambda: fake_clock["t"])

    class _SlowStallClient:
        def __init__(self, url: str, timeout_s: float = 2.0) -> None:
            _ = url, timeout_s

        def connect(
            self, *, validate_6214: bool = True, expected_hz: int = 25
        ) -> dict[str, Any]:
            hs = _valid_handshake(control_hz=expected_hz)
            if validate_6214:
                deploy.validate_server_handshake(hs, expected_control_hz=expected_hz)
            return hs

        def reset(self, episode_id: str, task_prompt: str = "") -> dict[str, Any]:
            _ = episode_id, task_prompt
            return {"ok": True}

        def infer(self, **kwargs: Any) -> tuple[np.ndarray, float, dict[str, Any]]:
            _ = kwargs
            # Simulate a 2.0 s blocking network RPC.
            fake_clock["t"] += 2.0
            return np.zeros((5, 16), dtype=np.float32), 2000.0, {"ok": True}

        def close(self) -> None:
            pass

    monkeypatch.setattr(deploy, "MsgPackPolicyClient", _SlowStallClient)
    rec = deploy.run_station_episode(
        server_url="ws://fake",
        mode="live",
        out_dir=tmp_path,
        episode_id="ep_slow_rpc_stall",
        max_steps=10,
        mock_ros=True,
        inject_force_n=60.0,  # 20 N above 40 N threshold * 2.0 s = 40 Ns > 30 Ns!
        inject_step=0,
    )
    assert rec["soft_stopped"] is True
    assert rec["steps_executed"] == 1
    assert rec["motors_commanded"] == 0
    trip = rec["safety_trips"][0]
    assert trip["reason"].startswith("E_STALL_IMPULSE(")
    assert trip["dt_elapsed_s"] == pytest.approx(2.0, abs=1e-3)
    assert trip["stall_impulse_l_ns"] == pytest.approx(40.0, abs=0.1)

    # Verify _timeout_streak does NOT reset on chunk reuse and trips on 3rd slow replan.
    guard = deploy.HardwareSafetyGuard(mode="live")
    st = np.zeros(deploy.EXPECTED_STATE_DIM, dtype=np.float32)
    prev = np.zeros(deploy.EXPECTED_ACTION_DIM, dtype=np.float32)
    act = np.zeros(deploy.EXPECTED_ACTION_DIM, dtype=np.float32)

    r1 = guard.check_and_filter(
        state_56=st, raw_action_16=act, prev_cmd_16=prev, dt_s=0.04, infer_rtt_ms=180.0
    )
    assert r1.safe is True and guard._timeout_streak == 1

    # 4 steps draining the old action chunk MUST NOT reset _timeout_streak!
    for _ in range(4):
        r_reuse = guard.check_and_filter(
            state_56=st,
            raw_action_16=act,
            prev_cmd_16=prev,
            dt_s=0.04,
            infer_rtt_ms=0.0,
            reused_action_chunk=True,
        )
        assert r_reuse.safe is True
        assert guard._timeout_streak == 1

    # 2nd and 3rd slow replans accumulate to streak=3 -> E_INFER_TIMEOUT!
    r2 = guard.check_and_filter(
        state_56=st, raw_action_16=act, prev_cmd_16=prev, dt_s=0.04, infer_rtt_ms=190.0
    )
    assert r2.safe is True and guard._timeout_streak == 2
    r3 = guard.check_and_filter(
        state_56=st, raw_action_16=act, prev_cmd_16=prev, dt_s=0.04, infer_rtt_ms=195.0
    )
    assert r3.safe is False
    assert r3.reason.startswith("E_INFER_TIMEOUT(streak=3")

    # Fresh fast inference DOES reset _timeout_streak cleanly.
    guard.reset()
    guard.check_and_filter(
        state_56=st, raw_action_16=act, prev_cmd_16=prev, dt_s=0.04, infer_rtt_ms=180.0
    )
    assert guard._timeout_streak == 1
    r_ok = guard.check_and_filter(
        state_56=st,
        raw_action_16=act,
        prev_cmd_16=prev,
        dt_s=0.04,
        infer_rtt_ms=25.0,
        reused_action_chunk=False,
    )
    assert r_ok.safe is True and guard._timeout_streak == 0

    # End-to-end verification in run_station_episode: slow replans MUST NOT commit rejected
    # chunks (preventing execution of stale chunk[1..]), tripping E_INFER_TIMEOUT(streak=3)
    # after 3 consecutive slow replans (steps 0, 1, 2).
    class _SlowReplanClient:
        def __init__(self, url: str, timeout_s: float = 2.0) -> None:
            _ = url, timeout_s

        def connect(
            self,
            *,
            validate_6214: bool = True,
            expected_hz: int = 25,
            expected_contract_version: str | None = None,
        ) -> dict[str, Any]:
            _ = expected_contract_version
            hs = _valid_handshake(control_hz=expected_hz)
            if validate_6214:
                deploy.validate_server_handshake(hs, expected_control_hz=expected_hz)
            return hs

        def reset(self, episode_id: str, task_prompt: str = "") -> dict[str, Any]:
            _ = episode_id, task_prompt
            return {"ok": True}

        def infer(self, **kwargs: Any) -> tuple[np.ndarray, float, dict[str, Any]]:
            _ = kwargs
            fake_clock["t"] += 0.18
            return np.full((5, 16), 0.25, dtype=np.float32), 180.0, {"ok": True}

        def close(self, *, send_stop: bool = True) -> None:
            _ = send_stop

    monkeypatch.setattr(deploy, "MsgPackPolicyClient", _SlowReplanClient)
    rec_to = deploy.run_station_episode(
        server_url="ws://fake",
        mode="shadow",
        out_dir=tmp_path,
        episode_id="ep_timeout_streak_reuse",
        max_steps=20,
        replan_interval=5,
        mock_ros=True,
    )
    assert rec_to["soft_stopped"] is True
    assert (
        rec_to["steps_executed"] == 3
    )  # steps 0, 1, 2 slow -> never commits rejected chunk
    assert rec_to["safety_trips"][0]["reason"].startswith("E_INFER_TIMEOUT(streak=3")


# ---------------------------------------------------------------------------
# 5. Pre-motion handshake validation (missing backend / inference_sha256)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "missing_key", ["backend", "inference_sha256", "weights_sha256"]
)
def test_handshake_missing_required_fields_aborts_before_motion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing_key: str
) -> None:
    bad_hs = _valid_handshake()
    del bad_hs[missing_key]
    with pytest.raises(deploy.HandshakeMismatchError, match=missing_key):
        deploy.validate_server_handshake(bad_hs)

    # Confirm run_station_episode aborts BEFORE instantiating station IO or publishing commands.
    io_instantiated = {"count": 0}

    class _BadHandshakeClient:
        def __init__(self, url: str, timeout_s: float = 2.0) -> None:
            _ = url, timeout_s

        def connect(
            self, *, validate_6214: bool = True, expected_hz: int = 25
        ) -> dict[str, Any]:
            if validate_6214:
                deploy.validate_server_handshake(
                    bad_hs, expected_control_hz=expected_hz
                )
            return bad_hs

        def close(self) -> None:
            pass

    class _SentinelIO(deploy.MockStationIO):
        def __init__(self, **kwargs: Any) -> None:
            io_instantiated["count"] += 1
            super().__init__(**kwargs)

    monkeypatch.setattr(deploy, "MsgPackPolicyClient", _BadHandshakeClient)
    monkeypatch.setattr(deploy, "MockStationIO", _SentinelIO)
    with pytest.raises(deploy.HandshakeMismatchError):
        deploy.run_station_episode(
            server_url="ws://fake",
            mode="live",
            out_dir=tmp_path,
            episode_id=f"ep_bad_{missing_key}",
            max_steps=5,
            mock_ros=True,
        )
    assert io_instantiated["count"] == 0


# ---------------------------------------------------------------------------
# 6. ROS2 Image.step padded row stride unpacks exact rows without diagonal skew
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("encoding", ["rgb8", "bgr8", "rgba8", "bgra8"])
def test_ros_image_step_stride_unpacks_without_skew(encoding: str) -> None:
    h, w = 12, 17
    channels = 3 if encoding in ("rgb8", "bgr8") else 4
    row_bytes = w * channels
    pad_bytes = 23  # non-aligned DMA row padding
    step = row_bytes + pad_bytes

    rng = np.random.default_rng(123)
    expected_rgb = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    raw_pixels = np.zeros((h, w, channels), dtype=np.uint8)
    if encoding == "rgb8":
        raw_pixels = expected_rgb.copy()
    elif encoding == "bgr8":
        raw_pixels = expected_rgb[:, :, ::-1].copy()
    elif encoding == "rgba8":
        raw_pixels[:, :, :3] = expected_rgb
        raw_pixels[:, :, 3] = 255
    else:
        raw_pixels[:, :, :3] = expected_rgb[:, :, ::-1]
        raw_pixels[:, :, 3] = 255

    padded = np.full((h, step), 0xAA, dtype=np.uint8)
    padded[:, :row_bytes] = raw_pixels.reshape(h, row_bytes)
    msg = types.SimpleNamespace(
        height=h, width=w, encoding=encoding, step=step, data=padded.tobytes()
    )
    unpacked = deploy.unpack_ros_image_rgb(msg)
    assert unpacked is not None
    assert unpacked.shape == (h, w, 3)
    np.testing.assert_array_equal(unpacked, expected_rgb)

    # Corrupted header (step < width * channels) must be rejected cleanly.
    bad_msg = types.SimpleNamespace(
        height=h, width=w, encoding=encoding, step=row_bytes - 1, data=padded.tobytes()
    )
    assert deploy.unpack_ros_image_rgb(bad_msg) is None


# ---------------------------------------------------------------------------
# 7. camR undistortion, stereo_params_0980.json metadata & non-double-undistortion, D405
# ---------------------------------------------------------------------------
def test_stereo_camR_0980_fov_and_d405_undistortion() -> None:
    # 7a. stereo_params_0980.json explicit dimensions & raw-fisheye undistortion metadata
    raw_0980 = json.loads(STEREO_0980_JSON.read_text(encoding="utf-8"))
    assert raw_0980["width"] == 1920
    assert raw_0980["height"] == 1536
    assert raw_0980["publish_is_rectified"] is False
    assert "fov_note" in raw_0980 and "90.06" in raw_0980["fov_note"]
    assert raw_0980["camL"]["width"] == 1920 and raw_0980["camL"]["height"] == 1536
    assert raw_0980["camR"]["width"] == 1920 and raw_0980["camR"]["height"] == 1536
    assert raw_0980["camL"]["fy"] == pytest.approx(1016.0127589689, rel=1e-9)
    assert raw_0980["publish_params"]["fy"] == pytest.approx(
        767.2204080459876, rel=1e-9
    )

    # 7b. camR undistortion uses camR intrinsics/distortion (distinct from camL!) on BOTH loaders
    u_r_mcap = mcap_loader.StereoLeftUndistorter.from_json(
        STEREO_6214_JSON, cam_key="camR"
    )
    u_l_mcap = mcap_loader.StereoLeftUndistorter.from_json(
        STEREO_6214_JSON, cam_key="camL"
    )
    u_default_6214 = mcap_loader.StereoLeftUndistorter.from_json(STEREO_6214_JSON)
    assert u_default_6214.cam_key == "camR"  # 6214 Probe-4 proven swapped intrinsics
    assert not np.allclose(u_r_mcap.dist, u_l_mcap.dist)
    assert not np.allclose(u_r_mcap.k_raw, u_l_mcap.k_raw)

    # Synthetic 1280x720 checkerboard grid: camR and camL remaps must differ meaningfully.
    yy, xx = np.mgrid[0:720, 0:1280]
    grid_rgb = np.stack(
        [
            (((xx // 32) + (yy // 32)) % 2 * 220).astype(np.uint8),
            ((xx * 255) // 1280).astype(np.uint8),
            ((yy * 255) // 720).astype(np.uint8),
        ],
        axis=-1,
    )
    out_r = u_r_mcap.undistort(grid_rgb)
    out_l = u_l_mcap.undistort(grid_rgb)
    assert (
        float(np.mean(np.abs(out_r.astype(np.float32) - out_l.astype(np.float32))))
        > 2.0
    )

    # Same camR vs camL distinction in station_deploy_6214.StereoLeftStationUndistorter
    st_r = deploy.StereoLeftStationUndistorter(STEREO_6214_JSON, cam_key="camR")
    st_l = deploy.StereoLeftStationUndistorter(STEREO_6214_JSON, cam_key="camL")
    st_def = deploy.StereoLeftStationUndistorter(STEREO_6214_JSON)
    assert st_def.cam_key == "camR"
    assert st_r.dist is not None and st_l.dist is not None
    assert not np.allclose(st_r.dist, st_l.dist)
    assert (
        float(
            np.mean(
                np.abs(
                    st_r.process(grid_rgb).astype(np.float32)
                    - st_l.process(grid_rgb).astype(np.float32)
                )
            )
        )
        > 1.0
    )

    # 7c. 0980 default raw fisheye stream: 1920x1536, camL -> 90.06 deg FOV, active undistortion;
    # explicit input_is_rectified=True still bypasses undistortion (zero double-undistortion).
    u_0980_def = mcap_loader.StereoLeftUndistorter.from_json(STEREO_0980_JSON)
    assert u_0980_def.raw_size == (1920, 1536)
    assert u_0980_def.cam_key == "camL"
    assert u_0980_def.input_is_rectified is False
    assert u_0980_def.full_fovy_deg == pytest.approx(90.06, abs=0.05)
    img_0980 = np.random.default_rng(7).integers(
        0, 255, size=(1536, 1920, 3), dtype=np.uint8
    )
    out_0980_def = u_0980_def.undistort(img_0980)
    assert (
        float(
            np.mean(
                np.abs(out_0980_def.astype(np.float32) - img_0980.astype(np.float32))
            )
        )
        > 5.0
    )

    u_0980_rect = mcap_loader.StereoLeftUndistorter.from_json(
        STEREO_0980_JSON, input_is_rectified=True
    )
    assert u_0980_rect.input_is_rectified is True
    assert u_0980_rect.full_fovy_deg == pytest.approx(90.06, abs=0.05)
    np.testing.assert_array_equal(u_0980_rect.undistort(img_0980), img_0980)

    st_0980_def = deploy.StereoLeftStationUndistorter(
        STEREO_0980_JSON, top_crop_frac=0.0, bottom_crop_frac=0.0, side_crop_frac=0.0
    )
    assert st_0980_def.raw_size == (1920, 1536)
    assert st_0980_def.cam_key == "camL"
    assert st_0980_def.input_is_rectified is False
    assert st_0980_def.full_fovy_deg == pytest.approx(90.06, abs=0.05)

    st_0980_rect = deploy.StereoLeftStationUndistorter(
        STEREO_0980_JSON,
        top_crop_frac=0.0,
        bottom_crop_frac=0.0,
        side_crop_frac=0.0,
        input_is_rectified=True,
    )
    assert st_0980_rect.input_is_rectified is True
    assert st_0980_rect.full_fovy_deg == pytest.approx(90.06, abs=0.05)
    np.testing.assert_array_equal(st_0980_rect.process(img_0980), img_0980)

    # 7d. 0980 raw distorted stream with use_publish_params_fov=True matches 90.06 deg (not 74.17 deg)
    u_0980_raw = mcap_loader.StereoLeftUndistorter.from_json(
        STEREO_0980_JSON,
        cam_key="camR",
        input_is_rectified=False,
        use_publish_params_fov=True,
    )
    assert u_0980_raw.cam_key == "camR"
    assert u_0980_raw.raw_size == (1920, 1536)
    assert u_0980_raw.full_fovy_deg == pytest.approx(90.06, abs=0.05)

    # 7e. Optional D405 wrist camera undistorter from wrist_intrinsics_6214.json
    d405_l = mcap_loader.D405WristUndistorter.from_json(
        WRIST_6214_JSON, cam_name="L_wrist_cam"
    )
    d405_r = mcap_loader.D405WristUndistorter.from_json(
        WRIST_6214_JSON, cam_name="R_wrist_cam"
    )
    assert d405_l.raw_size == (640, 480)
    assert d405_l.full_fovy_deg == pytest.approx(62.82, abs=0.1)
    assert d405_r.full_fovy_deg == pytest.approx(62.82, abs=0.1)
    wrist_img = np.random.default_rng(11).integers(
        0, 255, size=(480, 640, 3), dtype=np.uint8
    )
    undist_w = d405_l.undistort(wrist_img)
    assert undist_w.shape == (480, 640, 3)
    assert undist_w.dtype == np.uint8


# ---------------------------------------------------------------------------
# 8. Gravity FF tau_ff (droop >130 mm -> <15 mm), smooth dq, & joint safety clamps
# ---------------------------------------------------------------------------
def test_gravity_ff_reduces_droop_plus_vel_ff_and_joint_clamps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q_outstretched = np.array(
        [
            0.85,
            -0.35,
            0.15,
            -0.55,
            0.0,
            -0.20,
            0.0,
            -0.85,
            -0.35,
            -0.15,
            -0.55,
            0.0,
            0.20,
            0.0,
        ],
        dtype=np.float64,
    )

    # Analytical pure-NumPy gravity FF must agree with MuJoCo mj_rne to < 1e-3 Nm.
    tau_analytical = deploy.compute_arm_gravity_ff(q_outstretched, use_mujoco=False)
    tau_mujoco = deploy.compute_arm_gravity_ff(q_outstretched, use_mujoco=True)
    np.testing.assert_allclose(tau_analytical, tau_mujoco, atol=1e-3)
    assert (
        float(np.max(np.abs(tau_analytical))) > 5.0
    )  # non-trivial shoulder/elbow gravity load
    assert np.all(
        np.abs(tau_analytical) <= np.asarray(deploy.PHASE4_ARM_TORQUE_LIMIT_14) + 1e-9
    )

    # Full MuJoCo dynamic settle test at kp=150: tau=0 (>130 mm droop) vs tau_ff (<15 mm droop).
    params = SysIdParams(
        controller_mode="mit_phase4",
        robot_only=True,
        arm_mass_scale=1.0,
        damping_7=(0.5,) * 7,
        frictionloss_7=(0.0,) * 7,
    )
    b = build_real2sim_model(params, scene_xml=DEFAULT_ROBOT_XML)
    m, d = b.model, b.data
    kp = np.asarray(deploy.PHASE4_ARM_KP_14, dtype=np.float64)
    kd = np.asarray(deploy.PHASE4_ARM_KD_14, dtype=np.float64)
    lim = np.asarray(deploy.PHASE4_ARM_TORQUE_LIMIT_14, dtype=np.float64)

    def _run_droop(use_ff: bool) -> tuple[float, float]:
        mujoco.mj_resetData(m, d)
        d.qpos[b.arm_qadr] = q_outstretched
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        g_torso = d.qfrc_bias.copy()
        for jid, aid in b.non_arm_act_id.items():
            kp_t = max(float(m.actuator_gainprm[aid, 0]), 1.0)
            d.ctrl[aid] = float(
                d.qpos[b.joint_qadr[jid]] + g_torso[b.joint_vadr[jid]] / kp_t
            )
        tcp_l0 = d.site_xpos[b.tcp_site_id["L"]].copy()
        tcp_r0 = d.site_xpos[b.tcp_site_id["R"]].copy()
        for _ in range(750):
            mujoco.mj_step1(m, d)
            q = d.qpos[b.arm_qadr]
            dq = d.qvel[b.arm_vadr]
            tau_ff = (
                deploy.compute_arm_gravity_ff(
                    q_outstretched, q_torso_4=d.qpos[b.joint_qadr[:4]]
                )
                if use_ff
                else np.zeros(14, dtype=np.float64)
            )
            d.ctrl[b.arm_act_id] = np.clip(
                kp * (q_outstretched - q) - kd * dq + tau_ff, -lim, lim
            )
            mujoco.mj_step2(m, d)
        return (
            float(np.linalg.norm(d.site_xpos[b.tcp_site_id["L"]] - tcp_l0)) * 1000.0,
            float(np.linalg.norm(d.site_xpos[b.tcp_site_id["R"]] - tcp_r0)) * 1000.0,
        )

    droop_no_ff_l, droop_no_ff_r = _run_droop(use_ff=False)
    droop_ff_l, droop_ff_r = _run_droop(use_ff=True)
    assert droop_no_ff_l > 130.0 and droop_no_ff_r > 130.0
    assert droop_ff_l < 15.0 and droop_ff_r < 15.0

    # Smooth clamped finite-diff dq: active in free air, cleanly zeroed when contact force >= 4 N.
    q_prev = q_outstretched.copy()
    q_next = q_outstretched + 0.08
    dq_free = deploy.compute_smooth_clamped_dq(
        q_next, q_prev, dt_s=0.04, ft_l_norm_n=1.0, ft_r_norm_n=1.0
    )
    np.testing.assert_allclose(dq_free, np.full(14, 2.0), atol=1e-6)

    dq_contact_l = deploy.compute_smooth_clamped_dq(
        q_next, q_prev, dt_s=0.04, ft_l_norm_n=4.5, ft_r_norm_n=1.0
    )
    np.testing.assert_allclose(dq_contact_l[:7], np.zeros(7))
    np.testing.assert_allclose(dq_contact_l[7:], np.full(7, 2.0), atol=1e-6)

    # Joint & shoulder/elbow/wrist safety clamps.
    unsafe_q = np.array([4.0, 0.5, -4.0, 0.5, 4.0, 2.5, -3.0] * 2, dtype=np.float64)
    clamped_q = deploy.clamp_arm_joint_targets(unsafe_q)
    assert clamped_q[1] <= 0.10 + 1e-9  # shoulder_roll upper bound
    assert clamped_q[3] <= 0.02 + 1e-9  # elbow_roll hyper-extension guard
    assert clamped_q[5] <= 1.62 + 1e-9  # wrist_pitch bound
    assert clamped_q[6] >= -1.98 - 1e-9  # wrist_roll bound
    pocketknife_q = np.zeros(14, dtype=np.float64)
    pocketknife_q[3] = -2.60
    pocketknife_q[10] = -2.60
    clamped_pk = deploy.clamp_arm_joint_targets(pocketknife_q)
    assert clamped_pk[3] >= -2.35 - 1e-9 and clamped_pk[10] >= -2.35 - 1e-9

    # Verify Ros2StationIO6214.publish_cmd actually publishes non-zero tau_ff & clamped dq/q,
    # and hold_current_pose holds with non-zero tau_ff & zero dq (never dropping torque).
    _, pubs, _, _ = _install_fake_ros2(monkeypatch)
    guard = deploy.HardwareSafetyGuard(mode="live")
    io = deploy.Ros2StationIO6214(
        mode="live", guard=guard, stereo_calib_json=STEREO_6214_JSON
    )
    try:
        cmd16 = np.concatenate([q_next, [0.5, 0.5]]).astype(np.float32)
        io.publish_cmd(
            cmd16, prev_cmd_14=q_prev, dt_s=0.04, ft_l_norm_n=0.5, ft_r_norm_n=5.0
        )
        arm_msgs = pubs["/robot/topic/rdap/mc/whole_body/cmd"]
        assert len(arm_msgs) == 1
        sent_tau = np.array([j.tau for j in arm_msgs[0].cmds], dtype=np.float64)
        sent_dq = np.array([j.dq for j in arm_msgs[0].cmds], dtype=np.float64)
        assert float(np.max(np.abs(sent_tau))) > 5.0
        np.testing.assert_allclose(sent_dq[:7], np.full(7, 2.0), atol=1e-5)
        np.testing.assert_allclose(sent_dq[7:], np.zeros(7), atol=1e-9)

        with io._lock:
            io._q20[4:18] = q_outstretched
        io.hold_current_pose()
        hold_msg = arm_msgs[-1]
        hold_tau = np.array([j.tau for j in hold_msg.cmds], dtype=np.float64)
        hold_dq = np.array([j.dq for j in hold_msg.cmds], dtype=np.float64)
        assert float(np.max(np.abs(hold_tau))) > 5.0
        np.testing.assert_allclose(hold_dq, np.zeros(14), atol=1e-9)
    finally:
        io.close()


# ---------------------------------------------------------------------------
# 9. Clean lazy imports in .venv-sim across ALL 17 real2sim/ modules + flexcomp F/T
# ---------------------------------------------------------------------------
def test_all_seventeen_real2sim_modules_import_cleanly_and_use_flexcomp_ft() -> None:
    real2sim_dir = REPO_ROOT / "feibian" / "tank_deflash" / "real2sim"
    mod_names = sorted(
        f"feibian.tank_deflash.real2sim.{p.stem}"
        for p in real2sim_dir.glob("*.py")
        if p.name != "__init__.py"
    )
    assert len(mod_names) >= 21, (
        f"Expected at least 21 real2sim modules, found {len(mod_names)}"
    )
    loaded = {}
    for mod_name in mod_names:
        loaded[mod_name] = importlib.import_module(mod_name)
        assert loaded[mod_name] is not None

    # Confirm run_compliant_contact_calib wires Wave-A1a's flexcomp-aware gravity-free F/T reader.
    rc = loaded["feibian.tank_deflash.real2sim.run_compliant_contact_calib"]
    assert rc.read_sim_ft_wrench_gravity_free is read_sim_ft_wrench_gravity_free

    # Confirm eval_policy_closed_loop._extract_state_56 returns valid 56D state via wrist_sensors().
    from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, TaskConfig

    ep_mod = loaded["feibian.tank_deflash.real2sim.eval_policy_closed_loop"]
    with TankDeflashTask(
        TaskConfig(gripper_mode="lpg300_latest", controller_mode="mit_phase4")
    ) as task:
        task.reset(seed=1, randomize=False)
        task.tare_wrists(0.05)
        st, ft_max, wrist_tau, _ = ep_mod._extract_state_56(task)
        assert st.shape == (deploy.EXPECTED_STATE_DIM,)
        assert np.all(np.isfinite(st))
        assert ft_max < 2.0
        assert wrist_tau >= 0.0


# ---------------------------------------------------------------------------
# 10. Batch 1 P0 regressions: TaskConfig 77cm, station crops, deploy safety, rigid XML
# ---------------------------------------------------------------------------
def test_batch1_p0_regressions_task_config_crops_and_rigid_xml(tmp_path: Path) -> None:
    from feibian.tank_deflash.real2sim.run_sysid import (
        build_mass_compensated_rigid_tank_xml,
    )
    from feibian.tank_deflash.tank_deflash_task import TaskConfig

    # 1. TaskConfig("lpg300_77cm_front") resolves 77cm scene & enables momentum-conserving adhesion.
    cfg77 = TaskConfig(gripper_mode="lpg300_77cm_front")
    assert cfg77.scene_xml.endswith("scene_77cm_front/tank_deflash_77cm_front.xml")
    assert cfg77.table_friction_range == (0.11, 0.18)
    assert cfg77.adhesion_momentum_conserving is True

    # 2. Single calib dir & station-isolated crop fracs + real_sensor_env_on_tool canonical frame.
    assert not (
        REPO_ROOT / "feibian" / "tank_deflash" / "batch_datagen" / "calib"
    ).exists()
    vla77 = load_vla_contract_config(station=StationKind.FRONT_77CM)
    vla95 = load_vla_contract_config(station=StationKind.FRONT_95CM)
    assert (
        vla77.stereo_top_crop_frac,
        vla77.stereo_bottom_crop_frac,
        vla77.stereo_side_crop_frac,
    ) == (
        0.28,
        0.0,
        0.298,
    )
    assert (
        vla95.stereo_top_crop_frac,
        vla95.stereo_bottom_crop_frac,
        vla95.stereo_side_crop_frac,
    ) == (
        0.15,
        0.10,
        0.0,
    )
    assert vla77.ft_canonical_frame == "real_sensor_env_on_tool"
    assert vla95.ft_canonical_frame == "real_sensor_env_on_tool"

    # 3. 0980 StereoLeftStationUndistorter preserves 5:3 landscape aspect with bottom_crop_frac=0.10.
    und0980 = deploy.StereoLeftStationUndistorter(
        STEREO_0980_JSON, top_crop_frac=0.15, bottom_crop_frac=0.10, side_crop_frac=0.0
    )
    raw0980 = np.zeros((1536, 1920, 3), dtype=np.uint8)
    cropped = und0980.process(raw0980)
    assert cropped.shape == (1152, 1920, 3)

    # 4. build_mass_compensated_rigid_tank_xml compiles 95cm_front & 77cm_front with 9.1 kg tank.
    for rel in (
        "feibian/tank_deflash/assets/scene_95cm_front/tank_deflash_95cm_front.xml",
        "feibian/tank_deflash/assets/scene_77cm_front/tank_deflash_77cm_front.xml",
    ):
        src = REPO_ROOT / rel
        dst = tmp_path / f"rigid_{src.name}"
        build_mass_compensated_rigid_tank_xml(src, dst)
        m = mujoco.MjModel.from_xml_path(str(dst))
        assert abs(float(m.body("tank").mass[0]) - 9.1) < 1e-3


def test_batch1_deploy_shoulder_elbow_limits_and_async_estop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Shoulder/elbow torque limits + distinct E_ESTOP_HEARTBEAT_STALE vs E_PHYSICAL_ESTOP.
    guard = deploy.HardwareSafetyGuard(deploy.StationSafetyConfig())
    st = np.zeros(56, dtype=np.float32)
    act = np.zeros(16, dtype=np.float32)
    prev = np.zeros(16, dtype=np.float32)

    st_sh = st.copy()
    st_sh[28] = 55.0
    res_sh = guard.check_and_filter(
        state_56=st_sh, raw_action_16=act, prev_cmd_16=prev, dt_s=0.04
    )
    assert not res_sh.safe and "SHOULDER" in res_sh.reason

    guard.reset()
    st_el = st.copy()
    st_el[30] = 48.0
    res_el = guard.check_and_filter(
        state_56=st_el, raw_action_16=act, prev_cmd_16=prev, dt_s=0.04
    )
    assert not res_el.safe and "ELBOW" in res_el.reason

    guard.reset()
    res_stale = guard.check_and_filter(
        state_56=st,
        raw_action_16=act,
        prev_cmd_16=prev,
        dt_s=0.04,
        physical_estop=True,
        estop_heartbeat_ok=False,
    )
    assert not res_stale.safe and res_stale.reason == "E_ESTOP_HEARTBEAT_STALE"

    # 2. Unified 2.1-batch-datagen (28D) handshake accepted, mismatched combos rejected.
    hs21 = _valid_handshake(
        contract_version="2.1-batch-datagen",
        state_dim=28,
        cameras=["cam_high", "wrist_left", "wrist_right"],
    )
    deploy.validate_server_handshake(hs21, expected_control_hz=25)
    with pytest.raises(deploy.HandshakeMismatchError):
        deploy.validate_server_handshake(
            _valid_handshake(contract_version="2.1-batch-datagen", state_dim=56),
            expected_control_hz=25,
        )

    # 3. Non-blocking async RPC catches physical E-stop during a 1.0 s hanging server in < 200 ms.
    import threading

    stop_evt = threading.Event()
    t0 = time.monotonic()

    class _HangingClient:
        def __init__(self, url: str, timeout_s: float = 2.0) -> None:
            _ = url, timeout_s

        def connect(
            self,
            *,
            validate_6214: bool = True,
            expected_hz: int = 25,
            expected_contract_version: str | None = None,
        ) -> dict[str, Any]:
            _ = validate_6214, expected_contract_version
            return _valid_handshake(control_hz=expected_hz)

        def reset(self, episode_id: str, task_prompt: str = "") -> dict[str, Any]:
            _ = episode_id, task_prompt
            return {"ok": True}

        def infer(self, **kwargs: Any) -> tuple[np.ndarray, float, dict[str, Any]]:
            _ = kwargs
            stop_evt.wait(timeout=1.0)
            return np.zeros((5, 16), dtype=np.float32), 1000.0, {"ok": True}

        def close(self, *, send_stop: bool = True) -> None:
            _ = send_stop
            stop_evt.set()

    class _EstopDuringHangIO(deploy.MockStationIO):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.hold_calls = 0

        def check_health(self, now: float | None = None) -> dict[str, Any]:
            h = super().check_health(now=now)
            if (time.monotonic() - t0) >= 0.035:
                h["estop_active"] = True
            return h

        def hold_current_pose(self) -> None:
            self.hold_calls += 1
            super().hold_current_pose()

    io_ref: list[_EstopDuringHangIO] = []

    def _make_io(*args: Any, **kwargs: Any) -> _EstopDuringHangIO:
        inst = _EstopDuringHangIO(*args, **kwargs)
        io_ref.append(inst)
        return inst

    monkeypatch.setattr(deploy, "MsgPackPolicyClient", _HangingClient)
    monkeypatch.setattr(deploy, "MockStationIO", _make_io)
    t_start = time.monotonic()
    rec = deploy.run_station_episode(
        server_url="ws://fake",
        mode="shadow",
        out_dir=tmp_path,
        episode_id="ep_async_hang_estop",
        max_steps=20,
        replan_interval=5,
        mock_ros=True,
    )
    elapsed_s = time.monotonic() - t_start
    assert rec["soft_stopped"] is True
    assert rec["safety_trips"][0]["reason"] == "E_PHYSICAL_ESTOP"
    assert elapsed_s < 0.4, f"Blocking RPC delayed E-stop reaction: {elapsed_s:.3f}s"
    assert io_ref[0].hold_calls == 1


def test_batch1_orchestrator_custom_gate_and_branch_merge() -> None:
    from feibian.tank_deflash.batch_datagen.orchestrator import (
        _compute_safety_envelope_ok,
        _merge_branch_rollout,
    )

    # Custom gate spec (85 N) respected by _compute_safety_envelope_ok.
    fake_tape = types.SimpleNamespace(
        sim_time=np.array([0.02, 0.04], dtype=np.float64),
        ft_ext_L=np.zeros((2, 6), dtype=np.float32),
        ft_ext_R=np.zeros((2, 6), dtype=np.float32),
        tau_arm=np.zeros((2, 14), dtype=np.float32),
        spec_json="",
        spec=types.SimpleNamespace(skill="peel_long_fixed"),
    )
    metrics = {
        "peak_ext_force_max": 80.0,
        "peak_brace_force_n": 30.0,
        "peak_tank_tilt_deg": 0.5,
    }
    assert (
        _compute_safety_envelope_ok(
            fake_tape, metrics, QualityGateSpec(max_single_arm_ext_force_n=75.0)
        )
        is False
    )
    assert (
        _compute_safety_envelope_ok(
            fake_tape, metrics, QualityGateSpec(max_single_arm_ext_force_n=85.0)
        )
        is True
    )
    assert (
        _compute_safety_envelope_ok(
            fake_tape,
            {**metrics, "peak_ext_force_max": 30.0, "camera_flash_peak_n": 4.5},
            QualityGateSpec(max_camera_flash_peak_n=3.0),
        )
        is False
    )

    # _merge_branch_rollout prefers base_result init_qpos/qvel/eq_active.
    base_res = types.SimpleNamespace(
        success=True,
        steps=[{"s": 0}],
        metrics={"k": 1},
        init_qpos=np.array([1.0]),
        init_qvel=np.array([2.0]),
        init_eq_active=np.array([1]),
        init_snapshot=None,
        init_state_pre0=None,
        failure_reason="",
        branch_snapshot=None,
    )
    branch_res = types.SimpleNamespace(
        success=True,
        steps=[{"s": 1}],
        metrics={"k": 2},
        init_qpos=np.array([9.0]),
        init_qvel=np.array([8.0]),
        init_eq_active=np.array([0]),
        init_snapshot=None,
        init_state_pre0=None,
        failure_reason="",
        branch_snapshot=None,
    )
    branch_spec = types.SimpleNamespace(
        episode_id=101, parent_episode_id=100, branch_index=1
    )
    merged = _merge_branch_rollout(base_res, branch_res, branch_spec)
    np.testing.assert_array_equal(merged["init_qpos"], np.array([1.0]))
    np.testing.assert_array_equal(merged["init_qvel"], np.array([2.0]))
    np.testing.assert_array_equal(merged["init_eq_active"], np.array([1]))


def test_0980_calibration_artifacts_pure_mcap_and_sysid_delay() -> None:
    """Verify 0980 calibration JSONs, pure-Python MCAP reader, and SysID delay handling."""
    import struct

    from feibian.tank_deflash.real2sim import mcap_loader, run_sysid, vla_contract

    # 1. Pure-Python uncompressed MCAP reader round-trip on minimal synthetic MCAP bytes.
    def _rec(op: int, body: bytes) -> bytes:
        return struct.pack("<BQ", op, len(body)) + body

    def _mstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<I", len(b)) + b

    ch_body = (
        struct.pack("<HH", 1, 0)
        + _mstr("/test/topic")
        + _mstr("cdr")
        + struct.pack("<I", 0)
    )
    msg_body = struct.pack("<HIQQ", 1, 0, 123456789, 123456789) + b"hello"
    inner = _rec(0x04, ch_body) + _rec(0x05, msg_body)
    chunk_body = (
        struct.pack("<QQQI", 0, 0, len(inner), 0)
        + _mstr("")
        + struct.pack("<Q", len(inner))
        + inner
    )
    raw_mcap = (
        b"\x89MCAP0\r\n"
        + _rec(0x06, chunk_body)
        + _rec(0x0F, struct.pack("<I", 0))
        + b"\x89MCAP0\r\n"
    )
    msgs = list(mcap_loader._iter_uncompressed_mcap_messages(raw_mcap))
    assert len(msgs) == 1
    assert msgs[0][0] == "/test/topic"
    assert msgs[0][1] == 123456789
    assert bytes(msgs[0][2]) == b"hello"

    # 2. Generated 0980 calibration JSONs satisfy physical & schema invariants.
    calib_dir = REPO_ROOT / "feibian" / "tank_deflash" / "real2sim" / "calib"
    ft_0980_path = calib_dir / "ft_gravity_0980.json"
    sysid_0980_path = calib_dir / "real2sim_0980_calibrated.json"
    priors_0980_path = calib_dir / "round2_0980_priors.json"
    ft_0980 = json.loads(ft_0980_path.read_text(encoding="utf-8"))
    sysid_0980 = json.loads(sysid_0980_path.read_text(encoding="utf-8"))
    priors_0980 = json.loads(priors_0980_path.read_text(encoding="utf-8"))

    for side in ("L", "R"):
        entry = ft_0980[side]
        r_mat = np.asarray(entry["R_sensor_from_mjsite"], dtype=np.float64)
        assert float(np.linalg.det(r_mat)) == pytest.approx(1.0, abs=1e-3)
        assert 1.5 <= float(entry["m_tool_kg"]) <= 3.0
        assert float(entry["blind_force_res_p50_N"]) < 1.5

    # Verify compensate_real_ft_gravity consumes ft_gravity_0980.json cleanly.
    t_g = np.linspace(0.0, 0.2, 10)
    q_g = np.zeros((10, 20), dtype=np.float64)
    w_g = np.zeros((10, 6), dtype=np.float64)
    net_l, ok_l = vla_contract.compensate_real_ft_gravity(t_g, q_g, w_g, "L", ft_0980)
    assert ok_l is True and net_l.shape == (10, 6)

    assert 0.002 <= float(sysid_0980["identified_transport_delay_s"]) <= 0.015
    assert all(float(v) < 0.5 for v in sysid_0980["s3_params"]["armature_7"])
    assert priors_0980["gravity_compensated"] is True
    assert int(priors_0980["n_valid"]) == 40

    # 3. unpack_sysid_vector preserves arm_transport_delay_s.
    p_u, _ = run_sysid.unpack_sysid_vector(
        np.array([1.0, 1.0, 0.5, 1.5, 1.0, 0.8, 0.12, 0.08, 0.03, 1.0, 1.0]),
        1.06,
        np.zeros(14),
        arm_transport_delay_s=0.007,
    )
    assert p_u.arm_transport_delay_s == pytest.approx(0.007, abs=1e-9)


# ---------------------------------------------------------------------------
# 14. Phase 1: Policy server dual-contract, scene builders & OpenPI DataConfig
# ---------------------------------------------------------------------------
def test_phase1_policy_server_openpi_dataconfig_and_scene_builders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ast
    import io
    import types

    from PIL import Image as PILImage

    from feibian.tank_deflash import build_77cm_front_scene, build_95cm_front_scene
    from feibian.tank_deflash.real2sim import policy_server

    assert callable(build_95cm_front_scene.build_front_robot_xml)
    assert callable(build_77cm_front_scene.build_77cm_front_scene)

    c2b_script = (
        REPO_ROOT / "feibian" / "夹爪" / "assembled" / "build_c2b_camera_brackets.py"
    )
    assert c2b_script.is_file()
    ast.parse(c2b_script.read_text(encoding="utf-8"))

    # 1. CruzrPolicyServer + DummyEchoPolicy supports both 2.0 (56D) and 2.1 (28D) contracts.
    buf = io.BytesIO()
    PILImage.fromarray(np.zeros((224, 224, 3), dtype=np.uint8)).save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    for version, state_dim, cams, grip_idx in (
        (
            policy_server.CONTRACT_VERSION_20,
            56,
            policy_server.CAMERAS_20,
            slice(42, 44),
        ),
        (
            policy_server.CONTRACT_VERSION_21,
            28,
            policy_server.CAMERAS_21,
            slice(14, 16),
        ),
    ):
        spec = policy_server.ServerContractSpec.for_contract(version, control_hz=25)
        srv = policy_server.CruzrPolicyServer(
            policy=policy_server.DummyEchoPolicy(chunk_len=25, mode="hold"),
            spec=spec,
        )
        hs = srv.handle_request({"type": "handshake"})
        assert hs["ok"] is True
        assert hs["contract_version"] == version
        assert hs["state_dim"] == state_dim
        assert tuple(hs["cameras"]) == cams

        rst = srv.handle_request(
            {"type": "reset", "episode_id": "ep_test", "task_prompt": "peel flash"}
        )
        assert rst["ok"] is True

        st = np.zeros(state_dim, dtype=np.float32)
        st[:14] = np.linspace(-0.2, 0.2, 14, dtype=np.float32)
        st[grip_idx] = np.array([0.25, 0.75], dtype=np.float32)
        resp = srv.handle_request(
            {
                "type": "infer",
                "step": 0,
                "state": st.tobytes(),
                "image_encoding": "jpeg",
                "images": dict.fromkeys(cams, jpeg_bytes),
                "task_prompt": "peel flash",
            }
        )
        assert resp["ok"] is True, resp
        chunk = np.asarray(resp["action_chunk"], dtype=np.float32)
        assert chunk.shape == (25, 16)
        assert np.all(np.isfinite(chunk))
        np.testing.assert_allclose(chunk[0, :14], st[:14], atol=1e-6)
        np.testing.assert_allclose(chunk[0, 14:16], [0.25, 0.75], atol=1e-6)

    # 2. SFT YAML + registered OpenPI DataConfig names & transform shapes stay aligned.
    sft_yaml = (
        REPO_ROOT
        / "examples"
        / "sft"
        / "config"
        / "cruzr6214_deflash_sft_openpi_pi05.yaml"
    )
    yaml_text = sft_yaml.read_text(encoding="utf-8")
    assert "config_name: pi05_cruzr6214_deflash" in yaml_text
    assert "num_action_chunks: 25" in yaml_text
    assert "action_dim: 16" in yaml_text

    dataconfig_init = (
        REPO_ROOT
        / "rlinf"
        / "models"
        / "embodiment"
        / "openpi"
        / "dataconfig"
        / "__init__.py"
    )
    init_src = dataconfig_init.read_text(encoding="utf-8")
    ast.parse(init_src)
    assert 'name="pi05_cruzr6214_deflash"' in init_src
    assert 'name="pi05_cruzr0980_deflash"' in init_src

    dc_path = (
        REPO_ROOT
        / "rlinf"
        / "models"
        / "embodiment"
        / "openpi"
        / "dataconfig"
        / "cruzr_deflash_dataconfig.py"
    )
    ast.parse(dc_path.read_text(encoding="utf-8"))

    # Execute CruzrDeflashInputs / CruzrDeflashOutputs directly (stubbing openpi/einops if absent).
    if "openpi" not in sys.modules:
        fake_openpi = types.ModuleType("openpi")
        fake_transforms = types.ModuleType("openpi.transforms")
        fake_transforms.DataTransformFn = object
        fake_openpi.transforms = fake_transforms
        monkeypatch.setitem(sys.modules, "openpi", fake_openpi)
        monkeypatch.setitem(sys.modules, "openpi.transforms", fake_transforms)
    if "einops" not in sys.modules:
        fake_einops = types.ModuleType("einops")
        fake_einops.rearrange = lambda arr, pattern: np.transpose(arr, (1, 2, 0))
        monkeypatch.setitem(sys.modules, "einops", fake_einops)

    spec_mod = importlib.util.spec_from_file_location(
        "_test_cruzr_deflash_policy",
        REPO_ROOT
        / "rlinf"
        / "models"
        / "embodiment"
        / "openpi"
        / "policies"
        / "cruzr_deflash_policy.py",
    )
    assert spec_mod is not None and spec_mod.loader is not None
    pol_mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(pol_mod)

    inp_tf = pol_mod.CruzrDeflashInputs()
    out_tf = pol_mod.CruzrDeflashOutputs()
    img_chw = np.zeros((3, 224, 224), dtype=np.uint8)
    st56 = np.arange(56, dtype=np.float32)
    sample = inp_tf(
        {
            "observation/state": st56,
            "observation/cam_high": img_chw,
            "observation/wrist_left": img_chw,
            "observation/wrist_right": img_chw,
            "actions": np.ones((25, 16), dtype=np.float32),
            "prompt": b"peel flash",
        }
    )
    assert sample["state"].shape == (28,)
    np.testing.assert_allclose(sample["state"][14:16], [42.0, 43.0])
    assert sample["image"]["base_0_rgb"].shape == (224, 224, 3)
    assert sample["actions"].shape == (25, 16)
    assert sample["prompt"] == "peel flash"

    decoded = out_tf({"actions": np.ones((25, 32), dtype=np.float32) * 0.5})
    assert decoded["actions"].shape == (25, 16)


# ---------------------------------------------------------------------------
# 15. Phase 2: 0980 calibrated dynamics & metal jaw solref=[0.008, 1.0]
# ---------------------------------------------------------------------------
def test_phase2_0980_dynamics_cutover_and_metal_jaw_solref() -> None:
    from feibian.tank_deflash.batch_datagen.config import ControlMode
    from feibian.tank_deflash.batch_datagen.env_adapter import CalibratedDeflashEnv
    from feibian.tank_deflash.real2sim.mit_controller import (
        build_real2sim_model,
        load_calibrated_sysid_params,
    )

    metal_names = (
        "L_jaw1_serrated_pad_col",
        "L_jaw1_hook_tip_col",
        "L_jaw1_root_col",
        "L_jaw1_shank_col",
        "R_jaw2_serrated_pad_col",
        "R_jaw2_hook_tip_col",
    )
    silicone_names = (
        "L_jaw1_silicone_flank_shank_col",
        "L_jaw1_silicone_bevel_col",
        "L_side_palm_pad_col",
        "R_jaw2_silicone_flank_pad_col",
        "R_jaw2_silicone_bevel_col",
    )

    env95 = CalibratedDeflashEnv(
        station=StationKind.FRONT_95CM, control_mode=ControlMode.MIT_PHASE4
    )
    try:
        assert env95.calib["calib_pack"] == "0980_95cm_c2b"
        assert env95.mit_params.arm_mass_scale == pytest.approx(1.0627, abs=1e-3)
        assert env95.mit_params.transport_lag_s == pytest.approx(0.007, abs=1e-6)
        assert env95._mit_delay_steps == 4
        assert all(float(v) < 0.25 for v in env95._mit_armature_7)
        assert len(env95._metal_jaw_gids) == 28
        assert len(env95._silicone_pad_gids) == 26
        for gname in metal_names:
            gid = mujoco.mj_name2id(env95.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            assert env95.model.geom_solref[gid, 0] == pytest.approx(0.008, abs=1e-6)
        for gname in silicone_names:
            gid = mujoco.mj_name2id(env95.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            assert env95.model.geom_solref[gid, 0] == pytest.approx(0.018, abs=1e-6)
    finally:
        env95.close()

    env77 = CalibratedDeflashEnv(
        station=StationKind.FRONT_77CM, control_mode=ControlMode.MIT_PHASE4
    )
    try:
        assert env77.calib["calib_pack"] == "6214_77cm"
        assert env77.mit_params.arm_mass_scale == pytest.approx(1.0908, abs=1e-3)
        assert env77.mit_params.transport_lag_s == pytest.approx(0.006, abs=1e-6)
        for gname in metal_names:
            gid = mujoco.mj_name2id(env77.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            assert env77.model.geom_solref[gid, 0] == pytest.approx(0.008, abs=1e-6)
    finally:
        env77.close()

    params_6214 = load_calibrated_sysid_params()
    b95 = build_real2sim_model(
        params_6214,
        scene_xml=REPO_ROOT
        / "feibian"
        / "tank_deflash"
        / "assets"
        / "scene_95cm_front"
        / "tank_deflash_95cm_front.xml",
    )
    for gname in metal_names:
        gid = mujoco.mj_name2id(b95.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        assert b95.model.geom_solref[gid, 0] == pytest.approx(0.008, abs=1e-6)
    for gname in silicone_names:
        gid = mujoco.mj_name2id(b95.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        assert b95.model.geom_solref[gid, 0] == pytest.approx(0.018, abs=1e-6)


# ---------------------------------------------------------------------------
# 16. Track A: OpenPI SFT YAMLs, CLI station crop isolation & 0980 closed-loop eval
# ---------------------------------------------------------------------------
def test_openpi_sft_yaml_configs_and_cli_station_propagation(tmp_path: Path) -> None:
    import yaml

    from feibian.tank_deflash.batch_datagen import cli

    for fname, expected_cfg in (
        ("cruzr6214_deflash_sft_openpi_pi05.yaml", "pi05_cruzr6214_deflash"),
        ("cruzr0980_deflash_sft_openpi_pi05.yaml", "pi05_cruzr0980_deflash"),
    ):
        ypath = REPO_ROOT / "examples" / "sft" / "config" / fname
        assert ypath.is_file(), f"Missing SFT config: {ypath}"
        data = yaml.safe_load(ypath.read_text(encoding="utf-8"))
        searchpath = data.get("hydra", {}).get("searchpath", [])
        assert any("examples/embodiment/config" in str(p) for p in searchpath), (
            f"{fname} missing embodiment config hydra.searchpath"
        )
        m = data["actor"]["model"]
        assert m["num_action_chunks"] == 25
        assert m["action_dim"] == 16
        assert m["add_value_head"] is False
        op = m["openpi"]
        assert op["task"] == "sft"
        assert op["config_name"] == expected_cfg
        assert op["num_images_in_input"] == 3
        assert op["action_horizon"] == 25
        assert op["discrete_state_input"] is True

    parser = cli.build_parser()
    args_95 = parser.parse_args(
        [
            "generate",
            "--out-dir",
            str(tmp_path / "o95"),
            "--station",
            "lpg300_95cm_front",
        ]
    )
    cfg_95 = cli._build_batch_config(args_95)
    assert cfg_95.vla_contract.stereo_top_crop_frac == pytest.approx(0.15, abs=1e-4)
    assert cfg_95.vla_contract.stereo_bottom_crop_frac == pytest.approx(0.10, abs=1e-4)
    assert cfg_95.vla_contract.stereo_side_crop_frac == pytest.approx(0.0, abs=1e-4)

    args_77 = parser.parse_args(
        [
            "generate",
            "--out-dir",
            str(tmp_path / "o77"),
            "--station",
            "lpg300_77cm_front",
        ]
    )
    cfg_77 = cli._build_batch_config(args_77)
    assert cfg_77.vla_contract.stereo_top_crop_frac == pytest.approx(0.28, abs=1e-4)
    assert cfg_77.vla_contract.stereo_bottom_crop_frac == pytest.approx(0.0, abs=1e-4)
    assert cfg_77.vla_contract.stereo_side_crop_frac == pytest.approx(0.298, abs=1e-4)


def test_eval_policy_closed_loop_0980_station_21_contract_smoke(
    tmp_path: Path,
) -> None:
    import asyncio
    import socket
    import threading

    import websockets

    from feibian.tank_deflash.real2sim.eval_policy_closed_loop import (
        evaluate_policy_closed_loop,
    )
    from feibian.tank_deflash.real2sim.policy_server import (
        CONTRACT_VERSION_21,
        CruzrPolicyServer,
        DummyEchoPolicy,
        ServerContractSpec,
    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    server = CruzrPolicyServer(
        DummyEchoPolicy(chunk_len=25, mode="hold"),
        spec=ServerContractSpec.for_contract(CONTRACT_VERSION_21),
    )
    ready = threading.Event()
    stop_box: dict[str, Any] = {}

    def _run_srv() -> None:
        async def _main() -> None:
            async with websockets.serve(server.ws_handler, "127.0.0.1", port):
                stop_ev = asyncio.Event()
                stop_box["loop"] = asyncio.get_running_loop()
                stop_box["stop"] = stop_ev
                ready.set()
                await stop_ev.wait()

        asyncio.run(_main())

    th = threading.Thread(target=_run_srv, daemon=True)
    th.start()
    assert ready.wait(timeout=5.0)
    try:
        summary = evaluate_policy_closed_loop(
            server_url=f"ws://127.0.0.1:{port}",
            out_dir=tmp_path / "eval_0980",
            suites=["id"],
            episodes_per_suite=1,
            max_steps=3,
            replan_interval=5,
            render_backend="filament",
            station="lpg300_95cm_front",
            skill="peel_long_fixed",
            contract_version=CONTRACT_VERSION_21,
        )
        assert summary["station"] == "lpg300_95cm_front"
        assert summary["skill"] == "peel_long_fixed"
        assert summary["contract_version"] == CONTRACT_VERSION_21
        assert summary["state_dim"] == 28
        assert summary["cameras"] == ["cam_high", "wrist_left", "wrist_right"]
        assert len(summary["episodes"]) == 1
        ep = summary["episodes"][0]
        assert ep["steps_executed"] == 3
        assert ep["safety_clean"] is True
        assert (tmp_path / "eval_0980" / "eval.json").is_file()
    finally:
        if "loop" in stop_box and "stop" in stop_box:
            stop_box["loop"].call_soon_threadsafe(stop_box["stop"].set)
        th.join(timeout=3.0)


def test_wrist_torque_duration_debounce_and_hard_limit() -> None:
    guard = deploy.HardwareSafetyGuard(mode="live")
    prev_cmd = np.zeros(deploy.EXPECTED_ACTION_DIM, dtype=np.float32)
    raw_act = np.zeros(deploy.EXPECTED_ACTION_DIM, dtype=np.float32)

    st_spike = np.zeros(deploy.EXPECTED_STATE_DIM, dtype=np.float32)
    st_spike[32] = (
        19.6  # Brief CLIP_POP spike between 18.0 Nm soft and 20.5 Nm hard cap
    )
    st_ok = np.zeros(deploy.EXPECTED_STATE_DIM, dtype=np.float32)
    st_ok[32] = 8.0

    # 3 brief ticks (0.12 s < 0.16 s debounce) must NOT trip, and dropping back resets timer
    for _ in range(3):
        r = guard.check_and_filter(
            state_56=st_spike, raw_action_16=raw_act, prev_cmd_16=prev_cmd, dt_s=0.04
        )
        assert r.safe is True
    r_ok = guard.check_and_filter(
        state_56=st_ok, raw_action_16=raw_act, prev_cmd_16=prev_cmd, dt_s=0.04
    )
    assert r_ok.safe is True

    # 4 consecutive ticks (0.16 s >= debounce) MUST trip E_WRIST_TORQUE
    for i in range(4):
        r = guard.check_and_filter(
            state_56=st_spike, raw_action_16=raw_act, prev_cmd_16=prev_cmd, dt_s=0.04
        )
        if i < 3:
            assert r.safe is True
        else:
            assert r.safe is False
            assert r.reason.startswith("E_WRIST_TORQUE(")

    # Hard cap (> 20.5 Nm) trips immediately on tick 1
    guard.reset()
    st_hard = np.zeros(deploy.EXPECTED_STATE_DIM, dtype=np.float32)
    st_hard[39] = 21.0
    r_hard = guard.check_and_filter(
        state_56=st_hard, raw_action_16=raw_act, prev_cmd_16=prev_cmd, dt_s=0.04
    )
    assert r_hard.safe is False
    assert r_hard.reason.startswith("E_WRIST_TORQUE_HARD(")


def test_sobol_sampler_supports_large_batch_gt_128() -> None:
    from feibian.tank_deflash.batch_datagen.config import (
        BatchGenConfig,
        ControlMode,
        QualityGateSpec,
        SkillKind,
        StationKind,
    )
    from feibian.tank_deflash.batch_datagen.sampler import FeasibleStratifiedSampler

    cfg = BatchGenConfig(
        out_dir="/tmp/test_sobol_200",
        station=StationKind.FRONT_90CM,
        control_mode=ControlMode.MIT_PHASE4,
        skills=(SkillKind.PEEL_SHORT_WEST,),
        base_seed=202604,
    )
    specs = FeasibleStratifiedSampler(cfg, start_episode_id=1).sample_specs(200)
    assert len(specs) == 200
    assert specs[0].station == StationKind.FRONT_90CM
    assert QualityGateSpec().max_episode_duration_chained_s == 115.0


def test_front_90cm_station_spec_and_env_reset() -> None:
    from feibian.tank_deflash.batch_datagen.config import (
        ControlMode,
        EpisodeSpec,
        SkillKind,
        StationKind,
        resolve_station_spec,
    )
    from feibian.tank_deflash.batch_datagen.env_adapter import CalibratedDeflashEnv

    st = resolve_station_spec(StationKind.FRONT_90CM)
    assert st.table_height_m == pytest.approx(0.767, abs=1e-4)
    assert st.base_se2[1] == pytest.approx(-1.352, abs=1e-4)
    assert st.west_base_se2[0] == pytest.approx(-0.132, abs=1e-4)
    assert st.scene_xml.is_file()

    env = CalibratedDeflashEnv(
        station=StationKind.FRONT_90CM, control_mode=ControlMode.MIT_PHASE4
    )
    try:
        assert env.calib["calib_pack"] == "0980_95cm_c2b"
        sp = EpisodeSpec(
            episode_id=1,
            seed=7,
            parent_episode_id=1,
            skill=SkillKind.PEEL_LONG_FIXED,
            station=StationKind.FRONT_90CM,
            control_mode=ControlMode.MIT_PHASE4,
            tank_x=0.90,
            tank_y=-0.43,
            tank_yaw_rad=0.0,
        )
        env.reset_episode(sp)
        for _ in range(5):
            env.step_control(n_substeps=10)
        _, _, _, tilt_deg = env.get_tank_pose_se2()
        assert tilt_deg < 0.5
    finally:
        env.close()


def test_front_90cm_real2sim_bridge_and_prompt_parity() -> None:
    from feibian.tank_deflash.batch_datagen.config import (
        SKILL_TASK_PROMPTS,
        SkillKind,
        StationKind,
    )
    from feibian.tank_deflash.real2sim import (
        sim_collector_bridge,
        station_deploy_6214,
        vla_contract,
    )

    assert sim_collector_bridge._is_0980_station(station=StationKind.FRONT_90CM) is True
    assert sim_collector_bridge._is_0980_station(station="lpg300_90cm_front") is True
    expected = {k.value: v for k, v in SKILL_TASK_PROMPTS.items()}
    assert vla_contract.SKILL_PROMPTS_21 == expected
    assert station_deploy_6214.SKILL_PROMPTS_21 == expected
    assert SkillKind.FLASH_PULL_WEST_ALIGN.value in expected
    assert SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE.value in expected
    assert SkillKind.FLASH_PULL_SOUTH_ALIGN.value in expected
    assert SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE.value in expected
