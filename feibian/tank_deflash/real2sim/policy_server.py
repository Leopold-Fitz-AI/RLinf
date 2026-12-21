# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Decoupled GPU WebSocket + MsgPack policy server for Cruzr S2 #6214 Real2Sim2Real."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

try:
    import cv2 as _cv2
except Exception:
    _cv2 = None

from PIL import Image as _PILImage

CONTRACT_VERSION = "2.0-real2sim2real"
CONTRACT_VERSION_20 = "2.0-real2sim2real"
CONTRACT_VERSION_21 = "2.1-batch-datagen"
CAMERAS_20: tuple[str, ...] = ("head_cam", "L_wrist_cam", "R_wrist_cam")
CAMERAS_21: tuple[str, ...] = ("cam_high", "wrist_left", "wrist_right")
PHASE4_ARM_KP_14 = (150.0, 150.0, 130.0, 150.0, 95.0, 130.0, 95.0) * 2
PHASE4_ARM_KD_14 = (24.0, 24.0, 18.0, 22.0, 14.0, 18.0, 14.0) * 2


@dataclass(frozen=True)
class ServerContractSpec:
    """Lightweight serving contract (zero mcap/h5py/mujoco dependencies on GPU inference host)."""

    contract_version: str = CONTRACT_VERSION_20
    control_hz: int = 25
    state_dim: int = 56
    action_dim: int = 16
    image_size: tuple[int, int] = (224, 224)
    cameras: tuple[str, ...] = CAMERAS_20
    mit_kp_14: tuple[float, ...] = PHASE4_ARM_KP_14
    mit_kd_14: tuple[float, ...] = PHASE4_ARM_KD_14

    @classmethod
    def for_contract(
        cls,
        contract_version: str = CONTRACT_VERSION_20,
        *,
        control_hz: int = 25,
    ) -> ServerContractSpec:
        """Build a canonical serving contract for 2.0 (56D) or 2.1 (28D)."""
        if contract_version == CONTRACT_VERSION_20:
            return cls(
                contract_version=CONTRACT_VERSION_20,
                control_hz=int(control_hz),
                state_dim=56,
                cameras=CAMERAS_20,
            )
        if contract_version == CONTRACT_VERSION_21:
            return cls(
                contract_version=CONTRACT_VERSION_21,
                control_hz=int(control_hz),
                state_dim=28,
                cameras=CAMERAS_21,
            )
        raise ValueError(
            f"Unsupported contract_version {contract_version!r} "
            f"(expected {CONTRACT_VERSION_20!r} or {CONTRACT_VERSION_21!r})"
        )


logger = logging.getLogger("cruzr6214.policy_server")


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_sha256_paths(
    paths: list[Path], full_hash_max_bytes: int = 2 * 1024 * 1024
) -> str:
    """Compute a deterministic SHA-256 fingerprint across files/directories (fast sampled hash for >2 MB shards)."""
    h = hashlib.sha256()
    for root in sorted(paths, key=lambda p: str(p)):
        if root.is_file():
            files = [(root.name, root)]
        elif root.is_dir():
            files = [
                (str(p.relative_to(root)), p)
                for p in sorted(c for c in root.rglob("*") if c.is_file())
            ]
        else:
            continue
        for rel, fpath in files:
            st = fpath.stat()
            h.update(f"{rel}:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8"))
            if st.st_size <= full_hash_max_bytes:
                with fpath.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
            else:
                with fpath.open("rb") as f:
                    h.update(f.read(65536))
                    f.seek(max(0, st.st_size - 65536))
                    h.update(f.read(65536))
    return h.hexdigest()


def compute_inference_code_sha256() -> str:
    """Fingerprint server + contract code so eval/deploy logs detect inference logic drift."""
    here = Path(__file__).resolve().parent
    return compute_sha256_paths([here / "policy_server.py", here / "vla_contract.py"])


class PolicyBackend(Protocol):
    """Minimal interface implemented by dummy, OpenPI, or FastWAM inference backends."""

    name: str
    chunk_len: int
    weights_sha256: str
    norm_stats_sha256: str | None

    def reset(self, episode_id: str, task_prompt: str) -> None: ...

    def infer(
        self,
        state_56: np.ndarray,
        images: dict[str, np.ndarray],
        task_prompt: str,
        step: int,
    ) -> np.ndarray:
        """Return (chunk_len, 16) float32 MIT action chunk [q_cmd_14, grip_cmd_2]."""
        ...


class DummyEchoPolicy:
    """Zero-GPU deterministic policy for offline E2E serving, safety, and OOD eval testing."""

    def __init__(
        self,
        chunk_len: int = 25,
        mode: str = "hold",
        tag: str = "v1",
    ) -> None:
        self.name = f"dummy_{mode}"
        self.mode = mode
        self.chunk_len = int(chunk_len)
        self.weights_sha256 = compute_sha256_bytes(
            f"dummy:{mode}:{chunk_len}:{tag}".encode("utf-8")
        )
        self.norm_stats_sha256 = None
        self._episode_id = ""
        self._hold_q14: np.ndarray | None = None

    def reset(self, episode_id: str, task_prompt: str) -> None:
        self._episode_id = episode_id
        self._hold_q14 = None

    def infer(
        self,
        state_56: np.ndarray,
        images: dict[str, np.ndarray],
        task_prompt: str,
        step: int,
    ) -> np.ndarray:
        state = np.asarray(state_56, dtype=np.float32).reshape(-1)
        q14 = state[:14]
        grip_slice = state[14:16] if state.size == 28 else state[42:44]
        grip2 = np.clip(grip_slice, 0.0, 1.0)
        if self._hold_q14 is None:
            self._hold_q14 = q14.copy()

        chunk = np.zeros((self.chunk_len, 16), dtype=np.float32)
        base_q = self._hold_q14 if self.mode == "hold_init" else q14
        for k in range(self.chunk_len):
            q_step = base_q.copy()
            if self.mode == "tiny_wave":
                phase = 0.25 * float(step + k)
                q_step[3] += 0.015 * np.sin(phase)
                q_step[10] += 0.015 * np.sin(phase)
            chunk[k, :14] = q_step
            chunk[k, 14:16] = grip2
        return chunk


class OpenPiCheckpointPolicy:
    """Lazy-imported OpenPI / RLinf policy wrapper for GPU inference hosts."""

    def __init__(
        self,
        checkpoint_dir: Path,
        norm_stats_path: Path | None = None,
        config_name: str = "pi05_cruzr6214_deflash",
        chunk_len: int = 25,
    ) -> None:
        if not checkpoint_dir.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_dir}")
        self.name = f"openpi:{config_name}"
        self.chunk_len = int(chunk_len)
        self.checkpoint_dir = checkpoint_dir
        self.weights_sha256 = compute_sha256_paths([checkpoint_dir])
        self.norm_stats_sha256 = (
            compute_sha256_paths([norm_stats_path])
            if norm_stats_path is not None and norm_stats_path.is_file()
            else None
        )
        # Lazy import so CPU/Orin environments without torch/openpi can still import policy_server.py
        from openpi.policies import policy_config as openpi_policy_config

        data_kwargs = (
            {"norm_stats_path": str(norm_stats_path)}
            if norm_stats_path is not None
            else None
        )
        try:
            from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

            train_cfg = get_openpi_config(
                config_name,
                model_path=str(checkpoint_dir),
                data_kwargs=data_kwargs,
            )
        except Exception:
            from openpi.training import config as openpi_train_config

            train_cfg = openpi_train_config.get_config(config_name)
        self._policy = openpi_policy_config.create_trained_policy(
            train_cfg,
            str(checkpoint_dir),
        )
        # Warm up JAX/PyTorch JIT graph once at startup so step 0 on 6214/eval never stalls
        t_w0 = time.perf_counter()
        dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
        _ = self.infer(
            state_56=np.zeros(28, dtype=np.float32),
            images={
                "cam_high": dummy_img,
                "wrist_left": dummy_img,
                "wrist_right": dummy_img,
            },
            task_prompt="warmup",
            step=0,
        )
        logger.info(
            "OpenPI policy JIT warmup complete in %.2fs", time.perf_counter() - t_w0
        )

    def reset(self, episode_id: str, task_prompt: str) -> None:
        if hasattr(self._policy, "reset"):
            self._policy.reset()

    def infer(
        self,
        state_56: np.ndarray,
        images: dict[str, np.ndarray],
        task_prompt: str,
        step: int,
    ) -> np.ndarray:
        state = np.asarray(state_56, dtype=np.float32).reshape(-1)
        if state.size == 28:
            st28 = state
        elif state.size == 56:
            # Compact 28-dim state matching export_lerobot_v21 / batch_datagen (q_14 + grip_2 + ft_L_6 + ft_R_6)
            st28 = np.concatenate(
                [state[:14], state[42:44], state[44:56]], axis=0
            ).astype(np.float32)
        else:
            raise ValueError(
                f"Expected 28D or 56D state vector, got shape {state.shape}"
            )
        cam_high = images["cam_high"] if "cam_high" in images else images["head_cam"]
        wrist_left = (
            images["wrist_left"] if "wrist_left" in images else images["L_wrist_cam"]
        )
        wrist_right = (
            images["wrist_right"] if "wrist_right" in images else images["R_wrist_cam"]
        )
        obs = {
            "observation/state": st28,
            "observation/cam_high": cam_high,
            "observation/wrist_left": wrist_left,
            "observation/wrist_right": wrist_right,
            "prompt": task_prompt,
        }
        out = self._policy.infer(obs)
        actions = np.asarray(out["actions"], dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        return actions[: self.chunk_len, :16]


def decode_obs_images(
    raw_images: dict[str, bytes],
    encoding: str,
    image_size: tuple[int, int],
) -> dict[str, np.ndarray]:
    """Decode MsgPack image payload (JPEG bytes or raw RGB bytes) into (H, W, 3) uint8 arrays."""
    out_w, out_h = int(image_size[0]), int(image_size[1])
    decoded: dict[str, np.ndarray] = {}
    for cam, payload in raw_images.items():
        if encoding == "jpeg":
            if _cv2 is not None:
                buf = np.frombuffer(payload, dtype=np.uint8)
                bgr = _cv2.imdecode(buf, _cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f"Failed to decode JPEG for camera '{cam}'")
                rgb = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB)
            else:
                rgb = np.asarray(
                    _PILImage.open(io.BytesIO(payload)).convert("RGB"), dtype=np.uint8
                )
        elif encoding == "raw_rgb":
            rgb = np.frombuffer(payload, dtype=np.uint8).reshape(out_h, out_w, 3)
        else:
            raise ValueError(f"Unsupported image_encoding: {encoding!r}")
        if rgb.shape[1] != out_w or rgb.shape[0] != out_h:
            if _cv2 is not None:
                rgb = _cv2.resize(rgb, (out_w, out_h), interpolation=_cv2.INTER_AREA)
            else:
                resample = getattr(_PILImage, "Resampling", _PILImage).BILINEAR
                rgb = np.asarray(
                    _PILImage.fromarray(rgb, mode="RGB").resize(
                        (out_w, out_h), resample=resample
                    ),
                    dtype=np.uint8,
                )
        decoded[cam] = rgb
    return decoded


class CruzrPolicyServer:
    """Async WebSocket + MsgPack RPC server with handshake fingerprinting."""

    def __init__(
        self,
        policy: PolicyBackend,
        spec: ServerContractSpec = ServerContractSpec(),
    ) -> None:
        self.policy = policy
        self.spec = spec
        self.inference_sha256 = compute_inference_code_sha256()

    def build_handshake_payload(self) -> dict[str, Any]:
        return {
            "ok": True,
            "type": "handshake",
            "contract_version": self.spec.contract_version,
            "control_hz": int(self.spec.control_hz),
            "state_dim": int(self.spec.state_dim),
            "action_dim": int(self.spec.action_dim),
            "chunk_len": int(self.policy.chunk_len),
            "cameras": list(self.spec.cameras),
            "image_size": list(self.spec.image_size),
            "mit_kp_14": list(self.spec.mit_kp_14),
            "mit_kd_14": list(self.spec.mit_kd_14),
            "backend": self.policy.name,
            "weights_sha256": self.policy.weights_sha256,
            "norm_stats_sha256": self.policy.norm_stats_sha256,
            "inference_sha256": self.inference_sha256,
        }

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        req_type = str(req.get("type", ""))
        if req_type == "handshake":
            return self.build_handshake_payload()

        if req_type == "reset":
            ep_id = str(req.get("episode_id", ""))
            prompt = str(req.get("task_prompt", ""))
            self.policy.reset(ep_id, prompt)
            return {"ok": True, "type": "reset", "episode_id": ep_id}

        if req_type == "infer":
            t0 = time.perf_counter()
            raw_state = req["state"]
            if isinstance(raw_state, (bytes, bytearray)):
                state = np.frombuffer(raw_state, dtype=np.float32).reshape(-1)
            else:
                state = np.asarray(raw_state, dtype=np.float32).reshape(-1)
            if state.shape != (self.spec.state_dim,):
                return {
                    "ok": False,
                    "type": "infer",
                    "error": f"Expected state shape ({self.spec.state_dim},), got {state.shape}",
                }
            if not np.all(np.isfinite(state)):
                return {
                    "ok": False,
                    "type": "infer",
                    "error": "Non-finite state vector received",
                }

            images = decode_obs_images(
                req.get("images", {}),
                encoding=str(req.get("image_encoding", "jpeg")),
                image_size=self.spec.image_size,
            )
            missing_cams = [c for c in self.spec.cameras if c not in images]
            if missing_cams:
                return {
                    "ok": False,
                    "type": "infer",
                    "error": f"Missing cameras: {missing_cams}",
                }

            chunk = self.policy.infer(
                state_56=state,
                images=images,
                task_prompt=str(req.get("task_prompt", "")),
                step=int(req.get("step", 0)),
            )
            chunk = np.asarray(chunk, dtype=np.float32)
            if (
                chunk.ndim != 2
                or chunk.shape[1] != self.spec.action_dim
                or not np.all(np.isfinite(chunk))
            ):
                return {
                    "ok": False,
                    "type": "infer",
                    "error": f"Invalid policy chunk shape/values: {chunk.shape}",
                }

            infer_ms = (time.perf_counter() - t0) * 1e3
            return {
                "ok": True,
                "type": "infer",
                "step": int(req.get("step", 0)),
                "action_chunk": chunk.tolist(),
                "server_infer_ms": round(float(infer_ms), 3),
            }

        if req_type == "stop":
            return {"ok": True, "type": "stop"}

        return {
            "ok": False,
            "type": req_type,
            "error": f"Unknown RPC type: {req_type!r}",
        }

    async def ws_handler(self, websocket: Any) -> None:
        import msgpack

        async for raw in websocket:
            if not isinstance(raw, (bytes, bytearray)):
                err = {"ok": False, "error": "Binary MsgPack frame required"}
                await websocket.send(msgpack.packb(err, use_bin_type=True))
                continue
            try:
                req = msgpack.unpackb(raw, raw=False)
                resp = self.handle_request(req)
            except Exception as exc:
                resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            await websocket.send(msgpack.packb(resp, use_bin_type=True))


async def serve_forever(
    server: CruzrPolicyServer,
    host: str,
    port: int,
) -> None:
    import websockets

    async with websockets.serve(
        server.ws_handler, host, port, max_size=16 * 1024 * 1024
    ):
        info = server.build_handshake_payload()
        logger.info(
            "Policy server listening on ws://%s:%d | backend=%s | hz=%d | weights=%s",
            host,
            port,
            info["backend"],
            info["control_hz"],
            info["weights_sha256"][:12],
        )
        print(
            json.dumps({"event": "server_ready", "url": f"ws://{host}:{port}", **info}),
            flush=True,
        )
        await asyncio.Future()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="Cruzr S2 #6214 GPU WebSocket + MsgPack policy server."
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--backend", choices=["dummy", "openpi"], default="dummy")
    parser.add_argument(
        "--dummy-mode", choices=["hold", "hold_init", "tiny_wave"], default="hold"
    )
    parser.add_argument("--dummy-tag", type=str, default="v1")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--norm-stats", type=Path, default=None)
    parser.add_argument("--openpi-config", type=str, default="pi05_cruzr6214_deflash")
    parser.add_argument(
        "--contract-version",
        choices=[CONTRACT_VERSION_20, CONTRACT_VERSION_21],
        default=CONTRACT_VERSION_20,
    )
    parser.add_argument("--control-hz", type=int, default=25)
    parser.add_argument("--chunk-len", type=int, default=25)
    args = parser.parse_args()

    spec = ServerContractSpec.for_contract(
        args.contract_version,
        control_hz=int(args.control_hz),
    )
    if args.backend == "dummy":
        policy: PolicyBackend = DummyEchoPolicy(
            chunk_len=args.chunk_len,
            mode=args.dummy_mode,
            tag=args.dummy_tag,
        )
    else:
        if args.checkpoint_dir is None:
            raise ValueError("--checkpoint-dir is required for --backend openpi")
        policy = OpenPiCheckpointPolicy(
            checkpoint_dir=args.checkpoint_dir,
            norm_stats_path=args.norm_stats,
            config_name=args.openpi_config,
            chunk_len=args.chunk_len,
        )

    server = CruzrPolicyServer(policy=policy, spec=spec)
    try:
        asyncio.run(serve_forever(server, args.host, args.port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
