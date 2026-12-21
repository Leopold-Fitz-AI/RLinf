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

"""OpenPI input/output transforms for Cruzr S2 bimanual tank deflashing.

Canonical 28-D state layout: ``[q_arm_14, grip_2, ft_L_6, ft_R_6]``.
Full 56-D state vectors (``2.0-real2sim2real``) are compacted to the same 28-D
slice ``[0:14, 42:44, 44:56]``. Canonical 16-D actions are absolute Phase-4 MIT
targets ``[q_cmd_14, grip_cmd_2]``. ``ModelTransformFactory`` pads state and
actions to ``model_config.action_dim`` (32) after normalization.
"""

from __future__ import annotations

import dataclasses

import einops
import numpy as np
from openpi import transforms

CRUZR_STATE_DIM = 28
CRUZR_FULL_STATE_DIM = 56
CRUZR_ACTION_DIM = 16
CRUZR_STATE_28_INDICES: tuple[int, ...] = (
    tuple(range(0, 14)) + (42, 43) + tuple(range(44, 56))
)


def _parse_image(image: np.ndarray) -> np.ndarray:
    """Return an RGB image in HWC uint8 format."""
    arr = np.asarray(image)
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if arr.size and float(np.nanmax(arr)) <= 1.0 else 1.0
        arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = einops.rearrange(arr, "c h w -> h w c")
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected an RGB image (H, W, 3), got shape {arr.shape}.")
    return arr


def _compact_state_28(raw_state: np.ndarray) -> np.ndarray:
    """Validate and compact Cruzr proprioceptive state to 28-D float32."""
    state = np.asarray(raw_state, dtype=np.float32).reshape(-1)
    if state.shape == (CRUZR_FULL_STATE_DIM,):
        state = state[list(CRUZR_STATE_28_INDICES)].astype(np.float32, copy=False)
    elif state.shape != (CRUZR_STATE_DIM,):
        raise ValueError(
            f"Expected Cruzr state shape ({CRUZR_STATE_DIM},) or "
            f"({CRUZR_FULL_STATE_DIM},), got {state.shape}."
        )
    if not np.isfinite(state).all():
        raise ValueError("Expected finite Cruzr state values.")
    return state


def _pick_camera(data: dict, primary: str, fallback: str) -> np.ndarray:
    if primary in data:
        return _parse_image(data[primary])
    if fallback in data:
        return _parse_image(data[fallback])
    raise KeyError(
        f"Missing camera key {primary!r} (or fallback {fallback!r}) in sample keys "
        f"{sorted(data.keys())}."
    )


@dataclasses.dataclass(frozen=True)
class CruzrDeflashInputs(transforms.DataTransformFn):
    """Map Cruzr S2 3-camera RGB, 28-D state, and 16-D MIT actions to OpenPI."""

    def __call__(self, data: dict) -> dict:
        state = _compact_state_28(data["observation/state"])
        images = {
            "base_0_rgb": _pick_camera(
                data, "observation/cam_high", "observation/head_cam"
            ),
            "left_wrist_0_rgb": _pick_camera(
                data, "observation/wrist_left", "observation/L_wrist_cam"
            ),
            "right_wrist_0_rgb": _pick_camera(
                data, "observation/wrist_right", "observation/R_wrist_cam"
            ),
        }
        inputs: dict = {
            "state": state,
            "image": images,
            "image_mask": dict.fromkeys(images, np.True_),
        }
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if (
                actions.ndim != 2
                or actions.shape[-1] != CRUZR_ACTION_DIM
                or not np.isfinite(actions).all()
            ):
                raise ValueError(
                    "Expected finite Cruzr actions with shape "
                    f"(horizon, {CRUZR_ACTION_DIM}), got {actions.shape}."
                )
            inputs["actions"] = actions
        if "prompt" in data:
            prompt = data["prompt"]
            inputs["prompt"] = (
                prompt.decode("utf-8") if isinstance(prompt, bytes) else str(prompt)
            )
        return inputs


@dataclasses.dataclass(frozen=True)
class CruzrDeflashOutputs(transforms.DataTransformFn):
    """Return 16-D absolute MIT action chunks from unnormalized model outputs."""

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"], dtype=np.float32)
        if (
            actions.ndim != 2
            or actions.shape[-1] < CRUZR_ACTION_DIM
            or not np.isfinite(actions).all()
        ):
            raise ValueError(
                f"Expected finite model actions with at least {CRUZR_ACTION_DIM} dims, "
                f"got {actions.shape}."
            )
        return {"actions": actions[:, :CRUZR_ACTION_DIM]}
