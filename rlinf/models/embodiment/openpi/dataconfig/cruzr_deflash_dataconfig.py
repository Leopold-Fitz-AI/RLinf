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

"""OpenPI data configuration for Cruzr S2 bimanual tank deflashing datasets."""

from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
import openpi.models.model as _model
import openpi.transforms as _transforms
from openpi.training.config import DataConfig, DataConfigFactory, ModelTransformFactory
from typing_extensions import override

from rlinf.models.embodiment.openpi.policies import cruzr_deflash_policy


@dataclasses.dataclass(frozen=True)
class LeRobotCruzrDeflashDataConfig(DataConfigFactory):
    """Configure LeRobot v2.1 state, image, and 16-D MIT action transforms.

    Matches both ``batch_datagen/render_export.py`` (2.1 contract) and
    ``real2sim/export_lerobot_v21.py --openpi-cruzr-compat`` exports:
    28-D ``observation.state``, 16-D absolute ``action``, and three RGB video
    cameras (``cam_high``, ``wrist_left``, ``wrist_right``).
    """

    default_prompt: str | None = None
    # Absolute Phase-4 MIT targets by default, matching norm_stats.json exported
    # by render_export.py and export_lerobot_v21.py.
    use_delta_actions: bool = False

    @override
    def create(
        self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig
    ) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/state": "observation.state",
                        "observation/cam_high": "observation.images.cam_high",
                        "observation/wrist_left": "observation.images.wrist_left",
                        "observation/wrist_right": "observation.images.wrist_right",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        data_transforms = _transforms.Group(
            inputs=[cruzr_deflash_policy.CruzrDeflashInputs()],
            outputs=[cruzr_deflash_policy.CruzrDeflashOutputs()],
        )
        if self.use_delta_actions:
            delta_mask = np.array([True] * 14 + [False] * 2, dtype=bool)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_mask)],
                outputs=[_transforms.AbsoluteActions(delta_mask)],
            )
        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(
            model_config
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=("action",),
        )
