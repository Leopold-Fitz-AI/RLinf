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

"""Zero-privilege SE(2)-invariant small-network stack for Cruzr S2 tank deflashing.

Architecture (aligned with real 0980 ROS2 Humble sensors and USB 100% ``wide/`` paradigm):
  - Stage A (``deflash_rgbd_localizer.py``): Head stereo RGB-D (960x576, fx=fy=383.61,
    cx=457.48, cy=192.91) table-plane RANSAC + SX12-2 rigid CAD 3D SE(2) ICP registration.
  - Stage B & local contact skill (``bimanual_se2_skill.py``): 30 Hz dual-wrist RGB
    (128x128 ROI) + strictly tool-frame 78-D SE(2)-invariant bimanual proprioception +
    dual 6-axis F/T + ``BimanualWristSE2Actor`` (~0.6M fp32, zero π0.5).
"""

from __future__ import annotations

from .bimanual_se2_skill import (
    BIMANUAL_AUX_GEOM_DIM,
    BIMANUAL_SE2_PROPRIO_DIM,
    BIMANUAL_TOOL_ACTION_DIM,
    ToolActionScaleSpec,
    build_bimanual_wrist_se2_actor,
    extract_bimanual_se2_proprio,
    step_bimanual_tool_action,
)
from .deflash_types import (
    DEFAULT_STEREO_INTRINSICS_0980,
    DepthNoiseDRSpec,
    StationWorkspaceROI,
    StereoRGBDIntrinsics,
    TablePlaneEstimate,
    TankPoseEstimate,
)

__all__ = [
    "BIMANUAL_AUX_GEOM_DIM",
    "BIMANUAL_SE2_PROPRIO_DIM",
    "BIMANUAL_TOOL_ACTION_DIM",
    "DEFAULT_STEREO_INTRINSICS_0980",
    "DepthNoiseDRSpec",
    "StationWorkspaceROI",
    "StereoRGBDIntrinsics",
    "TablePlaneEstimate",
    "TankPoseEstimate",
    "ToolActionScaleSpec",
    "build_bimanual_wrist_se2_actor",
    "extract_bimanual_se2_proprio",
    "step_bimanual_tool_action",
]

try:
    from .deflash_coarse_transit import (
        DeflashCoarseTransit,
        RobotOnlyDeflashKinematics,
        TransitProgress,
        tank_local_to_world,
    )
    from .deflash_relative_switcher import (
        DeflashCyclePhase,
        DeflashRelativeSwitcher,
        SwitcherConfig,
    )
    from .deflash_rgbd_localizer import (
        HeadRGBDTankLocalizer,
        SimHeadRGBDStream,
        backproject_depth_to_world,
        load_sx12_tank_cad_template,
        render_wrist_roi_128,
    )

    __all__ += [
        "DeflashCoarseTransit",
        "DeflashCyclePhase",
        "DeflashRelativeSwitcher",
        "HeadRGBDTankLocalizer",
        "RobotOnlyDeflashKinematics",
        "SimHeadRGBDStream",
        "SwitcherConfig",
        "TransitProgress",
        "backproject_depth_to_world",
        "load_sx12_tank_cad_template",
        "render_wrist_roi_128",
        "tank_local_to_world",
    ]
except ImportError:
    # Pure-PyTorch GPU training environments without MuJoCo still import actor/types cleanly.
    pass
