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

"""First-principles batch simulation data generator for SX12-2 tank deflashing."""

from .config import (
    CAM_FLASH_EXEMPT_SKILLS,
    CHAINED_FLASH_PULL_SKILLS,
    FLASH_PULL_ALIGN_SKILLS,
    FLASH_PULL_SKILLS,
    HARD_ZONE_BRACE_EXEMPT_SKILLS,
    BatchGenConfig,
    ControlMode,
    EpisodeSpec,
    PhysicsDRSpec,
    QualityGateSpec,
    RecoveryKind,
    SkillKind,
    SkillPhase,
    StationKind,
    StationSpec,
    VisualDRSpec,
    VlaContractConfig,
    load_calibration_bundle,
    load_vla_contract_config,
    resolve_station_spec,
)

__all__ = [
    "BatchGenConfig",
    "CAM_FLASH_EXEMPT_SKILLS",
    "CHAINED_FLASH_PULL_SKILLS",
    "ControlMode",
    "EpisodeSpec",
    "FLASH_PULL_ALIGN_SKILLS",
    "FLASH_PULL_SKILLS",
    "HARD_ZONE_BRACE_EXEMPT_SKILLS",
    "PhysicsDRSpec",
    "QualityGateSpec",
    "RecoveryKind",
    "SkillKind",
    "SkillPhase",
    "StationKind",
    "StationSpec",
    "VisualDRSpec",
    "VlaContractConfig",
    "load_calibration_bundle",
    "load_vla_contract_config",
    "resolve_station_spec",
]
