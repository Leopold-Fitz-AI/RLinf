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

"""Shared configuration, enums, and calibration contracts for batch deflash datagen."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
TANK_DEFLASH_DIR = PACKAGE_DIR.parent
DEFAULT_CALIB_DIR = PACKAGE_DIR / "calib"


class StationKind(str, Enum):
    """Supported MuJoCo deflashing station geometries."""

    FRONT_95CM = "lpg300_95cm_front"
    FRONT_77CM = "lpg300_77cm_front"
    LATEST_MOBILE = "lpg300_latest"


class ControlMode(str, Enum):
    """Low-level arm actuation law during Pass-1 physics rollout."""

    MIT_PHASE4 = "mit_phase4"
    POSITION_FF = "position_ff"


class SkillKind(str, Enum):
    """Modular deflashing skills supported by the batch generator."""

    PEEL_LONG_FIXED = "peel_long_fixed"
    PEEL_SHORT_FIXED = "peel_short_fixed"
    ALIGN_SOUTH_FIXED = "align_south_fixed"
    FULL_STATION_CYCLE = "full_station_cycle"
    RECOVERY_PEEL = "recovery_peel"


class RecoveryKind(str, Enum):
    """Structured perturbation/recovery regimes injected for DAgger-like coverage."""

    NONE = "none"
    APPROACH_OFFSET = "approach_offset"
    MID_PEEL_SLIP_REBITE = "mid_peel_slip_rebite"
    STICKY_STALL_ADAPT = "sticky_stall_adapt"


class SkillPhase(IntEnum):
    """Fine-grained semantic phase IDs logged at every physics step."""

    IDLE = 0
    APPROACH = 1
    BRACE_PRESS = 2
    CLAMP = 3
    EAR_PEEL = 4
    SEAM_PEEL = 5
    CLIP_POP = 6
    REGRASP = 7
    RECOVERY = 8
    CARRY_DROP = 9
    RETREAT = 10
    ALIGN_TANK = 11


SKILL_TASK_PROMPTS: dict[SkillKind, str] = {
    SkillKind.PEEL_LONG_FIXED: (
        "stabilize the SX12-2 fuel tank with the silicone pad and peel off the long HDPE flash"
    ),
    SkillKind.PEEL_SHORT_FIXED: (
        "stabilize the SX12-2 fuel tank with the silicone pad and peel off the short HDPE flash"
    ),
    SkillKind.ALIGN_SOUTH_FIXED: (
        "align the SX12-2 fuel tank into the south deflashing workspace using bimanual silicone pads"
    ),
    SkillKind.FULL_STATION_CYCLE: (
        "align the SX12-2 fuel tank, stabilize with the silicone pad, and peel off both long and short HDPE flash"
    ),
    SkillKind.RECOVERY_PEEL: (
        "recover grasp alignment, stabilize the SX12-2 fuel tank, and cleanly peel off the HDPE flash"
    ),
}


@dataclass(frozen=True)
class StationSpec:
    """Geometry and nominal kinematic configuration of a physical/sim station."""

    kind: StationKind
    scene_xml: Path
    layout_json: Path
    gripper_mode: str = "lpg300_latest"
    fixed_base: bool = True
    table_height_m: float = 0.817
    table_x_range: tuple[float, float] = (0.40, 1.40)
    table_y_range: tuple[float, float] = (-0.82, 0.98)
    base_se2: tuple[float, float, float] = (0.90, -1.242, math.pi / 2.0)
    torso_work_q: tuple[float, float, float] = (-0.42, 0.38, 0.04)
    waist_yaw_rad: float = 0.0
    nominal_tank_xy_yaw: tuple[float, float, float] = (0.90, -0.24, 0.0)
    elbow_floor_margin_m: float = 0.06


def resolve_station_spec(
    station: StationKind | str,
    assets_root: Path | None = None,
) -> StationSpec:
    """Resolve XML/layout paths and default station geometry for a StationKind."""
    kind = StationKind(station) if isinstance(station, str) else station
    root = assets_root if assets_root is not None else (TANK_DEFLASH_DIR / "assets")

    if kind == StationKind.FRONT_95CM:
        scene_dir = root / "scene_95cm_front"
        return StationSpec(
            kind=kind,
            scene_xml=scene_dir / "tank_deflash_95cm_front.xml",
            layout_json=scene_dir / "scene_layout_95cm_front.json",
            gripper_mode="lpg300_latest",
            fixed_base=True,
            table_height_m=0.817,
            table_x_range=(0.40, 1.40),
            table_y_range=(-0.82, 0.98),
            base_se2=(0.90, -1.242, math.pi / 2.0),
            torso_work_q=(-0.42, 0.38, 0.04),
            waist_yaw_rad=0.0,
            nominal_tank_xy_yaw=(0.90, -0.24, 0.0),
            elbow_floor_margin_m=0.06,
        )
    if kind == StationKind.FRONT_77CM:
        scene_dir = root / "scene_77cm_front"
        return StationSpec(
            kind=kind,
            scene_xml=scene_dir / "tank_deflash_77cm_front.xml",
            layout_json=scene_dir / "scene_layout_77cm_front.json",
            gripper_mode="lpg300_latest",
            fixed_base=True,
            table_height_m=0.6365,
            table_x_range=(0.34, 1.60),
            table_y_range=(-0.82, 0.78),
            base_se2=(0.90, -1.294, math.pi / 2.0),
            torso_work_q=(-1.2915, 1.4835, -0.1920),
            waist_yaw_rad=0.0,
            nominal_tank_xy_yaw=(0.90, -0.24, 0.0),
            elbow_floor_margin_m=0.05,
        )
    if kind == StationKind.LATEST_MOBILE:
        scene_dir = root / "latest_gripper_scene"
        return StationSpec(
            kind=kind,
            scene_xml=scene_dir / "tank_deflash_latest_gripper.xml",
            layout_json=scene_dir / "scene_layout_latest_gripper.json",
            gripper_mode="lpg300_latest",
            fixed_base=False,
            table_height_m=0.817,
            table_x_range=(0.40, 1.40),
            table_y_range=(-1.02, 0.78),
            base_se2=(0.90, -1.242, math.pi / 2.0),
            torso_work_q=(-0.42, 0.38, 0.04),
            waist_yaw_rad=0.0,
            nominal_tank_xy_yaw=(0.90, -0.24, 0.0),
            elbow_floor_margin_m=0.06,
        )
    raise ValueError(f"Unsupported station kind: {station!r}")


@dataclass(frozen=True)
class MitPhase4Params:
    """Calibrated Cruzr S2 6214 Phase-4 MIT torque & gripper dynamics."""

    kp_arm_7: tuple[float, ...] = (150.0, 150.0, 130.0, 150.0, 95.0, 130.0, 95.0)
    kd_arm_7: tuple[float, ...] = (24.0, 24.0, 18.0, 22.0, 14.0, 18.0, 14.0)
    torque_limit_7: tuple[float, ...] = (50.0, 50.0, 45.0, 45.0, 20.0, 20.0, 20.0)
    arm_mass_scale: float = 1.0908
    transport_lag_s: float = 0.006
    gripper_deadtime_s: float = 0.0931
    gripper_speed_mps: float = 0.1623
    gripper_stroke_m: float = 0.050


@dataclass(frozen=True)
class VlaContractConfig:
    """Single-source-of-truth Real2Sim2Real VLA observation/action contract."""

    contract_version: str = "2.1-batch-datagen"
    policy_hz: float = 25.0
    physics_tape_hz: float = 50.0
    sim_dt_s: float = 0.002
    action_chunk_horizon: int = 25
    state_dim_full: int = 56
    state_dim_compact: int = 28
    action_dim: int = 16
    image_size: tuple[int, int] = (224, 224)
    stereo_top_crop_frac: float = 0.28
    stereo_side_crop_frac: float = 0.298
    cameras: tuple[str, ...] = ("head_cam", "L_wrist_cam", "R_wrist_cam")
    openpi_camera_map: dict[str, str] = field(
        default_factory=lambda: {
            "head_cam": "cam_high",
            "L_wrist_cam": "wrist_left",
            "R_wrist_cam": "wrist_right",
        }
    )
    camera_latency_ms: dict[str, float] = field(
        default_factory=lambda: {
            "head_cam": 99.0,
            "L_wrist_cam": 15.5,
            "R_wrist_cam": 12.1,
        }
    )
    camera_latency_jitter_ms: dict[str, float] = field(
        default_factory=lambda: {
            "head_cam": 8.0,
            "L_wrist_cam": 4.0,
            "R_wrist_cam": 4.0,
        }
    )
    ft_canonical_frame: str = "mj_ft_site"
    ft_gravity_compensated: bool = True


@dataclass(frozen=True)
class PhysicsDRSpec:
    """Stratified physics & fracture domain randomization bounds."""

    tank_x_range: tuple[float, float] = (0.80, 1.00)
    tank_y_range: tuple[float, float] = (-0.31, -0.19)
    tank_yaw_deg_range: tuple[float, float] = (-15.0, 15.0)
    thermal_states: tuple[str, ...] = ("warm", "cooled")
    thermal_weights: tuple[float, ...] = (0.70, 0.30)
    adhesion_levels: tuple[str, ...] = ("off", "nominal", "heavy")
    adhesion_weights: tuple[float, ...] = (0.20, 0.55, 0.25)
    table_friction_range: tuple[float, float] = (0.115, 0.220)
    pad_friction_range: tuple[float, float] = (0.40, 0.56)
    pad_solref_time_range: tuple[float, float] = (0.014, 0.024)
    peel_angle_deg_range: tuple[float, float] = (54.0, 72.0)
    peel_speed_scale_range: tuple[float, float] = (0.85, 1.20)
    clamp_col_offset_range: tuple[int, int] = (-1, 1)
    brace_force_target_range_n: tuple[float, float] = (30.0, 42.0)
    gripper_deadtime_s_range: tuple[float, float] = (0.075, 0.125)
    gripper_speed_mps_range: tuple[float, float] = (0.140, 0.185)
    sticky_force_scale_range: tuple[float, float] = (0.85, 1.20)
    recovery_prob: float = 0.20


@dataclass(frozen=True)
class VisualDRSpec:
    """Temporally coherent PBR & imaging domain randomization spec."""

    num_dr_copies: int = 2
    clean_first_copy: bool = True
    exposure_gain_range: tuple[float, float] = (0.78, 1.38)
    gamma_range: tuple[float, float] = (0.85, 1.20)
    ibl_intensity_range: tuple[float, float] = (0.75, 1.45)
    table_roughness_range: tuple[float, float] = (0.15, 0.65)
    tank_albedo_jitter: float = 0.14
    flash_albedo_jitter: float = 0.16
    specular_glare_prob: float = 0.65
    specular_glare_strength_range: tuple[float, float] = (0.12, 0.42)
    camera_pos_jitter_m: float = 0.004
    camera_rot_jitter_deg: float = 1.2
    sensor_noise_std_range: tuple[float, float] = (0.0, 4.5)
    wrist_distractor_prob: float = 0.30
    render_backend: str = "filament"
    allow_backend_fallback: bool = False


@dataclass(frozen=True)
class QualityGateSpec:
    """Strict physical acceptance criteria — zero silent passes."""

    min_broken_seams_long: int = 6
    min_broken_ratio_long: float = 0.20
    min_broken_seams_short: int = 5
    min_broken_ratio_short: float = 0.24
    min_align_improvement_m: float = 0.02
    min_clamped_break_ratio: float = 0.70
    max_single_arm_ext_force_n: float = 75.0
    max_brace_force_n: float = 52.0
    max_wrist_torque_nm: float = 20.5
    max_tank_tilt_deg: float = 3.0
    max_robot_table_contacts: int = 0
    max_metal_tank_contacts: int = 0
    max_non_hand_tank_contacts: int = 0
    max_replay_tcp_rmse_mm: float = 5.0
    min_episode_steps_50hz: int = 40
    max_episode_duration_s: float = 65.0
    require_no_ear_premature_break: bool = False
    require_no_pos_y_sheet_tear: bool = True


@dataclass
class EpisodeSpec:
    """Self-contained deterministic specification for one Pass-1 episode."""

    episode_id: int
    seed: int
    parent_episode_id: int
    skill: SkillKind
    station: StationKind
    control_mode: ControlMode
    tank_x: float
    tank_y: float
    tank_yaw_rad: float
    thermal_state: str = "warm"
    adhesion_level: str = "nominal"
    table_friction: float = 0.1393
    pad_friction: float = 0.4706
    pad_solref_time: float = 0.018
    peel_angle_deg: float = 62.0
    peel_speed_scale: float = 1.0
    clamp_col_offset: int = 0
    brace_force_target_n: float = 36.0
    gripper_deadtime_s: float = 0.0931
    gripper_speed_mps: float = 0.1623
    sticky_force_scale: float = 1.0
    recovery_kind: RecoveryKind = RecoveryKind.NONE
    approach_offset_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    target_peel_seams: int = 10
    branch_index: int = 0
    task_prompt: str = ""

    def __post_init__(self) -> None:
        if not self.task_prompt:
            self.task_prompt = SKILL_TASK_PROMPTS[self.skill]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["skill"] = self.skill.value
        d["station"] = self.station.value
        d["control_mode"] = self.control_mode.value
        d["recovery_kind"] = self.recovery_kind.value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeSpec:
        d = dict(data)
        d["skill"] = SkillKind(d["skill"])
        d["station"] = StationKind(d["station"])
        d["control_mode"] = ControlMode(d["control_mode"])
        d["recovery_kind"] = RecoveryKind(d.get("recovery_kind", "none"))
        d["approach_offset_xyz_m"] = tuple(d.get("approach_offset_xyz_m", (0.0, 0.0, 0.0)))
        return cls(**d)


@dataclass
class BatchGenConfig:
    """Top-level configuration for a batch simulation generation run."""

    out_dir: Path
    station: StationKind = StationKind.FRONT_95CM
    skills: tuple[SkillKind, ...] = (SkillKind.PEEL_LONG_FIXED, SkillKind.PEEL_SHORT_FIXED)
    control_mode: ControlMode = ControlMode.MIT_PHASE4
    num_episodes: int = 32
    base_seed: int = 20261216
    pass1_workers: int = 6
    pass2_workers: int = 4
    branches_per_prefix: int = 1
    target_peel_seams: int = 10
    max_oversample_factor: float = 3.0
    calib_dir: Path = DEFAULT_CALIB_DIR
    assets_root: Path | None = None
    physics_dr: PhysicsDRSpec = field(default_factory=PhysicsDRSpec)
    visual_dr: VisualDRSpec = field(default_factory=VisualDRSpec)
    quality_gate: QualityGateSpec = field(default_factory=QualityGateSpec)
    vla_contract: VlaContractConfig = field(default_factory=VlaContractConfig)
    val_fraction: float = 0.15
    openpi_compat: bool = True
    verify_replay_fraction: float = 0.25


def load_calibration_bundle(calib_dir: Path | None = None) -> dict[str, Any]:
    """Load Probe-1..4 calibration JSONs from a single canonical directory."""
    cdir = Path(calib_dir) if calib_dir is not None else DEFAULT_CALIB_DIR
    bundle: dict[str, Any] = {"calib_dir": str(cdir)}
    for key, fname in (
        ("real2sim", "real2sim_6214_calibrated.json"),
        ("ft_gravity", "ft_gravity_6214.json"),
        ("wrist_intrinsics", "wrist_intrinsics_6214.json"),
        ("stereo_params", "stereo_params.json"),
        ("factory_priors", "line2_factory_priors.json"),
    ):
        fpath = cdir / fname
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                bundle[key] = json.load(f)
        else:
            bundle[key] = {}
    return bundle


def load_vla_contract_config(calib_dir: Path | None = None) -> VlaContractConfig:
    """Build ``VlaContractConfig`` synchronized with ``real2sim_6214_calibrated.json``."""
    base = VlaContractConfig()
    bundle = load_calibration_bundle(calib_dir)
    vla = (bundle.get("real2sim") or {}).get("vla_contract") or {}
    if not vla:
        return base
    img_sz = vla.get("image_size")
    image_size = (
        (int(img_sz[0]), int(img_sz[1]))
        if isinstance(img_sz, (list, tuple)) and len(img_sz) == 2
        else base.image_size
    )
    return VlaContractConfig(
        contract_version=base.contract_version,
        policy_hz=float(vla.get("control_hz", base.policy_hz)),
        physics_tape_hz=base.physics_tape_hz,
        sim_dt_s=base.sim_dt_s,
        action_chunk_horizon=base.action_chunk_horizon,
        state_dim_full=int(vla.get("state_dim", base.state_dim_full)),
        state_dim_compact=base.state_dim_compact,
        action_dim=int(vla.get("action_dim", base.action_dim)),
        image_size=image_size,
        stereo_top_crop_frac=float(vla.get("stereo_top_crop_frac", base.stereo_top_crop_frac)),
        stereo_side_crop_frac=float(vla.get("stereo_side_crop_frac", base.stereo_side_crop_frac)),
        cameras=tuple(vla.get("cameras", base.cameras)),
        openpi_camera_map=dict(base.openpi_camera_map),
        camera_latency_ms=dict(base.camera_latency_ms),
        camera_latency_jitter_ms=dict(base.camera_latency_jitter_ms),
        ft_canonical_frame=base.ft_canonical_frame,
        ft_gravity_compensated=base.ft_gravity_compensated,
    )
