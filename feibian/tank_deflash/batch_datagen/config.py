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
DEFAULT_CALIB_DIR = PACKAGE_DIR.parent / "real2sim" / "calib"


class StationKind(str, Enum):
    """Supported MuJoCo deflashing station geometries."""

    FRONT_95CM = "lpg300_95cm_front"
    FRONT_90CM = "lpg300_90cm_front"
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
    FUNNEL_SOUTH_DROP = "funnel_south_drop"
    FUNNEL_WEST_ALIGN = "funnel_west_align"
    FLASH_PULL_WEST_ALIGN = "flash_pull_west_align"
    FLASH_PULL_SOUTH_ALIGN = "flash_pull_south_align"
    PEEL_SHORT_WEST = "peel_short_west"
    CHAINED_SOUTH_CYCLE = "chained_south_cycle"
    CHAINED_WEST_CYCLE = "chained_west_cycle"
    CHAINED_WEST_FLASH_PULL_CYCLE = "chained_west_flash_pull_cycle"
    CHAINED_SOUTH_FLASH_PULL_CYCLE = "chained_south_flash_pull_cycle"


WEST_CORRIDOR_SKILLS: tuple[SkillKind, ...] = (
    SkillKind.FUNNEL_WEST_ALIGN,
    SkillKind.FLASH_PULL_WEST_ALIGN,
    SkillKind.PEEL_SHORT_WEST,
    SkillKind.CHAINED_WEST_CYCLE,
    SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE,
)

FLASH_PULL_ALIGN_SKILLS: tuple[SkillKind, ...] = (
    SkillKind.FLASH_PULL_WEST_ALIGN,
    SkillKind.FLASH_PULL_SOUTH_ALIGN,
)

CHAINED_FLASH_PULL_SKILLS: tuple[SkillKind, ...] = (
    SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE,
    SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE,
)

FLASH_PULL_SKILLS: tuple[SkillKind, ...] = (
    FLASH_PULL_ALIGN_SKILLS + CHAINED_FLASH_PULL_SKILLS
)

# Legacy silicone-pad funnel skills exempt from camera-vs-flash contact limits.
# All 4 flash-pull skills (FLASH_PULL_{WEST,SOUTH}_ALIGN and
# CHAINED_{WEST,SOUTH}_FLASH_PULL_CYCLE) are explicitly NOT exempt.
CAM_FLASH_EXEMPT_SKILLS: tuple[SkillKind, ...] = (
    SkillKind.FUNNEL_SOUTH_DROP,
    SkillKind.FUNNEL_WEST_ALIGN,
    SkillKind.ALIGN_SOUTH_FIXED,
)

# Skills that do not brace the tank top hard boss zones (decoupled from camera exemption).
HARD_ZONE_BRACE_EXEMPT_SKILLS: tuple[SkillKind, ...] = (
    SkillKind.FUNNEL_SOUTH_DROP,
    SkillKind.FUNNEL_WEST_ALIGN,
    SkillKind.ALIGN_SOUTH_FIXED,
    SkillKind.FLASH_PULL_WEST_ALIGN,
    SkillKind.FLASH_PULL_SOUTH_ALIGN,
)


def is_west_skill(skill: SkillKind | str) -> bool:
    """Return True if ``skill`` operates from the station's West corridor stance."""
    sk = skill if isinstance(skill, SkillKind) else SkillKind(skill)
    return sk in WEST_CORRIDOR_SKILLS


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
    SkillKind.FUNNEL_SOUTH_DROP: (
        "funnel the dropped SX12-2 fuel tank into the south long-flash feasible basin using bimanual silicone pads"
    ),
    SkillKind.FUNNEL_WEST_ALIGN: (
        "funnel the skewed SX12-2 fuel tank into the west short-flash feasible basin using bimanual silicone pads"
    ),
    SkillKind.FLASH_PULL_WEST_ALIGN: (
        "pull the short HDPE flash from the west corridor to rotate and align the SX12-2 fuel tank into the west deflashing basin without touching the tank hull"
    ),
    SkillKind.FLASH_PULL_SOUTH_ALIGN: (
        "pull the long HDPE flash from the south corridor to align the dropped SX12-2 fuel tank into the south deflashing basin without touching the tank hull"
    ),
    SkillKind.PEEL_SHORT_WEST: (
        "stabilize the SX12-2 fuel tank from the west corridor with the silicone pad and peel off the short HDPE flash in two stages"
    ),
    SkillKind.CHAINED_SOUTH_CYCLE: (
        "funnel the dropped SX12-2 fuel tank into the south basin, stabilize with the silicone pad, and peel off the long HDPE flash"
    ),
    SkillKind.CHAINED_WEST_CYCLE: (
        "funnel the skewed SX12-2 fuel tank into the west basin, stabilize with the silicone pad, and peel off the short HDPE flash"
    ),
    SkillKind.CHAINED_WEST_FLASH_PULL_CYCLE: (
        "pull the short HDPE flash from the west corridor to align the SX12-2 fuel tank without touching the hull, then stabilize with the silicone pad and peel off the short HDPE flash"
    ),
    SkillKind.CHAINED_SOUTH_FLASH_PULL_CYCLE: (
        "pull the long HDPE flash from the south corridor to align the dropped SX12-2 fuel tank without touching the hull, then stabilize with the silicone pad and peel off the long HDPE flash"
    ),
}


def _wrap_angle_rad(angle_rad: float) -> float:
    """Wrap an angle in radians into ``(-pi, pi]``."""
    return float(((float(angle_rad) + math.pi) % (2.0 * math.pi)) - math.pi)


@dataclass(frozen=True)
class FeasibleBasinSpec:
    """SE(2) box defining an empirically-safe feasible basin for a deflashing skill."""

    center_x: float
    center_y: float
    center_yaw_rad: float
    half_x_m: float
    half_y_m: float
    half_yaw_deg: float

    @property
    def half_yaw_rad(self) -> float:
        return math.radians(self.half_yaw_deg)

    def error_to_center(
        self, x: float, y: float, yaw_rad: float
    ) -> tuple[float, float, float]:
        """Return ``(dx, dy, dyaw_rad)`` relative to the basin center."""
        dx = float(x) - self.center_x
        dy = float(y) - self.center_y
        dyaw = _wrap_angle_rad(float(yaw_rad) - self.center_yaw_rad)
        return dx, dy, dyaw

    def contains(self, x: float, y: float, yaw_rad: float) -> bool:
        """Return True iff ``(x, y, yaw_rad)`` lies inside the feasible basin box."""
        dx, dy, dyaw = self.error_to_center(x, y, yaw_rad)
        return (
            abs(dx) <= self.half_x_m
            and abs(dy) <= self.half_y_m
            and abs(math.degrees(dyaw)) <= self.half_yaw_deg
        )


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
    west_base_se2: tuple[float, float, float] = (-0.022, 0.0, 0.0)
    west_nominal_tank_xy_yaw: tuple[float, float, float] = (0.96, 0.0, math.pi / 2.0)

    def get_base_se2(self, skill: SkillKind | str) -> tuple[float, float, float]:
        """Return the nominal ``(x, y, yaw)`` robot base stance for ``skill``."""
        return self.west_base_se2 if is_west_skill(skill) else self.base_se2

    def get_basin(
        self,
        skill: SkillKind | str,
        *,
        base_se2: tuple[float, float, float] | None = None,
    ) -> FeasibleBasinSpec:
        """Return the tight empirically-safe SE(2) feasible basin for ``skill``."""
        sk = skill if isinstance(skill, SkillKind) else SkillKind(skill)
        if is_west_skill(sk):
            wx, wy, wyaw = self.west_nominal_tank_xy_yaw
            center_y = float(base_se2[1]) if base_se2 is not None else wy
            return FeasibleBasinSpec(
                center_x=wx,
                center_y=center_y,
                center_yaw_rad=wyaw,
                half_x_m=0.035,
                half_y_m=0.04,
                half_yaw_deg=4.5,
            )
        nx, ny, nyaw = self.nominal_tank_xy_yaw
        if sk == SkillKind.PEEL_SHORT_FIXED:
            return FeasibleBasinSpec(
                center_x=nx,
                center_y=ny,
                center_yaw_rad=math.pi,
                half_x_m=0.04,
                half_y_m=0.04,
                half_yaw_deg=5.0,
            )
        return FeasibleBasinSpec(
            center_x=nx,
            center_y=ny,
            center_yaw_rad=nyaw,
            half_x_m=0.04,
            half_y_m=0.04,
            half_yaw_deg=5.0,
        )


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
            base_se2=(0.90, -1.180, math.pi / 2.0),
            torso_work_q=(-0.002, -0.001, -0.175),
            waist_yaw_rad=0.0,
            nominal_tank_xy_yaw=(0.90, -0.24, 0.0),
            elbow_floor_margin_m=0.06,
            west_base_se2=(-0.005, 0.0, 0.0),
            west_nominal_tank_xy_yaw=(0.96, 0.0, math.pi / 2.0),
        )
    if kind == StationKind.FRONT_90CM:
        scene_dir = root / "scene_90cm_front"
        return StationSpec(
            kind=kind,
            scene_xml=scene_dir / "tank_deflash_90cm_front.xml",
            layout_json=scene_dir / "scene_layout_90cm_front.json",
            gripper_mode="lpg300_latest",
            fixed_base=True,
            table_height_m=0.767,
            table_x_range=(0.40, 1.40),
            table_y_range=(-0.82, 0.98),
            # Torso front (+0.132 m ahead of base_center) stands 40 cm from table edge
            # on both South (y=-0.82 -> base_y=-1.352) and West (x=+0.40 -> base_x=-0.132).
            base_se2=(0.90, -1.352, math.pi / 2.0),
            torso_work_q=(-0.002, -0.001, -0.175),
            waist_yaw_rad=0.0,
            nominal_tank_xy_yaw=(0.90, -0.43, 0.0),
            elbow_floor_margin_m=0.06,
            west_base_se2=(-0.132, 0.0, 0.0),
            west_nominal_tank_xy_yaw=(0.845, 0.0, math.pi / 2.0),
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
            west_base_se2=(-0.082, 0.0, 0.0),
            west_nominal_tank_xy_yaw=(0.90, 0.0, math.pi / 2.0),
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
            base_se2=(0.90, -1.442, math.pi / 2.0),
            torso_work_q=(-0.42, 0.38, 0.04),
            waist_yaw_rad=0.0,
            nominal_tank_xy_yaw=(0.90, -0.44, 0.0),
            elbow_floor_margin_m=0.06,
            west_base_se2=(-0.022, 0.0, 0.0),
            west_nominal_tank_xy_yaw=(0.96, 0.0, math.pi / 2.0),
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
    stereo_top_crop_frac: float = 0.15
    stereo_bottom_crop_frac: float = 0.10
    stereo_side_crop_frac: float = 0.0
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
    ft_canonical_frame: str = "real_sensor_env_on_tool"
    ft_gravity_compensated: bool = True


@dataclass(frozen=True)
class PhysicsDRSpec:
    """Stratified physics & fracture domain randomization bounds."""

    tank_x_range: tuple[float, float] = (0.80, 1.00)
    tank_y_range: tuple[float, float] = (-0.31, -0.19)
    tank_yaw_deg_range: tuple[float, float] = (-15.0, 15.0)
    funnel_south_x_range: tuple[float, float] = (0.80, 1.00)
    funnel_south_y_range: tuple[float, float] = (-0.36, -0.17)
    funnel_south_yaw_deg_range: tuple[float, float] = (-15.0, 15.0)
    funnel_west_x_range: tuple[float, float] = (0.89, 0.98)
    funnel_west_y_range: tuple[float, float] = (-0.11, 0.10)
    funnel_west_yaw_deg_range: tuple[float, float] = (78.0, 100.0)
    flash_pull_west_x_range: tuple[float, float] = (0.80, 1.00)
    flash_pull_west_y_range: tuple[float, float] = (-0.50, -0.20)
    flash_pull_west_yaw_deg_range: tuple[float, float] = (-15.0, 30.0)
    flash_pull_west_y_nav_offset_m: float = 0.25
    flash_pull_west_base_y_range: tuple[float, float] = (-0.55, 0.16)
    flash_pull_south_chute_dx_range_m: tuple[float, float] = (-0.10, 0.06)
    flash_pull_south_chute_ds_range_m: tuple[float, float] = (-0.16, 0.08)
    flash_pull_south_chute_dyaw_deg_range: tuple[float, float] = (-8.0, 8.0)
    flash_pull_south_chute_friction: float = 0.38
    peel_basin_half_xy_m: float = 0.038
    peel_basin_half_yaw_deg: float = 4.5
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

    min_broken_seams_long: int = 33
    min_broken_ratio_long: float = 1.0
    min_broken_seams_short: int = 21
    min_broken_ratio_short: float = 1.0
    min_align_improvement_m: float = 0.02
    min_clamped_break_ratio: float = 0.70
    max_single_arm_ext_force_n: float = 75.0
    max_brace_force_n: float = 52.0
    # Hard gate stays at 20.5 Nm until Batch 3 removes saturated armature_7=0.8 and retunes
    # CLIP_POP/EAR_PEEL wrist orientation; deploy_wrist_torque_limit_nm tracks the 18.0 Nm deploy cap.
    max_wrist_torque_nm: float = 20.5
    deploy_wrist_torque_limit_nm: float = 18.0
    max_wrist_ext_moment_nm: float = 25.0
    max_tank_tilt_deg: float = 3.0
    max_robot_table_contacts: int = 0
    max_robot_conveyor_contacts: int = 0
    max_robot_plc_contacts: int = 0
    max_robot_self_contacts: int = 0
    max_metal_tank_contacts: int = 0
    max_non_hand_tank_contacts: int = 0
    max_camera_flash_peak_n: float = 3.0
    max_replay_tcp_rmse_mm: float = 5.0
    min_episode_steps_50hz: int = 40
    max_episode_duration_s: float = 80.0
    max_episode_duration_chained_s: float = 115.0
    require_no_ear_premature_break: bool = True
    require_no_pos_y_sheet_tear: bool = True
    require_funnel_in_basin: bool = True
    min_funnel_broken_seams_max: int = 0
    require_hard_zone_brace: bool = True
    min_hard_zone_brace_fn_ratio: float = 0.95
    max_flash_pull_duration_s: float = 30.0
    max_south_flash_pull_duration_s: float = 35.0
    max_flash_pull_wrist_torque_nm: float = 18.0
    max_flash_pull_camera_peak_n: float = 0.0
    max_flash_pull_robot_tank_contacts: int = 0
    max_flash_pull_norm_seam_damage: float = 1.0
    require_tank_supported_on_table: bool = True


@dataclass(frozen=True)
class TankHardZoneSpec:
    """Registered structural hard-boss brace zone in ``tank`` body local coordinates (m)."""

    name: str
    flash_side: str  # "neg_y" (long flash) or "pos_y" (short flash)
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    safe_center_xy: tuple[float, float]
    inset_m: float = 0.010

    def contains(self, x_loc: float, y_loc: float, *, margin_m: float = 0.0) -> bool:
        return (
            self.x_range[0] - margin_m <= x_loc <= self.x_range[1] + margin_m
            and self.y_range[0] - margin_m <= y_loc <= self.y_range[1] + margin_m
        )


# Registered 4 marked X structural hard-boss zones on SX12-2 tank_body.obj:
# - long_X_B (+X robot-RIGHT) & long_X_A (-X robot-LEFT) for neg_y long flash
# - short_X_B (-X robot-RIGHT) & short_X_A (+X robot-LEFT) for pos_y short flash
TANK_HARD_ZONES: dict[str, TankHardZoneSpec] = {
    "long_X_A": TankHardZoneSpec(
        name="long_X_A",
        flash_side="neg_y",
        x_range=(-0.176, -0.112),
        y_range=(-0.306, -0.234),
        safe_center_xy=(-0.144, -0.270),
        inset_m=0.010,
    ),
    "long_X_B": TankHardZoneSpec(
        name="long_X_B",
        flash_side="neg_y",
        x_range=(0.076, 0.138),
        y_range=(-0.406, -0.342),
        safe_center_xy=(0.1065, -0.374),
        inset_m=0.010,
    ),
    "short_X_A": TankHardZoneSpec(
        name="short_X_A",
        flash_side="pos_y",
        x_range=(0.068, 0.123),
        y_range=(0.231, 0.289),
        safe_center_xy=(0.0955, 0.260),
        inset_m=0.008,
    ),
    "short_X_B": TankHardZoneSpec(
        name="short_X_B",
        flash_side="pos_y",
        x_range=(-0.196, -0.132),
        y_range=(0.386, 0.446),
        safe_center_xy=(-0.164, 0.416),
        inset_m=0.010,
    ),
}


def is_point_in_tank_hard_zone(
    x_loc: float,
    y_loc: float,
    *,
    flash_side: str | None = None,
    margin_m: float = 0.0,
) -> bool:
    """Return True if tank-local ``(x_loc, y_loc)`` lies inside a registered hard boss zone."""
    for zone in TANK_HARD_ZONES.values():
        if flash_side is not None and zone.flash_side != flash_side:
            continue
        if zone.contains(x_loc, y_loc, margin_m=margin_m):
            return True
    return False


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
    base_se2: tuple[float, float, float] | None = None
    neg_y_removed: bool = False
    from_chute: bool = False
    chute_dx_m: float = 0.0
    chute_ds_m: float = 0.0
    chute_dyaw_deg: float = 0.0
    chute_friction: float = 0.38

    def __post_init__(self) -> None:
        if not self.task_prompt:
            self.task_prompt = SKILL_TASK_PROMPTS[self.skill]
        if self.base_se2 is not None:
            self.base_se2 = (
                float(self.base_se2[0]),
                float(self.base_se2[1]),
                float(self.base_se2[2]),
            )
        self.from_chute = bool(self.from_chute)
        self.chute_dx_m = float(self.chute_dx_m)
        self.chute_ds_m = float(self.chute_ds_m)
        self.chute_dyaw_deg = float(self.chute_dyaw_deg)
        self.chute_friction = float(self.chute_friction)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["skill"] = self.skill.value
        d["station"] = self.station.value
        d["control_mode"] = self.control_mode.value
        d["recovery_kind"] = self.recovery_kind.value
        if self.base_se2 is not None:
            d["base_se2"] = [float(v) for v in self.base_se2]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeSpec:
        d = dict(data)
        d["skill"] = SkillKind(d["skill"])
        d["station"] = StationKind(d["station"])
        d["control_mode"] = ControlMode(d["control_mode"])
        d["recovery_kind"] = RecoveryKind(d.get("recovery_kind", "none"))
        d["approach_offset_xyz_m"] = tuple(
            d.get("approach_offset_xyz_m", (0.0, 0.0, 0.0))
        )
        raw_base = d.get("base_se2")
        d["base_se2"] = (
            (float(raw_base[0]), float(raw_base[1]), float(raw_base[2]))
            if raw_base is not None
            else None
        )
        d["neg_y_removed"] = bool(d.get("neg_y_removed", False))
        d["from_chute"] = bool(d.get("from_chute", False))
        d["chute_dx_m"] = float(d.get("chute_dx_m", 0.0))
        d["chute_ds_m"] = float(d.get("chute_ds_m", 0.0))
        d["chute_dyaw_deg"] = float(d.get("chute_dyaw_deg", 0.0))
        d["chute_friction"] = float(d.get("chute_friction", 0.38))
        return cls(**d)


@dataclass
class BatchGenConfig:
    """Top-level configuration for a batch simulation generation run."""

    out_dir: Path
    station: StationKind = StationKind.FRONT_95CM
    skills: tuple[SkillKind, ...] = (
        SkillKind.PEEL_LONG_FIXED,
        SkillKind.PEEL_SHORT_FIXED,
    )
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


def load_calibration_bundle(
    calib_dir: Path | None = None,
    station: StationKind | str | None = None,
) -> dict[str, Any]:
    """Load station-isolated Probe-1..4 calibration JSONs from a canonical directory.

    Isolates the ``0980_95cm_c2b`` pack (``StationKind.FRONT_95CM``: 0980 stereo
    90.06 deg head FOV + C2b/D405 62.82 deg wrist FOV) from the ``6214_77cm`` pack
    (``StationKind.FRONT_77CM`` / ``StationKind.LATEST_MOBILE``: 6214 stereo 80.08 deg
    head FOV + D405 62.82 deg wrist FOV) so camera intrinsics never cross-contaminate.
    """
    cdir = Path(calib_dir) if calib_dir is not None else DEFAULT_CALIB_DIR
    station_kind = (
        StationKind(station)
        if isinstance(station, str)
        else (station if station is not None else StationKind.FRONT_95CM)
    )
    use_0980_pack = station_kind in (StationKind.FRONT_95CM, StationKind.FRONT_90CM)
    stereo_fname = "stereo_params_0980.json" if use_0980_pack else "stereo_params.json"
    ft_fname = "ft_gravity_0980.json" if use_0980_pack else "ft_gravity_6214.json"
    calib_pack = "0980_95cm_c2b" if use_0980_pack else "6214_77cm"

    bundle: dict[str, Any] = {
        "calib_dir": str(cdir),
        "station": station_kind.value,
        "calib_pack": calib_pack,
    }
    files_to_load: list[tuple[str, str]] = [
        ("real2sim", "real2sim_6214_calibrated.json"),
        ("ft_gravity", ft_fname),
        ("wrist_intrinsics", "wrist_intrinsics_6214.json"),
        ("stereo_params", stereo_fname),
        ("factory_priors", "line2_factory_priors.json"),
    ]
    if use_0980_pack:
        files_to_load.extend(
            [
                ("real2sim_0980", "real2sim_0980_calibrated.json"),
                ("round2_0980_priors", "round2_0980_priors.json"),
            ]
        )
    for key, fname in files_to_load:
        fpath = cdir / fname
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                bundle[key] = json.load(f)
        else:
            bundle[key] = {}

    # Keep station-specific camera intrinsics/extrinsics and VLA crops synchronized
    # on a shallow-copied nested overlay so 0980 (90.06 deg / 1920x1536) and 6214
    # (80.08 deg / 1280x720) never cross-contaminate or mutate shared dicts.
    r2s = bundle.get("real2sim")
    if isinstance(r2s, dict) and r2s:
        hopt = dict(r2s.get("head_cam_opt") or {})
        vla = dict(r2s.get("vla_contract") or {})
        if use_0980_pack:
            hopt["stereo_calib_source"] = (
                "stereo_params_0980.json (baked 95cm head_cam verified on round2 0980)"
            )
            hopt["native_wh"] = [1920, 1536]
            hopt["fovy"] = 90.06
            hopt["rpy_delta_deg"] = [0.0, 0.0, 0.0]

            wopt = dict(r2s.get("wrist_cam_opt") or {})
            for wcam in ("L_wrist_cam", "R_wrist_cam"):
                w_entry = dict(wopt.get(wcam) or {})
                w_entry["fovy"] = 62.82
                w_entry["pos_delta_mm"] = [0.0, 0.0, 0.0]
                w_entry["rpy_delta_deg"] = [0.0, 0.0, 0.0]
                wopt[wcam] = w_entry
            r2s["wrist_cam_opt"] = wopt

            vc = dict(r2s.get("visual_closure") or {})
            vc_wrists = dict(vc.get("wrist_cams") or {})
            for wcam in ("L_wrist_cam", "R_wrist_cam"):
                vc_entry = dict(vc_wrists.get(wcam) or {})
                vc_entry["fovy_deg"] = 62.82
                vc_entry["pos_delta_m"] = [0.0, 0.0, 0.0]
                vc_entry["pos_delta_mm"] = [0.0, 0.0, 0.0]
                vc_entry["rpy_delta_deg"] = [0.0, 0.0, 0.0]
                vc_wrists[wcam] = vc_entry
            vc["wrist_cams"] = vc_wrists
            r2s["visual_closure"] = vc

            vla["stereo_top_crop_frac"] = 0.15
            vla["stereo_bottom_crop_frac"] = 0.10
            vla["stereo_side_crop_frac"] = 0.0

            r2s_0980 = bundle.get("real2sim_0980")
            if isinstance(r2s_0980, dict) and r2s_0980:
                s3_0980 = r2s_0980.get("s3_params")
                if isinstance(s3_0980, dict) and s3_0980:
                    r2s["s3_params"] = dict(s3_0980)
                    if s3_0980.get("arm_mass_scale") is not None:
                        r2s["arm_mass_scale"] = float(s3_0980["arm_mass_scale"])
                if r2s_0980.get("identified_transport_delay_s") is not None:
                    r2s["identified_transport_delay_s"] = float(
                        r2s_0980["identified_transport_delay_s"]
                    )
                r2s["dynamics_calib_source"] = "real2sim_0980_calibrated.json"
        else:
            hopt["stereo_calib_source"] = "stereo_params.json"
            hopt["native_wh"] = [1280, 720]
            hopt["fovy"] = 80.08

            vla["stereo_top_crop_frac"] = 0.28
            vla["stereo_bottom_crop_frac"] = 0.0
            vla["stereo_side_crop_frac"] = 0.298
        r2s["head_cam_opt"] = hopt
        r2s["vla_contract"] = vla

    return bundle


def load_vla_contract_config(
    calib_dir: Path | None = None,
    station: StationKind | str | None = None,
) -> VlaContractConfig:
    """Build ``VlaContractConfig`` synchronized with ``real2sim_6214_calibrated.json``."""
    base = VlaContractConfig()
    bundle = load_calibration_bundle(calib_dir, station=station)
    vla = (bundle.get("real2sim") or {}).get("vla_contract") or {}
    if not vla:
        return base
    img_sz = vla.get("image_size")
    image_size = (
        (int(img_sz[0]), int(img_sz[1]))
        if isinstance(img_sz, (list, tuple)) and len(img_sz) == 2
        else base.image_size
    )
    cam_lat = dict(base.camera_latency_ms)
    if bundle.get("calib_pack") == "0980_95cm_c2b":
        lat_0980 = (bundle.get("real2sim_0980") or {}).get("camera_latencies_ms") or {}
        for cam_key in ("head_cam", "L_wrist_cam", "R_wrist_cam"):
            entry = lat_0980.get(cam_key)
            if isinstance(entry, dict) and "p50_ms" in entry:
                cam_lat[cam_key] = float(entry["p50_ms"])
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
        stereo_top_crop_frac=float(
            vla.get("stereo_top_crop_frac", base.stereo_top_crop_frac)
        ),
        stereo_bottom_crop_frac=float(
            vla.get("stereo_bottom_crop_frac", base.stereo_bottom_crop_frac)
        ),
        stereo_side_crop_frac=float(
            vla.get("stereo_side_crop_frac", base.stereo_side_crop_frac)
        ),
        cameras=tuple(vla.get("cameras", base.cameras)),
        openpi_camera_map=dict(base.openpi_camera_map),
        camera_latency_ms=cam_lat,
        camera_latency_jitter_ms=dict(base.camera_latency_jitter_ms),
        ft_canonical_frame=base.ft_canonical_frame,
        ft_gravity_compensated=base.ft_gravity_compensated,
    )
