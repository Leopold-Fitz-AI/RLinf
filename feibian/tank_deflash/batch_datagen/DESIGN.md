# First-Principles Optimal Batch Simulation Data Generator (`batch_datagen`)

This package implements a standalone, high-throughput, real2sim2real-aligned batch data generator for SX12-2 fuel tank flash tearing (撕飞边) on the Cruzr S2 dual-arm robot in MuJoCo 4.1.

It lives on its own branch (`feat/deflash-batch-datagen`) inside `feibian/tank_deflash/batch_datagen/` so it introduces **zero conflicts** with ongoing iteration on `feat/usb-rlt-cycle`.

---

## 1. Diagnosis of Current Generators (Root-Cause Audit)

Auditing both the real-world generator (`feibian/数采数据/deflashing/src/deflashing/generate.py`) and the existing MuJoCo generators (`demo_scripted.py`, `se2_skill_collector.py`, `front_pull_controller.py`, `fixed_base_deflash_controller.py`, `sim_collector_bridge.py`, `export_lerobot_v21.py`) revealed four systemic bottlenecks:

| Category | Current Shortcoming | Measured Impact / Evidence |
|---|---|---|
| **Control & Yield** | Hardcoded world waypoints (`demo_scripted.py`: 10,725 lines / 353 coordinate literals); open-loop kinematic replay (`deflashing/generate.py`) without force/slip feedback; `TABLE_RANDOM` sampling unconditioned on reachability; `CLAMP_PEEL` has no bimanual bracing and passes 0-break episodes. | `south_nav` DR yield: **0%–8.3%** (`0/16`, `1/12`); `95cm_front` feasibility: **7.5%–22.5%**; `se2_skill_collector`: **18.75% (3/16)** with 2/3 having `0` broken seams; real MCAP short-flash yield: **40.0% (62/155)**. |
| **Physics & Mechanics** | Uncompensated gravity sag (24–40 mm) causes jaw-straddle misses and table hits; pulling wide flaps loads 3–4 seam nodes simultaneously (75–110 N > 75 N arm cap) and exceeds horizontal tank slide threshold (`12.4 N` unbraced / `~38 N` braced at Probe-2 `mu_table=0.1393`); `fixed_base_deflash_controller.py:1596` has a `FrontPullController` constructor mismatch. | `safety_stop` up to `1,259 N`, tank flips (`177.7°`), `3,875` table contacts under DR. |
| **Sim2Real Contract Bugs** | `sim_collector_bridge.py:544` writes **all-zero `tau_arm_14`**; `PhysicsTape` only logs flex-flash forces in TCP frame (**0 N** on tank-bracing arm vs 30–50 N real!) and `t=0`-only taring leaks ~22 N gravity on wrist rotation; `task.reset()` immediately overwrites calibrated `table_top` friction; `head_pitch_joint=0.0` aimed the calibrated stereo head horizontally (2.9% cropped flash FOV); `stereo_top_crop_frac` drifted (`0.40` vs `0.28`); `ibl_intensity`/`table_roughness`/`wrist_strap_distractor` were dead metadata; `apply_imaging_dr` strobed glare randomly per frame. | Severe train/deploy distribution shift even before visual gap. |
| **Throughput & Storage** | Per-call `MjData(m)` allocations + double-loop `mj_geomDistance` scans; Pass-1 static strided sharding causes stragglers; Pass-2 is single-process and calls `ModelScene.update(data)` 3× per timestep; RGB frames are stored **3×** (`dataset/*.h5`, `dataset_merged.h5`, `vla_contract_25hz/*.h5`); `export_lerobot_v21.py` loads all uncompressed RGB into RAM (1,000 eps ≈ 678 GB -> OOM) and silently falls back to `mp4v` while labeling `h264`. | ~13.4 accepted eps/min (mostly 0-break); ~18–480 MB/episode duplicated 3×; OOM at scale. |

---

## 2. First-Principles Optimal Solution (2-Funnel + Equivariant 4-Skill Architecture)

### Station Stance & Initial Posture (Experimentally Settled)
A joint Pareto sweep across `base_y ∈ [-1.41, -1.20]`, `tank_y ∈ [-0.30, -0.14]`, and initial arm posture (`data_collect_pose_left` vs `_solve_station_home`) established:
- **Working Stance (`lpg300_95cm_front`)**: South `base_se2 = (0.90, -1.242, +pi/2)` with `tank = (0.90, -0.24, 0.0)` (torso `19.0 cm` from south edge, chassis tucked cleanly under the 95 cm tabletop with 0 collisions); West `west_base_se2 = (-0.022, 0.0, 0.0)` with `tank = (0.96, 0.0, +pi/2)` (geometrically dual in robot base frame). A fixed 40 cm stance (`base_y=-1.410, tank_y=-0.144`) is physically out of arm reach (`0/12` funnel, `1/12` long peel).
- **Calibrated Head Pitch**: Setting `head_yaw_joint = 0.001, head_pitch_joint = -0.650` lifts calibrated cropped `head_cam` flash FOV from `2.9%` to **`90.3%`** (`93.7%` uncropped).
- **Skill-Split Home Posture**: `data_collect_pose_left` is used for `funnel_west_align` / `chained_west_cycle` (16/16 zero-penetration across wide West drops `x ∈ [0.89, 1.00], y ∈ [-0.14, 0.14], yaw ∈ [72°, 108°]`); `_solve_station_home()` is used on South skills and `peel_short_west` (16/16 zero-penetration inside the West peel basin, avoiding a 181° wrist snap during untuck).

### Four Production Skills (Robot-Base-Frame Equivariant)
1. **Funnel 1 (`funnel_south_drop`) — `funnel_align.py` (`PlanarSE2Funnel`)**: Moves random South drops (`x ∈ [0.76, 1.04], y ∈ [-0.38, -0.10], yaw ∈ [-20°, +24°]`) into the tight South long-flash feasible basin (`±4 cm, ±5°`) with closed-jaw (`0.0`) silicone palm pads, 8 mm compressed clearance checks (`pos_x` at `-45° pitch, +0.26 lift`), 1-step predicted `_true_metal_nh_clearance` guard, coast-predicted stop, and zero-spring release (`0` torn seams).
2. **Two-Stage Long Peel (`peel_long_fixed`) — `long_flash_two_stage.py` (`TwoStageLongFlashPeeler`)**: Left closed-jaw silicone crown brace (`tfn`-capped `<= 46 N` with off-crown guard) + Right `+X` ear straddle clamp -> brisk `+X` viscoelastic rate-hardening ear flip (`>= 0.38 m/s`, East PLC X-wall guard) -> continuous folded-sheet front-apron sweep + guarded Stage-2 `-X` handover (`enable_stage2=True` default, full `33/33` peel) under `<= 18.0 Nm` wrist torque and 6-channel contact safety gates.
3. **Funnel 2 (`funnel_west_align`) — `funnel_align.py` (`PlanarSE2Funnel`)**: Exact base-frame dual of Funnel 1 aligning skewed West drops (`x ∈ [0.89, 1.00], y ∈ [-0.14, 0.14], yaw ∈ [72°, 108°]`) into the West short-flash feasible basin (`(0.96, 0.0, 90°) ± (3.5 cm, 4.0 cm, 4.5°)`) with `0` torn seams and `0` metal/non-hand contacts.
4. **Two-Stage Short Peel (`peel_short_west` / `peel_short_fixed`) — `short_flash_two_stage.py` (`TwoStageShortFlashPeeler`)**: Alternating-hand `short_hold` sequence (Stage 1: L brace + R peel right end; handoff; Stage 2: R brace + L peel to `21/21` detachment + carry-out), base-frame equivariant across both South and West corridors and verified on both `POSITION_FF` and `MIT_PHASE4`.

### Core Infrastructure
- **`env_adapter.py` (`CalibratedDeflashEnv`)**: Post-`task.reset()` Probe-1..4 physics DR re-application, canonical gravity-free 6-axis wrist F/T (`0.0001 N` free-air error), real 14-D Nm `tau_arm`, 500 Hz MIT Phase-4 torque + `GripperDelayFilter`, and `< 2 ms` bit-exact numpy-only `snapshot_state()` / `restore_state()` (including `d.qacc_warmstart` and `d.efc_force`).
- **`ik_solver.py` (`GuardedDiffIK`)**: Single persistent scratch `MjData`, vectorized sphere-broadphased clearance barriers, base-frame equivariant orientations (`< 1e-12` rotation error), and `< 4.2 ms` `check_pose_reachability()`.
- **`autopsy.py`**: Reusable multi-process paired-CRN Sobol DR evaluator that records per-skill pass rates, rejection histograms, and exact first-violation `(step, phase, geom1, geom2, dist_mm, force_N, tilt_deg)`.
- **`orchestrator.py` & `render_export.py`**: Dynamic `FIRST_COMPLETED` work-stealing Pass 1, dual-arm open-loop `TapeReplayVerifier` (`< 2 mm` RMSE), batched 3-camera `1152x288` atlas Filament PBR Pass 2 with temporally coherent visual DR, parent-grouped zero-leakage train/val splits, and O(1) RAM direct streaming to LeRobot v2.1 (`libx264` H.264 MP4 + native Parquet via `pyarrow` with HDF5 fallback + OpenPI-compatible `norm_stats.json`, `ft_canonical_frame="real_sensor_env_on_tool"`, and `stereo_bottom_crop_frac`).

---

## 3. Usage

```bash
export PYTHONPATH=$(pwd):$(pwd)/feibian/tank_deflash

# Production 4-skill batch generation (Pass 1 physics -> dual-arm replay audit -> Pass 2 Filament PBR + LeRobot v2.1)
.venv-sim/bin/python -m batch_datagen.cli generate \
  --out-dir out/batch_v3 \
  --station lpg300_95cm_front \
  --skills funnel_south_drop,peel_long_fixed,funnel_west_align,peel_short_west \
  --num-episodes 64 \
  --pass1-workers 6 \
  --pass2-workers 4 \
  --num-dr-copies 2 \
  --verify-replay-fraction 0.25 \
  --verify-export

# Per-skill paired-CRN contact autopsy (16 Sobol DR episodes per skill)
.venv-sim/bin/python -m batch_datagen.autopsy \
  --skills funnel_south_drop,peel_long_fixed,funnel_west_align,peel_short_west \
  --n-per-skill 16 \
  --workers 4 \
  --out-json out/autopsy_4skill.json

# Standardized 4-skill Pass 1 + Pass 2 Filament PBR benchmark
.venv-sim/bin/python -m batch_datagen.cli benchmark \
  --out-dir out/bench_4skill \
  --skills funnel_south_drop,peel_long_fixed,funnel_west_align,peel_short_west \
  --num-episodes 16 \
  --pass1-workers 6 \
  --pass2-workers 4 \
  --num-dr-copies 2 \
  --verify-replay-fraction 0.5 \
  --verify-export \
  --json

# Run full unit, integration, and real2sim safety test suite
.venv-sim/bin/python -m pytest -v feibian/tank_deflash/batch_datagen/tests/
```

---

## 4. Measured Results (Apple M5 Max, MuJoCo 4.1, `lpg300_95cm_front`, `MIT_PHASE4`)

### Paired-CRN 16-Episode Sobol DR Autopsy (`base_seed=20261216`, strict `tbl=0, met=0, nh=0, F<=75 N, br<=52 N, tilt<=3.0°`)

| Skill | Baseline CRN | Final CRN | Improvement | Notes |
|---|---|---|---|---|
| `funnel_south_drop` | 7/16 (43.8%) | **15/16 (93.8%)** | +50.0 pp | 0/16 metal, 0/16 non-hand, 0/16 broken seams |
| `peel_long_fixed` | 4/16 (25.0%) | **13/16 (81.2%)** | +56.2 pp | 0/16 force spikes, 0/16 brace spikes, 0/16 L-arm hits |
| `funnel_west_align` | 2/16 (12.5%) | **13/16 (81.2%)** | +68.7 pp | 0/16 metal, 0/16 non-hand, 0/16 broken seams |
| `peel_short_west` | 4/16 (25.0%) | **15/16 (93.8%)** | +68.8 pp | 16/16 strict `c=(0,0,0)` zero-contact |
| **4-Skill Production Mean** | **17/64 (26.6%)** | **56/64 (87.5%)** | **+60.9 pp** | All 4 production skills `>= 81.2%` |

### 4-Skill Multi-Process Pass-1 + Replay + Pass-2 Filament PBR Benchmark (`cli.py benchmark`, `num_episodes=16`, `num_dr_copies=2`)

| Metric | Measured Result |
|---|---|
| Pass-1 Accepted / Attempted | **16 / 23 (69.6% overall yield**, 82.1% prefilter, 6.66 ep/min, 3.88× realtime) |
| Dual-Arm Open-Loop Replay Audit (50% = 8 tapes) | **8/8 PASSED (100%)**, max TCP RMSE **`0.524 mm`** (`< 2.0 mm` limit, `broken_match=True` on 8/8) |
| Pass-2 Filament PBR Render Throughput (4 workers) | **`310.03 policy fps`** (**`930.08 cam/s`**), 32 episodes / 17,950 frames in `57.90 s` |
| Storage & Memory (H.264 MP4 + HDF5) | **`53.21 MB`** total (`45.71 MB` video + `7.01 MB` data), peak RAM `2,585.1 MB`, O(1) streaming |
| Safety Envelope (all 16 accepted tapes) | Peak ext force **`50.68 N`** (`<= 75 N`), peak brace **`40.22 N`** (`<= 52 N`), max tilt **`1.50°`** (`<= 3.0°`) |
| LeRobot v2.1 Export Verification | **`export_verified = True`**, **`0` parent split leakage** (28 train / 4 val) |

### Known Limitations & Next Hardening Targets
- **40 cm fixed-base stance**: Keeping the robot strictly 40 cm from the table edge without base stepping is kinematically out of arm reach (`0/12` funnel, `1/12` long peel). If real-world line policy forbids the 19 cm working stance, add a short mobile-base approach step before Funnel 1.
- **0980 dynamics & metal teeth `solref` cutover (Phase 2)**: Round-2 0980 task MCAPs have been calibrated into `real2sim/calib/ft_gravity_0980.json`, `real2sim_0980_calibrated.json` (`7 ms` transport delay, `arm_mass_scale=1.0627`, unsaturated `armature_7`), and `round2_0980_priors.json`, with `ft_gravity_0980.json`, `publish_is_rectified=false`, and 0980 camera latencies already live in `0980_95cm_c2b`. Switching `0980_95cm_c2b` joint dynamics to `real2sim_0980_calibrated.json` and restoring metal jaw teeth `solref=[0.008, 1.0]` will be landed together with a full 4-skill solver re-verification sweep.
- **Recovery injection under extreme DR**: When `recovery_prob=0.20` injects `-6 mm` Z `APPROACH_OFFSET` on `peel_short_west` or `cooled+heavy` `mid_peel_slip_rebite`, short-peel yield dips on small interleaved batches; clamping `approach_offset_xyz_m[2] >= 0.0` on low-table passes avoids forced table hits.
- **`lpg300_77cm_front` station**: `CalibratedDeflashEnv` passes all adapter/F/T/MIT/snapshot tests on `77cm_front`; full `SkillExecutor` rollouts are tuned and verified on `lpg300_95cm_front`.

---

## 5. Downstream RLinf OpenPI SFT, Policy Serving & Scene Builders

- **OpenPI DataConfig & SFT YAML**: `pi05_cruzr6214_deflash` and `pi05_cruzr0980_deflash` are registered in `rlinf/models/embodiment/openpi/dataconfig/__init__.py` (`LeRobotCruzrDeflashDataConfig` + `CruzrDeflashInputs` / `CruzrDeflashOutputs`, 28-D state / 56-D auto-compaction, 16-D absolute MIT action, `action_horizon=25`, cameras `cam_high` / `wrist_left` / `wrist_right`), matching `examples/sft/config/cruzr6214_deflash_sft_openpi_pi05.yaml`.
- **Policy Server & Failure Replay**: `feibian/tank_deflash/real2sim/policy_server.py` serves WebSocket + MsgPack RPCs for both `2.0-real2sim2real` (56-D) and `2.1-batch-datagen` (28-D) contracts (with `--backend dummy` or `--backend openpi`). `failure_replay_dagger.py` and `run_post_calib_verification.py` support closed-loop failure triage and post-calibration verification.
- **Scene & Bracket Builders**: `feibian/tank_deflash/build_95cm_front_scene.py`, `feibian/tank_deflash/build_77cm_front_scene.py`, and `feibian/夹爪/assembled/build_c2b_camera_brackets.py` reproduce the 95 cm / 77 cm MuJoCo scenes and C2b D405 wrist brackets.
