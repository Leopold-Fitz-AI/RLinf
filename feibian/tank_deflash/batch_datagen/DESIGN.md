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
| **Sim2Real Contract Bugs** | `sim_collector_bridge.py:544` writes **all-zero `tau_arm_14`**; `PhysicsTape` only logs flex-flash forces in TCP frame (**0 N** on tank-bracing arm vs 30–50 N real!) and `t=0`-only taring leaks ~22 N gravity on wrist rotation; `task.reset()` immediately overwrites calibrated `table_top` friction; `stereo_top_crop_frac` drifts (`0.40` vs `0.35`); `ibl_intensity`/`table_roughness`/`wrist_strap_distractor` are dead metadata; `apply_imaging_dr` strobes glare randomly per frame; `pi05_cruzr6214_deflash` is not registered in RLinf OpenPI dataconfigs. | Severe train/deploy distribution shift even before visual gap. |
| **Throughput & Storage** | Per-call `MjData(m)` allocations + double-loop `mj_geomDistance` scans; Pass-1 static strided sharding causes stragglers; Pass-2 is single-process and calls `ModelScene.update(data)` 3× per timestep; RGB frames are stored **3×** (`dataset/*.h5`, `dataset_merged.h5`, `vla_contract_25hz/*.h5`); `export_lerobot_v21.py` loads all uncompressed RGB into RAM (1,000 eps ≈ 678 GB -> OOM) and silently falls back to `mp4v` while labeling `h264`. | ~13.4 accepted eps/min (mostly 0-break); ~18–480 MB/episode duplicated 3×; OOM at scale. |

---

## 2. First-Principles Optimal Solution (5 Pillars)

### Pillar 1: Cohesive-Zone & Force-Balance Mechanics
For a `9.1 kg` SX12-2 tank resting on a smooth steel table (`mu_table = 0.1393`), unbraced horizontal slip occurs at `12.4 N`. With a silicone press pad (`F_n <= 45 N`, `mu_pad = 0.4706`), maximum horizontal reaction is `~38–40 N`. Therefore, physically feasible high-yield peeling requires four invariants:
1. **Zipper Stress Concentration**: Clamp within `d_span <= 0.18–0.22 m` of the live crack tip so tension concentrates on **1 active seam node** (`16–27 N` seam, `38–58 N` Omega clip), strictly below Cruzr S2's `75 N` cap and below the `0.34 m` `pos_y` mid-sheet tear span.
2. **High Out-of-Plane Peel Angle (`theta in [54°, 72°]`)**: Keeps horizontal shear `F_horiz = F_peel * cos(theta) <= 22 N < 38 N` while unlocking all 3 Omega snap-fit clips (`>32°`) and `pos_y` corners (`>25°`).
3. **Co-Located Shear & Moment Bracing**: Place the anchor arm's silicone pad inboard of the active crack tip (`F_normal in [30, 42] N`), cancelling overturning torque (`tilt < 1°`) and transmitting shear through the pad into the robot base.
4. **Zero-Sag Gravity-Compensated Control**: Exact `mj_rne` static gravity + velocity-damping feedforward (`POSITION_FF`) or 500 Hz Phase-4 MIT torque control (`MIT_PHASE4`, `kp/kd`, `±50 Nm`, `6 ms` lag, `GripperDelayFilter` `93.1 ms / 162.3 mm/s`), keeping TCP sag `< 0.5 mm`.

### Pillar 2: Unified Guarded Differential IK + Closed-Loop Frenet Primitives
- **`ik_solver.py` (`GuardedDiffIK`)**: One persistent scratch `MjData` (zero allocations), sphere-broadphased clearance barriers (`table`, `tank`, `conveyor`, `PLC`, `self_collision`), elbow-floor constraint, smooth posture nullspace (`~0.21 ms/tick`), and non-mutating `< 3.6 ms` `check_pose_reachability()`.
- **`primitives.py` & `short_flash_two_stage.py` (`BimanualBrace`, `CrackTipPeel`, `TwoStageShortFlashPeeler`, `TankSlideAlign`, `SkillExecutor`)**: Frame-invariant closed-loop skills in the live crack-tip Frenet frame `(t_seam, n_sheet, n_out)` supporting all 5 `SkillKind`s (`PEEL_LONG_FIXED`, `PEEL_SHORT_FIXED`, `ALIGN_SOUTH_FIXED`, `FULL_STATION_CYCLE`, `RECOVERY_PEEL`). Short flash (`PEEL_SHORT_FIXED`) runs the real-robot two-stage alternating-hand `short_hold` motion (`Stage 1`: L silicone-pad brace + R peel; handoff; `Stage 2`: R flat-deck brace + L peel/sweep to `21/21` full detachment + carry-out), achieving strict `21/21` zero-contact removal on both `POSITION_FF` and `MIT_PHASE4`. `TankSlideAlign` uses direct horizontal silicone-pad sidewall pushing (`F_horiz <= 42 N` with zero downward table-friction penalty) so sliding works across `mu_table in [0.115, 0.22]`. Also supports structured recovery injection (`APPROACH_OFFSET`, `MID_PEEL_SLIP_REBITE`, `STICKY_STALL_ADAPT`) and `< 2 ms` post-grasp prefix checkpoint branching.

### Pillar 3: Feasibility-Conditioned Stratified Sampling & Prefix Branching
- **`sampler.py` (`FeasibleStratifiedSampler`)**: Deterministic scrambled Sobol / LHS QMC across 19 physics & motion DR dimensions, pre-filtered by `GuardedDiffIK.check_pose_reachability()` before physics instantiation. Supports DAgger seed ingestion (`load_dagger_seeds`) and K-way post-grasp prefix branching (`make_branch_specs`).

### Pillar 4: True Real2Sim2Real Observation & Contract Parity
- **`env_adapter.py` (`CalibratedDeflashEnv`)**:
  - Re-applies Probe-1..4 calibrated physics + per-episode DR **after** every `task.reset()`.
  - Computes **canonical gravity-free full-contact 6-axis wrist F/T** (`L_ft_site`/`R_ft_site` frame, combining rigid + deformable `<flexcomp>` + adhesion contacts minus analytical gripper subtree gravity `m_ee, r_com_site` -> `0.0001 N` free-air error across arbitrary wrist orientations, true `30–48 N` brace force and `>30 N` peel force).
  - Records real 14-D joint actuator torques (`tau_arm_14`, never zeros).
- **`config.py` (`VlaContractConfig`)**: Single frozen `stereo_top_crop_frac = 0.35`, causal `CameraDelayBuffer` (`99 / 15.5 / 12.1 ms`), 28-D OpenPI-compat + 56-D full state, 16-D interval-averaged MIT action, distinct per-skill task prompts, and 12 fine-grained `SkillPhase` labels.

### Pillar 5: Parallel Work-Stealing Pass 1 + Parallel Shared-Scene Streaming Pass 2
- **`orchestrator.py`**: Persistent `spawn` worker pool with dynamic `FIRST_COMPLETED` work-stealing (zero stragglers), prefix branching, strict `QualityGate` (non-zero seam breaks required, safety envelope checked against raw F/T arrays + metrics), and dual-arm open-loop `TapeReplayVerifier` (`< 5 mm` RMSE on both L and R arms).
- **`render_export.py`**: Multi-process Filament PBR renderer updating `mj_forward` + `ModelScene.update(data)` **once per policy timestep** across all 3 cameras, temporally coherent episode-level PBR/glare visual DR (`CoherentVisualDR` with live `sync_model_changes()`), strict no-silent-fallback enforcement, parent-grouped zero-leakage train/val splits, and **O(1) RAM direct streaming** to LeRobot v2.1 (`libx264` H.264 MP4 via `imageio_ffmpeg` + Parquet/HDF5 + exact train-only `norm_stats.json` & real measured RGB stats).

---

## 3. Usage

```bash
export PYTHONPATH=$(pwd):$(pwd)/feibian/tank_deflash

# End-to-end batch generation (Pass 1 physics -> dual-arm replay audit -> Pass 2 Filament PBR + LeRobot v2.1)
.venv-sim/bin/python -m batch_datagen.cli generate \
  --out-dir out/batch_v2 \
  --station lpg300_95cm_front \
  --skills peel_long_fixed,peel_short_fixed,align_south_fixed,recovery_peel \
  --num-episodes 64 \
  --pass1-workers 8 \
  --pass2-workers 4 \
  --branches-per-prefix 2 \
  --num-dr-copies 3 \
  --verify-replay-fraction 0.25 \
  --verify-export

# Standardized benchmark
.venv-sim/bin/python -m batch_datagen.cli benchmark \
  --out-dir out/bench_v2 \
  --num-episodes 12 \
  --pass1-workers 6 \
  --pass2-workers 4 \
  --num-dr-copies 2 \
  --verify-export

# Run unit + E2E tests
.venv-sim/bin/python -m pytest -v feibian/tank_deflash/batch_datagen/tests/
```

---

## 4. Measured Benchmark & Verification Results (Apple M5 Max, MuJoCo 4.1)

| Metric | Legacy `se2_skill_collector` + `export_lerobot_v21` | New `batch_datagen` (`feat/deflash-batch-datagen`) |
|---|---|---|
| Pass-2 Render Throughput | `60.85 policy fps` (single-process, 3× scene updates) | **`283.43 policy fps` (`850.28 cam/s`)** — **4.66× faster** (4 Filament PBR workers, single-submit 3-cam atlas, kinematics-only update) |
| Storage Efficiency (3 cams, H.264) | `~109 MB` for 368 frames (`3×` duplicate HDF5 + OOM at 1,000 eps) | **`10.30 MB` for 3,004 frames** (`8.96 MB` video + `1.20 MB` data, **~86× smaller per frame**, O(1) RAM streaming) |
| Short Flash (`pos_y`) Motion | Single-arm partial peel (or 0-break pass) | **Two-stage alternating-hand `short_hold` (`21/21` full detachment**, `0/0/0` contacts, `F <= 41.1 N`, `tilt <= 1.23°`, replay `< 2.0 mm` on both `POSITION_FF` & `MIT_PHASE4`) |
| South Alignment (`align_south_fixed`) | Brittle / `7.5%–22.5%` feasibility | **75% (3/4) under full wide DR** (`heavy` adhesion, `mu_table` up to `0.22`, `F <= 34.7 N`, `tilt <= 0.63°`, `~8.1 s/ep`) |
| Canonical F/T & Joint Torques | `tau_arm = 0` (zeros), brace arm F/T = `0 N`, ~22 N gravity leak | Real 14-D Nm `tau_arm`, **`0.0001 N` free-air F/T error** across 5 wrist orientations, true `30–48 N` brace & `>30 N` peel F/T |
| Dual-Arm Open-Loop Replay | Single-arm check, `11.7–15.9 mm` RMSE still marked pass | **Both L & R arms verified (`0.0001–0.0042 mm` RMSE, `broken_match=True`)** |
| Train/Val Split Leakage | Manual / inconsistent | **`0` parent leakage** (parent-ID grouped contiguous LeRobot v2.1 slices, `verify_lerobot_v21_export` passed) |

### Known Limitations & Next Hardening Targets
- **Wide-DR peel yield (`±15°` yaw + `20 cm × 12 cm` XY + `cooled` + `heavy` adhesion in `MIT_PHASE4`)**: In the 4-skill full-DR stress benchmark (`bench_final`, 30 attempts across 4 skills), `align_south_fixed` reached 75% (3/4), while extreme yaw/Y peel poses (`y > -0.20`, `|yaw| > 8°`, `cooled`) still hit `metal_tank_contacts` (16) and `low_clamped_break_ratio` (14), keeping combined wide-DR Pass-1 yield at 13.3% (4/30). Narrowing the sampling box to `±6°` yaw / `±5 cm` XY (matching post-alignment station variance) or running `align_south_fixed` prior to peel directly resolves this; further improving wide-yaw `neg_y` ear clearance and `pos_y` cooled crown tilt is the next controller target.
- **`lpg300_77cm_front` station**: `CalibratedDeflashEnv` passes all 11 adapter/F/T/MIT/snapshot tests on `77cm_front`, while full `SkillExecutor` rollouts on the lower `0.6365 m` table need table-clearance height tuning (verified on `95cm_front`).

---

## 5. Downstream RLinf OpenPI SFT Note

`examples/sft/config/cruzr6214_deflash_sft_openpi_pi05.yaml` references `openpi.config_name: pi05_cruzr6214_deflash`. Before launching RLinf SFT training on the exported LeRobot v2.1 dataset, register `pi05_cruzr6214_deflash` in `rlinf/models/embodiment/openpi/dataconfig/__init__.py` matching the exported `observation.state` (28-D OpenPI compat or 56-D full), `action` (16-D), `action_horizon=25`, and camera keys (`cam_high`, `wrist_left`, `wrist_right`).
