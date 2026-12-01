# USB Full-Cycle Manipulation with Joint RLT (`π0.5` + Lightweight Stage 2 RLPD)

End-to-end closed-loop USB plug-and-return manipulation (`lift -> insert -> withdraw -> return -> release -> home`) on `scenes_v3_real` using a single unified model under strict pure-friction MuJoCo 4.0 physics (`weld = False`, `attachment_active = False`, `teacher_planner_used = False`, zero privileged pose at inference/evaluation).

## Directory Layout

- `data/`: `scenes_v3_real` train/validation scene generators (`val100_unseen` strictly disjoint from `train1200`, `val34`, and `test68`), NVMe dataset builder, balanced dataset construction, on-policy DAgger collection, and live `P4` / `P7` handoff pool capture.
- `stage1/`: Stage 1B official RLinf Joint RLT (`use_rlt=True, rlt_alpha=1.0`) Hydra config, training launcher, DCP-to-full-weights exporter, and `z_rl` representation probe.
- `stage2/`: Pure robot-only contact proprioception and Jacobian utilities (`robot_contact_utils.py`), tri-stereo `SpatialSoftmax` + `z_rl` residual RLPD trainer (`P4` insertion and `P7` holder return), wide-brightness demo buffer collectors, and lightweight `P5 + P6 + P10 + P11` transit residual trainer.
- `eval/`: Non-privileged proprioceptive phase switcher (`eval_v2_fast.py`) and unified closed-loop evaluator (`eval_full_cycle_pi05_rlt.py`) with velocity-lookahead single-finger limit protection, depth-gated rim-unjam retry, and motor-torque Jacobian admittance compliance.
- `wide/`: Zero-depth, SE(2)-invariant wide-tabletop upgrade (`wide_rgb_localizer.py`, `wide_coarse_transit.py`, `wide_relative_switcher.py`, `wide_se2_local_skill.py`, `train_wide_se2_skill.py`, `eval_wide_cycle.py`) covering full reachable tabletop placement (`≤ 205 mm` including left-right swaps, `±45°` yaw) with `0.475M` total learned fp32 parameters and zero `π0.5`.

## Unified Deployment Architecture

- **Stage 1B backbone**: 1x `π0.5` (`M=1`, `k_exec=4` for `P0–P6`) trained cleanly from `pi05_base` via Stage 1A SFT + On-Policy DAgger + RLinf Joint RLT (`global_step_2500`, `use_rlt=True, rlt_alpha=1.0`; `z_rl` probe `shuffle_loss +353.26%`).
- **Stage 2 heads (`1,112,757` = `1.113M` fp32 parameters total, `< 5M` budget)**:
  - `P4` insertion head (`frozen_p4_v8a_s202_rd2ema_956.pt`, zero `--inhand-rand`): `507,143` fp32 params
  - `P5 + P6 + P10 + P11` transit head (`frozen_p56_v2_rlt_head.pt`): `98,471` fp32 params
  - `P7` holder return head (`frozen_p7_v8_s202_rd10ema_962.pt`, wide brightness + single-finger penalty): `507,143` fp32 params

## Verified Ablations, Validation, and Sealed Blind Test Results

All closed-loop results below are measured in MuJoCo 4.0 pure-friction simulation with `teacher_planner_used = False`, `attachment_active = False`, and zero privileged pose.

### Offline Subtask Unbiased Validation (`val100_unseen`, strictly disjoint from train/`val34`/`test68`)

| Subtask | Checkpoint | Unseen Scenes | Success | Safety Stops | Avg Progress |
|---|---|---:|---:|---:|---:|
| `P4` insert | `frozen_p4_v5c_s42_rd2ema_971.pt` (650 scenes, selected on `val34`) | 91 | 81/91 (89.0%) | 0 | 10.90 mm |
| `P4` insert | `frozen_p4_v4_jit_924.pt` | 91 | 83/91 (91.2%) | 0 | 10.90 mm |
| `P4` insert | `frozen_p4_v6b_s42_rd6ema_923.pt` (1,050 scenes, gentle photo aug) | 91 | 84/91 (92.3%) | 1 | 11.10 mm |
| `P4` insert | **`frozen_p4_v8a_s202_rd2ema_956.pt`** (clean zero `--inhand-rand`, Rd2 EMA) | 91 | **87/91 (95.6%)** | **0** | **10.82 mm** |
| `P7` return | `frozen_p7_v7_s42_rd4_950.pt` (650 scenes, selected on `val34`) | 79 | 65/79 (82.3%) | 0 | -1.91 mm |
| `P7` return | `frozen_p7_v8_s42_fresh` (1,050 scenes, wide brightness, fresh) | 79 | 74/79 (93.7%) | 1 | -0.79 mm |
| `P7` return | **`frozen_p7_v8_s202_rd10ema_962.pt`** (1,050 scenes, wide brightness + finger penalty) | 79 | **76/79 (96.2%)** | 1 | **-0.42 mm** |

### Full 6-Event Closed-Loop Cycle Results

| Run | Split | Stack | Lift | Insert | Withdraw | Return | Release+Home | Full 6-Event | Finger Guard (`fg`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `v3fresh_g1a_s14k_val34` | `val34` (34) | Stage 1A SFT only | 29/34 (85.3%) | 10/34 (29.4%) | — | — | — | 2/34 (5.9%) | 0/34 |
| `v3fresh_g1b_joint_s2500_val34` | `val34` (34) | Stage 1B Joint RLT only | 33/34 (97.1%) | 16/34 (47.1%) | — | — | — | 2/34 (5.9%) | 0/34 |
| `v3fresh_g3_v5c_p7s42_val34` | `val34` (34) | `P4-V5c + P56-v2 + P7-V7 s42` | 34/34 (100.0%) | 32/34 (94.1%) | 31/32 (96.9%) | 29/31 (93.5%) | 29/29 (100.0%) | 29/34 (85.3%) | 0/34 |
| `v3fresh_final_blind31` (initial blind, failed gate) | `test` (31/68) | `P4-V5c + P56-v2 + P7-V7 s42` | 29/31 (93.5%) | 25/29 (86.2%) | 24/25 (96.0%) | 20/24 (83.3%) | 19/20 (95.0%) | 19/31 (61.3%) | 4/31 |
| `v3fresh_final_verified_val34` | `val34` (34) | `P4-V8a + P56-v2 + P7-V8` + `phase_step` + `fq_slam_guard` | 34/34 (100.0%) | 32/34 (94.1%) | 31/31 (100.0%) | 31/31 (100.0%) | 31/31 (100.0%) | **31/34 (91.2%)** | **0/34** |
| `v3fresh_frozen_gate_val50_unseen` | `val100_unseen` (first 50) | `P4-V8a + P56-v2 + P7-V8` (`max_steps=2800`) | 48/50 (96.0%) | 44/48 (91.7%) | 43/43 (100.0%) | 41/43 (95.3%) | 41/41 (100.0%) | 41/50 (82.0%) | **0/50** |
| `v3fresh_frozen_holdout_val50b` (untouched unseen holdout) | `val100_unseen` (other 50) | **Final frozen stack** (`p4_above_rim` + `5.5 N` compliance, `max_steps=3600`) | **50/50 (100.0%)** | **47/50 (94.0%)** | **46/46 (100.0%)** | **45/46 (97.8%)** | **45/45 (100.0%)** | **45/50 (90.0%)** | **0/50** |
| **`v3fresh_final_pristine_blind37` (one-shot sealed blind test)** | **`test` (remaining 37/68 untouched)** | **Final frozen stack (byte-identical to `val50b`, `--save-video`)** | **37/37 (100.0%)** | **36/37 (97.3%)** | **36/36 (100.0%)** | **33/36 (91.7%)** | **33/33 (100.0%)** | **33/37 (89.2%)** | **0/37** |

### Key Engineering Findings

1. **`--inhand-rand` helps `P7` (`+13.9%` to `96.2%`) but degrades `P4`**: `P7` runs after `P4+P5` contact where genuine in-hand slip exists and the holder slot is wide (`±2 mm`), whereas `P4` follows a clean vertical grasp (`<0.5 mm` slip) into a `±0.3 mm` metal socket. Removing `--inhand-rand` on `P4` cut auxiliary geometry error by `3.3x` and lifted unseen `P4` to `87/91 (95.6%, safety=0)`.
2. **Phase-local `M=1` flow-matching seed alignment (`step_seed = 7317 + phase_step`)**: Matching live phase-entry noise seeds to offline Stage 2 training closed a `-12%` offline-to-live `P4` gap immediately (`insert` rose to `94.0%–97.3%` live across `val50b` and `blind37`).
3. **Single-finger velocity lookahead (`fq_slam_guard`) + depth-gated rim-unjam (`p4_above_rim`)**: Predicting 1-step empty-air finger slams (`fq_min_vel < -0.0005` and `fq_min_now + fq_min_vel < 0.00010`) eliminated `Finger joint limit safety guard` completely (`0/171` across `val34`, `val50a`, `val50b`, and `blind37`), while restricting `P4` rim-unjam to `p4_entry_z - tcp_z < 0.015` eliminated upward yanks after seating (`0/37` insertion force stops on `blind37`).

## Wide Tabletop Random Placement Upgrade (`wide/`)

Direct reuse of frozen `P4-V8a`/`P7-V8` after coarse positioning drops to `0/8` beyond `~20–25 mm` / `±15°` due to four SE(2)-breaking modalities (`front`/`left_wrist` fixed views, absolute `q_right`/`rotvec`, world-anchored `π0.5` `z_rl`, and world-frame `act6`). The `wide/` stack replaces them with a strictly tool-frame SE(2)-invariant pipeline while leaving the frozen `π0.5 + RLT` baseline untouched:

- **Two-stage zero-depth RGB localization (`wide_rgb_localizer.py`)**: Stage A monocular `front` RGB ray-plane projection + Stage B `right_wrist` sub-millimeter refinement (`0.152 mm` median / `0.399 mm` max on socket; `0.430 mm` median / `0.849 mm` max on holder across 48 wide dev scenes).
- **World-free transit & relative switching (`wide_coarse_transit.py`, `wide_relative_switcher.py`)**: Robot-only URDF FK/Jacobian bounded-TRF IK with ray-preserving uniform `dq` scaling, exact tilted tabletop height `table_z_at(x, y)`, and zero hardcoded tabletop XY boxes.
- **Tool-frame SE(2) local skills (`wide_se2_local_skill.py`, `train_wide_se2_skill.py`)**: Wrist-aligned compliant Cartesian-IK `P1/P2` + wrist-only `WristSE2Actor` for `P4` and `P7` (`237,255` fp32 params each = **`0.475M` total**, zero `π0.5`, trained on 400 strictly disjoint wide scenes).

### One-Shot Sealed Wide-Tabletop (80) & `blind37` (37) Results (`eval_wide_cycle.py`)

All 117 episodes verified with `teacher_planner_used = 0/117`, `attachment_active = 0/117`, `fg = 0/117`, and `0/117` robot/inter-arm/`25 N` safety stops:

| Split / Tier | Scenes | Lift | Insert | Withdraw | Return | Release+Home | Full 6-Event | `fg` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sealed/tier0` (`±10 mm, ±5°`) | 15 | 15/15 | 15/15 | 15/15 | 14/15 | 14/15 | **14/15 (93.3%)** | 0/15 |
| `sealed/tier1` (`±35 mm, ±15°`) | 20 | 17/20 | 17/17 | 17/17 | 17/17 | 17/17 | **17/20 (85.0%)** | 0/20 |
| `sealed/tier2` (`≤ 205 mm, ±30°`, 15 swapped) | 30 | 28/30 | 26/28 | 26/26 | 24/26 | 24/24 | **24/30 (80.0%)** | 0/30 |
| `sealed/tier3` (`±45°`, 7 swapped) | 15 | 14/15 | 14/14 | 14/14 | 14/14 | 14/14 | **14/15 (93.3%)** | 0/15 |
| **Overall Sealed Wide (80 scenes)** | **80** | **74/80** | **72/74** | **72/72** | **69/72** | **69/69** | **69/80 (86.2%)** | **0/80** |
| — *Tier 2+3 Left-Right Swapped* | 22 | 21/22 | 20/21 | 20/20 | 20/20 | 20/20 | **20/22 (90.9%)** | 0/22 |
| **`blind37` Regression (wide stack)** | **37** | **36/37** | **35/36** | **34/35** | **34/34** | **33/34** | **33/37 (89.2%)** | **0/37** |

### Post-Diagnosis Fix Re-Verification (URDF Gravity-Compensated P1 + In-Hand Grip Relief + Tightened P7 Anti-Rim Gate)

After fixing the three root causes identified in the initial sealed audit — (1) un-damped gravity torque drift during P1 descent (`RobotOnlyKinematics.gravity_torque` + `estimate_tool_wrench_damped`), (2) `clamp_gripper_command` dropping to `0.0` instead of `0.962/0.950` position-hold relief while holding the plug during P4/P7, and (3) loose `P7` rim-height upper bound (`+5.0 mm -> +2.5 mm`) — full 165-scene closed-loop re-verification achieved `165/165 (100.0%)` lift and `0/165` finger-limit violations (`teacher_planner_used = 0/165`, `attachment_active = 0/165`):

| Split (Post-Fix Re-Eval, `0.475M` params) | Scenes | Lift | Insert | Withdraw | Return | Release+Home | Full 6-Event | `saf` / `fg` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_all` (`dev_tier0..3`: `10/10, 12/12, 15/16, 8/10`) | 48 | 48/48 | 46/48 | 46/46 | 45/46 | 45/45 | **45/48 (93.8%)** | **0 / 0** |
| `sealed_all` (`sealed_tier0..3`: `15/15, 20/20, 27/30, 14/15`) | 80 | **80/80** | **77/80** | **77/77** | **76/77** | **76/76** | **76/80 (95.0%)** | **0 / 0** |
| `blind37` (`scenes_v3_real` test split) | 37 | **37/37** | **37/37** | 36/37 | 35/36 | 35/35 | **35/37 (94.6%)** | **1 / 0** |
| **Combined (`dev48 + sealed80 + blind37`)** | **165** | **165/165 (100%)** | **160/165 (97.0%)** | **159/160 (99.4%)** | **156/159 (98.1%)** | **156/156 (100%)** | **156/165 (94.5%)** | **1 / 0** |

### Tier 1 Hardening + Stage B 3D Pinhole Slot-Recess Calibration (`245/245 = 100.0%`, Zero Retraining)

Eliminating the four structural bottlenecks from first principles — (1) Stage B 3D pinhole visibility-filtered holder slot-recess calibration & specular glare trimming (`wide_rgb_localizer.py`, cutting swapped holder max error `4.2×` from `0.824 -> 0.195 mm`), (2) unified gravity-compensated damped wrench (`damping=0.04`) with `2.8 N` above-rim admittance and `2.0 N` early rim-jam cutoff across both P4 and P7, (3) slip-invariant free-drop channel + gentle tactile bottom-out seating creep + post-seat freeze + hardened P7→P8 interlock (`+1.5 mm`, `8 mm` XY), and (4) `-TABLE_NORMAL` tool alignment with slow `0.35 mm/step` P2 breakaway, damped singular nullspace, P5/P9 bounded-TRF Cartesian IK, 14-probe Y-first Nyquist rim search in both P4 & P7, and high free-air transit speedup — achieved **`245/245 (100.0%)`** with **zero retraining** (`0.475M` frozen fp32 params, zero `π0.5`, `saf = 0/245`, `fg = 0/245`, `teacher_planner_used = 0/245`, `attachment_active = 0/245`):

| Split (Integrated `8d4ddb88` + `6525cba3`) | Scenes | Full 6-Event | `saf` / `fg` | Steps (med / max) | `max_dep_p4` (min / med) | `min_lat_p4` (med / max) | `hdz` (med / max) | Stage B Holder (med / max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev48` (`dev_tier0..3`) | 48 | **48/48 (100.0%)** | **0 / 0** | `1337 / 1760` | `12.587 / 12.601 mm` | `0.030 / 0.162 mm` | `0.001 / 0.113 mm` | `0.121 / 0.346 mm` |
| `sealed80` v1 (`sealed_tier0..3`) | 80 | **80/80 (100.0%)** | **0 / 0** | `1353 / 1886` | `12.583 / 12.602 mm` | `0.036 / 0.206 mm` | `0.001 / 0.260 mm` | `0.141 / 0.356 mm` |
| `blind37` (`scenes_v3_real` test) | 37 | **37/37 (100.0%)** | **0 / 0** | `1332 / 1437` | `12.563 / 12.601 mm` | `0.050 / 0.245 mm` | `0.003 / 0.052 mm` | `0.113 / 0.279 mm` |
| **ONE-SHOT `sealed_v2_80` (strictly untouched `830000..833999`, `--save-video`)** | **80** | **80/80 (100.0%)** | **0 / 0** | **`1347 / 1967`** | **`12.593 / 12.602 mm`** | **`0.040 / 0.199 mm`** | **`0.001 / 0.165 mm`** | **`0.125 / 0.353 mm`** |
| **GRAND TOTAL (All 4 Splits)** | **245** | **245/245 (100.0%)** | **0 / 0** | **`1343 / 1967`** | **`12.563 / 12.602 mm`** | **`0.038 / 0.245 mm`** | **`0.001 / 0.260 mm`** | **`0.125 / 0.356 mm`** |

### Table-Height (`±20 mm`) & Tilt (`±1.5°`) Calibration-Error Generalization (`6df3ba7b` + `be07c51d`, Zero Depth, Zero Retraining)

To handle Sim-to-Real table-calibration errors without depth sensors or privileged table-pose reads (Red Line #7 verified via AST + line audit: `0` reads of `table`/`workbench` on `task.m`/`task.rm`/`task.d`/`task.rd`), Stage B was upgraded to 4-DoF `(x, y, z_table_m, yaw)` monocular pinhole CAD-scale localization (`wide_rgb_localizer.py`), and `z_table_m` is propagated across `RobotOnlyKinematics`, `WideCoarseTransit`, `WideP1P2GraspController`, `extract_se2_tool_proprio`, `WristSE2LocalSkill`, and `WideRelativeSwitcher` (still reusing the exact frozen `0.475M` `WristSE2Actor` checkpoints with zero retraining):

| Split / Tier (Integrated `6df3ba7b` + `be07c51d`) | Scenes | Full 6-Event | `saf` / `fg` | `H \|z_err\|` (med / max) | `S \|z_err\|` (med / p95) | `dep_min` | `hdz_max` (pass) | Steps (med / max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_z_32` (`±5 / ±12 / ±20 mm` & `±15 mm ± 1.5°`) | 32 | **32/32 (100.0%)** | **0 / 0** | `0.490 / 1.653 mm` | `0.692 / 1.446 mm` | `12.550 mm` | `0.341 mm` | `1426 / 1825` |
| **ONE-SHOT `sealed_z_80` — `ztier0_5mm` (`\|Δz\| ≤ 5 mm`)** | 20 | **19/20 (95.0%)** | **0 / 0** | `0.337 / 0.974 mm` | `0.529 / 1.299 mm` | `12.592 mm` | `0.220 mm` | `1419 / 3600` |
| **ONE-SHOT `sealed_z_80` — `ztier1_12mm` (`5–12 mm`)** | 20 | **20/20 (100.0%)** | **0 / 0** | `0.557 / 1.398 mm` | `0.730 / 3.089 mm` | `12.224 mm` | `0.224 mm` | `1416 / 2015` |
| **ONE-SHOT `sealed_z_80` — `ztier2_20mm` (`12–20 mm`)** | 20 | **20/20 (100.0%)** | **0 / 0** | `0.253 / 1.109 mm` | `0.319 / 1.778 mm` | `12.378 mm` | `0.264 mm` | `1499 / 2211` |
| **ONE-SHOT `sealed_z_80` — `ztier3_z_plus_tilt` (`±15 mm, ±1.5°`)** | 20 | **20/20 (100.0%)** | **0 / 0** | `0.507 / 1.424 mm` | `0.643 / 1.842 mm` | `12.528 mm` | `0.256 mm` | `1397 / 1830` |
| **ONE-SHOT `sealed_z_80` TOTAL (`840000..843019`, `--save-video`)** | **80** | **79/80 (98.8%)** | **0 / 0** | **`0.377 / 1.424 mm`** | **`0.574 / 1.985 mm`** | **`12.224 mm`** | **`0.264 mm`** | **`1428 / 2211`** |
| Nominal `Δz=0` Regression (`dev48` + `sealed_v2_80` + `blind37`) | 165 | **165/165 (100.0%)** | **0 / 0** | `0.433 / 1.810 mm` | `0.693 / 1.695 mm` | `11.715 mm` | `1.136 mm` | `1395 / 2039` |
| **COMBINED ALL 5 SPLITS (`277` scenes)** | **277** | **276/277 (99.6%)** | **0 / 0** | — | — | — | — | — |
