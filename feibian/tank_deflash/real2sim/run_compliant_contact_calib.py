# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Part 1A: Compliant contact-force amplitude calibration (silicone pad solref + tank pose + flexcomp verify)."""

from __future__ import annotations

import json
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from feibian.tank_deflash.real2sim.mcap_loader import (
    ARM_IDS,
    RealEpisode,
    load_real_episode,
)
from feibian.tank_deflash.real2sim.mit_controller import (
    DEFAULT_SCENE_XML,
    PHASE4_ARM_KD,
    PHASE4_ARM_KP,
    PHASE4_ARM_TORQUE_LIMIT,
    GripperDelayFilter,
    GripperDynamicsSpec,
    SimBindings,
    SysIdParams,
    apply_dynamics_in_place,
    build_real2sim_model,
    map_real_grip_to_finger_q,
    read_sim_ft_wrench_gravity_free,
)
from feibian.tank_deflash.real2sim.replay_align import (
    ARTIFACT_DIR,
    DEFAULT_MCAP_DIR,
    DEFAULT_OUT_DIR,
)
from feibian.tank_deflash.real2sim.run_sysid import (
    build_mass_compensated_rigid_tank_xml,
)

CALIB_JSON = Path(__file__).resolve().parent / "calib" / "real2sim_6214_calibrated.json"


def lowpass_1pole_clean(
    x: np.ndarray, dt: float, cutoff_hz: float = 8.0, skip_n: int = 5
) -> np.ndarray:
    """Causal 1-pole low-pass initialized AFTER the t=0 settlement spike."""
    alpha = (2.0 * math.pi * cutoff_hz * dt) / (1.0 + 2.0 * math.pi * cutoff_hz * dt)
    out = np.empty_like(x)
    s0 = min(skip_n, len(x) - 1)
    init_val = np.median(x[s0 : min(len(x), s0 + 10)], axis=0)
    out[:s0] = init_val
    out[s0] = init_val
    for i in range(s0 + 1, len(x)):
        out[i] = out[i - 1] + alpha * (x[i] - out[i - 1])
    return out


def build_shifted_scene_xml(
    src_xml: Path,
    dst_xml: Path,
    tank_x: float,
    tank_y: float = 0.0,
    tank_z: float = 0.817,
    keep_flexcomp: bool = False,
    fix_tank_body: bool = True,
) -> Path:
    """Shift tank (and optional flexcomp flash meshes) to (tank_x, tank_y, tank_z) with robot at base_x=0."""
    if not keep_flexcomp:
        build_mass_compensated_rigid_tank_xml(src_xml, dst_xml)
    else:
        tree = ET.parse(src_xml)
        root = tree.getroot()
        src_dir = src_xml.parent.resolve()
        for inc in root.findall(".//include"):
            f = inc.attrib.get("file", "")
            if f and not Path(f).is_absolute():
                inc.attrib["file"] = str((src_dir / f).resolve())
        for comp in root.findall(".//compiler"):
            for attr in ("meshdir", "texturedir"):
                if attr in comp.attrib and not Path(comp.attrib[attr]).is_absolute():
                    comp.attrib[attr] = str((src_dir / comp.attrib[attr]).resolve())
        for elem in list(root.findall(".//asset/mesh")) + list(
            root.findall(".//asset/texture")
        ):
            f = elem.attrib.get("file", "")
            if f and not Path(f).is_absolute():
                elem.attrib["file"] = str((src_dir / f).resolve())
        for fc in root.findall(".//flexcomp"):
            f = fc.attrib.get("file", "")
            if f and not Path(f).is_absolute():
                fc.attrib["file"] = str((src_dir / f).resolve())
        dst_xml.parent.mkdir(parents=True, exist_ok=True)
        tree.write(dst_xml, encoding="utf-8")

    tree = ET.parse(dst_xml)
    root = tree.getroot()
    dx = tank_x - 0.94
    dy = tank_y - 0.0
    dz = tank_z - 0.817
    wb = root.find("worldbody")
    if wb is not None:
        for b in wb.findall("body"):
            bname = b.attrib.get("name", "")
            if bname == "tank" or bname.startswith(("clip_boss", "negx_bolster")):
                pos = [float(v) for v in b.attrib.get("pos", "0 0 0").split()]
                b.attrib["pos"] = (
                    f"{pos[0] + dx:.6f} {pos[1] + dy:.6f} {pos[2] + dz:.6f}"
                )
        for fc in wb.findall("flexcomp"):
            pos = [float(v) for v in fc.attrib.get("pos", "0 0 0").split()]
            fc.attrib["pos"] = f"{pos[0] + dx:.6f} {pos[1] + dy:.6f} {pos[2] + dz:.6f}"
        if fix_tank_body:
            for b in wb.findall("body"):
                if b.attrib.get("name") == "tank":
                    for fj in list(b.findall("freejoint")):
                        b.remove(fj)
    tree.write(dst_xml, encoding="utf-8")
    return dst_xml


def apply_silicone_pad_compliance_in_place(
    model: mujoco.MjModel,
    pad_timeconst: float,
    pad_dampratio: float = 1.0,
    pad_solimp: tuple[float, float, float] = (0.85, 0.95, 0.004),
    tank_timeconst: float | None = None,
) -> None:
    """Mutate silicone pad (L/R_side_palm_pad_col), jaw, and tank geom contact compliance in-place."""
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        low = gname.lower()
        if any(tok in low for tok in ("palm_pad", "sponge", "jaw", "finger")):
            model.geom_solref[gid, 0] = float(pad_timeconst)
            model.geom_solref[gid, 1] = float(pad_dampratio)
            model.geom_solimp[gid, 0] = float(pad_solimp[0])
            model.geom_solimp[gid, 1] = float(pad_solimp[1])
            model.geom_solimp[gid, 2] = float(pad_solimp[2])
        elif tank_timeconst is not None and "tank_body_hull" in low:
            model.geom_solref[gid, 0] = float(tank_timeconst)
            model.geom_solref[gid, 1] = float(pad_dampratio)
            model.geom_solimp[gid, 0] = float(pad_solimp[0])
            model.geom_solimp[gid, 1] = float(pad_solimp[1])
            model.geom_solimp[gid, 2] = float(pad_solimp[2])


def replay_compliant_contact(
    ep: RealEpisode,
    b: SimBindings,
    params: SysIdParams,
    tau_bias_14: np.ndarray,
    pad_timeconst: float,
    tank_timeconst: float,
    pad_solimp: tuple[float, float, float] = (0.85, 0.95, 0.004),
) -> dict[str, Any]:
    """500 Hz MIT replay with latest 6214 GripperDelayFilter, silicone pad compliance, and clean tare."""
    model, data = b.model, b.data
    apply_dynamics_in_place(b, params)
    apply_silicone_pad_compliance_in_place(
        model,
        pad_timeconst=pad_timeconst,
        pad_dampratio=1.0,
        pad_solimp=pad_solimp,
        tank_timeconst=tank_timeconst,
    )
    mujoco.mj_resetData(model, data)

    q0 = ep.state_q[0]
    data.qpos[b.joint_qadr] = q0
    data.qvel[b.joint_vadr] = 0.0
    for k in range(3):
        data.qpos[b.base_qadr[k]] = 0.0
        data.ctrl[b.base_act[k]] = 0.0
    for jid, aid in b.non_arm_act_id.items():
        data.ctrl[aid] = float(q0[jid])

    dt = float(model.opt.timestep)
    grip_flt = {
        s: GripperDelayFilter(params.gripper_dynamics, dt_s=dt) for s in ("L", "R")
    }
    for side in ("L", "R"):
        g0 = float(ep.grip_state_pos[side][0]) if len(ep.grip_state_pos[side]) else 0.05
        grip_flt[side].reset(g0)
        qf = map_real_grip_to_finger_q(g0, b.finger_open, b.finger_closed)
        data.qpos[b.finger_qadr[side][0]] = qf
        data.qpos[b.finger_qadr[side][1]] = qf
        data.ctrl[b.finger_act[side][0]] = qf
        data.ctrl[b.finger_act[side][1]] = qf
    mujoco.mj_forward(model, data)

    eval_t = ep.state_t
    eval_q_real = ep.state_q[:, list(ARM_IDS)]
    n_eval = len(eval_t)

    kp_14 = ep.cmd_kp if np.all(ep.cmd_kp > 0) else PHASE4_ARM_KP
    kd_14 = ep.cmd_kd if np.all(ep.cmd_kd > 0) else PHASE4_ARM_KD

    sim_q = np.zeros((n_eval, 14), dtype=np.float64)
    sim_ft_l = np.zeros((n_eval, 3), dtype=np.float64)
    sim_ft_r = np.zeros((n_eval, 3), dtype=np.float64)

    cmd_idx = 0
    n_cmd = len(ep.cmd_t)
    gc_idx = {"L": 0, "R": 0}
    grip_target = {
        s: float(ep.grip_state_pos[s][0]) if len(ep.grip_state_pos[s]) else 0.05
        for s in ("L", "R")
    }
    t_sim = float(eval_t[0])
    arm_qadr, arm_vadr, arm_act = b.arm_qadr, b.arm_vadr, b.arm_act_id

    for i_ev in range(n_eval):
        target_t = float(eval_t[i_ev])
        while t_sim + 0.5 * dt < target_t:
            while cmd_idx + 1 < n_cmd and ep.cmd_t[cmd_idx + 1] <= t_sim:
                cmd_idx += 1
            for side in ("L", "R"):
                gct = ep.grip_cmd_t[side]
                while gc_idx[side] < len(gct) and gct[gc_idx[side]] <= t_sim:
                    grip_target[side] = float(ep.grip_cmd_pos[side][gc_idx[side]])
                    gc_idx[side] += 1
                g_pos = grip_flt[side].step(grip_target[side], dt)
                qf = map_real_grip_to_finger_q(g_pos, b.finger_open, b.finger_closed)
                data.ctrl[b.finger_act[side][0]] = qf
                data.ctrl[b.finger_act[side][1]] = qf
            mujoco.mj_step1(model, data)
            q = data.qpos[arm_qadr]
            dq = data.qvel[arm_vadr]
            tau = (
                kp_14 * (ep.cmd_q[cmd_idx] - q)
                + kd_14 * (ep.cmd_dq[cmd_idx] - dq)
                + ep.cmd_tau[cmd_idx]
                + tau_bias_14
            )
            data.ctrl[arm_act] = np.clip(
                tau, -PHASE4_ARM_TORQUE_LIMIT, PHASE4_ARM_TORQUE_LIMIT
            )
            mujoco.mj_step2(model, data)
            t_sim += dt

        sim_q[i_ev] = data.qpos[arm_qadr]
        sim_ft_l[i_ev] = read_sim_ft_wrench_gravity_free(b, "L")[:3]
        sim_ft_r[i_ev] = read_sim_ft_wrench_gravity_free(b, "R")[:3]

    # Clean startup: skip initial 0.15 s settle impulse before filtering & taring over [0.15 s, 0.65 s]
    dt_ev = float(np.median(np.diff(eval_t))) if n_eval > 1 else 0.02
    skip_n = max(3, int(round(0.15 / dt_ev)))
    sim_ft_l_f = lowpass_1pole_clean(sim_ft_l, dt_ev, cutoff_hz=8.0, skip_n=skip_n)
    sim_ft_r_f = lowpass_1pole_clean(sim_ft_r, dt_ev, cutoff_hz=8.0, skip_n=skip_n)

    real_ft_net, sim_ft_net = {}, {}
    t_rel = eval_t - eval_t[0]
    tare_mask = (t_rel >= 0.15) & (t_rel <= 0.65)
    if int(np.sum(tare_mask)) < 5:
        tare_mask = t_rel <= 0.5

    for side, sft in (("L", sim_ft_l_f), ("R", sim_ft_r_f)):
        rt, rw = ep.ft_t[side], ep.ft_wrench[side][:, :3]
        rwi = np.column_stack([np.interp(eval_t, rt, rw[:, k]) for k in range(3)])
        real_ft_net[side] = np.linalg.norm(
            rwi - np.median(rwi[tare_mask], axis=0), axis=1
        )
        sim_ft_net[side] = np.linalg.norm(
            sft - np.median(sft[tare_mask], axis=0), axis=1
        )

    eval_mask = t_rel >= 0.15
    q_err = np.abs(sim_q[eval_mask] - eval_q_real[eval_mask])
    ft_out = {}
    for side in ("L", "R"):
        rn = real_ft_net[side][eval_mask]
        sn = sim_ft_net[side][eval_mask]
        r_corr = (
            float(np.corrcoef(rn, sn)[0, 1])
            if np.std(rn) > 1e-6 and np.std(sn) > 1e-6
            else 0.0
        )
        r_pk, s_pk = float(np.max(rn)), float(np.max(sn))
        r_p95, s_p95 = float(np.percentile(rn, 95)), float(np.percentile(sn, 95))
        ft_out[side] = {
            "real_peak_n": round(r_pk, 1),
            "sim_peak_n": round(s_pk, 1),
            "peak_rel_err_pct": round(100.0 * abs(s_pk - r_pk) / max(1.0, r_pk), 1),
            "real_p95_n": round(r_p95, 1),
            "sim_p95_n": round(s_p95, 1),
            "p95_rel_err_pct": round(100.0 * abs(s_p95 - r_p95) / max(1.0, r_p95), 1),
            "corr_r": round(r_corr, 3),
        }

    return {
        "episode": ep.name,
        "all_q_p50_rad": round(float(np.median(q_err)), 4),
        "all_q_p95_rad": round(float(np.percentile(q_err, 95)), 4),
        "ft": ft_out,
        "series": {
            "t": eval_t,
            "real_ft_L": real_ft_net["L"],
            "sim_ft_L": sim_ft_net["L"],
            "real_ft_R": real_ft_net["R"],
            "sim_ft_R": sim_ft_net["R"],
        },
    }


def main() -> None:
    calib = json.loads(CALIB_JSON.read_text(encoding="utf-8"))
    s3 = calib["s3_params"]
    tau_bias = np.asarray(calib["s3_tau_bias_14"], dtype=np.float64)
    params = SysIdParams(
        controller_mode="mit_phase4",
        armature_7=tuple(s3["armature_7"]),
        damping_7=tuple(s3["damping_7"]),
        frictionloss_7=tuple(s3["frictionloss_7"]),
        arm_mass_scale=float(calib["arm_mass_scale"]),
        use_mcap_tau_ff=True,
        gripper_dynamics=GripperDynamicsSpec(),
        robot_only=False,
    )

    mcaps = sorted(DEFAULT_MCAP_DIR.glob("*.mcap"))
    ep001 = load_real_episode(mcaps[0], load_video_bytes=False)  # blind 1
    ep002 = load_real_episode(mcaps[1], load_video_bytes=False)  # blind 2
    ep003 = load_real_episode(mcaps[2], load_video_bytes=False)  # cal 1
    ep004 = load_real_episode(mcaps[3], load_video_bytes=False)  # cal 2

    # 1. Fast sweep over tank_x, tank_y, and silicone pad/tank compliance on calibration ep003 & ep004
    print(
        "[1A] Sweeping (tank_x, tank_y, silicone_pad solref) on calibration ep003 & ep004..."
    )
    best_score = 1e9
    best_cfg: dict[str, Any] = {}
    sweep_log = []
    tmp_xml = DEFAULT_OUT_DIR / "tmp_compliant_sweep.xml"

    for tank_x in (0.70, 0.72, 0.74, 0.76):
        for tank_y in (0.0, -0.02):
            build_shifted_scene_xml(
                DEFAULT_SCENE_XML,
                tmp_xml,
                tank_x=tank_x,
                tank_y=tank_y,
                keep_flexcomp=False,
            )
            b = build_real2sim_model(params, scene_xml=tmp_xml)
            for pad_tc, tank_tc, simp in (
                (0.018, 0.010, (0.90, 0.97, 0.002)),
                (0.030, 0.020, (0.80, 0.92, 0.006)),
                (0.045, 0.035, (0.70, 0.88, 0.012)),
                (0.065, 0.050, (0.60, 0.82, 0.018)),
            ):
                r3 = replay_compliant_contact(
                    ep003, b, params, tau_bias, pad_tc, tank_tc, simp
                )
                r4 = replay_compliant_contact(
                    ep004, b, params, tau_bias, pad_tc, tank_tc, simp
                )
                # Score: maximize R & L correlation and minimize peak & p95 amplitude error
                r_corr = 0.5 * (r3["ft"]["R"]["corr_r"] + r4["ft"]["R"]["corr_r"])
                l_corr = 0.5 * (r3["ft"]["L"]["corr_r"] + r4["ft"]["L"]["corr_r"])
                r_pk_err = 0.5 * (
                    r3["ft"]["R"]["peak_rel_err_pct"]
                    + r4["ft"]["R"]["peak_rel_err_pct"]
                )
                r_p95_err = 0.5 * (
                    r3["ft"]["R"]["p95_rel_err_pct"] + r4["ft"]["R"]["p95_rel_err_pct"]
                )
                l_p95_err = 0.5 * (
                    r3["ft"]["L"]["p95_rel_err_pct"] + r4["ft"]["L"]["p95_rel_err_pct"]
                )
                score = (
                    (1.0 - r_corr) * 100.0
                    + (1.0 - max(0.0, l_corr)) * 30.0
                    + 0.6 * r_pk_err
                    + 0.4 * r_p95_err
                    + 0.2 * l_p95_err
                )
                row = {
                    "tank_x": tank_x,
                    "tank_y": tank_y,
                    "pad_tc": pad_tc,
                    "tank_tc": tank_tc,
                    "solimp": list(simp),
                    "cal_R_corr": round(r_corr, 3),
                    "cal_L_corr": round(l_corr, 3),
                    "cal_R_pk_err_pct": round(r_pk_err, 1),
                    "cal_R_p95_err_pct": round(r_p95_err, 1),
                    "score": round(score, 2),
                }
                sweep_log.append(row)
                if score < best_score:
                    best_score = score
                    best_cfg = row
    print(
        "[1A] Best calibration config (rigid-tank sweep):",
        json.dumps(best_cfg, ensure_ascii=False),
    )

    # 2. Evaluate best config on HELD-OUT BLIND ep001 & ep002 (both fast rigid-tank and FULL flexcomp scene!)
    rig_xml = DEFAULT_OUT_DIR / "calibrated_rigid_silicone.xml"
    build_shifted_scene_xml(
        DEFAULT_SCENE_XML,
        rig_xml,
        tank_x=best_cfg["tank_x"],
        tank_y=best_cfg["tank_y"],
        keep_flexcomp=False,
    )
    b_rig = build_real2sim_model(params, scene_xml=rig_xml)
    blind_rig_001 = replay_compliant_contact(
        ep001,
        b_rig,
        params,
        tau_bias,
        best_cfg["pad_tc"],
        best_cfg["tank_tc"],
        tuple(best_cfg["solimp"]),
    )
    blind_rig_002 = replay_compliant_contact(
        ep002,
        b_rig,
        params,
        tau_bias,
        best_cfg["pad_tc"],
        best_cfg["tank_tc"],
        tuple(best_cfg["solimp"]),
    )
    print(
        "[1A] Blind rigid+silicone ep001:",
        json.dumps(
            {k: v for k, v in blind_rig_001.items() if k != "series"},
            ensure_ascii=False,
        ),
    )
    print(
        "[1A] Blind rigid+silicone ep002:",
        json.dumps(
            {k: v for k, v in blind_rig_002.items() if k != "series"},
            ensure_ascii=False,
        ),
    )

    # 3. Verify on FULL flexcomp compliant scene on blind ep001!
    t0 = time.perf_counter()
    flex_xml = DEFAULT_OUT_DIR / "calibrated_flexcomp_silicone.xml"
    build_shifted_scene_xml(
        DEFAULT_SCENE_XML,
        flex_xml,
        tank_x=best_cfg["tank_x"],
        tank_y=best_cfg["tank_y"],
        keep_flexcomp=True,
    )
    b_flex = build_real2sim_model(params, scene_xml=flex_xml)
    blind_flex_001 = replay_compliant_contact(
        ep001,
        b_flex,
        params,
        tau_bias,
        best_cfg["pad_tc"],
        best_cfg["tank_tc"],
        tuple(best_cfg["solimp"]),
    )
    dt_flex = time.perf_counter() - t0
    print(
        f"[1A] Blind FULL flexcomp ep001 ({dt_flex:.1f}s):",
        json.dumps(
            {k: v for k, v in blind_flex_001.items() if k != "series"},
            ensure_ascii=False,
        ),
    )

    # Plot blind ep001 comparison (Real vs Calibrated Rigid+Silicone vs Full Flexcomp)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), dpi=140)
    t_ep = blind_rig_001["series"]["t"]
    for ax, side, title in (
        (axes[0], "L", "Blind ep001: Left Hand |ΔF_ft|"),
        (axes[1], "R", "Blind ep001: Right Hand |ΔF_ft|"),
    ):
        ax.plot(
            t_ep,
            blind_rig_001["series"][f"real_ft_{side}"],
            "k-",
            lw=1.8,
            label="Real 6214 F/T",
        )
        ax.plot(
            t_ep,
            blind_rig_001["series"][f"sim_ft_{side}"],
            "b--",
            lw=1.3,
            label=f"Sim Silicone Pad (r={blind_rig_001['ft'][side]['corr_r']:.2f}, pk_err={blind_rig_001['ft'][side]['peak_rel_err_pct']:.0f}%)",
        )
        ax.plot(
            t_ep,
            blind_flex_001["series"][f"sim_ft_{side}"],
            "r-",
            lw=1.1,
            alpha=0.8,
            label=f"Sim Full Flexcomp (r={blind_flex_001['ft'][side]['corr_r']:.2f}, pk_err={blind_flex_001['ft'][side]['peak_rel_err_pct']:.0f}%)",
        )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("|ΔF_ft| (N)")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    plot_path = ARTIFACT_DIR / "real2sim_compliant_contact_blind.png"
    fig.savefig(plot_path)
    plt.close(fig)
    print(f"[1A] Saved blind contact plot: {plot_path}")

    # Persist into calibrated JSON
    calib["silicone_pad_contact_calib"] = {
        "best_cal_config": best_cfg,
        "blind_ep001_rigid_silicone": {
            k: v for k, v in blind_rig_001.items() if k != "series"
        },
        "blind_ep002_rigid_silicone": {
            k: v for k, v in blind_rig_002.items() if k != "series"
        },
        "blind_ep001_full_flexcomp": {
            k: v for k, v in blind_flex_001.items() if k != "series"
        },
    }
    calib["best_tank_x_m"] = best_cfg["tank_x"]
    calib["best_tank_y_m"] = best_cfg["tank_y"]
    calib["s3_params"]["pad_solref"] = [best_cfg["pad_tc"], 1.0]
    calib["s3_params"]["tank_xy_yaw"] = [best_cfg["tank_x"], best_cfg["tank_y"], 0.0]
    CALIB_JSON.write_text(
        json.dumps(calib, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[1A] Updated {CALIB_JSON}")


if __name__ == "__main__":
    main()
