# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Workstream 3: Line-1 G426 CAD scale audit and 10-minute non-destructive 6214 probe solvers."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from feibian.tank_deflash.real2sim.mcap_loader import REAL_JOINT_NAMES
from feibian.tank_deflash.real2sim.mit_controller import DEFAULT_ROBOT_XML

REPO_ROOT = Path(__file__).resolve().parents[3]
SIM_TANK_OBJ = REPO_ROOT / "feibian" / "tank_deflash" / "assets" / "tank" / "tank_body.obj"
CAD_G426_STL = (
    REPO_ROOT / "feibian" / "数采数据" / "deflashing" / "assets" / "fuel_tank" / "G426_tank_shell_viz.stl"
)
CALIB_DIR = Path(__file__).resolve().parent / "calib"


def _load_mesh_meters(path: Path) -> Any:
    import trimesh

    loaded = trimesh.load(str(path), skip_materials=True, process=False)
    if isinstance(loaded, trimesh.Scene):
        verts, faces = [], []
        v_off = 0
        for g in loaded.geometry.values():
            if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0:
                verts.append(np.asarray(g.vertices, dtype=np.float64))
                faces.append(np.asarray(g.faces, dtype=np.int64) + v_off)
                v_off += len(g.vertices)
        mesh = trimesh.Trimesh(
            vertices=np.vstack(verts), faces=np.vstack(faces), process=False
        )
    else:
        mesh = trimesh.Trimesh(
            vertices=np.asarray(loaded.vertices, dtype=np.float64),
            faces=np.asarray(loaded.faces, dtype=np.int64),
            process=False,
        )
    # Convert mm CAD meshes to meters when largest extent exceeds 5 m
    if float(np.max(mesh.extents)) > 5.0:
        mesh.apply_scale(0.001)
    return mesh


def audit_g426_cad_vs_sim(
    sim_path: Path = SIM_TANK_OBJ,
    cad_path: Path = CAD_G426_STL,
    n_samples: int = 8000,
) -> dict[str, Any]:
    """Compare MuJoCo tank_body.obj against factory G426_tank_shell_viz.stl (extents, scale, ICP RMS)."""
    m_sim = _load_mesh_meters(sim_path)
    m_cad = _load_mesh_meters(cad_path)
    import trimesh

    ext_sim_sorted = np.sort(m_sim.extents)[::-1]
    ext_cad_sorted = np.sort(m_cad.extents)[::-1]
    scale_ratios = ext_sim_sorted / np.maximum(1e-9, ext_cad_sorted)

    # Align both meshes to principal axes (centered at bbox center) and compute nearest-surface RMS
    pts_sim, _ = trimesh.sample.sample_surface(m_sim, n_samples, seed=42)
    pts_cad, _ = trimesh.sample.sample_surface(m_cad, n_samples, seed=43)
    pts_sim = pts_sim - pts_sim.mean(axis=0)
    pts_cad = pts_cad - pts_cad.mean(axis=0)

    def _pca_align(pts: np.ndarray) -> np.ndarray:
        _, _, vt = np.linalg.svd(pts, full_matrices=False)
        R = vt
        if np.linalg.det(R) < 0:
            R[2] *= -1.0
        return pts @ R.T

    ps_p = _pca_align(pts_sim)
    pc_p = _pca_align(pts_cad)

    # Check the 4 proper sign-flip symmetries of principal axes (det = +1)
    sign_flips = [
        np.diag([1.0, 1.0, 1.0]),
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
    ]
    tree_cad = cKDTree(pc_p)
    best_rms = 1e9
    best_pts = ps_p
    for F in sign_flips:
        cand = ps_p @ F
        d, _ = tree_cad.query(cand, k=1)
        rms = float(np.sqrt(np.mean(d**2)))
        if rms < best_rms:
            best_rms = rms
            best_pts = cand

    # Also compute RMS after uniform rescaling to CAD size (isolates pure scale vs shape difference)
    uni_scale = float(np.mean(scale_ratios))
    d_scaled, _ = tree_cad.query(best_pts / uni_scale, k=1)
    rms_after_scale = float(np.sqrt(np.mean(d_scaled**2)))

    return {
        "sim_mesh": str(sim_path.name),
        "cad_mesh": str(cad_path.name),
        "sim_extents_sorted_m": [round(float(x), 4) for x in ext_sim_sorted],
        "cad_extents_sorted_m": [round(float(x), 4) for x in ext_cad_sorted],
        "sim_over_cad_scale_ratios": [round(float(x), 4) for x in scale_ratios],
        "mean_scale_ratio": round(uni_scale, 4),
        "pca_surface_rms_mm": round(best_rms * 1000.0, 2),
        "pca_surface_rms_after_uniform_scale_mm": round(rms_after_scale * 1000.0, 2),
        "diagnosis": (
            f"Sim tank_body.obj is {((uni_scale - 1.0) * 100.0):+.2f}% uniformly larger than G426 CAD "
            f"(surface RMS drops from {best_rms * 1000.0:.1f} mm to {rms_after_scale * 1000.0:.1f} mm after uniform scaling)."
        ),
    }


def solve_ft_gravity_and_frame(
    q_20_poses: np.ndarray,
    ft_wrench_6: np.ndarray,
    side: str = "L",
    robot_xml: Path = DEFAULT_ROBOT_XML,
    g_mag: float = 9.81,
) -> dict[str, Any]:
    """Identify tool mass, CoM, 6-axis bias, and exact sensor->MuJoCo-site rotation from >=6 static poses."""
    assert len(q_20_poses) >= 6, f"Need >= 6 diverse static poses, got {len(q_20_poses)}"
    model = mujoco.MjModel.from_xml_path(str(robot_xml))
    data = mujoco.MjData(model)
    qadr = [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
        for jn in REAL_JOINT_NAMES
    ]
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_ft_site")

    g_sites = np.zeros((len(q_20_poses), 3), dtype=np.float64)
    for i, q in enumerate(q_20_poses):
        data.qpos[:] = 0.0
        for k, adr in enumerate(qadr):
            data.qpos[adr] = float(q[k])
        mujoco.mj_kinematics(model, data)
        R_ws = data.site_xmat[sid].reshape(3, 3)
        g_sites[i] = R_ws.T @ np.array([0.0, 0.0, -g_mag])

    # Check conditioning of orientation excitation
    g_centered = g_sites - g_sites.mean(axis=0)
    sv = np.linalg.svd(g_centered, compute_uv=False)
    cond_g = float(sv[0] / max(1e-9, sv[-1]))

    # Step 1: Linear fit F_meas = M_raw @ g_site + f_bias -> project M_raw onto m * SO(3)
    A = np.zeros((3 * len(q_20_poses), 12), dtype=np.float64)
    Y = ft_wrench_6[:, :3].reshape(-1)
    for i, gs in enumerate(g_sites):
        for ax in range(3):
            A[3 * i + ax, 3 * ax : 3 * (ax + 1)] = gs
            A[3 * i + ax, 9 + ax] = 1.0
    theta, *_ = np.linalg.lstsq(A, Y, rcond=None)
    M_raw = theta[:9].reshape(3, 3)
    f_bias = theta[9:12]
    f_pred_aff = (g_sites @ M_raw.T) + f_bias[None, :]
    f_res_aff = np.linalg.norm(ft_wrench_6[:, :3] - f_pred_aff, axis=1)

    U, S, Vt = np.linalg.svd(M_raw)
    R_init = U @ Vt
    if np.linalg.det(R_init) < 0:
        U[:, -1] *= -1.0
        R_init = U @ Vt
    m_init = float(np.mean(S))

    # Step 2: Nonlinear SO(3)-constrained refinement on (rotvec_3, m_tool, f_bias_3)
    rvec_init, _ = cv2.Rodrigues(R_init)
    x0 = np.concatenate([rvec_init.reshape(3), [m_init], f_bias])

    def _res_force(x: np.ndarray) -> np.ndarray:
        R, _ = cv2.Rodrigues(x[:3])
        m = x[3]
        fb = x[4:7]
        pred = (m * (g_sites @ R.T)) + fb[None, :]
        return (pred - ft_wrench_6[:, :3]).reshape(-1)

    opt = least_squares(_res_force, x0, method="lm")
    R_s_from_mj, _ = cv2.Rodrigues(opt.x[:3])
    m_tool = float(opt.x[3])
    f_bias_opt = opt.x[4:7]
    f_pred = (m_tool * (g_sites @ R_s_from_mj.T)) + f_bias_opt[None, :]
    f_res_n = np.linalg.norm(ft_wrench_6[:, :3] - f_pred, axis=1)

    # Step 3: Solve CoM (in sensor frame) & torque bias: tau_meas = c_s x F_g_s + tau_bias = -[F_g_s]_x c_s + tau_bias
    fg_s = m_tool * (g_sites @ R_s_from_mj.T)
    At = np.zeros((3 * len(q_20_poses), 6), dtype=np.float64)
    Yt = ft_wrench_6[:, 3:6].reshape(-1)
    for i, fg in enumerate(fg_s):
        fx, fy, fz = fg
        skew_neg = np.array([[0.0, fz, -fy], [-fz, 0.0, fx], [fy, -fx, 0.0]], dtype=np.float64)
        At[3 * i : 3 * i + 3, :3] = skew_neg
        At[3 * i : 3 * i + 3, 3:6] = np.eye(3)
    tt, *_ = np.linalg.lstsq(At, Yt, rcond=None)
    com_sensor = tt[:3]
    t_bias = tt[3:6]
    t_pred = (At @ tt).reshape(-1, 3)
    t_res_nm = np.linalg.norm(ft_wrench_6[:, 3:6] - t_pred, axis=1)

    return {
        "side": side,
        "n_poses": int(len(q_20_poses)),
        "orientation_cond_number": round(cond_g, 2),
        "m_tool_kg": round(m_tool, 4),
        "com_sensor_m": [round(float(x), 4) for x in com_sensor],
        "f_bias_N": [round(float(x), 3) for x in f_bias_opt],
        "t_bias_Nm": [round(float(x), 4) for x in t_bias],
        "R_sensor_from_mjsite": [[round(float(v), 5) for v in row] for row in R_s_from_mj],
        "M_grav_kg": [[round(float(v), 5) for v in row] for row in M_raw],
        "M_grav_singular_values_kg": [round(float(v), 4) for v in S],
        "f_bias_affine_N": [round(float(x), 3) for x in f_bias],
        "force_res_p50_N": round(float(np.median(f_res_n)), 3),
        "force_res_max_N": round(float(np.max(f_res_n)), 3),
        "affine_res_p50_N": round(float(np.median(f_res_aff)), 3),
        "affine_res_max_N": round(float(np.max(f_res_aff)), 3),
        "torque_res_p50_Nm": round(float(np.median(t_res_nm)), 4),
    }


def solve_table_friction(
    ft_world_xyz: np.ndarray,
    tank_disp_xy_m: np.ndarray,
    tank_mass_kg: float,
    slip_thresh_m: float = 0.002,
    g_mag: float = 9.81,
) -> dict[str, float]:
    """Identify static (slip onset) and kinetic (steady slide) table friction from a bare-tank push."""
    f_tan = np.linalg.norm(ft_world_xyz[:, :2], axis=1)
    # ft_world_xyz is the reaction force exerted by the tank ON the gripper (+Fz = downward push onto tank).
    f_norm = np.maximum(1.0, tank_mass_kg * g_mag + ft_world_xyz[:, 2])
    disp = np.linalg.norm(tank_disp_xy_m - tank_disp_xy_m[0], axis=1)

    slip_idxs = np.where(disp >= slip_thresh_m)[0]
    if not len(slip_idxs):
        raise ValueError("Tank never exceeded slip threshold; push harder.")
    k_slip = int(slip_idxs[0])

    # Static peak within small window around slip initiation
    w_s = slice(max(0, k_slip - 5), min(len(f_tan), k_slip + 4))
    mu_static = float(np.max(f_tan[w_s] / f_norm[w_s]))

    # Kinetic friction during steady motion (displacement velocity > 20% of peak velocity)
    v_disp = np.gradient(disp)
    moving = (np.arange(len(disp)) > k_slip + 3) & (v_disp > 0.25 * float(np.max(v_disp)))
    if int(np.sum(moving)) < 5:
        moving = np.arange(len(disp)) > k_slip + 3
    mu_kinetic = float(np.median(f_tan[moving] / f_norm[moving]))

    return {
        "mu_static": round(mu_static, 4),
        "mu_kinetic": round(mu_kinetic, 4),
        "slip_index": k_slip,
        "peak_tan_force_N": round(float(np.max(f_tan[w_s])), 2),
        "steady_tan_force_N": round(float(np.median(f_tan[moving])), 2),
    }


def solve_silicone_pad_compliance_and_friction(
    delta_n_m: np.ndarray,
    fn_n: np.ndarray,
    drag_fn_n: np.ndarray,
    drag_ft_n: np.ndarray,
    eff_mass_kg: float = 2.0,
) -> dict[str, float]:
    """Fit side silicone-pad normal stiffness (MuJoCo solref timeconst) and tangential friction mu_pad."""
    # Weighted linear fit F_n = k_n * delta_n + c0 on positive contact indentation
    pos = (delta_n_m > 0.001) & (fn_n > 3.0)
    A = np.column_stack([delta_n_m[pos], np.ones(int(np.sum(pos)))])
    coef, *_ = np.linalg.lstsq(A, fn_n[pos], rcond=None)
    k_n = max(100.0, float(coef[0]))
    # MuJoCo critically damped spring approximation: k ~ m_eff / timeconst^2 -> timeconst = sqrt(m_eff / k)
    solref_timeconst = math.sqrt(eff_mass_kg / k_n)

    valid_drag = drag_fn_n > 8.0
    mu_pad = float(np.median(drag_ft_n[valid_drag] / drag_fn_n[valid_drag]))
    return {
        "normal_stiffness_N_per_m": round(k_n, 1),
        "recommended_solref_timeconst": round(solref_timeconst, 4),
        "recommended_solref_dampratio": 1.0,
        "mu_pad_tank": round(mu_pad, 4),
    }


# Backwards-compatible alias
solve_sponge_pad_compliance_and_friction = solve_silicone_pad_compliance_and_friction


def solve_joint_coulomb_viscous_friction(
    dq: np.ndarray,
    tau_residual: np.ndarray,
    vel_deadband: float = 0.02,
) -> dict[str, float]:
    """Robust Huber fit of tau_res = f_coulomb * sign(dq) + b_viscous * dq + tau_bias."""
    mask = np.abs(dq) >= vel_deadband
    v = dq[mask]
    y = tau_residual[mask]

    def _res(x: np.ndarray) -> np.ndarray:
        return (x[0] * np.sign(v) + x[1] * v + x[2]) - y

    opt = least_squares(_res, np.array([2.0, 1.0, 0.0]), loss="huber", f_scale=1.0)
    pred = opt.x[0] * np.sign(v) + opt.x[1] * v + opt.x[2]
    return {
        "frictionloss_Nm": round(max(0.0, float(opt.x[0])), 4),
        "damping_Nms_per_rad": round(max(0.0, float(opt.x[1])), 4),
        "tau_bias_Nm": round(float(opt.x[2]), 4),
        "rmse_Nm": round(float(np.sqrt(np.mean((y - pred) ** 2))), 4),
    }


def generate_printable_charuco_a4(out_png: Path) -> Path:
    """Generate a ready-to-print A4 7x5 ChArUco board (35 mm squares, 26 mm ArUco DICT_5X5_100)."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((7, 5), 0.035, 0.026, dictionary)
    img = board.generateImage((2480, 1754), marginSize=80, borderBits=1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), img)
    return out_png


def run_self_test() -> dict[str, Any]:
    """Run real G426 CAD audit plus synthetic recovery assertions for all 4 probe solvers."""
    cad_audit = audit_g426_cad_vs_sim()
    print("[W3] G426 CAD vs Sim Tank Audit:", json.dumps(cad_audit, ensure_ascii=False, indent=2))

    rng = np.random.default_rng(123)

    # 1. Synthetic 6-pose F/T gravity + sensor-frame recovery test
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_ROBOT_XML))
    data = mujoco.MjData(model)
    qadr = [
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
        for jn in REAL_JOINT_NAMES
    ]
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "L_ft_site")

    # 8 diverse wrist orientations
    q_poses = np.zeros((8, 20), dtype=np.float64)
    wrist_grid = [
        (0.0, 0.0, 0.0, 0.0),
        (0.6, -0.4, 0.8, 0.5),
        (-0.5, -0.8, -0.7, 1.2),
        (0.4, -1.1, 1.1, -0.9),
        (-0.8, -0.3, 0.4, 1.5),
        (0.9, -0.9, -1.0, -1.3),
        (0.2, -1.3, 0.9, 0.8),
        (-0.3, -0.6, -1.2, -0.4),
    ]
    for i, (sp, er, wp, wr) in enumerate(wrist_grid):
        q_poses[i, 4] = sp
        q_poses[i, 7] = er
        q_poses[i, 9] = wp
        q_poses[i, 10] = wr

    true_rvec = np.deg2rad([15.0, -25.0, 90.0])
    R_true, _ = cv2.Rodrigues(true_rvec)
    m_true = 1.85
    com_true = np.array([0.012, -0.008, 0.095])
    fb_true = np.array([12.4, -18.7, 31.2])
    tb_true = np.array([0.45, -0.32, 0.18])

    # Simulate 50 Hz static hold averaged over 1.0 s (50 samples per pose) with 0.25 N raw per-sample noise
    ft_syn = np.zeros((8, 6), dtype=np.float64)
    for i, q in enumerate(q_poses):
        data.qpos[:] = 0.0
        for k, adr in enumerate(qadr):
            data.qpos[adr] = float(q[k])
        mujoco.mj_kinematics(model, data)
        R_ws = data.site_xmat[sid].reshape(3, 3)
        g_site = R_ws.T @ np.array([0.0, 0.0, -9.81])
        fg_s = m_true * (R_true @ g_site)
        f_samples = fg_s[None, :] + fb_true[None, :] + rng.normal(0, 0.25, size=(50, 3))
        t_samples = np.cross(com_true, fg_s)[None, :] + tb_true[None, :] + rng.normal(0, 0.02, size=(50, 3))
        ft_syn[i, :3] = np.mean(f_samples, axis=0)
        ft_syn[i, 3:6] = np.mean(t_samples, axis=0)

    ft_sol = solve_ft_gravity_and_frame(q_poses, ft_syn, side="L")
    R_est = np.asarray(ft_sol["R_sensor_from_mjsite"], dtype=np.float64)
    rot_err_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(R_est.T @ R_true) - 1.0) * 0.5, -1.0, 1.0))))
    mass_err_pct = abs(ft_sol["m_tool_kg"] - m_true) / m_true * 100.0
    assert mass_err_pct <= 2.0, f"F/T mass recovery error {mass_err_pct:.2f}% > 2%"
    assert rot_err_deg <= 0.5, f"F/T rotation error {rot_err_deg:.3f} deg > 0.5 deg"

    # 2. Synthetic bare-tank table friction test
    t = np.linspace(0.0, 3.0, 150)
    m_tank = 6.2
    mu_s_true, mu_k_true = 0.34, 0.27
    disp_x = np.where(t < 1.0, 0.0, 0.12 * (t - 1.0))
    fx = np.where(t < 1.0, mu_s_true * m_tank * 9.81 * t, mu_k_true * m_tank * 9.81)
    ft_w = np.column_stack([fx, np.zeros_like(fx), np.zeros_like(fx)]) + rng.normal(0, 0.3, size=(len(t), 3))
    disp_xy = np.column_stack([disp_x, np.zeros_like(disp_x)])
    tab_sol = solve_table_friction(ft_w, disp_xy, tank_mass_kg=m_tank)
    mu_s_err = abs(tab_sol["mu_static"] - mu_s_true) / mu_s_true * 100.0
    mu_k_err = abs(tab_sol["mu_kinetic"] - mu_k_true) / mu_k_true * 100.0
    assert mu_s_err <= 5.0 and mu_k_err <= 5.0, f"Table friction error > 5%: {tab_sol}"

    # 3. Synthetic silicone pad compliance + friction test
    dn = np.linspace(0.0, 0.015, 60)
    k_true, mu_pad_true = 4500.0, 0.92
    fn = k_true * dn + rng.normal(0, 0.4, size=len(dn))
    dfn = np.full(40, 30.0) + rng.normal(0, 0.5, size=40)
    dft = mu_pad_true * dfn + rng.normal(0, 0.4, size=40)
    pad_sol = solve_silicone_pad_compliance_and_friction(dn, fn, dfn, dft)
    assert abs(pad_sol["normal_stiffness_N_per_m"] - k_true) / k_true * 100.0 <= 5.0
    assert abs(pad_sol["mu_pad_tank"] - mu_pad_true) / mu_pad_true * 100.0 <= 5.0

    # 4. Synthetic joint Coulomb + viscous friction test
    dq_syn = np.concatenate([np.linspace(-0.8, -0.05, 80), np.linspace(0.05, 0.8, 80)])
    fc_true, b_true = 3.2, 1.4
    tau_syn = fc_true * np.sign(dq_syn) + b_true * dq_syn + 0.35 + rng.normal(0, 0.15, size=len(dq_syn))
    fric_sol = solve_joint_coulomb_viscous_friction(dq_syn, tau_syn)
    assert abs(fric_sol["frictionloss_Nm"] - fc_true) / fc_true * 100.0 <= 5.0
    assert abs(fric_sol["damping_Nms_per_rad"] - b_true) / b_true * 100.0 <= 5.0

    # 5. Generate ready-to-print A4 ChArUco board
    charuco_png = generate_printable_charuco_a4(CALIB_DIR / "charuco_a4_7x5_35mm.png")

    summary = {
        "cad_audit": cad_audit,
        "self_test": {
            "ft_mass_err_pct": round(mass_err_pct, 3),
            "ft_rot_err_deg": round(rot_err_deg, 3),
            "table_mu_static_err_pct": round(mu_s_err, 3),
            "table_mu_kinetic_err_pct": round(mu_k_err, 3),
            "pad_solution": pad_sol,
            "joint_friction_solution": fric_sol,
            "charuco_a4_png": str(charuco_png),
            "all_self_tests_passed": True,
        },
    }
    out_json = CALIB_DIR / "line1_cad_and_probe_audit.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[W3] Self-test summary:", json.dumps(summary["self_test"], ensure_ascii=False, indent=2))
    print("[W3] ALL WORKSTREAM 3 GATES PASSED.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        print(json.dumps(audit_g426_cad_vs_sim(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
