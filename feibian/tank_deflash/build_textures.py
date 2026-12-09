# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Generate industrial PBR textures for the SX12 tank-deflashing MuJoCo scene.

Produces deterministic 8-bit PNG albedo and roughness maps under
``feibian/tank_deflash/assets/textures/`` tuned for both MuJoCo Classic OpenGL
(``mujoco.Renderer``) and MuJoCo 4.1 Filament PBR (``mujoco.rendering.filament``).

Usage::

    .venv-sim/bin/python feibian/tank_deflash/build_textures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter


def _tileable_fbm(
    size: int, seed: int, octaves: tuple[tuple[int, float], ...]
) -> np.ndarray:
    """Generate a seamless tileable multi-octave value noise field in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float64)
    w_sum = 0.0
    for grid, weight in octaves:
        coarse = rng.random((grid, grid))
        # Pad by wrapping 1 pixel on each edge before bicubic upsampling to stay seamless
        padded = np.pad(coarse, 1, mode="wrap")
        pad_img = Image.fromarray((padded * 65535.0).astype(np.uint16))
        up_size = size + 2 * (size // grid)
        up = np.asarray(
            pad_img.resize((up_size, up_size), resample=Image.Resampling.BICUBIC),
            dtype=np.float64,
        )
        margin = size // grid
        crop = up[margin : margin + size, margin : margin + size] / 65535.0
        acc += weight * crop
        w_sum += weight
    out = acc / max(w_sum, 1e-9)
    return np.clip(out, 0.0, 1.0)


def _save_rgb(path: Path, arr: np.ndarray) -> None:
    arr_u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    Image.fromarray(arr_u8, mode="RGB").save(path)


def _save_gray(path: Path, arr: np.ndarray) -> None:
    arr_u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    Image.fromarray(arr_u8, mode="L").save(path)


def build_tank_hdpe(out_dir: Path, size: int = 512) -> None:
    """Satin-matte blow-molded charcoal-black HDPE fuel tank (matches factory video)."""
    rng = np.random.default_rng(101)
    macro = _tileable_fbm(size, 101, ((8, 0.50), (16, 0.30), (32, 0.20)))
    micro = rng.normal(0.0, 1.0, (size, size))
    # Subtle blow-molded pebble grain + faint parison flow variation
    grain = 0.65 * (macro - 0.5) + 0.35 * np.clip(micro * 0.18, -0.5, 0.5)

    # Rich charcoal-black sRGB (~54..66, ~4.5% linear reflectance) so molded ribs stay crisp in BOTH Classic & Filament
    base_r = 58.0 + grain * 13.0
    base_g = 60.0 + grain * 13.0
    base_b = 64.0 + grain * 14.0
    _save_rgb(
        out_dir / "tank_hdpe_albedo.png", np.stack([base_r, base_g, base_b], axis=-1)
    )

    # Satin-matte HDPE roughness around 0.42 (107/255)
    rough = 106.0 + (macro - 0.5) * 24.0 + micro * 5.0
    _save_gray(out_dir / "tank_hdpe_roughness.png", np.clip(rough, 76, 146))


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rounded_rib(phase: np.ndarray) -> np.ndarray:
    """Clean smooth rounded-crown blow-molded cooling rib profile in [-1, 1]."""
    return np.tanh(1.65 * np.cos(phase)) / np.tanh(1.65)


def _eval_neg_y_mold_height(
    x: np.ndarray,
    y: np.ndarray,
    dist_seam: np.ndarray,
    dz: np.ndarray,
    in_cad: np.ndarray,
    is_ear: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic world-XY blow-mold surface relief (m), AO mask, and gloss mask for -Y flash & +X ear.

    Matches ``油箱细节1.mp4`` (14.2s, 20.5s, 7.5s) and ``SX12-2.stp`` exactly:
      - Smooth glossy inner pinch-off valley (dist_seam < 20 mm)
      - Neat row of pinch-off dimple beads bordering the smooth valley (dist_seam ~ 24 mm)
      - Axis-aligned parallel cooling channels (Y-parallel on -Y front apron, X-parallel on -X arm,
        smooth glossy pocket around the twin -X lock posts, smooth glossy inner +X ear & horizontal outer ribs)
      - Rounded raised outer mold bead (y ~ -0.585 m) transitioning into silky smooth parison tail (y < -0.595 m)
    """
    slit_y = -0.3830

    # Smooth glossy valley near seam -> rises smoothly to corrugated plateau
    inner_clear = _smoothstep(0.020, 0.030, dist_seam)
    ny = -y
    in_cavity_y = 1.0 - _smoothstep(0.562, 0.582, ny)
    outer_bead = np.exp(-(((ny - 0.586) / 0.011) ** 2)) * _smoothstep(-0.26, -0.18, x) * (
        1.0 - _smoothstep(0.24, 0.30, x)
    )
    in_parison_tail = _smoothstep(0.590, 0.610, ny)

    # 1. Front -Y apron & +X lower corner: crisp parallel ribs strictly aligned with tank Y (pitch = 8.4 mm)
    front_zone = _smoothstep(-0.215, -0.185, x) * (1.0 - _smoothstep(-0.400, -0.384, y))
    # Also include the -X/-Y mitered front corner where y < -0.465
    front_corner = _smoothstep(0.455, 0.495, ny) * (1.0 - _smoothstep(-0.185, -0.215, x))
    front_mask = np.clip(front_zone + front_corner, 0.0, 1.0) * inner_clear * in_cavity_y
    # Leave a smooth diagonal parting divider at the -X/-Y corner
    diag_div = np.exp(-((((ny + x) - 0.255) / 0.014) ** 2)) * _smoothstep(-0.16, -0.23, x)
    front_mask *= 1.0 - 0.85 * diag_div
    # Subtle smooth outer frame along +X edge (x > 0.296)
    front_mask *= 1.0 - _smoothstep(0.292, 0.305, x)
    ribs_front = _rounded_rib(2.0 * np.pi * x / 0.0084) * front_mask

    # 2. -X side arm: crisp transverse ribs parallel to tank X (pitch = 8.4 mm), keeping inner clip pocket smooth!
    nx = -x
    negx_outer_band = _smoothstep(0.242, 0.252, nx) * (1.0 - _smoothstep(0.286, 0.295, nx))
    negx_y_band = _smoothstep(0.185, 0.215, ny) * (1.0 - _smoothstep(0.450, 0.480, ny))
    negx_mask = negx_outer_band * negx_y_band * inner_clear
    ribs_negx = _rounded_rib(2.0 * np.pi * y / 0.0084) * negx_mask

    # 3. +X ear (y >= slit_y - 0.003): inner smooth glossy flat + outer corner horizontal molded ribs (vid1 7.5s)
    ear_outer = _smoothstep(0.232, 0.244, x) * (1.0 - _smoothstep(0.294, 0.306, x))
    ear_y_band = _smoothstep(slit_y + 0.005, slit_y + 0.015, y) * (1.0 - _smoothstep(-0.290, -0.265, y))
    ear_mask = ear_outer * ear_y_band * inner_clear
    ribs_ear = _rounded_rib(2.0 * np.pi * y / 0.0086) * ear_mask

    # 4. Neat molded pinch-off dimple/bead line along inner edge of corrugated zone (dist_seam ~ 24 mm)
    bead_band = np.exp(-(((dist_seam - 0.0245) / 0.0036) ** 2)) * in_cavity_y * (
        1.0 - _smoothstep(0.230, 0.255, nx) * _smoothstep(0.290, 0.310, ny) * (1.0 - _smoothstep(0.380, 0.400, ny))
    )
    bead_phase = np.where(nx > 0.215, 2.0 * np.pi * y / 0.0084, 2.0 * np.pi * x / 0.0084)
    beads = (0.5 + 0.5 * np.cos(bead_phase)) * bead_band

    # 5. Subtle 1.8 mm pre-scored tear crease right along y = slit_y on +X wing (barely visible, matches vid1 14.2s)
    slit_crease = (
        np.exp(-(((y - slit_y) / 0.0018) ** 2))
        * _smoothstep(0.185, 0.205, x)
        * (0.60 if is_ear else 0.50)
    )

    # 6. Smooth extrusion flow ripples along the outer parison tail (y < -0.595 m)
    tail_flow = 0.00024 * np.sin(2.0 * np.pi * x / 0.024 + 0.4 * np.sin(ny * 18.0)) * in_parison_tail

    dz_smooth = gaussian_filter(np.clip(dz - 0.008, 0.0, 0.020), sigma=5.0)
    ribs_total = ribs_front + ribs_negx + ribs_ear
    rib_active = np.clip(front_mask + negx_mask + ear_mask, 0.0, 1.0)
    height_m = (
        0.00175 * ribs_total
        + 0.00090 * beads
        + 0.00230 * outer_bead
        + 0.00110 * diag_div * inner_clear * in_cavity_y
        - 0.00110 * slit_crease
        + 0.08 * dz_smooth
        + tail_flow
    )
    # Subtle cavity AO (troughs slightly darker, crests slightly brighter) and gloss factor
    ao = 0.5 * ribs_total + 0.35 * beads + 0.40 * outer_bead - 0.85 * slit_crease
    gloss = np.clip(1.0 - 0.30 * rib_active + 0.18 * in_parison_tail, 0.55, 1.0)
    return height_m, ao, gloss


def _eval_pos_y_mold_height(
    x: np.ndarray,
    y: np.ndarray,
    dist_seam: np.ndarray,
    dz: np.ndarray,
    in_cad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic world-XY blow-mold surface relief (m) for +Y short flash (matches vid2 31.5s & 37.5s).

    Features twin crisp trapezoidal corrugated panels separated by smooth glossy structural V-ribs,
    a glossy inner pinch-off channel with bead border, and a smooth rolled outer lip.
    """
    inner_clear = _smoothstep(0.020, 0.030, dist_seam)
    outer_clear = 1.0 - _smoothstep(0.598, 0.618, y)
    outer_bead = np.exp(-(((y - 0.612) / 0.009) ** 2)) * _smoothstep(-0.22, -0.17, x) * (
        1.0 - _smoothstep(0.14, 0.19, x)
    )

    # Diagonal inner seam line roughly follows y_seam(x) ~ 0.415 - 0.88 * x for x > -0.07
    # Panel A (left / -X nose trapezoid, x in [-0.215, -0.048]): crisp ribs along slightly tilted Y
    p_a_x = _smoothstep(-0.222, -0.205, x) * (1.0 - _smoothstep(-0.056, -0.042, x))
    p_a_y = inner_clear * outer_clear
    mask_a = p_a_x * p_a_y
    coord_a = x * 0.985 + y * 0.174  # ~10 deg fan tilt matching vid2 31.5s
    ribs_a = _rounded_rib(2.0 * np.pi * coord_a / 0.0086) * mask_a

    # Panel B (right / +X diagonal trapezoid, x in [-0.018, +0.165]): crisp ribs parallel to Y / slight fan
    p_b_x = _smoothstep(-0.024, -0.008, x) * (1.0 - _smoothstep(0.150, 0.172, x))
    p_b_y = inner_clear * outer_clear * _smoothstep(0.320, 0.345, y)
    mask_b = p_b_x * p_b_y
    coord_b = x * 0.966 - y * 0.259  # ~-15 deg complementary fan tilt matching vid2 31.5s
    ribs_b = _rounded_rib(2.0 * np.pi * coord_b / 0.0086) * mask_b

    # Raised smooth glossy central V-divider rib between Panel A and Panel B (x ~ -0.032)
    center_div = np.exp(-(((x + 0.032) / 0.011) ** 2)) * inner_clear * outer_clear
    # Secondary outer diagonal structural border rib along +X edge
    right_div = np.exp(-(((x - 0.168) / 0.010) ** 2)) * inner_clear * _smoothstep(0.32, 0.38, y)

    # Neat row of pinch-off dimples bordering the smooth inner channel (clearly visible at vid2 37.5s!)
    bead_band = np.exp(-(((dist_seam - 0.0245) / 0.0036) ** 2)) * outer_clear
    beads = (0.5 + 0.5 * np.cos(2.0 * np.pi * (x + 0.65 * y) / 0.0086)) * bead_band

    # Smooth outer rolled lip flow beyond y > 0.615
    in_lip = _smoothstep(0.612, 0.628, y)
    lip_flow = 0.00022 * np.sin(2.0 * np.pi * x / 0.024) * in_lip

    dz_smooth = gaussian_filter(np.clip(dz - 0.008, 0.0, 0.020), sigma=5.0)
    ribs_total = ribs_a + ribs_b
    rib_active = np.clip(mask_a + mask_b, 0.0, 1.0)
    height_m = (
        0.00175 * ribs_total
        + 0.00090 * beads
        + 0.00210 * outer_bead
        + 0.00150 * center_div
        + 0.00110 * right_div
        + 0.08 * dz_smooth
        + lip_flow
    )
    ao = 0.5 * ribs_total + 0.35 * beads + 0.35 * outer_bead + 0.30 * center_div
    gloss = np.clip(1.0 - 0.28 * rib_active + 0.16 * in_lip + 0.12 * center_div, 0.58, 1.0)
    return height_m, ao, gloss


def _build_cad_backed_flash_textures(
    out_dir: Path,
    tank_dir: Path,
    prefix: str,
    relief_npy: Path,
    seed: int,
    size: int = 512,
) -> None:
    """Bake zero-noise world-XY mold-zoned glossy HDPE albedo, normal, and roughness maps."""
    rng = np.random.default_rng(seed)
    macro = _tileable_fbm(size, seed, ((4, 0.55), (10, 0.30), (24, 0.15)))
    micro = rng.normal(0.0, 1.0, (size, size))

    bake_npz = tank_dir / f"{prefix}_bake.npz"
    if bake_npz.exists():
        bake = np.load(bake_npz)
        # Flip vertically so PNG row 0 = v=1 (outer lip) and row size-1 = v=0 (tank seam)
        def _up(arr: np.ndarray) -> np.ndarray:
            im = Image.fromarray(arr.astype(np.float32), mode="F").resize(
                (size, size), resample=Image.Resampling.BILINEAR
            )
            return np.flipud(np.asarray(im, dtype=np.float64))

        x_map = _up(bake["xy"][:, :, 0])
        y_map = _up(bake["xy"][:, :, 1])
        dz_map = _up(bake["dz"])
        in_cad = _up(bake["in_cad"])
        dist_seam = _up(bake["dist_seam"])

        if "pos_y" in prefix:
            height_m, ao, gloss = _eval_pos_y_mold_height(x_map, y_map, dist_seam, dz_map, in_cad)
        else:
            height_m, ao, gloss = _eval_neg_y_mold_height(
                x_map, y_map, dist_seam, dz_map, in_cad, is_ear=("ear" in prefix)
            )

        # Compute exact metric tangent-space normal map via local UV-to-XY Jacobian (ZERO speckle noise!)
        dx_dv, dx_du = np.gradient(x_map)
        dy_dv, dy_du = np.gradient(y_map)
        ds_u = np.maximum(np.hypot(dx_du, dy_du), 0.00035)
        ds_v = np.maximum(np.hypot(dx_dv, dy_dv), 0.00035)

        dh_dv, dh_du = np.gradient(height_m)
        # Physical slope scaled subtly (1.35x) so Filament PBR grazing highlights match glossy molded ribs
        slope_u = np.clip((dh_du / ds_u) * 1.35, -1.15, 1.15)
        slope_v = np.clip((-dh_dv / ds_v) * 1.35, -1.15, 1.15)
        # Subtle smooth mold-sheen macro undulation (no high-frequency white noise!)
        nx = -slope_u
        ny = -slope_v
        nz = np.ones_like(nx)
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9
        norm_rgb = np.stack(
            [
                (nx / nlen * 0.5 + 0.5) * 255.0,
                (ny / nlen * 0.5 + 0.5) * 255.0,
                (nz / nlen * 0.5 + 0.5) * 255.0,
            ],
            axis=-1,
        )
        _save_rgb(out_dir / f"{prefix}_normal.png", norm_rgb)

        # Silky glossy charcoal-black HDPE albedo (seamless color match with tank_hdpe ~58 sRGB at seam!)
        seam_blend = _smoothstep(0.004, 0.022, dist_seam)
        val_skirt = 48.0 + (macro - 0.5) * 5.0 + ao * 7.5 + micro * 0.65
        val_seam = 57.0 + (macro - 0.5) * 4.0 + micro * 0.65
        val = (1.0 - seam_blend) * val_seam + seam_blend * val_skirt
        rgb = np.stack([val, val + 1.2, val + 3.0], axis=-1)
        _save_rgb(out_dir / f"{prefix}_albedo.png", np.clip(rgb, 34, 78))

        # Silky glossy HDPE roughness (0.26..0.38 linear -> smooth specular bands matching vid1/vid2!)
        rough_skirt = 78.0 - (gloss - 0.75) * 32.0 - ao * 10.0 + (macro - 0.5) * 10.0 + micro * 1.5
        rough_seam = 100.0 + (macro - 0.5) * 8.0 + micro * 1.5
        rough = (1.0 - seam_blend) * rough_seam + seam_blend * rough_skirt
        _save_gray(out_dir / f"{prefix}_roughness.png", np.clip(rough, 56, 118))
        return

    # Fallback when bake .npz is absent
    v_uv = np.linspace(1.0, 0.0, size)[:, None]
    flat_norm = np.zeros((size, size, 3), dtype=np.float64)
    flat_norm[:, :, 0] = 128.0
    flat_norm[:, :, 1] = 128.0
    flat_norm[:, :, 2] = 255.0
    _save_rgb(out_dir / f"{prefix}_normal.png", flat_norm)
    val = 52.0 + (macro - 0.5) * 6.0 + micro * 0.8 + (1.0 - v_uv) * 5.0
    _save_rgb(out_dir / f"{prefix}_albedo.png", np.clip(np.stack([val, val + 1.2, val + 3.0], axis=-1), 36, 76))
    _save_gray(out_dir / f"{prefix}_roughness.png", np.clip(82.0 + (macro - 0.5) * 12.0, 60, 112))


def build_flash_hdpe(out_dir: Path, size: int = 512, tank_dir: Path | None = None) -> None:
    """Glossy jet-black blow-molded HDPE flash textures (generic + CAD-baked per-side maps)."""
    rng = np.random.default_rng(202)
    macro = _tileable_fbm(size, 202, ((6, 0.45), (16, 0.35), (48, 0.20)))
    micro = rng.normal(0.0, 1.0, (size, size))

    u = np.linspace(0.0, 2.0 * np.pi * 34.0, size, endpoint=False)[None, :]
    v = np.linspace(0.0, 1.0, size)[:, None]
    rib_env = np.clip(1.0 - np.abs(v - 0.28) / 0.28, 0.0, 1.0) ** 1.4
    ribs = np.sin(u) * rib_env
    flow = 0.5 * np.sin(v * 2.0 * np.pi * 4.0 + 0.4 * np.sin(u / 8.0))

    blend = np.clip(v / 0.16, 0.0, 1.0)
    val_skirt = 48.0 + (macro - 0.5) * 12.0 + ribs * 13.0 + flow * 4.5 + micro * 1.6
    val_seam = 58.0 + (macro - 0.5) * 7.0 + micro * 1.4
    val = (1.0 - blend) * val_seam + blend * val_skirt
    rgb = np.stack([val, val + 1.5, val + 4.0], axis=-1)
    _save_rgb(out_dir / "flash_hdpe_albedo.png", np.clip(rgb, 32, 82))

    rough_skirt = 78.0 + (macro - 0.5) * 20.0 - ribs * 16.0 - flow * 6.0 + micro * 4.0
    rough_seam = 106.0 + (macro - 0.5) * 14.0 + micro * 3.0
    rough = (1.0 - blend) * rough_seam + blend * rough_skirt
    _save_gray(out_dir / "flash_hdpe_roughness.png", np.clip(rough, 52, 130))

    tdir = tank_dir or (out_dir.parent / "tank")
    for prefix, npy_name, seed, tex_sz in (
        ("flash_neg_y", "flash_neg_y_relief.npy", 211, 1024),
        ("flash_neg_y_ear", "flash_neg_y_ear_relief.npy", 212, 512),
        ("flash_pos_y", "flash_pos_y_relief.npy", 213, 1024),
    ):
        _build_cad_backed_flash_textures(
            out_dir, tdir, prefix, tdir / npy_name, seed=seed, size=tex_sz
        )


def build_stainless_steel(out_dir: Path, size: int = 1024) -> None:
    """Brushed 304 stainless steel workbench and slide chute."""
    rng = np.random.default_rng(303)
    # Strong horizontal anisotropic brushing streaks
    row_noise = rng.normal(0.0, 1.0, (size, 1))
    fine_streaks = rng.normal(0.0, 1.0, (size, size // 16))
    fine_img = Image.fromarray(
        np.clip(128.0 + fine_streaks * 40.0, 0, 255).astype(np.uint8), mode="L"
    )
    streaks = (
        np.asarray(
            fine_img.resize((size, size), resample=Image.Resampling.BILINEAR),
            dtype=np.float64,
        )
        - 128.0
    ) / 40.0

    # Broad subtle industrial surface sheen patches (factory table wear)
    wear = _tileable_fbm(size, 304, ((4, 0.55), (8, 0.30), (16, 0.15))) - 0.5

    # Faint scratches
    scratches = np.zeros((size, size), dtype=np.float64)
    for _ in range(90):
        y0 = int(rng.integers(0, size))
        x0 = int(rng.integers(0, size))
        length = int(rng.integers(40, 260))
        intensity = float(rng.uniform(-10.0, 12.0))
        xs = (x0 + np.arange(length)) % size
        scratches[y0, xs] += intensity

    base = 138.0 + row_noise * 7.0 + streaks * 13.0 + wear * 20.0 + scratches * 0.55
    rgb = np.stack([base - 4.0, base - 1.0, base + 5.0], axis=-1)
    _save_rgb(out_dir / "stainless_steel_albedo.png", np.clip(rgb, 96, 184))

    # Brushed metallic roughness (~0.26..0.42)
    rough = 84.0 - streaks * 12.0 + wear * 24.0 - scratches * 0.35
    _save_gray(out_dir / "stainless_steel_roughness.png", np.clip(rough, 54, 134))


def build_factory_floor(out_dir: Path, size: int = 512) -> None:
    """Clean industrial slate-grey epoxy workshop floor with subtle tile joints."""
    rng = np.random.default_rng(404)
    macro = _tileable_fbm(size, 404, ((4, 0.5), (16, 0.3), (32, 0.2))) - 0.5
    speck = rng.normal(0.0, 1.0, (size, size))

    base = 92.0 + macro * 14.0 + speck * 3.0
    # Subtle concrete expansion joint lines
    base[:3, :] -= 14.0
    base[:, :3] -= 14.0
    rgb = np.stack([base - 2.0, base, base + 4.0], axis=-1)
    _save_rgb(out_dir / "factory_floor_albedo.png", np.clip(rgb, 55, 135))

    rough = 155.0 + macro * 25.0 + speck * 6.0
    _save_gray(out_dir / "factory_floor_roughness.png", np.clip(rough, 115, 205))


def build_robot_finishes(out_dir: Path, size: int = 256) -> None:
    """Authentic UBTECH Cruzr S2 satin metallic silver-grey shell, dark charcoal, and CNC aluminum."""
    rng = np.random.default_rng(505)
    n1 = _tileable_fbm(size, 505, ((8, 0.6), (16, 0.4))) - 0.5
    micro = rng.normal(0.0, 1.0, (size, size))

    # Iconic UBTECH Cruzr S2 satin metallic silver-grey body shell (cool titanium-pearl tone)
    s = 198.0 + n1 * 7.0 + micro * 1.6
    _save_rgb(
        out_dir / "ubtech_shell_albedo.png", np.stack([s - 2.0, s, s + 4.0], axis=-1)
    )

    # Matte anodized dark charcoal for torso side flanks, neck collar & inner joints
    d = 44.0 + n1 * 6.0 + micro * 1.8
    _save_rgb(
        out_dir / "ubtech_dark_albedo.png", np.stack([d - 1.0, d, d + 3.0], axis=-1)
    )

    # Fine brushed CNC machined aluminum for the serrated parallel gripper jaws & body
    row = rng.normal(0.0, 1.0, (size, 1))
    al = 212.0 + row * 5.0 + n1 * 8.0 + micro * 2.0
    _save_rgb(
        out_dir / "ubtech_cnc_albedo.png", np.stack([al - 2.0, al, al + 3.0], axis=-1)
    )


def build_studio_ibl_cubemap(out_dir: Path, face_size: int = 128) -> None:
    """Neutral cool-white studio softbox 6-face cubemap PNG for Filament PBR IBL.

    Replaces Filament's warm brown default room IBL so metallic robot shells and
    brushed stainless steel reflect clean neutral silver studio highlights.
    MuJoCo/Filament cubemap vertical strip order (height = 6 * width):
      0:+X_gl, 1:-X_gl, 2:+Y_gl (+Z up), 3:-Y_gl (-Z down), 4:+Z_gl (-Y), 5:-Z_gl (+Y).
    """
    w = int(face_size)
    coords = (2.0 * (np.arange(w, dtype=np.float32) + 0.5) / float(w)) - 1.0
    sc, tc_flip = np.meshgrid(coords, -coords, indexing="xy")
    ones = np.ones_like(sc)

    gl_faces = [
        (ones, tc_flip, -sc),  # 0: +X_gl
        (-ones, tc_flip, sc),  # 1: -X_gl
        (sc, ones, -tc_flip),  # 2: +Y_gl (+Z_mj up)
        (sc, -ones, tc_flip),  # 3: -Y_gl (-Z_mj down)
        (sc, tc_flip, ones),  # 4: +Z_gl (-Y_mj)
        (-sc, tc_flip, -ones),  # 5: -Z_gl (+Y_mj)
    ]

    def _lobe(mx, my, mz, direction, cos_in, cos_out):
        dx, dy, dz = direction
        n = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        dot = mx * (dx / n) + my * (dy / n) + mz * (dz / n)
        t = np.clip((dot - cos_out) / max(cos_in - cos_out, 1e-4), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    faces = []
    for gx, gy, gz in gl_faces:
        inv_len = 1.0 / np.sqrt(gx * gx + gy * gy + gz * gz)
        mx = gx * inv_len
        my = -gz * inv_len
        mz = gy * inv_len

        up_t = np.clip(0.5 * (mz + 1.0), 0.0, 1.0)
        horiz = np.exp(-((mz / 0.34) ** 2))
        nadir = _lobe(mx, my, mz, (0.0, 0.0, -1.0), 0.96, 0.84)

        # Clean neutral-cool studio cyclorama with crisp softbox contrast for metallic luster
        base = 0.22 + 0.18 * up_t + 0.08 * horiz - 0.10 * nadir
        sb_top = _lobe(mx, my, mz, (0.08, -0.05, 0.99), 0.88, 0.56)
        sb_key = _lobe(mx, my, mz, (0.55, -0.45, 0.70), 0.90, 0.62)
        sb_rim = _lobe(mx, my, mz, (-0.45, 0.65, 0.52), 0.90, 0.64)
        sb_fill_a = _lobe(mx, my, mz, (0.50, 0.65, 0.38), 0.90, 0.64)
        sb_fill_b = _lobe(mx, my, mz, (-0.65, -0.45, 0.42), 0.91, 0.66)

        lum = (
            base
            + 0.58 * sb_top
            + 0.54 * sb_key
            + 0.44 * sb_rim
            + 0.40 * sb_fill_a
            + 0.38 * sb_fill_b
        )
        r = lum * 0.98
        g = lum * 0.99
        b = lum * 1.02
        faces.append(np.clip(np.stack([r, g, b], axis=-1) * 255.0, 0.0, 255.0))

    strip = np.concatenate(faces, axis=0)
    _save_rgb(out_dir / "studio_ibl_cubemap.png", strip)


def build_factory_equipment_textures(out_dir: Path) -> None:
    """Textures for the real-factory workstation matching 工人撕飞边1.mp4."""
    rng = np.random.default_rng(606)

    # 1. Polished cold-rolled stainless steel J-chute (longitudinal slide wear + bright specular sheen)
    size = 1024
    col_noise = rng.normal(0.0, 1.0, (1, size))
    fine_streaks = rng.normal(0.0, 1.0, (size // 16, size))
    fine_img = Image.fromarray(
        np.clip(128.0 + fine_streaks * 36.0, 0, 255).astype(np.uint8), mode="L"
    )
    streaks = (
        np.asarray(
            fine_img.resize((size, size), resample=Image.Resampling.BILINEAR),
            dtype=np.float64,
        )
        - 128.0
    ) / 36.0
    wear = _tileable_fbm(size, 607, ((4, 0.55), (12, 0.30), (24, 0.15))) - 0.5
    # Center slide track polished shinier by thousands of HDPE tanks sliding down
    u = np.linspace(-1.0, 1.0, size)[None, :]
    center_track = np.exp(-((u / 0.52) ** 2))
    base = 166.0 + col_noise * 5.0 + streaks * 9.0 + wear * 16.0 + center_track * 14.0
    rgb = np.stack([base - 3.0, base - 1.0, base + 4.0], axis=-1)
    _save_rgb(out_dir / "chute_polished_steel_albedo.png", np.clip(rgb, 118, 212))
    rough = 62.0 - center_track * 18.0 - streaks * 7.0 + wear * 16.0
    _save_gray(out_dir / "chute_polished_steel_roughness.png", np.clip(rough, 34, 96))

    # 2. Industrial left-side metallic hinged-slat scrap conveyor belt (matches silver slat belt in 工人撕飞边1.mp4)
    bsize = 512
    bn = _tileable_fbm(bsize, 608, ((8, 0.5), (24, 0.3), (48, 0.2))) - 0.5
    # Transverse hinged steel slats (16 slats per tile, dark hinge seams + bright metallic slat flats)
    rows = np.arange(bsize, dtype=np.float64)[:, None]
    slat_phase = (rows % (bsize / 16.0)) / (bsize / 16.0)
    seam_mask = (slat_phase < 0.14) | (slat_phase > 0.92)
    slat_crown = np.sin(np.clip((slat_phase - 0.14) / 0.78, 0.0, 1.0) * np.pi)
    belt = (
        np.where(seam_mask, 58.0, 168.0 + slat_crown * 22.0)
        + bn * 14.0
        + rng.normal(0.0, 2.2, (bsize, bsize))
    )
    belt_rgb = np.stack([belt - 2.0, belt, belt + 4.0], axis=-1)
    _save_rgb(out_dir / "conveyor_belt_albedo.png", np.clip(belt_rgb, 36, 212))
    belt_rough = np.where(seam_mask, 195.0, 86.0 - slat_crown * 18.0) + bn * 16.0
    _save_gray(out_dir / "conveyor_belt_roughness.png", np.clip(belt_rough, 52, 224))

    # 3. Industrial PLC/HMI control cabinet monitor UI (matches bright green status monitor on right of video)
    hmi = Image.new("RGB", (512, 384), (24, 30, 36))
    draw = ImageDraw.Draw(hmi)
    draw.rectangle([0, 0, 511, 38], fill=(38, 52, 68))
    draw.rectangle([16, 10, 180, 28], fill=(215, 224, 232))
    draw.rectangle([390, 8, 496, 30], fill=(46, 178, 72))
    # Bright green main production-status panel (signature visual cue in 工人撕飞边1/2.mp4)
    draw.rectangle(
        [18, 52, 336, 224], fill=(54, 194, 62), outline=(140, 240, 145), width=3
    )
    draw.rectangle([38, 74, 316, 114], fill=(28, 132, 36))
    draw.rectangle([38, 132, 220, 156], fill=(230, 250, 230))
    draw.rectangle([38, 172, 290, 200], fill=(32, 148, 42))
    # Telemetry cards on right column
    for idx, y0 in enumerate((52, 114, 176)):
        draw.rectangle(
            [350, y0, 494, y0 + 50], fill=(40, 48, 58), outline=(88, 102, 118), width=2
        )
        bar_col = [(74, 196, 240), (240, 186, 54), (96, 214, 104)][idx]
        draw.rectangle([362, y0 + 28, 466, y0 + 40], fill=bar_col)
    # Bottom process trend graph
    draw.rectangle(
        [18, 240, 494, 366], fill=(18, 24, 30), outline=(72, 86, 102), width=2
    )
    pts = [
        (28 + i * 22, 335 - int(55 * (0.5 + 0.38 * np.sin(i * 0.55))))
        for i in range(21)
    ]
    draw.line(pts, fill=(70, 220, 110), width=4)
    hmi.save(out_dir / "hmi_screen_ui.png")

    # 4. Digital weighing scale readout display (matches yellow-framed LCD scale head in 工人撕飞边2.mp4)
    scale = Image.new("RGB", (384, 192), (225, 208, 62))
    sd = ImageDraw.Draw(scale)
    sd.rectangle([14, 14, 370, 178], fill=(30, 36, 40), outline=(60, 68, 74), width=3)
    sd.rectangle([28, 28, 356, 116], fill=(168, 194, 162))
    # Stylized bold 7-segment-like dark blocks reading ~7.20
    for bx in (70, 142, 210, 272):
        sd.rectangle([bx, 44, bx + 42, 100], fill=(24, 34, 24))
        sd.rectangle([bx + 10, 56, bx + 32, 88], fill=(168, 194, 162))
    sd.ellipse([122, 90, 134, 102], fill=(24, 34, 24))
    for k in range(5):
        sd.rectangle(
            [36 + k * 66, 130, 86 + k * 66, 164],
            fill=(64, 78, 92),
            outline=(120, 136, 152),
            width=2,
        )
    scale.save(out_dir / "scale_display_ui.png")

    # 5. Overhead yellow industrial safety warning placard (visible above the chute gantry in 工人撕飞边1.mp4)
    warn = Image.new("RGB", (256, 256), (234, 236, 238))
    wd = ImageDraw.Draw(warn)
    wd.rectangle([6, 6, 249, 249], outline=(40, 44, 48), width=6)
    wd.polygon(
        [(128, 28), (224, 194), (32, 194)], fill=(240, 196, 24), outline=(24, 24, 24)
    )
    wd.line([(128, 28), (224, 194), (32, 194), (128, 28)], fill=(24, 24, 24), width=10)
    wd.rectangle([118, 82, 138, 148], fill=(24, 24, 24))
    wd.ellipse([116, 158, 140, 182], fill=(24, 24, 24))
    wd.rectangle([36, 208, 220, 232], fill=(32, 36, 40))
    warn.save(out_dir / "warning_sign.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="feibian/tank_deflash/assets/textures")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    build_tank_hdpe(out_dir)
    build_flash_hdpe(out_dir)
    build_stainless_steel(out_dir)
    build_factory_floor(out_dir)
    build_robot_finishes(out_dir)
    build_studio_ibl_cubemap(out_dir)
    build_factory_equipment_textures(out_dir)
    print(f"[textures] generated PBR texture suite in {out_dir}")


if __name__ == "__main__":
    main()
