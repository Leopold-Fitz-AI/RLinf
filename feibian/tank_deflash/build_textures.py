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


def build_flash_hdpe(out_dir: Path, size: int = 512) -> None:
    """Glossy jet-black blow-molded soft HDPE flash skirt with corrugated pinch-off ribs (matches real factory video)."""
    rng = np.random.default_rng(202)
    macro = _tileable_fbm(size, 202, ((6, 0.45), (16, 0.35), (48, 0.20)))
    micro = rng.normal(0.0, 1.0, (size, size))

    # v=0 (top of UV) is the tank parting seam; v=1 is the outer rounded parison hem.
    # Authentic blow-molded pinch-off corrugations along u near the seam band + organic flow ripples.
    u = np.linspace(0.0, 2.0 * np.pi * 34.0, size, endpoint=False)[None, :]
    v = np.linspace(0.0, 1.0, size)[:, None]
    rib_env = np.clip(1.0 - np.abs(v - 0.28) / 0.28, 0.0, 1.0) ** 1.4
    ribs = np.sin(u) * rib_env
    flow = 0.5 * np.sin(v * 2.0 * np.pi * 4.0 + 0.4 * np.sin(u / 8.0))

    # Seam-matched blow-molded HDPE transition: match tank_hdpe_albedo (~58) at seam root and reveal
    # glossy pinch-off corrugations across the skirt in both Classic OpenGL and Filament PBR.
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
