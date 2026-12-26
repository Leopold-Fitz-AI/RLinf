# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Monocular camL (1920x1536) undistortion, ROI selection, and 224x224 downsampling analysis.

Reads /robot/topic/rdap/stereo_left_h264 directly from the 40-episode archive
`feibian/最新数采数据/撕油箱长飞边40条.zip` (no disk extraction required), undistorts
purely with monocular `camL` intrinsics from `stereo_params_0980.json` (no stereo
rectification / no 960x576 stereo_depth_node dependency), computes the multi-episode
dual-arm motion envelope, and benchmarks candidate ROIs and downsampling pipelines
for OpenPI's 224x224 VLA input.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import laplace, map_coordinates, sobel

DEFAULT_ZIP = Path("feibian/最新数采数据/撕油箱长飞边40条.zip")
DEFAULT_CALIB = Path("feibian/tank_deflash/real2sim/calib/stereo_params_0980.json")
RAW_W, RAW_H = 1920, 1536


def extract_stereo_left_packets(mcap_bytes: bytes) -> list[bytes]:
    """Extract all `/robot/topic/rdap/stereo_left_h264` Annex-B payloads from an MCAP blob."""
    if mcap_bytes[:8] != b"\x89MCAP0\r\n":
        raise ValueError("Invalid MCAP magic header")
    pos, end = 8, len(mcap_bytes) - 8
    channels: dict[int, str] = {}
    packets: list[bytes] = []

    def _extract_cdr_video(cdr: memoryview) -> bytes:
        # Foxglove CompressedVideo CDR: 4B header + 8B timestamp + string frame_id + seq<u8> data
        p = 12
        flen = struct.unpack_from("<I", cdr, p)[0]
        p = 4 + (((p + 4 + flen - 4) + 3) & ~3)
        dlen = struct.unpack_from("<I", cdr, p)[0]
        return bytes(cdr[p + 4 : p + 4 + dlen])

    def _scan_buf(buf: memoryview) -> None:
        p, m = 0, len(buf)
        while p + 9 <= m:
            op = buf[p]
            ln = struct.unpack_from("<Q", buf, p + 1)[0]
            body = buf[p + 9 : p + 9 + ln]
            p += 9 + ln
            if op == 0x04:
                cid = struct.unpack_from("<H", body, 0)[0]
                tlen = struct.unpack_from("<I", body, 4)[0]
                channels[cid] = bytes(body[8 : 8 + tlen]).decode("utf-8", "replace")
            elif op == 0x05:
                cid = struct.unpack_from("<H", body, 0)[0]
                if channels.get(cid) == "/robot/topic/rdap/stereo_left_h264":
                    packets.append(_extract_cdr_video(body[22:]))

    mv = memoryview(mcap_bytes)
    while pos + 9 <= end:
        op = mv[pos]
        ln = struct.unpack_from("<Q", mv, pos + 1)[0]
        body = mv[pos + 9 : pos + 9 + ln]
        pos += 9 + ln
        if op == 0x04:
            cid = struct.unpack_from("<H", body, 0)[0]
            tlen = struct.unpack_from("<I", body, 4)[0]
            channels[cid] = bytes(body[8 : 8 + tlen]).decode("utf-8", "replace")
        elif op == 0x05:
            cid = struct.unpack_from("<H", body, 0)[0]
            if channels.get(cid) == "/robot/topic/rdap/stereo_left_h264":
                packets.append(_extract_cdr_video(body[22:]))
        elif op == 0x06:
            clen = struct.unpack_from("<I", body, 28)[0]
            comp = bytes(body[32 : 32 + clen]).decode("ascii", "replace")
            rlen = struct.unpack_from("<Q", body, 32 + clen)[0]
            rec = body[40 + clen : 40 + clen + rlen]
            if comp == "":
                _scan_buf(rec)
    return packets


def decode_idr_frame(pkt: bytes, ffmpeg_exe: str) -> np.ndarray:
    """Decode one all-IDR H.264 packet into (H, W, 3) uint8 RGB array."""
    with tempfile.NamedTemporaryFile(suffix=".h264", delete=False) as tf:
        tf.write(pkt)
        h264_path = tf.name
    png_path = h264_path + ".png"
    try:
        subprocess.run(
            [ffmpeg_exe, "-y", "-v", "error", "-i", h264_path, "-frames:v", "1", png_path],
            check=True,
        )
        return np.asarray(Image.open(png_path).convert("RGB"), dtype=np.uint8)
    finally:
        for p in (h264_path, png_path):
            if os.path.exists(p):
                os.unlink(p)


class MonocularCamL:
    """Pure monocular camL rational-polynomial undistorter on 1920x1536 (R = I)."""

    def __init__(self, calib_path: Path) -> None:
        data = json.loads(calib_path.read_text(encoding="utf-8"))
        c = data["camL"]
        self.fx = float(c["fx"])
        self.fy = float(c["fy"])
        self.cx = float(c["cx"])
        self.cy = float(c["cy"])
        d = [float(v) for v in c["distortion_coeffs"][:8]]
        self.k1, self.k2, self.p1, self.p2, self.k3, self.k4, self.k5, self.k6 = d

    def build_maps(
        self,
        out_w: int,
        out_h: int,
        new_fx: float,
        new_fy: float,
        new_cx: float,
        new_cy: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build float32 inverse-distortion lookup tables (map_x, map_y)."""
        u, v = np.meshgrid(
            np.arange(out_w, dtype=np.float64), np.arange(out_h, dtype=np.float64)
        )
        x = (u - new_cx) / new_fx
        y = (v - new_cy) / new_fy
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        radial = (1.0 + self.k1 * r2 + self.k2 * r4 + self.k3 * r6) / (
            1.0 + self.k4 * r2 + self.k5 * r4 + self.k6 * r6
        )
        xd = x * radial + 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x)
        yd = y * radial + self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y
        map_x = (self.fx * xd + self.cx).astype(np.float32)
        map_y = (self.fy * yd + self.cy).astype(np.float32)
        return map_x, map_y

    def valid_mask(self, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
        """Boolean mask of pixels sampling strictly inside [0, RAW_W-1] x [0, RAW_H-1]."""
        return (
            (map_x >= 0.0)
            & (map_x <= RAW_W - 1.0)
            & (map_y >= 0.0)
            & (map_y <= RAW_H - 1.0)
        )

    def build_full_maps(
        self, f_new: float, scale: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build centered monocular undistortion maps on (1920*scale, 1536*scale)."""
        w = int(round(RAW_W * scale))
        h = int(round(RAW_H * scale))
        return self.build_maps(w, h, f_new * scale, f_new * scale, 0.5 * w, 0.5 * h)

    def build_roi_maps(
        self,
        f_new: float,
        roi_xyxy: tuple[int, int, int, int],
        out_w: int,
        out_h: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build single-step maps from raw 1920x1536 directly into an (out_w, out_h) ROI grid."""
        x0, y0, x1, y1 = roi_xyxy
        sx = out_w / float(x1 - x0)
        sy = out_h / float(y1 - y0)
        return self.build_maps(
            out_w,
            out_h,
            f_new * sx,
            f_new * sy,
            (0.5 * RAW_W - x0) * sx,
            (0.5 * RAW_H - y0) * sy,
        )

    @staticmethod
    def remap(rgb_u8: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, order: int = 1) -> np.ndarray:
        img_f = rgb_u8.astype(np.float32)
        out = np.empty((map_x.shape[0], map_x.shape[1], 3), dtype=np.float32)
        coords = np.array([map_y, map_x])
        for c in range(3):
            out[..., c] = map_coordinates(
                img_f[..., c], coords, order=order, mode="constant", cval=0.0
            )
        return np.clip(out, 0, 255).astype(np.uint8)


def compute_sharpness(pil_im: Image.Image) -> tuple[float, float]:
    """Return (Laplacian variance, Tenengrad edge energy) on grayscale."""
    g = np.asarray(pil_im.convert("L"), dtype=np.float64)
    lv = float(laplace(g).var())
    gx = sobel(g, axis=1)
    gy = sobel(g, axis=0)
    tg = float(np.mean(gx * gx + gy * gy))
    return lv, tg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--calib-path", type=Path, default=DEFAULT_CALIB)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--frames-per-episode", type=int, default=6)
    parser.add_argument("--f-new", type=float, default=740.0)
    parser.add_argument("--target-size", type=int, default=224)
    parser.add_argument("--phase", choices=("envelope", "full"), default="full")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cam = MonocularCamL(args.calib_path)

    # 1. Inspect valid-pixel coverage across candidate monocular focal lengths f_new
    print("=== Monocular camL f_new valid-pixel survey (on 1920x1536, cx=960, cy=768) ===")
    for fn in (680.0, 720.0, 740.0, 767.0, 820.0, 900.0, 1016.0):
        mx, my = cam.build_full_maps(fn, scale=0.25)
        vm = cam.valid_mask(mx, my)
        # Largest inscribed rectangle where all rows/cols valid (approx at center cross)
        valid_pct = float(vm.mean() * 100.0)
        mid_row = np.where(vm[vm.shape[0] // 2])[0]
        mid_col = np.where(vm[:, vm.shape[1] // 2])[0]
        # Inscribed box at corners: check y0..y1 for x in [80..1840]
        print(
            f"  f_new={fn:6.1f}: valid={valid_pct:5.1f}%, "
            f"mid-row x=[{int(mid_row[0]*4)}, {int(mid_row[-1]*4)}], "
            f"mid-col y=[{int(mid_col[0]*4)}, {int(mid_col[-1]*4)}]"
        )

    # 2. Sample episodes evenly from the 40-episode zip
    with zipfile.ZipFile(args.zip_path, "r") as zf:
        all_names = sorted(n for n in zf.namelist() if n.endswith(".mcap"))
        ep_indices = np.linspace(0, len(all_names) - 1, args.num_episodes).round().astype(int)
        chosen_names = [all_names[i] for i in ep_indices]
        print(f"\nSampling {len(chosen_names)} episodes from {len(all_names)} total:")

        sampled_raw: list[tuple[str, int, int, np.ndarray]] = []
        for ename in chosen_names:
            t0 = time.perf_counter()
            blob = zf.read(ename)
            pkts = extract_stereo_left_packets(blob)
            n_f = len(pkts)
            # Sample evenly across [0.02, 0.96] of episode duration
            f_idxs = np.linspace(int(0.02 * n_f), max(0, n_f - 3), args.frames_per_episode).round().astype(int)
            for fi in f_idxs:
                rgb = decode_idr_frame(pkts[int(fi)], ffmpeg_exe)
                sampled_raw.append((ename[:3], int(fi), n_f, rgb))
            print(f"  {ename}: {n_f} frames -> decoded {len(f_idxs)} keyframes in {time.perf_counter()-t0:.1f}s")

    # 3. Undistort all 60 sampled frames at 0.5x (960x768) in pure monocular camL coordinates
    f_new = args.f_new
    mx_half, my_half = cam.build_full_maps(f_new, scale=0.5)
    vm_half = cam.valid_mask(mx_half, my_half)

    undist_half: list[tuple[str, int, int, np.ndarray]] = []
    for eid, fi, nf, raw in sampled_raw:
        u_im = cam.remap(raw, mx_half, my_half, order=1)
        undist_half.append((eid, fi, nf, u_im))

    # Compute motion / cross-episode activity heatmap (std across all 60 frames + within-episode absdiff)
    stack_gray = np.stack(
        [np.mean(u[3].astype(np.float32), axis=2) for u in undist_half], axis=0
    )  # (60, 768, 960)
    # Within-episode frame-to-frame motion isolates moving arms & flash (suppresses static background)
    motion_acc = np.zeros(stack_gray.shape[1:], dtype=np.float32)
    ep_groups: dict[str, list[np.ndarray]] = {}
    for (eid, _, _, _), g in zip(undist_half, stack_gray):
        ep_groups.setdefault(eid, []).append(g)
    for eid, gs in ep_groups.items():
        ep_med = np.median(np.stack(gs, axis=0), axis=0)
        ep_max_diff = np.max(np.abs(np.stack(gs, axis=0) - ep_med[None]), axis=0)
        motion_acc = np.maximum(motion_acc, ep_max_diff)
    motion_norm = np.clip((motion_acc - 18.0) / 80.0, 0.0, 1.0) * vm_half

    # Compute percentile bounding box of significant motion (motion_acc > 35)
    active = (motion_acc > 35.0) & vm_half
    ys, xs = np.where(active)
    if len(xs) > 0:
        p1x, p99x = np.percentile(xs * 2, [1, 99])
        p1y, p99y = np.percentile(ys * 2, [1, 99])
        p3x, p97x = np.percentile(xs * 2, [3, 97])
        p3y, p97y = np.percentile(ys * 2, [3, 97])
        print(
            f"\n=== 60-Frame Dual-Arm Motion Envelope (1920x1536 monocular camL, f_new={f_new}) ==="
        )
        print(f"  1%..99% active pixels: x=[{p1x:.0f}, {p99x:.0f}], y=[{p1y:.0f}, {p99y:.0f}]")
        print(f"  3%..97% active pixels: x=[{p3x:.0f}, {p97x:.0f}], y=[{p3y:.0f}, {p97y:.0f}]")

    # Save visual 1: Median frame + motion heatmap + valid-pixel border + 1920x1536 grid
    med_rgb = np.median(np.stack([u[3] for u in undist_half], axis=0), axis=0).astype(np.uint8)
    heat_vis = med_rgb.astype(np.float32).copy()
    # Overlay red-orange heatmap for arm+flash motion
    heat_vis[..., 0] = np.clip(heat_vis[..., 0] * (1.0 - 0.55 * motion_norm) + 255.0 * 0.55 * motion_norm, 0, 255)
    heat_vis[..., 1] = np.clip(heat_vis[..., 1] * (1.0 - 0.55 * motion_norm) + 90.0 * 0.55 * motion_norm, 0, 255)
    heat_vis[..., 2] = np.clip(heat_vis[..., 2] * (1.0 - 0.65 * motion_norm), 0, 255)
    # Tint invalid (out-of-sensor) corners dark magenta so boundary is crystal clear
    heat_vis[~vm_half] = np.array([65.0, 15.0, 55.0], dtype=np.float32)

    grid_im = Image.fromarray(heat_vis.astype(np.uint8))
    gd = ImageDraw.Draw(grid_im)
    for x1920 in range(0, RAW_W + 1, 160):
        xh = x1920 // 2
        gd.line([(xh, 0), (xh, 768)], fill=(0, 220, 120), width=1)
        gd.text((xh + 3, 4), str(x1920), fill=(0, 255, 140))
    for y1536 in range(0, RAW_H + 1, 128):
        yh = y1536 // 2
        gd.line([(0, yh), (960, yh)], fill=(0, 220, 120), width=1)
        gd.text((4, yh + 3), str(y1536), fill=(0, 255, 140))
    grid_path = args.out_dir / "monocular_1920x1536_motion_heatmap_grid.png"
    grid_im.save(grid_path)
    print(f"Saved motion heatmap grid -> {grid_path}")

    # Also save a 3x4 contact sheet of 12 diverse frames across episodes (with 1920x1536 grid ticks)
    pick_12 = [0, 2, 4, 8, 14, 20, 27, 33, 39, 45, 51, 57]
    pick_12 = [i for i in pick_12 if i < len(undist_half)]
    tw, th = 320, 256
    cs = Image.new("RGB", (tw * 4 + 20, th * 3 + 36), (20, 20, 24))
    cd = ImageDraw.Draw(cs)
    cd.text((8, 6), f"12 Sampled Frames (Monocular camL 1920x1536, f_new={f_new}) across 10/40 episodes", fill=(235, 235, 240))
    for k, idx in enumerate(pick_12):
        eid, fi, nf, u_im = undist_half[idx]
        tile = Image.fromarray(u_im).resize((tw, th), Image.Resampling.BOX)
        td = ImageDraw.Draw(tile)
        td.text((6, 4), f"ep{eid} f{fi}/{nf}", fill=(255, 230, 80))
        cs.paste(tile, (4 + (k % 4) * (tw + 4), 26 + (k // 4) * (th + 4)))
    cs_path = args.out_dir / "monocular_12frame_overview.png"
    cs.save(cs_path)
    print(f"Saved 12-frame overview -> {cs_path}")

    if args.phase == "envelope":
        # Cache sampled raw frames to scratch so phase 2 runs instantaneously
        cache_dir = args.out_dir / "cache_raw"
        cache_dir.mkdir(exist_ok=True)
        meta = []
        for idx, (eid, fi, nf, raw) in enumerate(sampled_raw):
            p = cache_dir / f"f{idx:02d}_ep{eid}_{fi}.png"
            Image.fromarray(raw).save(p)
            meta.append({"idx": idx, "ep": eid, "frame": fi, "total": nf, "path": str(p)})
        (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Cached {len(meta)} raw 1920x1536 frames -> {cache_dir}")


if __name__ == "__main__":
    main()
