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
"""Render a 1x MIT peel from an audited tape with a synchronized footprint inset."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from feibian.tank_deflash import se2_skill_collector as collector
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask
from feibian.tank_deflash.timed_peel import (
    footprint,
    projected_clearance,
    released_lip_gap,
)
from feibian.tank_deflash.traj_schema import (
    CollectionConfig,
    PhysicsTape,
    read_physics_tape_h5,
)

_WHITE = "#f6f7fb"
_MUTED = "#adbfcd"
_MINT = "#6be7c7"
_AMBER = "#ffcb7c"


def _caption(event: dict, detached: bool) -> str:
    correction = {
        "alignment_complete": "纠偏完成，准备起撕",
        "align_west": "右手沿侧壁推转油箱",
        "wall_draw": "双臂夹住侧壁，向内回拉",
        "sidewall_transfer": "双臂推移油箱，调整角度",
        "retract_west": "双臂回撤，确认油箱稳定",
    }
    if event["stage"] in correction:
        return correction[event["stage"]]
    if detached:
        return "左手持料移出"
    if event.get("guide_out"):
        return "右手向外翻放，左手持续压持"
    arm = "左手" if event.get("arm") == "L" else "右手"
    other = "右手" if arm == "左手" else "左手"
    return arm + {
        "align_approach": "接近油箱侧壁",
        "wall_push": "推动侧壁纠偏",
        "unload_wall": "卸载回撤，确认稳定",
        "approach_end": "接近端部",
        "close": "闭合夹爪",
        "bite": "确认夹持",
        "press": "建立压持",
        "trial_pull": "试拉",
        "peel": "连续剥离，" + other + "压持",
        "fold": "外翻卸力",
        "handoff": "准备换手",
        "release_sheet": "松开并回撤",
        "release_press": "撤压，双臂换位",
        "support_edge": "托起另一端",
        "resume": "恢复剥离",
        "lost_press": "停拉卸力",
    }.get(event["stage"], "调整姿态")


def _camera(cam, west, now, switch, finish):
    def smooth(x):
        u = np.clip(x, 0, 1)
        return u * u * (3 - 2 * u)

    handoff = smooth((now - switch) / 2.2)
    carry = smooth((now - finish + 1.65) / 1.65)
    high = 1 - smooth(now / 2)
    if west:
        cam.lookat[:] = (
            np.array([0.54, -0.18, 1.06])
            + handoff * np.array([0.03, 0.14, 0])
            + carry * np.array([-0.14, 0.03, 0])
        )
        cam.azimuth = 39 - 100 * handoff
        cam.distance = 1.32 + 0.20 * carry
    else:
        cam.lookat[:] = (
            np.array([1.02, -0.78, 1.10])
            + handoff * np.array([-0.34, -0.21, 0])
            + carry * np.array([-0.17, -0.04, 0.05])
        )
        cam.azimuth = 19 - 58 * handoff
        cam.distance = 1.39 + 0.14 * carry
    cam.lookat[2] += 0.13 * high
    cam.distance += 0.32 * high + 0.26 * 4 * handoff * (1 - handoff)
    cam.elevation = -39 - 6 * handoff


def _inset(t, side, origin, axes):
    from PIL import Image, ImageChops, ImageDraw, ImageFilter

    tank, strip, radius = footprint(t, side, refresh=False)
    gap = projected_clearance(tank, strip, radius)
    panel = Image.new("RGB", (640, 812), "#142335")
    d = ImageDraw.Draw(panel)
    for x in range(0, 640, 48):
        d.line((x, 0, x, 812), fill="#1b2d40")
    for y in range(0, 812, 48):
        d.line((0, y, 640, y), fill="#1b2d40")

    def project(xy):
        return np.rint(
            (xy - origin) @ axes * [460, -460]
            + ([320, 535] if side == "pos_y" else [404, 345])
        ).astype(int)

    box = [tuple(pt) for pt in project(tank)[ConvexHull(tank).vertices]]
    d.polygon(box, fill="#35495f")
    ids = [t.flex_id[side]]
    if side == "neg_y" and t.has_neg_y_ear:
        ids.append(t.ear_flex_id)
    area = Image.new("L", panel.size, 0)
    ImageDraw.Draw(area).polygon(box, fill=255)
    flash = Image.new("L", panel.size, 0)
    ink = ImageDraw.Draw(flash)
    pixels = project(strip)
    start = 0
    for fid in ids:
        off = t.model.flex_elemdataadr[fid]
        count = t.model.flex_elemnum[fid]
        triangles = t.model.flex_elem[off : off + 3 * count].reshape(-1, 3)
        for pts in pixels[triangles + start]:
            ink.polygon([tuple(pt) for pt in pts], fill=255)
        start += t.model.flex_vertnum[fid]
    flash = flash.filter(ImageFilter.MaxFilter(2 * round(460 * radius) + 1))
    panel.paste(_MINT, (0, 0, *panel.size), flash)
    panel.paste(_AMBER, (0, 0, *panel.size), ImageChops.multiply(area, flash))
    d.line([*box, box[0]], fill="#d6e6f5", width=4)
    return panel.resize((320, 406), Image.Resampling.LANCZOS), gap


def _transport_trace(task: TankDeflashTask, tape: PhysicsTape, directory: Path) -> dict:
    """Reconstruct the inclusive endpoint and monitor the released lip at 500 Hz."""
    from feibian.tank_deflash.fixed_base_deflash_controller import PeelSubstepAudit

    side = tape.meta.active_side
    events = tape.meta.metrics["events"]
    handoff = next(e for e in events if e["stage"] == "handoff")
    second = next(e for e in events if e["stage"] == "trial_pull" and e["arm"] == "L")
    start = task.data.time
    anchors = list(task.seam_eqs[side])
    if side == "neg_y":
        anchors.extend(task.ear_seam_eqs)
    audit = PeelSubstepAudit(side, events, timed="alignment" not in tape.meta.metrics)
    log = []

    def sample(t, timestamp):
        if timestamp < handoff["time_s"] - 1e-7:
            return
        lip_gap = released_lip_gap(t, side, handoff["col"])
        both, force, *_ = t.flash_clamp_detail("L", side)
        gap = projected_clearance(*footprint(t, side, refresh=False))
        count = np.count_nonzero(t.data.eq_active[anchors] == 0)
        log.append((round(timestamp - start, 6), count, gap, force, int(both), lip_gap))

    def observe(t, loads):
        audit.observe(t, loads)
        # Cartesian data during mj_step corresponds to the pre-integration state.
        sample(t, t.data.time - t.model.opt.timestep)

    raw = tape.raw
    tick = cursor = 0
    previous = task.post_step_observer
    task.post_step_observer = observe
    try:
        for length in raw["step_lengths"]:
            while (
                cursor < len(events)
                and events[cursor]["time_s"] <= task.data.time + 1e-7
            ):
                e = events[cursor]
                if e["stage"] == "alignment_complete":
                    audit.timed = True
                if e["stage"] == "press":
                    task.set_active_front_press(e["arm"], side)
                if e["stage"] == "release_press":
                    task.set_active_front_press(None, None)
                cursor += 1
            if tick % 10 == 0 and not np.allclose(
                task.data.qpos, tape.qpos[tick // 10], rtol=0, atol=1e-10
            ):
                raise ValueError(f"Raw replay diverged at physics step {tick}")
            task.apply_policy_action(raw["policy_action"][tick], int(length))
            tick += int(length)
    finally:
        task.post_step_observer = previous
    if (
        tick != len(raw["time"])
        or task.metrics.first_failures_s
        or task.safety_failures()
    ):
        raise ValueError(
            f"Invalid transport replay at {tick} steps, {task.metrics.first_failures_s}"
        )
    data = task.data
    mujoco.mj_forward(task.model, data)
    sample(task, data.time)
    series = np.array(log)
    clear = (series[:, 1] == len(anchors)) & (series[:, 2] > 0)
    transfer = series[:, 0] < second["time_s"] - start - 1e-7
    if (
        not clear[-1]
        or not np.min(series[transfer, 5]) > 0
        or np.any(np.diff(clear.astype(int)) < 0)
        or np.min(series[clear, 4]) < 1
        or np.min(series[clear, 3]) < 25
    ):
        raise ValueError("Material did not stay in the gripper and outside the tank")
    result = {
        "last_break_s": round(audit.breaks[-1]["time_s"] - start, 6),
        "first_clear_s": float(series[clear, 0][0]),
        "finish_s": float(series[-1, 0]),
        "min_grip_after_clear_n": float(series[clear, 3].min()),
        "released_lip_min_gap_m": float(series[transfer, 5].min()),
        "terminal_gap_m": float(series[-1, 2]),
    }
    np.savez_compressed(
        directory / "terminal.npz",
        qpos=data.qpos,
        qvel=data.qvel,
        eq_active=data.eq_active,
        sim_time=data.time,
    )
    np.savetxt(
        directory / "transport.csv",
        series,
        delimiter=",",
        fmt="%.6f",
        header="time_s,anchors,projection_gap_m,grip_n,both,released_lip_gap_m",
        comments="",
    )
    collector._atomic_write_json(directory / "transport.json", result)
    return result


def video_steps(sample_times: np.ndarray, duration: float) -> range:
    """Map 25 fps to the 50 Hz observation clock, including a final short interval."""
    n = len(sample_times)
    if (
        n == 0
        or not np.allclose(
            sample_times - sample_times[0], np.arange(n) * 0.02, atol=1e-7, rtol=0
        )
        or not (n - 1) * 0.02 < duration <= n * 0.02 + 1e-7
    ):
        raise ValueError("Expected a 50 Hz timeline covering the simulated duration")
    return range(0, n, 2)


def render_preview(directory: Path, font_path: Path) -> Path:
    """Write a 25 fps H.264 video for one verified station_validation result."""
    import imageio_ffmpeg as ff
    from PIL import Image, ImageDraw, ImageFont

    report = json.loads((directory / "replay.json").read_text())
    if not report["passed"] or report["control_hz"] != 25:
        raise ValueError("Expected a successful 25 Hz replay")
    path = directory / "tapes" / Path(report["tape_path"]).name
    if not path.exists():
        path = directory / path.name
    tape = read_physics_tape_h5(path)
    metrics = tape.meta.metrics
    if not (
        metrics.get("timed_peel")
        and tape.meta.accepted
        and not tape.meta.perturbed_recovery
    ):
        raise ValueError("Expected a verified timed demonstration")
    side = tape.meta.active_side
    west = side == "pos_y"
    events = metrics["events"]
    handoff = next(e["time_s"] for e in events if e["stage"] == "handoff")
    start = tape.sim_time[0]
    alignment_s = metrics.get("alignment", {}).get("duration_s", 0.0)
    total = metrics["outcome"]["sim_duration_s"] + alignment_s
    indices = video_steps(tape.sim_time, total)
    n = len(indices)
    large, medium, small = [
        ImageFont.truetype(str(font_path), size) for size in (31, 25, 21)
    ]
    out = directory / "preview.mp4"
    tmp = directory / "preview.partial.mp4"
    writer = ff.write_frames(
        str(tmp),
        (1280, 720),
        fps=25,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        pix_fmt_out="yuv420p",
        output_params=["-movflags", "+faststart", "-threads", "3"],
        ffmpeg_log_level="error",
    )
    cfg = CollectionConfig(skill=tape.meta.skill, timed_peel=True)
    with TankDeflashTask(collector._collection_task_config(cfg, None)) as t:
        t.load_state(pickle.loads(tape.init_state_bytes))
        opt = mujoco.MjvOption()
        opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        opt.sitegroup[:] = 0
        opt.flags[mujoco.mjtVisFlag.mjVIS_FLEXFACE] = 1
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        origin = t.data.xpos[t.tank_body, :2].copy()
        yaw = np.pi / 2 if west and alignment_s else t.tank_yaw()
        axes = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        seam = t.seam_eqs[side]
        trace = _transport_trace(t, tape, directory)
        if (
            abs(trace["finish_s"] - total) > 1e-7
            or abs(
                trace["terminal_gap_m"] - report["details"]["transport"]["clearance_m"]
            )
            > 1e-6
        ):
            raise ValueError(
                "Terminal replay and the independently verified result disagree"
            )
        terminal = {
            key: getattr(t.data, key).copy() for key in ("qpos", "qvel", "eq_active")
        }
        t.load_state(pickle.loads(tape.init_state_bytes))
        fold_saved = False
        writer.send(None)
        try:
            with mujoco.Renderer(t.model, 540, 960, max_geom=4000) as renderer:
                for frame, k in enumerate([*indices, None]):
                    now = tape.sim_time[k] if k is not None else start + total
                    for key, final in terminal.items():
                        getattr(t.data, key)[:] = (
                            getattr(tape, key)[k] if k is not None else final
                        )
                    mujoco.mj_forward(t.model, t.data)
                    _camera(
                        cam,
                        west,
                        now - start - alignment_s,
                        handoff - start - alignment_s,
                        total - alignment_s,
                    )
                    if west and alignment_s:
                        wide = np.clip((alignment_s - now + start) / 2.0, 0, 1)
                        cam.distance += 0.55 * wide
                        cam.lookat[:] += wide * np.array([0.16, -0.14, -0.08])
                        cam.elevation -= 13 * wide
                        origin = t.data.xpos[t.tank_body, :2].copy()
                    renderer.update_scene(t.data, camera=cam, scene_option=opt)
                    board = Image.new("RGB", (1280, 720), "#0d1928")
                    board.paste(Image.fromarray(renderer.render()), (0, 80))
                    inset, gap = _inset(t, side, origin, axes)
                    board.paste(inset, (960, 142))
                    draw = ImageDraw.Draw(board)

                    def label(x, y, text, font=medium, color=_WHITE):
                        draw.text((x, y), text, font=font, fill=color, anchor="lm")

                    event = next(
                        e for e in reversed(events) if e["time_s"] <= now + 1e-7
                    )
                    done = int(np.count_nonzero(t.data.eq_active[seam] == 0))
                    complete = done == len(seam) and (
                        west or not np.any(t.data.eq_active[t.ear_seam_eqs])
                    )
                    clear = complete and gap > 0
                    label(
                        28, 39, "西侧  /  短飞边" if west else "南侧  /  长飞边", large
                    )
                    label(
                        318, 40, "MIT 6214     固定站位     仿真原速  1×", small, _MUTED
                    )
                    label(967, 39, f"{now - start:05.2f}   /   {total:.2f}  秒", large)
                    if alignment_s:
                        elapsed = now - start
                        if elapsed < alignment_s - 1e-7:
                            label(735, 40, f"纠偏  {elapsed:.2f} 秒", small, _AMBER)
                        else:
                            label(
                                735,
                                40,
                                f"剥离  {elapsed - alignment_s:.2f} 秒",
                                small,
                                _MINT,
                            )
                    label(987, 112, "俯视投影", medium)
                    label(1142, 113, "油箱包络", small, _MUTED)
                    label(986, 584, "含料尾", small, _MUTED)
                    label(
                        1081,
                        583,
                        "全部移出" if clear else "尚未移出",
                        medium,
                        _MINT if clear else _AMBER,
                    )
                    draw.rectangle((0, 620, 1279, 624), fill="#2b4056")
                    draw.rectangle(
                        (0, 620, int(1279 * (frame + 1) / n), 624), fill=_MINT
                    )
                    caption = _caption(event, complete)
                    if now - start < alignment_s - 1e-7 and west:
                        if event["stage"] == "press":
                            caption = "左手压住边缘，右手配合转箱"
                        if event["stage"] == "release_press":
                            caption = "左手卸载，调整接触位置"
                    if complete:
                        caption = (
                            "整片移出，左手持料可转运"
                            if clear
                            else "已撕断，料尾尚未移出"
                        )
                    label(28, 672, caption, medium)
                    if not west:
                        ears = int(
                            np.count_nonzero(t.data.eq_active[t.ear_seam_eqs] == 0)
                        )
                        label(
                            592,
                            672,
                            f"耳部   {ears} / {len(t.ear_seam_eqs)}",
                            small,
                            _MUTED,
                        )
                        clips = int(
                            np.count_nonzero(
                                t.data.eq_active[list(t.clip_eq_meta)] == 0
                            )
                        )
                        label(
                            426,
                            672,
                            f"卡扣   {clips} / {len(t.clip_eq_meta)}",
                            small,
                            _MUTED,
                        )
                        done += ears
                    label(
                        764,
                        672,
                        f"剥离   {done:02d} / {len(seam) + (0 if west else len(t.ear_seam_eqs))}",
                        medium,
                    )
                    label(986, 672, "飞边投影", small, _MINT)
                    label(1118, 672, "与包络重叠", small, _AMBER)
                    if event["stage"] == "fold" and not fold_saved:
                        board.save(directory / "fold.jpg", quality=95)
                        fold_saved = True
                    if k is None:
                        board.save(directory / "finish.jpg", quality=95)
                        break
                    writer.send(board.tobytes())
        finally:
            writer.close()
    tmp.replace(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--font", type=Path, default=Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    )
    args = parser.parse_args()
    render_preview(args.directory, args.font)
