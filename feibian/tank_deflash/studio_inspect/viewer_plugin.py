# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0
"""Viewer-side Dear ImGui inspector panel for the updated SX12 Tank Flash & CAD Clips."""

from __future__ import annotations

import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui


class TankClipViewerPlugin(plugin.ViewerPlugin):
    """Interactive Dear ImGui controls & live CAD snap-clip telemetry."""

    window_open: bool = True
    thermal_idx: int = 0  # 0=warm (120 C), 1=cooled
    clip_break_force_n: float = 38.0
    clip_inplane_lock_mult: float = 2.0
    clip_wrong_side_lock_mult: float = 3.6
    ear_neck_break_force_n: float = 11.5
    pull_force_n: float = 68.0
    telemetry: user_messages.InspectorTelemetry = user_messages.InspectorTelemetry()

    @messages.handler
    def on_telemetry(self, snap: user_messages.InspectorTelemetry) -> None:
        self.telemetry = snap

    def _send_params(self) -> None:
        self.viewer.send_to_sim(
            user_messages.PhysicsParamsSnapshot(
                thermal_state="cooled" if self.thermal_idx == 1 else "warm",
                clip_break_force_n=self.clip_break_force_n,
                clip_inplane_lock_mult=self.clip_inplane_lock_mult,
                clip_wrong_side_lock_mult=self.clip_wrong_side_lock_mult,
                ear_neck_break_force_n=self.ear_neck_break_force_n,
                pull_force_n=self.pull_force_n,
            )
        )

    def _send_action(self, action: str) -> None:
        self.viewer.send_to_sim(user_messages.ActionCommandEvent(action=action))

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        del event
        if not self.window_open:
            return
        imgui.SetNextWindowPos(imgui.Vec2(16.0, 42.0), imgui.Cond.FirstUseEver)
        imgui.SetNextWindowSize(imgui.Vec2(480.0, 590.0), imgui.Cond.FirstUseEver)
        expanded, self.window_open = imgui.Begin(
            "SX12 Tank Clips & Flash###TankClipInspector", self.window_open
        )
        try:
            if not expanded:
                return
            t = self.telemetry
            imgui.TextUnformatted(
                f"Mode: {t.action} | t = {t.sim_time:.2f} s | Tank shift: {t.tank_shift_mm:.1f} mm"
            )
            imgui.TextWrapped(
                "Tip: Press Shift+4 for red CAD clip sites, Ctrl+RightDrag to pull."
            )
            imgui.Separator()

            # Interactive demo buttons
            if imgui.Button("Reset Tank###BtnReset"):
                self._send_action("reset")
            imgui.SameLine()
            if imgui.Button("Randomize Tank Pose###BtnRandomTank"):
                self._send_action("randomize_tank")
            imgui.SameLine()
            if imgui.Button("Manual / Stop###BtnManual"):
                self._send_action("manual")

            if imgui.Button("1. Pull -X Wrong-Side 75N (Seq Lock >135N)###BtnLockNX"):
                self._send_action("lock_nx")
            if imgui.Button("2. Peel -Y +X->-X Flip (Pop All 3 Clips)###BtnPeelNegY"):
                self._send_action("peel_negy")
            if imgui.Button("3a. Slow Pull +X Ear (Snaps Neck Off!)###BtnBreakEar"):
                self._send_action("break_ear_slow")
            if imgui.Button("3b. Fast Flip +X Ear (Keeps Ear Intact!)###BtnFastEar"):
                self._send_action("peel_ear_fast")
            if imgui.Button("4. Peel +Y Short Flash 34N (Light Effort)###BtnPeelPosY"):
                self._send_action("peel_posy")

            imgui.Separator()
            # Thermal mode & live force threshold sliders (wide enough so labels never clip!)
            changed = False
            if imgui.RadioButton("Warm (120C)##ThWarm", self.thermal_idx == 0):
                self.thermal_idx = 0
                self.clip_break_force_n = 38.0
                self.ear_neck_break_force_n = 11.5
                self.pull_force_n = 68.0
                changed = True
            imgui.SameLine()
            if imgui.RadioButton("Cooled##ThCool", self.thermal_idx == 1):
                self.thermal_idx = 1
                self.clip_break_force_n = 58.0
                self.ear_neck_break_force_n = 17.5
                self.pull_force_n = 96.0
                changed = True

            imgui.PushItemWidth(220.0)
            c1, self.clip_break_force_n = imgui.SliderFloat(
                "Clip Peel Force (N)##SlClipF", self.clip_break_force_n, 20.0, 90.0
            )
            c2, self.clip_inplane_lock_mult = imgui.SliderFloat(
                "In-Plane Lock Mult##SlLockM", self.clip_inplane_lock_mult, 1.0, 3.0
            )
            c2b, self.clip_wrong_side_lock_mult = imgui.SliderFloat(
                "-X Wrong-Side Lock##SlWrongM", self.clip_wrong_side_lock_mult, 1.0, 4.5
            )
            c3, self.ear_neck_break_force_n = imgui.SliderFloat(
                "+X Ear Neck Base (N)##SlEarF", self.ear_neck_break_force_n, 8.0, 35.0
            )
            c4, self.pull_force_n = imgui.SliderFloat(
                "Demo Pull Force (N)##SlPullF", self.pull_force_n, 30.0, 130.0
            )
            imgui.PopItemWidth()
            if changed or c1 or c2 or c2b or c3 or c4:
                self._send_params()

            imgui.Separator()
            # Live 3 CAD Omega-keyhole Clips Table
            imgui.TextUnformatted("CAD Omega-Keyhole Clips (-Y Long Flash):")
            tflags = (
                int(imgui.TableFlags.Borders)
                | int(imgui.TableFlags.RowBg)
                | int(imgui.TableFlags.SizingStretchProp)
            )
            if imgui.BeginTable("ClipStatusTable", 4, tflags):
                imgui.TableSetupColumn("Clip", int(imgui.TableColumnFlags.WidthStretch), 1.05)
                imgui.TableSetupColumn("Force", int(imgui.TableColumnFlags.WidthStretch), 0.70)
                imgui.TableSetupColumn("Eff Thr", int(imgui.TableColumnFlags.WidthStretch), 1.15)
                imgui.TableSetupColumn("State", int(imgui.TableColumnFlags.WidthStretch), 1.30)
                imgui.TableHeadersRow()
                for row in t.clips:
                    imgui.TableNextRow()
                    imgui.TableNextColumn()
                    imgui.TextUnformatted(row.name)
                    imgui.TableNextColumn()
                    imgui.TextUnformatted(f"{row.force_n:.1f} N")
                    imgui.TableNextColumn()
                    imgui.TextUnformatted(f"{row.eff_threshold_n:.1f} N ({row.peel_angle_deg:.0f}d)")
                    imgui.TableNextColumn()
                    if row.broken:
                        bt = f" ({row.break_time_s:.2f}s)" if row.break_time_s is not None else ""
                        imgui.TextUnformatted(f"POPPED{bt}")
                    elif row.seq_locked:
                        imgui.TextUnformatted("SEQ-LOCKED")
                    else:
                        imgui.TextUnformatted("ARMED")
                imgui.EndTable()

            imgui.Separator()
            imgui.TextWrapped(
                f"-Y Main Seam: {t.neg_y_broken}/{t.neg_y_total}  |  +Y Short Seam: {t.pos_y_broken}/{t.pos_y_total}"
            )
            ear_warn = " [PREMATURE SNAP!]" if t.ear_premature_break else ""
            imgui.TextWrapped(
                f"+X Ear Seam: {t.ear_seam_broken}/{t.ear_seam_total} | Neck: {t.ear_neck_broken}/{t.ear_neck_total} | v={t.ear_pull_speed_mps:.2f} m/s (thr {t.ear_neck_eff_n:.1f} N){ear_warn}"
            )
        finally:
            imgui.End()
