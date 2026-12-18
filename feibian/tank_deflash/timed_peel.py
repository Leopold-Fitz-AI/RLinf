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
"""Fixed-station MIT motion profiles for a supported two-end peel with outward release."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import islice, product

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from feibian.tank_deflash import fixed_base_deflash_controller as fixed
from feibian.tank_deflash.safe_motion import SafeMotionController
from feibian.tank_deflash.tank_deflash_task import TankDeflashTask, tool_rot

# Seven-joint transit knots (radians) and IK seeds at the two nominal stations.
# Contact targets are recomputed against the moving part during each episode.
# fmt: off
_SOUTH = {
    "enter_L": [
        [1.5899985472494405, 0.12229555397081436, -1.2484567369048825, -1.756871768776489, -2.9336989952368335, 1.1182423056315138, 1.7571299403531242],
        [1.120285053507156, 0.12205753008592843, -0.7647242710241546, -2.0263392203532775, -2.770689619034151, 0.7673188432275432, 1.5439397762701492],
        [0.982220092139215, 0.05794088096654399, -0.6006681120644627, -2.0213146999075535, -2.5897120755859433, 0.5950121294677695, 1.4533943509058955],
    ],
    "enter_R": [
        [-0.6869670819070839, -0.9502419959315664, 2.0079668580733916, -0.7133446526503247, 2.060838697931334, -0.025424746246951586, -1.7774998024885122],
        [-0.51195526855444, -0.8224930765626901, 1.9161403982630258, -0.4787779149381452, 1.9588040170370116, 0.15511336632668607, -1.7489183205129064],
        [-0.46016760806398516, -0.705931312418016, 1.9119779339086749, -0.2802089398892682, 1.899126591794938, 0.40988083436192785, -1.6929839521101815],
        [-0.4545521271484643, -0.6702957829217117, 1.88533201067515, -0.2444844390692498, 1.891542772193866, 0.43388146366605707, -1.6873328059022574],
        [-0.5675257916765363, -0.6132843774334695, 1.7869060135758092, -0.1499318463256183, 1.9072239193065292, 0.5426965426325192, -1.6415754062750016],
    ],
    "brace_L": [
        [0.8341021538520804, 0.025842466136809943, -0.3826774799294189, -1.923592145592547, -2.284330419176875, 0.2970749187546947, 1.3557657343952656],
    ],
    "handoff_L": [
        [1.432981970324704, 0.07669297191896417, -0.8022191081849674, -1.8415508607581659, -2.9308215809109948, 0.659264472716956, 1.5664453465460046],
        [0.8123765339141935, -0.04761544606411094, -1.3294744929651852, -2.058909736940009, -0.8683007863753806, 0.19712375194663448, 0.4679490599465042],
        [0.323566171320518, -0.17071639392436952, -1.71865451649241, -2.105135435724418, -0.4711200049039883, -0.0034885677054807868, -0.23268348282988396],
        [-0.7162547994090467, -0.5108702869159466, -2.466709232121349, -1.8424441685892026, -2.5463476691403164, -0.005532881689979628, -1.3118759304141985],
    ],
    "handoff_R": [
        [-0.8118246408797364, -0.4577936496238201, 1.8445940040708015, -0.8775501900710081, 2.493470293678419, 0.11736552475805163, -1.6761264331037158],
        [-1.1984879280207565, -0.18125155957749026, 1.4881533123492572, -1.187774877671603, 2.687093907754764, -0.37087409254059756, -0.2570239917750455],
        [-1.0933732158819982, 0.12213987421826814, 0.8825811269561918, -1.830450133556638, 2.5498487101478635, -0.7644552991751532, 1.2148324071570917],
        [-0.9802380353202806, 0.06527275305612752, 0.7398228157154146, -1.8273230920492163, 2.3990468021646314, -0.6156629979114318, 1.1338863336114973],
    ],
    "brace_R": [
        [-0.8408749788211983, 0.06402314150511912, 0.6922616410040906, -1.7910220021796945, 2.2548826437897795, -0.45008566125619076, 1.0657194836806132],
    ],
}
_WEST = {
    "enter_L": [
        [1.6997454614389622, 0.039869211152608136, -1.2478335457309897, -0.3018457459423704, -2.128189369359592, 0.6575536922894815, 0.15481928933118203],
        [1.6406931012844546, 0.06119721034762157, -1.3992214938654592, -0.2375892237756749, -1.9940409597256614, 0.7068282375622721, 0.10145290369463682],
        [1.6196398225596464, 0.12183786694219771, -1.6972915631388588, -0.15647431558842773, -1.666706613599434, 0.6321358790791194, 0.09557435789488344],
    ],
    "enter_R": [
        [0.12891212381182723, -1.4256969953384269, -0.035097111499306305, -2.4814865373737676, 1.0746976372179946, 0.186815806352372, 1.6780380539255242],
        [0.03870651511060685, -0.9292497640603776, -0.04146725663438447, -1.7694966717387897, 1.1485614945367812, 0.39822470242278657, 1.7366398206356402],
        [-0.09867176292743703, -0.9097681544646733, 0.009101158001679557, -1.7659018213732638, 1.3504332486078523, 0.42084019917563115, 1.567611678607061],
        [-0.21249208087816093, -0.8986651395040547, 0.06202030274720066, -1.7652928764500788, 1.4813258457908913, 0.43583955880092246, 1.454048257361444],
    ],
    "brace_L": [
        [1.5732864457673241, 0.12208966729635709, -1.7136417837218247, -0.15401820483102863, -1.661357642136771, 0.58707578223905, 0.08065147317717127],
    ],
    "handoff_L": [
        [1.8599338101842897, 0.08100944906340256, -1.7227706100792515, -0.2887380866053996, -1.6575487065593666, 0.8884755194573172, 0.07906907479132501],
        [1.429453782304829, 0.03203433509893531, -1.663413199996872, -0.9054154446967294, -1.109921907197296, 0.591790686804608, 0.049090703560858914],
    ],
    "handoff_R": [
        [-0.11084664728204638, -1.036898997681101, 0.055458190932280264, -2.185463512188264, 1.1009744099100003, 0.5638837319379542, 1.6588014464329135],
        [-0.41871216299674996, -0.4587173989526682, 1.0203314278427895, -2.2038180701990475, 0.40403090256498797, 0.22516400880485826, 0.6448652015617266],
        [-0.6065778210633022, -0.08814133490154132, 1.5575439195334124, -2.0550758822739255, 0.0870499418568236, -0.029421629909267836, -0.0001241204174324851],
        [-1.966577793503049, 0.12208454735564422, 1.4855632737016962, -0.022392273809181306, 1.9548116607028507, -0.5872189408550927, 0.13982332667966377],
        [-1.7237264373534311, 0.11732110687229627, 1.4657878825016635, -0.2902369659967526, 2.0091038765880027, -0.7693177605408701, 0.23828347936430364],
    ],
    "brace_R": [
        [-1.7117925864687162, 0.12240373090128426, 1.7365442580032275, -0.15668660576231255, 1.6534740714030225, -0.7103899975914975, 0.10941410104709405],
    ],
}
# fmt: on


def projected_clearance(
    tank_xy: np.ndarray, strip_xy: np.ndarray, radius: float
) -> float:
    """Lower bound on the horizontal gap in metres, including the flex radius."""
    hull = tank_xy[ConvexHull(tank_xy).vertices]
    edges = np.roll(hull, -1, axis=0) - hull
    axes = edges[:, ::-1] * [1.0, -1.0]
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    tank = hull @ axes.T
    sheet = strip_xy @ axes.T
    return float(
        max((sheet.min(0) - tank.max(0)).max(), (tank.min(0) - sheet.max(0)).max())
        - radius
    )


def footprint(
    task: TankDeflashTask, side: str, *, refresh: bool = True
) -> tuple[np.ndarray, np.ndarray, float]:
    """Project a conservative tilted tank box and every material vertex into world XY."""
    data = task.data
    if refresh:
        # mj_step integrates qpos after computing the Cartesian contact data.
        data = mujoco.MjData(task.model)
        data.qpos[:] = task.data.qpos
        mujoco.mj_forward(task.model, data)
    box = np.asarray(list(product(*np.asarray(task.layout["tank_bbox_local"]).T)))
    tank = box @ data.xmat[task.tank_body].reshape(3, 3).T + data.xpos[task.tank_body]
    ids = [task.flex_id[side]]
    if side == "neg_y" and task.has_neg_y_ear:
        ids.append(task.ear_flex_id)
    parts = []
    for fid in ids:
        start = task.model.flex_vertadr[fid]
        parts.append(
            data.flexvert_xpos[start : start + task.model.flex_vertnum[fid], :2]
        )
    return tank[:, :2], np.vstack(parts), float(max(task.model.flex_radius[ids]))


def released_lip_gap(task: TankDeflashTask, side: str, col: int) -> float:
    """Return the released edge's lateral clearance from the live tank in metres."""
    nu = int(task.flex_sides[side]["nu"])
    lip = task.flex_vertices_world(side).reshape(-1, nu, 3)[-1, col]
    point = (lip - task.data.xpos[task.tank_body]) @ task.tank_rotmat()
    bbox = np.asarray(task.layout["tank_bbox_local"])
    distance = np.maximum(point[:2] - bbox[1, :2], bbox[0, :2] - point[:2])
    return float(distance.max() - task.model.flex_radius[task.flex_id[side]])


def _budget_s(side: str) -> int:
    return 15 if side == "pos_y" else 25


def terminal_check(task: TankDeflashTask, side: str, elapsed: float) -> dict:
    """Check the budget, released support and L-hand transport readiness after peeling."""
    clearance = projected_clearance(*footprint(task, side))
    both, load, *_ = task.flash_clamp_detail("L", side)
    _, depth = fixed.measure_bite(task, "L", side)
    budget = _budget_s(side)
    failures = []
    if not elapsed <= budget + 1e-7:
        failures.append("cycle_time")
    if not clearance > 0:
        failures.append("tail_overlap")
    if not (both and load >= 25 and depth >= 0.004):
        failures.append("transport_grip")
    if task._active_front_press is not None or task.tank_press_contact("R")[0]:
        failures.append("still_pressing")
    return {
        "clearance_m": clearance,
        "grip_n": float(load),
        "depth_m": float(depth),
        "budget_s": budget,
        "failures": failures,
    }


def is_recovery(events: list[dict]) -> bool:
    """Classify retries and additional closures separately from a planned handoff."""
    return any(e.get("attempt", 0) > 0 for e in events) or any(
        sum(e["stage"] == "close" and e.get("arm") == arm for e in events) > 1
        for arm in "LR"
    )


@dataclass(frozen=True)
class _ShortPeel:
    """Tank-frame parameters for one physically continuous scoop and carry."""

    pull_n: tuple[float, float, float]
    finish_n: tuple[float, float, float]
    carry_m: tuple[float, float, float]
    duration_s: float
    oblique: bool = False
    scoop_height_m: float = 0.012
    cubic_fraction: float | None = None
    entry_lift_m: float = 0.0
    right_pull_n: tuple[float, float, float] = (8.0, 3.0, 39.0)
    guide_m: tuple[float, float, float] = (-0.01, 0.02, -0.13)
    guide_fraction: float = 0.72
    scoop_pitch_deg: float = -12.0
    scoop_reach_m: float = 0.032


_SHORT_PROFILES = {
    "nominal": _ShortPeel(
        (10, 0, 40), (-15, 10, 33), (0.30, 0.22, 0.20), 1.08, cubic_fraction=0.92
    ),
    "aligned": _ShortPeel(
        (9, 6, 41), (-15, 10, 38), (0.30, 0.22, 0.20), 1.08, cubic_fraction=0.92
    ),
    "oblique": _ShortPeel(
        (6, 12, 42),
        (-10, 7, 36),
        (0.30, 0.22, 0.20),
        1.08,
        oblique=True,
        scoop_height_m=0.018,
        cubic_fraction=0.92,
    ),
    "high_scoop": _ShortPeel(
        (0, 2, 44),
        (-7, 2, 40),
        (0.30, 0.22, 0.20),
        1.08,
        oblique=True,
        cubic_fraction=0.92,
    ),
    "position_first": _ShortPeel(
        (6, 12, 42),
        (-10, 7, 36),
        (0.36, 0.18, 0.18),
        1.26,
        oblique=True,
        scoop_height_m=0.006,
        cubic_fraction=0.92,
    ),
}

_SHORT_PROFILES["lifted"] = replace(
    _SHORT_PROFILES["position_first"], scoop_height_m=0.018, finish_n=(-10, 7, 40)
)
_SHORT_PROFILES["raised_entry"] = replace(
    _SHORT_PROFILES["position_first"],
    entry_lift_m=0.016,
    right_pull_n=(12, 3, 39),
    scoop_height_m=0.016,
    scoop_reach_m=0.025,
)
_SHORT_PROFILES["deep_scoop"] = replace(
    _SHORT_PROFILES["raised_entry"], scoop_reach_m=0.032
)
_SHORT_PROFILES["tangent_exit"] = replace(
    _SHORT_PROFILES["deep_scoop"], carry_m=(0.30, 0.22, 0.20), duration_s=1.08
)
_SHORT_PROFILES["steep_scoop"] = replace(
    _SHORT_PROFILES["raised_entry"], scoop_pitch_deg=-20.0
)
_SHORT_PROFILES["cold_guide"] = replace(
    _SHORT_PROFILES["raised_entry"],
    guide_m=(0.016, 0.02, -0.125),
    guide_fraction=0.57,
)

_COLD_EAR_MM = {"ear_center": 13, "ear_forward": 14, "ear_tip": 15}


def peel_candidates(side: str, thermal: str = "warm") -> tuple[str, ...]:
    """Return the ordered offline search set for a fixed station."""
    if side == "pos_y":
        first = (
            ("tangent_exit", "deep_scoop", "raised_entry", "steep_scoop", "cold_guide")
            if thermal == "cooled"
            else ()
        )
        return first + (
            "position_first",
            "high_scoop",
            "lifted",
            "oblique",
            "aligned",
            "nominal",
        )
    if side == "neg_y":
        first = tuple(_COLD_EAR_MM) if thermal == "cooled" else ()
        return first + ("inboard", "gentle", "aligned", "nominal", "shear")
    raise ValueError(f"Expected a fixed peel side, got {side!r}")


def candidate_trials(side: str, thermal: str, skipped: set[str]) -> Iterator[str]:
    """Read newly pruned profiles between trials while keeping the physical budget."""
    profiles = peel_candidates(side, thermal)
    budget = len(profiles) if side == "pos_y" else 7 if thermal == "cooled" else 4
    return islice((name for name in profiles if name not in skipped), budget)


def shared_failure_profiles(
    side: str, profile: str, broken: int, events: list[dict]
) -> set[str]:
    """Prune only alternatives identical through the failed physics step."""
    if side == "pos_y":
        # The right approach and pull must also match the oblique wrist angle.
        current = _SHORT_PROFILES[profile]
        if current.oblique and not any(
            event["stage"] == "support_edge" for event in events
        ):
            released = any(e["stage"] == "release_sheet" for e in events)
            guiding = any(e.get("guide_out") for e in events)
            return {
                k
                for k, p in _SHORT_PROFILES.items()
                if k != profile
                and p.oblique
                and p.entry_lift_m == current.entry_lift_m
                and p.right_pull_n == current.right_pull_n
                and (not released or "tangent_exit" not in (k, profile))
                and (
                    not guiding
                    or (p.guide_m, p.guide_fraction)
                    == (current.guide_m, current.guide_fraction)
                )
            }
    elif side == "neg_y" and profile in ("aligned", "inboard", "gentle", "shear"):
        if broken < 14:
            return {"aligned", "inboard", "gentle", "shear"} - {profile}
        if profile == "shear":
            return set()
        left_pull = any(
            e["stage"] == "trial_pull" and e.get("arm") == "L" for e in events
        )
        if left_pull:
            return set()
        if not any(e["stage"] == "press" and e.get("arm") == "R" for e in events):
            return {"aligned", "inboard", "gentle"} - {profile}
        if profile in ("aligned", "gentle"):
            return {"aligned", "gentle"} - {profile}
    return set()


class _Abort(Exception):
    pass


class _Peel:
    def __init__(
        self,
        task: TankDeflashTask,
        safe: SafeMotionController,
        side: str,
        variant: str = "nominal",
        after_correction: bool = False,
    ):
        self.t = task
        self.safe = safe
        self.side = side
        self.west = side == "pos_y"
        self.knots = _WEST if self.west else _SOUTH
        self.sign = 1 if self.west else -1
        if variant not in peel_candidates(side, task.episode_thermal_state):
            raise ValueError(f"Unsupported peel variant {variant!r} for {side!r}")
        self.started = task.data.time
        self.brace_staged = False
        self.variant = variant
        self.after_correction = after_correction
        self.ear_y_mm = _COLD_EAR_MM.get(variant)
        self.retarget = self.west and variant != "nominal"
        self.short = _SHORT_PROFILES[variant] if self.west else None
        self.wall_draw = after_correction and fixed.used_wall_draw(task)
        self.oblique = self.west and self.short.oblique
        if self.retarget:
            self._retarget_west()
        elif not self.west and variant != "nominal":
            self._retarget_south()

    def _retarget_south(self) -> None:
        """Shift the final approach along the measured ear and support surface."""
        t = self.t
        reference = np.array([0.862, -0.53, 0])
        center = np.r_[t.data.xpos[t.tank_body, :2], 0]
        yaw = t.tank_yaw() - np.deg2rad(15.2)
        rot = Rotation.from_rotvec([0, 0, yaw]).as_matrix()
        d = mujoco.MjData(t.model)
        self.knots = dict(_SOUTH)
        for key, count in (("enter_R", 3), ("enter_L", 2), ("brace_L", 1)):
            arm = key[-1]
            sid = t.tcp_site[arm]
            self.knots[key] = list(_SOUTH[key])
            for idx in range(-1, -count - 1, -1):
                q = np.array(_SOUTH[key][idx])
                d.qpos[:] = t.data.qpos
                d.qpos[t.arm_qadr[arm]] = q
                mujoco.mj_forward(t.model, d)
                point = d.site_xpos[sid]
                jac = np.zeros((3, t.model.nv))
                mujoco.mj_jacSite(t.model, d, jac, None, sid)
                offset = center + rot @ (point - reference) - point
                self.knots[key][idx] = (
                    q + np.linalg.pinv(jac[:, t.arm_dofadr[arm]]) @ offset
                )

    def _retarget_west(self) -> None:
        """Reproject near-sheet knots, retaining free-space torso clearance."""
        t = self.t
        reference = np.array([0.91, -0.13, 0])
        center = np.r_[t.data.xpos[t.tank_body, :2], 0]
        yaw = t.tank_yaw() - np.deg2rad(93)
        rot = Rotation.from_rotvec([0.0, 0.0, yaw]).as_matrix()
        yaw_offset = 0.15 if self.oblique else 0.0
        wrist = Rotation.from_rotvec([0.0, 0.0, yaw + yaw_offset]).as_matrix()
        d = mujoco.MjData(t.model)
        d.qpos[:] = t.data.qpos
        self.knots = dict(_WEST)
        knots = list(_WEST["enter_R"])
        arm = "R"
        sid = t.tcp_site[arm]
        for idx in range(1, len(knots)):
            q = np.array(knots[idx])
            d.qpos[t.arm_qadr[arm]] = q
            mujoco.mj_forward(t.model, d)
            point = center + rot @ (d.site_xpos[sid] - reference)
            if idx >= 2 and self.short.entry_lift_m:
                point += t.tank_rotmat()[:, 2] * self.short.entry_lift_m
            axis = wrist @ d.site_xmat[sid].reshape(3, 3)
            knots[idx], _ = self.safe.solve_ik_current_se2(
                arm, point, axis, q, iters=60, rot_weight=0.25
            )
        self.knots["enter_R"] = knots

    def _q(self, a):
        return self.t.data.qpos[self.t.arm_qadr[a]].copy()

    def _mark(self, name, arm, phase=0, **fields):
        self.t.mark_stage(name, phase, arm=arm, side=self.side, **fields)

    def _step(self, n=10):
        self.t.step(n)
        if self.t.metrics.first_failures_s:
            raise _Abort("unsafe")

    def _broken(self):
        return getattr(self.t.metrics, "broken_" + self.side)

    def _lip(self):
        t = self.t
        points = t.flex_vertices_world(self.side)
        local = (points - t.data.xpos[t.tank_body]) @ t.tank_rotmat()
        return local.reshape(-1, int(t.flex_sides[self.side]["nu"]), 3)[-1]

    def _transit(self, paths, scale, settle, callback=None):
        t = self.t
        splines = {}
        end = 0.0
        for arm, (times, knots) in paths.items():
            times = np.asarray(times) * scale
            end = max(end, times[-1])
            splines[arm] = PchipInterpolator(
                np.r_[0.0, times], np.vstack([self._q(arm), knots]), axis=0
            )
        for k in range(round((end + settle) / 0.02)):
            for arm, spline in splines.items():
                t.set_arm(arm, spline(min(k * 0.02 + 0.025, spline.x[-1])))
            if callback:
                callback(k * 0.02)
            self._step()

    def _enter(self):
        t = self.t
        self._mark("approach_end", "R")
        t.set_gripper("R", t.finger_open)
        t.set_gripper("L", 0, slam_guard=False)
        left, right = (
            ([1.48, 1.96, 2.34], [1.12, 1.54, 1.94, 2.26])
            if self.west
            else ([1.7, 2.26, 2.80], [1.42, 1.90, 2.19, 2.45, 2.80])
        )
        scale = 0.88 if self.west else 0.92
        if self.west and self.after_correction and self.variant == "position_first":
            if self.wall_draw:
                right[2], scale = 1.90, 0.80
            else:
                right[2] = 1.86
        self._transit(
            {"L": (left, self.knots["enter_L"]), "R": (right, self.knots["enter_R"])},
            scale,
            0.16,
        )
        if not self.west:
            jac = np.zeros((3, t.model.nv))
            mujoco.mj_jacSite(t.model, t.data, jac, None, t.tcp_site["R"])
            q = t.arm_target("R").copy()
            entry = [-0.026, 0.005, 0.007]
            if self.ear_y_mm is not None:
                entry = np.array([-26.0, self.ear_y_mm, 7.0]) * 0.001
            goal = q + np.linalg.pinv(jac[:, t.arm_dofadr["R"]]) @ (
                t.tank_rotmat() @ entry
            )
            for k in range(14):
                t.set_arm(
                    "R", q + (goal - q) * fixed._q5(min(1, (k * 0.02 + 0.025) / 0.20))
                )
                self._step()

    def _close(self, arm):
        t, side = self.t, self.side
        self._mark("close", arm, 1)
        goal = 185 if self.west else 195
        scoop = self.west and arm == "L"
        g = -0.007 if scoop else (-0.01 if arm == "R" else -0.011)
        t.set_gripper(arm, g, slam_guard=False)
        if scoop:
            # Wait for the lifted lip to travel between the pads before preloading.
            remaining = _budget_s(side) - (t.data.time - self.started)
            self.brace_staged = (
                self.variant in ("position_first", "tangent_exit") and remaining < 3.75
            )
            q = t.arm_target("R")
            brace_goal = np.array(self.knots["brace_R"][0])
            for k in range(40):
                if self.brace_staged and k < 12:
                    q += np.clip((brace_goal - q) / max(1, 10 - k), -0.022, 0.022)
                    t.set_arm("R", q)
                self._step()
                if self.brace_staged and t.tank_press_contact("R")[0]:
                    raise _Abort("early_touch")
                both, force, *_ = t.flash_clamp_detail(arm, side)
                if (
                    both
                    and force > 140
                    and k >= 13
                    and fixed.measure_bite(t, arm, side)[1] >= 0.004
                ):
                    break
                if (
                    self.brace_staged
                    and k >= 13
                    and (not both or force <= 140 or k >= 20)
                ):
                    t.set_arm("R", self._q("R"))
                    self.brace_staged = False
            else:
                raise _Abort("scoop_failed")
            g = -0.0034
        else:
            for _ in range(10):
                self._step()
                if t.flash_clamp_detail(arm, side)[1] > 25:
                    break
            for _ in range(50):
                both, force, *_ = t.flash_clamp_detail(arm, side)
                if both and force > 0.72 * goal:
                    break
                measured = float(np.mean(t.gripper_qpos(arm)))
                g = min(measured + (0.0028 if arm == "R" else 0.003), g + 0.00045)
                t.set_gripper(arm, g, slam_guard=False)
                self._step()
            g, *_ = self.safe.close_gripper_force_capped(
                arm,
                side,
                target_fn=goal,
                max_fn=goal + 25,
                q_arm=t.arm_target(arm).copy(),
            )
        col, depth = fixed.measure_bite(t, arm, side)
        both, force, n1, n2 = t.flash_clamp_detail(arm, side)
        self._mark(
            "bite", arm, 1, col=col, depth_m=float(depth), force_n=force, jaws=[n1, n2]
        )
        if not both or force < goal * 0.65 or depth < 0.004:
            raise _Abort("lost_bite")
        return g

    def _brace(self, arm):
        t = self.t
        p = fixed.BimanualCoupledPress(
            t,
            self.safe,
            arm,
            self.side,
            t.locked_base,
            f_lo=24,
            f_hi=33,
            oppose_shift_m=0.004,
        )
        self._mark("press", arm)
        t.set_active_front_press(arm, self.side)
        goal = np.array(self.knots["brace_" + arm][0])
        if arm == "R" and not self.west:
            data = mujoco.MjData(t.model)
            data.qpos[:] = t.data.qpos
            data.qpos[t.arm_qadr[arm]] = goal
            mujoco.mj_forward(t.model, data)
            # Keep the loose strip clear of the pressing hand's second jaw.
            inward = {"nominal": 0.0, "inboard": 0.052, "shear": 0.02}.get(
                self.variant, 0.012
            )
            shift = [0.055, inward, 0.005]
            if self.ear_y_mm is not None:
                shift = [0.16, 0.052, 0.005]
            point = data.site_xpos[p.sid] + t.tank_rotmat() @ shift
            goal, _ = self.safe.solve_ik_current_se2(
                arm,
                point,
                data.site_xmat[p.sid].reshape(3, 3),
                goal,
                iters=120,
                rot_weight=0.32,
                site_id=p.sid,
            )
        q = t.arm_target(arm).copy()
        fast = self.west and arm == "R"
        step = 0.022 if fast else 0.014
        reach = 10 if fast else 17
        for k in range(18 if fast and self.brace_staged else 0, 75):
            if t.tank_press_contact(arm)[1] > 0.7:
                break
            if k < 22:
                q = q + np.clip((goal - q) / max(1, reach - k), -step, step)
            else:
                jac = np.zeros((3, t.model.nv))
                mujoco.mj_jacSite(t.model, t.data, jac, None, p.sid)
                q = q - jac[2, t.arm_dofadr[arm]] * (0.003 if fast else 0.0018)
            t.set_arm(arm, q)
            self._step()
        else:
            raise _Abort("no_press_contact")
        p.q_arm = q.copy()
        p.contact_q = self._q(arm)
        p.p_h = t.data.site_xpos[p.sid].copy()
        p.anchor_local = (p.p_h - t.data.xpos[t.tank_body]) @ t.tank_rotmat()
        p.tk_xy0 = t.data.xpos[t.tank_body, :2].copy()
        p.p_tgt = p.p_h.copy()
        p.p_anchor_xy = p.p_h[:2].copy()
        p.p_tgt[2] -= 0.03
        p.engaged = True
        p.brace_n = 23.0
        p.joint_preload = True
        p.follow_tail = not self.west
        for k in range(55):
            p.hold_step()
            self._step()
            if (
                (not self.west or arm == "L" or k >= 11)
                and p.supported()
                and 20.4 <= t._filtered_tank_fn[arm] <= 33
            ):
                p.follow_tail = not self.west and arm == "R"
                return p
        raise _Abort("press_unstable")

    def _trial(self, a, p):
        t = self.t
        if not p.supported() or not t.flash_clamp_detail(a, self.side)[0]:
            raise _Abort("not_ready")
        self._mark("trial_pull", a, 1, brace=p.arm)
        sid = t.tcp_site[a]
        q, _ = self.safe.solve_ik_current_se2(
            a,
            t.data.site_xpos[sid] + [0, 0, 0.004],
            t.data.site_xmat[sid].reshape(3, 3),
            self._q(a),
            iters=30,
            rot_weight=0.3,
        )
        for _ in range(8):
            p.hold_step()
            t.set_arm(a, q)
            self._step(5)
            if (
                not p.supported()
                or not t.flash_clamp_detail(a, self.side)[0]
                or fixed.measure_bite(t, a, self.side)[1] < 0.004
            ):
                raise _Abort("trial_unstable")

    def _preload(self, arm, broken):
        if arm == "R":
            if self.oblique:
                return self.short.right_pull_n
            if self.west:
                return (12.0, 8.0, 42.0)
            if self.ear_y_mm is not None and 16 <= broken < 19:
                return (0.0, -8.0, 45.0)
            if self.ear_y_mm is not None and broken == 15:
                return (64.0, -24.0, 33.0)
            if self.ear_y_mm is not None and 6 <= broken < 14:
                return (-10.0, -10.0, 49.0)
            if self.variant != "nominal":
                if broken >= 18:
                    return (
                        (24.0, -30.0, 45.0)
                        if self.variant == "shear"
                        else (34.0, -26.0, 48.0)
                    )
                if broken >= 14:
                    return (
                        (-10.0, 0.0, 48.0)
                        if self.variant == "shear"
                        else (0.0, -8.0, 45.0)
                    )
                if broken >= 3:
                    return (-4.0, -22.0, 39.0)
            if broken >= 18:
                return (34.5, -24.0, 48.0)
            return (-10.0, 0.0, 48.0) if broken >= 14 else None
        if self.short:
            return self.short.pull_n if broken < 19 else self.short.finish_n
        if self.ear_y_mm is not None and broken < 25:
            return (10.0, 5.0, 44.0) if broken < 20 else (0.0, 10.0, 40.0)
        if self.variant in ("inboard", "gentle") and broken < 23:
            if self.wall_draw:
                # Take up slack from the wall draw before the rear pair of clips.
                return (-4.0, 20.0, 50.0)
            # Reduce tension as the left hand takes up the loose strip.
            return (-6.0, 4.0, 42.0)
        if self.variant == "shear" and broken < 23:
            return (-10.0, 6.0, 42.0)
        if self.variant in ("inboard", "shear") and 23 <= broken <= 24:
            return (-4.0, 20.0, 50.0)
        if broken >= 31:
            # Lift across the final pair of anchors to avoid dragging the tank.
            return (-24.0, 28.0, 48.0)
        active = fixed._active_seam_indices(self.t, self.side)
        if active and active[-1] <= 7:
            return (-20.0, 0.0, 47.0) if broken < 30 else (-25.0, 3.0, 41.0)
        return (6.0, 7.0, 54.0) if broken >= 23 else (-10.0, 10.0, 46.0)

    def _peel(
        self, arm, p, g, *, wrist_trajectory: fixed.WristTrajectory | None = None
    ):
        t = self.t
        self._trial(arm, p)
        if arm == "L" and self.variant == "cold_guide" and self._broken() == 17:
            self.short = replace(
                self.short,
                pull_n=(-5, 4, 47),
                finish_n=(-11, 7, 44),
                cubic_fraction=0.84,
            )
        r = t.tank_rotmat().copy()
        ctr = t.data.xpos[t.tank_body].copy()

        def tcp():
            return t.data.site_xpos[t.tcp_site[arm]].copy()

        x = tcp()
        if arm == "L":
            paths = [
                (
                    x + r @ [0.02, 0.03 if self.west else 0.07, 0.24],
                    None,
                    16,
                    0.014,
                    200,
                ),
                (ctr + r @ [-0.2, -0.21, 0.54], None, 18, 0.014, 240),
            ]
            direction = [0, -1, 0] if self.west else [0.55, 0.83, 0]

            def done():
                return fixed.peel_complete(t, self.side)
        elif self.west:
            paths = [
                (x + r @ u, None, 16, 0.012, 100)
                for u in [
                    [0.04, 0.006, 0.13],
                    [0.10, -0.04, 0.255],
                    [0.15, 0.015, 0.365],
                ]
            ]
            direction = [0, 1, 0]

            def done():
                return min(fixed._active_seam_indices(t, self.side), default=21) >= 8
        else:
            paths = [
                (x + r @ [0.02, 0.05, 0.17], None, 16, 0.014, 100),
                (ctr + r @ [0.04, -0.47, 0.6], None, 50, 0.013, 240),
            ]
            if self.ear_y_mm is not None:
                # Ear release advances one waypoint, even late in the second pull.
                paths.append(paths[-1])
            direction = [-0.30, 0.95, 0]

            def done():
                return self._broken() >= (15 if self.ear_y_mm is not None else 18)

        def pull(waypoints, stop, speed, grip):
            _, grip = fixed._admittance_pull_waypoints(
                t,
                self.safe,
                arm,
                self.side,
                waypoints,
                self._q(arm),
                grip,
                base_se2=t.locked_base,
                press=p,
                oppose_dir_xy=(t.tank_rotmat() @ direction)[:2],
                stop_fn=stop,
                f_cap=54 if self.west else 60,
                v_hi=speed,
                preload=lambda n: self._preload(arm, n),
                wrist_trajectory=wrist_trajectory,
                wrist_cap=(11.4 if self.ear_y_mm is not None else 14)
                if arm == "L" and not self.west
                else None,
            )
            if not stop() or t.metrics.first_failures_s:
                raise _Abort("peel_stopped")
            return grip

        extra = not self.west and arm == "R"
        g = pull(paths, done, 0.14 if extra else 0.20, g)
        if extra:
            if self.ear_y_mm is not None and self._broken() == 15:
                p.edge_push_start_s = float(t.data.time)
            # Clear the central anchor with R before handing the entire tail to L.
            g = pull(
                [(tcp() + [0, 0, 0.4], None, 40, 0.012, 180)],
                lambda: self._broken() >= 19,
                0.22,
                g,
            )
            p.edge_push_start_s = None
        return g

    def _fold(self, p, g, *, guide_duration: float = 0.58):
        t = self.t
        sid = t.tcp_site["R"]
        rt = t.tank_rotmat().copy()
        start = self._lip()
        col = int(round(fixed.measure_bite(t, "R", self.side)[0]))
        if not 0 <= col < len(start):
            raise _Abort("missing_lip")
        self._mark("peel", "R", 2, brace=p.arm, guide_out=True, col=col)
        offset = [0.02, 0.042, -0.13] if self.west else [0.025, -0.12, -0.155]
        if self.retarget:
            offset = self.short.guide_m
        roll = 0.1 if self.retarget else 0.24 if self.west else 0.0
        if self.ear_y_mm is not None:
            roll = -0.6
        rot = (
            rt
            @ Rotation.from_rotvec([roll, 0, 0]).as_matrix()
            @ rt.T
            @ t.data.site_xmat[sid].reshape(3, 3)
        )
        q0 = self._q("R")
        goal, _ = self.safe.solve_ik_current_se2(
            "R", t.data.site_xpos[sid] + rt @ offset, rot, q0, iters=95, rot_weight=0.22
        )
        dur = guide_duration if self.west else 0.88
        fraction = self.short.guide_fraction if self.west else 0.72
        for i in range(round(dur / 0.02)):
            if not p.supported() or not t.flash_clamp_detail("R", self.side)[0]:
                raise _Abort("lost_fold_support")
            u = fixed._q5(min(1, (i + 1) * 0.02 / (dur * fraction)))
            t.set_arm("R", q0 + (goal - q0) * u)
            p.hold_step()
            g = fixed._reg_gripper_peel(t, "R", self.side, g)
            t.set_gripper("R", g, slam_guard=False)
            self._step()
            if i == round(dur * 0.7 / 0.02):
                self._mark("fold", "R", 2)
        end = self._lip()
        shift = float(self.sign * (end[col, 1] - start[col, 1]))
        edge = float(np.asarray(t.layout["tank_bbox_local"])[int(self.west), 1])
        margin = float(self.sign * (end[col, 1] - edge))
        if not (
            p.supported()
            and t.flash_clamp_detail("R", self.side)[0]
            and shift > 0
            and margin > 0
        ):
            raise _Abort("fold_incomplete")
        self._mark("handoff", "R", 4, outward_m=shift, lip_margin_m=margin, col=col)
        if not fixed._release_sheet(
            t, self.safe, "R", self.side, p, tangent_exit=self.variant == "tangent_exit"
        ):
            raise _Abort("release_failed")
        p.engaged = False

    def _switch(self):
        t = self.t
        scale = 0.92 if self.west else 0.90
        left = self.knots["handoff_L"]
        right = self.knots["handoff_R"]
        if self.west:
            # Turn the camera outboard in free space before approaching the hanging lip.
            left = left + self._forehand_ik(
                self._forehand_frame(-27, -5, 10),
                [[0.412, 0.153, 1.064], [0.421, 0.118, 0.976]],
                high_turn=True,
                weight=0.23,
            )
            lt = [0.48, 1.07, 1.87, 2.48, 2.83]
            rt = [0.55, 1.29, 1.72, 2.34, 2.85]
        else:
            delay = 0.38
            lt = [0.60, 1.73, 2.28, 3.40]
            rt = [
                delay,
                0.4 + delay * 0.95,
                1.32 + delay * 0.95,
                2.45 + delay * 0.65,
                3.45 + delay * 0.55,
            ]
            right = [self._q("R"), *right]

        def release(sec):
            if (
                sec >= 0.4 * scale
                and t._active_front_press is not None
                and not t.tank_press_contact("L")[0]
            ):
                self._mark("release_press", "L")
                t.set_active_front_press(None, None)
                t.set_gripper("L", t.finger_open, slam_guard=False)
                if self.variant != "tangent_exit":
                    t.set_gripper("R", 0, slam_guard=False)
            if self.variant == "tangent_exit" and sec >= 1.05:
                t.set_gripper("R", 0, slam_guard=False)

        self._transit({"L": (lt, left), "R": (rt, right)}, scale, 0.14, release)
        if t._active_front_press is not None:
            raise _Abort("brace_stuck")
        self._mark("approach_end", "L")

    def _forehand_frame(
        self, yaw_deg: float, pitch_deg: float, roll_deg: float
    ) -> np.ndarray:
        """Keep the left pad down and the camera outside as the fingers enter the lip."""
        theta, phi = np.deg2rad([yaw_deg, pitch_deg])
        axis = self.t.tank_rotmat() @ np.array(
            [np.sin(theta) * np.cos(phi), -np.cos(theta) * np.cos(phi), np.sin(phi)]
        )
        return (
            tool_rot(axis, [0, 0, 1])
            @ Rotation.from_euler("z", roll_deg, degrees=True).as_matrix()
        )

    def _forehand_ik(
        self,
        rotation: np.ndarray,
        points: list,
        *,
        weight: float,
        high_turn: bool = False,
    ) -> list[np.ndarray]:
        # Mirrored shoulder, elbow and wrist axes select the left forehand IK branch.
        q = np.array([-1, 1, -1, 1, -1, -1, 1]) * _WEST["enter_R"][-1]
        path = []
        if high_turn:
            # This free-space hint selects an elbow posture above the workpiece.
            q, _ = self.safe.solve_ik_current_se2(
                "L", [0.425, 0.19, 1.252], rotation, q, iters=90, rot_weight=weight
            )
            if not np.isfinite(q).all():
                raise _Abort("forehand_ik")
            path.append(q)
        for point in points:
            q, error = self.safe.solve_ik_current_se2(
                "L", point, rotation, q, iters=90, rot_weight=weight
            )
            if not np.isfinite(q).all() or error > 0.006:
                raise _Abort("forehand_ik")
            path.append(q)
        return path

    def _reach(self):
        t = self.t
        rt = t.tank_rotmat().copy()
        if self.west:
            self._mark("support_edge", "L", grasp="forehand")
            nu = int(t.flex_sides[self.side]["nu"])
            edge = t.flex_vertices_world(self.side).reshape(-1, nu, 3)[-1, -2]
            end = edge + rt[:, [1, 0, 2]] @ np.array(
                [-self.short.scoop_reach_m, -0.032, self.short.scoop_height_m]
            )
            r = self._forehand_frame(-50, self.short.scoop_pitch_deg, 20)
            knots = self._forehand_ik(
                r, [end - r[:, 2] * 0.103, end, end + [0, 0, 0.010]], weight=0.22
            )
            self._transit({"L": ([0.38, 0.84, 0.98], knots)}, 0.90, 0.14)
            return

        edge = self._lip()[11].copy()
        yaw = np.deg2rad(25)
        axis = np.array([np.sin(yaw), np.cos(yaw), 0.0])
        r = rt @ tool_rot(axis, [0.0, 0.0, 1.0])
        if np.dot(t.data.site_xmat[t.tcp_site["L"]].reshape(3, 3)[:, 1], r[:, 1]) < 0:
            r = r @ np.diag([-1.0, -1.0, 1.0])
        end = edge + axis * 0.034
        end[2] = max(0.073, edge[2] + 0.010)
        pre = end - axis * 0.107
        pre[2] = max(pre[2], 0.08)

        def ik(x, q):
            return self.safe.solve_ik_current_se2(
                "L",
                t.data.xpos[t.tank_body] + rt @ x,
                r,
                q,
                iters=120,
                rot_weight=0.32,
            )[0]

        qp = ik(pre, self._q("L"))
        self._transit({"L": ([0.66, 1.12], [qp, ik(end, qp)])}, 1.0, 0.14)

    def _minimum_camera_gap(self, target: np.ndarray) -> float:
        """Evaluate L camera-to-torso clearance at the proposed transport pose."""
        t = self.t
        data = mujoco.MjData(t.model)
        data.qpos[:] = t.data.qpos
        data.qpos[t.arm_qadr["L"]] = target
        mujoco.mj_forward(t.model, data)
        camera = t.model.geom("L_base_cam_bracket_col").id
        torso = t.model.body("torso_link").id
        return min(
            mujoco.mj_geomDistance(t.model, data, camera, int(gid), 0.2, None)
            for gid in np.flatnonzero(t.model.geom_bodyid == torso)
        )

    def _carry(self, p, g, *, exit_roll: tuple[float, float, float] | None = None):
        t = self.t
        self._mark("carry", "L", 4)
        start = {a: self._q(a) for a in "LR"}
        carry = self.short.carry_m if self.short else (-0.20, 0, 0.09)
        duration = self.short.duration_s if self.short else 1.02
        cubic = self.short.cubic_fraction if self.west else None
        goal = {}
        for arm in "LR":
            sid = t.tcp_site["L"] if arm == "L" else p.sid
            dx = carry if arm == "L" else (0.0, 0.0, 0.09)
            point = t.data.site_xpos[sid] + t.tank_rotmat() @ dx
            rotation = t.data.site_xmat[sid].reshape(3, 3)
            if arm == "L" and cubic:
                tank = t.tank_rotmat()
                rotation = (
                    tank
                    @ Rotation.from_rotvec([0.25, 0, 0]).as_matrix()
                    @ tank.T
                    @ rotation
                )
            if arm == "L" and exit_roll is not None:
                rotation = rotation @ Rotation.from_rotvec(exit_roll).as_matrix()
            goal[arm], _ = self.safe.solve_ik_current_se2(
                arm,
                point,
                rotation,
                start[arm],
                iters=150,
                rot_weight=0.1 if exit_roll is None else 0.23,
                site_id=sid,
            )
            if (
                arm == "L"
                and self.west
                and cubic
                and self._minimum_camera_gap(goal[arm]) < 0.01
            ):
                # A lateral exit clears the torso when a straight pull crowds the camera.
                point = t.data.site_xpos[sid] + t.tank_rotmat() @ [0.18, 0.41, 0.095]
                alternate, _ = self.safe.solve_ik_current_se2(
                    arm,
                    point,
                    rotation,
                    start[arm],
                    iters=150,
                    rot_weight=0.1 if exit_roll is None else 0.23,
                    site_id=sid,
                )
                if self._minimum_camera_gap(alternate) >= 0.01:
                    goal[arm] = alternate
                    duration, cubic = 0.88, 0.82
        follow = None
        steps = round(duration / 0.02)
        if self.west:
            # Keep the original velocity profile. Only settling time is elastic.
            budget = int(
                (_budget_s(self.side) - (t.data.time - self.started) + 1e-7) / 0.02
            )
            ramp = duration * (cubic or 0.85)
            if ramp <= budget * 0.02:
                steps = min(steps, budget)
        for i in range(steps):
            for arm in "LR":
                if arm == "L" and not self.west and i < 20:
                    # Maintain outward tension until the loose ear clears the lower corner.
                    q = self._q(arm)
                    preload = fixed._force_target(t, arm, (-40.0, -15.0, 32.0))
                    target = q + np.clip(preload - q, -0.17, 0.17)
                else:
                    elapsed = (i + 1) * 0.02
                    if arm == "L" and cubic:
                        h = min(1.0, elapsed / (duration * cubic))
                        u = h * h * (3 - 2 * h)
                    else:
                        ramp = duration * 0.85 if arm == "L" else 0.58
                        u = fixed._q5(min(1, elapsed / ramp))
                    target = start[arm] + (goal[arm] - start[arm]) * u
                if arm == "L" and not self.west and i >= 20:
                    # Blend from the actual tension command into free-space IK.
                    if follow is None:
                        follow = t.arm_target(arm).copy()
                    weight = fixed._q5(min(1, (i - 19) * 0.02 / 0.52))
                    target = follow + (target - follow) * weight
                    limit = 12.0 / t.mit.kp.reshape(2, 7)[0, 4:]
                    wrist = self._q(arm)[4:]
                    target[4:] = wrist + np.clip(target[4:] - wrist, -limit, limit)
                t.set_arm(arm, target)
            g = fixed._reg_gripper_peel(t, "L", self.side, g)
            # Offload the rail while the short strip swings clear of the jaws.
            cmd = g - (0.0008 if self.west and i >= 18 and exit_roll is None else 0)
            t.set_gripper("L", cmd, slam_guard=False)
            self._step()
            if t._active_front_press and i > 12 and not t.tank_press_contact("R")[0]:
                t.set_active_front_press(None, None)
                self._mark("release_press", "R", 4)
            if not t.flash_clamp_detail("L", self.side)[0]:
                raise _Abort("lost_material")
        return cmd

    def run(self) -> float:
        """Run the fixed sequence, aborting on the first invalid transition."""
        self._enter()
        grip = self._close("R")
        p = self._brace("L")
        self._fold(p, self._peel("R", p, grip))
        self._switch()
        self._reach()
        grip = self._close("L")
        p = self._brace("R")
        return self._carry(p, self._peel("L", p, grip))


_DIRECT_APPROACH = [
    1.759215758821878,
    -0.1767834958402179,
    0.056872206171461444,
    -1.0851849636602908,
    2.8935203838359236,
    -0.022934798646231554,
    -0.1567752858655086,
]
_DIRECT_BRACE = [
    1.6213338699245103,
    -0.14590148330040906,
    0.08816277840448108,
    -1.0747941052134933,
    2.9322,
    -0.13304999496284872,
    -0.1512518815107622,
]


# Normalized left joint velocities through the diagonal corner of the seam.
# fmt: off
_DIRECT_CORNER = np.array([
    [0.6591025050548933, 0.5287675034594124, -0.5156038465601946, -0.6066745425022769, -1.0, 0.8342827599191479, 0.2796695459160518],
    [0.2951169348325224, 0.9696969696969697, -0.6770686637286616, -0.6392328340128437, -0.7815604306005649, 0.014591502717926797, 0.4356732029808022],
    [-0.5008633357003679, -0.7082091396211129, 0.6132620418682989, 0.8500860194653216, 0.6533286246730936, -0.07895668009462307, 0.2934506510987832],
])
# fmt: on


class _DirectWest(_Peel):
    """Short edge after long delivery, with the original table orientation retained."""

    def __init__(self, task: TankDeflashTask, safe: SafeMotionController) -> None:
        super().__init__(task, safe, "pos_y", "nominal")
        self.short = replace(
            _SHORT_PROFILES["position_first"],
            right_pull_n=(9, 22, 36),
            guide_m=(-0.01, 0.03, -0.025),
            pull_n=(0, 20, 34),
            carry_m=(-0.09, 0.32, 0.14),
            duration_s=1.36,
            cubic_fraction=None,
        )
        self.oblique = True
        self.retarget = True
        self.knots = dict(self.knots, brace_L=[_DIRECT_BRACE])
        self._turn_started: float | None = None
        self._finish_started: float | None = None

    def _right_end(self) -> None:
        t, s = self.t, self.safe
        angle = np.deg2rad(15)
        rotation = tool_rot(
            [np.cos(angle) ** 2, np.sin(angle) * np.cos(angle), np.sin(angle)],
            [0, 0, -1],
        )
        lip = t.flex_vertices_world("pos_y").reshape(
            -1, t.flex_sides["pos_y"]["nu"], 3
        )[-1, 4]
        point = lip + 0.016 * rotation[:, 2] + [0, 0, 0.003]
        pre = point - 0.085 * rotation[:, 2] + [0, 0, 0.003]
        q0 = np.array([-0.6, -1.0, -0.4, -1.6, 2.6, 0.25, 0.6])
        q, e = s.solve_ik_current_se2("R", point, rotation, q0, rot_weight=0.3)
        qp, ep = s.solve_ik_current_se2("R", pre, rotation, q, rot_weight=0.3)
        qh, eh = s.solve_ik_current_se2(
            "R", pre + [0, 0, 0.19], rotation, qp, rot_weight=0.23
        )
        if max(e, ep, eh) > 0.006:
            raise _Abort("direct_entry_unreachable")
        self._mark("approach_end", "R")
        t.set_gripper("L", 0.0, slam_guard=False)
        t.set_gripper("R", t.finger_open)
        self._transit(
            {"L": ([2.15], [_DIRECT_APPROACH]), "R": ([1.15, 1.74, 2.27], [qh, qp, q])},
            1.0,
            0.14,
        )
        g = self._close("R")
        press = self._brace("L")
        for _ in range(12):
            press.hold_step()
            g = fixed._reg_gripper_peel(t, "R", "pos_y", g)
            t.set_gripper("R", g, slam_guard=False)
            self._step()
        g = self._peel("R", press, g)
        press.f_hi = 20.0
        self._fold(press, g, guide_duration=0.30)

    def _right_brace(self, heights: tuple[float, ...]) -> list[np.ndarray]:
        t, s = self.t, self.safe
        yaw = np.deg2rad(-15)
        rot = tool_rot([np.cos(yaw), np.sin(yaw), -0.4], [0, 0, -1])
        q = [-1.5, 0.02, 1.2, -0.96, 2.8, -0.56, 0.01]
        right = []
        for dz in heights:
            q, _ = s.solve_ik_current_se2(
                "R",
                np.array([0.65, -0.22, 1.10]) + [0, 0, dz],
                rot,
                q,
                site_id=t.palm_site["R"],
                rot_weight=0.18,
                iters=70,
            )
            right.append(q)
        return right

    def _handoff(self) -> None:
        t, s = self.t, self.safe
        q = t.arm_target("L")
        left = []
        for point in [[0.58, -0.245, 1.345], [0.61, 0.08, 1.30], [0.63, 0.18, 1.06]]:
            q, _ = s.solve_ik_current_se2("L", point, None, q)
            left.append(q)
        right = self._right_brace((0.0, 0.07, 0.17))

        def release(sec: float) -> None:
            if (
                sec >= 0.4 * 0.92
                and t._active_front_press is not None
                and not t.tank_press_contact("L")[0]
            ):
                self._mark("release_press", "L")
                t.set_active_front_press(None, None)
                t.set_gripper("L", t.finger_open, slam_guard=False)
                t.set_gripper("R", 0, slam_guard=False)

        self._transit(
            {
                "L": ([0.55, 1.25, 1.98], left),
                "R": (
                    [0.55, 1.29, 1.72, 2.38, 2.8],
                    [*_WEST["handoff_R"][:3], right[2], right[1]],
                ),
            },
            0.92,
            0.14,
            release,
        )
        if t._active_front_press is not None:
            raise _Abort("brace_stuck")
        self._mark("approach_end", "L")

    def _scoop(self) -> float:
        t, s = self.t, self.safe
        self._mark("support_edge", "L", grasp="forehand")

        def wrist(yaw: float, roll: float) -> np.ndarray:
            theta, phi = np.deg2rad([yaw, -42])
            z = np.array(
                [np.cos(theta) * np.cos(phi), np.sin(theta) * np.cos(phi), np.sin(phi)]
            )
            return (
                tool_rot(z, [0, 0, 1])
                @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
            )

        lip = t.flex_vertices_world("pos_y").reshape(-1, 21, 3)[-1, 13]
        target = lip + [0.010, -0.015, 0.025]
        q = t.arm_target("L")
        qs = []
        entry = wrist(-40, 20)
        for point, rotation in [
            (target + [-0.009, 0.068, 0.054], entry),
            (target + [-0.006, 0.064, 0.001], entry),
            (target, entry),
            (target + [0.003, -0.006, 0.028], entry),
            (lip + np.array([95, -73, 50]) * 0.001, wrist(-33, 36)),
        ]:
            q, e = s.solve_ik_current_se2(
                "L", point, rotation, q, iters=60, rot_weight=0.2
            )
            if e > 0.008:
                raise _Abort("direct_scoop_unreachable")
            qs.append(q)
        t.set_gripper("L", -0.018, slam_guard=False)
        self._transit({"L": ([0.42, 0.66, 0.95, 1.08, 1.37], qs)}, 1.0, 0.04)
        self._mark("close", "L", 1)
        t.set_gripper("L", -0.004, slam_guard=False)
        for _ in range(15):
            self._step()
        both, force, n1, n2 = t.flash_clamp_detail("L", "pos_y")
        col, depth = fixed.measure_bite(t, "L", "pos_y")
        if not both or force < 140 or col <= 12 or depth < 0.004:
            raise _Abort("miss")
        self._mark(
            "bite", "L", 1, col=col, depth_m=float(depth), force_n=force, jaws=[n1, n2]
        )
        return -0.004

    def _turn_wrist(
        self, broken: int, q_cur: np.ndarray, q_sol: np.ndarray, dm_lim: float
    ) -> tuple[np.ndarray, float, np.ndarray | None]:
        """Roll the supported strip around the left jaw as the seam turns."""
        if broken < 11:
            return q_sol, dm_lim, None
        t = self.t
        if broken >= 13:
            opposition = None
            if self._finish_started is None:
                self._finish_started = t.data.time
                # The tank can yaw slightly under support before the corner turns.
                opposition = (t.tank_rotmat() @ [0, -1, 0])[:2]
            elapsed = t.data.time - self._finish_started
            phase = 0 if elapsed < 0.12 - 1e-5 else 1 if elapsed < 0.16 - 1e-5 else 2
            step = 0.033 if np.linalg.norm(t._filtered_wrench["L"][:3]) < 42 else 0.007
            command = q_cur + step * _DIRECT_CORNER[phase]
            return np.clip(command, *t.arm_limits["L"]), step, opposition
        tank = t.tank_rotmat()
        center = t.data.xpos[t.tank_body]
        if self._turn_started is None:
            sid = t.tcp_site["L"]
            self._turn_started = t.data.time
            self._turn_start = tank.T @ (t.data.site_xpos[sid] - center)
            self._turn_rotation = tank.T @ t.data.site_xmat[sid].reshape(3, 3)
        u = min(1.0, (t.data.time - self._turn_started) * 0.98)
        progress = 0.65 * u + 0.35 * fixed._q5(u)
        target = (1 - progress) * self._turn_start + progress * np.array(
            [0.185, 0.28, 0.465]
        )
        target[1] += 0.018 * np.sin(np.pi * u)
        roll = Rotation.from_rotvec(progress * np.array([0.0, 1.6, 0.0]))
        q, _ = self.safe.solve_ik_current_se2(
            "L",
            center + tank @ target,
            tank @ self._turn_rotation @ roll.as_matrix(),
            q_cur,
            iters=32,
            rot_weight=0.19,
        )
        step = 0.015 if np.linalg.norm(t._filtered_wrench["L"][:3]) < 42 else 0.007
        return q, step, None

    def run(self) -> float:
        """Use the live lip for both grasps without rotating the tank between skills."""
        t = self.t
        if not (
            t.metrics.conveyor_deposited_neg_y
            and t.metrics.pad_release_clean_neg_y
            and fixed.peel_complete(t, "neg_y")
            and not t.metrics.broken_pos_y
        ):
            raise _Abort("invalid_direct_entry")
        self._right_end()
        self._handoff()
        grip = self._scoop()
        # Recompute the press IK in the coupled pose after lifting the loose edge.
        self.knots["brace_R"] = self._right_brace((0.0,))
        press = self._brace("R")
        grip = self._peel("L", press, grip, wrist_trajectory=self._turn_wrist)
        return self._carry(press, grip, exit_roll=(-0.5, 0.0, -0.5))


def solve_timed_peel(
    task: TankDeflashTask,
    safe: SafeMotionController,
    side: str,
    *,
    variant: str = "nominal",
    after_correction: bool = False,
) -> tuple[fixed.SkillOutcome, float]:
    """Run one MIT peel at a locked station and audit the full carry-out."""
    if not task.mit or task.locked_base is None or side not in ("neg_y", "pos_y"):
        raise ValueError(
            f"Expected a locked MIT peel station, got {side=} and base={task.locked_base}"
        )

    @fixed._at_policy_rate(side, timed=True)
    def solve(t):
        start, wall = t.data.time, time.perf_counter()
        skill = "peel_short_fixed" if side == "pos_y" else "peel_long_fixed"
        reason = ""
        checks = []
        g = t.finger_open
        try:
            if t.safety_failures() or t.metrics.first_failures_s:
                raise _Abort("invalid_start")
            if variant == "direct" and side == "pos_y":
                g = _DirectWest(t, safe).run()
            else:
                g = _Peel(
                    t, safe, side, variant=variant, after_correction=after_correction
                ).run()
            report = terminal_check(t, side, t.data.time - start)
            checks.append(report)
            reason = ",".join(report["failures"])
            t.mark_stage(
                "transport_ready" if not reason else "transport_failed",
                4,
                arm="L",
                side=side,
                **report,
            )
        except _Abort as exc:
            reason = str(exc)
        return fixed._build_outcome(
            skill, t, start, wall, t.locked_base, not reason, reason, checks
        ), g

    return solve(task)
