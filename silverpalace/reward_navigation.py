from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .connection import monotonic
from .navigation import GameNavigator
from .training_options import DUNGEON_CATEGORIES
from .training_route import has_entrance_label
from .vision import Point, find_text


def locate_reward_marker(image: np.ndarray) -> Point | None:
    light = image.mean(axis=2, dtype=np.float32)
    height, width = light.shape
    bright = ((-5, -4), (5, -4), (-3, -2), (3, -2), (-5, 0), (5, 0), (-9, 3), (9, 3))
    dark = ((0, -3), (0, 0), (-5, 1), (5, 1), (-6, 4), (6, 4), (-6, 8), (6, 8))
    candidates = light[9:-9, 12:-12] < 150
    for x, y in ((-5, -3), (5, -3), (-5, -1), (5, -1), (-6, 6), (6, 6)):
        candidates &= light[9 + y:height - 9 + y, 12 + x:width - 12 + x] > 172
    rows, columns = np.nonzero(candidates)
    rows, columns = rows + 9, columns + 12
    for x, y in bright:
        matches = light[rows + y, columns + x] > 135
        rows, columns = rows[matches], columns[matches]
    for x, y in dark:
        matches = light[rows + y, columns + x] < 165
        rows, columns = rows[matches], columns[matches]
    if len(rows) == 0 or np.ptp(columns) > 4 or np.ptp(rows) > 4:
        return None
    return int(np.median(columns)), int(np.median(rows))


def locate_reward_beam(image: np.ndarray, tracked_x: int | None = None) -> Point | None:
    region = image[:588, 32:1248]
    centers = [
        (x * scale + 32, y * scale, scale)
        for scale in (1, 2, 3, 4, 6)
        for x, y in find_beam_centers(
            region[::scale, ::scale].astype(np.float32), tracking=tracked_x is not None, include_distant=scale == 1
        )
        if y * scale >= 96 or tracked_x is not None
        if tracked_x is None or abs(x * scale + 32 - tracked_x) < 170
    ]
    if not centers or np.ptp([p[0] for p in centers]) > max(28, 14 * max(p[2] for p in centers)):
        return None
    return int(np.median([p[0] for p in centers])), int(np.median([p[1] for p in centers]))


def find_beam_centers(region: np.ndarray, tracking: bool = False, include_distant: bool = True) -> list[Point]:
    blue, green, red = np.moveaxis(region, 2, 0)
    light = (red + green + blue) / 3
    peaks = (red > 213) & (green > 218) & (blue > 235) & (blue >= red)
    y, x = np.nonzero(peaks)
    if len(x) < 8 or len(x) > 9000:
        return []
    votes = np.zeros(tuple((length + 7) // 8 for length in light.shape), dtype=np.int32)
    np.add.at(votes, (y // 8, x // 8), 1)
    centers = []
    for row, column in zip(*np.nonzero(votes >= 9)):
        cy, cx = 8 * row + 4, 8 * column + 4
        nearby = (np.abs(y - cy) < 9) & (np.abs(x - cx) < 10)
        px, py = int(np.median(x[nearby])), int(np.median(y[nearby]))
        if px < 39 or py < (14 if tracking else 44) or px >= light.shape[1] - 39 or py >= light.shape[0] - 46:
            continue
        patch = light[max(0, py - 44):py + 45, px - 38:px + 39]
        core = region[py - 5:py + 6, px - 5:px + 6]
        glow = core[core.mean(axis=2) >= 165]
        if not len(glow):
            continue
        blue_mean, green_mean, red_mean = glow.mean(axis=0)
        if blue_mean <= max(green_mean, red_mean):
            continue
        if is_reward_beam(patch) or (include_distant and is_distant_beam(patch)):
            centers.append((px, py))
    return centers


def is_distant_beam(patch: np.ndarray) -> bool:
    if len(patch) < 89:
        return False
    rows = 44 + np.rint(np.arange(-44, 45) * 0.6).astype(int)
    columns = 38 + np.rint(np.arange(-38, 39) * 0.6).astype(int)
    return is_reward_beam(patch[np.ix_(rows, columns)])


def is_reward_beam(patch: np.ndarray) -> bool:
    middle = patch[-59:-31]
    center = middle[10:19, 34:43]
    if center.mean() < 213 or center.max() < 238:
        return False
    if max(middle[:, :10].mean(), middle[:, -10:].mean()) > center.mean() - 23:
        return False
    left = middle[2:27, 5:30]
    right = middle[2:27, 47:72]
    if min(left.max(axis=0).mean(), right.max(axis=0).mean()) < 167:
        return False
    if max(left.mean(), right.mean()) > center.mean() - 34:
        return False
    if np.count_nonzero(middle[:, :16] > 210) + np.count_nonzero(middle[:, -16:] > 210) > 160:
        return False
    if abs(left.mean() - right.mean()) > 53:
        return False
    shaft = patch[:, 35:42].mean(axis=1)
    sides = (patch[:, 19:26] + patch[:, 51:58]).mean(axis=1) / 2
    difference = shaft - sides
    if difference[-29:-6].mean() <= 8 or shaft[-34:-21].mean() <= 115:
        return False
    if len(patch) < 89:
        return bool(center.mean() - patch[-12:].mean() > 55)
    return bool(difference[6:31].mean() > 9 and shaft[20:33].mean() > 115
                and center.mean() - patch[:12].mean() > 55)


@dataclass(frozen=True)
class RewardTarget:
    point: Point
    is_marker: bool
    width: int = 0

    @property
    def offset(self) -> int:
        return self.point[0] - 640

    def is_near(self, other: "RewardTarget") -> bool:
        return self.is_marker == other.is_marker and max(abs(a - b) for a, b in zip(self.point, other.point)) < 26


def find_target(image: np.ndarray, tracked_x: int | None = None) -> RewardTarget | None:
    if marker := locate_reward_marker(image):
        return RewardTarget(marker, True)
    if beam := locate_reward_beam(image, tracked_x):
        x, y = beam
        strip = image[max(0, y - 32):y + 33, max(0, x - 260):x + 261]
        bright = (strip[:, :, 0] >= 190) & (strip[:, :, 1] >= 165)
        return RewardTarget(beam, False, int(np.count_nonzero(bright.sum(axis=0) >= 2)))
    return None


@dataclass
class CameraAim:
    pixels_per_unit: float = 0.075
    last_offset: int | None = None
    last_turn: int = 0
    direction: int = 1

    def observe(self, offset: int) -> None:
        if self.last_offset is not None and self.last_turn:
            movement = (self.last_offset - offset) / self.last_turn
            if 0.035 < movement < 8:
                self.pixels_per_unit = 0.3 * self.pixels_per_unit + 0.7 * movement
        self.last_offset = offset
        self.last_turn = 0

    def turn_toward(self, target: RewardTarget) -> int:
        if target.is_marker and target.point[1] > 515 and abs(target.offset) < 130:
            self.observe(target.offset)
            self.last_turn = self.sweep()
            return self.last_turn
        return self.turn_for_offset(target.offset, 68)

    def turn_for_offset(self, offset: int, tolerance: int) -> int:
        self.observe(offset)
        if abs(offset) > tolerance:
            self.direction = 1 if offset > 0 else -1
            magnitude = round(abs(offset) * 0.65 / self.pixels_per_unit)
            self.last_turn = self.direction * max(12, min(magnitude, 2400))
        else:
            self.last_offset = None
        return self.last_turn

    def continue_toward_center(self) -> int:
        if self.last_offset is None or not self.last_turn:
            return 0
        remaining = self.last_offset - self.last_turn * self.pixels_per_unit
        if remaining * self.direction < 24:
            return 0
        turn = self.direction * min(1800, round(min(abs(remaining), 110) / self.pixels_per_unit))
        self.last_turn += turn
        return turn

    def sweep(self) -> int:
        self.last_offset = None
        self.last_turn = 0
        return self.direction * min(3900, max(80, round(280 / self.pixels_per_unit)))


@dataclass
class RewardApproach:
    widest_beam: int = 0
    steps_without_growth: int = 0
    marker_steps: int = 0

    def next_step(self, target: RewardTarget) -> float:
        if target.is_marker:
            self.marker_steps += 1
            if self.marker_steps > 15:
                raise TimeoutError("未能接近历练宝箱，未执行领奖操作。")
            return 0.36
        if target.width >= self.widest_beam + max(6, self.widest_beam // 10):
            self.widest_beam = target.width
            self.steps_without_growth = 0
        if self.steps_without_growth >= 5:
            raise TimeoutError("连续前进后奖励光柱没有变大，已停止移动，未执行领奖操作。")
        self.steps_without_growth += 1
        return 0.36 if target.width >= 180 else 0.55


@dataclass
class RewardSearch:
    navigator: GameNavigator
    report: Callable[[str], None]

    def is_reward_scene(self, image: np.ndarray) -> bool:
        screen = self.navigator.screen
        if screen.in_world(image):
            return True
        objective = screen.read(image, (0, 0, 300, 240))
        completed = find_text(objective, "历练完成")
        return bool(completed and completed[0] < 200 and completed[1] > 100)

    def search(self, identify: Callable[[np.ndarray], str | None]) -> str:
        nav = self.navigator
        aim = CameraAim()
        approach = RewardApproach()
        tracked_x = None
        nav.wait_for(lambda image: identify(image) or self.is_reward_scene(image) or None, "等待历练结束超时。", 25)
        deadline = monotonic() + 85
        while monotonic() < deadline:
            target = self.find_next_target(identify, aim, deadline, tracked_x)
            if isinstance(target, str):
                return target
            tracked_x = None if target.is_marker else target.point[0]
            if turn := aim.turn_toward(target):
                if not target.is_marker:
                    self.report(f"正在对准奖励光柱，位置 {target.point}，光带宽度 {target.width}")
                nav.turn_camera(turn)
                if tracked_x is not None:
                    tracked_x -= round(turn * aim.pixels_per_unit)
                continue
            duration = approach.next_step(target)
            if not target.is_marker:
                self.report(f"正在靠近奖励光柱，位置 {target.point}，光带宽度 {target.width}")
            nav.hold_key(ord("W"), duration)
            nav.wait(0.45)
        raise TimeoutError("未能接近历练奖励，未执行领奖操作。")

    def find_next_target(
        self, identify: Callable[[np.ndarray], str | None], aim: CameraAim, deadline: float, tracked_x: int | None
    ) -> RewardTarget | str:
        missed = 0
        missing_hud = 0
        previous_beam = None
        while monotonic() < deadline:
            image = self.navigator.capture()
            if page := identify(image):
                return page
            if not self.is_reward_scene(image):
                missing_hud += 1
                if missing_hud >= 4:
                    raise RuntimeError("未能确认历练领奖场景，停止移动。")
                previous_beam = None
                self.navigator.wait(0.35)
                continue
            missing_hud = 0
            target = find_target(image, tracked_x if missed < 2 else None)
            if not target:
                previous_beam = None
                missed += 1
                if missed == 3:
                    self.check_entrance(image)
                    tracked_x = self.reacquire_beam(aim, tracked_x)
                    if tracked_x is not None:
                        missed = 0
                        continue
                self.search_next_view(aim, missed)
                continue
            if target.is_marker:
                return target
            if previous_beam and target.is_near(previous_beam):
                self.check_entrance(image)
                return target
            missed = 0
            previous_beam = target
            tracked_x = target.point[0]
            self.navigator.wait(0.25)
        raise TimeoutError("寻找历练奖励超时，已停止移动。")

    def reacquire_beam(self, aim: CameraAim, tracked_x: int | None) -> int | None:
        if tracked_x is None or not (turn := aim.continue_toward_center()):
            return None
        self.report("转向后暂时看不到光柱，沿刚才的方向小幅转动镜头")
        self.navigator.turn_camera(turn)
        return tracked_x - round(turn * aim.pixels_per_unit)

    def check_entrance(self, image: np.ndarray) -> None:
        labels = self.navigator.screen.read(image, (345, 45, 600, 330))
        if any(has_entrance_label(labels, dungeon) for dungeon in DUNGEON_CATEGORIES):
            raise RuntimeError("已重新出现历练入口，未找到可领取的奖励。")

    def search_next_view(self, aim: CameraAim, missed: int) -> None:
        if missed > 24:
            raise TimeoutError("未找到宝箱标记或奖励光柱，已停止转动镜头。")
        if missed <= 2:
            self.navigator.wait(0.35)
            return
        if missed == 3:
            self.report("正在转动镜头寻找宝箱或远处的奖励光柱")
        self.navigator.turn_camera(aim.sweep())
