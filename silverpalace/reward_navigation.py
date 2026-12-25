from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic

import numpy as np

from .navigation import GameNavigator
from .training_options import DUNGEON_CATEGORIES
from .training_route import has_entrance_label
from .vision import Point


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


def locate_reward_beam(image: np.ndarray) -> Point | None:
    region = image[96:588, 32:1248].astype(np.float32)
    blue, green, red = np.moveaxis(region, 2, 0)
    light = (red + green + blue) / 3
    peaks = (red > 213) & (green > 218) & (blue > 235) & (blue >= red)
    y, x = np.nonzero(peaks)
    if len(x) < 8 or len(x) > 9000:
        return None
    votes = np.zeros((62, 152), dtype=np.int32)
    np.add.at(votes, (y // 8, x // 8), 1)
    centers = []
    for row, column in zip(*np.nonzero(votes >= 9)):
        cy, cx = 8 * row + 4, 8 * column + 4
        nearby = (np.abs(y - cy) < 9) & (np.abs(x - cx) < 10)
        px, py = int(np.median(x[nearby])), int(np.median(y[nearby]))
        if px < 39 or py < 46 or px >= light.shape[1] - 39 or py >= light.shape[0] - 46:
            continue
        patch = light[py - 44:py + 45, px - 38:px + 39]
        colors = region[py - 12:py + 12, px - 14:px + 14].mean(axis=(0, 1))
        if colors[0] > colors[1] > colors[2] and is_reward_beam(patch):
            centers.append((px, py))
    if not centers or np.ptp([p[0] for p in centers]) > 28:
        return None
    return int(np.median([p[0] for p in centers])) + 32, int(np.median([p[1] for p in centers])) + 96


def is_reward_beam(patch: np.ndarray) -> bool:
    center = patch[40:49, 34:43]
    if center.mean() < 213 or center.max() < 238:
        return False
    if max(patch[31:58, :10].mean(), patch[31:58, -10:].mean()) > center.mean() - 23:
        return False
    left = patch[32:57, 5:30]
    right = patch[32:57, 47:72]
    if min(left.max(axis=0).mean(), right.max(axis=0).mean()) < 167:
        return False
    if max(left.mean(), right.mean()) > center.mean() - 34:
        return False
    if np.count_nonzero(patch[30:58, :16] > 210) + np.count_nonzero(patch[30:58, -16:] > 210) > 160:
        return False
    if abs(left.mean() - right.mean()) > 53:
        return False
    shaft = patch[:, 35:42].mean(axis=1)
    sides = (patch[:, 19:26] + patch[:, 51:58]).mean(axis=1) / 2
    difference = shaft - sides
    return bool(
        difference[6:31].mean() > 9 and difference[60:83].mean() > 8
        and min(shaft[20:33].mean(), shaft[55:68].mean()) > 115
        and center.mean() - patch[:12].mean() > 55
    )


@dataclass(frozen=True)
class RewardTarget:
    point: Point
    is_marker: bool

    @property
    def offset(self) -> int:
        return self.point[0] - 640

    def is_near(self, other: "RewardTarget") -> bool:
        return self.is_marker == other.is_marker and max(abs(a - b) for a, b in zip(self.point, other.point)) < 26


def find_target(image: np.ndarray) -> RewardTarget | None:
    if marker := locate_reward_marker(image):
        return RewardTarget(marker, True)
    if beam := locate_reward_beam(image):
        return RewardTarget(beam, False)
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
        self.observe(target.offset)
        if target.is_marker and target.point[1] > 515 and abs(target.offset) < 130:
            self.last_turn = self.sweep()
        elif abs(target.offset) > 68:
            self.direction = 1 if target.offset > 0 else -1
            magnitude = round(abs(target.offset) * 0.65 / self.pixels_per_unit)
            self.last_turn = self.direction * max(12, min(magnitude, 2400))
        else:
            self.last_offset = None
        return self.last_turn

    def sweep(self) -> int:
        self.last_offset = None
        self.last_turn = 0
        return self.direction * min(3900, max(80, round(280 / self.pixels_per_unit)))


@dataclass
class RewardSearch:
    navigator: GameNavigator
    report: Callable[[str], None]

    def search(self, identify: Callable[[np.ndarray], str | None]) -> str:
        nav = self.navigator
        aim = CameraAim()
        walked = 0
        beam_steps = 0
        nav.wait_for(lambda image: identify(image) or nav.screen.in_world(image) or None, "等待历练结束超时。", 25)
        deadline = monotonic() + 85
        while monotonic() < deadline:
            target = self.find_next_target(identify, aim, deadline)
            if isinstance(target, str):
                return target
            if turn := aim.turn_toward(target):
                nav.turn_camera(turn)
                continue
            if walked >= 15 or (not target.is_marker and beam_steps >= 5):
                break
            if not target.is_marker:
                self.report("已确认远处的奖励光柱，正在靠近")
                beam_steps += 1
            walked += 1
            nav.hold_key(ord("W"), 0.36 if target.is_marker else 0.55)
            nav.wait(0.45)
        raise TimeoutError("未能接近历练奖励，未执行领奖操作。")

    def find_next_target(
        self, identify: Callable[[np.ndarray], str | None], aim: CameraAim, deadline: float
    ) -> RewardTarget | str:
        missed = 0
        missing_hud = 0
        previous_beam = None
        while monotonic() < deadline:
            image = self.navigator.capture()
            if page := identify(image):
                return page
            if not self.navigator.screen.in_world(image):
                missing_hud += 1
                if missing_hud >= 4:
                    raise RuntimeError("未能确认历练领奖场景，停止移动。")
                previous_beam = None
                self.navigator.wait(0.35)
                continue
            missing_hud = 0
            target = find_target(image)
            if not target:
                previous_beam = None
                missed += 1
                if missed == 3:
                    self.check_entrance(image)
                self.search_next_view(aim, missed)
                continue
            if target.is_marker:
                return target
            if previous_beam and target.is_near(previous_beam):
                self.check_entrance(image)
                return target
            missed = 0
            previous_beam = target
            self.navigator.wait(0.25)
        raise TimeoutError("寻找历练奖励超时，已停止移动。")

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
