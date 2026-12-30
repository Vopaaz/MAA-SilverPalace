from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from ..connection import monotonic
from ..navigation import GameNavigator
from ..reward_navigation import CameraAim


@dataclass(frozen=True)
class Portal:
    x: int
    height: int


def find_glow_regions(mask: np.ndarray) -> Iterator[tuple[int, int, int, int]]:
    height, width = mask.shape
    density = mask.reshape(height // 4, 4, width // 4, 4).sum(axis=(1, 3))
    cells = set(zip(*np.where(density >= 8)))
    while cells:
        region = [cells.pop()]
        for y, x in region:
            for neighbor in ((y + 1, x), (y - 1, x), (y, x - 1), (y, x + 1)):
                if neighbor in cells:
                    cells.remove(neighbor)
                    region.append(neighbor)
        if len(region) >= 9:
            rows, columns = zip(*region)
            yield int(min(columns)) * 4, int(min(rows)) * 4, int(max(columns) + 1) * 4, int(max(rows) + 1) * 4


def resembles_portal(glow: np.ndarray, bright: np.ndarray) -> bool:
    height, width = glow.shape
    if width < 12 or height < 24 or not 1.4 * width <= height <= 2.7 * width:
        return False
    third = height // 3
    if not 0.26 <= glow.mean() <= 0.84 or glow[:third].sum(axis=1).max() < width * 0.65:
        return False
    ends = min(bright[:third].sum(), bright[-third:].sum())
    if ends < max(4, 0.006 * glow.size) or bright.sum() >= glow.sum() * 0.42:
        return False
    return bright[third:-third].mean() < ends / (third * width)


def has_portal_arch(glow: np.ndarray, bright: np.ndarray) -> bool:
    height, width = glow.shape
    if height < width * 3 // 2:
        return False
    crown = width * 2 // 3
    highlights = bright[:crown].mean()
    if glow[:crown].mean() < 0.5 or not 0.035 < highlights < 0.42:
        return False
    if bright[crown:width].mean() >= 0.75 * highlights:
        return False
    left, center, right = np.array_split(glow[crown:width], 3, axis=1)
    if min(left.mean(), right.mean()) < max(0.22, center.mean() + 0.06):
        return False
    posts = glow[width:width * 3 // 2]
    third = width // 3
    return max(posts[:, :third].mean(), posts[:, -third:].mean()) > 0.2


def find_portals(glow: np.ndarray, bright: np.ndarray) -> Iterator[Portal]:
    for left, top, right, bottom in find_glow_regions(glow):
        width, height = right - left, bottom - top
        if width < 12 or not 0.75 * width <= height <= 2.7 * width:
            continue
        center = 32 + (left + right) // 2
        if resembles_portal(glow[top:bottom, left:right], bright[top:bottom, left:right]):
            yield Portal(center, height)
        elif has_portal_arch(glow[top:, left:right], bright[top:, left:right]):
            yield Portal(center, 2 * width)


def find_checkout_portal(image: np.ndarray) -> Portal | None:
    blue, green, red = image[80:552, 32:1248, :3].astype(np.int16).transpose(2, 0, 1)
    silver = (blue > 130) & (red >= 68) & (blue - green >= 38) & (green - red >= -12) & (green - red < 34)
    for exposure in (82, 100):
        glow = silver & (green >= exposure)
        bright = glow & (green >= exposure + 40)
        portals = list(find_portals(glow, bright))
        if portals:
            largest = max(portals, key=lambda portal: portal.height)
            aligned = all(abs(portal.x - largest.x) <= largest.height // 4 for portal in portals)
            return largest if aligned else None
    return None


@dataclass
class CheckoutApproach:
    navigator: GameNavigator
    aim: CameraAim = field(default_factory=CameraAim)
    previous: Portal | None = None
    started: float | None = None
    best_height: int = 0
    steps_without_growth: int = 0

    def approach(self, image: np.ndarray) -> bool:
        now = monotonic()
        if self.started is not None and now - self.started > 35:
            return False
        portal = find_checkout_portal(image)
        previous, self.previous = self.previous, portal
        if portal is None:
            self.aim.last_turn = 0
            if previous:
                self.navigator.wait(0.4)
            return previous is not None
        if self.started is None:
            self.started = now
        if turn := self.aim.turn_for_offset(portal.x - 640, 75):
            self.navigator.turn_camera(turn)
        elif not previous:
            self.navigator.wait(0.35)
        else:
            self.walk_closer(portal)
        return True

    def walk_closer(self, portal: Portal) -> None:
        if portal.height > self.best_height + 4:
            self.best_height = portal.height
            self.steps_without_growth = 0
        if self.steps_without_growth >= 3:
            raise TimeoutError("连续前进后退房门框未变大，已停止移动。")
        self.steps_without_growth += 1
        self.navigator.hold_key(ord("W"), 0.75 if portal.height < 80 else 0.45)
        self.navigator.wait(0.65)
