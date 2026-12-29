from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from time import monotonic

import numpy as np

from ..navigation import GameNavigator
from ..reward_navigation import CameraAim
from .rooms import Choice


SEARCH_TOP = 256
TRACE_PATH = Path(__file__).resolve().parents[2] / "runtime" / "debug" / "hotel-door-last.log"


@dataclass(frozen=True)
class Threshold:
    left: int
    right: int
    y: int
    height: int

    @property
    def x(self) -> int:
        return (self.left + self.right) // 2

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def depth(self) -> float:
        horizon, feet = 340, 690
        return max(0.0, min(1.0, (self.y - horizon) / (feet - horizon)))

    @property
    def offset(self) -> int:
        camera_x, player_x = 640, 420
        forward = camera_x + (player_x - camera_x) * self.depth
        return round(self.x - forward)

    @property
    def near(self) -> bool:
        return self.y >= 475 or self.width >= 150

    @property
    def aligned(self) -> bool:
        return abs(self.offset) <= max(32, self.width * 0.4, 100 * self.depth)


def spans(active: np.ndarray, gap: int) -> Iterator[tuple[int, int]]:
    indices = np.flatnonzero(active)
    if indices.size:
        for part in np.split(indices, np.flatnonzero(np.diff(indices) > gap + 1) + 1):
            yield int(part[0]), int(part[-1]) + 1


def find_bands(glow: np.ndarray, bright: np.ndarray, image: np.ndarray) -> Iterator[Threshold]:
    for start, end in spans(glow.sum(axis=1) >= 5, 1):
        strip = glow[start:end]
        for left, right in spans(strip.sum(axis=0) >= 2, 4):
            width = right - left
            if width < 7:
                continue
            counts = strip[:, left:right].sum(axis=1)
            for top, bottom in spans(counts >= max(4, width * 0.25), 0):
                if bottom - top < 2 or counts[top:bottom].sum() < counts.sum() * 0.4:
                    continue
                band = Threshold(2 * left, 2 * right, SEARCH_TOP + 2 * start + top + bottom, 2 * (bottom - top))
                core = bright[start + top:start + bottom, left:right]
                if core.sum() >= max(3, core.size * 0.06) and has_dark_opening(image, band):
                    yield band


def has_dark_opening(image: np.ndarray, band: Threshold) -> bool:
    top = band.y - band.height // 2
    bottom = top + band.height
    opening = image[max(0, top - band.width // 2):top:2, band.left:band.right:2, 1]
    sill = image[bottom:bottom + 12:2, band.left:band.right:2, 1]
    glow = image[top:bottom:2, band.left:band.right:2, 1]
    brightness = np.percentile(glow, 75)
    return np.median(opening) < brightness * 0.6 and np.median(sill) < brightness * 0.75


def find_thresholds(image: np.ndarray) -> tuple[Threshold, ...]:
    blue, green, red = image[SEARCH_TOP:648:2, ::2, :3].astype(np.int16).transpose(2, 0, 1)
    gold = ((red > 155) & (green > 120) & (blue > 45) & (blue < 203)
            & (red - green > 15) & (red - green < 72) & (green - blue > 24) & (green - blue < 107))
    violet = ((blue > 145) & (green > 91) & (red > 76)
              & (blue - green > 51) & (blue - green < 110) & (green > red) & (green - red < 36))
    glow = gold | violet
    glow[(468 - SEARCH_TOP) // 2:, :126] = False
    glow[(516 - SEARCH_TOP) // 2:, 580:] = False
    bright = (gold & (red > 202) & (green > 154)) | (violet & (blue > 175) & (green > 110))
    bright &= glow
    thresholds: list[Threshold] = []
    for band in find_bands(glow, bright, image):
        if thresholds and band.near:
            previous = thresholds[-1]
            gap = band.left - previous.right
            if abs(band.y - previous.y) <= 18 and 0 < gap <= min(110, previous.width + band.width):
                thresholds[-1] = Threshold(previous.left, band.right, (band.y + previous.y) // 2,
                                           max(band.height, previous.height))
                continue
        thresholds.append(band)
    return tuple(band for band in thresholds if band.height <= band.width * 0.7
                 and band.width >= 60 * band.depth)


def select_threshold(
    thresholds: tuple[Threshold, ...], marker: Choice | None, expected_x: int | None
) -> Threshold | None:
    def priority(band: Threshold) -> tuple[bool, int, bool, int, int]:
        drift = 0 if expected_x is None else abs(band.x - expected_x)
        marked = marker is not None and abs(band.x - marker.point[0]) <= max(65, band.width // 2)
        return band.near and band.aligned, -drift, marked, band.width, -abs(band.offset)

    anchor = expected_x if expected_x is not None else marker.point[0] if marker else None
    if anchor is not None:
        thresholds = tuple(band for band in thresholds if (band.near and band.aligned)
                           or abs(band.x - anchor) <= max(150, band.width))
    return max(thresholds, key=priority, default=None)


@dataclass
class DoorApproach:
    navigator: GameNavigator
    aim: CameraAim = field(default_factory=CameraAim)
    previous: Threshold | None = None
    previous_marker: Choice | None = None
    last_sign: Choice | None = None
    expected_x: int | None = None
    last_action: str = ""
    stalled: int = 0
    blocked_attempts: int = 0
    detour: str | None = None
    swept_width: float = 0
    repositioned: bool = False
    started: float | None = None
    trace: deque[str] = field(default_factory=lambda: deque(maxlen=72))

    def advance(self, marker: Choice | None, image: np.ndarray | None, *, icon_only: bool = False,
                landmarks: Sequence[int] = ()) -> None:
        if self.started is None:
            self.started = monotonic()
        if monotonic() - self.started > 60:
            raise TimeoutError("寻找旅馆出口超时，已停止移动。")
        predicted = self.expected_x
        self.update_bearing(None if icon_only else marker)
        bands = find_thresholds(image) if image is not None else ()
        target = select_threshold(bands, marker, self.expected_x)
        self.follow(marker, target, icon_only, landmarks)
        self.trace.append(
            f"{datetime.now():%H:%M:%S.%f} marker={marker} icon={icon_only} predicted={predicted} "
            f"bands={len(bands)} selected={target} action={self.last_action} expected={self.expected_x} "
            f"direction={self.aim.direction} stalled={self.stalled}"
        )

    def save_failure(self, room: int) -> None:
        try:
            header = f"{datetime.now():%Y-%m-%d %H:%M:%S} room={room}"
            TRACE_PATH.write_text("\n".join((header, *self.trace)), encoding="utf-8")
        except OSError:
            return

    def follow(self, marker: Choice | None, target: Threshold | None, icon_only: bool,
               landmarks: Sequence[int]) -> None:
        untracked = marker and marker.label == "远处门牌" and self.expected_x is None
        if untracked and not self.confirm_exit(marker, target, icon_only):
            marker = None
            target = None
        if self.last_action in ("scan", "reposition") and not self.confirm_exit(marker, target, icon_only):
            self.continue_sweep(landmarks)
            return
        if marker and not self.matches_marker(marker):
            marker = None
        if (target is None) != (self.previous is None):
            self.aim.last_turn = 0
        if target or marker:
            self.swept_width = 0
        self.stalled = self.stalled + 1 if self.lacks_progress(target, marker) else 0
        self.previous_marker = marker if target is None else None
        if self.stalled >= 2:
            self.back_away()
        elif target is None:
            self.search(marker)
        else:
            self.approach_threshold(target)

    @staticmethod
    def confirm_exit(marker: Choice | None, target: Threshold | None, icon_only: bool) -> bool:
        if not marker or not icon_only:
            return marker is not None
        if target is None:
            return False
        x, y = marker.point
        return abs(x - target.x) <= max(35, target.width // 2) and y < target.y - target.width

    def continue_sweep(self, landmarks: Sequence[int]) -> None:
        offset = min((x - 640 for x in landmarks), key=abs, default=None)
        if self.repositioned or self.swept_width < 3 * 1280 or offset is None or abs(offset) > 120:
            self.scan()
            return
        self.repositioned = True
        self.swept_width = 0
        self.walk("A" if offset <= 0 else "D", 0.65)
        self.last_action = "reposition"

    def matches_marker(self, marker: Choice) -> bool:
        if self.expected_x is None or abs(marker.point[0] - self.expected_x) <= 150:
            return True
        return bool(self.previous_marker and self.previous_marker.label in (marker.label, "远处门牌")
                    and abs(marker.point[0] - 640) <= 60)

    def update_bearing(self, marker: Choice | None) -> None:
        previous, self.last_sign = self.last_sign, marker
        if not marker or not previous or previous.label != marker.label:
            return
        if self.previous and self.previous.near or abs(previous.point[1] - marker.point[1]) >= 60:
            return
        self.expected_x = marker.point[0]

    def walk(self, key: str, seconds: float) -> None:
        self.last_action = key
        self.aim.last_turn = 0
        if key in ("A", "D"):
            self.aim.direction = 1 if key == "A" else -1
        self.navigator.hold_key(ord(key), seconds)
        self.navigator.wait(0.85 if key == "W" else 0.55)

    def back_away(self) -> None:
        if self.last_action:
            self.blocked_attempts += 1
        self.previous = None
        self.previous_marker = None
        self.expected_x = None
        self.stalled = 0
        self.walk("S", 0.8)

    def change_angle(self, offset: int) -> None:
        if self.detour:
            self.detour = "D" if self.detour == "A" else "A"
        else:
            self.detour = "A" if offset <= 0 else "D"
        self.blocked_attempts = 0
        self.walk(self.detour, 0.65)

    def lacks_progress(self, target: Threshold | None, marker: Choice | None) -> bool:
        if self.last_action not in ("W", "A", "D", "turn"):
            return False
        old = self.previous
        if target and old:
            if self.last_action == "W":
                return target.y <= old.y + 5 and target.width <= old.width * 1.12
            return not target.aligned and abs(target.offset) >= abs(old.offset) - 12
        if target or not marker or not self.previous_marker:
            return False
        return max(abs(a - b) for a, b in zip(marker.point, self.previous_marker.point)) <= 5

    def approach_threshold(self, target: Threshold) -> None:
        retry_straight = target.aligned and self.blocked_attempts == 1
        if self.last_action == "S" and self.blocked_attempts and not retry_straight:
            self.change_angle(target.offset)
            return
        self.previous = target
        self.expected_x = target.x
        if target.aligned:
            self.walk("W", 0.75 if target.near else 0.48)
        elif target.near and abs(target.offset) < 300:
            duration = abs(target.offset) / (4 * target.width)
            self.expected_x -= round(target.offset * 0.65)
            self.walk("D" if target.offset > 0 else "A", min(0.32, max(0.07, duration)))
        else:
            self.turn(target.offset)

    def turn(self, offset: int) -> None:
        turn = self.aim.turn_for_offset(offset, 0)
        if self.expected_x is not None:
            self.expected_x -= round(turn * self.aim.pixels_per_unit)
        self.last_action = "turn"
        self.navigator.turn_camera(turn)

    def scan(self) -> None:
        if self.swept_width >= 4 * 1280:
            raise TimeoutError("环视后仍未看到旅馆门牌或门口黄光，已停止转向。")
        turn = self.aim.sweep()
        self.swept_width += abs(turn) * self.aim.pixels_per_unit
        self.last_action = "scan"
        self.navigator.turn_camera(turn)

    def search(self, marker: Choice | None) -> None:
        if self.previous and marker and (not self.previous.near or self.previous.aligned):
            self.previous = None
        if self.previous or (self.expected_x is not None and not marker):
            if self.last_action != "wait":
                self.last_action = "wait"
                self.navigator.wait(0.6)
            else:
                self.back_away()
            return
        if self.last_action == "S" and (marker is None or self.blocked_attempts or marker.point[1] < 155):
            self.change_angle(marker.point[0] - 640 if marker else 0)
        elif marker is None and self.last_action:
            self.scan()
        elif marker is None:
            self.back_away()
        elif abs(marker.point[0] - 640) > (60 if marker.point[1] >= 155 else 300):
            self.expected_x = marker.point[0]
            self.turn(marker.point[0] - 640)
        elif marker.point[1] < 155 and abs(marker.point[0] - 640) > 150:
            self.walk("D" if marker.point[0] > 640 else "A", 0.2)
        else:
            self.expected_x = marker.point[0]
            self.walk("W", 0.75 if marker.point[1] < 155 else 0.45)
