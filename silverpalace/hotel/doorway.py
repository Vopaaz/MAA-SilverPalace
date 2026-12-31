from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from ..connection import monotonic
from ..navigation import GameNavigator
from ..reward_navigation import CameraAim
from .rooms import Choice


SEARCH_TOP = 256
DISTANT_ALIGNMENT = 60
NEAR_SIGN_Y = 155
NEAR_ALIGNMENT = 150
SIGN_VERTICAL_TOLERANCE = 60
TRACK_RADIUS = 150
SEARCH_SECONDS = 60
FINAL_APPROACH_SECONDS = 10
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
        tolerance = max(DISTANT_ALIGNMENT * (1 - self.depth), self.width * 0.4, 100 * self.depth)
        return abs(self.offset) <= tolerance

    def matches_sign(self, marker: Choice) -> bool:
        x, y = marker.point
        return self.y - y > max(40, self.width) and abs(self.x - x) <= max(35, self.width // 2)

    @property
    def in_foreground(self) -> bool:
        if self.width > self.height * 10:
            return False
        return self.y >= 475 or (self.aligned and self.depth >= 0.2 and self.width >= 120)

    def follows(self, previous: "Threshold", *, advancing: bool = False) -> bool:
        if self.width > 3 * previous.width:
            return False
        vertical_shift = self.y - previous.y
        if abs(vertical_shift) <= max(40, previous.width // 2):
            return True
        if not advancing or not 0 < vertical_shift <= self.width:
            return False
        if self.width < previous.width or self.height < previous.height:
            return False
        lateral_shift = self.offset / self.width - previous.offset / previous.width
        return abs(lateral_shift) <= 0.5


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


@dataclass
class DoorApproach:
    navigator: GameNavigator
    aim: CameraAim = field(default_factory=CameraAim)
    previous: Threshold | None = None
    previous_marker: Choice | None = None
    pending_icon: Choice | None = None
    camera_shift: float = 0
    expected_x: int | None = None
    tracking_radius: int = TRACK_RADIUS
    last_action: str = ""
    stalled: int = 0
    blocked_attempts: int = 0
    detour: str | None = None
    swept_width: float = 0
    repositioned: bool = False
    started: float | None = None
    trace: deque[str] = field(default_factory=lambda: deque(maxlen=72))

    def advance(self, marker: Choice | None, bands: tuple[Threshold, ...], *, icon_only: bool = False,
                landmarks: Sequence[int] = ()) -> None:
        now = monotonic()
        if self.started is None:
            self.started = now
        predicted = self.expected_x
        target = self.select_threshold(bands, marker)
        elapsed = now - self.started
        if elapsed > SEARCH_SECONDS and (elapsed > SEARCH_SECONDS + FINAL_APPROACH_SECONDS
                                         or not self.is_closing_in(target, marker, icon_only)):
            raise TimeoutError("寻找旅馆出口超时，已停止移动。")
        if target is None and marker and not icon_only and self.tracks_same_sign(marker):
            self.expected_x = marker.point[0]
        self.follow(marker, target, icon_only, landmarks)
        self.trace.append(
            f"{datetime.now():%H:%M:%S.%f} marker={marker} icon={icon_only} predicted={predicted} "
            f"pending={self.pending_icon is not None} "
            f"bands={tuple((b.x, b.y, b.width, b.height) for b in bands)} selected={target} "
            f"action={self.last_action} expected={self.expected_x} "
            f"direction={self.aim.direction} stalled={self.stalled}"
        )

    def save_failure(self, room: int) -> None:
        try:
            header = f"{datetime.now():%Y-%m-%d %H:%M:%S} room={room}"
            TRACE_PATH.write_text("\n".join((header, *self.trace)), encoding="utf-8")
        except OSError:
            return

    def tracks_threshold(self, band: Threshold) -> bool:
        return self.previous is not None and band.follows(self.previous, advancing=self.last_action == "W")

    def is_closing_in(self, target: Threshold | None, marker: Choice | None, icon_only: bool) -> bool:
        if not target:
            return not icon_only and self.is_approaching_sign(marker)
        if not target.near or self.last_action not in ("W", "A", "D"):
            return False
        return (self.expected_x is not None and abs(target.x - self.expected_x) <= self.tracking_radius
                and self.tracks_threshold(target) and not self.lacks_progress(target, None))

    def is_approaching_sign(self, marker: Choice | None) -> bool:
        previous = self.previous_marker
        if self.previous or self.stalled or not previous or previous.point[1] >= NEAR_SIGN_Y:
            return False
        old_x, old_y = previous.point
        if not marker:
            return self.last_action == "W" and abs(old_x - 640) <= NEAR_ALIGNMENT
        x, y = marker.point
        if marker.label != previous.label or y >= NEAR_SIGN_Y or not self.matches_marker(marker, None):
            return False
        if self.last_action in ("A", "D"):
            shift = x - old_x if self.last_action == "A" else old_x - x
            return shift > 5 and abs(y - old_y) < SIGN_VERTICAL_TOLERANCE
        return self.last_action in ("W", "wait") and abs(x - 640) <= NEAR_ALIGNMENT and y < old_y - 5

    def select_threshold(self, bands: tuple[Threshold, ...], marker: Choice | None) -> Threshold | None:
        ahead = [band for band in bands if band.in_foreground and band.aligned]
        if ahead:
            return min(ahead, key=lambda band: abs(band.offset))
        paired = None
        if marker:
            paired = min((band for band in bands if band.matches_sign(marker)),
                         key=lambda band: abs(band.x - marker.point[0]), default=None)
            if paired and self.tracks_same_sign(marker) and (not self.previous or self.tracks_threshold(paired)):
                return paired
        expected = self.expected_x
        if expected is not None:
            bands = tuple(band for band in bands if abs(band.x - expected) <= max(self.tracking_radius, band.width))
            if self.previous:
                tracked = [band for band in bands if self.tracks_threshold(band)]
                if tracked:
                    return min(tracked, key=lambda band: abs(band.x - expected))
        if paired in bands:
            return paired
        nearby = (band for band in bands if band.in_foreground)
        return min(nearby, key=lambda band: abs(band.offset), default=None)

    def confirms_icon_motion(self, pending: Choice, marker: Choice) -> bool:
        if not self.camera_shift or self.last_action not in ("turn", "scan") or pending.label != marker.label:
            return False
        horizontal = pending.point[0] - marker.point[0]
        vertical = abs(pending.point[1] - marker.point[1])
        tolerance = abs(self.camera_shift) * 0.55
        return vertical < SIGN_VERTICAL_TOLERANCE and abs(horizontal - self.camera_shift) <= tolerance

    def settle_on_icon(self, pending: Choice, marker: Choice) -> None:
        self.previous_marker = marker
        self.predict_position(marker.point[0], pending.point[0] - marker.point[0])
        self.aim.last_turn = 0
        self.last_action = "observe"
        self.navigator.wait(0.4)

    def follow(self, marker: Choice | None, target: Threshold | None, icon_only: bool,
               landmarks: Sequence[int]) -> None:
        pending = self.pending_icon
        self.pending_icon = None
        if marker and not self.matches_marker(marker, target):
            marker = None
        if icon_only and marker and not target and not self.tracks_same_sign(marker):
            if pending and self.confirms_icon_motion(pending, marker):
                self.settle_on_icon(pending, marker)
                return
            self.pending_icon = marker
            offset = marker.point[0] - 640
            if not self.last_action and abs(offset) > DISTANT_ALIGNMENT:
                self.turn(offset)
                return
            marker = None
        if self.last_action in ("scan", "reposition") and not marker:
            self.continue_sweep(landmarks)
            return
        self.track_exit(marker, target)

    def track_exit(self, marker: Choice | None, target: Threshold | None) -> None:
        if (target is None) != (self.previous is None):
            self.aim.last_turn = 0
        if target or marker:
            self.swept_width = 0
        self.stalled = self.stalled + 1 if self.lacks_progress(target, marker) else 0
        if marker or target or self.expected_x is None:
            self.previous_marker = marker
        if self.stalled >= 2:
            self.back_away()
        elif self.stalled and self.last_action == "turn":
            self.last_action = "settle"
            self.navigator.wait(0.4)
        elif target is None:
            self.search(marker)
        else:
            self.approach_threshold(target)

    def continue_sweep(self, landmarks: Sequence[int]) -> None:
        offset = min((x - 640 for x in landmarks), key=abs, default=None)
        if self.repositioned or self.swept_width < 3 * 1280 or offset is None or abs(offset) > 120:
            self.scan()
            return
        self.repositioned = True
        self.swept_width = 0
        self.walk("A" if offset <= 0 else "D", 0.65)
        self.last_action = "reposition"

    def matches_marker(self, marker: Choice, target: Threshold | None) -> bool:
        if target:
            return target.matches_sign(marker)
        if self.expected_x is None or abs(marker.point[0] - self.expected_x) <= self.tracking_radius:
            return True
        return bool(self.previous is None and self.previous_marker
                    and self.previous_marker.label in (marker.label, "远处门牌")
                    and abs(marker.point[0] - 640) <= DISTANT_ALIGNMENT)

    def tracks_same_sign(self, marker: Choice) -> bool:
        previous = self.previous_marker
        if not previous or (self.previous and self.previous.near):
            return False
        labels = (previous.label, marker.label)
        same_kind = previous.label == marker.label or ("远处门牌" in labels and "战斗" not in labels)
        expected = self.expected_x if self.expected_x is not None else previous.point[0]
        return (same_kind and abs(expected - marker.point[0]) <= self.tracking_radius + DISTANT_ALIGNMENT
                and abs(previous.point[1] - marker.point[1]) < SIGN_VERTICAL_TOLERANCE)

    def walk(self, key: str, seconds: float) -> None:
        self.last_action = key
        self.tracking_radius = TRACK_RADIUS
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
        if self.last_action not in ("W", "A", "D", "turn", "settle"):
            return False
        old = self.previous
        if target and old:
            if self.last_action == "W":
                return target.y <= old.y + 5 and target.width <= old.width * 1.12
            if self.last_action in ("turn", "settle"):
                return not target.aligned and abs(target.x - old.x) < min(12, abs(old.offset) * 0.1)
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

    def predict_position(self, x: int, shift: int) -> None:
        self.expected_x = (2 * x - shift) // 2
        self.tracking_radius = TRACK_RADIUS + abs(shift) // 2

    def turn(self, offset: int) -> None:
        turn = self.aim.turn_for_offset(offset, 0)
        self.camera_shift = turn * self.aim.pixels_per_unit
        if self.expected_x is not None:
            self.predict_position(self.expected_x, round(self.camera_shift))
        self.last_action = "turn"
        self.navigator.turn_camera(turn)

    def scan(self) -> None:
        if self.swept_width >= 4 * 1280:
            raise TimeoutError("环视后仍未看到旅馆门牌或门口黄光，已停止转向。")
        turn = self.aim.sweep()
        self.camera_shift = turn * self.aim.pixels_per_unit
        self.swept_width += abs(self.camera_shift)
        self.last_action = "scan"
        self.navigator.turn_camera(turn)

    def recover_lost_target(self) -> None:
        if self.last_action == "recheck_icon" and self.expected_x is not None:
            offset = self.expected_x - 640
            if abs(offset) > DISTANT_ALIGNMENT:
                self.turn(offset)
                return
        if self.last_action not in ("wait", "recheck_icon"):
            self.last_action = "recheck_icon" if self.last_action == "observe" else "wait"
            self.navigator.wait(0.6)
            return
        self.back_away()

    def search(self, marker: Choice | None) -> None:
        if self.previous and marker and (not self.previous.near or self.previous.aligned):
            self.previous = None
        if self.previous or (self.expected_x is not None and not marker):
            self.recover_lost_target()
            return
        if self.last_action == "S" and (marker is None or self.blocked_attempts or marker.point[1] < NEAR_SIGN_Y):
            self.change_angle(marker.point[0] - 640 if marker else 0)
        elif marker is None and self.last_action:
            self.scan()
        elif marker is None:
            self.back_away()
        elif abs(marker.point[0] - 640) > (DISTANT_ALIGNMENT if marker.point[1] >= NEAR_SIGN_Y else 300):
            self.expected_x = marker.point[0]
            self.turn(marker.point[0] - 640)
        elif marker.point[1] < NEAR_SIGN_Y and abs(marker.point[0] - 640) > NEAR_ALIGNMENT:
            self.walk("D" if marker.point[0] > 640 else "A", 0.2)
        else:
            self.expected_x = marker.point[0]
            self.walk("W", 0.75 if marker.point[1] < NEAR_SIGN_Y else 0.45)
