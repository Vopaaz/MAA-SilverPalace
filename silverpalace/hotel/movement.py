from dataclasses import dataclass, field

import numpy as np

from ..navigation import GameNavigator
from .checkout import CheckoutApproach
from .doorway import DoorApproach, Threshold, find_thresholds
from .rooms import BATTLES, Choice, Fields, find_door, locate, normalize_door, read_objective


def has_bonus(fields: Fields) -> bool:
    return any("消耗精" in item.label and "换取奖励" in item.label for item in locate(fields, 30, 212, 256, 249))


def has_door_caption(white: np.ndarray, x: int, y: int) -> bool:
    border = white[y - 7:y + 8, x - 7:x + 8].sum()
    caption = white[y + 9:y + 23, x - 15:x + 16].sum()
    surrounding = white[y - 10:y + 9, x - 16:x + 17].sum() - border
    return 15 <= border <= 108 and 10 <= caption <= 118 and surrounding <= 14


def find_caption_row(text: np.ndarray, margin: int) -> int | None:
    center = text.shape[1] // 2
    left = text[:, :center - margin + 1].any(axis=1)
    right = text[:, center + margin:].any(axis=1)
    rows = np.flatnonzero(left & right)
    return int(rows[len(rows) // 2]) if len(rows) >= 3 else None


def find_enclosed_pixels(white: np.ndarray) -> np.ndarray:
    left = np.logical_or.accumulate(white, axis=1)
    right = np.logical_or.accumulate(white[:, ::-1], axis=1)[:, ::-1]
    return left & right


def locate_sign_caption(white: np.ndarray, x: int, y: int) -> int | None:
    if has_door_caption(white, x, y):
        row = find_caption_row(white[y + 9:y + 23, x - 15:x + 16], 5)
        if row is not None:
            return y + 14
    border = white[y - 14:y + 14, x - 14:x + 14].sum()
    if not 24 <= x < white.shape[1] - 24 or not 75 <= border <= 290:
        return None
    surrounding = white[y - 17:y + 14, x - 20:x + 20].sum() - border
    if surrounding >= 14:
        return None
    row = find_caption_row(white[y + 15:y + 38, x - 24:x + 25], 12)
    return y + 15 + row if row is not None else None


def find_blue_caption(white: np.ndarray, blue: np.ndarray, x: int, y: int) -> int | None:
    caption_y = locate_sign_caption(white, x, y)
    if caption_y is None:
        return None
    area = np.s_[y - 14:y + 14, x - 14:x + 14]
    border = white[area]
    ink = blue[area] & ~border
    enclosed = ink & find_enclosed_pixels(border) & find_enclosed_pixels(border.T).T
    return caption_y if enclosed.sum() >= max(8, ink.sum() / 3) else None


def find_battle_icons(white: np.ndarray, red: np.ndarray) -> tuple[Choice, ...]:
    height, width = white.shape
    density = red.reshape(height // 8, 8, width // 8, 8).sum(axis=(1, 3))
    candidates = []
    for row, column in zip(*np.where(density >= 20)):
        x, y = int(column * 8 + 4), int(row * 8 + 4)
        if not 24 <= x < width - 24 or not 20 <= y < height - 45:
            continue
        icon = np.s_[y - 14:y + 14, x - 14:x + 14]
        if not 45 <= red[icon].sum() <= 290 or not 55 <= white[icon].sum() <= 360:
            continue
        caption = white[y + 15:y + 42, x - 20:x + 20].sum()
        if 30 <= caption <= 300 and white[y - 20:y - 14, x - 20:x + 20].sum() < 10:
            candidates.append((density[row, column], x, y))
    return tuple(Choice("战斗", (256 + x, 32 + y + 24)) for _, x, y in sorted(candidates, reverse=True))


def find_distant_door(image: np.ndarray, fields: Fields = (), bands: tuple[Threshold, ...] | None = None) -> Choice | None:
    area = image[32:400, 256:1248, :3].astype(np.int16)
    blue, green, red = area.transpose(2, 0, 1)
    white = area.min(axis=2) > 150
    red_icon = (red - green >= 22) & (red - blue > 15) & (blue >= green - 12) & (red > 85)
    battles = find_battle_icons(white, red_icon)
    blue_icon = (blue - red >= 22) & (blue - green >= 16) & (blue > 85)
    hooks = [c.point for c in locate(fields, 210, 30, 1280, 400) if "钩索" in c.label]
    height, width = white.shape
    density = white.reshape(height // 8, 8, width // 8, 8).sum(axis=(1, 3))
    candidates = []
    for row, column in zip(*np.where(density >= 7)):
        x, y = int(column * 8 + 4), int(row * 8 + 4)
        if not 16 <= x < width - 16 or not 58 <= y < height - 23:
            continue
        if any(abs(x + 256 - hx) < 35 and 15 < y + 32 - hy < 65 for hx, hy in hooks):
            continue
        icon = np.s_[y - 7:y + 8, x - 7:x + 8]
        if red_icon[icon].sum() >= 10 and has_door_caption(white, x, y):
            candidates.append((True, density[row, column], x, y + 14))
        elif blue_icon[icon].sum() >= 10 and (caption_y := find_blue_caption(white, blue_icon, x, y)):
            candidates.append((False, density[row, column], x, caption_y))
    small_icons = tuple(Choice("战斗" if battle else "远处门牌", (256 + x, 32 + y))
                        for battle, _, x, y in sorted(candidates, reverse=True))
    icons = battles + small_icons
    if not icons:
        return None
    if bands is None:
        bands = find_thresholds(image)
    return next((icon for icon in icons if any(band.matches_sign(icon) for band in bands)), icons[0])


def find_target(fields: Fields, seek_bonus: bool, expected_x: int | None = None) -> Choice | None:
    labels = locate(fields, 25, 8, 1250, 510)
    objective = read_objective(fields)
    if seek_bonus:
        return next((c for c in labels if c.label == "住宿激励"), None)
    if "结算本局" in objective:
        return next((c for c in labels if c.label == "退房离店"), None)
    if "扇门" in objective or "房间" in objective:
        return find_door(fields, expected_x)
    if "事件" in objective:
        return next((Choice("随机事件", c.point) for c in map(normalize_door, labels)
                     if c.label in ("随机事件", "随机")
                     and not (c.point[0] < 270 and c.point[1] < 218)), None)
    if "交互" in objective:
        return next((c for c in map(normalize_door, labels) if c.label in BATTLES and c.point[1] > 125), None)
    return None


@dataclass
class HotelMovement:
    navigator: GameNavigator
    turns: int = 0
    previous: Choice | None = None
    estimated_offset: float | None = None
    door: DoorApproach = field(init=False)
    checkout: CheckoutApproach = field(init=False)

    def __post_init__(self) -> None:
        self.door = DoorApproach(self.navigator)
        self.checkout = CheckoutApproach(self.navigator)

    def walk(self, key: str, duration: float, settle: float = 0.95) -> None:
        self.navigator.hold_key(ord(key), duration)
        self.navigator.wait(settle)

    def search(self, seek_bonus: bool, event: bool) -> None:
        previous = self.previous
        self.previous = None
        offset, self.estimated_offset = self.estimated_offset, None
        if event and previous and previous.label == "随机事件":
            if offset is not None:
                self.navigator.turn_camera(-1700 if previous.point[0] < 560 else 1400)
            else:
                self.walk("S", 0.32)
        elif previous and previous.label == "住宿激励" and seek_bonus:
            self.walk("S", 0.46)
        elif previous and offset is not None and previous.point[1] > 160 and not seek_bonus:
            if abs(offset) > 100:
                self.navigator.turn_camera(int(max(-3000, min(3000, offset * 11))))
            else:
                self.navigator.wait(0.35)
        elif previous and previous.point[1] < 160 and not seek_bonus:
            self.walk("W", 0.43 if previous.label == "退房离店" else 0.82, 1.6)
        elif self.turns < 23:
            self.navigator.turn_camera(-3300)
            self.turns += 1
        else:
            raise TimeoutError("环视后仍未找到旅馆目标，已停止移动。")

    def approach_door(self, fields: Fields, target: Choice | None, image: np.ndarray | None) -> None:
        bands = find_thresholds(image) if image is not None else ()
        icon_only = False
        if image is not None and (not target or not self.door.last_action and target.label == "战斗困难"):
            icon = find_distant_door(image, fields, bands)
            if icon and (not target or icon.label == "战斗"):
                target = icon
                icon_only = True
        landmarks = [c.point[0] for c in locate(fields, 210, 30, 1150, 370) if "钩索" in c.label]
        self.door.advance(target, bands, icon_only=icon_only, landmarks=landmarks)

    def approach(self, fields: Fields, seek_bonus: bool, image: np.ndarray | None = None) -> None:
        target = find_target(fields, seek_bonus, self.door.expected_x)
        objective = read_objective(fields)
        if not seek_bonus and ("扇门" in objective or "房间" in objective):
            self.approach_door(fields, target, image)
            return
        if not target:
            if (image is not None and "结算本局" in objective and not self.previous
                    and not find_target(fields, not seek_bonus) and self.checkout.approach(image)):
                self.turns = 0
                return
            self.search(seek_bonus, "事件" in objective)
            return
        self.previous = target
        self.estimated_offset = None
        self.turns = 0
        x, y = target.point
        near = seek_bonus or target.label != "退房离店" and ("交互" in objective or "事件" in objective)
        if target.label == "随机事件" and "事件" in objective:
            self.approach_event(x, y)
            return
        aim = 640 if near else 510 if y < 150 else 565 if y < 200 else 630
        offset = x - aim
        if abs(offset) > 95 and (y < 150 or near and y < 245):
            self.walk("D" if offset > 0 else "A", min(0.45, max(0.17, abs(offset) / 730)))
        elif abs(offset) > 40 and y >= 150:
            turn = max(-2700, min(2700, offset * 10))
            self.estimated_offset = offset - turn * 0.075
            self.navigator.turn_camera(turn)
        elif near or y < 150:
            self.walk("W", 1.25 if y >= 265 else 0.43, 1.25)
        else:
            self.walk("W", 1.35 if y >= 180 else 0.76, 0.65)

    def approach_event(self, x: int, y: int) -> None:
        offset = x - 560
        if y < 145 and abs(offset) > 90:
            self.walk("D" if offset > 0 else "A", min(0.36, abs(offset) / 730), 1.25)
        elif abs(offset) > 70:
            turn = max(-3100, min(3100, offset * 15))
            self.estimated_offset = offset - turn * 0.065
            self.navigator.turn_camera(turn)
        else:
            self.walk("W", 0.58 if y >= 190 else 0.28, 1.4)
