from dataclasses import dataclass, field

import numpy as np

from ..navigation import GameNavigator
from .doorway import DoorApproach
from .rooms import BATTLES, Choice, Fields, find_door, locate, normalize_door, read_objective


def has_bonus(fields: Fields) -> bool:
    return any("消耗精" in item.label and "换取奖励" in item.label for item in locate(fields, 30, 212, 256, 249))


def has_door_caption(white: np.ndarray, x: int, y: int) -> bool:
    border = white[y - 7:y + 8, x - 7:x + 8].sum()
    caption = white[y + 9:y + 23, x - 15:x + 16].sum()
    surrounding = white[y - 10:y + 9, x - 16:x + 17].sum() - border
    return 15 <= border <= 108 and 10 <= caption <= 118 and surrounding <= 14


def find_battle_icon(white: np.ndarray, red: np.ndarray) -> Choice | None:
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
    if not candidates:
        return None
    _, x, y = max(candidates)
    return Choice("战斗", (256 + x, 32 + y + 24))


def find_distant_door(image: np.ndarray, fields: Fields = ()) -> Choice | None:
    area = image[32:400, 256:1248, :3].astype(np.int16)
    blue, green, red = area.transpose(2, 0, 1)
    white = area.min(axis=2) > 150
    red_icon = (red - green >= 22) & (red - blue > 15) & (blue >= green - 12) & (red > 85)
    if battle_icon := find_battle_icon(white, red_icon):
        return battle_icon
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
        if not has_door_caption(white, x, y):
            continue
        icon = np.s_[y - 7:y + 8, x - 7:x + 8]
        battle = red_icon[icon].sum() >= 10
        if battle or blue_icon[icon].sum() >= 10:
            candidates.append((battle, density[row, column], x, y))
    if not candidates:
        return None
    battle, _, x, y = max(candidates)
    return Choice("战斗" if battle else "远处门牌", (256 + x, 32 + y + 14))


def find_target(fields: Fields, seek_bonus: bool) -> Choice | None:
    labels = locate(fields, 25, 8, 1250, 510)
    objective = read_objective(fields)
    if seek_bonus:
        return next((c for c in labels if c.label == "住宿激励"), None)
    if "结算本局" in objective:
        return next((c for c in labels if c.label == "退房离店"), None)
    if "事件" in objective:
        return next((Choice("随机事件", c.point) for c in labels
                     if c.label in ("随机事件", "随机事", "随机", "机事件")
                     and not (c.point[0] < 270 and c.point[1] < 218)), None)
    if "交互" in objective:
        return next((c for c in map(normalize_door, labels) if c.label in BATTLES and c.point[1] > 125), None)
    return find_door(fields)


@dataclass
class HotelMovement:
    navigator: GameNavigator
    turns: int = 0
    previous: Choice | None = None
    estimated_offset: float | None = None
    door: DoorApproach = field(init=False)

    def __post_init__(self) -> None:
        self.door = DoorApproach(self.navigator)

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

    def approach(self, fields: Fields, seek_bonus: bool, image: np.ndarray | None = None) -> None:
        target = find_target(fields, seek_bonus)
        objective = read_objective(fields)
        if not seek_bonus and ("扇门" in objective or "房间" in objective):
            icon_only = False
            if image is not None and (not target or target.label == "战斗困难"):
                icon = find_distant_door(image, fields)
                if not target or icon and icon.label == "战斗":
                    target = icon
                    icon_only = icon is not None
            landmarks = [c.point[0] for c in locate(fields, 210, 30, 1150, 370) if "钩索" in c.label]
            self.door.advance(target, image, icon_only=icon_only, landmarks=landmarks)
            return
        if not target:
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
