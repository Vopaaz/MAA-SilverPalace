from dataclasses import dataclass

import numpy as np

from ..navigation import GameNavigator
from .rooms import BATTLES, Choice, Fields, find_door, locate, normalize_door, read_objective


def has_bonus(fields: Fields) -> bool:
    return any("消耗精" in item.label and "换取奖励" in item.label for item in locate(fields, 30, 212, 256, 249))


def find_door_glow(image: np.ndarray) -> int | None:
    region = image[308:624:2, 200:1080:2, :3].astype(np.int16)
    blue, green, red = region.transpose(2, 0, 1)
    gold = ((red > 203) & (green > 155) & (blue > 68) & (blue < 193)
            & (red - green > 15) & (red - green < 69) & (green - blue > 25) & (green - blue < 101))
    rows, columns = np.where(gold)
    visible = (rows < 86) | (columns > 45)
    x, y = columns[visible], rows[visible]
    if len(x) < 210:
        return None
    left, right = np.percentile(x, (5, 95))
    top, bottom = np.percentile(y, (5, 95))
    if not 22 <= right - left <= 155 or not 7 <= bottom - top <= 74 or right - left < bottom - top:
        return None
    return int(200 + 2 * np.median(x))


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
    aligning: bool = False
    corrections: int = 0
    relocations: int = 0
    estimated_offset: float | None = None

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
            self.walk("W", 0.95)
        elif previous and previous.point[1] < 160 and not seek_bonus:
            self.walk("W", 0.82, 1.6)
        elif self.turns < 23:
            self.navigator.turn_camera(-3300)
            self.turns += 1
        else:
            raise TimeoutError("环视后仍未找到旅馆目标，已停止移动。")

    def pass_threshold(self, x: int) -> None:
        self.previous = None
        self.estimated_offset = None
        self.corrections += 1
        offset = x - 440
        if self.corrections % 5 == 0:
            self.walk("S", 0.72)
            self.aligning = False
        elif self.aligning or abs(offset) < 42:
            self.walk("W", 0.85, 1.6)
            self.aligning = False
        else:
            self.walk("D" if offset > 0 else "A", min(0.36, max(0.18, abs(offset) / 780)))
            self.aligning = True

    def reposition(self, fields: Fields) -> bool:
        if self.relocations >= 2 or self.turns < 12:
            return False
        anchors = locate(fields, 340, 45, 940, 400)
        if self.turns < 23 and not any(c.label.endswith("钩索") for c in anchors):
            return False
        self.walk("W", 1.35)
        self.turns = 0
        self.relocations += 1
        return True

    def approach(self, fields: Fields, seek_bonus: bool, image: np.ndarray | None = None) -> None:
        target = find_target(fields, seek_bonus)
        objective = read_objective(fields)
        if not target:
            if not seek_bonus and image is not None and ("扇门" in objective or "房间" in objective):
                x = find_door_glow(image)
                if x is not None:
                    self.pass_threshold(x)
                    return
                if self.aligning:
                    self.aligning = False
                    self.walk("W", 0.85, 1.6)
                    return
                if self.reposition(fields):
                    return
            self.search(seek_bonus, "事件" in objective)
            return
        self.previous = target
        self.estimated_offset = None
        self.aligning = False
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
        elif near:
            self.walk("W", 1.25 if y >= 265 else 0.43, 1.25)
        else:
            self.walk("W", 1.35 if y >= 180 else 0.76 if y >= 150 else 1.5, 1.6 if y < 150 else 0.65)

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
