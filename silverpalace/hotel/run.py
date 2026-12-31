import re
from dataclasses import dataclass

import numpy as np

from ..combat import Combat
from ..connection import monotonic
from ..navigation import ClickTargetChanged
from ..training_pages import read_near
from ..vision import Screen
from .encounter import HotelEncounter, is_card_notice
from .movement import HotelMovement, has_bonus
from .options import WINGS
from .rewards import HotelRewards
from .rooms import (
    Fields, choose_card, find_interaction, find_progress_action, has_card_layout, is_defeat, is_event_dialogue,
    is_room_counter, locate, read_objective, read_room, read_tier_number,
)


def is_checkout(fields: Fields) -> bool:
    return bool((read_near(fields, "退房离店", 639, 37, 20) or read_near(fields, "住宿中止", 639, 37, 20))
                and read_near(fields, "退出", 528, 658, 20)
                and read_near(fields, "重新挑战", 750, 657, 20))


def is_partial_settlement(fields: Fields) -> bool:
    if any("精力" in item.text or "消耗" in item.text for item in fields):
        return False
    return bool(read_near(fields, "客房寻珍", 364, 193)
                and read_near(fields, "当前进度可获得以上奖励，是否结算？", 636, 386)
                and read_near(fields, "取消", 525, 508)
                and read_near(fields, "确认", 753, 508)
                and any(c.label.isdecimal() for c in locate(fields, 436, 326, 828, 361)))


def can_move(fields: Fields) -> bool:
    words = "".join(c.text for c in fields if c.score >= 0.65)
    if has_room_objective(fields):
        return True
    tier = "".join(c.label for c in sorted(locate(fields, 30, 152, 244, 182), key=lambda c: c.point))
    hud = "进度" in words or read_room(fields) is not None or "层级难度" in tier
    running = any(c.label.startswith("奔跑") for c in locate(fields, 1120, 500, 1270, 695))
    return hud and (running or any(term in words for term in ("跳跃", "冲刺", "缓行", "恢复生命值")))


def has_room_progress(fields: Fields) -> bool:
    return bool(read_room(fields) and read_near(fields, "进度", 50, 87, 20))


def read_battle_countdown(fields: Fields) -> int | None:
    for item in locate(fields, 550, 65, 730, 150):
        if match := re.search(r"(?<!\d)(\d{1,2})[:：]([0-5]\d)(?:[.,]\d+)?$", item.label):
            return int(match[1]) * 60 + int(match[2])
    return None


def has_room_objective(fields: Fields) -> bool:
    objective = read_objective(fields)
    return has_room_progress(fields) and any(
        term in objective for term in ("扇门", "房间", "开启战斗", "随机事件", "结算本局")
    )


def read_room_hud(screen: Screen, image: np.ndarray, fields: Fields) -> Fields:
    if has_room_objective(fields) or not (has_room_progress(fields) or can_move(fields)):
        return fields
    if not read_near(fields, "进度", 50, 87, 20):
        fields = [*fields, *screen.read(image, (28, 70, 49, 27), line=True)]
    if not read_room(fields):
        counter = screen.read(image, (26, 96, 54, 25), line=True)
        if read_room(counter):
            fields = [item for item in fields if not is_room_counter(item)] + counter
    if has_room_objective(fields):
        return fields
    return [*fields, *screen.read(image, (45, 194, 205, 19), line=True)]


def tier_center_x(wing: str) -> int:
    name_length = len(wing) if wing != "auto" else max(map(len, WINGS))
    return 168 + (name_length - 4) * 14


def count_tier_strokes(image: np.ndarray, wing: str) -> int | None:
    center = tier_center_x(wing)
    blue, green, red = image[165:177, center - 9:center + 10, :3].astype(np.int16).transpose(2, 0, 1)
    gold = (green >= 120) & (red >= 130) & (green - blue >= 15) & (red - blue >= 21)
    coverage = gold.sum(axis=0)
    strokes = np.flatnonzero(coverage >= 9)
    if not strokes.size or coverage[coverage < 9].sum() > 8:
        return None
    groups = np.split(strokes, np.flatnonzero(np.diff(strokes) > 1) + 1)
    if len(groups) > 3 or any(len(group) > 3 for group in groups):
        return None
    centers = [group.mean() for group in groups]
    if abs((centers[0] + centers[-1]) / 2 - 9) > 1.5:
        return None
    return len(groups) if all(3 <= right - left <= 6.5 for left, right in zip(centers, centers[1:])) else None


def matches_active_room(fields: Fields, wing: str, difficulty: str, image: np.ndarray | None = None) -> bool:
    if is_event_dialogue(fields) or is_card_notice(fields) or is_defeat(fields) or is_checkout(fields):
        return True
    if has_card_layout(fields) and choose_card(fields):
        return True
    if wing == "auto":
        return any(matches_active_room(fields, name, difficulty, image) for name in WINGS)
    if not has_room_objective(fields):
        return False
    prefix = wing + "层级难度"
    for item in locate(fields, 30, 152, 244, 182):
        if item.label.startswith(prefix):
            if not difficulty.isdecimal():
                return True
            strokes = count_tier_strokes(image, wing) if image is not None else None
            tier = strokes or read_tier_number(item.label[len(prefix):])
            if tier is not None:
                return tier == int(difficulty)
    return False


@dataclass
class HotelRun:
    combat: Combat
    remaining: int

    def __post_init__(self) -> None:
        self.navigator = self.combat.navigator
        self.rewards = HotelRewards(self.navigator)
        self.encounter = HotelEncounter(self.combat, self.rewards.read)
        self.movement = HotelMovement(self.navigator)
        self.current_room = 0
        self.pending_room: tuple[int, int] | None = None
        self.claimed = False
        self.defeated = False
        self.last_progress = monotonic()
        self.battle_seconds: int | None = None

    def observe_room(self, fields: Fields) -> bool:
        room = read_room(fields)
        previous = self.pending_room
        self.pending_room = None
        if not room or room[0] == self.current_room:
            return True
        if self.current_room and room[0] != self.current_room + 1 and room != previous:
            self.pending_room = room
            return False
        self.current_room = room[0]
        self.claimed = False
        self.movement = HotelMovement(self.navigator)
        self.last_progress = monotonic()
        self.battle_seconds = None
        self.combat.report(f"希尔伯特旅馆第 {room[0]}/{room[1]} 间")
        return True

    def observe_battle_progress(self, fields: Fields) -> None:
        seconds = read_battle_countdown(fields)
        if seconds is None:
            return
        if self.movement.door.started is not None:
            self.movement = HotelMovement(self.navigator)
            self.battle_seconds = None
        if self.battle_seconds is not None and seconds >= self.battle_seconds:
            return
        if self.battle_seconds is not None:
            self.last_progress = monotonic()
        self.battle_seconds = seconds

    def interact(self, label: str) -> None:
        nav = self.navigator
        nav.wait(0.45)
        current = self.rewards.read(nav.capture())
        if not can_move(current) or find_interaction(current) != label:
            return
        if label == "领取奖励" and not has_bonus(current):
            return
        nav.press_key(ord("F"), "F")
        nav.wait(2.6)
        self.movement = HotelMovement(nav)
        if label == "领取奖励":
            used = self.rewards.claim(self.remaining)
            self.remaining -= used
            self.claimed = True
            self.combat.report(f"已领取 {used} 份住宿激励，本次还可领取 {self.remaining} 份")

    def navigate(self, fields: Fields, image: np.ndarray | None = None) -> bool:
        if image is not None:
            fields = read_room_hud(self.navigator.screen, image, fields)
        if not can_move(fields):
            return False
        if not self.observe_room(fields):
            self.navigator.wait(0.3)
            return True
        seek_bonus = self.remaining > 0 and not self.claimed and has_bonus(fields)
        interaction = find_interaction(fields)
        if interaction == "退房离店" and not seek_bonus and "结算本局" in read_objective(fields):
            self.interact(interaction)
            return True
        if interaction in ("开启战斗", "开启事件") or (interaction == "领取奖励" and seek_bonus):
            self.interact(interaction)
            return True
        objective = read_objective(fields)
        if not seek_bonus and not any(word in objective for word in ("扇门", "房间", "交互", "随机事件", "结算本局")):
            return False
        try:
            self.movement.approach(fields, seek_bonus, image)
        except TimeoutError:
            if self.movement.door.trace:
                self.movement.door.save_failure(self.current_room)
            raise
        return True

    def settle_defeat(self) -> None:
        nav = self.navigator
        self.defeated = True
        self.combat.report("旅馆战斗失败，终止并结算本局，不重新挑战")
        nav.click_verified((470, 657), lambda f: is_defeat(self.rewards.read(f)))

        def destination(frame: np.ndarray) -> str | None:
            fields = self.rewards.read(frame)
            if is_partial_settlement(fields):
                return "confirm"
            return "checkout" if is_checkout(fields) else None

        if nav.wait_for(destination, "战斗失败后未识别到结算页面。", 15) == "confirm":
            self.combat.report("按当前进度结算本局，不重新挑战")
            nav.click_verified((753, 508), lambda f: is_partial_settlement(self.rewards.read(f)))
            nav.wait_for(lambda f: is_checkout(self.rewards.read(f)) or None, "未确认退房结果，不重复确认。", 15)

    def advance_room(self, image: np.ndarray, fields: Fields, idle_seconds: float) -> bool:
        try:
            if self.encounter.act(image, fields):
                if has_room_progress(fields):
                    self.observe_room(fields)
                self.observe_battle_progress(fields)
                return True
            if idle_seconds > 1 and not can_move(fields) and (action := find_progress_action(fields)):
                return self.encounter.advance_prompt(action)
        except ClickTargetChanged:
            return False
        return self.navigate(fields, image)

    def play(self) -> int:
        last_known = monotonic()
        while monotonic() - self.last_progress < 600:
            image = self.navigator.capture()
            fields = self.rewards.read(image)
            if not self.defeated and is_defeat(fields):
                self.settle_defeat()
                continue
            if is_checkout(fields):
                self.defeated = self.defeated or bool(read_near(fields, "住宿中止", 639, 37, 20))
                self.navigator.click_verified((528, 658), lambda f: is_checkout(self.rewards.read(f)))
                self.navigator.wait(3)
                return self.remaining
            if self.defeated or is_partial_settlement(fields):
                raise RuntimeError("未确认入住状态，停止结算。")
            if self.advance_room(image, fields, monotonic() - last_known):
                last_known = monotonic()
            elif monotonic() - last_known > 35:
                raise TimeoutError("旅馆画面未识别，请检查当前入住进度。")
            else:
                self.navigator.wait(0.6)
        raise TimeoutError("旅馆单间长时间没有进展，已停止本轮操作。")
