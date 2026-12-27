from dataclasses import dataclass
from time import monotonic
from unicodedata import normalize

import numpy as np

from ..combat import Combat
from ..training_pages import read_near
from .encounter import HotelEncounter, is_card_notice
from .movement import HotelMovement, has_bonus
from .rewards import HotelRewards
from .rooms import Fields, find_interaction, is_defeat, is_event_dialogue, locate, read_objective, read_room


def is_checkout(fields: Fields) -> bool:
    return bool((read_near(fields, "退房离店", 639, 37, 20) or read_near(fields, "住宿中止", 639, 37, 20))
                and read_near(fields, "每周报酬", 312, 454, 20)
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
    hud = "进度" in words or read_room(fields) is not None or "层级难度" in words
    running = any(c.label.startswith("奔跑") for c in locate(fields, 1120, 500, 1270, 695))
    return hud and (running or any(term in words for term in ("跳跃", "冲刺", "缓行", "恢复生命值")))


def has_room_objective(fields: Fields) -> bool:
    if not read_room(fields) or not read_near(fields, "进度", 50, 87, 20):
        return False
    objective = read_objective(fields)
    return any(term in objective for term in ("扇门", "下一房间", "开启战斗", "随机事件", "结算本局"))


def matches_active_room(fields: Fields, wing: str, difficulty: str) -> bool:
    if is_event_dialogue(fields) or is_card_notice(fields) or is_defeat(fields) or is_checkout(fields):
        return True
    if not has_room_objective(fields):
        return False
    prefix = wing + "层级难度"
    for item in locate(fields, 30, 152, 244, 182):
        if item.label.startswith(prefix):
            if not difficulty.isdecimal():
                return True
            expected = ("I", "II", "III", "IV", "V", "VI")[int(difficulty) - 1]
            return normalize("NFKC", item.label[len(prefix):]) == expected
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
        self.claimed = False
        self.defeated = False
        self.room_started = monotonic()

    def observe_room(self, fields: Fields) -> None:
        room = read_room(fields)
        if room and room[0] > self.current_room:
            self.current_room = room[0]
            self.claimed = False
            self.movement = HotelMovement(self.navigator)
            self.room_started = monotonic()
            self.combat.report(f"希尔伯特旅馆第 {room[0]}/{room[1]} 间")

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
        if not can_move(fields):
            return False
        self.observe_room(fields)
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
        self.movement.approach(fields, seek_bonus, image)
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

    def play(self) -> int:
        last_known = monotonic()
        while monotonic() - self.room_started < 600:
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
            if self.encounter.act(image, fields) or self.navigate(fields, image):
                last_known = monotonic()
            elif monotonic() - last_known > 35:
                raise TimeoutError("旅馆画面未识别，请检查当前入住进度。")
            else:
                self.navigator.wait(0.6)
        raise TimeoutError("旅馆单间长时间没有进展，已停止本轮操作。")
