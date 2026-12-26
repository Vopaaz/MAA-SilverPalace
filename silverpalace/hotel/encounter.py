from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..combat import BattleState, Combat, identify_battle
from ..training_pages import read_near
from ..vision import find_text, is_same_button, requires_reward_selection
from .rooms import (
    Fields, can_confirm_card, card_description, card_page, check_notice, choose_card, choose_dialogue,
    locate, provides_sustain,
)


def read_battle(fields: Fields) -> BattleState | None:
    words = "".join("".join(z.text.split()) for z in fields if z.score >= 0.6)
    if "简化模式" not in words or not any(term in words for term in ("锁定", "闪避", "化解")):
        return None
    if any(term in words for term in ("选择", "领取", "继续", "商店", "购买", "精力", "退出", "战斗胜利")):
        return None
    state = identify_battle(list(fields))
    if state == BattleState.WON:
        return None
    return state or BattleState.ATTACK


def can_confirm(image: np.ndarray, fields: Fields) -> bool:
    return can_confirm_card(fields) and image[644:673, 1090:1205].mean() > 130


def is_card_notice(fields: Fields) -> bool:
    return bool(read_near(fields, "获得礼宾卡", 641, 38)
                and read_near(fields, "点击空白处关闭", 639, 591)
                and locate(fields, 550, 270, 731, 301)
                and not requires_reward_selection(fields)
                and not can_confirm_card(fields))


def is_reshape(fields: Fields) -> bool:
    return bool(find_text(fields, "催化剂重塑") and find_text(fields, "请选择1个催化剂进行重塑")
                and any(c.label == "重塑" for c in locate(fields, 820, 125, 952, 200)))


@dataclass
class HotelEncounter:
    combat: Combat
    read: Callable[[np.ndarray], Fields]
    attacks: int = 0
    has_sustain: bool = False

    def act(self, image: np.ndarray, fields: Fields) -> bool:
        check_notice(fields)
        if is_card_notice(fields):
            self.attacks = 0
            nav = self.combat.navigator
            nav.click_verified((639, 591), lambda f: is_card_notice(self.read(f)))
            nav.wait(1.6)
            return True
        if state := read_battle(fields):
            self.combat.perform_action(state, self.attacks)
            self.attacks += 1
            self.combat.navigator.wait(0.16)
            return True
        if card_page(fields) or is_reshape(fields):
            self.attacks = 0
            self.select_card(image, fields)
            return True
        if dialogue := choose_dialogue(fields):
            def unchanged(frame: np.ndarray) -> bool:
                current = choose_dialogue(self.read(frame))
                return bool(current and current.label == dialogue.label and is_same_button(current.point, dialogue.point))

            nav = self.combat.navigator
            nav.click_verified(dialogue.point, unchanged)
            nav.wait(1.6)
            return True
        return False

    def select_card(self, image: np.ndarray, fields: Fields) -> None:
        nav = self.combat.navigator
        page = card_page(fields)
        sustain = False
        if page:
            nav.wait(0.75)
            current = self.read(nav.capture())
            choice = choose_card(current, need_sustain=not self.has_sustain)
            if not choice or choice.label != page:
                return
            sustain = provides_sustain(card_description(current, choice.point[0]))
            nav.click_verified(choice.point, lambda f: card_page(self.read(f)) == page)
            nav.wait(0.8)
        elif not can_confirm(image, fields):
            return

        def ready(frame: np.ndarray) -> bool:
            current = self.read(frame)
            same_page = card_page(current) == page if page else is_reshape(current)
            return same_page and can_confirm(frame, current)

        nav.wait_for(lambda f: ready(f) or None, "旅馆卡片未选中，不点击确认。", 4)
        nav.click_verified((1143, 658), ready)
        self.has_sustain = self.has_sustain or sustain
        nav.wait(3.8)
