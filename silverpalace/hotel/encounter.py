from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..combat import BattleState, Combat, identify_battle
from ..training_pages import read_near
from ..vision import find_text, is_same_button, requires_reward_selection
from .rooms import (
    Fields, can_confirm_card, card_description, card_page, check_notice, choose_card, choose_dialogue,
    Choice, find_progress_action, is_event_dialogue, locate, provides_sustain, read_room,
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
    action = find_progress_action(fields)
    card = card_page(fields) or any(c.label.startswith("获得") for c in locate(fields, 380, 10, 900, 100))
    return bool(card and action and action.label == "关闭提示" and not requires_reward_selection(fields))


def is_reshape(fields: Fields) -> bool:
    return bool(find_text(fields, "催化剂重塑") and find_text(fields, "请选择1个催化剂进行重塑")
                and any(c.label == "重塑" for c in locate(fields, 820, 125, 952, 200)))


@dataclass
class HotelEncounter:
    combat: Combat
    read: Callable[[np.ndarray], Fields]
    attacks: int = 0
    has_sustain: bool = False
    pending_card: str | None = None
    pending_sustain: bool = False

    def act(self, image: np.ndarray, fields: Fields) -> bool:
        check_notice(fields)
        action = find_progress_action(fields)
        if action and action.label == "关闭提示":
            self.attacks = 0
            self.pending_card = None
            return self.advance_prompt(action)
        if state := read_battle(fields):
            self.combat.perform_action(state, self.attacks)
            self.attacks += 1
            self.combat.navigator.wait(0.16)
            return True
        page = card_page(fields)
        if page or is_reshape(fields):
            self.attacks = 0
            if can_confirm(image, fields) and (not page or page == self.pending_card):
                return self.confirm_card(page)
            if page and self.select_card(page):
                return True
            return bool(action and self.advance_prompt(action))
        self.pending_card = None
        if dialogue := choose_dialogue(fields):
            def unchanged(frame: np.ndarray) -> bool:
                fresh = self.read(frame)
                current = choose_dialogue(fresh)
                if not current or not is_same_button(current.point, dialogue.point):
                    return False
                before, after = read_room(fields), read_room(fresh)
                if before and after and before != after:
                    return False
                return current.label == dialogue.label or (is_event_dialogue(fields) and is_event_dialogue(fresh))

            nav = self.combat.navigator
            nav.click_verified(dialogue.point, unchanged)
            nav.wait(1.6)
            return True
        return False

    def advance_prompt(self, action: Choice) -> bool:
        def unchanged(frame: np.ndarray) -> bool:
            fields = self.read(frame)
            check_notice(fields)
            current = find_progress_action(fields)
            return bool(current and current.label == action.label and is_same_button(action.point, current.point))

        nav = self.combat.navigator
        nav.click_verified(action.point, unchanged)
        nav.wait(1.6)
        return True

    def select_card(self, page: str) -> bool:
        nav = self.combat.navigator
        nav.wait(0.75)
        current = self.read(nav.capture())
        choice = choose_card(current, need_sustain=not self.has_sustain)
        if not choice or choice.label != page or is_card_notice(current):
            return False

        def unchanged(frame: np.ndarray) -> bool:
            fresh = self.read(frame)
            return card_page(fresh) == page and not is_card_notice(fresh)

        nav.click_verified(choice.point, unchanged)
        self.pending_card = page
        self.pending_sustain = provides_sustain(card_description(current, choice.point[0]))
        nav.wait(0.8)
        return True

    def confirm_card(self, page: str | None) -> bool:
        def ready(frame: np.ndarray) -> bool:
            current = self.read(frame)
            same_page = card_page(current) == page if page else is_reshape(current)
            return same_page and not is_card_notice(current) and can_confirm(frame, current)

        nav = self.combat.navigator
        nav.click_verified((1143, 658), ready)
        self.has_sustain = self.has_sustain or bool(page and self.pending_sustain)
        self.pending_card = None
        nav.wait(3.8)
        return True
