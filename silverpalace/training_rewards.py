import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from maa.define import OCRResult

from .navigation import GameNavigator
from .reward_navigation import RewardSearch
from .training_route import INTERACTION_REGION, check_training_prompt, find_button, has_interaction, read_words
from .vision import Point, find_text, has_keyed_prompt, is_same_button, read_resource_balance


def read_price(fields: list[OCRResult]) -> int | None:
    amounts = []
    for item in fields:
        if item.score < 0.9:
            continue
        word = "".join(item.text.split())
        if match := re.fullmatch(r"(?:消耗|消耗精力|所需精力|精力消耗)[:：]?(\d+)", word):
            amounts.append(int(match[1]))
        if word.rstrip(":：") in ("消耗", "消耗精力", "所需精力", "精力消耗"):
            x, y, width, height = item.box
            amounts.extend(
                int(other.text) for other in fields if other.score >= 0.9 and other.text.isdecimal()
                and 0 <= other.box[0] - x - width <= 155
                and abs(other.box[1] + other.box[3] // 2 - y - height // 2) <= 14
            )
    return amounts[0] if len(amounts) == 1 else None


def is_claim_dialog(fields: list[OCRResult]) -> bool:
    check_training_prompt(fields)
    return bool(find_text(fields, "领取奖励") and find_text(fields, "放弃奖励"))


def selected_row(image: np.ndarray, y: int) -> bool:
    blue, green, red = np.moveaxis(image[y - 11:y + 11, 865:887].astype(np.int16), 2, 0)
    gold = (red > 178) & (green > 145) & (blue < 180) & (red > blue + 35)
    return np.count_nonzero(gold) >= 75 and np.count_nonzero(gold[8:14, 8:14]) >= 10


def read_claim_row(fields: list[OCRResult], multiplier: int, cost: int) -> int | None:
    if not is_claim_dialog(fields) or (multiplier, cost) not in ((1, 30), (2, 60), (1, 60)):
        return None
    caption = f"消耗X{cost}获取" + ("2倍" if multiplier == 2 else "") + "奖励"
    rows = [
        item.box[1] + item.box[3] // 2 for item in fields
        if item.score >= 0.9 and 450 <= item.box[0] <= 490
        and "".join(item.text.split()).upper().replace("×", "X") == caption
    ]
    if len(rows) == 1 and abs(rows[0] - (318 if multiplier == 1 else 408)) <= 6:
        return 318 if multiplier == 1 else 408
    return None


def find_claim(image: np.ndarray, fields: list[OCRResult], multiplier: int, cost: int) -> Point | None:
    row = read_claim_row(fields, multiplier, cost)
    if not row or not selected_row(image, row) or selected_row(image, 408 if row == 318 else 318):
        return None
    header = (item for item in fields if item.box[1] < 60 and item.box[0] > 1060)
    balance = read_resource_balance(header, 240)
    if balance is None or balance < cost:
        return None
    button = find_button(fields, ("领取奖励",), left=640, top=470)
    if button and abs(button[0] - 755) < 25 and abs(button[1] - 509) < 15:
        return button
    return None


def find_exit(fields: list[OCRResult]) -> Point | None:
    check_training_prompt(fields)
    button = find_text(fields, "退出历练")
    if not button or abs(button[0] - 470) > 25 or abs(button[1] - 659) > 15:
        return None
    result = find_text(fields, "获得")
    repeat = find_text(fields, "再来一次")
    if result and repeat and is_same_button((810, 658), repeat) and abs(result[0] - 640) <= 24:
        return button
    if any(label in read_words(fields) for label in ("历练完成", "历练成功", "挑战成功")):
        return button
    return None


@dataclass
class TrainingRewards:
    navigator: GameNavigator
    report: Callable[[str], None]

    def read(self, image: np.ndarray) -> list[OCRResult]:
        fields = self.navigator.screen.read(image, (0, 0, 1280, 720))
        check_training_prompt(fields)
        return fields

    def identify(self, image: np.ndarray) -> str | None:
        fields = self.read(image)
        if is_claim_dialog(fields):
            return "dialog"
        labels = ("领取奖励", "领取历练奖励")
        if has_interaction(fields, labels):
            return "prompt"
        prompt = self.navigator.screen.read(image, INTERACTION_REGION)
        if has_interaction(prompt, labels) or has_keyed_prompt(self.navigator.screen, image, prompt, labels):
            return "prompt"
        return None

    def open(self) -> None:
        nav = self.navigator
        page = RewardSearch(nav, self.report).search(self.identify)
        if page == "prompt":
            nav.wait(0.3)
            if self.identify(nav.capture()) != "prompt":
                raise RuntimeError("领奖提示已改变。")
            nav.press_key(ord("F"), "F")
        nav.wait_for(lambda image: is_claim_dialog(self.read(image)) or None, "未确认历练领奖窗口。")

    def claim(self, multiplier: int, cost: int) -> None:
        self.open()
        nav = self.navigator
        nav.wait(0.8)

        def read_row(image: np.ndarray) -> int | None:
            return read_claim_row(self.read(image), multiplier, cost)

        def selected(image: np.ndarray) -> Point | None:
            return find_claim(image, self.read(image), multiplier, cost)

        row = nav.wait_for(read_row, "无法核对历练奖励份数及对应精力，未领取。")
        if not selected_row(nav.capture(), row):
            nav.click_verified((560, row), lambda image: read_row(image) == row)
            nav.wait(0.6)
        button = nav.wait_for(selected, "未确认精力消耗或领奖按钮。")
        self.report(f"领取 {multiplier} 份奖励，消耗 {cost} 精力")
        nav.click_verified(button, lambda image: is_same_button(button, selected(image)))
        nav.wait(3)
        self.leave()

    def leave(self) -> None:
        nav = self.navigator
        leave = nav.wait_for(lambda image: find_exit(self.read(image)), "未确认历练结算，未重复领取。", timeout=20)
        nav.click_verified(leave, lambda image: is_same_button(leave, find_exit(self.read(image))))
        nav.wait_for(lambda image: nav.screen.in_world(image) or None, "退出历练后未返回主世界。", timeout=60)
        nav.wait_for_world()
