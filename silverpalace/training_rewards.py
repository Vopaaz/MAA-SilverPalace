import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from maa.define import OCRResult

from .navigation import ClickTargetChanged, GameNavigator
from .reward_navigation import RewardSearch
from .training_route import INTERACTION_REGION, check_training_prompt, find_button, has_interaction, read_words
from .vision import Point, find_text, has_keyed_prompt, is_same_button, read_resource_balance


def read_price(fields: list[OCRResult]) -> int | None:
    amounts = []
    for item in fields:
        if item.score < 0.9:
            continue
        word = "".join(item.text.split())
        if match := re.fullmatch(r"(?:消耗|消耗精力|所需精力|精力消耗)(?:[:：][.·]?)?(\d+)", word):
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


def read_claim_energy(fields: list[OCRResult]) -> int | None:
    header = (item for item in fields if item.box[1] < 60 and item.box[0] > 1060)
    return read_resource_balance(header, 240)


@dataclass(frozen=True)
class ClaimSelection:
    button: Point
    energy: int

    def matches(self, other: "ClaimSelection | None") -> bool:
        return other is not None and other.energy == self.energy and is_same_button(self.button, other.button)


def find_claim(image: np.ndarray, fields: list[OCRResult], multiplier: int, cost: int) -> ClaimSelection | None:
    row = read_claim_row(fields, multiplier, cost)
    if not row or not selected_row(image, row) or selected_row(image, 408 if row == 318 else 318):
        return None
    balance = read_claim_energy(fields)
    if balance is None or balance < cost:
        return None
    button = find_button(fields, ("领取奖励",), left=640, top=470)
    if button and abs(button[0] - 755) < 25 and abs(button[1] - 509) < 15:
        return ClaimSelection(button, balance)
    return None


def find_result_confirmation(fields: list[OCRResult]) -> Point | None:
    confirm = find_text(fields, "确认")
    if not is_same_button((640, 658), confirm) or not is_same_button((640, 189), find_text(fields, "获得")):
        return None
    if any(find_text(fields, label) for label in ("取消", "放弃奖励", "再来一次", "退出历练")):
        return None
    title = any(
        re.fullmatch(r"历练成.|历练完成|挑战成功", word)
        and is_same_button((640, 158), find_text(fields, word))
        for word in read_words(fields)
    )
    rewards = any(
        item.score >= 0.9 and item.text.isdecimal() and 350 <= item.box[0] <= 930 and 430 <= item.box[1] <= 460
        for item in fields
    )
    return confirm if title and rewards else None


def find_exit(fields: list[OCRResult]) -> Point | None:
    check_training_prompt(fields)
    button = find_text(fields, "退出历练")
    if not button:
        return find_result_confirmation(fields)
    if abs(button[0] - 470) > 25 or abs(button[1] - 659) > 15:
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

    def claim(self, multiplier: int, cost: int) -> int:
        self.open()
        energy = self.submit_claim(multiplier, cost)
        self.report(f"已点击领取 {multiplier} 份奖励，领取前精力 {energy}，预计消耗 {cost} 精力")
        self.navigator.wait(3)
        self.leave()
        return energy

    def read_dialog(self, image: np.ndarray) -> list[OCRResult]:
        fields = self.read(image)
        if not is_claim_dialog(fields) or read_claim_energy(fields) is not None:
            return fields
        digits = self.navigator.screen.read(image, (1159, 29, 64, 24), line=True)
        return [*fields, *digits]

    def submit_claim(self, multiplier: int, cost: int) -> int:
        nav = self.navigator
        nav.wait(0.8)

        def read_row(image: np.ndarray) -> int | None:
            return read_claim_row(self.read(image), multiplier, cost)

        def selected(image: np.ndarray) -> ClaimSelection | None:
            return find_claim(image, self.read_dialog(image), multiplier, cost)

        row = nav.wait_for(read_row, "无法核对历练奖励份数及对应精力，未领取。")
        if not selected_row(nav.capture(), row):
            nav.click_verified((560, row), lambda image: read_row(image) == row)
            nav.wait(0.6)
        selection = nav.wait_for(selected, "未确认精力消耗或领奖按钮。")
        try:
            nav.click_verified(selection.button, lambda image: selection.matches(selected(image)))
        except ClickTargetChanged:
            self.report("尚未点击领奖，正在重新核对奖励份数与精力")
            updated = nav.wait_for(selected, "领奖信息已变化，未领取。", 3)
            if not is_same_button(selection.button, updated.button):
                raise
            nav.click_verified(updated.button, lambda image: updated.matches(selected(image)))
            return updated.energy
        return selection.energy

    def leave(self) -> None:
        nav = self.navigator
        leave = nav.wait_for(lambda image: find_exit(self.read(image)), "未确认历练结算，未重复领取。", timeout=20)
        nav.click_verified(leave, lambda image: is_same_button(leave, find_exit(self.read(image))))
