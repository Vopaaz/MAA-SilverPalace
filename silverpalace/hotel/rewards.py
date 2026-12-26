import re
from dataclasses import dataclass

import numpy as np

from ..navigation import GameNavigator
from ..training_pages import read_near
from ..vision import find_text, requires_reward_selection
from .options import ENERGY_COST, WEEKLY_MAX
from .rooms import Fields, check_notice, locate


def is_weekly_panel(fields: Fields) -> bool:
    return bool(read_near(fields, "每周报酬", 450, 231) and read_near(fields, "功绩进度", 1069, 505)
                and read_near(fields, "500", 391, 274) and read_near(fields, "3000", 889, 274))


def panel_score(fields: Fields) -> int | None:
    if not is_weekly_panel(fields):
        return None
    values = [c.label for c in locate(fields, 1070, 510, 1230, 558)]
    if "/3000" not in values:
        return None
    scores = [int(s) for s in values if re.fullmatch(r"[0-9]{1,4}", s) and int(s) <= WEEKLY_MAX]
    return scores[0] if len(scores) == 1 else None


def has_checkmark(image: np.ndarray, x: int, y: int) -> bool:
    blue, green, red = image[y - 18:y + 18, x - 20:x + 20].astype(np.int16).transpose(2, 0, 1)
    return np.count_nonzero((green > blue + 45) & (green > red + 5) & (green > 100)) >= 135


def pending_weekly(image: np.ndarray, score: int) -> tuple[int, ...] | None:
    available = []
    for index in range(6):
        x = 391 + index * 100
        earned = score >= (index + 1) * 500
        highlighted = image[267:283, x - 40:x + 40].mean() > 100
        if (earned and not highlighted) or (score <= index * 500 and highlighted):
            return None
        if earned and not all(has_checkmark(image, x, y) for y in (334, 412)):
            available.append(x)
    return tuple(available)


def read_offer(fields: Fields) -> int | None:
    check_notice(fields)
    if requires_reward_selection(fields):
        raise RuntimeError("住宿激励需要手动选择。")
    controls = (
        ("住宿激励", 364, 191), ("消耗精力获得住宿激励", 639, 364),
        ("放弃", 411, 505), ("单倍领取", 669, 506), ("双倍领取", 901, 506),
    )
    if not all(read_near(fields, label, x, y, 18) for label, x, y in controls):
        return None
    costs = [
        int(match[1]) for item in sorted(fields, key=lambda f: f.box[0])
        if item.score >= 0.85 and 510 < item.box[0] < 855 and 475 < item.box[1] < 520
        and (match := re.fullmatch(r"[xX×](\d+)", "".join(item.text.split())))
    ]
    amounts = [
        int(match[1]) for item in fields if item.score >= 0.9 and item.box[0] > 1090 and item.box[1] < 65
        and (match := re.fullmatch(r"(\d{1,3})/240\+?", "".join(item.text.split())))
    ]
    if costs == [ENERGY_COST, ENERGY_COST * 2] and len(amounts) == 1:
        return amounts[0]
    return None


@dataclass
class HotelRewards:
    navigator: GameNavigator

    def read(self, image: np.ndarray) -> Fields:
        fields = self.navigator.screen.read(image, (0, 0, 1280, 700))
        check_notice(fields)
        return fields

    def is_received(self, image: np.ndarray) -> bool:
        fields = self.read(image)
        return bool(find_text(fields, "已获得") and find_text(fields, "点击空白区域关闭")
                    and not requires_reward_selection(fields))

    def dismiss(self) -> None:
        nav = self.navigator
        nav.wait_for(lambda f: self.is_received(f) or None, "未确认奖励到账，不重复领取。", 15)
        nav.click_verified((640, 658), self.is_received)
        nav.wait(1.5)

    def weekly_state(self, image: np.ndarray, score: int) -> tuple[int, ...] | None:
        fields = self.read(image)
        if is_weekly_panel(fields) and panel_score(fields) in (None, score) and not requires_reward_selection(fields):
            return pending_weekly(image, score)
        return None

    def collect_weekly(self, score: int) -> bool:
        nav = self.navigator
        pending = nav.wait_for(lambda f: self.weekly_state(f, score), "每周报酬与周功绩不符。")
        if pending:
            nav.click_verified((pending[0], 331), lambda f: self.weekly_state(f, score) == pending)
            self.dismiss()
        nav.wait_for(lambda f: self.weekly_state(f, score) == () or None, "未确认每周报酬都已领取。")
        nav.press_escape()
        nav.wait(1.5)
        return bool(pending)

    def claim(self, remaining: int) -> int:
        if remaining < 1:
            raise RuntimeError("已达到住宿激励领取上限。")
        nav = self.navigator
        energy = nav.wait_for(lambda f: read_offer(self.read(f)), "未核对到住宿激励及精力消耗。")
        shares = min(remaining, energy // ENERGY_COST, 2)
        if not shares:
            raise RuntimeError("当前精力不足，不补充精力。")
        point = (669, 506) if shares == 1 else (901, 506)
        nav.click_verified(point, lambda f: read_offer(self.read(f)) == energy)
        self.dismiss()
        return shares
