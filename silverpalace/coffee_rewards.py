import re
from collections.abc import Callable
from dataclasses import dataclass
from random import uniform

import numpy as np
from maa.define import OCRResult

from .navigation import GameNavigator
from .vision import find_text, requires_reward_selection


POINTS_PER_SHARE = 2
MAX_SHARES = 50


def read_balance(fields: list[OCRResult]) -> int | None:
    values = [
        int(match[1]) for item in fields if item.score >= 0.9 and item.box[0] > 1020 and item.box[1] < 60
        and (match := re.fullmatch(r"(\d{1,3})/300\+?", "".join(item.text.split())))
    ]
    return values[0] if len(values) == 1 and values[0] <= 300 else None


def verify_result(fields: list[OCRResult]) -> None:
    forbidden = ("补充", "兑换", "恢复", "反应釜", "购买", "支付", "行程计划表", "不足", "破幕", "确定", "取消")
    if requires_reward_selection(fields) or any(
        word in item.text for item in fields if item.score >= 0.55 for word in forbidden
    ):
        raise RuntimeError("营业结算出现额外确认或补充资源提示，已停止操作。")


@dataclass(frozen=True)
class CoffeeClaim:
    shares: int
    total: int
    balance: int

    @property
    def cost(self) -> int:
        return self.shares * POINTS_PER_SHARE


def read_claim(fields: list[OCRResult]) -> CoffeeClaim | None:
    verify_result(fields)
    if not all(find_text(fields, label) for label in ("营业完成", "获得道具", "跳过并退出", "重新挑战")):
        return None
    button = find_text(fields, "领取奖励")
    if not button or abs(button[0] - 865) > 20 or abs(button[1] - 658) > 15:
        return None
    balance = read_balance(fields)
    counts = [
        (int(match[1]), int(match[2])) for item in fields if item.score >= 0.85
        and 540 < item.box[0] < 660 and 370 < item.box[1] < 420
        and (match := re.fullmatch(r"(\d{1,2})/(\d{1,2})", "".join(item.text.split())))
    ]
    costs = [
        int(match[1]) for item in fields if item.score >= 0.85
        and 760 < item.box[0] < 900 and 590 < item.box[1] < 645
        and (match := re.fullmatch(r"消耗[:：]?(\d{1,3})", "".join(item.text.split())))
    ]
    if balance is None or len(counts) != 1 or len(costs) != 1:
        return None
    shares, total = counts[0]
    if not 1 <= shares <= total <= MAX_SHARES or costs[0] != shares * POINTS_PER_SHARE:
        return None
    return CoffeeClaim(shares, total, balance)


@dataclass
class CoffeeRewards:
    navigator: GameNavigator
    report: Callable[[str], None]

    def read(self, image: np.ndarray) -> list[OCRResult]:
        fields = self.navigator.screen.read(image, (0, 0, 1280, 720))
        verify_result(fields)
        return fields

    def is_summary(self, image: np.ndarray) -> bool:
        fields = self.navigator.screen.read(image, (355, 90, 570, 610))
        return bool(
            (find_text(fields, "营业完成") or find_text(fields, "营业失败"))
            and find_text(fields, "经营评分") and find_text(fields, "完成订单数量")
            and any(find_text(fields, label) for label in ("点击空白处继续", "点击A继续", "点击继续"))
        )

    def is_failure(self, image: np.ndarray) -> bool:
        fields = self.read(image)
        return all(find_text(fields, label) for label in ("营业失败", "营业失败，确认后退出", "退出", "重新挑战"))

    def offer(self, image: np.ndarray) -> CoffeeClaim | None:
        return read_claim(self.read(image))

    def advance(self) -> CoffeeClaim | None:
        nav = self.navigator
        nav.click_verified((640, 602), self.is_summary)
        nav.wait(1.4)
        if self.is_summary(nav.capture()):
            nav.click_verified((640, 602), self.is_summary)
            nav.wait(1.2)
        if self.is_failure(nav.capture()):
            nav.click_verified((470, 658), self.is_failure)
            return None
        return nav.wait_for(self.offer, "未确认营业奖励的份数与空闲行程消耗。")

    def limit_offer(self, offer: CoffeeClaim, remaining: int) -> CoffeeClaim:
        limit = min(remaining, offer.balance) // POINTS_PER_SHARE
        if limit < 1:
            raise RuntimeError("剩余空闲行程不足一份，未领取。")
        if offer.shares > limit:
            self.report(f"本轮可领 {offer.shares} 份，按剩余点数调整为 {limit} 份")
        for _ in range(offer.shares - limit):
            self.navigator.click_verified((530, 350), lambda image: self.offer(image) == offer)
            self.navigator.wait(uniform(0.43, 0.72))
            updated = self.offer(self.navigator.capture())
            if updated != CoffeeClaim(offer.shares - 1, offer.total, offer.balance):
                raise RuntimeError("未确认减少后的领取份数，未领取。")
            offer = updated
        return offer

    def claim(self, offer: CoffeeClaim, remaining: int) -> int:
        offer = self.limit_offer(offer, remaining)
        self.report(f"领取 {offer.shares} 份营业奖励，消耗 {offer.cost} 点空闲行程")
        self.navigator.click_verified((865, 658), lambda image: self.offer(image) == offer)
        self.navigator.wait(2)
        self.leave(offer)
        return offer.cost

    def leave(self, offer: CoffeeClaim) -> None:
        expected = offer.balance - offer.cost

        def confirmed(image: np.ndarray) -> bool:
            return is_paid(self.read(image), expected, offer.shares)

        nav = self.navigator
        nav.wait_for(lambda image: confirmed(image) or None, "未确认领取结果或行程扣减，不再重复领取。")
        nav.click_verified((470, 658), confirmed)


def is_paid(fields: list[OCRResult], expected: int, shares: int) -> bool:
    verify_result(fields)
    balance = read_balance(fields)
    if balance not in (expected, expected + 1):
        return False
    if not all(find_text(fields, label) for label in ("营业完成", "获得道具", "重新挑战")):
        return False
    exit_point = find_text(fields, "退出")
    if not exit_point or abs(exit_point[0] - 470) > 18 or abs(exit_point[1] - 658) > 15:
        return False
    return bool(find_text(fields, str(shares * 2000)) and not find_text(fields, "领取奖励"))
