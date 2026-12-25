import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from .navigation import GameNavigator
from .property_assistance import PropertyAssistance
from .vision import Point, has_red_badge


class IncomeState(Enum):
    READY = auto()
    UNAVAILABLE = auto()


def classify_income(labels: set[str]) -> IncomeState | None:
    labels = {"".join(label.split()).replace("：", ":") for label in labels}
    unavailable = labels.intersection({"暂无收益", "暂无可领取收益", "已领取", "今日已领取"})
    cooldown = any(re.fullmatch(r"\d{1,2}:[0-5]\d后可领取收益", label) for label in labels)
    ready = labels.intersection({"当前可领取", "已达上限"})
    if unavailable or cooldown:
        return None if ready else IncomeState.UNAVAILABLE
    if ready:
        return IncomeState.READY
    return None


@dataclass
class PropertyIncome:
    navigator: GameNavigator
    report: Callable[[str], None]

    def collect(self) -> None:
        self.navigator.wait_for_foreground(self.report)
        initial_screen = self.navigator.capture()
        assistance = PropertyAssistance(self.navigator, self.report)
        resume_report = assistance.is_report(initial_screen)
        if resume_report:
            assistance.renew()
        elif not self.is_property_page(initial_screen):
            self.open_property(initial_screen)
        self.collect_income()
        if not resume_report:
            assistance.collect_and_renew()
        self.navigator.return_to_world(self.is_property_page)
        self.report("已从城市地产返回主世界")

    def collect_income(self) -> None:
        state = self.navigator.wait_for(self.read_income, "未能确认城市地产的领取状态，已停止操作。", 20)
        if state == IncomeState.READY:
            self.claim()
        else:
            self.report("暂无可领取的地产收益，已跳过")

    def open_property(self, initial_screen: np.ndarray) -> None:
        self.navigator.open_menu_page(initial_screen, "地产", self.find_tile, self.is_property_page, self.report)

    def find_tile(self, image: np.ndarray) -> Point | None:
        point = self.navigator.find_menu_entry(image, "地产")
        if point and 880 < point[0] < 930 and 365 < point[1] < 400:
            return point
        return None

    def is_property_page(self, image: np.ndarray) -> bool:
        return self.read_income(image) is not None

    def read_income(self, image: np.ndarray) -> IncomeState | None:
        screen = self.navigator.screen
        if not screen.has_property_title(image):
            return None
        fields = screen.read(image, (126, 60, 180, 32))
        labels = {field.text for field in fields if field.score >= 0.8}
        if not classify_income(labels) and has_red_badge(image, (288, 59, 20, 20)):
            limit = screen.read(image, (221, 65, 67, 21), line=True)
            if any(field.text.strip() == "已达上限" and field.score >= 0.9 for field in limit):
                return classify_income(labels | {"已达上限"})
        return classify_income(labels)

    def claim(self) -> None:
        self.report("发现可领取的地产收益")
        self.navigator.click_verified((163, 108), lambda image: self.read_income(image) == IncomeState.READY)
        self.navigator.wait_for(self.confirm_claim, "未能确认地产收益领取结果，已停止操作。")
        self.report("已确认领取地产收益")

    def confirm_claim(self, image: np.ndarray) -> bool | None:
        if self.read_income(image) == IncomeState.UNAVAILABLE:
            return True
        return None
