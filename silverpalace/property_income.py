import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from .navigation import GameNavigator
from .property_assistance import PropertyAssistance
from .vision import Point


class IncomeState(Enum):
    READY = auto()
    UNAVAILABLE = auto()


def classify_income(labels: set[str]) -> IncomeState | None:
    labels = {"".join(label.split()).replace("：", ":") for label in labels}
    unavailable = labels.intersection({"暂无收益", "暂无可领取收益", "已领取", "今日已领取"})
    cooldown = any(re.fullmatch(r"\d{1,2}:[0-5]\d后可领取收益", label) for label in labels)
    if unavailable or cooldown:
        return None if "当前可领取" in labels else IncomeState.UNAVAILABLE
    if "当前可领取" in labels:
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
        if not self.find_tile(initial_screen):
            self.navigator.wait_for_world()
            self.navigator.press_escape()
        self.report("正在从主菜单进入城市地产")
        tile = self.navigator.wait_for(self.find_tile, "主菜单中未识别到「地产」，已停止操作。")
        self.navigator.wait(1.2)
        self.click_tile(tile)
        self.navigator.wait(2.5)
        remaining_tile = self.find_tile(self.navigator.capture())
        if remaining_tile:
            self.report("仍在主菜单，重新确认「地产」入口")
            self.click_tile(remaining_tile)

    def click_tile(self, tile: Point) -> None:
        def is_same_tile(image: np.ndarray) -> bool:
            current = self.find_tile(image)
            return current is not None and abs(current[0] - tile[0]) <= 5 and abs(current[1] - tile[1]) <= 5

        self.navigator.click_verified(tile, is_same_tile, already_reached=self.is_property_page)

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
        return classify_income({field.text for field in fields if field.score >= 0.8})

    def claim(self) -> None:
        self.report("发现可领取的地产收益")
        self.navigator.click_verified((163, 108), lambda image: self.read_income(image) == IncomeState.READY)
        self.navigator.wait_for(self.confirm_claim, "未能确认地产收益领取结果，已停止操作。")
        self.report("已确认领取地产收益")

    def confirm_claim(self, image: np.ndarray) -> bool | None:
        if self.read_income(image) == IncomeState.UNAVAILABLE:
            return True
        return None
