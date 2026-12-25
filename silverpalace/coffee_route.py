from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .coffee_rewards import read_balance, verify_result
from .navigation import GameNavigator
from .vision import Point, find_text


@dataclass
class CoffeeRoute:
    navigator: GameNavigator
    report: Callable[[str], None]

    def menu_entry(self, image: np.ndarray) -> Point | None:
        fields = self.navigator.screen.read(image, (245, 285, 260, 155))
        city = find_text(fields, "城中动向")
        if city and abs(city[0] - 300) <= 12 and abs(city[1] - 398) <= 10 and find_text(fields, "城中大事"):
            return 300, 381
        return None

    def balance(self, image: np.ndarray) -> int | None:
        return read_balance(self.navigator.screen.read(image, (1010, 8, 265, 53)))

    def is_city(self, image: np.ndarray) -> bool:
        labels = self.navigator.screen.read(image, (490, 210, 550, 270))
        return bool(find_text(labels, "万能事务") and find_text(labels, "内幕交换"))

    def is_activities(self, image: np.ndarray) -> bool:
        fields = self.navigator.screen.read(image, (20, 5, 265, 550))
        return all(find_text(fields, name) for name in ("城中动向", "万能事务", "咖啡工坊"))

    def is_map(self, image: np.ndarray) -> bool:
        fields = self.navigator.screen.read(image, (884, 4, 396, 700))
        button = find_text(fields, "快速移动")
        return bool(
            button and abs(button[0] - 1080) <= 24 and abs(button[1] - 659) <= 12
            and find_text(fields, "咖啡工坊") and find_text(fields, "奖励预览")
        )

    def is_workshop(self, image: np.ndarray) -> bool:
        labels = self.navigator.screen.read(image, (50, 14, 335, 90))
        return bool(find_text(labels, "咖啡工坊") and find_text(labels, "日常营业"))

    def is_peak(self, image: np.ndarray) -> bool:
        if not self.is_workshop(image):
            return False
        fields = self.navigator.screen.read(image, (780, 80, 485, 600))
        button = find_text(fields, "开始制作")
        return bool(
            button and abs(button[0] - 1098) < 25 and abs(button[1] - 625) < 18
            and all(find_text(fields, label) for label in ("峰值营业", "历史最高营收额", "营业奖励"))
        )

    def is_recoverable(self, image: np.ndarray) -> bool:
        return self.is_workshop(image) or self.is_city(image) or self.is_activities(image) or self.is_map(image)

    def at_counter(self, image: np.ndarray) -> bool:
        screen = self.navigator.screen
        if not screen.in_world(image):
            return False
        label = screen.read(image, (696, 356, 112, 39))
        if not find_text(label, "咖啡工坊"):
            return False
        return bool(find_text(screen.read(image, (621, 366, 18, 20), line=True), "F"))

    def facing_counter(self, image: np.ndarray) -> bool:
        screen = self.navigator.screen
        if not screen.in_world(image):
            return False
        name = find_text(screen.read(image, (385, 135, 475, 270)), "咖啡工坊")
        return bool(name and 475 <= name[0] <= 760 and 175 <= name[1] <= 335)

    def change_page(self, point: Point, source: Callable, arrived: Callable, description: str) -> None:
        nav = self.navigator
        nav.click_verified(point, source, already_reached=arrived)
        nav.wait(1.8)
        image = nav.capture()
        if not arrived(image) and source(image):
            nav.click_verified(point, source, already_reached=arrived)
        nav.wait_for(lambda image: arrived(image) or None, f"未确认{description}。", 15)

    def travel(self) -> bool:
        nav = self.navigator
        self.report("正在通过城中动向前往咖啡工坊")
        nav.open_menu_page(nav.capture(), "城中动向", self.menu_entry, self.is_city, self.report)
        nav.wait_for(lambda image: self.is_city(image) or None, "未找到万能事务。", 15)
        if nav.wait_for(self.balance, "无法确认空闲行程余额。") < 2:
            self.report("空闲行程不足，已跳过咖啡工坊")
            nav.return_to_world(self.is_city)
            return False
        self.change_page((640, 271), self.is_city, self.is_activities, "万能事务")
        self.change_page((122, 522), self.is_activities, self.is_map, "咖啡工坊地图")
        nav.wait(0.6)
        nav.click_verified((1080, 658), self.is_map)
        nav.wait(3)
        if self.is_map(nav.capture()):
            nav.click_verified((1080, 658), self.is_map, already_reached=nav.screen.in_world)
        nav.wait_for(lambda image: nav.screen.in_world(image) or None, "咖啡工坊快速移动超时。", 80)
        nav.wait_for_world()
        return True

    def open(self) -> bool:
        nav = self.navigator
        nav.wait_for_foreground(self.report)
        image = nav.capture()
        if self.is_workshop(image):
            return True
        if not (self.at_counter(image) or self.facing_counter(image)) and not self.travel():
            return False
        for _ in range(3):
            image = nav.capture()
            if self.at_counter(image) or not self.facing_counter(image):
                break
            nav.hold_key(ord("W"), 0.3)
            nav.wait(0.6)
        nav.wait_for(lambda image: self.at_counter(image) or None, "未找到咖啡工坊交互提示。")
        if not self.at_counter(nav.capture()):
            raise RuntimeError("咖啡工坊交互提示已改变。")
        nav.press_key(ord("F"), "F")
        nav.wait_for(lambda image: self.is_workshop(image) or None, "未进入咖啡工坊。", 20)
        return True

    def select_peak(self) -> bool:
        nav = self.navigator
        image = nav.capture()
        if self.is_peak(image):
            return True
        if not self.is_workshop(image):
            raise RuntimeError("未确认咖啡工坊。")
        if not self.has_peak_tab(image):
            return False
        for _ in range(2):
            nav.click_verified((280, 82), self.has_peak_tab, already_reached=self.is_peak)
            nav.wait(1.4)
            image = nav.capture()
            if self.is_peak(image):
                return True
            if not self.is_workshop(image):
                raise RuntimeError("未能确认峰值营业页面。")
        return False

    def has_peak_tab(self, image: np.ndarray) -> bool:
        labels = self.navigator.screen.read(image, (50, 14, 335, 90))
        point = find_text(labels, "峰值营业")
        return bool(point and abs(point[0] - 280) < 25 and find_text(labels, "日常营业"))

    def start(self) -> None:
        nav = self.navigator
        nav.click_verified((1098, 625), self.is_peak)
        nav.wait(1.6)
        if self.is_peak(nav.capture()):
            nav.click_verified((1098, 625), self.is_peak)

    def is_exit_prompt(self, image: np.ndarray) -> bool:
        fields = self.navigator.screen.read(image, (0, 0, 1280, 720))
        if not find_text(fields, "结束经营") or not find_text(fields, "返回"):
            return False
        verify_result(fields)
        question = find_text(fields, "是否退出咖啡工坊？") or find_text(fields, "是否退出咖啡工坊?")
        button = find_text(fields, "退出")
        return bool(question and button and abs(button[0] - 753) < 12 and abs(button[1] - 426) < 12)

    def leave(self) -> None:
        nav = self.navigator
        nav.wait(0.8)
        if self.is_workshop(nav.capture()):
            nav.press_escape()
        nav.wait_for(lambda image: self.is_exit_prompt(image) or None, "未确认退出咖啡工坊提示。")
        nav.click_verified((753, 426), self.is_exit_prompt)
        nav.wait_for(lambda image: nav.screen.in_world(image) or None, "退出咖啡工坊后未返回主世界。", 60)
        nav.wait_for_world()
