import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .navigation import GameNavigator
from .vision import Point, find_text, has_red_badge, is_same_button, requires_reward_selection


@dataclass(frozen=True)
class RecordConfirmation:
    point: Point


class WarrantTab(Enum):
    RECORD = "行录"
    CHRONICLES = "纪事"

    def has_badge(self, image: np.ndarray) -> bool:
        left = 605 if self == WarrantTab.CHRONICLES else 543
        return has_red_badge(image, (left, 7, 22, 22))


@dataclass
class WarrantRewards:
    navigator: GameNavigator
    report: Callable[[str], None]

    def collect(self) -> None:
        self.navigator.wait_for_foreground(self.report)
        image = self.navigator.capture()
        if self.find_record_confirmation(image):
            self.confirm_claim(WarrantTab.RECORD)
            self.report("已确认收取「行录」奖励")
        elif not self.has_title(image):
            self.navigator.open_menu_page(image, "侦探行令", self.find_tile, self.has_title, self.report)
        self.collect_rewards()
        self.navigator.return_to_world(self.has_title)
        self.report("已从侦探行令返回主世界")

    def find_tile(self, image: np.ndarray) -> Point | None:
        point = self.navigator.find_menu_entry(image, "侦探行令")
        if point and 956 <= point[0] <= 1000 and 288 <= point[1] <= 318:
            return point
        return None

    def has_title(self, image: np.ndarray) -> bool:
        return self.read_tab(image) is not None

    def read_tab(self, image: np.ndarray) -> WarrantTab | None:
        fields = self.navigator.screen.read(image, (10, 10, 240, 65))
        tabs = [tab for tab in WarrantTab if find_text(fields, tab.value)]
        if len(tabs) != 1:
            return None
        if not find_text(fields, "侦探行令"):
            title = self.navigator.screen.read(image, (67, 22, 60, 18), line=True)
            if not find_text(title, "侦探行令"):
                return None
        return tabs[0]

    def switch_to(self, target: WarrantTab) -> None:
        current = self.navigator.wait_for(self.read_tab, "未确认侦探行令的当前页。")
        if current == target:
            return
        self.report(f"切换至「{target.value}」")
        point = (592, 42) if target == WarrantTab.CHRONICLES else (531, 42)
        self.navigator.wait(1)
        for attempt in range(2):
            self.navigator.click_verified(point, lambda image: self.read_tab(image) == current)
            self.navigator.wait(1.5)
            if attempt or self.read_tab(self.navigator.capture()) != current:
                break
            self.report(f"仍在「{current.value}」，重试一次切换")
        self.navigator.wait_for(
            lambda image: True if self.read_tab(image) == target else None,
            f"无法确认已进入「{target.value}」。",
        )
        self.navigator.wait(0.8)

    def collect_rewards(self) -> None:
        for tab in (WarrantTab.CHRONICLES, WarrantTab.RECORD):
            self.switch_to(tab)
            self.claim_available(tab)

    def find_claim_button(self, image: np.ndarray) -> Point | None:
        fields = self.navigator.screen.read(image, (895, 642, 80, 30), line=True)
        point = find_text(fields, "一键收取")
        if point and 915 <= point[0] <= 955 and 647 <= point[1] <= 667:
            return point
        return None

    def reached_weekly_limit(self, image: np.ndarray) -> bool:
        fields = self.navigator.screen.read(image, (545, 76, 640, 128))
        for field in fields:
            if field.score < 0.9:
                continue
            text = "".join(field.text.split())
            left, top, width, height = field.box
            x, y = left + width // 2, top + height // 2
            if text == "已达本周经验上限" and abs(x - 640) <= 30 and abs(y - 104) <= 16:
                return True
            if 980 <= x <= 1080 and 160 <= y <= 190:
                match = re.fullmatch(r"本周经验上限[:：]([1-9][0-9]{0,5})/([1-9][0-9]{0,5})", text)
                if match and match[1] == match[2]:
                    return True
        return False

    def claim_available(self, tab: WarrantTab) -> None:
        image = self.navigator.capture()
        if self.read_tab(image) != tab:
            raise RuntimeError(f"无法确认「{tab.value}」画面，已停止操作。")
        if tab == WarrantTab.CHRONICLES and self.reached_weekly_limit(image):
            self.report("「纪事」已达本周经验上限，继续检查「行录」")
            return
        button = self.find_claim_button(image)
        if not button:
            if tab.has_badge(image):
                raise RuntimeError(f"「{tab.value}」仍有红点，未找到「一键收取」。")
            self.report(f"「{tab.value}」暂无可领取内容")
            return

        def still_available(fresh: np.ndarray) -> bool:
            return self.read_tab(fresh) == tab and is_same_button(button, self.find_claim_button(fresh))

        self.navigator.click_verified(button, still_available)
        self.navigator.wait(1)
        self.confirm_claim(tab)
        self.report("已处理「纪事」经验" if tab == WarrantTab.CHRONICLES else "已确认收取「行录」奖励")

    def find_record_confirmation(self, image: np.ndarray) -> Point | None:
        fields = self.navigator.screen.read(image, (180, 65, 920, 620))
        if requires_reward_selection(fields):
            return None
        blocked = ("购买", "支付", "消耗", "充值", "是否解锁")
        if any(term in "".join(field.text.split()) for field in fields for term in blocked):
            return None
        markers = (
            ("获得道具", (640, 155)),
            ("解锁「真相的通途」可额外获取", (639, 397)),
            ("解锁「真理的信标」", (522, 650)),
        )
        if not all(is_same_button(center, find_text(fields, label)) for label, center in markers):
            return None
        point = find_text(fields, "确认")
        return point if is_same_button((751, 650), point) else None

    def read_result(self, image: np.ndarray, tab: WarrantTab) -> bool | Point | RecordConfirmation | None:
        notice = self.navigator.screen.find_reward_notice(image)
        if notice:
            return notice
        current = self.read_tab(image)
        if current is None and tab == WarrantTab.RECORD:
            point = self.find_record_confirmation(image)
            return RecordConfirmation(point) if point else None
        if current != tab:
            return None
        if not self.find_claim_button(image) and not tab.has_badge(image):
            return True
        if tab == WarrantTab.CHRONICLES and self.reached_weekly_limit(image):
            self.report("「纪事」已达本周经验上限，继续检查「行录」")
            return True
        return None

    def confirm_claim(self, tab: WarrantTab) -> None:
        def read(image: np.ndarray) -> bool | Point | RecordConfirmation | None:
            return self.read_result(image, tab)

        result = self.navigator.wait_for(read, "未能确认领取结果，已停止操作。")
        if isinstance(result, RecordConfirmation):
            self.navigator.click_verified(
                result.point, lambda image: is_same_button(result.point, self.find_record_confirmation(image))
            )
            self.navigator.wait(1)
            result = self.navigator.wait_for(read, "未能确认获得道具后的画面。")
        if isinstance(result, tuple):
            self.navigator.dismiss_reward_notice(result)
            result = self.navigator.wait_for(read, "未能确认已返回行令页面。")
        if result is not True:
            raise RuntimeError("奖励弹窗仍然存在，已停止操作。")
