import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .navigation import GameNavigator
from .vision import Point, find_text


def has_reward_badge(image: np.ndarray) -> bool:
    badge = image[80:99, 1234:1255]
    red = (badge[:, :, 2] > 185) & (badge[:, :, 1] < 110) & (badge[:, :, 0] < 100)
    return np.count_nonzero(red) >= 20


@dataclass
class PropertyAssistance:
    navigator: GameNavigator
    report: Callable[[str], None]

    def collect_and_renew(self) -> None:
        self.navigator.wait(1)
        completed = self.navigator.wait_for(self.read_completion, "无法确认地产协助状态，已停止操作。")
        if not completed:
            self.report("没有已完成的地产协助，已跳过")
            return
        self.report("正在领取地产协助奖励")
        self.navigator.click_verified((1225, 109), lambda image: self.read_completion(image) is True)
        self.renew()

    def read_completion(self, image: np.ndarray) -> bool | None:
        screen = self.navigator.screen
        if not screen.has_property_title(image):
            return None
        fields = screen.read(image, (1010, 82, 190, 54))
        ready = find_text(fields, "协助完成，可领取奖励") or find_text(fields, "协助完成,可领取奖励")
        if has_reward_badge(image):
            return True if ready else None
        if any("协助" in field.text or "可领取" in field.text for field in fields):
            return None
        return False

    def is_report(self, image: np.ndarray) -> bool:
        screen = self.navigator.screen
        return bool(
            find_text(screen.read(image, (551, 126, 176, 60)), "协助报告")
            and find_text(screen.read(image, (434, 637, 78, 39)), "关闭")
        )

    def find_renew_button(self, image: np.ndarray) -> Point | None:
        if not self.is_report(image):
            return None
        button = self.navigator.screen.read(image, (770, 640, 80, 35), line=True)
        return find_text(button, "一键协助")

    def renew(self) -> None:
        button = self.navigator.wait_for(self.find_renew_button, "未确认协助报告中的「一键协助」，已停止操作。")
        self.report("已确认协助报告，正在开启下一轮协助")
        self.navigator.wait(0.6)
        self.navigator.click_verified(button, lambda image: self.find_renew_button(image) == button)
        self.navigator.wait_for(self.confirm_renewal, "未能确认新一轮协助开始，请检查地产页面。")
        self.report("已确认新一轮地产协助开始")

    def confirm_renewal(self, image: np.ndarray) -> bool | None:
        if self.read_completion(image) is not False:
            return None
        screen = self.navigator.screen
        if find_text(screen.read(image, (526, 355, 225, 79)), "协助开始"):
            return True
        slots = screen.read(image, (1198, 125, 56, 25), line=True)
        for field in slots:
            match = re.fullmatch(r"([1-9]\d*)/([1-9]\d*)", "".join(field.text.split()))
            if field.score >= 0.8 and match and match[1] == match[2]:
                return True
        return None
