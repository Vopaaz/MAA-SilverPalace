import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .navigation import GameNavigator
from .training_pages import read_near
from .vision import Point, is_same_button


def has_envelope(image: np.ndarray) -> bool:
    blue, green, red = image[204:230, 927:961].transpose(2, 0, 1)
    strokes = ((red > 157) & (green > 135) & (blue < red)).sum(axis=1)
    return bool(max(strokes[:8]) >= 18 and max(strokes[-8:]) >= 18 and min(strokes[9:17]) >= 3)


@dataclass
class MailRewards:
    navigator: GameNavigator
    report: Callable[[str], None]

    def find_tile(self, image: np.ndarray) -> Point | None:
        if has_envelope(image) and self.navigator.find_menu_entry(image, "侦探行令"):
            return 944, 217
        return None

    def read_count(self, image: np.ndarray) -> int | None:
        read = self.navigator.screen.read
        if not read_near(read(image, (22, 10, 192, 65)), "邮件", 89, 43):
            return None
        for field in read(image, (965, 12, 223, 60)):
            match = re.fullmatch(r"邮件数[:：](\d+)/(\d+)", "".join(field.text.split()))
            if field.score >= 0.8 and match:
                return int(match[1])
        return None

    def has_title(self, image: np.ndarray) -> bool:
        return self.read_count(image) is not None

    def read_claim(self, image: np.ndarray) -> Point | Literal[False] | None:
        count = self.read_count(image)
        if count is None:
            return None
        if count == 0:
            return False
        controls = self.navigator.screen.read(image, (35, 622, 321, 64))
        point = read_near(controls, "领取全部", 252, 654)
        if not point or not read_near(controls, "删除已读", 100, 654):
            return None
        x, y = point
        brightness = image[y - 11:y + 11, x - 33:x + 33].min(axis=2)
        if np.count_nonzero(brightness > 165) >= 20:
            return point
        if 90 <= brightness.max() <= 140:
            return False
        return None

    def collect(self) -> None:
        nav = self.navigator
        nav.wait_for_foreground(self.report)
        image = nav.capture()
        if not self.has_title(image):
            nav.open_menu_page(image, "邮件", self.find_tile, self.has_title, self.report)
        point = nav.wait_for(self.read_claim, "未确认普通邮件的领取状态。")
        if point:
            self.claim_all(point)
        else:
            self.report("没有可领取的邮件附件。")
        nav.return_to_world(self.has_title)

    def claim_all(self, point: Point) -> None:
        nav = self.navigator
        self.report("正在领取全部邮件附件")
        nav.click_verified(point, lambda image: is_same_button(point, self.read_claim(image) or None))
        nav.wait(1.2)
        notice = nav.wait_for(nav.screen.find_reward_notice, "未确认邮件奖励领取结果。")
        nav.dismiss_reward_notice(notice)
        nav.wait_for(lambda image: self.read_claim(image) is False or None, "邮件附件仍未领完。")
        self.report("已领取邮件附件。")
