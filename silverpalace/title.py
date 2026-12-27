from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from maa.define import OCRResult

from .vision import CaptureError, Screen, find_text
from .windows import RECOGNITION_SIZE, TARGET_SIZE


TITLE_CONTROLS = {"公告": 181, "设置": 247, "登出": 313, "修复": 379, "退出": 663}
WAKE_POINT = (640, 425)


def is_controller_confirm_hint(item: OCRResult, enlarged: bool) -> bool:
    x, y, width, height = item.box
    label = "".join(item.text.split()).upper()
    if enlarged and label == "确认":
        return (abs(x + width // 2 - 1208) <= 7 and abs(y + height // 2 - 696) <= 5
                and 40 <= width <= 52 and 20 <= height <= 30)
    return (
        label == "A确认"
        and abs(x + width // 2 - 1215) <= 10 and abs(y + height // 2 - 701) <= 7
        and 45 <= width <= 76 and 14 <= height <= 30
    )


def has_title_notice(fields: list[OCRResult]) -> bool:
    blocked = (
        "更新", "下载", "重启", "重新启动", "重开", "校验", "解压", "加载", "资源", "安装",
        "进度", "确认", "确定", "取消", "重试", "登录", "网络异常", "连接", "修复中", "编译", "请稍候",
        "%", "％", "MB", "GB", "KB/S", "RESTART", "UPDATE", "DOWNLOAD",
    )
    settings = find_text(fields, "设置")
    enlarged = bool(settings and abs(settings[0] - 1223) <= 16 and abs(settings[1] - 330) <= 18)
    words = (
        "".join(item.text.split()).upper() for item in fields
        if item.score >= 0.45 and not is_controller_confirm_hint(item, enlarged)
    )
    return any(term in word for word in words for term in blocked)


def is_idle_title(fields: list[OCRResult]) -> bool:
    if has_title_notice(fields):
        return False
    for label, y in TITLE_CONTROLS.items():
        point = find_text(fields, label)
        if not point or abs(point[0] - 1237) > 25 or abs(point[1] - y) > 18:
            return False
    logo = False
    for item in fields:
        x, y, width, height = item.box
        if x >= 1170 or y >= 645 or item.score < 0.55 or not item.text.strip():
            continue
        if not (abs(x + width / 2 - 640) < 70 and 265 <= y <= 350 and height >= 40):
            return False
        if not "".join(item.text.split()).endswith("银之城"):
            return False
        logo = True
    return logo


@dataclass
class TitleWake:
    wait: Callable[[float], None]
    report: Callable[[str], None]
    idle_since: float | None = None
    clicked: bool = False

    def reset_idle(self) -> None:
        self.idle_since = None

    def observe(self, screen: Screen, image: np.ndarray, now: float) -> None:
        if self.clicked:
            return
        if not is_idle_title(screen.read(image, (0, 0, *RECOGNITION_SIZE))):
            self.reset_idle()
            return
        if self.idle_since is None:
            self.idle_since = now
        if now - self.idle_since >= 8:
            self.try_click(screen)

    def try_click(self, screen: Screen) -> None:
        self.wait(0)
        self.reset_idle()
        if screen.window.client_size() != TARGET_SIZE:
            return
        try:
            image = screen.capture()
        except CaptureError:
            return
        if image.shape[:2] != RECOGNITION_SIZE[::-1] or screen.in_world(image) or screen.find_start_button(image):
            return
        if not is_idle_title(screen.read(image, (0, 0, *RECOGNITION_SIZE))):
            return
        self.wait(0)
        if screen.window.get_visible_game_point(WAKE_POINT) is None:
            return
        screen.click(WAKE_POINT)
        self.clicked = True
        self.report("标题页仍无开始提示，已在中央轻点一次")
