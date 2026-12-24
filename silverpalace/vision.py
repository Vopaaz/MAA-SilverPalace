from collections.abc import Iterable

import numpy as np
import win32con
from maa.context import Context
from maa.define import OCRResult
from maa.pipeline import JBindTarget, JOCR

from .windows import Window


Point = tuple[int, int]
Region = tuple[int, int, int, int]


class CaptureError(RuntimeError):
    pass


def is_same_button(first: Point, second: Point | None) -> bool:
    return second is not None and abs(first[0] - second[0]) <= 5 and abs(first[1] - second[1]) <= 5


def has_red_badge(image: np.ndarray, region: Region) -> bool:
    x, y, width, height = region
    badge = image[y:y + height, x:x + width]
    red = (badge[:, :, 2] > 185) & (badge[:, :, 1] < 110) & (badge[:, :, 0] < 100)
    return np.count_nonzero(red) >= 20


def find_text(results: Iterable[OCRResult], expected: str) -> Point | None:
    for result in results:
        if result.score >= 0.8 and "".join(result.text.split()).upper() == expected:
            left, top, width, height = result.box
            return left + width // 2, top + height // 2
    return None


class Screen:
    def __init__(self, window: Window, context: Context):
        self.window = window
        self.context = context
        window.restore()
        target = JBindTarget(win32=window.binding_selector(), bind_timeout=1500)
        result = context.run_action_direct("BindTarget", target)
        if not result or not result.success:
            raise CaptureError("无法连接游戏窗口，请确保窗口可见且权限一致。")
        self.controller = context.tasker.controller
        self.check_target()

    def check_target(self) -> None:
        self.window.check()
        if self.controller.info.get("hwnd") != self.window.handle:
            raise RuntimeError("MaaFramework 连接的窗口与已校验的窗口不一致。")

    def capture(self) -> np.ndarray:
        self.check_target()
        capture = self.controller.post_screencap().wait()
        if not capture.succeeded:
            raise CaptureError("窗口截图失败，请保持游戏窗口可见。")
        return capture.get()

    def read(self, image: np.ndarray, region: Region, *, line: bool = False) -> list[OCRResult]:
        options = JOCR(roi=region, only_rec=line)
        recognition = self.context.run_recognition_direct("OCR", options, image)
        return recognition.all_results if recognition else []

    def find_launch_button(self) -> Point | None:
        image = self.capture()
        width = image.shape[1]
        return find_text(self.read(image, (width - 430, 480, 430, 240)), "开始游戏")

    def find_start_button(self, image: np.ndarray) -> Point | None:
        title = self.read(image, (480, 481, 320, 50), line=True)
        point = find_text(title, "CLICKTOSTART")
        if not point:
            title = self.read(image, (400, 470, 480, 70))
            point = find_text(title, "APRESSTOSTART") or find_text(title, "PRESSTOSTART")
        if point and find_text(self.read(image, (1170, 600, 110, 120)), "退出"):
            return point
        return None

    def in_world(self, image: np.ndarray) -> bool:
        hud = self.read(image, (1010, 630, 270, 90))
        return any(find_text(hud, text) for text in ("功能轮盘", "功能轮盘TAB", "功能轮盘LB"))

    def find_reward_notice(self, image: np.ndarray) -> Point | None:
        fields = self.read(image, (180, 65, 920, 620))
        words = ["".join(field.text.split()) for field in fields if field.score >= 0.6]
        if any(term in word for word in words for term in ("请选择", "自选", "选择奖励", "任选", "选取")):
            raise RuntimeError("奖励需要手动选择，任务已停止。")
        title = find_text(fields, "已获得")
        close = find_text(fields, "点击空白区域关闭")
        if title and close and 590 <= title[0] <= 690 and 130 <= title[1] <= 180:
            if 570 <= close[0] <= 710 and 640 <= close[1] <= 680:
                return close
        return None

    def has_property_title(self, image: np.ndarray) -> bool:
        return find_text(self.read(image, (22, 10, 205, 51)), "城市地产") is not None

    def click(self, point: Point) -> None:
        self.check_target()
        if not self.controller.post_click(*point).wait().succeeded:
            raise RuntimeError("点击未成功，请检查游戏和助手的权限。")

    def press_escape(self) -> None:
        self.press_key(win32con.VK_ESCAPE, "Esc")

    def open_to_do_list(self) -> None:
        self.press_key(win32con.VK_F2, "F2")

    def press_key(self, key: int, label: str) -> None:
        self.check_target()
        if not self.controller.post_click_key(key).wait().succeeded:
            raise RuntimeError(f"未能向游戏发送 {label}，请检查游戏和助手的权限。")
