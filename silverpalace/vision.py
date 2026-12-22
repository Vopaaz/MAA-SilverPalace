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

    def has_property_title(self, image: np.ndarray) -> bool:
        return find_text(self.read(image, (22, 10, 205, 51)), "城市地产") is not None

    def click(self, point: Point) -> None:
        self.check_target()
        if not self.controller.post_click(*point).wait().succeeded:
            raise RuntimeError("点击未成功，请检查游戏和助手的权限。")

    def press_escape(self) -> None:
        self.check_target()
        if not self.controller.post_click_key(win32con.VK_ESCAPE).wait().succeeded:
            raise RuntimeError("未能向游戏发送 Esc，请检查游戏和助手的权限。")
