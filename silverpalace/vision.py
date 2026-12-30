import re
from collections.abc import Iterable

import numpy as np
import win32con
from maa.context import Context
from maa.define import OCRResult
from maa.pipeline import JBindTarget, JOCR

from .connection import ConnectionMonitor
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


def read_resource_balance(fields: Iterable[OCRResult], capacity: int) -> int | None:
    amounts = [
        int(match[1]) for field in fields if field.score >= 0.9
        and (match := re.fullmatch(r"([0-9]{1,3})/([0-9]{3})[+＋(（]?", "".join(field.text.split())))
        and int(match[2]) == capacity
    ]
    return amounts[0] if len(amounts) == 1 and amounts[0] <= capacity else None


def has_keyed_prompt(
    screen: "Screen", image: np.ndarray, fields: list[OCRResult], labels: tuple[str, ...]
) -> bool:
    if not any(
        (point := find_text(fields, label)) and 680 <= point[0] <= 785 and abs(point[1] - 376) <= 16
        for label in labels
    ):
        return False
    for region in ((622, 367, 16, 18), (621, 366, 18, 20), (620, 365, 19, 21)):
        if find_text(screen.read(image, region, line=True), "F"):
            return True
    return False


def requires_reward_selection(fields: Iterable[OCRResult]) -> bool:
    words = ("".join(field.text.split()) for field in fields if field.score >= 0.6)
    return any(term in word for word in words for term in ("请选择", "自选", "选择奖励", "任选", "选取"))


def find_title_prompt(fields: list[OCRResult]) -> Point | None:
    labels = ("APRESSTOSTART", "OPRESSTOSTART", "PRESSTOSTART", "CLICKTOSTART")
    for label in labels:
        button = find_text(fields, label)
        if button and abs(button[0] - 640) <= 30 and any(abs(button[1] - y) <= 10 for y in (506, 556)):
            return button
    parts = sorted((item for item in fields if item.score >= 0.8), key=lambda item: item.box[0])
    if not 2 <= len(parts) <= 4:
        return None
    text = "".join("".join(item.text.split()).upper() for item in parts)
    if text not in labels:
        return None
    left = parts[0].box[0]
    right = parts[-1].box[0] + parts[-1].box[2]
    for y, start, end in ((506, 488, 793), (556, 442, 840)):
        if not start - 15 <= left <= start + 45 or abs(right - end) > 28:
            continue
        if all(abs(item.box[1] + item.box[3] // 2 - y) <= 9 for item in parts):
            return (left + right) // 2, y
    return None


class Screen:
    def __init__(self, window: Window, context: Context, connection: ConnectionMonitor | None = None):
        self.window = window
        self.context = context
        self.connection = connection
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

    @property
    def reconnections(self) -> int:
        return self.connection.recoveries if self.connection else 0

    def capture(self) -> np.ndarray:
        image = self.capture_frame()
        if self.connection and self.is_reconnecting(image):
            return self.connection.wait_for_connection(self.capture_frame, self.is_reconnecting)
        return image

    def capture_frame(self) -> np.ndarray:
        self.check_target()
        capture = self.controller.post_screencap().wait()
        if not capture.succeeded:
            raise CaptureError("窗口截图失败，请保持游戏窗口可见。")
        return capture.get()

    def is_reconnecting(self, image: np.ndarray) -> bool:
        height, width = image.shape[:2]
        if height != 720 or width < 140:
            return False
        left = width // 2 - 70
        green = image[415:440, left:left + 140, 1]
        if np.count_nonzero(green > 150) < 40 or np.count_nonzero(green < 110) < green.size // 3:
            return False
        fields = self.read(image, (left, 415, 140, 25), line=True)
        return any(field.score >= 0.8 and re.fullmatch(r"(?:网?络)?重新连接中[.…。]*", "".join(field.text.split()))
                   for field in fields)

    def read(self, image: np.ndarray, region: Region, *, line: bool = False) -> list[OCRResult]:
        options = JOCR(roi=region, only_rec=line)
        recognition = self.context.run_recognition_direct("OCR", options, image)
        return recognition.all_results if recognition else []

    def find_launch_button(self) -> Point | None:
        if not self.window.focus_game():
            return None
        image = self.capture()
        height, width = image.shape[:2]
        point = find_text(self.read(image, (width - 430, 480, 430, 240)), "开始游戏")
        if point and self.window.visible_point(point, (width, height), self.window.client_size()) is not None:
            return point
        return None

    def find_start_button(self, image: np.ndarray) -> Point | None:
        title = self.read(image, (480, 481, 320, 50), line=True)
        point = find_title_prompt(title)
        if not point:
            title = self.read(image, (400, 470, 480, 116))
            point = find_title_prompt(title)
            if not point and any(abs(item.box[1] + item.box[3] // 2 - 556) <= 10 for item in title):
                point = find_title_prompt(self.read(image, (431, 531, 418, 50), line=True))
        if point and find_text(self.read(image, (1170, 600, 110, 120)), "退出"):
            return point
        return None

    def in_world(self, image: np.ndarray) -> bool:
        hud = self.read(image, (1010, 630, 270, 90))
        if any(find_text(hud, text) for text in ("功能轮盘", "功能轮盘TAB", "功能轮盘LB")):
            return True
        if any(item.text.upper().endswith("TAB") for item in hud):
            wheel = self.read(image, (1158, 681, 87, 21), line=True)
            return bool(find_text(wheel, "功能轮盘TAB"))
        if not find_text(hud, "跳跃A"):
            return False
        controls = self.read(image, (1120, 502, 160, 205))
        return bool(find_text(controls, "功能轮盘LB"))

    def find_reward_notice(self, image: np.ndarray) -> Point | None:
        fields = self.read(image, (180, 65, 920, 620))
        if requires_reward_selection(fields):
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

    def swipe(self, start: Point, end: Point) -> None:
        self.check_target()
        if not self.controller.post_swipe(*start, *end, 450).wait().succeeded:
            raise RuntimeError("未能滚动游戏列表。")

    def set_key_pressed(self, key: int, pressed: bool) -> None:
        self.check_target()
        send = self.controller.post_key_down if pressed else self.controller.post_key_up
        if not send(key).wait().succeeded:
            raise RuntimeError("未能更新游戏按键状态。")

    def turn_camera(self, horizontal: int) -> None:
        self.check_target()
        if not self.controller.post_relative_move(horizontal, 0).wait().succeeded:
            raise RuntimeError("未能转动游戏镜头。")

    def set_attack_pressed(self, pressed: bool) -> None:
        self.check_target()
        job = self.controller.post_touch_down(640, 360) if pressed else self.controller.post_touch_up()
        if not job.wait().succeeded:
            raise RuntimeError("未能更新普通攻击状态。")

    def click_combat_button(self, contact: int) -> None:
        self.check_target()
        if contact not in (1, 2) or not self.controller.post_click(640, 360, contact=contact).wait().succeeded:
            raise RuntimeError("未能执行战斗鼠标操作。")

    def press_escape(self) -> None:
        self.press_key(win32con.VK_ESCAPE, "Esc")

    def open_to_do_list(self) -> None:
        self.press_key(win32con.VK_F2, "F2")

    def press_key(self, key: int, label: str) -> None:
        self.check_target()
        if not self.controller.post_click_key(key).wait().succeeded:
            raise RuntimeError(f"未能向游戏发送 {label}，请检查游戏和助手的权限。")
