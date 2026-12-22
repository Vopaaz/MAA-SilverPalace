from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import TypeVar

import numpy as np

from .vision import Point, Screen, find_text
from .windows import RECOGNITION_SIZE, TARGET_SIZE


Result = TypeVar("Result")


@dataclass
class GameNavigator:
    screen: Screen
    wait: Callable[[float], None]

    def check_window(self) -> None:
        self.wait(0)
        if self.screen.window.client_size() != TARGET_SIZE:
            raise RuntimeError("游戏窗口尺寸已改变，任务已停止。")

    def capture(self) -> np.ndarray:
        self.check_window()
        image = self.screen.capture()
        if image.shape[:2] != RECOGNITION_SIZE[::-1]:
            raise RuntimeError("游戏截图尺寸异常，任务已停止。")
        return image

    def wait_for(
        self, recognize: Callable[[np.ndarray], Result | None], error: str, timeout: float = 10
    ) -> Result:
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            result = recognize(self.capture())
            if result is not None:
                return result
            self.wait(0.4)
        raise TimeoutError(error)

    def wait_for_world(self) -> None:
        deadline = monotonic() + 12
        previous_world = False
        while monotonic() < deadline:
            self.wait(0.4)
            current_world = self.screen.in_world(self.capture())
            if previous_world and current_world:
                return
            previous_world = current_world
        raise TimeoutError("未识别到主世界，请检查游戏画面。")

    def wait_for_foreground(self, report: Callable[[str], None]) -> None:
        self.check_window()
        if self.screen.window.focus_game():
            return
        report("请将白银之城切到前台，等待进入菜单")
        deadline = monotonic() + 60
        while monotonic() < deadline:
            self.wait(0.5)
            self.check_window()
            if self.screen.window.focus_game():
                return
        raise TimeoutError("等待游戏前台超时，未打开菜单。")

    def press_escape(self) -> None:
        self.check_window()
        if not self.screen.window.focus_game():
            raise RuntimeError("请将白银之城切到前台。")
        self.screen.press_escape()

    def click_verified(
        self,
        point: Point,
        verify: Callable[[np.ndarray], bool],
        *,
        already_reached: Callable[[np.ndarray], bool] | None = None,
    ) -> None:
        self.check_window()
        if not self.screen.window.hover_game_point(point):
            raise RuntimeError("请保持白银之城位于前台，并确保按钮未被遮挡。")
        self.wait(0.3)
        image = self.capture()
        if not verify(image):
            if already_reached and already_reached(image):
                return
            raise RuntimeError("点击前画面已改变，任务已停止。")
        self.check_window()
        if self.screen.window.get_visible_game_point(point) is None:
            raise RuntimeError("游戏窗口已切换或按钮被遮挡，已停止操作。")
        self.screen.click(point)

    def find_menu_entry(self, image: np.ndarray, label: str) -> Point | None:
        entries = self.screen.read(image, (710, 370, 390, 54))
        if not any(find_text(entries, neighbor) for neighbor in ("同谋", "能力映现", "银河商港", "线索板")):
            return None
        point = find_text(entries, label)
        if point:
            return point[0], point[1] - 16
        return None

    def return_to_world(self, on_source_page: Callable[[np.ndarray], bool]) -> None:
        self.wait(1.2)
        if not on_source_page(self.capture()):
            raise RuntimeError("返回前画面已改变，已停止操作。")
        self.press_escape()
        self.wait(2.5)
        if on_source_page(self.capture()):
            self.wait(0.5)
            if on_source_page(self.capture()):
                self.press_escape()
        destination = self.wait_for(self.identify_destination, "未能确认退出后的画面，已停止操作。")
        if destination == "menu":
            self.wait(0.4)
            if self.identify_destination(self.capture()) == "menu":
                self.press_escape()
        self.wait_for_world()

    def identify_destination(self, image: np.ndarray) -> str | None:
        if self.screen.in_world(image):
            return "world"
        if self.find_menu_entry(image, "地产"):
            return "menu"
        return None
