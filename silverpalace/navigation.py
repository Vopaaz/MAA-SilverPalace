from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from .connection import monotonic
from .vision import CaptureError, Point, Screen, find_text, is_same_button, requires_reward_selection
from .windows import RECOGNITION_SIZE, TARGET_SIZE


Result = TypeVar("Result")


class RecoveredTaskFailure(RuntimeError):
    pass


class UnrecoveredTaskFailure(RuntimeError):
    pass


class ClickTargetChanged(RuntimeError):
    pass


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
        report("正在将白银之城切换到前台")
        if self.try_focus_for(15):
            return
        report("游戏尚未获得前台焦点，再等待 30 秒。期间不会点击或按键。")
        if self.try_focus_for(30):
            return
        raise TimeoutError("无法将白银之城切换到前台，已停止操作。")

    def try_focus_for(self, seconds: float) -> bool:
        deadline = monotonic() + seconds
        while monotonic() < deadline:
            self.check_window()
            if self.screen.window.focus_game():
                return True
            self.wait(0.5)
        return False

    def run_with_recovery(
        self, run: Callable[[], None], on_task_page: Callable[[np.ndarray], bool], report: Callable[[str], None],
        *, retry_collection: bool = False,
    ) -> None:
        for attempt in range(2):
            recoveries = self.screen.reconnections
            try:
                run()
                return
            except CaptureError:
                raise
            except (TimeoutError, RuntimeError) as error:
                self.wait(0)
                can_retry = retry_collection and attempt == 0
                if can_retry and self.screen.reconnections != recoveries:
                    report("重连后任务页面已改变，正在检查能否返回主世界。")
                else:
                    report(f"**当前任务失败。{error}** 正在检查能否返回主世界。")
                try:
                    self.recover_world(on_task_page)
                except (TimeoutError, RuntimeError) as recovery_error:
                    raise UnrecoveredTaskFailure(str(recovery_error)) from recovery_error
                if not can_retry or self.screen.reconnections == recoveries:
                    raise RecoveredTaskFailure("已确认回到主世界，保留本项的失败记录，继续后续任务。") from error
                report("已确认回到主世界，重新检查一次可领取内容。")

    def recover_world(self, on_task_page: Callable[[np.ndarray], bool]) -> None:
        def identify(image: np.ndarray) -> str | None:
            fields = self.screen.read(image, (180, 65, 920, 620))
            if requires_reward_selection(fields):
                raise RuntimeError("奖励需要手动选择，已停止本轮任务。")
            if any(find_text(fields, label) for label in ("确定", "确认", "取消", "已获得", "获得道具", "协助报告")):
                return None
            return self.identify_destination(image) or ("task" if on_task_page(image) else None)

        page = self.wait_for(identify, "无法确认当前页面，已停止本轮任务。", timeout=4)
        if page == "world":
            self.wait_for_world()
            return
        self.return_to_world(lambda image: identify(image) == page)

    def press_escape(self) -> None:
        self.check_window()
        if not self.screen.window.focus_game():
            raise RuntimeError("请将白银之城切到前台。")
        self.screen.press_escape()

    def ensure_visible(self, point: Point) -> None:
        self.check_window()
        if self.screen.window.get_visible_game_point(point) is None:
            raise RuntimeError("游戏窗口已切换或按钮被遮挡，已停止操作。")

    def press_key(self, key: int, label: str) -> None:
        self.ensure_visible((640, 360))
        self.screen.press_key(key, label)

    def hold_key(self, key: int, seconds: float) -> None:
        self.hold_input(lambda pressed: self.screen.set_key_pressed(key, pressed), seconds)

    def turn_camera(self, horizontal: int) -> None:
        while horizontal:
            step = max(-260, min(horizontal, 260))
            self.ensure_visible((640, 360))
            self.screen.turn_camera(step)
            horizontal -= step
            if horizontal:
                self.wait(0.035)
        self.wait(0.35)

    def hold_attack(self, seconds: float) -> None:
        self.hold_input(self.screen.set_attack_pressed, seconds)

    def click_combat_button(self, contact: int) -> None:
        self.ensure_visible((640, 360))
        self.screen.click_combat_button(contact)

    def hold_input(self, set_pressed: Callable[[bool], None], seconds: float) -> None:
        self.ensure_visible((640, 360))
        try:
            set_pressed(True)
            self.wait(seconds)
        finally:
            set_pressed(False)

    def swipe_verified(self, start: Point, end: Point, verify: Callable[[np.ndarray], bool]) -> None:
        self.check_window()
        if not self.screen.window.hover_game_point(start):
            raise RuntimeError("游戏列表被遮挡，未滚动。")
        self.wait(0.3)
        if not verify(self.capture()):
            raise RuntimeError("滚动前游戏列表已改变。")
        self.ensure_visible(start)
        self.ensure_visible(end)
        self.screen.swipe(start, end)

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
            raise ClickTargetChanged("点击前画面已改变，任务已停止。")
        self.ensure_visible(point)
        self.screen.click(point)

    def dismiss_reward_notice(self, point: Point) -> None:
        self.click_verified(point, lambda image: is_same_button(point, self.screen.find_reward_notice(image)))
        self.wait(0.8)

    def find_menu_entry(self, image: np.ndarray, label: str) -> Point | None:
        if label == "侦探行令":
            entries = self.screen.read(image, (937, 295, 161, 50))
            neighbors = ("地图",)
        else:
            entries = self.screen.read(image, (710, 370, 390, 54))
            neighbors = ("同谋", "能力映现", "银河商港", "线索板")
        if not any(find_text(entries, neighbor) for neighbor in neighbors):
            return None
        point = find_text(entries, label)
        if point:
            return point[0], point[1] - 16
        return None

    def open_menu_page(
        self,
        initial_screen: np.ndarray,
        label: str,
        find_tile: Callable[[np.ndarray], Point | None],
        on_destination: Callable[[np.ndarray], bool],
        report: Callable[[str], None],
    ) -> None:
        if not find_tile(initial_screen):
            self.wait_for_world()
            self.press_escape()
        report(f"正在从主菜单进入「{label}」")
        tile = self.wait_for(find_tile, f"主菜单中未识别到「{label}」，已停止操作。")
        self.wait(1.2)
        self.click_menu_tile(tile, find_tile, on_destination)
        self.wait(2.5)
        remaining_tile = find_tile(self.capture())
        if remaining_tile:
            report(f"仍在主菜单，重新确认「{label}」入口")
            self.click_menu_tile(remaining_tile, find_tile, on_destination)

    def click_menu_tile(
        self,
        tile: Point,
        find_tile: Callable[[np.ndarray], Point | None],
        on_destination: Callable[[np.ndarray], bool],
    ) -> None:
        self.click_verified(tile, lambda image: is_same_button(tile, find_tile(image)), already_reached=on_destination)

    def return_to_world(self, on_source_page: Callable[[np.ndarray], bool]) -> None:
        self.wait(1.2)
        if not on_source_page(self.capture()):
            self.wait(0.5)
            if not on_source_page(self.capture()):
                raise RuntimeError("未能确认返回前的页面，已停止操作。")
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
