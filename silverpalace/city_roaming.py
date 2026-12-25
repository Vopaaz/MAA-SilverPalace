from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from maa.define import OCRResult

from .navigation import GameNavigator
from .vision import Point, Region, find_text, has_red_badge, is_same_button


MILESTONE_ROWS = {20: 458, 40: 400, 60: 343, 80: 285, 100: 228}


def has_claimed_checkmark(image: np.ndarray, center_y: int) -> bool:
    patch = image[center_y - 10:center_y + 11, 205:231, 1]
    bright = patch > 105
    strokes = ((209, -1), (212, 2), (215, 5), (219, 2), (222, -1), (225, -4), (228, -6))
    matches = sum(bool(bright[y + 9:y + 12, x - 205].any()) for x, y in strokes)
    return matches >= 6 and 35 <= int(np.count_nonzero(bright)) <= 105


@dataclass(frozen=True)
class RoamingProgress:
    steps: int
    claim_button: Point | None

    def matches(self, other: "RoamingProgress | None") -> bool:
        if not other or self.steps != other.steps:
            return False
        if not self.claim_button:
            return other.claim_button is None
        return is_same_button(self.claim_button, other.claim_button)


@dataclass
class CityRoamingRewards:
    navigator: GameNavigator
    report: Callable[[str], None]

    def collect(self) -> None:
        self.navigator.wait_for_foreground(self.report)
        self.open_page()
        self.collect_rewards()
        self.navigator.return_to_world(self.is_roaming)
        self.report("已从城中漫游返回主世界")

    def find_tab(self, image: np.ndarray) -> Point | None:
        header = self.navigator.screen.read(image, (10, 10, 250, 65))
        if not find_text(header, "待办事项"):
            return None
        tabs = self.navigator.screen.read(image, (135, 125, 990, 58))
        if not any(find_text(tabs, other) for other in ("希尔伯特旅馆", "假想实验", "作战范式")):
            return None
        point = find_text(tabs, "城中漫游")
        return (249, 159) if point and 229 <= point[0] <= 290 and 155 <= point[1] <= 164 else None

    def is_roaming(self, image: np.ndarray) -> bool:
        header = self.navigator.screen.read(image, (10, 10, 250, 65))
        return bool(find_text(header, "待办事项") and find_text(header, "城中漫游"))

    def open_page(self) -> None:
        nav = self.navigator
        image = nav.capture()
        if self.is_roaming(image):
            return
        if not self.find_tab(image):
            nav.wait_for_world()
            nav.check_window()
            if not nav.screen.window.focus_game():
                raise RuntimeError("无法将白银之城切换到前台，未打开待办事项。")
            self.report("正在打开待办事项")
            nav.screen.open_to_do_list()
        tab = nav.wait_for(self.find_tab, "未找到待办事项中的城中漫游，请检查 F2 快捷键。")
        nav.wait(1)
        if not self.is_roaming(nav.capture()):
            self.report("正在切换至城中漫游")
            nav.click_verified(tab, lambda fresh: is_same_button(tab, self.find_tab(fresh)))
            nav.wait(2)
        nav.wait_for(lambda image: self.is_roaming(image) or None, "无法确认城中漫游页面。")

    def collect_rewards(self) -> None:
        progress = self.wait_for_progress()
        if progress.claim_button:
            self.report("正在领取已完成任务的足迹")
            self.navigator.click_verified(progress.claim_button, lambda image: progress.matches(self.read_progress(image)))
            self.navigator.wait(1.5)
            progress = self.wait_for_progress(after=progress.steps)
            self.report(f"已确认领取，当前足迹为 {progress.steps}")
        else:
            self.report("暂无可领取的足迹，继续检查左侧奖励")
        self.collect_milestones(progress.steps)

    def read_large_numbers(self, image: np.ndarray, region: Region) -> list[OCRResult]:
        fields = self.navigator.screen.read(image, region)
        return [field for field in fields if field.text.isdecimal() and field.box[3] >= 25]

    def read_steps(self, image: np.ndarray) -> int | None:
        numbers = self.read_large_numbers(image, (180, 500, 135, 80))
        if not numbers:
            return self.read_reset_steps(image)
        if len(numbers) != 1 or numbers[0].score < 0.9 or len(numbers[0].text) > 3:
            return None
        steps = int(numbers[0].text)
        return steps if steps % 10 == 0 else None

    def read_reset_steps(self, image: np.ndarray) -> int | None:
        numbers = self.read_large_numbers(image, (185, 495, 130, 96))
        if len(numbers) != 1 or numbers[0].text != "0":
            return None
        x, y, width, height = numbers[0].box
        if not is_same_button((250, 543), (x + width // 2, y + height // 2)):
            return None
        if numbers[0].score >= 0.9:
            return 0
        digits = self.navigator.screen.read(image, (227, 520, 44, 46), line=True)
        if len(digits) == 1 and digits[0].text == "0" and digits[0].score >= 0.95:
            return 0
        return None

    def read_progress(self, image: np.ndarray) -> RoamingProgress | None:
        if not self.is_roaming(image):
            return None
        steps = self.read_steps(image)
        if steps is None:
            return None
        fields = self.navigator.screen.read(image, (955, 195, 145, 382))
        buttons = [find_text([field], "领取") for field in fields]
        claims = [point for point in buttons if point and 1000 <= point[0] <= 1055 and 215 <= point[1] <= 550]
        if claims:
            return RoamingProgress(steps, min(claims, key=lambda point: point[1]))
        if any("".join(field.text.split()) == "领取" for field in fields):
            return None
        if any(find_text(fields, state) for state in ("前往", "已领取", "已完成", "进行中")):
            return RoamingProgress(steps, None)
        return None

    def wait_for_progress(self, after: int | None = None) -> RoamingProgress:
        previous = None

        def stable_progress(image: np.ndarray) -> RoamingProgress | None:
            nonlocal previous
            progress = self.read_progress(image)
            stable = progress is not None and progress.matches(previous)
            previous = progress
            if not stable:
                return None
            if after is not None and (progress.steps <= after or progress.claim_button):
                return None
            return progress

        return self.navigator.wait_for(stable_progress, "无法确认城中漫游的足迹或领取状态，已停止操作。")

    def read_pending_rewards(self, image: np.ndarray, steps: int) -> frozenset[int] | None:
        if not self.is_roaming(image) or self.read_steps(image) != steps:
            return None
        labels = self.navigator.screen.read(image, (188, 203, 118, 280))
        pending = set()
        for level, y in MILESTONE_ROWS.items():
            if level > steps:
                break
            marker = find_text(labels, str(level))
            if not marker or not is_same_button((269, y), marker):
                return None
            claimed = has_claimed_checkmark(image, y)
            available = has_red_badge(image, (227, y - 21, 16, 16))
            if claimed == available:
                return None
            if available:
                pending.add(level)
        return frozenset(pending)

    def collect_milestones(self, steps: int) -> None:
        def pending(image: np.ndarray) -> frozenset[int] | None:
            return self.read_pending_rewards(image, steps)

        remaining = self.navigator.wait_for(pending, "未确认城中漫游奖励档位。")
        if not remaining:
            self.report("暂无可领取的城中漫游档位奖励")
            return
        while remaining:
            level = min(remaining)
            self.report(f"正在领取 {level} 足迹档位奖励")
            self.navigator.click_verified((219, MILESTONE_ROWS[level]), lambda image: pending(image) == remaining)
            self.navigator.wait(1)
            updated = self.confirm_milestone(steps, remaining)
            claimed = "、".join(map(str, sorted(remaining - updated)))
            self.report(f"已确认领取 {claimed} 足迹档位奖励")
            remaining = updated

    def confirm_milestone(self, steps: int, previous: frozenset[int]) -> frozenset[int]:
        def read_result(image: np.ndarray) -> frozenset[int] | Point | None:
            notice = self.navigator.screen.find_reward_notice(image)
            if notice:
                return notice
            pending = self.read_pending_rewards(image, steps)
            if pending is not None and min(previous) not in pending and pending < previous:
                return pending
            return None

        result = self.navigator.wait_for(read_result, "未能确认档位奖励领取结果。")
        if isinstance(result, tuple):
            self.navigator.dismiss_reward_notice(result)
            result = self.navigator.wait_for(read_result, "未确认返回城中漫游或档位已领取。")
            if isinstance(result, tuple):
                raise RuntimeError("奖励弹窗仍然存在，已停止操作。")
        return result
