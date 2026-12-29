import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from maa.define import OCRResult

from .city_roaming import CityRoamingRewards
from .navigation import GameNavigator
from .training_options import DUNGEON_CATEGORIES
from .training_route import find_lineup_start, is_stage_preview
from .vision import Point, find_text, is_same_button, read_resource_balance


CATEGORY_ROWS = {"培养目标": 215, "日常筹备": 280, "潜质探索": 345, "行装整顿": 410, "手法积累": 475, "重案回顾": 540}


@dataclass(frozen=True)
class DungeonEntry:
    dungeon: str
    button: Point


def read_near(fields: list[OCRResult], label: str, x: int, y: int, tolerance: int = 16) -> Point | None:
    for item in fields:
        point = find_text([item], label)
        if point and abs(point[0] - x) <= tolerance and abs(point[1] - y) <= tolerance:
            return point
    return None


def find_entry(fields: list[OCRResult], dungeon: str, button: Point, cost: Point) -> DungeonEntry | None:
    amount = "60" if DUNGEON_CATEGORIES[dungeon] == "重案回顾" else "30"
    point = read_near(fields, "前往", *button, 22)
    if point and read_near(fields, amount, *cost, 32):
        return DungeonEntry(dungeon, point if abs(point[0] - button[0]) < 10 else button)
    for item in fields:
        if not find_text([item], amount + "前往"):
            continue
        x, y, width, height = item.box
        if x <= cost[0] < button[0] <= x + width and abs(y + height // 2 - button[1]) <= 12:
            return DungeonEntry(dungeon, button)
    return None


def find_card(fields: list[OCRResult], dungeon: str) -> DungeonEntry | None:
    title = find_text(fields, dungeon)
    if not title or not 198 <= title[1] <= 495:
        return None
    x, y = title
    if DUNGEON_CATEGORIES[dungeon] in ("行装整顿", "重案回顾"):
        column = next((center for center in (448, 636, 824, 1012) if abs(x - (center - 36)) <= 24), None)
        if column and y <= 224:
            return find_entry(fields, dungeon, (column, y + 343), (column + 45, y))
        return None
    column = next((center for center in (579, 832, 1085) if abs(x - (center - 19)) <= 28), None)
    if column and y + 91 <= 566:
        return find_entry(fields, dungeon, (column, y + 91), (column - 85, y + 91))
    return None


def read_weekly_remaining(fields: list[OCRResult]) -> int | None:
    for item in fields:
        if item.score < 0.9:
            continue
        word = "".join(item.text.split())
        if word in ("本周奖励次数已用尽", "本周领奖次数已用尽", "本周奖励已领完"):
            return 0
        if not re.search(r"(?:本周|每周)(?:.*剩余.*次数|可收取奖励次数)|剩余.*(?:领奖|奖励|领取).*次数", word):
            continue
        if match := re.search(r"([0-3])/3$", word):
            return int(match[1])
        x, y, width, height = item.box
        for other in fields:
            if other.score < 0.9 or not 0 <= other.box[0] - x - width <= 120:
                continue
            if abs(other.box[1] + other.box[3] // 2 - y - height // 2) > 14:
                continue
            if match := re.fullmatch(r"([0-3])/3", other.text.strip()):
                return int(match[1])
    return None


def read_target(fields: list[OCRResult]) -> DungeonEntry | Literal[False] | None:
    if not find_text(fields, "更换培养目标"):
        return None
    rows = sorted(
        (item for item in fields if item.text.strip().endswith("前往") and item.box[0] >= 870),
        key=lambda item: item.box[1],
    )
    if not rows:
        if any(find_text(fields, label) for label in ("培养目标已达成", "暂无所需材料", "已达成培养目标")):
            return False
        return None
    if not find_text(fields, "培养还需获取资源"):
        return None
    for row in rows:
        y = row.box[1] + row.box[3] // 2
        if not 255 <= y <= 519:
            return None
        names = [name for name in DUNGEON_CATEGORIES if read_near(fields, name, 445, y, 24)]
        if len(names) == 1:
            return find_entry(fields, names[0], (1015, y), (913, y))
        if names or not is_overworld_source(fields, y):
            return None
    return False


def is_overworld_source(fields: list[OCRResult], y: int) -> bool:
    return any(
        item.score >= 0.85 and 360 <= item.box[0] <= 530
        and abs(item.box[1] + item.box[3] // 2 - y) <= 20
        and "".join(item.text.split()).startswith("大世界")
        for item in fields
    )


@dataclass
class TrainingPages:
    navigator: GameNavigator
    report: Callable[[str], None]
    _selection: DungeonEntry | None = field(default=None, init=False)
    _following_target: bool = field(default=False, init=False)

    def is_training(self, image: np.ndarray) -> bool:
        fields = self.navigator.screen.read(image, (10, 10, 250, 65))
        return bool(find_text(fields, "待办事项") and find_text(fields, "历练"))

    def read_energy(self, image: np.ndarray) -> int | None:
        fields = self.navigator.screen.read(image, (1000, 10, 145, 55))
        return read_resource_balance(fields, 240)

    def find_tab(self, image: np.ndarray) -> Point | None:
        if not CityRoamingRewards(self.navigator, self.report).find_tab(image):
            return None
        label = self.navigator.screen.read(image, (435, 144, 45, 28), line=True)
        return find_text(label, "历练")

    def open(self) -> None:
        nav = self.navigator
        nav.wait_for_foreground(self.report)
        image = nav.capture()
        if not nav.screen.in_world(image):
            image = self.leave_interrupted_entry(image)
        if self.is_training(image):
            return
        if not self.find_tab(image):
            nav.wait_for_world()
            nav.check_window()
            if not nav.screen.window.focus_game():
                raise RuntimeError("未能切到白银之城，无法打开待办事项。")
            self.report("正在打开待办事项")
            nav.screen.open_to_do_list()
        tab = nav.wait_for(self.find_tab, "未找到待办事项中的历练，请检查 F2 快捷键。")
        nav.wait(1)
        if not self.is_training(nav.capture()):
            self.report("正在切换至历练")
            nav.click_verified(tab, lambda fresh: is_same_button(tab, self.find_tab(fresh)))
            nav.wait(2)
        nav.wait_for(lambda fresh: self.is_training(fresh) or None, "无法确认历练页面。")

    def return_after_settlement(self, dungeon: str) -> None:
        nav = self.navigator

        def identify(image: np.ndarray) -> str | None:
            if nav.screen.in_world(image):
                return "world"
            if self.is_training(image):
                return "training"
            fields = nav.screen.read(image, (0, 0, 1280, 685))
            if find_text(fields, dungeon) and is_stage_preview(fields, dungeon):
                return "preview"
            return None

        page = nav.wait_for(identify, "结算后未确认主世界或历练页面。", timeout=60)
        if page == "world":
            nav.wait_for_world()
            return
        self.report("结算后已回到历练页面，正在退出至主世界")
        nav.return_to_world(lambda image: identify(image) in ("preview", "training"))

    def leave_interrupted_entry(self, image: np.ndarray) -> np.ndarray:
        nav = self.navigator
        for _ in range(2):
            fields = nav.screen.read(image, (0, 0, 1280, 685))
            if not find_lineup_start(fields) and not any(
                find_text(fields, dungeon) and is_stage_preview(fields, dungeon) for dungeon in DUNGEON_CATEGORIES
            ):
                break
            self.report("正在退出中断的历练准备页，返回待办事项重新核对目标")
            nav.press_escape()
            nav.wait(2.5)
            image = nav.capture()
            if nav.screen.in_world(image) or self.is_training(image):
                break
        return image

    def find_category(self, image: np.ndarray, category: str) -> Point | None:
        if not self.is_training(image):
            return None
        fields = self.navigator.screen.read(image, (115, 183, 255, 418))
        if sum(bool(read_near(fields, name, 234, y)) for name, y in CATEGORY_ROWS.items()) < 3:
            return None
        return read_near(fields, category, 234, CATEGORY_ROWS[category])

    def open_category(self, category: str) -> None:
        nav = self.navigator
        button = nav.wait_for(lambda image: self.find_category(image, category), f"未找到历练分类「{category}」。")
        nav.click_verified(button, lambda image: is_same_button(button, self.find_category(image, category)))
        nav.wait(1.6)

    def read_cards(self, image: np.ndarray) -> list[OCRResult]:
        if not self.is_training(image):
            return []
        return self.navigator.screen.read(image, (0, 0, 1280, 660))

    def visible_dungeons(self, image: np.ndarray, category: str) -> tuple[str, ...]:
        fields = self.read_cards(image)
        return tuple(name for name, group in DUNGEON_CATEGORIES.items() if group == category and find_text(fields, name))

    def scroll_to_card(self, dungeon: str) -> None:
        category = DUNGEON_CATEGORIES[dungeon]
        visible = self.visible_dungeons(self.navigator.capture(), category)
        if len(visible) < 2:
            return
        if category == "潜质探索":
            start, end = (405, 460), (405, 275)
            forward = dungeon == "腐化实验"
        elif category == "行装整顿" and dungeon not in visible:
            start, end = (997, 357), (471, 357)
            order = tuple(DUNGEON_CATEGORIES)
            forward = order.index(dungeon) > order.index(visible[-1])
        else:
            return
        if not forward:
            start, end = end, start
        self.navigator.swipe_verified(start, end, lambda image: self.visible_dungeons(image, category) == visible)
        self.navigator.wait(1)

    def read_selection(self, image: np.ndarray, dungeon: str | None) -> DungeonEntry | Literal[False] | None:
        if dungeon:
            return find_card(self.read_cards(image), dungeon)
        if not self.is_training(image):
            return None
        return read_target(self.navigator.screen.read(image, (355, 190, 770, 390)))

    def select_dungeon(self, dungeon: str | None) -> str | None:
        self._selection = None
        self._following_target = dungeon is None
        category = "培养目标" if dungeon is None else DUNGEON_CATEGORIES[dungeon]
        if category == "重案回顾":
            self.open_category("培养目标")
            if self.weekly_exhausted(self.navigator.capture()):
                self.report("本周重案回顾奖励已领完，跳过本项")
                return None
        self.open_category(category)
        if dungeon and not self.read_selection(self.navigator.capture(), dungeon):
            self.scroll_to_card(dungeon)
        entry = self.navigator.wait_for(
            lambda image: self.read_selection(image, dungeon),
            f"未能核实「{dungeon or category}」的历练名称、精力和前往按钮。",
        )
        if entry is False:
            self.report("当前培养目标没有可执行的历练，已跳过大世界采集和战斗")
            return None
        if DUNGEON_CATEGORIES[entry.dungeon] == "重案回顾" and self.weekly_exhausted(self.navigator.capture()):
            self.report("本周重案回顾奖励已领完，跳过本项")
            return None
        self._selection = entry
        self.report(f"已定位历练「{entry.dungeon}」")
        return entry.dungeon

    def weekly_exhausted(self, image: np.ndarray) -> bool:
        if not self.is_training(image):
            return False
        fields = self.navigator.screen.read(image, (355, 190, 770, 390))
        return read_weekly_remaining(fields) == 0

    def go_to(self, dungeon: str) -> None:
        selected = self._selection
        if not selected or selected.dungeon != dungeon:
            raise RuntimeError("历练目标已变更，未点击前往。")
        cost = 60 if DUNGEON_CATEGORIES[dungeon] == "重案回顾" else 30

        def verify(image: np.ndarray) -> bool:
            available = self.read_energy(image)
            if available is None or available < cost:
                return False
            fresh = self.read_selection(image, None if self._following_target else dungeon)
            return isinstance(fresh, DungeonEntry) and fresh.dungeon == dungeon and is_same_button(selected.button, fresh.button)

        self._selection = None
        self.navigator.click_verified(selected.button, verify)
