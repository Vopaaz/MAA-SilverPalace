from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from maa.define import OCRResult

from .navigation import GameNavigator
from .training_options import DUNGEON_CATEGORIES
from .vision import Point, find_text, has_keyed_prompt, is_same_button, requires_reward_selection


INTERACTION_REGION = (613, 356, 171, 42)


def read_words(fields: list[OCRResult]) -> tuple[str, ...]:
    return tuple("".join(item.text.split()) for item in fields if item.score >= 0.8)


def is_resource_warning(item: OCRResult, dungeon_details: bool) -> bool:
    word = "".join(item.text.split())
    blocked = ("晶体", "补充", "购买", "兑换", "恢复精力", "精力不足", "破幕", "支付", "复活")
    if any(term in word for term in blocked):
        return True
    if "反应釜" not in word:
        return False
    x, y, width, height = item.box
    description = dungeon_details and x >= 880 and 95 <= y <= 280 and x + width <= 1280 and height <= 32
    if not description or word.count("反应釜") != 1:
        return True
    return not any(phrase in word for phrase in ("反应釜技术", "带上你的反应釜去战斗", "反应釜发展"))


def check_training_prompt(fields: list[OCRResult], *, dungeon_details: bool = False) -> None:
    if requires_reward_selection(fields) or any(
        is_resource_warning(item, dungeon_details) for item in fields if item.score >= 0.5
    ):
        raise RuntimeError("历练中出现补充资源、消费或自选提示，未继续操作。")


def matches_dungeon(fields: list[OCRResult], dungeon: str) -> bool:
    names = {name for word in read_words(fields) for name in DUNGEON_CATEGORIES if name in word}
    return names == {dungeon}


def find_button(fields: list[OCRResult], labels: tuple[str, ...], *, left: int, top: int) -> Point | None:
    points = [
        point for item in fields for label in labels
        if (point := find_text([item], label)) and point[0] >= left and point[1] >= top
    ]
    return points[0] if len(points) == 1 else None


def find_enter(fields: list[OCRResult]) -> Point | None:
    button = find_button(fields, ("进入历练", "开始历练", "进入挑战", "开始挑战"), left=700, top=450)
    if button and abs(button[0] - 1112) <= 18 and abs(button[1] - 658) <= 5:
        return 1112, 658
    return button


def find_lineup_start(fields: list[OCRResult]) -> Point | None:
    title = find_text(fields, "搭档")
    lineup = find_button(fields, ("快速编队",), left=800, top=610)
    start = find_button(fields, ("开始战斗",), left=1030, top=610)
    if not title or title[0] > 170 or title[1] > 85 or not lineup or not start:
        return None
    if abs(lineup[1] - start[1]) > 16 or abs(start[0] - 1143) > 45:
        return None
    check_training_prompt([f for f in fields if "".join(f.text.split()) != "调整反应釜"])
    return None if any(w in ("确认", "取消", "确定") for w in read_words(fields)) else start


def is_stage_preview(fields: list[OCRResult], dungeon: str) -> bool:
    if not matches_dungeon(fields, dungeon) or not find_enter(fields):
        return False
    check_training_prompt(fields, dungeon_details=True)
    words = read_words(fields)
    return (any(word.rstrip("：:") == "奖励预览" for word in words)
            and not any(word in words for word in ("确认", "取消", "确定")))


def find_travel(fields: list[OCRResult], dungeon: str) -> Point | None:
    if not matches_dungeon(fields, dungeon):
        return None
    check_training_prompt(fields, dungeon_details=True)
    words = read_words(fields)
    if any(word in ("待办事项", "确认", "确定", "取消", "前往", "高效作战") for word in words):
        return None
    return find_button(fields, ("快速传送", "传送", "传送至此", "直接传送", "快速移动"), left=740, top=375)


def identify_training_map(fields: list[OCRResult]) -> str | None:
    names = [name for name in DUNGEON_CATEGORIES if find_text(fields, name)]
    if len(names) != 1 or not find_text(fields, "可获得奖励："):
        return None
    dungeon = names[0]
    title = find_text(fields, dungeon)
    if not title or title[0] < 900 or not 20 <= title[1] <= 65:
        return None
    cost = 60 if DUNGEON_CATEGORIES[dungeon] == "重案回顾" else 30
    if not find_text(fields, f"消耗精力：{cost}"):
        return None
    button = find_travel(fields, dungeon)
    if button and abs(button[0] - 1084) <= 25 and abs(button[1] - 658) <= 12:
        return dungeon
    return None


def is_training_list(fields: list[OCRResult]) -> bool:
    header = [item for item in fields if item.box[0] < 250 and item.box[1] < 75]
    if not find_text(header, "待办事项") or not find_text(header, "历练"):
        return False
    categories = [item for item in fields if 150 <= item.box[0] <= 310 and 180 <= item.box[1] <= 570]
    if not all(find_text(categories, name) for name in ("培养目标", "日常筹备", "潜质探索")):
        return False
    check_training_prompt(fields)
    return not any(word in ("确认", "取消", "确定", "已获得", "获得道具") for word in read_words(fields))


def has_interaction(fields: list[OCRResult], labels: tuple[str, ...]) -> bool:
    for item in fields:
        for label in labels:
            if find_text([item], "F" + label):
                return True
            if point := find_text([item], label):
                if any(
                    (key := find_text([other], "F")) and 0 < point[0] - key[0] <= 145 and abs(point[1] - key[1]) <= 16
                    for other in fields
                ):
                    return True
    return False


def has_entrance_label(fields: list[OCRResult], dungeon: str, *, require_center: bool = False) -> bool:
    title = find_text(fields, dungeon)
    category = find_text(fields, DUNGEON_CATEGORIES[dungeon])
    return bool(
        title and category and (not require_center or 500 <= title[0] <= 730)
        and abs(category[0] - title[0]) <= 22 and 12 <= category[1] - title[1] <= 34
    )


@dataclass
class TrainingRoute:
    navigator: GameNavigator
    report: Callable[[str], None]

    def leave_interrupted_map(self, image: np.ndarray) -> bool:
        def read(frame: np.ndarray) -> list[OCRResult]:
            return self.navigator.screen.read(frame, (0, 0, 1280, 720))

        fields = read(image)
        dungeon = identify_training_map(fields)
        if not dungeon and not is_training_list(fields):
            return False

        def can_leave(frame: np.ndarray) -> bool:
            current = read(frame)
            return is_training_list(current) or (dungeon is not None and identify_training_map(current) == dungeon)

        page = f"「{dungeon}」历练地图" if dungeon else "待办事项历练页"
        self.report(f"检测到中断的{page}，正在返回主世界")
        self.navigator.return_to_world(can_leave)
        return True

    def read_map(self, image: np.ndarray, dungeon: str) -> Point | None:
        if self.navigator.screen.in_world(image):
            return None
        return find_travel(self.navigator.screen.read(image, (0, 0, 1280, 720)), dungeon)

    def at_entrance(self, image: np.ndarray, dungeon: str) -> bool:
        if not self.navigator.screen.in_world(image):
            return False
        fields = self.navigator.screen.read(image, INTERACTION_REGION)
        check_training_prompt(fields)
        labels = ("开启历练", "开始历练", "进入历练", "历练挑战", "进行历练", dungeon)
        return has_interaction(fields, labels) or has_keyed_prompt(self.navigator.screen, image, fields, labels)

    def is_near_entrance(self, image: np.ndarray, dungeon: str) -> bool:
        if self.facing_entrance(image, dungeon):
            return True
        if not self.at_entrance(image, dungeon):
            return False
        labels = self.navigator.screen.read(image, (345, 45, 600, 330))
        return has_entrance_label(labels, dungeon)

    def facing_entrance(self, image: np.ndarray, dungeon: str) -> bool:
        if not self.navigator.screen.in_world(image):
            return False
        fields = self.navigator.screen.read(image, (360, 105, 570, 360))
        check_training_prompt(fields)
        return has_entrance_label(fields, dungeon, require_center=True)

    def approach(self, dungeon: str) -> None:
        nav = self.navigator
        for _ in range(4):
            image = nav.capture()
            if self.at_entrance(image, dungeon):
                return
            if not self.facing_entrance(image, dungeon):
                return
            nav.hold_key(ord("W"), 0.3)
            nav.wait(0.6)

    def wait_for_destination(self, dungeon: str) -> Point | Literal["preview"]:
        previous = None

        def destination(image: np.ndarray) -> Point | Literal["preview"] | None:
            nonlocal previous
            if self.navigator.screen.in_world(image):
                previous = None
                return None
            fields = self.navigator.screen.read(image, (0, 0, 1280, 720))
            if is_stage_preview(fields, dungeon):
                return "preview"
            current = find_travel(fields, dungeon)
            stable = previous is not None and is_same_button(previous, current)
            previous = current
            return current if stable else None

        return self.navigator.wait_for(
            destination,
            f"未找到「{dungeon}」的选阶页或地图传送按钮。",
            timeout=15,
        )

    def open_stage(self, dungeon: str) -> None:
        nav = self.navigator
        point = self.wait_for_destination(dungeon)
        if point == "preview":
            self.report(f"已直接打开「{dungeon}」选阶页")
            return
        self.report(f"正在传送到「{dungeon}」")
        self.start_travel(point, dungeon)
        nav.wait_for(lambda image: nav.screen.in_world(image) or None, "传送后未返回主世界。", timeout=80)
        nav.wait_for_world()
        self.enter_from_world(dungeon)

    def start_travel(self, point: Point, dungeon: str) -> None:
        nav = self.navigator

        def same_map(image: np.ndarray) -> bool:
            return is_same_button(point, self.read_map(image, dungeon))

        nav.click_verified(point, same_map)
        nav.wait(3)
        if same_map(nav.capture()):
            self.report("仍在目标地图页，重新核对快速移动按钮")
            nav.click_verified(point, same_map, already_reached=nav.screen.in_world)

    def enter_from_world(self, dungeon: str) -> None:
        nav = self.navigator
        self.approach(dungeon)
        nav.wait_for(
            lambda image: self.at_entrance(image, dungeon) or None,
            f"未找到「{dungeon}」入口的 F 键提示，请检查传送目标和距离。",
            timeout=5,
        )
        nav.wait(0.4)
        if not self.at_entrance(nav.capture(), dungeon):
            raise RuntimeError("历练入口已改变，未进行交互。")
        nav.press_key(ord("F"), "F")
