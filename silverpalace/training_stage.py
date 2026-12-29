import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from statistics import median

import numpy as np
from maa.define import OCRResult

from .navigation import GameNavigator
from .training_pages import read_weekly_remaining
from .training_rewards import read_price
from .training_route import find_enter, is_stage_preview, read_words
from .vision import Point, find_text, is_same_button


@dataclass(frozen=True)
class Tier:
    number: int
    point: Point


def read_tier(text: str, dungeon: str) -> int | None:
    word = unicodedata.normalize("NFKC", "".join(text.split())).upper()
    value = word.removeprefix(dungeon).lstrip("·-").removeprefix("阶级").removesuffix("阶")
    for number, numeral in enumerate(("I", "II", "III", "IV", "V", "VI"), 1):
        if value in (str(number), numeral, "一二三四五六"[number - 1]):
            return number
    return None


def read_tiers(fields: list[OCRResult], dungeon: str) -> tuple[Tier, ...]:
    rows = []
    for item in fields:
        x, y, width, height = item.box
        if x > 420 or not 80 <= y <= 640 or item.score < 0.87:
            continue
        number = read_tier(item.text, dungeon)
        if not number or item.text.strip().isdigit():
            continue
        center = y + height // 2
        labels = read_words([field for field in fields if field.box[0] < 530
                             and abs(field.box[1] + field.box[3] // 2 - center) <= 18])
        if any(label in labels for label in ("未解锁", "未开放", "未开启")):
            continue
        rows.append(Tier(number, (x + width // 2, center)))
    return tuple(rows)


def first_tier_y(fields: list[OCRResult], dungeon: str) -> int:
    origins = []
    for item in fields:
        x, y, _, height = item.box
        if x >= 200 or item.score < 0.8 or dungeon not in item.text:
            continue
        number = read_tier(item.text[item.text.index(dungeon):], dungeon)
        if number:
            origin = y + height // 2 - 54 * (number - 1)
            if 85 <= origin <= 130:
                origins.append(origin)
    return round(median(origins)) if origins else 95


@dataclass
class TrainingStage:
    navigator: GameNavigator
    report: Callable[[str], None]

    def read_preview(self, image: np.ndarray, dungeon: str) -> list[OCRResult]:
        fields = self.navigator.screen.read(image, (0, 0, 1280, 720))
        if not is_stage_preview(fields, dungeon):
            return []
        return self.verify_tier_labels(image, fields, dungeon)

    def verify_tier_labels(
        self, image: np.ndarray, fields: list[OCRResult], dungeon: str
    ) -> list[OCRResult]:
        if not find_text(fields, dungeon) or not find_text(fields, "敌方情报"):
            return []
        first_y = first_tier_y(fields, dungeon)
        result = [item for item in fields if item.box[0] >= 245 or not first_y - 22 <= item.box[1] < first_y + 290]
        for tier in range(1, 7):
            y = first_y + 54 * (tier - 1)
            lock = image[y - 8:y + 12, 211:228, 2]
            if np.count_nonzero(lock > 49) > 20 and np.count_nonzero(lock < 38) > 20:
                continue
            caption = self.navigator.screen.read(image, (62, y - 13, 110, 26), line=True)
            result.extend(item for item in caption if dungeon in item.text and read_tier(item.text, dungeon) == tier)
        return result

    def choose_tier(self, fields: list[OCRResult], dungeon: str, tier: int | None) -> Tier:
        rows = read_tiers(fields, dungeon)
        if tier is None:
            tier = max((row.number for row in rows), default=None)
            if not tier:
                raise RuntimeError("未找到已解锁的阶级，未进入历练。")
        choices = [row for row in rows if row.number == tier]
        if len(choices) != 1:
            raise RuntimeError(f"无法确认「{dungeon}」第 {tier} 阶是否可用。")
        return choices[0]

    def selected_button(self, image: np.ndarray, dungeon: str, tier: int, weekly: bool) -> Point | None:
        fields = self.read_preview(image, dungeon)
        if read_price(fields) != (60 if weekly else 30):
            return None
        if weekly and not read_weekly_remaining(fields):
            return None
        heading = [item for item in fields if item.box[0] >= 480 and item.box[1] < 320 and item.score >= 0.88]
        if not any(dungeon in item.text and read_tier(item.text, dungeon) == tier for item in heading):
            return None
        return find_enter(fields)

    def enter(self, dungeon: str, tier: int | None, weekly: bool) -> bool:
        nav = self.navigator
        nav.wait(1.6)
        fields = nav.wait_for(
            lambda image: self.ready_preview(image, dungeon, weekly),
            f"未确认「{dungeon}」的历练预览或精力消耗。",
        )
        if weekly:
            remaining = read_weekly_remaining(fields)
            if remaining is None:
                raise RuntimeError("无法核对重案回顾本周剩余领奖次数。")
            if not remaining:
                self.report("本周重案回顾奖励已领完，跳过本项")
                nav.return_to_world(lambda image: bool(self.read_preview(image, dungeon)))
                return False
        chosen = self.choose_tier(fields, dungeon, tier)

        def still_available(image: np.ndarray) -> bool:
            choice = self.choose_tier(self.read_preview(image, dungeon), dungeon, tier)
            return choice.number == chosen.number and is_same_button(chosen.point, choice.point)

        if not still_available(nav.capture()):
            raise RuntimeError("历练阶级列表仍在变化，未进入历练。")
        self.report(f"选择「{dungeon}」第 {chosen.number} 阶")

        def selected(image: np.ndarray) -> Point | None:
            return self.selected_button(image, dungeon, chosen.number, weekly)

        if not selected(nav.capture()):
            nav.click_verified(chosen.point, still_available)
            nav.wait(0.7)
        button = nav.wait_for(selected, "未确认所选阶级或精力消耗，未进入历练。")
        self.start_challenge(button, selected)
        return True

    def start_challenge(self, button: Point, selected: Callable[[np.ndarray], Point | None]) -> None:
        nav = self.navigator

        def same_preview(image: np.ndarray) -> bool:
            return is_same_button(button, selected(image))

        nav.click_verified(button, same_preview)
        nav.wait(1.6)
        if not same_preview(nav.capture()):
            return
        self.report("仍在同一历练预览页，重新核对后再尝试进入一次")
        nav.click_verified(button, same_preview)
        nav.wait(2)
        if same_preview(nav.capture()):
            raise RuntimeError("仍停留在历练预览页，未开始战斗。")

    def ready_preview(self, image: np.ndarray, dungeon: str, weekly: bool) -> list[OCRResult] | None:
        fields = self.read_preview(image, dungeon)
        if read_price(fields) != (60 if weekly else 30) or not read_tiers(fields, dungeon):
            return None
        return fields
