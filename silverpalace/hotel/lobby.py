import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..navigation import GameNavigator
from ..training_pages import TrainingPages, read_near
from ..vision import find_text, has_keyed_prompt
from .options import HotelOptions, MERIT, RECOMMENDED_LEVELS, WINGS, WEEKLY_MAX
from .rewards import HotelRewards
from .rooms import Fields, check_notice, locate


def read_progress(fields: Fields) -> int | None:
    if not find_text(fields, "每周报酬") or not find_text(fields, "会员特权"):
        return None
    for item in fields:
        if item.box[0] > 125 or not 205 <= item.box[1] <= 235 or item.score < 0.85:
            continue
        match = re.fullmatch(r"([0-9]{1,4})/3000", "".join(item.text.split()))
        if match and int(match[1]) <= WEEKLY_MAX:
            return int(match[1])
    return None


def unlocked_tiers(fields: Fields, wing: str) -> tuple[int, ...]:
    if not find_text(fields, wing + "层级") or not find_text(fields, "通关周功绩"):
        return ()
    visible = locate(fields, 70, 633, 948, 675)
    tiers = tuple(i + 1 for i in range(5)
                  if any(c.label.startswith("难度") and abs(c.point[0] - 109 - 192 * i) < 30 for c in visible))
    return tiers if tiers == tuple(range(1, len(tiers) + 1)) else ()


def matches_tier(fields: Fields, options: HotelOptions, tier: int) -> bool:
    index = options.level_index(tier)
    level = f"等级{RECOMMENDED_LEVELS[index]}"
    merit = f"+{MERIT[index]}"
    return bool(
        read_near(fields, options.wing + "层级", 1015, 77, 25)
        and read_near(fields, level, 1218, 132, 18)
        and any(c.label.replace(",", "").replace(".", "") == merit for c in locate(fields, 1175, 182, 1260, 209))
    )


@dataclass
class HotelLobby:
    navigator: GameNavigator
    report: Callable[[str], None]

    def read(self, image: np.ndarray) -> Fields:
        fields = self.navigator.screen.read(image, (0, 0, 1280, 700))
        check_notice(fields)
        return fields

    def is_lobby(self, image: np.ndarray) -> bool:
        return read_progress(self.read(image)) is not None

    def progress(self) -> int:
        return self.navigator.wait_for(lambda f: read_progress(self.read(f)), "无法确认旅馆周功绩。", 30)

    def is_tab(self, image: np.ndarray) -> bool:
        fields = self.read(image)
        return bool(read_near(fields, "希尔伯特旅馆", 121, 51, 24) and find_text(fields, "积分兑换"))

    def at_hotel(self, image: np.ndarray) -> bool:
        screen = self.navigator.screen
        if not screen.in_world(image):
            return False
        label = screen.read(image, (685, 350, 165, 50))
        return has_keyed_prompt(screen, image, label, ("希尔伯特旅馆",))

    def has_tab(self, image: np.ndarray) -> bool:
        fields = self.read(image)
        return bool(find_text(fields, "待办事项") and read_near(fields, "希尔伯特旅馆", 634, 158, 30))

    def open(self) -> int:
        nav = self.navigator
        nav.wait_for_foreground(self.report)
        if not self.has_tab(nav.capture()):
            nav.wait_for_world()
            nav.screen.open_to_do_list()
        nav.wait_for(lambda f: self.has_tab(f) or None, "未找到希尔伯特旅馆入口。")
        nav.wait(1)
        if not self.is_tab(nav.capture()):
            nav.click_verified((634, 158), self.has_tab, already_reached=self.is_tab)
        nav.wait_for(lambda f: self.is_tab(f) or None, "未打开希尔伯特旅馆待办页。")
        energy = nav.wait_for(TrainingPages(nav, self.report).read_energy, "无法确定剩余精力。")
        nav.click_verified((390, 371), self.is_tab)
        nav.wait(2)
        self.enter_lobby()
        return energy

    def enter_lobby(self) -> None:
        nav = self.navigator
        nav.wait_for(lambda f: self.at_hotel(f) or None, "未找到旅馆马车交互提示。", 70)
        if not self.at_hotel(nav.capture()):
            raise RuntimeError("旅馆入口已改变。")
        nav.press_key(ord("F"), "F")
        self.progress()

    def leave(self) -> None:
        self.navigator.return_to_world(lambda f: not self.navigator.screen.in_world(f) and self.is_lobby(f))

    def collect_weekly(self, score: int) -> None:
        if score < 500:
            return
        self.navigator.click_verified((85, 208), lambda f: read_progress(self.read(f)) == score)
        self.collect_open_panel(score)

    def collect_open_panel(self, score: int) -> None:
        if HotelRewards(self.navigator).collect_weekly(score):
            self.report(f"已领取至 {score // 500 * 500} 功绩的每周报酬")
        self.progress()

    def return_from_visit(self, options: HotelOptions) -> None:
        def destination(image: np.ndarray) -> str | None:
            fields = self.read(image)
            if read_progress(fields) is not None:
                return "lobby"
            if unlocked_tiers(fields, options.wing) and read_near(fields, "登记入住", 1092, 657):
                return "tier"
            return None

        if self.navigator.wait_for(destination, "退房后未返回旅馆。", 80) == "tier":
            self.exit_tier_page(options)

    def exit_tier_page(self, options: HotelOptions) -> None:
        def on_page(frame: np.ndarray) -> bool:
            fields = self.read(frame)
            return bool(unlocked_tiers(fields, options.wing) and find_text(fields, "规则说明")
                        and not any(find_text(fields, label) for label in ("确认", "确定", "取消")))

        if on_page(self.navigator.capture()):
            self.navigator.click_verified((1231, 43), on_page)
            self.progress()

    def select(self, options: HotelOptions, score: int, remaining: int) -> int:
        nav = self.navigator
        nav.click_verified(WINGS[options.wing], self.is_lobby)
        nav.wait(1.6)
        try:
            return self.select_tier(options, score, remaining)
        except (TimeoutError, RuntimeError):
            self.exit_tier_page(options)
            raise

    def select_tier(self, options: HotelOptions, score: int, remaining: int) -> int:
        nav = self.navigator
        tiers = nav.wait_for(lambda f: unlocked_tiers(self.read(f), options.wing) or None, "无法确认层级难度。")
        tier = options.choose_tier(tiers, score, remaining)
        if not matches_tier(self.read(nav.capture()), options, tier):
            nav.click_verified((109 + (tier - 1) * 192, 651), lambda f: tier in unlocked_tiers(self.read(f), options.wing))
            nav.wait(1.2)
        fields = self.read(nav.capture())
        if not matches_tier(fields, options, tier):
            raise RuntimeError("旅馆推荐等级和周功绩与所选难度不符。")
        if read_near(fields, "配置阵容", 1092, 657):
            raise RuntimeError(
                f"旅馆「{options.wing}」难度 {tier} 阵容未配置完成。请在游戏内点击「配置阵容」，"
                "上阵 1 名主控角色和至少 1 名协战角色后重试。"
            )
        if read_near(fields, "自选奖励", 1092, 657):
            raise RuntimeError(f"旅馆「{options.wing}」难度 {tier} 需要先在游戏内选择奖励。")
        if not read_near(fields, "登记入住", 1092, 657):
            raise RuntimeError("未找到「登记入住」，请检查是否存在未结束的入住。")
        if remaining and not find_text(fields, "住宿激励"):
            raise RuntimeError("该难度没有可确认的住宿激励。")
        self.report(f"已选择{options.wing}难度 {tier}，使用旅馆已配置阵容")
        return tier

    def enter(self, options: HotelOptions, tier: int) -> None:
        def confirmed(image: np.ndarray) -> bool:
            fields = self.read(image)
            return bool(matches_tier(fields, options, tier) and read_near(fields, "登记入住", 1092, 657))

        self.navigator.click_verified((1092, 657), confirmed)
        self.navigator.wait(3)
