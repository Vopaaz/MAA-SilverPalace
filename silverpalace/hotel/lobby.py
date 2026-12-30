import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..navigation import GameNavigator
from ..training_pages import TrainingPages, read_near
from ..vision import Point, find_text, has_keyed_prompt, is_same_button
from .options import HotelOptions, MERIT, RECOMMENDED_LEVELS, WINGS, WEEKLY_MAX, get_level_offset
from .rewards import HotelRewards, is_weekly_panel
from .rooms import Fields, check_notice, locate, read_tier_number


class TierUnavailable(RuntimeError):
    pass


def identify_lobby(fields: Fields) -> str | None:
    if is_weekly_panel(fields):
        return "weekly"
    if find_text(fields, "每周报酬") and find_text(fields, "会员特权"):
        return "lobby"
    return None


def read_progress(fields: Fields) -> int | None:
    if identify_lobby(fields) != "lobby":
        return None
    parts = sorted((item for item in fields if item.box[0] <= 125 and 205 <= item.box[1] <= 235
                    and item.score >= 0.8), key=lambda item: item.box[0])
    if not parts or parts[0].score < 0.85:
        return None
    text = "".join("".join(item.text.split()) for item in parts)
    match = re.fullmatch(r"([0-9]{1,4})/{1,2}3000", text)
    return int(match[1]) if match and int(match[1]) <= WEEKLY_MAX else None


def is_tier_page(fields: Fields, wing: str) -> bool:
    if wing == "auto":
        return any(is_tier_page(fields, name) for name in WINGS)
    if not find_text(fields, "规则说明") or any(find_text(fields, label) for label in ("确认", "确定", "取消")):
        return False
    if not read_near(fields, wing + "层级", 1015, 77, 25):
        return False
    details = read_near(fields, "推荐队伍等级", 1002, 132) and read_near(fields, "通关会员印章", 1002, 174)
    lineup = read_near(fields, "配置阵容", 978, 538) and read_near(fields, "主控角色", 998, 617)
    return bool(details or lineup)


def read_selected_tier(fields: Fields, wing: str) -> int | None:
    if not read_near(fields, wing + "层级", 1015, 77, 25):
        return None
    levels = [index for index, level in enumerate(RECOMMENDED_LEVELS)
              if read_near(fields, f"等级{level}", 1218, 132, 18)]
    if len(levels) != 1 or levels[0] < get_level_offset(wing):
        return None
    index = levels[0]
    tier = index + 1 - get_level_offset(wing)
    merits = {c.label.replace(",", "").replace(".", "") for c in locate(fields, 1175, 182, 1260, 209)
              if c.label.startswith("+")}
    if merits or find_text(fields, "通关周功绩"):
        return tier if merits == {f"+{MERIT[index]}"} else None
    labels = (c.label.removeprefix("难度") for c in locate(fields, 950, 90, 1060, 111) if c.label.startswith("难度"))
    return tier if any(read_tier_number(label) == tier for label in labels) else None


def find_resume_button(fields: Fields) -> Point | None:
    if not read_near(fields, "终止并结算", 1010, 657):
        return None
    return read_near(fields, "续订客房", 1157, 657)


def find_entry_button(fields: Fields, options: HotelOptions, tier: int) -> Point | None:
    if not matches_tier(fields, options, tier):
        return None
    return find_resume_button(fields) or read_near(fields, "登记入住", 1092, 657)


def unlocked_tiers(fields: Fields, wing: str) -> tuple[int, ...]:
    on_page = is_tier_page(fields, wing)
    if not on_page and not (find_text(fields, wing + "层级") and find_text(fields, "通关周功绩")):
        return ()
    visible = [c.point[0] for c in locate(fields, 70, 633, 948, 675) if c.label.startswith("难度")]
    tabs = {i + 1 for i in range(5) if any(abs(x - 109 - 192 * i) < 30 for x in visible)}
    if on_page and (find_resume_button(fields) or any(
        read_near(fields, label, 1092, 657) for label in ("登记入住", "配置阵容", "自选奖励")
    )):
        if selected := read_selected_tier(fields, wing):
            tabs.add(selected)
    tiers = tuple(sorted(tabs))
    return tiers if tiers == tuple(range(1, len(tiers) + 1)) else ()


def matches_tier(fields: Fields, options: HotelOptions, tier: int) -> bool:
    return read_selected_tier(fields, options.wing) == tier


@dataclass
class HotelLobby:
    navigator: GameNavigator
    report: Callable[[str], None]

    def read(self, image: np.ndarray) -> Fields:
        fields = self.navigator.screen.read(image, (0, 0, 1280, 700))
        check_notice(fields)
        if read_near(fields, "推荐队伍等级", 1002, 132):
            for wing in WINGS:
                if is_tier_page(fields, wing) and read_selected_tier(fields, wing) is None:
                    return [*fields, *self.navigator.screen.read(image, (950, 86, 70, 32), line=True)]
        return fields

    def is_lobby(self, image: np.ndarray) -> bool:
        return identify_lobby(self.read(image)) == "lobby"

    def wait_for_lobby(self) -> None:
        nav = self.navigator
        page = nav.wait_for(lambda f: identify_lobby(self.read(f)), "未确认旅馆大厅。", 30)
        if page == "weekly":
            if is_weekly_panel(self.read(nav.capture())):
                self.report("已打开每周报酬面板，先返回旅馆大厅")
                nav.press_escape()
                nav.wait(1)
            nav.wait_for(lambda f: self.is_lobby(f) or None, "未能从每周报酬返回旅馆大厅。")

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
        image = nav.capture()
        if not self.has_tab(image):
            if not nav.screen.in_world(image) and identify_lobby(self.read(image)):
                self.wait_for_lobby()
                self.leave()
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
        nav.wait(1)
        if not self.at_hotel(nav.capture()):
            raise RuntimeError("旅馆入口已改变。")
        nav.press_key(ord("F"), "F")
        nav.wait(3)
        if self.at_hotel(nav.capture()):
            self.report("仍在旅馆马车旁，重新确认入口")
            nav.wait(0.5)
            if self.at_hotel(nav.capture()):
                nav.press_key(ord("F"), "F")
        self.wait_for_lobby()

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
            if panel := identify_lobby(fields):
                return panel
            if is_tier_page(fields, options.wing):
                return "tier"
            return None

        page = self.navigator.wait_for(destination, "退房后未返回旅馆。", 80)
        if page == "tier":
            self.exit_tier_page(options)
        elif page == "weekly":
            self.wait_for_lobby()

    def exit_tier_page(self, options: HotelOptions) -> None:
        def on_page(frame: np.ndarray) -> bool:
            return is_tier_page(self.read(frame), options.wing)

        if on_page(self.navigator.capture()):
            self.navigator.click_verified((1231, 43), on_page)
            self.wait_for_lobby()

    def select_best_wing(self, options: HotelOptions, score: int) -> tuple[HotelOptions, int]:
        candidates = []
        for wing in WINGS:
            plan = options.for_wing(wing)
            try:
                tier = self.select(plan, score)
            except TierUnavailable as error:
                self.report(str(error))
                continue
            if find_resume_button(self.read(self.navigator.capture())):
                return plan, tier
            candidates.append((plan, tier))
            self.exit_tier_page(plan)
        if not candidates:
            raise RuntimeError("没有可入住的旅馆层级，请检查解锁情况和阵容。")
        plan, tier = max(candidates, key=lambda item: item[0].priority(item[1], score))
        return plan, self.select(plan, score, required_tier=tier)

    def select(self, options: HotelOptions, score: int, *, required_tier: int | None = None) -> int:
        nav = self.navigator
        nav.click_verified(WINGS[options.wing], self.is_lobby)
        nav.wait(1.6)
        try:
            return self.select_tier(options, score, required_tier=required_tier)
        except (TimeoutError, RuntimeError) as error:
            if isinstance(error, TimeoutError) and self.is_lobby(nav.capture()):
                raise TierUnavailable(f"未能打开「{options.wing}」层级。") from error
            self.exit_tier_page(options)
            raise

    def select_tier(self, options: HotelOptions, score: int, *, required_tier: int | None = None) -> int:
        nav = self.navigator
        tiers = nav.wait_for(lambda f: unlocked_tiers(self.read(f), options.wing) or None, "无法确认层级难度。")
        ranked = options.rank_tiers(tiers, score)
        if not ranked:
            raise TierUnavailable(f"「{options.wing}」指定旅馆难度未解锁。")
        if required_tier is not None:
            if required_tier not in ranked:
                raise RuntimeError("旅馆可选难度已改变，未入住。")
            ranked = (required_tier,)
        current = self.read(nav.capture())
        if find_resume_button(current):
            selected = read_selected_tier(current, options.wing)
            if selected is None:
                raise RuntimeError("无法确认已入住的旅馆难度，未终止入住。")
            if selected not in ranked:
                raise RuntimeError(f"已入住难度 {selected}，本次选择了不同难度 {ranked[0]}，未终止入住。")
            return selected
        for tier in ranked:
            try:
                self.verify_tier(options, tier)
                return tier
            except TierUnavailable as error:
                if tier == ranked[-1]:
                    raise
                self.report(str(error))
        raise RuntimeError("未能确认可入住的难度。")

    def verify_tier(self, options: HotelOptions, tier: int) -> None:
        nav = self.navigator
        if not matches_tier(self.read(nav.capture()), options, tier):
            nav.click_verified((109 + (tier - 1) * 192, 651), lambda f: tier in unlocked_tiers(self.read(f), options.wing))
            nav.wait(1.2)
        fields = self.read(nav.capture())
        selected = read_selected_tier(fields, options.wing)
        if selected != tier:
            current = f"当前难度为 {selected}" if selected else "未能核对难度标记和推荐等级"
            raise RuntimeError(f"旅馆「{options.wing}」目标难度 {tier}，{current}，未入住。")
        if read_near(fields, "配置阵容", 1092, 657):
            raise TierUnavailable(
                f"旅馆「{options.wing}」难度 {tier} 阵容未配置完成。请在游戏内点击「配置阵容」，"
                "上阵 1 名主控角色和至少 1 名协战角色后重试。"
            )
        if read_near(fields, "自选奖励", 1092, 657):
            raise TierUnavailable(f"旅馆「{options.wing}」难度 {tier} 需要先在游戏内选择奖励。")
        if not find_entry_button(fields, options, tier):
            raise RuntimeError("未找到可核对的「登记入住」或「续订客房」。")

    def enter(self, options: HotelOptions, tier: int) -> None:
        fields = self.read(self.navigator.capture())
        button = find_entry_button(fields, options, tier)
        if not button:
            raise RuntimeError("旅馆入住按钮已改变。")
        self.report(f"已选择{options.wing}难度 {tier}，使用旅馆已配置阵容")
        if find_resume_button(fields):
            self.report("已确认层级与难度匹配，续订客房并继续本局")

        def confirmed(image: np.ndarray) -> bool:
            return is_same_button(button, find_entry_button(self.read(image), options, tier))

        self.navigator.click_verified(button, confirmed)
        self.navigator.wait(3)
