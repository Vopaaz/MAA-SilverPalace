from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..combat import Combat
from ..navigation import GameNavigator
from .lobby import HotelLobby
from .options import HotelOptions
from .rewards import panel_score
from .run import HotelRun, matches_active_room


@dataclass
class Hotel:
    navigator: GameNavigator
    report: Callable[[str], None]

    def __post_init__(self) -> None:
        self.combat = Combat(self.navigator, self.report)
        self.lobby = HotelLobby(self.navigator, self.report)

    def is_recoverable_page(self, image: np.ndarray) -> bool:
        return self.lobby.is_lobby(image) or self.lobby.has_tab(image)

    def run(self, options: HotelOptions) -> None:
        if options.weekly and options.claims == 0 and self.resume_weekly(options):
            return
        energy = self.lobby.open()
        score = self.lobby.progress()
        remaining = options.allowed_claims(energy)
        if options.weekly:
            self.lobby.collect_weekly(score)
        self.lobby.leave()
        if not options.should_enter(score, 0, remaining):
            self.report("本周功绩已满，跳过入住" if options.weekly else "精力不足一份，跳过入住")
            return
        with self.combat.simplified_mode():
            self.play_visits(options, remaining)

    def resume_weekly(self, options: HotelOptions) -> bool:
        nav = self.navigator
        nav.wait_for_foreground(self.report)
        image = nav.capture()
        if nav.screen.in_world(image) or self.lobby.has_tab(image):
            return False
        score = panel_score(self.lobby.read(image))
        if score is not None:
            self.report(f"当前已在每周报酬面板，周功绩 {score}/3000，只处理领奖")
            self.lobby.collect_open_panel(score)
            self.lobby.leave()
            self.combat.restore_pending()
            return True

        def active(frame: np.ndarray) -> bool | None:
            fields = self.lobby.read(frame)
            return matches_active_room(fields, options.wing, options.difficulty) or None

        nav.wait_for(active, "未能确认当前旅馆房间及层级，不自动开始新局。", 6)
        self.report("已确认当前入住，只续跑本局并领取每周报酬，不消耗精力")
        _, score = self.finish_visit(options, 0)
        self.lobby.collect_weekly(score)
        self.lobby.leave()
        self.combat.restore_pending()
        self.report(f"已完成当前入住，周功绩 {score}/3000")
        return True

    def finish_visit(self, options: HotelOptions, remaining: int) -> tuple[int, int]:
        visit = HotelRun(self.combat, remaining)
        after = visit.play()
        self.lobby.return_from_visit(options)
        score = self.lobby.progress()
        if visit.defeated is True:
            if options.weekly:
                self.lobby.collect_weekly(score)
            self.lobby.leave()
            raise RuntimeError(f"旅馆战斗失败，已结算并返回主世界，周功绩 {score}/3000。")
        return after, score

    def play_visits(self, options: HotelOptions, budget: int) -> None:
        self.lobby.enter_lobby()
        remaining = budget
        score = self.lobby.progress()
        completed = 0
        while options.should_enter(score, completed, remaining):
            self.report(f"准备第 {completed + 1} 局，周功绩 {score}/3000，还可领取 {remaining} 份住宿激励")
            tier = self.lobby.select(options, score, remaining)
            self.lobby.enter(options, tier)
            after, updated = self.finish_visit(options, remaining)
            completed += 1
            self.report(f"已完成 {completed} 局，周功绩 {updated}/3000")
            if options.weekly:
                self.lobby.collect_weekly(updated)
            if (options.weekly and updated <= score) or (not options.weekly and after >= remaining):
                raise RuntimeError("本局未确认到目标进度，停止重复入住。")
            score, remaining = updated, after
        self.lobby.leave()
