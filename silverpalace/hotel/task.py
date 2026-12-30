from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..combat import Combat
from ..navigation import GameNavigator
from .lobby import HotelLobby, is_tier_page
from .options import WEEKLY_MAX, HotelOptions
from .rewards import panel_score
from .run import (
    HotelRun, can_move, has_room_objective, has_room_progress, matches_active_room, read_room_hud, tier_center_x,
)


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
        if self.resume_visit(options):
            return
        energy = self.lobby.open()
        score = self.lobby.progress()
        remaining = options.allowed_claims(energy)
        self.lobby.collect_weekly(score)
        self.lobby.leave()
        if not options.should_enter(score, 0, remaining):
            self.report("本周功绩已满，跳过入住" if options.run_limit == "weekly" and score >= WEEKLY_MAX else "精力不足一份，跳过入住")
            self.combat.restore_pending()
            return
        with self.combat.simplified_mode():
            self.lobby.enter_lobby()
            self.play_visits(options, remaining)

    def resume_visit(self, options: HotelOptions) -> bool:
        nav = self.navigator
        nav.wait_for_foreground(self.report)
        image = nav.capture()
        if nav.screen.in_world(image) or self.lobby.has_tab(image):
            return False
        fields = self.lobby.read(image)
        if is_tier_page(fields, options.wing):
            self.report("当前在难度页，返回大厅检查每周报酬，不重新入住")
            self.lobby.exit_tier_page(options)
            self.lobby.collect_weekly(self.lobby.progress())
            self.lobby.leave()
            self.combat.restore_pending()
            return True
        score = panel_score(fields)
        if score is not None:
            self.report(f"当前已在每周报酬面板，周功绩 {score}/3000，只处理领奖")
            self.lobby.collect_open_panel(score)
            self.lobby.leave()
            self.combat.restore_pending()
            return True
        in_room = has_room_progress(fields) or can_move(fields)
        if not in_room and (options.claims != 0 or not matches_active_room(fields, options.wing, options.difficulty)):
            return False

        def active(frame: np.ndarray) -> bool | None:
            fields = self.lobby.read(frame)
            if options.claims == 0 and matches_active_room(fields, options.wing, options.difficulty, frame):
                return True
            fields = read_room_hud(nav.screen, frame, fields)
            if has_room_objective(fields):
                right = tier_center_x(options.wing) + 16
                tier = nav.screen.read(frame, (24, 154, right - 24, 28), line=True)
                if matches_active_room([*fields, *tier], options.wing, options.difficulty, frame):
                    return True
            return None

        nav.wait_for(active, "未能确认当前旅馆房间及层级，不自动开始新局。", 6)
        budget = options.allowed_claims(240)
        self.report(f"已确认当前入住，继续本局，最多领取 {budget} 份住宿激励")
        remaining, score = self.finish_visit(options, budget)
        self.report("已完成当前入住，计入第 1 局")
        self.lobby.collect_weekly(score)
        if remaining and options.should_enter(score, 1, remaining):
            self.lobby.leave()
            remaining = min(remaining, options.allowed_claims(self.lobby.open()))
        self.play_visits(options, remaining, completed=1, score=score)
        self.combat.restore_pending()
        return True

    def finish_visit(self, options: HotelOptions, remaining: int) -> tuple[int, int]:
        visit = HotelRun(self.combat, remaining)
        after = visit.play()
        self.lobby.return_from_visit(options)
        score = self.lobby.progress()
        if visit.defeated is True:
            self.lobby.collect_weekly(score)
            self.lobby.leave()
            raise RuntimeError("旅馆战斗失败，已结算并返回主世界。")
        return after, score

    def play_visits(self, options: HotelOptions, remaining: int, completed: int = 0, score: int | None = None) -> None:
        if score is None:
            score = self.lobby.progress()
        while options.should_enter(score, completed, remaining):
            self.report(f"准备第 {completed + 1} 局，周功绩 {score}/3000，还可领取 {remaining} 份住宿激励")
            if options.wing == "auto":
                plan, tier = self.lobby.select_best_wing(options, score)
            else:
                plan, tier = options, self.lobby.select(options, score)
            self.lobby.enter(plan, tier)
            after, updated = self.finish_visit(plan, remaining)
            completed += 1
            self.report(f"已完成 {completed} 局，周功绩 {updated}/3000，本局领取 {remaining - after} 份住宿激励")
            if updated // 500 > score // 500:
                self.lobby.collect_weekly(updated)
            stalled = (options.run_limit == "weekly" and updated <= score
                       or options.run_limit == "unlimited" and after >= remaining)
            if stalled and options.should_enter(updated, completed, after):
                self.lobby.leave()
                raise RuntimeError("本局未确认到目标进度，停止重复入住。")
            score, remaining = updated, after
        self.lobby.leave()
