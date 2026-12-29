from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .combat import Combat, CombatSettings
from .navigation import GameNavigator
from .training_options import DUNGEON_CATEGORIES, TrainingOptions
from .training_pages import TrainingPages
from .training_rewards import TrainingRewards
from .training_route import TrainingRoute
from .training_stage import TrainingStage


@dataclass(frozen=True)
class TrainingPlan:
    dungeon: str
    energy: int
    multiplier: int

    @property
    def weekly(self) -> bool:
        return DUNGEON_CATEGORIES[self.dungeon] == "重案回顾"

    @property
    def cost(self) -> int:
        return (60 if self.weekly else 30) * self.multiplier

    @classmethod
    def create(cls, dungeon: str, energy: int, remaining: int | None, follow: bool) -> "TrainingPlan | None":
        weekly = DUNGEON_CATEGORIES[dungeon] == "重案回顾"
        if energy < (60 if weekly else 30) or remaining == 0:
            return None
        double = not weekly and not follow and energy >= 60 and (remaining is None or remaining >= 2)
        return cls(dungeon, energy, 2 if double else 1)


class Training:
    def __init__(self, navigator: GameNavigator, report: Callable[[str], None]):
        self.navigator = navigator
        self.report = report
        self.pages = TrainingPages(navigator, report)
        self.route = TrainingRoute(navigator, report)
        self.combat = Combat(navigator, report)
        self.stage = TrainingStage(navigator, report)
        self.rewards = TrainingRewards(navigator, report)
        self.destination: str | None = None

    def is_recoverable_page(self, image: np.ndarray) -> bool:
        if self.pages.is_training(image) or CombatSettings(self.navigator).is_settings(image):
            return True
        if not self.destination:
            return False
        return bool(self.stage.read_preview(image, self.destination) or self.route.read_map(image, self.destination))

    def run(self, options: TrainingOptions) -> None:
        self.pages.open()
        plan = self.choose_plan(options, options.claims)
        self.navigator.return_to_world(self.pages.is_training)
        if not plan:
            return
        with self.combat.simplified_mode():
            self.run_challenges(options, plan)

    def choose_plan(self, options: TrainingOptions, remaining: int | None) -> TrainingPlan | None:
        energy = self.navigator.wait_for(self.pages.read_energy, "无法确认剩余精力。")
        if energy < 30:
            self.report("精力不足，已跳过历练")
            return None
        dungeon = self.pages.select_dungeon(options.dungeon)
        if not dungeon:
            return None
        plan = TrainingPlan.create(dungeon, energy, remaining, options.dungeon is None)
        if not plan:
            self.report(f"当前精力 {energy}，不足以领取「{dungeon}」奖励，已跳过")
        return plan

    def run_challenges(self, options: TrainingOptions, initial: TrainingPlan) -> None:
        remaining = min(options.claims or initial.energy // 30, initial.energy // 30)
        completed = 0
        while remaining > 0:
            world = self.navigator.capture()
            self.pages.open()
            plan = self.choose_plan(options, remaining)
            if not plan:
                self.navigator.return_to_world(self.pages.is_training)
                break
            if not self.run_challenge(plan, options.tier, world):
                break
            completed += plan.multiplier
            remaining -= plan.multiplier
            self.report(f"已领取 {completed} 份历练奖励")
        self.report(f"本次历练共领取 {completed} 份奖励")

    def run_challenge(self, plan: TrainingPlan, tier: int | None, world: np.ndarray) -> bool:
        self.report(f"前往「{plan.dungeon}」，预计消耗 {plan.cost} 精力")
        self.destination = plan.dungeon
        if self.route.is_near_entrance(world, plan.dungeon):
            self.report("当前已面向目标历练入口，正在复核位置")
            self.navigator.return_to_world(self.pages.is_training)
            self.route.enter_from_world(plan.dungeon)
        else:
            self.pages.go_to(plan.dungeon)
            self.route.open_stage(plan.dungeon)
        if not self.stage.enter(plan.dungeon, tier, plan.weekly):
            return False
        self.combat.fight()
        energy_before_claim = self.rewards.claim(plan.multiplier, plan.cost)
        self.pages.return_after_settlement(plan.dungeon)
        self.destination = None
        self.verify_spend(energy_before_claim, plan.cost)
        return True

    def verify_spend(self, energy_before_claim: int, cost: int) -> None:
        self.pages.open()
        energy = self.navigator.wait_for(self.pages.read_energy, "结算后无法确认剩余精力。")
        self.navigator.return_to_world(self.pages.is_training)
        spent = energy_before_claim - energy
        if not cost - 2 <= spent <= cost:
            raise RuntimeError(f"结算精力变化异常，预计消耗 {cost}，实际减少 {spent}，停止重复挑战。")
        self.report(f"结算后剩余精力 {energy}")
