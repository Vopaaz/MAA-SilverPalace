import re
from dataclasses import dataclass, replace
from typing import Literal


WINGS = {"辉煌岁月": (820, 653), "窃语与秘辛": (1023, 603), "摩登时代": (1163, 537)}
WEEKLY_MAX = 3000
ENERGY_COST = 60
RECOMMENDED_LEVELS = (20, 30, 40, 50, 60, 80)
MERIT = (200, 500, 1000, 1000, 1500, 1500)
TIER_NUMERALS = ("I", "II", "III", "IV", "V", "VI")


def get_level_offset(wing: str) -> int:
    return 0 if wing == "辉煌岁月" else 1


def parse_count(value: str) -> int:
    if not re.fullmatch("[1-9][0-9]{0,3}", value):
        raise ValueError("旅馆局数和领取份数必须为正整数。")
    return int(value)


@dataclass(frozen=True)
class HotelOptions:
    wing: str
    difficulty: str
    run_limit: int | Literal["weekly", "unlimited"]
    claims: int | None
    stop_after_claims: bool

    @classmethod
    def from_params(cls, params: dict) -> "HotelOptions":
        keys = ("wing", "difficulty", "run_limit", "claims")
        if not isinstance(params, dict) or not all(isinstance(params.get(key), str) for key in keys):
            raise ValueError("旅馆配置不完整，请重新启动助手并检查配置。")
        wing, difficulty, limit, claims = (params[key] for key in keys)
        if wing != "auto" and wing not in WINGS:
            raise ValueError("旅馆层级无效。")
        if difficulty not in ("auto", "highest", "lowest") and not re.fullmatch("[1-6]", difficulty):
            raise ValueError("旅馆难度无效。")
        stop = params.get("stop_after_claims")
        if not isinstance(stop, bool) or stop and claims == "off":
            raise ValueError("按精力用量结束任务时必须开启领取住宿奖励。")
        if limit == "unlimited" and not stop:
            raise ValueError("无上限时必须在达成精力用量后结束任务。")
        run_limit = limit if limit in ("weekly", "unlimited") else parse_count(limit)
        shares = None if claims == "all" else 0 if claims == "off" else parse_count(claims)
        return cls(wing, difficulty, run_limit, shares, stop)

    def allowed_claims(self, energy: int) -> int:
        available = energy // ENERGY_COST
        return available if self.claims is None else min(available, self.claims)

    def should_enter(self, score: int, completed: int, remaining: int) -> bool:
        if self.stop_after_claims and remaining <= 0:
            return False
        if self.run_limit == "weekly":
            return score < WEEKLY_MAX
        return self.run_limit == "unlimited" or completed < self.run_limit

    def for_wing(self, wing: str) -> "HotelOptions":
        return replace(self, wing=wing)

    def priority(self, tier: int, score: int) -> tuple[int, int]:
        index = tier - 1 + get_level_offset(self.wing)
        return min(WEEKLY_MAX - score, MERIT[index]), -RECOMMENDED_LEVELS[index]

    def rank_tiers(self, unlocked: tuple[int, ...], score: int) -> tuple[int, ...]:
        if not unlocked:
            raise RuntimeError("无法确认旅馆已解锁难度。")
        if self.difficulty.isdecimal():
            tier = int(self.difficulty)
            if tier not in unlocked:
                return ()
            return (tier,)
        if self.difficulty == "lowest":
            return (min(unlocked),)
        if self.difficulty == "highest":
            return (max(unlocked),)
        return tuple(sorted(unlocked, key=lambda tier: self.priority(tier, score), reverse=True))
