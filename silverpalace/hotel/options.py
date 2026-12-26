import re
from dataclasses import dataclass


WINGS = {"辉煌岁月": (820, 653), "窃语与秘辛": (1023, 603), "摩登时代": (1163, 537)}
WEEKLY_MAX = 3000
ENERGY_COST = 60
RECOMMENDED_LEVELS = (20, 30, 40, 50, 60, 80)
MERIT = (200, 500, 1000, 1000, 1500, 1500)


def parse_count(value: str) -> int | None:
    if value == "all":
        return None
    if not re.fullmatch("[1-9][0-9]{0,3}", value):
        raise ValueError("旅馆局数和领取份数必须为正整数。")
    return int(value)


@dataclass(frozen=True)
class HotelOptions:
    weekly: bool
    runs: int | None
    wing: str
    difficulty: str
    claims: int | None

    @classmethod
    def from_params(cls, params: dict) -> "HotelOptions":
        keys = ("goal", "runs", "wing", "difficulty", "claims")
        if not isinstance(params, dict) or not all(isinstance(params.get(key), str) for key in keys):
            raise ValueError("旅馆配置不完整。")
        goal, runs, wing, difficulty, claims = (params[key] for key in keys)
        if goal not in ("weekly", "books") or wing not in WINGS:
            raise ValueError("旅馆目标或层级无效。")
        if difficulty not in ("auto", "highest", "lowest") and not re.fullmatch("[1-6]", difficulty):
            raise ValueError("旅馆难度无效。")
        if goal == "books" and (claims == "off" or runs != "all"):
            raise ValueError("刷取启示需要指定精力用量，不设置局数。")
        return cls(goal == "weekly", parse_count(runs), wing, difficulty,
                   0 if claims == "off" else parse_count(claims))

    def allowed_claims(self, energy: int) -> int:
        available = energy // ENERGY_COST
        return available if self.claims is None else min(available, self.claims)

    def should_enter(self, score: int, completed: int, remaining: int) -> bool:
        if self.weekly:
            return score < WEEKLY_MAX and (self.runs is None or completed < self.runs)
        return remaining > 0

    def level_index(self, tier: int) -> int:
        return tier - 1 if self.wing == "辉煌岁月" else tier

    def choose_tier(self, unlocked: tuple[int, ...], score: int, remaining: int) -> int:
        if not unlocked:
            raise RuntimeError("无法确认旅馆已解锁难度。")
        if self.difficulty.isdecimal():
            tier = int(self.difficulty)
            if tier not in unlocked:
                raise RuntimeError("指定旅馆难度未解锁。")
            return tier
        if self.difficulty == "lowest":
            return min(unlocked)
        if self.difficulty == "highest" or remaining:
            return max(unlocked)
        return max(unlocked, key=lambda t: (min(WEEKLY_MAX - score, MERIT[self.level_index(t)]), -t))
