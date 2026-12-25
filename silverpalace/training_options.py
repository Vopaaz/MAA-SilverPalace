import re
from dataclasses import dataclass


DUNGEON_CATEGORIES = {
    "实战锻炼": "日常筹备",
    "动机分析": "日常筹备",
    "资金筹集": "日常筹备",
    "燃烧实验": "潜质探索",
    "凝结实验": "潜质探索",
    "电激实验": "潜质探索",
    "重力实验": "潜质探索",
    "辐射实验": "潜质探索",
    "纯化实验": "潜质探索",
    "腐化实验": "潜质探索",
    "狼王的狩猎": "行装整顿",
    "督察的管制": "行装整顿",
    "乱党的骚动": "行装整顿",
    "滚石的炮火": "行装整顿",
    "异国的挑战": "行装整顿",
    "骑士的决斗": "行装整顿",
    "飞驰的灯影": "行装整顿",
    "逃犯的计谋": "行装整顿",
    "英雄的道路": "手法积累",
    "护卫的刚韧": "手法积累",
    "凶手的执意": "手法积累",
    "亡者的谕示": "手法积累",
    "救星的援手": "手法积累",
    "证人的裁决": "手法积累",
    "永恒与瞬息": "重案回顾",
    "告别与焚毁": "重案回顾",
}


@dataclass(frozen=True)
class TrainingOptions:
    dungeon: str | None
    tier: int | None
    claims: int | None

    @classmethod
    def from_params(cls, options: dict) -> "TrainingOptions":
        if not isinstance(options, dict):
            raise ValueError("历练参数格式错误。")
        dungeon = options.get("dungeon")
        tier = options.get("tier")
        claims = options.get("claims")
        if not isinstance(dungeon, str) or (dungeon and dungeon not in DUNGEON_CATEGORIES):
            raise ValueError("请指定有效的历练副本或选择跟随培养目标。")
        if type(tier) is not int or not 0 <= tier <= 6:
            raise ValueError("请指定一至六阶或选择最高已解锁。")
        if isinstance(claims, str) and re.fullmatch(r"[1-9][0-9]*", claims):
            claims = int(claims)
        if type(claims) is not int or claims < 0:
            raise ValueError("请填写正整数份数或选择用尽剩余精力。")
        return cls(dungeon or None, tier or None, claims or None)
