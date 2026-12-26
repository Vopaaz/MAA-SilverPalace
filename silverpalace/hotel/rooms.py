import re
from dataclasses import dataclass
from typing import Sequence

from maa.define import OCRResult

from ..training_pages import read_near
from ..vision import Point, find_text


Fields = Sequence[OCRResult]
BATTLES = ("战斗", "精英战斗", "首领战斗", "战斗无尽", "无伤战斗")
DOORS = (*BATTLES, "补给商店", "随机事件")
CARDS = ("催化剂选择", "礼宾卡选择", "纪念品选择")


@dataclass(frozen=True)
class Choice:
    label: str
    point: Point


def locate(fields: Fields, left: int, top: int, right: int, bottom: int) -> tuple[Choice, ...]:
    return tuple(
        Choice("".join(field.text.split()), (x, y))
        for field in fields if field.score >= 0.68 and field.text.strip()
        for origin_x, origin_y, width, height in [field.box]
        for x, y in [(origin_x + width // 2, origin_y + height // 2)]
        if left <= x <= right and top <= y <= bottom
    )


def is_defeat(fields: Fields) -> bool:
    return bool(read_near(fields, "战斗失败", 639, 159)
                and read_near(fields, "终止并结算", 470, 657)
                and read_near(fields, "重新挑战", 809, 657)
                and any("催化剂" in c.label and "礼宾卡" in c.label for c in locate(fields, 480, 220, 800, 295)))


def check_notice(fields: Fields) -> None:
    blocked = ("补充精力", "购买精力", "兑换精力", "反应釜晶体", "充值", "支付", "破幕", "是否退出", "是否放弃",
               "放弃本次", "重新入住", "复活", "挑战失败", "全队阵亡")
    if any(term in field.text.replace(" ", "") for field in fields if field.score >= 0.5 for term in blocked):
        raise RuntimeError("旅馆出现失败、消费或额外确认提示，停止操作。")
    if any("战斗失败" in c.label for c in locate(fields, 0, 0, 1280, 700)) and not is_defeat(fields):
        raise RuntimeError("战斗失败，无法确认旅馆结算入口。")


def read_room(fields: Fields) -> tuple[int, int] | None:
    parts = sorted(locate(fields, 20, 98, 90, 126), key=lambda c: c.point)
    match = re.fullmatch(r"(\d{1,2})/(8|12|13)", "".join(c.label for c in parts))
    if match and 1 <= int(match[1]) <= int(match[2]):
        return int(match[1]), int(match[2])
    return None


def read_objective(fields: Fields) -> str:
    return "".join(c.label for c in sorted(locate(fields, 30, 187, 255, 217), key=lambda c: c.point))


def normalize_door(choice: Choice) -> Choice:
    return Choice(re.sub(r"[·•.・-]", "", choice.label), choice.point)


def find_door(fields: Fields) -> Choice | None:
    vendor = any("生命值" in c.label for c in locate(fields, 10, 205, 1260, 440))
    candidates = tuple(map(normalize_door, locate(fields, 30, 8, 1250, 450)))
    doors = [c for c in candidates if c.label in DOORS and not (c.point[0] < 270 and c.point[1] < 185)
             and not (vendor and c.label == "补给商店")]
    if not doors and not vendor:
        doors = [Choice("补给商店", c.point) for c in candidates if c.label.startswith("补给")
                 and c.point[0] > 270 and c.point[1] < 295]
    return min(doors, key=lambda c: (DOORS.index(c.label), abs(c.point[0] - 640)), default=None)


def find_interaction(fields: Fields) -> str | None:
    for choice in locate(fields, 680, 354, 885, 396):
        text = choice.label.lstrip("F|丨")
        if text in ("开启战斗", "开启事件", "领取奖励", "退房离店"):
            return text
    return None


def card_page(fields: Fields) -> str | None:
    return next((name for name in CARDS if find_text(fields, name)), None)


def provides_sustain(text: str) -> bool:
    if any(term in text for term in ("治疗效果降低", "失去护盾", "消耗生命值", "生命值降低")):
        return False
    return any(term in text for term in ("持续治疗", "获得护盾", "恢复生命值", "回复生命值", "生命值恢复"))


def rate_card(text: str, need_sustain: bool) -> int:
    rewards = (("攻击力提升", 12), ("普攻", 9), ("真实", 5), ("伤害提升", 6), ("暴击", 5),
               ("协战", -2), ("化解成功", -3), ("生命值降低", -8), ("生命值全满时", -12))
    upgrade = 13 if re.search(r"Lv\d.?.?Lv", text) else 0
    sustain = (28 if need_sustain else 4) if provides_sustain(text) else 0
    return sum(points for term, points in rewards if term in text) + upgrade + sustain


def card_description(fields: Fields, x: int) -> str:
    words = locate(fields, x - 132, 265, x + 132, 480)
    return "".join(c.label for c in sorted(words, key=lambda c: c.point[1]))


def choose_card(fields: Fields, need_sustain: bool = True) -> Choice | None:
    page = card_page(fields)
    if not page:
        return None
    cards = []
    for x in (335, 640, 945):
        description = card_description(fields, x)
        if len(description) > 4:
            cards.append((rate_card(description, need_sustain), Choice(page, (x, 303))))
    return max(cards, key=lambda item: item[0])[1] if cards else None


def can_confirm_card(fields: Fields) -> bool:
    return any(c.label in ("F确认", "确认") for c in locate(fields, 1110, 638, 1175, 681))


def is_event_dialogue(fields: Fields) -> bool:
    return bool(read_room(fields) and find_text(fields, "进度") and find_text(fields, "随机事件")
                and locate(fields, 380, 550, 565, 579) and locate(fields, 390, 580, 925, 635))


def choose_event_answer(lines: tuple[Choice, ...], options: tuple[Choice, ...]) -> Choice | None:
    dialogue = "".join(c.label for c in sorted(lines, key=lambda c: c.point))
    labels = {c.label for c in options}
    if "投资建议" in dialogue and {"低风险的债券", "中风险的指数", "高风险的期货"} <= labels:
        return next(c for c in options if c.label == "低风险的债券")
    if "是不是很奇怪" in dialogue and {"确实奇怪", "不奇怪"} <= labels:
        return next(c for c in options if c.label == "确实奇怪")
    return None


def choose_dialogue(fields: Fields) -> Choice | None:
    speakers = locate(fields, 380, 550, 565, 579)
    lines = locate(fields, 390, 580, 925, 635)
    if not read_room(fields) or not speakers or not lines:
        return None
    options = locate(fields, 840, 185, 1170, 525)
    if not options:
        return Choice(speakers[0].label, (640, 595))
    hazards = ("消耗", "失去", "支付", "花费", "扣除", "购买", "兑换", "交出", "献出", "牺牲", "精力", "放弃入住")
    unsafe_rows = [c.point[1] for c in options if any(h in c.label for h in hazards)]
    if is_event_dialogue(fields) and not unsafe_rows:
        if answer := choose_event_answer(lines, options):
            return answer
    preferred = ("拒绝开门", "离开", "免费", "直接获得", "继续前进", "继续")
    for label in preferred:
        for choice in options:
            if choice.label.startswith(label) and all(abs(choice.point[1] - y) >= 29 for y in unsafe_rows):
                return choice
    raise RuntimeError("没有确认到可安全选择的旅馆事件选项。")
