import re
from dataclasses import dataclass
from typing import Sequence
from unicodedata import normalize

from maa.define import OCRResult

from ..training_pages import read_near
from ..vision import Point, find_text, requires_reward_selection
from .options import TIER_NUMERALS


Fields = Sequence[OCRResult]
BATTLES = ("战斗", "精英战斗", "首领战斗", "战斗无尽", "无伤战斗", "战斗困难")
DOORS = (*BATTLES, "补给商店", "随机事件")
CARDS = ("催化剂选择", "礼宾卡选择", "纪念品选择")
CARD_CENTERS = (335, 640, 945)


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


def has_card_layout(fields: Fields) -> bool:
    title = next((c.label for c in locate(fields, 55, 16, 325, 78) if c.label in CARDS), None)
    if not title:
        return False
    return bool(can_confirm_card(fields) or read_near(fields, "查看" + title.removesuffix("选择"), 938, 40, 30)
                or read_near(fields, "点击空白处关闭", 640, 590, 25))


def is_card_content(field: OCRResult) -> bool:
    left, top, width, height = field.box
    return 245 <= top + height // 2 <= 560 and any(abs(left + width // 2 - x) <= 132 for x in CARD_CENTERS)


def get_prompt_fields(fields: Fields) -> Fields:
    if not has_card_layout(fields):
        return fields
    return tuple(field for field in fields if not is_card_content(field))


def reject_notices(fields: Fields, terms: tuple[str, ...], category: str) -> None:
    for item in fields:
        if item.score < 0.5:
            continue
        text = "".join(item.text.split())
        if match := next((term for term in terms if term in text), None):
            raise RuntimeError(f"旅馆出现{category}提示「{match}」，停止操作。")


def check_notice(fields: Fields) -> None:
    reject_notices(fields, ("补充精力", "购买精力", "兑换精力", "反应釜晶体", "充值", "支付", "破幕"), "消费")
    reject_notices(fields, ("是否退出", "是否放弃", "放弃本次", "重新入住", "是否复活", "确认复活"), "额外确认")
    if has_card_layout(fields) and any(c.label.lstrip("FA") in ("确认", "确定", "取消", "复活")
                                       for c in locate(fields, 310, 490, 970, 600)):
        raise RuntimeError("选卡页出现额外确认按钮，停止操作。")
    prompts = get_prompt_fields(fields)
    reject_notices(prompts, ("复活", "挑战失败", "全队阵亡"), "战斗")
    if any("战斗失败" in c.label for c in locate(prompts, 0, 0, 1280, 700)) and not is_defeat(fields):
        raise RuntimeError("战斗失败，无法确认旅馆结算入口。")


def read_tier_number(numeral: str) -> int | None:
    text = numeral.upper()
    for index, glyph in enumerate(text):
        expanded = normalize("NFKC", glyph)
        if len(expanded) > 1 and expanded in TIER_NUMERALS:
            if expanded.startswith(text[:index]) and expanded.endswith(text[index + 1:]):
                return TIER_NUMERALS.index(expanded) + 1
    normalized = normalize("NFKC", text)
    return TIER_NUMERALS.index(normalized) + 1 if normalized in TIER_NUMERALS else None


def is_room_counter(field: OCRResult) -> bool:
    left, top, width, height = field.box
    return 20 <= left + width // 2 <= 90 and 98 <= top + height // 2 <= 126


def read_room(fields: Fields) -> tuple[int, int] | None:
    parts = sorted((item for item in fields if item.score >= 0.68 and is_room_counter(item)),
                   key=lambda item: item.box[0])
    labels = ["".join(item.text.split()) for item in parts]
    for label in ["".join(labels), *labels]:
        match = re.fullmatch(r"(\d{1,2})/(8|12|13)", label)
        if match and 1 <= int(match[1]) <= int(match[2]):
            return int(match[1]), int(match[2])
    return None


def read_objective(fields: Fields) -> str:
    return "".join(c.label for c in sorted(locate(fields, 30, 187, 255, 217), key=lambda c: c.point))


def matches_door_name(label: str, name: str) -> bool:
    if label == name:
        return True
    if len(name) < 4:
        return False
    if len(label) == len(name):
        return sum(a != b for a, b in zip(label, name)) == 1
    if len(label) == len(name) - 1:
        return any(label == name[:i] + name[i + 1:] for i in range(len(name)))
    return False


def normalize_door(choice: Choice) -> Choice:
    label = re.sub(r"[·•.・-]", "", choice.label)
    name = next((name for name in DOORS if matches_door_name(label, name)), label)
    return Choice(name, choice.point)


def find_door(fields: Fields, expected_x: int | None = None) -> Choice | None:
    vendor = any("生命值" in c.label for c in locate(fields, 10, 205, 1260, 440))
    candidates = tuple(map(normalize_door, locate(fields, 30, 8, 1250, 450)))
    doors = [c for c in candidates if c.label in DOORS and not (c.point[0] < 270 and c.point[1] < 185)
             and not (vendor and c.label == "补给商店")]
    if not doors and not vendor:
        doors = [Choice("补给商店", c.point) for c in candidates if c.label.startswith("补给")
                 and c.point[0] > 270 and c.point[1] < 295]
    if expected_x is not None:
        return min(doors, key=lambda c: abs(c.point[0] - expected_x), default=None)
    return min(doors, key=lambda c: (DOORS.index(c.label), abs(c.point[0] - 640)), default=None)


def find_interaction(fields: Fields) -> str | None:
    for choice in locate(fields, 680, 354, 885, 396):
        text = choice.label.lstrip("F|丨")
        if text in ("开启战斗", "开启事件", "领取奖励", "退房离店"):
            return text
    return None


def card_page(fields: Fields) -> str | None:
    known = next((name for name in CARDS if find_text(fields, name)), None)
    if known or not can_confirm_card(fields):
        return known
    headings = locate(fields, 55, 16, 325, 78)
    return next((c.label for c in headings if c.label.endswith("选择")), None)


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
    for x in CARD_CENTERS:
        description = card_description(fields, x)
        if description:
            cards.append((rate_card(description, need_sustain), Choice(page, (x, 303))))
    if cards:
        return max(cards, key=lambda item: item[0])[1]
    if has_card_layout(fields):
        return next((Choice(page, (x, 303)) for index, x in enumerate(CARD_CENTERS, 1)
                     if read_near(fields, str(index), x, 525)), None)
    return None


def can_confirm_card(fields: Fields) -> bool:
    return any(c.label.lstrip("FA") in ("确认", "确定", "继续") for c in locate(fields, 1080, 620, 1220, 690))


def find_progress_action(fields: Fields) -> Choice | None:
    prompts = get_prompt_fields(fields)
    words = "".join(item.text for item in prompts if item.score >= 0.5).replace(" ", "")
    blocked = ("精力", "晶体", "支付", "购买", "兑换", "充值", "破幕", "终止", "结算", "退出", "放弃",
               "重新挑战", "复活", "自选奖励", "登记入住", "续订客房")
    if any(term in words for term in blocked):
        return None
    if not can_confirm_card(fields) and not requires_reward_selection(prompts):
        for button in locate(prompts, 210, 300, 1240, 690):
            if re.fullmatch(r"(?:请)?(?:点击|轻触|单击)(?:任意|空白|屏幕).{0,5}(?:继续|关闭)", button.label):
                return Choice("关闭提示", button.point)
    if card_page(fields):
        return None
    labels = ("继续", "继续前进", "下一步", "知道了", "我知道了", "确认", "确定")
    buttons = locate(fields, 245, 350, 1220, 690)
    return next((Choice(label, button.point) for label in labels for button in buttons
                 if button.label.lstrip("FA") == label), None)


def is_event_dialogue(fields: Fields) -> bool:
    progress = any(c.label == "进度" for c in locate(fields, 20, 60, 90, 100))
    return bool((progress or read_room(fields)) and find_text(fields, "随机事件")
                and locate(fields, 380, 550, 565, 579) and locate(fields, 390, 580, 925, 635))


def choose_dialogue(fields: Fields) -> Choice | None:
    speakers = locate(fields, 380, 550, 565, 579)
    lines = locate(fields, 390, 580, 925, 635)
    event = is_event_dialogue(fields)
    if not event and not (read_room(fields) and lines and (speakers or find_text(fields, "随机事件"))):
        return None
    options = locate(fields, 840, 185, 1170, 525)
    if not options:
        return Choice("继续对话", (640, 595))
    hazards = ("精力", "晶体", "充值", "支付", "破幕", "放弃入住", "终止", "退出")
    unsafe_rows = [c.point[1] for c in options if any(h in c.label for h in hazards)]
    available = sorted((c for c in options if all(abs(c.point[1] - y) >= 29 for y in unsafe_rows)),
                       key=lambda c: (c.point[1], c.point[0]))
    preferred = ("拒绝开门", "免费", "直接获得", "继续前进", "继续", "离开")
    if event:
        preferred = ("简单", "低风险", *preferred)
    for label in preferred:
        for choice in available:
            if choice.label.startswith(label):
                return choice
    if available:
        return available[0]
    raise RuntimeError("旅馆事件只识别到资源消耗或退出选项。")
