import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from hashlib import sha256
from pathlib import Path
from unicodedata import normalize

import numpy as np
import win32con
from maa.define import OCRResult

from .connection import ReconnectTimeout, monotonic
from .navigation import GameNavigator
from .reward_navigation import find_target as find_reward_target
from .training_route import find_lineup_start
from .vision import CaptureError, Point, find_text, is_same_button


class CombatMode(Enum):
    CLASSIC = "经典模式"
    SIMPLIFIED = "简化模式"
    CUSTOM = "自订模式"


class BattleState(Enum):
    ATTACK = auto()
    PARRY = auto()
    DODGE = auto()
    WON = auto()


@dataclass(frozen=True)
class ModeRow:
    mode: CombatMode
    point: Point

    def matches(self, other: "ModeRow | None") -> bool:
        return other is not None and other.mode == self.mode and is_same_button(self.point, other.point)


def find_gear(image: np.ndarray) -> Point | None:
    blue, green, red = np.moveaxis(image[201:235, 1023:1109].astype(np.int16), 2, 0)
    gold = ((red > 160) & (green > 120) & (red > blue + 35))[:, :34]
    power = ((red > 110) & (red > green + 45) & (red > blue + 45))[:, 52:]
    if np.count_nonzero(power) < 15 or not 70 <= np.count_nonzero(gold) <= 380:
        return None
    for x, y in ((12, 0), (12, 24), (0, 12), (24, 12), (12, 12)):
        if np.count_nonzero(gold[y:y + 10, x:x + 10]) < 6:
            return None
    return 1040, 218


def read_objective_line(label: OCRResult, fields: list[OCRResult]) -> str:
    x, y, width, height = label.box
    right = x + width
    line = label.text
    for item in fields:
        left, top, _, h = item.box
        if left > right + 2 * height:
            break
        if abs(top + h / 2 - y - height / 2) <= height / 2:
            line += item.text
            right = left + item.box[2]
    return normalize("NFKC", "".join(line.split()))


def read_enemy_progress(fields: list[OCRResult]) -> tuple[int, int] | None:
    upper = sorted((item for item in fields if item.box[1] < 260), key=lambda item: item.box[0])
    for index, label in enumerate(upper):
        if not any(term in label.text for term in ("敌人", "击败", "消灭", "击倒", "剩余")):
            continue
        text = read_objective_line(label, upper[index + 1:])
        if "剩余敌人" in text:
            return None
        counter = re.search(r"(?:击败|击倒|消灭|敌人)\D*(\d{1,2})[/⁄∕]([1-9]\d?)(?!\d)", text)
        if counter and int(counter[1]) <= int(counter[2]):
            return int(counter[1]), int(counter[2])
    return None


def identify_battle(fields: list[OCRResult]) -> BattleState | None:
    visible = [field for field in fields if field.score >= 0.8]
    words = ["".join(field.text.split()) for field in visible]
    if any(term in word for word in words for term in ("历练失败", "挑战失败", "战斗失败", "全队阵亡", "复活")):
        raise RuntimeError("战斗失败，未复活或重试。")
    if any(term in word for word in words for term in ("确认", "确定", "取消", "购买", "补充精力", "是否退出")):
        raise RuntimeError("战斗中出现待确认选项，已停止操作。")
    if any(word in ("待办事项", "设置", "侦探行令", "城市地产", "地图", "奖励预览", "前往") for word in words):
        return None
    if any(word in ("历练完成", "历练成功", "挑战成功", "战斗胜利", "领取奖励", "F领取奖励") for word in words):
        return BattleState.WON
    progress = read_enemy_progress(visible)
    if progress and progress[0] == progress[1]:
        return BattleState.WON
    upper_hud = [word for field, word in zip(visible, words) if field.box[1] < 260]
    controls = any("简化模式" in word for word in words) and any(
        hint in word for word in words for hint in ("锁定", "闪避", "化解")
    )
    if not has_battle_objective(upper_hud, progress is not None, controls):
        return None
    prompts = [word for field, word in zip(visible, words) if 300 <= field.box[0] <= 970 and 230 <= field.box[1] <= 580]
    if "闪避" in prompts:
        return BattleState.DODGE
    if "化解" in prompts:
        return BattleState.PARRY
    return BattleState.ATTACK


def has_battle_objective(words: list[str], has_progress: bool, controls: bool) -> bool:
    timer = any(re.search(r"(?<!\d)\d{1,2}[:：][0-5]\d(?!\d)", word) for word in words)
    if has_progress:
        return timer or controls
    if not timer:
        return False
    counters = [re.fullmatch(r"(\d{1,2})/([1-9]\d?)", word) for word in words]
    if any(result and int(result[1]) < int(result[2]) for result in counters):
        return True
    return any(term in word for word in words for term in ("击败", "消灭", "击倒", "剩余敌人"))


@dataclass
class CombatSettings:
    navigator: GameNavigator

    def find_settings(self, image: np.ndarray) -> Point | None:
        if not self.navigator.find_menu_entry(image, "地产"):
            return None
        if not self.navigator.find_menu_entry(image, "侦探行令"):
            return None
        return find_gear(image)

    def is_settings(self, image: np.ndarray) -> bool:
        header = self.navigator.screen.read(image, (10, 10, 240, 65))
        return find_text(header, "设置") is not None

    def is_combat(self, image: np.ndarray) -> bool:
        header = self.navigator.screen.read(image, (10, 10, 240, 65))
        return bool(find_text(header, "设置") and find_text(header, "战斗"))

    def open(self) -> CombatMode:
        nav = self.navigator
        image = nav.capture()
        if not self.is_settings(image):
            if not self.find_settings(image):
                nav.wait_for_world()
                nav.press_escape()
            nav.wait(1.5)
            gear = nav.wait_for(self.find_settings, "未能确认主菜单中的设置图标。")
            nav.click_verified(gear, lambda fresh: is_same_button(gear, self.find_settings(fresh)))
        self.open_combat_tab()
        return nav.wait_for(self.read_mode, "无法确认当前操作模式。").mode

    def open_combat_tab(self) -> None:
        nav = self.navigator
        for _ in range(10):
            nav.wait(0.7)
            image = nav.capture()
            if self.is_combat(image):
                return
            if not self.is_settings(image):
                continue
            fields = nav.screen.read(image, (10, 10, 240, 65))
            if any(find_text(fields, tab) for tab in ("图像", "声音", "控制", "键鼠", "控制器", "语言", "账户")):
                nav.press_key(ord("E"), "E")
        raise RuntimeError("未确认设置中的战斗标签页。")

    def read_mode_fields(self, image: np.ndarray) -> list[OCRResult]:
        if not self.is_combat(image):
            return []
        return self.navigator.screen.read(image, (30, 70, 1220, 500))

    def read_mode(self, image: np.ndarray) -> ModeRow | None:
        fields = self.read_mode_fields(image)
        label = find_text(fields, "操作模式")
        if not label:
            return None
        modes = [
            ModeRow(mode, point) for mode in CombatMode for item in fields
            if (point := find_text([item], mode.value))
            and point[0] > label[0] + 60 and abs(point[1] - label[1]) <= 12
        ]
        return modes[0] if len(modes) == 1 else None

    def find_option(self, image: np.ndarray, row: ModeRow, target: CombatMode) -> Point | None:
        fields = self.read_mode_fields(image)
        choices = [
            point for field in fields if (point := find_text([field], target.value))
            and abs(point[0] - row.point[0]) < 125 and 15 <= abs(point[1] - row.point[1]) <= 210
        ]
        if len(choices) != 1:
            return None
        return choices[0] if find_text(fields, row.mode.value) and find_text(fields, "操作模式") else None

    def select(self, current: CombatMode, target: CombatMode, before_change: Callable[[], None]) -> None:
        nav = self.navigator
        row = self.read_mode(nav.capture())
        if not row or row.mode != current:
            raise RuntimeError("操作模式已发生变化，未切换。")
        nav.click_verified(row.point, lambda fresh: row.matches(self.read_mode(fresh)))
        nav.wait(0.5)
        point = nav.wait_for(lambda image: self.find_option(image, row, target), f"未发现「{target.value}」选项。")
        before_change()
        nav.click_verified(point, lambda fresh: is_same_button(point, self.find_option(fresh, row, target)))
        nav.wait(0.6)
        nav.wait_for(
            lambda image: True if (selected := self.read_mode(image)) and selected.mode == target else None,
            f"未能确认已切换至{target.value}。",
        )

    def leave(self) -> None:
        self.navigator.return_to_world(self.is_combat)


@dataclass
class Combat:
    navigator: GameNavigator
    report: Callable[[str], None]
    restore_path: Path = Path(__file__).resolve().parents[1] / "runtime" / "combat-restore.json"

    def client_key(self) -> str:
        executable = str(self.navigator.screen.window.path).casefold()
        return sha256(executable.encode("utf-8")).hexdigest()

    def save_original_mode(self, mode: CombatMode) -> None:
        record = {"client": self.client_key(), "mode": mode.value}
        with self.restore_path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False)

    def read_original_mode(self) -> CombatMode | None:
        if not self.restore_path.exists():
            return None
        try:
            record = json.loads(self.restore_path.read_bytes())
            if not isinstance(record, dict) or record.get("client") != self.client_key():
                raise RuntimeError("战斗模式恢复记录与当前客户端不符，未更改设置。")
            original = CombatMode(record["mode"])
        except (KeyError, ValueError, OSError) as error:
            raise RuntimeError("无法读取战斗模式恢复记录，未更改设置。") from error
        if original == CombatMode.SIMPLIFIED:
            raise RuntimeError("战斗模式恢复记录无效，未更改设置。")
        return original

    def restore_pending(self) -> None:
        original = self.read_original_mode()
        if not original:
            return
        settings = CombatSettings(self.navigator)
        current = settings.open()
        if current == CombatMode.SIMPLIFIED:
            settings.select(current, original, lambda: None)
            self.report(f"已恢复{original.value}")
        elif current != original:
            self.report("操作模式已手动更改，保留当前选择")
        self.restore_path.unlink()
        settings.leave()

    @contextmanager
    def simplified_mode(self) -> Iterator[None]:
        self.restore_pending()
        settings = CombatSettings(self.navigator)
        original = settings.open()
        defer_restore = False
        try:
            if original != CombatMode.SIMPLIFIED:
                settings.select(original, CombatMode.SIMPLIFIED, lambda: self.save_original_mode(original))
                self.report("已临时启用简化模式")
            settings.leave()
            yield
        except (InterruptedError, CaptureError, ReconnectTimeout):
            defer_restore = True
            if self.restore_path.exists():
                self.report(f"任务已停止，已保留{original.value}恢复记录。")
            raise
        except (RuntimeError, TimeoutError):
            if self.restore_path.exists():
                defer_restore = True
                defer_restore = not self.navigator.screen.in_world(self.navigator.capture())
                if defer_restore:
                    self.report(f"已保留{original.value}恢复记录，待安全返回主世界后恢复。")
            raise
        finally:
            if not defer_restore and self.restore_path.exists():
                try:
                    self.navigator.wait(0)
                    self.restore_pending()
                except (RuntimeError, OSError):
                    if self.restore_path.exists():
                        self.report(f"暂未恢复{original.value}，已保留恢复记录。")
                    raise

    def fight(self) -> None:
        deadline = monotonic() + 630
        previous = None
        attacks = 0
        awaiting_entry = True
        last_seen = monotonic()
        while monotonic() < deadline:
            image = self.navigator.capture()
            fields = self.navigator.screen.read(image, (0, 0, 1280, 685))
            state = identify_battle(fields)
            if awaiting_entry and not state and (button := find_lineup_start(fields)):
                self.start_with_current_lineup(button)
                awaiting_entry = False
                last_seen = monotonic()
                continue
            if state == BattleState.WON:
                self.report("已识别历练胜利或奖励提示")
                return
            if not state:
                if attacks and self.navigator.screen.in_world(image) and find_reward_target(image):
                    self.report("战斗界面已结束，已在主世界找到历练奖励标记")
                    return
                if monotonic() - last_seen >= (12 if attacks else 30):
                    raise TimeoutError("未能确认战斗状态或历练胜利。")
                previous = None
                self.navigator.wait(0.35)
                continue
            last_seen = monotonic()
            awaiting_entry = False
            if previous:
                self.perform_action(state, attacks)
                attacks += 1
            previous = state
            self.navigator.wait(0.1)
        raise TimeoutError("战斗超过历练限时，未确认胜利。")

    def start_with_current_lineup(self, button: Point) -> None:
        def verified(image: np.ndarray) -> bool:
            fields = self.navigator.screen.read(image, (0, 0, 1280, 685))
            return is_same_button(button, find_lineup_start(fields))

        self.report("已确认搭档页，使用当前阵容开始战斗")
        self.navigator.click_verified(button, verified)
        self.navigator.wait(1.5)

    def perform_action(self, state: BattleState, attacks: int) -> None:
        if state == BattleState.DODGE:
            self.navigator.press_key(win32con.VK_SHIFT, "闪避")
        elif state == BattleState.PARRY:
            self.navigator.click_combat_button(1)
        elif attacks == 0:
            self.navigator.click_combat_button(2)
        elif attacks % 6 == 1:
            self.navigator.hold_key(ord("W"), 0.35)
        else:
            self.navigator.hold_attack(0.75)
