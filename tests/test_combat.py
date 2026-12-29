import json
import unittest
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.combat import BattleState, Combat, CombatMode, CombatSettings, ModeRow, identify_battle
from silverpalace.navigation import GameNavigator
from silverpalace.vision import Screen
from silverpalace.windows import Window


def field(text, x=640, y=70, score=0.99):
    return OCRResult(Rect(x - 25, y - 10, 50, 20), score, text)


class CombatTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        window = Mock(spec=Window, path=Path("SilverPalace.exe"))
        self.screen = Mock(spec=Screen, window=window)
        self.navigator = Mock(spec=GameNavigator, screen=self.screen, wait=Mock())
        self.combat = Combat(self.navigator, Mock(), self.folder / "restore.json")
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.navigator.capture.return_value = self.image
        self.enterContext(patch("silverpalace.combat.monotonic", side_effect=count(step=0.2)))

    def mock_settings(self, *modes):
        settings = self.enterContext(patch("silverpalace.combat.CombatSettings")).return_value
        settings.open.side_effect = modes
        settings.select.side_effect = lambda current, target, before_change: before_change()
        return settings

    def test_preserves_existing_simplified_mode(self):
        settings = self.mock_settings(CombatMode.SIMPLIFIED)
        with self.combat.simplified_mode():
            self.assertFalse(self.combat.restore_path.exists())
        settings.select.assert_not_called()
        settings.leave.assert_called_once()

    def test_restores_original_after_completion(self):
        settings = self.mock_settings(CombatMode.CLASSIC, CombatMode.SIMPLIFIED)
        with self.combat.simplified_mode():
            self.assertEqual(self.combat.read_original_mode(), CombatMode.CLASSIC)
        switches = [item.args[:2] for item in settings.select.call_args_list]
        self.assertEqual(switches, [
            (CombatMode.CLASSIC, CombatMode.SIMPLIFIED),
            (CombatMode.SIMPLIFIED, CombatMode.CLASSIC),
        ])
        self.assertEqual(settings.leave.call_count, 2)
        self.assertFalse(self.combat.restore_path.exists())

    def test_restores_original_on_task_failure(self):
        settings = self.mock_settings(CombatMode.CUSTOM, CombatMode.SIMPLIFIED)
        with self.assertRaisesRegex(RuntimeError, "战斗失败"):
            with self.combat.simplified_mode():
                raise RuntimeError("战斗失败")
        self.assertEqual(settings.select.call_args.args[1], CombatMode.CUSTOM)
        self.assertFalse(self.combat.restore_path.exists())

    def test_cancellation_keeps_pending_restore_until_next_run(self):
        settings = self.mock_settings(CombatMode.CLASSIC, CombatMode.SIMPLIFIED)
        with self.assertRaises(InterruptedError):
            with self.combat.simplified_mode():
                raise InterruptedError()
        self.assertEqual(settings.select.call_count, 1)
        self.assertEqual(self.combat.read_original_mode(), CombatMode.CLASSIC)
        next_run = Combat(self.navigator, Mock(), self.combat.restore_path)
        next_run.restore_pending()
        self.assertEqual(settings.select.call_args.args[1], CombatMode.CLASSIC)
        self.assertFalse(self.combat.restore_path.exists())

    def test_preserves_player_change_between_runs(self):
        settings = self.mock_settings(CombatMode.CUSTOM)
        self.combat.save_original_mode(CombatMode.CLASSIC)
        self.combat.restore_pending()
        settings.select.assert_not_called()
        self.assertFalse(self.combat.restore_path.exists())

    def test_missing_settings_on_return_keeps_record(self):
        settings = self.mock_settings(CombatMode.CLASSIC, TimeoutError("未识别到主世界"))
        with self.assertRaisesRegex(TimeoutError, "未识别到主世界"):
            with self.combat.simplified_mode():
                self.assertEqual(self.combat.read_original_mode(), CombatMode.CLASSIC)
        self.assertEqual(settings.select.call_count, 1)
        self.assertEqual(self.combat.read_original_mode(), CombatMode.CLASSIC)

    def test_mode_switch_failure_before_opening_never_creates_restore_record(self):
        settings = self.mock_settings(CombatMode.CLASSIC)
        settings.select.side_effect = TimeoutError("未找到简化模式")
        with self.assertRaisesRegex(TimeoutError, "未找到简化模式"):
            with self.combat.simplified_mode():
                self.fail("不应进入战斗")
        self.assertFalse(self.combat.restore_path.exists())

    def test_rejects_invalid_or_different_client_restore_records(self):
        settings = self.mock_settings()
        for mode, client in (("未知", self.combat.client_key()), ("经典模式", "elsewhere")):
            record = {"client": client, "mode": mode}
            self.combat.restore_path.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                self.combat.restore_pending()
        settings.open.assert_not_called()

    def test_description_heading_does_not_mask_the_actual_mode_row(self):
        fields = [field("经典模式", 449, 129), field("操作模式", 79, 363), field("经典模式", 1086, 362)]
        settings = CombatSettings(self.navigator)
        with patch.object(settings, "read_mode_fields", return_value=fields):
            self.assertEqual(settings.read_mode(self.image), ModeRow(CombatMode.CLASSIC, (1086, 362)))

    def test_ambiguous_mode_row_is_not_clicked(self):
        settings = CombatSettings(self.navigator)
        with patch.object(settings, "read_mode_fields") as read:
            read.return_value = [field("操作模式", 150, 210), field("经典模式", 630, 208)]
            row = ModeRow(CombatMode.CLASSIC, (630, 208))
            self.assertEqual(settings.read_mode(self.image), row)
            read.return_value = [*read.return_value, field("简化模式", 810, 208)]
            self.assertIsNone(settings.read_mode(self.image))
            with self.assertRaises(RuntimeError):
                settings.select(row.mode, CombatMode.SIMPLIFIED, Mock())
        self.navigator.click_verified.assert_not_called()

    def test_mode_option_must_be_near_verified_dropdown(self):
        settings = CombatSettings(self.navigator)
        row = ModeRow(CombatMode.CLASSIC, (630, 208))
        labels = [field("操作模式", 150, 210), field("经典模式", 630, 208)]
        with patch.object(settings, "read_mode_fields") as read:
            read.return_value = [*labels, field("简化模式", 625, 295)]
            self.assertEqual(settings.find_option(self.image, row, CombatMode.SIMPLIFIED), (625, 295))
            read.return_value = [*labels, field("简化模式", 900, 295)]
            self.assertIsNone(settings.find_option(self.image, row, CombatMode.SIMPLIFIED))

    def test_non_settings_screen_cannot_receive_shortcuts(self):
        settings = CombatSettings(self.navigator)
        self.screen.read.return_value = [field("战斗"), field("E")]
        with self.assertRaises(RuntimeError):
            settings.open_combat_tab()
        self.navigator.press_key.assert_not_called()

    def test_mode_change_between_frames_blocks_click(self):
        self.screen.capture.return_value = self.image
        self.screen.window.client_size.return_value = (1920, 1080)
        settings = CombatSettings(GameNavigator(self.screen, Mock()))
        original = ModeRow(CombatMode.CLASSIC, (630, 208))
        changed = ModeRow(CombatMode.CUSTOM, (631, 208))
        save = Mock()
        with patch.object(settings, "read_mode", side_effect=[original, changed]):
            with self.assertRaisesRegex(RuntimeError, "点击前画面已改变"):
                settings.select(original.mode, CombatMode.SIMPLIFIED, save)
        self.screen.click.assert_not_called()
        save.assert_not_called()

    def test_confirm_current_lineup_once_before_the_battle(self):
        lineup = [field("搭档", 92, 42), field("快速编队", 912, 658),
                  field("调整反应釜", 87, 659), field("开始战斗", 1143, 658)]
        self.screen.read.side_effect = [lineup, lineup, [field("历练完成")]]
        self.combat.fight()
        self.navigator.click_verified.assert_called_once()
        button, verify = self.navigator.click_verified.call_args.args
        self.assertEqual(button, (1143, 658))
        self.screen.read.side_effect = [lineup, lineup[1:], [*lineup, field("补充精力")]]
        self.assertTrue(verify(self.image))
        self.assertFalse(verify(self.image))
        with self.assertRaisesRegex(RuntimeError, "补充资源"):
            verify(self.image)

    def test_battle_needs_two_consecutive_qualifying_frames(self):
        fight = [field("02:30"), field("0/10")]
        self.screen.read.side_effect = [fight, [], fight, [field("F 领取奖励")]]
        self.combat.fight()
        self.navigator.hold_attack.assert_not_called()
        self.navigator.hold_key.assert_not_called()
        self.navigator.click_combat_button.assert_not_called()

    def test_fight_locks_moves_attacks_and_stops_at_reward(self):
        fight = [field("02:30"), field("0/10")]
        self.screen.read.side_effect = [fight] * 4 + [[field("历练完成")]]
        self.combat.fight()
        self.navigator.click_combat_button.assert_called_once_with(2)
        self.navigator.hold_key.assert_called_once_with(ord("W"), 0.35)
        self.navigator.hold_attack.assert_called_once_with(0.75)
        self.navigator.press_key.assert_not_called()

    def test_defensive_actions_require_battle_indicators(self):
        fight = [field("02:29"), field("击败所有敌人")]
        self.assertIsNone(identify_battle([field("化解")]))
        self.assertEqual(identify_battle([*fight, field("闪避", 640, 485)]), BattleState.DODGE)
        self.assertEqual(identify_battle([*fight, field("化解", 640, 485)]), BattleState.PARRY)

    def test_permanent_control_hint_is_not_a_parry_prompt(self):
        fields = [
            field("02:12.27", 630, 116), field("击所有敌人：0/10", 114, 177),
            field("化解", 1213, 394), field("闪避", 1200, 421),
        ]
        self.assertEqual(identify_battle(fields), BattleState.ATTACK)
        self.assertEqual(identify_battle([*fields, field("化解", 640, 487)]), BattleState.PARRY)

    def test_complete_enemy_count_precedes_reward_beam(self):
        self.assertEqual(identify_battle([field("击败所有敌人：10/10")]), BattleState.WON)
        self.assertIsNone(identify_battle([field("击败所有敌人：9/10")]))
        self.assertIsNone(identify_battle([field("10/10")]))

    def test_victory_survives_ocr_punctuation_and_fragmentation(self):
        for fields in (
            [field("击败所有敌人；1/1", 110, 177, 0.84), field("2:33.94")],
            [field("／3", 175, 177), field("击败所有敌人", 60, 176), field("：3", 120, 176)],
            [field("消灭敌人 １２ ∕ １２", 110, 177)],
        ):
            self.assertEqual(identify_battle(fields), BattleState.WON)

    def test_unrelated_counters_do_not_end_combat(self):
        objective = field("击败所有敌人", 60, 176)
        for fields in (
            [objective, field("1/1", 120, 226)],
            [objective, field("1/1", 740, 176)],
            [field("剩余", 60, 176), field("敌人1/1", 120, 176)],
            [field("敌人1/1", 120, 460)],
        ):
            self.assertIsNone(identify_battle(fields))
        with self.assertRaises(RuntimeError):
            identify_battle([field("击败所有敌人 1/1"), field("战斗失败")])

    def test_enemy_progress_and_combat_controls_survive_a_missing_timer(self):
        fields = [field("击败所有敌人·0/3", 110, 177), field("简化模式", 1080, 499)]
        self.assertIsNone(identify_battle(fields))
        self.assertEqual(identify_battle([*fields, field("锁定", 1200, 405)]), BattleState.ATTACK)

    @patch("silverpalace.combat.find_reward_target")
    def test_lost_victory_frame_requires_combat_then_world_and_reward(self, find_target):
        fight = [field("02:30"), field("0/10")]
        self.screen.read.side_effect = [[], fight, fight, [], [], []]
        self.screen.in_world.side_effect = [False, True, True]
        find_target.side_effect = [None, Mock()]
        self.combat.fight()
        self.assertEqual(self.screen.read.call_count, 6)
        self.assertEqual(find_target.call_count, 2)
        self.navigator.click_combat_button.assert_called_once_with(2)
        self.navigator.hold_attack.assert_not_called()
        self.navigator.hold_key.assert_not_called()

    def test_does_not_mistake_a_menu_timer_or_inventory_for_battle(self):
        counter = [field("0/10"), field("02:30")]
        for label in ("待办事项", "设置", "城市地产", "奖励预览", "前往"):
            self.assertIsNone(identify_battle([*counter, field(label)]))
        self.assertIsNone(identify_battle([field("02:30"), field("3/10", y=460)]))
        self.assertIsNone(identify_battle([field("01:20"), field("10/10")]))

    def test_unknown_screen_does_not_trigger_input(self):
        self.screen.read.return_value = [field("0/10"), field("02:30", score=0.5)]
        with self.assertRaises(TimeoutError):
            self.combat.fight()
        self.navigator.click_combat_button.assert_not_called()
        self.navigator.hold_attack.assert_not_called()
        self.navigator.hold_key.assert_not_called()

    def test_failed_or_ambiguous_fight_does_not_revive_or_confirm(self):
        for warning in ("战斗失败", "挑战失败", "复活", "购买", "补充精力", "确认", "取消"):
            self.screen.read.return_value = [field(warning), field("1/10"), field("01:20")]
            with self.assertRaises(RuntimeError):
                self.combat.fight()
        self.navigator.click_combat_button.assert_not_called()
        self.navigator.press_key.assert_not_called()
        self.navigator.hold_attack.assert_not_called()
        self.navigator.click_verified.assert_not_called()
