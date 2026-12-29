import unittest
from unittest.mock import Mock

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.navigation import ClickTargetChanged
from silverpalace.training_stage import TrainingStage, read_tier, read_tiers
from silverpalace.training_rewards import ClaimSelection, TrainingRewards, find_claim, find_exit, read_claim_row, read_price


def word(text, x=660, y=360, score=0.99):
    return OCRResult(Rect(x - 20, y - 10, 40, 20), score, text)


class StageTest(unittest.TestCase):
    def setUp(self):
        self.nav = Mock()
        self.stage = TrainingStage(self.nav, Mock())
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.preview = [
            word("实战锻炼", 106, 43), word("实战锻炼·三阶", 1024, 81),
            word("奖励预览：", 1002, 522), word("敌方情报", 997, 235),
            word("消耗：30", 1113, 621), word("进入历练", 1112, 658),
        ]
        self.nav.screen.read.side_effect = self.recognize

    def recognize(self, image, region, *, line=False):
        if not line:
            return self.preview
        index = (region[1] - 82) // 54
        return [word("实战锻炼·" + "一二三四五六"[index] + "阶", 117, 95 + 54 * index)]

    def test_recognizes_number_and_dungeon_together(self):
        for value in ("实战锻炼·二阶", "实战锻炼-二阶", "实战锻炼Ⅱ", "阶级2"):
            self.assertEqual(read_tier(value, "实战锻炼"), 2)
        self.assertIsNone(read_tier("资金筹集二阶", "实战锻炼"))

    def test_highest_unlocked_excludes_locked_rows(self):
        for y in (259, 313, 367):
            self.frame[y - 6:y + 5, 211:228] = 68
        fields = self.stage.read_preview(self.frame, "实战锻炼")
        self.assertNotIn(4, [row.number for row in read_tiers(fields, "实战锻炼")])
        self.assertEqual(self.stage.choose_tier(fields, "实战锻炼", None).number, 3)
        with self.assertRaises(RuntimeError):
            self.stage.choose_tier(fields, "实战锻炼", 5)
        self.assertEqual(self.stage.choose_tier(fields, "实战锻炼", 2).number, 2)

    def test_fading_locks_and_partial_price_are_not_ready(self):
        for y, height in ((259, 8), (313, 6), (367, 5)):
            self.frame[y:y + height, 211:228] = 61
        fields = self.stage.read_preview(self.frame, "实战锻炼")
        self.assertEqual(self.stage.choose_tier(fields, "实战锻炼", None).number, 3)
        self.preview = [*self.preview[:-2], word("消耗：吃30", 1113, 621), self.preview[-1]]
        self.assertIsNone(self.stage.ready_preview(self.frame, "实战锻炼", False))

    def test_weekly_counter_shifts_tier_labels_locks_and_selection(self):
        fields = [
            word("告别与焚毁", 108, 42), word("本周可收取奖励次数：3/3", 100, 79),
            word("告别与焚毁·一阶", 118, 114), word("告别与焚毁·二阶", 118, 168),
            word("V1告别与焚毁·六阶", 105, 384), word("新", 230, 206),
            word("告别与焚毁·三阶", 1034, 80), word("敌方情报", 997, 217),
            word("奖励预览：", 1002, 522), word("消耗：.60", 1113, 621), word("进入历练", 1112, 658),
        ]
        for y in (276, 330, 384):
            self.frame[y - 6:y + 5, 211:228] = 68

        def recognize(image, region, *, line=False):
            if not line:
                return fields
            y = region[1] + region[3] // 2
            self.assertIn(y, (114, 168, 222))
            return [word("告别与焚毁·" + "一二三"[(y - 114) // 54] + "阶", 117, y)]

        self.nav.screen.read.side_effect = recognize
        preview = self.stage.ready_preview(self.frame, "告别与焚毁", True)
        self.assertEqual(self.stage.choose_tier(preview, "告别与焚毁", None).number, 3)
        self.assertEqual(self.stage.selected_button(self.frame, "告别与焚毁", 3, True), (1112, 658))
        self.assertIsNone(self.stage.selected_button(self.frame, "告别与焚毁", 3, False))
        self.assertIsNone(read_price([word("消耗：0.60")]))

    def test_new_unlocked_tier_beats_previously_cleared_tiers(self):
        fields = [
            word("实战锻炼·一阶", 117, 95), word("已通关", 190, 98),
            word("实战锻炼·二阶", 117, 149), word("已通关", 190, 151),
            word("实战锻炼·三阶", 117, 203), word("新", 229, 188),
        ]
        self.assertEqual(self.stage.choose_tier(fields, "实战锻炼", None).number, 3)

    def test_wrong_dungeon_tier_cost_or_confirmation_never_enters(self):
        self.assertEqual(self.stage.selected_button(self.frame, "实战锻炼", 3, False), (1112, 658))
        self.assertIsNone(self.stage.selected_button(self.frame, "实战锻炼", 2, False))
        self.assertIsNone(self.stage.selected_button(self.frame, "资金筹集", 3, False))
        self.assertIsNone(self.stage.selected_button(self.frame, "实战锻炼", 3, True))
        self.preview.append(word("确认"))
        self.assertIsNone(self.stage.selected_button(self.frame, "实战锻炼", 3, False))

    def test_entry_retries_once_only_on_the_same_verified_preview(self):
        button = (1112, 658)
        for sequence, clicks in (([None], 1), ([(1132, 658)], 1), ([button, None], 2)):
            with self.subTest(sequence=sequence):
                self.nav.click_verified.reset_mock()
                self.stage.start_challenge(button, Mock(side_effect=sequence))
                self.assertEqual(self.nav.click_verified.call_count, clicks)
        self.nav.click_verified.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "未开始战斗"):
            self.stage.start_challenge(button, Mock(return_value=button))
        self.assertEqual(self.nav.click_verified.call_count, 2)

    def test_enter_button_stays_stable_when_gamepad_hints_disappear(self):
        self.preview[-1] = OCRResult(Rect(1085, 648, 84, 23), 0.999, "进入历练")
        self.preview.append(word("B返回", 1210, 684))
        controller = self.stage.selected_button(self.frame, "实战锻炼", 3, False)
        self.preview = [*self.preview[:-2], OCRResult(Rect(1081, 648, 63, 19), 0.999, "进入历练")]
        keyboard = self.stage.selected_button(self.frame, "实战锻炼", 3, False)
        self.assertEqual(controller, (1112, 658))
        self.assertEqual(keyboard, controller)

    def test_stage_description_does_not_override_currency_protection(self):
        self.preview.append(word("带上你的反应釜去战斗", 1080, 165))
        self.assertEqual(self.stage.selected_button(self.frame, "实战锻炼", 3, False), (1112, 658))
        self.preview.append(word("反应釜晶体", 1050, 186))
        with self.assertRaises(RuntimeError):
            self.stage.selected_button(self.frame, "实战锻炼", 3, False)

    def test_entry_rechecks_tier_cost_and_prompts_on_retry(self):
        self.nav.capture.return_value = self.frame
        self.nav.wait_for.side_effect = lambda recognize, *_: recognize(self.frame)
        self.nav.click_verified.side_effect = lambda button, verify: self.assertTrue(verify(self.frame))
        with self.assertRaisesRegex(RuntimeError, "未开始战斗"):
            self.stage.enter("实战锻炼", 3, False)
        verify = self.nav.click_verified.call_args.args[1]
        self.preview[-2] = word("消耗：60", 1113, 621)
        self.assertFalse(verify(self.frame))
        self.preview[-2] = word("消耗：30", 1113, 621)
        self.preview[1] = word("实战锻炼·二阶", 1024, 81)
        self.assertFalse(verify(self.frame))
        self.preview.append(word("购买精力"))
        with self.assertRaises(RuntimeError):
            verify(self.frame)


class RewardTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.frame[310:326, 868:884] = (138, 195, 217)
        self.fields = [
            word("领取奖励", 364, 192), word("放弃奖励", 525, 507), word("240/240+", 1190, 39),
            word("消耗x30获取奖励", 484, 318), word("消耗x60获取2倍奖励", 486, 408),
            word("领取奖励", 753, 507),
        ]

    def test_only_confirm_exact_cost(self):
        self.assertEqual(read_claim_row(self.fields, 2, 60), 408)
        self.assertEqual(find_claim(self.frame, self.fields, 1, 30), ClaimSelection((753, 507), 240))
        self.assertIsNone(find_claim(self.frame, self.fields, 2, 60))
        self.assertIsNone(find_claim(self.frame, self.fields, 1, 60))
        self.assertIsNone(read_price([word("30"), word("60")]))

    def test_double_requires_selected_row_and_sufficient_energy(self):
        self.frame[400:416, 868:884] = (138, 195, 217)
        self.assertIsNone(find_claim(self.frame, self.fields, 2, 60))
        self.frame[310:326, 868:884] = 0
        self.assertEqual(find_claim(self.frame, self.fields, 2, 60), ClaimSelection((753, 507), 240))
        low = [*self.fields[:2], word("59/240", 1190, 39), *self.fields[3:]]
        self.assertIsNone(find_claim(self.frame, low, 2, 60))
        self.fields[2] = word("65/240(", 1190, 39)
        self.assertEqual(find_claim(self.frame, self.fields, 2, 60), ClaimSelection((753, 507), 65))
        self.fields[2] = word("59/240(", 1190, 39)
        self.assertIsNone(find_claim(self.frame, self.fields, 2, 60))

    def test_recharge_or_selection_is_blocked_even_over_visible_rewards(self):
        for warning in ("反应釜晶体", "兑换精力", "补充精力", "自选奖励", "破幕", "购买", "确认支付"):
            with self.assertRaises(RuntimeError):
                find_claim(self.frame, [*self.fields, word(warning)], 1, 30)

    def test_changed_prompt_prevents_interaction(self):
        nav = Mock()
        rewards = TrainingRewards(nav, Mock())
        rewards.identify = Mock(side_effect=["prompt", None])
        with self.assertRaisesRegex(RuntimeError, "领奖提示已改变"):
            rewards.open()
        nav.hold_key.assert_not_called()
        nav.press_key.assert_not_called()

    def test_local_read_recovers_missing_key_but_rejects_the_entrance(self):
        nav = Mock()
        rewards = TrainingRewards(nav, Mock())
        for label, expected in (("领取奖励", "prompt"), ("开启历练", None)):
            label_only = [word(label, 735, 376)]
            nav.screen.read.side_effect = [label_only, [word("F", 630, 376), *label_only]]
            self.assertEqual(rewards.identify(self.frame), expected)
            nav.screen.read.assert_called_with(self.frame, (613, 356, 171, 42))

    def test_reward_key_can_be_read_separately_only_for_the_matching_prompt(self):
        nav = Mock()
        rewards = TrainingRewards(nav, Mock())
        nav.screen.read.side_effect = [[], [word("领取奖励", 735, 376)], [word("F", 630, 376)]]
        self.assertEqual(rewards.identify(self.frame), "prompt")
        nav.screen.read.side_effect = [[], [word("领取奖励", 735, 331)]]
        self.assertIsNone(rewards.identify(self.frame))

    def test_claim_rereads_only_digits_when_energy_icon_is_recognized_as_a_number(self):
        nav = Mock()
        rewards = TrainingRewards(nav, Mock())
        merged = [*self.fields[:2], word("4240/240 +", 1190, 39, 0.862), *self.fields[3:]]
        nav.screen.read.side_effect = [merged, [word("240/240", 1190, 39)], merged, [word("29/240", 1190, 39)]]
        self.assertEqual(find_claim(self.frame, rewards.read_dialog(self.frame), 1, 30), ClaimSelection((753, 507), 240))
        self.assertIsNone(find_claim(self.frame, rewards.read_dialog(self.frame), 1, 30))
        self.assertIsNone(find_claim(self.frame, merged, 1, 30))

    def test_only_retries_pre_click_verification_and_never_repeats_after_submission(self):
        nav = Mock()
        nav.capture.return_value = self.frame
        nav.screen.read.return_value = self.fields
        nav.wait_for.side_effect = lambda recognize, *args, **kwargs: recognize(self.frame)
        nav.click_verified.side_effect = [ClickTargetChanged(), None]
        rewards = TrainingRewards(nav, Mock())
        rewards.open = Mock()
        rewards.leave = Mock(side_effect=TimeoutError())
        with self.assertRaises(TimeoutError):
            rewards.claim(1, 30)
        rewards.open.assert_called_once()
        self.assertEqual(nav.click_verified.call_count, 2)
        rewards.leave.assert_called_once()

    def test_energy_regeneration_before_click_uses_reverified_balance(self):
        nav = Mock()
        nav.wait_for.side_effect = lambda recognize, *args: recognize(self.frame)
        before = [*self.fields[:2], word("177/240", 1190, 39), *self.fields[3:]]
        after = [*self.fields[:2], word("178/240", 1190, 39), *self.fields[3:]]
        nav.capture.return_value = self.frame
        nav.screen.read.side_effect = [before, before, after, after, after]

        def click(button, verify):
            if not verify(self.frame):
                raise ClickTargetChanged()
            nav.screen.click(button)

        nav.click_verified.side_effect = click
        self.assertEqual(TrainingRewards(nav, Mock()).submit_claim(1, 30), 178)
        nav.screen.click.assert_called_once_with((753, 507))

    def test_claim_rechecks_selected_amount_after_hover(self):
        nav = Mock()
        nav.capture.return_value = self.frame
        nav.screen.read.return_value = self.fields
        nav.wait_for.side_effect = lambda recognize, *args, **kwargs: recognize(self.frame)
        nav.click_verified.side_effect = RuntimeError("画面已改变")
        with self.assertRaisesRegex(RuntimeError, "画面已改变"):
            TrainingRewards(nav, Mock()).claim(1, 30)
        button, verify = nav.click_verified.call_args.args
        self.assertEqual(button, (753, 507))
        self.assertTrue(verify(self.frame))
        self.assertFalse(verify(np.zeros_like(self.frame)))
        nav.click_verified.assert_called_once()

    def test_single_confirmation_requires_completed_reward_screen(self):
        rewards = [word("获得", 639, 189), word("300", 831, 453), word("确认", 640, 658)]
        for title in ("历练成功", "历练成坊"):
            result = [word(title, 638, 158), *rewards]
            self.assertEqual(find_exit(result), (640, 658))
            for index in range(len(result)):
                self.assertIsNone(find_exit(result[:index] + result[index + 1:]))
            for label in ("取消", "放弃奖励", "再来一次"):
                self.assertIsNone(find_exit([*result, word(label)]))
        self.assertIsNone(find_exit([word("历练失败", 638, 158), *rewards]))
        self.assertIsNone(find_exit([word("历练成功"), *rewards]))
        with self.assertRaises(RuntimeError):
            find_exit([word("历练成功", 638, 158), *rewards, word("补充精力")])

    def test_exit_does_not_retry_or_forfeit(self):
        self.assertIsNone(find_exit(self.fields))
        result = [word("历练完成"), word("退出历练", 470, 658), word("再来一次", 808, 658)]
        self.assertEqual(find_exit(result), (470, 658))
        self.assertEqual(find_exit([word("获得", 640, 189), *result[1:]]), (470, 658))
        self.assertIsNone(find_exit([word("历练成功"), word("退出历练", 808, 658)]))
