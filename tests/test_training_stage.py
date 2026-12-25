import unittest
from unittest.mock import Mock

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.training_stage import TrainingStage, read_tier, read_tiers
from silverpalace.training_rewards import TrainingRewards, find_claim, find_exit, read_claim_row, read_price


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
        self.assertEqual(find_claim(self.frame, self.fields, 1, 30), (753, 507))
        self.assertIsNone(find_claim(self.frame, self.fields, 2, 60))
        self.assertIsNone(find_claim(self.frame, self.fields, 1, 60))
        self.assertIsNone(read_price([word("30"), word("60")]))

    def test_double_requires_selected_row_and_sufficient_energy(self):
        self.frame[400:416, 868:884] = (138, 195, 217)
        self.assertIsNone(find_claim(self.frame, self.fields, 2, 60))
        self.frame[310:326, 868:884] = 0
        self.assertEqual(find_claim(self.frame, self.fields, 2, 60), (753, 507))
        low = [*self.fields[:2], word("59/240", 1190, 39), *self.fields[3:]]
        self.assertIsNone(find_claim(self.frame, low, 2, 60))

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

    def test_exit_does_not_retry_or_forfeit(self):
        self.assertIsNone(find_exit(self.fields))
        result = [word("历练完成"), word("退出历练", 470, 658), word("再来一次", 808, 658)]
        self.assertEqual(find_exit(result), (470, 658))
        self.assertEqual(find_exit([word("获得", 640, 189), *result[1:]]), (470, 658))
        self.assertIsNone(find_exit([word("历练成功"), word("退出历练", 808, 658)]))
