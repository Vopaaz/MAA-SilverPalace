import unittest
from itertools import count
from unittest.mock import Mock, call, patch

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.coffee_orders import BEANS, CUPS, INGREDIENTS, NEXT, CoffeeOrders, read_bean_and_cup, read_ingredients
from silverpalace.coffee_rewards import CoffeeClaim, CoffeeRewards, is_paid, read_balance, read_claim
from silverpalace.coffee_route import CoffeeRoute
from silverpalace.coffee_workshop import CoffeeOptions, CoffeeWorkshop


def word(text, x=600, y=235, score=0.99):
    return OCRResult(Rect(x, y, 34, 22), score, text)


def offer_fields(count="2/2", cost="消耗：4", balance="280/300+"):
    return [
        word("营业完成"), word("获得道具"), word("跳过并退出"), word("重新挑战"),
        word("领取奖励", 848, 647), word(count, 621, 387),
        word(cost, 825, 610), word(balance, 1154, 29),
    ]


class CoffeeBudgetTest(unittest.TestCase):
    def setUp(self):
        self.nav = Mock()
        self.task = CoffeeWorkshop(self.nav, Mock())
        self.task.route = Mock()
        self.task.orders = Mock()
        self.task.rewards = Mock()

    def test_all_and_capped_budgets_round_down_to_whole_shares(self):
        self.assertEqual(CoffeeOptions.from_params({"limit": 0}).budget(281), 280)
        self.assertEqual(CoffeeOptions.from_params({"limit": "13"}).budget(280), 12)
        self.assertEqual(CoffeeOptions(101).budget(17), 16)
        for value in ("0", False, True, None, -1, 1.5, "", "2.0", "2 ", "1e2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                CoffeeOptions.from_params({"limit": value})

    def test_exhausted_or_locked_skips_without_starting(self):
        self.nav.wait_for.return_value = 1
        self.task.run(CoffeeOptions(None))
        self.task.route.select_peak.assert_not_called()
        self.nav.wait_for.return_value = 75
        self.task.route.select_peak.return_value = False
        self.task.run(CoffeeOptions(None))
        self.assertEqual(self.task.route.leave.call_count, 2)
        self.task.route.start.assert_not_called()
        self.task.rewards.claim.assert_not_called()

    def test_multiple_rounds_stop_at_initial_budget_despite_natural_recovery(self):
        self.nav.wait_for.side_effect = [125, 125, True, 46, True]
        self.task.rewards.claim.side_effect = [80, 44]
        self.task.run(CoffeeOptions(None))
        self.assertEqual(self.task.orders.play.call_args_list, [call(self.task.rewards.is_summary)] * 2)
        self.assertEqual([c.args[1] for c in self.task.rewards.claim.call_args_list], [124, 44])
        self.task.route.leave.assert_called_once()

    def test_failure_does_not_repeat_or_claim(self):
        self.nav.wait_for.return_value = 200
        self.task.rewards.advance.return_value = None
        with self.assertRaisesRegex(RuntimeError, "停止重复"):
            self.task.run(CoffeeOptions(10))
        self.task.route.start.assert_called_once()
        self.task.route.leave.assert_called_once()
        self.task.rewards.claim.assert_not_called()


class CoffeeRewardTest(unittest.TestCase):
    def test_exact_balance_and_cost_only(self):
        self.assertEqual(read_claim(offer_fields()), CoffeeClaim(2, 2, 280))
        self.assertEqual(read_claim(offer_fields(balance="280/300(")), CoffeeClaim(2, 2, 280))
        for fields in (
            offer_fields("2/1"), offer_fields("0/1"), offer_fields("2/52"), offer_fields(cost="消耗：2"),
            offer_fields(balance="280/240"), offer_fields(balance="301/300"), offer_fields("2/2", "4"),
            [*offer_fields(), word("消耗：4", 825, 610)],
        ):
            self.assertIsNone(read_claim(fields))
        self.assertIsNone(read_balance([word("280/300", 1080, 27, 0.66)]))
        self.assertIsNone(read_balance([word("280/300", 500, 360)]))

    def test_unexpected_prompts_override_visible_rewards(self):
        for label in ("购买", "反应釜晶体", "行程计划表", "补充空闲行程", "确认支付", "兑换", "请选择"):
            with self.subTest(label=label), self.assertRaises(RuntimeError):
                read_claim([*offer_fields(), word(label)])

    def test_reduce_quantity_and_stop_on_unexpected_change(self):
        nav = Mock()
        task = CoffeeRewards(nav, Mock())
        task.offer = Mock(return_value=CoffeeClaim(1, 2, 280))
        self.assertEqual(task.limit_offer(CoffeeClaim(2, 2, 280), 3), CoffeeClaim(1, 2, 280))
        self.assertEqual(nav.click_verified.call_args.args[0], (530, 350))
        nav.click_verified.reset_mock()
        task.offer.return_value = CoffeeClaim(2, 2, 280)
        with self.assertRaises(RuntimeError):
            task.claim(CoffeeClaim(2, 2, 280), 2)
        nav.click_verified.assert_called_once()
        self.assertEqual(nav.click_verified.call_args.args[0], (530, 350))
        nav.click_verified.reset_mock()
        with self.assertRaises(RuntimeError):
            task.claim(CoffeeClaim(2, 2, 1), 6)
        nav.click_verified.assert_not_called()

    def test_full_round_only_claims_the_budgeted_share(self):
        nav = Mock()
        task = CoffeeRewards(nav, Mock())
        task.offer = Mock(side_effect=[CoffeeClaim(2, 3, 280), CoffeeClaim(1, 3, 280)])
        task.leave = Mock()
        with patch("silverpalace.coffee_rewards.uniform", return_value=0.65) as jitter:
            spent = task.claim(CoffeeClaim(3, 3, 280), 2)
        self.assertEqual(spent, 2)
        self.assertEqual(jitter.call_args_list, [call(0.43, 0.72)] * 2)
        self.assertEqual([c.args[0] for c in nav.click_verified.call_args_list], [
            (530, 350), (530, 350), (865, 658),
        ])
        task.leave.assert_called_once_with(CoffeeClaim(1, 3, 280))

    def test_exit_requires_coin_amount_and_updated_balance(self):
        paid = [word("营业完成"), word("获得道具"), word("重新挑战"), word("退出", 453, 648),
                word("4000"), word("276/300+", 1154, 29)]
        self.assertTrue(is_paid(paid, 276, 2))
        self.assertFalse(is_paid(paid, 276, 3))
        self.assertFalse(is_paid(paid, 272, 2))
        self.assertFalse(is_paid(offer_fields(), 280, 2))


class CoffeeOrderTest(unittest.TestCase):
    def test_orders_match_current_controls_instead_of_fixed_recipes(self):
        frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
        rng = np.random.default_rng(19)
        for i, (x, y) in enumerate(INGREDIENTS):
            pattern = rng.integers(0, 255, size=(15, 15, 3), dtype=np.uint8)
            positions = np.rint(np.arange(-21, 22, 3) * 1.36).astype(int)
            frame[y + positions[:, None], x + positions] = pattern
            if i in (1, 4, 6):
                slot = (1, 4, 6).index(i)
                x = (133, 201, 268)[slot]
                frame[155:198:3, x - 21:x + 22:3] = pattern
        self.assertEqual(read_bean_and_cup(frame), (BEANS[1], CUPS[1]))
        self.assertEqual(read_ingredients(frame), (INGREDIENTS[4], INGREDIENTS[6]))
        self.assertIsNone(read_bean_and_cup(np.zeros_like(frame)))

    def test_no_order_or_score_limit_before_game_summary(self):
        nav = Mock()
        orders = CoffeeOrders(nav, Mock())
        orders.verify_panel = Mock(return_value=True)
        orders.submit_step = Mock()
        result = Mock(side_effect=[False, True])
        steps = [None, *([1, 1, 2] * 60), None]
        with (
            patch("silverpalace.coffee_orders.monotonic", side_effect=count(0, 3)),
            patch("silverpalace.coffee_orders.identify_panel", side_effect=steps),
            patch("silverpalace.coffee_orders.read_bean_and_cup", return_value=(BEANS[0], CUPS[1])),
            patch("silverpalace.coffee_orders.read_ingredients", return_value=()),
        ):
            orders.play(result)
        self.assertEqual(orders.submit_step.call_args_list, [call((BEANS[0], CUPS[1]), 1), call((), 2)] * 60)
        self.assertEqual(result.call_count, 2)

    def test_stalled_order_times_out_without_clicking_again(self):
        nav = Mock()
        orders = CoffeeOrders(nav, Mock())
        orders.verify_panel = Mock(return_value=True)
        orders.submit_step = Mock()
        with (
            patch("silverpalace.coffee_orders.identify_panel", return_value=1),
            patch("silverpalace.coffee_orders.read_bean_and_cup", return_value=(BEANS[0], CUPS[1])),
            patch("silverpalace.coffee_orders.monotonic", side_effect=[0, 1, 2, 68]),
            self.assertRaises(TimeoutError),
        ):
            orders.play(Mock())
        orders.submit_step.assert_called_once()

    def test_human_pacing_is_interruptible_and_varies_between_inputs(self):
        nav = Mock()
        orders = CoffeeOrders(nav, Mock())
        orders.click_option = Mock(return_value=True)
        with patch("silverpalace.coffee_orders.uniform", side_effect=[0.52, 0.28, 0.41, 0.48]) as jitter:
            orders.submit_step((BEANS[0], CUPS[0]), 1)
        self.assertEqual(jitter.call_args_list, [
            call(0.43, 0.77), call(0.27, 0.53), call(0.27, 0.53), call(0.45, 0.75),
        ])
        self.assertEqual(nav.wait.call_args_list, [call(0.52), call(0.28), call(0.41), call(0.48)])
        self.assertEqual(orders.click_option.call_args_list, [call(BEANS[0], 1), call(CUPS[0], 1), call(NEXT, 1)])
        with patch("silverpalace.coffee_orders.uniform", return_value=0.51) as jitter:
            orders.submit_step((), 2)
        self.assertEqual(jitter.call_args_list, [call(0.33, 0.63), call(0.45, 0.75)])
        nav.wait.side_effect = InterruptedError()
        orders.click_option.reset_mock()
        with self.assertRaises(InterruptedError):
            orders.submit_step((BEANS[1],), 2)
        orders.click_option.assert_not_called()

    def test_no_click_after_panel_changes(self):
        nav = Mock()
        nav.capture.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
        CoffeeOrders(nav, Mock()).submit_step((BEANS[0], CUPS[0]), 1)
        nav.screen.click.assert_not_called()


class CoffeeRouteTest(unittest.TestCase):
    def test_counter_accepts_the_inner_key_without_lowering_confidence(self):
        nav = Mock()
        route = CoffeeRoute(nav, Mock())
        nav.screen.in_world.return_value = True
        regions = {
            (696, 356, 112, 39): [OCRResult(Rect(707, 368, 53, 13), 0.999, "咖啡工坊")],
            (621, 366, 18, 20): [word("F", 621, 366, 0.756)],
            (622, 367, 16, 18): [word("F", 622, 367, 0.997)],
        }
        nav.screen.read.side_effect = lambda image, region, **kwargs: regions.get(region, [])
        self.assertTrue(route.at_counter(Mock()))
        regions[(622, 367, 16, 18)] = [word("E")]
        self.assertFalse(route.at_counter(Mock()))
        regions[(621, 366, 18, 20)] = [word("F")]
        self.assertTrue(route.at_counter(Mock()))
        regions[(696, 356, 112, 39)] = [word("领取奖励", 707, 368)]
        self.assertFalse(route.at_counter(Mock()))

    def test_counter_requires_world_and_rechecks_prompt_before_pressing_f(self):
        nav = Mock()
        route = CoffeeRoute(nav, Mock())
        nav.screen.in_world.return_value = False
        self.assertFalse(route.at_counter(Mock()))
        nav.screen.read.assert_not_called()
        route.is_workshop = Mock(return_value=False)
        route.at_counter = Mock(side_effect=[True, True, True, False])
        nav.wait_for.side_effect = lambda identify, *_: identify(nav.capture())
        with self.assertRaisesRegex(RuntimeError, "交互提示已改变"):
            route.open()
        nav.press_key.assert_not_called()

    def test_exit_requires_specific_question_and_position(self):
        nav = Mock()
        route = CoffeeRoute(nav, Mock())
        base = [word("结束经营"), word("返回"), word("退出", 736, 415)]
        for question, accepted in (("是否退出咖啡工坊？", True), ("是否退出游戏？", False)):
            nav.screen.read.return_value = [*base, word(question)]
            self.assertEqual(route.is_exit_prompt(Mock()), accepted)

    def test_daily_workshop_does_not_enable_peak_start(self):
        nav = Mock()
        route = CoffeeRoute(nav, Mock())
        nav.screen.read.side_effect = [
            [word("咖啡工坊"), word("日常营业"), word("峰值营业")],
            [word("营业奖励"), word("历史最高营收额"), word("开始制作", 1080, 610)],
        ]
        self.assertFalse(route.is_peak(Mock()))
