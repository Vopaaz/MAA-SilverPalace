import unittest
from contextlib import nullcontext
from unittest.mock import Mock, call, patch

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.combat import BattleState
from silverpalace.hotel.checkout import CheckoutApproach, find_checkout_portal
from silverpalace.hotel.encounter import HotelEncounter, can_confirm, is_card_notice, read_battle
from silverpalace.hotel.lobby import HotelLobby, TierUnavailable, is_tier_page, matches_tier, read_progress, unlocked_tiers
from silverpalace.hotel.doorway import DoorApproach, Threshold, find_thresholds
from silverpalace.hotel.movement import HotelMovement, find_distant_door, find_target, has_bonus
from silverpalace.hotel.options import HotelOptions
from silverpalace.hotel.rewards import HotelRewards, panel_score, pending_weekly, read_offer
from silverpalace.hotel.rooms import Choice, check_notice, choose_card, choose_dialogue, find_door, find_progress_action, is_defeat, read_room
from silverpalace.hotel.run import HotelRun, can_move, is_checkout, is_partial_settlement, matches_active_room, read_room_hud
from silverpalace.hotel.task import Hotel
from silverpalace.navigation import GameNavigator
from silverpalace.vision import Screen
from silverpalace.windows import TARGET_SIZE


def word(text, x=640, y=350, score=0.99):
    return OCRResult(Rect(x - 12, y - 8, 24, 16), score, text)


def distant_doorways(*centers):
    image = np.zeros((720, 1280, 3), np.uint8)
    for center in centers:
        image[372:376, center - 14:center + 14] = (110, 185, 230)
    return image


def checkout_portal(center, width=28, top=256):
    image = np.zeros((720, 1280, 3), np.uint8)
    left = center - width // 2
    portal = image[top:top + width * 2, left:left + width]
    border = width // 4
    portal[:, :border] = portal[:, -border:] = (165, 110, 102)
    portal[:border] = portal[-border:] = (165, 110, 102)
    portal[2:5, 4:-4] = portal[-5:-2, 4:-4] = (214, 155, 146)
    return image


def distant_icon(x, y=282, color=(101, 90, 140)):
    image = np.zeros((720, 1280, 3), np.uint8)
    image[y-18:y-10, x-4:x+4] = 195
    image[y-16:y-12, x-2:x+2] = color
    image[y-3:y+2, x-10:x+10:2] = 205
    return image


def options(**params):
    base = dict(run_limit="weekly", stop_after_claims=False, claims="off", difficulty="auto", wing="辉煌岁月")
    return HotelOptions.from_params({**base, **params})


def tier_page(wing="辉煌岁月"):
    return [word(wing + "层级", 1010, 77), word("推荐队伍等级", 1002, 132),
            word("通关会员印章", 1002, 174), word("规则说明", 1126, 43), word("登记入住", 1093, 657)]


def offer(balance=126):
    return [
        word("住宿激励", 364, 191), word("消耗精力获得住宿激励", 639, 364), word("放弃", 411, 505),
        word("单倍领取", 669, 506), word("双倍领取", 901, 506), word("x60", 584, 504),
        word("×120", 799, 504), word(f"{balance}/240+", 1180, 38)
    ]


class HotelOptionTest(unittest.TestCase):
    def test_auto_prefers_highest_merit_then_lowest_sufficient_tier(self):
        unlocked = (1, 2, 3)
        self.assertEqual(options().rank_tiers(unlocked, 0)[0], 3)
        self.assertEqual(options().rank_tiers(unlocked, 2500)[0], 2)
        self.assertEqual(options().rank_tiers(unlocked, 2800)[0], 1)
        self.assertEqual(options(claims="1").rank_tiers(unlocked, 2800)[0], 1)
        self.assertEqual(options(difficulty="lowest").rank_tiers(unlocked, 0), (1,))
        self.assertEqual(options(difficulty="highest").rank_tiers(unlocked, 2800), (3,))
        self.assertEqual(options(difficulty="4").rank_tiers(unlocked, 0), ())

    def test_reject_inconsistent_and_invalid_config(self):
        for invalid in (dict(run_limit="unlimited"), dict(run_limit="unlimited", claims="all"), dict(run_limit="-1"),
                        dict(stop_after_claims=True), dict(stop_after_claims="false"), dict(wing="其他"),
                        dict(claims=True), dict(claims="0"), dict(difficulty="7")):
            with self.subTest(params=invalid), self.assertRaises(ValueError):
                options(**invalid)

    def test_stop_toggle_is_independent_of_weekly_and_fixed_limits(self):
        for runs in ("weekly", "2"):
            for stop in (False, True):
                plan = options(run_limit=runs, claims="2", stop_after_claims=stop)
                self.assertEqual(plan.should_enter(1500, 1, 0), not stop)
                self.assertTrue(plan.should_enter(1500, 1, 1))
                self.assertFalse(plan.should_enter(3000, 2, 2))
                self.assertEqual(plan.should_enter(3000, 1, 1), runs == "2")

    def test_unlimited_uses_requested_shares_within_energy_budget(self):
        self.assertEqual(options().allowed_claims(240), 0)
        self.assertEqual(options(run_limit="unlimited", stop_after_claims=True, claims="all").allowed_claims(179), 2)
        self.assertEqual(options(run_limit="unlimited", stop_after_claims=True, claims="1").allowed_claims(240), 1)
        self.assertTrue(options(run_limit="unlimited", stop_after_claims=True, claims="1").should_enter(3000, 3, 1))
        self.assertFalse(options(run_limit="unlimited", stop_after_claims=True, claims="1").should_enter(0, 0, 0))

    def test_fixed_run_respects_fixed_tier_and_ignores_weekly_cap(self):
        config = options(run_limit="1", difficulty="2")
        self.assertTrue(config.should_enter(3000, 0, 0))
        self.assertFalse(config.should_enter(3000, 1, 0))
        self.assertEqual(config.rank_tiers((1, 2, 3), 3000), (2,))


class HotelTaskTest(unittest.TestCase):
    def setUp(self):
        self.task = Hotel(Mock(), Mock())
        self.task.navigator.capture.return_value = np.zeros((720, 1280, 3), np.uint8)
        self.task.lobby = self.lobby = Mock()
        self.task.combat = Mock()
        self.task.combat.simplified_mode.return_value = nullcontext()
        self.lobby.open.return_value = 240
        self.lobby.progress.return_value = 3000

    def test_full_week_claims_without_entering_or_changing_mode(self):
        self.lobby.progress.return_value = 3000
        self.task.run(options(claims="all"))
        self.lobby.collect_weekly.assert_called_once_with(3000)
        self.lobby.leave.assert_called_once()
        self.task.combat.simplified_mode.assert_not_called()
        self.lobby.enter.assert_not_called()

    @patch("silverpalace.hotel.task.HotelRun")
    def test_fixed_runs_reselect_newly_unlocked_tiers_without_spending_energy(self, visit):
        config = options(run_limit="3", wing="窃语与秘辛", difficulty="highest")
        unlocked = iter(((1,), (1, 2), (1, 2, 3)))
        self.lobby.select.side_effect = lambda plan, score: plan.rank_tiers(next(unlocked), score)[0]
        self.lobby.progress.return_value = 3000
        visit.return_value.play.return_value = 0
        self.task.run(config)
        self.assertEqual(self.lobby.enter.call_args_list, [call(config, tier) for tier in (1, 2, 3)])
        self.assertEqual(visit.call_args_list, [call(self.task.combat, 0)] * 3)
        self.lobby.collect_weekly.assert_called_once_with(3000)

    @patch("silverpalace.hotel.task.HotelRun")
    def test_resumed_specific_battle_counts_toward_requested_runs(self, visit):
        nav = self.task.navigator
        nav.screen.in_world.return_value = False
        self.lobby.has_tab.return_value = False
        self.lobby.read.return_value = [
            word("进度", 51, 87), word("2/12", 54, 109), word("窃语与秘辛层级难度I", 110, 170),
            word("选择一扇门进入下一房间", 130, 203),
        ]
        nav.wait_for.side_effect = lambda read, *_: self.assertTrue(read(nav.capture()))
        config = options(run_limit="3", wing="窃语与秘辛", difficulty="highest")
        self.lobby.select.side_effect = [2, 3]
        visit.return_value.play.return_value = 0
        self.task.run(config)
        self.assertEqual(visit.call_args_list, [call(self.task.combat, 0)] * 3)
        self.assertEqual(self.lobby.enter.call_args_list, [call(config, 2), call(config, 3)])
        self.lobby.enter_lobby.assert_not_called()
        self.lobby.leave.assert_called_once()
        self.task.combat.restore_pending.assert_called_once()

    @patch("silverpalace.hotel.task.HotelRun")
    def test_weekly_limit_and_claims_are_independent(self, visit):
        self.lobby.progress.side_effect = [0, 0, 500, 1000]
        visit.return_value.play.return_value = 0
        self.task.run(options(run_limit="2", claims="1"))
        self.assertEqual(visit.call_args_list, [call(self.task.combat, 1), call(self.task.combat, 0)])
        self.lobby.collect_weekly.assert_called_with(1000)

    @patch("silverpalace.hotel.task.HotelRun")
    def test_fixed_limit_keeps_fighting_after_exhaustion_only_when_switch_is_off(self, visit):
        for stop, expected in ((False, [1, 0, 0]), (True, [1])):
            with self.subTest(stop=stop):
                visit.reset_mock()
                self.lobby.open.return_value = 119
                visit.return_value.play.return_value = 0
                self.task.run(options(run_limit="3", claims="all", stop_after_claims=stop))
                self.assertEqual([c.args[1] for c in visit.call_args_list], expected)

    @patch("silverpalace.hotel.task.HotelRun")
    def test_weekly_can_stop_at_claim_limit_or_continue_without_claiming(self, visit):
        for stop, expected in ((True, [1]), (False, [1, 0])):
            with self.subTest(stop=stop):
                visit.reset_mock()
                self.lobby.progress.side_effect = [1000, 1000, 2000, 3000]
                visit.return_value.play.return_value = 0
                self.task.run(options(claims="1", stop_after_claims=stop))
                self.assertEqual([c.args[1] for c in visit.call_args_list], expected)

    @patch("silverpalace.hotel.task.HotelRun")
    def test_unlimited_cannot_loop_when_no_reward_is_collected(self, visit):
        self.lobby.open.return_value = 120
        visit.return_value.play.return_value = 2
        with self.assertRaisesRegex(RuntimeError, "进度"):
            self.task.run(options(run_limit="unlimited", claims="all", stop_after_claims=True))
        self.lobby.enter.assert_called_once()

    @patch("silverpalace.hotel.task.HotelRun")
    def test_auto_resolves_the_wing_again_each_visit(self, visit):
        auto = options(run_limit="2", wing="auto")
        first = auto.for_wing("窃语与秘辛")
        second = auto.for_wing("辉煌岁月")
        self.lobby.select_best_wing.side_effect = [(first, 2), (second, 1)]
        self.lobby.progress.side_effect = [1750, 1750, 2750, 2950]
        visit.return_value.play.return_value = 0
        self.task.run(auto)
        self.assertEqual(self.lobby.select_best_wing.call_args_list, [call(auto, 1750), call(auto, 2750)])
        self.assertEqual(self.lobby.enter.call_args_list, [call(first, 2), call(second, 1)])
        self.assertEqual(self.lobby.return_from_visit.call_args_list, [call(first), call(second)])

    @patch("silverpalace.hotel.task.HotelRun")
    def test_no_weekly_progress_never_starts_another_run(self, visit):
        self.lobby.progress.return_value = 500
        visit.return_value.play.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "进度"):
            self.task.run(options())
        self.lobby.enter.assert_called_once()

    @patch("silverpalace.hotel.task.HotelRun")
    def test_resuming_from_tier_page_only_claims_weekly_rewards_and_restores_mode(self, visit):
        self.task.navigator.screen.in_world.return_value = False
        self.lobby.has_tab.return_value = False
        self.lobby.read.return_value = tier_page()
        self.lobby.progress.return_value = 3000
        config = options(difficulty="3", run_limit="1")
        self.task.run(config)
        self.lobby.exit_tier_page.assert_called_once_with(config)
        self.lobby.collect_weekly.assert_called_once_with(3000)
        self.lobby.leave.assert_called_once()
        self.task.combat.restore_pending.assert_called_once()
        visit.assert_not_called()
        self.lobby.enter.assert_not_called()

    @patch("silverpalace.hotel.task.HotelRun")
    def test_resume_rechecks_room_counter_when_tier_and_difficulty_are_separate(self, visit):
        nav = self.task.navigator
        nav.screen.in_world.return_value = False
        self.lobby.has_tab.return_value = False
        self.lobby.read.return_value = [
            word("辉煌岁月层级", 77, 168), word("1585", 90, 149), word("选择", 66, 203),
            word("扇进下房间", 115, 203), word("难度Ⅲ", 149, 168), word("冲刺", 1198, 664),
        ]
        self.assertTrue(can_move(self.lobby.read.return_value))
        self.assertFalse(can_move(self.lobby.read.return_value[:-1]))
        nav.screen.read.side_effect = [
            [word("进度", 52, 83)], [word("9/12", 53, 108)],
            [word("辉煌岁月层级难度Ⅲ", 104, 168)],
        ]
        nav.wait_for.side_effect = lambda read, *_: self.assertTrue(read(nav.capture()))
        self.task.run(options(difficulty="3", run_limit="1"))
        visit.assert_called_once_with(self.task.combat, 0)
        self.lobby.enter.assert_not_called()

    @patch("silverpalace.hotel.task.HotelRun")
    def test_resume_rechecks_the_tier_when_the_full_frame_misreads_the_wing(self, visit):
        nav = self.task.navigator
        nav.screen.in_world.return_value = False
        self.lobby.has_tab.return_value = False
        self.lobby.read.return_value = [
            word("进度", 50, 87), word("5/12", 51, 109), word("辉焊岁月层级难度Ⅲ", 105, 170),
            word("选择·扇门进入下·房间", 124, 203),
        ]
        nav.screen.read.return_value = [word("辉煌岁月层级难度Ⅲ", 104, 168)]
        nav.wait_for.side_effect = lambda read, *_: self.assertTrue(read(nav.capture()))
        self.task.run(options(difficulty="3", run_limit="1"))
        nav.screen.read.assert_called_once_with(nav.capture.return_value, (24, 154, 160, 28), line=True)
        visit.assert_called_once_with(self.task.combat, 0)

    @patch("silverpalace.hotel.task.HotelRun")
    def test_resume_last_room_when_full_frame_ocr_drops_a_stroke(self, visit):
        nav = self.task.navigator
        nav.screen.in_world.return_value = False
        self.lobby.has_tab.return_value = False
        tier = word("窃语与秘辛层级难度I", 110, 170)
        self.lobby.read.return_value = [
            word("进度", 50, 87), word("12/12", 51, 109), tier, word("交互后结算本局", 98, 203),
        ]
        frame = nav.capture.return_value
        frame[165:177, 179:181] = frame[165:177, 184:186] = (140, 210, 225)
        nav.wait_for.side_effect = lambda read, *_: self.assertTrue(read(frame))
        visit.return_value.play.return_value = 0
        self.task.run(options(wing="窃语与秘辛", difficulty="2", run_limit="1"))
        visit.assert_called_once_with(self.task.combat, 0)
        self.lobby.open.assert_not_called()
        self.lobby.enter.assert_not_called()
        self.task.combat.restore_pending.assert_called_once()

    @patch("silverpalace.hotel.task.HotelRun")
    def test_resume_reads_the_complete_tier_for_the_longest_wing(self, visit):
        nav = self.task.navigator
        nav.screen.in_world.return_value = False
        self.lobby.has_tab.return_value = False
        self.lobby.read.return_value = [
            word("进度", 50, 87), word("12/12", 51, 109), word("交互后结算本局", 98, 203),
        ]
        nav.screen.read.return_value = [word("窃语与秘辛层级难度Ⅱ", 110, 170)]
        nav.wait_for.side_effect = lambda read, *_: self.assertTrue(read(nav.capture()))
        self.task.run(options(wing="auto", difficulty="2", run_limit="1"))
        nav.screen.read.assert_called_once_with(nav.capture.return_value, (24, 154, 174, 28), line=True)
        visit.assert_called_once_with(self.task.combat, 0)

    @patch("silverpalace.hotel.task.HotelRun")
    def test_resumed_weekly_stay_never_opens_a_second_visit(self, visit):
        nav = self.task.navigator
        nav.screen.in_world.return_value = False
        self.lobby.has_tab.return_value = False
        self.lobby.read.return_value = [
            word("进度", 50, 87), word("3/12", 51, 109), word("辉煌岁月层级难度Ⅲ", 105, 170),
            word("与目标交互后进行随机事件", 133, 203),
        ]
        nav.wait_for.side_effect = lambda read, *_: self.assertTrue(read(nav.capture()))
        self.lobby.progress.return_value = 2000
        visit.return_value.play.return_value = 0
        self.task.run(options(difficulty="3", run_limit="1"))
        visit.assert_called_once_with(self.task.combat, 0)
        self.lobby.open.assert_not_called()
        self.lobby.enter.assert_not_called()
        self.lobby.collect_weekly.assert_called_once_with(2000)
        self.lobby.leave.assert_called_once()
        self.task.combat.restore_pending.assert_called_once()

    @patch("silverpalace.hotel.task.HotelRun")
    def test_unlimited_freezes_budget_and_collects_weekly_even_at_full_score(self, visit):
        self.lobby.progress.return_value = 3000
        self.lobby.open.return_value = 179
        visit.return_value.play.side_effect = [1, 0]
        self.task.run(options(run_limit="unlimited", stop_after_claims=True, claims="all"))
        self.assertEqual(visit.call_args_list, [call(self.task.combat, 2), call(self.task.combat, 1)])
        self.lobby.collect_weekly.assert_called_once_with(3000)

    @patch("silverpalace.hotel.task.HotelRun")
    def test_defeat_collects_earned_rewards_then_leaves_without_retry(self, visit):
        self.lobby.progress.side_effect = [1000, 1000, 1900]
        visit.return_value.defeated = True
        visit.return_value.play.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "战斗失败"):
            self.task.run(options())
        self.lobby.enter.assert_called_once()
        self.lobby.collect_weekly.assert_called_with(1900)
        self.assertEqual(self.lobby.leave.call_count, 2)

    @patch("silverpalace.hotel.task.HotelRun")
    def test_resume_from_initial_card_selection_counts_the_current_stay(self, visit):
        nav = self.task.navigator
        nav.screen.in_world.return_value = False
        self.lobby.has_tab.return_value = False
        self.lobby.read.return_value = [
            word("催化剂选择", 113, 42), word("查看催化剂", 939, 39),
            word("复活已死亡的主控角色", 640, 352), word("确认", 1143, 658),
        ]
        nav.wait_for.side_effect = lambda read, *_: self.assertTrue(read(nav.capture()))
        visit.return_value.play.return_value = 0
        self.task.run(options(wing="摩登时代", difficulty="highest", run_limit="1"))
        visit.assert_called_once_with(self.task.combat, 0)
        self.lobby.open.assert_not_called()
        self.lobby.enter.assert_not_called()
        self.task.combat.restore_pending.assert_called_once()

    def test_resume_checkout_without_weekly_merit_exits_once_and_finishes_the_requested_run(self):
        summary = [word("退房离店", 639, 38), word("12/12", 662, 68),
                   word("会员特权", 364, 455), word("积分兑换", 467, 455),
                   word("退出", 528, 658), word("重新挑战", 750, 657)]
        config = options(wing="窃语与秘辛", difficulty="highest", run_limit="1")
        nav = self.task.navigator
        self.task.combat.navigator = nav
        nav.screen.in_world.return_value = False
        self.lobby.has_tab.return_value = False
        self.lobby.read.return_value = summary
        nav.screen.read.return_value = summary
        nav.wait_for.side_effect = lambda read, *_: self.assertTrue(read(nav.capture()))
        nav.click_verified.side_effect = lambda _, verify: self.assertTrue(verify(nav.capture()))

        self.task.run(config)

        self.assertEqual([c.args[0] for c in nav.click_verified.call_args_list], [(528, 658)])
        self.lobby.return_from_visit.assert_called_once_with(config)
        self.lobby.collect_weekly.assert_called_once_with(3000)
        self.lobby.leave.assert_called_once()
        self.lobby.open.assert_not_called()
        self.lobby.enter.assert_not_called()
        self.task.combat.restore_pending.assert_called_once()

    def test_recognized_loss_clicks_only_settle_confirm_and_exit(self):
        loss = [word("战斗失败", 639, 159), word("终止并结算", 470, 657), word("重新挑战", 809, 657),
                word("尝试重新选择催化剂、礼宾卡或纪念品", 635, 253)]
        confirmation = [word("客房寻珍", 364, 193), word("当前进度可获得以上奖励，是否结算？", 636, 386),
                        word("取消", 525, 508), word("确认", 753, 508), word("900", 736, 341)]
        summary = [word("住宿中止", 639, 37), word("每周报酬", 312, 454),
                   word("退出", 528, 658), word("重新挑战", 750, 657)]
        self.assertFalse(is_defeat(loss[:-1]))
        self.assertFalse(is_partial_settlement(confirmation + [word("消耗精力")]))
        with self.assertRaises(RuntimeError):
            check_notice(loss + [word("反应釜晶体")])
        visit = HotelRun(self.task.combat, 0)
        pages = [loss, confirmation, summary]
        frames = iter(pages)
        nav = visit.navigator
        nav.capture.side_effect = [loss, summary]
        nav.wait_for.side_effect = lambda identify, *_: identify(next(destinations))
        destinations = iter([confirmation, summary])
        nav.click_verified.side_effect = lambda _, verify: self.assertTrue(verify(next(frames)))
        visit.rewards.read = lambda f: f
        self.assertEqual(visit.play(), 0)
        self.assertTrue(visit.defeated)
        self.assertEqual([c.args[0] for c in nav.click_verified.call_args_list], [(470, 657), (753, 508), (528, 658)])


class HotelEncounterVerificationTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((720, 1280, 3), np.uint8)
        self.screen = Mock(spec=Screen, window=Mock())
        self.screen.window.client_size.return_value = TARGET_SIZE
        self.screen.capture.return_value = self.image
        self.wait = Mock()
        self.visit = HotelRun(Mock(navigator=GameNavigator(self.screen, self.wait)), 0)
        self.scene = [word("进度", 45, 80), word("随机事件", 399, 153),
                      word("旅馆访客", 448, 566), word("还有另一种可能。", 643, 595)]

    def test_revive_effect_is_an_option_and_only_enabled_confirmation_is_clicked(self):
        fields = [word("催化剂选择", 113, 42), word("查看催化剂", 939, 39), word("确认", 1143, 658),
                  word("普攻会触发燃烧", 330, 352), word("复活已死亡的主控角色。该效", 640, 352),
                  word("果同一场战斗内只可触发1", 640, 372), word("协战", 583, 474),
                  word("普攻会触发[真实][低频]", 947, 352), word("R刷新", 918, 658)]
        self.screen.read.return_value = fields
        self.assertTrue(self.visit.advance_room(self.image, fields, 3))
        self.screen.click.assert_called_once_with((945, 303))
        self.image[644:673, 1090:1205] = 180
        self.assertTrue(self.visit.advance_room(self.image, fields, 0))
        self.assertEqual(self.screen.click.call_args_list, [call((945, 303)), call((1143, 658))])

    def test_incomplete_card_screen_does_not_fall_back_to_generic_confirmation(self):
        fields = [word("催化剂选择", 113, 42), word("确认", 1143, 658)]
        self.screen.read.return_value = fields
        self.assertFalse(self.visit.advance_room(self.image, fields, 3))
        self.assertFalse(matches_active_room(fields, "摩登时代", "2"))
        self.screen.click.assert_not_called()

    def test_room_counter_is_optional_when_dialogue_and_event_identify_the_room(self):
        for counter in ([], [word("7112", 48, 103)], [word("1/12", 48, 103, 0.4)]):
            with self.subTest(counter=counter):
                before = [*self.scene, word("7/12", 48, 103)]
                after = [*self.scene, *counter]
                self.assertIsNone(read_room(after))
                self.assertTrue(matches_active_room(after, "辉煌岁月", "3"))
                self.screen.read.return_value = after
                self.assertTrue(self.visit.advance_room(self.image, before, 0))
                self.screen.click.assert_called_once_with((640, 595))
                self.screen.click.reset_mock()
        self.assertIsNone(choose_dialogue(self.scene[1:]))
        self.assertIsNone(choose_dialogue(self.scene[:-1]))

    def test_changed_option_discards_old_click_and_uses_next_frame(self):
        first = [*self.scene, word("3/12", 48, 103), word("走左侧", 900, 320)]
        next_frame = [*self.scene, word("3/12", 48, 103), word("走右侧", 900, 390)]
        self.screen.read.return_value = next_frame
        self.assertFalse(self.visit.advance_room(self.image, first, 0))
        self.screen.click.assert_not_called()
        self.assertTrue(self.visit.advance_room(self.image, next_frame, 0))
        self.screen.click.assert_called_once_with((900, 390))

    def test_persistent_target_changes_cannot_extend_the_recognition_deadline(self):
        self.screen.read.side_effect = lambda *_: self.scene if self.screen.read.call_count % 2 else []
        with patch("silverpalace.hotel.run.monotonic", side_effect=range(0, 100, 5)):
            with self.assertRaisesRegex(TimeoutError, "旅馆画面未识别"):
                self.visit.play()
        self.screen.click.assert_not_called()

    def test_invalidated_prompt_is_rechecked_but_focus_and_payment_errors_stop(self):
        prompt = [word("继续", 675, 525)]
        self.screen.read.return_value = []
        self.assertFalse(self.visit.advance_room(self.image, prompt, 2))
        self.screen.read.return_value = [*prompt, word("补充精力")]
        with self.assertRaisesRegex(RuntimeError, "消费"):
            self.visit.advance_room(self.image, prompt, 2)
        self.screen.window.hover_game_point.return_value = False
        with self.assertRaisesRegex(RuntimeError, "前台"):
            self.visit.advance_room(self.image, self.scene, 0)
        self.screen.click.assert_not_called()


class HotelRecognitionTest(unittest.TestCase):
    def test_room_reread_replaces_fragments_without_repeating_the_objective(self):
        screen = Mock()
        image = np.zeros((720, 1280, 3), np.uint8)
        objective = word("选择一扇门进入下一房间", 140, 203)
        fields = [word("进度", 50, 87), OCRResult(Rect(38, 103, 12, 15), 0.98, "1"),
                  word("冲刺", 1210, 633), objective]
        screen.read.return_value = [OCRResult(Rect(26, 96, 54, 25), 0.99, "1/12")]
        result = read_room_hud(screen, image, fields)
        self.assertEqual(read_room(result), (1, 12))
        self.assertEqual(result.count(objective), 1)
        self.assertIsNone(read_room(fields))
        screen.read.assert_called_once_with(image, (26, 96, 54, 25), line=True)

    def test_only_fragments_from_the_same_read_can_form_a_room_number(self):
        self.assertEqual(read_room([word("1", 38, 109), word("1/12", 63, 109)]), (11, 12))
        screen = Mock()
        screen.read.side_effect = [[word("/12", 63, 109)], []]
        fields = [word("进度", 50, 87), word("1", 38, 109), word("跳跃", 1210, 633)]
        self.assertIsNone(read_room(read_room_hud(screen, Mock(), fields)))

    @patch("silverpalace.hotel.doorway.TRACE_PATH")
    @patch("silverpalace.hotel.doorway.monotonic")
    def test_isolated_room_jump_keeps_the_search_until_the_next_room(self, clock, trace_path):
        visit = HotelRun(Mock(), 0)
        objective = word("选择一扇门进入下一房间", 140, 203)
        hud = [word("进度", 50, 87), objective]
        first = [*hud, word("1/12", 53, 109), word("战斗", 640, 195)]
        clock.return_value = 10
        visit.navigate(first)
        door = visit.movement.door
        visit.claimed = True
        clock.return_value = 21
        visit.navigate([*hud, word("11/12", 53, 109)])
        self.assertEqual(visit.current_room, 1)
        self.assertTrue(visit.claimed)
        self.assertIs(door, visit.movement.door)
        self.assertEqual(len(door.trace), 1)
        visit.navigate(first)
        self.assertEqual(door.started, 10)
        clock.return_value = 110
        visit.navigate([*hud, word("2/12", 53, 109)])
        self.assertEqual(visit.current_room, 2)
        self.assertFalse(visit.claimed)
        self.assertEqual(visit.movement.door.started, 110)
        self.assertEqual(visit.movement.door.last_action, "S")
        self.assertEqual(visit.combat.report.call_count, 2)
        trace_path.write_text.assert_not_called()

    def test_resumed_room_accepts_a_verified_correction_after_a_bad_initial_read(self):
        visit = HotelRun(Mock(), 0)
        visit.observe_room([word("11/12", 53, 109)])
        self.assertEqual(visit.current_room, 11)
        for number in (1, 2, 4):
            self.assertFalse(visit.observe_room([word(f"{number}/12", 53, 109)]))
            self.assertEqual(visit.current_room, 11)
        self.assertTrue(visit.observe_room([word("4/12", 53, 109)]))
        self.assertEqual(visit.current_room, 4)

    def test_battle_frame_can_confirm_a_room_change_before_the_progress_disappears(self):
        visit = HotelRun(Mock(), 0)
        visit.observe_room([word("4/12", 53, 109)])
        visit.movement.door.started = 10
        battle = [word("进度", 50, 87), word("5/12", 53, 109), word("简化模式"),
                  word("锁定"), word("击败所有敌人：0/6", 125, 203)]
        self.assertTrue(visit.advance_room(Mock(), battle, 0))
        self.assertEqual(visit.current_room, 5)
        self.assertIsNone(visit.movement.door.started)
        visit.combat.perform_action.assert_called_once()

    def test_combat_clock_ends_previous_door_search_without_guessing_a_room_number(self):
        visit = HotelRun(Mock(), 1)
        visit.observe_room([word("4/12", 53, 109)])
        visit.movement.door.started = 10
        visit.movement.door.expected_x = 721
        visit.claimed = True
        visit.battle_seconds = 15
        battle = [word("简化模式"), word("锁定"), word("04:56.18", 638, 115)]
        self.assertTrue(visit.advance_room(Mock(), battle, 0))
        self.assertIsNone(visit.movement.door.started)
        self.assertIsNone(visit.movement.door.expected_x)
        self.assertEqual(visit.battle_seconds, 296)
        self.assertEqual(visit.current_room, 4)
        self.assertTrue(visit.claimed)

    @patch("silverpalace.hotel.run.monotonic")
    def test_only_decreasing_battle_clock_extends_room_timeout(self, clock):
        clock.return_value = 10
        visit = HotelRun(Mock(), 1)
        visit.observe_battle_progress([word("04:56.18", 638, 115)])
        clock.return_value = 590
        visit.observe_battle_progress([word("①)01:42,81", 638, 115)])
        self.assertEqual(visit.last_progress, 590)
        clock.return_value = 675
        for label in ("01:42.81", "02:01.14", "01:71.30", "击败所有敌人：3/12"):
            visit.observe_battle_progress([word(label, 638, 115)])
        visit.observe_battle_progress([word("01:18", 325, 345)])
        self.assertEqual(visit.last_progress, 590)
        visit.observe_room([word("11/12", 56, 109)])
        self.assertIsNone(visit.battle_seconds)

    def test_weekly_panel_on_arrival_is_closed_without_selecting_rewards(self):
        weekly = [word("每周报酬", 450, 231), word("功绩进度", 1069, 505),
                  word("500", 391, 274), word("3000", 889, 274)]
        lobby = [word("会员特权"), word("每周报酬")]
        for second in (weekly, lobby):
            nav = Mock()
            nav.wait_for.side_effect = lambda detect, *_: detect(nav.capture())
            nav.screen.read.side_effect = [weekly, second, lobby]
            HotelLobby(nav, Mock()).wait_for_lobby()
            self.assertEqual(nav.press_escape.call_count, int(second == weekly))
            nav.click_verified.assert_not_called()

    def test_carriage_retries_once_only_if_the_prompt_remains(self):
        for checks, presses in (([True, False], 1), ([True, True, False], 1), ([True, True, True], 2)):
            nav = Mock()
            lobby = HotelLobby(nav, Mock())
            lobby.at_hotel = Mock(side_effect=checks)
            lobby.enter_lobby()
            self.assertEqual(nav.press_key.call_args_list, [call(ord("F"), "F")] * presses)

    def test_carriage_uses_the_inner_f_key_and_hotel_name(self):
        nav = Mock()
        lobby = HotelLobby(nav, Mock())
        nav.screen.in_world.return_value = True
        nav.screen.read.side_effect = [[word("希尔伯特旅馆", 748, 376)], [word("F", 630, 376)]]
        self.assertTrue(lobby.at_hotel(Mock()))
        nav.screen.read.side_effect = [[word("咖啡工坊", 735, 376)]]
        self.assertFalse(lobby.at_hotel(Mock()))

    def test_run_hint_requires_room_hud_and_control_position(self):
        hint = word("奔跑 Ctrl", 1210, 662)
        room = word("3/12", 51, 109)
        self.assertTrue(can_move([room, hint]))
        self.assertFalse(can_move([hint]))
        self.assertFalse(can_move([room, word("奔跑")]))

    def test_overlapping_sign_does_not_hide_the_route_to_the_next_room(self):
        fields = [word("进度", 50, 87), word("10/1", 55, 109), word("跳跃", 1210, 633),
                  word("恢复生命值", 125, 214), word("战斗", 605, 134)]
        room = HotelRun(Mock(), 1)
        image = np.zeros((720, 1280, 3), np.uint8)
        image[336:344, 576:650] = (112, 180, 228)
        room.navigator.screen.read.side_effect = [[word("10/12", 55, 109)], [word("选择一扇门进入下一房间", 143, 203)]]
        self.assertTrue(room.navigate(fields, image))
        self.assertEqual(room.current_room, 10)
        room.navigator.hold_key.assert_called_once_with(ord("W"), 0.48)
        room.navigator.turn_camera.assert_not_called()

    def test_hidden_controls_require_hotel_progress_and_a_known_objective(self):
        hud = [word("进度", 50, 87), word("3/12", 51, 109), word("辉煌岁月层级难度Ⅲ", 105, 170)]
        self.assertFalse(can_move(hud))
        self.assertFalse(can_move([word("与目标交互后进行随机事件", 133, 203)]))
        for prompt in ("与目标交互后进行随机事件", "与目标交互后开启战斗", "交互后结算本局"):
            fields = hud + [word(prompt, 133, 203)]
            self.assertTrue(can_move(fields))
            self.assertTrue(matches_active_room(fields, "辉煌岁月", "3"))
            self.assertFalse(matches_active_room(fields, "辉煌岁月", "2"))
            self.assertFalse(matches_active_room(fields, "摩登时代", "3"))
            retry = [word("辉煌岁月层级难度Ⅱ", 104, 168)]
            self.assertFalse(matches_active_room(fields + retry, "辉煌岁月", "2"))
            self.assertTrue(matches_active_room([*fields[:2], fields[-1], word("辉煌岁月层级难度", 105, 170),
                                                 *retry], "辉煌岁月", "2"))

    def test_resume_matches_only_one_difficulty_when_ocr_repeats_roman_strokes(self):
        hud = [word("进度", 50, 87), word("3/12", 51, 109), word("选择一扇门进入下一房间", 128, 203)]
        for numeral, expected in (("ⅡI", 2), ("III", 3), ("ⅢI", 3), ("IⅢ", 3), ("IⅣV", 4), ("VI", 6)):
            with self.subTest(numeral=numeral):
                fields = [*hud, word("辉煌岁月层级难度" + numeral, 104, 168)]
                matched = [tier for tier in range(1, 7) if matches_active_room(fields, "辉煌岁月", str(tier))]
                self.assertEqual(matched, [expected])
        unreadable = word("辉煌岁月层级难度川", 104, 168)
        self.assertFalse(matches_active_room([*hud, unreadable], "辉煌岁月", "3"))
        self.assertTrue(matches_active_room([*hud, unreadable, word("辉煌岁月层级难度Ⅲ", 104, 168)], "辉煌岁月", "3"))

    def test_resume_counts_gold_strokes_only_for_a_matching_wing_and_objective(self):
        hud = [word("进度", 50, 87), word("12/12", 51, 109), word("交互后结算本局", 98, 203)]
        for wing, columns in (("摩登时代", (168,)), ("窃语与秘辛", (179, 184)), ("辉煌岁月", (163, 168, 173))):
            with self.subTest(wing=wing):
                image = np.zeros((720, 1280, 3), np.uint8)
                for x in columns:
                    image[165:177, x:x + 2] = (140, 210, 225)
                fields = [*hud, word(wing + "层级难度I", 110, 170)]
                matches = [tier for tier in range(1, 7) if matches_active_room(fields, wing, str(tier), image)]
                self.assertEqual(matches, [len(columns)])
                self.assertTrue(matches_active_room(fields, "auto", str(len(columns)), image))
                wrong_wing = "辉煌岁月" if wing == "摩登时代" else "摩登时代"
                self.assertFalse(matches_active_room(fields, wrong_wing, str(len(columns)), image))
                self.assertFalse(matches_active_room(fields[1:], wing, str(len(columns)), image))
                self.assertFalse(matches_active_room([*hud[:2], fields[-1]], wing, str(len(columns)), image))

    def test_resume_defers_to_text_for_numerals_with_diagonal_strokes(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        for y in range(12):
            image[165 + y, 168 + y // 3:170 + y // 3] = (140, 210, 225)
            image[165 + y, 174 - y // 3:176 - y // 3] = (140, 210, 225)
        image[165:177, 163:165] = (140, 210, 225)
        fields = [word("进度", 50, 87), word("2/12", 51, 109), word("辉煌岁月层级难度Ⅳ", 105, 170),
                  word("选择一扇门进入下一房间", 128, 203)]
        self.assertTrue(matches_active_room(fields, "辉煌岁月", "4", image))
        self.assertFalse(matches_active_room(fields, "辉煌岁月", "1", image))

    def test_door_label_anchors_glow_with_hidden_controls_and_reflective_furniture(self):
        fields = [word("进度", 50, 87), word("10/12", 55, 109), word("战斗", 553, 109)]
        image = np.zeros((720, 1280, 3), np.uint8)
        image[310:322, 526:602] = (112, 180, 228)
        image[420:452, 8:222] = (112, 180, 228)
        for objective in ([], [word("房间", 179, 203)]):
            room = HotelRun(Mock(), 1)
            room.navigator.screen.read.return_value = [word("选择一扇门进入下一房间", 130, 203)]
            self.assertTrue(room.navigate([*fields, *objective], image))
            self.assertEqual(room.movement.door.previous.x, 564)
            self.assertLess(room.navigator.turn_camera.call_args.args[0], 0)

    def test_lost_checkout_marker_requires_another_observation_after_turning(self):
        goal = [word("交互后结算本局", 98, 203)]
        for x, turns in ((1100, 2), (790, 1)):
            nav = Mock()
            movement = HotelMovement(nav)
            movement.approach([*goal, word("退房离店", x, 236)], False)
            movement.approach(goal, False)
            self.assertEqual(nav.turn_camera.call_count, turns)
            nav.hold_key.assert_not_called()
            movement.approach([*goal, word("退房离店", 630, 236)], False)
            nav.hold_key.assert_called_once_with(ord("W"), 1.35)

    def test_event_occlusion_does_not_trigger_door_search_or_blind_walk(self):
        nav = Mock()
        movement = HotelMovement(nav)
        goal = [word("与目标交互后进行随机事件", 133, 203)]
        for fragment in ("随机", "随机事", "机事件"):
            partial = [word(fragment, 379, 275)]
            self.assertIsNone(find_target(partial, False))
            self.assertEqual(find_target(goal + partial, False).point, (379, 275))
        movement.approach(goal + [word("随机事", 379, 275)], False)
        movement.approach(goal, False)
        self.assertEqual(nav.turn_camera.call_count, 2)
        nav.hold_key.assert_not_called()
        movement.approach(goal + [word("随机事件", 580, 275)], False)
        nav.hold_key.assert_called_once_with(ord("W"), 0.58)

    def test_event_name_can_be_level_with_the_left_objective(self):
        fields = [word("与目标交互后进行", 108, 202), word("随机事件", 215, 202)]
        self.assertIsNone(find_target(fields, False))
        for point in ((506, 204), (740, 206), (1135, 178), (924, 196)):
            self.assertEqual(find_target(fields + [word("随机事件", *point)], False).point, point)

    def test_door_names_tolerate_a_single_missing_or_misread_character_with_a_door_objective(self):
        goal = word("选择一扇门进入下一房间", 128, 203)
        for name in ("随机事件", "补给商店", "首领战斗", "战斗困难"):
            for index in range(len(name)):
                for replacement in ("", "字"):
                    caption = name[:index] + replacement + name[index + 1:]
                    with self.subTest(caption=caption):
                        sign = word(caption, 720, 208)
                        self.assertEqual(find_target([goal, sign], False), Choice(name, (720, 208)))
                        self.assertIsNone(find_target([sign], False))
        for unrelated in ("事件", "随机触发", "讯事件", "战斗失败", "领取奖励", "F钩索"):
            self.assertIsNone(find_target([goal, word(unrelated, 720, 208)], False))

    def test_partial_event_sign_keeps_the_same_heading_past_a_wall_light(self):
        movement = HotelMovement(Mock())
        goal = word("选择一扇门进入下一房间", 128, 203)
        for x, label in ((881, "随机事件"), (719, "机事件"), (670, "机事件"), (694, "进机事件")):
            image = distant_icon(x - 130, 162, (150, 92, 85))
            movement.approach([goal, word(label, x, 208), word("F钩索", x + 140, 139)], False, image)
            self.assertEqual(movement.door.previous_marker, Choice("随机事件", (x, 208)))
        self.assertEqual(movement.navigator.turn_camera.call_count, 2)
        self.assertTrue(all(c.args[0] > 0 for c in movement.navigator.turn_camera.call_args_list))
        self.assertEqual(movement.navigator.hold_key.call_args_list, [call(ord("W"), 0.45)] * 2)
        movement.navigator.press_key.assert_not_called()

    def test_investment_prefers_low_risk_even_if_some_labels_are_missing(self):
        scene = [word("3/12", 47, 103), word("进度", 45, 79), word("随机事件", 306, 259),
                 word("希尔伯特旅馆", 451, 565), word("他的投资建议，自然也要慎重看待。", 661, 595)]
        choices = [word("低风险的债券", 914, 323), word("中风险的指数", 913, 369), word("高风险的期货", 913, 415)]
        self.assertEqual(choose_dialogue(scene + choices).point, (914, 323))
        self.assertEqual(choose_dialogue(scene + choices[:2]).point, (914, 323))
        self.assertEqual(choose_dialogue(scene + choices + [word("消耗精力", 1060, 323)]).point, (913, 369))

    def test_guest_question_accepts_new_dialogue_and_partial_replies(self):
        scene = [word("7/12", 48, 102), word("进度", 45, 80), word("随机事件", 494, 173),
                 word("暂住客", 432, 565)]
        answers = [word("确实奇怪", 899, 346), word("不奇怪", 893, 392)]
        question = scene + [word("你评评理，这里是不是很奇怪？", 629, 595)]
        self.assertEqual(choose_dialogue(question + answers).point, (899, 346))
        self.assertEqual(choose_dialogue(question + answers[:1]).point, (899, 346))
        self.assertEqual(choose_dialogue(scene + [word("需要帮忙吗？", 629, 595)] + answers).point, (899, 346))

    def test_merchant_selects_the_top_answer_despite_ocr_variation(self):
        scene = [word("3/12", 47, 103), word("进度", 45, 79), word("随机事件", 346, 141),
                 word("神秘商客", 431, 566), word("只要你能猜对硬币藏在我的哪只手里", 651, 595)]
        answers = [word("最高难度", 906, 416), word("有点挑战性", 910, 369)]
        fields = scene + answers + [word("简单的就好", 905, 322)]
        combat = Mock()
        encounter = HotelEncounter(combat, lambda frame: frame)
        self.assertTrue(encounter.act(Mock(), fields))
        point, verify = combat.navigator.click_verified.call_args.args
        self.assertEqual(point, (905, 322))
        self.assertTrue(verify(scene + answers + [word("筒单的就好", 907, 324)]))
        self.assertFalse(verify(scene + answers))
        self.assertFalse(verify([word("4/12", 47, 103)] + fields[1:]))
        self.assertEqual(choose_dialogue(scene + [word("右手", 897, 389), word("左手", 898, 343)]).label, "左手")
        self.assertEqual(choose_dialogue(scene + [word("消耗旅馆代币", 915, 345)]).point, (915, 345))
        for label in ("消耗精力", "反应釜晶体", "支付", "破幕"):
            with self.assertRaises(RuntimeError):
                choose_dialogue(scene + [word(label, 915, 345)])

    def test_endless_battle_entry_and_timed_combat(self):
        for name in ("战斗·无尽", "战斗无尽", "战斗•无尽", "无伤战斗", "战斗·困难", "战斗困", "斗·困难"):
            door = word(name, 855, 191)
            self.assertEqual(find_door([door]).point, (855, 191))
            self.assertEqual(find_door([door, word("战斗", 330, 177)]).point, (330, 177))
        self.assertIsNone(find_door([word("限时击败更多的敌人", 122, 177)]))
        self.assertEqual(read_battle([word("限时击败更多的敌人", 122, 177), word("简化模式"),
                                      word("闪避Shift"), word("00:59.06", 636, 115)]), BattleState.ATTACK)

    def test_random_event_souvenir_supports_resuming_and_dismissing_the_notice(self):
        notice = [word("获得纪念品", 641, 39), word("上行债券", 643, 285), word("点击空白处关闭", 640, 590)]
        self.assertTrue(matches_active_room(notice, "辉煌岁月", "3"))
        self.assertFalse(is_card_notice(notice + [word("请选择纪念品")]))
        combat = Mock()
        encounter = HotelEncounter(combat, lambda frame: frame)
        self.assertTrue(encounter.act(Mock(), notice))
        point, verify = combat.navigator.click_verified.call_args.args
        self.assertEqual(point, (640, 590))
        self.assertTrue(verify(notice))
        self.assertFalse(verify(notice[:2]))

    def test_endless_card_notice_is_dismissed_only_when_already_awarded(self):
        notice = [word("获得礼宾卡", 641, 38), word("无血的加护", 642, 285), word("点击空白处关闭", 639, 591)]
        self.assertTrue(is_card_notice(notice))
        self.assertFalse(is_card_notice(notice[:2]))
        self.assertFalse(is_card_notice(notice + [word("请选择奖励")]))
        self.assertFalse(is_card_notice(notice + [word("F确认", 1144, 658)]))
        combat = Mock()
        encounter = HotelEncounter(combat, lambda _: notice)
        self.assertTrue(encounter.act(Mock(), notice))
        combat.perform_action.assert_not_called()
        point, verify = combat.navigator.click_verified.call_args.args
        self.assertEqual(point, (639, 591))
        self.assertTrue(verify(Mock()))

    def test_bonus_overlay_takes_priority_over_original_selection_title(self):
        heading = word("催化剂选择", 112, 40)
        card = word("持续治疗效果", 640, 348)
        selection = [heading, card, word("F确认", 1143, 658)]
        bonus = [heading, card, word("Bonus", 641, 195), word("点击空白处关闭", 639, 590)]
        combat = Mock()
        nav = combat.navigator
        encounter = HotelEncounter(combat, lambda frame: frame)
        nav.capture.return_value = selection
        image = np.full((720, 1280, 3), 180, dtype=np.uint8)
        for fields in (selection, selection, bonus):
            self.assertTrue(encounter.act(image, fields))
        self.assertEqual([c.args[0] for c in nav.click_verified.call_args_list],
                         [(640, 303), (1143, 658), (639, 590)])
        verify = nav.click_verified.call_args.args[1]
        self.assertTrue(verify(bonus))
        self.assertFalse(verify(selection))
        self.assertTrue(encounter.has_sustain)

    def test_unknown_prompt_uses_visible_action_and_respects_resource_boundaries(self):
        self.assertEqual(find_progress_action([word("F确认", 707, 528)]),
                         find_progress_action([word("确认", 707, 528)]))
        for text in ("继续", "F确认", "确定", "点击空白区域关闭", "点击任意位置继续"):
            fields = [word("陌生的房间", 452, 120), word(text, 707, 528)]
            self.assertEqual(find_progress_action(fields).point, (707, 528))
            for blocked in ("补充精力", "反应釜晶体", "购买", "终止并结算", "放弃入住", "重新挑战"):
                self.assertIsNone(find_progress_action(fields + [word(blocked)]))

    def test_score_needs_both_lobby_labels_and_valid_progress(self):
        labels = [word("会员特权"), word("每周报酬")]
        self.assertEqual(read_progress(labels + [word("0/3000", 90, 220)]), 0)
        split = [word("/3000", 109, 228, 0.832), word("2000/", 75, 229, 0.925)]
        self.assertEqual(read_progress(labels + split), 2000)
        self.assertIsNone(read_progress(labels + split + [word("1000/3000", 90, 220)]))
        self.assertIsNone(read_progress(labels + [word("3100/3000", 90, 220)]))
        self.assertIsNone(read_progress([word("1500/3000", 90, 220)]))

    def test_checkout_ignores_the_new_selected_tier_and_scrolled_or_missing_tabs(self):
        for wing in ("辉煌岁月", "窃语与秘辛", "摩登时代"):
            for label in ("难度Ⅳ", "难度V", "难度Ⅵ", "难度Ⅶ", ""):
                with self.subTest(wing=wing, label=label):
                    fields = tier_page(wing)
                    if label:
                        fields += [word(label, 982, 100), word(label, 301, 651)]
                    nav = Mock()
                    nav.screen.read.return_value = fields
                    nav.wait_for.side_effect = lambda detect, *_: detect(nav.capture())
                    lobby = HotelLobby(nav, Mock())
                    lobby.wait_for_lobby = Mock()
                    lobby.return_from_visit(options(wing=wing, difficulty="3"))
                    point, verify = nav.click_verified.call_args.args
                    self.assertEqual(point, (1231, 43))
                    self.assertTrue(verify(nav.capture()))
                    nav.screen.read.return_value = fields + [word("取消")]
                    self.assertFalse(verify(nav.capture()))
                    lobby.wait_for_lobby.assert_called_once()

    def test_tier_page_detection_requires_matching_wing_and_details(self):
        self.assertFalse(is_tier_page(tier_page(), "摩登时代"))
        self.assertFalse(is_tier_page(tier_page()[1:], "辉煌岁月"))
        self.assertFalse(is_tier_page([tier_page()[0], *tier_page()[3:]], "辉煌岁月"))

    def test_without_weekly_merit_entry_still_requires_exact_tier_and_level(self):
        for level, roman, number in ((50, "Ⅳ", 4), (60, "V", 5), (80, "Ⅵ", 6)):
            details = tier_page() + [word(f"等级{level}", 1218, 132)]
            self.assertFalse(matches_tier(details, options(), number))
            self.assertFalse(matches_tier(details + [word("难度III", 980, 100)], options(), number))
            self.assertTrue(matches_tier(details + [word("难度" + roman, 980, 100)], options(), number))

    def test_tier_requires_contiguous_unlocked_and_checks_real_merit(self):
        heading = [word("辉煌岁月层级", 1015, 77), word("通关周功绩")]
        tiers = [word("难度I", 109, 651), word("难度Ⅱ", 301, 651), word("难度III", 493, 651)]
        self.assertEqual(unlocked_tiers(heading + tiers, "辉煌岁月"), (1, 2, 3))
        self.assertFalse(unlocked_tiers(heading + tiers[1:], "辉煌岁月"))
        details = heading + [word("等级40", 1218, 132), word("+1.000", 1218, 192)]
        self.assertTrue(matches_tier(details, options(), 3))
        self.assertFalse(matches_tier(details, options(), 2))

    def test_selected_fourth_tier_survives_missing_tab_and_leaves_preferences_untouched(self):
        tabs = [word("难度I", 109, 651), word("难度Ⅱ", 301, 651), word("难度III", 493, 651)]
        details = [*tier_page(), *tabs, word("难度IV", 980, 100), word("等级50", 1218, 132),
                   word("住宿激励", 996, 286), word("难度V", 680, 651, 0.62)]
        config = options(run_limit="unlimited", stop_after_claims=True, claims="1", difficulty="4")
        for preference in ([], [word("自选奖励", 1180, 332)]):
            with self.subTest(preference=bool(preference)):
                nav = Mock()
                lobby = HotelLobby(nav, Mock())
                nav.screen.read.return_value = [*details, *preference]
                nav.wait_for.side_effect = lambda identify, error: identify(None)
                tier = lobby.select_tier(config, 3000)
                self.assertEqual(tier, 4)
                lobby.enter(config, tier)
                nav.click_verified.assert_called_once()
                point, verify = nav.click_verified.call_args.args
                self.assertEqual(point, (1093, 657))
                self.assertTrue(verify(None))
                nav.screen.read.return_value = [item for item in details if item.text != "登记入住"]
                self.assertFalse(verify(None))

    def test_resume_requires_same_wing_and_difficulty_and_rechecks_button(self):
        fields = [*tier_page()[:-1], word("难度I", 109, 651), word("难度Ⅱ", 301, 651),
                  word("难度III", 493, 651), word("难度IV", 980, 100), word("等级50", 1218, 132),
                  word("终止并结算", 1010, 657), word("续订客房", 1156, 658)]
        nav = Mock()
        lobby = HotelLobby(nav, Mock())
        nav.screen.read.return_value = fields
        nav.wait_for.side_effect = lambda identify, error: identify(None)
        config = options(run_limit="unlimited", stop_after_claims=True, claims="1", difficulty="4")
        with self.assertRaisesRegex(RuntimeError, "不同难度"):
            lobby.select_tier(options(difficulty="3"), 0)
        for reward_label in ([], [word("，住宿激励", 996, 286, 0.887)]):
            nav.screen.read.return_value = [*fields, *reward_label]
            self.assertEqual(lobby.select_tier(config, 0), 4)
        nav.click_verified.assert_not_called()
        lobby.enter(config, lobby.select_tier(config, 0))
        nav.click_verified.assert_called_once()
        point, verify = nav.click_verified.call_args.args
        self.assertEqual(point, (1156, 658))
        self.assertTrue(verify(None))
        nav.screen.read.return_value = fields[:-1]
        self.assertFalse(verify(None))
        nav.screen.read.return_value = [word("摩登时代层级", 1010, 77), *fields[1:]]
        self.assertFalse(verify(None))

    def test_mixed_roman_numerals_do_not_unlock_another_tier(self):
        wing = "摩登时代"
        fields = [*tier_page(wing), word("难度I", 109, 651), word("难度Ⅱ", 301, 651),
                  word("难度ⅡI", 980, 100), word("等级40", 1218, 132)]
        self.assertEqual(unlocked_tiers(fields, wing), (1, 2))
        nav = Mock()
        nav.screen.read.side_effect = [fields, [word("难度Ⅱ", 982, 102)]]
        corrected = HotelLobby(nav, Mock()).read(None)
        self.assertTrue(matches_tier(corrected, options(wing=wing), 2))
        self.assertFalse(matches_tier(corrected, options(wing=wing), 3))

    def test_full_weekly_score_allows_entry_when_ocr_duplicates_roman_strokes(self):
        config = options(wing="窃语与秘辛", difficulty="2", run_limit="1")
        fields = [*tier_page(config.wing), word("难度I", 109, 651), word("难度IⅡ", 300, 651, 0.74),
                  word("难度ⅡI", 981, 100, 0.93), word("等级40", 1218, 132), word("首通奖励", 983, 197)]
        nav = Mock()
        nav.screen.read.return_value = fields
        nav.wait_for.side_effect = lambda identify, *_: identify(None)
        lobby = HotelLobby(nav, Mock())
        self.assertEqual(unlocked_tiers(fields, config.wing), (1, 2))
        self.assertEqual(lobby.select_tier(config, 3000), 2)
        nav.click_verified.assert_not_called()
        lobby.enter(config, 2)
        nav.click_verified.assert_called_once()
        point, verify = nav.click_verified.call_args.args
        self.assertEqual(point, (1093, 657))
        self.assertTrue(verify(None))
        nav.screen.read.return_value = [*fields, word("等级50", 1218, 132)]
        self.assertFalse(verify(None))

    def test_overlapping_glyphs_must_agree_with_wing_level_and_visible_merit(self):
        for wing, level, numeral, tier in (
            ("辉煌岁月", 40, "IⅢI", 3), ("窃语与秘辛", 40, "ⅡI", 2),
            ("摩登时代", 40, "IⅡ", 2), ("辉煌岁月", 50, "IⅣ", 4),
        ):
            with self.subTest(wing=wing, numeral=numeral):
                config = options(wing=wing)
                heading = [*tier_page(wing), word("难度" + numeral, 981, 100)]
                fields = [*heading, word(f"等级{level}", 1218, 132)]
                self.assertTrue(matches_tier(fields, config, tier))
                self.assertFalse(matches_tier(fields, config, tier + 1))
                self.assertFalse(matches_tier(heading, config, tier))
                self.assertFalse(matches_tier([*fields, word("+500", 1218, 197)], config, tier))
        for numeral in ("III", "Ⅲ", "IV", "ⅡV", "VⅡ", "Ⅱ?", ""):
            fields = [*tier_page("窃语与秘辛"), word("等级40", 1218, 132), word("难度" + numeral, 981, 100)]
            self.assertFalse(matches_tier(fields, options(wing="窃语与秘辛"), 2))

    def test_resume_uses_wing_level_and_merit_when_numerals_are_unreadable(self):
        for wing, tier in (("辉煌岁月", 3), ("摩登时代", 2), ("窃语与秘辛", 2)):
            with self.subTest(wing=wing):
                nav = Mock()
                lobby = HotelLobby(nav, Mock())
                nav.wait_for.side_effect = lambda identify, *_: identify(None)
                fields = [*tier_page(wing)[:-1], word("难度IⅢI", 984, 100), word("等级40", 1218, 132),
                          word("通关周功绩", 995, 196), word("难度Ⅰ", 109, 651), word("难度Ⅱ", 301, 651),
                          word("终止并结算", 1010, 657), word("续订客房", 1157, 658)]
                nav.screen.read.return_value = [*fields, word("+1.000", 1218, 197)]
                config = options(wing=wing, difficulty=str(tier))
                self.assertEqual(lobby.select_tier(config, 1000), tier)
                lobby.enter(config, tier)
                point, verify = nav.click_verified.call_args.args
                self.assertEqual(point, (1157, 658))
                self.assertTrue(verify(None))
                nav.screen.read.return_value = [*fields, word("+500", 1218, 197)]
                self.assertFalse(verify(None))
                nav.screen.read.return_value = [*fields, word("+1,000", 1218, 197), word("等级50", 1218, 132)]
                self.assertFalse(verify(None))

    def test_unconfigured_tier_exits_without_opening_the_editor_or_changing_difficulty(self):
        nav = Mock()
        lobby = HotelLobby(nav, Mock())
        tier = [word("辉煌岁月层级", 1015, 77), word("等级20", 1218, 132), word("+200", 1218, 193),
                word("主控角色", 998, 617), word("配置阵容", 978, 536), word("配置阵容", 1092, 657),
                word("规则说明"), word("难度I", 109, 651), word("通关周功绩")]
        nav.screen.read.return_value = tier
        nav.wait_for.side_effect = [(1, 2, 3), 1900]
        with self.assertRaisesRegex(RuntimeError, "辉煌岁月.*难度 1.*配置阵容.*1 名主控角色.*至少 1 名协战角色"):
            lobby.select(options(difficulty="lowest"), 1900)
        self.assertEqual([c.args[0] for c in nav.click_verified.call_args_list], [(820, 653), (1231, 43)])

    def test_automatic_wing_compares_usable_merit_and_rechecks_winner_before_entry(self):
        for score, winner in ((0, "摩登时代"), (2500, "辉煌岁月"), (3000, "辉煌岁月")):
            lobby = HotelLobby(Mock(), Mock())
            lobby.select = Mock(side_effect=[2, TierUnavailable("未解锁"), 2, 2])
            lobby.read = Mock(return_value=[])
            lobby.exit_tier_page = Mock()
            config = options(wing="auto")
            plan, tier = lobby.select_best_wing(config, score)
            self.assertEqual((plan.wing, tier), (winner, 2))
            self.assertEqual(lobby.select.call_args, call(plan, score, required_tier=2))
            self.assertEqual(lobby.exit_tier_page.call_count, 2)

    def test_auto_prioritizes_existing_stay_over_reopening_another_wing(self):
        lobby = HotelLobby(Mock(), Mock())
        lobby.select = Mock(return_value=1)
        lobby.read = Mock(return_value=[word("终止并结算", 1010, 657), word("续订客房", 1157, 657)])
        config = options(wing="auto")
        self.assertEqual(lobby.select_best_wing(config, 1000), (config.for_wing("辉煌岁月"), 1))
        lobby.select.assert_called_once()
        lobby.navigator.click_verified.assert_not_called()

    def test_only_auto_difficulty_can_fall_back_to_a_configured_tier(self):
        nav = Mock()
        nav.wait_for.return_value = (1, 2, 3, 4)
        lobby = HotelLobby(nav, Mock())
        lobby.read = Mock(return_value=[])
        lobby.verify_tier = Mock(side_effect=[TierUnavailable("未配队"), None])
        config = options()
        self.assertEqual(lobby.select_tier(config, 0), 4)
        self.assertEqual(lobby.verify_tier.call_args_list, [call(config, 3), call(config, 4)])
        lobby.verify_tier = Mock(side_effect=TierUnavailable("未配队"))
        with self.assertRaises(TierUnavailable):
            lobby.select_tier(options(difficulty="highest"), 0)
        lobby.verify_tier.assert_called_once()

    def test_lineup_heading_is_not_the_action_button(self):
        nav = Mock()
        lobby = HotelLobby(nav, Mock())
        details = [word("辉煌岁月层级", 1015, 77), word("等级20", 1218, 132), word("+200", 1218, 193),
                   word("配置阵容", 978, 536)]
        nav.wait_for.return_value = (1, 2, 3)
        nav.screen.read.return_value = details + [word("登记入住", 1092, 657)]
        self.assertEqual(lobby.select_tier(options(difficulty="lowest"), 1900), 1)
        nav.screen.read.return_value = details + [word("自选奖励", 1092, 657)]
        with self.assertRaisesRegex(RuntimeError, "选择奖励"):
            lobby.select_tier(options(difficulty="lowest"), 1900)
        nav.click_verified.assert_not_called()

    def test_unfamiliar_card_names_and_effects_are_not_confirmation_prompts(self):
        for title in ("催化剂选择", "礼宾卡选择", "纪念品选择"):
            header = [word(title, 113, 42), word("查看" + title[:-2], 939, 39)]
            for x, text in ((335, "复活后触发未知效果"), (640, "战斗失败时保留印记"), (945, "全队阵亡前触发")):
                with self.subTest(title=title, x=x):
                    cards = [*header, word("未见过的名称", x, 303), word(text, x, 352)]
                    check_notice(cards)
                    self.assertEqual(choose_card(cards), Choice(title, (x, 303)))
                    self.assertIsNone(find_progress_action(cards))
        bonus = [word("催化剂选择", 113, 42), word("复活时选取目标", 640, 395), word("点击空白处关闭", 639, 590)]
        check_notice(bonus)
        self.assertTrue(is_card_notice(bonus))
        self.assertFalse(is_card_notice([*bonus, word("自选奖励", 639, 130)]))

    def test_numbered_slots_can_identify_a_card_without_readable_effects(self):
        fields = [word("催化剂选择", 113, 42), word("确认", 1143, 658)]
        self.assertIsNone(choose_card(fields))
        self.assertIsNone(choose_card([*fields, word("2", 920, 625)]))
        self.assertEqual(choose_card([*fields, word("2", 640, 525)]).point, (640, 303))

    def test_card_descriptions_do_not_hide_real_prompts_or_resource_costs(self):
        cards = [word("催化剂选择", 113, 42), word("查看催化剂", 939, 39), word("复活主控角色", 640, 350)]
        for warning in ("反应釜晶体", "购买精力", "支付", "破幕", "是否复活", "确认复活"):
            with self.subTest(warning=warning), self.assertRaises(RuntimeError):
                check_notice([*cards, word(warning, 640, 365)])
        for warning in (word("复活", 635, 145), word("取消", 515, 508), word("确认", 750, 507)):
            with self.assertRaises(RuntimeError):
                check_notice([*cards, warning])
        with self.assertRaises(RuntimeError):
            check_notice([word("复活", 640, 350)])

    def test_card_requires_selection_and_enabled_confirm(self):
        cards = [word("催化剂选择"), word("化解成功后附加伤害", 335), word("普攻触发真实伤害", 640)]
        self.assertEqual(choose_card(cards).point, (640, 303))
        button = [word("F 确认", 1144, 658)]
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertFalse(can_confirm(frame, button))
        self.assertFalse(can_confirm(frame + 180, []))
        self.assertTrue(can_confirm(frame + 180, button))

    def test_sustain_before_upgrades_and_no_preference_for_full_health_damage(self):
        cards = [word("催化剂选择", 113, 42), word("Lv1>Lv2普攻触发真实伤害", 335), word("主控角色获得持续治疗效果", 640)]
        self.assertEqual(choose_card(cards).point, (640, 303))
        self.assertEqual(choose_card(cards, need_sustain=False).point, (335, 303))
        buffs = [word("礼宾卡选择", 113, 42), word("生命值全满时伤害提升90%", 335), word("提升持续伤害", 945)]
        self.assertEqual(choose_card(buffs).point, (945, 303))

    def test_event_rejects_costly_choices(self):
        dialogue = [word("3/12", 51, 109), word("旅馆安保", 409, 560), word("请开门", 426, 605)]
        options = [word("消耗精力", 915, 250), word("拒绝开门", 915, 345)]
        self.assertEqual(choose_dialogue(dialogue + options).label, "拒绝开门")
        with self.assertRaises(RuntimeError):
            choose_dialogue(dialogue + options[:1])
        self.assertEqual(choose_dialogue(dialogue + [word("神秘邀请", 915, 345)]).point, (915, 345))
        with self.assertRaises(RuntimeError):
            choose_dialogue(dialogue + [word("继续", 915, 345), word("消耗精力", 1010, 360)])

    def test_battle_ignores_notices_and_needs_controls(self):
        fields = [word("简化模式"), word("锁定"), word("击败所有敌人：0/12")]
        self.assertEqual(read_battle(fields), BattleState.ATTACK)
        self.assertIsNone(read_battle(fields + [word("领取奖励")]))
        self.assertIsNone(read_battle(fields[1:]))

    def test_occluded_door_uses_sign_to_adjust_laterally_then_aim(self):
        nav = Mock()
        move = HotelMovement(nav)
        room = [word("10", 48, 110), word("/12", 73, 110), word("选择一扇门进入下一房间", 120, 202)]
        self.assertEqual(read_room(room), (10, 12))
        move.approach(room, False)
        move.approach(room + [word("战斗", 470, 141)], False)
        self.assertEqual([c.args[0] for c in nav.hold_key.call_args_list], list(map(ord, "SA")))
        nav.turn_camera.assert_not_called()
        move.approach(room + [word("战斗", 493, 211)], False)
        self.assertLess(nav.turn_camera.call_args.args[0], 0)
        self.assertIsNone(find_door(room + [word("恢复生命值", 738, 374), word("补给商店", 733, 208)]))

    def test_small_door_icons_guide_movement_until_the_name_is_legible(self):
        nav = Mock()
        movement = HotelMovement(nav)
        fields = [word("选择一扇门进入下一房间", 112, 203)]
        image = np.zeros((720, 1280, 3), np.uint8)
        image[208:216, 912:920] = 195
        image[210:214, 914:918] = (150, 92, 85)
        image[223:228, 905:923:2] = 205
        self.assertEqual(find_distant_door(image).point, (916, 226))
        self.assertIsNone(find_distant_door(image, [word("F钩索", 918, 174)]))
        image[200:208, 1048:1056] = 195
        image[202:206, 1050:1054] = (101, 90, 140)
        image[216:221, 1042:1058:2] = 205
        movement.approach(fields, False, image)
        self.assertEqual(find_distant_door(image).point, (1052, 218))
        nav.turn_camera.assert_called_once_with(2400)
        nav.hold_key.assert_not_called()
        movement.approach(fields + [word("战斗", 632, 210)], False, image)
        nav.hold_key.assert_called_once_with(ord("W"), 0.45)

    def test_battle_icon_keeps_priority_when_only_the_hard_door_text_is_readable(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        image[187:204, 890:908] = 195
        image[190:200, 894:904] = (101, 90, 140)
        self.assertIsNone(find_distant_door(image))
        image[215:223, 887:911:2] = 205
        fields = [word("选择一扇门进入下一房间", 112, 203), word("战斗·困难", 551, 266)]
        movement = HotelMovement(Mock())
        movement.approach(fields, False, image)
        self.assertEqual(find_distant_door(image).label, "战斗")
        self.assertLess(abs(find_distant_door(image).point[0] - 898), 8)
        self.assertGreater(movement.navigator.turn_camera.call_args.args[0], 0)

    def test_blue_sign_requires_a_framed_symbol_and_a_caption_spanning_both_sides(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        image[140:148, 576:584] = 195
        image[142:146, 578:582] = (150, 92, 85)
        image[158:164, 580:591] = 205
        self.assertIsNone(find_distant_door(image))
        image[140:148, 576:584] = (150, 92, 85)
        image[140:144, 576:584] = 195
        image[155:160, 571:589:2] = 205
        self.assertIsNone(find_distant_door(image))
        for x, y in ((722, 186), (441, 181), (640, 185)):
            with self.subTest(center=(x, y)):
                frame = image.copy()
                frame[y - 9:y + 9, x - 9:x + 9] = 195
                frame[y - 6:y + 6, x - 6:x + 6] = (150, 92, 85)
                frame[y + 19:y + 28, x - 21:x + 21:2] = 205
                icon = find_distant_door(frame)
                self.assertLessEqual(abs(icon.point[0] - x), 5)
                self.assertLessEqual(abs(icon.point[1] - (y + 24)), 5)

    def test_door_search_ignores_white_reward_icons_and_unlabelled_lights(self):
        nav = Mock()
        movement = HotelMovement(nav)
        image = np.zeros((720, 1280, 3), np.uint8)
        image[208:216, 912:920] = 195
        image[223:228, 905:923:2] = 205
        self.assertIsNone(find_distant_door(image))
        image[200:208, 1048:1056] = 195
        image[202:206, 1050:1054] = (101, 90, 140)
        self.assertIsNone(find_distant_door(image))
        image[216:221, 1042:1058:2] = 205
        movement.approach([word("与目标交互后进行随机事件", 130, 203)], False, image)
        movement.approach([word("选择一扇门进入下一房间", 112, 203)], True, image)
        self.assertIsNone(movement.previous)

    def test_threshold_glow_corrects_toward_opening_on_either_side(self):
        fields = [word("选择一扇门进入下一房间", 112, 203)]
        for x, direction in ((362, "A"), (610, "D")):
            nav = Mock()
            movement = HotelMovement(nav)
            image = np.zeros((720, 1280, 3), np.uint8)
            image[535:590, x - 50:x + 50] = (112, 180, 228)
            movement.approach(fields, False, image)
            movement.approach(fields, False, image)
            image = np.zeros_like(image)
            image[535:590, 390:490] = (112, 180, 228)
            movement.approach(fields, False, image)
            self.assertEqual([c.args[0] for c in nav.hold_key.call_args_list], [ord(direction), ord(direction), ord("W")])

    def test_glow_ignores_hud_and_handles_but_separates_real_doors(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        gold = (112, 180, 228)
        image[540:610, 155:275] = gold
        image[330:525, 580:605] = gold
        image[350:360, 1000:1034] = gold
        image[360:590, 1016:1022] = gold
        image[590:600, 1000:1034] = gold
        self.assertEqual(find_thresholds(image), ())
        image[470:530, 340:455] = gold
        image[470:530, 800:900] = gold
        self.assertEqual([t.x for t in find_thresholds(image)], [398, 850])

    def test_distant_thresholds_remain_distinct_above_gold_floor(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        image[400:650] = (90, 146, 194)
        image[520:530, 335:465] = (110, 185, 230)
        image[372:378, 234:270] = (110, 185, 230)
        image[372:378, 702:734] = (110, 185, 230)
        self.assertEqual([t.x for t in find_thresholds(image)], [252, 718])

    def test_sign_occlusion_does_not_calibrate_camera_against_opposite_door(self):
        nav = Mock()
        movement = HotelMovement(nav)
        goal = word("选择一扇门进入下一房间", 112, 203)
        movement.approach([goal, word("战斗", 365, 285)], False)
        movement.approach([goal, word("战斗·无尽", 822, 290)], False)
        nav.turn_camera.assert_called_once()
        movement.approach([goal, word("战斗", 620, 284)], False)
        nav.hold_key.assert_called_once_with(ord("W"), 0.45)

    def test_ground_glow_wins_even_when_another_door_label_is_readable(self):
        nav = Mock()
        movement = HotelMovement(nav)
        image = np.zeros((720, 1280, 3), np.uint8)
        image[522:590, 300:580] = (112, 180, 228)
        image[522:590, 388:486] = 0
        image[422:436, 858:960] = (112, 180, 228)
        fields = [word("选择一扇门进入下一房间", 112, 203), word("战斗", 899, 219)]
        movement.approach(fields, False, image)
        self.assertEqual(movement.door.previous.x, 440)
        nav.hold_key.assert_called_once_with(ord("W"), 0.75)
        nav.turn_camera.assert_not_called()

    def test_two_doors_keep_the_same_target_after_a_turn_and_label_dropout(self):
        nav = Mock()
        movement = HotelMovement(nav)
        goal = word("选择一扇门进入下一房间", 112, 203)
        first = np.zeros((720, 1280, 3), np.uint8)
        first[404:412, 546:584] = (100, 185, 225)
        first[422:436, 858:960] = (100, 185, 225)
        movement.approach([goal, word("战斗", 899, 219)], False, first)
        self.assertGreater(nav.turn_camera.call_args.args[0], 0)
        second = np.zeros_like(first)
        second[404:416, 340:406] = (100, 185, 225)
        second[426:444, 716:824] = (100, 185, 225)
        movement.approach([goal, word("战斗·困难", 375, 249)], False, second)
        self.assertEqual(movement.door.previous.x, 770)
        self.assertGreater(nav.turn_camera.call_args.args[0], 0)

    def test_tracking_keeps_the_chosen_door_when_battle_sign_reappears(self):
        goal = word("选择一扇门进入下一房间", 112, 203)
        for signs_visible in (True, False):
            with self.subTest(signs_visible=signs_visible):
                nav = Mock()
                movement = HotelMovement(nav)
                movement.approach([goal, word("随机事件", 709, 299)], False, distant_doorways(710))
                for battle, event in ((379, 690), (343, 660)):
                    fields = [goal, word("战斗", battle, 294)]
                    if signs_visible:
                        fields.append(word("随机事件", event, 299))
                    movement.approach(fields, False, distant_doorways(battle, event))
                    self.assertAlmostEqual(movement.door.previous.x, event, delta=1)
                self.assertTrue(all(action.args[0] > 0 for action in nav.turn_camera.call_args_list))
                nav.hold_key.assert_called_once_with(ord("W"), 0.48)

    def test_first_choice_prefers_battle_but_sign_tracking_uses_position(self):
        signs = [word("战斗", 343, 293), word("随机事件", 660, 299)]
        self.assertEqual(find_door(signs).label, "战斗")
        self.assertEqual(find_door(signs, 645).label, "随机事件")
        identical = [word("战斗", 632, 289), word("战斗", 910, 293)]
        self.assertEqual(find_door(identical, 894).point, (910, 293))

    def test_delayed_camera_frame_keeps_original_threshold_when_its_sign_flickers(self):
        goal = word("选择一扇门进入下一房间", 112, 203)
        for direction in (1, -1):
            with self.subTest(direction=direction):
                nav = Mock()
                movement = HotelMovement(nav)
                original = 640 - direction * 269
                other = 640 + direction * 43
                image = distant_doorways(original, other)
                event = word("随机事件", other, 299)
                movement.approach([goal, word("战斗", original, 295), event], False, image)
                movement.approach([goal, event], False, image)
                self.assertAlmostEqual(movement.door.previous.x, original, delta=1)
                nav.turn_camera.assert_called_once()
                self.assertLess(nav.turn_camera.call_args.args[0] * direction, 0)
                nav.hold_key.assert_not_called()
                movement.approach([goal, word("战斗", 630, 299)], False, distant_doorways(630))
                nav.hold_key.assert_called_once_with(ord("W"), 0.48)

    def test_sign_only_tracking_does_not_jump_to_the_other_door(self):
        goal = word("选择一扇门进入下一房间", 112, 203)
        for other in ("战斗", "随机事件"):
            with self.subTest(other=other):
                nav = Mock()
                movement = HotelMovement(nav)
                movement.approach([goal, word("随机事件", 609, 300)], False)
                movement.approach([goal, word(other, 258, 288)], False)
                movement.approach([goal, word(other, 217, 281), word("随机事件", 601, 285)], False)
                nav.turn_camera.assert_not_called()
                self.assertEqual([c.args[0] for c in nav.hold_key.call_args_list], [ord("W")] * 2)

    def test_unmatched_sign_cannot_become_a_reference_during_dropout(self):
        nav = Mock()
        movement = HotelMovement(nav)
        goal = word("选择一扇门进入下一房间", 112, 203)
        movement.approach([goal, word("随机事件", 640, 300)], False, distant_doorways(640))
        movement.approach([goal, word("战斗", 343, 291)], False, distant_doorways(343, 624))
        movement.approach([goal, word("战斗", 315, 286)], False, distant_doorways(315))
        self.assertEqual(movement.door.last_action, "wait")
        movement.approach([goal, word("随机事件", 620, 275)], False, distant_doorways(620))
        nav.turn_camera.assert_not_called()
        self.assertEqual([c.args[0] for c in nav.hold_key.call_args_list], [ord("W")] * 3)

    def test_tracked_sign_corrects_camera_drift_even_outside_predicted_position(self):
        goal = word("选择一扇门进入下一房间", 112, 203)
        for label, direction in (("补给商店", -1), ("随机事件", 1), ("战斗", -1)):
            nav = Mock()
            movement = HotelMovement(nav)
            movement.door.last_action = "scan"
            for x, y in ((696, 279), (696, 273), (544, 273), (383, 268)):
                movement.approach([goal, word(label, x if direction < 0 else 1280 - x, y)], False)
            self.assertEqual(len(nav.turn_camera.call_args_list), 2)
            self.assertTrue(all(action.args[0] * direction > 0 for action in nav.turn_camera.call_args_list))
            self.assertEqual([action.args[0] for action in nav.hold_key.call_args_list], [ord("W")] * 2)

    def test_aligned_progress_never_causes_a_periodic_retreat(self):
        nav = Mock()
        movement = HotelMovement(nav)
        fields = [word("选择一扇门进入下一房间", 112, 203)]
        for x, y in ((556, 420), (532, 450), (500, 486), (474, 525), (440, 560), (440, 580)):
            image = np.zeros((720, 1280, 3), np.uint8)
            image[y-15:y+15, x-60:x+60] = (112, 180, 228)
            movement.approach(fields, False, image)
        self.assertEqual([c.args[0] for c in nav.hold_key.call_args_list], [ord("W")] * 6)
        nav.turn_camera.assert_not_called()

    def test_forward_step_keeps_expanding_sill_after_sign_disappears(self):
        for start, close, correction in (
            (Threshold(596, 704, 395, 18), Threshold(576, 738, 460, 32), "D"),
            (Threshold(598, 704, 393, 18), Threshold(576, 736, 458, 36), "D"),
            (Threshold(506, 614, 395, 18), Threshold(396, 558, 472, 32), "A"),
        ):
            with self.subTest(start=start, correction=correction):
                door = DoorApproach(Mock())
                door.advance(Choice("补给商店", (start.x, 80)), (start,))
                self.assertEqual(door.last_action, "W")
                door.advance(Choice("战斗", (364, 196)), (close,), icon_only=True)
                self.assertEqual(door.previous, close)
                self.assertEqual(door.last_action, correction)
                door.advance(None, (Threshold(480, 640, 460, 32),))
                self.assertEqual(door.last_action, "W")
                door.navigator.turn_camera.assert_not_called()

    def test_vertical_jump_rejects_disjoint_shrinking_and_unrelated_glow(self):
        door = DoorApproach(Mock())
        door.advance(Choice("随机事件", (650, 80)), (Threshold(596, 704, 395, 18),))
        for other in (Threshold(702, 862, 460, 32), Threshold(610, 690, 460, 24),
                      Threshold(576, 738, 330, 32), Threshold(576, 738, 460, 6)):
            self.assertIsNone(door.select_threshold((other,), None))
        door.last_action = "turn"
        self.assertIsNone(door.select_threshold((Threshold(576, 738, 460, 32),), None))

    @patch("silverpalace.hotel.doorway.monotonic")
    def test_final_approach_follows_a_near_sign_without_a_visible_sill(self, clock):
        door = DoorApproach(Mock(), started=0)
        samples = [(57, 734, 133), (61, 388, 135), (62, 440, 134), (63, 621, 135),
                   (65, None, None), (66, 645, 8)]
        door.last_action = "S"
        door.blocked_attempts = 1
        for seconds, x, y in samples:
            clock.return_value = seconds
            door.advance(Choice("战斗", (x, y)) if x else None, ())
        self.assertEqual("".join(chr(c.args[0]) for c in door.navigator.hold_key.call_args_list), "DAAWW")
        door.navigator.turn_camera.assert_not_called()

    @patch("silverpalace.hotel.doorway.monotonic")
    def test_sign_grace_requires_approach_and_never_extends_the_deadline(self, clock):
        for seconds, marker in ((61, Choice("战斗", (635, 138))), (61, Choice("补给商店", (635, 85))),
                                (61, Choice("战斗", (910, 85))), (71, Choice("战斗", (635, 85)))):
            door = DoorApproach(Mock(), started=0)
            clock.return_value = 59
            door.advance(Choice("战斗", (635, 138)), ())
            clock.return_value = seconds
            with self.assertRaisesRegex(TimeoutError, "出口"):
                door.advance(marker, ())
            door.navigator.hold_key.assert_called_once()

    @patch("silverpalace.hotel.doorway.monotonic")
    def test_timeout_allows_a_final_step_only_while_closing_on_the_same_door(self, clock):
        door = DoorApproach(Mock(), started=0)
        clock.return_value = 59
        door.advance(Choice("补给商店", (533, 81)), (Threshold(516, 614, 411, 22),))
        clock.return_value = 60.3
        opening = Threshold(492, 598, 493, 38)
        door.advance(Choice("战斗", (732, 236)), (opening,), icon_only=True)
        self.assertEqual(door.last_action, "W")
        door.navigator.hold_key.assert_called_with(ord("W"), 0.75)
        clock.return_value = 62
        with self.assertRaisesRegex(TimeoutError, "出口"):
            door.advance(None, (opening,))
        clock.return_value = 71
        with self.assertRaisesRegex(TimeoutError, "出口"):
            door.advance(None, (Threshold(422, 612, 540, 42),))
        self.assertEqual(door.navigator.hold_key.call_count, 2)

    def test_no_progress_triggers_retreat_then_rechecks_the_opening(self):
        for x in (364, 440, 600):
            nav = Mock()
            movement = HotelMovement(nav)
            fields = [word("选择一扇门进入下一房间", 112, 203)]
            image = np.zeros((720, 1280, 3), np.uint8)
            image[525:565, x - 50:x + 50] = (112, 180, 228)
            for _ in range(3):
                movement.approach(fields, False, image)
            self.assertEqual(nav.hold_key.call_args.args[0], ord("S"))
            image[:] = 0
            image[524:560, 330:550] = (112, 180, 228)
            movement.approach(fields, False, image)
            self.assertEqual(nav.hold_key.call_args.args[0], ord("W"))
            nav.turn_camera.assert_not_called()

    def test_losing_the_glow_does_not_redirect_to_a_distant_door(self):
        nav = Mock()
        movement = HotelMovement(nav)
        fields = [word("选择一扇门进入下一房间", 112, 203), word("战斗", 1050, 268)]
        image = np.zeros((720, 1280, 3), np.uint8)
        image[524:560, 330:550] = (112, 180, 228)
        movement.approach(fields, False, image)
        image[:] = 0
        image[400:412, 1000:1100] = (112, 180, 228)
        movement.approach(fields, False, image)
        self.assertEqual(nav.hold_key.call_count, 1)
        movement.approach(fields, False, image)
        self.assertEqual(nav.hold_key.call_args.args[0], ord("S"))
        nav.turn_camera.assert_not_called()

    def test_wall_light_and_reflective_floor_do_not_start_a_door_approach(self):
        nav = Mock()
        movement = HotelMovement(nav)
        image = np.zeros((720, 1280, 3), np.uint8)
        image[208:216, 612:620] = 195
        image[210:214, 614:618] = (150, 92, 85)
        image[223:228, 605:623:2] = 205
        image[336:397, 400:820] = (190, 146, 136)
        self.assertEqual(find_distant_door(image).label, "远处门牌")
        self.assertEqual(find_thresholds(image), ())
        movement.approach([word("选择一扇门进入下一房间", 112, 203)], False, image)
        self.assertEqual(nav.hold_key.call_args.args[0], ord("S"))
        self.assertIsNone(movement.door.expected_x)
        image[314:320, 708:724] = (216, 155, 141)
        self.assertEqual([band.x for band in find_thresholds(image)], [716])
        self.assertEqual(find_door([word("首领战", 716, 251)]).label, "首领战斗")

    def test_side_view_uses_the_visible_violet_sill_without_a_legible_sign(self):
        nav = Mock()
        movement = HotelMovement(nav)
        image = np.zeros((720, 1280, 3), np.uint8)
        image[484:492, 314:342] = (196, 132, 122)
        image[500:510, 32:180] = (196, 132, 122)
        movement.approach([word("选择一扇门进入下一房间", 112, 203)], False, image)
        self.assertEqual(movement.door.previous.x, 328)
        self.assertEqual(nav.hold_key.call_args.args[0], ord("A"))
        nav.turn_camera.assert_not_called()

    def test_off_center_sign_above_the_horizon_turns_before_sidestepping(self):
        nav = Mock()
        movement = HotelMovement(nav)
        movement.approach([word("选择一扇门进入下一房间", 112, 203), word("战斗", 1170, 137)], False)
        self.assertGreater(nav.turn_camera.call_args.args[0], 0)
        nav.hold_key.assert_not_called()

    def test_unmarked_reflections_do_not_interrupt_the_search_for_a_door(self):
        goal = word("选择一扇门进入下一房间", 112, 203)
        for color in ((110, 185, 230), (196, 132, 122)):
            with self.subTest(color=color):
                nav = Mock()
                movement = HotelMovement(nav)
                movement.approach([goal], False)
                for left, right, top, bottom in ((74, 172, 412, 424), (956, 1034, 390, 400), (380, 876, 568, 588)):
                    image = np.zeros((720, 1280, 3), np.uint8)
                    image[top:bottom, left:right] = color
                    self.assertTrue(find_thresholds(image))
                    movement.approach([goal], False, image)
                    self.assertIsNone(movement.door.previous)
                self.assertEqual(movement.door.last_action, "scan")
                self.assertNotIn(ord("W"), [step.args[0] for step in nav.hold_key.call_args_list])
                image[386:394, 596:644] = color
                movement.approach([goal, word("补给商店", 620, 240)], False, image)
                self.assertEqual(movement.door.previous.x, 620)
                nav.hold_key.assert_called_with(ord("W"), 0.48)

    def test_lamps_beside_a_sign_cannot_replace_the_sill_when_the_caption_disappears(self):
        goal = word("选择一扇门进入下一房间", 112, 203)
        for shift in (-160, 0, 80, 240):
            with self.subTest(shift=shift):
                movement = HotelMovement(Mock())
                image = np.zeros((720, 1280, 3), np.uint8)
                for left, right in ((356, 380), (480, 496), (574, 606)):
                    image[266:276, left+shift:right+shift] = (110, 185, 230)
                image[390:400, 956:1034] = (110, 185, 230)
                image[386:394, 522+shift:564+shift] = (110, 185, 230)
                movement.approach([goal, word("补给商店", 538+shift, 239)], False, image)
                self.assertEqual(movement.door.previous.x, 543+shift)
                image[386:394] = 0
                movement.approach([goal], False, image)
                self.assertEqual(movement.door.last_action, "wait")

    def test_consistent_door_and_caption_outweigh_a_reflection_closer_to_the_predicted_turn(self):
        goal = word("选择一扇门进入下一房间", 112, 203)
        for direction in (1, -1):
            with self.subTest(direction=direction):
                movement = HotelMovement(Mock())
                for offset in (403, 247, -65):
                    x = 640 + direction * offset
                    table = x + direction * 452
                    image = np.zeros((720, 1280, 3), np.uint8)
                    image[386:394, x-21:x+21] = (110, 185, 230)
                    if 40 < table < 1240:
                        image[390:400, table-39:table+39] = (110, 185, 230)
                    movement.approach([goal, word("补给商店", x, 239)], False, image)
                    self.assertAlmostEqual(movement.door.previous.x, x, delta=1)

    def test_small_aim_corrections_near_alignment_count_as_progress(self):
        goal = word("选择一扇门进入下一房间", 112, 203)
        movement = HotelMovement(Mock())
        for x in (530, 540, 550, 560, 570):
            movement.approach([goal, word("补给商店", x, 239)], False, distant_doorways(x))
        movement.navigator.hold_key.assert_called_once_with(ord("W"), 0.48)

    def test_paired_icon_outranks_a_false_battle_icon_and_survives_its_reappearance(self):
        fields = [word("选择一扇门进入下一房间", 112, 203)]
        movement = HotelMovement(Mock())
        image = np.zeros((720, 1280, 3), np.uint8)
        image[328:345, 458:476] = 195
        image[330:340, 462:472] = (101, 90, 140)
        image[356:364, 455:479:2] = 205
        self.assertEqual(find_distant_door(image).label, "战斗")
        image[208:216, 612:620] = 195
        image[210:214, 614:618] = (150, 92, 85)
        image[223:228, 605:623:2] = 205
        image[386:394, 596:644] = (110, 185, 230)
        self.assertEqual(find_distant_door(image).label, "远处门牌")
        movement.approach(fields, False, image)
        image[200:240] = 0
        image[386:394] = 0
        movement.approach(fields, False, image)
        movement.navigator.hold_key.assert_called_once_with(ord("W"), 0.48)
        movement.navigator.turn_camera.assert_not_called()
        self.assertEqual(movement.door.last_action, "wait")

    def test_centered_icon_without_caption_text_or_sill_does_not_start_a_blind_walk(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        image[208:216, 632:640] = 195
        image[210:214, 634:638] = (101, 90, 140)
        image[223:228, 626:642:2] = 205
        self.assertEqual(find_distant_door(image).label, "战斗")
        movement = HotelMovement(Mock())
        movement.approach([word("选择一扇门进入下一房间", 112, 203)], False, image)
        self.assertIsNone(movement.door.expected_x)
        self.assertNotEqual(movement.door.last_action, "W")

    def test_door_glow_remains_visible_above_reflective_tiles(self):
        image = np.full((720, 1280, 3), 55, np.uint8)
        image[394:410, 580:658] = (113, 166, 220)
        image[410:430, 580:658] = (63, 98, 140)
        self.assertEqual([t.x for t in find_thresholds(image)], [619])
        image[410:430, 580:658] = (155, 155, 155)
        self.assertEqual(find_thresholds(image), ())

    def test_near_sign_keeps_advancing_until_actual_stall(self):
        nav = Mock()
        movement = HotelMovement(nav)
        goal = word("选择一扇门进入下一房间", 112, 203)
        for x, y in ((615, 227), (609, 193), (596, 139), (576, 87), (576, 87), (576, 87), (596, 139)):
            movement.approach([goal, word("战斗", x, y)], False)
        self.assertEqual([c.args[0] for c in nav.hold_key.call_args_list], list(map(ord, "WWWWWSA")))
        nav.turn_camera.assert_not_called()

    def test_lost_sign_after_walking_changes_approach_when_the_sign_returns(self):
        goal = word("选择一扇门进入下一房间", 112, 203)
        for direction, x in (("D", 658), ("A", 615)):
            nav = Mock()
            movement = HotelMovement(nav)
            for y in (145, 80, None, None, 163):
                fields = [goal, word("首领战斗", x, y)] if y else [goal]
                movement.approach(fields, False)
            self.assertEqual("".join(chr(c.args[0]) for c in nav.hold_key.call_args_list), "WWS" + direction)
            nav.turn_camera.assert_not_called()

    def test_search_after_a_sidestep_turns_back_toward_the_door(self):
        fields = [word("选择一扇门进入下一房间", 112, 203)]
        for x, direction in ((658, -1), (615, 1)):
            nav = Mock()
            movement = HotelMovement(nav)
            movement.approach(fields, False)
            movement.approach([*fields, word("首领战斗", x, 148)], False)
            movement.approach(fields, False)
            self.assertGreater(direction * nav.turn_camera.call_args.args[0], 0)
            movement.approach([*fields, word("首领战斗", 640, 180)], False)
            self.assertEqual(nav.turn_camera.call_count, 1)
            nav.hold_key.assert_called_with(ord("W"), 0.45)

    def test_stuck_approach_changes_angle_with_or_without_visible_threshold(self):
        fields = [word("选择一扇门进入下一房间", 112, 203), word("战斗", 630, 204)]
        for visible in (False, True):
            nav = Mock()
            movement = HotelMovement(nav)
            image = np.zeros((720, 1280, 3), np.uint8)
            if visible:
                image[518:556, 392:616] = (112, 180, 228)
            for _ in range(7):
                movement.approach(fields, False, image)
            keys = "".join(chr(c.args[0]) for c in nav.hold_key.call_args_list)
            self.assertTrue(keys.startswith("WWS"))
            self.assertRegex(keys, "S[AD]")
            nav.turn_camera.assert_not_called()

    def test_blank_wall_triggers_repositioning_then_one_bounded_scan(self):
        nav = Mock()
        movement = HotelMovement(nav)
        fields = [word("选择一扇门进入下一房间", 112, 203)]
        with self.assertRaisesRegex(TimeoutError, "环视"):
            for _ in range(30):
                movement.approach(fields, False)
        self.assertEqual([c.args[0] for c in nav.hold_key.call_args_list], list(map(ord, "SA")))
        self.assertLess(nav.turn_camera.call_count, 21)

    def test_sweep_ignores_isolated_reflections_until_icon_and_glow_align(self):
        nav = Mock()
        movement = HotelMovement(nav)
        fields = [word("选择一扇门进入下一房间", 112, 203)]
        for _ in range(3):
            movement.approach(fields, False)
        nav.hold_key.reset_mock()
        image = np.zeros((720, 1280, 3), np.uint8)
        image[285:298, 870:960] = (112, 180, 228)
        movement.approach(fields, False, image)
        image[208:216, 632:640] = 195
        image[210:214, 634:638] = (101, 90, 140)
        image[223:228, 626:642:2] = 205
        self.assertIsNotNone(find_distant_door(image))
        movement.approach(fields, False, image)
        nav.hold_key.assert_not_called()
        self.assertEqual(len({c.args[0] for c in nav.turn_camera.call_args_list}), 1)
        image[370:378, 605:665] = (112, 180, 228)
        movement.approach(fields, False, image)
        nav.hold_key.assert_called_once_with(ord("W"), 0.48)

    def test_sweep_follows_a_distant_icon_moving_with_the_camera_before_the_sill_is_visible(self):
        fields = [word("选择一扇门进入下一房间", 112, 203), word("（可选）消耗精力换取奖励", 140, 223)]
        for direction, start, second, center in ((1, 1076, 780, 692), (-1, 300, 532, 604)):
            for color in ((101, 90, 140), (150, 92, 85)):
                with self.subTest(direction=direction, color=color):
                    nav = Mock()
                    movement = HotelMovement(nav)
                    movement.door.aim.direction = direction
                    movement.door.scan()
                    movement.approach(fields, False, distant_icon(start, 266, color))
                    self.assertEqual(movement.door.last_action, "scan")
                    movement.approach(fields, False, distant_icon(second, 282, color))
                    self.assertEqual(movement.door.last_action, "observe")
                    movement.approach(fields, False, distant_icon(second, 282, color))
                    self.assertEqual(movement.door.last_action, "turn")
                    self.assertTrue(0 < nav.turn_camera.call_args.args[0] * direction < 2400)
                    nav.hold_key.assert_not_called()
                    movement.approach(fields, False, distant_icon(center, 282, color))
                    nav.hold_key.assert_called_once_with(ord("W"), 0.45)
                    movement.approach(fields, False)
                    self.assertEqual(movement.door.last_action, "wait")
                    movement.approach(fields, False, distant_icon(628, 274, color))
                    self.assertEqual(movement.door.last_action, "W")
                    movement.approach(fields, False, distant_doorways(620) + distant_icon(620, 258, color))
                    self.assertEqual(movement.door.previous.x, 620)
                    nav.press_key.assert_not_called()

    def test_sweep_can_recover_an_icon_that_moved_past_the_edge_without_moving_blindly(self):
        fields = [word("选择一扇门进入下一房间", 112, 203)]
        for recovered in (True, False):
            with self.subTest(recovered=recovered):
                nav = Mock()
                movement = HotelMovement(nav)
                movement.door.scan()
                movement.approach(fields, False, distant_icon(924))
                movement.approach(fields, False, distant_icon(588))
                nav.turn_camera.reset_mock()
                for _ in range(3):
                    movement.approach(fields, False)
                nav.hold_key.assert_not_called()
                nav.turn_camera.assert_called_once()
                self.assertLess(nav.turn_camera.call_args.args[0], 0)
                if recovered:
                    movement.approach(fields, False, distant_icon(428))
                    self.assertEqual(movement.door.last_action, "turn")
                    movement.approach(fields, False, distant_icon(604))
                    nav.hold_key.assert_called_once_with(ord("W"), 0.45)
                else:
                    movement.approach(fields, False)
                    nav.turn_camera.assert_called_once()
                    nav.hold_key.assert_called_once_with(ord("S"), 0.8)

    def test_sweep_rejects_stationary_unrelated_and_interrupted_icon_pairs(self):
        fields = [word("选择一扇门进入下一房间", 112, 203)]
        for start, end in ((636, distant_icon(636)), (380, distant_icon(636)),
                           (924, distant_icon(636, 362)), (924, distant_icon(636, 282, (150, 92, 85))),
                           (700, distant_icon(636)), (1164, distant_icon(636))):
            with self.subTest(start=start, end=find_distant_door(end)):
                movement = HotelMovement(Mock())
                movement.door.scan()
                movement.approach(fields, False, distant_icon(start))
                movement.approach(fields, False, end)
                self.assertEqual(movement.door.last_action, "scan")
                self.assertIsNone(movement.door.expected_x)
                movement.navigator.hold_key.assert_not_called()
        movement = HotelMovement(Mock())
        movement.door.scan()
        movement.approach(fields, False, distant_icon(924))
        movement.approach(fields, False)
        movement.approach(fields, False, distant_icon(636))
        self.assertEqual(movement.door.last_action, "scan")
        movement.navigator.hold_key.assert_not_called()

    def test_failed_sweep_repositions_once_without_interacting_with_landmark(self):
        nav = Mock()
        movement = HotelMovement(nav)
        fields = [word("选择一扇门进入下一房间", 112, 203), word("F钩索", 645, 122)]
        with self.assertRaisesRegex(TimeoutError, "环视"):
            for _ in range(50):
                movement.approach(fields, False)
        self.assertEqual([c.args[0] for c in nav.hold_key.call_args_list], list(map(ord, "SAD")))
        nav.press_key.assert_not_called()

    @patch("silverpalace.hotel.doorway.monotonic")
    def test_search_is_bounded_even_with_a_flickering_door_label(self, clock):
        nav = Mock()
        movement = HotelMovement(nav)
        fields = [word("选择一扇门进入下一房间", 112, 203), word("F钩索", 540, 190)]
        clock.return_value = 100
        movement.approach(fields, False)
        self.assertEqual(nav.hold_key.call_args.args[0], ord("S"))
        clock.return_value = 130
        movement.approach(fields + [word("战斗", 632, 210)], False)
        clock.return_value = 161
        with self.assertRaises(TimeoutError):
            movement.approach(fields, False)
        self.assertEqual(nav.hold_key.call_count, 2)

    @patch("silverpalace.hotel.doorway.TRACE_PATH")
    def test_door_timeout_saves_the_recent_sign_and_decision(self, path):
        run = HotelRun(Mock(), 0)
        fields = [word("进度", 50, 87), word("3/12", 51, 109),
                  word("选择一扇门进入下一房间", 121, 203), word("补给商店", 696, 279)]
        run.navigate(fields)
        path.write_text.assert_not_called()
        run.movement.door.started = -100
        with self.assertRaisesRegex(TimeoutError, "出口"):
            run.navigate(fields)
        trace = path.write_text.call_args.args[0]
        self.assertIn("room=3", trace)
        self.assertIn("补给商店", trace)
        self.assertIn("action=W", trace)

    def test_reward_requires_all_controls_prices_and_no_payment_prompt(self):
        self.assertEqual(read_offer(offer()), 126)
        self.assertEqual(read_offer([*offer()[:-1], word("65/240(", 1180, 38)]), 65)
        self.assertIsNone(read_offer(offer()[:-1]))
        self.assertIsNone(read_offer(offer() + [word("x60", 584, 502)]))
        for label in ("请选择奖励", "补充精力", "反应釜晶体", "充值", "购买精力"):
            with self.subTest(label=label), self.assertRaises(RuntimeError):
                read_offer(offer() + [word(label)])

    def test_two_earned_weekly_columns_only_skip_after_both_rows_are_checked(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[267:283, 350:532] = 150
        self.assertIsNone(pending_weekly(frame, 3000))
        self.assertEqual(pending_weekly(frame, 1000), (391, 491))
        frame[320:350, 372:510] = (20, 175, 125)
        self.assertEqual(pending_weekly(frame, 1000), (391, 491))
        frame[398:430, 372:510] = (20, 175, 125)
        self.assertEqual(pending_weekly(frame, 1000), ())

    def test_partially_filled_next_milestone_is_never_clicked(self):
        fields = [word("每周报酬", 450, 231), word("功绩进度", 1069, 505), word("500", 391, 274),
                  word("3000", 889, 274), word("1900", 1115, 528), word("/3000", 1179, 539)]
        self.assertEqual(panel_score(fields), 1900)
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[267:283, 350:723] = 150
        frame[310:444, 365:515] = (20, 175, 125)
        self.assertEqual(pending_weekly(frame, 1900), (591,))
        frame[310:444, 566:616] = (20, 175, 125)
        self.assertEqual(pending_weekly(frame, 1900), ())

    def test_checkout_approaches_distant_portal_then_hands_off_to_text_and_rechecks_exit(self):
        goal = [word("进度", 50, 87), word("12/12", 51, 109), word("交互后结算本局", 98, 203),
                word("（可选）消耗精力换取奖励", 127, 223)]
        for side in (1, -1):
            with self.subTest(side=side):
                room = HotelRun(Mock(), 0)
                room.rewards.claim = Mock()
                nav = room.navigator
                frame = checkout_portal(640 + side * 318)
                frame[281:320, 640 + side * 318 - 14:640 + side * 318 + 2] = 0
                self.assertTrue(room.navigate(goal, frame))
                self.assertGreater(nav.turn_camera.call_args.args[0] * side, 0)
                nav.hold_key.assert_not_called()
                room.navigate(goal, checkout_portal(640))
                nav.hold_key.assert_called_once_with(ord("W"), 0.75)
                room.navigate(goal, checkout_portal(640, 44))
                nav.hold_key.assert_called_with(ord("W"), 0.45)
                room.navigate([*goal, word("退房离店", 510, 80)], frame)
                nav.hold_key.assert_called_with(ord("W"), 0.43)
                room.navigate([*goal, word("领取奖励", 731, 374)], frame)
                nav.press_key.assert_not_called()
                exit_prompt = [*goal, word("退房离店", 731, 374)]
                nav.screen.read.return_value = exit_prompt
                room.navigate(exit_prompt, frame)
                nav.press_key.assert_called_once_with(ord("F"), "F")
                room.rewards.claim.assert_not_called()

    def test_checkout_follows_an_arch_when_only_one_post_extends_below_the_occlusion(self):
        for center, post in ((450, 436), (830, 836)):
            with self.subTest(center=center):
                image = checkout_portal(center)
                image[284:] = 0
                self.assertIsNone(find_checkout_portal(image))
                image[288:298, post:post + 8] = (165, 110, 102)
                portal = find_checkout_portal(image)
                self.assertEqual(portal.x, center)
                self.assertEqual(portal.height, 56)
                image[274:284, center - 14:center - 7] = (214, 155, 146)
                self.assertIsNone(find_checkout_portal(image))

    def test_checkout_treats_a_detached_glowing_post_as_part_of_the_same_portal(self):
        frame = checkout_portal(640, 56) + checkout_portal(620, 16, 380)
        self.assertIsNotNone(find_checkout_portal(checkout_portal(620, 16, 380)))
        self.assertEqual(find_checkout_portal(frame).x, 640)

    def test_checkout_does_not_follow_lamps_reflections_or_ambiguous_portals(self):
        lights = np.zeros((720, 1280, 3), np.uint8)
        lights[200:260, 456:486] = (214, 155, 146)
        lights[360:368, 480:610] = (180, 126, 109)
        self.assertIsNone(find_checkout_portal(lights))
        self.assertIsNone(find_checkout_portal(checkout_portal(430) + checkout_portal(870)))
        movement = HotelMovement(Mock())
        goal = [word("交互后结算本局", 98, 203)]
        movement.approach(goal, False, checkout_portal(640))
        movement.approach(goal, False, lights)
        movement.navigator.hold_key.assert_not_called()
        movement.navigator.turn_camera.assert_not_called()

    def test_checkout_portal_never_overrides_event_or_budgeted_bonus(self):
        movement = HotelMovement(Mock())
        frame = checkout_portal(960)
        movement.approach([word("与目标交互后进行随机事件", 133, 203)], False, frame)
        movement.navigator.turn_camera.assert_called_once_with(-3300)
        movement.approach([word("交互后结算本局", 98, 203), word("住宿激励", 640, 200)], True, frame)
        movement.navigator.hold_key.assert_called_once_with(ord("W"), 0.43)
        movement.navigator.press_key.assert_not_called()

    def test_checkout_stops_if_walking_does_not_bring_the_portal_closer(self):
        approach = CheckoutApproach(Mock())
        frame = checkout_portal(640)
        for _ in range(4):
            self.assertTrue(approach.approach(frame))
        with self.assertRaisesRegex(TimeoutError, "门框未变大"):
            approach.approach(frame)
        self.assertEqual(approach.navigator.hold_key.call_count, 3)
        approach.navigator.press_key.assert_not_called()

    def test_checkout_rechecks_between_short_steps_and_skips_bonus_interaction(self):
        room = HotelRun(Mock(), 0)
        goal = [word("进度", 50, 87), word("12/12", 51, 109), word("交互后结算本局", 98, 203),
                word("消耗精力换取奖励", 127, 231)]
        room.navigate([*goal, word("退房离店", 525, 29)], None)
        room.navigate([*goal, word("领取奖励", 731, 374)], None)
        nav = room.navigator
        nav.press_key.assert_not_called()
        checkout = [*goal, word("退房离店", 731, 374)]
        nav.screen.read.return_value = checkout
        room.navigate(checkout, None)
        self.assertEqual(nav.hold_key.call_args_list, [call(ord("W"), 0.43)] * 2)
        nav.turn_camera.assert_not_called()
        nav.press_key.assert_called_once_with(ord("F"), "F")

    def test_final_room_prioritizes_optional_chest_only_if_budget_remains(self):
        fields = [word("交互后结算本局", 98, 203), word("退房离店", 479, 142), word("住宿激励", 750, 218)]
        self.assertEqual(find_target(fields, False).label, "退房离店")
        self.assertEqual(find_target(fields, True).label, "住宿激励")
        self.assertFalse(is_checkout(fields))
        summary = [word("退房离店", 639, 37), word("每周报酬", 312, 454), word("退出", 528, 658)]
        self.assertFalse(is_checkout(summary))
        self.assertTrue(is_checkout(summary + [word("重新挑战", 750, 657)]))

    def test_checkout_requires_a_result_title_and_both_buttons_in_place(self):
        buttons = [word("退出", 528, 658), word("重新挑战", 750, 657)]
        self.assertFalse(is_checkout([word("12/12", 662, 68), *buttons]))
        self.assertFalse(is_checkout([word("退房离店", 731, 374), *buttons]))
        for title in ("退房离店", "住宿中止"):
            heading = word(title, 639, 38)
            self.assertTrue(is_checkout([heading, *buttons]))
            self.assertFalse(is_checkout([heading, buttons[0]]))
            self.assertFalse(is_checkout([heading, buttons[1]]))
            self.assertFalse(is_checkout([heading, word("退出", 750, 657), word("重新挑战", 528, 658)]))

    def test_weekly_all_stops_on_full_and_returns_via_tier_page(self):
        hotel = Hotel(Mock(), Mock())
        hotel.lobby = Mock()
        hotel.lobby.open.return_value = 60
        hotel.lobby.progress.side_effect = [2000, 2000, 3000]
        hotel.combat = Mock()
        hotel.combat.simplified_mode.return_value = nullcontext()
        with patch("silverpalace.hotel.task.HotelRun") as visit:
            visit.return_value.play.return_value = 0
            hotel.run(options())
        hotel.lobby.enter.assert_called_once()
        hotel.lobby.return_from_visit.assert_called_once_with(options())
        hotel.lobby.collect_weekly.assert_called_with(3000)

    def test_single_double_and_insufficient_energy(self):
        for energy, remaining, used, x in ((120, 1, 1, 669), (90, 2, 1, 669), (120, 2, 2, 901)):
            nav = Mock()
            nav.wait_for.return_value = energy
            rewards = HotelRewards(nav)
            rewards.dismiss = Mock()
            self.assertEqual(rewards.claim(remaining), used)
            self.assertEqual(nav.click_verified.call_args.args[0], (x, 506))
            rewards.dismiss.assert_called_once()
        nav = Mock()
        nav.wait_for.return_value = 59
        with self.assertRaises(RuntimeError):
            HotelRewards(nav).claim(1)
        nav.click_verified.assert_not_called()

    def test_bonus_prompt_cannot_spend_more_than_the_budget(self):
        fields = [word("进度"), word("5/12", 49, 110), word("跳跃"), word("领取奖励", 732, 374),
                  word("（可选）消耗精力换取奖励", 132, 220), word("选择一扇门进入下一房间", 123, 202)]
        self.assertTrue(has_bonus(fields))
        visit = HotelRun(Mock(), 0)
        visit.navigate(fields)
        visit.navigator.press_key.assert_not_called()
        visit.remaining = 2
        visit.rewards = Mock()
        visit.rewards.read.return_value = fields
        visit.rewards.claim.return_value = 1
        visit.navigate(fields)
        visit.navigate(fields)
        visit.rewards.claim.assert_called_once_with(2)
        self.assertEqual(visit.remaining, 1)
