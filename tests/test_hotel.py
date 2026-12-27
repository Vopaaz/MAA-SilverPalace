import unittest
from contextlib import nullcontext
from unittest.mock import Mock, call, patch

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.combat import BattleState
from silverpalace.hotel.encounter import HotelEncounter, can_confirm, is_card_notice, read_battle
from silverpalace.hotel.lobby import HotelLobby, matches_tier, read_progress, unlocked_tiers
from silverpalace.hotel.movement import HotelMovement, find_door_glow, find_target, has_bonus
from silverpalace.hotel.options import HotelOptions
from silverpalace.hotel.rewards import HotelRewards, panel_score, pending_weekly, read_offer
from silverpalace.hotel.rooms import check_notice, choose_card, choose_dialogue, find_door, is_defeat, read_room
from silverpalace.hotel.run import HotelRun, can_move, is_checkout, is_partial_settlement, matches_active_room
from silverpalace.hotel.task import Hotel


def word(text, x=640, y=350, score=0.99):
    return OCRResult(Rect(x - 12, y - 8, 24, 16), score, text)


def options(**params):
    base = dict(goal="weekly", runs="all", claims="off", difficulty="auto", wing="辉煌岁月")
    return HotelOptions.from_params({**base, **params})


def offer(balance=126):
    return [
        word("住宿激励", 364, 191), word("消耗精力获得住宿激励", 639, 364), word("放弃", 411, 505),
        word("单倍领取", 669, 506), word("双倍领取", 901, 506), word("x60", 584, 504),
        word("×120", 799, 504), word(f"{balance}/240+", 1180, 38)
    ]


class HotelOptionTest(unittest.TestCase):
    def test_auto_prefers_highest_merit_then_lowest_sufficient_tier(self):
        unlocked = (1, 2, 3)
        self.assertEqual(options().choose_tier(unlocked, 0, 0), 3)
        self.assertEqual(options().choose_tier(unlocked, 2500, 0), 2)
        self.assertEqual(options().choose_tier(unlocked, 2800, 0), 1)
        self.assertEqual(options(claims="1").choose_tier(unlocked, 2800, 1), 3)
        self.assertEqual(options(difficulty="lowest").choose_tier(unlocked, 0, 1), 1)
        self.assertEqual(options(difficulty="highest").choose_tier(unlocked, 2800, 0), 3)
        with self.assertRaises(RuntimeError):
            options(difficulty="4").choose_tier(unlocked, 0, 0)

    def test_reject_inconsistent_and_invalid_config(self):
        for invalid in (dict(goal="books"), dict(goal="books", claims="1", runs="3"), dict(runs="-1"),
                        dict(wing="其他"), dict(claims=True), dict(claims="0"), dict(difficulty="7")):
            with self.subTest(params=invalid), self.assertRaises(ValueError):
                options(**invalid)

    def test_books_only_limited_by_available_energy_and_requested_shares(self):
        self.assertEqual(options().allowed_claims(240), 0)
        self.assertEqual(options(goal="books", claims="all").allowed_claims(179), 2)
        self.assertEqual(options(goal="books", claims="1").allowed_claims(240), 1)
        self.assertTrue(options(goal="books", claims="1").should_enter(3000, 3, 1))
        self.assertFalse(options(goal="books", claims="1").should_enter(0, 0, 0))


class HotelTaskTest(unittest.TestCase):
    def setUp(self):
        self.task = Hotel(Mock(), Mock())
        self.task.lobby = self.lobby = Mock()
        self.task.combat = Mock()
        self.task.combat.simplified_mode.return_value = nullcontext()
        self.lobby.open.return_value = 240

    def test_full_week_claims_without_entering_or_changing_mode(self):
        self.lobby.progress.return_value = 3000
        self.task.run(options(claims="all"))
        self.lobby.collect_weekly.assert_called_once_with(3000)
        self.lobby.leave.assert_called_once()
        self.task.combat.simplified_mode.assert_not_called()
        self.lobby.enter.assert_not_called()

    @patch("silverpalace.hotel.task.HotelRun")
    def test_weekly_limit_and_claims_are_independent(self, visit):
        self.lobby.progress.side_effect = [0, 0, 500, 1000]
        visit.return_value.play.return_value = 0
        self.task.run(options(runs="2", claims="1"))
        self.assertEqual(visit.call_args_list, [call(self.task.combat, 1), call(self.task.combat, 0)])
        self.lobby.collect_weekly.assert_called_with(1000)

    @patch("silverpalace.hotel.task.HotelRun")
    def test_no_weekly_progress_never_starts_another_run(self, visit):
        self.lobby.progress.return_value = 500
        visit.return_value.play.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "进度"):
            self.task.run(options())
        self.lobby.enter.assert_called_once()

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
        self.task.run(options(difficulty="3", runs="1"))
        visit.assert_called_once_with(self.task.combat, 0)
        self.lobby.open.assert_not_called()
        self.lobby.enter.assert_not_called()
        self.lobby.collect_weekly.assert_called_once_with(2000)
        self.lobby.leave.assert_called_once()
        self.task.combat.restore_pending.assert_called_once()

    @patch("silverpalace.hotel.task.HotelRun")
    def test_books_freezes_budget_and_ignores_weekly_score(self, visit):
        self.lobby.progress.return_value = 3000
        self.lobby.open.return_value = 179
        visit.return_value.play.side_effect = [1, 0]
        self.task.run(options(goal="books", claims="all"))
        self.assertEqual(visit.call_args_list, [call(self.task.combat, 2), call(self.task.combat, 1)])
        self.lobby.collect_weekly.assert_not_called()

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


class HotelRecognitionTest(unittest.TestCase):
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

    def test_investment_choice_requires_the_full_free_event(self):
        scene = [word("3/12", 47, 103), word("进度", 45, 79), word("随机事件", 306, 259),
                 word("希尔伯特旅馆", 451, 565), word("他的投资建议，自然也要慎重看待。", 661, 595)]
        choices = [word("低风险的债券", 914, 323), word("中风险的指数", 913, 369), word("高风险的期货", 913, 415)]
        self.assertEqual(choose_dialogue(scene + choices).point, (914, 323))
        for incomplete in (choices[:2], choices + [word("消耗精力", 1060, 323)]):
            with self.assertRaises(RuntimeError):
                choose_dialogue(scene + incomplete)

    def test_guest_question_requires_both_replies_and_matching_dialogue(self):
        scene = [word("7/12", 48, 102), word("进度", 45, 80), word("随机事件", 494, 173),
                 word("暂住客", 432, 565)]
        answers = [word("确实奇怪", 899, 346), word("不奇怪", 893, 392)]
        question = scene + [word("你评评理，这里是不是很奇怪？", 629, 595)]
        self.assertEqual(choose_dialogue(question + answers).point, (899, 346))
        with self.assertRaises(RuntimeError):
            choose_dialogue(question + answers[:1])
        with self.assertRaises(RuntimeError):
            choose_dialogue(scene + [word("需要帮忙吗？", 629, 595)] + answers)

    def test_endless_battle_entry_and_timed_combat(self):
        for name in ("战斗·无尽", "战斗无尽", "战斗•无尽", "无伤战斗"):
            door = word(name, 855, 191)
            self.assertEqual(find_door([door]).point, (855, 191))
            self.assertEqual(find_door([door, word("战斗", 330, 177)]).point, (330, 177))
        self.assertIsNone(find_door([word("限时击败更多的敌人", 122, 177)]))
        self.assertEqual(read_battle([word("限时击败更多的敌人", 122, 177), word("简化模式"),
                                      word("闪避Shift"), word("00:59.06", 636, 115)]), BattleState.ATTACK)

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

    def test_score_needs_both_lobby_labels_and_valid_progress(self):
        labels = [word("会员特权"), word("每周报酬")]
        self.assertEqual(read_progress(labels + [word("0/3000", 90, 220)]), 0)
        self.assertIsNone(read_progress(labels + [word("3100/3000", 90, 220)]))
        self.assertIsNone(read_progress([word("1500/3000", 90, 220)]))

    def test_tier_requires_contiguous_unlocked_and_checks_real_merit(self):
        heading = [word("辉煌岁月层级", 1015, 77), word("通关周功绩")]
        tiers = [word("难度I", 109, 651), word("难度Ⅱ", 301, 651), word("难度III", 493, 651)]
        self.assertEqual(unlocked_tiers(heading + tiers, "辉煌岁月"), (1, 2, 3))
        self.assertFalse(unlocked_tiers(heading + tiers[1:], "辉煌岁月"))
        details = heading + [word("等级40", 1218, 132), word("+1.000", 1218, 192)]
        self.assertTrue(matches_tier(details, options(), 3))
        self.assertFalse(matches_tier(details, options(), 2))

    def test_unconfigured_tier_exits_without_opening_the_editor_or_changing_difficulty(self):
        nav = Mock()
        lobby = HotelLobby(nav, Mock())
        tier = [word("辉煌岁月层级", 1015, 77), word("等级20", 1218, 132), word("+200", 1218, 193),
                word("主控角色", 998, 617), word("配置阵容", 978, 536), word("配置阵容", 1092, 657),
                word("规则说明"), word("难度I", 109, 651), word("通关周功绩")]
        nav.screen.read.return_value = tier
        nav.wait_for.side_effect = [(1, 2, 3), 1900]
        with self.assertRaisesRegex(RuntimeError, "辉煌岁月.*难度 1.*配置阵容.*1 名主控角色.*至少 1 名协战角色"):
            lobby.select(options(difficulty="lowest"), 1900, 0)
        self.assertEqual([c.args[0] for c in nav.click_verified.call_args_list], [(820, 653), (1231, 43)])

    def test_lineup_heading_is_not_the_action_button(self):
        nav = Mock()
        lobby = HotelLobby(nav, Mock())
        details = [word("辉煌岁月层级", 1015, 77), word("等级20", 1218, 132), word("+200", 1218, 193),
                   word("配置阵容", 978, 536)]
        nav.wait_for.return_value = (1, 2, 3)
        nav.screen.read.return_value = details + [word("登记入住", 1092, 657)]
        self.assertEqual(lobby.select_tier(options(difficulty="lowest"), 1900, 0), 1)
        nav.screen.read.return_value = details + [word("自选奖励", 1092, 657)]
        with self.assertRaisesRegex(RuntimeError, "选择奖励"):
            lobby.select_tier(options(difficulty="lowest"), 1900, 0)
        nav.click_verified.assert_not_called()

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
        with self.assertRaises(RuntimeError):
            choose_dialogue(dialogue + [word("神秘邀请", 915, 345)])
        with self.assertRaises(RuntimeError):
            choose_dialogue(dialogue + [word("继续", 915, 345), word("消耗精力", 1010, 360)])

    def test_battle_ignores_notices_and_needs_controls(self):
        fields = [word("简化模式"), word("锁定"), word("击败所有敌人：0/12")]
        self.assertEqual(read_battle(fields), BattleState.ATTACK)
        self.assertIsNone(read_battle(fields + [word("领取奖励")]))
        self.assertIsNone(read_battle(fields[1:]))

    def test_near_door_follows_character_instead_of_screen_center(self):
        nav = Mock()
        move = HotelMovement(nav)
        room = [word("10", 48, 110), word("/12", 73, 110), word("选择一扇门进入下一房间", 120, 202)]
        self.assertEqual(read_room(room), (10, 12))
        move.approach(room + [word("战斗", 679, 98)], False)
        move.approach(room + [word("战斗", 493, 141)], False)
        self.assertEqual([c.args[0] for c in nav.hold_key.call_args_list], [ord("D"), ord("W")])
        self.assertIsNone(find_door(room + [word("恢复生命值", 738, 374), word("补给商店", 733, 208)]))

    def test_threshold_glow_corrects_toward_opening_on_either_side(self):
        fields = [word("选择一扇门进入下一房间", 112, 203)]
        for x, direction in ((362, "A"), (610, "D")):
            nav = Mock()
            movement = HotelMovement(nav)
            image = np.zeros((720, 1280, 3), np.uint8)
            image[535:590, x - 50:x + 50] = (112, 180, 228)
            movement.approach(fields, False, image)
            movement.approach(fields, False, image)
            self.assertEqual([c.args[0] for c in nav.hold_key.call_args_list], [ord(direction), ord("W")])

    def test_glow_ignores_hud_vertical_light_and_disjoint_regions(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        gold = (112, 180, 228)
        image[540:610, 155:275] = gold
        image[330:525, 580:605] = gold
        self.assertIsNone(find_door_glow(image))
        image[470:530, 340:455] = gold
        image[470:530, 800:900] = gold
        self.assertIsNone(find_door_glow(image))

    def test_reposition_is_bounded_when_the_door_label_disappears(self):
        nav = Mock()
        movement = HotelMovement(nav)
        fields = [word("选择一扇门进入下一房间", 112, 203), word("F钩索", 540, 190)]
        image = np.zeros((720, 1280, 3), np.uint8)
        for _ in range(2):
            movement.turns = 18
            movement.approach(fields, False, image)
            self.assertEqual(movement.turns, 0)
        movement.turns = 23
        with self.assertRaises(TimeoutError):
            movement.approach(fields, False, image)
        self.assertEqual(nav.hold_key.call_count, 2)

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

    def test_final_room_prioritizes_optional_chest_only_if_budget_remains(self):
        fields = [word("交互后结算本局", 98, 203), word("退房离店", 479, 142), word("住宿激励", 750, 218)]
        self.assertEqual(find_target(fields, False).label, "退房离店")
        self.assertEqual(find_target(fields, True).label, "住宿激励")
        self.assertFalse(is_checkout(fields))
        summary = [word("退房离店", 639, 37), word("每周报酬", 312, 454), word("退出", 528, 658)]
        self.assertFalse(is_checkout(summary))
        self.assertTrue(is_checkout(summary + [word("重新挑战", 750, 657)]))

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
