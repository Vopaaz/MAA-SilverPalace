import unittest
from contextlib import nullcontext
from unittest.mock import Mock, call

from silverpalace.training import Training, TrainingPlan
from silverpalace.training_options import TrainingOptions


class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.navigator = Mock()
        self.task = Training(self.navigator, Mock())
        self.task.pages = Mock()
        self.task.route = Mock()
        self.task.route.is_near_entrance.return_value = False
        self.task.stage = Mock()
        self.task.combat = Mock()
        self.task.rewards = Mock()
        self.task.combat.simplified_mode.return_value = nullcontext()
        self.task.pages.select_dungeon.side_effect = lambda dungeon: dungeon
        self.task.stage.enter.return_value = True

    def test_limit_with_odd_number_of_claims_and_natural_recovery(self):
        self.navigator.wait_for.side_effect = [120, 120, 61, 61, 31]
        self.task.rewards.claim.side_effect = [120, 61]
        self.task.run(TrainingOptions("资金筹集", 2, 3))
        self.assertEqual(self.task.rewards.claim.call_args_list, [call(2, 60), call(1, 30)])
        self.assertEqual(self.task.stage.enter.call_args_list, [call("资金筹集", 2, False)] * 2)
        self.task.combat.simplified_mode.assert_called_once_with()

    def test_all_uses_affordable_whole_claims(self):
        self.navigator.wait_for.side_effect = [89, 89, 29]
        self.task.rewards.claim.return_value = 89
        self.task.run(TrainingOptions("实战锻炼", None, None))
        self.task.rewards.claim.assert_called_once_with(2, 60)
        self.task.combat.fight.assert_called_once_with()

    def test_matching_entrance_avoids_teleport_and_rechecks_in_world(self):
        self.navigator.wait_for.side_effect = [50, 50, 20]
        self.task.rewards.claim.return_value = 50
        self.task.route.is_near_entrance.return_value = True
        self.task.run(TrainingOptions("实战锻炼", None, 1))
        self.task.pages.go_to.assert_not_called()
        self.task.route.open_stage.assert_not_called()
        self.task.route.enter_from_world.assert_called_once_with("实战锻炼")
        self.task.stage.enter.assert_called_once_with("实战锻炼", None, False)

    def test_shortage_skips_before_changing_settings(self):
        for energy, dungeon in ((0, "资金筹集"), (29, "实战锻炼"), (59, "永恒与瞬息")):
            self.navigator.wait_for.return_value = energy
            self.task.run(TrainingOptions(dungeon, None, 1))
        self.task.combat.simplified_mode.assert_not_called()
        self.task.pages.go_to.assert_not_called()
        self.assertEqual(self.navigator.return_to_world.call_count, 3)

    def test_weekly_limit_prevents_further_fights(self):
        self.navigator.wait_for.side_effect = [180, 180, 120, 120]
        self.task.rewards.claim.return_value = 180
        self.task.stage.enter.side_effect = [True, False]
        self.task.run(TrainingOptions("告别与焚毁", 1, None))
        self.task.rewards.claim.assert_called_once_with(1, 60)
        self.task.pages.return_after_settlement.assert_called_once_with("告别与焚毁")
        self.task.combat.fight.assert_called_once_with()
        self.assertEqual(self.task.stage.enter.call_args_list, [call("告别与焚毁", 1, True)] * 2)

    def test_follow_rechecks_after_single_claim_and_uses_weekly_if_requested(self):
        self.navigator.wait_for.side_effect = [240, 240, 210, 210, 150, 150]
        self.task.rewards.claim.side_effect = [240, 210]
        self.task.pages.select_dungeon.side_effect = ["护卫的刚韧", "护卫的刚韧", "永恒与瞬息", None]
        self.task.run(TrainingOptions(None, None, None))
        self.assertEqual(self.task.rewards.claim.call_args_list, [call(1, 30), call(1, 60)])
        self.assertEqual(self.task.route.open_stage.call_args_list, [call("护卫的刚韧"), call("永恒与瞬息")])

    def test_weekly_charge_excludes_energy_recovered_during_battle(self):
        self.navigator.wait_for.side_effect = [176, 176, 119]
        self.task.rewards.claim.return_value = 178
        self.task.run(TrainingOptions("告别与焚毁", None, 1))
        self.task.rewards.claim.assert_called_once_with(1, 60)
        self.task.pages.return_after_settlement.assert_called_once_with("告别与焚毁")

    def test_missing_energy_change_stops_before_repeat(self):
        self.navigator.wait_for.side_effect = [120, 120, 120]
        self.task.rewards.claim.return_value = 120
        with self.assertRaisesRegex(RuntimeError, "结算精力变化异常"):
            self.task.run(TrainingOptions("动机分析", 2, None))
        self.task.rewards.claim.assert_called_once_with(2, 60)

    def test_failure_and_interruption_never_initiate_a_claim(self):
        for error in (RuntimeError("战斗失败"), InterruptedError()):
            self.navigator.wait_for.return_value = 60
            self.task.combat.fight.side_effect = error
            with self.assertRaises(type(error)):
                self.task.run(TrainingOptions("动机分析", None, None))
        self.task.rewards.claim.assert_not_called()

    def test_unconfirmed_battle_keeps_the_preview_available_for_recovery(self):
        self.navigator.wait_for.return_value = 65
        self.task.combat.fight.side_effect = TimeoutError("未能确认战斗状态")
        self.task.pages.is_training.return_value = False
        self.navigator.screen.read.return_value = []
        self.task.stage.read_preview.return_value = [Mock()]
        with self.assertRaises(TimeoutError):
            self.task.run(TrainingOptions("证人的裁决", 3, 1))
        preview = Mock()
        self.assertTrue(self.task.is_recoverable_page(preview))
        self.task.stage.read_preview.assert_called_once_with(preview, "证人的裁决")
        self.task.rewards.claim.assert_not_called()

    def test_plan_respects_exhaustion_and_single_budget(self):
        self.assertIsNone(TrainingPlan.create("资金筹集", 90, 0, False))
        self.assertEqual(TrainingPlan.create("资金筹集", 50, 9, False).cost, 30)
        self.assertEqual(TrainingPlan.create("资金筹集", 180, 1, False).cost, 30)
