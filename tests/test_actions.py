import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, DEFAULT, Mock, call, patch

from agent import main as agent_main
from silverpalace import actions
from silverpalace.coffee_workshop import CoffeeOptions
from silverpalace.hotel.options import HotelOptions
from silverpalace.installation import CLIENT, Installation
from silverpalace.training_options import TrainingOptions


class AgentRegistrationTest(unittest.TestCase):
    def test_all_pipeline_actions_share_one_session_handler(self):
        pipeline = Path(__file__).resolve().parents[1] / "assets/resource/pipeline/Core.json"
        nodes = json.loads(pipeline.read_bytes()).values()
        names = {node["custom_action"] for node in nodes if node.get("action") == "Custom"}
        with patch.multiple(agent_main, GameAction=DEFAULT, AgentServer=DEFAULT, enable_dpi_awareness=DEFAULT):
            agent_main.main("test-agent")
            handler = agent_main.GameAction.return_value
            registered = agent_main.AgentServer.register_custom_action.call_args_list
            self.assertCountEqual(registered, [call(name, handler) for name in names])


class GameActionTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.multiple(
            actions, win32event=DEFAULT, pythoncom=DEFAULT, GameSession=DEFAULT,
            detect_installation=DEFAULT, find_running_installation=DEFAULT,
        ))
        self.resolve_path = self.enterContext(patch.object(Installation, "from_path"))
        self.events = actions.win32event
        self.events.WaitForSingleObject.return_value = 0
        self.events.WAIT_TIMEOUT = 258
        self.session = actions.GameSession.return_value
        self.context = Mock(spec=actions.Context)
        self.context.tasker.stopping = False
        self.action = actions.GameAction()

    def run_action(self, name, options):
        params = options if isinstance(options, str) else json.dumps(options, ensure_ascii=False)
        args = SimpleNamespace(custom_action_name=name, custom_action_param=params)
        return self.action.run(self.context, args)

    def test_coffee_uses_the_current_queued_limit(self):
        self.context.get_node_data.return_value = {"attach": {"limit": "13"}}
        self.assertTrue(self.run_action("RunCoffeeWorkshop", {}))
        self.context.get_node_data.return_value = {"attach": {"limit": 0}}
        self.assertTrue(self.run_action("RunCoffeeWorkshop", {}))
        self.assertEqual(self.session.run_coffee_workshop.call_args_list, [
            call(CoffeeOptions(13)), call(CoffeeOptions(None)),
        ])

    def test_start_collect_and_close_reuse_the_selected_client(self):
        selected = Installation(Path("白银之城") / "Silver Palace" / CLIENT)
        self.resolve_path.return_value = selected
        self.context.get_node_data.return_value = {"attach": {"dungeon": "护卫的刚韧", "tier": 3, "claims": "2"}}
        self.assertTrue(self.run_action("StartGame", {"client_path": f"  {selected.client}  "}))
        self.assertTrue(self.run_action("CollectPropertyIncome", {}))
        self.assertTrue(self.run_action("RunTraining", {}))
        self.assertTrue(self.run_action("CollectWarrantRewards", {}))
        self.assertTrue(self.run_action("CollectCityRoamingRewards", {}))
        self.assertTrue(self.run_action("CloseGame", {"fullscreen": False}))
        self.resolve_path.assert_called_once_with(selected.client)
        actions.detect_installation.assert_not_called()
        actions.find_running_installation.assert_not_called()
        self.assertEqual(actions.GameSession.call_args_list, [call(selected, self.context, ANY)] * 6)
        self.assertEqual(self.session.method_calls, [
            call.start(), call.collect_property_income(),
            call.run_training(TrainingOptions("护卫的刚韧", 3, 2)), call.collect_warrant_rewards(),
            call.collect_city_roaming_rewards(), call.close(False),
        ])
        self.context.tasker.post_stop.assert_not_called()

    def test_start_alone_detects_installation_when_path_is_blank(self):
        self.assertTrue(self.run_action("StartGame", {"client_path": "  "}))
        self.resolve_path.assert_not_called()
        actions.GameSession.assert_called_once_with(actions.detect_installation.return_value, self.context, ANY)
        self.session.start.assert_called_once()
        self.session.close.assert_not_called()
        self.assert_released()

    def test_collect_alone_uses_only_the_running_game(self):
        self.assert_uses_running_game("CollectPropertyIncome", call.collect_property_income())

    def test_training_alone_uses_current_pipeline_defaults_and_running_game(self):
        pipeline = Path(__file__).resolve().parents[1] / "assets/resource/pipeline/Core.json"
        self.context.get_node_data.return_value = json.loads(pipeline.read_bytes())["RunTraining"]
        self.assert_uses_running_game("RunTraining", call.run_training(TrainingOptions("实战锻炼", None, 1)))
        self.context.get_node_data.assert_called_once_with("RunTraining")

    def test_hotel_uses_current_task_options_and_existing_game(self):
        self.context.get_node_data.return_value = {
            "attach": {"stop_after_claims": True, "run_limit": "unlimited", "wing": "摩登时代", "difficulty": "highest", "claims": "2"}
        }
        self.assert_uses_running_game("RunHotel", call.run_hotel(HotelOptions("摩登时代", "highest", "unlimited", 2, True)))
        self.context.get_node_data.assert_called_once_with("RunHotel")

    def test_unrecovered_hotel_reports_failure_before_stopping_any_queued_action(self):
        self.context.get_node_data.return_value = {
            "attach": {"stop_after_claims": False, "run_limit": "1", "wing": "辉煌岁月", "difficulty": "3", "claims": "off"}
        }
        self.session.run_hotel.side_effect = actions.UnrecoveredTaskFailure("未确认主世界")
        for next_task in ("RunHotel", "StartGame", "CollectMailRewards", "CloseGame"):
            with self.subTest(next_task=next_task):
                self.action = actions.GameAction()
                self.context.tasker.post_stop.reset_mock()
                self.session.reset_mock()
                self.assertFalse(self.run_action("RunHotel", {}))
                self.context.tasker.post_stop.assert_not_called()
                self.assertFalse(self.run_action(next_task, {"fullscreen": False}))
                self.context.tasker.post_stop.assert_called_once()
                self.assertEqual(self.session.method_calls, [call.run_hotel(HotelOptions("辉煌岁月", "3", 1, 0, False))])

    def test_repeated_training_reads_each_tasks_own_merged_options(self):
        self.context.get_node_data.side_effect = [
            {"attach": {"dungeon": "告别与焚毁", "tier": 4, "claims": "2"}},
            {"attach": {"dungeon": "", "tier": 0, "claims": "1"}},
            {"attach": {"dungeon": "资金筹集", "tier": 2, "claims": 0}},
        ]
        for _ in range(3):
            self.assertTrue(self.run_action("RunTraining", {}))
        self.assertEqual(self.context.get_node_data.call_args_list, [call("RunTraining")] * 3)
        self.assertEqual(self.session.method_calls, [
            call.run_training(TrainingOptions("告别与焚毁", 4, 2)),
            call.run_training(TrainingOptions(None, None, 1)),
            call.run_training(TrainingOptions("资金筹集", 2, None)),
        ])
        actions.find_running_installation.assert_called_once()
        self.context.tasker.post_stop.assert_not_called()

    def test_missing_or_invalid_training_options_never_start_a_dungeon(self):
        valid = {"dungeon": "资金筹集", "tier": 3, "claims": "1"}
        for node in (
            None, {}, {"attach": None}, {"attach": []}, {"attach": {"tier": 3}},
            {"attach": {**valid, "claims": "0"}}, {"attach": {**valid, "dungeon": "其他副本"}},
            {"attach": {**valid, "tier": 7}},
        ):
            with self.subTest(node=node):
                self.action = actions.GameAction()
                self.context.get_node_data.return_value = node
                self.assertFalse(self.run_action("RunTraining", valid))
                self.session.run_training.assert_not_called()

    def test_recovered_training_failure_does_not_block_next_training_task(self):
        self.context.get_node_data.side_effect = [
            {"attach": {"dungeon": "永恒与瞬息", "tier": 2, "claims": "1"}},
            {"attach": {"dungeon": "资金筹集", "tier": 0, "claims": 0}},
        ]
        self.session.run_training.side_effect = [actions.RecoveredTaskFailure(), None]
        self.assertFalse(self.run_action("RunTraining", {}))
        self.assertTrue(self.run_action("RunTraining", {}))
        self.assertEqual(self.session.run_training.call_args_list, [
            call(TrainingOptions("永恒与瞬息", 2, 1)),
            call(TrainingOptions("资金筹集", None, None)),
        ])
        self.context.tasker.post_stop.assert_not_called()

    def test_warrant_alone_only_uses_the_running_game(self):
        self.assert_uses_running_game("CollectWarrantRewards", call.collect_warrant_rewards())

    def test_city_roaming_alone_only_uses_the_running_game(self):
        self.assert_uses_running_game("CollectCityRoamingRewards", call.collect_city_roaming_rewards())

    def test_mail_alone_only_uses_the_running_game(self):
        self.assert_uses_running_game("CollectMailRewards", call.collect_mail_rewards())

    def assert_uses_running_game(self, name, expected_call):
        self.assertTrue(self.run_action(name, {}))
        actions.GameSession.assert_called_once_with(actions.find_running_installation.return_value, self.context, ANY)
        actions.detect_installation.assert_not_called()
        self.assertEqual(self.session.method_calls, [expected_call])
        self.assert_released()

    def test_collect_without_running_game_stops_before_start_or_close(self):
        actions.find_running_installation.return_value = None
        for name in (*actions.COLLECTION_ACTIONS, "RunTraining"):
            with self.subTest(task=name):
                self.action = actions.GameAction()
                self.context.tasker.post_stop.reset_mock()
                self.assertFalse(self.run_action(name, {}))
                self.context.tasker.post_stop.assert_called_once()
                self.assertFalse(self.run_action("CloseGame", {"fullscreen": True}))
        actions.detect_installation.assert_not_called()
        actions.GameSession.assert_not_called()

    def test_close_alone_prefers_the_running_game(self):
        self.assertTrue(self.run_action("CloseGame", {"fullscreen": True}))
        actions.GameSession.assert_called_once_with(actions.find_running_installation.return_value, self.context, ANY)
        actions.detect_installation.assert_not_called()
        self.session.start.assert_not_called()
        self.session.close.assert_called_once_with(True)

    def test_close_after_manual_exit_falls_back_to_detected_installation(self):
        actions.find_running_installation.return_value = None
        self.assertTrue(self.run_action("CloseGame", {"fullscreen": True}))
        actions.GameSession.assert_called_once_with(actions.detect_installation.return_value, self.context, ANY)
        self.session.close.assert_called_once_with(True)

    def test_missing_installation_stops_the_queue(self):
        actions.find_running_installation.return_value = None
        actions.detect_installation.return_value = None
        self.assertFalse(self.run_action("CloseGame", {"fullscreen": True}))
        actions.GameSession.assert_not_called()
        self.context.tasker.post_stop.assert_called_once()

    def test_invalid_explicit_path_never_falls_back_to_another_installation(self):
        self.resolve_path.side_effect = ValueError()
        self.assertFalse(self.run_action("StartGame", {"client_path": "Other.exe"}))
        self.assertFalse(self.run_action("CloseGame", {"fullscreen": True}))
        actions.detect_installation.assert_not_called()
        actions.find_running_installation.assert_not_called()
        actions.GameSession.assert_not_called()

    def test_invalid_task_or_parameters_stop_before_controlling_game(self):
        for name, options in (
            ("Unknown", {}),
            ("StartGame", "{"),
            ("StartGame", []),
            ("StartGame", {"client_path": 1}),
            ("CloseGame", {}),
            ("CloseGame", {"fullscreen": "false"}),
            ("CloseGame", {"fullscreen": 1}),
        ):
            with self.subTest(name=name, options=options):
                self.action = actions.GameAction()
                self.context.tasker.post_stop.reset_mock()
                self.assertFalse(self.run_action(name, options))
                self.context.tasker.post_stop.assert_called_once()
                actions.GameSession.assert_not_called()

    def test_failed_start_blocks_already_queued_close_until_successful_retry(self):
        self.session.start.side_effect = [TimeoutError(), None]
        self.assertFalse(self.run_action("StartGame", {}))
        self.context.tasker.post_stop.assert_called_once()
        self.assert_released()
        for name in (*actions.COLLECTION_ACTIONS, "RunTraining"):
            with self.subTest(task=name):
                self.assertFalse(self.run_action(name, {}))
        self.assertEqual(self.session.method_calls, [call.start()])
        self.assert_close_blocked_until_retry("StartGame")

    def test_recovered_collection_keeps_failed_result_and_runs_rest_of_queue(self):
        self.assertTrue(self.run_action("StartGame", {}))
        self.session.collect_property_income.side_effect = actions.RecoveredTaskFailure()
        self.session.collect_warrant_rewards.side_effect = actions.RecoveredTaskFailure()
        self.assertFalse(self.run_action("CollectPropertyIncome", {}))
        self.assertFalse(self.run_action("CollectWarrantRewards", {}))
        self.assertTrue(self.run_action("CollectCityRoamingRewards", {}))
        self.assertTrue(self.run_action("CloseGame", {"fullscreen": True}))
        self.session.collect_city_roaming_rewards.assert_called_once()
        self.session.close.assert_called_once_with(True)
        self.context.tasker.post_stop.assert_not_called()
        self.assertEqual(self.events.ReleaseMutex.call_count, 5)

    def test_recovered_roaming_keeps_queued_close(self):
        self.session.collect_city_roaming_rewards.side_effect = actions.RecoveredTaskFailure()
        self.assertFalse(self.run_action("CollectCityRoamingRewards", {}))
        self.assertTrue(self.run_action("CloseGame", {"fullscreen": False}))
        self.session.close.assert_called_once_with(False)
        self.context.tasker.post_stop.assert_not_called()

    def test_reconnect_timeout_fails_current_task_before_stopping_following_tasks(self):
        self.session.collect_warrant_rewards.side_effect = actions.ReconnectTimeout("游戏网络重连已超时（60 秒）")
        with patch.object(actions, "report_progress") as report:
            self.assertFalse(self.run_action("CollectWarrantRewards", {}))
            report.assert_called_once_with("游戏网络重连已超时（60 秒）")
        self.context.tasker.post_stop.assert_not_called()
        self.assertFalse(self.run_action("CollectCityRoamingRewards", {}))
        self.session.collect_city_roaming_rewards.assert_not_called()
        self.context.tasker.post_stop.assert_called_once()

    def test_unrecovered_collection_blocks_close_until_successful_retry(self):
        self.session.collect_property_income.side_effect = [TimeoutError(), None]
        self.assertTrue(self.run_action("StartGame", {}))
        self.assertFalse(self.run_action("CollectPropertyIncome", {}))
        self.context.tasker.post_stop.assert_called_once()
        self.assertFalse(self.run_action("CollectWarrantRewards", {}))
        self.session.collect_warrant_rewards.assert_not_called()
        self.assert_close_blocked_until_retry("CollectPropertyIncome")

    def test_unrecovered_warrant_blocks_close_until_successful_retry(self):
        self.session.collect_warrant_rewards.side_effect = [RuntimeError(), None]
        self.assertFalse(self.run_action("CollectWarrantRewards", {}))
        self.context.tasker.post_stop.assert_called_once()
        self.assert_released()
        self.assertFalse(self.run_action("CollectCityRoamingRewards", {}))
        self.session.collect_city_roaming_rewards.assert_not_called()
        self.assert_close_blocked_until_retry("CollectWarrantRewards")

    def test_unrecovered_city_roaming_blocks_close_until_successful_retry(self):
        self.session.collect_city_roaming_rewards.side_effect = [TimeoutError(), None]
        self.assertFalse(self.run_action("CollectCityRoamingRewards", {}))
        self.context.tasker.post_stop.assert_called_once()
        self.assert_released()
        self.assert_close_blocked_until_retry("CollectCityRoamingRewards")

    def assert_close_blocked_until_retry(self, failed_task):
        self.assertFalse(self.run_action("CloseGame", {"fullscreen": True}))
        self.session.close.assert_not_called()
        self.assertTrue(self.run_action(failed_task, {}))
        self.assertTrue(self.run_action("CloseGame", {"fullscreen": True}))
        self.session.close.assert_called_once_with(True)

    def test_interrupted_collection_releases_mutex_and_blocks_close(self):
        self.session.collect_property_income.side_effect = InterruptedError()
        self.assert_interrupted_collection_stops_queue("CollectPropertyIncome")

    def test_interrupted_warrant_releases_mutex_and_blocks_close(self):
        self.session.collect_warrant_rewards.side_effect = InterruptedError()
        self.assert_interrupted_collection_stops_queue("CollectWarrantRewards")

    def test_interrupted_city_roaming_releases_mutex_and_blocks_close(self):
        self.session.collect_city_roaming_rewards.side_effect = InterruptedError()
        self.assert_interrupted_collection_stops_queue("CollectCityRoamingRewards")

    def test_interrupted_training_releases_mutex_and_blocks_close(self):
        self.context.get_node_data.return_value = {"attach": {"dungeon": "", "tier": 0, "claims": "1"}}
        self.session.run_training.side_effect = InterruptedError()
        self.assert_interrupted_collection_stops_queue("RunTraining")
        self.session.run_training.assert_called_once_with(TrainingOptions(None, None, 1))

    def assert_interrupted_collection_stops_queue(self, name):
        self.assertFalse(self.run_action(name, {}))
        self.assert_released()
        self.assertFalse(self.run_action("CloseGame", {"fullscreen": True}))
        self.session.close.assert_not_called()

    def test_stop_in_progress_does_not_issue_another_stop(self):
        self.context.tasker.stopping = True
        self.assertFalse(self.run_action("CloseGame", {"fullscreen": True}))
        actions.GameSession.assert_not_called()
        self.context.tasker.post_stop.assert_not_called()

    def test_already_stopped_start_blocks_a_pending_close(self):
        self.context.tasker.stopping = True
        self.assertFalse(self.run_action("StartGame", {}))
        self.context.tasker.stopping = False
        self.assertFalse(self.run_action("CloseGame", {"fullscreen": True}))
        actions.GameSession.assert_not_called()

    def test_com_initialization_failure_releases_only_the_mutex(self):
        actions.pythoncom.CoInitialize.side_effect = RuntimeError()
        self.assertFalse(self.run_action("StartGame", {}))
        self.events.ReleaseMutex.assert_called_once_with(self.events.CreateMutex.return_value)
        actions.pythoncom.CoUninitialize.assert_not_called()
        actions.GameSession.assert_not_called()

    def test_interrupted_start_releases_mutex_and_blocks_close(self):
        self.session.start.side_effect = InterruptedError()
        self.assertFalse(self.run_action("StartGame", {}))
        self.assert_released()
        self.assertFalse(self.run_action("CloseGame", {"fullscreen": True}))
        self.session.close.assert_not_called()

    def test_close_failure_stops_queue_and_releases_mutex(self):
        self.session.close.side_effect = TimeoutError()
        self.assertFalse(self.run_action("CloseGame", {"fullscreen": False}))
        self.context.tasker.post_stop.assert_called_once()
        self.assert_released()

    def test_busy_mutex_prevents_start_without_releasing_another_instances_lock(self):
        self.events.WaitForSingleObject.return_value = self.events.WAIT_TIMEOUT
        self.assertFalse(self.run_action("StartGame", {}))
        self.events.ReleaseMutex.assert_not_called()
        actions.GameSession.assert_not_called()
        self.context.tasker.post_stop.assert_called_once()
        self.events.WaitForSingleObject.return_value = 0
        self.assertFalse(self.run_action("CloseGame", {"fullscreen": True}))
        self.session.close.assert_not_called()

    def assert_released(self):
        self.events.ReleaseMutex.assert_called_once_with(self.events.CreateMutex.return_value)
        actions.pythoncom.CoInitialize.assert_called_once()
        actions.pythoncom.CoUninitialize.assert_called_once()
