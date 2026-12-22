import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, DEFAULT, Mock, call, patch

from silverpalace import actions
from silverpalace.installation import CLIENT, Installation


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

    def test_start_collect_and_close_reuse_the_selected_client(self):
        selected = Installation(Path("白银之城") / "Silver Palace" / CLIENT)
        self.resolve_path.return_value = selected
        self.assertTrue(self.run_action("StartGame", {"client_path": f"  {selected.client}  "}))
        self.assertTrue(self.run_action("CollectPropertyIncome", {}))
        self.assertTrue(self.run_action("CloseGame", {"fullscreen": False}))
        self.resolve_path.assert_called_once_with(selected.client)
        actions.detect_installation.assert_not_called()
        actions.find_running_installation.assert_not_called()
        self.assertEqual(actions.GameSession.call_args_list, [call(selected, self.context, ANY)] * 3)
        self.assertEqual(self.session.method_calls, [call.start(), call.collect_property_income(), call.close(False)])
        self.context.tasker.post_stop.assert_not_called()

    def test_start_alone_detects_installation_when_path_is_blank(self):
        self.assertTrue(self.run_action("StartGame", {"client_path": "  "}))
        self.resolve_path.assert_not_called()
        actions.GameSession.assert_called_once_with(actions.detect_installation.return_value, self.context, ANY)
        self.session.start.assert_called_once()
        self.session.close.assert_not_called()
        self.assert_released()

    def test_collect_alone_uses_only_the_running_game(self):
        self.assertTrue(self.run_action("CollectPropertyIncome", {}))
        actions.GameSession.assert_called_once_with(actions.find_running_installation.return_value, self.context, ANY)
        actions.detect_installation.assert_not_called()
        self.assertEqual(self.session.method_calls, [call.collect_property_income()])
        self.assert_released()

    def test_collect_without_running_game_stops_before_start_or_close(self):
        actions.find_running_installation.return_value = None
        self.assertFalse(self.run_action("CollectPropertyIncome", {}))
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
        self.assertFalse(self.run_action("CollectPropertyIncome", {}))
        self.session.collect_property_income.assert_not_called()
        self.assertFalse(self.run_action("CloseGame", {"fullscreen": True}))
        self.session.close.assert_not_called()
        self.assertTrue(self.run_action("StartGame", {}))
        self.assertTrue(self.run_action("CloseGame", {"fullscreen": True}))
        self.session.close.assert_called_once_with(True)

    def test_failed_collection_blocks_close_until_successful_retry(self):
        self.session.collect_property_income.side_effect = [TimeoutError(), None]
        self.assertTrue(self.run_action("StartGame", {}))
        self.assertFalse(self.run_action("CollectPropertyIncome", {}))
        self.context.tasker.post_stop.assert_called_once()
        self.assertFalse(self.run_action("CloseGame", {"fullscreen": True}))
        self.session.close.assert_not_called()
        self.assertTrue(self.run_action("CollectPropertyIncome", {}))
        self.assertTrue(self.run_action("CloseGame", {"fullscreen": True}))
        self.session.close.assert_called_once_with(True)

    def test_interrupted_collection_releases_mutex_and_blocks_close(self):
        self.session.collect_property_income.side_effect = InterruptedError()
        self.assertFalse(self.run_action("CollectPropertyIncome", {}))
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
