import unittest
from itertools import count
from pathlib import Path
from unittest.mock import DEFAULT, Mock, call, patch

from maa.define import OCRResult, Rect

from silverpalace import core
from silverpalace.connection import ReconnectTimeout
from silverpalace.installation import CLIENT, Installation


class GameSessionTest(unittest.TestCase):
    def setUp(self):
        self.install = Installation(Path("test") / "Silver Palace" / CLIENT)
        self.context = Mock(spec=core.Context)
        self.context.tasker.stopping = False
        self.session = core.GameSession(self.install, self.context, Mock())
        self.collection_tasks = {
            "PropertyIncome": self.session.collect_property_income,
            "WarrantRewards": self.session.collect_warrant_rewards,
            "MailRewards": self.session.collect_mail_rewards,
            "CityRoamingRewards": self.session.collect_city_roaming_rewards,
        }
        self.launcher = Mock(spec=core.Window)
        self.game = Mock(spec=core.Window)
        self.game.client_size.return_value = (1920, 1080)
        self.launcher_screen = Mock(spec=core.Screen, window=self.launcher)
        self.screen = Mock(spec=core.Screen, window=self.game)
        self.screen.capture.return_value.shape = (720, 1280, 3)
        self.screen.in_world.return_value = True
        self.screen.find_start_button.return_value = None
        self.screen.read.return_value = []
        self.enterContext(patch.multiple(
            core, Screen=DEFAULT, Combat=DEFAULT, monotonic=DEFAULT, sleep=DEFAULT,
            find_window=DEFAULT, game_running=DEFAULT, start_launcher=DEFAULT, set_fullscreen=DEFAULT,
        ))
        core.Combat.return_value.read_original_mode.return_value = None
        core.monotonic.side_effect = count(step=0.25)
        core.game_running.return_value = True
        core.find_window.side_effect = self.find_window
        screens = {self.game: self.screen, self.launcher: self.launcher_screen}
        core.Screen.side_effect = lambda window, context, connection=None: screens[window]

    def find_window(self, install, launcher=False):
        if launcher:
            return self.launcher
        return self.game

    def test_cold_start_waits_for_both_buttons_and_leaves_game_running(self):
        def find_started_window(install, launcher=False):
            if launcher:
                return self.launcher if core.start_launcher.called else None
            return self.game if self.launcher_screen.click.called else None

        core.game_running.return_value = False
        core.find_window.side_effect = find_started_window
        self.launcher_screen.find_launch_button.side_effect = [core.CaptureError(), None, (1050, 570)]
        self.screen.in_world.side_effect = [False, True, True]
        self.screen.find_start_button.return_value = (640, 507)
        self.session.start()
        core.start_launcher.assert_called_once_with(self.install)
        self.launcher_screen.click.assert_called_once_with((1050, 570))
        self.screen.click.assert_called_once_with((640, 507))
        self.game.request_close.assert_not_called()
        core.set_fullscreen.assert_not_called()

    def test_game_started_during_launcher_recognition_is_not_launched_twice(self):
        def recognize_button():
            core.game_running.return_value = True
            return (1050, 570)

        core.game_running.return_value = False
        self.launcher_screen.find_launch_button.side_effect = recognize_button
        self.session.start()
        core.start_launcher.assert_not_called()
        self.launcher_screen.click.assert_not_called()

    def test_collect_reuses_connection_and_leaves_game_running(self):
        for name, collect in self.collection_tasks.items():
            with self.subTest(task=name), patch.object(core, name) as task:
                collect()
                navigator, report = task.call_args.args
                self.assertIs(navigator.screen, self.screen)
                self.assertEqual(navigator.wait, self.session.wait)
                self.assertIs(report, self.session.report)
                task.return_value.collect.assert_called_once_with()
        core.start_launcher.assert_not_called()
        self.game.request_close.assert_not_called()

    def test_collect_without_a_window_does_not_start_game(self):
        core.find_window.side_effect = None
        core.find_window.return_value = None
        for collect in self.collection_tasks.values():
            with self.subTest(task=collect.__name__), self.assertRaises(RuntimeError):
                collect()
        core.Screen.assert_not_called()
        core.start_launcher.assert_not_called()

    def test_training_failure_restores_original_mode_after_safe_return(self):
        options = core.TrainingOptions("实战锻炼", None, 1)
        with patch.object(core, "Training") as training:
            training.return_value.run.side_effect = RuntimeError("阶级列表变化")
            self.screen.read.return_value = []
            with self.assertRaises(core.RecoveredTaskFailure):
                self.session.run_training(options)
            training.return_value.combat.restore_pending.assert_called_once_with()
            self.screen.press_escape.assert_not_called()

    def test_stop_before_collection_prevents_connecting_to_game(self):
        self.context.tasker.stopping = True
        for collect in self.collection_tasks.values():
            with self.subTest(task=collect.__name__), self.assertRaises(InterruptedError):
                collect()
        core.find_window.assert_not_called()
        core.Screen.assert_not_called()

    def test_missing_launch_button_times_out_without_clicking(self):
        core.game_running.return_value = False
        self.launcher_screen.find_launch_button.return_value = None
        with self.assertRaises(TimeoutError):
            self.session.start()
        self.launcher_screen.click.assert_not_called()
        self.screen.click.assert_not_called()

    def test_running_process_without_window_times_out_without_relaunch(self):
        core.find_window.side_effect = None
        core.find_window.return_value = None
        with self.assertRaises(TimeoutError):
            self.session.start()
        core.start_launcher.assert_not_called()
        core.Screen.assert_not_called()

    def test_existing_game_requires_two_consecutive_world_frames(self):
        self.screen.in_world.side_effect = [True, False, True, True]
        self.session.start()
        core.start_launcher.assert_not_called()
        self.launcher_screen.click.assert_not_called()
        self.screen.click.assert_not_called()
        self.assertEqual(self.screen.in_world.call_count, 4)
        core.Combat.return_value.restore_pending.assert_called_once_with()

    def test_start_retries_foreground_even_if_game_is_already_in_world(self):
        self.game.focus_game.side_effect = [False, True]
        self.session.start()
        self.assertEqual(self.game.focus_game.call_count, 2)
        self.screen.click.assert_not_called()

    def test_start_exits_verified_interrupted_map_before_restoring_combat(self):
        core.Combat.return_value.read_original_mode.return_value = "经典模式"
        fields = [
            OCRResult(Rect(944, 29, 85, 23), 0.99, "纯化实验"),
            OCRResult(Rect(914, 174, 324, 19), 0.99, "所以，带上你的反应釜去战斗、去实验吧，你"),
            OCRResult(Rect(924, 506, 80, 15), 0.99, "可获得奖励："),
            OCRResult(Rect(1026, 604, 114, 18), 0.99, "消耗精力：30"),
            OCRResult(Rect(1052, 648, 64, 20), 0.99, "快速移动"),
        ]
        training = [
            OCRResult(Rect(70, 22, 48, 14), 0.99, "待办事项"),
            OCRResult(Rect(70, 41, 38, 22), 0.99, "历练"),
            OCRResult(Rect(197, 203, 52, 17), 0.99, "培养目标"),
            OCRResult(Rect(202, 271, 52, 17), 0.99, "日常筹备"),
            OCRResult(Rect(201, 337, 52, 17), 0.99, "潜质探索"),
        ]
        for pages in ([fields], [fields, training], [training]):
            with self.subTest(page_count=len(pages)):
                self.screen.press_escape.reset_mock()
                restore = core.Combat.return_value.restore_pending
                restore.reset_mock()
                self.screen.read.side_effect = lambda *_: [*pages, []][self.screen.press_escape.call_count]
                self.screen.in_world.side_effect = lambda *_: self.screen.press_escape.call_count == len(pages)
                self.session.start()
                self.assertEqual(self.screen.press_escape.call_count, len(pages))
                self.screen.click.assert_not_called()
                restore.assert_called_once_with()

    def test_start_never_closes_the_map_without_a_recovery_record(self):
        self.screen.in_world.side_effect = [False, True, True]
        with patch.object(core.TrainingRoute, "leave_interrupted_map") as leave:
            self.session.start()
            leave.assert_not_called()
        self.screen.press_escape.assert_not_called()

    def test_capture_error_resets_world_confirmation_after_reconnecting(self):
        image = self.screen.capture.return_value
        self.screen.capture.side_effect = [image, image, core.CaptureError(), image, image, image]
        self.session.start()
        self.assertEqual(self.screen.in_world.call_count, 3)
        self.screen.click.assert_not_called()

    def test_mismatched_screenshot_prohibits_title_click(self):
        self.screen.capture.return_value.shape = (720, 1720, 3)
        with self.assertRaises(RuntimeError):
            self.session.start()
        self.screen.click.assert_not_called()

    def test_stop_before_start_prevents_control(self):
        self.context.tasker.stopping = True
        with self.assertRaises(InterruptedError):
            self.session.start()
        core.find_window.assert_not_called()
        core.start_launcher.assert_not_called()
        core.set_fullscreen.assert_not_called()

    def test_game_reverting_to_fullscreen_after_title_click_is_resized_again(self):
        def change_size_after_click(point):
            self.game.client_size.return_value = (3440, 1440)

        def restore_size():
            self.game.client_size.return_value = (1920, 1080)

        self.screen.in_world.side_effect = [False, True, True]
        self.screen.find_start_button.return_value = (640, 507)
        self.screen.click.side_effect = change_size_after_click
        self.game.resize_game.side_effect = restore_size
        self.session.start()
        self.game.resize_game.assert_called_once()
        self.assertEqual(self.screen.in_world.call_count, 3)

    def test_stuck_title_limits_clicks(self):
        self.screen.in_world.return_value = False
        self.screen.find_start_button.return_value = (640, 507)
        with self.assertRaises(RuntimeError):
            self.session.start()
        self.assertEqual(self.screen.click.call_args_list, [call((640, 507)), call(core.WAKE_POINT), call((640, 507))])
        self.game.reactivate.assert_called_once()
        self.game.request_close.assert_not_called()
        core.set_fullscreen.assert_not_called()

    def test_title_retry_handles_controller_to_mouse_transition_and_stops_in_world(self):
        self.screen.in_world.side_effect = [False, False, True, True]
        self.screen.find_start_button.side_effect = [(640, 556)] + [(640, 506)] * 4
        self.session.start()
        self.assertEqual(self.screen.click.call_args_list, [call((640, 506)), call(core.WAKE_POINT)])
        core.Combat.return_value.restore_pending.assert_called_once_with()

    def test_retry_rechecks_update_dialog_after_activation(self):
        self.screen.find_start_button.return_value = (640, 506)
        notice = [OCRResult(Rect(500, 310, 280, 25), 0.96, "请重新启动游戏")]
        for frames in ([notice], [[], notice]):
            self.screen.read.side_effect = frames
            self.assertFalse(self.session.click_start(self.screen, (640, 506), 1))
        self.game.reactivate.assert_called_once()
        self.screen.click.assert_not_called()

    def test_wake_then_normal_start_then_world(self):
        self.screen.in_world.side_effect = lambda image: self.screen.click.call_count >= 2
        self.screen.find_start_button.side_effect = lambda image: (640, 506) if self.screen.click.called else None
        self.screen.read.return_value = [
            OCRResult(Rect(501, 281, 264, 98), 0.76, "白银之城"),
            *(OCRResult(Rect(1221, y, 31, 19), 0.99, name)
              for name, y in (("公告", 170), ("设置", 236), ("登出", 303), ("修复", 373), ("退出", 653))),
        ]
        self.session.start()
        self.game.hover_game_point.assert_called_once_with((640, 506))
        self.assertEqual([c.args[0] for c in self.screen.click.call_args_list], [(640, 425), (640, 506)])
        core.Combat.return_value.restore_pending.assert_called_once_with()

    def test_update_covers_start_button_after_hover(self):
        self.screen.in_world.side_effect = [False, True, True]
        self.screen.find_start_button.return_value = (640, 506)
        self.screen.read.return_value = [OCRResult(Rect(500, 310, 280, 25), 0.96, "请重新启动游戏")]
        self.session.start()
        self.screen.click.assert_not_called()

    def test_title_disappearing_after_hover_prevents_click(self):
        self.screen.in_world.side_effect = [False, True, True]
        self.screen.find_start_button.side_effect = [(640, 506), None]
        self.session.start()
        self.game.hover_game_point.assert_called_once_with((640, 506))
        self.screen.click.assert_not_called()

    def test_covered_title_prevents_click(self):
        self.screen.in_world.side_effect = [False, True, True]
        self.screen.find_start_button.return_value = (640, 506)
        self.game.hover_game_point.return_value = False
        self.session.start()
        self.screen.click.assert_not_called()

    def test_title_covered_after_hover_blocks_click_at_reconfirmed_point(self):
        self.screen.in_world.side_effect = [False, True, True]
        self.screen.find_start_button.side_effect = [(640, 506), (640, 507)]
        self.game.get_visible_game_point.return_value = None
        self.session.start()
        self.game.hover_game_point.assert_called_once_with((640, 506))
        self.game.get_visible_game_point.assert_called_once_with((640, 507))
        self.screen.click.assert_not_called()

    def test_unrecognized_screen_times_out_without_input(self):
        self.screen.in_world.return_value = False
        with self.assertRaises(TimeoutError):
            self.session.start()
        self.screen.click.assert_not_called()

    def test_stop_during_recognition_prevents_click(self):
        def cancel_during_recognition(image):
            self.context.tasker.stopping = True
            return (640, 507)

        self.screen.in_world.return_value = False
        self.screen.find_start_button.side_effect = cancel_during_recognition
        with self.assertRaises(InterruptedError):
            self.session.start()
        self.screen.click.assert_not_called()
        self.game.request_close.assert_not_called()
        core.set_fullscreen.assert_not_called()

    def simulate_exit(self):
        core.set_fullscreen.assert_not_called()
        core.game_running.return_value = False

    def test_close_alone_sets_fullscreen_after_exit(self):
        self.game.request_close.side_effect = self.simulate_exit
        self.session.close(fullscreen=True)
        self.screen.capture.assert_called_once_with()
        self.game.resize_game.assert_not_called()
        core.start_launcher.assert_not_called()
        self.game.request_close.assert_called_once()
        core.set_fullscreen.assert_called_once_with(self.install.settings)

    def test_close_does_not_exit_or_change_settings_during_reconnect_timeout(self):
        self.screen.capture.side_effect = ReconnectTimeout()
        with self.assertRaises(ReconnectTimeout):
            self.session.close(fullscreen=True)
        self.game.request_close.assert_not_called()
        core.set_fullscreen.assert_not_called()

    def test_close_preserves_settings_when_fullscreen_is_disabled(self):
        self.game.request_close.side_effect = self.simulate_exit
        self.session.close(fullscreen=False)
        self.game.request_close.assert_called_once()
        core.set_fullscreen.assert_not_called()

    def test_close_after_manual_exit_can_set_fullscreen(self):
        core.game_running.return_value = False
        self.session.close(fullscreen=True)
        self.game.request_close.assert_not_called()
        core.set_fullscreen.assert_called_once_with(self.install.settings)

    def test_exit_timeout_does_not_change_settings(self):
        with self.assertRaises(TimeoutError):
            self.session.close(fullscreen=True)
        self.game.request_close.assert_called_once()
        core.set_fullscreen.assert_not_called()

    def test_transient_process_query_failure_during_exit_requires_a_confirmed_exit(self):
        core.game_running.side_effect = [True, core.ProcessQueryError(), True, False, False]
        self.session.close(fullscreen=True)
        self.game.request_close.assert_called_once()
        self.assertEqual(core.game_running.call_count, 5)
        core.set_fullscreen.assert_called_once_with(self.install.settings)

    def test_unverifiable_exit_never_updates_settings(self):
        def lose_process_access():
            core.game_running.side_effect = core.ProcessQueryError()

        self.game.request_close.side_effect = lose_process_access
        with self.assertRaises(TimeoutError):
            self.session.close(fullscreen=True)
        core.set_fullscreen.assert_not_called()

    def test_relaunch_after_exit_prevents_fullscreen_write(self):
        core.game_running.side_effect = [True, False, True]
        with self.assertRaises(RuntimeError):
            self.session.close(fullscreen=True)
        core.set_fullscreen.assert_not_called()

    def test_stop_during_exit_wait_prevents_fullscreen_write(self):
        def stop_waiting(seconds):
            self.context.tasker.stopping = True

        core.sleep.side_effect = stop_waiting
        with self.assertRaises(InterruptedError):
            self.session.close(fullscreen=True)
        self.game.request_close.assert_called_once()
        core.set_fullscreen.assert_not_called()
