import unittest
from contextvars import ContextVar
from unittest.mock import Mock, patch

import numpy as np
from maa.context import Context
from maa.define import OCRResult, Rect

from silverpalace.connection import ConnectionMonitor, ReconnectTimeout, monotonic
from silverpalace.navigation import GameNavigator, RecoveredTaskFailure, UnrecoveredTaskFailure
from silverpalace.vision import Screen
from silverpalace.warrant import WarrantRewards, WarrantTab
from silverpalace.windows import TARGET_SIZE, Window


def notice(text="网络重新连接中…", score=0.94):
    return OCRResult(Rect(574, 416, 128, 21), score, text)


class ReconnectionTest(unittest.TestCase):
    def setUp(self):
        self.elapsed = 0
        clock = self.enterContext(patch("silverpalace.connection.time"))
        clock.monotonic.side_effect = lambda: self.elapsed
        self.enterContext(patch("silverpalace.connection._paused_seconds", ContextVar("elapsed", default=0.0)))
        self.clear = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.overlay = self.clear.copy()
        self.overlay[420:435, 575:705:4] = 255
        window = Mock(spec=Window, handle=123)
        window.client_size.return_value = TARGET_SIZE
        context = Mock(spec=Context)
        self.controller = context.tasker.controller
        self.controller.info = {"hwnd": 123}
        self.report = Mock()
        self.connection = ConnectionMonitor(self.wait, self.report)
        self.screen = Screen(window, context, self.connection)
        self.screen.capture_frame = Mock(return_value=self.overlay)
        self.screen.read = Mock(return_value=[notice()])
        self.nav = GameNavigator(self.screen, self.wait)

    def wait(self, seconds):
        self.elapsed += seconds

    def test_only_the_reconnection_notice_in_the_expected_region_triggers_waiting(self):
        self.assertFalse(self.screen.is_reconnecting(self.clear))
        self.screen.read.assert_not_called()
        for caption in ("网络重新连接中…", "络重新连接中...", "网络重新连接中", "重新连接中"):
            self.screen.read.return_value = [notice(caption)]
            self.assertTrue(self.screen.is_reconnecting(self.overlay))
        self.screen.read.assert_called_with(self.overlay, (570, 415, 140, 25), line=True)
        for other in (notice("网络异常"), notice("请确认重新连接"), notice("重新连接中", 0.3)):
            self.screen.read.return_value = [other]
            self.assertFalse(self.screen.is_reconnecting(self.overlay))

    def test_reconnect_does_not_consume_task_timeout_or_release_a_single_clear_frame(self):
        fresh = self.clear.copy()
        self.screen.capture_frame.side_effect = [self.overlay] * 22 + [self.clear, self.overlay, self.clear, fresh, self.clear]
        recognize = Mock(side_effect=[None, "done"])
        result = self.nav.wait_for(recognize, "页面超时", timeout=1)
        self.assertEqual(result, "done")
        self.assertIs(recognize.call_args_list[0].args[0], fresh)
        self.assertEqual(self.screen.reconnections, 1)
        self.assertGreater(self.elapsed, 22)
        self.assertAlmostEqual(monotonic(), 0.4)

    def test_distinct_reconnections_each_get_a_full_minute(self):
        self.screen.capture_frame.side_effect = ([self.overlay] * 45 + [self.clear, self.clear]) * 2
        self.nav.capture()
        self.nav.capture()
        self.assertEqual(self.screen.reconnections, 2)
        self.assertGreater(self.elapsed, 90)
        self.assertAlmostEqual(monotonic(), 0)

    def test_persistent_reconnect_fails_once_after_sixty_seconds_without_ui_recovery(self):
        with self.assertRaisesRegex(ReconnectTimeout, "60 秒"):
            self.nav.run_with_recovery(self.nav.capture, Mock(), self.report, retry_collection=True)
        self.assertEqual(self.elapsed, 60)
        self.assertEqual(self.screen.reconnections, 0)
        self.controller.post_click.assert_not_called()
        self.controller.post_click_key.assert_not_called()

    def test_reconnect_is_cancellable(self):
        self.connection.wait = Mock(side_effect=InterruptedError())
        with self.assertRaises(InterruptedError):
            self.nav.capture()
        self.screen.capture_frame.assert_called_once()
        self.assertEqual(self.screen.reconnections, 0)

    def test_warrant_switch_rechecks_world_after_disconnect_and_never_clicks_the_old_tab(self):
        task = WarrantRewards(self.nav, self.report)
        self.screen.capture_frame.side_effect = [self.clear, self.overlay, self.overlay] + [self.clear] * 5
        self.screen.in_world = Mock(return_value=True)
        task.read_tab = Mock(side_effect=[WarrantTab.RECORD, None])
        task.collect = Mock(side_effect=[None])

        def run():
            if not self.screen.reconnections:
                task.switch_to(WarrantTab.CHRONICLES)
            else:
                task.collect()

        self.nav.run_with_recovery(run, task.has_title, self.report, retry_collection=True)
        self.assertEqual(self.screen.reconnections, 1)
        task.collect.assert_called_once()
        self.controller.post_click.assert_not_called()
        self.controller.post_click_key.assert_not_called()

    def test_retry_is_limited_to_one_collection_and_never_restarts_combat(self):
        def fail():
            self.connection.recoveries += 1
            raise RuntimeError("页面已改变")

        for collection, expected in ((True, 2), (False, 1)):
            run = Mock(side_effect=fail)
            with patch.object(self.nav, "recover_world"), self.assertRaises(RecoveredTaskFailure):
                self.nav.run_with_recovery(run, Mock(), self.report, retry_collection=collection)
            self.assertEqual(run.call_count, expected)

    def test_manual_reward_selection_after_reconnect_blocks_retry(self):
        self.screen.capture_frame.side_effect = [self.overlay, self.clear, self.clear, self.clear]
        self.screen.read.side_effect = [[notice()], [notice("请选择一种奖励")]]

        def fail():
            self.nav.capture()
            raise RuntimeError("页面已改变")

        run = Mock(side_effect=fail)
        with self.assertRaisesRegex(UnrecoveredTaskFailure, "手动选择"):
            self.nav.run_with_recovery(run, Mock(), self.report, retry_collection=True)
        run.assert_called_once()
        self.controller.post_click.assert_not_called()
        self.controller.post_click_key.assert_not_called()
