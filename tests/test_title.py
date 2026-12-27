import unittest
from unittest.mock import Mock

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.title import TitleWake, has_title_notice, is_idle_title
from silverpalace.vision import CaptureError, Screen
from silverpalace.windows import Window


def idle_fields():
    return [
        OCRResult(Rect(501, 281, 264, 98), 0.76, "门银之城"),
        OCRResult(Rect(1222, 173, 30, 16), 0.99, "公告"),
        OCRResult(Rect(1224, 239, 28, 15), 0.99, "设置"),
        OCRResult(Rect(1222, 305, 30, 16), 0.99, "登出"),
        OCRResult(Rect(1220, 369, 34, 21), 0.99, "修复"),
        OCRResult(Rect(1219, 654, 35, 19), 0.99, "退出"),
        OCRResult(Rect(1217, 72, 31, 10), 0.93, "适龄提示"),
        OCRResult(Rect(438, 670, 403, 15), 0.99, "出版单位：上海双盟网络科技有限公司"),
    ]


class TitleWakeTest(unittest.TestCase):
    def setUp(self):
        self.wake = TitleWake(Mock(), Mock())
        self.screen = Mock(spec=Screen, window=Mock(spec=Window))
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.screen.capture.return_value = self.image
        self.screen.window.client_size.return_value = (1920, 1080)
        self.screen.in_world.return_value = False
        self.screen.find_start_button.return_value = None
        self.screen.read.return_value = idle_fields()

    def observe(self, *times):
        for now in times:
            self.wake.observe(self.screen, self.image, now)

    def test_title_requires_logo_and_positioned_controls(self):
        fields = idle_fields()
        self.assertTrue(is_idle_title(fields))
        for index in range(6):
            self.assertFalse(is_idle_title(fields[:index] + fields[index + 1:]))
        self.assertFalse(is_idle_title([*fields[:5], OCRResult(Rect(450, 450, 40, 20), 0.99, "退出")]))

    def test_gamepad_footer_does_not_block_login_or_hide_an_actual_notice(self):
        footer = OCRResult(Rect(1185, 689, 59, 24), 0.83, "A 确认")
        fields = [*idle_fields(), footer, OCRResult(Rect(489, 495, 305, 22), 0.99, "APRESSTO START")]
        self.assertFalse(has_title_notice(fields))
        self.assertFalse(is_idle_title(fields))
        for text in ("确认", "A 确认", "下载更新", "请重新启动游戏", "取消"):
            with self.subTest(text=text):
                dialog = OCRResult(Rect(611, 423, 59, 24), 0.99, text)
                self.assertTrue(has_title_notice([*fields, dialog]))
        self.assertTrue(has_title_notice([OCRResult(footer.box, 0.98, "确认")]))

    def test_idle_title_clicks_once_after_eight_seconds_without_moving_first(self):
        self.observe(0, 7.9)
        self.screen.click.assert_not_called()
        self.observe(8)
        self.screen.click.assert_called_once_with((640, 425))
        self.observe(11, 12, 120)
        self.screen.window.hover_game_point.assert_not_called()
        self.screen.click.assert_called_once_with((640, 425))

    def test_enlarged_controller_footer_requires_matching_layout(self):
        footer = OCRResult(Rect(1184, 684, 46, 24), 0.99, "确认")
        controls = [OCRResult(Rect(1204, 320, 40, 21), 0.99, "设置"), footer]
        self.assertFalse(has_title_notice(controls))
        self.assertTrue(has_title_notice([*idle_fields(), footer]))
        for text in ("确认", "正在下载更新", "请重新启动游戏"):
            self.assertTrue(has_title_notice([*controls, OCRResult(Rect(615, 380, 46, 24), 0.99, text)]))

    def test_updates_and_unknown_dialogs_prevent_all_input(self):
        for text, y in (("正在下载更新", 685), ("请重新启动游戏", 325), ("55.2％", 672),
                        ("重启", 662), ("2.0 MB/s", 681), ("未读公告", 430), ("CLICK TO START", 500)):
            with self.subTest(text=text):
                self.screen.read.return_value = [*idle_fields(), OCRResult(Rect(560, y, 150, 21), 0.91, text)]
                self.observe(0, 9, 12)
                self.screen.window.hover_game_point.assert_not_called()
                self.screen.click.assert_not_called()

    def test_intervening_unknown_frame_resets_idle_time(self):
        self.observe(0, 7)
        self.screen.read.return_value = []
        self.observe(8)
        self.screen.read.return_value = idle_fields()
        self.observe(11, 13, 18.9)
        self.screen.click.assert_not_called()
        self.observe(19)
        self.screen.click.assert_called_once_with((640, 425))

    def test_last_capture_prevents_click_on_changed_screen(self):
        self.observe(0)
        restart = OCRResult(Rect(525, 370, 160, 21), 0.97, "请重新启动游戏")
        self.screen.read.side_effect = [idle_fields(), [*idle_fields(), restart]]
        self.observe(8)
        self.screen.click.assert_not_called()

    def test_capture_error_and_obstruction_prevent_click(self):
        self.screen.capture.side_effect = CaptureError()
        self.observe(0, 8, 11)
        self.screen.capture.side_effect = None
        self.screen.window.get_visible_game_point.return_value = None
        self.observe(15, 23, 26)
        self.screen.click.assert_not_called()

    def test_start_or_world_on_recheck_prevents_fallback_click(self):
        self.screen.find_start_button.return_value = (640, 507)
        self.observe(0, 8, 11)
        self.screen.find_start_button.return_value = None
        self.screen.in_world.return_value = True
        self.observe(15, 23, 26)
        self.screen.click.assert_not_called()
