import unittest
from unittest.mock import Mock

import numpy as np
from maa.define import OCRResult, Rect

from silverpalace.mail import MailRewards


def word(text, x, y, width):
    return OCRResult(Rect(x, y, width, 22), 0.99, text)


def mail_frame(brightness):
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[645:663, 69:133] = 217
    image[645:663:2, 221:284:3] = brightness
    return image


class MailRewardsTest(unittest.TestCase):
    def setUp(self):
        self.nav = Mock()
        self.task = MailRewards(self.nav, Mock())
        self.title = [word("邮件", 70, 33, 38)]
        self.count = [word("邮件数：14/1000", 1015, 30, 123)]
        self.controls = [word("删除已读", 68, 643, 67), word("领取全部", 221, 643, 63)]
        self.nav.screen.read.side_effect = self.read_mail
        self.disabled = mail_frame(117)
        self.enabled = mail_frame(217)

    def read_mail(self, image, region):
        if region[1] > 600:
            return self.controls
        return self.title if region[0] < 200 else self.count

    def test_envelope_requires_both_icon_and_menu(self):
        frame = np.zeros_like(self.disabled)
        self.nav.find_menu_entry.return_value = (977, 303)
        self.assertIsNone(self.task.find_tile(frame))
        frame[208:227, 930:958] = (120, 190, 240)
        self.assertEqual(self.task.find_tile(frame), (944, 217))
        self.nav.find_menu_entry.return_value = None
        self.assertIsNone(self.task.find_tile(frame))

    def test_requires_ordinary_mail_and_the_mail_counter(self):
        self.count = []
        self.assertIsNone(self.task.read_claim(self.enabled))
        self.count = [word("邮件数: 0/1000", 1015, 30, 123)]
        self.assertIs(self.task.read_claim(self.enabled), False)
        self.title = [word("雀鸟邮件", 70, 33, 60)]
        self.assertIsNone(self.task.read_claim(self.enabled))

    def test_never_clicks_delete_or_unconfirmed_controls(self):
        self.assertIsNone(self.task.read_claim(mail_frame(150)))
        for controls in ([self.controls[0]], [self.controls[1]], [self.controls[0], word("领取全部", 68, 643, 67)]):
            with self.subTest(controls=controls):
                self.nav.screen.read.side_effect = [self.title, self.count, controls]
                self.assertIsNone(self.task.read_claim(self.enabled))

    def test_disabled_claim_returns_to_world_without_clicking(self):
        self.nav.capture.return_value = self.disabled
        self.nav.wait_for.side_effect = lambda read, error: read(self.disabled)
        self.task.collect()
        self.nav.open_menu_page.assert_not_called()
        self.nav.click_verified.assert_not_called()
        self.nav.return_to_world.assert_called_once_with(self.task.has_title)

    def test_claim_verifies_control_and_waits_for_disabled_state(self):
        self.nav.capture.return_value = self.enabled
        self.nav.screen.find_reward_notice.return_value = (640, 660)
        frames = iter([self.enabled, self.enabled, self.disabled])
        self.nav.wait_for.side_effect = lambda read, error: read(next(frames))
        self.task.collect()
        point, verify = self.nav.click_verified.call_args.args
        self.assertEqual(point, (252, 654))
        self.assertTrue(verify(self.enabled))
        self.assertFalse(verify(self.disabled))
        self.nav.click_verified.assert_called_once()
        self.nav.dismiss_reward_notice.assert_called_once_with((640, 660))
        self.assertEqual(self.nav.wait_for.call_count, 3)
        self.nav.return_to_world.assert_called_once_with(self.task.has_title)

    def test_unexpected_or_selectable_reward_never_gets_confirmed(self):
        self.nav.capture.return_value = self.enabled
        self.nav.wait_for.side_effect = [(252, 654), RuntimeError("奖励需要手动选择")]
        with self.assertRaisesRegex(RuntimeError, "手动选择"):
            self.task.collect()
        self.nav.click_verified.assert_called_once()
        self.nav.dismiss_reward_notice.assert_not_called()
        self.nav.return_to_world.assert_not_called()
