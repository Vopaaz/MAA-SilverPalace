import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from silverpalace.display import set_fullscreen


SECTION = "[/Script/Engine.GameUserSettings]\r\n"


class DisplaySettingsTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.settings = Path(directory.name) / "GameUserSettings.ini"

    def test_fullscreen_changes_only_mode_in_engine_section(self):
        prefix = "\ufeff" + SECTION + "WindowPosX=36\r\nResolutionSizeX=1920\r\n"
        suffix = "[Other]\r\nFullscreenMode=2"
        previous = "  FullscreenMode = 2 ; 备注\r\nlastConfirmedFullscreenMode=2\r\nPreferredFullscreenMode=0\r\n"
        target = "  FullscreenMode = 1 ; 备注\r\nlastConfirmedFullscreenMode=1\r\nPreferredFullscreenMode=1\r\n"
        self.settings.write_bytes((prefix + previous + suffix).encode())
        set_fullscreen(self.settings)
        self.assertEqual(self.settings.read_bytes(), (prefix + target + suffix).encode())

    def test_adds_missing_keys_only_once_and_preserves_lf(self):
        header = SECTION.replace("\r\n", "\n")
        self.settings.write_bytes((header + "FullscreenMode=1").encode())
        set_fullscreen(self.settings)
        with patch.object(Path, "replace", side_effect=AssertionError):
            set_fullscreen(self.settings)
        expected = header + "LastConfirmedFullscreenMode=1\nPreferredFullscreenMode=1\nFullscreenMode=1"
        self.assertEqual(self.settings.read_bytes(), expected.encode())

    def test_rejects_ambiguous_or_invalid_settings_before_writing(self):
        invalid = (
            "[Other]\n",
            SECTION * 2,
            SECTION + "FullscreenMode=1\nfullscreenmode=2",
            SECTION + "FullscreenMode=3",
            SECTION + "LastConfirmedFullscreenMode:",
            SECTION + "PreferredFullscreenMode=\0",
        )
        for contents in invalid:
            with self.subTest(contents=contents):
                self.settings.write_bytes(contents.encode())
                with self.assertRaises(ValueError):
                    set_fullscreen(self.settings)
                self.assertEqual(self.settings.read_bytes(), contents.encode())

    def test_failed_replace_leaves_only_original_file(self):
        original = (SECTION + "FullscreenMode=2").encode()
        self.settings.write_bytes(original)
        with patch.object(Path, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                set_fullscreen(self.settings)
        self.assertEqual(self.settings.read_bytes(), original)
        self.assertEqual(list(self.settings.parent.iterdir()), [self.settings])
