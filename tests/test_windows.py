import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import ANY, call, patch

import pywintypes
import win32con
import winerror

from silverpalace import windows
from silverpalace.installation import CLIENT, LAUNCHER, SHIPPING, Installation, detect_installation


class TemporaryInstallationTestCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve() / "白银之城"
        self.client = self.root / "Silver Palace" / CLIENT
        self.executable = self.client.parent / "SilverPalace" / "Binaries" / "Win64" / SHIPPING
        self.launcher = self.root / "Launcher.exe"
        self.versioned_launcher = self.root / "1.2.8.2416" / LAUNCHER
        for path in self.client, self.executable, self.launcher, self.versioned_launcher:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()


class InstallationTest(TemporaryInstallationTestCase):
    def test_client_and_launcher_identify_same_installation(self):
        install = Installation.from_path(self.launcher)
        self.assertEqual(install, Installation.from_path(self.client))
        self.assertEqual(install.executable, self.executable)
        self.assertEqual(install.launcher, self.launcher)
        expected_settings = self.client.parent / "SilverPalace/Saved/Config/WindowsClient/GameUserSettings.ini"
        self.assertEqual(install.settings, expected_settings)

    def test_reject_unrelated_file_even_beside_client(self):
        other = self.client.with_name("Other.exe")
        other.touch()
        with self.assertRaises(ValueError):
            Installation.from_path(other)

    def test_each_required_file_must_exist(self):
        for missing in self.client, self.executable, self.launcher, self.versioned_launcher:
            with self.subTest(missing=missing):
                missing.unlink()
                with self.assertRaises(ValueError):
                    Installation.from_path(self.client)
                missing.touch()

    def test_reject_non_version_directories_and_directory_named_like_launcher(self):
        self.versioned_launcher.unlink()
        self.versioned_launcher.mkdir()
        for name in "backup", "1.2.3", "1.2.3.beta", "1-2-3-4", "1.2.3.4.bak":
            lookalike = self.root / name / LAUNCHER
            lookalike.parent.mkdir()
            lookalike.touch()
        with self.assertRaises(ValueError):
            Installation.from_path(self.client)

    def test_stale_user_shortcut_falls_back_to_system_shortcut(self):
        locations = {"APPDATA": str(self.root / "user"), "PROGRAMDATA": str(self.root / "system")}
        self.enterContext(patch.dict(os.environ, locations))
        for directory in locations.values():
            shortcut = Path(directory) / "Microsoft/Windows/Start Menu/Programs/SilverPalaceLauncherCN/白银之城.lnk"
            shortcut.parent.mkdir(parents=True)
            shortcut.touch()
        shell = self.enterContext(patch("win32com.client.Dispatch")).return_value
        shell.CreateShortcut.side_effect = [OSError(), shell.CreateShortcut.return_value]
        shell.CreateShortcut.return_value.TargetPath = str(self.launcher)
        self.assertEqual(detect_installation(), Installation(self.client))


class WindowsTest(TemporaryInstallationTestCase):
    def setUp(self):
        super().setUp()
        self.install = Installation(self.client)
        self.game = windows.Window(10, 20, self.executable)
        self.gui = self.enterContext(patch.object(windows, "win32gui"))
        self.api = self.enterContext(patch.object(windows, "win32api"))
        self.process = self.enterContext(patch.object(windows, "win32process"))
        self.session = self.enterContext(patch.object(windows, "win32ts"))
        self.user32 = self.enterContext(patch.object(windows.ctypes, "windll")).user32
        self.process_path = self.enterContext(patch.object(windows, "get_process_path"))
        self.process.GetWindowThreadProcessId.return_value = (1, self.game.pid)
        self.process_path.return_value = self.game.path
        self.gui.IsWindow.return_value = True
        self.gui.IsIconic.return_value = False

    def create_lookalike(self, path):
        lookalike = self.root / "other" / path.relative_to(self.root)
        lookalike.parent.mkdir(parents=True, exist_ok=True)
        lookalike.touch()
        return lookalike

    def test_game_running_requires_installed_path_for_both_executables(self):
        for path in self.install.client, self.install.executable:
            with self.subTest(path=path):
                self.session.WTSEnumerateProcesses.return_value = [(1, 20, path.name.upper(), None)]
                self.process_path.return_value = self.create_lookalike(path)
                self.assertFalse(windows.game_running(self.install))
                self.process_path.return_value = path
                self.assertTrue(windows.game_running(self.install))

    def test_running_installation_resolves_both_processes_to_the_same_game(self):
        for paths in ({self.client}, {self.executable}, {self.client, self.executable}, set()):
            with self.subTest(paths=paths), patch.object(windows, "list_game_process_paths", return_value=paths):
                self.assertEqual(windows.find_running_installation(), self.install if paths else None)

    def test_running_installation_rejects_multiple_games(self):
        other_client = self.create_lookalike(self.client)
        for path in (self.executable, self.launcher, self.versioned_launcher):
            self.create_lookalike(path)
        with patch.object(windows, "list_game_process_paths", return_value={self.executable, other_client}):
            with self.assertRaises(RuntimeError):
                windows.find_running_installation()

    def test_focus_waits_for_game_to_process_activation_before_checking_foreground(self):
        self.gui.GetForegroundWindow.side_effect = lambda: 10 if self.gui.SendMessageTimeout.called else 90
        self.assertTrue(self.game.focus_game())
        self.gui.assert_has_calls([
            call.SetWindowPos(10, win32con.HWND_TOP, 0, 0, 0, 0, ANY),
            call.SetForegroundWindow(10),
            call.SendMessageTimeout(10, win32con.WM_NULL, 0, 0, win32con.SMTO_ABORTIFHUNG, ANY),
        ])

    def test_game_dialog_keeps_focus_and_blocks_hover(self):
        self.gui.GetForegroundWindow.return_value = 90
        self.gui.GetAncestor.return_value = self.game.handle
        self.assertFalse(self.game.hover_game_point((640, 506)))
        self.gui.SetWindowPos.assert_not_called()
        self.gui.SetForegroundWindow.assert_not_called()
        self.api.SetCursorPos.assert_not_called()

    def test_reactivate_restores_only_the_verified_game_window(self):
        self.gui.GetForegroundWindow.return_value = self.game.handle
        self.gui.IsIconic.return_value = False
        self.assertTrue(self.game.reactivate())
        self.assertEqual(self.gui.ShowWindow.call_args_list, [
            call(self.game.handle, win32con.SW_MINIMIZE), call(self.game.handle, win32con.SW_RESTORE)
        ])
        self.gui.SetForegroundWindow.assert_not_called()
        self.api.SetCursorPos.assert_not_called()

    def test_denied_activation_or_unresponsive_game_blocks_hover(self):
        self.gui.GetForegroundWindow.return_value = 90
        for operation, code in (
            ("SetForegroundWindow", winerror.ERROR_ACCESS_DENIED),
            ("SendMessageTimeout", winerror.ERROR_TIMEOUT),
        ):
            error = pywintypes.error(code, operation, "")
            with self.subTest(operation=operation), patch.object(self.gui, operation, side_effect=error) as failed:
                self.assertFalse(self.game.hover_game_point((640, 506)))
                failed.assert_called_once()
        self.api.SetCursorPos.assert_not_called()

    def test_hover_at_title_uses_client_coordinates_and_rechecks_foreground(self):
        self.gui.GetClientRect.return_value = (0, 0, 1920, 1080)
        self.gui.GetForegroundWindow.side_effect = [90, 10, 10]
        self.gui.ClientToScreen.return_value = (1720, 939)
        self.gui.WindowFromPoint.return_value = 10
        self.assertTrue(self.game.hover_game_point((640, 506)))
        self.gui.SetForegroundWindow.assert_called_once_with(10)
        self.gui.ClientToScreen.assert_called_once_with(10, (960, 759))
        self.api.SetCursorPos.assert_called_once_with((1720, 939))

    def test_never_hover_over_another_window(self):
        self.gui.GetClientRect.return_value = (0, 0, 1920, 1080)
        for foreground, under_pointer in ((10, 20), (20, 10)):
            self.gui.GetForegroundWindow.return_value = foreground
            self.gui.WindowFromPoint.return_value = under_pointer
            self.assertFalse(self.game.hover_game_point((640, 506)))
        self.api.SetCursorPos.assert_not_called()

    def test_vanished_process_is_ignored_but_access_denied_stops_launch(self):
        self.session.WTSEnumerateProcesses.return_value = [(1, 20, SHIPPING, None)]
        self.process_path.side_effect = pywintypes.error(winerror.ERROR_INVALID_PARAMETER, "OpenProcess", "")
        self.assertFalse(windows.game_running(self.install))
        self.process_path.side_effect = pywintypes.error(winerror.ERROR_ACCESS_DENIED, "OpenProcess", "")
        with self.assertRaises(RuntimeError):
            windows.game_running(self.install)

    def simulate_window(self, title, kind, path, visible=True):
        self.gui.EnumWindows.side_effect = lambda visit, data: visit(10, data)
        self.gui.IsWindowVisible.return_value = visible
        self.gui.GetWindowText.return_value = title
        self.gui.GetClassName.return_value = kind
        self.process_path.return_value = path

    def test_find_window_requires_visible_matching_title_class_and_executable(self):
        for launcher, title, kind, path in (
            (False, "SilverPalace  ", "UnrealWindow", self.install.executable),
            (True, "白银之城", "Qt6QWindowIcon", self.versioned_launcher),
        ):
            with self.subTest(launcher=launcher):
                self.simulate_window(title, kind, path)
                self.assertEqual(windows.find_window(self.install, launcher=launcher), windows.Window(10, 20, path))
            for mismatch in (
                (title, kind, path, False),
                (title + "Editor", kind, path),
                (title, "OtherWindow", path),
                (title, kind, self.create_lookalike(path)),
                (title, kind, path.with_name("Other.exe")),
            ):
                with self.subTest(mismatch=mismatch):
                    self.simulate_window(*mismatch)
                    self.assertIsNone(windows.find_window(self.install, launcher=launcher))

    def test_multiple_matching_windows_are_ambiguous(self):
        self.simulate_window("SilverPalace", "UnrealWindow", self.game.path)
        self.gui.EnumWindows.side_effect = lambda visit, data: (visit(10, data), visit(11, data))
        with self.assertRaises(RuntimeError):
            windows.find_window(self.install)

    def test_ignore_same_launcher_filename_in_non_version_directory(self):
        impostor = self.root / "backup" / LAUNCHER
        impostor.parent.mkdir()
        impostor.touch()
        self.simulate_window("白银之城", "Qt6QWindowIcon", impostor)
        self.assertIsNone(windows.find_window(self.install, launcher=True))

    def test_never_close_or_move_a_stale_or_reused_window(self):
        for exists, pid, path in (
            (False, 20, self.game.path),
            (True, 21, self.game.path),
            (True, 20, self.install.client),
        ):
            self.gui.IsWindow.return_value = exists
            self.process.GetWindowThreadProcessId.return_value = (1, pid)
            self.process_path.return_value = path
            for operation in self.game.request_close, self.game.resize_game, self.game.focus_game:
                with self.subTest(exists=exists, pid=pid, path=path, operation=operation), self.assertRaises(RuntimeError):
                    operation()
        self.user32.PostMessageW.assert_not_called()
        self.gui.SetWindowPos.assert_not_called()

    def test_close_targets_verified_window_and_reports_failure(self):
        self.user32.PostMessageW.return_value = False
        with self.assertRaises(RuntimeError):
            self.game.request_close()
        handle, message, first, second = self.user32.PostMessageW.call_args.args
        self.assertEqual((handle.value, message, first, second), (10, win32con.WM_CLOSE, 0, 0))

    def test_resize_centers_outer_rect_with_1920_by_1080_client_on_offset_monitor(self):
        self.gui.IsIconic.return_value = False
        self.gui.GetWindowPlacement.return_value = (0, win32con.SW_SHOWMAXIMIZED)
        self.gui.GetClientRect.return_value = (0, 0, 2560, 1440)
        self.gui.GetWindowRect.return_value = (100, 200, 2676, 1679)
        self.api.GetMonitorInfo.return_value = {"Monitor": (-3440, 120, 0, 1560)}
        self.game.resize_game()
        self.gui.ShowWindow.assert_called_once_with(10, win32con.SW_RESTORE)
        self.gui.SetWindowPos.assert_called_once_with(
            10, 0, -2688, 280, 1936, 1119, win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE
        )
