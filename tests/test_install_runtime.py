import unittest
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from scripts import install_runtime


class InstallRuntimeTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.runtime = Path(temporary.name)
        self.cache = self.runtime / "downloads"
        self.cache.mkdir()
        self.urlopen = self.enterContext(patch.object(install_runtime, "urlopen"))

    def cache_release(self, constant: str, files: dict[str, bytes]) -> None:
        release = getattr(install_runtime, constant)
        path = self.cache / release.filename
        with ZipFile(path, "w") as archive:
            for name, content in files.items():
                archive.writestr(name, content)
        verified = replace(release, sha256=sha256(path.read_bytes()).hexdigest())
        self.enterContext(patch.object(install_runtime, constant, verified))

    def test_installs_only_runtime_and_licenses_from_verified_cache(self):
        self.cache_release("MXU", {"mxu.exe": b"app", "LICENSE": b"license", "mxu.pdb": b"symbols"})
        self.cache_release("FRAMEWORK", {
            "bin/MaaFramework.dll": b"dll",
            "bin/MaaControllerProvider.exe": b"provider",
            "bin/MaaNode.dll": b"node",
            "bin/MaaNode.node": b"node",
            "bin/MaaFramework.pdb": b"symbols",
            "bin/plugins/MaaPluginDemo.dll": b"plugin",
            "LICENSE.md": b"framework",
            "share/licenses/Test/LICENSE": b"third party",
        })
        (self.runtime / "config.json").write_bytes(b"unrelated")
        install_runtime.install_runtime(self.runtime)
        self.urlopen.assert_not_called()
        installed = {
            path.relative_to(self.runtime).as_posix(): path.read_bytes()
            for path in self.runtime.rglob("*")
            if path.is_file() and path.parent != self.cache
        }
        self.assertEqual(installed, {
            "MAA-SilverPalace.exe": b"app",
            "LICENSE-MXU": b"license",
            "maafw/MaaFramework.dll": b"dll",
            "maafw/MaaControllerProvider.exe": b"provider",
            "maafw/LICENSE.md": b"framework",
            "maafw/share/licenses/Test/LICENSE": b"third party",
            "config.json": b"unrelated",
        })
        self.assertEqual(len(list(self.cache.iterdir())), 2)

    def test_missing_archive_download_is_verified_and_reused(self):
        release = replace(install_runtime.MXU, sha256=sha256(b"package").hexdigest())
        self.urlopen.return_value = BytesIO(b"package")
        path = install_runtime.get_archive(self.cache, release)
        self.assertEqual(path.read_bytes(), b"package")
        self.assertEqual(install_runtime.get_archive(self.cache, release), path)
        self.urlopen.assert_called_once_with(release.url, timeout=120)

    def test_bad_cache_and_invalid_download_never_replace_installed_files(self):
        package = self.cache / install_runtime.MXU.filename
        package.write_bytes(b"invalid")
        executable = self.runtime / "MAA-SilverPalace.exe"
        executable.write_bytes(b"previous")
        self.urlopen.return_value = BytesIO(b"mismatched")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            install_runtime.install_runtime(self.runtime)
        self.assertEqual(executable.read_bytes(), b"previous")
        self.assertEqual(package.read_bytes(), b"invalid")
        self.assertEqual(list(self.cache.iterdir()), [package])
