import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from clip_labeler.app import ClipLabelerWindow as ProductionWindow
from clip_labeler.run_app import (
    ClipLabelerWindow as LauncherWindow,
    main as run_application,
)


ROOT = Path(__file__).resolve().parents[2]
POWERSHELL = shutil.which("powershell")


class LauncherEntryPointTests(unittest.TestCase):
    def test_python_launcher_instantiates_the_standalone_clip_labeler_window(self):
        self.assertIs(LauncherWindow, ProductionWindow)
        source = (ROOT / "run_app.ps1").read_text(encoding="utf-8")
        self.assertIn("-m clip_labeler.run_app", source)
        self.assertIn(".venv_clip_labeler", source)
        self.assertNotIn(".venv_girlpacker", source)

    def test_application_startup_maximizes_within_screen_geometry(self):
        application = Mock()
        application.exec.return_value = 0
        window = Mock()
        window.isVisible.return_value = True
        window.database = None
        with patch("clip_labeler.run_app.QApplication", return_value=application), patch(
            "clip_labeler.run_app.ClipLabelerWindow", return_value=window
        ), patch("clip_labeler.run_app.configure_logging", return_value=Mock()):
            self.assertEqual(run_application(["clip-labeler"]), 0)
        window.showMaximized.assert_called_once_with()
        window.show.assert_not_called()


@unittest.skipUnless(POWERSHELL, "PowerShell launcher tests require Windows PowerShell.")
class LauncherIntegrationTests(unittest.TestCase):
    def test_launchers_run_dedicated_environment_from_outside_project_cwd(self):
        with tempfile.TemporaryDirectory() as working_directory:
            for launcher_name in ("run_app.ps1", "run_clip_labeler.ps1"):
                with self.subTest(launcher=launcher_name):
                    result = subprocess.run(
                        [
                            POWERSHELL,
                            "-NoProfile",
                            "-ExecutionPolicy",
                            "Bypass",
                            "-File",
                            str(ROOT / launcher_name),
                            "--version",
                        ],
                        cwd=working_directory,
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("Clip Labeler taxonomy v2", result.stdout)

    def test_missing_environment_returns_clear_nonzero_code(self):
        with tempfile.TemporaryDirectory() as isolated_root:
            source = ROOT / "run_app.ps1"
            isolated_launcher = Path(isolated_root) / "run_app.ps1"
            isolated_launcher.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
            result = subprocess.run(
                [
                    POWERSHELL,
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(isolated_launcher),
                ],
                cwd=isolated_root,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        self.assertEqual(result.returncode, 2)
        self.assertIn("dedicated environment was not found", result.stderr)
        self.assertIn(".venv_clip_labeler", result.stderr)


if __name__ == "__main__":
    unittest.main()
