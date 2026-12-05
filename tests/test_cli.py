import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from blockblast_ai_lab.cli import main
from blockblast_ai_lab.core.config import Settings
from blockblast_ai_lab.core.errors import DeviceError
from blockblast_ai_lab.diagnostics.doctor import doctor, probe_torch
from blockblast_ai_lab.devices.adb import AdbGateway
from test_adb import png_fixture, completed


class CliTests(unittest.TestCase):
    def test_geometry_json(self):
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run([sys.executable, "-m", "blockblast_ai_lab", "--data-dir", temp, "--json", "geometry", "--frame", "100", "100", "--roi", "10", "20", "50", "40", "--point", "1", "1"], capture_output=True, text=True, check=True, encoding="utf-8")
            self.assertEqual(json.loads(result.stdout), {"pixel": {"x": 59, "y": 59}, "input_sent": False})

    def test_capture_and_inspect(self):
        with tempfile.TemporaryDirectory() as temp, patch("blockblast_ai_lab.cli.AdbGateway") as gateway_mock:
            settings = Settings(Path(temp))
            outputs = [completed(b"List of devices attached\nx device\n"), completed(b"device\n"), completed(png_fixture())]
            from unittest.mock import Mock
            runner = Mock(side_effect=outputs * 2)
            gateway_mock.return_value = AdbGateway(settings, runner)
            for command in (["vision", "inspect", "--raw"], ["capture"]):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(main(["--data-dir", temp, "--json", *command]), 0)
                report = json.loads(out.getvalue())
                self.assertEqual(report["recognition"], "not_requested")
                if command[0] == "capture":
                    self.assertEqual(Path(report["path"]).read_bytes(), png_fixture())
                else:
                    self.assertNotIn("path", report)
            self.assertEqual(len(list((Path(temp) / "captures").glob("*.png"))), 1)

    def test_select_and_forget(self):
        with tempfile.TemporaryDirectory() as temp, patch("blockblast_ai_lab.cli.AdbGateway") as gateway:
            gateway.return_value.connect.return_value.serial="phone"
            for args,expected in [(["devices","select","--serial","phone"],"phone"),(["devices","selected"],"phone"),(["devices","forget"],None)]:
                out=io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(main(["--data-dir",temp,"--json",*args]),0)
                self.assertEqual(json.loads(out.getvalue())["selected_serial"],expected)
            self.assertFalse((Path(temp)/"device.json").exists())
            gateway.return_value.connect.assert_called_once_with("phone")

    def test_error_exit_and_json(self):
        with tempfile.TemporaryDirectory() as temp, patch("blockblast_ai_lab.cli.AdbGateway") as gateway:
            gateway.return_value.devices.side_effect = DeviceError("нет устройства")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(main(["--data-dir", temp, "--json", "devices", "list"]), 3)
            self.assertEqual(json.loads(err.getvalue())["code"], 3)

    def test_doctor_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            gateway = AdbGateway(Settings(Path(temp)), runner=lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
            report = doctor(gateway.settings, gateway, skip_ml=True)
            self.assertEqual(report["adb"]["status"], "unavailable")
            self.assertEqual(report["compute"], "unavailable")
            self.assertEqual(report["disk"]["status"], "available")

    def test_probe_timeout(self):
        with patch("blockblast_ai_lab.diagnostics.doctor.subprocess.run", side_effect=subprocess.TimeoutExpired("python", 1)):
            self.assertEqual(probe_torch(1)["status"], "timeout")

    def test_russian_help(self):
        for args in (["--help"], ["capture", "--help"], ["devices", "list", "--help"]):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as exc:
                main(args)
            self.assertEqual(exc.exception.code, 0)
            self.assertIn("Показать справку", out.getvalue())
            self.assertIn("Использование:", out.getvalue())

    def test_subprocess_gateway(self):
        # Реальный запуск подпроцесса с собственным стендом вместо устройства.
        from blockblast_ai_lab.devices.adb import AdbGateway
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fake = root / "fake_adb.py"
            fake.write_text("import sys\nfrom pathlib import Path\na=sys.argv[1:]\nif a==['devices','-l']: print('List of devices attached\\nfixture device')\nelif a==['-s','fixture','get-state']: print('device')\nelif a==['-s','fixture','exec-out','screencap','-p']: sys.stdout.buffer.write(Path(__file__).with_name('fixture.png').read_bytes())\nelse: sys.exit(2)\n", encoding="utf-8")
            (root / "fixture.png").write_bytes(png_fixture())
            def run(args, **kwargs):
                return subprocess.run([sys.executable, str(fake), *args[1:]], **kwargs)
            observation, data = AdbGateway(Settings(root), run).capture("fixture")
            self.assertEqual(observation.serial, "fixture")
            self.assertEqual(data, png_fixture())
