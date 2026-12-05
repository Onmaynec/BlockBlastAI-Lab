import json
import tempfile
import unittest
from pathlib import Path

from blockblast_ai_lab.core.config import load_settings
from blockblast_ai_lab.core.contracts import FrameGeometry, Region, Observation
from blockblast_ai_lab.core.errors import ConfigError, CaptureError
from blockblast_ai_lab.core.capture_store import save_capture
from blockblast_ai_lab.core.journal import Journal


class ConfigTests(unittest.TestCase):
    def test_default_and_override(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "lab.toml"
            config.write_text('schema_version=1\n[storage]\ndata_dir="local"\n[adb]\ntimeout_s=3.5\n', encoding="utf-8")
            settings = load_settings(config)
            self.assertEqual(settings.data_dir, (root / "local").resolve())
            self.assertEqual(settings.adb_timeout_s, 3.5)
            self.assertEqual(load_settings(config, root / "override").data_dir, (root / "override").resolve())

    def test_invalid_config(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "lab.toml"
            for text in ('schema_version=2', '[adb]\ntimeout_s=-1', '[adb]\ntimeout_s=true', '[storage]\nlog_backups=1.5', '[unexpected]\na=1', '[adb]\nwrong=1', 'schema_version=true', '[storage]\ndata_dir=""', '[adb'):
                with self.subTest(text=text):
                    config.write_text(text, encoding="utf-8")
                    with self.assertRaises(ConfigError):
                        load_settings(config)


class GeometryTests(unittest.TestCase):
    def test_edges(self):
        frame = FrameGeometry(720, 1280)
        roi = Region(10, 20, 600, 800)
        self.assertEqual(roi.to_pixel(0, 0, frame), (10, 20))
        self.assertEqual(roi.to_pixel(1, 1, frame), (609, 819))
        self.assertEqual(Region(0, 0, 1, 1).to_pixel(1, 1, frame), (0, 0))

    def test_invalid_values(self):
        frame = FrameGeometry(100, 100)
        for value in (float("nan"), float("inf"), -0.01, 1.01, True):
            with self.assertRaises(ValueError):
                Region(0, 0, 100, 100).to_pixel(value, 0, frame)
        for roi in (Region(-1, 0, 100, 100), Region(0, 0, 101, 100), Region(0, 0, 0, 100)):
            with self.assertRaises(ValueError):
                roi.validate(frame)
        with self.assertRaises(ValueError):
            FrameGeometry(0, 100)


class StorageTests(unittest.TestCase):
    def test_capture_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            obs = Observation.create("test", FrameGeometry(1, 1), 3, "hash")
            target = save_capture(root, obs, b"png")
            self.assertEqual(target.read_bytes(), b"png")
            with self.assertRaises(CaptureError):
                save_capture(root, obs, b"new", target)
            self.assertEqual(target.read_bytes(), b"png")
            with self.assertRaises(CaptureError):
                save_capture(root, obs, b"new", root / "frame.jpg")

    def test_journal(self):
        with tempfile.TemporaryDirectory() as temp:
            settings = load_settings(data_override=Path(temp))
            with Journal(settings) as journal:
                journal.record("test", "info", "Проверка", {"ok": True})
            event = json.loads(journal.path.read_text(encoding="utf-8"))
            self.assertEqual(event["schema_version"], 1)
            self.assertTrue(event["details"]["ok"])
            self.assertEqual(event["message"], "Проверка")


class DoctorTests(unittest.TestCase):
    def test_timeout_and_override(self):
        import subprocess
        from unittest.mock import patch,Mock
        from blockblast_ai_lab.diagnostics.doctor import probe_torch,doctor
        with patch("blockblast_ai_lab.diagnostics.doctor.subprocess.run",side_effect=subprocess.TimeoutExpired("python",120)):
            self.assertEqual(probe_torch(120),{"status":"timeout","cpu":False,"cuda":False,"timeout_s":120})
        with tempfile.TemporaryDirectory() as temp:
            settings=load_settings(data_override=Path(temp))
            self.assertEqual(settings.probe_timeout_s,120)
            gateway=Mock();gateway.version.return_value="ADB";gateway.devices.return_value=[]
            with patch("blockblast_ai_lab.diagnostics.doctor.probe_torch",return_value={"status":"cuda_ready","cpu":True,"cuda":True}) as probe:
                self.assertEqual(doctor(settings,gateway,ml_timeout=300)["compute"],"cuda")
                probe.assert_called_once_with(300)
