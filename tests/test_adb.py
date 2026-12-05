import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import Mock
import zlib

from blockblast_ai_lab.core.config import Settings
from blockblast_ai_lab.core.errors import CaptureError, DeviceError
from blockblast_ai_lab.devices.adb import AdbGateway, PNG_SIGNATURE, inspect_png, parse_devices, select_device


def png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def png_fixture():
    header = struct.pack(">IIBBBBB", 2, 1, 8, 2, 0, 0, 0)
    rows = b"\x00\xff\x00\x00\x00\xff\x00"
    return PNG_SIGNATURE + png_chunk(b"IHDR", header) + png_chunk(b"IDAT", zlib.compress(rows)) + png_chunk(b"IEND", b"")


def completed(stdout=b"", stderr=b"", code=0):
    return subprocess.CompletedProcess([], code, stdout, stderr)


class AdbTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(Path("unused"))
        self.runner = Mock()
        self.gateway = AdbGateway(self.settings, self.runner)

    def test_parse_multiple(self):
        devices = parse_devices("* daemon started successfully\nList of devices attached\n emulator-5554 device product:a model:Pixel transport_id:1\nphone unauthorized\n")
        self.assertEqual(devices[0].attributes["model"], "Pixel")
        self.assertEqual(devices[1].state, "unauthorized")
        with self.assertRaises(DeviceError):
            select_device(devices)
        self.assertEqual(select_device(devices, "emulator-5554").serial, "emulator-5554")
        with self.assertRaises(DeviceError):
            select_device(devices, "phone")

    def test_missing_and_invalid_device(self):
        self.assertEqual(parse_devices("List of devices attached\r\n\r\n"), [])
        with self.assertRaises(DeviceError):
            parse_devices("error")
        for line in ("x offline", "x unauthorized", "x no permissions (user)", "-x device"):
            with self.subTest(line=line), self.assertRaises(DeviceError):
                select_device(parse_devices("List of devices attached\n" + line))

    def test_capture_selects_pinned_serial(self):
        fixture = png_fixture()
        self.runner.side_effect = [completed(b"List of devices attached\nemulator-5554 device\n"), completed(b"device\n"), completed(fixture)]
        obs, data = self.gateway.capture()
        self.assertEqual(data, fixture)
        self.assertEqual((obs.geometry.width, obs.geometry.height), (2, 1))
        self.assertEqual(obs.sha256, hashlib.sha256(fixture).hexdigest())
        self.assertEqual(obs.status, "observed_unclassified")
        self.assertEqual(self.runner.call_args.args[0], ["adb", "-s", "emulator-5554", "exec-out", "screencap", "-p"])
        self.assertEqual(self.runner.call_count, 3)

    def test_persistent_device_and_no_fallback(self):
        from blockblast_ai_lab.devices.preference import save_selected_serial, selected_serial
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.assertIsNone(selected_serial(root))
            save_selected_serial(root,"phone")
            self.assertEqual(selected_serial(root),"phone")
            gateway=AdbGateway(Settings(root),self.runner)
            self.runner.side_effect=[completed(b"List of devices attached\nphone device\nemulator-5554 device\n"),completed(b"device\n")]
            self.assertEqual(gateway.connect().serial,"phone")
            self.runner.side_effect=[completed(b"List of devices attached\nemulator-5554 device\n")]
            with self.assertRaises(DeviceError):
                gateway.connect()
            self.runner.side_effect=[completed(b"List of devices attached\nemulator-5554 device\n"),completed(b"device\n")]
            self.assertEqual(gateway.connect("emulator-5554").serial,"emulator-5554")
            self.assertEqual(selected_serial(root),"phone")
            (root/"device.json").write_text("bad",encoding="utf-8")
            self.runner.side_effect=[completed(b"List of devices attached\nemulator-5554 device\n")]
            with self.assertRaises(DeviceError):
                gateway.connect()

    def test_disconnect_before_capture(self):
        self.runner.side_effect = [completed(b"List of devices attached\nx device\n"), completed(b"offline\n")]
        with self.assertRaises(DeviceError):
            self.gateway.capture()
        self.assertEqual(self.runner.call_count, 2)

    def test_disconnect_during_capture(self):
        self.runner.side_effect = [completed(b"List of devices attached\nx device\n"), completed(b"device\n"), completed(stderr=b"device offline", code=1)]
        with self.assertRaisesRegex(DeviceError, "offline"):
            self.gateway.capture()
        self.assertEqual(self.runner.call_count, 3)

    def test_timeout_missing_tool(self):
        for error in (subprocess.TimeoutExpired("adb", 10), FileNotFoundError(), PermissionError()):
            self.runner.side_effect = error
            with self.assertRaises(DeviceError):
                self.gateway.version()

    def test_png_validation(self):
        fixture = png_fixture()
        self.assertEqual(inspect_png(fixture, 9999).width, 2)
        bad_crc = fixture[:-1] + bytes([fixture[-1] ^ 1])
        for data, limit in ((b"invalid", 9999), (fixture[:-4], 9999), (bad_crc, 9999), (fixture + b"extra", 9999), (fixture, 1)):
            with self.subTest(limit=limit), self.assertRaises(CaptureError):
                inspect_png(data, limit)
