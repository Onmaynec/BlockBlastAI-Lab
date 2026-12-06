"""Транспорт ADB и отмена на реальном дочернем процессе, без устройства."""
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock,patch

from blockblast_ai_lab.core.config import Settings
from blockblast_ai_lab.core.contracts import FrameGeometry,Observation
from blockblast_ai_lab.core.errors import DeviceError,AdbCancelled,AdbDeadline
from blockblast_ai_lab.devices.adb import AdbGateway,Device,run_interruptible
from test_adb import completed,png_fixture

FOCUS=b"mCurrentFocus=Window{abc u0 org.example.test/.Main}\nmFocusedApp=ActivityRecord{abc u0 org.example.test/.Main t1}"
DEVICE_LIST=b"List of devices attached\nphone device transport_id:7\n"
DISPLAY=b"Physical size: 2x1\n__BLOCKBLAST_FOCUS__\n"+FOCUS


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.runner=Mock()
        self.gateway=AdbGateway(Settings(Path("unused")),self.runner)
        self.pinned=self.gateway.pinned(Device("phone","device",{"transport_id":"7"}),execute=True)

    def calls(self):
        return [call.args[0] for call in self.runner.call_args_list]

    def obs(self):
        return Observation.create("phone",FrameGeometry(2,1),100,"a")

    def test_capture_uses_same_transport_and_start_timestamp(self):
        self.runner.side_effect=[completed(FOCUS),completed(png_fixture())]
        self.assertEqual(self.pinned.foreground_package("phone"),"org.example.test")
        # Детерминированные отметки времени: разрешение таймера Windows
        # не должно влиять на проверку именно начала (а не конца) захвата.
        began=1_000_000_000
        with patch("blockblast_ai_lab.devices.adb.monotonic_ns",return_value=began),patch("blockblast_ai_lab.core.contracts.monotonic_ns",return_value=began+25_000_000):
            obs,png=self.pinned.capture("phone")
        self.assertEqual(obs.monotonic_ns,began)
        self.assertEqual(obs.capture_duration_ms,25.)
        self.assertEqual(self.calls(),[["adb","-t","7","shell","dumpsys","window"],["adb","-t","7","exec-out","screencap","-p"]])
        self.assertEqual(png,png_fixture())

    def test_input_one_shot_checks_transport_display_focus_and_age(self):
        self.runner.side_effect=[completed(DEVICE_LIST),completed(b"phone\n"),completed(DISPLAY),completed()]
        receipt=self.pinned.drop(self.obs(),"org.example.test",1,0)
        self.assertGreaterEqual(receipt["frame_age_at_input"],0)
        self.assertGreaterEqual(receipt["preflight"],0)
        self.assertEqual(self.calls()[-1],["adb","-t","7","shell","input","touchscreen","tap","1","0"])
        self.assertEqual(len(self.calls()),4)

    def test_reconnect_new_id_never_retargets_or_sends(self):
        self.runner.return_value=completed(DEVICE_LIST.replace(b"transport_id:7",b"transport_id:9"))
        with self.assertRaisesRegex(DeviceError,"Транспорт USB сменился"):
            self.pinned.drop(self.obs(),"org.example.test",0,0)
        self.assertEqual(self.calls(),[["adb","devices","-l"]])
        # Новый явно запущенный сеанс может использовать только новый ID.
        new=self.gateway.pinned(Device("phone","device",{"transport_id":"9"}),execute=True)
        self.runner.side_effect=[completed(DEVICE_LIST.replace(b"transport_id:7",b"transport_id:9")),completed(b"phone\n"),completed(DISPLAY),completed()]
        new.drop(self.obs(),"org.example.test",0,0)
        self.assertEqual(self.calls()[-1][:3],["adb","-t","9"])

    def test_geometry_package_and_serial_checks(self):
        for display in (DISPLAY.replace(b"2x1",b"1x2"),DISPLAY.replace(b"org.example.test",b"org.example.other"),b"bad"):
            self.runner.reset_mock()
            self.runner.side_effect=[completed(DEVICE_LIST),completed(b"phone\n"),completed(display)]
            with self.assertRaises(DeviceError):self.pinned.drop(self.obs(),"org.example.test",0,0)
            self.assertEqual(len(self.calls()),3)
        self.runner.reset_mock()
        self.runner.side_effect=[completed(DEVICE_LIST),completed(b"not-phone\n")]
        with self.assertRaises(DeviceError):self.pinned.drop(self.obs(),"org.example.test",0,0)
        self.assertEqual(len(self.calls()),2)

    def test_no_retry_after_input_error_and_fail_closed_when_cancelled(self):
        self.runner.side_effect=[completed(DEVICE_LIST),completed(b"phone\n"),completed(DISPLAY),completed(stderr=b"offline",code=1)]
        with self.assertRaisesRegex(DeviceError,"offline"):self.pinned.drop(self.obs(),"org.example.test",0,0)
        self.assertEqual(len(self.calls()),4)
        self.runner.reset_mock()
        with self.assertRaises(AdbCancelled):self.pinned.drop(self.obs(),"org.example.test",0,0,cancelled=lambda:True)
        self.assertEqual(len(self.calls()),0)

    def test_stale_before_preflight_and_slow_capture(self):
        with self.assertRaisesRegex(DeviceError,"устарел"):
            self.pinned.drop(replace(self.obs(),monotonic_ns=time.monotonic_ns()-6_000_000_000),"org.example.test",0,0)
        self.runner.assert_not_called()
        self.runner.return_value=completed(png_fixture())
        began=1_000_000_000
        with patch("blockblast_ai_lab.devices.adb.monotonic_ns",return_value=began),patch("blockblast_ai_lab.core.contracts.monotonic_ns",return_value=began+30_000_000):
            obs,_=self.pinned.capture("phone")
        with patch("blockblast_ai_lab.devices.adb.monotonic_ns",return_value=began+30_000_000):
            with self.assertRaisesRegex(DeviceError,"устарел"):
                self.pinned.drop(obs,"org.example.test",0,0,max_age_s=.01)

    def test_missing_transport_id_denies_execute(self):
        for value in ("","-1","1;input","0"):
            with self.assertRaises(DeviceError):self.gateway.pinned(Device("phone","device",{"transport_id":value}),execute=True)
        read_only=self.gateway.pinned(Device("phone","device",{}),execute=False)
        with self.assertRaises(DeviceError):read_only.drop(self.obs(),"org.example.test",0,0)
        self.runner.assert_not_called()

    def test_interrupt_real_child_and_deadline(self):
        argv=[sys.executable,"-c","import time; time.sleep(20)"]
        start=time.monotonic()
        with self.assertRaises(AdbCancelled):
            run_interruptible(argv,10,lambda:time.monotonic()-start>.25,None)
        self.assertLess(time.monotonic()-start,5)
        start=time.monotonic()
        with self.assertRaises(AdbDeadline):
            run_interruptible(argv,.3,None,start+.3)
        self.assertLess(time.monotonic()-start,5)
        # Частичный stdout при опросе communicate не теряется.
        result=run_interruptible([sys.executable,"-c","import sys,time; print('first',flush=True);time.sleep(.25);print('second',flush=True)"],5,lambda:False,None)
        self.assertEqual(result.stdout.replace(b"\r\n",b"\n"),b"first\nsecond\n")
        self.assertEqual(result.returncode,0)
