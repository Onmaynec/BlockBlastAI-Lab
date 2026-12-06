"""Межпроцессные блокировки, не требующие PyTorch или телефона."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from blockblast_ai_lab.core.locks import device_lock


class DeviceLockTests(unittest.TestCase):
    def test_shared_namespace_different_serial_and_crash_release(self):
        # Дочерний процесс имеет свой рабочий каталог, но тот же домашний каталог.
        script = '''
from pathlib import Path
from unittest.mock import patch
from blockblast_ai_lab.core.locks import device_lock
import os, sys
with patch("blockblast_ai_lab.core.locks.Path.home", return_value=Path(sys.argv[1])):
    try:
        with device_lock(sys.argv[2]):
            os._exit(0)
    except ValueError:
        sys.exit(42)
'''
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); (root/"other-data").mkdir()
            def child(serial):
                return subprocess.run([sys.executable,"-c",script,temp,serial],cwd=root/"other-data",timeout=20,capture_output=True)
            with patch("blockblast_ai_lab.core.locks.Path.home",return_value=root):
                with device_lock("phone-A"):
                    self.assertEqual(child("phone-A").returncode,42)
                    result=child("phone-B")
                    self.assertEqual(result.returncode,0,result.stderr)
                result=child("phone-A")
                self.assertEqual(result.returncode,0,result.stderr)
                # os._exit не выполняет finally; блокировка ОС должна освободиться.
                with device_lock("phone-A"):
                    pass
