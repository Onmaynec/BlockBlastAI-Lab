"""Диагностика без обязательной установки PyTorch и CUDA."""
import json
import platform
import shutil
import subprocess
import sys
import os

from .. import __version__
from ..core.config import Settings
from ..core.errors import DeviceError
from ..devices.adb import AdbGateway

_TORCH_PROBE = r'''
import json, importlib.util
result = {"installed": False, "cpu": False, "cuda": False, "status": "not_installed"}
try:
    if importlib.util.find_spec("torch") is not None:
        result["installed"] = True
        import torch
        result["version"] = str(torch.__version__)
        result["cuda_build"] = torch.version.cuda
        result["cpu"] = (torch.tensor([2., 3.]) * 2).sum().item() == 10
        result["status"] = "cpu_ready" if result["cpu"] else "cpu_error"
        if torch.cuda.is_available():
            result["device"] = torch.cuda.get_device_name(0)
            result["vram_bytes"] = torch.cuda.get_device_properties(0).total_memory
            probe = torch.tensor([2., 3.], device="cuda", requires_grad=True)
            (probe * probe).sum().backward()
            result["cuda"] = torch.equal(probe.grad.cpu(), torch.tensor([4., 6.]))
            torch.cuda.synchronize()
            result["status"] = "cuda_ready" if result["cuda"] else "cuda_error"
except Exception as exc:
    result["status"] = "probe_error"
    result["error"] = str(exc)[:500]
print(json.dumps(result))
'''


def probe_torch(timeout: float) -> dict:
    try:
        result = subprocess.run([sys.executable, "-c", _TORCH_PROBE], capture_output=True, timeout=timeout, check=False, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            return {"status": "probe_error", "cpu": False, "cuda": False, "error": result.stderr[-500:]}
        parsed = json.loads(result.stdout.strip().splitlines()[-1])
        if not isinstance(parsed, dict):
            raise ValueError("Некорректный ответ диагностики.")
        return parsed
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "cpu": False, "cuda": False, "timeout_s": timeout}
    except (OSError, ValueError, IndexError) as exc:
        return {"status": "probe_error", "cpu": False, "cuda": False, "error": str(exc)[:500]}


def doctor(settings: Settings, gateway: AdbGateway, *, skip_ml: bool = False, ml_timeout: float | None = None) -> dict:
    report = {"schema_version": 1, "version": __version__, "os": platform.platform(), "python": platform.python_version(), "cpu": {"architecture": platform.machine(), "logical_cores": os.cpu_count()}, "data_dir": str(settings.data_dir)}
    try:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(settings.data_dir)
        report["disk"] = {"status": "available", "total_bytes": usage.total, "free_bytes": usage.free, "used_bytes": usage.used}
    except OSError as exc:
        report["disk"] = {"status": "unavailable", "error": str(exc)}
    try:
        report["adb"] = {"status": "available", "version": gateway.version()}
        try:
            report["adb"]["devices"] = [device.to_dict() for device in gateway.devices()]
        except DeviceError as exc:
            report["adb"]["device_error"] = str(exc)
    except DeviceError as exc:
        report["adb"] = {"status": "unavailable", "error": str(exc)}
    report["ml"] = {"status": "skipped", "cpu": False, "cuda": False} if skip_ml else probe_torch(settings.probe_timeout_s if ml_timeout is None else ml_timeout)
    report["compute"] = "cuda" if report["ml"].get("cuda") else "cpu" if report["ml"].get("cpu") else "unavailable"
    return report
