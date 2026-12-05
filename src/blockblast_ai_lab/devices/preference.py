"""Явный локальный выбор устройства; отсутствие телефона не переключает на другое."""
import json
import os
from pathlib import Path
import re
import tempfile

from ..core.errors import DeviceError


def valid_serial(serial) -> bool:
    return isinstance(serial,str) and not serial.startswith("-") and bool(re.fullmatch(r"[^\s\x00-\x1f\x7f]+",serial))


def selected_serial(root: Path) -> str | None:
    try:
        payload=json.loads((root/"device.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError,ValueError) as exc:
        raise DeviceError("Не удалось прочитать локальный выбор устройства. Выполните devices select.") from exc
    if not isinstance(payload,dict) or payload.get("schema_version")!=1 or not valid_serial(payload.get("serial")):
        raise DeviceError("Некорректный локальный выбор устройства. Выполните devices select.")
    return payload["serial"]


def save_selected_serial(root: Path,serial: str) -> None:
    if not valid_serial(serial):
        raise DeviceError("Некорректный serial устройства.")
    root.mkdir(parents=True,exist_ok=True)
    file=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=root,prefix="device-",suffix=".tmp",delete=False) as stream:
            file=Path(stream.name)
            json.dump({"schema_version":1,"serial":serial},stream,ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(file,root/"device.json")
    finally:
        if file:
            file.unlink(missing_ok=True)
