"""Типизированная конфигурация; пользовательские данные вне репозитория."""
from dataclasses import dataclass
import os
from pathlib import Path
import tomllib

from .errors import ConfigError


def default_data_dir() -> Path:
    if os.name == "nt" and os.getenv("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "BlockBlastAI-Lab"
    return Path(os.getenv("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "BlockBlastAI-Lab"


@dataclass(frozen=True, slots=True)
class Settings:
    data_dir: Path
    adb_executable: str = "adb"
    adb_timeout_s: float = 10.0
    capture_max_bytes: int = 32 * 1024 * 1024
    probe_timeout_s: float = 120.0
    log_max_bytes: int = 1024 * 1024
    log_backups: int = 3


def _number(section: dict, key: str, default: int | float, low: int | float, high: int | float, *, integer: bool = False) -> int | float:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)) or not low <= value <= high:
        raise ConfigError(f"Некорректное значение {key}: ожидается число от {low} до {high}.")
    return value


def load_settings(path: Path | None = None, data_override: Path | None = None) -> Settings:
    raw: dict = {}
    if path is not None:
        try:
            with path.open("rb") as file:
                raw = tomllib.load(file)
        except (OSError, ValueError) as exc:
            raise ConfigError(f"Не удалось прочитать конфигурацию: {exc}") from exc
    allowed = {"schema_version", "storage", "adb", "diagnostics"}
    if extra := raw.keys() - allowed:
        raise ConfigError(f"Неизвестные разделы конфигурации: {', '.join(sorted(extra))}")
    if type(raw.get("schema_version", 1)) is not int or raw.get("schema_version", 1) != 1:
        raise ConfigError("Неподдерживаемая версия конфигурации.")
    sections = {"storage": {"data_dir", "log_max_bytes", "log_backups"}, "adb": {"executable", "timeout_s", "capture_max_bytes"}, "diagnostics": {"probe_timeout_s"}}
    for key, fields in sections.items():
        section = raw.get(key, {})
        if not isinstance(section, dict) or section.keys() - fields:
            raise ConfigError(f"Некорректные поля раздела {key}.")
    storage, adb, diagnostics = (raw.get(key, {}) for key in sections)
    configured_path = storage.get("data_dir")
    if configured_path is not None and (not isinstance(configured_path, str) or not configured_path.strip()):
        raise ConfigError("storage.data_dir должен быть непустым путём.")
    if data_override is not None:
        data_dir = data_override.expanduser().resolve()
    elif configured_path is not None:
        data_dir = (path.parent / Path(configured_path).expanduser()).resolve() if path else Path(configured_path).expanduser().resolve()
    else:
        data_dir = default_data_dir().resolve()
    executable = adb.get("executable", "adb")
    if not isinstance(executable, str) or not executable.strip() or "\x00" in executable:
        raise ConfigError("adb.executable должен быть непустым путём или именем команды.")
    if path and ("/" in executable or "\\" in executable):
        executable = str((path.parent / Path(executable).expanduser()).resolve())
    return Settings(
        data_dir=data_dir, adb_executable=executable,
        adb_timeout_s=float(_number(adb, "timeout_s", 10, 0.1, 120)),
        capture_max_bytes=int(_number(adb, "capture_max_bytes", 32 * 1024 * 1024, 1024, 128 * 1024 * 1024, integer=True)),
        probe_timeout_s=float(_number(diagnostics, "probe_timeout_s", 120, 1, 300)),
        log_max_bytes=int(_number(storage, "log_max_bytes", 1024 * 1024, 4096, 100 * 1024 * 1024, integer=True)),
        log_backups=int(_number(storage, "log_backups", 3, 1, 20, integer=True)),
    )
