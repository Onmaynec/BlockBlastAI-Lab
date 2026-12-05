"""Консольный интерфейс BlockBlastAI Lab."""
import argparse
import json
from pathlib import Path
import sys

from . import __version__
from .core.capture_store import save_capture
from .core.config import load_settings
from .core.contracts import FrameGeometry, Region
from .core.errors import LabError
from .core.journal import Journal
from .devices.adb import AdbGateway
from .diagnostics.doctor import doctor


class RussianParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        add_help = kwargs.pop("add_help", True)
        super().__init__(*args, add_help=False, **kwargs)
        self._positionals.title = "Позиционные аргументы"
        self._optionals.title = "Параметры"
        if add_help:
            self.add_argument("-h", "--help", action="help", help="Показать справку и завершить работу.")

    def format_usage(self) -> str:
        return super().format_usage().replace("usage:", "Использование:", 1)

    def format_help(self) -> str:
        return super().format_help().replace("usage:", "Использование:", 1)


def build_parser() -> argparse.ArgumentParser:
    parser = RussianParser(prog="blockblast-ai", description="BlockBlastAI Lab — локальная исследовательская платформа.")
    parser.add_argument("--version", action="version", version=f"BlockBlastAI Lab {__version__}", help="Показать версию приложения.")
    parser.add_argument("--config", type=Path, help="Путь к TOML-конфигурации.")
    parser.add_argument("--data-dir", type=Path, help="Переопределить каталог данных.")
    parser.add_argument("--json", action="store_true", help="Машиночитаемый JSON вместо текстового отчёта.")
    commands = parser.add_subparsers(dest="command", required=True, title="Команды")
    diag = commands.add_parser("doctor", help="Диагностика Python, ADB, диска и PyTorch/CUDA.")
    diag.add_argument("--skip-ml", action="store_true", help="Пропустить проверку PyTorch.")
    devices = commands.add_parser("devices", help="Обнаружение и проверка устройства ADB.")
    device_commands = devices.add_subparsers(dest="device_command", required=True)
    device_commands.add_parser("list", help="Список устройств и их состояний.")
    connect = device_commands.add_parser("connect", help="Проверить подключённое устройство (без изменения настроек).")
    connect.add_argument("--serial", help="Идентификатор подключённого устройства.")
    capture = commands.add_parser("capture", help="Получить и сохранить PNG-кадр экрана.")
    capture.add_argument("--serial", help="Идентификатор устройства.")
    capture.add_argument("--output", type=Path, help="Путь нового PNG-файла (не перезаписывается).")
    vision = commands.add_parser("vision", help="Диагностика входных кадров.")
    vision_commands = vision.add_subparsers(dest="vision_command", required=True)
    inspect = vision_commands.add_parser("inspect", help="Проверить формат и размеры кадра без сохранения изображения.")
    inspect.add_argument("--serial", help="Идентификатор устройства.")
    geometry = commands.add_parser("geometry", help="Проверка преобразования координат без ввода.")
    geometry.add_argument("--frame", nargs=2, type=int, required=True, metavar=("W", "H"), help="Размер кадра в пикселях.")
    geometry.add_argument("--roi", nargs=4, type=int, required=True, metavar=("X", "Y", "W", "H"), help="Область интереса в пикселях.")
    geometry.add_argument("--point", nargs=2, type=float, required=True, metavar=("U", "V"), help="Координаты от 0 до 1.")
    return parser


def dispatch(args: argparse.Namespace, settings, gateway: AdbGateway) -> dict:
    if args.command == "doctor":
        return doctor(settings, gateway, skip_ml=args.skip_ml)
    if args.command == "devices":
        if args.device_command == "list":
            return {"devices": [device.to_dict() for device in gateway.devices()]}
        return {"device": gateway.connect(args.serial).to_dict(), "status": "connected"}
    if args.command in ("capture", "vision"):
        observation, data = gateway.capture(args.serial)
        result = {"observation": observation.to_dict(), "recognition": "not_implemented"}
        if args.command == "capture":
            result["path"] = str(save_capture(settings.data_dir, observation, data, args.output))
        return result
    if args.command == "geometry":
        x, y = Region(*args.roi).to_pixel(*args.point, FrameGeometry(*args.frame))
        return {"pixel": {"x": x, "y": y}, "input_sent": False}
    raise AssertionError("Неизвестная команда")


def render_human(command: str, result: dict) -> str:
    if command == "doctor":
        adb = result["adb"]
        ml = result["ml"]
        disk = result["disk"]
        messages = {"cuda_ready": "CUDA: вычисление прошло", "cpu_ready": "CPU: вычисление прошло; CUDA не подтверждена", "not_installed": "PyTorch не установлен", "skipped": "Проверка пропущена", "timeout": "Таймаут проверки PyTorch", "probe_error": "Ошибка проверки PyTorch", "cpu_error": "Ошибка вычисления CPU", "cuda_error": "Ошибка вычисления CUDA"}
        lines = [f"BlockBlastAI Lab {result['version']}", f"ОС: {result['os']}", f"Python: {result['python']}", f"CPU: {result['cpu']['architecture']}, логических ядер: {result['cpu']['logical_cores']}", f"Данные: {result['data_dir']}", f"Диск: {disk['free_bytes'] / 2**30:.2f} ГиБ свободно" if disk["status"] == "available" else f"Диск: {disk.get('error', 'недоступен')}", f"ADB: {adb.get('version') or adb.get('error', 'недоступен')}"]
        if "devices" in adb:
            lines.append(f"Устройств ADB: {len(adb['devices'])}")
        if "device_error" in adb:
            lines.append(f"Список устройств: {adb['device_error']}")
        lines.append(f"ML: {messages.get(ml['status'], ml['status'])}")
        if ml.get("device"):
            lines.append(f"GPU: {ml['device']}")
        if ml.get("error"):
            lines.append(f"Ошибка ML: {ml['error']}")
        lines.append(f"Подтверждённое вычислительное устройство: {result['compute']}")
        return "\n".join(lines)
    if "devices" in result:
        return "\n".join(f"{device['serial']}\t{device['state']}\t{device['attributes'].get('model', '')}" for device in result["devices"]) or "Устройства ADB не найдены."
    if "device" in result:
        return f"Устройство {result['device']['serial']} доступно. Настройки не изменены."
    if "observation" in result:
        obs = result["observation"]
        lines = [f"Кадр {obs['observation_id']}", f"Устройство: {obs['serial']}", f"Размер: {obs['geometry']['width']} × {obs['geometry']['height']}", f"PNG: {obs['capture_bytes']} байт", f"SHA-256: {obs['sha256']}", "Распознавание игры ещё не реализовано; действия не отправляются."]
        if "path" in result:
            lines.append(f"Сохранён: {result['path']}")
        return "\n".join(lines)
    return f"Пиксель: ({result['pixel']['x']}, {result['pixel']['y']}). Ввод не отправлен."


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    journal = None
    try:
        settings = load_settings(args.config, args.data_dir)
        try:
            journal = Journal(settings)
            journal.record("cli", "info", "Запуск команды", {"command": args.command})
        except OSError as exc:
            print(f"Предупреждение: журнал недоступен: {exc}", file=sys.stderr)
        result = dispatch(args, settings, AdbGateway(settings))
        if journal:
            journal.record("cli", "info", "Команда завершена", {"command": args.command, "result": result})
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render_human(args.command, result))
        return 0
    except (LabError, ValueError, OSError) as exc:
        code = exc.exit_code if isinstance(exc, LabError) else 2 if isinstance(exc, ValueError) else 1
        if journal:
            journal.record("cli", "error", str(exc), {"code": code})
        if args.json:
            print(json.dumps({"error": str(exc), "code": code}, ensure_ascii=False), file=sys.stderr)
        else:
            print(f"Ошибка: {exc}", file=sys.stderr)
        return code
    except KeyboardInterrupt:
        print("Операция прервана.", file=sys.stderr)
        return 130
    finally:
        if journal:
            journal.close()
