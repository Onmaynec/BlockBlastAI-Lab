"""Консольный интерфейс BlockBlastAI Lab."""
import argparse
import json
from pathlib import Path
import sys
import time

from . import __version__
from .core.capture_store import save_capture
from .core.config import load_settings
from .core.contracts import FrameGeometry, Region
from .core.errors import LabError, CaptureError
from .core.journal import Journal
from .devices.adb import AdbGateway
from .devices.preference import selected_serial, save_selected_serial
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
    diag.add_argument("--ml-timeout", type=int, help="Лимит ожидания PyTorch в секундах (1–300).")
    devices = commands.add_parser("devices", help="Обнаружение и проверка устройства ADB.")
    device_commands = devices.add_subparsers(dest="device_command", required=True)
    device_commands.add_parser("list", help="Список устройств и их состояний.")
    connect = device_commands.add_parser("connect", help="Проверить подключённое устройство (без изменения настроек).")
    connect.add_argument("--serial", help="Идентификатор подключённого устройства.")
    select = device_commands.add_parser("select", help="Сохранить проверенное устройство как основное.")
    select.add_argument("--serial", required=True, help="Идентификатор подключённого устройства.")
    device_commands.add_parser("selected", help="Показать локальный выбор устройства.")
    device_commands.add_parser("forget", help="Сбросить локальный выбор устройства.")
    capture = commands.add_parser("capture", help="Получить и сохранить PNG-кадр экрана.")
    capture.add_argument("--serial", help="Идентификатор устройства.")
    capture.add_argument("--output", type=Path, help="Путь нового PNG-файла (не перезаписывается).")
    vision = commands.add_parser("vision", help="Распознавание и наблюдение за Fruit Merge.")
    vision_commands = vision.add_subparsers(dest="vision_command", required=True)
    inspect = vision_commands.add_parser("inspect", help="Распознать игровой экран с подключённого телефона.")
    inspect.add_argument("--serial", help="Идентификатор устройства.")
    inspect.add_argument("--raw", action="store_true", help="Только проверка PNG, без распознавания.")
    inspect.add_argument("--save-frame", type=Path, help="Сохранить исходный PNG того же кадра без перезаписи.")
    analyze = vision_commands.add_parser("analyze", help="Распознать сохранённое изображение без ADB.")
    analyze.add_argument("--image", type=Path, required=True, help="PNG, JPEG или WebP.")
    watch = vision_commands.add_parser("watch", help="Наблюдать несколько кадров без ввода.")
    watch.add_argument("--serial", help="Идентификатор устройства.")
    watch.add_argument("--frames", type=int, default=5, help="Количество кадров (2–30).")
    watch.add_argument("--interval", type=float, default=.6, help="Пауза между кадрами в секундах (0.2–10).")
    for command in (inspect, analyze, watch):
        command.add_argument("--model", type=Path, help="Локальные JSON-веса классификатора.")
    for command in (inspect, analyze):
        command.add_argument("--overlay", type=Path, help="Новый PNG с визуализацией распознавания.")
    train = vision_commands.add_parser("train", help="Обучить классификатор на локальной разметке.")
    train.add_argument("--manifest", type=Path, required=True, help="JSON-манифест размеченных кадров.")
    train.add_argument("--output-model", type=Path, required=True, help="Новый JSON-файл весов.")
    evaluate = vision_commands.add_parser("evaluate", help="Оценить полный детектор на независимой test-выборке v2.")
    evaluate.add_argument("--manifest", type=Path, required=True, help="JSON-манифест v2.")
    evaluate.add_argument("--model", type=Path, help="Локальные JSON-веса классификатора.")
    evaluate.add_argument("--min-confidence", type=float, default=.60)
    geometry = commands.add_parser("geometry", help="Проверка преобразования координат без ввода.")
    geometry.add_argument("--frame", nargs=2, type=int, required=True, metavar=("W", "H"), help="Размер кадра в пикселях.")
    geometry.add_argument("--roi", nargs=4, type=int, required=True, metavar=("X", "Y", "W", "H"), help="Область интереса в пикселях.")
    geometry.add_argument("--point", nargs=2, type=float, required=True, metavar=("U", "V"), help="Координаты от 0 до 1.")
    from .sim.cli import add_parser as add_sim_parser
    add_sim_parser(commands)
    from .learning.cli import add_parser as add_learn_parser
    add_learn_parser(commands)
    from .agent.cli import add_parser as add_agent_parser
    add_agent_parser(commands)
    from .experience.cli import add_parser as add_experience_parser
    add_experience_parser(commands)
    return parser


def dispatch(args: argparse.Namespace, settings, gateway: AdbGateway) -> dict:
    if args.command == "experience":
        from .experience.cli import dispatch as dispatch_experience
        return dispatch_experience(args)
    if args.command == "agent":
        from .agent.cli import dispatch as dispatch_agent
        return dispatch_agent(args,settings,gateway)
    if args.command == "learn":
        from .learning.cli import dispatch as dispatch_learn
        return dispatch_learn(args)
    if args.command == "sim":
        from .sim.cli import dispatch as dispatch_sim
        return dispatch_sim(args)
    if args.command == "doctor":
        if args.ml_timeout is not None and not 1<=args.ml_timeout<=300:raise ValueError("Лимит ML: 1–300 секунд.")
        return doctor(settings, gateway, skip_ml=args.skip_ml, ml_timeout=args.ml_timeout)
    if args.command == "devices":
        if args.device_command == "list":
            return {"devices": [device.to_dict() for device in gateway.devices()]}
        if args.device_command == "select":
            device = gateway.connect(args.serial)
            save_selected_serial(settings.data_dir, device.serial)
            return {"selected_serial": device.serial, "status": "saved"}
        if args.device_command == "selected":
            return {"selected_serial": selected_serial(settings.data_dir), "status": "reported"}
        if args.device_command == "forget":
            (settings.data_dir / "device.json").unlink(missing_ok=True)
            return {"selected_serial": None, "status": "forgotten"}
        return {"device": gateway.connect(args.serial).to_dict(), "status": "connected"}
    if args.command == "capture":
        observation, data = gateway.capture(args.serial)
        return {"observation": observation.to_dict(), "recognition": "not_requested", "path": str(save_capture(settings.data_dir, observation, data, args.output)), "input_sent": False}
    if args.command == "vision":
        return dispatch_vision(args, gateway)
    if args.command == "geometry":
        x, y = Region(*args.roi).to_pixel(*args.point, FrameGeometry(*args.frame))
        return {"pixel": {"x": x, "y": y}, "input_sent": False}
    raise AssertionError("Неизвестная команда")


def dispatch_vision(args, gateway):
    from .vision import detector
    from .vision.classifier import TinyMLP
    from .vision.tracker import Tracker
    if args.vision_command == "train":
        from .vision.training import train_manifest
        return train_manifest(args.manifest, args.output_model)
    if args.vision_command == "inspect" and args.raw:
        if args.model or args.overlay or args.save_frame:
            raise ValueError("--raw несовместим с --model, --overlay и --save-frame; используйте capture.")
        observation, _ = gateway.capture(args.serial)
        return {"observation": observation.to_dict(), "recognition": "not_requested", "input_sent": False}
    model = TinyMLP.load(args.model) if args.model else None
    if args.vision_command == "evaluate":
        from .vision.evaluation import evaluate_manifest
        return evaluate_manifest(args.manifest, model, args.min_confidence)
    if args.vision_command == "watch":
        if not 2 <= args.frames <= 30 or not .2 <= args.interval <= 10:
            raise ValueError("Нужно 2–30 кадров и интервал от 0.2 до 10 секунд.")
        serial = gateway.connect(args.serial).serial
        tracker = Tracker()
        frames = []
        for i in range(args.frames):
            if i:
                time.sleep(args.interval)
            obs, data = gateway.capture(serial)
            timestamp = time.monotonic()
            state = tracker.update(detector.analyze(detector.decode_image(data), model), timestamp)
            frames.append({"observation": obs.to_dict(), "game_state": state.to_dict()})
        return {"frames": frames, "recognition": "candidate", "input_sent": False}
    output_paths = [p for p in (args.overlay, getattr(args, "save_frame", None)) if p is not None]
    if len({p.expanduser().resolve() for p in output_paths}) != len(output_paths):
        raise CaptureError("Исходный снимок и визуализация должны иметь разные имена.")
    for path in output_paths:
        if path.suffix.lower() != ".png":
            raise CaptureError("Выходной файл должен иметь расширение .png.")
        if path.exists():
            raise CaptureError(f"Файл уже существует: {path}. Перезапись запрещена.")
    result = {"recognition": "candidate", "input_sent": False}
    if args.vision_command == "analyze":
        image = detector.load_image(args.image)
        result["image"] = str(args.image)
    else:
        observation, data = gateway.capture(args.serial)
        result["observation"] = observation.to_dict()
        image = detector.decode_image(data)
        if args.save_frame:
            result["path"] = str(save_capture(gateway.settings.data_dir, observation, data, args.save_frame))
    state = detector.analyze(image, model)
    result["game_state"] = state.to_dict()
    if args.overlay:
        if args.overlay.suffix.lower() != ".png":
            raise ValueError("Визуализация должна иметь расширение .png.")
        ok, data = detector.cv2.imencode(".png", detector.overlay(image, state))
        if not ok:
            raise ValueError("Не удалось создать PNG.")
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        try:
            with args.overlay.open("xb") as file:
                file.write(data.tobytes())
        except FileExistsError as exc:
            raise CaptureError(f"Файл уже существует: {args.overlay}. Перезапись запрещена.") from exc
        result["overlay"] = str(args.overlay)
    return result


def render_state(state):
    def level(f):
        return str(f["level"]) if f and f["level"] is not None else "?"
    screen = "Fruit Merge (кандидат)" if state["screen"] == "fruit_merge_candidate" else "Неизвестный"
    stable = {None: "ещё не проверена", True: "подтверждена по 3 кадрам", False: "не подтверждена"}[state["stable"]]
    motion = {None: "ещё не проверена", True: "видимые объекты не движутся", False: "не подтверждена"}[state["motion_stable"]]
    return [
        f"Экран: {screen}; {state['width']} × {state['height']}",
        f"Профиль: {state.get('profile_id') or '?'} v{state.get('profile_version') or '?'}; область: {state.get('content_rect')}",
        f"Счёт: {state['score'] if state['score'] is not None else '?'}; рекорд: {state['record'] if state['record'] is not None else '?'}",
        f"Фрукты на поле: {len(state['fruits'])}; уровни: " + ", ".join(level(f) for f in state["fruits"]),
        f"Текущий: {level(state['current'])}; очередь: " + ", ".join(level(f) for f in state["next_queue"]),
        f"Оценка уверенности: {state['confidence']:.2f}; стабильность: {stable}",
        f"Неподвижность наблюдаемых объектов: {motion}",
        *(f"Предупреждение: {w}" for w in state["warnings"]),
    ]


def render_human(command: str, result: dict) -> str:
    if command == "experience":
        from .experience.cli import render
        return render(result)
    if command == "agent":
        from .agent.cli import render
        return render(result)
    if command == "learn":
        from .learning.cli import render
        return render(result)
    if command == "sim":
        from .sim.cli import render_report
        return render_report(result)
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
        if ml.get("status")=="timeout":
            lines.append(f"Проверка не завершилась за {ml.get('timeout_s','?')} с; это не доказывает отсутствие CUDA. Повторите doctor --ml-timeout 300.")
        if ml.get("device"):
            lines.append(f"GPU: {ml['device']}")
        if ml.get("error"):
            lines.append(f"Ошибка ML: {ml['error']}")
        lines.append(f"Подтверждённое вычислительное устройство: {result['compute']}")
        return "\n".join(lines)
    if "devices" in result:
        return "\n".join(f"{device['serial']}\t{device['state']}\t{device['attributes'].get('model', '')}" for device in result["devices"]) or "Устройства ADB не найдены."
    if "selected_serial" in result:
        if result["selected_serial"] is None:
            return "Основное устройство не выбрано."
        return f"Основное устройство: {result['selected_serial']}" + (" (выбор сохранён локально)." if result["status"] == "saved" else ".")
    if "device" in result:
        return f"Устройство {result['device']['serial']} доступно. Настройки не изменены."
    if "by_source" in result:
        return json.dumps(result,ensure_ascii=False,indent=2)
    if "frames" in result:
        return "\n".join(line for i, frame in enumerate(result["frames"], 1) for line in [f"Кадр {i}", *render_state(frame["game_state"])]) + "\nВвод не отправлен."
    if "game_state" in result:
        lines = render_state(result["game_state"])
        if "path" in result:
            lines.append(f"Исходный кадр: {result['path']}")
        if "overlay" in result:
            lines.append(f"Визуализация: {result['overlay']}")
        return "\n".join(lines + ["Ввод не отправлен."])
    if "model" in result:
        return f"Модель: {result['model']}\nОбучающих образцов: {result['train_samples']}; проверочных: {result['validation_samples']}\nТочность классификации проверочных образцов: {result['validation_accuracy']:.1%}\nВвод не отправлен."
    if "observation" in result:
        obs = result["observation"]
        lines = [f"Кадр {obs['observation_id']}", f"Устройство: {obs['serial']}", f"Размер: {obs['geometry']['width']} × {obs['geometry']['height']}", f"PNG: {obs['capture_bytes']} байт", f"SHA-256: {obs['sha256']}", "Распознавание не запрошено; действия не отправляются."]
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
        code=result["exit_code"] if args.command=="agent" and args.agent_command=="run" else 0
        if journal:
            journal.record("cli", "warning" if code else "info", "Команда завершена", {"command": args.command, "result": result, "code": code})
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render_human(args.command, result))
        return code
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
