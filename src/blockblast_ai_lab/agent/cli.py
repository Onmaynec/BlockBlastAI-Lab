"""Команды агента. Ввод только в run --execute с явным пакетом."""
from pathlib import Path
from .session import read_status,request_stop
from ..devices.adb import valid_package


def add_parser(commands):
    agent=commands.add_parser("agent",help="Наблюдение, планирование и экспериментальный автопилот.")
    sub=agent.add_subparsers(dest="agent_command",required=True)
    inspect=sub.add_parser("inspect",help="Определить активный пакет и проверить стабильность игры (без ввода).")
    run=sub.add_parser("run",help="План нейросети; --execute явно включает ввод.")
    for p in (inspect,run):
        p.add_argument("--serial",help="Конкретное устройство; иначе сохранённое.")
        p.add_argument("--vision-model",type=Path,help="Локальный цветовой классификатор.")
        p.add_argument("--wait",type=float,default=20.,help="Лимит ожидания стабильного состояния, секунд (1–120).")
        p.add_argument("--interval",type=float,default=.4,help="Пауза между кадрами, секунд.")
        p.add_argument("--min-confidence",type=float,default=.60,help="Минимум уверенности (0.60–1).")
    inspect.add_argument("--save-frame",type=Path,help="Сохранить последний фактический кадр, даже если агент не готов.")
    inspect.add_argument("--overlay",type=Path,help="Новый PNG с разметкой последнего кадра.")
    run.add_argument("--run-dir",type=Path,required=True,help="Каталог обученной модели.")
    run.add_argument("--generation",default="latest",help="latest, best (валидация) или номер поколения.")
    run.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    run.add_argument("--threads",type=int,default=2)
    run.add_argument("--package",help="Точный пакет активного приложения из agent inspect; обязателен для ввода.")
    run.add_argument("--execute",action="store_true",help="Разрешить реальный ввод на выбранном устройстве.")
    run.add_argument("--steps",type=int,default=1,help="Лимит подтверждённых ходов; 0 — до остановки.")
    run.add_argument("--max-minutes",type=int,default=0,help="Мягкий лимит времени; 0 — без ограничения.")
    run.add_argument("--gesture",choices=("tap","swipe"),default="tap",help="Экспериментальный способ сброса.")
    run.add_argument("--max-frame-age",type=float,default=5.,help="Максимальный возраст кадра перед вводом, секунд.")
    run.add_argument("--session-dir",type=Path,help="Корневой каталог локальных сессий.")
    run.add_argument("--max-session-mib",type=int,default=256,help="Мягкий лимит каталога; 0 — без ограничения.")
    run.add_argument("--min-free-mib",type=int,default=128,help="Резерв свободного диска.")
    run.add_argument("--save-frames",action="store_true",help="Сохранять PNG всех шагов (по умолчанию только при критической остановке).")
    run.add_argument("--no-diagnostic-images",action="store_true",help="Не сохранять PNG/разметку при критической остановке.")
    recover=sub.add_parser("recover",help="Сверка неопределённой сессии; без повторного ввода.")
    recover.add_argument("--session",type=Path,required=True,help="Каталог предыдущей сессии.")
    recover.add_argument("--serial",help="Serial (обязателен, если status.json повреждён).")
    recover.add_argument("--acknowledge",action="store_true",help="После ручного осмотра телефона подтвердить новую стабильную позицию.")
    recover.add_argument("--vision-model",type=Path,help="Локальный цветовой классификатор.")
    recover.add_argument("--wait",type=float,default=20.,help="Лимит ожидания стабильного состояния, секунд (1–120).")
    recover.add_argument("--interval",type=float,default=.4,help="Пауза между кадрами, секунд.")
    recover.add_argument("--min-confidence",type=float,default=.60,help="Минимум уверенности (0.60–1).")
    for command,help_text in (("status","Последний записанный статус."),("stop","Запросить остановку текущей сессии."),("panel","Компактная панель поверх окон с кнопкой Stop.")):
        p=sub.add_parser(command,help=help_text)
        p.add_argument("--session",type=Path,required=True,help="Каталог конкретной сессии, напечатанный агентом.")


def dispatch(args,settings,gateway):
    if args.agent_command=="status":return {"kind":"status",**read_status(args.session)}
    if args.agent_command=="stop":return {"kind":"stop",**request_stop(args.session)}
    if args.agent_command=="panel":
        from .panel import show
        show(args.session)
        return {"kind":"status",**read_status(args.session)}
    if not 1<=args.wait<=120 or not .1<=args.interval<=3 or not .60<=args.min_confidence<=1:
        raise ValueError("Некорректные интервалы или уверенность.")
    from ..vision.classifier import TinyMLP
    from .controller import inspect,run_session
    classifier=TinyMLP.load(args.vision_model) if args.vision_model else None
    if args.agent_command=="recover":
        from .recovery import RecoveryGuard
        from ..core.errors import RecoveryRequired
        from ..core.locks import device_lock
        from .recovery import evidence
        serial=evidence(args.session)["serial"]
        if args.serial and serial and args.serial!=serial:
            raise RecoveryRequired("Serial не совпадает с предыдущей сессией.")
        serial=args.serial or serial
        if not isinstance(serial,str) or not serial:
            raise ValueError("Укажите --serial для восстановления повреждённой сессии.")
        with device_lock(serial):
            guard=RecoveryGuard(serial)
            report=guard.report(args.session)
            result={"kind":"recovery",**report,"acknowledged":False,"input_sent":False}
            if args.acknowledge and report["requires_recovery"]:
                observation=inspect(gateway,serial,classifier,args.wait,args.interval,args.min_confidence)
                if observation["serial"]!=serial or observation["package"]!=report["package"]:
                    raise RecoveryRequired("Для сверки откройте прежний пакет на том же устройстве.")
                if not observation["ready"]:
                    raise RecoveryRequired("Новая позиция не подтверждена. "+str(observation["reason"]))
                guard.acknowledge(args.session,report,observation)
                result.update(acknowledged=True,requires_recovery=False,observation=observation["observation"],
                              game_state=observation["game_state"],timings_ms=observation["timings_ms"])
            return result
    if args.agent_command=="inspect":
        return inspect(gateway,args.serial,classifier,args.wait,args.interval,args.min_confidence,args.save_frame,args.overlay)
    if args.execute and not valid_package(args.package):
        raise ValueError("Для ввода нужен точный --package из agent inspect.")
    if args.package is not None and not valid_package(args.package):
        raise ValueError("Некорректный пакет приложения.")
    if not args.execute and args.steps!=1:raise ValueError("Без --execute выполняется только один план.")
    from .policy import Policy
    from .recovery import RecoveryGuard
    from ..core.config import default_data_dir
    from ..core.locks import device_lock
    device=gateway.connect(args.serial)
    root=args.session_dir or settings.data_dir/"agent"
    with device_lock(device.serial):
        guard=RecoveryGuard(device.serial) if args.execute else None
        if guard is not None:
            guard.require_clear((root,settings.data_dir/"agent",default_data_dir()/"agent"))
        # Модель неизменяема внутри сессии. После загрузки заново проверяем
        # именно первоначальный serial и транспорт, не переключаем устройство.
        policy=Policy(args.run_dir,args.generation,args.device,args.threads)
        live=gateway.pinned(device,execute=args.execute)
        live.verify_transport()
        package=live.foreground_package(device.serial)
        if args.package is not None and package!=args.package:
            raise ValueError("Активное приложение не совпадает с указанным --package.")
        return {"kind":"session",**run_session(live,device.serial,package,policy,classifier,
                    root,args.execute,args.steps,args.wait,args.interval,
                    args.min_confidence,args.gesture,args.max_frame_age,args.save_frames,args.max_minutes,args.max_session_mib,args.min_free_mib,
                    diagnostic_images=not args.no_diagnostic_images,recovery=guard)}



def diagnostic_lines(d):
    if not d:return []
    anchor=d.get("anchor")
    lines=[f"Якоря экрана: {anchor:.2f}." if anchor is not None else "Якоря экрана: не измерены.",
           "Стабильность для агента: "+("подтверждена по 3 кадрам." if d.get("agent_stable") else "не подтверждена."),
           f"Проверенная очередь: {d['trusted_queue']} из {d['queue_seen']}; дополнительные геометрические подтверждения: {len(d['corroborated_board'])}."]
    lines.extend("  Низкая оценка: "+s for s in d["low_objects"])
    return lines


def render(result):
    if result["kind"]=="recovery":
        lines=[f"Сессия: {result['session']}",f"Устройство: {result['serial']}; пакет: {result['package']}.",
               "Журнал: "+(", ".join(result["problems"]) or "согласован."),
               "Сверка: "+("выполнена; прежний ход не считается подтверждённым." if result["acknowledged"]
                            else "требуется; осмотрите телефон и повторите с --acknowledge." if result["requires_recovery"]
                            else "не требуется."),
               "Ввод не отправлен."]
        if result.get("game_state"):
            from ..cli import render_state
            lines.extend(render_state(result["game_state"]))
        return "\n".join(lines)
    if result["kind"]=="inspect":
        from ..cli import render_state
        return "\n".join([f"Устройство: {result['serial']}; пакет: {result['package']}.",
                           "Готовность к планированию: "+("да" if result["ready"] else "нет"),
                           *render_state(result["game_state"]),*diagnostic_lines(result.get("diagnostics")),*(["Причина: "+result["reason"]] if result["reason"] else []),
                           *(["Кадр: "+result["frame"]] if "frame" in result else []),
                           *(["Разметка: "+result["overlay"]] if "overlay" in result else []),
                           *([f"Задержки, мс: {result['timings_ms']}"] if result.get("timings_ms") else []),
                           "Ввод не отправлен."])
    if result["kind"]=="stop":
        return f"Сессия: {result['session']}. "+("Запрошена остановка." if result["stop_requested"] else "Уже завершена.")
    plan=result.get("plan");model=result.get("model",{})
    phase={"starting":"запуск","observing":"наблюдение","planned":"план","sending":"отправка","awaiting_result":"ожидание","confirmed":"подтверждено","stopped":"остановлен"}.get(result["phase"],result["phase"])
    lines=[f"Сессия: {result['session']}",f"Модель: G{model.get('generation','?')}; {model.get('device','?')}.",
           f"Режим: {'ввод' if result['execute'] else 'без ввода'}; статус: {phase}.",
           f"Попыток: {result['attempted']}; отправлено: {result.get('submitted',0)}; подтверждено: {result['confirmed']}; счёт: {result.get('score')}."]
    if plan:lines.append(f"План: {plan['gesture']} ({plan['x']}, {plan['y']}), действий после геометрического фильтра: {plan['safe_candidates']}.")
    if result.get("reason"):lines.append("Причина: "+result["reason"])
    if result.get("stop_reason") is not None:lines.append(f"Код причины: {result['stop_reason']}; код завершения: {result['exit_code']}.")
    lines.extend(diagnostic_lines(result.get("last_diagnostics")))
    if result.get("input_uncertain"):lines.append("ВНИМАНИЕ: результат последней попытки неизвестен. Повторный ввод не выполнялся. Для нового запуска требуется agent recover --session с ручной сверкой.")
    elif not result.get("input_sent"):lines.append("Ввод не отправлен.")
    return "\n".join(lines)
