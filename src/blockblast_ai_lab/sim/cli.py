"""Команды лабораторной арены; ADB не используется."""
from pathlib import Path
from .environment import ArenaConfig, ParticleArena
from .experiments import compare, read_json, run_episode, verify_replay, write_json
from .policies import POLICIES


def add_parser(commands):
    sim=commands.add_parser("sim",help="Автономная абстрактная тренировочная арена.")
    sub=sim.add_subparsers(dest="sim_command",required=True)
    run=sub.add_parser("run",help="Запустить или продолжить один лабораторный эпизод.")
    run.add_argument("--policy",choices=POLICIES,default="heuristic",help="Фиксированная стратегия.")
    run.add_argument("--seed",type=int,help="Seed начального генератора (по умолчанию 42).")
    run.add_argument("--turns",type=int,help="Лимит ходов эпизода (по умолчанию 160).")
    run.add_argument("--steps",type=int,help="Остановить запуск после указанного числа действий, не завершая эпизод.")
    run.add_argument("--resume",type=Path,help="Продолжить сохранённый снимок.")
    run.add_argument("--save-snapshot",type=Path,help="Сохранить конечное состояние и RNG в новом JSON.")
    run.add_argument("--replay",type=Path,help="Сохранить полный структурированный повтор в новом JSON.")
    run.add_argument("--render",type=Path,help="Сохранить схематичный PNG арены.")
    comp=sub.add_parser("compare",help="Сравнить случайную и геометрическую стратегии по общим seed.")
    comp.add_argument("--seed",type=int,default=42)
    comp.add_argument("--episodes",type=int,default=5,help="Количество пар эпизодов (1–30).")
    comp.add_argument("--turns",type=int,default=80,help="Лимит действий в эпизоде (1–300).")
    comp.add_argument("--output",type=Path,help="Новый JSON-отчёт.")
    replay=sub.add_parser("replay",help="Проверить структуру и воспроизвести все переходы.")
    replay.add_argument("--file",type=Path,required=True)
    inspect=sub.add_parser("inspect",help="Показать сохранённый снимок без действий.")
    inspect.add_argument("--snapshot",type=Path,required=True)
    inspect.add_argument("--render",type=Path)


def _check_outputs(paths):
    paths=[path for path in paths if path is not None]
    if len({p.expanduser().resolve() for p in paths})!=len(paths):
        raise ValueError("Выберите отдельные имена файлов для каждого результата.")
    for path in paths:
        if path.exists():raise ValueError(f"Файл уже существует: {path}. Перезапись запрещена.")


def dispatch(args):
    command=args.sim_command
    if command=="compare":
        _check_outputs([args.output])
        report=compare(args.seed,args.episodes,args.turns)
        if args.output:
            write_json(args.output,report)
            report["output"]=str(args.output)
        return report
    if command=="replay":
        return verify_replay(read_json(args.file))
    if command=="inspect":
        _check_outputs([args.render])
        arena=ParticleArena.from_snapshot(read_json(args.snapshot))
        report={"observation":arena.observe(),"total_reward":arena.total_reward,"input_sent":False}
        if args.render:
            from .render import write_render
            write_render(args.render,report["observation"])
            report["render"]=str(args.render)
        return report
    _check_outputs([args.save_snapshot,args.replay,args.render])
    if args.resume:
        if args.seed is not None or args.turns is not None:
            raise ValueError("При возобновлении seed и лимит берутся из снимка.")
        arena=ParticleArena.from_snapshot(read_json(args.resume))
    else:
        turns=args.turns if args.turns is not None else 160
        if not 1<=turns<=1000:raise ValueError("Лимит эпизода: 1–1000 ходов.")
        arena=ParticleArena(ArenaConfig(max_turns=turns),args.seed if args.seed is not None else 42)
    if args.render and args.render.suffix.lower()!=".png":raise ValueError("Чертёж сохраняется как PNG.")
    report,replay=run_episode(arena,args.policy,steps=args.steps,record=args.replay is not None)
    if args.save_snapshot:
        write_json(args.save_snapshot,arena.snapshot());report["snapshot"]=str(args.save_snapshot)
    if args.replay:
        write_json(args.replay,replay);report["replay"]=str(args.replay)
    if args.render:
        from .render import write_render
        write_render(args.render,report["observation"]);report["render"]=str(args.render)
    return report


def render_report(result):
    if "verified" in result:
        return f"Повтор проверен: {result['actions']} действий; ход {result['turn']}; счёт {result['score']}. Ввод не отправлен."
    if "summary" in result:
        lines=[f"Сравнение: {result['episodes']} пар эпизодов, лимит {result['turn_limit']}."]
        for name,label in (("random","Случайная"),("heuristic","Геометрическая")):
            s=result["summary"][name]
            lines.append(f"{label}: средний счёт {s['mean_score']:.1f}, медиана {s['median_score']:.1f}, диапазон {s['min_score']}–{s['max_score']}, ходов {s['mean_turns']:.1f}, {s['actions_per_second']:.1f} действий/с.")
        d=result["paired_difference"]
        lines.append(f"Разница: {d['mean']:+.1f}; победы/ничьи/поражения геометрической: {d['wins']}/{d['ties']}/{d['losses']}.")
        if "output" in result:lines.append(f"Отчёт: {result['output']}")
        return "\n".join(lines+["Это лабораторные очки; на телефоне ввод не отправлен."])
    obs=result["observation"]
    reasons={None:"активен","paused":"приостановлен","turn_limit":"лимит ходов","spawn_blocked":"нет места для размещения","overflow":"переполнение","unsettled":"лимит расчёта физики"}
    lines=["Лабораторная арена (не телефон).",f"Ход: {obs['turn']}; счёт: {obs['score']}; частиц: {len(obs['particles'])}; статус: {reasons.get(result.get('reason',obs.get('reason')),'неизвестно')}.",
           f"Текущий ранг: {obs['current']}; очередь: "+", ".join(map(str,obs["next_queue"])),
           f"Заполнение: {obs['occupancy']:.1%}; высота: {obs['stack_height']:.3f}; максимальное пересечение: {obs['max_penetration']:.4f}."]
    if "actions_per_second" in result:
        lines.append(f"Стратегия: {result['policy']}; действий: {result['actions']}; слияний: {result['merges']}; скорость: {result['actions_per_second']:.1f} действий/с.")
    for key,label in (("snapshot","Снимок"),("replay","Повтор"),("render","Чертёж")):
        if key in result:lines.append(f"{label}: {result[key]}")
    return "\n".join(lines+["Ввод не отправлен."])
