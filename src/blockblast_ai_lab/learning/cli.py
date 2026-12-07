"""Русскоязычный интерфейс обучения; импорт PyTorch только по команде learn."""
from pathlib import Path
import sys


def add_parser(commands):
    learn=commands.add_parser("learn",help="Object Transformer, имитационное обучение и PPO.")
    sub=learn.add_subparsers(dest="learn_command",required=True)
    train=sub.add_parser("train",help="Создать обучение или продолжить последнее поколение.")
    train.add_argument("--run-dir",type=Path,required=True,help="Локальный каталог обучения.")
    train.add_argument("--resume",action="store_true",help="Продолжить последнее целостное поколение.")
    train.add_argument("--resume-generation",type=int,help="Явно продолжить более раннее поколение (требуется --resume).")
    train.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    train.add_argument("--threads",type=int,default=2,help="Потоки PyTorch CPU (1–16).")
    train.add_argument("--seed",type=int)
    train.add_argument("--turns",type=int)
    train.add_argument("--rollout-steps",type=int)
    train.add_argument("--batch-size",type=int)
    train.add_argument("--epochs",type=int)
    train.add_argument("--lr",type=float)
    train.add_argument("--updates",type=int,default=6,help="Число дополнительных обновлений PPO (0–1000).")
    train.add_argument("--bc-steps",type=int,help="Действия эксперта: 512 для нового запуска, 0 при продолжении.")
    train.add_argument("--bc-epochs",type=int,default=3)
    status=sub.add_parser("status",help="Проверить и показать сохранённое поколение.")
    status.add_argument("--run-dir",type=Path,required=True)
    status.add_argument("--generation",type=int)
    evaluate=sub.add_parser("evaluate",help="Сравнить замороженную нейросеть с базовыми стратегиями.")
    evaluate.add_argument("--run-dir",type=Path,required=True)
    evaluate.add_argument("--generation",type=int)
    evaluate.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    evaluate.add_argument("--threads",type=int,default=2)
    evaluate.add_argument("--seed",type=int,default=1000000000)
    evaluate.add_argument("--episodes",type=int,default=5)
    evaluate.add_argument("--turns",type=int,default=80)
    evaluate.add_argument("--output",type=Path)
    test=sub.add_parser("test",help="Закрепить независимый финальный тест одного замороженного поколения.")
    test.add_argument("--run-dir",type=Path,required=True)
    test.add_argument("--generation",type=int,required=True)
    test.add_argument("--device",choices=("auto","cpu","cuda"),default="cpu")
    test.add_argument("--threads",type=int,default=2)
    test.add_argument("--seed",type=int,default=2000000000)
    test.add_argument("--episodes",type=int,default=15)
    test.add_argument("--turns",type=int,default=80)
    loop=sub.add_parser("loop",help="Непрерывное PPO с оценкой, архивированием и лимитами.")
    loop.add_argument("--run-dir",type=Path,required=True)
    loop.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    loop.add_argument("--threads",type=int,default=2)
    loop.add_argument("--updates",type=int,default=100,help="Дополнительные обновления; 0 — до остановки.")
    loop.add_argument("--eval-every",type=int,default=5)
    loop.add_argument("--eval-seed",type=int)
    loop.add_argument("--eval-episodes",type=int)
    loop.add_argument("--eval-turns",type=int)
    loop.add_argument("--max-minutes",type=int,default=0,help="0 — без ограничения.")
    loop.add_argument("--min-free-mib",type=int,default=1024)
    loop.add_argument("--max-storage-mib",type=int,default=0,help="0 — без ограничения; лимит мягкий.")
    loop.add_argument("--keep-raw",type=int,default=3)
    loop.add_argument("--no-archive",action="store_true")
    curriculum=loop.add_mutually_exclusive_group()
    curriculum.add_argument("--curriculum",dest="curriculum",action="store_true",default=None)
    curriculum.add_argument("--no-curriculum",dest="curriculum",action="store_false")
    history=sub.add_parser("history",help="История поколений, лучшая валидация, состояние диска.")
    history.add_argument("--run-dir",type=Path,required=True)
    history.add_argument("--limit",type=int,default=20)
    archive=sub.add_parser("compact",help="Сжать старые checkpoints без потери байтов.")
    archive.add_argument("--run-dir",type=Path,required=True)
    archive.add_argument("--keep-raw",type=int,default=3)



def dispatch(args):
    try:
        import torch
    except ImportError as exc:
        raise ValueError('PyTorch не установлен. Установите ML-зависимости: python -m pip install -e ".[ml]".') from exc
    from .checkpoints import exists,load_checkpoint,load_manifest,run_lock,save_generation
    from .trainer import TrainConfig,Trainer,select_device
    from .model import ModelConfig
    if args.learn_command=="status":
        return {"manifest":load_manifest(args.run_dir,args.generation),"run_dir":str(args.run_dir),"input_sent":False}
    if args.learn_command=="history":
        from .lab import history
        return history(args.run_dir,args.limit)
    if args.learn_command=="compact":
        from .storage import compact
        with run_lock(args.run_dir):
            return {"kind":"compact",**compact(args.run_dir,args.keep_raw),"input_sent":False}
    if not 1<=args.threads<=16:raise ValueError("Число потоков: 1–16.")
    torch.set_num_threads(args.threads)
    device,warning=select_device(args.device)
    if warning:print("Предупреждение: "+warning,file=sys.stderr,flush=True)
    if args.learn_command=="loop":
        from .lab import run
        return run(args,device)
    if args.learn_command=="test":
        from .final_test import final_test
        with run_lock(args.run_dir):
            manifest,state=load_checkpoint(args.run_dir,args.generation)
            return final_test(args.run_dir,Trainer.restore(state,device),manifest,
                              {k:getattr(args,k) for k in ("seed","episodes","turns")})
    if args.learn_command=="evaluate":
        from .evaluation import evaluate
        from ..sim.experiments import write_json
        if args.output and args.output.exists():raise ValueError("Файл отчёта уже существует.")
        with run_lock(args.run_dir):
            manifest,state=load_checkpoint(args.run_dir,args.generation)
            trainer=Trainer.restore(state,device)
            from .final_test import record_exploratory
            record_exploratory(args.run_dir,trainer,{k:getattr(args,k) for k in ("seed","episodes","turns")})
            result=evaluate(trainer,args.seed,args.episodes,args.turns)
        result["generation"]=manifest["generation"];result["device"]=str(device)
        if args.output:write_json(args.output,result);result["output"]=str(args.output)
        return result
    if not 0<=args.updates<=1000 or not 1<=args.bc_epochs<=16:
        raise ValueError("Некорректное число обновлений.")
    bc=args.bc_steps if args.bc_steps is not None else (0 if args.resume else 512)
    if not 0<=bc<=20000:raise ValueError("BC: 0–20000 действий.")
    overrides={key:getattr(args,key) for key in ("seed","turns","rollout_steps","batch_size","epochs","lr") if getattr(args,key) is not None}
    if args.resume_generation is not None and not args.resume:raise ValueError("--resume-generation требует --resume.")
    if args.resume and overrides:raise ValueError("При --resume параметры обучения берутся из checkpoint.")
    with run_lock(args.run_dir):
        if args.resume:
            manifest,state=load_checkpoint(args.run_dir,args.resume_generation)
            trainer=Trainer.restore(state,device)
            if manifest["device"]!=str(device):print("Вычислительное устройство изменено; побитовое совпадение не гарантируется.",file=sys.stderr,flush=True)
        else:
            if exists(args.run_dir) or any(args.run_dir.glob("generation-*")):
                raise ValueError("Каталог уже содержит поколения. Используйте --resume или другой каталог.")
            trainer=Trainer(TrainConfig(**overrides),ModelConfig(),device)
            manifest=save_generation(args.run_dir,trainer,None)
        def commit(metrics,experience):
            nonlocal manifest
            manifest=save_generation(args.run_dir,trainer,experience,manifest["generation"])
            if metrics["phase"]=="bc":
                message=f"BC: {metrics['samples']} действий, loss={metrics['loss']:.4f}, точность на обучении={metrics['train_accuracy']:.1%}."
            else:
                message=f"PPO: обновление {trainer.updates}, шагов {trainer.steps}, value_loss={metrics['value_loss']:.4f}, entropy={metrics['entropy']:.4f}, счёт арены={trainer.env.score}."
            print(f"Поколение {manifest['generation']}: {message}",file=sys.stderr,flush=True)
        # Даже ручное продолжение не должно расходовать закреплённые validation-seed.
        if (args.run_dir/"validation.json").exists():
            from .lab import protocol
            from .evaluation import validate_protocol
            p=protocol(args.run_dir)
            def check(future_episodes=0,future_bc=0):
                validate_protocol(trainer,p["seed"],p["episodes"],p["turns"],future_episodes=future_episodes,future_bc=future_bc)
        else:
            def check(**kwargs):pass
        from .final_test import check_training
        if bc:
            check_training(args.run_dir,trainer,future_bc=bc)
            check(future_bc=bc)
            commit(*trainer.behavior_clone(bc,args.bc_epochs))
        for _ in range(args.updates):
            check_training(args.run_dir,trainer,future_episodes=trainer.config.rollout_steps)
            check(future_episodes=trainer.config.rollout_steps)
            commit(*trainer.ppo())
        return {"manifest":manifest,"run_dir":str(args.run_dir),"device":str(device),"gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None,"input_sent":False}


def render(result):
    if "kind" in result:
        from .lab import render as render_lab
        return render_lab(result)
    if "manifest" in result:
        m=result["manifest"]
        lines=[f"Каталог: {result['run_dir']}",f"Поколение: {m['generation']}; параметры: {m['parameters']}; устройство: {result.get('device',m['device'])}.",
               f"BC: {m['bc_samples']} действий; PPO: {m['updates']} обновлений, {m['steps']} действий; завершено эпизодов: {m['completed_episodes']}.",
               "Checkpoint и опыт проверяются по SHA-256. Ввод на телефон не отправлен."]
        if result.get("gpu"):lines.append(f"GPU: {result['gpu']}")
        return "\n".join(lines)
    lines=[f"Оценка поколения {result['generation']}: {result['episodes']} пар, лимит {result['turn_limit']}."]
    for name in ("random","heuristic","neural"):
        s=result["summary"][name];label={"random":"Случайная","heuristic":"Геометрическая","neural":"Нейросеть"}[name]
        lines.append(f"{label}: средний счёт {s['mean_score']:.1f}, медиана {s['median_score']:.1f}, диапазон {s['min_score']}–{s['max_score']}.")
    for policy,d in result["neural_vs"].items():lines.append(f"Нейросеть против {policy}: {d['mean']:+.1f}, победы/ничьи/поражения {d['wins']}/{d['ties']}/{d['losses']}.")
    if "output" in result:lines.append(f"Отчёт: {result['output']}")
    return "\n".join(lines+["Лабораторная оценка. Ввод на телефон не отправлен."])
