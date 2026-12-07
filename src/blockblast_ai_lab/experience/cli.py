"""Команды реестра доступны без PyTorch и без ADB."""
from pathlib import Path
import json


def add_parser(commands):
    experience=commands.add_parser("experience",help="Проверка, реестр, офлайн-адаптация и сравнение опыта.")
    sub=experience.add_subparsers(dest="experience_command",required=True)
    imp=sub.add_parser("import",help="Импорт завершённой сессии с PNG и журналом.")
    imp.add_argument("--session",required=True,type=Path)
    imp.add_argument("--split",required=True,choices=("train","validation","test"))
    imp.add_argument("--split-by",choices=("device","party"),default="device",help="Разделение по устройствам; party только для независимых партий на одном телефоне.")
    imp.add_argument("--party-id",help="Анонимный ID партии, одинаковый для всех её сессий.")
    review=sub.add_parser("review",help="Зафиксировать ручную проверку подтверждённых ходов.")
    review.add_argument("--session",required=True,type=Path)
    review.add_argument("--review",required=True,type=Path)
    status=sub.add_parser("status",help="Проверить реестр и подсчитать пригодные записи.")
    compare=sub.add_parser("compare",help="Сравнить симулятор с test-переходами; калибровка только по train.")
    adapt=sub.add_parser("adapt",help="Офлайн-имитация действий в отдельном каталоге модели.")
    evaluate=sub.add_parser("evaluate",help="Оценить согласие действий с независимым test.")
    for p in (imp,review,status,compare,adapt,evaluate):
        p.add_argument("--registry",required=True,type=Path)
    for p in (imp,status,compare,adapt,evaluate):
        p.add_argument("--source",choices=("real","synthetic"),required=True,help="Явно указанный источник, без смешивания.")
    for p in (adapt,evaluate):
        p.add_argument("--run-dir",required=True,type=Path)
        p.add_argument("--generation",type=int)
        p.add_argument("--device",choices=("auto","cpu","cuda"),default="cpu")
        p.add_argument("--threads",type=int,default=2)
    adapt.add_argument("--output-run",required=True,type=Path)
    adapt.add_argument("--epochs",type=int,default=2)
    adapt.add_argument("--lr",type=float,default=.0001)


def dispatch(a):
    from .registry import import_session,review_session,approved,load_registry
    from ..core.locks import run_lock
    if a.experience_command=="import":
        return import_session(a.registry,a.session,a.split,a.source,a.split_by,a.party_id)
    if a.experience_command=="review":
        return review_session(a.registry,a.review,a.session)
    if a.experience_command=="status":
        with run_lock(a.registry,busy_message="Реестр опыта занят."):
            meta,_=load_registry(a.registry)
            splits={s:approved(a.registry,a.source,s)[1] for s in ("train","validation","test")}
        return {"source":a.source,"split_unit":meta["split_unit"],"splits":splits,"input_sent":False}
    if a.experience_command=="compare":
        from .comparison import compare
        return compare(a.registry,a.source)
    try:import torch
    except ImportError as exc:raise ValueError("Для адаптации нужен PyTorch.") from exc
    from ..learning.trainer import select_device
    from .adaptation import adapt,test_model
    if not 1<=a.threads<=16:raise ValueError("Потоки: 1–16.")
    torch.set_num_threads(a.threads)
    device,_=select_device(a.device)
    if a.experience_command=="adapt":
        return adapt(a.registry,a.run_dir,a.generation,a.output_run,a.source,device,a.epochs,a.lr)
    return test_model(a.registry,a.run_dir,a.generation,a.source,device)


def render(result):
    return json.dumps(result,ensure_ascii=False,indent=2)
