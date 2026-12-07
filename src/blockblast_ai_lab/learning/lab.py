"""Длительное обучение, фиксированная валидация и контроль диска."""
from collections import deque
import json
import math
import sys
import time

import torch

from .checkpoints import _json,load_checkpoint,load_manifest,run_lock,save_generation
from .evaluation import evaluate,validate_protocol
from .storage import compact,generations,usage
from .trainer import Trainer


DEFAULT_PROTOCOL={"seed":1000100000,"episodes":5,"turns":80}


def protocol(root,args=None,trainer=None):
    path=root/"validation.json"
    overrides={} if args is None else {key:getattr(args,"eval_"+key) for key in DEFAULT_PROTOCOL
                                        if getattr(args,"eval_"+key) is not None}
    if path.exists():
        p=json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(p,dict):raise ValueError("Некорректный протокол валидации.")
        if any(p.get(key)!=value for key,value in overrides.items()):
            raise ValueError("Протокол валидации уже закреплён за каталогом; не смешивайте разные выборки.")
    else:
        p={**DEFAULT_PROTOCOL,**overrides}
    if (not isinstance(p,dict) or set(p)!=set(DEFAULT_PROTOCOL) or
        any(type(v) is not int for v in p.values()) or not 1<=p["episodes"]<=30
        or not 1<=p["turns"]<=300 or not 0<=p["seed"]<=2**63-p["episodes"]):
        raise ValueError("Некорректный протокол валидации.")
    from .final_test import check_selection
    check_selection(root,p)
    if trainer is not None:validate_protocol(trainer,p["seed"],p["episodes"],p["turns"],future_episodes=trainer.config.rollout_steps)
    if args is not None and not path.exists():_json(path,p)
    return p


def report_path(root,gen):
    return root/f"validation-{gen:08d}.json"


def read_report(root,manifest,p):
    path=report_path(root,manifest["generation"])
    if not path.exists():return None
    r=json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(r,dict) or r.get("generation")!=manifest["generation"]
        or r.get("checkpoint_sha256")!=manifest["sha256"] or r.get("protocol")!=p):
        raise ValueError(f"Несогласованный отчёт валидации: {path.name}.")
    try:
        if not math.isfinite(r["summary"]["neural"]["mean_score"]):raise ValueError("Неконечный результат.")
    except (KeyError,TypeError) as exc:raise ValueError("Некорректный отчёт валидации.") from exc
    return r


def record_validation(root,trainer,manifest,p):
    existing=read_report(root,manifest,p)
    if existing is not None:return existing
    result=evaluate(trainer,p["seed"],p["episodes"],p["turns"])
    result.update(generation=manifest["generation"],checkpoint_sha256=manifest["sha256"],
                  protocol=p,device=str(trainer.device),purpose="selection_validation")
    _json(report_path(root,manifest["generation"]),result)
    score=result["summary"]["neural"]["mean_score"]
    print(f"Валидация поколения {manifest['generation']}: {score:.1f} очков; против heuristic {result['neural_vs']['heuristic']['mean']:+.1f}.",file=sys.stderr,flush=True)
    return result


def history(root,limit=20):
    if not 1<=limit<=1000:raise ValueError("История: 1–1000 поколений.")
    latest=load_manifest(root)
    p=protocol(root) if (root/"validation.json").exists() else None
    best=None;rows=deque(maxlen=limit);all_gens=generations(root)
    for gen in all_gens:
        m=load_manifest(root,gen,verify=False)
        r=read_report(root,m,p) if p else None
        row={key:m[key] for key in ("generation","previous_generation","steps","updates","completed_episodes","metrics","device")}
        row["archived"]=not (root/m["checkpoint"]).is_file() and (root/(m["checkpoint"]+".gz")).is_file()
        row["validation_score"]=r["summary"]["neural"]["mean_score"] if r else None
        if r:
            row["validation_vs_heuristic"]=r["neural_vs"]["heuristic"]["mean"]
            if best is None or row["validation_score"]>best["validation_score"]:
                best={key:row[key] for key in ("generation","validation_score","validation_vs_heuristic")}
        rows.append(row)
    # Лучший результат — указатель на существующее целое поколение, а не замена latest.
    if best:load_manifest(root,best["generation"])
    return {"kind":"history","run_dir":str(root),"latest_generation":latest["generation"],"best":best,
            "protocol":p,"generations":len(all_gens),"rows":list(rows),"storage":usage(root),"input_sent":False}


def run(args,device):
    if not 0<=args.updates<=1000000 or not 1<=args.eval_every<=10000 or not 1<=args.keep_raw<=1000:
        raise ValueError("Некорректные лимиты лаборатории.")
    if not 0<=args.max_minutes<=100000 or not 0<=args.min_free_mib<=1000000 or not 0<=args.max_storage_mib<=1000000:
        raise ValueError("Некорректные ограничения времени или диска.")
    root=args.run_dir
    start=time.monotonic();cpu_start=time.process_time();completed=0;archived=0;gained=0;reason="update_limit"
    with run_lock(root):
        m,state=load_checkpoint(root)
        base=m["generation"];base_updates=m["updates"]
        trainer=Trainer.restore(state,device)
        if args.curriculum is not None:trainer.curriculum=args.curriculum
        p=protocol(root,args,trainer)
        if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
        def bound():
            if args.max_minutes and time.monotonic()-start>=args.max_minutes*60:return "time_limit"
            space=usage(root)
            if space["free_bytes"]<args.min_free_mib*2**20:return "free_disk_limit"
            if args.max_storage_mib and space["total_bytes"]>=args.max_storage_mib*2**20:return "storage_limit"
            return None
        def compress_old():
            nonlocal archived,gained
            if args.no_archive:return
            r=compact(root,args.keep_raw);archived+=r["archived"];gained+=r["saved_bytes"]
        try:
            # При возобновлении завершает недостающую оценку текущего поколения.
            compress_old()
            if stopped:=bound():reason=stopped
            else:
                record_validation(root,trainer,m,p)
                while args.updates==0 or completed<args.updates:
                    if stopped:=bound():reason=stopped;break
                    from .final_test import check_training
                    check_training(root,trainer,future_episodes=trainer.config.rollout_steps)
                    validate_protocol(trainer,p["seed"],p["episodes"],p["turns"],future_episodes=trainer.config.rollout_steps)
                    metrics,experience=trainer.ppo()
                    m=save_generation(root,trainer,experience,m["generation"])
                    completed+=1
                    seconds=max(metrics["elapsed_s"],1e-9)
                    print(f"Поколение {m['generation']}: PPO {trainer.updates}, всего {trainer.steps} действий, "
                          f"{metrics['steps']/seconds:.1f} действий/с, эпизодов {trainer.completed_episodes}, "
                          f"ранги {trainer.env.config.spawn_levels}, entropy={metrics['entropy']:.4f}.",file=sys.stderr,flush=True)
                    compress_old()
                    if stopped:=bound():reason=stopped;break
                    if trainer.updates%args.eval_every==0 or (args.updates and completed==args.updates):
                        record_validation(root,trainer,m,p)
        except KeyboardInterrupt:
            reason="interrupted"
            print("Остановлено: частично выполненное обновление не сохраняется; committed поколения доступны.",file=sys.stderr,flush=True)
        report=history(root,20)
        report.update(kind="loop",start_generation=base,updates_completed=load_manifest(root)["updates"]-base_updates,
                      stop_reason=reason,elapsed_s=time.monotonic()-start,cpu_s=time.process_time()-cpu_start,
                      archived=archived,saved_bytes=gained,device=str(device))
        if device.type=="cuda":
            report["gpu"]={"name":torch.cuda.get_device_name(device),"allocated_bytes":torch.cuda.memory_allocated(device),
                           "reserved_bytes":torch.cuda.memory_reserved(device),"peak_allocated_bytes":torch.cuda.max_memory_allocated(device),
                           "total_bytes":torch.cuda.get_device_properties(device).total_memory}
        return report


def render(result):
    if result["kind"]=="compact":
        return f"Архивировано: {result['archived']}; экономия {result['saved_bytes']/2**20:.2f} МиБ. Все поколения и опыт сохранены."
    lines=[f"Каталог: {result['run_dir']}; последнее поколение: {result['latest_generation']}; всего: {result['generations']}."]
    if result["kind"]=="loop":
        reasons={"update_limit":"лимит обновлений","time_limit":"лимит времени","free_disk_limit":"резерв свободного диска","storage_limit":"лимит каталога","interrupted":"остановка пользователем"}
        lines.append(f"Остановка: {reasons[result['stop_reason']]}; обновлений: {result['updates_completed']}; время: {result['elapsed_s']:.1f} с; устройство: {result['device']}.")
        lines.append(f"Архивировано: {result['archived']}; экономия {result['saved_bytes']/2**20:.2f} МиБ.")
        if gpu:=result.get("gpu"):
            lines.append(f"GPU: {gpu['name']}; пик выделенной PyTorch VRAM: {gpu['peak_allocated_bytes']/2**20:.1f} МиБ; зарезервировано: {gpu['reserved_bytes']/2**20:.1f} МиБ.")
    if best:=result["best"]:
        lines.append(f"Лучшее по фиксированной валидации: поколение {best['generation']}, {best['validation_score']:.1f} очков; против heuristic {best['validation_vs_heuristic']:+.1f}.")
    for row in result["rows"]:
        score="—" if row["validation_score"] is None else f"{row['validation_score']:.1f}"
        lines.append(f"  G{row['generation']} ← {row['previous_generation'] or '—'}: PPO {row['updates']}, шагов {row['steps']}, валидация {score}"+(" [архив]" if row["archived"] else ""))
    s=result["storage"]
    lines.append(f"Хранилище: {s['total_bytes']/2**20:.2f} МиБ; опыт: {s['experience_bytes']/2**20:.2f} МиБ; свободно: {s['free_bytes']/2**30:.2f} ГиБ.")
    lines.append("Валидационная выборка используется для отбора, не является независимым финальным тестом. Ввод на телефон не отправлен.")
    return "\n".join(lines)
