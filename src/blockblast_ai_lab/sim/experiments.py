"""Повторяемые эпизоды, сравнение стратегий и проверка структурированного повтора."""
from pathlib import Path
import hashlib
import json
import math
import os
import statistics
import time

from .environment import ParticleArena, ArenaConfig
from .policies import POLICIES, choose_action


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def read_json(path: Path):
    if path.stat().st_size>64*1024*1024:
        raise ValueError("Файл превышает лимит 64 МиБ.")
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path,value):
    data=canonical(value)
    if len(data.encode("utf-8"))>64*1024*1024:
        raise ValueError("Файл превышает лимит 64 МиБ.")
    path.parent.mkdir(parents=True,exist_ok=True)
    created=False
    try:
        with path.open("x",encoding="utf-8") as file:
            created=True;file.write(data+"\n");file.flush();os.fsync(file.fileno())
    except BaseException:
        if created:path.unlink(missing_ok=True)
        raise


def run_episode(arena: ParticleArena, policy: str, *, steps: int | None=None, record: bool=False):
    if policy not in POLICIES:
        raise ValueError("Неизвестная стратегия.")
    if steps is not None and (type(steps) is not int or not 1<=steps<=1000):
        raise ValueError("Допустимо от 1 до 1000 действий за запуск.")
    initial=arena.snapshot() if record else None
    if arena.terminated or arena.truncated:
        raise ValueError("Снимок завершённого эпизода; новый эпизод запускается без --resume.")
    count=0;merges=0;ticks=0;trajectory=[]
    limit=steps if steps is not None else min(1000,arena.config.max_turns-arena.turn)
    start=time.perf_counter()
    while not(arena.terminated or arena.truncated) and count<limit:
        outcome=arena.step(choose_action(arena,policy,arena.seed))
        count+=1;merges+=len(outcome["merges"]);ticks+=outcome["ticks"]
        if record:
            trajectory.append(outcome)
    elapsed=time.perf_counter()-start
    report={"policy":policy,"seed":arena.seed,"turn":arena.turn,"actions":count,
            "score":arena.score,"total_reward":arena.total_reward,"merges":merges,
            "physics_ticks":ticks,"elapsed_s":elapsed,
            "actions_per_second":count/max(elapsed,1e-9),
            "terminated":arena.terminated,"truncated":arena.truncated,
            "reason":arena.reason or "paused","observation":arena.observe(),"input_sent":False}
    replay=None
    if record:
        replay={"schema_version":1,"engine":"particle_arena_v1","policy":policy,
                "initial":initial,"steps":trajectory,"final":arena.snapshot()}
        replay["sha256"]=digest(replay)
    return report,replay


def verify_replay(value):
    if not isinstance(value,dict) or value.get("schema_version")!=1 or value.get("engine")!="particle_arena_v1":
        raise ValueError("Несовместимый повтор.")
    payload=dict(value);expected=payload.pop("sha256",None)
    if not isinstance(expected,str) or digest(payload)!=expected:
        raise ValueError("Нарушена контрольная сумма повтора.")
    steps=payload.get("steps")
    if not isinstance(steps,list) or not 1<=len(steps)<=1000 or payload.get("policy") not in POLICIES:
        raise ValueError("Некорректная последовательность действий.")
    if "initial" not in payload or "final" not in payload:
        raise ValueError("Отсутствует начальный или конечный снимок.")
    env=ParticleArena.from_snapshot(payload["initial"])
    for i,step in enumerate(steps,1):
        if not isinstance(step,dict) or "action" not in step:
            raise ValueError(f"Некорректный шаг повтора: {i}.")
        actual=env.step(step["action"])
        if canonical(actual)!=canonical(step):
            raise ValueError(f"Расхождение повтора на шаге {i}.")
    if canonical(env.snapshot())!=canonical(payload["final"]):
        raise ValueError("Конечный снимок не совпадает.")
    return {"verified":True,"actions":len(steps),"score":env.score,"turn":env.turn,"sha256":expected,"input_sent":False}


def compare(seed: int,episodes: int,turns: int):
    if type(episodes) is not int or not 1<=episodes<=30 or type(turns) is not int or not 1<=turns<=300:
        raise ValueError("Сравнение: 1–30 эпизодов, 1–300 ходов в каждом.")
    if type(seed) is not int or not 0<=seed<=2**63-episodes:
        raise ValueError("Некорректный диапазон seed.")
    config=ArenaConfig(max_turns=turns)
    # Только последовательное выполнение. Каждый эпизод начинает новую arena.
    rows=[]
    for i in range(episodes):
        row={"seed":seed+i}
        for policy in POLICIES:
            report,_=run_episode(ParticleArena(config,seed+i),policy)
            row[policy]={k:report[k] for k in ("score","turn","merges","total_reward","reason","elapsed_s","actions_per_second")}
        rows.append(row)
    summary={}
    for policy in POLICIES:
        results=[row[policy] for row in rows]
        scores=[result["score"] for result in results]
        summary[policy]={"mean_score":statistics.mean(scores),"median_score":statistics.median(scores),"min_score":min(scores),"max_score":max(scores),
                         "mean_turns":statistics.mean(r["turn"] for r in results),
                         "reasons":{reason:sum(r["reason"]==reason for r in results) for reason in sorted(set(r["reason"] for r in results))},
                         "actions_per_second":sum(r["turn"] for r in results)/max(1e-9,sum(r["elapsed_s"] for r in results))}
    delta=[row["heuristic"]["score"]-row["random"]["score"] for row in rows]
    return {"schema_version":1,"engine":"particle_arena_v1","episodes":episodes,"turn_limit":turns,
            "summary":summary,"paired_difference":{"mean":statistics.mean(delta),"wins":sum(d>0 for d in delta),"ties":sum(d==0 for d in delta),"losses":sum(d<0 for d in delta)},
            "runs":rows,"input_sent":False}
