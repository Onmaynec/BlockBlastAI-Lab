"""Сопоставление одиночных предсказаний симулятора с подтверждёнными ходами.

Калибруется только геометрия; трение, счёт и терминалы не подгоняются.
"""
from collections import Counter
from dataclasses import asdict, replace
import math
import statistics

from .registry import approved, require
from ..core.locks import run_lock
from ..sim.environment import ArenaConfig, Particle, ParticleArena
from ..sim.experiments import digest


def fit_geometry(rows):
    require(bool(rows),"Нет проверенных train-ходов для калибровки.")
    heights=[];levels={}
    for row in rows:
        obs=row["before"];heights.append(obs["height"])
        levels.setdefault(obs["current"],[]).append(obs["current_radius"])
        for p in obs["particles"]:levels.setdefault(p["rank"],[]).append(p["radius"])
    base=ArenaConfig()
    # Невидимые уровни остаются модельными, интерполируем масштаб по видимым.
    visible={k:statistics.median(v) for k,v in levels.items()}
    ratios={k:v/base.radii[k-1] for k,v in visible.items()}
    # Без измерений крайних рангов сохраняем их базовый размер, а не
    # экстраполируем общий масштаб до физически невозможных радиусов.
    ratios.setdefault(1,1.)
    ratios.setdefault(len(base.radii),1.)
    radii=[]
    for k,r in enumerate(base.radii,1):
        a=max((i for i in ratios if i<=k),default=min(ratios));b=min((i for i in ratios if i>=k),default=max(ratios))
        scale=ratios[a] if a==b else ratios[a]+(ratios[b]-ratios[a])*(k-a)/(b-a)
        radii.append(r*scale)
    config=replace(base,height=statistics.median(heights),radii=tuple(radii))
    return config,{"schema_version":1,"method":"median_geometry_train_only","height_samples":len(heights),
                   "observed_ranks":{str(k):len(v) for k,v in levels.items()},"config":asdict(config),
                   "unmeasured":["friction","restitution","gravity","score_rule","danger_line","max_rank_rule"]}


def predict(row,config):
    obs=row["before"]
    c=replace(config,queue_size=len(obs["next_queue"]),max_turns=10000)
    env=ParticleArena(c,0)
    env.current=obs["current"];env.queue=list(obs["next_queue"]);env.score=obs["score"]
    env.bodies=[Particle(i,p["rank"],p["x"],p["y"]+c.height-obs["height"]) for i,p in enumerate(obs["particles"],1)]
    env.next_id=len(env.bodies)+1
    # Согласуем дно, но не скрываем невозможную начальную конфигурацию.
    if any(not (0<=p.x<=c.width and 0<=p.y<=c.height) for p in env.bodies):
        return None
    r=env.radius(env.current)
    u=(row["sent_x"]-r)/(c.width-2*r)
    if not 0<=u<=1:return None
    result=env.step(u);actual=row["after"];pred=result["observation"]
    truth=Counter(p["rank"] for p in actual["particles"]);guess=Counter(p["rank"] for p in pred["particles"])
    # Центры сопоставляются только при одинаковом ранге; ошибка по ширине поля.
    remaining=list(actual["particles"]);errors=[]
    for p in pred["particles"]:
        matches=[(math.hypot(p["x"]-q["x"],p["y"]+actual["height"]-c.height-q["y"]),j)
                 for j,q in enumerate(remaining) if p["rank"]==q["rank"]]
        if matches:
            error,j=min(matches);errors.append(error);remaining.pop(j)
    return {"rank_histogram_exact":truth==guess,"rank_count_l1":sum(abs(truth[k]-guess[k]) for k in truth.keys()|guess.keys()),
            "score_delta_error":abs(result["score_delta"]-row["score_delta"]),"settled":result["settled"],
            "sim_terminal":result["terminated"],"center_errors":errors,"expected_particles":len(actual["particles"])}


def aggregate(rows,config):
    results=[predict(r,config) for r in rows];valid=[r for r in results if r is not None]
    if not valid:return {"compared":0,"skipped":len(rows)}
    errors=[e for r in valid for e in r["center_errors"]]
    return {"compared":len(valid),"skipped":len(rows)-len(valid),
            "rank_histogram_accuracy":statistics.mean(r["rank_histogram_exact"] for r in valid),
            "mean_rank_count_l1":statistics.mean(r["rank_count_l1"] for r in valid),
            "score_delta_mae":statistics.mean(r["score_delta_error"] for r in valid),
            "settled_rate":statistics.mean(r["settled"] for r in valid),
            "sim_terminal_count":sum(r["sim_terminal"] for r in valid),
            "matched_centers":len(errors),"expected_particles":sum(r["expected_particles"] for r in valid),
            "mean_center_error_width":statistics.mean(errors) if errors else None}


def compare(root,source):
    with run_lock(root,busy_message="Реестр опыта занят."):
        train,_,train_hashes=approved(root,source,"train");test,_,test_hashes=approved(root,source,"test")
    require(bool(test),"Нет независимо проверенных test-ходов.")
    config,calibration=fit_geometry(train)
    calibration["train_provenance"]=train_hashes
    return {"kind":"sim_to_real_comparison","source":source,"calibration":calibration,"calibration_sha256":digest(calibration),
            "test_provenance":test_hashes,"split_unit":test[0]["split_unit"],"baseline":aggregate(test,ArenaConfig()),"geometry_calibrated":aggregate(test,config),
            "scope":"single_confirmed_transition_not_physical_acceptance","input_sent":False}
