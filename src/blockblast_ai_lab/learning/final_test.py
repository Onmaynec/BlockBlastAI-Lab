"""Однократный закреплённый лабораторный test и парные интервалы по seed."""
import random
import statistics

from .evaluation import evaluate,validate_protocol
from .checkpoints import load_manifest
from .storage import generations
from ..experience.registry import atom_new,parsed,bounded,require
from ..sim.experiments import digest

DEFAULT_TEST={"seed":2000000000,"episodes":15,"turns":80}


def validate(p):
    require(isinstance(p,dict) and set(p)=={"seed","episodes","turns"} and
            all(type(v) is int for v in p.values()) and 2<=p["episodes"]<=30 and
            1<=p["turns"]<=300 and 0<=p["seed"]<=2**63-p["episodes"],"Некорректный test-протокол.")
    return p


def overlaps(a,b):
    return a["seed"]<=b["seed"]+b["episodes"]-1 and b["seed"]<=a["seed"]+a["episodes"]-1


def reserved_protocols(root):
    p=root/"test-protocol.json";inherited=root/"inherited-tests.json"
    values=parsed(bounded(inherited,65536)) if inherited.exists() else []
    require(isinstance(values,list),"Повреждён список унаследованных test.")
    values=[validate(v) for v in values]
    if p.exists():
        record=parsed(bounded(p,8192))
        require(isinstance(record,dict) and "protocol" in record,"Повреждён закреплённый test.")
        values.append(validate(record["protocol"]))
    elif (root/"final-test.json").exists():
        raise ValueError("Отсутствует закреплённый test-протокол.")
    return values


def check_training(root,trainer,*,future_episodes=0,future_bc=0):
    for p in reserved_protocols(root):
        validate_protocol(trainer,p["seed"],p["episodes"],p["turns"],
                          future_episodes=future_episodes,future_bc=future_bc)


def check_selection(root,protocol):
    require(not any(overlaps(protocol,p) for p in reserved_protocols(root)), "Selection пересекается с зарезервированным test.")



def exploratory_protocols(root):
    folder=root/"exploratory-evaluations"
    rows=[]
    for path in sorted(folder.glob("*.json")):
        p=parsed(bounded(path,4096))
        require(isinstance(p,dict) and set(p)=={"seed","episodes","turns"} and
                all(type(v) is int for v in p.values()) and 1<=p["episodes"]<=30 and
                1<=p["turns"]<=300 and 0<=p["seed"]<=2**63-p["episodes"] and
                path.stem==digest(p),"Повреждён exploratory-протокол.")
        rows.append(p)
    return rows


def record_exploratory(root,trainer,p):
    validate_protocol(trainer,p["seed"],p["episodes"],p["turns"])
    check_selection(root,p)
    folder=root/"exploratory-evaluations";folder.mkdir(exist_ok=True)
    path=folder/(digest(p)+".json")
    if not path.exists():atom_new(path,p)
    else:require(parsed(bounded(path,4096))==p,"Повреждён exploratory-протокол.")

def add_intervals(report):
    """Детерминированный парный percentile bootstrap; единица — эпизод/seed."""
    for policy,d in report["neural_vs"].items():
        vals=[row["neural"]["score"]-row[policy]["score"] for row in report["runs"]]
        rng=random.Random(93831);n=len(vals)
        samples=sorted(statistics.mean(rng.choices(vals,k=n)) for _ in range(4000))
        d.update(win_rate=d["wins"]/n,paired_sd=statistics.stdev(vals) if n>1 else None,
                 paired_mean_ci95=[samples[99],samples[3900]] if n>1 else None)
    for name,s in report["summary"].items():
        vals=[r[name]["score"] for r in report["runs"]]
        s["score_sd"]=statistics.stdev(vals) if len(vals)>1 else None
    report["interval_method"]="paired_seed_percentile_bootstrap_4000"
    return report


def final_test(root,trainer,manifest,protocol):
    """Вызывать под run_lock. Один протокол и одна замороженная модель."""
    from .lab import protocol as selection_protocol
    p=validate(protocol)
    selection=selection_protocol(root)
    require(not overlaps(p,selection),"Test пересекается с selection.")
    identity={"protocol":p,"generation":manifest["generation"],"checkpoint_sha256":manifest["sha256"]}
    pin=root/"test-protocol.json";result=root/"final-test.json"
    if pin.exists():
        require(parsed(bounded(pin,8192))==identity,"Финальный test уже закреплён за другим протоколом или поколением.")
        if result.exists():
            report=parsed(bounded(result))
            checksum=report.pop("report_sha256",None)
            require(checksum==digest(report) and all(report.get(k)==v for k,v in identity.items()),"Финальный отчёт не совпадает с закреплённым протоколом.")
            report["report_sha256"]=checksum
            return report
    else:
        require(not any(overlaps(p,r) for r in reserved_protocols(root)),"Test пересекается с ранее использованным test.")
        require(not any(overlaps(p,r) for r in exploratory_protocols(root)),"Test пересекается с ранее исследованными seed.")
        # Проверяем весь реестр, включая ответвления от старого поколения.
        latest_counts=[load_manifest(root,g,verify=False) for g in generations(root)]
        ep=max((m["completed_episodes"] for m in latest_counts),default=trainer.episode_index)
        bc=max((m["bc_samples"] for m in latest_counts),default=trainer.bc_samples)
        validate_protocol(trainer,p["seed"],p["episodes"],p["turns"],
                          future_episodes=max(0,ep-trainer.episode_index),future_bc=max(0,bc-trainer.bc_samples))
        atom_new(pin,identity)
    report=add_intervals(evaluate(trainer,p["seed"],p["episodes"],p["turns"]))
    report.update(identity,purpose="final_held_out_simulation",device=str(trainer.device),
                  selection_protocol=selection,scope="simulation_only_not_real_game_strength",output=str(result))
    report["report_sha256"]=digest(report)
    atom_new(result,report)
    return report
