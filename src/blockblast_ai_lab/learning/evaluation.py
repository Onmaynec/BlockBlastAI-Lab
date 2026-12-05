"""Независимая оценка замороженного поколения на общих seed."""
import statistics
import time
import torch

from ..sim.environment import ArenaConfig,ParticleArena
from ..sim.policies import choose_action


def validate_protocol(trainer,seed,episodes,turns,*,future_episodes=0,future_bc=0):
    if type(episodes) is not int or not 1<=episodes<=30 or type(turns) is not int or not 1<=turns<=300 or type(seed) is not int or not 0<=seed<=2**63-episodes:
        raise ValueError("Оценка: 1–30 эпизодов, 1–300 ходов, допустимый seed.")
    end=seed+episodes-1
    training=(trainer.config.seed,trainer.config.seed+trainer.episode_index+future_episodes)
    bc=(trainer.config.seed+2**32,trainer.config.seed+2**32+trainer.bc_samples+future_bc)
    if any(seed<=hi and end>=lo for lo,hi in (training,bc)):
        raise ValueError("Seed оценки пересекается с диапазоном обучающих эпизодов.")


def evaluate(trainer,seed,episodes,turns):
    validate_protocol(trainer,seed,episodes,turns)
    trainer.model.eval()
    rows=[]
    for i in range(episodes):
        row={"seed":seed+i}
        for policy in ("random","heuristic","neural"):
            env=ParticleArena(ArenaConfig(max_turns=turns),seed+i)
            start=time.perf_counter()
            while not(env.terminated or env.truncated):
                if policy=="neural":
                    with torch.no_grad():logits,_=trainer.model.predict([env.observe()],trainer.device)
                    action=trainer.model.action(int(logits.argmax(-1).item()))
                else:action=choose_action(env,policy,env.seed)
                env.step(action)
            row[policy]={"score":env.score,"turn":env.turn,"reward":env.total_reward,"reason":env.reason,
                         "elapsed_s":time.perf_counter()-start}
        rows.append(row)
    summary={}
    for policy in ("random","heuristic","neural"):
        results=[row[policy] for row in rows];scores=[r["score"] for r in results]
        summary[policy]={"mean_score":statistics.mean(scores),"median_score":statistics.median(scores),"min_score":min(scores),"max_score":max(scores),"mean_turns":statistics.mean(r["turn"] for r in results)}
    differences={}
    for policy in ("random","heuristic"):
        delta=[r["neural"]["score"]-r[policy]["score"] for r in rows]
        differences[policy]={"mean":statistics.mean(delta),"wins":sum(d>0 for d in delta),"ties":sum(d==0 for d in delta),"losses":sum(d<0 for d in delta)}
    return {"schema_version":1,"seed":seed,"episodes":episodes,"turn_limit":turns,"summary":summary,"neural_vs":differences,"runs":rows,"input_sent":False}
