"""Две фиксированные стратегии для измеримого базового сравнения."""
import math
import random

from .environment import ParticleArena


POLICIES=("random","heuristic")


def choose_action(arena: ParticleArena, policy: str, seed: int) -> float:
    if policy=="random":
        # Отдельный RNG, функция от текущего хода: возобновление не меняет выбор.
        return random.Random((seed<<32)^arena.turn).random()
    if policy!="heuristic":
        raise ValueError("Неизвестная стратегия.")
    c=arena.config
    r=arena.radius(arena.current)
    best=None
    for i in range(41):
        u=i/40
        x=r+u*(c.width-2*r)
        landing=c.height-r
        hit=None
        for p in arena.bodies:
            rr=r+arena.radius(p.rank); dx=abs(p.x-x)
            if dx<rr:
                candidate=p.y-math.sqrt(max(0.,rr*rr-dx*dx))
                if candidate<landing:
                    landing=candidate;hit=p
        blocked=landing<r
        matches=hit is not None and hit.rank==arena.current and arena.current<len(c.radii)
        value=2.2*landing/c.height
        if matches:
            value+=3.0+.12*arena.current
            # При прочих равных целимся в центр подходящей частицы.
            value-=.35*abs(hit.x-x)/(r+arena.radius(hit.rank))
        if blocked:
            value-=20
        # Небольшой приоритет свободного пространства и зоны у стенки при равенстве.
        if hit is None:
            value+=.12*abs(u-.5)
        value-=.5*max(0.,c.danger_height+r-landing)/c.height
        candidate=(value,-abs(u-.5),-i)
        if best is None or candidate>best[0]:
            best=(candidate,u)
    return best[1]
