"""Проверки наблюдений и безопасные геометрические признаки (sim-to-real)."""
from collections import Counter
import math


class UnsafeState(ValueError):
    """Нет достаточных наблюдений для очередного действия."""


def ready(state,min_confidence=.60):
    if state.screen!="fruit_merge_candidate" or not state.board:
        raise UnsafeState("Экран игры не подтверждён.")
    if state.stable is not True or state.motion_stable is not True:
        raise UnsafeState("Нужны три последовательных надёжных неподвижных кадра.")
    if state.warnings:raise UnsafeState("; ".join(state.warnings))
    if not math.isfinite(state.confidence) or state.confidence<min_confidence:
        raise UnsafeState("Недостаточная уверенность распознавания.")
    b=state.board
    if not all(type(b.get(k)) is int for k in ("x","y","width","height","rim_y")):
        raise UnsafeState("Геометрия поля неполна.")
    x,y,w,h,rim=(b[k] for k in ("x","y","width","height","rim_y"))
    if not (0<=x<x+w<=state.width and 0<rim<y<y+h<=state.height and w>=200 and .8<=h/w<=1.5):
        raise UnsafeState("Неожиданная геометрия поля.")
    if type(state.score) is not int or state.score<0 or state.score_confidence is None or not math.isfinite(state.score_confidence) or state.score_confidence<.67:
        raise UnsafeState("Счёт не подтверждён.")
    if type(state.record) is not int or state.record<0 or state.record_confidence is None or not math.isfinite(state.record_confidence) or state.record_confidence<.67:
        raise UnsafeState("Рекорд не подтверждён.")
    if state.current is None or not 1<=len(state.next_queue)<=5 or len(state.fruits)>80:
        raise UnsafeState("Текущий фрукт, очередь или поле не подтверждены.")
    for f in (*state.fruits,state.current,*state.next_queue):
        if type(f.level) is not int or not 1<=f.level<=11 or not all(math.isfinite(v) for v in (f.x,f.y,f.radius,f.confidence)) or f.confidence<min_confidence or not (0<f.radius<w*.30 and 0<=f.x<state.width and 0<=f.y<state.height):
            raise UnsafeState("Объект не прошёл проверку геометрии/класса.")
    c=state.current
    if not (x-4<=c.x<=x+w+4 and abs(c.y-rim)<=w*.078 and c.radius/w>=.02):
        raise UnsafeState("Текущий объект вне зоны сброса.")
    if any(not (x-4<=f.x<=x+w+4 and y<=f.y<=y+h+4) for f in state.fruits):
        raise UnsafeState("Объект поля выходит за наблюдаемые границы.")
    return b


def to_policy_observation(state,turn=0,min_confidence=.60):
    b=ready(state,min_confidence);w=b["width"];h=b["height"]/w
    particles=[{"id":i+1,"rank":f.level,"x":(f.x-b["x"])/w,"y":(f.y-b["y"])/w,
                "radius":f.radius/w,"vx":0.,"vy":0.} for i,f in enumerate(state.fruits)]
    return {"source":"live_vision","schema_version":1,"width":1.,"height":h,
            # Порог завершения неизвестен. Это только входной proxy сети, не правило внешней игры.
            "danger_y":.14,"current":state.current.level,"current_radius":state.current.radius/w,
            "next_queue":[f.level for f in state.next_queue],"turn":turn,"score":state.score,
            "particles":particles,"occupancy":sum(math.pi*p["radius"]**2 for p in particles)/h,
            "stack_height":max((h-p["y"]+p["radius"] for p in particles),default=0.)}


def close_fruit(a,b,tolerance):
    return a.level==b.level and math.hypot(a.x-b.x,a.y-b.y)<=tolerance and abs(a.radius-b.radius)<=tolerance


def same_position(a,b):
    if a.board!=b.board or (a.width,a.height)!=(b.width,b.height) or a.score!=b.score or a.record!=b.record or a.current is None or b.current is None or tuple(f.level for f in a.next_queue)!=tuple(f.level for f in b.next_queue):
        return False
    tol=max(2,a.width*.004)
    if not close_fruit(a.current,b.current,tol) or len(a.fruits)!=len(b.fruits):return False
    remaining=list(b.fruits)
    for f in a.fruits:
        candidates=[(math.hypot(f.x-g.x,f.y-g.y),i) for i,g in enumerate(remaining) if close_fruit(f,g,tol)]
        if not candidates:return False
        remaining.pop(min(candidates)[1])
    return True


def outcome(before,after):
    """confirmed только при непротиворечивом изменении поля и текущего ранга."""
    if before.board!=after.board or (before.width,before.height)!=(after.width,after.height):
        return "contradiction"
    if after.score<before.score:return "contradiction"
    before_ranks=Counter(f.level for f in before.fruits);after_ranks=Counter(f.level for f in after.fruits)
    changed=after.score>before.score or before_ranks!=after_ranks
    if not changed:return "pending"
    if after.current.level!=before.next_queue[0].level:return "contradiction"
    # Гипотеза бинарного слияния: два равных ранга дают один следующий.
    # Не угадываем исчезновение старших объектов и не используем бонусы.
    mass=lambda ranks:sum((1<<(rank-1))*count for rank,count in ranks.items())
    if mass(after_ranks)-mass(before_ranks)!=(1<<(before.current.level-1)):
        return "contradiction"
    # Проверяем наблюдаемую часть очереди; длина может отличаться.
    n=min(len(before.next_queue)-1,len(after.next_queue))
    if n and [f.level for f in before.next_queue[1:1+n]] != [f.level for f in after.next_queue[:n]]:
        return "contradiction"
    return "confirmed"
