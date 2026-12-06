"""Проверки отдельных источников наблюдения; неопределённые признаки не подставляются."""
from collections import Counter
import math
from ..vision.classifier import PALETTE
from ..vision.tracker import same_geometry


class UnsafeState(ValueError):
    """Нет достаточных наблюдений для очередного действия."""


class ObservationTimeout(UnsafeState):
    """Истёк лимит ожидания наблюдения."""


class UnknownScreen(UnsafeState):
    """Экран не подтверждён как игровой."""


class ContradictoryTransition(UnsafeState):
    """Наблюдаемый переход невозможен по принятым правилам."""


class StopRequested(UnsafeState):
    """Пользователь остановил сессию."""


class DiskLimit(UnsafeState):
    """Достигнут лимит хранения."""


SOFT_WARNINGS={"Есть объекты с низкой оценкой уверенности.","Есть объекты неизвестного уровня.",
               "Рекорд не удалось надёжно прочитать."}


def fruit_geometry(f,state,w):
    return (type(f.level) is int and 1<=f.level<=11 and
            all(math.isfinite(v) for v in (f.x,f.y,f.radius,f.confidence)) and
            0<f.radius<w*.30 and 0<=f.x<state.width and 0<=f.y<state.height)


def rank_radius_ratio(f,state):
    if type(f.level) is not int or not 1<=f.level<=11:return None
    scale=(state.width/921+state.height/2048)/2
    return f.radius/(float(PALETTE[f.level-1,3])*scale)


def circle_corroborated(f,state,min_confidence):
    """Не увеличиваем confidence. Дополнительный узкий критерий для края окружности.
    Оригинальный балл остаётся в журнале; уверенный класс + размер + граница должны
    подтверждаться на каждом из трёх кадров, а не только на последнем.
    """
    if min_confidence>.60 or f.evidence_kind!="circle" or f.confidence<.48:return False
    values=(f.class_confidence,f.class_margin,f.geometry_support)
    if any(v is None or not math.isfinite(v) for v in values):return False
    ratio=rank_radius_ratio(f,state)
    return (f.class_confidence>=.72 and f.class_margin>=.20 and f.geometry_support>=.50
            and ratio is not None and .87<=ratio<=1.13)


def describe(f,label):
    text=f"{label}, L{f.level if f.level is not None else '?'}, ({f.x:.0f}, {f.y:.0f}), оценка {f.confidence:.2f}"
    if f.class_confidence is not None:text+=f", класс {f.class_confidence:.2f}"
    if f.class_margin is not None:text+=f", отрыв {f.class_margin:.2f}"
    if f.geometry_support is not None:text+=f", граница {f.geometry_support:.2f}"
    return text


def trusted_queue(state,min_confidence=.60):
    """Только непрерывный надёжный префикс. Пропущенный слот не сдвигает очередь."""
    if not state.board or type(state.board.get("width")) is not int or state.board["width"]<=0:return ()
    w=state.board["width"];prefix=[]
    for f in state.next_queue:
        if not fruit_geometry(f,state,w) or f.confidence<min_confidence:break
        # Наблюдаемый профиль очереди с первым слотом возле 65% ширины кадра.
        # Для старых вручную сконструированных GameState без anchor сохраняем контракт.
        if state.anchor_confidence is not None:
            if not prefix and not .61<=f.x/state.width<=.70:break
            if prefix and not .045<=(f.x-prefix[-1].x)/state.width<=.112:break
        prefix.append(f)
    return tuple(prefix[:state.agent_queue_prefix]) if state.agent_queue_prefix is not None else tuple(prefix)


def frame_checks(state,min_confidence=.60):
    if state.screen!="fruit_merge_candidate" or not state.board:
        raise UnsafeState("Экран игры не подтверждён.")
    if state.tracking_uncertain:
        raise UnsafeState("Неоднозначный трекинг или пропуск объекта; нужна новая серия кадров.")
    if state.content_rect is not None and state.content_rect!=(0,0,state.width,state.height):
        raise UnsafeState("Профиль с внешними полосами пока не принят для физического ввода.")
    hard=[warning for warning in state.warnings if warning not in SOFT_WARNINGS]
    if hard:raise UnsafeState("; ".join(hard))
    anchor=state.anchor_confidence if state.anchor_confidence is not None else state.confidence
    if not math.isfinite(anchor) or anchor<min_confidence:
        raise UnsafeState(f"Недостаточная уверенность якорей экрана ({anchor:.2f}).")
    b=state.board
    if not all(type(b.get(k)) is int for k in ("x","y","width","height","rim_y")):
        raise UnsafeState("Геометрия поля неполна.")
    x,y,w,h,rim=(b[k] for k in ("x","y","width","height","rim_y"))
    if not (0<=x<x+w<=state.width and 0<rim<y<y+h<=state.height and w>=200 and .8<=h/w<=1.5):
        raise UnsafeState("Неожиданная геометрия поля.")
    if type(state.score) is not int or state.score<0 or state.score_confidence is None or not math.isfinite(state.score_confidence) or state.score_confidence<.67:
        raise UnsafeState("Счёт не подтверждён.")
    # Рекорд — справочный показатель, не вход политики и не доказательство перехода.
    if state.current is None or not 1<=len(state.next_queue)<=5 or len(state.fruits)>80:
        raise UnsafeState("Текущий фрукт, очередь или поле не подтверждены.")
    c=state.current
    if not fruit_geometry(c,state,w) or c.confidence<min_confidence:
        raise UnsafeState("Не подтверждён текущий фрукт: "+describe(c,"текущий"))
    if not (x-4<=c.x<=x+w+4 and abs(c.y-rim)<=w*.078 and c.radius/w>=.02):
        raise UnsafeState("Текущий объект вне зоны сброса.")
    recovered=[]
    for i,f in enumerate(state.fruits):
        if not fruit_geometry(f,state,w) or not (x-4<=f.x<=x+w+4 and y<=f.y<=y+h+4):
            raise UnsafeState("Объект поля не прошёл проверку геометрии/класса: "+describe(f,f"поле #{i+1}"))
        if f.confidence<min_confidence:
            if circle_corroborated(f,state,min_confidence):recovered.append(i+1)
            else:raise UnsafeState("Не подтверждён фрукт поля: "+describe(f,f"поле #{i+1}"))
    prefix=trusted_queue(state,min_confidence)
    if not prefix:
        raise UnsafeState("Не подтверждён первый следующий фрукт: "+describe(state.next_queue[0],"очередь #1"))
    return {"board":b,"queue_prefix":len(prefix),"omitted_queue":len(state.next_queue)-len(prefix),"corroborated_board":recovered}


def ready(state,min_confidence=.60):
    checks=frame_checks(state,min_confidence)
    stable=state.agent_stable if state.agent_stable is not None else state.stable is True and state.motion_stable is True
    if stable is not True:raise UnsafeState("Нужны три последовательных проверенных неподвижных кадра игрового состояния.")
    return checks["board"]


def diagnostics(state,min_confidence=.60):
    roles=[(f"поле #{i+1}",f) for i,f in enumerate(state.fruits)]
    if state.current:roles.append(("текущий",state.current))
    roles.extend((f"очередь #{i+1}",f) for i,f in enumerate(state.next_queue))
    low=[describe(f,name) for name,f in roles if f.level is None or f.confidence<min_confidence]
    result={"anchor":state.anchor_confidence,"agent_stable":state.agent_stable,"low_objects":low,
            "trusted_queue":len(trusted_queue(state,min_confidence)),"queue_seen":len(state.next_queue),
            "corroborated_board":[]}
    try:result["corroborated_board"]=frame_checks(state,min_confidence)["corroborated_board"]
    except UnsafeState:pass
    return result


def to_policy_observation(state,turn=0,min_confidence=.60):
    b=ready(state,min_confidence);w=b["width"];h=b["height"]/w
    particles=[{"id":i+1,"rank":f.level,"x":(f.x-b["x"])/w,"y":(f.y-b["y"])/w,
                "radius":f.radius/w,"vx":0.,"vy":0.} for i,f in enumerate(state.fruits)]
    return {"source":"live_vision","schema_version":1,"width":1.,"height":h,
            "danger_y":.14,"current":state.current.level,"current_radius":state.current.radius/w,
            "next_queue":[f.level for f in trusted_queue(state,min_confidence)],"turn":turn,"score":state.score,
            "particles":particles,"occupancy":sum(math.pi*p["radius"]**2 for p in particles)/h,
            "stack_height":max((h-p["y"]+p["radius"] for p in particles),default=0.)}


def close_fruit(a,b,tolerance):
    return a.level==b.level and math.hypot(a.x-b.x,a.y-b.y)<=tolerance and abs(a.radius-b.radius)<=tolerance


def same_position(a,b,min_confidence=.60,*,first_only=False):
    if not same_geometry(a,b) or a.score!=b.score or a.current is None or b.current is None:
        return False
    # Для физического ввода границы ранее рассчитанного плана должны совпасть точно.
    if not first_only and a.board!=b.board:return False
    # Для уже рассчитанного плана новый кадр должен подтвердить весь использованный префикс.
    aq=tuple(f.level for f in trusted_queue(a,min_confidence));bq=tuple(f.level for f in trusted_queue(b,min_confidence))
    if first_only:aq=aq[:1]
    if not aq or bq[:len(aq)]!=aq:return False
    tol=max(2,a.width*.004)
    if not close_fruit(a.current,b.current,tol) or len(a.fruits)!=len(b.fruits):return False
    remaining=list(b.fruits)
    for f in a.fruits:
        candidates=[(math.hypot(f.x-g.x,f.y-g.y),i) for i,g in enumerate(remaining) if close_fruit(f,g,tol)]
        if not candidates:return False
        remaining.pop(min(candidates)[1])
    return True


def merge_count(before_ranks,after_ranks,dropped_rank):
    """Количество допустимых попарных слияний или None для невозможного перехода.

    Это необходимое условие, а не физическая симуляция траектории. Исчезновение
    максимального ранга не разрешаем, пока это правило не принято на телефоне.
    """
    if type(dropped_rank) is not int or not 1<=dropped_rank<=11:
        return None
    if any(type(rank) is not int or not 1<=rank<=11 for rank in (*before_ranks,*after_ranks)):
        return None
    carry=0;total=0
    for rank in range(1,12):
        available=before_ranks[rank]+int(rank==dropped_rank)+carry
        used=available-after_ranks[rank]
        if used<0 or used%2 or rank==11 and used:
            return None
        carry=used//2
        total+=carry
    return total


def outcome(before,after,min_confidence=.60):
    """confirmed только при непротиворечивом изменении поля и текущего ранга."""
    if not same_geometry(before,after):
        return "contradiction"
    if after.score<before.score:return "contradiction"
    before_ranks=Counter(f.level for f in before.fruits);after_ranks=Counter(f.level for f in after.fruits)
    changed=after.score>before.score or before_ranks!=after_ranks
    if not changed:return "pending"
    bq=trusted_queue(before,min_confidence);aq=trusted_queue(after,min_confidence)
    if not bq or after.current.level!=bq[0].level:return "contradiction"
    # Одной сохранённой массы недостаточно: запрещено дробление высокого
    # ранга в младшие, а слияния могут происходить только попарно вверх.
    merges=merge_count(before_ranks,after_ranks,before.current.level)
    if merges is None:
        return "contradiction"
    n=min(len(bq)-1,len(aq))
    if n and [f.level for f in bq[1:1+n]] != [f.level for f in aq[:n]]:
        return "contradiction"
    # Формула счёта внешней игры ещё не принята; точное значение не угадываем.
    # При слиянии требуется хотя бы наблюдаемое увеличение счёта.
    if merges and after.score==before.score:
        return "pending"
    return "confirmed"
