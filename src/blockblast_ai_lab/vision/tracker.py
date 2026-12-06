"""Консервативный трекинг: краткий пропуск сохраняет ID, но не стабильность."""
from dataclasses import replace
from math import hypot, isfinite
from .contracts import GameState


def same_geometry(a, b):
    if a is None or b is None or (a.width,a.height)!=(b.width,b.height) or not a.board or not b.board:
        return False
    if (a.profile_id,a.profile_version,a.content_rect)!=(b.profile_id,b.profile_version,b.content_rect):
        return False
    if a.board.keys()!=b.board.keys():
        return False
    tolerance=max(2.,a.width*.003)
    for k,v in a.board.items():
        w=b.board[k]
        if v is None or w is None:
            if v!=w:return False
        elif abs(v-w)>tolerance:return False
    return True


class Tracker:
    def __init__(self):
        self.previous: GameState | None = None
        self.timestamp: float | None = None
        self.next_id = 1
        self.quiet_pairs = 0
        self.reliable_pairs = 0
        self.missing = {}  # ID → (последнее реальное наблюдение, время)
        self.max_gap = 3.

    def update(self, state: GameState, timestamp: float) -> GameState:
        if not isfinite(timestamp) or (self.timestamp is not None and timestamp <= self.timestamp):
            raise ValueError("Метки времени должны строго возрастать.")
        previous = self.previous
        previous_time = self.timestamp
        self.timestamp = timestamp
        if state.screen != "fruit_merge_candidate" or not state.board:
            self.previous = None
            self.missing.clear()
            self.quiet_pairs = self.reliable_pairs = 0
            return replace(state, stable=False, motion_stable=False, tracking_uncertain=True)
        same = same_geometry(previous,state) and timestamp-previous_time<=self.max_gap
        old = {f.track_id:(f,previous_time) for f in previous.fruits} if same else {}
        if not same:
            self.missing.clear()
        candidates={**self.missing, **old}
        options={}
        reverse={}
        for i,fruit in enumerate(state.fruits):
            for ident,(prior,stamp) in candidates.items():
                if fruit.level is None or fruit.level!=prior.level or timestamp-stamp>self.max_gap:
                    continue
                distance=hypot(fruit.x-prior.x,fruit.y-prior.y)
                radius_delta=abs(fruit.radius-prior.radius)
                if distance<=max(12,fruit.radius*1.25) and radius_delta<=max(4,fruit.radius*.25):
                    cost=distance+radius_delta
                    options.setdefault(i,[]).append((cost,ident))
                    reverse.setdefault(ident,[]).append((cost,i))
        for values in options.values():values.sort()
        for values in reverse.values():values.sort()
        tracked=[];used=set()
        uncertain=False
        quiet=bool(same and len(old)==len(state.fruits) and not self.missing)
        threshold=max(2,state.width*.004)
        for i,fruit in enumerate(state.fruits):
            choices=options.get(i,[])
            ident=choices[0][1] if choices else None
            rivals=reverse.get(ident,[])
            # Взаимный ближайший кандидат и явный отрыв от альтернатив.
            unique=bool(choices and rivals[0][1]==i and
                        (len(choices)==1 or choices[1][0]-choices[0][0]>threshold) and
                        (len(rivals)==1 or rivals[1][0]-rivals[0][0]>threshold))
            if not unique:
                uncertain |= bool(choices)
                tracked.append(replace(fruit,track_id=self.next_id,track_missed=0,track_uncertain=bool(choices)))
                self.next_id+=1
                quiet=False
                continue
            prior,stamp=candidates[ident];used.add(ident)
            dx,dy=fruit.x-prior.x,fruit.y-prior.y
            missed=int(ident not in old)
            quiet &= not missed and hypot(dx,dy)<=threshold and abs(fruit.radius-prior.radius)<=threshold
            uncertain |= bool(missed)
            tracked.append(replace(fruit,track_id=ident,vx=round(dx/(timestamp-stamp),2),
                                   vy=round(dy/(timestamp-stamp),2),track_missed=missed,
                                   track_uncertain=bool(missed)))
        # Пропущенные объекты не возвращаем в GameState и не подаём агенту.
        # При конфликте ассоциаций старый ID не оживляем.
        self.missing={ident:entry for ident,entry in old.items()
                      if ident not in used and ident not in reverse}
        uncertain |= bool(self.missing)
        quiet &= len(used)==len(old) and not uncertain
        if quiet:
            quiet = (state.score==previous.score and state.current is not None and previous.current is not None and
                     state.current.level==previous.current.level and
                     hypot(state.current.x-previous.current.x,state.current.y-previous.current.y)<=threshold and
                     abs(state.current.radius-previous.current.radius)<=threshold and
                     tuple(f.level for f in state.next_queue)==tuple(f.level for f in previous.next_queue))
        self.quiet_pairs=self.quiet_pairs+1 if quiet else 0
        reliable=quiet and not state.warnings and not previous.warnings and not previous.tracking_uncertain
        self.reliable_pairs=self.reliable_pairs+1 if reliable else 0
        result=replace(state,fruits=tuple(tracked),tracking_uncertain=uncertain,
                       motion_stable=self.quiet_pairs>=2 if same else None,
                       stable=self.reliable_pairs>=2 if same else None)
        self.previous=result
        return result
