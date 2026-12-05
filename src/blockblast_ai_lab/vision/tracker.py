"""Межкадровое сопоставление; стабильность наблюдения не разрешает ввод."""
from dataclasses import replace
from math import hypot, isfinite
from .contracts import GameState


class Tracker:
    def __init__(self):
        self.previous: GameState | None = None
        self.timestamp: float | None = None
        self.next_id = 1
        self.quiet_pairs = 0
        self.reliable_pairs = 0

    def update(self, state: GameState, timestamp: float) -> GameState:
        if not isfinite(timestamp) or (self.timestamp is not None and timestamp <= self.timestamp):
            raise ValueError("Метки времени должны строго возрастать.")
        previous = self.previous
        dt = timestamp - self.timestamp if self.timestamp is not None else None
        self.timestamp = timestamp
        if state.screen != "fruit_merge_candidate" or not state.board:
            self.previous = None
            self.quiet_pairs = 0
            self.reliable_pairs = 0
            return replace(state, stable=False, motion_stable=False)
        same_geometry = previous is not None and (previous.width, previous.height) == (state.width, state.height) and previous.board == state.board
        old = previous.fruits if same_geometry else ()
        pairs = []
        for i, fruit in enumerate(state.fruits):
            for j, prior in enumerate(old):
                distance = hypot(fruit.x-prior.x, fruit.y-prior.y)
                if fruit.level == prior.level and fruit.level is not None and distance <= max(12, fruit.radius*1.25):
                    pairs.append((distance, i, j))
        matches = {}
        used = set()
        for _, i, j in sorted(pairs):
            if i not in matches and j not in used:
                matches[i] = old[j]
                used.add(j)
        tracked = []
        quiet = bool(same_geometry and len(matches) == len(old) == len(state.fruits) and previous)
        threshold = max(2, state.width*.004)
        for i, fruit in enumerate(state.fruits):
            prior = matches.get(i)
            if prior is None:
                tracked.append(replace(fruit, track_id=self.next_id))
                self.next_id += 1
                quiet = False
            else:
                dx, dy = fruit.x-prior.x, fruit.y-prior.y
                quiet &= hypot(dx, dy) <= threshold and abs(fruit.radius-prior.radius) <= threshold
                tracked.append(replace(fruit, track_id=prior.track_id, vx=round(dx/dt, 2), vy=round(dy/dt, 2)))
        if quiet and previous is not None:
            quiet = state.score == previous.score and state.current is not None and previous.current is not None and state.current.level == previous.current.level and tuple(f.level for f in state.next_queue) == tuple(f.level for f in previous.next_queue)
        self.quiet_pairs = self.quiet_pairs + 1 if quiet else 0
        reliable = quiet and not state.warnings and previous is not None and not previous.warnings
        self.reliable_pairs = self.reliable_pairs + 1 if reliable else 0
        result = replace(state, fruits=tuple(tracked),
                         motion_stable=self.quiet_pairs >= 2 if same_geometry else None,
                         stable=self.reliable_pairs >= 2 if same_geometry else None)
        self.previous = result
        return result
