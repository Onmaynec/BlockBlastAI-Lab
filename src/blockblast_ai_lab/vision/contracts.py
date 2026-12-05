"""Контракты восприятия v1. Неизвестные значения сохраняются как null."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class Fruit:
    level: int | None
    x: float
    y: float
    radius: float
    confidence: float
    track_id: int | None = None
    vx: float | None = None
    vy: float | None = None
    class_confidence: float | None = None
    class_margin: float | None = None
    geometry_support: float | None = None
    evidence_kind: str | None = None


@dataclass(frozen=True, slots=True)
class GameState:
    screen: str
    width: int
    height: int
    board: dict | None = None
    fruits: tuple[Fruit, ...] = ()
    current: Fruit | None = None
    next_queue: tuple[Fruit, ...] = ()
    score: int | None = None
    record: int | None = None
    score_confidence: float | None = None
    record_confidence: float | None = None
    confidence: float = 0.0
    stable: bool | None = None
    warnings: tuple[str, ...] = ()
    schema_version: int = 1
    input_allowed: bool = False
    source: str = "fruit_merge_vision"
    motion_stable: bool | None = None
    anchor_confidence: float | None = None
    agent_stable: bool | None = None
    agent_queue_prefix: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)
