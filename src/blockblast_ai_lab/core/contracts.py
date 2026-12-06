"""Версионированное наблюдение и геометрия без управления устройством."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import isfinite
from time import monotonic_ns
from uuid import uuid4

SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class FrameGeometry:
    width: int
    height: int

    def __post_init__(self) -> None:
        if type(self.width) is not int or type(self.height) is not int or not (1 <= self.width <= 16384 and 1 <= self.height <= 16384):
            raise ValueError("Недопустимый размер кадра.")


@dataclass(frozen=True, slots=True)
class Region:
    x: int
    y: int
    width: int
    height: int

    def validate(self, frame: FrameGeometry) -> None:
        if any(type(value) is not int for value in (self.x, self.y, self.width, self.height)) or not (self.width > 0 and self.height > 0 and self.x >= 0 and self.y >= 0 and self.x + self.width <= frame.width and self.y + self.height <= frame.height):
            raise ValueError("Область выходит за границы кадра.")

    def to_pixel(self, u: float, v: float, frame: FrameGeometry) -> tuple[int, int]:
        self.validate(frame)
        if any(isinstance(n, bool) or not isinstance(n, (int, float)) or not isfinite(n) or not 0 <= n <= 1 for n in (u, v)):
            raise ValueError("Нормализованные координаты должны быть в диапазоне [0, 1].")
        return (self.x + round(u * (self.width - 1)), self.y + round(v * (self.height - 1)))


@dataclass(frozen=True, slots=True)
class Observation:
    observation_id: str
    serial: str
    captured_at: str
    monotonic_ns: int
    geometry: FrameGeometry
    capture_bytes: int
    sha256: str
    schema_version: int = SCHEMA_VERSION
    status: str = "observed_unclassified"
    capture_duration_ms: float | None = None

    @classmethod
    def create(cls, serial: str, geometry: FrameGeometry, capture_bytes: int, sha256: str, *,
               started_ns: int | None=None, started_at: str | None=None) -> "Observation":
        end=monotonic_ns()
        return cls(str(uuid4()), serial, started_at or datetime.now(timezone.utc).isoformat(),
                   end if started_ns is None else started_ns, geometry, capture_bytes, sha256,
                   capture_duration_ms=None if started_ns is None else (end-started_ns)/1e6)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SessionEvent:
    event_id: str
    timestamp: str
    category: str
    level: str
    message: str
    details: dict
    schema_version: int = SCHEMA_VERSION

    @classmethod
    def create(cls, category: str, level: str, message: str, details: dict | None = None) -> "SessionEvent":
        return cls(str(uuid4()), datetime.now(timezone.utc).isoformat(), category, level, message, details or {})
