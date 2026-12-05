"""Сохранение кадров только по явной команде пользователя."""
import os
from pathlib import Path

from .contracts import Observation
from .errors import CaptureError


def save_capture(root: Path, observation: Observation, data: bytes, output: Path | None = None) -> Path:
    destination = output.expanduser().resolve() if output is not None else root / "captures" / f"{observation.observation_id}.png"
    if destination.suffix.lower() != ".png":
        raise CaptureError("Файл кадра должен иметь расширение .png.")
    created = False
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as file:
            created = True
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
    except FileExistsError as exc:
        raise CaptureError(f"Файл уже существует: {destination}. Перезапись запрещена.") from exc
    except BaseException as exc:
        if created:
            destination.unlink(missing_ok=True)
        if isinstance(exc, OSError):
            raise CaptureError(f"Не удалось сохранить кадр: {exc}") from exc
        raise
    return destination
