"""Локальные структурированные журналы с ограничением размера."""
from dataclasses import asdict
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config import Settings
from .contracts import SessionEvent


class Journal:
    def __init__(self, settings: Settings):
        path = settings.data_dir / "logs"
        path.mkdir(parents=True, exist_ok=True)
        # Отдельный файл процесса: ротация не конфликтует между командами CLI.
        import os
        import uuid
        filename = path / f"cli-{os.getpid()}-{uuid.uuid4().hex[:8]}.jsonl"
        self.path: Path = filename
        self.handler = RotatingFileHandler(filename, maxBytes=settings.log_max_bytes, backupCount=settings.log_backups, encoding="utf-8")
        self.handler.setFormatter(logging.Formatter("%(message)s"))
        self.logger = logging.Logger(f"blockblast-ai.{filename.stem}")
        self.logger.addHandler(self.handler)

    def record(self, category: str, level: str, message: str, details: dict | None = None) -> None:
        event = SessionEvent.create(category, level, message, details)
        self.logger.log(getattr(logging, level.upper(), logging.INFO), json.dumps(asdict(event), ensure_ascii=False))

    def close(self) -> None:
        self.logger.removeHandler(self.handler)
        self.handler.close()

    def __enter__(self) -> "Journal":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
